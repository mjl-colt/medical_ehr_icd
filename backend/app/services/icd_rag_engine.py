"""基于 sentence-transformers + FAISS 的 ICD 语义检索（可选）。

流水线中 **仅** 使用 `knowledge_cards` 构造查询文本；本模块的 `search_single_query` 仍可用于本地脚本模拟单卡正文。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from app.core.config import get_settings
from app.core.logger import get_logger

logger = get_logger("icd_rag_engine")

_lock = threading.Lock()
_model = None  # SentenceTransformer
_index = None  # faiss.Index
_meta: List[Dict[str, Any]] = []
_dim = 0


def _backend_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_rag_dir() -> Path:
    return _backend_root() / "app" / "data" / "rag"



def resolved_index_path() -> Path:
    s = get_settings()
    raw = (s.icd_rag_index_path or "").strip()
    p = Path(raw) if raw else default_rag_dir() / "icd_faiss.index"
    if not p.is_absolute():
        p = (_backend_root() / p).resolve()
    return p


def resolved_meta_path() -> Path:
    s = get_settings()
    raw = (s.icd_rag_meta_path or "").strip()
    p = Path(raw) if raw else default_rag_dir() / "icd_faiss_meta.json"
    if not p.is_absolute():
        p = (_backend_root() / p).resolve()
    return p


def index_ready() -> bool:
    ip, mp = resolved_index_path(), resolved_meta_path()
    return ip.is_file() and mp.is_file()


def reset_rag_cache() -> None:
    global _model, _index, _meta, _dim
    with _lock:
        _model = None
        _index = None
        _meta = []
        _dim = 0


def _load_faiss_and_meta() -> None:
    global _index, _meta, _dim
    import faiss  # noqa: PLC0415

    ip, mp = resolved_index_path(), resolved_meta_path()
    loaded_index = faiss.read_index(str(ip))
    with mp.open(encoding="utf-8") as f:
        loaded_meta = json.load(f)
    if not isinstance(loaded_meta, list):
        raise ValueError(f"FAISS 元数据必须是列表: {mp}")
    index_total = int(getattr(loaded_index, "ntotal", -1))
    if index_total != len(loaded_meta):
        raise ValueError(
            f"FAISS 索引与元数据数量不一致: index={index_total}, meta={len(loaded_meta)}",
        )
    dim = int(getattr(loaded_index, "d", 0))
    if dim <= 0:
        raise ValueError(f"FAISS 索引维度无效: {dim}")
    _index = loaded_index
    _meta = loaded_meta
    _dim = dim
    logger.info("FAISS 索引已加载: %s 条, dim=%s", len(_meta), _dim)


def _get_model():
    global _model
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    s = get_settings()
    name = (s.icd_rag_embed_model or "Alibaba-NLP/gte-multilingual-base").strip()
    device = (s.icd_rag_device or "").strip() or None
    logger.info("加载嵌入模型: %s", name)
    st_kw: Dict[str, Any] = {"trust_remote_code": True}
    _model = (
        SentenceTransformer(name, device=device, **st_kw)
        if device
        else SentenceTransformer(name, **st_kw)
    )
    return _model


def ensure_loaded() -> None:
    """懒加载索引与嵌入模型（线程安全）。"""
    global _model, _index, _meta
    with _lock:
        if _model is not None and _index is not None and _meta:
            return
        if not index_ready():
            raise FileNotFoundError(
                f"未找到 FAISS 索引或元数据: {resolved_index_path()} / {resolved_meta_path()}",
            )
        if _index is None or not _meta:
            _load_faiss_and_meta()
        if _model is None:
            _get_model()


def embed_texts(texts: List[str]) -> np.ndarray:
    ensure_loaded()
    assert _model is not None
    vecs = _model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if _dim > 0 and int(arr.shape[1]) != _dim:
        raise ValueError(
            f"嵌入模型与 FAISS 索引维度不一致: embedding={arr.shape[1]}, index={_dim}",
        )
    return arr


def search_single_query(
    query: str,
    *,
    top_k: int,
    min_similarity: float,
) -> List[Dict[str, Any]]:
    """单条查询：向量化 → FAISS Top-K → 阈值过滤 → 按相似度降序。"""
    q = (query or "").strip()
    if not q:
        return []
    return search_weighted_queries([(q, 1.0)], top_k=top_k, min_similarity=min_similarity)


def search_weighted_queries(
    weighted_queries: List[Tuple[str, float]],
    *,
    top_k: int,
    min_similarity: float,
) -> List[Dict[str, Any]]:
    """批量向量化全部查询；每查询 Top-K；同 code 保留最高余弦相似度。"""
    import faiss  # noqa: PLC0415

    if not weighted_queries:
        return []
    ensure_loaded()
    assert _index is not None and _meta

    deduped: list[tuple[str, float]] = []
    seen_queries: set[str] = set()
    for q_raw, weight in weighted_queries:
        q = (q_raw or "").strip()
        if len(q) < 2 or weight <= 0:
            continue
        key = q.casefold()
        if key in seen_queries:
            continue
        seen_queries.add(key)
        deduped.append((q, float(weight)))
    if not deduped:
        return []

    queries = [item[0] for item in deduped]
    qv = embed_texts(queries)
    faiss.normalize_L2(qv)
    sims, idxs = _index.search(qv, max(1, int(top_k)))
    code_best: Dict[str, Dict[str, Any]] = {}

    for query_index, (q, weight) in enumerate(deduped):
        for sim, idx in zip(sims[query_index].tolist(), idxs[query_index].tolist()):
            if idx < 0 or idx >= len(_meta):
                continue
            sim_f = float(sim)
            if sim_f < min_similarity:
                continue
            row = _meta[idx]
            code = str(row.get("code") or "").strip()
            if not code:
                continue
            name = str(row.get("name") or "")
            desc = str(row.get("description") or row.get("semantic_text") or "")
            prev = code_best.get(code)
            payload = {
                "entity": q[:200],
                "code": code,
                "name": name,
                "score": round(max(-1.0, min(1.0, sim_f)), 6),
                "match_query": q[:500],
                "match_weight": 1.0,
                "match_reason": f"向量检索(余弦相似度≈{sim_f:.3f})"[:320],
                "hit_paths": 1,
                "rag_similarity": round(sim_f, 6),
                "rag_description": desc[:500],
                "all_match_queries": [q],
                "_similarity": sim_f,
            }
            if prev is None:
                code_best[code] = payload
                continue
            all_queries = list(prev.get("all_match_queries") or [])
            if q not in all_queries:
                all_queries.append(q)
            if sim_f > float(prev.get("_similarity", -1.0)):
                payload["all_match_queries"] = all_queries
                payload["hit_paths"] = int(prev.get("hit_paths", 1)) + 1
                code_best[code] = payload
            else:
                prev["all_match_queries"] = all_queries
                prev["hit_paths"] = int(prev.get("hit_paths", 1)) + 1

    out = list(code_best.values())
    out.sort(key=lambda x: (-float(x.get("_similarity", -1.0)), str(x.get("code") or "")))
    for x in out:
        x.pop("_similarity", None)
    return out


def smoke_test_embed() -> Tuple[int, int]:
    """返回 (向量维度, 索引条数)；用于脚本自检。"""
    ensure_loaded()
    v = embed_texts(["测试"])
    return int(v.shape[1]), len(_meta)
