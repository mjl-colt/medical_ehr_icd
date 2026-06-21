"""基于实体与病历结构的加权 ICD 检索查询构造；可选 FAISS RAG（输入仅知识卡，输出 ICD 候选，与 CSV 合并）。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Tuple

from app.core.logger import get_logger
from app.services import icd_catalog
from app.services.icd_rag_prepare import strip_markdown_to_plain

logger = get_logger("icd_retrieval")

# (实体 source|section, 乘数)
_WEIGHT_HINTS: List[Tuple[str, float]] = [
    ("rule_diagnosis", 2.2),
    ("rule_chief", 1.85),
    ("rule_history", 1.35),
    ("rule_past", 1.25),
    ("rule_aux", 1.15),
    ("rule_pe", 1.1),
    ("rule_tx", 1.05),
    ("rule_abbrev", 1.3),
    ("hf", 1.2),
    ("llm", 1.0),
    ("merged", 1.0),
]


def _source_multiplier(source: str | None, section: str | None, etype: str | None) -> float:
    s = (source or "").lower()
    sec = (section or "").lower()
    base = 1.0
    for prefix, w in _WEIGHT_HINTS:
        if s.startswith(prefix) or s == prefix:
            base = max(base, w)
    if sec == "diagnosis":
        base = max(base, 2.0)
    if sec == "chief":
        base = max(base, 1.75)
    if etype == "disease":
        base *= 1.12
    elif etype == "symptom":
        base *= 1.05
    return base


def build_weighted_queries(state: Mapping[str, Any]) -> List[Tuple[str, float]]:
    ehr = state.get("ehr_text") or ""
    weighted: List[Tuple[str, float]] = []

    # 全文上下文（较低权）
    chunk = ehr[:1600].strip()
    if chunk:
        weighted.append((chunk, 0.55))

    # 病历标题块加权（主诉、诊断行）
    for label, mult in [
        ("主诉", 1.9),
        ("初步诊断", 2.1),
        ("诊断", 1.7),
        ("现病史", 1.25),
    ]:
        for m in re.finditer(rf"{label}[：:]\s*([^\n\r]{{2,240}})", ehr):
            weighted.append((m.group(1).strip(), mult))

    normalized = state.get("normalized") or []
    for n in normalized:
        raw = str(n.get("raw") or "").strip()
        norm = str(n.get("normalized") or "").strip()
        src = str(n.get("source") or "")
        sec = str(n.get("section") or "")
        etype = str(n.get("type") or "")
        m = _source_multiplier(src, sec, etype)
        if norm:
            weighted.append((norm, m))
        if raw and raw != norm:
            weighted.append((raw, m * 0.92))

    # 去重查询串（保留较高权重）
    best: Dict[str, float] = {}
    for q, w in weighted:
        qn = q.strip()
        if len(qn) < 2:
            continue
        key = qn[:500]
        prev = best.get(key, 0.0)
        if w > prev:
            best[key] = w

    merged_list = sorted(best.items(), key=lambda x: -x[1])
    return [(q, w) for q, w in merged_list[:18]]


def build_rag_queries_from_knowledge_cards(
    state: Mapping[str, Any],
    max_queries: int,
) -> List[Tuple[str, float]]:
    """
    RAG 子系统输入：**仅知识卡**。
    每条查询 = 实体名（若有）+ 知识卡正文（Markdown 转纯文本），供向量化后在 FAISS 中检索 ICD 候选。
    输出候选由 `icd_rag_engine.search_weighted_queries` 产生，再与 CSV 路径结果在 `retrieve_candidates` 中合并。
    """
    cards = state.get("knowledge_cards") or {}
    out: List[Tuple[str, float]] = []
    for entity, md in cards.items():
        ent = str(entity or "").strip()
        plain = strip_markdown_to_plain(str(md or ""))
        if ent and plain:
            q = f"{ent} {plain}".strip()
        elif plain:
            q = plain
        else:
            q = ent
        if len(q.strip()) < 4:
            continue
        # 单卡一条查询；权重 1.0（卡片间平等，由向量相似度区分）
        out.append((q[:2000], 1.0))
    return out[: max(1, max_queries)]


def merge_icd_candidate_sources(
    csv_hits: List[Dict[str, Any]],
    rag_hits: List[Dict[str, Any]],
    *,
    max_total: int,
    merge_min_score: float,
) -> List[Dict[str, Any]]:
    """按 code 去重，保留较高 score，过滤极低分，按 score 降序截断。"""
    best: Dict[str, Dict[str, Any]] = {}

    def ingest(items: List[Dict[str, Any]], tag: str) -> None:
        for item in items:
            code = str(item.get("code", "")).strip()
            if not code:
                continue
            try:
                sc = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                sc = 0.0
            cur = best.get(code)
            row = {**item, "retrieval_source": tag}
            if cur is None or sc > float(cur.get("score", 0.0)):
                best[code] = row

    ingest(csv_hits, "csv")
    ingest(rag_hits, "rag")

    merged = [x for x in best.values() if float(x.get("score", 0.0)) >= merge_min_score]
    merged.sort(key=lambda x: -float(x.get("score", 0.0)))
    return merged[:max_total]


def retrieve_candidates(state: Mapping[str, Any], max_total: int = 12) -> List[Dict[str, Any]]:
    from app.core.config import get_settings

    s = get_settings()
    cap = icd_catalog.cap_candidate_total(max_total)
    wq = build_weighted_queries(state)
    if not wq:
        csv_out = icd_catalog.search_icd([state["ehr_text"][:1200]], max_total=cap)
    else:
        csv_out = icd_catalog.search_icd_weighted(wq, max_total=cap)

    if not getattr(s, "icd_rag_enabled", False):
        return csv_out

    try:
        from app.services import icd_rag_engine
    except ImportError:
        logger.warning("ICD RAG 已启用但未安装 faiss/sentence-transformers，仅使用 CSV 检索")
        return csv_out

    if not icd_rag_engine.index_ready():
        logger.warning("ICD RAG 已启用但未找到 FAISS 索引，运行 scripts 生成后重试；当前仅 CSV 检索")
        return csv_out

    try:
        rag_wq = build_rag_queries_from_knowledge_cards(
            state,
            int(getattr(s, "icd_rag_max_weighted_queries", 22)),
        )
        if not rag_wq:
            logger.info("ICD RAG 已启用但当前无有效知识卡文本，跳过向量检索，仅输出 CSV 候选")
            return csv_out
        rag_out = icd_rag_engine.search_weighted_queries(
            rag_wq,
            top_k=int(getattr(s, "icd_rag_top_k", 12)),
            min_similarity=float(getattr(s, "icd_rag_min_similarity", 0.30)),
        )
        for r in rag_out:
            r["rag_input_kind"] = "knowledge_card"
            mr = str(r.get("match_reason") or "")
            if mr and not mr.startswith("知识卡"):
                r["match_reason"] = f"知识卡→{mr}"[:320]
    except Exception as exc:  # noqa: BLE001
        logger.warning("ICD RAG 检索失败，回退为仅 CSV：%s", exc)
        return csv_out

    merge_floor = float(getattr(s, "icd_rag_merge_min_score", 0.12))
    return merge_icd_candidate_sources(
        csv_out,
        rag_out,
        max_total=cap,
        merge_min_score=merge_floor,
    )
