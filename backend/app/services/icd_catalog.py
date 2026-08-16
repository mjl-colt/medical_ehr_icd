from __future__ import annotations

import csv
import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

# backend/（含 app/、与 uvicorn 工作目录无关的解析锚点）
_BACKEND_ROOT = Path(__file__).resolve().parents[2]


def icd_csv_path() -> Path:
    from app.core.config import get_settings

    custom = get_settings().icd_data_file.strip()
    if custom:
        p = Path(custom)
        if not p.is_absolute():
            p = _BACKEND_ROOT / p
        return p
    full = _BACKEND_ROOT / "app" / "data" / "icd10.csv"
    sample = _BACKEND_ROOT / "app" / "data" / "icd10_sample.csv"
    return full if full.exists() else sample


def _normalize_icd_csv_row(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """兼容英文表头与国家临床版常见中文表头。"""
    code = (
        str(r.get("code") or r.get("疾病诊断编码") or r.get("诊断编码") or "")
        .strip()
        .strip("\ufeff")
    )
    if not code:
        return None
    name = str(r.get("name") or r.get("疾病名称") or r.get("诊断名称") or "").strip()
    synonyms = str(
        r.get("synonyms") or r.get("同义词") or r.get("别名") or "",
    ).strip()
    chapter = str(r.get("chapter") or r.get("章节") or r.get("章") or "").strip()
    return {
        "code": code,
        "name": name,
        "synonyms": synonyms,
        "chapter": chapter,
    }


@lru_cache(maxsize=8)
def load_icd_rows(path_key: str) -> Tuple[Dict[str, Any], ...]:
    rows: List[Dict[str, Any]] = []
    path = Path(path_key)
    if not path.exists():
        return tuple(rows)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            norm = _normalize_icd_csv_row(r)
            if norm:
                rows.append(norm)
    return tuple(rows)


def active_rows() -> Tuple[Dict[str, Any], ...]:
    return load_icd_rows(str(icd_csv_path().resolve()))


def all_valid_codes() -> Set[str]:
    return {r["code"] for r in active_rows() if r.get("code")}


_TOKENIZER_VERSION = "jieba-precise-hmm0+whole+cjk23-v1"
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_ASCII_RE = re.compile(r"[a-z0-9]+(?:[._+/-][a-z0-9]+)*")


def _normalize_search_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or "")).lower().strip()
    return re.sub(r"\s+", " ", normalized)


@lru_cache(maxsize=1)
def _jieba_module() -> Any:
    try:
        import jieba  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - dependency error is environment-specific
        raise RuntimeError(
            "ICD BM25 检索需要 jieba；请执行 pip install jieba==0.42.1",
        ) from exc
    return jieba


@lru_cache(maxsize=100_000)
def _bm25_tokens(text: str, tokenizer_version: str = _TOKENIZER_VERSION) -> Tuple[str, ...]:
    """对查询和疾病名称执行完全相同、可复现的中文切词。

    jieba 提供词级信号，字符二元/三元组覆盖医学未登录词，完整短语 token
    让疾病名称的精确匹配稳定排在近似名称之前。token 前缀可避免不同粒度意外碰撞。
    """

    del tokenizer_version  # 进入 cache key；修改算法时同步提升版本常量。
    normalized = _normalize_search_text(text)
    if not normalized:
        return tuple()

    tokens: list[str] = [f"whole:{normalized}"]
    jieba = _jieba_module()
    for part in jieba.cut(normalized, cut_all=False, HMM=False):
        item = part.strip()
        if item and (_CJK_RE.search(item) or _ASCII_RE.search(item)):
            tokens.append(f"word:{item}")

    for segment in _CJK_RE.findall(normalized):
        if len(segment) == 1:
            tokens.append(f"c1:{segment}")
            continue
        for width in (2, 3):
            if len(segment) < width:
                continue
            tokens.extend(
                f"c{width}:{segment[index:index + width]}"
                for index in range(len(segment) - width + 1)
            )

    for ascii_part in _ASCII_RE.findall(normalized):
        tokens.append(f"ascii:{ascii_part}")

    # BM25 query term frequency should describe the text, not duplicate signals
    # emitted by overlapping tokenization paths.
    return tuple(dict.fromkeys(tokens))


@dataclass(frozen=True)
class _BM25CatalogIndex:
    rows: Tuple[Dict[str, Any], ...]
    bm25: Any
    normalized_names: Tuple[str, ...]
    exact_name_indices: Mapping[str, Tuple[int, ...]]


def _read_icd_rows_uncached(path: Path) -> Tuple[Dict[str, Any], ...]:
    rows: list[Dict[str, Any]] = []
    if not path.exists():
        return tuple()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for raw_row in csv.DictReader(stream):
            row = _normalize_icd_csv_row(raw_row)
            if row:
                rows.append(row)
    return tuple(rows)


@lru_cache(maxsize=16)
def _load_bm25_index(
    path_key: str,
    mtime_ns: int,
    size: int,
    k1: float,
    b: float,
    tokenizer_version: str,
) -> _BM25CatalogIndex:
    # mtime/size/tokenizer parameters intentionally participate in the cache key.
    del mtime_ns, size
    try:
        from rank_bm25 import BM25Okapi  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - dependency error is environment-specific
        raise RuntimeError(
            "ICD BM25 检索需要 rank-bm25；请执行 pip install rank-bm25==0.2.2",
        ) from exc

    rows = _read_icd_rows_uncached(Path(path_key))
    names = tuple(_normalize_search_text(str(row.get("name") or "")) for row in rows)
    corpus = [list(_bm25_tokens(name, tokenizer_version)) for name in names]
    bm25 = BM25Okapi(corpus, k1=float(k1), b=float(b)) if any(corpus) else None

    exact: Dict[str, list[int]] = {}
    for index, name in enumerate(names):
        if name:
            exact.setdefault(name, []).append(index)
    return _BM25CatalogIndex(
        rows=rows,
        bm25=bm25,
        normalized_names=names,
        exact_name_indices={key: tuple(values) for key, values in exact.items()},
    )


def _active_bm25_index(*, k1: float, b: float) -> _BM25CatalogIndex:
    path = icd_csv_path().resolve()
    if not path.exists():
        return _BM25CatalogIndex(tuple(), None, tuple(), {})
    stat = path.stat()
    return _load_bm25_index(
        str(path),
        int(stat.st_mtime_ns),
        int(stat.st_size),
        float(k1),
        float(b),
        _TOKENIZER_VERSION,
    )


@dataclass(frozen=True)
class _QueryVariant:
    text: str
    weight: float
    kind: str
    sources: Tuple[str, ...] = tuple()


@dataclass(frozen=True)
class _EntityQueryGroup:
    entity: str
    entity_type: str
    type_weight: float
    variants: Tuple[_QueryVariant, ...]


def _variant_hits(
    index: _BM25CatalogIndex,
    variant: _QueryVariant,
    *,
    per_variant_cap: int,
    min_bm25_score: float,
    min_relative_score: float,
) -> list[Dict[str, Any]]:
    query = _normalize_search_text(variant.text)
    tokens = list(_bm25_tokens(query))
    if not query or not tokens:
        return []

    exact_indices = set(index.exact_name_indices.get(query, ()))
    if index.bm25 is None:
        if not exact_indices:
            return []
        raw_scores = [0.0] * len(index.rows)
        top_score = 0.0
    else:
        raw_scores = [float(value) for value in index.bm25.get_scores(tokens)]
        positive_scores = [score for score in raw_scores if math.isfinite(score) and score > 0.0]
        top_score = max(positive_scores) if positive_scores else 0.0

    eligible: list[tuple[int, float, float, bool]] = []
    for row_index, raw_score in enumerate(raw_scores):
        if row_index in exact_indices:
            # 极小语料中 BM25Okapi 的 IDF 可能为0或负数；精确疾病名称
            # 仍应视为该查询的最强文本匹配。
            relative = raw_score / top_score if top_score > 0.0 and raw_score > 0.0 else 1.0
            if (min_bm25_score > 0.0 and raw_score < min_bm25_score) or (
                min_relative_score > 0.0 and relative < min_relative_score
            ):
                continue
            eligible.append((row_index, raw_score, relative, True))
            continue
        if not math.isfinite(raw_score) or raw_score <= 0.0:
            continue
        relative = raw_score / top_score if top_score > 0.0 else 0.0
        if raw_score < min_bm25_score or relative < min_relative_score:
            continue
        eligible.append((row_index, raw_score, relative, False))

    # Exact same-name codes are deliberately kept together even when their count
    # exceeds the ordinary per-variant cap; lexical BM25 cannot distinguish them.
    exact_hits = [item for item in eligible if item[3]]
    other_hits = [item for item in eligible if not item[3]]
    other_hits.sort(key=lambda item: (-item[1], item[0]))
    remaining = max(0, int(per_variant_cap) - len(exact_hits))
    selected = exact_hits + other_hits[:remaining]

    return [
        {
            "row_index": row_index,
            "raw_score": raw_score,
            "relative_score": relative,
            "exact": exact,
            "rank": 1 if exact else index + 1,
        }
        for index, (row_index, raw_score, relative, exact) in enumerate(selected)
    ]


def _search_entity_groups(
    groups: Sequence[_EntityQueryGroup],
    *,
    max_total: int,
    per_variant_cap: int,
    min_bm25_score: float,
    min_relative_score: float,
    entity_rrf_k: int,
    k1: float,
    b: float,
) -> List[Dict[str, Any]]:
    # V4 不使用全局候选池上限；max_total 仅保留为历史调用兼容参数。
    _ = max_total, entity_rrf_k
    if not groups:
        return []
    index = _active_bm25_index(k1=k1, b=b)
    if not index.rows:
        return []
    candidates: Dict[str, Dict[str, Any]] = {}

    for group in groups:
        if group.type_weight <= 0.0 or not group.variants:
            continue
        for variant in group.variants:
            if variant.weight <= 0.0:
                continue
            hits = _variant_hits(
                index,
                variant,
                per_variant_cap=max(1, int(per_variant_cap)),
                min_bm25_score=max(0.0, float(min_bm25_score)),
                min_relative_score=max(0.0, min(1.0, float(min_relative_score))),
            )
            for hit in hits:
                row = index.rows[int(hit["row_index"])]
                code = str(row.get("code") or "").strip()
                if not code:
                    continue
                sources = list(variant.sources or (variant.kind,))
                trace = {
                    "query": variant.text,
                    "kind": variant.kind,
                    "sources": sources,
                    "rank": int(hit["rank"]),
                    "raw_score": float(hit["raw_score"]),
                    "relative_score": float(hit["relative_score"]),
                    "exact": bool(hit["exact"]),
                }
                current = candidates.get(code)
                if current is None:
                    candidates[code] = {
                        "row": row,
                        "best": trace,
                        "traces": [trace],
                        "entity": group.entity,
                        "entity_type": group.entity_type,
                    }
                else:
                    current["traces"].append(trace)
                    best = current["best"]
                    trace_key = (
                        float(trace["relative_score"]),
                        bool(trace["exact"]),
                        float(trace["raw_score"]),
                    )
                    best_key = (
                        float(best["relative_score"]),
                        bool(best["exact"]),
                        float(best["raw_score"]),
                    )
                    if trace_key > best_key:
                        current["best"] = trace
                        current["entity"] = group.entity
                        current["entity_type"] = group.entity_type

    if not candidates:
        return []

    ranked = sorted(
        candidates.values(),
        key=lambda item: (
            -float(item["best"]["relative_score"]),
            -int(bool(item["best"]["exact"])),
            -float(item["best"]["raw_score"]),
            str(item["row"].get("code") or ""),
        ),
    )
    output: list[Dict[str, Any]] = []
    for item in ranked:
        row = item["row"]
        best = item["best"]
        display_score = max(0.0, min(1.0, float(best["relative_score"])))
        query = str(best["query"])
        all_queries = list(dict.fromkeys(str(trace["query"]) for trace in item["traces"]))
        all_sources = list(
            dict.fromkeys(
                source
                for trace in item["traces"]
                for source in trace.get("sources") or [trace["kind"]]
            ),
        )
        reason = (
            f"BM25疾病名称匹配（{best['kind']}，原始分={float(best['raw_score']):.4f}，"
            f"相对分={float(best['relative_score']):.4f}，{len(all_queries)}条查询命中）"
        )
        output.append(
            {
                "entity": str(item["entity"])[:200],
                "code": str(row.get("code") or ""),
                "name": str(row.get("name") or ""),
                "score": round(display_score, 6),
                "bm25_raw_score": round(float(best["raw_score"]), 6),
                "bm25_relative_score": round(float(best["relative_score"]), 6),
                "match_query": query[:500],
                "match_query_source": str(best["kind"]),
                "all_match_queries": all_queries,
                "all_match_sources": all_sources,
                "match_weight": 1.0,
                "match_reason": reason[:320],
                "hit_paths": len(item["traces"]),
                "retrieval_source": "csv",
            },
        )
    return output


def search_icd_entities(
    entities: Sequence[Mapping[str, Any]],
    *,
    max_total: int = 24,
    per_entity_cap: int = 14,
    min_bm25_score: float = 0.0,
    min_relative_score: float = 0.0,
    raw_weight: float = 0.9,
    dis_weight: float = 1.3,
    sym_weight: float = 1.0,
    entity_rrf_k: int = 60,
    k1: float = 1.5,
    b: float = 0.5,
) -> List[Dict[str, Any]]:
    """使用 raw/normalized 医学实体在 ICD 疾病名称语料上执行 BM25。

    只接受疾病和症状实体。标准词与原词在实体内以 max-RRF 融合，不会因
    同一概念的两种写法重复加分；不同实体再按类型权重累积。
    """

    groups_by_concept: dict[str, _EntityQueryGroup] = {}
    for entity in entities:
        entity_type = str(entity.get("type") or "").strip().lower()
        if entity_type in {"dis", "disease"}:
            type_weight = float(dis_weight)
            canonical_type = "dis"
        elif entity_type in {"sym", "symptom"}:
            type_weight = float(sym_weight)
            canonical_type = "sym"
        else:
            continue

        raw = _normalize_search_text(str(entity.get("raw") or ""))
        normalized = _normalize_search_text(str(entity.get("normalized") or ""))
        if not normalized and not raw:
            continue
        concept_key = normalized or raw
        existing = groups_by_concept.get(concept_key)
        variants = list(existing.variants) if existing is not None else []
        if normalized and not any(
            variant.text == normalized and variant.kind == "normalized" for variant in variants
        ):
            variants.append(_QueryVariant(normalized, 1.0, "normalized"))
        if (
            raw
            and raw != normalized
            and float(raw_weight) > 0.0
            and not any(variant.text == raw and variant.kind == "raw" for variant in variants)
        ):
            variants.append(_QueryVariant(raw, float(raw_weight), "raw"))
        if not variants:
            continue
        if existing is None:
            groups_by_concept[concept_key] = _EntityQueryGroup(
                entity=normalized or raw,
                entity_type=canonical_type,
                type_weight=type_weight,
                variants=tuple(variants),
            )
        elif variants != list(existing.variants):
            groups_by_concept[concept_key] = _EntityQueryGroup(
                entity=existing.entity,
                entity_type=existing.entity_type,
                type_weight=existing.type_weight,
                variants=tuple(variants),
            )

    return _search_entity_groups(
        list(groups_by_concept.values()),
        max_total=max_total,
        per_variant_cap=per_entity_cap,
        min_bm25_score=min_bm25_score,
        min_relative_score=min_relative_score,
        entity_rrf_k=entity_rrf_k,
        k1=k1,
        b=b,
    )


def cap_candidate_total(max_total: int) -> int:
    """产品侧最终候选上限；内部召回函数不再强制压到12条。"""
    from app.core.config import get_settings

    configured = int(get_settings().icd_candidate_output_limit)
    return min(configured, max(1, int(max_total)))


def search_icd_weighted(
    weighted_queries: Sequence[Tuple[str, float] | Mapping[str, Any]],
    *,
    max_total: int = 24,
    per_query_cap: int = 14,
    query_limit: int = 18,
    hit_min_score: float = 0.008,
    supplement_min_score: float = 0.012,
    k1: float = 1.5,
    b: float = 0.5,
    min_bm25_score: Optional[float] = None,
    min_relative_score: float = 0.0,
    raw_weight: float = 0.9,
    dis_weight: float = 1.3,
    sym_weight: float = 1.0,
    entity_rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """执行 V4 BM25 查询，并兼容历史 tuple/实体调用形态。

    ``query_limit`` 与 ``max_total`` 仅保留签名兼容，V4 生产路径不再
    截断输入查询或源内去重后的候选。
    """

    del supplement_min_score, query_limit
    if not weighted_queries:
        return []
    floor = float(hit_min_score if min_bm25_score is None else min_bm25_score)
    items = list(weighted_queries)
    first = items[0]
    if isinstance(first, Mapping) and not (first.get("text") or first.get("query")):
        entities = [item for item in items if isinstance(item, Mapping)]
        return search_icd_entities(
            entities,
            max_total=max_total,
            per_entity_cap=per_query_cap,
            min_bm25_score=floor,
            min_relative_score=min_relative_score,
            raw_weight=raw_weight,
            dis_weight=dis_weight,
            sym_weight=sym_weight,
            entity_rrf_k=entity_rrf_k,
            k1=k1,
            b=b,
        )

    groups_by_text: dict[str, _EntityQueryGroup] = {}
    for item in items:
        if isinstance(item, Mapping):
            text = _normalize_search_text(str(item.get("text") or item.get("query") or ""))
            try:
                weight = float(item.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            source = str(item.get("source") or "query").strip() or "query"
            raw_sources = item.get("sources") or [source]
            sources = tuple(
                dict.fromkeys(
                    str(value).strip()
                    for value in raw_sources
                    if str(value).strip()
                ),
            )
            raw_entities = item.get("entities") or []
            entity = next((str(value).strip() for value in raw_entities if str(value).strip()), text)
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            text = _normalize_search_text(str(item[0] or ""))
            try:
                weight = float(item[1])
            except (TypeError, ValueError):
                continue
            source = "query"
            sources = (source,)
            entity = text
        else:
            continue
        if text and weight > 0.0:
            existing = groups_by_text.get(text)
            merged_sources = sources
            if existing is not None:
                merged_sources = tuple(dict.fromkeys((*existing.variants[0].sources, *sources)))
            groups_by_text[text] = _EntityQueryGroup(
                entity=entity,
                entity_type="query",
                type_weight=1.0,
                variants=(_QueryVariant(text, 1.0, source, merged_sources),),
            )
    return _search_entity_groups(
        list(groups_by_text.values()),
        max_total=max_total,
        per_variant_cap=per_query_cap,
        min_bm25_score=floor,
        min_relative_score=min_relative_score,
        entity_rrf_k=entity_rrf_k,
        k1=k1,
        b=b,
    )


def search_icd(queries: List[str], max_total: int = 20) -> List[Dict[str, Any]]:
    uniq = [q.strip() for q in queries if q and str(q).strip()]
    if not uniq:
        return []
    return search_icd_weighted([(q, 1.0) for q in uniq[:12]], max_total=max_total)
