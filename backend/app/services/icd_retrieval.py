"""基于医学实体的 ICD 文本检索；可选知识卡 FAISS 检索与分组 LLM 粗排。"""
from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Dict, List, Mapping, Tuple

from app.core.config import get_settings
from app.core.logger import get_logger
from app.services import icd_catalog
from app.services.ablation_metrics import get_recorder

logger = get_logger("icd_retrieval")

# 候选数超过此阈值才触发LLM粗排分组
COARSE_RANK_THRESHOLD = 10

_ENTITY_TYPE_ALIASES = {
    "dis": "dis",
    "disease": "dis",
    "sym": "sym",
    "symptom": "sym",
}


def _prepare_csv_entities(
    entities: List[Dict[str, Any]],
    query_limit: int,
) -> List[Dict[str, Any]]:
    """按标准化概念去重并截断，完整保留每个选中概念的首个实体映射。"""
    if int(query_limit) <= 0:
        return []
    selected: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in entities:
        if not isinstance(item, Mapping):
            continue
        entity_type = _ENTITY_TYPE_ALIASES.get(str(item.get("type") or "").strip().lower())
        if entity_type is None:
            continue
        normalized = str(item.get("normalized") or "").strip()
        raw = str(item.get("raw") or "").strip()
        concept = normalized or raw
        if not concept or concept in seen:
            continue
        seen.add(concept)
        selected.append(dict(item))
        if len(selected) >= int(query_limit):
            break
    return selected


def _allowed_icd_entity_keys(state: Mapping[str, Any]) -> set[str]:
    """Knowledge-card retrieval fields are trusted only for dis/sym normalized entities."""
    keys: set[str] = set()
    for item in state.get("normalized") or []:
        if not isinstance(item, Mapping):
            continue
        entity_type = _ENTITY_TYPE_ALIASES.get(str(item.get("type") or "").strip().lower())
        if entity_type is None:
            continue
        key = str(item.get("normalized") or item.get("raw") or "").strip()
        if key:
            keys.add(key)
    return keys


def _query_text(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def _is_kept_entity(item: Mapping[str, Any]) -> bool:
    value = item.get("keep", True)
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "否"}
    return bool(value)


def _append_query_spec(
    rows: List[Dict[str, Any]],
    by_key: Dict[str, Dict[str, Any]],
    *,
    text: Any,
    source: str,
    entity: str = "",
) -> None:
    query = _query_text(text)
    if not query:
        return
    key = query.casefold()
    existing = by_key.get(key)
    if existing is None:
        existing = {
            "text": query,
            "weight": 1.0,
            "source": source,
            "sources": [source],
            "entities": [entity] if entity else [],
        }
        by_key[key] = existing
        rows.append(existing)
        return
    if source not in existing["sources"]:
        existing["sources"].append(source)
    if entity and entity not in existing["entities"]:
        existing["entities"].append(entity)


def _iter_query_texts(value: Any) -> List[str]:
    if isinstance(value, str):
        text = _query_text(value)
        return [text] if text else []
    if isinstance(value, Mapping):
        out: List[str] = []
        for item in value.values():
            out.extend(_iter_query_texts(item))
        return out
    if isinstance(value, tuple) and value:
        text = _query_text(value[0])
        return [text] if text else []
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(_iter_query_texts(item))
        return out
    return []


def build_csv_query_specs(state: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """构造 V4 CSV 查询：normalized、知识增强关键词、完整 EHR；无数量截断。"""
    rows: List[Dict[str, Any]] = []
    by_key: Dict[str, Dict[str, Any]] = {}
    allowed_entities: set[str] = set()

    for item in state.get("normalized") or []:
        if not isinstance(item, Mapping) or not _is_kept_entity(item):
            continue
        entity_type = _ENTITY_TYPE_ALIASES.get(str(item.get("type") or "").strip().lower())
        if entity_type is None:
            continue
        normalized = _query_text(item.get("normalized"))
        if not normalized:
            continue
        allowed_entities.add(normalized)
        _append_query_spec(
            rows,
            by_key,
            text=normalized,
            source="normalized",
            entity=normalized,
        )

    card_queries = state.get("knowledge_card_keyword_queries") or {}
    if isinstance(card_queries, Mapping):
        for entity, value in card_queries.items():
            entity_key = _query_text(entity)
            if entity_key not in allowed_entities:
                continue
            for query in _iter_query_texts(value):
                _append_query_spec(
                    rows,
                    by_key,
                    text=query,
                    source="keyword",
                    entity=entity_key,
                )

    _append_query_spec(
        rows,
        by_key,
        text=state.get("ehr_text"),
        source="ehr",
    )
    return rows


def build_rag_query_specs(state: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """构造 V4 FAISS 查询：全部 semantic_query 去重后保留，不设条数上限。"""
    allowed = _allowed_icd_entity_keys(state)
    rows: List[Dict[str, Any]] = []
    by_key: Dict[str, Dict[str, Any]] = {}
    semantic_queries = state.get("knowledge_card_semantic_queries") or {}
    if not isinstance(semantic_queries, Mapping):
        return rows
    for entity, value in semantic_queries.items():
        entity_key = _query_text(entity)
        if entity_key not in allowed:
            continue
        _append_query_spec(
            rows,
            by_key,
            text=value,
            source="semantic",
            entity=entity_key,
        )
    return rows


async def _run_sync_in_thread(function, *args):
    if hasattr(asyncio, "to_thread"):
        return await asyncio.to_thread(function, *args)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, function, *args)


def build_entity_queries(
    normalized: List[Dict[str, Any]],
    *,
    dis_weight: float,
    sym_weight: float,
    raw_weight: float,
) -> List[Tuple[str, float]]:
    """Build BM25 queries from normalized entities only; raw EHR text is not used."""
    weighted: List[Tuple[str, float]] = []
    type_weights = {"dis": float(dis_weight), "sym": float(sym_weight)}

    for item in normalized:
        if not isinstance(item, Mapping):
            continue
        entity_type = _ENTITY_TYPE_ALIASES.get(str(item.get("type") or "").strip().lower())
        if entity_type is None:
            continue
        base_weight = type_weights[entity_type]
        normalized_text = str(item.get("normalized") or "").strip()
        if normalized_text:
            weighted.append((normalized_text, base_weight))

    _ = raw_weight
    return weighted


def _iter_card_query_rows(value: Any) -> List[Tuple[str, float]]:
    rows: List[Tuple[str, float]] = []
    if isinstance(value, Mapping):
        for item in value.values():
            rows.extend(_iter_card_query_rows(item))
        return rows
    if isinstance(value, list):
        for item in value:
            rows.extend(_iter_card_query_rows(item))
        return rows
    if isinstance(value, tuple) and len(value) >= 2:
        query = str(value[0] or "").strip()
        try:
            weight = float(value[1])
        except (TypeError, ValueError):
            weight = 1.0
        if query:
            rows.append((query, weight))
        return rows
    return rows


def build_card_bm25_queries(state: Mapping[str, Any]) -> List[Tuple[str, float]]:
    allowed = _allowed_icd_entity_keys(state)
    if not allowed:
        return []
    card_queries = state.get("knowledge_card_keyword_queries") or {}
    if not isinstance(card_queries, Mapping):
        return []
    filtered = {
        str(entity or "").strip(): value
        for entity, value in card_queries.items()
        if str(entity or "").strip() in allowed
    }
    return _iter_card_query_rows(filtered)


def _dedupe_weighted_queries(
    queries: List[Tuple[str, float]],
    *,
    max_queries: int,
) -> List[Tuple[str, float]]:
    best: Dict[str, Tuple[str, float]] = {}
    for query, weight in queries:
        q = " ".join(str(query or "").split()).strip()
        if len(q) < 2:
            continue
        try:
            w = float(weight)
        except (TypeError, ValueError):
            continue
        if w <= 0.0:
            continue
        key = q.casefold()[:500]
        prev = best.get(key)
        if prev is None or w > prev[1]:
            best[key] = (q[:500], w)
    rows = list(best.values())
    rows.sort(key=lambda item: -item[1])
    return rows[: max(0, int(max_queries))]


def build_weighted_queries(
    state: Mapping[str, Any],
    max_queries: int = 18,
) -> List[Tuple[str, float]]:
    # 兼容旧 trace/测试接口；V4 明确忽略历史 max_queries 上限。
    _ = max_queries
    return [(str(row["text"]), 1.0) for row in build_csv_query_specs(state)]


def build_rag_queries_from_knowledge_cards(
    state: Mapping[str, Any],
    max_queries: int | None = None,
) -> List[Tuple[str, float]]:
    """
    RAG queries come only from structured knowledge-card semantic_query values.
    keyword_queries / modifier_queries go to BM25; markdown and avoid_terms are not retrieval queries.
    """
    _ = max_queries
    return [(str(row["text"]), 1.0) for row in build_rag_query_specs(state)]

def merge_icd_candidate_sources(
    csv_hits: List[Dict[str, Any]],
    rag_hits: List[Dict[str, Any]],
    *,
    max_total: int,
    merge_min_score: float,
    csv_weight: float = 1.0,
    rag_weight: float = 1.0,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """用加权 RRF 融合 CSV BM25 与 RAG 排名，并按 code 去重。

    两路检索分数不在同一量纲，融合只使用各自输入列表中的名次。原始
    ``score`` 仅作为审计信息保留；兼容参数 ``merge_min_score`` 不再用于
    跨源过滤，避免用余弦阈值误删低原始分的 BM25 命中。
    """

    def finite_nonnegative(value: Any, default: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        if not -float("inf") < parsed < float("inf"):
            return default
        return max(0.0, parsed)

    csv_w = finite_nonnegative(csv_weight, 1.0)
    rag_w = finite_nonnegative(rag_weight, 1.0)
    try:
        k = max(0, int(rrf_k))
    except (TypeError, ValueError):
        k = 60

    # 参数保留以兼容已有调用；RRF 不能用异构的源内原始分数做统一门槛。
    _ = merge_min_score
    fused: Dict[str, Dict[str, Any]] = {}
    first_seen = 0

    def ingest(items: List[Dict[str, Any]], tag: str, weight: float) -> None:
        nonlocal first_seen
        seen_in_source: set[str] = set()
        for rank, item in enumerate(items, start=1):
            code = str(item.get("code", "")).strip()
            if not code or code in seen_in_source:
                continue
            seen_in_source.add(code)

            contribution = weight / float(k + rank)
            raw_score = item.get("score", 0.0)
            meta = fused.get(code)
            if meta is None:
                meta = {
                    "rrf_score": 0.0,
                    "first_seen": first_seen,
                    "primary_contribution": -1.0,
                    "primary": {},
                    "sources": [],
                }
                fused[code] = meta
                first_seen += 1

            meta["rrf_score"] += contribution
            meta["sources"].append(tag)
            meta[f"{tag}_rank"] = rank
            meta[f"{tag}_score"] = raw_score
            meta[f"{tag}_rrf_contribution"] = contribution

            # 主候选保留整行 metadata；贡献相同时按 CSV→RAG 的摄入顺序稳定决胜。
            if contribution > float(meta["primary_contribution"]):
                meta["primary"] = dict(item)
                meta["primary_contribution"] = contribution

    ingest(csv_hits, "csv", csv_w)
    ingest(rag_hits, "rag", rag_w)
    # V4 不设置融合后全局候选池；max_total 仅保留旧调用兼容。
    _ = max_total
    if not fused:
        return []

    ranked = sorted(
        fused.items(),
        key=lambda pair: (-float(pair[1]["rrf_score"]), int(pair[1]["first_seen"])),
    )
    # 使用配置权重对应的理论 Rank-1 上限，分数在不同请求/候选集合间稳定。
    theoretical_max = (csv_w + rag_w) / float(k + 1)

    output: List[Dict[str, Any]] = []
    for code, meta in ranked:
        row = dict(meta["primary"])
        row["code"] = code
        row["retrieval_source"] = "+".join(meta["sources"])
        row["score"] = round(
            min(1.0, float(meta["rrf_score"]) / theoretical_max)
            if theoretical_max > 0.0
            else 0.0,
            6,
        )
        row["rrf_score"] = float(meta["rrf_score"])
        for tag in meta["sources"]:
            row[f"{tag}_rank"] = meta[f"{tag}_rank"]
            row[f"{tag}_score"] = meta[f"{tag}_score"]
            row[f"{tag}_rrf_contribution"] = meta[f"{tag}_rrf_contribution"]
        output.append(row)
    return output


def _allocate_group_quotas(
    groups: List[List[Dict[str, Any]]],
    *,
    target_total: int,
) -> List[int]:
    if not groups:
        return []
    target = max(len(groups), min(int(target_total), sum(len(group) for group in groups)))
    quotas = [1 for _ in groups]
    remaining = target - len(groups)
    cursor = 0
    stalled = 0
    while remaining > 0:
        index = cursor % len(groups)
        cursor += 1
        if quotas[index] < len(groups[index]):
            quotas[index] += 1
            remaining -= 1
            stalled = 0
        else:
            stalled += 1
        if stalled >= len(groups):
            break
    return quotas


def plan_coarse_rank_round(
    candidates: List[Dict[str, Any]],
    *,
    threshold: int = 15,
    target_total: int = 12,
    min_output: int = 10,
    max_output: int = 15,
    max_group_size: int = 10,
) -> tuple[List[List[Dict[str, Any]]], List[int]] | None:
    """为分层粗排的一轮生成平衡分组和逐组配额。"""
    n = len(candidates)
    if n <= max(0, int(threshold)):
        return None
    group_size = max(2, int(max_group_size))
    num_groups = max(2, (n + group_size - 1) // group_size)
    ordered = sorted(candidates, key=lambda row: -float(row.get("score", 0.0)))
    groups = [group for group in _round_robin_groups(ordered, num_groups) if group]

    if len(groups) > int(max_output):
        quotas = [1 for _ in groups]
    else:
        target = max(int(min_output), int(target_total), len(groups))
        target = min(int(max_output), target, n)
        quotas = _allocate_group_quotas(groups, target_total=target)
    return groups, quotas


# ===== 分组粗排 =====

def _round_robin_groups(
    ordered: List[Dict[str, Any]],
    num_groups: int,
) -> List[List[Dict[str, Any]]]:
    groups: List[List[Dict[str, Any]]] = [[] for _ in range(num_groups)]
    for i, item in enumerate(ordered):
        groups[i % num_groups].append(item)
    return groups


def _source_round_robin_order(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for item in candidates:
        source = str(item.get("retrieval_source") or "unknown")
        buckets.setdefault(source, []).append(item)
    for values in buckets.values():
        values.sort(key=lambda x: -float(x.get("score", 0.0)))
    ordered: List[Dict[str, Any]] = []
    keys = sorted(buckets)
    while any(buckets.values()):
        for key in keys:
            if buckets[key]:
                ordered.append(buckets[key].pop(0))
    return ordered


def group_candidates_for_coarse_rank(
    candidates: List[Dict[str, Any]],
    *,
    threshold: int = 10,
    target_total: int = 10,
    min_per_group: int = 3,
    max_group_size: int = 10,
    selection_mode: str = "target",
    fixed_top_k: int = 4,
    strategy: str = "random",
    seed: int = 0,
) -> tuple[List[List[Dict[str, Any]]], int] | None:
    """按配置分组并返回 ``(groups, top_k_per_group)``。"""
    n = len(candidates)
    if n <= threshold:
        return None
    num_groups = max(2, (n + max_group_size - 1) // max_group_size)
    if selection_mode == "fixed":
        top_k = min(max_group_size, max(1, fixed_top_k))
    else:
        top_k = max(min_per_group, (target_total + num_groups - 1) // num_groups)
        top_k = min(max_group_size, top_k)

    if strategy == "random":
        ordered = list(candidates)
        random.Random(seed).shuffle(ordered)
        group_size = (n + num_groups - 1) // num_groups
        groups = [ordered[i : i + group_size] for i in range(0, n, group_size)]
    elif strategy == "sequential":
        ordered = list(candidates)
        group_size = (n + num_groups - 1) // num_groups
        groups = [ordered[i : i + group_size] for i in range(0, n, group_size)]
    elif strategy == "score_round_robin":
        ordered = sorted(candidates, key=lambda x: -float(x.get("score", 0.0)))
        groups = _round_robin_groups(ordered, num_groups)
    elif strategy == "source_round_robin":
        groups = _round_robin_groups(_source_round_robin_order(candidates), num_groups)
    else:
        raise ValueError(f"未知粗排分组策略: {strategy}")

    groups = [group for group in groups if group]
    if len(groups) < 2:
        return None
    top_k = min(top_k, min(len(group) for group in groups))
    return groups, top_k


def validate_llm_rank_result(
    llm_output: Any,
    candidates: List[Dict[str, Any]],
    *,
    top_k: int = 4,
) -> List[Dict[str, Any]]:
    """校验LLM排序输出，过滤非法code，缺失时回退为原候选topK。

    兼容 list 和 {"items": [...]} 两种格式。
    """
    if isinstance(llm_output, dict) and "items" in llm_output:
        items = llm_output.get("items") or []
    elif isinstance(llm_output, list):
        items = llm_output
    else:
        return candidates[:top_k]

    if not isinstance(items, list) or len(items) == 0:
        return candidates[:top_k]

    valid_codes = {str(c.get("code", "")).strip() for c in candidates if c.get("code")}
    if not valid_codes:
        return candidates[:top_k]

    code_map = {str(c.get("code", "")).strip(): c for c in candidates if c.get("code")}
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []

    for item in items:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code", "")).strip()
        if not code or code not in valid_codes or code in seen:
            continue
        seen.add(code)
        ref = code_map[code]
        try:
            sc = float(item.get("score", 0.5))
        except (TypeError, ValueError):
            sc = 0.5
        sc = max(0.0, min(1.0, sc))
        # LLM 只负责选择和评分；疾病描述必须以当前候选池为唯一可信来源，
        # 防止模型改写 name 或把另一个 code 的描述串入当前结果。
        validated.append(
            {
                **ref,
                "code": code,
                "name": str(ref.get("name") or code),
                "score": sc,
            },
        )

    if not validated:
        return candidates[:top_k]
    for ref in candidates:
        code = str(ref.get("code", "")).strip()
        if len(validated) >= top_k:
            break
        if code and code not in seen:
            seen.add(code)
            validated.append({**ref})
    return validated[:top_k]


def merge_group_results(
    group_results: List[List[Dict[str, Any]]],
    *,
    top_k_per_group: int = 4,
) -> List[Dict[str, Any]]:
    """合并各组粗排结果：按code去重（保留最高score），按score降序排列。"""
    best: dict[str, dict[str, Any]] = {}
    for results in group_results:
        for item in results[:top_k_per_group]:
            code = str(item.get("code", "")).strip()
            if not code:
                continue
            cur = best.get(code)
            cur_score = float(cur.get("score", -1.0)) if cur else -1.0
            new_score = float(item.get("score", 0.0))
            if cur is None or new_score > cur_score:
                best[code] = {**item}

    merged = list(best.values())
    merged.sort(key=lambda x: -float(x.get("score", 0.0)))
    return merged


def _get_rag_engine():
    from app.services import icd_rag_engine

    return icd_rag_engine


def _handle_rag_unavailable(policy: str, message: str) -> List[Dict[str, Any]]:
    if policy == "error":
        raise RuntimeError(message)
    logger.warning(message)
    return []


def _collect_avoid_terms(state: Mapping[str, Any]) -> List[str]:
    raw = state.get("knowledge_card_avoid_terms") or {}
    terms: List[str] = []
    seen: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for item in value.values():
                visit(item)
            return
        if isinstance(value, list):
            for item in value:
                visit(item)
            return
        text = str(value or "").strip()
        if not text or len(text) < 2:
            return
        key = text.casefold()
        if key in seen:
            return
        seen.add(key)
        terms.append(text[:80])

    visit(raw)
    return terms


def _apply_avoid_term_marks(
    candidates: List[Dict[str, Any]],
    state: Mapping[str, Any],
    settings: Any,
) -> List[Dict[str, Any]]:
    if not bool(getattr(settings, "icd_avoid_term_mark_enabled", True)):
        return candidates
    terms = _collect_avoid_terms(state)
    if not terms:
        return candidates
    marked: List[Dict[str, Any]] = []
    for row in candidates:
        haystack = " ".join(
            str(row.get(key) or "")
            for key in ("name", "rag_description", "match_reason")
        )
        matched = [term for term in terms if term and term in haystack]
        if matched:
            row = dict(row)
            row["avoid_term_hit"] = True
            row["avoid_terms"] = matched[:5]
        marked.append(row)
    return marked


def _search_csv_candidates(
    weighted_queries: List[Any],
    ehr: str,
    settings: Any,
    recall_cap: int,
) -> List[Dict[str, Any]]:
    # ``ehr`` 和 ``recall_cap`` 保留在固定内部签名中；V4 查询对象已包含
    # 完整 EHR，且不再使用全局召回池。
    _ = ehr, recall_cap
    if not weighted_queries:
        return []
    # 通过兼容包装器承接结构化实体；旧测试/离线调用仍可 patch 同一入口。
    rows = icd_catalog.search_icd_weighted(
        weighted_queries,
        max_total=0,
        per_query_cap=int(getattr(settings, "icd_bm25_query_top_k_v4", 12)),
        query_limit=len(weighted_queries),
        min_bm25_score=float(getattr(settings, "icd_bm25_min_score", 0.0)),
        min_relative_score=float(getattr(settings, "icd_bm25_relative_threshold_v4", 0.5)),
        raw_weight=0.0,
        dis_weight=1.0,
        sym_weight=1.0,
        entity_rrf_k=int(getattr(settings, "icd_bm25_entity_rrf_k", 60)),
        k1=float(getattr(settings, "icd_bm25_k1", 1.5)),
        b=float(getattr(settings, "icd_bm25_b", 0.5)),
    )
    # BM25 原始绝对/相对阈值已在 ``search_icd_entities`` 内独立应用；
    # 不再用旧展示分阈值二次裁剪。
    output = list(rows)
    for row in output:
        row.setdefault("retrieval_source", "csv")
    return output


async def retrieve_candidates(
    state: Mapping[str, Any],
    max_total: int = 12,
) -> List[Dict[str, Any]]:
    from app.core.config import get_settings

    s = get_settings()
    ehr = str(state.get("ehr_text") or "")
    target_total = max(1, int(max_total))
    mode = str(getattr(s, "icd_retrieval_mode_effective", "csv") or "csv").lower()
    rag_policy = str(getattr(s, "icd_rag_unavailable_policy", "fallback_csv") or "fallback_csv").lower()
    merge_floor = float(getattr(s, "icd_merge_min_score_effective", 0.12))

    csv_query_specs = build_csv_query_specs(state)
    recorder = get_recorder()
    retrieval_started = time.perf_counter()
    recorder.record("retrieval.queries", {"mode": mode, "csv_queries": list(csv_query_specs)})

    csv_out: list[dict[str, Any]] = []
    if mode in {"csv", "dual"}:
        csv_out = await _run_sync_in_thread(
            _search_csv_candidates,
            csv_query_specs,
            ehr,
            s,
            0,
        )
        recorder.record("retrieval.csv", {"candidates": list(csv_out)})

    rag_out: list[dict[str, Any]] = []
    if mode in {"rag", "dual"}:
        try:
            rag_engine = _get_rag_engine()
        except ImportError:
            message = "RAG 检索不可用：未安装 faiss/sentence-transformers"
            if mode == "rag" and rag_policy != "fallback_csv":
                return _handle_rag_unavailable(rag_policy, message)
            if rag_policy == "fallback_csv":
                logger.warning("%s，仅使用 CSV 检索", message)
            else:
                _handle_rag_unavailable(rag_policy, message)
        else:
            rag_specs = build_rag_query_specs(state)
            rag_wq = [(str(row["text"]), 1.0) for row in rag_specs]
            if not rag_engine.index_ready():
                message = "RAG 检索不可用：索引未就绪"
                if mode == "rag" and rag_policy != "fallback_csv":
                    return _handle_rag_unavailable(rag_policy, message)
                if rag_policy == "fallback_csv":
                    logger.warning("%s，仅使用 CSV 检索", message)
                else:
                    _handle_rag_unavailable(rag_policy, message)
            elif not rag_wq:
                message = "RAG 检索不可用：知识卡查询为空"
                if mode == "rag" and rag_policy != "fallback_csv":
                    return _handle_rag_unavailable(rag_policy, message)
                if rag_policy == "fallback_csv":
                    logger.warning("%s，仅使用 CSV 检索", message)
                else:
                    _handle_rag_unavailable(rag_policy, message)
            else:
                try:
                    rag_out = rag_engine.search_weighted_queries(
                        rag_wq,
                        top_k=int(getattr(s, "icd_rag_query_top_k_v4", 5)),
                        min_similarity=float(getattr(s, "icd_rag_min_similarity", 0.30)),
                    )
                    for r in rag_out:
                        r["rag_input_kind"] = "knowledge_card"
                        r.setdefault("retrieval_source", "rag")
                        mr = str(r.get("match_reason") or "")
                        if mr and not mr.startswith("知识卡"):
                            r["match_reason"] = f"知识卡→{mr}"[:320]
                except Exception as exc:  # noqa: BLE001
                    message = f"RAG 检索失败：{exc}"
                    if mode == "rag" and rag_policy != "fallback_csv":
                        return _handle_rag_unavailable(rag_policy, message)
                    if rag_policy == "fallback_csv":
                        logger.warning("%s，仅使用 CSV 检索", message)
                    else:
                        _handle_rag_unavailable(rag_policy, message)
        recorder.record("retrieval.rag", {"candidates": list(rag_out)})

    if mode == "rag" and not rag_out and rag_policy == "fallback_csv":
        csv_out = await _run_sync_in_thread(
            _search_csv_candidates,
            csv_query_specs,
            ehr,
            s,
            0,
        )
        recorder.record("retrieval.csv", {"candidates": list(csv_out), "fallback_from": "rag"})
        merged = list(csv_out)
    elif mode == "csv":
        merged = list(csv_out)
    elif mode == "rag":
        merged = list(rag_out)
    else:
        merged = merge_icd_candidate_sources(
            csv_out,
            rag_out,
            max_total=0,
            merge_min_score=merge_floor,
            csv_weight=float(getattr(s, "icd_dual_bm25_weight_v4", 1.0)),
            rag_weight=float(getattr(s, "icd_dual_rag_weight_v4", 1.0)),
            rrf_k=int(getattr(s, "icd_dual_rrf_k", 60)),
        )

    if not merged:
        recorder.record(
            "retrieval.output",
            {"candidates": [], "coarse_ranked": False, "duration_ms": round((time.perf_counter() - retrieval_started) * 1000, 3)},
        )
        logger.warning("多路召回无结果")
        return []

    coarse_enabled = bool(getattr(s, "coarse_rank_enabled", True))
    coarse_threshold = int(getattr(s, "coarse_rank_threshold_v4", 15))
    if not coarse_enabled or len(merged) <= coarse_threshold:
        merged.sort(key=lambda x: -float(x.get("score", 0.0)))
        output = merged
        recorder.record(
            "retrieval.output",
            {"candidates": list(output), "coarse_ranked": False, "duration_ms": round((time.perf_counter() - retrieval_started) * 1000, 3)},
        )
        return output

    try:
        from app.services import pipeline_llm as _pll  # noqa: PLC0415
    except ImportError:
        logger.warning("无法导入pipeline_llm，跳过粗排")
        merged.sort(key=lambda x: -float(x.get("score", 0.0)))
        return merged

    temp = float(getattr(s, "coarse_rank_llm_temperature", 0.15))
    ranked = await _pll.coarse_rank_batch(ehr, merged, temperature=temp)
    if not ranked:
        merged.sort(key=lambda x: -float(x.get("score", 0.0)))
        output = merged[:target_total]
        recorder.record(
            "retrieval.output",
            {
                "candidates": list(output),
                "coarse_ranked": False,
                "fallback": True,
                "duration_ms": round((time.perf_counter() - retrieval_started) * 1000, 3),
            },
        )
        return output

    output = ranked
    recorder.record(
        "retrieval.output",
        {"candidates": list(output), "coarse_ranked": True, "duration_ms": round((time.perf_counter() - retrieval_started) * 1000, 3)},
    )
    return output
