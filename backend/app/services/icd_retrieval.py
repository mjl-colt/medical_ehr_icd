"""基于实体与病历结构的加权 ICD 检索查询构造；可选 FAISS RAG（输入仅知识卡，输出 ICD 候选，与 CSV 合并）；支持分组LLM粗排。"""
from __future__ import annotations

import random
import re
import time
from typing import Any, Dict, List, Mapping, Tuple

from app.core.logger import get_logger
from app.services import icd_catalog
from app.services.ablation_metrics import get_recorder
from app.services.icd_rag_prepare import strip_markdown_to_plain

logger = get_logger("icd_retrieval")

# 候选数超过此阈值才触发LLM粗排分组
COARSE_RANK_THRESHOLD = 10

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
    # 本地 NER 使用短码 dis/sym；疾病是 ICD-10 召回的主输入，症状只作补充。
    if etype in {"dis", "disease"}:
        base *= 1.35
    elif etype in {"sym", "symptom"}:
        base *= 1.0
    return base


def build_weighted_queries(
    state: Mapping[str, Any],
    max_queries: int = 18,
) -> List[Tuple[str, float]]:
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
    return [(q, w) for q, w in merged_list[: max(0, int(max_queries))]]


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
    if max_queries <= 0:
        return []
    return out[:max_queries]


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
        validated.append({**ref, "code": code, "name": str(item.get("name") or ref.get("name") or code), "score": sc})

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


def _search_csv_candidates(
    weighted_queries: List[Tuple[str, float]],
    ehr: str,
    settings: Any,
    recall_cap: int,
) -> List[Dict[str, Any]]:
    if not weighted_queries:
        rows = icd_catalog.search_icd([ehr[:1200]], max_total=recall_cap)
    else:
        rows = icd_catalog.search_icd_weighted(
            weighted_queries,
            max_total=recall_cap,
            per_query_cap=int(getattr(settings, "icd_csv_per_query_cap", 14)),
            query_limit=int(getattr(settings, "icd_csv_query_limit", 18)),
            hit_min_score=float(getattr(settings, "icd_csv_hit_min_score", 0.008)),
            supplement_min_score=float(getattr(settings, "icd_csv_supplement_min_score", 0.012)),
        )
    floor = float(getattr(settings, "icd_csv_min_score", 0.0))
    output = [row for row in rows if float(row.get("score", 0.0)) >= floor]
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
    cap = icd_catalog.cap_candidate_total(max_total)
    mode = str(getattr(s, "icd_retrieval_mode_effective", "csv") or "csv").lower()
    rag_policy = str(getattr(s, "icd_rag_unavailable_policy", "fallback_csv") or "fallback_csv").lower()
    recall_cap = max(
        cap,
        int(getattr(s, "icd_recall_pool_size", max(cap * 3, 36))),
    )
    merge_floor = float(getattr(s, "icd_merge_min_score_effective", 0.12))

    wq = build_weighted_queries(
        state,
        max_queries=int(getattr(s, "icd_csv_query_limit", 18)),
    )
    recorder = get_recorder()
    retrieval_started = time.perf_counter()
    recorder.record("retrieval.queries", {"mode": mode, "csv_queries": list(wq)})

    csv_out: list[dict[str, Any]] = []
    if mode in {"csv", "dual"}:
        csv_out = _search_csv_candidates(wq, ehr, s, recall_cap)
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
            rag_wq = build_rag_queries_from_knowledge_cards(
                state,
                int(getattr(s, "icd_rag_max_weighted_queries", 22)),
            )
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
                        top_k=int(getattr(s, "icd_rag_top_k", 12)),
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
        csv_out = _search_csv_candidates(wq, ehr, s, recall_cap)
        recorder.record("retrieval.csv", {"candidates": list(csv_out), "fallback_from": "rag"})
        merged = [row for row in csv_out if float(row.get("score", 0.0)) >= merge_floor]
    elif mode == "csv":
        merged = [x for x in csv_out if float(x.get("score", 0.0)) >= merge_floor]
    elif mode == "rag":
        merged = [x for x in rag_out if float(x.get("score", 0.0)) >= merge_floor]
    else:
        merged = merge_icd_candidate_sources(
            csv_out,
            rag_out,
            max_total=recall_cap,
            merge_min_score=merge_floor,
        )

    if not merged:
        recorder.record(
            "retrieval.output",
            {"candidates": [], "coarse_ranked": False, "duration_ms": round((time.perf_counter() - retrieval_started) * 1000, 3)},
        )
        logger.warning("多路召回无结果")
        return []

    coarse_enabled = bool(getattr(s, "coarse_rank_enabled", True))
    coarse_threshold = int(getattr(s, "coarse_rank_threshold", COARSE_RANK_THRESHOLD))
    if not coarse_enabled or len(merged) <= coarse_threshold:
        merged.sort(key=lambda x: -float(x.get("score", 0.0)))
        output = merged[:cap]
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
        return merged[:cap]

    temp = float(getattr(s, "coarse_rank_llm_temperature", 0.15))
    ranked = await _pll.coarse_rank_batch(ehr, merged, temperature=temp)
    if not ranked:
        merged.sort(key=lambda x: -float(x.get("score", 0.0)))
        output = merged[:cap]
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

    output = ranked[:cap]
    recorder.record(
        "retrieval.output",
        {"candidates": list(output), "coarse_ranked": True, "duration_ms": round((time.perf_counter() - retrieval_started) * 1000, 3)},
    )
    return output
