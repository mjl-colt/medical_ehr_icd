"""基于实体与病历结构的加权 ICD 检索查询构造；可选 FAISS RAG（输入仅知识卡，输出 ICD 候选，与 CSV 合并）；支持分组LLM粗排。"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Mapping, Tuple

from app.core.logger import get_logger
from app.services import icd_catalog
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


# ===== 分组粗排 =====

def group_candidates_for_coarse_rank(
    candidates: List[Dict[str, Any]],
    *,
    group_size: int = 6,
    top_k_per_group: int = 4,
) -> List[List[Dict[str, Any]]] | None:
    """将候选随机分组，用于并行LLM粗排。

    Returns:
        分组列表；若候选数 <= COARSE_RANK_THRESHOLD 则返回 None（跳过粗排）。
        分组确保 组数 × top_k_per_group >= 10。
    """
    if len(candidates) <= COARSE_RANK_THRESHOLD:
        return None

    # 确保 组数 * topK >= 10
    min_groups = max(2, (COARSE_RANK_THRESHOLD + 1 + top_k_per_group - 1) // top_k_per_group)
    per_group = max(3, min(group_size, (len(candidates) + min_groups - 1) // min_groups))
    # 调整组数使每组大小尽量均匀
    num_groups = max(min_groups, (len(candidates) + per_group - 1) // per_group)
    if num_groups < 2:
        return None

    # 随机打散后按组分配
    shuffled = list(candidates)
    random.shuffle(shuffled)

    groups: list[list[dict[str, Any]]] = []
    for i in range(0, len(shuffled), per_group):
        group = shuffled[i : i + per_group]
        if len(group) >= 2:  # 组内至少2条才有排序意义
            groups.append(group)

    if len(groups) < 2:
        return None

    # 验证 product 条件
    actual_product = len(groups) * top_k_per_group
    if actual_product < COARSE_RANK_THRESHOLD:
        return None

    return groups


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
        validated.append({
            "code": code,
            "name": str(item.get("name") or ref.get("name") or code),
            "score": sc,
            "match_query": str(ref.get("match_query") or ref.get("entity") or ""),
            "match_weight": float(ref.get("match_weight", 1.0)),
            "match_reason": str(ref.get("match_reason", f"粗排校验/{ref.get('retrieval_source', '')}") or ""),
        })

    if not validated:
        return candidates[:top_k]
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


async def retrieve_candidates(
    state: Mapping[str, Any],
    max_total: int = 12,
) -> List[Dict[str, Any]]:
    from app.core.config import get_settings

    s = get_settings()
    ehr = str(state.get("ehr_text") or "")
    cap = icd_catalog.cap_candidate_total(max_total)

    # ===== 第一步：多路召回 =====
    recall_cap = max(cap * 3, 36)  # 召回阶段多取，为粗排提供充足候选
    wq = build_weighted_queries(state)
    if not wq:
        csv_out = icd_catalog.search_icd([ehr[:1200]], max_total=recall_cap)
    else:
        csv_out = icd_catalog.search_icd_weighted(wq, max_total=recall_cap)

    # RAG 路径
    rag_enabled = getattr(s, "icd_rag_enabled", False)
    rag_out: list[dict[str, Any]] = []
    if rag_enabled:
        try:
            from app.services import icd_rag_engine
        except ImportError:
            logger.warning("ICD RAG 已启用但未安装 faiss/sentence-transformers，仅使用 CSV 检索")
            rag_enabled = False

    if rag_enabled and icd_rag_engine.index_ready():
        try:
            rag_wq = build_rag_queries_from_knowledge_cards(
                state,
                int(getattr(s, "icd_rag_max_weighted_queries", 22)),
            )
            if rag_wq:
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
            logger.warning("ICD RAG 检索失败：%s", exc)

    # ===== 第二步：去重合并 + 阈值过滤 =====
    merge_floor = float(getattr(s, "icd_rag_merge_min_score", 0.12))
    if rag_out:
        merged = merge_icd_candidate_sources(
            csv_out, rag_out,
            max_total=recall_cap,
            merge_min_score=merge_floor,
        )
    else:
        merged = [x for x in csv_out if float(x.get("score", 0.0)) >= merge_floor]

    if not merged:
        logger.warning("多路召回无结果")
        return []

    # ===== 第三步：分组LLM粗排 =====
    coarse_enabled = getattr(s, "coarse_rank_enabled", True)
    if not coarse_enabled or len(merged) <= COARSE_RANK_THRESHOLD:
        # 候选数少，跳过粗排，直接截断返回
        merged.sort(key=lambda x: -float(x.get("score", 0.0)))
        return merged[:cap]

    try:
        from app.services import pipeline_llm as _pll  # noqa: PLC0415
    except ImportError:
        logger.warning("无法导入pipeline_llm，跳过粗排")
        merged.sort(key=lambda x: -float(x.get("score", 0.0)))
        return merged[:cap]

    top_k = int(getattr(s, "coarse_rank_top_k", 4))
    temp = float(getattr(s, "coarse_rank_llm_temperature", 0.15))
    ranked = await _pll.coarse_rank_batch(
        ehr, merged,
        top_k_per_group=top_k,
        temperature=temp,
    )
    if not ranked:
        merged.sort(key=lambda x: -float(x.get("score", 0.0)))
        return merged[:cap]

    return ranked[:cap]
