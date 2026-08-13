from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any, Dict, List, Tuple, TypedDict

from app.core.config import get_settings
from app.services import icd_retrieval, ner_service, pipeline_llm
from app.services.ablation_metrics import get_recorder


class CodingState(TypedDict, total=False):
    ehr_text: str
    entities: List[Dict[str, Any]]
    entity_display: List[Dict[str, Any]]
    ner_rr_result: Dict[str, Any]
    normalized: List[Dict[str, Any]]
    standardized_entities: List[Dict[str, Any]]
    standardize_enabled: bool
    knowledge_cards: Dict[str, str]
    knowledge_card_structured: Dict[str, Dict[str, Any]]
    knowledge_card_keyword_queries: Dict[str, List[Tuple[str, float]]]
    knowledge_card_semantic_queries: Dict[str, str]
    knowledge_card_avoid_terms: Dict[str, List[str]]
    candidates: List[Dict[str, Any]]
    expert_rank: List[Dict[str, Any]]
    clinician_rank: List[Dict[str, Any]]
    outpatient_rank: List[Dict[str, Any]]
    coordinator_explanation: str
    final_codes: List[Dict[str, Any]]
    # 内部字段：固定 runner 槽位间共享精排计划和结果，不进入业务输出/SSE
    _fine_rank_tasks: Dict[str, asyncio.Task]
    _fine_rank_results: Dict[str, List[Dict[str, Any]]]
    _fine_rank_plan_task: asyncio.Task


async def ner_step(state: CodingState) -> Dict[str, Any]:
    display, entities, raw = await ner_service.extract_entities_with_display(state["ehr_text"])
    out: Dict[str, Any] = {"entities": entities, "entity_display": display}
    if raw is not None:
        out["ner_rr_result"] = raw
    return out


async def standardize_step(state: CodingState) -> Dict[str, Any]:
    from app.services.ner_rr_bridge import is_llm_standardization_enabled

    enabled = is_llm_standardization_enabled()
    negated_entities = list((state.get("ner_rr_result") or {}).get("negated_entities") or [])
    standardized = await pipeline_llm.standardize_entities(
        state["ehr_text"],
        state.get("entities") or [],
        negated_entities,
        enable_llm=enabled,
    )
    normalized = [
        item
        for item in standardized
        if item.get("keep") and str(item.get("normalized") or "").strip()
    ]
    return {
        "normalized": normalized,
        "standardized_entities": standardized,
        "standardize_enabled": enabled,
    }


# async def kcr_step(state: CodingState) -> Dict[str, Any]:
#     cards: Dict[str, str] = {}
#     for n in state.get("normalized") or []:
#         key = str(n.get("normalized") or n.get("raw") or "").strip()
#         if not key:
#             continue
#         cards[key] = await pipeline_llm.knowledge_card(state["ehr_text"], key)
#     return {"knowledge_cards": cards}
async def kcr_step(state: CodingState) -> Dict[str, Any]:
    keys: list[str] = []
    for n in state.get("normalized") or []:
        key = str(n.get("normalized") or n.get("raw") or "").strip()
        if key:
            keys.append(key)
    unique = list(dict.fromkeys(keys))
    if not unique:
        return {
            "knowledge_cards": {},
            "knowledge_card_structured": {},
            "knowledge_card_keyword_queries": {},
            "knowledge_card_semantic_queries": {},
            "knowledge_card_avoid_terms": {},
        }
    structured = await pipeline_llm.knowledge_cards_batch_structured(state["ehr_text"], unique)
    cards = {k: str(v.get("markdown") or "") for k, v in structured.items()}
    keyword_queries = {
        k: pipeline_llm.knowledge_card_keyword_queries(k, v)
        for k, v in structured.items()
    }
    semantic_queries = {
        k: pipeline_llm.knowledge_card_semantic_query(k, v)
        for k, v in structured.items()
    }
    avoid_terms = {
        k: pipeline_llm.knowledge_card_avoid_terms(v)
        for k, v in structured.items()
    }
    print(f"cards: {cards}")
    print(f"card_keyword_queries: {keyword_queries}")
    print(f"card_semantic_queries: {semantic_queries}")
    return {
        "knowledge_cards": cards,
        "knowledge_card_structured": structured,
        "knowledge_card_keyword_queries": keyword_queries,
        "knowledge_card_semantic_queries": semantic_queries,
        "knowledge_card_avoid_terms": avoid_terms,
    }


async def retrieve_step(state: CodingState) -> Dict[str, Any]:
    cands = await icd_retrieval.retrieve_candidates(state, max_total=12)
    return {"candidates": cands}


_FINE_RANKERS = {
    "expert": pipeline_llm.expert_rank,
    "clinician": pipeline_llm.clinician_rank,
    "outpatient": pipeline_llm.outpatient_rank,
}


async def _call_ranker(role: str, ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ranker = getattr(pipeline_llm, f"{role}_rank")
    result = ranker(ehr, candidates)
    while inspect.isawaitable(result):
        result = await result
    return list(result or [])


def _fine_rank_config() -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    s = get_settings()
    mode = str(getattr(s, "fine_rank_mode", "independent_parallel"))
    enabled = tuple(getattr(s, "fine_rank_agents_list", ("expert", "clinician", "outpatient")))
    if bool(getattr(s, "fast_mode", False)):
        enabled = tuple(role for role in enabled if role != "outpatient")
    configured_order = tuple(getattr(s, "fine_rank_order_list", enabled))
    order = tuple(role for role in configured_order if role in enabled)
    return mode, enabled, order


async def _run_fine_rank_plan(state: CodingState) -> Dict[str, List[Dict[str, Any]]]:
    mode, enabled, order = _fine_rank_config()
    ehr = state["ehr_text"]
    candidates = state.get("candidates") or []
    results: Dict[str, List[Dict[str, Any]]] = {role: [] for role in _FINE_RANKERS}
    recorder = get_recorder()
    recorder.record(
        "fine.plan",
        {"mode": mode, "enabled": list(enabled), "order": list(order), "candidates": list(candidates)},
    )
    started = time.perf_counter()

    if mode == "independent_parallel":
        tasks = {
            role: asyncio.create_task(_call_ranker(role, ehr, candidates))
            for role in enabled
        }
        state["_fine_rank_tasks"] = tasks
        if tasks:
            values = await asyncio.gather(*tasks.values())
            for role, value in zip(tasks, values):
                results[role] = value
    elif mode == "independent_serial":
        for role in order:
            results[role] = await _call_ranker(role, ehr, candidates)
    elif mode == "cascade":
        current = candidates
        for role in order:
            results[role] = await _call_ranker(role, ehr, current)
            current = results[role]
    else:
        raise ValueError(f"未知精排模式: {mode}")

    state["_fine_rank_results"] = results
    recorder.record(
        "fine.output",
        {"results": {role: list(rows) for role, rows in results.items()}, "duration_ms": round((time.perf_counter() - started) * 1000, 3)},
    )
    return results


def _ensure_fine_rank_plan(state: CodingState) -> asyncio.Task:
    task = state.get("_fine_rank_plan_task")
    if task is None:
        task = asyncio.create_task(_run_fine_rank_plan(state))
        state["_fine_rank_plan_task"] = task
    return task


async def _fine_rank_step(state: CodingState, role: str) -> List[Dict[str, Any]]:
    results = await _ensure_fine_rank_plan(state)
    return results.get(role) or []


async def expert_step(state: CodingState) -> Dict[str, Any]:
    """固定 expert 槽位：初始化配置驱动的精排计划并返回 expert 结果。"""
    return {"expert_rank": await _fine_rank_step(state, "expert")}


async def clinician_step(state: CodingState) -> Dict[str, Any]:
    """固定 clinician 槽位：返回计划缓存结果；禁用时为空列表。"""
    return {"clinician_rank": await _fine_rank_step(state, "clinician")}


async def outpatient_step(state: CodingState) -> Dict[str, Any]:
    """固定 outpatient 槽位：返回计划缓存结果；禁用/fast mode 时为空列表。"""
    return {"outpatient_rank": await _fine_rank_step(state, "outpatient")}


async def coordinator_step(state: CodingState, *, fast_mode: bool) -> Dict[str, Any]:
    """编码协调员：综合三个视角的排序结果，给出最终ICD编码。"""
    expert = state.get("expert_rank") or []
    clinician = state.get("clinician_rank") or []
    outpatient = state.get("outpatient_rank") or []

    started = time.perf_counter()
    res = await pipeline_llm.coordinator_codes(
        state["ehr_text"],
        expert_rank=expert,
        clinician_rank=clinician,
        outpatient_rank=outpatient,
    )
    get_recorder().record(
        "coordinator.output",
        {
            "inputs": {"expert": list(expert), "clinician": list(clinician), "outpatient": list(outpatient)},
            "codes": list(res.get("codes") or []),
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        },
    )
    return {
        "final_codes": res.get("codes") or [],
        "coordinator_explanation": "",
    }
