from __future__ import annotations

import asyncio
from typing import Any, Dict, List, TypedDict

from app.services import icd_retrieval, ner_service, pipeline_llm


class CodingState(TypedDict, total=False):
    ehr_text: str
    entities: List[Dict[str, Any]]
    entity_display: List[Dict[str, Any]]
    ner_rr_result: Dict[str, Any]
    normalized: List[Dict[str, Any]]
    knowledge_cards: Dict[str, str]
    candidates: List[Dict[str, Any]]
    expert_rank: List[Dict[str, Any]]
    clinician_rank: List[Dict[str, Any]]
    outpatient_rank: List[Dict[str, Any]]
    coordinator_explanation: str
    final_codes: List[Dict[str, Any]]
    # 内部字段：存储并行精排的asyncio task
    _fine_rank_tasks: Dict[str, asyncio.Task]


async def ner_step(state: CodingState) -> Dict[str, Any]:
    display, entities, raw = await ner_service.extract_entities_with_display(state["ehr_text"])
    out: Dict[str, Any] = {"entities": entities, "entity_display": display}
    if raw is not None:
        out["ner_rr_result"] = raw
    return out


async def standardize_step(state: CodingState) -> Dict[str, Any]:
    normalized = await pipeline_llm.standardize_entities(state.get("entities") or [])
    return {"normalized": normalized}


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
        return {"knowledge_cards": {}}
    cards = await pipeline_llm.knowledge_cards_batch(state["ehr_text"], unique)
    print(f"cards: {cards}")
    return {"knowledge_cards": cards}


async def retrieve_step(state: CodingState) -> Dict[str, Any]:
    cands = await icd_retrieval.retrieve_candidates(state, max_total=12)
    return {"candidates": cands}


async def expert_step(state: CodingState) -> Dict[str, Any]:
    """ICD编码员视角精排。同时启动三个agent的并行任务。"""
    candidates = state.get("candidates") or []
    ehr = state["ehr_text"]

    # 检查是否已有预创建的任务（防止重复创建）
    if state.get("_fine_rank_tasks"):
        tasks = state["_fine_rank_tasks"]
    else:
        # 并行启动三个agent
        tasks = {
            "expert": asyncio.create_task(pipeline_llm.expert_rank(ehr, candidates)),
            "clinician": asyncio.create_task(pipeline_llm.clinician_rank(ehr, candidates)),
            "outpatient": asyncio.create_task(pipeline_llm.outpatient_rank(ehr, candidates)),
        }
        state["_fine_rank_tasks"] = tasks

    expert_result = await tasks["expert"]
    return {"expert_rank": expert_result}


async def clinician_step(state: CodingState) -> Dict[str, Any]:
    """临床医生视角精排。取预创建的并行任务结果。"""
    tasks = state.get("_fine_rank_tasks", {})
    clinician_task = tasks.get("clinician")
    if clinician_task is None:
        # 回退：直接调用
        items = await pipeline_llm.clinician_rank(
            state["ehr_text"], state.get("candidates") or []
        )
    else:
        items = await clinician_task
    return {"clinician_rank": items}


async def outpatient_step(state: CodingState) -> Dict[str, Any]:
    """门诊医生视角精排。取预创建的并行任务结果。"""
    tasks = state.get("_fine_rank_tasks", {})
    outpatient_task = tasks.get("outpatient")
    if outpatient_task is None:
        # 回退：直接调用
        items = await pipeline_llm.outpatient_rank(
            state["ehr_text"], state.get("candidates") or []
        )
    else:
        items = await outpatient_task
    return {"outpatient_rank": items}


async def coordinator_step(state: CodingState, *, fast_mode: bool) -> Dict[str, Any]:
    """编码协调员：综合三个视角的排序结果，给出最终ICD编码。"""
    expert = state.get("expert_rank") or []
    clinician = state.get("clinician_rank") or []
    outpatient = state.get("outpatient_rank") or []

    res = await pipeline_llm.coordinator_codes(
        state["ehr_text"],
        expert_rank=expert,
        clinician_rank=clinician,
        outpatient_rank=outpatient,
    )
    return {
        "final_codes": res.get("codes") or [],
        "coordinator_explanation": "",
    }
