"""Agent nodes: individual pipeline steps for ICD coding."""
from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any, Dict, List, TypedDict

from app.core.config import get_settings
from app.core.logger import get_logger
from app.services.icd import icd_retrieval
from app.services.ner import ner_service
from app.services import llm as pipeline_llm
from app.services.ablation.ablation_metrics import get_recorder

logger = get_logger("nodes")


class CodingState(TypedDict, total=False):
    """Pipeline state dictionary for ICD coding workflow."""
    ehr_text: str
    entities: List[Dict[str, Any]]
    entity_display: List[Dict[str, Any]]
    ner_result: Dict[str, Any]
    normalized: List[Dict[str, Any]]
    standardize_enabled: bool
    knowledge_cards: Dict[str, str]
    candidates: List[Dict[str, Any]]
    expert_rank: List[Dict[str, Any]]
    clinician_rank: List[Dict[str, Any]]
    outpatient_rank: List[Dict[str, Any]]
    coordinator_explanation: str
    final_codes: List[Dict[str, Any]]
    _fine_rank_tasks: Dict[str, asyncio.Task]
    _fine_rank_results: Dict[str, List[Dict[str, Any]]]
    _fine_rank_plan_task: asyncio.Task


async def ner_step(state: CodingState) -> Dict[str, Any]:
    """Extract medical entities from EHR text."""
    display, entities, raw = await ner_service.extract_entities_with_display(state["ehr_text"])
    
    out: Dict[str, Any] = {
        "entities": entities,
        "entity_display": display
    }
    
    if raw is not None:
        out["ner_result"] = raw
    
    return out


async def standardize_step(state: CodingState) -> Dict[str, Any]:
    """Standardize extracted entities using optional LLM normalization."""
    from app.services.ner.ner_rr_bridge import is_llm_standardization_enabled

    enabled = is_llm_standardization_enabled()
    normalized = await pipeline_llm.standardize_entities(
        state.get("entities", []),
        enable_llm=enabled,
    )
    
    return {
        "normalized": normalized,
        "standardize_enabled": enabled
    }


async def kcr_step(state: CodingState) -> Dict[str, Any]:
    """Generate knowledge cards for entities."""
    keys: list[str] = []
    for n in state.get("normalized", []):
        key = str(n.get("normalized") or n.get("raw") or "").strip()
        if key:
            keys.append(key)
    
    unique = list(dict.fromkeys(keys))
    if not unique:
        return {"knowledge_cards": {}}
    
    cards = await pipeline_llm.knowledge_cards_batch(state["ehr_text"], unique)
    return {"knowledge_cards": cards}


async def retrieve_step(state: CodingState) -> Dict[str, Any]:
    """Retrieve ICD candidate codes."""
    candidates = await icd_retrieval.retrieve_candidates(state, max_total=12)
    return {"candidates": candidates}


_FINE_RANKERS = {
    "expert": pipeline_llm.expert_rank,
    "clinician": pipeline_llm.clinician_rank,
    "outpatient": pipeline_llm.outpatient_rank,
}


async def _call_ranker(role: str, ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Call a specific ranker function."""
    ranker = getattr(pipeline_llm, f"{role}_rank")
    result = ranker(ehr, candidates)
    
    while inspect.isawaitable(result):
        result = await result
    
    return list(result or [])


def _get_fine_rank_config() -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Get fine-ranking configuration from settings."""
    s = get_settings()
    mode = str(getattr(s, "fine_rank_mode", "independent_parallel"))
    enabled = tuple(getattr(s, "fine_rank_agents_list", ("expert", "clinician", "outpatient")))
    
    if bool(getattr(s, "fast_mode", False)):
        enabled = tuple(role for role in enabled if role != "outpatient")
    
    configured_order = tuple(getattr(s, "fine_rank_order_list", enabled))
    order = tuple(role for role in configured_order if role in enabled)
    
    return mode, enabled, order


async def _run_fine_rank_plan(state: CodingState) -> Dict[str, List[Dict[str, Any]]]:
    """Execute fine-ranking plan based on configuration."""
    mode, enabled, order = _get_fine_rank_config()
    ehr = state["ehr_text"]
    candidates = state.get("candidates", [])
    results: Dict[str, List[Dict[str, Any]]] = {role: [] for role in _FINE_RANKERS}
    
    recorder = get_recorder()
    recorder.record("fine.plan", {
        "mode": mode,
        "enabled": list(enabled),
        "order": list(order),
        "candidates": list(candidates)
    })
    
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
        raise ValueError(f"Unknown fine-ranking mode: {mode}")

    state["_fine_rank_results"] = results
    recorder.record("fine.output", {
        "results": {role: list(rows) for role, rows in results.items()},
        "duration_ms": round((time.perf_counter() - started) * 1000, 3)
    })
    
    return results


def _ensure_fine_rank_plan(state: CodingState) -> asyncio.Task:
    """Ensure fine-ranking plan is initialized."""
    task = state.get("_fine_rank_plan_task")
    if task is None:
        task = asyncio.create_task(_run_fine_rank_plan(state))
        state["_fine_rank_plan_task"] = task
    return task


async def _fine_rank_step(state: CodingState, role: str) -> List[Dict[str, Any]]:
    """Get fine-ranking results for a specific role."""
    results = await _ensure_fine_rank_plan(state)
    return results.get(role, [])


async def expert_step(state: CodingState) -> Dict[str, Any]:
    """Expert coder perspective ranking."""
    return {"expert_rank": await _fine_rank_step(state, "expert")}


async def clinician_step(state: CodingState) -> Dict[str, Any]:
    """Clinical physician perspective ranking."""
    return {"clinician_rank": await _fine_rank_step(state, "clinician")}


async def outpatient_step(state: CodingState) -> Dict[str, Any]:
    """Outpatient physician perspective ranking."""
    return {"outpatient_rank": await _fine_rank_step(state, "outpatient")}


async def coordinator_step(state: CodingState, *, fast_mode: bool) -> Dict[str, Any]:
    """Coordinator: synthesize multi-perspective rankings into final ICD codes."""
    expert = state.get("expert_rank", [])
    clinician = state.get("clinician_rank", [])
    outpatient = state.get("outpatient_rank", [])

    started = time.perf_counter()
    res = await pipeline_llm.coordinator_codes(
        state["ehr_text"],
        expert_rank=expert,
        clinician_rank=clinician,
        outpatient_rank=outpatient,
    )
    
    get_recorder().record("coordinator.output", {
        "inputs": {
            "expert": list(expert),
            "clinician": list(clinician),
            "outpatient": list(outpatient)
        },
        "codes": list(res.get("codes", [])),
        "duration_ms": round((time.perf_counter() - started) * 1000, 3)
    })
    
    return {
        "final_codes": res.get("codes", []),
        "coordinator_explanation": "",
    }
