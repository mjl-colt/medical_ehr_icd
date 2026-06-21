from __future__ import annotations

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
    cands = icd_retrieval.retrieve_candidates(state, max_total=12)
    return {"candidates": cands}


async def expert_step(state: CodingState) -> Dict[str, Any]:
    items = await pipeline_llm.expert_rank(state["ehr_text"], state.get("candidates") or [])
    return {"expert_rank": items}


async def clinician_step(state: CodingState) -> Dict[str, Any]:
    items = await pipeline_llm.clinician_rank(state["ehr_text"], state.get("expert_rank") or [])
    return {"clinician_rank": items}


async def outpatient_step(state: CodingState) -> Dict[str, Any]:
    items = await pipeline_llm.outpatient_rank(state["ehr_text"], state.get("clinician_rank") or [])
    return {"outpatient_rank": items}


async def coordinator_step(state: CodingState, *, fast_mode: bool) -> Dict[str, Any]:
    if fast_mode:
        pool = state.get("clinician_rank") or []
    else:
        pool = state.get("outpatient_rank") or state.get("clinician_rank") or []
    res = await pipeline_llm.coordinator_codes(state["ehr_text"], pool)
    return {
        "final_codes": res.get("codes") or [],
        "coordinator_explanation": "",
    }
