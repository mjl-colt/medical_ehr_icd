from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncGenerator, Callable, Dict, List, Tuple

from app.agents import nodes
from app.core.config import get_settings
from app.core.logger import get_logger
from app.services import icd_retrieval, pipeline_llm
from app.services.pipeline_trace import PipelineTrace

logger = get_logger("runner")

STEP_SPECS: List[Tuple[str, str, Callable[..., Any]]] = [
    ("ner", "ner_node", nodes.ner_step),
    ("standardize", "standardize_node", nodes.standardize_step),
    ("kcr", "kcr_node", nodes.kcr_step),
    ("retrieve", "retrieve_node", nodes.retrieve_step),
    ("expert", "expert_node", nodes.expert_step),
    ("clinician", "clinician_node", nodes.clinician_step),
    ("outpatient", "outpatient_node", nodes.outpatient_step),
    ("coordinator", "coordinator_node", nodes.coordinator_step),
]


def _normalize_final_codes(raw: List[Dict[str, Any]], fallback_pool: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for c in raw:
        code = str(c.get("code", "")).strip()
        if not code:
            continue
        try:
            conf = float(c.get("confidence", 0.6))
        except (TypeError, ValueError):
            conf = 0.6
        conf = max(0.0, min(1.0, conf))
        out.append(
            {
                "code": code,
                "name": str(c.get("name", "")).strip() or code,
                "confidence": conf,
                "reason": str(c.get("reason", "")).strip() or "模型输出",
            },
        )
    if not out and fallback_pool:
        for x in fallback_pool[:3]:
            out.append(
                {
                    "code": str(x.get("code", "")),
                    "name": str(x.get("name", "")),
                    "confidence": float(x.get("score", 0.4)),
                    "reason": "检索候选回退",
                },
            )
    return out


def _trace_entities(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Trace 仅保留便于人工查看的实体字段，不暴露内部 source 等实现字段。"""
    rows: List[Dict[str, Any]] = []
    for item in items:
        row: Dict[str, Any] = {}
        for key in ("raw", "normalized", "type", "keep", "start", "end"):
            if key in item and item.get(key) is not None:
                row[key] = item[key]
        if row:
            rows.append(row)
    return rows


def _trace_stage_payload(key: str, state: nodes.CodingState) -> Dict[str, Any]:
    if key == "ner":
        raw_result = state.get("ner_rr_result") or {}
        negated = raw_result.get("negated_entities") or []
        return {
            "entities": _trace_entities(state.get("entities") or []),
            "negated_entities": [
                {"raw": str(item.get("raw") or ""), "context": str(item.get("context") or "")}
                for item in negated
                if isinstance(item, dict)
            ],
        }
    if key == "standardize":
        enabled = bool(state.get("standardize_enabled", False))
        if not enabled:
            return {"enabled": False}
        return {
            "enabled": True,
            "entities": _trace_entities(state.get("standardized_entities") or []),
        }
    if key == "kcr":
        cards = dict(state.get("knowledge_cards") or {})
        entity_keys = list(
            dict.fromkeys(
                str(item.get("normalized") or item.get("raw") or "").strip()
                for item in state.get("normalized") or []
                if str(item.get("normalized") or item.get("raw") or "").strip()
            )
        )
        return {
            "entity_keys": entity_keys,
            "ehr_context_chars": min(len(state.get("ehr_text") or ""), 1200),
            "cards": cards,
            "keyword_queries": dict(state.get("knowledge_card_keyword_queries") or {}),
            "semantic_queries": dict(state.get("knowledge_card_semantic_queries") or {}),
            "avoid_terms": dict(state.get("knowledge_card_avoid_terms") or {}),
        }
    if key == "retrieve":
        queries = icd_retrieval.build_weighted_queries(
            state,
            max_queries=int(get_settings().icd_csv_query_limit),
        )
        rag_queries = icd_retrieval.build_rag_queries_from_knowledge_cards(
            state,
            int(get_settings().icd_rag_max_weighted_queries),
        )
        return {
            "csv_queries": [{"text": text, "weight": round(weight, 2)} for text, weight in queries],
            "rag_queries": [{"text": text, "weight": round(weight, 2)} for text, weight in rag_queries],
            "candidates": list(state.get("candidates") or []),
        }
    return {}


def _trace_ranking_payload(
    state: nodes.CodingState, result: List[Dict[str, Any]]
) -> Dict[str, Any]:
    rankings: Dict[str, List[Dict[str, Any]]] = {}
    for role in ("expert", "clinician", "outpatient"):
        key = f"{role}_rank"
        if key in state:
            rankings[role] = list(state.get(key) or [])
    return {
        "rankings": rankings,
        "result": list(result),
    }


async def run_icd_pipeline(ehr_text: str) -> AsyncGenerator[Dict[str, Any], None]:
    settings = get_settings()
    state: nodes.CodingState = {"ehr_text": ehr_text}
    trace = PipelineTrace(ehr=ehr_text)
    ranking_duration = 0.0

    for key, sse_node, fn in STEP_SPECS:
        if key == "outpatient" and settings.fast_mode:
            continue
        yield {"event": "step", "data": json.dumps({"node": sse_node, "status": "running"}, ensure_ascii=False)}
        step_t0 = time.perf_counter()
        if key == "kcr":
            try:
                cards: Dict[str, str] = {}
                structured_cards: Dict[str, Dict[str, Any]] = {}
                keyword_queries: Dict[str, list[tuple[str, float]]] = {}
                semantic_queries: Dict[str, str] = {}
                avoid_terms: Dict[str, list[str]] = {}
                card_keys: list[str] = []
                for n in state.get("normalized") or []:
                    card_key = str(n.get("normalized") or n.get("raw") or "").strip()
                    if card_key:
                        card_keys.append(card_key)
                unique = list(dict.fromkeys(card_keys))
                if unique:
                    async for ent, card in pipeline_llm.knowledge_cards_stream(state["ehr_text"], unique):
                        md = str(card.get("markdown") or "")
                        cards[ent] = md
                        structured_cards[ent] = card
                        keyword_queries[ent] = pipeline_llm.knowledge_card_keyword_queries(ent, card)
                        semantic_queries[ent] = pipeline_llm.knowledge_card_semantic_query(ent, card)
                        avoid_terms[ent] = pipeline_llm.knowledge_card_avoid_terms(card)
                        yield {
                            "event": "card",
                            "data": json.dumps({"entity": ent, "markdown": md}, ensure_ascii=False),
                        }
                        await asyncio.sleep(0)
                ordered_cards = {k: cards[k] for k in unique if k in cards}
                ordered_structured = {k: structured_cards[k] for k in unique if k in structured_cards}
                ordered_keyword_queries = {k: keyword_queries[k] for k in unique if k in keyword_queries}
                ordered_semantic_queries = {k: semantic_queries[k] for k in unique if k in semantic_queries}
                ordered_avoid_terms = {k: avoid_terms[k] for k in unique if k in avoid_terms}
                delta = {
                    "knowledge_cards": ordered_cards,
                    "knowledge_card_structured": ordered_structured,
                    "knowledge_card_keyword_queries": ordered_keyword_queries,
                    "knowledge_card_semantic_queries": ordered_semantic_queries,
                    "knowledge_card_avoid_terms": ordered_avoid_terms,
                }
            except asyncio.CancelledError:
                trace.write()
                raise
            except Exception as exc:  # noqa: BLE001
                trace.record_error(key, exc, time.perf_counter() - step_t0)
                trace.write()
                logger.exception("pipeline step failed: %s", key)
                yield {
                    "event": "error",
                    "data": json.dumps({"message": f"{key} step failed: {exc}"}, ensure_ascii=False),
                }
                yield {"event": "done", "data": "{}"}
                return
            step_elapsed = time.perf_counter() - step_t0
            print(
                f"[timing] stage={key} node={sse_node} elapsed={step_elapsed:.3f}s",
                flush=True,
            )
            logger.info(
                "[timing] stage=%s node=%s elapsed=%.3fs",
                key,
                sse_node,
                step_elapsed,
            )
            state.update(delta)
            trace.record(key, _trace_stage_payload(key, state), step_elapsed)
            yield {"event": "step", "data": json.dumps({"node": sse_node, "status": "done"}, ensure_ascii=False)}
            await asyncio.sleep(0.05)
            continue
        try:
            if key == "coordinator":
                delta = await fn(state, fast_mode=settings.fast_mode)
            else:
                delta = await fn(state)
        except asyncio.CancelledError:
            trace.write()
            raise
        except Exception as exc:  # noqa: BLE001
            trace.record_error(key, exc, time.perf_counter() - step_t0)
            trace.write()
            logger.exception("pipeline step failed: %s", key)
            yield {
                "event": "error",
                "data": json.dumps({"message": f"{key} 步骤失败：{exc}"}, ensure_ascii=False),
            }
            yield {"event": "done", "data": "{}"}
            return
        step_elapsed = time.perf_counter() - step_t0
        print(
            f"[timing] stage={key} node={sse_node} elapsed={step_elapsed:.3f}s",
            flush=True,
        )
        logger.info(
            "[timing] stage=%s node=%s elapsed=%.3fs",
            key,
            sse_node,
            step_elapsed,
        )

        state.update(delta)
        if key in {"expert", "clinician", "outpatient"}:
            ranking_duration += step_elapsed
        elif key == "coordinator":
            ranking_duration += step_elapsed
        else:
            trace.record(key, _trace_stage_payload(key, state), step_elapsed)

        if key == "ner":
            items = state.get("entity_display") or state.get("entities") or []
            yield {
                "event": "entities",
                "data": json.dumps({"items": items}, ensure_ascii=False),
            }
            await asyncio.sleep(0)
        elif key == "kcr":
            for ent, md in (state.get("knowledge_cards") or {}).items():
                yield {"event": "card", "data": json.dumps({"entity": ent, "markdown": md}, ensure_ascii=False)}
                await asyncio.sleep(0)
        elif key == "retrieve":
            for c in state.get("candidates") or []:
                yield {"event": "candidate", "data": json.dumps(c, ensure_ascii=False)}
                await asyncio.sleep(0)
        elif key == "expert":
            yield {
                "event": "rank",
                "data": json.dumps({"stage": "expert", "items": state.get("expert_rank") or []}, ensure_ascii=False),
            }
        elif key == "clinician":
            yield {
                "event": "rank",
                "data": json.dumps(
                    {"stage": "clinician", "items": state.get("clinician_rank") or []},
                    ensure_ascii=False,
                ),
            }
        elif key == "outpatient":
            yield {
                "event": "rank",
                "data": json.dumps(
                    {"stage": "outpatient", "items": state.get("outpatient_rank") or []},
                    ensure_ascii=False,
                ),
            }
        elif key == "coordinator":
            pool = (
                state.get("outpatient_rank")
                or state.get("clinician_rank")
                or state.get("expert_rank")
                or state.get("candidates")
                or []
            )
            codes_raw = list(state.get("final_codes") or [])
            final_list = _normalize_final_codes(codes_raw, list(pool))
            trace.record("ranking", _trace_ranking_payload(state, final_list), ranking_duration)
            try:
                async for piece in pipeline_llm.stream_encoding_rationale(
                    state["ehr_text"],
                    final_list,
                    list(pool),
                ):
                    yield {"event": "token", "data": json.dumps({"text": piece}, ensure_ascii=False)}
                    await asyncio.sleep(0)
            except asyncio.CancelledError:
                trace.write()
                raise
            yield {"event": "final", "data": json.dumps({"codes": final_list}, ensure_ascii=False)}

        yield {"event": "step", "data": json.dumps({"node": sse_node, "status": "done"}, ensure_ascii=False)}
        await asyncio.sleep(0.05)

    trace.write()
    yield {"event": "done", "data": "{}"}
