"""ICD coding pipeline runner with SSE streaming."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncGenerator, Callable, Dict, List, Tuple

from app.agents import nodes
from app.core.config import get_settings
from app.core.logger import get_logger
from app.services import llm as pipeline_llm
from app.services.icd import icd_retrieval
from app.services.utils.pipeline_trace import PipelineTrace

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


def _normalize_final_codes(
    raw: List[Dict[str, Any]],
    fallback_pool: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Normalize and validate final ICD codes from coordinator output."""
    out: List[Dict[str, Any]] = []

    for c in raw:
        code = str(c.get("code", "")).strip()
        if not code:
            continue

        try:
            conf = max(0.0, min(1.0, float(c.get("confidence", 0.6))))
        except (TypeError, ValueError):
            conf = 0.6

        out.append({
            "code": code,
            "name": str(c.get("name", "")).strip() or code,
            "confidence": conf,
            "reason": str(c.get("reason", "")).strip() or "Model output",
        })

    if not out and fallback_pool:
        for x in fallback_pool[:3]:
            out.append({
                "code": str(x.get("code", "")),
                "name": str(x.get("name", "")),
                "confidence": float(x.get("score", 0.4)),
                "reason": "Retrieval fallback",
            })

    return out


def _normalized_keys(state: nodes.CodingState) -> List[str]:
    """Collect unique normalized entity keys for trace display."""
    keys: List[str] = []
    for n in state.get("normalized") or []:
        key = str(n.get("normalized") or n.get("raw") or "").strip()
        if key:
            keys.append(key)
    return list(dict.fromkeys(keys))


def _step_input(key: str, state: nodes.CodingState) -> Dict[str, Any]:
    """Build Chinese-keyed input snapshot for a pipeline step."""
    if key == "ner":
        return {"病历文本": state.get("ehr_text", "")}
    if key == "standardize":
        return {"输入实体": list(state.get("entities") or [])}
    if key == "kcr":
        return {
            "标准化实体": _normalized_keys(state),
            "病历上下文字数": min(len(state.get("ehr_text", "")), 1200),
        }
    if key == "retrieve":
        return {
            "标准化实体": list(state.get("normalized") or []),
            "知识卡片数量": len(state.get("knowledge_cards") or {}),
        }
    if key in {"expert", "clinician", "outpatient"}:
        return {
            "病历文本": state.get("ehr_text", ""),
            "候选编码": list(state.get("candidates") or []),
        }
    if key == "coordinator":
        return {
            "编码员排序": list(state.get("expert_rank") or []),
            "临床医生排序": list(state.get("clinician_rank") or []),
            "门诊医生排序": list(state.get("outpatient_rank") or []),
        }
    return {}


def _step_output(
    key: str,
    state: nodes.CodingState,
    *,
    final_codes: List[Dict[str, Any]] | None = None,
    rationale: str = "",
) -> Dict[str, Any]:
    """Build Chinese-keyed output snapshot for a pipeline step."""
    if key == "ner":
        raw = state.get("ner_result") or {}
        negated = raw.get("negated_entities", []) if isinstance(raw, dict) else []
        return {
            "展示实体": list(state.get("entity_display") or []),
            "流程实体": list(state.get("entities") or []),
            "否定实体": [
                {"原文": str(i.get("raw", "")), "上下文": str(i.get("context", ""))}
                for i in negated
                if isinstance(i, dict)
            ],
        }
    if key == "standardize":
        return {
            "是否启用LLM标准化": bool(state.get("standardize_enabled", False)),
            "标准化实体": list(state.get("normalized") or []),
        }
    if key == "kcr":
        cards = dict(state.get("knowledge_cards") or {})
        return {"知识卡片": cards, "知识卡片数量": len(cards)}
    if key == "retrieve":
        queries = icd_retrieval.build_weighted_queries(
            state, max_queries=int(get_settings().icd_csv_query_limit)
        )
        return {
            "加权查询": [{"查询文本": text, "权重": round(weight, 2)} for text, weight in queries],
            "候选编码": list(state.get("candidates") or []),
            "候选数量": len(state.get("candidates") or []),
        }
    if key in {"expert", "clinician", "outpatient"}:
        titles = {
            "expert": "编码员排序",
            "clinician": "临床医生排序",
            "outpatient": "门诊医生排序",
        }
        return {titles[key]: list(state.get(f"{key}_rank") or [])}
    if key == "coordinator":
        return {
            "最终ICD编码": list(final_codes or []),
            "编码理由": rationale,
        }
    return {}


async def run_icd_pipeline(ehr_text: str) -> AsyncGenerator[Dict[str, Any], None]:
    settings = get_settings()
    state: nodes.CodingState = {"ehr_text": ehr_text}
    trace = PipelineTrace(ehr=ehr_text)

    for key, sse_node, fn in STEP_SPECS:
        if key == "outpatient" and settings.fast_mode:
            trace.record_skip("outpatient", "快速模式跳过门诊医生精排")
            continue

        yield {"event": "step", "data": json.dumps({"node": sse_node, "status": "running"}, ensure_ascii=False)}
        step_t0 = time.perf_counter()
        step_input = _step_input(key, state)

        if key == "kcr":
            try:
                cards: Dict[str, str] = {}
                card_keys: list[str] = []
                for n in state.get("normalized") or []:
                    card_key = str(n.get("normalized") or n.get("raw") or "").strip()
                    if card_key:
                        card_keys.append(card_key)
                unique = list(dict.fromkeys(card_keys))
                if unique:
                    async for ent, md in pipeline_llm.knowledge_cards_stream(state["ehr_text"], unique):
                        cards[ent] = md
                        yield {"event": "card", "data": json.dumps({"entity": ent, "markdown": md}, ensure_ascii=False)}
                        await asyncio.sleep(0)
                ordered_cards = {k: cards[k] for k in unique if k in cards}
                delta = {"knowledge_cards": ordered_cards}
            except asyncio.CancelledError:
                trace.write()
                raise
            except Exception as exc:  # noqa: BLE001
                elapsed = time.perf_counter() - step_t0
                trace.record_step(key, input_data=step_input, duration=elapsed, status="失败", error=str(exc))
                trace.write()
                logger.exception("pipeline step failed: %s", key)
                yield {"event": "error", "data": json.dumps({"message": f"{key} step failed: {exc}"}, ensure_ascii=False)}
                yield {"event": "done", "data": "{}"}
                return
            step_elapsed = time.perf_counter() - step_t0
            logger.info("[timing] stage=%s node=%s elapsed=%.3fs", key, sse_node, step_elapsed)
            state.update(delta)
            trace.record_step(key, input_data=step_input, output_data=_step_output(key, state), duration=step_elapsed)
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
            elapsed = time.perf_counter() - step_t0
            trace.record_step(key, input_data=step_input, duration=elapsed, status="失败", error=str(exc))
            trace.write()
            logger.exception("pipeline step failed: %s", key)
            yield {"event": "error", "data": json.dumps({"message": f"{key} 步骤失败：{exc}"}, ensure_ascii=False)}
            yield {"event": "done", "data": "{}"}
            return
        step_elapsed = time.perf_counter() - step_t0
        logger.info("[timing] stage=%s node=%s elapsed=%.3fs", key, sse_node, step_elapsed)
        state.update(delta)

        if key == "ner":
            items = state.get("entity_display") or state.get("entities") or []
            yield {"event": "entities", "data": json.dumps({"items": items}, ensure_ascii=False)}
            await asyncio.sleep(0)
            trace.record_step(key, input_data=step_input, output_data=_step_output(key, state), duration=step_elapsed)
        elif key == "standardize":
            trace.record_step(key, input_data=step_input, output_data=_step_output(key, state), duration=step_elapsed)
        elif key == "retrieve":
            for c in state.get("candidates") or []:
                yield {"event": "candidate", "data": json.dumps(c, ensure_ascii=False)}
                await asyncio.sleep(0)
            trace.record_step(key, input_data=step_input, output_data=_step_output(key, state), duration=step_elapsed)
        elif key in {"expert", "clinician", "outpatient"}:
            yield {
                "event": "rank",
                "data": json.dumps({"stage": key, "items": state.get(f"{key}_rank") or []}, ensure_ascii=False),
            }
            trace.record_step(key, input_data=step_input, output_data=_step_output(key, state), duration=step_elapsed)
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
            rationale_parts: list[str] = []
            try:
                async for piece in pipeline_llm.stream_encoding_rationale(state["ehr_text"], final_list, list(pool)):
                    rationale_parts.append(piece)
                    yield {"event": "token", "data": json.dumps({"text": piece}, ensure_ascii=False)}
                    await asyncio.sleep(0)
            except asyncio.CancelledError:
                trace.write()
                raise
            rationale = "".join(rationale_parts)
            coord_elapsed = time.perf_counter() - step_t0
            trace.set_final_output(final_list, rationale)
            trace.record_step(
                key,
                input_data=step_input,
                output_data=_step_output(key, state, final_codes=final_list, rationale=rationale),
                duration=coord_elapsed,
                extra={"候选池": list(pool)},
            )
            yield {"event": "final", "data": json.dumps({"codes": final_list}, ensure_ascii=False)}

        yield {"event": "step", "data": json.dumps({"node": sse_node, "status": "done"}, ensure_ascii=False)}
        await asyncio.sleep(0.05)

    trace.write()
    yield {"event": "done", "data": "{}"}