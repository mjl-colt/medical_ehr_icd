from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncGenerator, Callable, Dict, List, Tuple

from app.agents import nodes
from app.core.config import get_settings
from app.core.logger import get_logger
from app.services import pipeline_llm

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


async def run_icd_pipeline(ehr_text: str) -> AsyncGenerator[Dict[str, Any], None]:
    settings = get_settings()
    state: nodes.CodingState = {"ehr_text": ehr_text}

    for key, sse_node, fn in STEP_SPECS:
        if key == "outpatient" and settings.fast_mode:
            continue
        yield {"event": "step", "data": json.dumps({"node": sse_node, "status": "running"}, ensure_ascii=False)}
        step_t0 = time.perf_counter()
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
                        yield {
                            "event": "card",
                            "data": json.dumps({"entity": ent, "markdown": md}, ensure_ascii=False),
                        }
                        await asyncio.sleep(0)
                ordered_cards = {k: cards[k] for k in unique if k in cards}
                delta = {"knowledge_cards": ordered_cards}
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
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
            yield {"event": "step", "data": json.dumps({"node": sse_node, "status": "done"}, ensure_ascii=False)}
            await asyncio.sleep(0.05)
            continue
        try:
            if key == "coordinator":
                delta = await fn(state, fast_mode=settings.fast_mode)
            else:
                delta = await fn(state)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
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
            try:
                async for piece in pipeline_llm.stream_encoding_rationale(
                    state["ehr_text"],
                    final_list,
                    list(pool),
                ):
                    yield {"event": "token", "data": json.dumps({"text": piece}, ensure_ascii=False)}
                    await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            yield {"event": "final", "data": json.dumps({"codes": final_list}, ensure_ascii=False)}

        yield {"event": "step", "data": json.dumps({"node": sse_node, "status": "done"}, ensure_ascii=False)}
        await asyncio.sleep(0.05)

    yield {"event": "done", "data": "{}"}
