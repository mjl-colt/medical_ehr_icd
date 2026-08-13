from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List

from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse

from app.agents.runner import run_icd_pipeline
from app.core.config import Settings, get_settings
from app.core.logger import get_logger
from app.db import crud
from app.db.database import SessionLocal
from app.schemas.chat import ChatStreamRequest
from app.services import ner_service
from app.services.mock_sse import mock_sse_events

router = APIRouter(tags=["chat"])
logger = get_logger("chat")


def _extract_final_codes(trace: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for ev in reversed(trace):
        if ev.get("event") == "final":
            try:
                return json.loads(ev.get("data") or "{}").get("codes") or []
            except json.JSONDecodeError:
                return []
    return []


def _extract_streamed_assistant_text(trace: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for ev in trace:
        if ev.get("event") != "token":
            continue
        try:
            parts.append(str(json.loads(ev.get("data") or "{}").get("text") or ""))
        except (json.JSONDecodeError, TypeError):
            continue
    return "".join(parts).strip()


def _assistant_summary_from_trace(trace: List[Dict[str, Any]]) -> str:
    streamed = _extract_streamed_assistant_text(trace)
    if streamed:
        return streamed[:2000]
    codes = _extract_final_codes(trace)
    if codes:
        return "；".join(str(c.get("code", "")) for c in codes[:5])
    return "已完成 ICD-10 候选编码生成。"


async def _entities_sse_events(ehr_text: str) -> list[Dict[str, Any]]:
    """抽取实体列表（ner_rr 失败时仍有短语回退）。"""
    display, _, _ = await ner_service.extract_entities_with_display(ehr_text)
    return list(display)


def _yield_entities_batch(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "event": "entities",
        "data": json.dumps({"items": items}, ensure_ascii=False),
    }


async def _mock_stream_with_ner(ehr_text: str) -> AsyncGenerator[Dict[str, Any], None]:
    """Mock 流水线：NER 后推送 RR/回退实体，其余步骤仍用 Mock。"""
    body = ChatStreamRequest(session_id="mock", ehr_text=ehr_text)
    entity_items: List[Dict[str, Any]] = []
    try:
        entity_items = await _entities_sse_events(ehr_text)
    except Exception as exc:  # noqa: BLE001
        logger.exception("entity extract failed in mock stream: %s", exc)

    async for ev in mock_sse_events(body):
        if ev.get("event") in ("entity", "entities"):
            continue
        yield ev
        # 在 ner_node 完成后注入实体（与真实流水线时机一致）
        if ev.get("event") == "step":
            try:
                step = json.loads(ev.get("data") or "{}")
            except json.JSONDecodeError:
                step = {}
            if step.get("node") == "ner_node" and step.get("status") == "done" and entity_items:
                yield _yield_entities_batch(entity_items)
                # 兼容：逐条 entity 事件
                for item in entity_items:
                    yield {"event": "entity", "data": json.dumps(item, ensure_ascii=False)}
                    await asyncio.sleep(0.02)


async def _persisted_real_stream(
    body: ChatStreamRequest,
    db: Any,
) -> AsyncGenerator[Dict[str, Any], None]:
    sess = crud.get_session(db, body.session_id)
    if not sess:
        yield {"event": "error", "data": json.dumps({"message": "会话不存在"}, ensure_ascii=False)}
        yield {"event": "done", "data": "{}"}
        return

    crud.create_message(
        db,
        session_id=body.session_id,
        role="user",
        content=body.ehr_text,
        ehr_text=body.ehr_text,
    )
    assistant = crud.create_message(
        db,
        session_id=body.session_id,
        role="assistant",
        content="",
    )

    trace: List[Dict[str, Any]] = []
    try:
        async for chunk in run_icd_pipeline(body.ehr_text):
            trace.append(chunk)
            yield chunk
    except asyncio.CancelledError:
        logger.info("pipeline stream cancelled (client disconnect or stop)")
        raise
    finally:
        codes = _extract_final_codes(trace)
        summary = _assistant_summary_from_trace(trace)
        crud.update_message_trace(
            db,
            assistant.id,
            trace=trace,
            final_codes=codes,
            content=summary,
        )


def _sse_ping_kw(settings: Settings) -> Dict[str, Any]:
    p = float(settings.sse_ping_interval_sec or 0.0)
    if p > 0:
        return {"ping": p}
    return {}


@router.post("/chat/stream")
async def chat_stream(body: ChatStreamRequest) -> EventSourceResponse:
    settings = get_settings()
    ping_kw = _sse_ping_kw(settings)
    use_mock = settings.use_mock_sse or not settings.llm_configured

    if use_mock:
        async def mock_gen() -> AsyncGenerator[Dict[str, Any], None]:
            async for ev in _mock_stream_with_ner(body.ehr_text):
                yield ev

        return EventSourceResponse(mock_gen(), **ping_kw)

    async def gen() -> AsyncGenerator[Dict[str, Any], None]:
        db = SessionLocal()
        try:
            async for ev in _persisted_real_stream(body, db):
                yield ev
        except asyncio.CancelledError:
            logger.info("chat stream generator cancelled")
            raise
        finally:
            db.close()

    return EventSourceResponse(gen(), **ping_kw)
