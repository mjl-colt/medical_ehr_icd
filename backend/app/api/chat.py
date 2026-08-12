"""Chat API with SSE streaming for ICD coding pipeline."""
from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List

from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse

from app.agents.runner import run_icd_pipeline
from app.core.config import get_settings
from app.core.logger import get_logger
from app.db import crud
from app.db.database import SessionLocal
from app.schemas.chat import ChatStreamRequest
from app.services.ner import ner_service
from app.services.utils.mock_sse import mock_sse_events

router = APIRouter(tags=["chat"])
logger = get_logger("chat")


def _extract_final_codes(trace: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract final ICD codes from pipeline trace."""
    for ev in reversed(trace):
        if ev.get("event") == "final":
            try:
                return json.loads(ev.get("data", "{}")).get("codes", [])
            except json.JSONDecodeError:
                return []
    return []


def _extract_streamed_text(trace: List[Dict[str, Any]]) -> str:
    """Extract streamed assistant text from trace."""
    parts: List[str] = []
    for ev in trace:
        if ev.get("event") == "token":
            try:
                parts.append(str(json.loads(ev.get("data", "{}")).get("text", "")))
            except (json.JSONDecodeError, TypeError):
                continue
    return "".join(parts).strip()


def _create_assistant_summary(trace: List[Dict[str, Any]]) -> str:
    """Generate assistant message summary from trace."""
    streamed = _extract_streamed_text(trace)
    if streamed:
        return streamed[:2000]
    
    codes = _extract_final_codes(trace)
    if codes:
        return "；".join(str(c.get("code", "")) for c in codes[:5])
    
    return "ICD-10 coding completed"


async def _extract_entities_for_sse(ehr_text: str) -> list[Dict[str, Any]]:
    """Extract entities for SSE display."""
    display, _, _ = await ner_service.extract_entities_with_display(ehr_text)
    return list(display)


def _create_entities_event(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Create entities SSE event."""
    return {
        "event": "entities",
        "data": json.dumps({"items": items}, ensure_ascii=False),
    }


async def _mock_stream_with_ner(ehr_text: str) -> AsyncGenerator[Dict[str, Any], None]:
    """Mock pipeline stream with real NER extraction."""
    body = ChatStreamRequest(session_id="mock", ehr_text=ehr_text)
    entity_items: List[Dict[str, Any]] = []
    
    try:
        entity_items = await _extract_entities_for_sse(ehr_text)
    except Exception as exc:
        logger.exception("Entity extraction failed in mock stream: %s", exc)

    async for ev in mock_sse_events(body):
        if ev.get("event") in ("entity", "entities"):
            continue
        
        yield ev
        
        if ev.get("event") == "step":
            try:
                step = json.loads(ev.get("data", "{}"))
                if step.get("node") == "ner_node" and step.get("status") == "done" and entity_items:
                    yield _create_entities_event(entity_items)
                    for item in entity_items:
                        yield {"event": "entity", "data": json.dumps(item, ensure_ascii=False)}
                        await asyncio.sleep(0.02)
            except json.JSONDecodeError:
                pass


async def _real_stream_with_persistence(
    body: ChatStreamRequest,
    db: Any,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Execute real ICD pipeline with database persistence."""
    sess = crud.get_session(db, body.session_id)
    if not sess:
        yield {"event": "error", "data": json.dumps({"message": "Session not found"}, ensure_ascii=False)}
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
        logger.info("Pipeline stream cancelled by client")
        raise
    finally:
        codes = _extract_final_codes(trace)
        summary = _create_assistant_summary(trace)
        crud.update_message_trace(
            db,
            assistant.id,
            trace=trace,
            final_codes=codes,
            content=summary,
        )


@router.post("/chat/stream")
async def chat_stream(body: ChatStreamRequest) -> EventSourceResponse:
    """Stream ICD coding pipeline results via SSE."""
    settings = get_settings()
    
    ping_kw = {}
    ping_interval = float(settings.sse_ping_interval_sec or 0.0)
    if ping_interval > 0:
        ping_kw["ping"] = ping_interval

    use_mock = settings.use_mock_sse or not settings.llm_configured

    if use_mock:
        return EventSourceResponse(_mock_stream_with_ner(body.ehr_text), **ping_kw)

    async def gen() -> AsyncGenerator[Dict[str, Any], None]:
        db = SessionLocal()
        try:
            async for ev in _real_stream_with_persistence(body, db):
                yield ev
        except asyncio.CancelledError:
            logger.info("Chat stream generator cancelled")
            raise
        finally:
            db.close()

    return EventSourceResponse(gen(), **ping_kw)
