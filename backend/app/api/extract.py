from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services import ner_service

router = APIRouter(tags=["extract"])


class ExtractRequest(BaseModel):
    text: str = Field(..., description="??????????")


@router.post("/extract")
async def extract_entities(payload: ExtractRequest) -> dict[str, Any]:
    """NER + RR ???????????????????"""
    text = (payload.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="??????")

    try:
        display, pipeline, raw = await ner_service.extract_entities_with_display(text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"????: {exc}") from exc

    return {
        "text": text,
        "entity_display": display,
        "pipeline_entities": pipeline,
        "pipeline_entity_count": len(pipeline),
        "ner_rr_result": raw,
    }
