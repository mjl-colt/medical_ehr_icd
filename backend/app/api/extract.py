"""Entity extraction API endpoint."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.ner import ner_service

router = APIRouter(tags=["extract"])


class ExtractRequest(BaseModel):
    """Request model for entity extraction."""
    text: str = Field(..., description="EHR text to extract entities from")


@router.post("/extract")
async def extract_entities(payload: ExtractRequest) -> dict[str, Any]:
    """Extract medical entities from EHR text using NER."""
    text = (payload.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    try:
        display, pipeline, raw = await ner_service.extract_entities_with_display(text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}") from exc

    return {
        "entity_display": display,
        "pipeline_entities": pipeline,
        "pipeline_entity_count": len(pipeline),
        "ner_result": raw,
    }
