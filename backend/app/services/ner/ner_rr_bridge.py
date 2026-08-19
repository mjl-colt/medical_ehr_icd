"""NER-RR bridge: integration with ner_rr module for entity extraction."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx

from app.core.config import get_settings

_NER_RR_DIR = Path(__file__).resolve().parents[4] / "ner_rr"

ENTITY_TYPE_LABELS: dict[str, str] = {
    "dis": "disease",
    "sym": "symptom",
    "dru": "drug",
    "pro": "procedure",
    "ite": "check",
    "bod": "body",
    "dep": "department",
    "equ": "equipment",
    "mic": "microbe",
    "disease": "disease",
    "symptom": "symptom",
    "drug": "drug",
    "check": "check",
}


def entity_type_label(entity_type: str) -> str:
    """Map entity type code to English label."""
    key = (entity_type or "").strip().lower()
    return ENTITY_TYPE_LABELS.get(key, key or "unknown")


def _ensure_ner_rr_path() -> None:
    """Add ner_rr directory to Python path."""
    root = str(_NER_RR_DIR.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def is_llm_standardization_enabled() -> bool:
    """Check if LLM standardization is enabled in ner_rr config."""
    config_path = _NER_RR_DIR / "ner_config.json"
    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)
        return bool(config.get("enable_llm_standardization", False)) if isinstance(config, dict) else False
    except (OSError, json.JSONDecodeError):
        return False


def _create_display_item(seg: str, etype: str) -> Dict[str, Any]:
    """Create entity display item."""
    return {
        "raw": seg,
        "type": etype,
        "type_label": entity_type_label(etype),
        "source": "ner_rr",
    }


def ner_result_to_entities(
    extract_result: dict[str, Any]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Convert NER extraction result to display and pipeline entity formats."""
    display: List[Dict[str, Any]] = []
    pipeline: List[Dict[str, Any]] = []
    seen_display: set[str] = set()
    seen_pipe: set[str] = set()

    source_items = extract_result.get("ner_items") or []

    for item in source_items:
        if not isinstance(item, dict):
            continue
        
        raw = str(item.get("raw") or item.get("span") or "").strip()
        if not raw:
            continue
        
        etype = str(item.get("type") or "dis")

        dkey = f"{raw.lower()}\0{etype}"
        if dkey not in seen_display:
            seen_display.add(dkey)
            display.append(_create_display_item(raw, etype))

        pkey = raw.lower()
        if pkey not in seen_pipe:
            seen_pipe.add(pkey)
            row: Dict[str, Any] = {
                "raw": raw,
                "type": etype,
                "type_label": entity_type_label(etype),
                "source": "ner_rr",
                "parent_raw": raw,
            }
            
            for k in ("start", "end"):
                if item.get(k) is not None:
                    row[k] = item[k]
            
            pipeline.append(row)

    return display, pipeline


async def _extract_with_remote_api(ehr: str, url: str) -> dict[str, Any]:
    """Extract entities using remote NER API."""
    settings = get_settings()
    timeout = float(settings.ner_rr_api_timeout_sec)
    
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        res = await client.post(url, json={"text": ehr})
        res.raise_for_status()
        data = res.json()
    
    if not isinstance(data, dict):
        raise ValueError("NER API returned non-JSON object")
    
    return data


async def extract_with_ner_rr(
    ehr: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], dict[str, Any]]:
    """Extract entities using ner_rr module (local or remote)."""
    settings = get_settings()
    api_url = settings.ner_rr_api_url.strip()
    
    if api_url:
        result = await _extract_with_remote_api(ehr, api_url)
        display, pipeline = ner_result_to_entities(result)
        return display, pipeline, result

    def _run() -> dict[str, Any]:
        _ensure_ner_rr_path()
        from test import extract_medical_entities
        return extract_medical_entities(ehr)

    result = await asyncio.to_thread(_run)
    display, pipeline = ner_result_to_entities(result)
    return display, pipeline, result
