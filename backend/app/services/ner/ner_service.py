"""Medical entity extraction service: prioritizes ner_rr, falls back to LLM + rules."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.core.config import get_settings
from app.core.logger import get_logger
from app.services.ner import ner_hf, ner_rules
from app.services import llm as pipeline_llm
from app.services.ner.ner_rr_bridge import entity_type_label

logger = get_logger("ner_service")


def _normalize_key(raw: str) -> str:
    """Generate normalized key for deduplication."""
    return raw.strip().lower()[:120]


def merge_entities(
    llm_entities: List[Dict[str, Any]],
    rule_entities: List[Dict[str, Any]],
    hf_entities: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge entities from multiple sources with priority-based deduplication."""
    combined: List[Dict[str, Any]] = []

    for e in llm_entities:
        combined.append({**e, "source": e.get("source") or "llm"})

    combined.extend(rule_entities)
    combined.extend(hf_entities)

    combined.sort(
        key=lambda x: ner_rules.rule_priority(str(x.get("source", "llm"))),
        reverse=True,
    )

    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    
    for e in combined:
        raw = str(e.get("raw", "")).strip()
        if not raw:
            continue
        
        key = _normalize_key(raw)
        if key in seen:
            continue
        
        seen.add(key)
        out.append({
            "raw": raw,
            "type": str(e.get("type", "disease")),
            "source": str(e.get("source", "merged")),
            "start": e.get("start"),
            "end": e.get("end"),
            "section": e.get("section"),
        })
        
        if len(out) >= 18:
            break
    
    return out


async def extract_entities_full(ehr: str) -> List[Dict[str, Any]]:
    """Extract entities for ICD pipeline use only."""
    _, pipeline, _ = await extract_entities_with_display(ehr)
    return pipeline


async def extract_entities_with_display(
    ehr: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], dict[str, Any] | None]:
    """
    Extract entities with both display and pipeline formats.
    Returns: (entity_display, pipeline_entities, ner_raw)
    """
    settings = get_settings()
    
    if settings.ner_use_local_rr:
        from app.services.ner.ner_rr_bridge import extract_with_ner_rr
        
        try:
            display, pipeline, raw = await extract_with_ner_rr(ehr)
            return display, pipeline, raw
        except Exception as exc:
            logger.exception("ner_rr extraction failed")
            raise RuntimeError(f"ner_rr entity extraction failed: {exc}") from exc

    llm_task = pipeline_llm.extract_entities(ehr)
    rule_entities = ner_rules.extract_rule_entities(ehr)
    hf_entities = ner_hf.extract_hf_entities(ehr) if settings.ner_use_hf else []
    
    llm_entities = await llm_task
    for x in llm_entities:
        x.setdefault("source", "llm")
    
    merged = merge_entities(llm_entities, rule_entities, hf_entities)
    
    display = [{**e, "type_label": entity_type_label(str(e.get("type", "disease")))} for e in merged]
    
    return display, merged, None
