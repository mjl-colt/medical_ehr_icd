from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List
from app.core import prompts
from app.services.llm.base import _ner_items_from_json, llm_json_from_user_prompt

async def extract_entities(ehr: str) -> List[Dict[str, Any]]:
    trimmed = ehr.strip()
    prompt = prompts.NER_EXTRACT_V1.format(ehr=ehr[:12000])
    data = await llm_json_from_user_prompt(prompt)
    out = _ner_items_from_json(data)
    for x in out:
        x.setdefault("source", "llm")
    if not out and len(trimmed) > 20:
        data2 = await llm_json_from_user_prompt(
            prompts.NER_BROAD_FALLBACK_V1.format(ehr=ehr[:12000]),
            temperature=0.18,
        )
        out = _ner_items_from_json(data2)
        for x in out:
            x["source"] = "llm_broad"
    return out
