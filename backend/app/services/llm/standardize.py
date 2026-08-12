from __future__ import annotations

import json
from typing import Any, Dict, List

from app.core import prompts
from app.services.llm.base import llm_json_from_user_prompt, normalized_entities_from_map


async def standardize_entities(
    entities: List[Dict[str, Any]], 
    *, 
    enable_llm: bool = False
) -> List[Dict[str, Any]]:
    """Standardize medical entities using LLM normalization if enabled."""
    if not entities:
        return []
    
    if not enable_llm:
        return normalized_entities_from_map(entities)

    prompt = prompts.STANDARDIZE_V1.format(
        entities_json=json.dumps(entities, ensure_ascii=False)[:8000]
    )
    
    data = await llm_json_from_user_prompt(prompt)
    
    norm_map = {}
    if isinstance(data, list):
        norm_map = {
            str(x.get("raw", "")): str(x.get("normalized", "")).strip()
            for x in data
            if isinstance(x, dict)
        }
    
    return normalized_entities_from_map(entities, norm_map)
