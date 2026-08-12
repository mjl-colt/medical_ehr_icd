from __future__ import annotations

import json
from typing import Any, Dict, List

from app.core import prompts
from app.core.config import get_settings
from app.services.utils import jsonutil
from app.services import openai_client


def _with_system(user_content: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": prompts.ICD_SYSTEM_V1},
        {"role": "user", "content": user_content},
    ]


def _use_prompt_v2() -> bool:
    return get_settings().llm_prompt_variant.strip().lower() == "v2"


def _rank_context_suffix() -> str:
    return f"\n\n——\n{prompts.CANDIDATE_FIELD_LEGEND}\n\n{prompts.CLINICAL_CODING_HINTS_V1}"

def _filter_rank_items(
    items_llm: List[Dict[str, Any]],
    reference: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Filter and validate LLM ranking output against reference candidates."""
    code_map = {str(r.get("code", "")).strip(): r for r in reference if r.get("code")}
    allowed = set(code_map.keys())
    
    out: List[Dict[str, Any]] = []
    for x in items_llm:
        if not isinstance(x, dict):
            continue
        code = str(x.get("code", "")).strip()
        if code not in allowed:
            continue
        
        ref = code_map[code]
        score = max(0.0, min(1.0, float(x.get("score", 0.5))))
        out.append({
            "code": code,
            "name": str(x.get("name") or ref.get("name") or code),
            "score": score,
        })
    
    if out:
        return out[:10]
    
    return [{
        "code": str(c.get("code", "")),
        "name": str(c.get("name", "")),
        "score": float(c.get("score", 0.45)),
    } for c in reference[:8] if c.get("code")]


def _coerce_json_to_list(data: Any) -> List[Any]:
    """Extract list from various JSON response formats."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("entities", "items", "data", "result", "mentions"):
            v = data.get(key)
            if isinstance(v, list):
                return v
    return []


def _ner_items_from_json(data: Any) -> List[Dict[str, Any]]:
    """Parse NER entities from JSON response."""
    rows = _coerce_json_to_list(data)
    out: List[Dict[str, Any]] = []
    
    for item in rows[:14]:
        if not isinstance(item, dict):
            continue
        
        raw = str(item.get("raw") or item.get("text") or item.get("mention") or item.get("span") or "").strip()
        if not raw:
            continue
        
        row: Dict[str, Any] = {"raw": raw, "type": str(item.get("type", "disease"))}
        
        for key in ("start", "end"):
            if item.get(key) is not None:
                try:
                    row[key] = int(item[key])
                except (TypeError, ValueError):
                    pass
        
        if item.get("source"):
            row["source"] = str(item["source"])
        
        out.append(row)
    
    return out


async def llm_json_from_user_prompt(user_prompt: str, *, temperature: float = 0.12) -> Any:
    """Call LLM with JSON mode and parse response."""
    s = get_settings()
    msgs = _with_system(user_prompt)
    text = await openai_client.chat_completion_text(
        msgs,
        stream=s.llm_json_use_stream,
        temperature=temperature,
    )
    
    try:
        return jsonutil.parse_json_lenient(text)
    except (json.JSONDecodeError, ValueError):
        try:
            return jsonutil.parse_json_block(text)
        except (json.JSONDecodeError, ValueError):
            return []


def normalized_entities_from_map(
    entities: List[Dict[str, Any]], 
    norm_map: Dict[str, str] | None = None
) -> List[Dict[str, Any]]:
    """Build normalized entities list from NER output and optional normalization map."""
    out: List[Dict[str, Any]] = []
    
    for e in entities:
        raw = e["raw"]
        norm = norm_map.get(raw, raw) if norm_map else raw
        
        row: Dict[str, Any] = {
            "raw": raw,
            "normalized": norm or raw,
            "type": str(e.get("type", "disease")),
        }
        
        for k in ("source", "start", "end", "section"):
            if k in e:
                row[k] = e[k]
        
        out.append(row)
    
    return out
