from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

from app.core import prompts
from app.core.config import get_settings
from app.services.utils import jsonutil
from app.services import openai_client
from app.services.ablation.ablation_metrics import get_recorder
from app.services.llm.base import _filter_rank_items, _rank_context_suffix, _use_prompt_v2, _with_system, llm_json_from_user_prompt


def _get_coarse_rank_prompt(variant: str) -> str:
    """Get coarse ranking prompt template by variant."""
    templates = {
        "v1": prompts.COARSE_RANK_V1,
        "v2_no_example": prompts.COARSE_RANK_V2_NO_EXAMPLE,
        "v2_example": prompts.COARSE_RANK_V2_EXAMPLE,
    }
    if variant not in templates:
        raise ValueError(f"Unknown coarse rank prompt variant: {variant}")
    return templates[variant]


async def coarse_rank_group(
    ehr_excerpt: str,
    candidates: List[Dict[str, Any]],
    *,
    top_k: int = 4,
    temperature: float = 0.15,
    prompt_variant: str = "v2_example",
) -> List[Dict[str, Any]]:
    """Rank a single group of candidates using LLM."""
    if not candidates or top_k <= 0:
        return []

    from app.services.icd.icd_retrieval import validate_llm_rank_result

    prompt = _get_coarse_rank_prompt(prompt_variant).format(
        ehr_excerpt=ehr_excerpt[:3000],
        candidates_json=json.dumps(candidates, ensure_ascii=False)[:8000],
        top_k=min(int(top_k), len(candidates)),
    )
    
    messages = _with_system(prompt)
    raw = await openai_client.chat_completion_text(
        messages,
        stream=get_settings().llm_json_use_stream,
        temperature=temperature,
    )
    
    try:
        data = jsonutil.parse_json_lenient(raw)
    except (json.JSONDecodeError, ValueError):
        try:
            data = jsonutil.parse_json_block(raw)
        except (json.JSONDecodeError, ValueError):
            return candidates[:top_k]

    return validate_llm_rank_result(data, candidates, top_k=top_k)


async def coarse_rank_batch(
    ehr_text: str,
    candidates: List[Dict[str, Any]],
    *,
    temperature: float = 0.15,
) -> List[Dict[str, Any]]:
    """Perform parallel coarse ranking on grouped candidates."""
    if not candidates:
        return []

    from app.services.icd.icd_retrieval import group_candidates_for_coarse_rank, merge_group_results

    s = get_settings()
    result = group_candidates_for_coarse_rank(
        candidates,
        threshold=int(getattr(s, "coarse_rank_threshold", 10)),
        target_total=int(getattr(s, "coarse_rank_target_total", 10)),
        min_per_group=int(getattr(s, "coarse_rank_min_per_group", 3)),
        max_group_size=int(getattr(s, "coarse_rank_group_size", 10)),
        selection_mode=str(getattr(s, "coarse_rank_selection_mode", "target")),
        fixed_top_k=int(getattr(s, "coarse_rank_top_k", 4)),
        strategy=str(getattr(s, "coarse_rank_grouping_strategy", "random")),
        seed=int(getattr(s, "coarse_rank_random_seed", 0)),
    )

    if result is None:
        return candidates

    groups, top_k_per_group = result
    prompt_variant = str(getattr(s, "coarse_rank_prompt_variant", "v2_example"))
    
    recorder = get_recorder()
    recorder.record("coarse.groups", {
        "groups": [list(group) for group in groups],
        "top_k_per_group": top_k_per_group,
        "prompt_variant": prompt_variant,
    })
    
    started = time.perf_counter()

    async def _rank_one(ehr: str, group: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            return await coarse_rank_group(ehr, group, top_k=top_k_per_group, 
                                          temperature=temperature, prompt_variant=prompt_variant)
        except Exception:
            return group[:top_k_per_group]

    all_results = await asyncio.gather(*[_rank_one(ehr_text, group) for group in groups])
    merged = merge_group_results(list(all_results), top_k_per_group=top_k_per_group)
    
    recorder.record("coarse.output", {
        "group_results": list(all_results),
        "candidates": list(merged),
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
    })
    
    return merged


async def expert_rank(ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expert perspective ranking of ICD candidates."""
    if not candidates:
        return []
    
    tpl = prompts.EXPERT_RANK_V2 if _use_prompt_v2() else prompts.EXPERT_RANK_V1
    prompt = tpl.format(
        ehr=ehr[:4000],
        candidates_json=json.dumps(candidates, ensure_ascii=False)[:12000],
    ) + _rank_context_suffix()
    
    data = await llm_json_from_user_prompt(prompt)
    
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return _filter_rank_items(data["items"], candidates)
    return _filter_rank_items([], candidates)


async def clinician_rank(ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Clinical physician perspective ranking of ICD candidates."""
    if not candidates:
        return []
    
    tpl = prompts.CLINICIAN_RANK_V2 if _use_prompt_v2() else prompts.CLINICIAN_RANK_V1
    prompt = tpl.format(
        ehr=ehr[:4000],
        candidates_json=json.dumps(candidates, ensure_ascii=False)[:8000],
    ) + _rank_context_suffix()
    
    data = await llm_json_from_user_prompt(prompt)
    
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return _filter_rank_items(data["items"], candidates)
    return _filter_rank_items([], candidates)


async def outpatient_rank(ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Outpatient physician perspective ranking of ICD candidates."""
    if not candidates:
        return []
    
    tpl = prompts.OUTPATIENT_RANK_V2 if _use_prompt_v2() else prompts.OUTPATIENT_RANK_V1
    prompt = tpl.format(
        ehr=ehr[:4000],
        candidates_json=json.dumps(candidates, ensure_ascii=False)[:8000],
    ) + _rank_context_suffix()
    
    data = await llm_json_from_user_prompt(prompt)
    
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return _filter_rank_items(data["items"], candidates)
    return _filter_rank_items([], candidates)
