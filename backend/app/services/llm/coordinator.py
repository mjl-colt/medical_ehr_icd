from __future__ import annotations

import json
from typing import Any, AsyncIterator, Dict, List
from app.core import prompts
from app.core.config import get_settings
from app.services.icd import icd_catalog
from app.services.utils import jsonutil
from app.services import openai_client
from app.services.ranking.rank_fusion import fuse_rankings
from app.services.llm.base import _rank_context_suffix, _use_prompt_v2, _with_system, llm_json_from_user_prompt

async def coordinator_codes(
    ehr: str,
    *,
    expert_rank: List[Dict[str, Any]],
    clinician_rank: List[Dict[str, Any]],
    outpatient_rank: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """按配置使用 LLM 或确定性算法综合多视角排序。"""
    s = get_settings()
    strategy = str(getattr(s, "coordinator_strategy", "llm"))
    min_codes = int(getattr(s, "final_code_min", 2))
    max_codes = int(getattr(s, "final_code_max", 5))
    rankings = {
        "expert": expert_rank,
        "clinician": clinician_rank,
        "outpatient": outpatient_rank,
    }

    pool: dict[str, dict[str, Any]] = {}
    original_order: list[str] = []
    for ranked_list in rankings.values():
        for x in ranked_list:
            code = str(x.get("code", "")).strip()
            if not code:
                continue
            if code not in original_order:
                original_order.append(code)
            cur = pool.get(code)
            cur_score = float(cur.get("score", -1.0)) if cur else -1.0
            try:
                new_score = float(x.get("score", 0.0))
            except (TypeError, ValueError):
                new_score = 0.0
            if cur is None or new_score > cur_score:
                pool[code] = {**x, "score": new_score}

    pool_list = sorted(pool.values(), key=lambda x: -float(x.get("score", 0.0)))
    if not pool_list:
        return {"codes": []}

    valid_csv = icd_catalog.all_valid_codes()
    allowed_pool = set(pool) & valid_csv
    if not allowed_pool:
        return {"codes": []}

    if strategy != "llm":
        return {
            "codes": fuse_rankings(
                rankings,
                strategy=strategy,
                allowed_codes=allowed_pool,
                min_codes=min_codes,
                max_codes=max_codes,
                rrf_k=int(getattr(s, "coordinator_rrf_k", 60)),
                original_order=original_order,
            ),
        }

    tpl = prompts.COORDINATOR_CODES_V2 if _use_prompt_v2() else prompts.COORDINATOR_CODES_V1
    prompt = tpl.format(
        ehr=ehr[:5000],
        expert_json=json.dumps(expert_rank[:8], ensure_ascii=False)[:4000],
        clinician_json=json.dumps(clinician_rank[:8], ensure_ascii=False)[:4000],
        outpatient_json=json.dumps(outpatient_rank[:8], ensure_ascii=False)[:4000],
        pool_json=json.dumps(pool_list[:16], ensure_ascii=False)[:8000],
    )
    prompt = prompt + _rank_context_suffix()
    data = await llm_json_from_user_prompt(prompt, temperature=0.1)
    pool_by_code = {str(x.get("code", "")).strip(): x for x in pool_list if x.get("code")}

    def _fallback_slice() -> List[Dict[str, Any]]:
        fb: List[Dict[str, Any]] = []
        for x in pool_list:
            if len(fb) >= max_codes:
                break
            code = str(x.get("code", "")).strip()
            if not code or code not in allowed_pool:
                continue
            fb.append(
                {
                    "code": code,
                    "name": str(x.get("name", "") or code),
                    "confidence": max(0.0, min(1.0, float(x.get("score", 0.55)))),
                    "reason": str(x.get("match_reason", "检索候选回退"))[:200],
                },
            )
        return fb

    if isinstance(data, dict) and isinstance(data.get("codes"), list):
        filtered: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for c in data["codes"]:
            if not isinstance(c, dict):
                continue
            code = str(c.get("code", "")).strip()
            if code not in allowed_pool or code in seen:
                continue
            seen.add(code)
            prow = pool_by_code[code]
            try:
                conf = float(c.get("confidence", 0.6))
            except (TypeError, ValueError):
                conf = 0.6
            filtered.append(
                {
                    "code": code,
                    "name": str(prow.get("name") or c.get("name") or code),
                    "confidence": max(0.0, min(1.0, conf)),
                    "reason": str(c.get("reason") or "模型输出").strip() or "模型输出",
                },
            )
            if len(filtered) >= max_codes:
                break
        if filtered:
            if len(filtered) < min_codes:
                for fallback in _fallback_slice():
                    if fallback["code"] not in seen:
                        filtered.append(fallback)
                        seen.add(fallback["code"])
                    if len(filtered) >= min(min_codes, max_codes):
                        break
            return {"codes": filtered[:max_codes]}
    return {"codes": _fallback_slice()}

async def stream_encoding_rationale(
    ehr: str,
    codes: List[Dict[str, Any]],
    pool: List[Dict[str, Any]],
) -> AsyncIterator[str]:
    """协调员选定编码后，面向用户的自然语言解释（SSE token 流）。"""
    if not codes:
        yield (
            "未生成具体 ICD 条目：检索候选为空或未通过模型筛选。"
            "可尝试补充明确诊断名称、检查结论或手术操作，并适当缩短单次输入长度后重试。"
        )
        return
    codes_summary = json.dumps(codes, ensure_ascii=False)[:4000]
    pool_brief = json.dumps(pool[:24], ensure_ascii=False)[:6000]
    user = prompts.RATIONALE_STREAM_V1.format(
        codes_summary=codes_summary,
        pool_brief=pool_brief,
        ehr_excerpt=ehr[:3500],
    )
    msgs = _with_system(user)
    async for piece in openai_client.chat_completion_text_stream(msgs, temperature=0.35):
        if piece:
            yield piece
