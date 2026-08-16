from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core import prompts
from app.services import icd_retrieval, pipeline_llm


CODE = "Z41.100x007"
NAME = "眉凹陷整形"


def _settings(**overrides):
    values = {
        "icd_pipeline_prompt_variant": "v3",
        "ehr_max_chars": 32000,
        "llm_json_use_stream": False,
        "llm_structured_repair_attempts_v4": 0,
        "coordinator_strategy": "llm",
        "coordinator_output_min_v4": 1,
        "coordinator_output_max_v4": 7,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _candidate(score: float = 0.9) -> dict:
    return {"code": CODE, "name": NAME, "score": score}


def test_v3_ranking_prompts_require_name_in_every_output_schema():
    templates = [
        prompts.COARSE_RANK_V3,
        prompts.EXPERT_RANK_V3,
        prompts.CLINICIAN_RANK_V3,
        prompts.OUTPATIENT_RANK_V3,
        prompts.COORDINATOR_CODES_V3,
    ]

    for template in templates:
        schema_section = template.split("示例输入", 1)[0]
        assert '"name"' in schema_section
        assert "规范疾病描述" in template


def test_coarse_validator_overrides_hallucinated_name_with_canonical_candidate_name():
    rows = icd_retrieval.validate_llm_rank_result(
        {
            "items": [
                {"code": CODE, "name": "模型错误改写的疾病", "score": 0.93},
            ],
        },
        [_candidate()],
        top_k=1,
    )

    assert rows == [{"code": CODE, "name": NAME, "score": 0.93}]


@pytest.mark.asyncio
async def test_coarse_prompt_and_output_carry_code_and_canonical_name(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    captured: list[str] = []

    async def fake_chat(messages, **kwargs):
        del kwargs
        captured.append(messages[-1]["content"])
        return (
            '{"items":[{"code":"Z41.100x007",'
            '"name":"模型错误改写的疾病","score":0.93}]}'
        )

    monkeypatch.setattr(pipeline_llm.openai_client, "chat_completion_text", fake_chat)
    rows = await pipeline_llm.coarse_rank_group(
        "主诉：眉凹陷，拟行整形。",
        [_candidate()],
        top_k=1,
    )

    assert f'"code": "{CODE}"' in captured[0]
    assert f'"name": "{NAME}"' in captured[0]
    assert rows[0]["code"] == CODE
    assert rows[0]["name"] == NAME
    assert rows[0]["score"] == pytest.approx(0.93)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ranker",
    [
        pipeline_llm.expert_rank,
        pipeline_llm.clinician_rank,
        pipeline_llm.outpatient_rank,
    ],
)
async def test_each_expert_input_and_output_carry_canonical_name(
    monkeypatch: pytest.MonkeyPatch,
    ranker,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    captured: list[str] = []

    async def fake_llm(prompt: str, **kwargs):
        del kwargs
        captured.append(prompt)
        return {
            "items": [
                {"code": CODE, "name": "模型错误改写的疾病", "score": 0.91},
            ],
        }

    monkeypatch.setattr(pipeline_llm, "llm_json_from_user_prompt", fake_llm)
    rows = await ranker("主诉：眉凹陷，拟行整形。", [_candidate()])

    assert f'"code": "{CODE}"' in captured[0]
    assert f'"name": "{NAME}"' in captured[0]
    assert rows == [{"code": CODE, "name": NAME, "score": 0.91}]


@pytest.mark.asyncio
async def test_coordinator_input_and_output_carry_canonical_name(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    monkeypatch.setattr(pipeline_llm.icd_catalog, "all_valid_codes", lambda: {CODE})
    captured: list[str] = []

    async def fake_llm(prompt: str, **kwargs):
        del kwargs
        captured.append(prompt)
        return {
            "codes": [
                {
                    "code": CODE,
                    "name": "模型错误改写的疾病",
                    "confidence": 0.90,
                    "evidence": "EHR记载眉凹陷并拟行相应整形处理",
                },
            ],
        }

    monkeypatch.setattr(pipeline_llm, "llm_json_from_user_prompt", fake_llm)
    result = await pipeline_llm.coordinator_codes(
        "主诉：眉凹陷，拟行整形。",
        expert_rank=[_candidate(0.91)],
        clinician_rank=[_candidate(0.88)],
        outpatient_rank=[_candidate(0.90)],
    )

    assert captured[0].count(f'"name": "{NAME}"') == 3
    assert result["codes"] == [
        {
            "code": CODE,
            "name": NAME,
            "confidence": 0.90,
            "reason": "EHR记载眉凹陷并拟行相应整形处理",
        },
    ]


@pytest.mark.asyncio
async def test_coordinator_fallback_preserves_canonical_name(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    monkeypatch.setattr(pipeline_llm.icd_catalog, "all_valid_codes", lambda: {CODE})

    async def empty(*args, **kwargs):
        del args, kwargs
        return {"codes": []}

    monkeypatch.setattr(pipeline_llm, "llm_json_from_user_prompt", empty)
    result = await pipeline_llm.coordinator_codes(
        "主诉：眉凹陷，拟行整形。",
        expert_rank=[_candidate(0.91)],
        clinician_rank=[_candidate(0.88)],
        outpatient_rank=[_candidate(0.90)],
    )

    assert result["codes"][0]["code"] == CODE
    assert result["codes"][0]["name"] == NAME
