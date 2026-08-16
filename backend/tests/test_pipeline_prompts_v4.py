from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.core import prompts
from app.agents import nodes
from app.services import pipeline_llm


def _candidate(index: int) -> dict:
    return {
        "code": f"E11.{900 + index:03d}",
        "name": f"候选疾病{index}",
        "score": round(0.99 - index * 0.03, 4),
        "rrf_score": 999.0,
        "match_reason": "不应进入专家提示词的检索审计字段",
    }


def _settings(**overrides):
    values = {
        "icd_pipeline_prompt_variant": "v3",
        "llm_json_use_stream": False,
        "knowledge_card_llm_thinking": False,
        "ehr_max_chars": 32000,
        "knowledge_card_batch_max_chars_v4": 60000,
        "medical_kb_pg_url": "",
        "medical_kb_top_k": 0,
        "final_code_min": 2,
        "final_code_max": 5,
        "coordinator_output_min_v4": 1,
        "coordinator_output_max_v4": 7,
        "llm_structured_repair_attempts_v4": 0,
        "coarse_rank_threshold_v4": 15,
        "coarse_rank_target_total_v4": 12,
        "coarse_rank_min_output_v4": 10,
        "coarse_rank_max_output_v4": 15,
        "coarse_rank_group_size_v4": 10,
        "coarse_rank_parallel_workers_v4": 6,
        "coarse_rank_prompt_variant": "v2_example",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_v3_prompts_define_compact_strict_json_contracts_and_few_shots():
    card = prompts.KNOWLEDGE_CARDS_RETRIEVAL_V3
    coarse = prompts.COARSE_RANK_V3
    expert_prompts = [
        prompts.EXPERT_RANK_V3,
        prompts.CLINICIAN_RANK_V3,
        prompts.OUTPATIENT_RANK_V3,
    ]
    coordinator = prompts.COORDINATOR_CODES_V3

    assert "semantic_query" in card and "keyword_queries" in card
    assert "modifier_queries" not in card and "avoid_terms" not in card
    assert "1-5" in card or "1～5" in card
    assert "示例" in card

    assert "quota" in coarse and "score" in coarse and "示例" in coarse
    for template in expert_prompts:
        assert "全部" in template
        assert "score" in template
        assert "示例" in template
        assert "reason" not in template

    assert "1-7" in coordinator or "1～7" in coordinator
    assert "expert_rank" in coordinator
    assert "clinician_rank" in coordinator
    assert "outpatient_rank" in coordinator
    assert "confidence" in coordinator and "evidence" in coordinator


def test_v3_fine_rank_plan_forces_same_candidate_pool_in_independent_parallel_mode(
    monkeypatch: pytest.MonkeyPatch,
):
    settings = _settings(
        fine_rank_mode="cascade",
        fine_rank_agents_list=("expert", "clinician", "outpatient"),
        fine_rank_order_list=("outpatient", "clinician", "expert"),
        fast_mode=False,
    )
    monkeypatch.setattr(nodes, "get_settings", lambda: settings)

    mode, enabled, order = nodes._fine_rank_config()

    assert mode == "independent_parallel"
    assert enabled == ("expert", "clinician", "outpatient")
    assert order == ("expert", "clinician", "outpatient")


def test_structured_card_normalization_has_only_retrieval_fields_and_renders_markdown():
    card = pipeline_llm._normalize_card_struct(
        "2型糖尿病",
        {
            "semantic_query": "患者明确存在2型糖尿病",
            "keyword_queries": [
                "2型糖尿病",
                "成人型糖尿病",
                "成人型糖尿病",
                "词3",
                "词4",
                "词5",
                "第六条必须丢弃",
            ],
            "modifier_queries": ["不得保留"],
            "avoid_terms": ["不得保留"],
            "markdown": "不得信任LLM生成的Markdown",
        },
    )

    assert set(card) == {"semantic_query", "keyword_queries", "markdown"}
    assert card["keyword_queries"] == ["2型糖尿病", "成人型糖尿病", "词3", "词4", "词5"]
    assert card["semantic_query"] == "患者明确存在2型糖尿病"
    assert "患者明确存在2型糖尿病" in card["markdown"]
    assert "成人型糖尿病" in card["markdown"]
    assert "不得信任" not in card["markdown"]
    assert "不得保留" not in card["markdown"]


def test_structured_card_parser_accepts_v3_without_llm_markdown():
    parsed = pipeline_llm._parse_knowledge_cards_structured_llm(
        '{"cards":[{"entity":"胸痛","semantic_query":"患者门诊主诉胸痛",'
        '"keyword_queries":["胸痛","胸部疼痛"]}]}',
        ["胸痛"],
    )

    assert parsed["胸痛"]["semantic_query"] == "患者门诊主诉胸痛"
    assert parsed["胸痛"]["keyword_queries"] == ["胸痛", "胸部疼痛"]
    assert "语义召回描述" in parsed["胸痛"]["markdown"]


@pytest.mark.asyncio
async def test_structured_card_batch_passes_full_ehr_and_returns_only_retrieval_fields(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    ehr = "主诉：胸痛。" + ("现病史内容" * 5000) + "__CARD_EHR_TAIL__"
    captured: list[str] = []

    async def fake_chat(messages, **kwargs):
        del kwargs
        captured.append(messages[-1]["content"])
        return (
            '{"cards":['
            '{"entity":"胸痛","semantic_query":"门诊胸痛待查",'
            '"keyword_queries":["胸痛","胸部疼痛"]},'
            '{"entity":"2型糖尿病","semantic_query":"既往2型糖尿病",'
            '"keyword_queries":["2型糖尿病"]}'
            ']}'
        )

    monkeypatch.setattr(pipeline_llm.openai_client, "chat_completion_text", fake_chat)
    cards = await pipeline_llm.knowledge_cards_batch_structured(
        ehr,
        ["胸痛", "2型糖尿病"],
    )

    assert set(cards) == {"胸痛", "2型糖尿病"}
    assert set(cards["胸痛"]) == {"semantic_query", "keyword_queries", "markdown"}
    assert cards["胸痛"]["keyword_queries"] == ["胸痛", "胸部疼痛"]
    assert "__CARD_EHR_TAIL__" in captured[0]
    assert "modifier_queries" not in captured[0]
    assert "avoid_terms" not in captured[0]


@pytest.mark.asyncio
async def test_coarse_rank_group_uses_full_ehr_minimal_candidates_and_exact_quota(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    candidates = [_candidate(i) for i in range(8)]
    ehr = "主诉：胸痛。" + ("现病史" * 5000) + "__COARSE_EHR_TAIL__"
    captured: list[str] = []

    async def fake_chat(messages, **kwargs):
        del kwargs
        captured.append(messages[-1]["content"])
        return '{"items":[' + ",".join(
            f'{{"code":"{row["code"]}","score":{0.99 - i * 0.02:.2f}}}'
            for i, row in enumerate(candidates[:3])
        ) + "]}"

    monkeypatch.setattr(pipeline_llm.openai_client, "chat_completion_text", fake_chat)
    rows = await pipeline_llm.coarse_rank_group(ehr, candidates, top_k=3)

    assert len(rows) == 3
    assert "__COARSE_EHR_TAIL__" in captured[0]
    assert "rrf_score" not in captured[0]
    assert "不应进入专家提示词" not in captured[0]
    assert '"quota": 3' in captured[0]


@pytest.mark.asyncio
async def test_hierarchical_coarse_batch_converges_to_twelve_with_six_way_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    candidates = [_candidate(i) for i in range(151)]
    active = 0
    peak = 0
    calls: list[int] = []

    async def fake_group(ehr, group, **kwargs):
        nonlocal active, peak
        assert ehr.endswith("__FULL_EHR__")
        quota = int(kwargs["top_k"])
        calls.append(quota)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.001)
        active -= 1
        return [dict(row) for row in group[:quota]]

    monkeypatch.setattr(pipeline_llm, "coarse_rank_group", fake_group)
    rows = await pipeline_llm.coarse_rank_batch("结构化门诊EHR__FULL_EHR__", candidates)

    assert len(rows) == 12
    assert peak <= 6
    assert calls[:16] == [1] * 16
    assert sorted(calls[16:]) == [6, 6]


@pytest.mark.asyncio
async def test_expert_rank_receives_full_ehr_minimal_candidates_and_returns_all_scores(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    candidates = [_candidate(i) for i in range(12)]
    ehr = "主诉：胸痛。" + ("现病史内容" * 5000) + "__EHR_TAIL_SENTINEL__"
    captured: list[str] = []

    async def fake_llm(prompt: str, **kwargs):
        del kwargs
        captured.append(prompt)
        return {
            "items": [
                {"code": row["code"], "score": round(0.99 - i * 0.03, 4)}
                for i, row in enumerate(candidates)
            ],
        }

    monkeypatch.setattr(pipeline_llm, "llm_json_from_user_prompt", fake_llm)
    rows = await pipeline_llm.expert_rank(ehr, candidates)

    assert len(rows) == 12
    assert [row["code"] for row in rows] == [row["code"] for row in candidates]
    assert all("score" in row for row in rows)
    assert "__EHR_TAIL_SENTINEL__" in captured[0]
    assert "rrf_score" not in captured[0]
    assert "不应进入专家提示词" not in captured[0]


@pytest.mark.asyncio
async def test_each_expert_repairs_missing_items_with_zero_score_fallback(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    candidates = [_candidate(i) for i in range(11)]

    async def incomplete(*args, **kwargs):
        del args, kwargs
        return {"items": [{"code": candidates[0]["code"], "score": 0.9}]}

    monkeypatch.setattr(pipeline_llm, "llm_json_from_user_prompt", incomplete)
    for ranker in (
        pipeline_llm.expert_rank,
        pipeline_llm.clinician_rank,
        pipeline_llm.outpatient_rank,
    ):
        rows = await ranker("完整EHR", candidates)
        assert len(rows) == len(candidates)
        assert {row["code"] for row in rows} == {row["code"] for row in candidates}
        assert rows[-1]["score"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_coordinator_sees_all_expert_scores_and_returns_up_to_seven(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    candidates = [_candidate(i) for i in range(12)]
    expert = [{"code": row["code"], "name": row["name"], "score": 0.9 - i * 0.02} for i, row in enumerate(candidates)]
    clinician = [{"code": row["code"], "name": row["name"], "score": 0.8 - i * 0.02} for i, row in enumerate(candidates)]
    outpatient = [{"code": row["code"], "name": row["name"], "score": 0.7 - i * 0.02} for i, row in enumerate(candidates)]
    monkeypatch.setattr(pipeline_llm.icd_catalog, "all_valid_codes", lambda: {row["code"] for row in candidates})
    ehr = "主诉和现病史。" + ("门诊记录" * 5000) + "__COORD_EHR_TAIL__"
    captured: list[str] = []

    async def fake_llm(prompt: str, **kwargs):
        del kwargs
        captured.append(prompt)
        return {
            "codes": [
                {
                    "code": row["code"],
                    "confidence": round(0.95 - i * 0.05, 4),
                    "evidence": f"证据{i}",
                }
                for i, row in enumerate(candidates[:7])
            ],
        }

    monkeypatch.setattr(pipeline_llm, "llm_json_from_user_prompt", fake_llm)
    result = await pipeline_llm.coordinator_codes(
        ehr,
        expert_rank=expert,
        clinician_rank=clinician,
        outpatient_rank=outpatient,
    )

    assert len(result["codes"]) == 7
    assert "__COORD_EHR_TAIL__" in captured[0]
    assert captured[0].count('"score"') >= 30
    assert "pool_json" not in captured[0]
    assert result["codes"][0]["reason"] == "证据0"


@pytest.mark.asyncio
async def test_coordinator_nonempty_pool_fallback_returns_at_least_one_and_at_most_seven(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: _settings())
    candidates = [_candidate(i) for i in range(12)]
    ranked = [{"code": row["code"], "name": row["name"], "score": 0.9 - i * 0.03} for i, row in enumerate(candidates)]
    monkeypatch.setattr(pipeline_llm.icd_catalog, "all_valid_codes", lambda: {row["code"] for row in candidates})

    async def empty(*args, **kwargs):
        del args, kwargs
        return {"codes": []}

    monkeypatch.setattr(pipeline_llm, "llm_json_from_user_prompt", empty)
    result = await pipeline_llm.coordinator_codes(
        "完整EHR",
        expert_rank=ranked,
        clinician_rank=ranked,
        outpatient_rank=ranked,
    )

    assert 1 <= len(result["codes"]) <= 7
    assert len(result["codes"]) == 7
