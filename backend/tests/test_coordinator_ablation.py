from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import pipeline_llm


def _rank(code: str, score: float) -> dict:
    return {"code": code, "name": code, "score": score}


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["average", "max", "rrf", "vote"])
async def test_coordinator_dispatches_deterministic_strategies(monkeypatch, strategy):
    settings = SimpleNamespace(
        coordinator_strategy=strategy,
        coordinator_rrf_k=60,
        final_code_min=2,
        final_code_max=3,
    )
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline_llm.icd_catalog, "all_valid_codes", lambda: {"A", "B", "C"})

    result = await pipeline_llm.coordinator_codes(
        "ehr",
        expert_rank=[_rank("A", 0.9), _rank("B", 0.7)],
        clinician_rank=[_rank("B", 0.95), _rank("A", 0.6)],
        outpatient_rank=[_rank("C", 0.85)],
    )

    assert 2 <= len(result["codes"]) <= 3
    assert all(code["code"] in {"A", "B", "C"} for code in result["codes"])


@pytest.mark.asyncio
async def test_llm_coordinator_filters_duplicates_and_honors_max(monkeypatch):
    settings = SimpleNamespace(
        coordinator_strategy="llm",
        coordinator_rrf_k=60,
        final_code_min=2,
        final_code_max=2,
        llm_prompt_variant="v1",
    )
    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline_llm.icd_catalog, "all_valid_codes", lambda: {"A", "B", "C"})

    async def fake_llm(*args, **kwargs):
        return {"codes": [
            {"code": "A", "confidence": 0.9, "reason": "a"},
            {"code": "A", "confidence": 0.8, "reason": "dup"},
            {"code": "B", "confidence": 0.7, "reason": "b"},
            {"code": "C", "confidence": 0.6, "reason": "c"},
        ]}

    monkeypatch.setattr(pipeline_llm, "llm_json_from_user_prompt", fake_llm)
    result = await pipeline_llm.coordinator_codes(
        "ehr",
        expert_rank=[_rank("A", 0.9), _rank("B", 0.8), _rank("C", 0.7)],
        clinician_rank=[],
        outpatient_rank=[],
    )

    assert [row["code"] for row in result["codes"]] == ["A", "B"]
