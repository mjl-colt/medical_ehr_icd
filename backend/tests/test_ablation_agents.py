from __future__ import annotations

import itertools
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.agents.nodes import clinician_step, coordinator_step, expert_step, outpatient_step
from app.services.ablation_metrics import experiment_recorder


ROLES = ("expert", "clinician", "outpatient")


def _settings(mode: str, agents=ROLES, order=ROLES, *, fast_mode=False):
    return SimpleNamespace(
        fine_rank_mode=mode,
        fine_rank_agents_list=tuple(agents),
        fine_rank_order_list=tuple(order),
        fast_mode=fast_mode,
    )


def _candidates(prefix: str = "base") -> list[dict]:
    return [{"code": f"{prefix}-1", "name": prefix, "score": 0.8}]


@pytest.mark.asyncio
async def test_disabled_agents_keep_fixed_slots_as_empty_lists():
    state = {"ehr_text": "ehr", "candidates": _candidates()}
    calls: list[str] = []

    async def rank(role, ehr, candidates):
        calls.append(role)
        return _candidates(role)

    with patch("app.agents.nodes.get_settings", return_value=_settings("independent_parallel", ("expert",), ("expert",))), \
         patch("app.services.pipeline_llm.expert_rank", side_effect=lambda e, c: rank("expert", e, c)), \
         patch("app.services.pipeline_llm.clinician_rank", side_effect=lambda e, c: rank("clinician", e, c)), \
         patch("app.services.pipeline_llm.outpatient_rank", side_effect=lambda e, c: rank("outpatient", e, c)):
        expert = await expert_step(state)
        clinician = await clinician_step(state)
        outpatient = await outpatient_step(state)

    assert expert["expert_rank"]
    assert clinician == {"clinician_rank": []}
    assert outpatient == {"outpatient_rank": []}
    assert calls == ["expert"]


@pytest.mark.asyncio
async def test_independent_serial_uses_config_order_but_same_original_input():
    original = _candidates()
    state = {"ehr_text": "ehr", "candidates": original}
    calls: list[tuple[str, list[dict]]] = []

    async def rank(role, ehr, candidates):
        calls.append((role, candidates))
        return _candidates(role)

    settings = _settings("independent_serial", order=("clinician", "expert", "outpatient"))
    with patch("app.agents.nodes.get_settings", return_value=settings), \
         patch("app.services.pipeline_llm.expert_rank", side_effect=lambda e, c: rank("expert", e, c)), \
         patch("app.services.pipeline_llm.clinician_rank", side_effect=lambda e, c: rank("clinician", e, c)), \
         patch("app.services.pipeline_llm.outpatient_rank", side_effect=lambda e, c: rank("outpatient", e, c)):
        expert = await expert_step(state)
        clinician = await clinician_step(state)
        outpatient = await outpatient_step(state)

    assert [role for role, _ in calls] == ["clinician", "expert", "outpatient"]
    assert all(items is original for _, items in calls)
    assert expert["expert_rank"][0]["code"] == "expert-1"
    assert clinician["clinician_rank"][0]["code"] == "clinician-1"
    assert outpatient["outpatient_rank"][0]["code"] == "outpatient-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("order", list(itertools.permutations(ROLES)))
async def test_cascade_supports_all_six_orders_and_chains_outputs(order):
    original = _candidates()
    state = {"ehr_text": "ehr", "candidates": original}
    calls: list[tuple[str, str]] = []

    async def rank(role, ehr, candidates):
        calls.append((role, candidates[0]["code"]))
        return _candidates(role)

    settings = _settings("cascade", order=order)
    with patch("app.agents.nodes.get_settings", return_value=settings), \
         patch("app.services.pipeline_llm.expert_rank", side_effect=lambda e, c: rank("expert", e, c)), \
         patch("app.services.pipeline_llm.clinician_rank", side_effect=lambda e, c: rank("clinician", e, c)), \
         patch("app.services.pipeline_llm.outpatient_rank", side_effect=lambda e, c: rank("outpatient", e, c)):
        await expert_step(state)
        await clinician_step(state)
        await outpatient_step(state)

    assert [role for role, _ in calls] == list(order)
    assert calls[0][1] == "base-1"
    for index in range(1, len(calls)):
        assert calls[index][1] == f"{order[index - 1]}-1"


@pytest.mark.asyncio
async def test_fast_mode_does_not_create_outpatient_call():
    state = {"ehr_text": "ehr", "candidates": _candidates()}
    calls: list[str] = []

    async def rank(role, ehr, candidates):
        calls.append(role)
        return _candidates(role)

    settings = _settings("independent_parallel", fast_mode=True)
    with patch("app.agents.nodes.get_settings", return_value=settings), \
         patch("app.services.pipeline_llm.expert_rank", side_effect=lambda e, c: rank("expert", e, c)), \
         patch("app.services.pipeline_llm.clinician_rank", side_effect=lambda e, c: rank("clinician", e, c)), \
         patch("app.services.pipeline_llm.outpatient_rank", side_effect=lambda e, c: rank("outpatient", e, c)):
        await expert_step(state)
        await clinician_step(state)
        outpatient = await outpatient_step(state)

    assert set(calls) == {"expert", "clinician"}
    assert outpatient == {"outpatient_rank": []}


@pytest.mark.asyncio
async def test_fine_and_coordinator_record_sidecar_events():
    state = {"ehr_text": "ehr", "candidates": _candidates()}

    async def rank(ehr, candidates):
        return list(candidates)

    async def coordinate(*args, **kwargs):
        return {"codes": [{"code": "base-1", "name": "base", "confidence": 0.8, "reason": "x"}]}

    settings = _settings("independent_parallel")
    with patch("app.agents.nodes.get_settings", return_value=settings), \
         patch("app.services.pipeline_llm.expert_rank", side_effect=rank), \
         patch("app.services.pipeline_llm.clinician_rank", side_effect=rank), \
         patch("app.services.pipeline_llm.outpatient_rank", side_effect=rank), \
         patch("app.services.pipeline_llm.coordinator_codes", side_effect=coordinate), \
         experiment_recorder() as recorder:
        state.update(await expert_step(state))
        state.update(await clinician_step(state))
        state.update(await outpatient_step(state))
        await coordinator_step(state, fast_mode=False)

    stages = [event["stage"] for event in recorder.snapshot()["events"]]
    assert stages == ["fine.plan", "fine.output", "coordinator.output"]
