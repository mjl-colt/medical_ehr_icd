from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def settings(**overrides):
    return Settings(_env_file=None, **overrides)


def test_retrieval_mode_auto_keeps_legacy_rag_switch():
    assert settings(icd_retrieval_mode="auto", icd_rag_enabled=False).icd_retrieval_mode_effective == "csv"
    assert settings(icd_retrieval_mode="auto", icd_rag_enabled=True).icd_retrieval_mode_effective == "dual"


def test_explicit_retrieval_mode_overrides_legacy_switch():
    assert settings(icd_retrieval_mode="rag", icd_rag_enabled=False).icd_retrieval_mode_effective == "rag"
    assert settings(icd_retrieval_mode="csv", icd_rag_enabled=True).icd_retrieval_mode_effective == "csv"


def test_legacy_merge_floor_remains_compatible():
    s = settings(icd_merge_min_score=None, icd_rag_merge_min_score=0.21)
    assert s.icd_merge_min_score_effective == pytest.approx(0.21)
    s2 = settings(icd_merge_min_score=0.16, icd_rag_merge_min_score=0.21)
    assert s2.icd_merge_min_score_effective == pytest.approx(0.16)


@pytest.mark.parametrize("value", ["bad", "csv,rag", ""])
def test_invalid_retrieval_mode_rejected(value):
    with pytest.raises(ValidationError):
        settings(icd_retrieval_mode=value)


@pytest.mark.parametrize("value", ["bad", "silent"])
def test_invalid_rag_unavailable_policy_rejected(value):
    with pytest.raises(ValidationError):
        settings(icd_rag_unavailable_policy=value)


def test_agent_subset_and_order_are_parsed_and_validated():
    s = settings(
        fine_rank_mode="cascade",
        fine_rank_agents="expert,clinician",
        fine_rank_order="clinician,expert",
    )
    assert s.fine_rank_agents_list == ("expert", "clinician")
    assert s.fine_rank_order_list == ("clinician", "expert")


@pytest.mark.parametrize(
    "agents,order",
    [
        ("expert,expert", "expert"),
        ("expert,bad", "expert,bad"),
        ("expert,clinician", "expert"),
        ("expert", "expert,clinician"),
    ],
)
def test_invalid_agent_configuration_rejected(agents, order):
    with pytest.raises(ValidationError):
        settings(fine_rank_agents=agents, fine_rank_order=order)


@pytest.mark.parametrize("mode", ["independent_parallel", "independent_serial", "cascade"])
def test_fine_rank_modes_are_supported(mode):
    assert settings(fine_rank_mode=mode).fine_rank_mode == mode


@pytest.mark.parametrize("strategy", ["llm", "average", "max", "rrf", "vote"])
def test_coordinator_strategies_are_supported(strategy):
    assert settings(coordinator_strategy=strategy).coordinator_strategy == strategy


def test_numeric_bounds_reject_invalid_experiment_cells():
    with pytest.raises(ValidationError):
        settings(icd_recall_pool_size=0)
    with pytest.raises(ValidationError):
        settings(coarse_rank_group_size=0)
    with pytest.raises(ValidationError):
        settings(coarse_rank_min_per_group=0)
    with pytest.raises(ValidationError):
        settings(icd_rag_min_similarity=1.1)
    with pytest.raises(ValidationError):
        settings(final_code_min=6, final_code_max=5)
    with pytest.raises(ValidationError):
        settings(final_code_min=1)
    with pytest.raises(ValidationError):
        settings(final_code_max=6)
