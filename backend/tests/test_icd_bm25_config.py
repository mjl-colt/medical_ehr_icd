from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _settings(**overrides):
    return Settings(_env_file=None, **overrides)


def test_bm25_and_dual_rrf_defaults_include_v4_production_contract():
    settings = _settings()

    assert settings.icd_bm25_k1 == pytest.approx(1.5)
    assert settings.icd_bm25_b == pytest.approx(0.5)
    assert settings.icd_bm25_per_variant_top_k == 50
    assert settings.icd_bm25_min_score == pytest.approx(0.0)
    assert settings.icd_bm25_min_relative_score == pytest.approx(0.0)
    assert settings.icd_bm25_raw_weight == pytest.approx(0.0)
    assert settings.icd_bm25_dis_weight == pytest.approx(1.2)
    assert settings.icd_bm25_sym_weight == pytest.approx(1.0)
    assert settings.icd_bm25_entity_rrf_k == 60
    assert settings.icd_dual_rrf_k == 60
    assert settings.icd_dual_bm25_weight == pytest.approx(1.0)
    assert settings.icd_dual_rag_weight == pytest.approx(0.5)
    assert settings.icd_pipeline_prompt_variant == "v3"
    assert settings.icd_bm25_query_top_k_v4 == 12
    assert settings.icd_bm25_relative_threshold_v4 == pytest.approx(0.5)
    assert settings.icd_rag_query_top_k_v4 == 5
    assert settings.icd_dual_bm25_weight_v4 == pytest.approx(1.0)
    assert settings.icd_dual_rag_weight_v4 == pytest.approx(1.0)
    assert settings.coarse_rank_threshold_v4 == 15
    assert settings.coarse_rank_target_total_v4 == 12
    assert settings.coordinator_output_min_v4 == 1
    assert settings.coordinator_output_max_v4 == 7


@pytest.mark.parametrize(
    "overrides",
    [
        {"icd_bm25_k1": 0},
        {"icd_bm25_b": -0.1},
        {"icd_bm25_b": 1.1},
        {"icd_bm25_per_variant_top_k": 0},
        {"icd_bm25_min_score": -0.1},
        {"icd_bm25_min_relative_score": -0.1},
        {"icd_bm25_min_relative_score": 1.1},
        {"icd_bm25_raw_weight": -0.1},
        {"icd_bm25_dis_weight": 0},
        {"icd_bm25_sym_weight": 0},
        {"icd_bm25_entity_rrf_k": 0},
        {"icd_dual_rrf_k": 0},
        {"icd_dual_bm25_weight": 0},
        {"icd_dual_rag_weight": 0},
    ],
)
def test_bm25_and_dual_rrf_config_reject_invalid_values(overrides):
    with pytest.raises(ValidationError):
        _settings(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"icd_bm25_query_top_k_v4": 0},
        {"icd_bm25_relative_threshold_v4": 1.1},
        {"icd_rag_query_top_k_v4": 0},
        {"icd_dual_bm25_weight_v4": 0},
        {"icd_dual_rag_weight_v4": 0},
        {"coarse_rank_min_output_v4": 13, "coarse_rank_target_total_v4": 12},
        {"coarse_rank_target_total_v4": 16, "coarse_rank_max_output_v4": 15},
        {"coordinator_output_min_v4": 7, "coordinator_output_max_v4": 1},
    ],
)
def test_v4_config_rejects_invalid_values(overrides):
    with pytest.raises(ValidationError):
        _settings(**overrides)
