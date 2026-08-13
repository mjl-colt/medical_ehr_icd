from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def _settings(**overrides):
    return Settings(_env_file=None, **overrides)


def test_bm25_and_dual_rrf_defaults_are_high_recall_baseline():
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
    assert settings.icd_card_keyword_weight == pytest.approx(1.0)
    assert settings.icd_card_modifier_weight == pytest.approx(0.7)
    assert settings.icd_card_semantic_weight == pytest.approx(0.5)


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
