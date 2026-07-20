from __future__ import annotations

from app.services.rank_fusion import fuse_rankings


def _ranks():
    return {
        "expert": [
            {"code": "A", "name": "a", "score": 0.9},
            {"code": "B", "name": "b", "score": 0.8},
            {"code": "BAD", "name": "bad", "score": 1.0},
        ],
        "clinician": [
            {"code": "B", "name": "b", "score": 0.95},
            {"code": "A", "name": "a", "score": 0.5},
        ],
        "outpatient": [
            {"code": "C", "name": "c", "score": 0.99},
            {"code": "A", "name": "a", "score": 0.7},
        ],
    }


def _assert_shape(rows):
    assert 2 <= len(rows) <= 3
    assert len({row["code"] for row in rows}) == len(rows)
    assert all(set(row) == {"code", "name", "confidence", "reason"} for row in rows)
    assert all(0.0 <= row["confidence"] <= 1.0 for row in rows)
    assert all(row["code"] in {"A", "B", "C"} for row in rows)


def test_average_fusion_ignores_missing_roles_and_invalid_codes():
    rows = fuse_rankings(
        _ranks(), strategy="average", allowed_codes={"A", "B", "C"}, min_codes=2, max_codes=3
    )
    _assert_shape(rows)
    assert rows[0]["code"] == "C"


def test_max_fusion_uses_highest_role_score():
    rows = fuse_rankings(
        _ranks(), strategy="max", allowed_codes={"A", "B", "C"}, min_codes=2, max_codes=3
    )
    _assert_shape(rows)
    assert rows[0]["code"] == "C"


def test_rrf_fusion_rewards_cross_role_consensus():
    rows = fuse_rankings(
        _ranks(), strategy="rrf", allowed_codes={"A", "B", "C"}, min_codes=2, max_codes=3, rrf_k=60
    )
    _assert_shape(rows)
    assert rows[0]["code"] == "A"


def test_vote_tie_breaks_by_average_then_original_order():
    ranks = {
        "expert": [{"code": "B", "name": "b", "score": 0.8}],
        "clinician": [{"code": "A", "name": "a", "score": 0.8}],
        "outpatient": [],
    }
    rows = fuse_rankings(
        ranks,
        strategy="vote",
        allowed_codes={"A", "B"},
        min_codes=2,
        max_codes=2,
        original_order=["A", "B"],
    )
    assert [row["code"] for row in rows] == ["A", "B"]


def test_output_boundary_clamps_to_available_allowlist():
    rows = fuse_rankings(
        {"expert": [{"code": "A", "name": "a", "score": 2.0}]},
        strategy="average",
        allowed_codes={"A"},
        min_codes=2,
        max_codes=5,
    )
    assert len(rows) == 1
    assert rows[0]["confidence"] == 1.0
