from __future__ import annotations

from app.services.icd_catalog import search_icd_weighted


def test_search_icd_weighted_supports_large_internal_recall_pool():
    rows = search_icd_weighted([("糖尿病", 2.0), ("高血压", 1.5)], max_total=50)
    assert 12 < len(rows) <= 50


def test_weighted_has_j20_and_provenance():
    rows = search_icd_weighted([("急性支气管炎", 1.8), ("咳嗽咳痰", 1.0)], max_total=8)
    codes = [r["code"] for r in rows]
    assert "J20.900" in codes
    assert all("match_reason" in r for r in rows)
