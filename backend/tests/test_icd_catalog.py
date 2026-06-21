from __future__ import annotations

from app.services.icd_catalog import search_icd


def test_search_icd_returns_rows():
    rows = search_icd(["糖尿病", "高血压"], max_total=5)
    assert len(rows) >= 1
    assert "code" in rows[0]
