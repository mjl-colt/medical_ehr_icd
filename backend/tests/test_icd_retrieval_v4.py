from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.services import icd_catalog, icd_rag_engine, icd_retrieval


def _candidate(index: int, *, source: str = "csv") -> dict:
    return {
        "code": f"T{index:03d}.900",
        "name": f"测试疾病{index}",
        "score": round(1.0 - index / 1000.0, 6),
        "retrieval_source": source,
    }


def test_csv_query_specs_have_no_count_cap_and_exclude_raw_entities():
    normalized = [
        {
            "raw": f"原始实体{i}",
            "normalized": f"标准实体{i}",
            "type": "dis" if i % 2 == 0 else "sym",
            "keep": True,
        }
        for i in range(24)
    ]
    state = {
        "ehr_text": "主诉：胸痛。现病史：反复胸痛三天。门诊诊断：胸痛待查。",
        "normalized": normalized,
        "knowledge_card_keyword_queries": {
            f"标准实体{i}": [f"增强关键词{i}"] for i in range(24)
        },
    }

    specs = icd_retrieval.build_csv_query_specs(state)
    texts = [row["text"] for row in specs]

    assert len(specs) == 49
    assert texts[:24] == [f"标准实体{i}" for i in range(24)]
    assert all(f"原始实体{i}" not in texts for i in range(24))
    assert all(f"增强关键词{i}" in texts for i in range(24))
    assert state["ehr_text"] in texts
    assert {row["source"] for row in specs} == {"normalized", "keyword", "ehr"}
    assert all(float(row["weight"]) == pytest.approx(1.0) for row in specs)


def test_csv_query_text_dedup_merges_sources_without_dropping_other_queries():
    state = {
        "ehr_text": "2型糖尿病",
        "normalized": [
            {"raw": "糖尿病", "normalized": "2型糖尿病", "type": "dis", "keep": True},
            {"raw": "胸口疼", "normalized": "胸痛", "type": "sym", "keep": True},
        ],
        "knowledge_card_keyword_queries": {
            "2型糖尿病": ["2型糖尿病", "成人型糖尿病"],
            "胸痛": ["胸痛"],
        },
    }

    specs = icd_retrieval.build_csv_query_specs(state)
    by_text = {row["text"]: row for row in specs}

    assert list(by_text) == ["2型糖尿病", "胸痛", "成人型糖尿病"]
    assert by_text["2型糖尿病"]["sources"] == ["normalized", "keyword", "ehr"]
    assert by_text["胸痛"]["sources"] == ["normalized", "keyword"]


def test_rag_query_specs_ignore_legacy_22_query_cap_and_deduplicate():
    entities = [
        {"raw": f"r{i}", "normalized": f"实体{i}", "type": "dis", "keep": True}
        for i in range(30)
    ]
    semantic = {f"实体{i}": f"语义查询{i}" for i in range(30)}
    semantic["实体29"] = "语义查询0"
    state = {
        "normalized": entities,
        "knowledge_card_semantic_queries": semantic,
    }

    specs = icd_retrieval.build_rag_query_specs(state)

    assert len(specs) == 29
    assert specs[0]["text"] == "语义查询0"
    assert specs[0]["entities"] == ["实体0", "实体29"]
    assert all(float(row["weight"]) == pytest.approx(1.0) for row in specs)


def test_bm25_source_dedup_keeps_highest_relative_similarity_and_has_no_global_cap(
    monkeypatch: pytest.MonkeyPatch,
):
    fake_index = SimpleNamespace(
        rows=(
            {"code": "SAME.900", "name": "相同疾病"},
            {"code": "ONLY1.900", "name": "查询一疾病"},
            {"code": "ONLY2.900", "name": "查询二疾病"},
        ),
    )
    monkeypatch.setattr(icd_catalog, "_active_bm25_index", lambda **_: fake_index)
    seen_caps: list[int] = []

    def fake_hits(index, variant, **kwargs):
        del index
        seen_caps.append(int(kwargs["per_variant_cap"]))
        assert kwargs["min_relative_score"] == pytest.approx(0.5)
        if variant.text == "查询一":
            return [
                {"row_index": 0, "raw_score": 6.0, "relative_score": 0.6, "exact": False, "rank": 2},
                {"row_index": 1, "raw_score": 10.0, "relative_score": 1.0, "exact": True, "rank": 1},
            ]
        return [
            {"row_index": 0, "raw_score": 9.0, "relative_score": 0.9, "exact": False, "rank": 2},
            {"row_index": 2, "raw_score": 10.0, "relative_score": 1.0, "exact": True, "rank": 1},
        ]

    monkeypatch.setattr(icd_catalog, "_variant_hits", fake_hits)
    rows = icd_catalog.search_icd_weighted(
        [
            {"text": "查询一", "source": "normalized", "sources": ["normalized"]},
            {"text": "查询二", "source": "keyword", "sources": ["keyword"]},
        ],
        max_total=1,
        query_limit=1,
        per_query_cap=12,
        min_relative_score=0.5,
    )

    assert len(rows) == 3
    same = next(row for row in rows if row["code"] == "SAME.900")
    assert same["bm25_relative_score"] == pytest.approx(0.9)
    assert same["match_query"] == "查询二"
    assert same["all_match_queries"] == ["查询一", "查询二"]
    assert same["all_match_sources"] == ["normalized", "keyword"]
    assert seen_caps == [12, 12]


def test_weighted_rrf_returns_full_union_even_when_legacy_max_total_is_one():
    csv_hits = [_candidate(i, source="csv") for i in range(3)]
    rag_hits = [
        {**_candidate(2, source="rag"), "score": 0.91},
        {**_candidate(3, source="rag"), "score": 0.90},
    ]

    rows = icd_retrieval.merge_icd_candidate_sources(
        csv_hits,
        rag_hits,
        max_total=1,
        merge_min_score=0.99,
        csv_weight=1.0,
        rag_weight=1.0,
        rrf_k=60,
    )

    assert len(rows) == 4
    assert len({row["code"] for row in rows}) == 4
    shared = next(row for row in rows if row["code"] == "T002.900")
    assert shared["retrieval_source"] == "csv+rag"


@pytest.mark.parametrize(
    ("count", "expected_group_count", "expected_output_count"),
    [(16, 2, 12), (36, 4, 12), (101, 11, 12), (151, 16, 16), (900, 90, 90)],
)
def test_hierarchical_coarse_round_plan_is_balanced_and_uses_per_group_quotas(
    count: int,
    expected_group_count: int,
    expected_output_count: int,
):
    plan = icd_retrieval.plan_coarse_rank_round(
        [_candidate(i) for i in range(count)],
        threshold=15,
        target_total=12,
        min_output=10,
        max_output=15,
        max_group_size=10,
    )

    assert plan is not None
    groups, quotas = plan
    assert len(groups) == expected_group_count
    assert len(quotas) == expected_group_count
    assert max(map(len, groups)) <= 10
    assert max(map(len, groups)) - min(map(len, groups)) <= 1
    assert sum(map(len, groups)) == count
    assert sum(quotas) == expected_output_count
    assert all(1 <= quota <= len(group) for group, quota in zip(groups, quotas))


def test_faiss_batches_queries_uses_top5_and_keeps_best_similarity(
    monkeypatch: pytest.MonkeyPatch,
):
    class FakeIndex:
        def search(self, vectors, top_k):
            assert vectors.shape[0] == 2
            assert top_k == 5
            return (
                np.asarray(
                    [
                        [0.80, 0.70, -1.0, -1.0, -1.0],
                        [0.95, 0.60, -1.0, -1.0, -1.0],
                    ],
                    dtype=np.float32,
                ),
                np.asarray(
                    [
                        [0, 1, -1, -1, -1],
                        [0, 2, -1, -1, -1],
                    ],
                    dtype=np.int64,
                ),
            )

    fake_faiss = SimpleNamespace(normalize_L2=lambda _: None)
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setattr(icd_rag_engine, "ensure_loaded", lambda: None)
    monkeypatch.setattr(icd_rag_engine, "_index", FakeIndex())
    monkeypatch.setattr(
        icd_rag_engine,
        "_meta",
        [
            {"code": "SAME.900", "name": "共同疾病"},
            {"code": "A.900", "name": "疾病A"},
            {"code": "B.900", "name": "疾病B"},
        ],
    )
    embed_calls: list[list[str]] = []

    def fake_embed(texts):
        embed_calls.append(list(texts))
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr(icd_rag_engine, "embed_texts", fake_embed)
    rows = icd_rag_engine.search_weighted_queries(
        [("语义查询A", 1.0), ("语义查询B", 1.0)],
        top_k=5,
        min_similarity=0.30,
    )

    assert embed_calls == [["语义查询A", "语义查询B"]]
    same = next(row for row in rows if row["code"] == "SAME.900")
    assert same["rag_similarity"] == pytest.approx(0.95)
    assert same["match_query"] == "语义查询B"
    assert same["all_match_queries"] == ["语义查询A", "语义查询B"]
    assert same["hit_paths"] == 2
