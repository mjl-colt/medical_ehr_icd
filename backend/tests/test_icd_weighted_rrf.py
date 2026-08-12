from __future__ import annotations

from copy import deepcopy

from app.services.icd_retrieval import merge_icd_candidate_sources


def _candidate(code: str, name: str, score: float, **extra: object) -> dict:
    return {"code": code, "name": name, "score": score, **extra}


def _merge(csv_hits: list[dict], rag_hits: list[dict], **kwargs: object) -> list[dict]:
    return merge_icd_candidate_sources(
        csv_hits,
        rag_hits,
        max_total=int(kwargs.pop("max_total", 36)),
        merge_min_score=float(kwargs.pop("merge_min_score", 0.12)),
        **kwargs,
    )


def test_weighted_rrf_rewards_cross_source_consensus_and_marks_provenance():
    # Raw CSV BM25 scores and RAG cosine scores deliberately use incompatible scales.
    # Fusion must use positions in each ranked list, not compare these values directly.
    csv_hits = [
        _candidate("SHARED", "shared disease", 0.0001, match_reason="csv hit"),
        _candidate("CSV_ONLY", "csv-only disease", 900.0),
    ]
    rag_hits = [
        _candidate("RAG_ONLY", "rag-only disease", 0.9999, rag_similarity=0.9999),
        _candidate("SHARED", "shared disease", 0.00001, rag_similarity=0.00001),
    ]

    rows = _merge(csv_hits, rag_hits)

    assert [row["code"] for row in rows][0] == "SHARED"
    assert len(rows) == 3
    assert len({row["code"] for row in rows}) == 3
    shared = next(row for row in rows if row["code"] == "SHARED")
    assert shared["name"] == "shared disease"
    assert shared["retrieval_source"] == "csv+rag"
    assert next(row for row in rows if row["code"] == "CSV_ONLY")["retrieval_source"] == "csv"
    assert next(row for row in rows if row["code"] == "RAG_ONLY")["retrieval_source"] == "rag"


def test_weighted_rrf_source_weights_can_reverse_the_order():
    csv_hits = [
        _candidate("A", "disease A", 0.01),
        _candidate("CSV_1", "csv filler 1", 0.009),
        _candidate("CSV_2", "csv filler 2", 0.008),
        _candidate("B", "disease B", 0.007),
    ]
    rag_hits = [
        _candidate("B", "disease B", 0.99),
        _candidate("RAG_1", "rag filler 1", 0.98),
        _candidate("RAG_2", "rag filler 2", 0.97),
        _candidate("A", "disease A", 0.96),
    ]

    csv_favoured = _merge(csv_hits, rag_hits, csv_weight=3.0, rag_weight=1.0, rrf_k=1)
    rag_favoured = _merge(csv_hits, rag_hits, csv_weight=1.0, rag_weight=3.0, rrf_k=1)

    assert csv_favoured[0]["code"] == "A"
    assert rag_favoured[0]["code"] == "B"


def test_rrf_score_is_bounded_and_descending_for_candidate_interface():
    rows = _merge(
        [
            _candidate("A", "disease A", 1000.0, match_query="entity A"),
            _candidate("B", "disease B", 0.00001, match_query="entity B"),
        ],
        [
            _candidate("B", "disease B", 0.93, rag_similarity=0.93),
            _candidate("C", "disease C", 0.91, rag_similarity=0.91),
        ],
    )

    assert rows
    assert all(row["code"] and row["name"] for row in rows)
    assert all("retrieval_source" in row for row in rows)
    scores = [float(row["score"]) for row in rows]
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_single_source_rrf_is_stable_and_preserves_ranked_input_order():
    # Scores intentionally disagree with list order. The list is already a ranked
    # retrieval result and RRF must consume its rank positions.
    csv_hits = [
        _candidate("A", "disease A", 0.00001, match_reason="keep this metadata"),
        _candidate("B", "disease B", 500.0),
        _candidate("C", "disease C", 20.0),
    ]
    before = deepcopy(csv_hits)

    first = _merge(csv_hits, [], csv_weight=1.0, rag_weight=1.0)
    second = _merge(csv_hits, [], csv_weight=1.0, rag_weight=1.0)

    assert first == second
    assert [row["code"] for row in first] == ["A", "B", "C"]
    assert all(row["retrieval_source"] == "csv" for row in first)
    assert first[0]["match_reason"] == "keep this metadata"
    assert csv_hits == before


def test_merge_min_score_does_not_filter_low_raw_bm25_scores():
    # merge_min_score historically compared CSV BM25 and RAG cosine scores as if
    # they shared a scale. In RRF it must not discard a ranked CSV hit by raw score.
    rows = _merge(
        [_candidate("LOW_BM25", "rare disease", 0.000001)],
        [],
        merge_min_score=0.95,
    )

    assert [row["code"] for row in rows] == ["LOW_BM25"]
    assert rows[0]["name"] == "rare disease"
    assert rows[0]["retrieval_source"] == "csv"
    assert 0.0 <= float(rows[0]["score"]) <= 1.0


def test_rrf_respects_recall_pool_cap_without_losing_candidate_shape():
    csv_hits = [
        _candidate(f"CSV_{index:02d}", f"csv disease {index}", 1000.0 - index)
        for index in range(40)
    ]

    rows = _merge(csv_hits, [], max_total=36)

    assert len(rows) == 36
    assert [row["code"] for row in rows] == [f"CSV_{index:02d}" for index in range(36)]
    assert all({"code", "name", "score"}.issubset(row) for row in rows)
