from __future__ import annotations

import pytest

from app.services import icd_retrieval

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _candidate(code: str, score: float, source: str = "csv") -> dict:
    return {"code": code, "name": code, "score": score, "retrieval_source": source}


def test_random_grouping_is_seeded_and_does_not_lose_candidates():
    candidates = [_candidate(str(i), 1 - i / 20) for i in range(17)]
    r1 = icd_retrieval.group_candidates_for_coarse_rank(
        candidates,
        threshold=10,
        max_group_size=6,
        selection_mode="target",
        target_total=10,
        min_per_group=3,
        strategy="random",
        seed=23,
    )
    r2 = icd_retrieval.group_candidates_for_coarse_rank(
        candidates,
        threshold=10,
        max_group_size=6,
        selection_mode="target",
        target_total=10,
        min_per_group=3,
        strategy="random",
        seed=23,
    )
    assert r1 == r2
    groups, top_k = r1
    assert top_k >= 3
    assert {x["code"] for group in groups for x in group} == {str(i) for i in range(17)}


def test_sequential_grouping_preserves_input_order():
    candidates = [_candidate(str(i), 1 - i / 20) for i in range(12)]
    groups, _ = icd_retrieval.group_candidates_for_coarse_rank(
        candidates,
        threshold=10,
        max_group_size=6,
        selection_mode="fixed",
        fixed_top_k=4,
        target_total=10,
        min_per_group=3,
        strategy="sequential",
        seed=0,
    )
    assert [[x["code"] for x in group] for group in groups] == [
        [str(i) for i in range(6)],
        [str(i) for i in range(6, 12)],
    ]


def test_score_round_robin_distributes_high_scores():
    candidates = [_candidate(str(i), 1 - i / 20) for i in range(12)]
    groups, _ = icd_retrieval.group_candidates_for_coarse_rank(
        candidates,
        threshold=10,
        max_group_size=6,
        selection_mode="target",
        target_total=10,
        min_per_group=3,
        strategy="score_round_robin",
        seed=0,
    )
    assert groups[0][0]["code"] == "0"
    assert groups[1][0]["code"] == "1"


def test_source_round_robin_keeps_all_candidates():
    candidates = [
        *[_candidate(f"c{i}", 0.9 - i / 100, "csv") for i in range(7)],
        *[_candidate(f"r{i}", 0.8 - i / 100, "rag") for i in range(5)],
    ]
    groups, _ = icd_retrieval.group_candidates_for_coarse_rank(
        candidates,
        threshold=10,
        max_group_size=6,
        selection_mode="target",
        target_total=10,
        min_per_group=3,
        strategy="source_round_robin",
        seed=0,
    )
    assert len([x for g in groups for x in g]) == 12
    assert any(any(x["retrieval_source"] == "rag" for x in group) for group in groups)


def test_fixed_top_k_is_respected():
    candidates = [_candidate(str(i), 0.9) for i in range(20)]
    groups, top_k = icd_retrieval.group_candidates_for_coarse_rank(
        candidates,
        threshold=10,
        max_group_size=10,
        selection_mode="fixed",
        fixed_top_k=5,
        target_total=10,
        min_per_group=3,
        strategy="sequential",
        seed=0,
    )
    assert len(groups) == 2
    assert top_k == 5


def test_partial_llm_output_is_filled_to_requested_k():
    candidates = [_candidate(str(i), 0.9 - i / 100) for i in range(6)]
    result = icd_retrieval.validate_llm_rank_result(
        {"items": [{"code": "2", "name": "2", "score": 0.99}, {"code": "BAD", "score": 1}]},
        candidates,
        top_k=4,
    )
    assert [x["code"] for x in result] == ["2", "0", "1", "3"]
    assert all(x.get("retrieval_source") == "csv" for x in result)


async def test_coarse_rank_batch_forwards_requested_k_and_grouping_config(monkeypatch):
    from app.services import pipeline_llm

    candidates = [_candidate(str(i), 1 - i / 20) for i in range(12)]
    seen = {"top_k": [], "variant": []}

    class S:
        coarse_rank_threshold = 10
        coarse_rank_group_size = 6
        coarse_rank_top_k = 5
        coarse_rank_selection_mode = "fixed"
        coarse_rank_target_total = 10
        coarse_rank_min_per_group = 3
        coarse_rank_grouping_strategy = "sequential"
        coarse_rank_random_seed = 7
        coarse_rank_prompt_variant = "v2_no_example"

    async def fake_group(ehr, group, *, top_k, temperature, prompt_variant):
        seen["top_k"].append(top_k)
        seen["variant"].append(prompt_variant)
        return list(group[:top_k])

    monkeypatch.setattr(pipeline_llm, "get_settings", lambda: S())
    monkeypatch.setattr(pipeline_llm, "coarse_rank_group", fake_group)
    result = await pipeline_llm.coarse_rank_batch("ehr", candidates, temperature=0.0)

    assert seen == {"top_k": [5, 5], "variant": ["v2_no_example", "v2_no_example"]}
    assert len(result) == 10


@pytest.mark.parametrize(
    "mode,csv_calls,rag_calls",
    [("csv", 1, 0), ("rag", 0, 1), ("dual", 1, 1)],
)
async def test_retrieval_mode_dispatch(monkeypatch, mode, csv_calls, rag_calls):
    class S:
        icd_retrieval_mode_effective = mode
        icd_rag_unavailable_policy = "error"
        icd_recall_pool_size = 20
        icd_candidate_output_limit = 12
        icd_csv_per_query_cap = 14
        icd_csv_query_limit = 18
        icd_csv_hit_min_score = 0.008
        icd_csv_supplement_min_score = 0.012
        icd_csv_min_score = 0.0
        icd_rag_max_weighted_queries = 22
        icd_rag_top_k = 12
        icd_rag_min_similarity = 0.3
        icd_merge_min_score_effective = 0.0
        coarse_rank_enabled = False
        coarse_rank_threshold = 10
        coarse_rank_llm_temperature = 0.0

    calls = {"csv": 0, "rag": 0}

    def csv_search(*args, **kwargs):
        calls["csv"] += 1
        return [_candidate("CSV", 0.8, "csv")]

    class Rag:
        @staticmethod
        def index_ready():
            return True

        @staticmethod
        def search_weighted_queries(*args, **kwargs):
            calls["rag"] += 1
            return [_candidate("RAG", 0.9, "rag")]

    monkeypatch.setattr("app.core.config.get_settings", lambda: S())
    monkeypatch.setattr(icd_retrieval.icd_catalog, "search_icd_weighted", csv_search)
    monkeypatch.setattr(
        icd_retrieval,
        "build_csv_query_specs",
        lambda state: [{"text": "糖尿病", "weight": 1.0, "source": "normalized"}],
    )
    monkeypatch.setattr(
        icd_retrieval,
        "build_rag_query_specs",
        lambda state: [{"text": "card", "weight": 1.0, "source": "semantic"}],
    )
    monkeypatch.setattr(icd_retrieval, "_get_rag_engine", lambda: Rag)

    rows = await icd_retrieval.retrieve_candidates(
        {
            "ehr_text": "糖尿病",
            "normalized": [{"raw": "糖尿病", "normalized": "糖尿病", "type": "dis"}],
            "knowledge_cards": {"糖尿病": "card"},
        },
        max_total=12,
    )
    assert calls == {"csv": csv_calls, "rag": rag_calls}
    assert rows


async def test_retrieval_records_sidecar_without_changing_candidate_shape(monkeypatch):
    from app.services.ablation_metrics import experiment_recorder

    class S:
        icd_retrieval_mode_effective = "csv"
        icd_rag_unavailable_policy = "error"
        icd_recall_pool_size = 20
        icd_candidate_output_limit = 12
        icd_csv_per_query_cap = 14
        icd_csv_query_limit = 18
        icd_csv_hit_min_score = 0.008
        icd_csv_supplement_min_score = 0.012
        icd_csv_min_score = 0.0
        icd_merge_min_score_effective = 0.0
        coarse_rank_enabled = False
        coarse_rank_threshold = 10

    monkeypatch.setattr("app.core.config.get_settings", lambda: S())
    monkeypatch.setattr(icd_retrieval.icd_catalog, "search_icd_weighted", lambda *a, **k: [_candidate("A", 0.8)])
    monkeypatch.setattr(
        icd_retrieval,
        "build_csv_query_specs",
        lambda state: [{"text": "糖尿病", "weight": 1.0, "source": "normalized"}],
    )

    with experiment_recorder() as recorder:
        rows = await icd_retrieval.retrieve_candidates(
            {
                "ehr_text": "糖尿病",
                "normalized": [{"raw": "糖尿病", "normalized": "糖尿病", "type": "dis"}],
            }
        )

    assert rows[0]["code"] == "A"
    stages = [event["stage"] for event in recorder.snapshot()["events"]]
    assert "retrieval.queries" in stages
    assert "retrieval.csv" in stages
    assert "retrieval.output" in stages


async def test_rag_fallback_csv_policy_runs_csv_when_index_unavailable(monkeypatch):
    class S:
        icd_retrieval_mode_effective = "rag"
        icd_rag_unavailable_policy = "fallback_csv"
        icd_recall_pool_size = 20
        icd_candidate_output_limit = 12
        icd_csv_per_query_cap = 14
        icd_csv_query_limit = 18
        icd_csv_hit_min_score = 0.008
        icd_csv_supplement_min_score = 0.012
        icd_csv_min_score = 0.0
        icd_rag_max_weighted_queries = 22
        icd_rag_top_k = 12
        icd_rag_min_similarity = 0.3
        icd_merge_min_score_effective = 0.0
        coarse_rank_enabled = False
        coarse_rank_threshold = 10

    class Rag:
        @staticmethod
        def index_ready():
            return False

    calls = {"csv": 0}

    def csv_search(*args, **kwargs):
        calls["csv"] += 1
        return [_candidate("CSV", 0.8)]

    monkeypatch.setattr("app.core.config.get_settings", lambda: S())
    monkeypatch.setattr(icd_retrieval, "_get_rag_engine", lambda: Rag)
    monkeypatch.setattr(icd_retrieval.icd_catalog, "search_icd_weighted", csv_search)
    monkeypatch.setattr(
        icd_retrieval,
        "build_csv_query_specs",
        lambda state: [{"text": "糖尿病", "weight": 1.0, "source": "normalized"}],
    )

    rows = await icd_retrieval.retrieve_candidates(
        {
            "ehr_text": "糖尿病",
            "normalized": [{"raw": "糖尿病", "normalized": "糖尿病", "type": "dis"}],
            "knowledge_cards": {"糖尿病": "card"},
        }
    )

    assert calls == {"csv": 1}
    assert [row["code"] for row in rows] == ["CSV"]


async def test_rag_required_mode_errors_when_unavailable(monkeypatch):
    class S:
        icd_retrieval_mode_effective = "rag"
        icd_rag_unavailable_policy = "error"
        icd_recall_pool_size = 20
        icd_candidate_output_limit = 12
        icd_csv_per_query_cap = 14
        icd_csv_query_limit = 18
        icd_csv_hit_min_score = 0.008
        icd_csv_supplement_min_score = 0.012
        icd_csv_min_score = 0.0
        icd_rag_max_weighted_queries = 22
        icd_rag_top_k = 12
        icd_rag_min_similarity = 0.3
        icd_merge_min_score_effective = 0.0
        coarse_rank_enabled = False
        coarse_rank_threshold = 10
        coarse_rank_llm_temperature = 0.0

    class Rag:
        @staticmethod
        def index_ready():
            return False

    monkeypatch.setattr("app.core.config.get_settings", lambda: S())
    monkeypatch.setattr(icd_retrieval, "_get_rag_engine", lambda: Rag)
    with pytest.raises(RuntimeError, match="RAG"):
        await icd_retrieval.retrieve_candidates(
            {"ehr_text": "糖尿病", "normalized": [], "knowledge_cards": {"糖尿病": "card"}}
        )
