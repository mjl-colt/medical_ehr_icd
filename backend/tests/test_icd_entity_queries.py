from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.core import config as config_module
from app.services import icd_retrieval
from app.services.ablation_metrics import experiment_recorder


def _settings(**overrides):
    values = {
        "icd_bm25_dis_weight": 1.5,
        "icd_bm25_sym_weight": 1.0,
        "icd_bm25_raw_weight": 0.8,
        "icd_retrieval_mode_effective": "csv",
        "icd_rag_unavailable_policy": "fallback_csv",
        "icd_recall_pool_size": 36,
        "icd_candidate_output_limit": 12,
        "icd_csv_query_limit": 18,
        "icd_csv_per_query_cap": 14,
        "icd_csv_hit_min_score": 0.0,
        "icd_csv_supplement_min_score": 0.0,
        "icd_csv_min_score": 0.0,
        "icd_merge_min_score_effective": 0.0,
        "coarse_rank_enabled": False,
        "coarse_rank_threshold": 10,
        "coarse_rank_llm_temperature": 0.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _install_settings(monkeypatch: pytest.MonkeyPatch, settings) -> None:
    """兼容当前函数内导入和计划中的模块级 settings 访问。"""
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    monkeypatch.setattr(icd_retrieval, "get_settings", lambda: settings, raising=False)


def _query_map(state: dict) -> dict[str, float]:
    return dict(icd_retrieval.build_weighted_queries(state, max_queries=50))


def test_card_bm25_queries_are_limited_to_dis_sym_entities(monkeypatch):
    _install_settings(monkeypatch, _settings())
    state = {
        "normalized": [
            {"raw": "diabetes", "normalized": "type2 diabetes", "type": "dis"},
            {"raw": "pain", "normalized": "chest pain", "type": "symptom"},
            {"raw": "glucose", "normalized": "blood glucose test", "type": "check"},
            {"raw": "insulin", "normalized": "insulin therapy", "type": "treatment"},
        ],
        "knowledge_card_keyword_queries": {
            "type2 diabetes": [("diabetes mellitus", 1.0), ("type2 diabetes no complication", 0.7)],
            "chest pain": [("chest pain", 1.0)],
            "blood glucose test": [("blood glucose abnormal", 1.0)],
            "insulin therapy": [("insulin treatment", 1.0)],
            "manual extra card": [("should not enter", 1.0)],
        },
    }

    queries = dict(icd_retrieval.build_card_bm25_queries(state))

    assert queries == {
        "diabetes mellitus": pytest.approx(1.0),
        "type2 diabetes no complication": pytest.approx(0.7),
        "chest pain": pytest.approx(1.0),
    }


def test_card_semantic_queries_are_limited_to_dis_sym_entities(monkeypatch):
    _install_settings(monkeypatch, _settings(icd_card_semantic_weight=0.4))
    state = {
        "normalized": [
            {"raw": "diabetes", "normalized": "type2 diabetes", "type": "disease"},
            {"raw": "pain", "normalized": "chest pain", "type": "sym"},
            {"raw": "ct", "normalized": "chest ct", "type": "check"},
        ],
        "knowledge_card_semantic_queries": {
            "type2 diabetes": "confirmed type2 diabetes diagnosis",
            "chest pain": "patient has chest pain symptom",
            "chest ct": "chest ct imaging abnormality",
            "manual extra card": "should not enter semantic retrieval",
        },
    }

    queries = dict(icd_retrieval.build_rag_queries_from_knowledge_cards(state, max_queries=50))

    assert queries == {
        "confirmed type2 diabetes diagnosis": pytest.approx(0.4),
        "patient has chest pain symptom": pytest.approx(0.4),
    }


def test_csv_queries_only_use_raw_and_normalized_entities(monkeypatch):
    settings = _settings(icd_bm25_dis_weight=1.4, icd_bm25_raw_weight=0.75)
    _install_settings(monkeypatch, settings)
    state = {
        "ehr_text": "__EHR_MUST_NOT_ENTER_CSV_QUERY__ 主诉：胸痛",
        "normalized": [
            {
                "raw": "运输事故后遗症",
                "normalized": "运输事故的后遗症",
                "type": "dis",
                "source": "__SOURCE_MUST_NOT_AFFECT_QUERY__",
                "section": "__SECTION_MUST_NOT_AFFECT_QUERY__",
            }
        ],
    }

    queries = _query_map(state)

    assert queries == {
        "运输事故的后遗症": pytest.approx(1.4),
        "运输事故后遗症": pytest.approx(1.4 * 0.75),
    }


def test_raw_equal_to_normalized_is_emitted_once(monkeypatch):
    _install_settings(monkeypatch, _settings())
    state = {
        "ehr_text": "",
        "normalized": [
            {"raw": "2型糖尿病", "normalized": "2型糖尿病", "type": "dis"}
        ],
    }

    queries = icd_retrieval.build_weighted_queries(state, max_queries=50)

    assert [text for text, _ in queries] == ["2型糖尿病"]


def test_entity_type_filter_accepts_only_dis_sym_and_legacy_aliases(monkeypatch):
    _install_settings(monkeypatch, _settings())
    state = {
        "ehr_text": "",
        "normalized": [
            {"raw": "短码疾病", "normalized": "短码疾病", "type": "dis"},
            {"raw": "旧名疾病", "normalized": "旧名疾病", "type": "disease"},
            {"raw": "短码症状", "normalized": "短码症状", "type": "sym"},
            {"raw": "旧名症状", "normalized": "旧名症状", "type": "symptom"},
            {"raw": "检验指标", "normalized": "检验指标", "type": "check"},
            {"raw": "治疗方案", "normalized": "治疗方案", "type": "treatment"},
            {"raw": "未知类型", "normalized": "未知类型", "type": "other"},
        ],
    }

    assert set(_query_map(state)) == {"短码疾病", "旧名疾病", "短码症状", "旧名症状"}


def test_dis_sym_and_raw_weights_are_configurable_and_ignore_source_section(monkeypatch):
    settings = _settings(
        icd_bm25_dis_weight=1.7,
        icd_bm25_sym_weight=0.6,
        icd_bm25_raw_weight=0.5,
    )
    _install_settings(monkeypatch, settings)
    state = {
        "ehr_text": "",
        "normalized": [
            {
                "raw": "糖病",
                "normalized": "2型糖尿病",
                "type": "dis",
                "source": "rule_diagnosis",
                "section": "diagnosis",
            },
            {
                "raw": "胸口疼",
                "normalized": "胸痛",
                "type": "sym",
                "source": "rule_chief",
                "section": "chief",
            },
        ],
    }

    assert _query_map(state) == {
        "2型糖尿病": pytest.approx(1.7),
        "糖病": pytest.approx(1.7 * 0.5),
        "胸痛": pytest.approx(0.6),
        "胸口疼": pytest.approx(0.6 * 0.5),
    }


@pytest.mark.asyncio
async def test_csv_retrieval_with_no_entities_returns_empty_without_ehr_fallback(monkeypatch):
    _install_settings(monkeypatch, _settings())
    calls = {"weighted": 0, "legacy": 0}

    def weighted_search(*args, **kwargs):
        calls["weighted"] += 1
        return [{"code": "BAD", "name": "不应召回", "score": 0.9}]

    def legacy_search(*args, **kwargs):
        calls["legacy"] += 1
        return [{"code": "BAD", "name": "不应召回", "score": 0.9}]

    monkeypatch.setattr(icd_retrieval.icd_catalog, "search_icd_weighted", weighted_search)
    monkeypatch.setattr(icd_retrieval.icd_catalog, "search_icd", legacy_search)

    rows = await icd_retrieval.retrieve_candidates(
        {
            "ehr_text": "这里即使包含2型糖尿病，也不得作为CSV检索查询",
            "normalized": [],
            "knowledge_cards": {},
        },
        max_total=12,
    )

    assert rows == []
    assert calls == {"weighted": 0, "legacy": 0}


@pytest.mark.asyncio
async def test_csv_candidate_contract_remains_compatible(monkeypatch):
    _install_settings(monkeypatch, _settings())
    expected = {
        "entity": "2型糖尿病",
        "code": "E11.900",
        "name": "2型糖尿病",
        "score": 0.82,
        "match_query": "2型糖尿病",
        "match_weight": 1.5,
        "match_reason": "BM25文本匹配",
        "hit_paths": 1,
        "retrieval_source": "csv",
    }
    monkeypatch.setattr(
        icd_retrieval,
        "_search_csv_candidates",
        lambda weighted_queries, ehr, settings, recall_cap: [dict(expected)],
    )

    rows = await icd_retrieval.retrieve_candidates(
        {
            "ehr_text": "非结构化病历",
            "normalized": [
                {"raw": "糖病", "normalized": "2型糖尿病", "type": "dis"}
            ],
            "knowledge_cards": {},
        },
        max_total=12,
    )

    assert rows == [expected]
    assert {"code", "name", "score"}.issubset(rows[0])
    assert 0.0 <= rows[0]["score"] <= 1.0


@pytest.mark.asyncio
async def test_csv_query_limit_selects_complete_entity_groups_and_trace_matches_search(monkeypatch):
    _install_settings(monkeypatch, _settings(icd_csv_query_limit=2))
    disease = {
        "raw": "糖病",
        "normalized": "2型糖尿病",
        "type": "dis",
        "source": "source-must-be-preserved-in-complete-mapping",
    }
    duplicate_disease_alias = {
        "raw": "糖病",
        "normalized": "2型糖尿病",
        "type": "disease",
    }
    symptom = {
        "raw": "胸口疼",
        "normalized": "胸痛",
        "type": "sym",
        "section": "section-must-be-preserved-in-complete-mapping",
    }
    third_valid_entity = {
        "raw": "血压高",
        "normalized": "高血压",
        "type": "dis",
    }
    captured_entities = []

    def capture_search(entities, **kwargs):
        captured_entities.extend(dict(entity) for entity in entities)
        return [{"code": "E11.900", "name": "2型糖尿病", "score": 0.8}]

    monkeypatch.setattr(icd_retrieval.icd_catalog, "search_icd_weighted", capture_search)
    state = {
        "ehr_text": "不得进入CSV查询",
        "normalized": [
            {"raw": "化验", "normalized": "血常规", "type": "check"},
            disease,
            duplicate_disease_alias,
            symptom,
            third_valid_entity,
        ],
        "knowledge_cards": {},
    }

    with experiment_recorder() as recorder:
        await icd_retrieval.retrieve_candidates(state, max_total=12)

    query_event = next(
        event for event in recorder.snapshot()["events"] if event["stage"] == "retrieval.queries"
    )

    # query_limit counts de-duplicated medical concepts, not raw/normalized variants.
    # The complete Mapping for the first occurrence of each selected group reaches BM25.
    assert captured_entities == [disease, symptom]
    assert query_event["payload"]["csv_queries"] == [
        ("2型糖尿病", pytest.approx(1.5)),
        ("糖病", pytest.approx(1.5 * 0.8)),
        ("胸痛", pytest.approx(1.0)),
        ("胸口疼", pytest.approx(1.0 * 0.8)),
    ]
    assert all("高血压" not in query for query, _ in query_event["payload"]["csv_queries"])


@pytest.mark.asyncio
async def test_bm25_search_is_offloaded_with_asyncio_to_thread(monkeypatch):
    _install_settings(monkeypatch, _settings())
    execution_context = {"inside_to_thread": False}
    search_contexts = []
    to_thread_calls = []

    async def fake_to_thread(function, *args, **kwargs):
        to_thread_calls.append((function, args, kwargs))
        execution_context["inside_to_thread"] = True
        try:
            return function(*args, **kwargs)
        finally:
            execution_context["inside_to_thread"] = False

    def capture_search(entities, **kwargs):
        search_contexts.append(execution_context["inside_to_thread"])
        return [{"code": "E11.900", "name": "2型糖尿病", "score": 0.8}]

    # Python 3.8 test environments lack asyncio.to_thread; inject the planned
    # Python 3.11 production API so failure reflects call-site behavior.
    monkeypatch.setattr(asyncio, "to_thread", fake_to_thread, raising=False)
    monkeypatch.setattr(icd_retrieval.icd_catalog, "search_icd_weighted", capture_search)

    await icd_retrieval.retrieve_candidates(
        {
            "ehr_text": "非结构化病历",
            "normalized": [
                {"raw": "糖病", "normalized": "2型糖尿病", "type": "dis"}
            ],
            "knowledge_cards": {},
        },
        max_total=12,
    )

    assert len(to_thread_calls) == 1
    assert search_contexts == [True]


@pytest.mark.asyncio
async def test_csv_retrieval_with_only_invalid_entities_returns_empty(monkeypatch):
    _install_settings(monkeypatch, _settings())
    calls = {"weighted": 0}

    def weighted_search(*args, **kwargs):
        calls["weighted"] += 1
        return [{"code": "BAD", "name": "不应召回", "score": 0.9}]

    monkeypatch.setattr(icd_retrieval.icd_catalog, "search_icd_weighted", weighted_search)

    rows = await icd_retrieval.retrieve_candidates(
        {
            "ehr_text": "即使EHR含糖尿病也不能兜底",
            "normalized": [
                {"raw": "血常规", "normalized": "血常规检查", "type": "check"},
                {"raw": "手术", "normalized": "手术治疗", "type": "treatment"},
                {"raw": "", "normalized": "", "type": "dis"},
            ],
            "knowledge_cards": {},
        },
        max_total=12,
    )

    assert rows == []
    assert calls == {"weighted": 0}
