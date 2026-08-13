from __future__ import annotations

import pytest

from app.services.icd_rag_prepare import build_semantic_text, strip_markdown_to_plain
from app.services import icd_rag_engine
from app.services.icd_retrieval import (
    build_rag_queries_from_knowledge_cards,
    merge_icd_candidate_sources,
    retrieve_candidates,
)


def test_build_semantic_text_format():
    s = build_semantic_text("E11.900", "2型糖尿病", "NIDDM", "内分泌")
    assert s.startswith("E11.900")
    assert "2型糖尿病" in s
    assert s.endswith(" ")


def test_strip_markdown():
    md = "# 标题\n正文**粗** [链](http://x)\n"
    t = strip_markdown_to_plain(md)
    assert "标题" in t
    assert "http" not in t


def test_merge_icd_candidate_sources_uses_rrf_and_keeps_both_sources():
    csv_h = [{"code": "A", "name": "a", "score": 0.4, "match_reason": "x"}]
    rag_h = [{"code": "A", "name": "a", "score": 0.85, "match_reason": "y", "rag_similarity": 0.9}]
    out = merge_icd_candidate_sources(csv_h, rag_h, max_total=10, merge_min_score=0.1)
    assert len(out) == 1
    assert out[0]["code"] == "A"
    assert out[0]["score"] == 1.0
    assert out[0]["retrieval_source"] == "csv+rag"
    assert out[0]["csv_rank"] == 1
    assert out[0]["rag_rank"] == 1


def test_build_rag_queries_only_from_card_semantic_queries():
    """RAG 输入仅为知识卡，不得混入 ehr / normalized 查询串。"""
    state = {
        "ehr_text": "不应进入RAG的唯一标识词__EHR_ONLY__",
        "normalized": [{"normalized": "__NORM_ONLY__", "raw": "x", "type": "disease", "source": "llm"}],
        "knowledge_card_semantic_queries": {"card": "__SEMANTIC_ONLY__ 慢性胃炎"},
        "knowledge_cards": {"慢性胃炎": "## 定义\n胃黏膜慢性炎症，与幽门螺杆菌相关。"},
    }
    wq = build_rag_queries_from_knowledge_cards(state, max_queries=10)
    assert len(wq) == 1
    q0 = wq[0][0]
    assert "__EHR_ONLY__" not in q0
    assert "__NORM_ONLY__" not in q0
    assert "__SEMANTIC_ONLY__" in q0
    assert "慢性胃炎" in q0
    assert "胃黏膜" in q0 or "慢性" in q0


def test_load_faiss_rejects_index_meta_count_mismatch(monkeypatch, tmp_path):
    class FakeIndex:
        d = 3
        ntotal = 2

    class FakeFaiss:
        @staticmethod
        def read_index(path):
            return FakeIndex()

    index_path = tmp_path / "index.bin"
    meta_path = tmp_path / "meta.json"
    index_path.write_bytes(b"fake")
    meta_path.write_text('[{"code": "A"}]', encoding="utf-8")

    monkeypatch.setattr(icd_rag_engine, "resolved_index_path", lambda: index_path)
    monkeypatch.setattr(icd_rag_engine, "resolved_meta_path", lambda: meta_path)
    monkeypatch.setitem(__import__("sys").modules, "faiss", FakeFaiss)
    icd_rag_engine.reset_rag_cache()

    with pytest.raises(ValueError, match="数量不一致"):
        icd_rag_engine._load_faiss_and_meta()


@pytest.mark.asyncio
async def test_retrieve_candidates_csv_only_without_rag_flag(monkeypatch):
    monkeypatch.setenv("ICD_RAG_ENABLED", "false")
    from app.core import config as cfg

    cfg.get_settings.cache_clear()
    state = {
        "ehr_text": "初步诊断：2型糖尿病不伴有并发症。",
        "normalized": [
            {
                "raw": "2型糖尿病",
                "normalized": "2型糖尿病",
                "type": "dis",
            }
        ],
        "knowledge_cards": {},
    }
    rows = await retrieve_candidates(state, max_total=12)
    assert rows
    assert all(r.get("code") for r in rows)
    assert all("match_reason" in r for r in rows)
