from __future__ import annotations

from app.services import medical_knowledge_retrieval as mkr


def _hit(concept_id: str, chunk_id: str, text: str) -> dict:
    return {
        "source": "kb",
        "concept_id": concept_id,
        "chunk_id": chunk_id,
        "rag_text": text,
        "score": 1.0,
    }


def test_rrf_fuse_deduplicates_and_keeps_sources():
    vector_hits = [_hit("c1", "a", "vector first"), _hit("c2", "b", "vector second")]
    bm25_hits = [_hit("c2", "b", "bm25 duplicate"), _hit("c3", "c", "bm25 third")]

    out = mkr.rrf_fuse((("vector", vector_hits), ("bm25", bm25_hits)), rrf_k=60, limit=10)

    assert [x["concept_id"] for x in out] == ["c2", "c1", "c3"]
    assert out[0]["retrieval_source"] == "vector+bm25"
    assert len(out) == 3


def test_search_chunks_hybrid_uses_rerank_when_available(monkeypatch):
    monkeypatch.setattr(
        mkr,
        "search_chunks",
        lambda **kwargs: [_hit("c1", "a", "低相关"), _hit("c2", "b", "高相关")],
    )
    monkeypatch.setattr(mkr, "search_chunks_bm25", lambda **kwargs: [_hit("c3", "c", "关键词命中")])

    def fake_rerank(query_text, hits, *, top_k, min_score=0.0, batch_size=12):
        ranked = sorted(hits, key=lambda h: str(h["concept_id"]) == "c3", reverse=True)
        return ranked[:top_k]

    monkeypatch.setattr(mkr, "rerank_hits", fake_rerank)

    out = mkr.search_chunks_hybrid(
        db_url="postgresql://unused",
        query_text="关键词",
        query_embedding=[0.1, 0.2],
        final_top_k=1,
        rerank_enabled=True,
    )

    assert out[0]["concept_id"] == "c3"


def test_search_chunks_hybrid_falls_back_to_fused_when_rerank_empty(monkeypatch):
    monkeypatch.setattr(mkr, "search_chunks", lambda **kwargs: [_hit("c1", "a", "vector")])
    monkeypatch.setattr(mkr, "search_chunks_bm25", lambda **kwargs: [_hit("c2", "b", "bm25")])
    monkeypatch.setattr(mkr, "rerank_hits", lambda *args, **kwargs: [])

    out = mkr.search_chunks_hybrid(
        db_url="postgresql://unused",
        query_text="实体",
        query_embedding=[0.1, 0.2],
        final_top_k=2,
        rerank_enabled=True,
    )

    assert [x["concept_id"] for x in out] == ["c1", "c2"]
