"""pgvector 检索 medical_knowledge_chunks；仅使用 rag_text 拼给本项目的 LLM。"""
from __future__ import annotations

import logging
import time
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from psycopg import errors as pg_errors

from app.core.config import get_settings
from app.services.db_pgvector import connect_pg

logger = logging.getLogger(__name__)
_RERANK_UNAVAILABLE_REASON: Optional[str] = None
_RERANK_LOCK = threading.Lock()


def to_pgvector_text(vec: List[float]) -> str:
    return "[" + ",".join(str(float(x)) for x in vec) + "]"


def search_chunks(
    db_url: str,
    query_embedding: List[float],
    top_k: int = 10,
    source: Optional[str] = None,
    disease_group: Optional[str] = None,
) -> List[Dict[str, Any]]:
    where_clauses: List[str] = []
    query_vector = to_pgvector_text(query_embedding)
    params: Dict[str, Any] = {"embedding": query_vector, "top_k": top_k}

    if source:
        where_clauses.append("source = %(source)s")
        params["source"] = source
    if disease_group:
        where_clauses.append("disease_group = %(disease_group)s")
        params["disease_group"] = disease_group

    where_sql = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""

    sql = f"""
    SELECT
        source,
        concept_id,
        chunk_id,
        language,
        title,
        disease_group,
        chunk_type,
        metadata,
        embedding_text,
        rag_text,
        1 - (embedding <=> %(embedding)s::vector) AS similarity
    FROM medical_knowledge_chunks
    {where_sql}
    ORDER BY embedding <=> %(embedding)s::vector
    LIMIT %(top_k)s;
    """

    try:
        with connect_pg(db_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
    except Exception:
        logger.exception("medical_knowledge_chunks vector search failed")
        return []

    hits: List[Dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        (
            src,
            concept_id,
            chunk_id,
            language,
            title,
            dg,
            chunk_type,
            metadata,
            embedding_text,
            rag_text,
            similarity,
        ) = row
        hits.append(
            {
                "rank": rank,
                "score": float(similarity) if similarity is not None else 0.0,
                "source": src,
                "concept_id": concept_id,
                "chunk_id": chunk_id,
                "language": language,
                "title": title,
                "disease_group": dg,
                "chunk_type": chunk_type,
                "metadata": metadata,
                "embedding_text": embedding_text,
                "rag_text": rag_text,
            },
        )
    return hits


def search_chunks_bm25(
    db_url: str,
    query_text: str,
    top_k: int = 10,
    source: Optional[str] = None,
    disease_group: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """PostgreSQL 全文检索召回，补足短实体名、药品名、检查名等精确匹配。"""
    q = (query_text or "").strip()
    if not q or top_k <= 0:
        return []

    where_clauses: List[str] = []
    params: Dict[str, Any] = {
        "query": q,
        "like_query": f"%{q}%",
        "top_k": top_k,
    }
    if source:
        where_clauses.append("source = %(source)s")
        params["source"] = source
    if disease_group:
        where_clauses.append("disease_group = %(disease_group)s")
        params["disease_group"] = disease_group

    filters = " AND ".join(where_clauses)
    filter_sql = f"AND {filters}" if filters else ""
    s = get_settings()
    include_rag_text_like = bool(getattr(s, "medical_kb_bm25_include_rag_text_like", False))
    statement_timeout_ms = max(0, int(getattr(s, "medical_kb_bm25_statement_timeout_ms", 5000)))
    rag_text_like_score_sql = (
        "WHEN coalesce(rag_text, '') ILIKE %(like_query)s THEN 0.15"
        if include_rag_text_like
        else ""
    )
    rag_text_like_where_sql = (
        "OR coalesce(rag_text, '') ILIKE %(like_query)s"
        if include_rag_text_like
        else ""
    )

    sql = f"""
    WITH q AS (
        SELECT websearch_to_tsquery('simple', %(query)s) AS tsq
    )
    SELECT
        source,
        concept_id,
        chunk_id,
        language,
        title,
        disease_group,
        chunk_type,
        metadata,
        embedding_text,
        rag_text,
        (
            ts_rank_cd(
                to_tsvector('simple', coalesce(title, '') || ' ' || coalesce(embedding_text, '') || ' ' || coalesce(rag_text, '')),
                q.tsq
            )
            + CASE
                WHEN coalesce(title, '') ILIKE %(like_query)s THEN 0.35
                WHEN coalesce(embedding_text, '') ILIKE %(like_query)s THEN 0.25
                {rag_text_like_score_sql}
                ELSE 0
              END
        ) AS bm25_score
    FROM medical_knowledge_chunks, q
    WHERE (
        to_tsvector('simple', coalesce(title, '') || ' ' || coalesce(embedding_text, '') || ' ' || coalesce(rag_text, '')) @@ q.tsq
        OR coalesce(title, '') ILIKE %(like_query)s
        OR coalesce(embedding_text, '') ILIKE %(like_query)s
        {rag_text_like_where_sql}
    )
    {filter_sql}
    ORDER BY bm25_score DESC
    LIMIT %(top_k)s;
    """

    try:
        with connect_pg(db_url) as conn:
            with conn.cursor() as cur:
                if statement_timeout_ms > 0:
                    cur.execute("SELECT set_config('statement_timeout', %s, true)", (f"{statement_timeout_ms}ms",))
                cur.execute(sql, params)
                rows = cur.fetchall()
    except pg_errors.QueryCanceled:
        logger.warning(
            "medical_knowledge_chunks bm25 search timed out after %sms; use vector/RRF fallback: %s",
            statement_timeout_ms,
            q,
        )
        return []
    except Exception:
        logger.exception("medical_knowledge_chunks bm25 search failed")
        return []

    hits: List[Dict[str, Any]] = []
    for rank, row in enumerate(rows, start=1):
        (
            src,
            concept_id,
            chunk_id,
            language,
            title,
            dg,
            chunk_type,
            metadata,
            embedding_text,
            rag_text,
            bm25_score,
        ) = row
        hits.append(
            {
                "rank": rank,
                "score": float(bm25_score) if bm25_score is not None else 0.0,
                "source": src,
                "concept_id": concept_id,
                "chunk_id": chunk_id,
                "language": language,
                "title": title,
                "disease_group": dg,
                "chunk_type": chunk_type,
                "metadata": metadata,
                "embedding_text": embedding_text,
                "rag_text": rag_text,
                "retrieval_source": "bm25",
            },
        )
    return hits


def _doc_key(hit: Dict[str, Any]) -> Tuple[str, str, str]:
    return (
        str(hit.get("source") or ""),
        str(hit.get("concept_id") or ""),
        str(hit.get("chunk_id") or ""),
    )


def rrf_fuse(
    ranked_lists: Iterable[Tuple[str, List[Dict[str, Any]]]],
    *,
    rrf_k: int = 60,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion：融合向量/BM25 的排名，避免直接混用异构分数。"""
    by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    scores: Dict[Tuple[str, str, str], float] = {}
    sources: Dict[Tuple[str, str, str], List[str]] = {}
    for name, hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            key = _doc_key(hit)
            if key == ("", "", ""):
                key = (str(id(hit)), "", "")
            if key not in by_key:
                by_key[key] = dict(hit)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            sources.setdefault(key, []).append(name)

    fused: List[Dict[str, Any]] = []
    for key, hit in by_key.items():
        row = dict(hit)
        row["rrf_score"] = scores[key]
        row["retrieval_source"] = "+".join(dict.fromkeys(sources.get(key, [])))
        fused.append(row)
    fused.sort(key=lambda x: float(x.get("rrf_score", 0.0)), reverse=True)
    for rank, row in enumerate(fused, start=1):
        row["rank"] = rank
    return fused[: max(0, limit)]


class BGEReranker:
    def __init__(self, model_name: str, *, use_fp16: bool = False) -> None:
        from FlagEmbedding import FlagReranker

        self._model = FlagReranker(model_name, use_fp16=use_fp16)

    def score(self, pairs: List[Tuple[str, str]], *, batch_size: int = 12) -> List[float]:
        if not pairs:
            return []
        raw = self._model.compute_score(pairs, batch_size=batch_size)
        if isinstance(raw, (int, float)):
            return [float(raw)]
        return [float(x) for x in raw]


@lru_cache(maxsize=1)
def get_reranker_singleton() -> BGEReranker:
    s = get_settings()
    model_name = (s.medical_kb_rerank_model_name or "BAAI/bge-reranker-v2-m3").strip()
    if _looks_like_local_path(model_name) and not Path(model_name).exists():
        raise FileNotFoundError(f"rerank model path does not exist: {model_name}")
    return BGEReranker(
        model_name=model_name,
        use_fp16=s.bge_m3_use_fp16,
    )


def _looks_like_local_path(value: str) -> bool:
    if not value:
        return False
    return (
        value.startswith((".", "~", "/", "\\"))
        or len(value) > 2
        and value[1] == ":"
        and value[2] in ("/", "\\")
    )


def _score_rerank_pairs(
    pairs: List[Tuple[str, str]],
    *,
    batch_size: int,
) -> List[float]:
    # FlagReranker/torch inference is not guaranteed to be thread-safe.
    with _RERANK_LOCK:
        return get_reranker_singleton().score(pairs, batch_size=max(1, batch_size))


def rerank_hits(
    query_text: str,
    hits: List[Dict[str, Any]],
    *,
    top_k: int,
    min_score: float = 0.0,
    batch_size: int = 12,
) -> List[Dict[str, Any]]:
    """交叉编码精排；模型不可用时回退到 RRF 候选顺序。"""
    global _RERANK_UNAVAILABLE_REASON
    q = (query_text or "").strip()
    if not q or not hits or top_k <= 0:
        return []
    if _RERANK_UNAVAILABLE_REASON:
        return hits[:top_k]
    pairs = [
        (
            q,
            str(h.get("rag_text") or h.get("embedding_text") or h.get("title") or "")[:4000],
        )
        for h in hits
    ]
    try:
        scores = _score_rerank_pairs(pairs, batch_size=batch_size)
    except Exception as exc:
        _RERANK_UNAVAILABLE_REASON = str(exc)
        logger.warning(
            "medical knowledge rerank disabled for this process; use fused candidates directly: %s",
            _RERANK_UNAVAILABLE_REASON,
        )
        return hits[:top_k]

    reranked: List[Dict[str, Any]] = []
    for hit, score in zip(hits, scores):
        if score < min_score:
            continue
        row = dict(hit)
        row["rerank_score"] = score
        reranked.append(row)
    reranked.sort(key=lambda x: float(x.get("rerank_score", 0.0)), reverse=True)
    for rank, row in enumerate(reranked, start=1):
        row["rank"] = rank
    return reranked[:top_k]


def rerank_hits_grouped(
    query_hit_groups: List[Tuple[str, List[Dict[str, Any]]]],
    *,
    top_k: int,
    min_score: float = 0.0,
    batch_size: int = 12,
) -> List[List[Dict[str, Any]]]:
    """Batch rerank several entity candidate lists without changing ranking semantics."""
    global _RERANK_UNAVAILABLE_REASON
    if top_k <= 0:
        return [[] for _ in query_hit_groups]
    if _RERANK_UNAVAILABLE_REASON:
        return [hits[:top_k] for _, hits in query_hit_groups]

    flat_pairs: List[Tuple[str, str]] = []
    spans: List[Tuple[int, int]] = []
    for query_text, hits in query_hit_groups:
        q = (query_text or "").strip()
        start = len(flat_pairs)
        if q and hits:
            flat_pairs.extend(
                (
                    q,
                    str(h.get("rag_text") or h.get("embedding_text") or h.get("title") or "")[:4000],
                )
                for h in hits
            )
        spans.append((start, len(flat_pairs)))

    if not flat_pairs:
        return [[] for _ in query_hit_groups]

    try:
        flat_scores = _score_rerank_pairs(flat_pairs, batch_size=batch_size)
    except Exception as exc:
        _RERANK_UNAVAILABLE_REASON = str(exc)
        logger.warning(
            "medical knowledge rerank disabled for this process; use fused candidates directly: %s",
            _RERANK_UNAVAILABLE_REASON,
        )
        return [hits[:top_k] for _, hits in query_hit_groups]

    results: List[List[Dict[str, Any]]] = []
    for (_, hits), (start, end) in zip(query_hit_groups, spans):
        scores = flat_scores[start:end]
        reranked: List[Dict[str, Any]] = []
        for hit, score in zip(hits, scores):
            if score < min_score:
                continue
            row = dict(hit)
            row["rerank_score"] = score
            reranked.append(row)
        reranked.sort(key=lambda x: float(x.get("rerank_score", 0.0)), reverse=True)
        for rank, row in enumerate(reranked, start=1):
            row["rank"] = rank
        results.append(reranked[:top_k])
    return results


def search_chunks_hybrid_candidates(
    db_url: str,
    query_text: str,
    query_embedding: List[float],
    *,
    final_top_k: int = 2,
    vector_top_k: int = 8,
    bm25_top_k: int = 8,
    candidate_top_k: int = 12,
    source: Optional[str] = None,
    disease_group: Optional[str] = None,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    retrieval_t0 = time.perf_counter()
    vector_hits = search_chunks(
        db_url=db_url,
        query_embedding=query_embedding,
        top_k=vector_top_k,
        source=source,
        disease_group=disease_group,
    )
    for hit in vector_hits:
        hit["retrieval_source"] = "vector"

    bm25_hits = search_chunks_bm25(
        db_url=db_url,
        query_text=query_text,
        top_k=bm25_top_k,
        source=source,
        disease_group=disease_group,
    )
    fused = rrf_fuse(
        (("vector", vector_hits), ("bm25", bm25_hits)),
        rrf_k=rrf_k,
        limit=max(candidate_top_k, final_top_k),
    )
    retrieval_elapsed = time.perf_counter() - retrieval_t0
    print(
        f"[timing] krc.search.retrieval query={query_text!r} vector_hits={len(vector_hits)} bm25_hits={len(bm25_hits)} fused_hits={len(fused)} elapsed={retrieval_elapsed:.3f}s",
        flush=True,
    )
    return fused


def search_chunks_hybrid(
    db_url: str,
    query_text: str,
    query_embedding: List[float],
    *,
    final_top_k: int = 2,
    vector_top_k: int = 8,
    bm25_top_k: int = 8,
    candidate_top_k: int = 12,
    source: Optional[str] = None,
    disease_group: Optional[str] = None,
    rerank_enabled: bool = True,
    rerank_min_score: float = 0.0,
    rerank_batch_size: int = 12,
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    total_t0 = time.perf_counter()
    retrieval_t0 = time.perf_counter()
    vector_hits = search_chunks(
        db_url=db_url,
        query_embedding=query_embedding,
        top_k=vector_top_k,
        source=source,
        disease_group=disease_group,
    )
    for hit in vector_hits:
        hit["retrieval_source"] = "vector"

    bm25_hits = search_chunks_bm25(
        db_url=db_url,
        query_text=query_text,
        top_k=bm25_top_k,
        source=source,
        disease_group=disease_group,
    )
    fused = rrf_fuse(
        (("vector", vector_hits), ("bm25", bm25_hits)),
        rrf_k=rrf_k,
        limit=max(candidate_top_k, final_top_k),
    )
    retrieval_elapsed = time.perf_counter() - retrieval_t0
    print(
        f"[timing] krc.search.retrieval query={query_text!r} vector_hits={len(vector_hits)} bm25_hits={len(bm25_hits)} fused_hits={len(fused)} elapsed={retrieval_elapsed:.3f}s",
        flush=True,
    )
    if rerank_enabled:
        rerank_t0 = time.perf_counter()
        ranked = rerank_hits(
            query_text,
            fused,
            top_k=final_top_k,
            min_score=rerank_min_score,
            batch_size=rerank_batch_size,
        )
        rerank_elapsed = time.perf_counter() - rerank_t0
        print(
            f"[timing] krc.search.rerank query={query_text!r} input_hits={len(fused)} output_hits={len(ranked)} elapsed={rerank_elapsed:.3f}s",
            flush=True,
        )
        if ranked:
            print(
                f"[timing] krc.search.total query={query_text!r} elapsed={time.perf_counter() - total_t0:.3f}s",
                flush=True,
            )
            return ranked
    else:
        print(
            f"[timing] krc.search.rerank query={query_text!r} enabled=false elapsed=0.000s",
            flush=True,
        )
    result = fused[:final_top_k]
    print(
        f"[timing] krc.search.total query={query_text!r} elapsed={time.perf_counter() - total_t0:.3f}s",
        flush=True,
    )
    return result


def join_rag_texts_only(hits: List[Dict[str, Any]]) -> str:
    """只拼接 rag_text，供大模型参考。"""
    parts: List[str] = []
    for h in hits:
        t = (h.get("rag_text") or "").strip()
        if not t:
            continue
        parts.append(t)
    return "\n\n---\n\n".join(parts)


def build_query_text(entity: str, ehr_excerpt: str) -> str:
    return (entity or "").strip()
