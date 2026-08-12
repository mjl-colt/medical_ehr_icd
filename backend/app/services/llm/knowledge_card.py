from __future__ import annotations

import asyncio
import json
import functools
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Dict, List
from app.services.embedding.embedding_bge_m3 import get_embedder_singleton
from app.services.knowledge import medical_knowledge_retrieval
from app.core import prompts
from app.core.config import get_settings
from app.services.icd import icd_catalog
from app.services.utils import jsonutil
from app.services import openai_client
from app.services.llm.base import _with_system

_RAG_NONE_PLACEHOLDER = "（无向量检索命中；请仅依据 EHR 与术语撰写，勿编造检索内容。）"

def _knowledge_cards_batch_sync_rag_blocks(
    ehr_excerpt: str,
    entity_keys: list[str],
    *,
    db_url: str,
    top_k: int,
    source: str | None,
    disease_group: str | None,
    per_entity_rag_max_chars: int = 2400,
) -> dict[str, str]:
    """线程内：批量 BGE 编码 + 混合召回/精排；返回 entity -> 供 LLM 阅读的检索文本。"""
    if not entity_keys:
        return {}
    s = get_settings()
    rag_t0 = time.perf_counter()
    queries = [medical_knowledge_retrieval.build_query_text(k, ehr_excerpt) for k in entity_keys]
    embed_t0 = time.perf_counter()
    mat = get_embedder_singleton().encode(queries, batch_size=max(1, len(queries)))
    vector_top_k = max(top_k, int(s.medical_kb_vector_top_k))
    bm25_top_k = max(top_k, int(s.medical_kb_bm25_top_k))
    candidate_top_k = max(top_k, int(s.medical_kb_candidate_top_k))
    rerank_enabled = bool(s.medical_kb_rerank_enabled)
    rerank_min_score = float(s.medical_kb_rerank_min_score)
    rerank_batch_size = max(1, int(s.medical_kb_rerank_batch_size))
    rrf_k = max(1, int(s.medical_kb_rrf_k))
    max_workers = min(
        len(entity_keys),
        max(1, int(getattr(s, "medical_kb_rag_parallel_workers", 4))),
    )

    def _retrieve_one(index: int) -> tuple[str, str, list[dict[str, Any]]]:
        key = entity_keys[index]
        query = queries[index]
        emb = mat[index].tolist()
        entity_t0 = time.perf_counter()
        fused = medical_knowledge_retrieval.search_chunks_hybrid_candidates(
            db_url=db_url,
            query_text=query,
            query_embedding=emb,
            final_top_k=top_k,
            vector_top_k=vector_top_k,
            bm25_top_k=bm25_top_k,
            candidate_top_k=candidate_top_k,
            source=source,
            disease_group=disease_group,
            rrf_k=rrf_k,
        )
        return key, query, fused

    retrieve_t0 = time.perf_counter()
    if max_workers <= 1:
        retrieved = [_retrieve_one(i) for i in range(len(entity_keys))]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            retrieved = list(pool.map(_retrieve_one, range(len(entity_keys))))

    fused_groups = [(query, fused) for _, query, fused in retrieved]
    if rerank_enabled:
        rerank_t0 = time.perf_counter()
        ranked_groups = medical_knowledge_retrieval.rerank_hits_grouped(
            fused_groups,
            top_k=top_k,
            min_score=rerank_min_score,
            batch_size=rerank_batch_size,
        )
    else:
        ranked_groups = [[] for _ in retrieved]

    out: dict[str, str] = {}
    for (key, _, fused), ranked in zip(retrieved, ranked_groups):
        hits = ranked if ranked else fused[:top_k]
        block = medical_knowledge_retrieval.join_rag_texts_only(hits).strip()
        if not block:
            out[key] = _RAG_NONE_PLACEHOLDER
        else:
            out[key] = block[:per_entity_rag_max_chars]
    return out

def _parse_knowledge_cards_batch_llm(
    text: str,
    expected_keys: list[str] | None = None,
) -> dict[str, str]:
    try:
        data = jsonutil.parse_json_lenient(text)
    except (json.JSONDecodeError, ValueError):
        return {}
    rows: list[Any]
    if isinstance(data, dict) and isinstance(data.get("cards"), list):
        rows = data["cards"]
    elif isinstance(data, list):
        rows = data
    else:
        return {}
    expected = [k for k in (expected_keys or []) if k]
    expected_set = set(expected)
    parsed: dict[str, str] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        ent = str(row.get("entity") or row.get("term") or "").strip()
        md = str(row.get("markdown") or row.get("content") or "").strip()
        if not md:
            continue
        if ent and (not expected_set or ent in expected_set):
            parsed[ent] = md
            continue
        if idx < len(expected) and expected[idx] not in parsed:
            parsed[expected[idx]] = md
    return parsed

async def knowledge_card(
    ehr: str,
    entity: str,
    *,
    retrieved_context: str | None = None,
) -> str:
    """Fallback single-card generation used when batch JSON misses one entity."""
    key = (entity or "").strip()
    if not key:
        return ""
    excerpt = ehr[:1200]
    s = get_settings()
    ctx = (retrieved_context or "").strip() or _RAG_NONE_PLACEHOLDER
    user_prompt = prompts.KNOWLEDGE_CARDS_BATCH_V1.format(
        ehr_excerpt=excerpt,
        entities_json=json.dumps([key], ensure_ascii=False),
        per_entity_retrieved_context_json=json.dumps({key: ctx}, ensure_ascii=False),
    )
    raw = await openai_client.chat_completion_text(
        _with_system(user_prompt),
        stream=s.llm_json_use_stream,
        temperature=0.25,
        thinking=bool(getattr(s, "knowledge_card_llm_thinking", False)),
    )
    parsed = _parse_knowledge_cards_batch_llm(raw, [key])
    md = (parsed.get(key) or "").strip()
    if md:
        return md
    return (
        f"## {key}\n\n"
        f"- EHR context: {excerpt[:240]}\n"
        f"- ICD retrieval direction: use the normalized term and available EHR context for candidate retrieval."
    )

async def knowledge_cards_batch(ehr: str, entity_keys: list[str]) -> dict[str, str]:
    """一次 LLM 生成多张知识卡；RAG 批量编码；解析失败或缺实体时回退单卡 knowledge_card。"""
    keys = list(dict.fromkeys(k.strip() for k in entity_keys if (k or "").strip()))
    if not keys:
        return {}
    excerpt = ehr[:1200]
    s = get_settings()
    url = (s.medical_kb_pg_url or "").strip()
    top_k = max(0, int(s.medical_kb_top_k))
    ctx_map: dict[str, str]
    total_t0 = time.perf_counter()
    rag_elapsed = 0.0
    if url and top_k > 0:
        src = (s.medical_kb_source or "").strip() or None
        dg = (s.medical_kb_disease_group or "").strip() or None
        loop = asyncio.get_running_loop()
        rag_t0 = time.perf_counter()
        ctx_map = await loop.run_in_executor(
            None,
            functools.partial(
                _knowledge_cards_batch_sync_rag_blocks,
                excerpt,
                keys,
                db_url=url,
                top_k=top_k,
                source=src,
                disease_group=dg,
            ),
        )
        rag_elapsed = time.perf_counter() - rag_t0
    else:
        ctx_map = {k: _RAG_NONE_PLACEHOLDER for k in keys}

    payload_ctx = json.dumps(ctx_map, ensure_ascii=False)
    if len(payload_ctx) > 28000:
        payload_ctx = payload_ctx[:28000] + "\n…（ per-entity 检索文本已截断）"

    user_prompt = prompts.KNOWLEDGE_CARDS_BATCH_V1.format(
        ehr_excerpt=excerpt,
        entities_json=json.dumps(keys, ensure_ascii=False),
        per_entity_retrieved_context_json=payload_ctx,
    )
    msgs = _with_system(user_prompt)
    llm_t0 = time.perf_counter()
    raw = await openai_client.chat_completion_text(
        msgs,
        stream=s.llm_json_use_stream,
        temperature=0.25,
        thinking=bool(getattr(s, "knowledge_card_llm_thinking", False)),
    )
    llm_elapsed = time.perf_counter() - llm_t0
    by_entity = _parse_knowledge_cards_batch_llm(raw, keys)
    out: dict[str, str] = {}
    for k in keys:
        md = (by_entity.get(k) or "").strip()
        if md:
            out[k] = md
    missing = [k for k in keys if k not in out]
    for k in missing:
        fallback_t0 = time.perf_counter()
        out[k] = await knowledge_card(ehr, k, retrieved_context=ctx_map.get(k))
    return out

async def knowledge_cards_stream(ehr: str, entity_keys: list[str]):
    """Generate cards per entity concurrently and yield each card as soon as it is ready."""
    keys = list(dict.fromkeys(k.strip() for k in entity_keys if (k or "").strip()))
    if not keys:
        return
    excerpt = ehr[:1200]
    s = get_settings()
    url = (s.medical_kb_pg_url or "").strip()
    top_k = max(0, int(s.medical_kb_top_k))
    total_t0 = time.perf_counter()
    rag_elapsed = 0.0
    if url and top_k > 0:
        src = (s.medical_kb_source or "").strip() or None
        dg = (s.medical_kb_disease_group or "").strip() or None
        loop = asyncio.get_running_loop()
        rag_t0 = time.perf_counter()
        ctx_map = await loop.run_in_executor(
            None,
            functools.partial(
                _knowledge_cards_batch_sync_rag_blocks,
                excerpt,
                keys,
                db_url=url,
                top_k=top_k,
                source=src,
                disease_group=dg,
            ),
        )
        rag_elapsed = time.perf_counter() - rag_t0
    else:
        ctx_map = {k: _RAG_NONE_PLACEHOLDER for k in keys}

    max_workers = min(
        len(keys),
        max(1, int(getattr(s, "knowledge_card_llm_parallel_workers", 3))),
    )
    sem = asyncio.Semaphore(max_workers)

    async def _generate_one(key: str) -> tuple[str, str]:
        async with sem:
            llm_t0 = time.perf_counter()
            md = await knowledge_card(ehr, key, retrieved_context=ctx_map.get(key))
            return key, md

    tasks = [asyncio.create_task(_generate_one(k)) for k in keys]
    try:
        for fut in asyncio.as_completed(tasks):
            key, md = await fut
            yield key, md
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
