from __future__ import annotations
import asyncio
import json
import functools
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Dict, List
from app.services.embedding_bge_m3 import get_embedder_singleton
from app.services import medical_knowledge_retrieval
from app.core import prompts
from app.core.config import get_settings
from app.services import icd_catalog, jsonutil, openai_client
from app.services.ablation_metrics import get_recorder
from app.services.rank_fusion import fuse_rankings


def _with_system(user_content: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": prompts.ICD_SYSTEM_V1},
        {"role": "user", "content": user_content},
    ]


def _use_prompt_v2() -> bool:
    return str(getattr(get_settings(), "llm_prompt_variant", "v1")).strip().lower() == "v2"


def _prompt_variant() -> str:
    s = get_settings()
    return str(
        getattr(s, "icd_pipeline_prompt_variant", None)
        or getattr(s, "llm_prompt_variant", "v1")
        or "v1"
    ).strip().lower()


def _use_prompt_v3() -> bool:
    return _prompt_variant() == "v3"


def _rank_context_suffix() -> str:
    return (
        "\n\n——\n"
        + prompts.CANDIDATE_FIELD_LEGEND
        + "\n\n"
        + prompts.CLINICAL_CODING_HINTS_V1
    )


def _filter_rank_items(
    items_llm: List[Dict[str, Any]],
    reference: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_code = {str(r.get("code", "")).strip(): r for r in reference if r.get("code")}
    allowed = set(by_code.keys())
    out: List[Dict[str, Any]] = []
    for x in items_llm:
        if not isinstance(x, dict):
            continue
        code = str(x.get("code", "")).strip()
        if code not in allowed:
            continue
        row = by_code[code]
        try:
            sc = float(x.get("score", 0.5))
        except (TypeError, ValueError):
            sc = 0.5
        out.append(
            {
                "code": code,
                "name": str(x.get("name") or row.get("name") or code),
                "score": sc,
            },
        )
    if out:
        return out[:10]
    return [
        {
            "code": str(c.get("code", "")),
            "name": str(c.get("name", "")),
            "score": float(c.get("score", 0.45)),
        }
        for c in reference[:8]
        if c.get("code")
    ]


def _minimal_candidates(candidates: List[Dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "code": str(row.get("code") or "").strip(),
            "name": str(row.get("name") or row.get("code") or "").strip(),
        }
        for row in candidates
        if str(row.get("code") or "").strip()
    ]


def _rank_rows_from_data(
    data: Any,
    candidates: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], bool]:
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        items = []
    by_code = {
        str(row.get("code") or "").strip(): row
        for row in candidates
        if str(row.get("code") or "").strip()
    }
    input_order = {code: index for index, code in enumerate(by_code)}
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip()
        if code not in by_code or code in seen:
            continue
        try:
            score = float(item.get("score"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        seen.add(code)
        reference = by_code[code]
        rows.append(
            {
                "code": code,
                "name": str(reference.get("name") or code),
                "score": max(0.0, min(1.0, score)),
            },
        )
    complete = len(rows) == len(by_code) and seen == set(by_code)
    for code, reference in by_code.items():
        if code in seen:
            continue
        rows.append(
            {
                "code": code,
                "name": str(reference.get("name") or code),
                "score": 0.0,
            },
        )
    rows.sort(key=lambda row: (-float(row["score"]), input_order[row["code"]]))
    return rows, complete


async def _rank_all_candidates_v3(
    ehr: str,
    candidates: List[Dict[str, Any]],
    template: str,
) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    s = get_settings()
    payload = {
        "ehr": str(ehr or "")[: int(getattr(s, "ehr_max_chars", 32000))],
        "candidates": _minimal_candidates(candidates),
    }
    prompt = template.replace("{input_json}", json.dumps(payload, ensure_ascii=False))
    attempts = int(getattr(s, "llm_structured_repair_attempts_v4", 1))
    last_rows: list[dict[str, Any]] = []
    for attempt in range(attempts + 1):
        current_prompt = prompt
        if attempt:
            current_prompt += (
                "\n上次输出缺项或格式错误。请输出全部候选，每个code恰好一次，"
                "并原样携带该code对应的规范疾病描述name。"
            )
        data = await llm_json_from_user_prompt(current_prompt)
        last_rows, complete = _rank_rows_from_data(data, candidates)
        if complete:
            return last_rows
    return last_rows


async def llm_json_from_user_prompt(user_prompt: str, *, temperature: float = 0.12) -> Any:
    s = get_settings()
    msgs = _with_system(user_prompt)
    text = await openai_client.chat_completion_text(
        msgs,
        stream=s.llm_json_use_stream,
        temperature=temperature,
    )
    try:
        return jsonutil.parse_json_lenient(text)
    except (json.JSONDecodeError, ValueError):
        try:
            return jsonutil.parse_json_block(text)
        except (json.JSONDecodeError, ValueError):
            return []


def _standardization_rows(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, dict):
        rows = data.get("entities") or []
    elif isinstance(data, list):
        rows = data
    else:
        rows = []
    return [row for row in rows if isinstance(row, dict)]


def _as_keep(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "否"}
    return bool(value)


def _standardized_entity(
    item: Dict[str, Any], original_by_raw: Dict[str, Dict[str, Any]]
) -> Dict[str, Any] | None:
    raw = str(item.get("raw") or "").strip()
    entity_type = str(item.get("type") or "").strip().lower()
    if not raw or entity_type not in {"dis", "sym"}:
        return None
    keep = _as_keep(item.get("keep", True))
    row: Dict[str, Any] = {
        "raw": raw,
        "normalized": str(item.get("normalized") or "").strip() if keep else "",
        "type": entity_type,
        "keep": keep,
    }
    original = original_by_raw.get(raw)
    if original:
        for key in ("source", "start", "end", "section"):
            if key in original:
                row[key] = original[key]
    return row


def _passthrough_standardized_entities(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            **{
                key: item[key]
                for key in ("raw", "type", "source", "start", "end", "section")
                if key in item
            },
            "normalized": str(item.get("raw") or "").strip(),
            "keep": True,
        }
        for item in entities
        if str(item.get("raw") or "").strip()
    ]


async def standardize_entities(
    ehr: str,
    entities: List[Dict[str, Any]],
    negated_entities: List[Dict[str, Any]],
    *,
    enable_llm: bool = True,
) -> List[Dict[str, Any]]:
    """返回完整标准化判断；调用方仅将 keep=true 的 normalized 传给下游。"""
    if not entities and not negated_entities:
        return []
    if not enable_llm:
        return _passthrough_standardized_entities(entities)

    prompt = prompts.STANDARDIZE_V1.format(
        ehr=ehr[:12000],
        entities_json=json.dumps(entities, ensure_ascii=False)[:8000],
        negated_entities_json=json.dumps(negated_entities, ensure_ascii=False)[:4000],
    )
    data = await llm_json_from_user_prompt(prompt)
    rows = _standardization_rows(data)
    if not rows:
        return _passthrough_standardized_entities(entities)

    original_by_raw = {
        str(item.get("raw") or "").strip(): item
        for item in entities
        if str(item.get("raw") or "").strip()
    }
    output: List[Dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in rows:
        standardized = _standardized_entity(item, original_by_raw)
        if standardized is None:
            continue
        key = (str(standardized["raw"]).lower(), str(standardized["type"]))
        if key not in seen:
            seen.add(key)
            output.append(standardized)
    if not output:
        return _passthrough_standardized_entities(entities)

    returned_raw = {str(item.get("raw") or "").strip() for item in output}
    for item in entities:
        raw = str(item.get("raw") or "").strip()
        if raw and raw not in returned_raw:
            output.extend(_passthrough_standardized_entities([item]))
    return output


# async def knowledge_card(ehr: str, entity: str) -> str:
#     excerpt = ehr[:1200]
#     prompt = prompts.KNOWLEDGE_CARD_V1.format(entity=entity, ehr_excerpt=excerpt)
#     msgs = _with_system(prompt)
#     s = get_settings()
#     return await openai_client.chat_completion_text(
#         msgs,
#         stream=s.llm_json_use_stream,
#         temperature=0.25,
#     )
# def _knowledge_card_sync_rag_block(
#     ehr_excerpt: str,
#     entity: str,
#     *,
#     db_url: str,
#     top_k: int,
#     source: str | None,
#     disease_group: str | None,
# ) -> str | None:
#     """在线程中执行：BGE 编码 + pgvector 检索；返回 rag_text 拼接块，失败或无结果返回 None。"""
#     query = medical_knowledge_retrieval.build_query_text(entity, ehr_excerpt)
#     emb = get_embedder_singleton().encode([query], batch_size=1)[0].tolist()
#     hits = medical_knowledge_retrieval.search_chunks(
#         db_url=db_url,
#         query_embedding=emb,
#         top_k=top_k,
#         source=source,
#         disease_group=disease_group,
#     )
#     block = medical_knowledge_retrieval.join_rag_texts_only(hits)
#     return block if block.strip() else None
# async def knowledge_card(ehr: str, entity: str) -> str:
#     excerpt = ehr[:1200]
#     s = get_settings()
#     url = (s.medical_kb_pg_url or "").strip()
#     top_k = max(0, int(s.medical_kb_top_k))
#     rag_block = None
#     if url and top_k > 0:
#         src = (s.medical_kb_source or "").strip() or None
#         dg = (s.medical_kb_disease_group or "").strip() or None
#         # rag_block = await asyncio.to_thread(
#         #     _knowledge_card_sync_rag_block,
#         #     excerpt,
#         #     entity,
#         #     db_url=url,
#         #     top_k=top_k,
#         #     source=src,
#         #     disease_group=dg,
#         # )
#         loop = asyncio.get_running_loop()
#         rag_block = await loop.run_in_executor(
#             None,
#             functools.partial(
#                 _knowledge_card_sync_rag_block,
#                 excerpt,
#                 entity,
#                 db_url=url,
#                 top_k=top_k,
#                 source=src,
#                 disease_group=dg,
#             ),
#         )
#         # if rag_block:
#         #     header = prompts.KNOWLEDGE_CARD_RAG_HEADER.format(entity=entity, ehr_excerpt=excerpt)
#         #     user_content = header + rag_block + "\n\n" + prompts.KNOWLEDGE_CARD_RAG_FOOTER
#         #     msgs = _with_system(user_content)
#         #     return await openai_client.chat_completion_text(
#         #         msgs,
#         #         stream=s.llm_json_use_stream,
#         #         temperature=0.25,
#         #     )
#     # prompt = prompts.KNOWLEDGE_CARD_V1.format(entity=entity, ehr_excerpt=excerpt, retrieved_context=rag_block)
#     retrieved_context = (rag_block or "").strip() or "（无向量检索命中；请仅依据 EHR 与术语撰写，勿编造检索内容。）"
#     print(retrieved_context)
#     prompt = prompts.KNOWLEDGE_CARD_V1.format(
#         entity=entity,
#         ehr_excerpt=excerpt,
#         retrieved_context=retrieved_context,
#     )
#     msgs = _with_system(prompt)
#     return await openai_client.chat_completion_text(
#         msgs,
#         stream=s.llm_json_use_stream,
#         temperature=0.25,
#     )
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
    print(f"[timing] krc.rag start entities={len(entity_keys)}", flush=True)
    rag_t0 = time.perf_counter()
    queries = [medical_knowledge_retrieval.build_query_text(k, ehr_excerpt) for k in entity_keys]
    embed_t0 = time.perf_counter()
    mat = get_embedder_singleton().encode(queries, batch_size=max(1, len(queries)))
    print(
        f"[timing] krc.rag.embedding entities={len(entity_keys)} elapsed={time.perf_counter() - embed_t0:.3f}s",
        flush=True,
    )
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
        print(
            f"[timing] krc.rag.retrieve_entity entity={key!r} candidates={len(fused)} elapsed={time.perf_counter() - entity_t0:.3f}s",
            flush=True,
        )
        return key, query, fused

    retrieve_t0 = time.perf_counter()
    if max_workers <= 1:
        retrieved = [_retrieve_one(i) for i in range(len(entity_keys))]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            retrieved = list(pool.map(_retrieve_one, range(len(entity_keys))))
    print(
        f"[timing] krc.rag.retrieve_total entities={len(entity_keys)} workers={max_workers} elapsed={time.perf_counter() - retrieve_t0:.3f}s",
        flush=True,
    )

    fused_groups = [(query, fused) for _, query, fused in retrieved]
    if rerank_enabled:
        rerank_t0 = time.perf_counter()
        ranked_groups = medical_knowledge_retrieval.rerank_hits_grouped(
            fused_groups,
            top_k=top_k,
            min_score=rerank_min_score,
            batch_size=rerank_batch_size,
        )
        print(
            f"[timing] krc.rag.rerank_total entities={len(entity_keys)} candidates={sum(len(hits) for _, hits in fused_groups)} elapsed={time.perf_counter() - rerank_t0:.3f}s",
            flush=True,
        )
    else:
        ranked_groups = [[] for _ in retrieved]
        print(
            f"[timing] krc.rag.rerank_total entities={len(entity_keys)} enabled=false elapsed=0.000s",
            flush=True,
        )

    out: dict[str, str] = {}
    for (key, _, fused), ranked in zip(retrieved, ranked_groups):
        hits = ranked if ranked else fused[:top_k]
        print(
            f"[timing] krc.rag.entity entity={key!r} hits={len(hits)} elapsed=0.000s",
            flush=True,
        )
        block = medical_knowledge_retrieval.join_rag_texts_only(hits).strip()
        if not block:
            out[key] = _RAG_NONE_PLACEHOLDER
        else:
            out[key] = block[:per_entity_rag_max_chars]
    print(
        f"[timing] krc.rag.total entities={len(entity_keys)} elapsed={time.perf_counter() - rag_t0:.3f}s",
        flush=True,
    )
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



def _coerce_str(value: Any, *, max_chars: int) -> str:
    text = str(value or "").strip()
    return text[:max_chars]


def _coerce_str_list(value: Any, *, max_items: int, max_chars: int) -> list[str]:
    if isinstance(value, str):
        raw_items = [value]
    elif isinstance(value, list):
        raw_items = value
    else:
        raw_items = []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        text = str(item or "").strip()
        if not text:
            continue
        text = " ".join(text.split())[:max_chars]
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= max_items:
            break
    return out


def _render_retrieval_card_markdown(
    entity: str,
    semantic_query: str,
    keyword_queries: list[str],
) -> str:
    key = (entity or "").strip()
    semantic = (semantic_query or "").strip() or key
    keywords = keyword_queries or ([key] if key else [])
    chips = " ".join(f"`{query}`" for query in keywords)
    return (
        f"## {key}\n\n"
        f"**语义召回描述**\n\n{semantic}\n\n"
        f"**关键词召回词**\n\n{chips}"
    ).strip()


def _normalize_card_struct(entity: str, raw_card: dict[str, Any]) -> dict[str, Any]:
    key = (entity or "").strip()
    keyword_queries = _coerce_str_list(
        raw_card.get("keyword_queries") or raw_card.get("recall_terms"),
        max_items=5,
        max_chars=30,
    )
    if not keyword_queries and key:
        keyword_queries = [key[:30]]
    semantic_query = _coerce_str(raw_card.get("semantic_query"), max_chars=120) or key
    return {
        "semantic_query": semantic_query,
        "keyword_queries": keyword_queries[:5],
        "markdown": _render_retrieval_card_markdown(key, semantic_query, keyword_queries[:5]),
    }


def knowledge_card_keyword_queries(entity: str, card: dict[str, Any]) -> list[tuple[str, float]]:
    queries = _coerce_str_list(card.get("keyword_queries"), max_items=5, max_chars=30)
    if not queries and (entity or "").strip():
        queries = [(entity or "").strip()[:30]]
    return [(query, 1.0) for query in queries]


def knowledge_card_semantic_query(entity: str, card: dict[str, Any]) -> str:
    semantic = _coerce_str(card.get("semantic_query"), max_chars=120)
    if semantic:
        return semantic
    return (entity or "").strip()


def knowledge_card_avoid_terms(card: dict[str, Any]) -> list[str]:
    # 保留函数名供固定 runner/nodes 兼容；V4 不再生成或使用 avoid terms。
    _ = card
    return []


def _parse_knowledge_cards_structured_llm(
    text: str,
    expected_keys: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    try:
        data = jsonutil.parse_json_lenient(text)
    except (json.JSONDecodeError, ValueError):
        return {}
    if isinstance(data, dict) and isinstance(data.get("cards"), list):
        rows = data["cards"]
    elif isinstance(data, list):
        rows = data
    else:
        return {}
    expected = [k for k in (expected_keys or []) if k]
    expected_set = set(expected)
    parsed: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        ent = str(row.get("entity") or row.get("term") or "").strip()
        card = _normalize_card_struct(ent, row)
        if ent and (not expected_set or ent in expected_set):
            parsed[ent] = card
            continue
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



async def knowledge_card_structured(
    ehr: str,
    entity: str,
    *,
    retrieved_context: str | None = None,
) -> dict[str, Any]:
    key = (entity or "").strip()
    if not key:
        return _normalize_card_struct("", {})
    s = get_settings()
    ctx = (retrieved_context or "").strip() or _RAG_NONE_PLACEHOLDER
    ehr_input = str(ehr or "")[: int(getattr(s, "ehr_max_chars", 32000))]
    input_json = json.dumps(
        {"ehr": ehr_input, "entities": [key], "retrieved_context": {key: ctx}},
        ensure_ascii=False,
    )
    user_prompt = prompts.KNOWLEDGE_CARDS_RETRIEVAL_V3.format(input_json=input_json)
    raw = await openai_client.chat_completion_text(
        _with_system(user_prompt),
        stream=s.llm_json_use_stream,
        temperature=0.12,
        thinking=bool(getattr(s, "knowledge_card_llm_thinking", False)),
    )
    parsed = _parse_knowledge_cards_structured_llm(raw, [key])
    card = parsed.get(key)
    if card:
        return card
    return _normalize_card_struct(key, {"keyword_queries": [key], "semantic_query": key})


def _knowledge_card_batches(
    ehr: str,
    keys: list[str],
    ctx_map: dict[str, str],
    *,
    max_chars: int,
) -> list[list[str]]:
    """按完整请求字符预算分批；不丢实体，也不截断 EHR。"""
    batches: list[list[str]] = []
    current: list[str] = []
    budget = max(36000, int(max_chars))
    for key in keys:
        proposed = [*current, key]
        payload = json.dumps(
            {
                "ehr": ehr,
                "entities": proposed,
                "retrieved_context": {item: ctx_map.get(item, _RAG_NONE_PLACEHOLDER) for item in proposed},
            },
            ensure_ascii=False,
        )
        if current and len(payload) > budget:
            batches.append(current)
            current = [key]
        else:
            current = proposed
    if current:
        batches.append(current)
    return batches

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
        print(
            f"[timing] krc.rag.await entities={len(keys)} elapsed={rag_elapsed:.3f}s",
            flush=True,
        )
    else:
        ctx_map = {k: _RAG_NONE_PLACEHOLDER for k in keys}

    payload_ctx = json.dumps(ctx_map, ensure_ascii=False)
    if len(payload_ctx) > 28000:
        payload_ctx = payload_ctx[:28000] + "\n...<per-entity context truncated>"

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
    print(
        f"[timing] krc.llm_generate entities={len(keys)} elapsed={llm_elapsed:.3f}s",
        flush=True,
    )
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
        print(
            f"[timing] krc.llm_fallback entity={k!r} elapsed={time.perf_counter() - fallback_t0:.3f}s",
            flush=True,
        )
    print(
        f"[timing] krc.total entities={len(keys)} rag={rag_elapsed:.3f}s llm_generate={llm_elapsed:.3f}s elapsed={time.perf_counter() - total_t0:.3f}s",
        flush=True,
    )
    return out



async def knowledge_cards_batch_structured(ehr: str, entity_keys: list[str]) -> dict[str, dict[str, Any]]:
    """V4 批量生成 semantic/keyword；Markdown 仅由后端确定性渲染。"""
    keys = list(dict.fromkeys(k.strip() for k in entity_keys if (k or "").strip()))
    if not keys:
        return {}
    s = get_settings()
    ehr_input = str(ehr or "")[: int(getattr(s, "ehr_max_chars", 32000))]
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
                ehr_input,
                keys,
                db_url=url,
                top_k=top_k,
                source=src,
                disease_group=dg,
            ),
        )
        rag_elapsed = time.perf_counter() - rag_t0
        print(f"[timing] krc.rag.await entities={len(keys)} elapsed={rag_elapsed:.3f}s", flush=True)
    else:
        ctx_map = {k: _RAG_NONE_PLACEHOLDER for k in keys}
    out: dict[str, dict[str, Any]] = {}
    llm_elapsed = 0.0
    batches = _knowledge_card_batches(
        ehr_input,
        keys,
        ctx_map,
        max_chars=int(getattr(s, "knowledge_card_batch_max_chars_v4", 60000)),
    )
    repair_attempts = int(getattr(s, "llm_structured_repair_attempts_v4", 1))
    for batch in batches:
        input_json = json.dumps(
            {
                "ehr": ehr_input,
                "entities": batch,
                "retrieved_context": {key: ctx_map.get(key, _RAG_NONE_PLACEHOLDER) for key in batch},
            },
            ensure_ascii=False,
        )
        user_prompt = prompts.KNOWLEDGE_CARDS_RETRIEVAL_V3.format(input_json=input_json)
        parsed: dict[str, dict[str, Any]] = {}
        for attempt in range(repair_attempts + 1):
            prompt = user_prompt
            if attempt:
                prompt += "\n上次输出不满足 schema。请重新输出本批全部实体且只输出合法 JSON。"
            llm_t0 = time.perf_counter()
            raw = await openai_client.chat_completion_text(
                _with_system(prompt),
                stream=s.llm_json_use_stream,
                temperature=0.12,
                thinking=bool(getattr(s, "knowledge_card_llm_thinking", False)),
            )
            llm_elapsed += time.perf_counter() - llm_t0
            parsed = _parse_knowledge_cards_structured_llm(raw, batch)
            if all(key in parsed for key in batch):
                break
        for key in batch:
            out[key] = parsed.get(key) or _normalize_card_struct(
                key,
                {"semantic_query": key, "keyword_queries": [key]},
            )
    print(
        f"[timing] krc.llm_generate entities={len(keys)} batches={len(batches)} elapsed={llm_elapsed:.3f}s",
        flush=True,
    )
    print(
        f"[timing] krc.total entities={len(keys)} rag={rag_elapsed:.3f}s llm_generate={llm_elapsed:.3f}s elapsed={time.perf_counter() - total_t0:.3f}s",
        flush=True,
    )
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
        print(
            f"[timing] krc.rag.await entities={len(keys)} elapsed={rag_elapsed:.3f}s",
            flush=True,
        )
    else:
        ctx_map = {k: _RAG_NONE_PLACEHOLDER for k in keys}

    max_workers = min(
        len(keys),
        max(1, int(getattr(s, "knowledge_card_llm_parallel_workers", 3))),
    )
    sem = asyncio.Semaphore(max_workers)

    async def _generate_one(key: str) -> tuple[str, dict[str, Any]]:
        async with sem:
            llm_t0 = time.perf_counter()
            card = await knowledge_card_structured(ehr, key, retrieved_context=ctx_map.get(key))
            print(
                f"[timing] krc.llm_card entity={key!r} elapsed={time.perf_counter() - llm_t0:.3f}s",
                flush=True,
            )
            return key, card

    tasks = [asyncio.create_task(_generate_one(k)) for k in keys]
    try:
        for fut in asyncio.as_completed(tasks):
            key, card = await fut
            yield key, card
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
    print(
        f"[timing] krc.total_stream entities={len(keys)} rag={rag_elapsed:.3f}s workers={max_workers} elapsed={time.perf_counter() - total_t0:.3f}s",
        flush=True,
    )


# ===== 粗排：分组LLM排序 =====

def _coarse_rank_prompt(variant: str) -> str:
    templates = {
        "v1": prompts.COARSE_RANK_V1,
        "v2_no_example": prompts.COARSE_RANK_V2_NO_EXAMPLE,
        "v2_example": prompts.COARSE_RANK_V2_EXAMPLE,
    }
    try:
        return templates[variant]
    except KeyError as exc:
        raise ValueError(f"未知粗排提示词版本: {variant}") from exc


def _validate_coarse_items(
    items_llm: Any,
    candidates: List[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    """校验LLM粗排输出，过滤非法code，并用原候选补足请求数量。"""
    from app.services.icd_retrieval import validate_llm_rank_result

    return validate_llm_rank_result(items_llm, candidates, top_k=top_k)


async def coarse_rank_group(
    ehr_excerpt: str,
    candidates: List[Dict[str, Any]],
    *,
    top_k: int = 4,
    temperature: float = 0.15,
    prompt_variant: str = "v2_example",
) -> List[Dict[str, Any]]:
    """对单组候选进行LLM排序，返回排序+校验后的结果。"""
    if not candidates or top_k <= 0:
        return []

    if _use_prompt_v3():
        s = get_settings()
        payload = {
            "ehr": str(ehr_excerpt or "")[: int(getattr(s, "ehr_max_chars", 32000))],
            "quota": min(int(top_k), len(candidates)),
            "candidates": _minimal_candidates(candidates),
        }
        prompt = prompts.COARSE_RANK_V3.format(
            input_json=json.dumps(payload, ensure_ascii=False),
        )
    else:
        prompt = _coarse_rank_prompt(prompt_variant).format(
            ehr_excerpt=ehr_excerpt[:3000],
            candidates_json=json.dumps(candidates, ensure_ascii=False)[:8000],
            top_k=min(int(top_k), len(candidates)),
        )
    messages = _with_system(prompt)
    raw = await openai_client.chat_completion_text(
        messages,
        stream=get_settings().llm_json_use_stream,
        temperature=temperature,
    )
    try:
        data = jsonutil.parse_json_lenient(raw)
    except (json.JSONDecodeError, ValueError):
        try:
            data = jsonutil.parse_json_block(raw)
        except (json.JSONDecodeError, ValueError):
            return candidates[:top_k]

    return _validate_coarse_items(data, candidates, top_k=top_k)


async def coarse_rank_batch(
    ehr_text: str,
    candidates: List[Dict[str, Any]],
    *,
    temperature: float = 0.15,
) -> List[Dict[str, Any]]:
    """按配置动态分组，并行完成组内LLM粗排后合并。"""
    if not candidates:
        return []

    from app.services.icd_retrieval import (
        group_candidates_for_coarse_rank,
        merge_group_results,
    )

    s = get_settings()
    if _use_prompt_v3():
        from app.services.icd_retrieval import plan_coarse_rank_round

        current = sorted(candidates, key=lambda row: -float(row.get("score", 0.0)))
        workers = max(1, int(getattr(s, "coarse_rank_parallel_workers_v4", 6)))
        semaphore = asyncio.Semaphore(workers)
        recorder = get_recorder()
        rounds: list[dict[str, Any]] = []

        for round_index in range(12):
            plan = plan_coarse_rank_round(
                current,
                threshold=int(getattr(s, "coarse_rank_threshold_v4", 15)),
                target_total=int(getattr(s, "coarse_rank_target_total_v4", 12)),
                min_output=int(getattr(s, "coarse_rank_min_output_v4", 10)),
                max_output=int(getattr(s, "coarse_rank_max_output_v4", 15)),
                max_group_size=int(getattr(s, "coarse_rank_group_size_v4", 10)),
            )
            if plan is None:
                break
            groups, quotas = plan

            async def rank_one(group: List[Dict[str, Any]], quota: int) -> List[Dict[str, Any]]:
                async with semaphore:
                    try:
                        ranked_group = await coarse_rank_group(
                            ehr_text,
                            group,
                            top_k=quota,
                            temperature=temperature,
                            prompt_variant="v3",
                        )
                    except Exception:  # noqa: BLE001
                        ranked_group = group[:quota]
                references = {
                    str(row.get("code") or "").strip(): row
                    for row in group
                    if str(row.get("code") or "").strip()
                }
                restored: list[dict[str, Any]] = []
                seen: set[str] = set()
                for row in ranked_group[:quota]:
                    code = str(row.get("code") or "").strip()
                    reference = references.get(code)
                    if reference is None or code in seen:
                        continue
                    seen.add(code)
                    restored.append(
                        {
                            **reference,
                            "score": float(reference.get("score", 0.0)),
                            "coarse_score": max(0.0, min(1.0, float(row.get("score", 0.0)))),
                        },
                    )
                for reference in group:
                    if len(restored) >= quota:
                        break
                    code = str(reference.get("code") or "").strip()
                    if code and code not in seen:
                        seen.add(code)
                        restored.append({**reference, "coarse_score": 0.0})
                return restored

            started = time.perf_counter()
            results = await asyncio.gather(
                *(rank_one(group, quota) for group, quota in zip(groups, quotas)),
            )
            best: dict[str, dict[str, Any]] = {}
            for rows in results:
                for row in rows:
                    code = str(row.get("code") or "").strip()
                    if code and code not in best:
                        best[code] = row
            next_rows = sorted(best.values(), key=lambda row: -float(row.get("score", 0.0)))
            rounds.append(
                {
                    "round": round_index + 1,
                    "input_count": len(current),
                    "group_count": len(groups),
                    "quotas": list(quotas),
                    "output_count": len(next_rows),
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            )
            if not next_rows or len(next_rows) >= len(current):
                current = next_rows or current
                break
            current = next_rows

        recorder.record("coarse.v4", {"rounds": rounds, "candidates": list(current)})
        return current

    result = group_candidates_for_coarse_rank(
        candidates,
        threshold=int(getattr(s, "coarse_rank_threshold", 10)),
        target_total=int(getattr(s, "coarse_rank_target_total", 10)),
        min_per_group=int(getattr(s, "coarse_rank_min_per_group", 3)),
        max_group_size=int(getattr(s, "coarse_rank_group_size", 10)),
        selection_mode=str(getattr(s, "coarse_rank_selection_mode", "target")),
        fixed_top_k=int(getattr(s, "coarse_rank_top_k", 4)),
        strategy=str(getattr(s, "coarse_rank_grouping_strategy", "random")),
        seed=int(getattr(s, "coarse_rank_random_seed", 0)),
    )

    if result is None:
        return candidates

    groups, top_k_per_group = result
    prompt_variant = str(getattr(s, "coarse_rank_prompt_variant", "v2_example"))
    recorder = get_recorder()
    recorder.record(
        "coarse.groups",
        {
            "groups": [list(group) for group in groups],
            "top_k_per_group": top_k_per_group,
            "prompt_variant": prompt_variant,
        },
    )
    started = time.perf_counter()

    async def _rank_one(ehr: str, group: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            return await coarse_rank_group(
                ehr,
                group,
                top_k=top_k_per_group,
                temperature=temperature,
                prompt_variant=prompt_variant,
            )
        except Exception:
            return group[:top_k_per_group]

    all_results = await asyncio.gather(*[_rank_one(ehr_text, group) for group in groups])
    merged = merge_group_results(
        list(all_results),
        top_k_per_group=top_k_per_group,
    )
    recorder.record(
        "coarse.output",
        {
            "group_results": list(all_results),
            "candidates": list(merged),
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        },
    )
    return merged


async def expert_rank(ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    if _use_prompt_v3():
        return await _rank_all_candidates_v3(ehr, candidates, prompts.EXPERT_RANK_V3)
    tpl = prompts.EXPERT_RANK_V2 if _use_prompt_v2() else prompts.EXPERT_RANK_V1
    prompt = tpl.format(
        ehr=ehr[:4000],
        candidates_json=json.dumps(candidates, ensure_ascii=False)[:12000],
    )
    prompt = prompt + _rank_context_suffix()
    data = await llm_json_from_user_prompt(prompt)
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        raw_items = [x for x in data["items"] if isinstance(x, dict)]
        return _filter_rank_items(raw_items, candidates)
    return _filter_rank_items([], candidates)


async def clinician_rank(ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """临床医生视角：独立评估候选编码（与expert并行，不依赖其输出）。"""
    if not candidates:
        return []
    if _use_prompt_v3():
        return await _rank_all_candidates_v3(ehr, candidates, prompts.CLINICIAN_RANK_V3)
    tpl = prompts.CLINICIAN_RANK_V2 if _use_prompt_v2() else prompts.CLINICIAN_RANK_V1
    prompt = tpl.format(
        ehr=ehr[:4000],
        candidates_json=json.dumps(candidates, ensure_ascii=False)[:8000],
    )
    prompt = prompt + _rank_context_suffix()
    data = await llm_json_from_user_prompt(prompt)
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        raw_items = [x for x in data["items"] if isinstance(x, dict)]
        return _filter_rank_items(raw_items, candidates)
    return _filter_rank_items([], candidates)


async def outpatient_rank(ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """门诊医生视角：独立评估候选编码（与expert并行，不依赖其输出）。"""
    if not candidates:
        return []
    if _use_prompt_v3():
        return await _rank_all_candidates_v3(ehr, candidates, prompts.OUTPATIENT_RANK_V3)
    tpl = prompts.OUTPATIENT_RANK_V2 if _use_prompt_v2() else prompts.OUTPATIENT_RANK_V1
    prompt = tpl.format(
        ehr=ehr[:4000],
        candidates_json=json.dumps(candidates, ensure_ascii=False)[:8000],
    )
    prompt = prompt + _rank_context_suffix()
    data = await llm_json_from_user_prompt(prompt)
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        raw_items = [x for x in data["items"] if isinstance(x, dict)]
        return _filter_rank_items(raw_items, candidates)
    return _filter_rank_items([], candidates)


async def coordinator_codes(
    ehr: str,
    *,
    expert_rank: List[Dict[str, Any]],
    clinician_rank: List[Dict[str, Any]],
    outpatient_rank: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """按配置使用 LLM 或确定性算法综合多视角排序。"""
    s = get_settings()
    strategy = str(getattr(s, "coordinator_strategy", "llm"))
    use_v3 = _use_prompt_v3()
    min_codes = int(
        getattr(s, "coordinator_output_min_v4", 1)
        if use_v3
        else getattr(s, "final_code_min", 2)
    )
    max_codes = int(
        getattr(s, "coordinator_output_max_v4", 7)
        if use_v3
        else getattr(s, "final_code_max", 5)
    )
    rankings = {
        "expert": expert_rank,
        "clinician": clinician_rank,
        "outpatient": outpatient_rank,
    }

    pool: dict[str, dict[str, Any]] = {}
    original_order: list[str] = []
    for ranked_list in rankings.values():
        for x in ranked_list:
            code = str(x.get("code", "")).strip()
            if not code:
                continue
            if code not in original_order:
                original_order.append(code)
            cur = pool.get(code)
            cur_score = float(cur.get("score", -1.0)) if cur else -1.0
            try:
                new_score = float(x.get("score", 0.0))
            except (TypeError, ValueError):
                new_score = 0.0
            if cur is None or new_score > cur_score:
                pool[code] = {**x, "score": new_score}

    pool_list = sorted(pool.values(), key=lambda x: -float(x.get("score", 0.0)))
    if not pool_list:
        return {"codes": []}

    valid_csv = icd_catalog.all_valid_codes()
    allowed_pool = set(pool) & valid_csv
    if not allowed_pool:
        return {"codes": []}

    if strategy != "llm":
        return {
            "codes": fuse_rankings(
                rankings,
                strategy=strategy,
                allowed_codes=allowed_pool,
                min_codes=min_codes,
                max_codes=max_codes,
                rrf_k=int(getattr(s, "coordinator_rrf_k", 60)),
                original_order=original_order,
            ),
        }

    if use_v3:
        def compact_rank(rows: List[Dict[str, Any]]) -> list[dict[str, Any]]:
            compact: list[dict[str, Any]] = []
            for row in rows:
                code = str(row.get("code") or "").strip()
                if not code:
                    continue
                try:
                    score = float(row.get("score", 0.0))
                except (TypeError, ValueError):
                    score = 0.0
                compact.append(
                    {
                        "code": code,
                        "name": str(row.get("name") or code),
                        "score": max(0.0, min(1.0, score)),
                    },
                )
            return compact

        payload = {
            "ehr": str(ehr or "")[: int(getattr(s, "ehr_max_chars", 32000))],
            "expert_rank": compact_rank(expert_rank),
            "clinician_rank": compact_rank(clinician_rank),
            "outpatient_rank": compact_rank(outpatient_rank),
        }
        prompt = prompts.COORDINATOR_CODES_V3.format(
            input_json=json.dumps(payload, ensure_ascii=False),
        )
        attempts = int(getattr(s, "llm_structured_repair_attempts_v4", 1))
        data: Any = {}
        for attempt in range(attempts + 1):
            current_prompt = prompt
            if attempt:
                current_prompt += (
                    "\n上次输出不合法。请只输出候选并集内1～7条合法JSON，"
                    "每项原样携带code对应的规范疾病描述name。"
                )
            data = await llm_json_from_user_prompt(current_prompt, temperature=0.1)
            codes = data.get("codes") if isinstance(data, dict) else None
            if isinstance(codes, list) and codes:
                break
    else:
        tpl = prompts.COORDINATOR_CODES_V2 if _use_prompt_v2() else prompts.COORDINATOR_CODES_V1
        prompt = tpl.format(
            ehr=ehr[:5000],
            expert_json=json.dumps(expert_rank[:8], ensure_ascii=False)[:4000],
            clinician_json=json.dumps(clinician_rank[:8], ensure_ascii=False)[:4000],
            outpatient_json=json.dumps(outpatient_rank[:8], ensure_ascii=False)[:4000],
            pool_json=json.dumps(pool_list[:16], ensure_ascii=False)[:8000],
        )
        prompt = prompt + _rank_context_suffix()
        data = await llm_json_from_user_prompt(prompt, temperature=0.1)
    pool_by_code = {str(x.get("code", "")).strip(): x for x in pool_list if x.get("code")}

    def _fallback_slice() -> List[Dict[str, Any]]:
        fb: List[Dict[str, Any]] = []
        for x in pool_list:
            if len(fb) >= max_codes:
                break
            code = str(x.get("code", "")).strip()
            if not code or code not in allowed_pool:
                continue
            fb.append(
                {
                    "code": code,
                    "name": str(x.get("name", "") or code),
                    "confidence": max(0.0, min(1.0, float(x.get("score", 0.55)))),
                    "reason": str(x.get("match_reason", "检索候选回退"))[:200],
                },
            )
        return fb

    if isinstance(data, dict) and isinstance(data.get("codes"), list):
        filtered: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for c in data["codes"]:
            if not isinstance(c, dict):
                continue
            code = str(c.get("code", "")).strip()
            if code not in allowed_pool or code in seen:
                continue
            seen.add(code)
            prow = pool_by_code[code]
            try:
                conf = float(c.get("confidence", 0.6))
            except (TypeError, ValueError):
                conf = 0.6
            if not math.isfinite(conf):
                conf = 0.6
            evidence = str(c.get("evidence") or c.get("reason") or "模型输出").strip()
            filtered.append(
                {
                    "code": code,
                    "name": str(prow.get("name") or c.get("name") or code),
                    "confidence": max(0.0, min(1.0, conf)),
                    "reason": (evidence or "模型输出")[:200],
                },
            )
            if len(filtered) >= max_codes:
                break
        if filtered:
            if len(filtered) < min_codes:
                for fallback in _fallback_slice():
                    if fallback["code"] not in seen:
                        filtered.append(fallback)
                        seen.add(fallback["code"])
                    if len(filtered) >= min(min_codes, max_codes):
                        break
            return {"codes": filtered[:max_codes]}
    return {"codes": _fallback_slice()}


async def stream_encoding_rationale(
    ehr: str,
    codes: List[Dict[str, Any]],
    pool: List[Dict[str, Any]],
) -> AsyncIterator[str]:
    """协调员选定编码后，面向用户的自然语言解释（SSE token 流）。"""
    if not codes:
        yield (
            "未生成具体 ICD 条目：检索候选为空或未通过模型筛选。"
            "可尝试补充明确诊断名称、检查结论或手术操作，并适当缩短单次输入长度后重试。"
        )
        return
    codes_summary = json.dumps(codes, ensure_ascii=False)[:4000]
    pool_brief = json.dumps(pool[:24], ensure_ascii=False)[:6000]
    user = prompts.RATIONALE_STREAM_V1.format(
        codes_summary=codes_summary,
        pool_brief=pool_brief,
        ehr_excerpt=ehr[:3500],
    )
    msgs = _with_system(user)
    async for piece in openai_client.chat_completion_text_stream(msgs, temperature=0.35):
        if piece:
            yield piece
