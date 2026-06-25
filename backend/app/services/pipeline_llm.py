from __future__ import annotations
import asyncio
import json
import functools
from typing import Any, AsyncIterator, Dict, List
from app.services.embedding_bge_m3 import get_embedder_singleton
from app.services import medical_knowledge_retrieval
from app.core import prompts
from app.core.config import get_settings
from app.services import icd_catalog, jsonutil, openai_client


def _with_system(user_content: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": prompts.ICD_SYSTEM_V1},
        {"role": "user", "content": user_content},
    ]


def _use_prompt_v2() -> bool:
    return get_settings().llm_prompt_variant.strip().lower() == "v2"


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


def _coerce_json_to_list(data: Any) -> List[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("entities", "items", "data", "result", "mentions"):
            v = data.get(key)
            if isinstance(v, list):
                return v
    return []


def _ner_items_from_json(data: Any) -> List[Dict[str, Any]]:
    rows = _coerce_json_to_list(data)
    out: List[Dict[str, Any]] = []
    for item in rows[:14]:
        if not isinstance(item, dict):
            continue
        raw = (
            str(item.get("raw") or item.get("text") or item.get("mention") or item.get("span") or "")
            .strip()
        )
        if not raw:
            continue
        row: Dict[str, Any] = {"raw": raw, "type": str(item.get("type", "disease"))}
        for key in ("start", "end"):
            if item.get(key) is not None:
                try:
                    row[key] = int(item[key])
                except (TypeError, ValueError):
                    pass
        if item.get("source"):
            row["source"] = str(item["source"])
        out.append(row)
    return out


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


async def extract_entities(ehr: str) -> List[Dict[str, Any]]:
    trimmed = ehr.strip()
    prompt = prompts.NER_EXTRACT_V1.format(ehr=ehr[:12000])
    data = await llm_json_from_user_prompt(prompt)
    out = _ner_items_from_json(data)
    for x in out:
        x.setdefault("source", "llm")
    if not out and len(trimmed) > 20:
        data2 = await llm_json_from_user_prompt(
            prompts.NER_BROAD_FALLBACK_V1.format(ehr=ehr[:12000]),
            temperature=0.18,
        )
        out = _ner_items_from_json(data2)
        for x in out:
            x["source"] = "llm_broad"
    return out


async def standardize_entities(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not entities:
        return []
    prompt = prompts.STANDARDIZE_V1.format(entities_json=json.dumps(entities, ensure_ascii=False)[:8000])
    data = await llm_json_from_user_prompt(prompt)
    if not isinstance(data, list):
        norm_map = {}
    else:
        norm_map = {str(x.get("raw", "")): str(x.get("normalized", "")).strip() for x in data if isinstance(x, dict)}
    out: List[Dict[str, Any]] = []
    for e in entities:
        raw = e["raw"]
        norm = norm_map.get(raw, raw) if norm_map else raw
        row: Dict[str, Any] = {
            "raw": raw,
            "normalized": norm or raw,
            "type": str(e.get("type", "disease")),
        }
        for k in ("source", "start", "end", "section"):
            if k in e:
                row[k] = e[k]
        out.append(row)
    return out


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
    print(entity_keys)
    queries = [medical_knowledge_retrieval.build_query_text(k, ehr_excerpt) for k in entity_keys]
    mat = get_embedder_singleton().encode(queries, batch_size=max(1, len(queries)))
    out: dict[str, str] = {}
    for i, key in enumerate(entity_keys):
        query = queries[i]
        emb = mat[i].tolist()
        hits = medical_knowledge_retrieval.search_chunks_hybrid(
            db_url=db_url,
            query_text=query,
            query_embedding=emb,
            final_top_k=top_k,
            vector_top_k=max(top_k, int(s.medical_kb_vector_top_k)),
            bm25_top_k=max(top_k, int(s.medical_kb_bm25_top_k)),
            candidate_top_k=max(top_k, int(s.medical_kb_candidate_top_k)),
            source=source,
            disease_group=disease_group,
            rerank_enabled=bool(s.medical_kb_rerank_enabled),
            rerank_min_score=float(s.medical_kb_rerank_min_score),
            rerank_batch_size=max(1, int(s.medical_kb_rerank_batch_size)),
            rrf_k=max(1, int(s.medical_kb_rrf_k)),
        )
        block = medical_knowledge_retrieval.join_rag_texts_only(hits).strip()
        if not block:
            out[key] = _RAG_NONE_PLACEHOLDER
        else:
            out[key] = block[:per_entity_rag_max_chars]
    return out


def _parse_knowledge_cards_batch_llm(text: str) -> dict[str, str]:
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
    parsed: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        ent = str(row.get("entity") or row.get("term") or "").strip()
        md = str(row.get("markdown") or row.get("content") or "").strip()
        if ent and md:
            parsed[ent] = md
    return parsed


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
    if url and top_k > 0:
        src = (s.medical_kb_source or "").strip() or None
        dg = (s.medical_kb_disease_group or "").strip() or None
        loop = asyncio.get_running_loop()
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
    raw = await openai_client.chat_completion_text(
        msgs,
        stream=s.llm_json_use_stream,
        temperature=0.25,
    )
    by_entity = _parse_knowledge_cards_batch_llm(raw)
    out: dict[str, str] = {}
    for k in keys:
        md = (by_entity.get(k) or "").strip()
        if md:
            out[k] = md
    missing = [k for k in keys if k not in out]
    for k in missing:
        out[k] = await knowledge_card(ehr, k)
    return out


# ===== 粗排：分组LLM排序 =====

def _validate_coarse_items(
    items_llm: Any,
    candidates: List[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    """校验LLM粗排输出，过滤非法code，缺失时回退为原候选topK。

    兼容 list 和 {"items": [...]} 两种格式。
    """
    if isinstance(items_llm, dict):
        items_llm = items_llm.get("items") or items_llm.get("data") or []
    if not isinstance(items_llm, list) or len(items_llm) == 0:
        return candidates[:top_k]

    valid_codes = {str(c.get("code", "")).strip() for c in candidates if c.get("code")}
    if not valid_codes:
        return candidates[:top_k]

    code_map = {str(c.get("code", "")).strip(): c for c in candidates if c.get("code")}
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []

    for item in items_llm:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code", "")).strip()
        if not code or code not in valid_codes or code in seen:
            continue
        seen.add(code)
        ref = code_map[code]
        try:
            sc = float(item.get("score", 0.5))
        except (TypeError, ValueError):
            sc = 0.5
        sc = max(0.0, min(1.0, sc))
        validated.append({
            "code": code,
            "name": str(item.get("name") or ref.get("name") or code),
            "score": sc,
            "match_query": str(ref.get("match_query") or ref.get("entity") or ""),
            "match_weight": float(ref.get("match_weight", 1.0)),
            "match_reason": str(ref.get("match_reason") or ref.get("retrieval_source") or ""),
        })

    if not validated:
        return candidates[:top_k]
    return validated[:top_k]


async def coarse_rank_group(
    ehr_excerpt: str,
    candidates: List[Dict[str, Any]],
    *,
    temperature: float = 0.15,
) -> List[Dict[str, Any]]:
    """对单组候选进行LLM排序，返回排序+校验后的结果。"""
    if not candidates:
        return []

    prompt = prompts.COARSE_RANK_V1.format(
        ehr_excerpt=ehr_excerpt[:3000],
        candidates_json=json.dumps(candidates, ensure_ascii=False)[:8000],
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
            return candidates[:4]

    return _validate_coarse_items(data, candidates, top_k=4)


async def coarse_rank_batch(
    ehr_text: str,
    candidates: List[Dict[str, Any]],
    *,
    temperature: float = 0.15,
) -> List[Dict[str, Any]]:
    """动态分组 + 并行LLM粗排 + 合并各组topK结果。

    候选数 ≤ COARSE_RANK_THRESHOLD 时跳过LLM粗排直接返回。
    候选数 > 阈值时动态分组（组数×topK≈10），每组LLM并行排序。
    """
    if not candidates:
        return []

    from app.services.icd_retrieval import (
        group_candidates_for_coarse_rank,
        merge_group_results,
    )
    from app.core.config import get_settings

    s = get_settings()
    max_group_size = int(getattr(s, "coarse_rank_group_size", 10))
    result = group_candidates_for_coarse_rank(
        candidates,
        max_group_size=max_group_size,
    )

    if result is None:
        # 候选数不足阈值，跳过粗排
        return candidates

    groups, top_k_per_group = result

    async def _rank_one(ehr: str, group: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            return await coarse_rank_group(ehr, group, temperature=temperature)
        except Exception:
            return group[:top_k_per_group]

    tasks = [_rank_one(ehr_text, g) for g in groups]
    all_results = await asyncio.gather(*tasks)

    return merge_group_results(
        list(all_results),
        top_k_per_group=top_k_per_group,
    )


async def expert_rank(ehr: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not candidates:
        return []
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
    """编码协调员：综合三个视角的排序结果，选定最终ICD编码。"""
    # 合并三视角结果作为候选池
    pool: dict[str, dict[str, Any]] = {}
    for ranked_list in (expert_rank, clinician_rank, outpatient_rank):
        for x in ranked_list:
            code = str(x.get("code", "")).strip()
            if not code:
                continue
            cur = pool.get(code)
            cur_score = float(cur.get("score", -1.0)) if cur else -1.0
            new_score = float(x.get("score", 0.0))
            if cur is None or new_score > cur_score:
                pool[code] = {**x}

    pool_list = list(pool.values())
    pool_list.sort(key=lambda x: -float(x.get("score", 0.0)))

    if not pool_list:
        return {"codes": []}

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
    allowed_pool = set(pool_by_code.keys())
    valid_csv = icd_catalog.all_valid_codes()

    def _fallback_slice() -> List[Dict[str, Any]]:
        fb: List[Dict[str, Any]] = []
        for x in pool_list[:3]:
            code = str(x.get("code", "")).strip()
            if not code or code not in valid_csv:
                continue
            fb.append(
                {
                    "code": code,
                    "name": str(x.get("name", "") or code),
                    "confidence": float(x.get("score", 0.55)),
                    "reason": str(x.get("match_reason", "检索候选回退"))[:200],
                },
            )
        return fb

    if isinstance(data, dict) and isinstance(data.get("codes"), list):
        filtered: List[Dict[str, Any]] = []
        for c in data["codes"]:
            if not isinstance(c, dict):
                continue
            code = str(c.get("code", "")).strip()
            if code not in allowed_pool or code not in valid_csv:
                continue
            prow = pool_by_code[code]
            try:
                conf = float(c.get("confidence", 0.6))
            except (TypeError, ValueError):
                conf = 0.6
            conf = max(0.0, min(1.0, conf))
            filtered.append(
                {
                    "code": code,
                    "name": str(prow.get("name") or c.get("name") or code),
                    "confidence": conf,
                    "reason": str(c.get("reason") or "模型输出").strip() or "模型输出",
                },
            )
        if filtered:
            return {"codes": filtered[:6]}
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
