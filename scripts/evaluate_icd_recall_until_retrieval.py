#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the EHR pipeline through ICD retrieval only and export recall diagnostics.

Stages included:
text -> NER/RR -> LLM standardization -> knowledge cards -> ICD retrieval.

Stages intentionally excluded:
expert / clinician / outpatient / coordinator ranking.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
DEFAULT_INPUT = ROOT / "scripts" / "2号数据来源150条.json"
DEFAULT_SUMMARY = ROOT / "scripts" / "icd_recall_summary.csv"
DEFAULT_PROCESS = ROOT / "scripts" / "icd_recall_process.csv"

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

# Make pydantic-settings read backend/.env when the script is launched from scripts/.
os.chdir(BACKEND)

from app.agents import nodes  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.services import icd_catalog, icd_rag_engine, icd_retrieval  # noqa: E402
from app.services.ablation_metrics import experiment_recorder  # noqa: E402


MODES = ("csv", "rag", "dual")
K_VALUES = (1, 5, 10, 12)


def norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    text = text.strip("\"'“”‘’")
    return re.sub(r"\s+", "", text)


def split_gold_terms(value: Any) -> list[str]:
    text = str(value or "").strip().strip("\"'“”‘’")
    if not text:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"#+", text):
        term = part.strip().strip("\"'“”‘’")
        if not term:
            continue
        key = norm_text(term)
        if key in seen:
            continue
        seen.add(key)
        terms.append(term)
    return terms


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def short_candidates(
    candidates: list[dict[str, Any]],
    limit: int = 12,
    gold_terms: list[str] | None = None,
    name_to_codes: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rank, row in enumerate(candidates[:limit], start=1):
        matched_terms: list[str] = []
        if gold_terms is not None and name_to_codes is not None:
            matched_terms = [
                gold
                for gold in gold_terms
                if candidate_matches_gold(row, gold, name_to_codes)
            ]
        item = {
            "rank": rank,
            "code": row.get("code"),
            "name": row.get("name"),
            "score": row.get("score"),
            "source": row.get("retrieval_source"),
            "match_query": row.get("match_query"),
            "match_reason": row.get("match_reason"),
        }
        if gold_terms is not None and name_to_codes is not None:
            item["contains_standard_term"] = bool(matched_terms)
            item["matched_standard_terms"] = matched_terms
        out.append(item)
    return out


def dedupe_candidates_by_code(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in candidates:
        code = str(row.get("code") or "").strip()
        key = code or f"_row_{len(out)}"
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def debug_faiss_per_query(
    state: dict[str, Any],
    top_k: int,
    gold_terms: list[str],
    name_to_codes: dict[str, set[str]],
) -> dict[str, Any]:
    """Return per semantic-query FAISS hits plus a code-deduped union for analysis."""
    settings = get_settings()
    semantic_queries = state.get("knowledge_card_semantic_queries") or {}
    if not isinstance(semantic_queries, dict) or not semantic_queries:
        return {"error": "no semantic queries"}
    if not icd_rag_engine.index_ready():
        return {"error": "faiss index not ready"}

    per_query: list[dict[str, Any]] = []
    union: list[dict[str, Any]] = []
    for entity, query in semantic_queries.items():
        q = " ".join(str(query or "").split()).strip()
        if not q:
            continue
        hits = icd_rag_engine.search_single_query(
            q,
            top_k=top_k,
            min_similarity=float(getattr(settings, "icd_rag_min_similarity", 0.30)),
        )
        for hit in hits:
            row = dict(hit)
            row["debug_entity"] = str(entity)
            row["debug_query"] = q
            union.append(row)
        per_query.append(
            {
                "entity": str(entity),
                "query": q,
                "hits": short_candidates(hits, limit=top_k, gold_terms=gold_terms, name_to_codes=name_to_codes),
            }
        )
    deduped = dedupe_candidates_by_code(union)
    return {
        "per_query": per_query,
        "deduped_union": short_candidates(
            deduped,
            limit=max(top_k * max(1, len(per_query)), top_k),
            gold_terms=gold_terms,
            name_to_codes=name_to_codes,
        ),
    }


def debug_bm25_per_query(
    state: dict[str, Any],
    top_k: int,
    gold_terms: list[str],
    name_to_codes: dict[str, set[str]],
) -> dict[str, Any]:
    """Return per BM25-query ICD hits plus a code-deduped union for analysis."""
    settings = get_settings()
    weighted_queries = icd_retrieval.build_weighted_queries(
        state,
        max_queries=int(getattr(settings, "icd_csv_query_limit", 18)),
    )
    if not weighted_queries:
        return {"error": "no bm25 queries"}

    per_query: list[dict[str, Any]] = []
    union: list[dict[str, Any]] = []
    per_query_cap = int(getattr(settings, "icd_bm25_per_variant_top_k", 50))
    for query, weight in weighted_queries:
        q = " ".join(str(query or "").split()).strip()
        if not q:
            continue
        hits = icd_catalog.search_icd_weighted(
            [(q, float(weight))],
            max_total=top_k,
            per_query_cap=per_query_cap,
            query_limit=1,
            min_bm25_score=float(getattr(settings, "icd_bm25_min_score", 0.0)),
            min_relative_score=float(getattr(settings, "icd_bm25_min_relative_score", 0.0)),
            raw_weight=float(getattr(settings, "icd_bm25_raw_weight", 0.0)),
            dis_weight=float(getattr(settings, "icd_bm25_dis_weight", 1.2)),
            sym_weight=float(getattr(settings, "icd_bm25_sym_weight", 1.0)),
            entity_rrf_k=int(getattr(settings, "icd_bm25_entity_rrf_k", 60)),
            k1=float(getattr(settings, "icd_bm25_k1", 1.5)),
            b=float(getattr(settings, "icd_bm25_b", 0.5)),
        )
        for hit in hits:
            row = dict(hit)
            row["debug_query"] = q
            row["debug_weight"] = float(weight)
            union.append(row)
        per_query.append(
            {
                "query": q,
                "weight": float(weight),
                "hits": short_candidates(hits, limit=top_k, gold_terms=gold_terms, name_to_codes=name_to_codes),
            }
        )
    deduped = dedupe_candidates_by_code(union)
    return {
        "per_query": per_query,
        "deduped_union": short_candidates(
            deduped,
            limit=max(top_k * max(1, len(per_query)), top_k),
            gold_terms=gold_terms,
            name_to_codes=name_to_codes,
        ),
    }


def build_name_to_codes() -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for row in icd_catalog.active_rows():
        name_key = norm_text(row.get("name"))
        code = str(row.get("code") or "").strip()
        if name_key and code:
            mapping.setdefault(name_key, set()).add(code)
    return mapping


def candidate_matches_gold(
    candidate: dict[str, Any],
    gold: str,
    name_to_codes: dict[str, set[str]],
) -> bool:
    gold_key = norm_text(gold)
    if not gold_key:
        return False

    code = str(candidate.get("code") or "").strip()
    if code and code in name_to_codes.get(gold_key, set()):
        return True

    name_key = norm_text(candidate.get("name"))
    if not name_key:
        return False
    if name_key == gold_key:
        return True

    # Fallback for gold names that are not exact ICD CSV names.
    return gold_key in name_key or name_key in gold_key


def gold_ranks(
    candidates: list[dict[str, Any]],
    gold_terms: list[str],
    name_to_codes: dict[str, set[str]],
) -> dict[str, int | None]:
    ranks: dict[str, int | None] = {}
    for gold in gold_terms:
        rank_found: int | None = None
        for rank, candidate in enumerate(candidates, start=1):
            if candidate_matches_gold(candidate, gold, name_to_codes):
                rank_found = rank
                break
        ranks[gold] = rank_found
    return ranks


def collect_stage(events: list[dict[str, Any]], stage: str) -> dict[str, Any]:
    for event in events:
        if event.get("stage") == stage:
            payload = event.get("payload")
            return payload if isinstance(payload, dict) else {}
    return {}


@contextmanager
def retrieval_mode_settings(mode: str, max_k: int) -> Iterator[None]:
    settings = get_settings()
    changes = {
        "icd_retrieval_mode": mode,
        "icd_rag_unavailable_policy": "empty",
        "icd_candidate_output_limit": max_k,
        "icd_recall_pool_size": max(36, max_k * 3),
        "coarse_rank_enabled": False,
    }
    old_values: dict[str, Any] = {}
    for key, value in changes.items():
        old_values[key] = getattr(settings, key)
        setattr(settings, key, value)
    try:
        yield
    finally:
        for key, value in old_values.items():
            setattr(settings, key, value)


async def run_pre_retrieval(text: str) -> tuple[dict[str, Any], dict[str, float]]:
    state: dict[str, Any] = {"ehr_text": text}
    timings: dict[str, float] = {}

    started = time.perf_counter()
    state.update(await nodes.ner_step(state))
    timings["ner_ms"] = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    state.update(await nodes.standardize_step(state))
    timings["standardize_ms"] = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    state.update(await nodes.kcr_step(state))
    timings["kcr_ms"] = (time.perf_counter() - started) * 1000.0

    return state, timings


async def run_retrieval_mode(
    state: dict[str, Any],
    mode: str,
    max_k: int,
) -> tuple[list[dict[str, Any]], float, dict[str, Any]]:
    with retrieval_mode_settings(mode, max_k):
        started = time.perf_counter()
        with experiment_recorder() as recorder:
            candidates = await icd_retrieval.retrieve_candidates(state, max_total=max_k)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

    events = recorder.snapshot().get("events") or []
    return list(candidates or []), elapsed_ms, {
        "queries": collect_stage(events, "retrieval.queries"),
        "csv": collect_stage(events, "retrieval.csv"),
        "rag": collect_stage(events, "retrieval.rag"),
        "output": collect_stage(events, "retrieval.output"),
    }


def update_metrics(
    metrics: dict[str, dict[str, Any]],
    mode: str,
    ranks: dict[str, int | None],
    elapsed_ms: float,
) -> None:
    bucket = metrics[mode]
    bucket["records"] += 1
    bucket["targets"] += len(ranks)
    bucket["elapsed_ms_total"] += elapsed_ms
    for rank in ranks.values():
        if rank is None:
            continue
        for k in K_VALUES:
            if rank <= k:
                bucket[f"hit_at_{k}"] += 1
        bucket["rr_total"] += 1.0 / float(rank)


def summary_rows(metrics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    labels = {"csv": "CSV", "rag": "FAISS", "dual": "Dual"}
    for mode in MODES:
        item = metrics[mode]
        targets = int(item["targets"])
        records = int(item["records"])
        row = {
            "模式": labels[mode],
            "样本数": records,
            "评估目标数": targets,
            "Recall@1": round(item["hit_at_1"] * 100.0 / targets, 2) if targets else 0.0,
            "Recall@5": round(item["hit_at_5"] * 100.0 / targets, 2) if targets else 0.0,
            "Recall@10": round(item["hit_at_10"] * 100.0 / targets, 2) if targets else 0.0,
            "Recall@12": round(item["hit_at_12"] * 100.0 / targets, 2) if targets else 0.0,
            "MRR": round(item["rr_total"] / targets, 4) if targets else 0.0,
            "平均耗时ms": round(item["elapsed_ms_total"] / records, 2) if records else 0.0,
        }
        rows.append(row)
    return rows


def process_row(
    index: int,
    record: dict[str, Any],
    state: dict[str, Any],
    timings: dict[str, float],
    mode: str,
    candidates: list[dict[str, Any]],
    elapsed_ms: float,
    trace: dict[str, Any],
    gold_terms: list[str],
    ranks: dict[str, int | None],
    name_to_codes: dict[str, set[str]],
    bm25_debug: dict[str, Any] | None = None,
    faiss_debug: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = state.get("normalized") or []
    cards = state.get("knowledge_card_structured") or {}
    matched_standard_terms = [gold for gold, rank in ranks.items() if rank is not None]
    missed_standard_terms = [gold for gold, rank in ranks.items() if rank is None]
    return {
        "样本序号": index,
        "模式": {"csv": "CSV", "rag": "FAISS", "dual": "Dual"}[mode],
        "gold_terms": "##".join(gold_terms),
        "gold_ranks": json_dumps(ranks),
        "retrieval_contains_standard_term": int(bool(matched_standard_terms)),
        "retrieval_matched_standard_terms": "##".join(matched_standard_terms),
        "retrieval_missed_standard_terms": "##".join(missed_standard_terms),
        "hit@1": int(any(rank is not None and rank <= 1 for rank in ranks.values())),
        "hit@5": int(any(rank is not None and rank <= 5 for rank in ranks.values())),
        "hit@10": int(any(rank is not None and rank <= 10 for rank in ranks.values())),
        "hit@12": int(any(rank is not None and rank <= 12 for rank in ranks.values())),
        "text": str(record.get("text") or ""),
        "normalized_result": str(record.get("normalized_result") or ""),
        "ner_entities": json_dumps(state.get("entities") or []),
        "standardized_entities": json_dumps(state.get("standardized_entities") or []),
        "normalized_entities": json_dumps(normalized),
        "knowledge_card_keys": json_dumps(list(cards.keys()) if isinstance(cards, dict) else []),
        "knowledge_card_keyword_queries": json_dumps(state.get("knowledge_card_keyword_queries") or {}),
        "knowledge_card_semantic_queries": json_dumps(state.get("knowledge_card_semantic_queries") or {}),
        "retrieval_queries": json_dumps(trace.get("queries") or {}),
        "retrieval_csv_candidates": json_dumps(
            short_candidates(
                (trace.get("csv") or {}).get("candidates") or [],
                gold_terms=gold_terms,
                name_to_codes=name_to_codes,
            )
        ),
        "bm25_per_query_candidates": json_dumps(bm25_debug.get("per_query") if bm25_debug and mode in {"csv", "dual"} else []),
        "bm25_deduped_union_candidates": json_dumps(bm25_debug.get("deduped_union") if bm25_debug and mode in {"csv", "dual"} else []),
        "bm25_debug_error": str(bm25_debug.get("error") or "") if bm25_debug and mode in {"csv", "dual"} else "",
        "retrieval_rag_candidates": json_dumps(
            short_candidates(
                (trace.get("rag") or {}).get("candidates") or [],
                gold_terms=gold_terms,
                name_to_codes=name_to_codes,
            )
        ),
        "faiss_per_query_candidates": json_dumps(faiss_debug.get("per_query") if faiss_debug and mode in {"rag", "dual"} else []),
        "faiss_deduped_union_candidates": json_dumps(faiss_debug.get("deduped_union") if faiss_debug and mode in {"rag", "dual"} else []),
        "faiss_debug_error": str(faiss_debug.get("error") or "") if faiss_debug and mode in {"rag", "dual"} else "",
        "retrieval_output_candidates": json_dumps(
            short_candidates(candidates, gold_terms=gold_terms, name_to_codes=name_to_codes)
        ),
        "candidate_codes": " | ".join(str(c.get("code") or "") for c in candidates),
        "candidate_names": " | ".join(str(c.get("name") or "") for c in candidates),
        "ner_ms": round(timings.get("ner_ms", 0.0), 2),
        "standardize_ms": round(timings.get("standardize_ms", 0.0), 2),
        "kcr_ms": round(timings.get("kcr_ms", 0.0), 2),
        "retrieval_ms": round(elapsed_ms, 2),
    }


async def evaluate(args: argparse.Namespace) -> None:
    data = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    if not isinstance(data, list):
        raise SystemExit("input JSON must be a list of records")

    records = data[args.offset :]
    if args.limit:
        records = records[: args.limit]

    name_to_codes = build_name_to_codes()
    max_k = max(K_VALUES)
    metrics: dict[str, dict[str, Any]] = {
        mode: {
            "records": 0,
            "targets": 0,
            "hit_at_1": 0,
            "hit_at_5": 0,
            "hit_at_10": 0,
            "hit_at_12": 0,
            "rr_total": 0.0,
            "elapsed_ms_total": 0.0,
        }
        for mode in MODES
    }
    process_rows: list[dict[str, Any]] = []

    for local_index, record in enumerate(records, start=1 + args.offset):
        text = str(record.get("text") or "").strip()
        gold_terms = split_gold_terms(record.get("normalized_result"))
        print(f"[{local_index}/{args.offset + len(records)}] gold={gold_terms}", flush=True)
        if not text:
            continue

        try:
            state, timings = await run_pre_retrieval(text)
        except Exception as exc:  # noqa: BLE001
            for mode in MODES:
                process_rows.append(
                    {
                        "样本序号": local_index,
                        "模式": {"csv": "CSV", "rag": "FAISS", "dual": "Dual"}[mode],
                        "gold_terms": "##".join(gold_terms),
                        "error": f"pre_retrieval_failed: {exc}",
                        "text": text,
                        "normalized_result": str(record.get("normalized_result") or ""),
                    }
                )
            print(f"  pre-retrieval failed: {exc}", flush=True)
            continue

        bm25_debug: dict[str, Any] | None = None
        faiss_debug: dict[str, Any] | None = None
        for mode in MODES:
            try:
                candidates, elapsed_ms, trace = await run_retrieval_mode(state, mode, max_k)
                if mode in {"csv", "dual"} and bm25_debug is None:
                    try:
                        bm25_debug = debug_bm25_per_query(state, max_k, gold_terms, name_to_codes)
                    except Exception as exc:  # noqa: BLE001
                        bm25_debug = {"error": str(exc)}
                if mode in {"rag", "dual"} and faiss_debug is None:
                    try:
                        faiss_debug = debug_faiss_per_query(state, max_k, gold_terms, name_to_codes)
                    except Exception as exc:  # noqa: BLE001
                        faiss_debug = {"error": str(exc)}
                ranks = gold_ranks(candidates, gold_terms, name_to_codes)
                update_metrics(metrics, mode, ranks, elapsed_ms)
                process_rows.append(
                    process_row(
                        local_index,
                        record,
                        state,
                        timings,
                        mode,
                        candidates,
                        elapsed_ms,
                        trace,
                        gold_terms,
                        ranks,
                        name_to_codes,
                        bm25_debug,
                        faiss_debug,
                    )
                )
                print(
                    f"  {mode}: candidates={len(candidates)} elapsed={elapsed_ms:.2f}ms ranks={ranks}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                process_rows.append(
                    {
                        "样本序号": local_index,
                        "模式": {"csv": "CSV", "rag": "FAISS", "dual": "Dual"}[mode],
                        "gold_terms": "##".join(gold_terms),
                        "error": f"retrieval_failed: {exc}",
                        "text": text,
                        "normalized_result": str(record.get("normalized_result") or ""),
                    }
                )
                print(f"  {mode} retrieval failed: {exc}", flush=True)

    summary = summary_rows(metrics)
    write_csv(Path(args.summary_out), summary)
    write_csv(Path(args.process_out), process_rows)
    print(f"summary written: {args.summary_out}", flush=True)
    print(f"process written: {args.process_out}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="JSON data file")
    parser.add_argument("--summary-out", default=str(DEFAULT_SUMMARY), help="summary CSV output")
    parser.add_argument("--process-out", default=str(DEFAULT_PROCESS), help="per-record diagnostic CSV output")
    parser.add_argument("--limit", type=int, default=0, help="only process N records; 0 means all")
    parser.add_argument("--offset", type=int, default=0, help="skip the first N records")
    return parser.parse_args()


def main() -> None:
    asyncio.run(evaluate(parse_args()))


if __name__ == "__main__":
    main()
