from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# backend/（含 app/、与 uvicorn 工作目录无关的解析锚点）
_BACKEND_ROOT = Path(__file__).resolve().parents[2]


def icd_csv_path() -> Path:
    from app.core.config import get_settings

    custom = get_settings().icd_data_file.strip()
    if custom:
        p = Path(custom)
        if not p.is_absolute():
            p = _BACKEND_ROOT / p
        return p
    full = _BACKEND_ROOT / "app" / "data" / "icd10.csv"
    sample = _BACKEND_ROOT / "app" / "data" / "icd10_sample.csv"
    return full if full.exists() else sample


def _normalize_icd_csv_row(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """兼容英文表头与国家临床版常见中文表头。"""
    code = (
        str(r.get("code") or r.get("疾病诊断编码") or r.get("诊断编码") or "")
        .strip()
        .strip("\ufeff")
    )
    if not code:
        return None
    name = str(r.get("name") or r.get("疾病名称") or r.get("诊断名称") or "").strip()
    synonyms = str(
        r.get("synonyms") or r.get("同义词") or r.get("别名") or "",
    ).strip()
    chapter = str(r.get("chapter") or r.get("章节") or r.get("章") or "").strip()
    return {
        "code": code,
        "name": name,
        "synonyms": synonyms,
        "chapter": chapter,
    }


@lru_cache(maxsize=8)
def load_icd_rows(path_key: str) -> Tuple[Dict[str, Any], ...]:
    rows: List[Dict[str, Any]] = []
    path = Path(path_key)
    if not path.exists():
        return tuple(rows)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            norm = _normalize_icd_csv_row(r)
            if norm:
                rows.append(norm)
    return tuple(rows)


def active_rows() -> Tuple[Dict[str, Any], ...]:
    return load_icd_rows(str(icd_csv_path().resolve()))


def all_valid_codes() -> Set[str]:
    return {r["code"] for r in active_rows() if r.get("code")}


def _tokens(text: str) -> set[str]:
    parts = re.split(r"[^\w\u4e00-\u9fff]+", text.lower())
    return {p for p in parts if len(p) >= 2}


def _has_cjk(s: str) -> bool:
    return any("\u4e00" <= c <= "\u9fff" for c in s)


def score_row(query: str, row: Dict[str, Any]) -> float:
    hay = " ".join([row["name"], row["synonyms"], row["chapter"], row["code"]])
    qt = _tokens(query)
    ht = _tokens(hay)
    if not qt or not ht:
        overlap = sum(1 for c in query if c in hay) / max(len(query), 1)
        return min(1.0, overlap * 0.4)
    base = len(qt & ht) / max(2.0, (len(qt) ** 0.5))
    # 整句中文常被切成单 token，与码表名称无完全相同词元时 base 恒为 0；补一层字符级弱交叠
    if base < 0.05 and (_has_cjk(query) or _has_cjk(hay)):
        n = max(len(query), 1)
        char_ratio = sum(1 for c in query if c in hay) / n
        weak = min(0.22, char_ratio * 0.32)
        return min(1.0, max(base, weak))
    return min(1.0, base)


def cap_candidate_total(max_total: int) -> int:
    """产品侧最终候选上限；内部召回函数不再强制压到12条。"""
    from app.core.config import get_settings

    configured = int(get_settings().icd_candidate_output_limit)
    return min(configured, max(1, int(max_total)))


def _combined_query_blob(weighted_queries: List[Tuple[str, float]]) -> str:
    """将加权查询拼成一段文本，供补充阶段与码表行做弱交集打分。"""
    if not weighted_queries:
        return ""
    sorted_q = sorted(weighted_queries, key=lambda x: -float(x[1]))
    chunks: List[str] = []
    for q_raw, w in sorted_q[:16]:
        q = (q_raw or "").strip()
        if len(q) < 2:
            continue
        rep = 2 if float(w) >= 1.5 else 1
        chunks.extend([q] * rep)
    return " ".join(chunks)[:6000]


def _iter_weak_supplement_rows(
    weighted_queries: List[Tuple[str, float]],
    exclude_codes: Set[str],
    rows: Tuple[Dict[str, Any], ...],
    *,
    min_score: float = 0.012,
) -> List[Tuple[float, Dict[str, Any]]]:
    blob = _combined_query_blob(weighted_queries)
    if len(blob) < 2:
        return []
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for row in rows:
        c = str(row.get("code") or "").strip()
        if not c or c in exclude_codes:
            continue
        s = score_row(blob, row)
        if s >= min_score:
            scored.append((s, row))
    scored.sort(key=lambda x: -x[0])
    return scored


def _fallback_flat_weighted(
    weighted_queries: List[Tuple[str, float]],
    *,
    max_total: int,
    query_limit: int = 18,
    supplement_min_score: float = 0.012,
) -> List[Dict[str, Any]]:
    """无命中阈值时的扁平加权扫描，避免与 search_icd 互相递归。"""
    max_total = max(1, int(max_total))
    rows = active_rows()
    if not rows:
        return []
    scored: List[Tuple[float, Dict[str, Any], str]] = []
    for q_raw, weight in weighted_queries[:query_limit]:
        q = q_raw.strip()
        if not q:
            continue
        w = float(weight)
        for row in rows:
            s = score_row(q, row)
            scored.append((s * w, row, q))
    scored.sort(key=lambda x: -x[0])
    code_best: Dict[str, tuple[float, Dict[str, Any], str]] = {}
    for s, row, qhit in scored:
        code = row["code"]
        prev = code_best.get(code)
        if prev is None or s > prev[0]:
            code_best[code] = (s, row, qhit)
    merged = sorted(code_best.values(), key=lambda x: -x[0])
    if not merged or merged[0][0] <= 1e-12:
        out_fb: List[Dict[str, Any]] = []
        have_fb: Set[str] = set()
        for s, row in _iter_weak_supplement_rows(
            weighted_queries, have_fb, rows, min_score=supplement_min_score
        ):
            if len(out_fb) >= max_total:
                break
            have_fb.add(str(row["code"]))
            sc = min(0.26, 0.11 + 0.55 * min(1.0, float(s) * 2.5))
            out_fb.append(
                {
                    "entity": "补充",
                    "code": row["code"],
                    "name": row["name"],
                    "score": round(sc, 4),
                    "match_query": "",
                    "match_weight": 0.0,
                    "match_reason": f"弱交集回退（与查询弱匹配≈{s:.3f}）"[:320],
                    "hit_paths": 0,
                },
            )
        return out_fb[:max_total]
    max_c = merged[0][0]
    out: List[Dict[str, Any]] = []
    for comb, row, qhit in merged:
        if len(out) >= max_total:
            break
        norm_score = min(0.99, 0.2 + 0.72 * (comb / max(max_c, 1e-9)))
        reason = f"弱匹配：查询「{qhit[:40]}」" + ("…" if len(qhit) > 40 else "")
        out.append(
            {
                "entity": qhit[:200],
                "code": row["code"],
                "name": row["name"],
                "score": round(norm_score, 4),
                "match_query": qhit,
                "match_weight": 1.0,
                "match_reason": reason[:320],
                "hit_paths": 1,
            },
        )
    return out[:max_total]


def search_icd_weighted(
    weighted_queries: List[Tuple[str, float]],
    *,
    max_total: int = 24,
    per_query_cap: int = 14,
    query_limit: int = 18,
    hit_min_score: float = 0.008,
    supplement_min_score: float = 0.012,
) -> List[Dict[str, Any]]:
    max_total = max(1, int(max_total))
    per_query_cap = max(1, int(per_query_cap))
    query_limit = max(1, int(query_limit))
    rows = active_rows()
    if not rows:
        return []

    code_meta: Dict[str, Dict[str, Any]] = {}

    for q_raw, weight in weighted_queries[:query_limit]:
        q = q_raw.strip()
        if not q or weight <= 0:
            continue
        hits: List[Tuple[float, Dict[str, Any], str]] = []
        for row in rows:
            s = score_row(q, row)
            if s > hit_min_score:
                hits.append((s * float(weight), row, q))
        hits.sort(key=lambda x: -x[0])
        for comb, row, qhit in hits[:per_query_cap]:
            code = row["code"]
            prev = code_meta.get(code)
            if prev is None:
                code_meta[code] = {
                    "combined": comb,
                    "row": row,
                    "trace": [(qhit[:120], float(weight), comb)],
                }
            else:
                prev["combined"] += comb
                prev["trace"].append((qhit[:120], float(weight), comb))

    if not code_meta:
        return _fallback_flat_weighted(
            weighted_queries,
            max_total=max_total,
            query_limit=query_limit,
            supplement_min_score=supplement_min_score,
        )

    ranked = sorted(code_meta.items(), key=lambda x: -x[1]["combined"])
    max_c = ranked[0][1]["combined"] if ranked else 1.0

    out: List[Dict[str, Any]] = []
    for code, meta in ranked:
        row = meta["row"]
        comb = meta["combined"]
        trace = meta["trace"]
        best_hit = max(trace, key=lambda t: t[2])
        q_best, w_best, _ = best_hit
        norm_score = min(0.99, 0.2 + 0.72 * (comb / max(max_c, 1e-9)))
        reason = (
            f"查询「{q_best[:36]}…」×权重{w_best:.2f} 等{len(trace)}路叠加"
            if len(q_best) > 36
            else f"查询「{q_best}」×权重{w_best:.2f} 等{len(trace)}路叠加"
        )
        out.append(
            {
                "entity": q_best[:200],
                "code": code,
                "name": row["name"],
                "score": round(norm_score, 4),
                "match_query": q_best,
                "match_weight": round(w_best, 3),
                "match_reason": reason[:320],
                "hit_paths": len(trace),
            },
        )
        if len(out) >= max_total:
            break

    if len(out) < max_total:
        have = {str(x["code"]) for x in out}
        for s, row in _iter_weak_supplement_rows(
            weighted_queries, have, rows, min_score=supplement_min_score
        ):
            if len(out) >= max_total:
                break
            code = str(row["code"])
            have.add(code)
            weak_display = min(0.26, 0.11 + 0.55 * min(1.0, float(s) * 2.5))
            out.append(
                {
                    "entity": "补充",
                    "code": code,
                    "name": row["name"],
                    "score": round(weak_display, 4),
                    "match_query": "",
                    "match_weight": 0.0,
                    "match_reason": f"弱交集补充（与检索查询弱匹配≈{s:.3f}）"[:320],
                    "hit_paths": 0,
                },
            )

    return out[:max_total]


def search_icd(queries: List[str], max_total: int = 20) -> List[Dict[str, Any]]:
    uniq = [q.strip() for q in queries if q and str(q).strip()]
    if not uniq:
        uniq = ["疾病"]
    return search_icd_weighted([(q, 1.0) for q in uniq[:12]], max_total=max_total)
