"""?? ner_rr?api_nre_dis_rr??NER + RR ?????? ## / # ???????"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx

from app.core.config import get_settings

_NER_RR_DIR = Path(__file__).resolve().parents[3] / "ner_rr"
_NEGATION_CUES: tuple[str, ...] = (
    "未见明显",
    "未见",
    "未诉",
    "否认",
    "不伴有",
    "不伴",
    "无明显",
    "没有",
    "无",
    "未",
)
_NON_NEGATED_PREFIXES: tuple[str, ...] = (
    "无创",
    "无菌",
    "无痛",
    "无症状",
    "无力",
    "无尿",
    "无汗",
    "未分化",
)
_NEGATION_BOUNDARIES = set("，,。！？；;.!?\n\r")
_NEGATION_SCOPE_BREAK_WORDS: tuple[str, ...] = (
    "诱因",
    "原因",
    "出现",
    "发生",
    "加重",
    "缓解",
    "诊断",
    "考虑",
)

# ???? ? ????????????? UI ???
ENTITY_TYPE_LABELS: dict[str, str] = {
    "dis": "disease",
    "sym": "symptom",
    "dru": "drug",
    "pro": "procedure",
    "ite": "check",
    "bod": "body",
    "dep": "department",
    "equ": "equipment",
    "mic": "microbe",
    "disease": "disease",
    "symptom": "symptom",
    "drug": "drug",
    "check": "check",
}


def entity_type_label(entity_type: str) -> str:
    key = (entity_type or "").strip().lower()
    return ENTITY_TYPE_LABELS.get(key, key or "unknown")


def _ensure_ner_rr_path() -> None:
    root = str(_NER_RR_DIR.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)



def _coerce_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_negated_raw(raw: str) -> bool:
    text = raw.strip()
    if not text or text.startswith(_NON_NEGATED_PREFIXES):
        return False
    return any(text.startswith(cue) and len(text) > len(cue) for cue in _NEGATION_CUES)


def _last_negation_boundary(text: str, start: int) -> int:
    pos = start - 1
    while pos >= 0:
        if text[pos] in _NEGATION_BOUNDARIES:
            return pos + 1
        pos -= 1
    return 0


def _cue_applies_to_entity(prefix: str) -> bool:
    compact = prefix.strip()
    if not compact:
        return False

    best: tuple[int, str] | None = None
    for cue in _NEGATION_CUES:
        idx = compact.rfind(cue)
        if idx < 0:
            continue
        if best is None or idx > best[0] or (idx == best[0] and len(cue) > len(best[1])):
            best = (idx, cue)
    if best is None:
        return False

    idx, cue = best
    after_cue = compact[idx + len(cue) :].strip(" \t、，,")
    if any(word in after_cue for word in _NEGATION_SCOPE_BREAK_WORDS):
        return False
    return len(after_cue) <= 8


def _is_negated_by_context(text: str, item: dict[str, Any]) -> bool:
    start = _coerce_int(item.get("start"))
    end = _coerce_int(item.get("end"))
    if start is None or end is None or start < 0 or end <= start or end > len(text):
        return False

    clause_start = _last_negation_boundary(text, start)
    prefix = text[clause_start:start]
    return _cue_applies_to_entity(prefix)


def _drop_negated_items(text: str, rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []

    kept: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw = str(row.get("raw") or row.get("span") or "").strip()
        if _is_negated_raw(raw) or _is_negated_by_context(text, row):
            continue
        kept.append(row)
    return kept


def drop_negated_entities(extract_result: dict[str, Any]) -> dict[str, Any]:
    """Filter negated NER mentions returned by ner_rr before downstream RAG."""
    text = str(extract_result.get("text") or "")
    if not text:
        return extract_result

    result = dict(extract_result)
    if "ner_items" in result:
        result["ner_items"] = _drop_negated_items(text, result.get("ner_items"))
        result["entity_count"] = len(result["ner_items"])
    if "rr_items" in result:
        result["rr_items"] = _drop_negated_items(text, result.get("rr_items"))
        result["rr_count"] = len(result["rr_items"])
        if "dis_count" in result:
            result["dis_count"] = len(result["rr_items"])
    return result

def split_normalized_segments(normalized_result: str, rr_list: List[Any]) -> List[str]:
    """? RR ??? ## ??? normalized_result ??????"""
    segments: List[str] = []
    for s in rr_list or []:
        t = str(s).strip()
        if t:
            segments.append(t)
    if segments:
        return expand_segment_list(segments)
    norm = (normalized_result or "").strip()
    if not norm:
        return []
    if "##" in norm:
        parts = norm.split("##")
    else:
        parts = norm.split("#")
    return [p.strip() for p in parts if p.strip()]


def expand_segment_list(segments: List[str]) -> List[str]:
    """RR ??????? ## ??????????"""
    out: List[str] = []
    for s in segments:
        t = str(s).strip()
        if not t:
            continue
        if "##" in t:
            out.extend(p.strip() for p in t.split("##") if p.strip())
        elif "#" in t and len(t) > 1:
            out.extend(p.strip() for p in t.split("#") if p.strip())
        else:
            out.append(t)
    return out


def _flat_display_item(seg: str, etype: str) -> Dict[str, Any]:
    return {
        "raw": seg,
        "type": etype,
        "type_label": entity_type_label(etype),
        "source": "ner_rr",
    }


def rr_result_to_entities(extract_result: dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    ?? (entity_display, pipeline_entities)?
    entity_display?RR ??????????????/???????????????
    pipeline_entities??????????? ICD ?????
    """
    display: List[Dict[str, Any]] = []
    pipeline: List[Dict[str, Any]] = []
    seen_display: set[str] = set()
    seen_pipe: set[str] = set()

    enable_rr = bool(extract_result.get("enable_rr", bool(extract_result.get("rr_items"))))
    source_items = (extract_result.get("rr_items") or []) if enable_rr else (extract_result.get("ner_items") or [])

    def _append(seg: str, etype: str, parent: str, item: dict[str, Any]) -> None:
        seg = seg.strip()
        if not seg:
            return
        dkey = f"{seg.lower()}\0{etype}"
        if dkey not in seen_display:
            seen_display.add(dkey)
            display.append(_flat_display_item(seg, etype))
        pkey = seg.lower()
        if pkey not in seen_pipe:
            seen_pipe.add(pkey)
            row: Dict[str, Any] = {
                "raw": seg,
                "type": etype,
                "type_label": entity_type_label(etype),
                "source": "ner_rr",
                "parent_raw": parent,
            }
            for k in ("start", "end"):
                if item.get(k) is not None:
                    row[k] = item[k]
            pipeline.append(row)

    if enable_rr:
        for item in source_items:
            if not isinstance(item, dict):
                continue
            raw = str(item.get("raw") or item.get("span") or "").strip()
            etype = str(item.get("type") or "dis")
            rr_list = item.get("RR") or []
            if isinstance(rr_list, str):
                rr_list = [rr_list]
            norm = str(item.get("normalized_result") or "")
            segments = split_normalized_segments(norm, list(rr_list))
            if not segments and raw:
                segments = [raw]
            for seg in segments:
                _append(seg, etype, raw, item)
    else:
        for item in source_items:
            if not isinstance(item, dict):
                continue
            raw = str(item.get("raw") or item.get("span") or "").strip()
            if not raw:
                continue
            etype = str(item.get("type") or "dis")
            _append(raw, etype, raw, item)

    return display, pipeline


async def _extract_with_remote_api(ehr: str, url: str) -> dict[str, Any]:
    settings = get_settings()
    async with httpx.AsyncClient(timeout=float(settings.ner_rr_api_timeout_sec), trust_env=False) as client:
        res = await client.post(url, json={"text": ehr})
        res.raise_for_status()
        data = res.json()
    if not isinstance(data, dict):
        raise ValueError("ner_rr API 返回结构不是 JSON 对象")
    return data


async def extract_with_ner_rr(ehr: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], dict[str, Any]]:
    """????????? NER+RR??????????"""
    settings = get_settings()
    api_url = settings.ner_rr_api_url.strip()
    if api_url:
        result = drop_negated_entities(await _extract_with_remote_api(ehr, api_url))
        display, pipeline = rr_result_to_entities(result)
        return display, pipeline, result

    def _run() -> dict[str, Any]:
        _ensure_ner_rr_path()
        from test import extract_medical_entities  # noqa: WPS433

        return extract_medical_entities(ehr)

    result = drop_negated_entities(await asyncio.to_thread(_run))
    display, pipeline = rr_result_to_entities(result)
    return display, pipeline, result
