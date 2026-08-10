"""?? ner_rr?api_nre_dis_rr??NER + RR ?????? ## / # ???????"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx

from app.core.config import get_settings

_NER_RR_DIR = Path(__file__).resolve().parents[3] / "ner_rr"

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


def is_llm_standardization_enabled() -> bool:
    """读取本地 NER 配置；配置缺失或格式异常时默认关闭 LLM 标准化。"""
    config_path = _NER_RR_DIR / "ner_config.json"
    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = json.load(file)
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(config, dict):
        return False
    return bool(config.get("enable_llm_standardization", False))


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
    """ NER+RR """
    settings = get_settings()
    api_url = settings.ner_rr_api_url.strip()
    if api_url:
        result = await _extract_with_remote_api(ehr, api_url)
        display, pipeline = rr_result_to_entities(result)
        return display, pipeline, result

    def _run() -> dict[str, Any]:
        _ensure_ner_rr_path()
        from test import extract_medical_entities  # noqa: WPS433

        return extract_medical_entities(ehr)

    result = await asyncio.to_thread(_run)
    display, pipeline = rr_result_to_entities(result)
    return display, pipeline, result
