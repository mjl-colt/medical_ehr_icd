"""医学实体抽取：优先 ner_rr（NER+RR），否则 LLM + 规则 + 可选 HF。"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.core.config import get_settings
from app.services import ner_hf, ner_rules, pipeline_llm
from app.core.logger import get_logger
from app.services.ner_rr_bridge import entity_type_label

logger = get_logger("ner_service")


def _norm_key(raw: str) -> str:
    return raw.strip().lower()[:120]


def merge_entities(
    llm_entities: List[Dict[str, Any]],
    rule_entities: List[Dict[str, Any]],
    hf_entities: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    combined: List[Dict[str, Any]] = []

    for e in llm_entities:
        combined.append(
            {
                **e,
                "source": e.get("source") or "llm",
                "start": e.get("start"),
                "end": e.get("end"),
                "section": e.get("section"),
            },
        )

    for e in rule_entities:
        combined.append({**e})

    for e in hf_entities:
        combined.append({**e})

    combined.sort(
        key=lambda x: ner_rules.rule_priority(str(x.get("source", "llm"))),
        reverse=True,
    )

    seen: set[str] = set()
    out: List[Dict[str, Any]] = []
    for e in combined:
        raw = str(e.get("raw", "")).strip()
        if not raw:
            continue
        k = _norm_key(raw)
        if k in seen:
            continue
        seen.add(k)
        row = {
            "raw": raw,
            "type": str(e.get("type", "disease")),
            "source": str(e.get("source", "merged")),
            "start": e.get("start"),
            "end": e.get("end"),
            "section": e.get("section"),
        }
        out.append(row)
        if len(out) >= 18:
            break
    return out


async def extract_entities_full(ehr: str) -> List[Dict[str, Any]]:
    """仅返回供 ICD 流水线使用的实体列表（RR 拆分后去重）。"""
    _, pipeline, _ = await extract_entities_with_display(ehr)
    return pipeline


async def extract_entities_with_display(
    ehr: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], dict[str, Any] | None]:
    """
    返回 (entity_display, pipeline_entities, ner_rr_raw)。
    entity_display 含原始 mention 与 RR 子片段；pipeline_entities 供后续 ICD 步骤。
    """
    settings = get_settings()
    if settings.ner_use_local_rr:
        from app.services.ner_rr_bridge import extract_with_ner_rr

        display: list[dict[str, Any]] = []
        pipeline: list[dict[str, Any]] = []
        raw: dict[str, Any] | None = None
        try:
            display, pipeline, raw = await extract_with_ner_rr(ehr)
        except Exception as exc:  # noqa: BLE001
            logger.exception("ner_rr extract failed")
            raise RuntimeError(f"ner_rr 实体抽取失败：{exc}") from exc
        return display, pipeline, raw

    trimmed = ehr.strip()
    llm_task = pipeline_llm.extract_entities(ehr)
    rule_entities = ner_rules.extract_rule_entities(ehr)
    hf_entities = ner_hf.extract_hf_entities(ehr) if settings.ner_use_hf else []
    llm_entities = await llm_task
    for x in llm_entities:
        x.setdefault("source", "llm")
    merged = merge_entities(llm_entities, rule_entities, hf_entities)
    display = [
        {
            **e,
            "type_label": entity_type_label(str(e.get("type", "disease"))),
        }
        for e in merged
    ]
    return display, merged, None
