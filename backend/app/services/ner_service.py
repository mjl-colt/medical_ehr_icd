"""医学实体抽取：只使用部署机上的本地 ModelScope NER 模型。"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.core.logger import get_logger
from app.services.ner_rr_bridge import extract_with_ner_rr

logger = get_logger("ner_service")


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
    try:
        return await extract_with_ner_rr(ehr)
    except Exception as exc:  # noqa: BLE001
        logger.exception("local NER extract failed")
        raise RuntimeError(f"本地 NER 实体抽取失败：{exc}") from exc
