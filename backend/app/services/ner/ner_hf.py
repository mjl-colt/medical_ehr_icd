"""可选：Transformers 中文医学 NER（需自行安装 torch + transformers）。"""
from __future__ import annotations

from typing import Any, Dict, List

from app.core.config import get_settings
from app.core.logger import get_logger

logger = get_logger("ner_hf")

_DEFAULT_MODEL = "iioSnail/bert-base-chinese-medical-ner"

# HF 标签后缀 -> 统一 type
_LABEL_TO_TYPE = {
    "disease": "disease",
    "sym": "symptom",
    "symptom": "symptom",
    "check": "check",
    "body": "body",
    "treat": "treatment",
    "treatment": "treatment",
    "drug": "treatment",
}


def _map_entity_label(label: str) -> str:
    if not label:
        return "disease"
    u = label.upper().replace("B-", "").replace("I-", "").replace("E-", "").replace("S-", "").lower()
    for k, v in _LABEL_TO_TYPE.items():
        if k in u:
            return v
    return "disease"


def hf_ner_available() -> bool:
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def extract_hf_entities(ehr: str) -> List[Dict[str, Any]]:
    if not get_settings().ner_use_hf or not ehr.strip():
        return []
    if not hf_ner_available():
        if get_settings().ner_use_hf:
            logger.warning("NER_USE_HF=true 但未安装 torch/transformers，跳过 HF NER")
        return []

    from transformers import pipeline

    model = get_settings().ner_hf_model.strip() or _DEFAULT_MODEL
    try:
        clf = pipeline(
            "token-classification",
            model=model,
            tokenizer=model,
            aggregation_strategy="simple",
            device=-1,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("HF NER pipeline 加载失败: %s", exc)
        return []

    text = ehr[:8000]
    try:
        chunks = clf(text)
    except Exception as exc:  # noqa: BLE001
        logger.exception("HF NER 推理失败: %s", exc)
        return []

    out: List[Dict[str, Any]] = []
    for ent in chunks:
        if not isinstance(ent, dict):
            continue
        word = str(ent.get("word", "") or ent.get("entity_group", "")).replace("##", "").strip()
        if len(word) < 2:
            continue
        label = str(ent.get("entity_group") or ent.get("label", ""))
        start = ent.get("start")
        end = ent.get("end")
        out.append(
            {
                "raw": word,
                "type": _map_entity_label(label),
                "start": int(start) if start is not None else None,
                "end": int(end) if end is not None else None,
                "source": "hf",
                "section": "hf",
            },
        )
    return out[:20]
