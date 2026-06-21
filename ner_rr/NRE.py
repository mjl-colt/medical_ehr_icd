import contextlib
import io
import json
import logging
import os
import warnings
from numbers import Integral
from typing import Any

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR_NAME = "nlp_raner_named-entity-recognition_chinese-base-cmeee"
MODEL_ROOT_DIR = "model"
MAX_SEGMENT_CHARS = 240
_STRONG_BREAK_CHARS = set("。！？；;.!?\n")
_WEAK_BREAK_CHARS = set("，、, ")
_CONFIG_PATH = os.path.join(_PROJECT_DIR, "nre_config.json")

_ner_pipeline = None


def _suppress_third_party_noise() -> None:
    logging.getLogger("modelscope").setLevel(logging.ERROR)
    logging.getLogger("modelscope").disabled = True
    logging.getLogger("transformers").setLevel(logging.ERROR)
    logging.getLogger("transformers").disabled = True
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module=r"transformers\.modeling_utils",
    )


_suppress_third_party_noise()


def _resolve_model_source() -> str:
    candidate_paths = [
        os.path.join(_PROJECT_DIR, MODEL_ROOT_DIR, MODEL_DIR_NAME),
        os.path.join(_PROJECT_DIR, MODEL_ROOT_DIR),
    ]
    for path in candidate_paths:
        if os.path.isdir(path):
            return path
    searched = "\n".join(f"- {path}" for path in candidate_paths)
    raise FileNotFoundError(
        "未找到本地预训练模型。请将模型目录放到以下任一路径：\n"
        f"{searched}"
    )


def get_ner_pipeline():
    global _ner_pipeline
    if _ner_pipeline is None:
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                _ner_pipeline = pipeline(
                    task=Tasks.named_entity_recognition,
                    model=_resolve_model_source(),
                )
    return _ner_pipeline


def json_default(obj: Any):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return str(obj)


def load_runtime_config() -> dict[str, Any]:
    default_config: dict[str, Any] = {
        "output_types": [],
        "enable_rr": True,
        "rr_types": ["dis", "sym", "dru", "pro"],
    }
    if not os.path.isfile(_CONFIG_PATH):
        return default_config
    with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        return default_config

    output_types = raw.get("output_types", [])
    if not isinstance(output_types, list):
        output_types = []
    normalized_types = [
        str(item).strip().lower() for item in output_types if str(item).strip()
    ]

    rr_types = raw.get("rr_types", ["dis", "sym", "dru", "pro"])
    if not isinstance(rr_types, list):
        rr_types = ["dis", "sym", "dru", "pro"]
    normalized_rr_types = [
        str(item).strip().lower() for item in rr_types if str(item).strip()
    ]
    if not normalized_rr_types:
        normalized_rr_types = ["dis", "sym", "dru", "pro"]

    enable_rr = raw.get("enable_rr", True)
    return {
        "output_types": normalized_types,
        "enable_rr": bool(enable_rr),
        "rr_types": normalized_rr_types,
    }


def _collapse_spaces_with_mapping(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    mapping: list[int] = []
    prev_space = False
    for idx, ch in enumerate(text):
        normalized = " " if ch.isspace() else ch
        if normalized == " ":
            if prev_space:
                continue
            prev_space = True
        else:
            prev_space = False
        chars.append(normalized)
        mapping.append(idx)

    while chars and chars[0] == " ":
        chars.pop(0)
        mapping.pop(0)
    while chars and chars[-1] == " ":
        chars.pop()
        mapping.pop()
    return "".join(chars), mapping


def _split_text_for_ner(
    text: str, max_chars: int = MAX_SEGMENT_CHARS
) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    n = len(text)
    start = 0

    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break

        limit = min(start + max_chars, n)
        if limit == n:
            end = n
        else:
            end = -1
            for idx in range(limit - 1, start - 1, -1):
                if text[idx] in _STRONG_BREAK_CHARS:
                    end = idx + 1
                    break
            if end == -1:
                for idx in range(limit - 1, start - 1, -1):
                    if text[idx] in _WEAK_BREAK_CHARS:
                        end = idx + 1
                        break
            if end == -1 or end <= start:
                end = limit

        segment_text = text[start:end]
        if segment_text.strip():
            segments.append({"start": start, "end": end, "text": segment_text})
        start = end

    return segments


def _normalize_entity(item: dict[str, Any], text: str) -> dict[str, Any]:
    start = item.get("start")
    end = item.get("end")
    if isinstance(start, Integral):
        start = int(start)
    if isinstance(end, Integral):
        end = int(end)

    span = item.get("span") or item.get("word") or item.get("text")
    if span is None and isinstance(start, int) and isinstance(end, int):
        span = text[start:end]

    entity_type = (
        item.get("type")
        or item.get("entity_group")
        or item.get("entity")
        or item.get("label")
    )
    prob = item.get("prob")
    if prob is None:
        prob = item.get("score")

    return {
        "span": span or "",
        "start": start,
        "end": end,
        "type": entity_type or "",
        "prob": prob,
    }


def normalize_ner_output(raw: Any, text: str) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        for key in ("output", "predictions", "entities"):
            value = raw.get(key)
            if isinstance(value, list):
                raw = value
                break
    if not isinstance(raw, list):
        raise TypeError(f"Unexpected NER output type: {type(raw).__name__}")
    return [_normalize_entity(item, text) for item in raw if isinstance(item, dict)]


def _restore_segment_offsets(
    entities: list[dict[str, Any]],
    original_text: str,
    segment_start: int,
    local_mapping: list[int],
) -> list[dict[str, Any]]:
    restored: list[dict[str, Any]] = []
    for item in entities:
        start = item.get("start")
        end = item.get("end")
        if isinstance(start, Integral):
            start = int(start)
        if isinstance(end, Integral):
            end = int(end)
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < 0 or end <= start or end > len(local_mapping):
            continue

        orig_start = segment_start + local_mapping[start]
        orig_end = segment_start + local_mapping[end - 1] + 1
        restored.append(
            {
                **item,
                "span": original_text[orig_start:orig_end],
                "start": int(orig_start),
                "end": int(orig_end),
            }
        )
    return restored


def _deduplicate_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in entities:
        key = (item.get("start"), item.get("end"), item.get("type"), item.get("span"))
        prev = best_by_key.get(key)
        prev_prob = prev.get("prob", float("-inf")) if prev else float("-inf")
        cur_prob = item.get("prob", float("-inf"))
        if prev is None or cur_prob > prev_prob:
            best_by_key[key] = item

    result = list(best_by_key.values())
    result.sort(key=lambda x: (x.get("start", -1), x.get("end", -1), x.get("type", "")))
    return result


def _filter_entities_by_config(
    entities: list[dict[str, Any]], config: dict[str, Any]
) -> list[dict[str, Any]]:
    output_types = config.get("output_types") or []
    if not output_types:
        return entities
    allowed = {str(item).strip().lower() for item in output_types if str(item).strip()}
    if not allowed:
        return entities
    return [
        item
        for item in entities
        if str(item.get("type", "")).strip().lower() in allowed
    ]


def extract_entities(text: str) -> list[dict[str, Any]]:
    ner = get_ner_pipeline()
    config = load_runtime_config()
    all_entities: list[dict[str, Any]] = []

    for segment in _split_text_for_ner(text):
        cleaned_text, mapping = _collapse_spaces_with_mapping(segment["text"])
        if not cleaned_text or not mapping:
            continue
        raw = ner(cleaned_text)
        local_entities = normalize_ner_output(raw, cleaned_text)
        all_entities.extend(
            _restore_segment_offsets(
                local_entities,
                text,
                segment["start"],
                mapping,
            )
        )

    deduplicated = _deduplicate_entities(all_entities)
    return _filter_entities_by_config(deduplicated, config)
