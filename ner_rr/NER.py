import contextlib
import io
import json
import logging
import os
import re
import warnings
from numbers import Integral
from typing import Any

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR_NAME = "nlp_raner_named-entity-recognition_chinese-base-cmeee"
MODEL_PATH = "D:/develop/code/medical/medical_ehr_icd/models/nlp_raner_named-entity-recognition_chinese-base-cmeee"
MAX_SEGMENT_CHARS = 240
_STRONG_BREAK_CHARS = set("。！？；;.!?\n")
_WEAK_BREAK_CHARS = set("，、, ")
_CONFIG_PATH = os.path.join(_PROJECT_DIR, "ner_config.json")
_MAPPING_PATH = os.path.join(_PROJECT_DIR, "ner_mapping.json")
_NEGATION_CUES: tuple[str, ...] = (
    "未见明显",
    "无明显",
    "不伴有",
    "不伴",
    "未见",
    "未诉",
    "否认",
    "没有",
    "无",
    "未",
    "不",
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
    "但",
    "但是",
    "却",
    "而",
)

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
    if os.path.isdir(MODEL_PATH):
        return MODEL_PATH
    raise FileNotFoundError(
        "未找到本地预训练模型。请确认 NER 模型目录存在："
        f"{MODEL_PATH}"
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
        "enable_llm_standardization": True,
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
    enable_llm_standardization = raw.get("enable_llm_standardization", True)
    return {
        "output_types": normalized_types,
        "enable_rr": bool(enable_rr),
        "enable_llm_standardization": bool(enable_llm_standardization),
        "rr_types": normalized_rr_types,
    }


def load_entity_mappings() -> list[dict[str, Any]]:
    """读取 NER 纠错/缩写映射；缺失时视为未配置。"""
    if not os.path.isfile(_MAPPING_PATH):
        return []
    with open(_MAPPING_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        raw = raw.get("mappings")
    if not isinstance(raw, list):
        raise ValueError("ner_mapping.json 顶层必须是映射规则数组，或包含 mappings 数组的对象")

    mappings: list[dict[str, Any]] = []
    for index, row in enumerate(raw, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"ner_mapping.json 第 {index} 条必须是对象")
        source = str(row.get("from") or "").strip()
        target = str(row.get("to") or "").strip()
        if not source or not target:
            raise ValueError(f"ner_mapping.json 第 {index} 条需要非空 from 和 to")
        entity_type = str(row.get("type") or "").strip().lower()
        mappings.append(
            {
                "from": source,
                "to": target,
                "type": entity_type,
                "ignore_case": bool(row.get("ignore_case", False)),
                "add_if_missing": bool(row.get("add_if_missing", False)),
            }
        )
    # 例如 HPV16 必须先于 HPV 匹配，避免短词先替换。
    return sorted(mappings, key=lambda row: len(row["from"]), reverse=True)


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


def _coerce_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_negated_raw(raw: str) -> bool:
    text = raw.strip()
    if not text or text.startswith(_NON_NEGATED_PREFIXES):
        return False
    return any(text.startswith(cue) and len(text) > len(cue) for cue in _NEGATION_CUES if cue != "不")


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
    # 通用“不”仅支持“不头痛”这类紧贴实体的写法，避免误伤“不规则心律”。
    if cue == "不":
        return not after_cue
    return len(after_cue) <= 8


def _is_negated_by_context(text: str, item: dict[str, Any]) -> bool:
    start = _coerce_int(item.get("start"))
    end = _coerce_int(item.get("end"))
    if start is None or end is None or start < 0 or end <= start or end > len(text):
        return False
    clause_start = _last_negation_boundary(text, start)
    return _cue_applies_to_entity(text[clause_start:start])


def filter_negated_entities_with_details(
    text: str, entities: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """删除否定实体，并返回供 Trace 使用的简要明细。"""
    kept: list[dict[str, Any]] = []
    negated: list[dict[str, Any]] = []
    for item in entities:
        raw = str(item.get("span") or item.get("raw") or "").strip()
        if _is_negated_raw(raw) or _is_negated_by_context(text, item):
            start = _coerce_int(item.get("start"))
            end = _coerce_int(item.get("end"))
            if start is not None and end is not None and 0 <= start < end <= len(text):
                context = text[_last_negation_boundary(text, start):end].strip()
            else:
                context = raw
            negated.append(
                {
                    "raw": raw,
                    "context": context,
                    "type": str(item.get("type") or "").strip().lower(),
                }
            )
            continue
        kept.append(item)
    return kept, negated


def filter_negated_entities(text: str, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """根据原文和实体位置删除否定范围内的实体，供所有 NER 调用路径共用。"""
    kept, _ = filter_negated_entities_with_details(text, entities)
    return kept


def _replace_mapped_text(text: str, mapping: dict[str, Any]) -> tuple[str, bool]:
    source = str(mapping["from"])
    target = str(mapping["to"])
    if mapping.get("ignore_case"):
        replaced, count = re.subn(re.escape(source), target, text, flags=re.IGNORECASE)
        return replaced, count > 0
    if source not in text:
        return text, False
    return text.replace(source, target), True


def _apply_entity_mappings(
    entities: list[dict[str, Any]],
    original_text: str,
    mappings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """直接替换已抽实体，并为模型漏抽的高置信规则补充一个实体。"""
    if not mappings:
        return entities

    mapped: list[dict[str, Any]] = []
    for item in entities:
        row = dict(item)
        span = str(row.get("span") or "").strip()
        if not span:
            continue
        for rule in mappings:
            span, matched = _replace_mapped_text(span, rule)
            if matched and rule.get("type"):
                row["type"] = rule["type"]
        row["span"] = span
        mapped.append(row)

    def _covered(start: int, end: int) -> bool:
        for item in mapped:
            item_start = item.get("start")
            item_end = item.get("end")
            if isinstance(item_start, Integral) and isinstance(item_end, Integral):
                if int(item_start) <= start and end <= int(item_end):
                    return True
        return False

    for rule in mappings:
        if not rule.get("add_if_missing") or not rule.get("type"):
            continue
        flags = re.IGNORECASE if rule.get("ignore_case") else 0
        for match in re.finditer(re.escape(rule["from"]), original_text, flags):
            start, end = match.span()
            # 模型已识别到覆盖该原文位置的实体时，只保留已映射后的那一个。
            if _covered(start, end):
                continue
            mapped.append(
                {
                    "span": rule["to"],
                    "start": start,
                    "end": end,
                    "type": rule["type"],
                    "prob": 1.0,
                }
            )

    return _deduplicate_entities(mapped)


def extract_entities_with_negated(text: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    ner = get_ner_pipeline()
    config = load_runtime_config()
    mappings = load_entity_mappings()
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
    deduplicated = _apply_entity_mappings(deduplicated, text, mappings)
    deduplicated, negated = filter_negated_entities_with_details(text, deduplicated)
    return _filter_entities_by_config(deduplicated, config), negated


def extract_entities(text: str) -> list[dict[str, Any]]:
    entities, _ = extract_entities_with_negated(text)
    return entities
