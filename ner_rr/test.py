#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from typing import Any

from NRE import extract_entities, json_default, load_runtime_config

for _k in (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
):
    os.environ.pop(_k, None)

_PKG = os.path.dirname(os.path.abspath(__file__))
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

import rr_segmentation as rs


def build_rr_payload(entities: list[dict[str, Any]]) -> dict[str, Any]:
    return {"data": {"output": entities}}


def _format_output_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            cleaned.append(row)
            continue
        item = dict(row)
        item.pop("prob", None)
        if "span" in item:
            item["raw"] = item.pop("span")
        cleaned.append(item)
    return cleaned


def _is_negated_entity(row: dict[str, Any]) -> bool:
    raw = str(row.get("raw") or row.get("span") or "").strip()
    return raw.startswith(("无", "未", "否认", "未见", "未诉"))


def _drop_negated_entities(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if not (isinstance(row, dict) and _is_negated_entity(row))]


def extract_medical_entities(text: str) -> dict[str, Any]:
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("输入不能为空，请重新输入。")

    config = load_runtime_config()
    enable_rr = bool(config.get("enable_rr", True))
    ner_items = _drop_negated_entities(extract_entities(clean_text))

    rr_items: list[dict[str, Any]] = []
    rr_types = config.get("rr_types") or ["dis", "sym", "dru", "pro"]
    if enable_rr:
        with contextlib.redirect_stderr(io.StringIO()):
            rr_items = rs.process_api_payload_rr(
                build_rr_payload(ner_items),
                rr_types=rr_types,
                sleep_s=0.0,
            )

    ner_items = _format_output_rows(ner_items)
    rr_items = _format_output_rows(rr_items)

    return {
        "text": clean_text,
        "entity_count": len(ner_items),
        "dis_count": len(rr_items),
        "rr_count": len(rr_items),
        "enable_rr": enable_rr,
        "rr_types": list(rr_types),
        "ner_items": ner_items,
        "rr_items": rr_items,
    }


def main() -> None:
    os.chdir(_PKG)
    print(
        "EHR 医学实体抽取与疾病 RR 细分已启动。输入一段文本后按回车执行，按 Ctrl+C 或 Ctrl+Z 回车结束。"
    )
    separator = "=" * 60
    needs_separator = False

    while True:
        try:
            if needs_separator:
                print(f"\n{separator}")
            text = input("\n请输入待处理文本：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已结束。")
            break

        if not text:
            print("输入不能为空，请重新输入。")
            continue

        try:
            result = extract_medical_entities(text)
        except Exception as exc:
            print(f"处理失败: {exc}")
            continue

        print(json.dumps(result, ensure_ascii=False, indent=2, default=json_default))
        needs_separator = True


if __name__ == "__main__":
    main()
