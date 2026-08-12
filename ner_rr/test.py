#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from typing import Any

from NRE import extract_entities_with_negated, json_default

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


def extract_medical_entities(text: str) -> dict[str, Any]:
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("输入不能为空，请重新输入。")

    ner_items, negated_entities = extract_entities_with_negated(clean_text)
    ner_items = _format_output_rows(ner_items)

    return {
        "entity_count": len(ner_items),
        "ner_items": ner_items,
        "negated_entities": negated_entities,
    }


def main() -> None:
    os.chdir(_PKG)
    print(
        "EHR 医学实体抽取已启动。输入一段文本后按回车执行，按 Ctrl+C 或 Ctrl+Z 回车结束。"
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