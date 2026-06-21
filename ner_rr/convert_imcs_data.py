#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
IMCS-V2 data converter.

Convert the original IMCS-V2_train.json into the batch input format used by
the frontend:

[
  {
    "id": "...",
    "original_diagnosis": "...",
    "ehr_text": "诊断：...\n主诉：..."
  }
]

Usage:
    python ner_rr/convert_imcs_data.py
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


REPORT_FIELDS = ("主诉", "现病史", "辅助检查", "既往史", "建议")


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _iter_present_symptoms(record: Dict[str, Any]) -> Iterable[str]:
    symptoms = record.get("implicit_info", {}).get("Symptom", {})
    if not isinstance(symptoms, dict):
        return []
    return [symptom for symptom, symptom_type in symptoms.items() if symptom_type == "1"]


def _select_report(record: Dict[str, Any]) -> Dict[str, Any]:
    reports = record.get("report") or []
    if not isinstance(reports, list) or not reports:
        return {}

    for index in (1, 0):
        if len(reports) > index and isinstance(reports[index], dict):
            return reports[index]
    return {}


def convert_single_record(record: Dict[str, Any]) -> str:
    """Convert one IMCS record into a structured EHR text block."""
    parts: List[str] = []

    diagnosis = _clean_text(record.get("diagnosis"))
    if diagnosis:
        parts.append(f"诊断：{diagnosis}")

    report = _select_report(record)
    if isinstance(report, dict):
        for field in REPORT_FIELDS:
            value = _clean_text(report.get(field))
            if value:
                parts.append(f"{field}：{value}")

    symptoms = [_clean_text(symptom) for symptom in _iter_present_symptoms(record)]
    symptoms = [symptom for symptom in symptoms if symptom]
    if symptoms:
        parts.append(f"症状：{', '.join(symptoms)}")

    return "\n".join(parts)


def convert_dataset(data: Dict[str, Dict[str, Any]]) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    for record_id, record in data.items():
        if not isinstance(record, dict):
            continue
        results.append(
            {
                "id": str(record_id),
                "original_diagnosis": _clean_text(record.get("diagnosis")),
                "ehr_text": convert_single_record(record),
            }
        )
    return results


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(description="Convert IMCS-V2 data to frontend batch JSON.")
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "IMCS-V2_train.json",
        help="Path to IMCS-V2_train.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "data" / "imcs_converted.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_path = args.output.resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"读取输入文件：{input_path}")
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("IMCS-V2_train.json 顶层结构应为对象：{record_id: record}")

    print(f"共 {len(data)} 条记录，开始转换...")
    results = convert_dataset(data)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"保存输出文件：{output_path}")
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n转换完成")
    print(f"   处理记录数：{len(results)}")
    print(f"   输出位置：{output_path}")


if __name__ == "__main__":
    main()
