#!/usr/bin/env python3
"""从当前 ICD 码表导出 RAG 清洗语料（CSV/JSONL）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.icd_rag_prepare import rag_data_dir, write_cleaned_csv, write_cleaned_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="导出 icd_rag_cleaned.csv / .jsonl")
    ap.add_argument("--csv", type=Path, default=None, help="输出 CSV 路径")
    ap.add_argument("--jsonl", action="store_true", help="同时写出 JSONL")
    args = ap.parse_args()
    out = args.csv or (rag_data_dir() / "icd_rag_cleaned.csv")
    n = write_cleaned_csv(out)
    print(f"写入 CSV: {out} 共 {n} 条")
    if args.jsonl:
        j = rag_data_dir() / "icd_rag_cleaned.jsonl"
        m = write_cleaned_jsonl(j)
        print(f"写入 JSONL: {j} 共 {m} 条")


if __name__ == "__main__":
    main()
