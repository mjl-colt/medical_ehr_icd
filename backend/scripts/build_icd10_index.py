#!/usr/bin/env python3
"""将 ICD-10 CSV 写入 Chroma 持久化目录（可选）。未配置时运行时使用内置 icd10_sample.csv + 关键词检索。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=Path(__file__).resolve().parents[1] / "app" / "data" / "icd10_sample.csv")
    p.add_argument("--persist", type=Path, default=Path(__file__).resolve().parents[1] / "app" / "data" / "chroma_icd10")
    args = p.parse_args()

    try:
        import chromadb  # noqa: F401
    except ImportError:
        print("请先 pip install chromadb")
        return

    from chromadb import PersistentClient

    args.persist.mkdir(parents=True, exist_ok=True)
    client = PersistentClient(path=str(args.persist))
    col = client.get_or_create_collection("icd10")
    rows = []
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            code = (r.get("code") or "").strip()
            name = (r.get("name") or "").strip()
            syn = (r.get("synonyms") or "").strip()
            chap = (r.get("chapter") or "").strip()
            if not code:
                continue
            doc = f"{code} | {name} | 同义词:{syn} | 章节:{chap}"
            rows.append((code, doc))
    if not rows:
        print("CSV 无数据")
        return
    ids = [x[0] for x in rows]
    docs = [x[1] for x in rows]
    col.upsert(ids=ids, documents=docs)
    print(f"已写入 {len(ids)} 条到 {args.persist}")


if __name__ == "__main__":
    main()
