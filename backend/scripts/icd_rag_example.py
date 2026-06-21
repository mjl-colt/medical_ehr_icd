#!/usr/bin/env python3
"""
ICD RAG 本地自检：用一段「类知识卡」中文模拟生产中的 knowledge_cards 正文，查看 Top-K ICD 候选。

用法（在 backend 目录下）:
  python scripts/icd_rag_example.py --text "慢性胃炎：胃黏膜慢性炎症。" --top-k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--text",
        required=True,
        help="模拟单条知识卡正文（生产环境由 state['knowledge_cards'] 自动拼接实体名后送入 RAG）",
    )
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--min-sim", type=float, default=0.28)
    args = ap.parse_args()

    from app.services import icd_rag_engine  # noqa: E402

    if not icd_rag_engine.index_ready():
        print("索引未就绪。请先: python scripts/prepare_icd_rag_data.py && python scripts/build_icd_faiss.py")
        sys.exit(1)

    hits = icd_rag_engine.search_single_query(
        args.text,
        top_k=args.top_k,
        min_similarity=args.min_sim,
    )
    print(json.dumps(hits, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
