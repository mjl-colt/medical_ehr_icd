#!/usr/bin/env python3
"""读取清洗后的 ICD 语料，批量向量化并构建 FAISS IndexFlatIP（余弦≈L2 归一化后内积）。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    import faiss  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    from app.services.icd_rag_prepare import rag_data_dir  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Alibaba-NLP/gte-multilingual-base", help="HuggingFace 句向量模型")
    ap.add_argument("--device", default="", help="cuda / cpu，空则自动")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--input", type=Path, default=None, help="清洗 CSV，默认 app/data/rag/icd_rag_cleaned.csv")
    ap.add_argument("--index-out", type=Path, default=None)
    ap.add_argument("--meta-out", type=Path, default=None)
    args = ap.parse_args()

    in_csv = args.input or (rag_data_dir() / "icd_rag_cleaned.csv")
    if not in_csv.is_file():
        raise SystemExit(f"未找到输入文件，请先运行 prepare_icd_rag_data.py: {in_csv}")

    rows: List[Dict[str, Any]] = []
    texts: List[str] = []
    with in_csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            st = (r.get("semantic_text") or "").strip()
            if not st:
                continue
            rows.append(
                {
                    "code": (r.get("code") or "").strip(),
                    "name": (r.get("name") or "").strip(),
                    "semantic_text": st,
                    "description": (r.get("description") or "").strip(),
                },
            )
            texts.append(st)
    if not rows:
        raise SystemExit("输入 CSV 无有效 semantic_text 行")

    device = args.device.strip() or None
    st_kw: Dict[str, Any] = {"trust_remote_code": True}
    model = (
        SentenceTransformer(args.model, device=device, **st_kw)
        if device
        else SentenceTransformer(args.model, **st_kw)
    )

    all_vecs: List[Any] = []
    bs = max(1, args.batch_size)
    for i in range(0, len(texts), bs):
        chunk = texts[i : i + bs]
        v = model.encode(
            chunk,
            batch_size=bs,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        all_vecs.append(np.asarray(v, dtype=np.float32))
    mat = np.vstack(all_vecs)
    dim = mat.shape[1]
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(mat)
    index.add(mat)

    out_index = args.index_out or (rag_data_dir() / "icd_faiss.index")
    out_meta = args.meta_out or (rag_data_dir() / "icd_faiss_meta.json")
    out_index.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_index))
    with out_meta.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    print(f"索引向量: {mat.shape[0]} × {dim}")
    print(f"FAISS 已写入: {out_index}")
    print(f"元数据已写入: {out_meta}")


if __name__ == "__main__":
    main()
