"""ICD-10 码表清洗与语义拼接（供 RAG 向量化）。"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from app.services.icd import icd_catalog

_BACKEND_ROOT = Path(__file__).resolve().parents[2]


def rag_data_dir() -> Path:
    return _BACKEND_ROOT / "app" / "data" / "rag"


_WS = re.compile(r"\s+")
_BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_text(s: str) -> str:
    t = _BAD.sub("", (s or "").strip())
    t = _WS.sub(" ", t)
    return t


def build_semantic_text(code: str, name: str, synonyms: str = "", chapter: str = "") -> str:
    """拼接格式：ICD编码 + 空格 + 疾病名称 + 空格（可附加同义词/章节以增强检索）。"""
    parts = [clean_text(code), clean_text(name)]
    syn = clean_text(synonyms)
    if syn:
        parts.append(syn)
    ch = clean_text(chapter)
    if ch:
        parts.append(ch)
    return " ".join(p for p in parts if p) + " "


def row_to_rag_record(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    code = str(row.get("code") or "").strip()
    name = str(row.get("name") or "").strip()
    if not code or not name:
        return None
    syn = str(row.get("synonyms") or "").strip()
    ch = str(row.get("chapter") or "").strip()
    semantic = build_semantic_text(code, name, syn, ch)
    desc = f"{code} {name}" + (f"；同义词：{syn}" if syn else "") + (f"；章节：{ch}" if ch else "")
    return {
        "code": code,
        "name": name,
        "synonyms": syn,
        "chapter": ch,
        "semantic_text": semantic,
        "description": clean_text(desc),
    }


def iter_icd_rows_for_rag() -> Iterator[Dict[str, Any]]:
    for row in icd_catalog.active_rows():
        rec = row_to_rag_record(
            {
                "code": row.get("code"),
                "name": row.get("name"),
                "synonyms": row.get("synonyms") or "",
                "chapter": row.get("chapter") or "",
            },
        )
        if rec:
            yield rec


def write_cleaned_csv(out_path: Optional[Path] = None) -> int:
    path = out_path or (rag_data_dir() / "icd_rag_cleaned.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["code", "name", "synonyms", "chapter", "semantic_text", "description"],
        )
        w.writeheader()
        for rec in iter_icd_rows_for_rag():
            w.writerow(rec)
            n += 1
    return n


def write_cleaned_jsonl(out_path: Optional[Path] = None) -> int:
    path = out_path or (rag_data_dir() / "icd_rag_cleaned.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in iter_icd_rows_for_rag():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def strip_markdown_to_plain(md: str, max_chars: int = 800) -> str:
    """知识卡多为 Markdown，压缩为短纯文本作查询。"""
    t = md or ""
    t = re.sub(r"```[\s\S]*?```", " ", t)
    t = re.sub(r"`[^`]+`", " ", t)
    t = re.sub(r"#+\s*", " ", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = _WS.sub(" ", t).strip()
    return t[:max_chars]
