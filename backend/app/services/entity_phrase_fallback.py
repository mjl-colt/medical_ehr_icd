# -*- coding: utf-8 -*-
"""When ner_rr fails, extract common clinical phrases from EHR text."""
from __future__ import annotations

import re
from typing import Any

from app.services.ner_rr_bridge import entity_type_label

# Unicode escapes keep file valid if editor encoding drifts
_PHRASE_PATTERNS: list[tuple[str, str]] = [
    ("2\u578b\u7cd6\u5c3f\u75c5", "dis"),
    ("1\u578b\u7cd6\u5c3f\u75c5", "dis"),
    ("\u7cd6\u5c3f\u75c5", "dis"),
    ("\u9ad8\u8840\u538b", "dis"),
    ("\u51a0\u5fc3\u75c5", "dis"),
    ("\u8111\u6897\u6b7b", "dis"),
    ("\u80ba\u708e", "dis"),
    ("\u591a\u996e", "sym"),
    ("\u591a\u5c3f", "sym"),
    ("\u591a\u98df", "sym"),
    ("\u4e4f\u529b", "sym"),
    ("\u6d88\u7626", "sym"),
    ("\u80f8\u95f7", "sym"),
    ("\u6c14\u77ed", "sym"),
    ("\u7a7a\u8179\u8840\u7cd6\u5347\u9ad8", "ite"),
    ("\u7a7a\u8179\u8840\u7cd6", "ite"),
    ("\u9910\u540e\u8840\u7cd6", "ite"),
    ("\u8840\u7cd6\u5347\u9ad8", "ite"),
    ("HbA1c", "ite"),
    ("\u7cd6\u5316\u8840\u7ea2\u86cb\u767d", "ite"),
    ("\u6d88\u82ef\u5730\u5e73", "dru"),
    ("\u4e8c\u7532\u53cc\u80dc", "dru"),
    ("\u80f0\u5c9b\u7d20", "dru"),
]

_ABBREV: list[tuple[str, str, str]] = [
    (r"\bT2DM\b", "2\u578b\u7cd6\u5c3f\u75c5", "dis"),
    (r"\bT1DM\b", "1\u578b\u7cd6\u5c3f\u75c5", "dis"),
]

_SPLIT_RE = re.compile(r"[\uff0c,\u3002;\uff1b;\n]")


def fallback_phrase_entities(ehr: str, *, max_items: int = 24) -> list[dict[str, Any]]:
    text = (ehr or "").strip()
    if not text:
        return []

    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(raw: str, etype: str) -> None:
        t = raw.strip()
        if len(t) < 2:
            return
        key = t.lower()
        if key in seen:
            return
        seen.add(key)
        out.append(
            {
                "raw": t,
                "type": etype,
                "type_label": entity_type_label(etype),
                "source": "phrase_fallback",
            },
        )

    for phrase, etype in sorted(_PHRASE_PATTERNS, key=lambda x: -len(x[0])):
        if phrase in text:
            _add(phrase, etype)
            if len(out) >= max_items:
                return out

    for pat, expand, etype in _ABBREV:
        for _ in re.finditer(pat, text, flags=re.IGNORECASE):
            _add(expand, etype)
            if len(out) >= max_items:
                return out

    if not out:
        patient = "\u60a3\u8005"
        for part in _SPLIT_RE.split(text):
            part = part.strip()
            if 2 <= len(part) <= 12 and not part.startswith(patient):
                _add(part, "dis")
                if len(out) >= 6:
                    break

    return out[:max_items]
