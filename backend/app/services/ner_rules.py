"""确定性医学实体抽取：病历结构化字段 + 常见缩写（补 LLM 漏抽）。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# 病历中出现的英文缩写 → 中文概念（用于补实体）
_ABBREV_REGEX: List[Tuple[str, str]] = [
    (r"\bT2DM\b", "2型糖尿病"),
    (r"\bT1DM\b", "1型糖尿病"),
    (r"\bCOPD\b", "慢性阻塞性肺病"),
    (r"\bCKD\b", "慢性肾脏病"),
    (r"\bNIDDM\b", "非胰岛素依赖型糖尿病"),
]

# (正则, 实体 type, 来源权重优先级 key, section tag)
_SECTION_PATTERNS: List[Tuple[str, str, str, str]] = [
    (
        r"(?:初步|入院|出院|临床)?诊断[：:]\s*([^\n\r]+)",
        "disease",
        "rule_diagnosis",
        "diagnosis",
    ),
    (r"主诉[：:]\s*([^\n\r]+)", "symptom", "rule_chief", "chief"),
    (r"现病史[：:]\s*([^\n\r]{1,200})", "symptom", "rule_history", "history"),
    (r"既往病史[：:]\s*([^\n\r]{1,120})", "disease", "rule_past", "past"),
    (r"辅助检查[：:]\s*([^\n\r]{1,200})", "check", "rule_aux", "aux"),
    (r"体格检查[：:]\s*([^\n\r]{1,200})", "check", "rule_pe", "pe"),
    (r"治疗方案[：:]\s*([^\n\r]{1,200})", "treatment", "rule_tx", "tx"),
]


def extract_rule_entities(ehr: str) -> List[Dict[str, Any]]:
    if not ehr or not ehr.strip():
        return []
    text = ehr
    out: List[Dict[str, Any]] = []
    seen_raw: set[str] = set()

    for pat, etype, source, section in _SECTION_PATTERNS:
        for m in re.finditer(pat, text, flags=re.MULTILINE):
            raw = m.group(1).strip()
            raw = re.split(r"[。；;]\s*", raw)[0].strip()
            if len(raw) < 2 or len(raw) > 300:
                continue
            key = raw.lower()[:100]
            if key in seen_raw:
                continue
            seen_raw.add(key)
            start, end = m.start(1), m.end(1)
            out.append(
                {
                    "raw": raw,
                    "type": etype,
                    "start": start,
                    "end": end,
                    "source": source,
                    "section": section,
                },
            )

    for pat, expand in _ABBREV_REGEX:
        for m in re.finditer(pat, text):
            key = expand.lower()[:100]
            if key in seen_raw:
                continue
            seen_raw.add(key)
            out.append(
                {
                    "raw": expand,
                    "type": "disease",
                    "start": m.start(),
                    "end": m.end(),
                    "source": "rule_abbrev",
                    "section": "abbrev",
                },
            )

    return out[:15]


def rule_priority(source: str) -> int:
    order = {
        "rule_diagnosis": 100,
        "rule_chief": 85,
        "rule_history": 55,
        "rule_past": 50,
        "rule_aux": 45,
        "rule_pe": 45,
        "rule_tx": 40,
        "rule_abbrev": 35,
        "hf": 42,
        "llm": 30,
        "llm_broad": 28,
        "merged": 15,
    }
    return order.get(source, 25)
