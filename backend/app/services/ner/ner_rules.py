"""Rule-based medical entity extraction from structured EHR sections."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

# Common medical abbreviations mapping
_ABBREV_MAPPINGS: List[Tuple[str, str]] = [
    (r"\bT2DM\b", "2型糖尿病"),
    (r"\bT1DM\b", "1型糖尿病"),
    (r"\bCOPD\b", "慢性阻塞性肺病"),
    (r"\bCKD\b", "慢性肾脏病"),
    (r"\bNIDDM\b", "非胰岛素依赖型糖尿病"),
]

# Section extraction patterns: (pattern, entity_type, source_tag, section_tag)
_SECTION_PATTERNS: List[Tuple[str, str, str, str]] = [
    (r"(?:初步|入院|出院|临床)?诊断[：:]\s*([^\n\r]+)", "disease", "rule_diagnosis", "diagnosis"),
    (r"主诉[：:]\s*([^\n\r]+)", "symptom", "rule_chief", "chief"),
    (r"现病史[：:]\s*([^\n\r]{1,200})", "symptom", "rule_history", "history"),
    (r"既往病史[：:]\s*([^\n\r]{1,120})", "disease", "rule_past", "past"),
    (r"辅助检查[：:]\s*([^\n\r]{1,200})", "check", "rule_aux", "aux"),
    (r"体格检查[：:]\s*([^\n\r]{1,200})", "check", "rule_pe", "pe"),
    (r"治疗方案[：:]\s*([^\n\r]{1,200})", "treatment", "rule_tx", "tx"),
]

# Source priority for entity merging
_SOURCE_PRIORITY: Dict[str, int] = {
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


def extract_rule_entities(ehr: str) -> List[Dict[str, Any]]:
    """Extract entities from structured EHR sections using regex patterns."""
    if not ehr or not ehr.strip():
        return []
    
    out: List[Dict[str, Any]] = []
    seen_raw: set[str] = set()

    for pat, etype, source, section in _SECTION_PATTERNS:
        for m in re.finditer(pat, ehr, flags=re.MULTILINE):
            raw = m.group(1).strip()
            raw = re.split(r"[。；;]\s*", raw)[0].strip()
            
            if len(raw) < 2 or len(raw) > 300:
                continue
            
            key = raw.lower()[:100]
            if key in seen_raw:
                continue
            
            seen_raw.add(key)
            out.append({
                "raw": raw,
                "type": etype,
                "start": m.start(1),
                "end": m.end(1),
                "source": source,
                "section": section,
            })

    for pat, expand in _ABBREV_MAPPINGS:
        for m in re.finditer(pat, ehr):
            key = expand.lower()[:100]
            if key in seen_raw:
                continue
            
            seen_raw.add(key)
            out.append({
                "raw": expand,
                "type": "disease",
                "start": m.start(),
                "end": m.end(),
                "source": "rule_abbrev",
                "section": "abbrev",
            })

    return out[:15]


def rule_priority(source: str) -> int:
    """Get priority score for entity source."""
    return _SOURCE_PRIORITY.get(source, 25)
