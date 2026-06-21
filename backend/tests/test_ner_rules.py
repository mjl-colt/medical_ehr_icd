from __future__ import annotations

from app.services.ner_rules import extract_rule_entities


def test_rule_extracts_diagnosis_and_chief():
    ehr = "主诉：咳嗽2周。\n初步诊断：急性支气管炎。\n"
    ents = extract_rule_entities(ehr)
    kinds = {e["raw"] for e in ents}
    assert any("咳嗽" in k for k in kinds)
    assert any("支气管炎" in k for k in kinds)


def test_rule_abbrev_copd():
    text = "吸烟史，合并 COPD 急性加重。"
    ents = extract_rule_entities(text)
    assert any(e["raw"] == "慢性阻塞性肺病" for e in ents)
