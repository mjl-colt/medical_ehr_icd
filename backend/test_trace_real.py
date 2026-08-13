#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真实 LLM 测试：mock NER/检索，真实 LLM 跑流水线，生成 trace 供查看。"""
import asyncio
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import app.services.icd.icd_retrieval as icd_mod
import app.services.ner.ner_service as ner_mod
from app.agents import runner

EHR = (
    "患者男性，58岁，主诉：多饮多尿伴体重下降3月。"
    "现病史：患者3月前无明显诱因出现多饮、多尿，伴体重下降约5kg。"
    "既往高血压病史10年。"
    "初步诊断：2型糖尿病；高血压病3级。"
)


async def fake_extract_entities_with_display(ehr):
    display = [
        {"raw": "2型糖尿病", "type": "disease", "source": "rule_diagnosis", "type_label": "疾病", "section": "diagnosis"},
        {"raw": "高血压病3级", "type": "disease", "source": "rule_diagnosis", "type_label": "疾病", "section": "diagnosis"},
        {"raw": "多饮多尿", "type": "symptom", "source": "rule_chief", "type_label": "症状", "section": "chief"},
        {"raw": "体重下降", "type": "symptom", "source": "rule_history", "type_label": "症状", "section": "history"},
    ]
    pipeline = [
        {"raw": "2型糖尿病", "type": "dis", "source": "rule_diagnosis", "section": "diagnosis"},
        {"raw": "高血压病3级", "type": "dis", "source": "rule_diagnosis", "section": "diagnosis"},
        {"raw": "多饮多尿", "type": "sym", "source": "rule_chief", "section": "chief"},
        {"raw": "体重下降", "type": "sym", "source": "rule_history", "section": "history"},
    ]
    raw = {
        "ner_items": [{"raw": "2型糖尿病", "type": "dis"}, {"raw": "多饮多尿", "type": "sym"}],
        "negated_entities": [],
    }
    return display, pipeline, raw


async def fake_retrieve_candidates(state, max_total=12):
    return [
        {"code": "E11.900", "name": "2型糖尿病", "score": 0.95, "match_reason": "诊断行匹配"},
        {"code": "I10.x04", "name": "高血压病", "score": 0.80, "match_reason": "诊断行匹配"},
        {"code": "E11.700", "name": "2型糖尿病伴有多个并发症", "score": 0.50, "match_reason": "诊断行匹配"},
        {"code": "R631.000", "name": "多饮", "score": 0.40, "match_reason": "症状匹配"},
    ]


def install_mocks():
    ner_mod.extract_entities_with_display = fake_extract_entities_with_display
    icd_mod.retrieve_candidates = fake_retrieve_candidates


async def main():
    install_mocks()
    print("开始真实 LLM 流水线测试（NER/检索为 mock，LLM 为真实）...")
    events = []
    async for ev in runner.run_icd_pipeline(EHR):
        events.append(ev)
        et = ev.get("event")
        if et == "step":
            d = json.loads(ev["data"])
            if d.get("status") == "done":
                print(f"  [done] {d['node']}", flush=True)
            elif d.get("status") == "running":
                print(f"  [running] {d['node']}", flush=True)
        elif et == "card":
            print(f"  [card] {json.loads(ev['data'])['entity']}", flush=True)
        elif et == "rank":
            d = json.loads(ev["data"])
            print(f"  [rank] {d['stage']} -> {len(d['items'])} 条", flush=True)
        elif et == "final":
            print(f"  [final] {json.loads(ev['data'])}", flush=True)
        elif et == "token":
            print(json.loads(ev["data"])["text"], end="", flush=True)
        elif et == "error":
            print(f"\n  [error] {json.loads(ev['data'])}", flush=True)
            return

    logs_dir = BACKEND.parent / "logs"
    files = sorted(logs_dir.glob("pipeline_trace_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        print("\n未生成 trace 文件")
        return
    trace_path = files[-1]
    print(f"\n\ntrace 文件: {trace_path}")
    print(f"文件大小: {trace_path.stat().st_size} 字节")
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    print(f"步骤数: {len(data['流水线步骤'])}")
    for s in data["流水线步骤"]:
        print(f"  - {s['步骤']} | {s['状态']} | {s['耗时秒']}s")
    print(f"总耗时: {data['总耗时秒']}s")
    print(f"最终编码: {[c['code'] for c in data['最终输出']['ICD编码']]}")
    print(f"\ntrace 已保留在: {trace_path}")


if __name__ == "__main__":
    asyncio.run(main())