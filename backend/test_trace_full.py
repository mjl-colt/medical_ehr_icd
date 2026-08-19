#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全真实测试：NER + 检索 + LLM 均真实，生成 trace 供查看。"""
import asyncio
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from app.agents import runner

EHR = (
    "患者男性，58岁，主诉：多饮多尿伴体重下降3月。"
    "现病史：患者3月前无明显诱因出现多饮、多尿，伴体重下降约5kg。"
    "既往高血压病史10年。"
    "初步诊断：2型糖尿病；高血压病3级。"
)


async def main():
    print("全真实流水线测试（NER + 检索 + LLM 均真实）...")
    events = []
    async for ev in runner.run_icd_pipeline(EHR):
        events.append(ev)
        et = ev.get("event")
        if et == "step":
            d = json.loads(ev["data"])
            print(f"  [{d['status']}] {d['node']}", flush=True)
        elif et == "entities":
            its = json.loads(ev["data"])["items"]
            print(f"  [entities] {len(its)} 个: {[i.get('raw') for i in its]}", flush=True)
        elif et == "card":
            print(f"  [card] {json.loads(ev['data'])['entity']}", flush=True)
        elif et == "candidate":
            d = json.loads(ev["data"])
            print(f"  [candidate] {d.get('code')} {d.get('name')} src={d.get('retrieval_source','-')}", flush=True)
        elif et == "rank":
            d = json.loads(ev["data"])
            print(f"  [rank] {d['stage']} -> {len(d['items'])} 条", flush=True)
        elif et == "token":
            print(json.loads(ev["data"])["text"], end="", flush=True)
        elif et == "final":
            print(f"\n  [final] {json.loads(ev['data'])}", flush=True)
        elif et == "error":
            print(f"\n  [error] {json.loads(ev['data'])}", flush=True)
            return

    logs_dir = BACKEND.parent / "logs"
    files = sorted(logs_dir.glob("pipeline_trace_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        print("\n未生成 trace 文件")
        return
    tp = files[-1]
    data = json.loads(tp.read_text(encoding="utf-8"))
    print(f"\ntrace 文件: {tp}")
    print(f"文件大小: {tp.stat().st_size} 字节")
    for s in data["流水线步骤"]:
        print(f"  - {s['步骤']} | {s['状态']} | {s['耗时秒']}s")
    print(f"总耗时: {data['总耗时秒']}s")
    print(f"最终编码: {[c['code'] for c in data['最终输出']['ICD编码']]}")
    print(f"\ntrace 已保留在: {tp}")


if __name__ == "__main__":
    asyncio.run(main())