#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""提取最新 trace 的可读视图。"""
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
p = sorted((BACKEND.parent / "logs").glob("pipeline_trace_*.json"), key=lambda x: x.stat().st_mtime)[-1]
d = json.loads(p.read_text(encoding="utf-8"))

print("文件:", p.name)
print("追溯ID:", d["追溯ID"], "| 开始时间:", d["开始时间"], "| 总耗时:", d["总耗时秒"], "s")
print("输入病历:", d["输入"]["病历文本"])
print("=" * 70)
for s in d["流水线步骤"]:
    print("\n【%s】 状态=%s 耗时=%ss" % (s["步骤"], s["状态"], s["耗时秒"]))
    if "输入" in s:
        print("  输入:", json.dumps(s["输入"], ensure_ascii=False)[:220])
    if "输出" in s:
        print("  输出:", json.dumps(s["输出"], ensure_ascii=False)[:340])
print("=" * 70)
print("最终输出:")
print(json.dumps(d["最终输出"], ensure_ascii=False, indent=2))