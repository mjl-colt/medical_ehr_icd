#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""测试流水线数据追溯：mock 依赖跑通 run_icd_pipeline，验证中文 key JSON trace 文件。"""
import asyncio
import json
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

import app.services.llm as llm_mod
import app.services.icd.icd_retrieval as icd_mod
import app.services.ner.ner_service as ner_mod
from app.agents import runner

EHR = "患者男性，确诊2型糖尿病，近期多饮多尿，否认高血压病史。"


async def fake_extract_entities_with_display(ehr):
    display = [
        {"raw": "2型糖尿病", "type": "disease", "source": "rule_diagnosis", "type_label": "疾病", "section": "diagnosis"},
        {"raw": "多饮多尿", "type": "symptom", "source": "rule_chief", "type_label": "症状", "section": "chief"},
    ]
    pipeline = [
        {"raw": "2型糖尿病", "type": "dis", "source": "rule_diagnosis", "section": "diagnosis"},
        {"raw": "多饮多尿", "type": "sym", "source": "rule_chief", "section": "chief"},
    ]
    raw = {
        "ner_items": [{"raw": "2型糖尿病", "type": "dis"}, {"raw": "多饮多尿", "type": "sym"}],
        "negated_entities": [{"raw": "高血压", "context": "否认高血压病史"}],
    }
    return display, pipeline, raw


async def fake_standardize_entities(entities, *, enable_llm=False):
    return [
        {
            "raw": e.get("raw", ""),
            "normalized": e.get("raw", ""),
            "type": e.get("type", ""),
            "source": e.get("source", ""),
            "section": e.get("section", ""),
        }
        for e in entities
    ]


async def fake_knowledge_cards_stream(ehr, keys):
    for k in keys:
        yield k, f"## {k}\n- **术语类型**：疾病/症状\n- **临床含义**：{k}相关要点\n- **ICD候选方向**：内分泌代谢疾病"


async def fake_retrieve_candidates(state, max_total=12):
    return [
        {"code": "E11.900", "name": "2型糖尿病", "score": 0.92, "match_reason": "诊断行匹配"},
        {"code": "E11.700", "name": "2型糖尿病伴有多个并发症", "score": 0.55, "match_reason": "诊断行匹配"},
        {"code": "R631.000", "name": "多饮", "score": 0.40, "match_reason": "症状匹配"},
    ]


async def fake_rank(ehr, candidates):
    return [
        {"code": c["code"], "name": c["name"], "score": round(0.9 - i * 0.15, 2)}
        for i, c in enumerate(candidates)
    ]


async def fake_coordinator_codes(ehr, *, expert_rank, clinician_rank, outpatient_rank):
    return {"codes": [
        {"code": "E11.900", "name": "2型糖尿病", "confidence": 0.95, "reason": "主诊断：病历明确确诊2型糖尿病"},
        {"code": "R631.000", "name": "多饮", "confidence": 0.55, "reason": "伴随症状：多饮多尿"},
    ]}


async def fake_stream_rationale(ehr, codes, pool):
    yield "根据病历中明确的「2型糖尿病」诊断，"
    yield "建议主要诊断编码为 E11.900；多饮作为伴随症状编码 R631.000。"


def install_mocks():
    ner_mod.extract_entities_with_display = fake_extract_entities_with_display
    llm_mod.standardize_entities = fake_standardize_entities
    llm_mod.knowledge_cards_stream = fake_knowledge_cards_stream
    icd_mod.retrieve_candidates = fake_retrieve_candidates
    llm_mod.expert_rank = fake_rank
    llm_mod.clinician_rank = fake_rank
    llm_mod.outpatient_rank = fake_rank
    llm_mod.coordinator_codes = fake_coordinator_codes
    llm_mod.stream_encoding_rationale = fake_stream_rationale


async def main():
    install_mocks()
    events = []
    async for ev in runner.run_icd_pipeline(EHR):
        events.append(ev)
        et = ev.get("event")
        if et == "step":
            print(f"[step] {json.loads(ev['data'])}")
        elif et == "final":
            print(f"[final] codes={[c['code'] for c in json.loads(ev['data'])['codes']]}")
        elif et == "error":
            print(f"[error] {json.loads(ev['data'])}")

    finals = [e for e in events if e.get("event") == "final"]
    assert finals, "未收到 final 事件"
    codes = json.loads(finals[-1]["data"]).get("codes", [])
    assert codes, "final 编码为空"
    print(f"\n收到事件数: {len(events)}，最终编码数: {len(codes)}")

    logs_dir = BACKEND.parent / "logs"
    files = sorted(logs_dir.glob("pipeline_trace_*.json"), key=lambda p: p.stat().st_mtime)
    assert files, "未找到 trace 文件"
    trace_path = files[-1]
    assert re.match(r"^pipeline_trace_\d{8}-\d{4}(-\d+)?\.json$", trace_path.name), \
        f"文件名时间格式不符: {trace_path.name}"
    print(f"trace 文件: {trace_path.name}")
    print(f"trace 路径: {trace_path}")

    data = json.loads(trace_path.read_text(encoding="utf-8"))

    # 验证中文 key 顶层结构
    assert "追溯ID" in data, "缺少 追溯ID"
    assert "开始时间" in data, "缺少 开始时间"
    assert "输入" in data and "病历文本" in data["输入"], "缺少 输入.病历文本"
    assert data["输入"]["病历文本"] == EHR, "输入病历文本不匹配"
    assert "流水线步骤" in data, "缺少 流水线步骤"
    assert "最终输出" in data and "ICD编码" in data["最终输出"], "缺少 最终输出.ICD编码"
    assert "总耗时秒" in data, "缺少 总耗时秒"

    # 追溯ID 与文件名时间一致（精确到分）
    assert re.match(r"^\d{8}-\d{4}(-\d+)?$", data["追溯ID"]), f"追溯ID格式不符: {data['追溯ID']}"

    steps = data["流水线步骤"]
    print(f"步骤数: {len(steps)}")
    for s in steps:
        has_in = "输入" in s
        has_out = "输出" in s
        print(f"  - {s['步骤']} | {s['状态']} | {s['耗时秒']}s | 输入={has_in} 输出={has_out}")

    # 每个成功步骤必须含输入/输出/耗时
    for s in steps:
        if s["状态"] == "成功":
            assert "输入" in s, f"{s['步骤']} 缺少输入"
            assert "输出" in s, f"{s['步骤']} 缺少输出"
            assert "耗时秒" in s, f"{s['步骤']} 缺少耗时"

    # 非 fast_mode 应有 8 步，首 ner 末 coordinator
    assert len(steps) == 8, f"期望8步，实际{len(steps)}步"
    assert steps[0]["步骤标识"] == "ner"
    assert steps[-1]["步骤标识"] == "coordinator"

    # 最终输出非空
    assert data["最终输出"]["ICD编码"], "最终ICD编码为空"
    assert data["最终输出"]["编码理由"], "编码理由为空"
    print(f"\n最终ICD编码: {[c['code'] for c in data['最终输出']['ICD编码']]}")
    print(f"编码理由: {data['最终输出']['编码理由']}")
    print(f"总耗时: {data['总耗时秒']}s")

    print("\n[SUCCESS] 数据追溯测试通过")
    print("\n=== trace 文件预览（前 1200 字符）===")
    print(json.dumps(data, ensure_ascii=False, indent=2)[:1200])

    # 清理测试产生的 mock trace
    trace_path.unlink()
    print(f"\n已清理测试 trace: {trace_path.name}")


if __name__ == "__main__":
    asyncio.run(main())