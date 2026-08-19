#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跑全流程 ICD 流水线，导出 trace 明细 + 汇总指标到单个 xlsx（两个 sheet）。

一条样本 = 一行明细，覆盖：NER -> 标准化 -> KCR -> 检索 -> 专家/临床/门诊排序 -> 协调员最终码。

复用项目现成组件，不重发明算法：
- 流水线节点：app.agents.nodes 的 ner_step / standardize_step / kcr_step / retrieve_step /
  expert_step / clinician_step / outpatient_step / coordinator_step
- trace_id 格式：app.services.pipeline_trace.next_trace_id
- 名称级匹配口径：对齐 scripts/evaluate_icd_recall_until_retrieval.py 的
  candidate_matches_gold / norm_text / name_to_codes（名称等值 / 子串包含 / code 反查）
- 召回与全部找全口径：对齐 app.services.ablation_metrics 的 macro_recall / exact_set_match

用法：
    python scripts/build_trace_report.py
    python scripts/build_trace_report.py --input scripts/2号数据来源150条.json --output scripts/trace_report.xlsx
    python scripts/build_trace_report.py --limit 3        # 先跑 3 条试运行

前置条件：backend/.env 已配置 OPENAI_API_KEY 与检索相关配置（与正常流水线一致）。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
DEFAULT_INPUT = ROOT / "scripts" / "2号数据来源150条.json"   # 替换输入的数据集
DEFAULT_OUTPUT = ROOT / "scripts" / "trace_report.xlsx"     # 替换输出的文件名或文件地址

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
# 让 pydantic-settings 读 backend/.env（与 evaluate_icd_recall_until_retrieval.py 一致）
os.chdir(BACKEND)

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from app.agents import nodes  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.services import icd_catalog  # noqa: E402
from app.services.pipeline_trace import next_trace_id  # noqa: E402


# ------------------------------------------------------------------ 列定义
COLUMNS = [
    "序号", "trace_id", "病历原文(EHR)", "标准答案", "标准答案数",
    "NER阶段(实体)", "标准化阶段", "实体召回率", "KCR知识卡",
    "候选召回", "候选召回率", "候选数",
    "专家排序", "临床排序", "门诊排序",
    "最终输出", "最终码数", "最终召回率", "最终精确率",
    "缺失标准答案", "多余码",
    "NER耗时(秒)", "检索耗时(秒)", "排序耗时(秒)", "总耗时(秒)",
    "分析结论",
]
LONG_COLS = {
    "病历原文(EHR)", "标准答案", "NER阶段(实体)", "标准化阶段", "KCR知识卡",
    "候选召回", "专家排序", "临床排序", "门诊排序", "最终输出",
    "缺失标准答案", "多余码", "分析结论",
}


def col_width(h: str) -> float:
    if h in LONG_COLS:
        return 42
    if "召回率" in h or "精确率" in h:
        return 11
    if "耗时" in h:
        return 12
    if h in {"序号", "候选数", "最终码数", "标准答案数"}:
        return 10
    return 16


# ------------------------------------------------- 名称级匹配（对齐现有口径）
def norm_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    text = text.strip("\"'“”‘’")
    return re.sub(r"\s+", "", text)


def split_gold_terms(value: Any) -> list[str]:
    text = str(value or "").strip().strip("\"'“”‘’")
    if not text:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[#;；,，、|]+", text):
        t = part.strip()
        if t and t not in seen:
            seen.add(t)
            terms.append(t)
    return terms


def build_name_to_codes() -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for row in icd_catalog.active_rows():
        name_key = norm_text(row.get("name"))
        code = str(row.get("code") or "").strip()
        if name_key and code:
            mapping.setdefault(name_key, set()).add(code)
    return mapping


def matches_gold(item: dict[str, Any], gold: str, name_to_codes: dict[str, set[str]]) -> bool:
    """对齐 candidate_matches_gold：code 反查 / 名称等值 / 子串包含。"""
    gold_key = norm_text(gold)
    if not gold_key:
        return False
    code = str(item.get("code") or "").strip()
    if code and code in name_to_codes.get(gold_key, set()):
        return True
    name_key = norm_text(item.get("name") or item.get("normalized") or item.get("raw") or "")
    if not name_key:
        return False
    if name_key == gold_key:
        return True
    return gold_key in name_key or name_key in gold_key


def recall_of(items: list[dict[str, Any]], gold_terms: list[str],
              name_to_codes: dict[str, set[str]]) -> tuple[float, list[str], list[str]]:
    """返回 (recall, 命中的gold, 未命中的gold)。"""
    if not gold_terms:
        return 0.0, [], []
    matched, missed = [], []
    for gold in gold_terms:
        if any(matches_gold(it, gold, name_to_codes) for it in items):
            matched.append(gold)
        else:
            missed.append(gold)
    return len(matched) / len(gold_terms), matched, missed


def extra_codes(final_codes: list[dict[str, Any]], gold_terms: list[str],
                name_to_codes: dict[str, set[str]]) -> list[str]:
    extras: list[str] = []
    for fc in final_codes:
        if not any(matches_gold(fc, gold, name_to_codes) for gold in gold_terms):
            extras.append(f"{fc.get('code') or ''} {fc.get('name') or ''}".strip())
    return extras


# ----------------------------------------------------------- 渲染辅助
def fmt_entities(items: list[dict[str, Any]], max_n: int = 8) -> str:
    out = []
    for it in (items or [])[:max_n]:
        name = it.get("normalized") or it.get("raw") or ""
        t = it.get("type")
        out.append(f"{name}({t})" if t else str(name))
    if len(items or []) > max_n:
        out.append(f"…+{len(items) - max_n}")
    return "; ".join(out)


def fmt_candidates(items: list[dict[str, Any]], max_n: int = 6) -> str:
    out = []
    for it in (items or [])[:max_n]:
        out.append(f"{it.get('code') or ''} {it.get('name') or ''}".strip())
    if len(items or []) > max_n:
        out.append(f"…+{len(items) - max_n}")
    return "; ".join(out)


def fmt_rank(items: list[dict[str, Any]], max_n: int = 6) -> str:
    out = []
    for it in (items or [])[:max_n]:
        code = it.get("code") or it.get("name") or ""
        score = it.get("score") or it.get("confidence")
        s = f"{score:.2f}" if isinstance(score, (int, float)) else ""
        out.append(f"{code}({s})" if s else str(code))
    if len(items or []) > max_n:
        out.append(f"…+{len(items) - max_n}")
    return "; ".join(out)


def fmt_final(items: list[dict[str, Any]]) -> str:
    out = []
    for it in items or []:
        conf = it.get("confidence")
        c = f"{conf:.2f}" if isinstance(conf, (int, float)) else ""
        out.append(f"{it.get('code') or ''} {it.get('name') or ''}({c})".strip())
    return "; ".join(out)


def fmt_cards(cards: Any, max_n: int = 6) -> str:
    if isinstance(cards, dict):
        keys = list(cards.keys())[:max_n]
        tail = f" …+{len(cards) - max_n}" if len(cards) > max_n else ""
        return "; ".join(keys) + tail
    return str(cards or "")


def analyze(e_recall: float, c_recall: float, f_recall: float,
            e_missed: list[str], c_missed: list[str], f_missed: list[str]) -> str:
    if f_recall >= 1.0:
        return "全部命中"
    parts: list[str] = []
    if e_missed:
        parts.append(f"NER未覆盖({'、'.join(e_missed)})")
    if c_missed:
        parts.append(f"检索未召回({'、'.join(c_missed)})")
    c_set = set(c_missed)
    rank_lost = [g for g in f_missed if g not in c_set]
    if rank_lost:
        parts.append(f"排序丢弃({'、'.join(rank_lost)})")
    return "；".join(parts) if parts else "最终缺失"


# ----------------------------------------------------------- 跑单条样本
async def run_one(text: str) -> tuple[dict[str, Any], dict[str, float]]:
    state: dict[str, Any] = {"ehr_text": text}
    timings: dict[str, float] = {}

    def ms(t0: float) -> float:
        return round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    state.update(await nodes.ner_step(state))
    timings["ner_ms"] = ms(t0)

    t0 = time.perf_counter()
    state.update(await nodes.standardize_step(state))
    timings["standardize_ms"] = ms(t0)

    t0 = time.perf_counter()
    state.update(await nodes.kcr_step(state))
    timings["kcr_ms"] = ms(t0)

    t0 = time.perf_counter()
    state.update(await nodes.retrieve_step(state))
    timings["retrieve_ms"] = ms(t0)

    t0 = time.perf_counter()
    state.update(await nodes.expert_step(state))
    state.update(await nodes.clinician_step(state))
    state.update(await nodes.outpatient_step(state))
    timings["rank_ms"] = ms(t0)

    t0 = time.perf_counter()
    state.update(await nodes.coordinator_step(state, fast_mode=False))
    timings["coordinator_ms"] = ms(t0)

    return state, timings


def build_row(idx: int, record: dict[str, Any], state: dict[str, Any],
              timings: dict[str, float], name_to_codes: dict[str, set[str]]) -> dict[str, Any]:
    text = str(record.get("text") or "")
    gold_terms = split_gold_terms(record.get("normalized_result") or "")
    trace_id, _day = next_trace_id()

    entities = state.get("entities") or []
    standardized = state.get("standardized_entities") or state.get("normalized") or []
    cards = state.get("knowledge_cards") or {}
    candidates = state.get("candidates") or []
    expert_rank = state.get("expert_rank") or []
    clinician_rank = state.get("clinician_rank") or []
    outpatient_rank = state.get("outpatient_rank") or []
    final_codes = state.get("final_codes") or []

    entity_items = [{"name": e.get("normalized") or e.get("raw"), "code": e.get("code")}
                    for e in (standardized or entities)]
    e_recall, _em, e_missed = recall_of(entity_items, gold_terms, name_to_codes)
    c_recall, _cm, c_missed = recall_of(candidates, gold_terms, name_to_codes)
    f_recall, _fm, f_missed = recall_of(final_codes, gold_terms, name_to_codes)
    f_precision = (len(_fm) / len(final_codes)) if final_codes else 0.0
    extras = extra_codes(final_codes, gold_terms, name_to_codes)

    total_ms = sum(timings.values())
    conclusion = analyze(e_recall, c_recall, f_recall, e_missed, c_missed, f_missed)

    return {
        "序号": idx,
        "trace_id": trace_id,
        "病历原文(EHR)": text,
        "标准答案": record.get("normalized_result") or "",
        "标准答案数": len(gold_terms),
        "NER阶段(实体)": fmt_entities(entities),
        "标准化阶段": fmt_entities(standardized),
        "实体召回率": round(e_recall, 4),
        "KCR知识卡": fmt_cards(cards),
        "候选召回": fmt_candidates(candidates),
        "候选召回率": round(c_recall, 4),
        "候选数": len(candidates),
        "专家排序": fmt_rank(expert_rank),
        "临床排序": fmt_rank(clinician_rank),
        "门诊排序": fmt_rank(outpatient_rank),
        "最终输出": fmt_final(final_codes),
        "最终码数": len(final_codes),
        "最终召回率": round(f_recall, 4),
        "最终精确率": round(f_precision, 4),
        "缺失标准答案": "、".join(f_missed),
        "多余码": "、".join(extras),
        "NER耗时(秒)": round(timings.get("ner_ms", 0) / 1000, 3),
        "检索耗时(秒)": round(timings.get("retrieve_ms", 0) / 1000, 3),
        "排序耗时(秒)": round((timings.get("rank_ms", 0) + timings.get("coordinator_ms", 0)) / 1000, 3),
        "总耗时(秒)": round(total_ms / 1000, 3),
        "分析结论": conclusion,
    }


def failure_row(idx: int, record: dict[str, Any], exc: Exception) -> dict[str, Any]:
    trace_id, _day = next_trace_id()
    row = dict.fromkeys(COLUMNS, "")
    row["序号"] = idx
    row["trace_id"] = trace_id
    row["病历原文(EHR)"] = str(record.get("text") or "")
    row["标准答案"] = str(record.get("normalized_result") or "")
    row["分析结论"] = f"运行失败: {type(exc).__name__}: {exc}"
    return row


# ----------------------------------------------------------- 汇总指标
def build_summary(rows: list[dict[str, Any]], settings: Any) -> list[tuple[str, Any]]:
    n = len(rows)
    if not n:
        return [("样本数", 0)]

    done = [r for r in rows if isinstance(r.get("最终召回率"), (int, float)) and r["分析结论"] != "" and not str(r["分析结论"]).startswith("运行失败")]
    dn = len(done) or n

    def avg(key: str, base: int = dn) -> float:
        vals = [r[key] for r in done if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    def full_rate(key: str) -> float:
        cnt = sum(1 for r in done if isinstance(r.get(key), (int, float)) and r[key] >= 1.0)
        return round(cnt / len(done), 4) if done else 0.0

    err = [r for r in done if r.get("最终召回率", 0) < 1.0]
    total_gold = sum(r.get("标准答案数", 0) for r in done)
    avg_extra = round(sum(len(r["多余码"].split("、")) if r.get("多余码") else 0 for r in done) / dn, 2)

    return [
        ("检索模式", getattr(settings, "icd_retrieval_mode_effective", getattr(settings, "icd_retrieval_mode", "unknown"))),
        ("样本数", n),
        ("成功样本数", dn),
        ("评估目标数(标准答案总条数)", total_gold),
        ("实体平均召回", avg("实体召回率")),
        ("候选平均召回", avg("候选召回率")),
        ("最终平均召回", avg("最终召回率")),
        ("最终平均精确率", avg("最终精确率")),
        ("候选全部找全率", full_rate("候选召回率")),
        ("最终全部找全率", full_rate("最终召回率")),
        ("错误样本数(最终召回<1)", len(err)),
        ("错误样本率", round(len(err) / dn, 4) if dn else 0.0),
        ("平均最终码数", round(sum(r.get("最终码数", 0) for r in done) / dn, 2)),
        ("平均多余码数", avg_extra),
        ("平均耗时(秒/条)", avg("总耗时(秒)")),
        ("平均NER耗时(秒)", avg("NER耗时(秒)")),
        ("平均检索耗时(秒)", avg("检索耗时(秒)")),
        ("平均排序耗时(秒)", avg("排序耗时(秒)")),
    ]


# ----------------------------------------------------------- 写 xlsx
def write_xlsx(path: Path, rows: list[dict[str, Any]], summary: list[tuple[str, Any]]) -> None:
    wb = Workbook()

    header_fill = PatternFill("solid", fgColor="4472C4")
    header_font = Font(bold=True, color="FFFFFF", size=10)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    top_wrap = Alignment(horizontal="left", vertical="top", wrap_text=True)
    top = Alignment(horizontal="left", vertical="top")
    mid = Alignment(horizontal="center", vertical="center")
    thin = Side(style="thin", color="D9D9D9")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    err_fill = PatternFill("solid", fgColor="FFC7CE")
    err_font = Font(color="9C0006", size=10)
    ok_fill = PatternFill("solid", fgColor="E2EFDA")

    # ---- 明细 ----
    ws = wb.active
    ws.title = "明细"
    headers = list(COLUMNS)
    ws.append(headers)
    for r in rows:
        ws.append([r.get(h, "") for h in headers])

    percent_idx = {i for i, h in enumerate(headers) if "召回率" in h or "精确率" in h}
    sec_idx = {i for i, h in enumerate(headers) if "耗时" in h}
    long_idx = {i for i, h in enumerate(headers) if h in LONG_COLS}

    for ci in range(len(headers)):
        c = ws.cell(1, ci + 1)
        c.fill = header_fill
        c.font = header_font
        c.alignment = center
        c.border = border

    for ri, r in enumerate(rows, start=2):
        f_recall = r.get("最终召回率")
        is_err = isinstance(f_recall, (int, float)) and f_recall < 1.0
        is_fail = str(r.get("分析结论", "")).startswith("运行失败")
        for ci, h in enumerate(headers):
            cell = ws.cell(ri, ci + 1)
            cell.border = border
            v = r.get(h, "")
            if ci in long_idx:
                cell.alignment = top_wrap
            elif ci in percent_idx or ci in sec_idx:
                cell.alignment = top
            else:
                cell.alignment = top if isinstance(v, str) and len(str(v)) > 12 else mid
            if ci in percent_idx and isinstance(v, (int, float)):
                cell.number_format = "0.00%"
            elif ci in sec_idx and isinstance(v, (int, float)):
                cell.number_format = "0.000"
            if is_fail and h == "分析结论":
                cell.fill = err_fill
                cell.font = err_font
            elif is_err and h in {"最终召回率", "分析结论", "缺失标准答案"}:
                cell.fill = err_fill
                cell.font = err_font
            elif (not is_err and not is_fail) and h == "最终召回率":
                cell.fill = ok_fill

    for ci, h in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(ci)].width = col_width(h)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "C2"  # 冻结 序号 + trace_id 列与表头

    # ---- 汇总 ----
    ws2 = wb.create_sheet("汇总")
    ws2.append(["指标", "值"])
    for name, val in summary:
        ws2.append([name, val])
    for ci in range(1, 3):
        c = ws2.cell(1, ci)
        c.fill = header_fill
        c.font = header_font
        c.alignment = center
        c.border = border
    for ri, (name, val) in enumerate(summary, start=2):
        is_pct = ("召回" in name or "找全" in name or "精确率" in name or name.endswith("率")) and isinstance(val, (int, float))
        is_sec = "耗时" in name and isinstance(val, (int, float))
        for ci in range(1, 3):
            cell = ws2.cell(ri, ci)
            cell.border = border
            cell.alignment = Alignment(horizontal="left" if ci == 1 else "center", vertical="center")
            if ci == 2:
                if is_pct:
                    cell.number_format = "0.00%"
                elif is_sec:
                    cell.number_format = "0.000"
        if "错误样本" in name and isinstance(val, (int, float)) and val > 0:
            ws2.cell(ri, 2).fill = err_fill
            ws2.cell(ri, 2).font = err_font
        if "全部找全" in name and isinstance(val, (int, float)):
            ws2.cell(ri, 2).fill = ok_fill
    ws2.column_dimensions["A"].width = 32
    ws2.column_dimensions["B"].width = 18
    ws2.freeze_panes = "A2"
    ws2.row_dimensions[1].height = 26

    wb.save(path)


# ----------------------------------------------------------- main
async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()  # 触发 backend/.env 加载
    name_to_codes = build_name_to_codes()
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if args.limit:
        records = records[: args.limit]

    rows: list[dict[str, Any]] = []
    total = len(records)
    for idx, rec in enumerate(records, start=1):
        try:
            state, timings = await run_one(str(rec.get("text") or ""))
            row = build_row(idx, rec, state, timings, name_to_codes)
        except Exception as exc:  # noqa: BLE001
            row = failure_row(idx, rec, exc)
        rows.append(row)
        print(f"[{idx}/{total}] trace_id={row.get('trace_id')} 召回={row.get('最终召回率')} 结论={row.get('分析结论')}", flush=True)

    summary = build_summary(rows, settings)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_xlsx(out, rows, summary)

    err_cnt = sum(1 for r in rows if isinstance(r.get("最终召回率"), (int, float)) and r.get("最终召回率", 1) < 1.0)
    print(f"\n完成：{out}")
    print(f"明细 {len(rows)} 行（表头1行+数据{len(rows)}行）；最终召回<1 的错误样本 {err_cnt} 条")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default=str(DEFAULT_INPUT))
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条（试运行）")
    return p


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())