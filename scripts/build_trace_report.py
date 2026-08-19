#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跑真实全流程 ICD 流水线，导出 trace 明细 + 汇总指标到单个 xlsx（两个 sheet）。

以团队训练脚本为底（run_icd_pipeline + term_hit/norm 匹配口径），叠加：
- trace_id（读 logs/pipeline_trace_*.jsonl 里真实写出的 id）
- xlsx 两个 sheet（明细 + 汇总），带样式
- 明细列：NER/KCR/候选/专家/临床/门诊排序/最终输出/缺失/多余/各阶段耗时/分析结论

匹配口径与团队脚本完全一致（norm + term_hit 双向子串），保证结果可比。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
DEFAULT_INPUT = ROOT / "scripts" / "2号数据来源150条.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "trace_report.xlsx"

if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
os.chdir(BACKEND)  # 让 pydantic-settings 读 backend/.env（与团队脚本一致）

from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from app.agents.runner import run_icd_pipeline  # noqa: E402
from app.core.config import get_settings  # noqa: E402

# logs 目录（run_icd_pipeline 内部 PipelineTrace 写出真实 trace 的位置）
try:
    from app.services import pipeline_trace as _pt  # noqa: E402
    TRACE_DIR: Path = getattr(_pt, "_TRACE_DIR", BACKEND / "logs")
except Exception:  # noqa: BLE001
    TRACE_DIR = BACKEND / "logs"


# ------------------------------------------------------------------ 列定义
COLUMNS = [
    "序号", "trace_id", "病历原文(EHR)", "标准答案", "标准答案数",
    "NER阶段(实体)", "实体召回率", "KCR知识卡",
    "候选召回", "候选召回率", "候选数",
    "专家排序", "临床排序", "门诊排序",
    "最终输出", "最终码数", "最终召回率", "最终精确率",
    "缺失标准答案", "多余码",
    "NER耗时(秒)", "检索耗时(秒)", "排序耗时(秒)", "总耗时(秒)",
    "分析结论",
]
LONG_COLS = {
    "病历原文(EHR)", "标准答案", "NER阶段(实体)", "KCR知识卡",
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
    return 18


# ---------------------------- 团队脚本原口径（勿改，保可比）------------------
def split_terms(s: Any) -> list[str]:
    s = str(s or "").strip().strip('"')
    if not s:
        return []
    return list(dict.fromkeys(x.strip().strip('"') for x in s.split("##") if x.strip().strip('"')))


def norm(s: Any) -> str:
    return str(s or "").replace(" ", "").replace("，", ",").strip().lower()


def term_hit(gold: list[str], names: list[Any]) -> list[str]:
    names_n = [norm(x) for x in names if x]
    hit: list[str] = []
    for g in gold:
        gn = norm(g)
        if any(gn == n or gn in n or n in gn for n in names_n):
            hit.append(g)
    return hit


# ----------------------------------------------------------- 渲染辅助
def fmt_entities(items: list[dict[str, Any]], max_n: int = 8) -> str:
    out = []
    for it in (items or [])[:max_n]:
        name = it.get("raw") or it.get("normalized") or ""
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
    if not isinstance(cards, dict) or not cards:
        return ""
    keys = list(cards.keys())[:max_n]
    tail = f" …+{len(cards) - max_n}" if len(cards) > max_n else ""
    return "; ".join(keys) + tail


def analyze(r: dict[str, Any]) -> str:
    if r["final_recall"] >= 1.0:
        return "全部命中"
    gold = r["gold"]
    fs, cs, es = set(r["final_hit"]), set(r["candidate_hit"]), set(r["entity_hit"])
    parts: list[str] = []
    em = [g for g in gold if g not in es]
    if em:
        parts.append(f"NER未覆盖({'、'.join(em)})")
    cm = [g for g in gold if g not in cs]
    if cm:
        parts.append(f"检索未召回({'、'.join(cm)})")
    rl = [g for g in gold if g in cs and g not in fs]
    if rl:
        parts.append(f"排序丢弃({'、'.join(rl)})")
    return "；".join(parts) if parts else "最终缺失"


# ------------------------------------------------- 读真实 trace_id（logs）
def read_last_trace_id() -> str:
    try:
        files = list(TRACE_DIR.glob("pipeline_trace_*.jsonl"))
        if not files:
            return ""
        latest = max(files, key=lambda p: p.stat().st_mtime)
        last = ""
        with latest.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    last = line
        if last:
            return str(json.loads(last).get("trace_id") or "")
    except Exception:  # noqa: BLE001
        return ""
    return ""


# ----------------------------------------------------------- 跑单条样本
async def run_one(i: int, row: dict[str, Any], timeout: int = 900) -> dict[str, Any]:
    ehr = str(row.get("text") or "").strip()
    gold = split_terms(row.get("normalized_result"))

    result: dict[str, Any] = {
        "index": i,
        "gold": gold,
        "trace_id": "",
        "entities": [],
        "cards": {},
        "candidates": [],
        "rankings": {},
        "final_codes": [],
        "errors": [],
        "step_start": {},
        "step_dur": {},
        "elapsed_sec": 0.0,
    }

    started = time.time()
    ag = run_icd_pipeline(ehr)
    try:
        while True:
            try:
                ev = await asyncio.wait_for(ag.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                break

            kind = ev.get("event")
            try:
                payload = json.loads(ev.get("data") or "{}")
            except Exception:  # noqa: BLE001
                payload = {}

            if kind == "step":
                node = payload.get("node")
                status = payload.get("status")
                if status == "running":
                    result["step_start"][node] = time.time()
                elif status == "done" and node in result["step_start"]:
                    result["step_dur"][node] = round(time.time() - result["step_start"][node], 3)
            elif kind == "entities":
                result["entities"] = payload.get("items") or []
            elif kind == "card":
                result["cards"][payload.get("entity", "")] = payload.get("markdown", "")
            elif kind == "candidate":
                result["candidates"].append(payload)
            elif kind == "rank":
                result["rankings"][payload.get("stage", "")] = payload.get("items") or []
            elif kind == "final":
                result["final_codes"] = payload.get("codes") or []
            elif kind == "error":
                result["errors"].append(str(payload.get("message") or payload))
            elif kind == "done":
                break
    except asyncio.TimeoutError:
        result["errors"].append(f"timeout {timeout}s")
    except Exception as e:  # noqa: BLE001
        result["errors"].append(f"{type(e).__name__}: {e}")
    finally:
        await ag.aclose()

    result["elapsed_sec"] = round(time.time() - started, 1)
    result["trace_id"] = read_last_trace_id()

    # ---- 团队脚本原口径：名称级匹配（勿改）----
    entity_terms = [x.get("raw") or x.get("normalized") for x in result["entities"]]
    candidate_names = [x.get("name") for x in result["candidates"]]
    final_names = [x.get("name") for x in result["final_codes"]]

    result["entity_hit"] = term_hit(gold, entity_terms)
    result["candidate_hit"] = term_hit(gold, candidate_names)
    result["final_hit"] = term_hit(gold, final_names)

    gs, fs, cs, es = set(gold), set(result["final_hit"]), set(result["candidate_hit"]), set(result["entity_hit"])
    result["final_recall"] = len(fs) / len(gs) if gs else 0
    result["candidate_recall"] = len(cs) / len(gs) if gs else 0
    result["entity_recall"] = len(es) / len(gs) if gs else 0
    result["full_success"] = gs <= fs if gs else False
    result["candidate_success"] = gs <= cs if gs else False

    # ---- 追加字段 ----
    result["final_precision"] = (len(result["final_hit"]) / len(result["final_codes"])) if result["final_codes"] else 0
    extras = []
    for fc in result["final_codes"]:
        fn = fc.get("name")
        if fn and not term_hit(gold, [fn]):
            extras.append(f"{fc.get('code') or ''} {fn}".strip())
    result["extra_codes"] = extras
    sd = result["step_dur"]
    result["ner_sec"] = sd.get("ner_node", 0)
    result["retrieve_sec"] = sd.get("retrieve_node", 0)
    result["rank_sec"] = round(sum(sd.get(n, 0) for n in ("expert_node", "clinician_node", "outpatient_node", "coordinator_node")), 3)
    return result


def build_row(i: int, record: dict[str, Any], r: dict[str, Any]) -> dict[str, Any]:
    gold = r["gold"]
    missing = [g for g in gold if g not in set(r["final_hit"])]
    return {
        "序号": i,
        "trace_id": r.get("trace_id", ""),
        "病历原文(EHR)": str(record.get("text") or ""),
        "标准答案": record.get("normalized_result") or "",
        "标准答案数": len(gold),
        "NER阶段(实体)": fmt_entities(r["entities"]),
        "实体召回率": round(r["entity_recall"], 4),
        "KCR知识卡": fmt_cards(r["cards"]),
        "候选召回": fmt_candidates(r["candidates"]),
        "候选召回率": round(r["candidate_recall"], 4),
        "候选数": len(r["candidates"]),
        "专家排序": fmt_rank(r["rankings"].get("expert", [])),
        "临床排序": fmt_rank(r["rankings"].get("clinician", [])),
        "门诊排序": fmt_rank(r["rankings"].get("outpatient", [])),
        "最终输出": fmt_final(r["final_codes"]),
        "最终码数": len(r["final_codes"]),
        "最终召回率": round(r["final_recall"], 4),
        "最终精确率": round(r["final_precision"], 4),
        "缺失标准答案": "、".join(missing),
        "多余码": "、".join(r.get("extra_codes", [])),
        "NER耗时(秒)": r["ner_sec"],
        "检索耗时(秒)": r["retrieve_sec"],
        "排序耗时(秒)": r["rank_sec"],
        "总耗时(秒)": r["elapsed_sec"],
        "分析结论": analyze(r),
    }


def failure_row(i: int, record: dict[str, Any], r: dict[str, Any]) -> dict[str, Any]:
    row = dict.fromkeys(COLUMNS, "")
    row["序号"] = i
    row["trace_id"] = r.get("trace_id", "")
    row["病历原文(EHR)"] = str(record.get("text") or "")
    row["标准答案"] = record.get("normalized_result") or ""
    row["分析结论"] = "运行失败: " + "; ".join(r.get("errors") or ["未知错误"])
    return row


# ----------------------------------------------------------- 汇总指标
def build_summary(results: list[dict[str, Any]], settings: Any) -> list[tuple[str, Any]]:
    n = len(results)
    if not n:
        return [("样本数", 0)]
    err_recall = sum(1 for r in results if r["final_recall"] < 1.0)
    err_run = sum(1 for r in results if r["errors"])

    def avg(k: str) -> float:
        vals = [r[k] for r in results if isinstance(r.get(k), (int, float))]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return [
        ("检索模式", getattr(settings, "icd_retrieval_mode_effective", getattr(settings, "icd_retrieval_mode", "unknown"))),
        ("样本数", n),
        ("运行失败样本数", err_run),
        ("错误样本数(最终召回<1)", err_recall),
        ("错误样本率", round(err_recall / n, 4)),
        ("实体平均召回", avg("entity_recall")),
        ("候选平均召回", avg("candidate_recall")),
        ("最终平均召回", avg("final_recall")),
        ("最终平均精确率", avg("final_precision")),
        ("候选全部找全率", round(sum(1 for r in results if r["candidate_success"]) / n, 4)),
        ("最终全部找全率", round(sum(1 for r in results if r["full_success"]) / n, 4)),
        ("平均最终码数", round(sum(len(r["final_codes"]) for r in results) / n, 2)),
        ("平均多余码数", round(sum(len(r.get("extra_codes", [])) for r in results) / n, 2)),
        ("平均耗时(秒/条)", round(sum(r["elapsed_sec"] for r in results) / n, 2)),
        ("平均NER耗时(秒)", avg("ner_sec")),
        ("平均检索耗时(秒)", avg("retrieve_sec")),
        ("平均排序耗时(秒)", avg("rank_sec")),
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
        c.fill, c.font, c.alignment, c.border = header_fill, header_font, center, border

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
                cell.fill, cell.font = err_fill, err_font
            elif is_err and h in {"最终召回率", "分析结论", "缺失标准答案"}:
                cell.fill, cell.font = err_fill, err_font
            elif (not is_err and not is_fail) and h == "最终召回率":
                cell.fill = ok_fill

    for ci, h in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(ci)].width = col_width(h)
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "C2"

    # ---- 汇总 ----
    ws2 = wb.create_sheet("汇总")
    ws2.append(["指标", "值"])
    for name, val in summary:
        ws2.append([name, val])
    for ci in range(1, 3):
        c = ws2.cell(1, ci)
        c.fill, c.font, c.alignment, c.border = header_fill, header_font, center, border
    for ri, (name, val) in enumerate(summary, start=2):
        is_pct = (name.endswith("率") or "召回" in name or "找全" in name or "精确率" in name) and isinstance(val, (int, float))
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
            ws2.cell(ri, 2).fill, ws2.cell(ri, 2).font = err_fill, err_font
        if "全部找全" in name and isinstance(val, (int, float)):
            ws2.cell(ri, 2).fill = ok_fill
    ws2.column_dimensions["A"].width = 32
    ws2.column_dimensions["B"].width = 18
    ws2.freeze_panes = "A2"
    ws2.row_dimensions[1].height = 26

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


# ----------------------------------------------------------- main
async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    rows_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if args.limit:
        rows_data = rows_data[: args.limit]

    out_xlsx = Path(args.output)
    out_jsonl = out_xlsx.with_name(out_xlsx.stem + "_details.jsonl")
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    total = len(rows_data)
    with out_jsonl.open("w", encoding="utf-8") as jf:
        for i, row in enumerate(rows_data, 1):
            try:
                r = await run_one(i, row, timeout=args.timeout)
            except Exception as e:  # noqa: BLE001
                r = {"index": i, "gold": split_terms(row.get("normalized_result")), "trace_id": "",
                     "entities": [], "cards": {}, "candidates": [], "rankings": {}, "final_codes": [],
                     "errors": [f"{type(e).__name__}: {e}"], "elapsed_sec": 0.0,
                     "entity_recall": 0, "candidate_recall": 0, "final_recall": 0, "final_precision": 0,
                     "full_success": False, "candidate_success": False, "extra_codes": [],
                     "ner_sec": 0, "retrieve_sec": 0, "rank_sec": 0, "final_hit": [], "candidate_hit": [], "entity_hit": []}
            results.append(r)
            jf.write(json.dumps(r, ensure_ascii=False) + "\n")
            jf.flush()
            print(f"[{i}/{total}] trace_id={r.get('trace_id')} eR={r['entity_recall']:.3f} "
                  f"cR={r['candidate_recall']:.3f} fR={r['final_recall']:.3f} full={r['full_success']} "
                  f"err={len(r['errors'])} t={r['elapsed_sec']}s", flush=True)

    summary = build_summary(results, settings)
    rows = [build_row(r["index"], rec, r) if not r["errors"] else failure_row(r["index"], rec, r)
            for r, rec in zip(results, rows_data)]
    write_xlsx(out_xlsx, rows, summary)

    print("\n==== 汇总 ====")
    for name, val in summary:
        print(f"{name}: {val}")
    print(f"\n明细 {len(rows)} 行 -> {out_xlsx}")
    print(f"原始明细 -> {out_jsonl}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default=str(DEFAULT_INPUT))
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条（试运行）")
    p.add_argument("--timeout", type=int, default=900, help="单条超时秒数")
    return p


def main() -> int:
    return asyncio.run(main_async(build_parser().parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())