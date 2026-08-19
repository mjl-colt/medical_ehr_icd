#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量处理 EHR 数据并生成评估报告。

从 data/ehr.json 读取测试数据，对每条 EHR 运行完整的 ICD 编码流水线，
输出包含总体统计和详细 trace 的评估报告。
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# 添加项目路径
BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from app.agents.runner import run_icd_pipeline
from app.core.logger import get_logger

logger = get_logger("batch_process")


def normalize_icd_codes(codes: str | List[str]) -> List[str]:
    """标准化 ICD 编码字符串为列表形式。
    
    支持格式：
    - "编码1##编码2##编码3"
    - 已经是列表的情况
    """
    if isinstance(codes, list):
        return [str(c).strip() for c in codes if str(c).strip()]
    
    if isinstance(codes, str):
        # 使用 ## 分隔
        parts = codes.split("##")
        return [p.strip() for p in parts if p.strip()]
    
    return []


def extract_final_codes_from_trace(trace: List[Dict[str, Any]]) -> List[str]:
    """从 trace 中提取最终的 ICD 编码列表。"""
    for ev in reversed(trace):
        if ev.get("event") == "final":
            try:
                codes_data = json.loads(ev.get("data", "{}")).get("codes", [])
                return [str(c.get("code", "")).strip() for c in codes_data if c.get("code")]
            except json.JSONDecodeError:
                return []
    return []


def calculate_accuracy(predicted: List[str], ground_truth: List[str]) -> Dict[str, Any]:
    """计算预测准确度指标。
    
    返回：
    - correct: 正确预测的编码数量
    - total_predicted: 预测的总编码数量
    - total_truth: 标准答案的总编码数量
    - precision: 精确率
    - recall: 召回率
    - f1: F1分数
    - is_exact_match: 是否完全匹配
    """
    pred_set = set(predicted)
    truth_set = set(ground_truth)
    
    correct = len(pred_set & truth_set)
    total_pred = len(pred_set)
    total_truth = len(truth_set)
    
    precision = correct / total_pred if total_pred > 0 else 0.0
    recall = correct / total_truth if total_truth > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    is_exact = pred_set == truth_set
    
    return {
        "correct": correct,
        "total_predicted": total_pred,
        "total_truth": total_truth,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "is_exact_match": is_exact,
    }


async def process_single_ehr(
    index: int,
    ehr_text: str,
    ground_truth: str,
) -> Dict[str, Any]:
    """处理单条 EHR 记录。
    
    参数：
    - index: 记录索引（从1开始）
    - ehr_text: EHR 文本
    - ground_truth: 标准答案
    
    返回：包含处理结果和 trace 的字典
    """
    logger.info(f"处理第 {index} 条 EHR（共计）...")
    
    start_time = time.perf_counter()
    trace: List[Dict[str, Any]] = []
    error_msg = ""
    
    try:
        async for chunk in run_icd_pipeline(ehr_text):
            trace.append(chunk)
    except Exception as exc:
        error_msg = str(exc)
        logger.exception(f"第 {index} 条 EHR 处理失败: {exc}")
    
    elapsed = time.perf_counter() - start_time
    
    # 提取预测结果
    predicted_codes = extract_final_codes_from_trace(trace)
    truth_codes = normalize_icd_codes(ground_truth)
    
    # 计算准确度
    accuracy = calculate_accuracy(predicted_codes, truth_codes)
    
    result = {
        "index": index,
        "ehr_text": ehr_text[:200] + "..." if len(ehr_text) > 200 else ehr_text,
        "ground_truth": truth_codes,
        "predicted": predicted_codes,
        "accuracy": accuracy,
        "duration_seconds": round(elapsed, 3),
        "trace": trace,
    }
    
    if error_msg:
        result["error"] = error_msg
    
    logger.info(
        f"第 {index} 条完成 | 耗时: {elapsed:.2f}s | "
        f"F1: {accuracy['f1']:.2%} | "
        f"预测: {len(predicted_codes)} | 真实: {len(truth_codes)}"
    )
    
    return result


async def batch_process(data_file: Path, output_file: Path) -> None:
    """批量处理所有 EHR 数据。
    
    参数：
    - data_file: 输入的 ehr.json 文件路径
    - output_file: 输出的结果 JSON 文件路径
    """
    logger.info(f"开始批量处理: {data_file}")
    
    # 读取数据
    try:
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        logger.error(f"读取数据文件失败: {exc}")
        raise
    
    if not isinstance(data, list):
        raise ValueError(f"数据文件格式错误，应为 JSON 数组，实际为: {type(data)}")
    
    total_count = len(data)
    logger.info(f"共加载 {total_count} 条 EHR 记录")
    
    # 批量处理
    overall_start = time.perf_counter()
    results: List[Dict[str, Any]] = []
    
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            logger.warning(f"第 {idx} 条数据格式错误，跳过")
            continue
        
        ehr_text = item.get("text", "")
        ground_truth = item.get("normalized_result", "")
        
        if not ehr_text:
            logger.warning(f"第 {idx} 条数据缺少 text 字段，跳过")
            continue
        
        result = await process_single_ehr(idx, ehr_text, ground_truth)
        results.append(result)
    
    overall_elapsed = time.perf_counter() - overall_start
    
    # 计算总体统计
    processed_count = len(results)
    success_count = sum(1 for r in results if "error" not in r)
    error_count = processed_count - success_count
    
    exact_match_count = sum(1 for r in results if r["accuracy"]["is_exact_match"])
    
    avg_precision = sum(r["accuracy"]["precision"] for r in results) / processed_count if processed_count > 0 else 0.0
    avg_recall = sum(r["accuracy"]["recall"] for r in results) / processed_count if processed_count > 0 else 0.0
    avg_f1 = sum(r["accuracy"]["f1"] for r in results) / processed_count if processed_count > 0 else 0.0
    avg_duration = sum(r["duration_seconds"] for r in results) / processed_count if processed_count > 0 else 0.0
    
    total_correct = sum(r["accuracy"]["correct"] for r in results)
    total_predicted = sum(r["accuracy"]["total_predicted"] for r in results)
    total_truth = sum(r["accuracy"]["total_truth"] for r in results)
    
    overall_precision = total_correct / total_predicted if total_predicted > 0 else 0.0
    overall_recall = total_correct / total_truth if total_truth > 0 else 0.0
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0.0
    
    summary = {
        "总记录数": total_count,
        "处理记录数": processed_count,
        "成功数": success_count,
        "失败数": error_count,
        "完全匹配数": exact_match_count,
        "完全匹配率": round(exact_match_count / processed_count, 4) if processed_count > 0 else 0.0,
        "平均精确率": round(avg_precision, 4),
        "平均召回率": round(avg_recall, 4),
        "平均F1分数": round(avg_f1, 4),
        "总体精确率": round(overall_precision, 4),
        "总体召回率": round(overall_recall, 4),
        "总体F1分数": round(overall_f1, 4),
        "总耗时秒": round(overall_elapsed, 3),
        "平均每条耗时秒": round(avg_duration, 3),
    }
    
    # 构建输出
    output = {
        "摘要": summary,
        "详细结果": results,
    }
    
    # 写入输出文件
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        logger.info(f"结果已保存至: {output_file}")
    except Exception as exc:
        logger.error(f"保存结果文件失败: {exc}")
        raise
    
    # 打印摘要
    print("\n" + "=" * 80)
    print("批量处理完成！")
    print("=" * 80)
    print(f"\n【总体统计】")
    print(f"  总记录数: {summary['总记录数']}")
    print(f"  处理记录数: {summary['处理记录数']}")
    print(f"  成功数: {summary['成功数']}")
    print(f"  失败数: {summary['失败数']}")
    print(f"\n【准确度指标】")
    print(f"  完全匹配数: {summary['完全匹配数']}")
    print(f"  完全匹配率: {summary['完全匹配率']:.2%}")
    print(f"  平均精确率: {summary['平均精确率']:.2%}")
    print(f"  平均召回率: {summary['平均召回率']:.2%}")
    print(f"  平均F1分数: {summary['平均F1分数']:.2%}")
    print(f"  总体精确率: {summary['总体精确率']:.2%}")
    print(f"  总体召回率: {summary['总体召回率']:.2%}")
    print(f"  总体F1分数: {summary['总体F1分数']:.2%}")
    print(f"\n【性能指标】")
    print(f"  总耗时: {summary['总耗时秒']:.2f} 秒")
    print(f"  平均每条耗时: {summary['平均每条耗时秒']:.2f} 秒")
    print(f"\n详细结果已保存至: {output_file}")
    print("=" * 80)


async def main() -> None:
    """主函数。"""
    import argparse
    
    parser = argparse.ArgumentParser(description="批量处理 EHR 数据并生成评估报告")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="限制处理的记录数量（用于测试），默认处理全部"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出文件路径，默认为 batch_results.json"
    )
    
    args = parser.parse_args()
    
    # 确定文件路径
    data_file = BACKEND.parent / "data" / "ehr.json"
    output_file = Path(args.output) if args.output else BACKEND.parent / "batch_results.json"
    
    if not data_file.exists():
        logger.error(f"数据文件不存在: {data_file}")
        print(f"错误: 数据文件不存在: {data_file}")
        sys.exit(1)
    
    # 读取数据
    try:
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        logger.error(f"读取数据文件失败: {exc}")
        print(f"错误: 读取数据文件失败: {exc}")
        sys.exit(1)
    
    # 如果指定了 limit，只处理前 N 条
    if args.limit is not None and args.limit > 0:
        original_count = len(data)
        data = data[:args.limit]
        print(f"测试模式：只处理前 {len(data)} 条记录（共 {original_count} 条）\n")
    
    # 临时保存修改后的数据
    temp_data_file = BACKEND / "temp_ehr_data.json"
    try:
        with open(temp_data_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.error(f"创建临时数据文件失败: {exc}")
        print(f"错误: 创建临时数据文件失败: {exc}")
        sys.exit(1)
    
    try:
        await batch_process(temp_data_file, output_file)
    except KeyboardInterrupt:
        logger.info("用户中断批量处理")
        print("\n\n批量处理已被用户中断")
        sys.exit(130)
    except Exception as exc:
        logger.exception(f"批量处理失败: {exc}")
        print(f"\n\n批量处理失败: {exc}")
        sys.exit(1)
    finally:
        # 清理临时文件
        if temp_data_file.exists():
            temp_data_file.unlink()


if __name__ == "__main__":
    asyncio.run(main())
