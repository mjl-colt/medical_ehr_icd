"""ICD 流水线数据追溯（每条 EHR 一个 JSON 文件，中文 key，逐步记录输入/输出/耗时）。

文件写入项目根目录下的 logs/，命名携带时间精确到分：
    pipeline_trace_YYYYMMDD-HHMM.json
同一分钟内多次运行时追加序号后缀避免覆盖。
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_LOGGER = logging.getLogger("pipeline_trace")
_WRITE_LOCK = threading.Lock()

# 流水线步骤中文标题
STEP_TITLES: Dict[str, str] = {
    "ner": "NER实体抽取",
    "standardize": "术语标准化",
    "kcr": "知识卡片生成",
    "retrieve": "ICD候选检索",
    "expert": "编码员精排",
    "clinician": "临床医生精排",
    "outpatient": "门诊医生精排",
    "coordinator": "协调员综合",
}


def _find_project_root() -> Path:
    """向上查找同时包含 backend/ 与 ner_rr/ 的目录作为项目根。"""
    p = Path(__file__).resolve().parent
    for _ in range(10):
        if (p / "backend").is_dir() and (p / "ner_rr").is_dir():
            return p
        if p.parent == p:
            break
        p = p.parent
    return Path(__file__).resolve().parents[4]


_TRACE_DIR = _find_project_root() / "logs"


def _trace_dir() -> Path:
    _TRACE_DIR.mkdir(parents=True, exist_ok=True)
    return _TRACE_DIR


@dataclass
class PipelineTrace:
    """单条 EHR 的流水线追溯记录。"""

    ehr: str
    trace_id: str = field(init=False)
    start_time: str = field(init=False)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    final_codes: List[Dict[str, Any]] = field(default_factory=list)
    final_rationale: str = ""
    _written: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        now = datetime.now()
        self.trace_id = now.strftime("%Y%m%d-%H%M")
        self.start_time = now.strftime("%Y-%m-%d %H:%M:%S")

    def record_step(
        self,
        step_key: str,
        *,
        input_data: Any = None,
        output_data: Any = None,
        duration: float = 0.0,
        status: str = "成功",
        error: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """记录一个流水线步骤的输入、输出与耗时。"""
        title = STEP_TITLES.get(step_key, step_key)
        entry: Dict[str, Any] = {
            "步骤": title,
            "步骤标识": step_key,
            "状态": status,
            "耗时秒": round(max(0.0, duration), 3),
        }
        if input_data is not None:
            entry["输入"] = input_data
        if output_data is not None:
            entry["输出"] = output_data
        if error:
            entry["错误信息"] = error
        if extra:
            entry.update(extra)
        self.steps.append(entry)

    def record_skip(self, step_key: str, reason: str = "跳过") -> None:
        """记录被跳过的步骤。"""
        title = STEP_TITLES.get(step_key, step_key)
        self.steps.append({
            "步骤": title,
            "步骤标识": step_key,
            "状态": "跳过",
            "耗时秒": 0.0,
            "说明": reason,
        })

    def set_final_output(self, codes: List[Dict[str, Any]], rationale: str = "") -> None:
        """记录最终输出的 ICD 编码与编码理由。"""
        self.final_codes = list(codes)
        self.final_rationale = rationale

    def _resolve_path(self) -> Path:
        """确定写入路径；同一分钟冲突时追加序号。"""
        base = f"pipeline_trace_{self.trace_id}"
        path = _trace_dir() / f"{base}.json"
        if not path.exists():
            return path
        n = 2
        while True:
            cand = _trace_dir() / f"{base}-{n}.json"
            if not cand.exists():
                self.trace_id = f"{self.trace_id}-{n}"
                return cand
            n += 1

    def write(self) -> Path:
        """将追溯结果写入项目根 logs 目录下的单个 JSON 文件。"""
        if self._written:
            return _trace_dir() / f"pipeline_trace_{self.trace_id}.json"
        total_duration = round(
            sum(float(s.get("耗时秒") or 0.0) for s in self.steps), 3
        )
        path = self._resolve_path()
        row = {
            "追溯ID": self.trace_id,
            "开始时间": self.start_time,
            "输入": {
                "病历文本": self.ehr,
                "病历长度": len(self.ehr),
            },
            "流水线步骤": self.steps,
            "最终输出": {
                "ICD编码": self.final_codes,
                "编码理由": self.final_rationale,
            },
            "总耗时秒": total_duration,
        }
        try:
            _trace_dir()
            with _WRITE_LOCK:
                with path.open("w", encoding="utf-8") as file:
                    json.dump(row, file, ensure_ascii=False, indent=2, default=str)
        except OSError:
            _LOGGER.exception("无法写入流水线 Trace: %s", path)
        self._written = True
        return path