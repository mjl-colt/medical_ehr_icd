"""本地批量运行的 ICD 流水线 Trace（每条 EHR 一行 JSONL）。"""
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


_TRACE_DIR = Path(__file__).resolve().parents[2] / "logs"
_COUNTER_LOCK = threading.Lock()
_SEQUENCE_BY_DAY: dict[str, int] = {}
_LOGGER = logging.getLogger("pipeline_trace")


def _trace_file(day: str) -> Path:
    return _TRACE_DIR / f"pipeline_trace_{day}.jsonl"


def _load_day_sequence(day: str) -> int:
    path = _trace_file(day)
    if not path.is_file():
        return 0
    largest = 0
    pattern = re.compile(rf"^{re.escape(day)}-(\d{{5}})$")
    try:
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                try:
                    trace_id = str(json.loads(line).get("trace_id") or "")
                except json.JSONDecodeError:
                    continue
                match = pattern.match(trace_id)
                if match:
                    largest = max(largest, int(match.group(1)))
    except OSError:
        return 0
    return largest


def next_trace_id() -> tuple[str, str]:
    """返回当天递增的 YYYYMMDD-00001 形式 ID。"""
    day = datetime.now().strftime("%Y%m%d")
    with _COUNTER_LOCK:
        if day not in _SEQUENCE_BY_DAY:
            _SEQUENCE_BY_DAY[day] = _load_day_sequence(day)
        _SEQUENCE_BY_DAY[day] += 1
        sequence = _SEQUENCE_BY_DAY[day]
    if sequence > 99999:
        raise RuntimeError(f"{day} 的 Trace 数量超过 99999 条")
    return f"{day}-{sequence:05d}", day


@dataclass
class PipelineTrace:
    ehr: str
    trace_id: str = field(init=False)
    day: str = field(init=False)
    stages: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _written: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.trace_id, self.day = next_trace_id()

    def record(self, stage: str, payload: Dict[str, Any], duration: float) -> None:
        """duration 固定写在每个阶段对象的最后，单位为秒。"""
        row = dict(payload)
        row["duration"] = round(max(0.0, duration), 1)
        self.stages[stage] = row

    def record_error(self, stage: str, error: Exception, duration: float) -> None:
        self.record(stage, {"error": str(error)}, duration)

    def write(self) -> Path:
        if self._written:
            return _trace_file(self.day)
        row = {
            "trace_id": self.trace_id,
            "ehr": self.ehr,
            "stages": self.stages,
            "duration": round(sum(float(stage.get("duration") or 0.0) for stage in self.stages.values()), 1),
        }
        path = _trace_file(self.day)
        try:
            _TRACE_DIR.mkdir(parents=True, exist_ok=True)
            with _COUNTER_LOCK:
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        except OSError:
            _LOGGER.exception("无法写入流水线 Trace: %s", path)
        self._written = True
        return path
