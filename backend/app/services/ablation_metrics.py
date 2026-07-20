"""消融实验阶段事件记录与 ICD 排名指标。"""
from __future__ import annotations

import math
import random
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Sequence, Set


@dataclass
class ExperimentRecorder:
    events: List[Dict[str, Any]] = field(default_factory=list)
    enabled: bool = True

    def record(self, stage: str, payload: Dict[str, Any]) -> None:
        if self.enabled:
            self.events.append({"stage": str(stage), "payload": payload})

    def snapshot(self) -> Dict[str, Any]:
        return {"events": list(self.events)}


_NOOP = ExperimentRecorder(enabled=False)
_CURRENT: ContextVar[ExperimentRecorder] = ContextVar("ablation_recorder", default=_NOOP)


def get_recorder() -> ExperimentRecorder:
    return _CURRENT.get()


@contextmanager
def experiment_recorder() -> Iterator[ExperimentRecorder]:
    recorder = ExperimentRecorder()
    token = _CURRENT.set(recorder)
    try:
        yield recorder
    finally:
        _CURRENT.reset(token)


def _unique(values: Sequence[str]) -> List[str]:
    return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


def metric_at_k(predicted: Sequence[str], gold: Set[str], k: int) -> Dict[str, float]:
    pred = _unique(predicted)[: max(0, int(k))]
    gold_set = {str(code).strip() for code in gold if str(code).strip()}
    hits = len(set(pred) & gold_set)
    precision = hits / len(pred) if pred else 0.0
    recall = hits / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def reciprocal_rank(predicted: Sequence[str], gold: Set[str]) -> float:
    gold_set = set(gold)
    for index, code in enumerate(_unique(predicted), start=1):
        if code in gold_set:
            return 1.0 / index
    return 0.0


def ndcg_at_k(predicted: Sequence[str], gold: Set[str], k: int) -> float:
    gold_set = set(gold)
    pred = _unique(predicted)[: max(0, int(k))]
    dcg = sum((1.0 / math.log2(index + 1)) for index, code in enumerate(pred, start=1) if code in gold_set)
    ideal_hits = min(len(gold_set), len(pred))
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def paired_bootstrap_ci(
    left: Sequence[float],
    right: Sequence[float],
    *,
    iterations: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """对成对样本均值差执行可复现 bootstrap。"""
    if len(left) != len(right):
        raise ValueError("paired bootstrap 要求两组样本数量相同")
    if not left:
        return {"mean_difference": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    differences = [float(a) - float(b) for a, b in zip(left, right)]
    rng = random.Random(seed)
    boot: List[float] = []
    n = len(differences)
    for _ in range(max(1, int(iterations))):
        boot.append(sum(differences[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    alpha = max(0.0, min(1.0, 1.0 - float(confidence)))
    low_index = min(len(boot) - 1, max(0, int((alpha / 2) * len(boot))))
    high_index = min(len(boot) - 1, max(0, int((1 - alpha / 2) * len(boot)) - 1))
    return {
        "mean_difference": sum(differences) / n,
        "ci_low": boot[low_index],
        "ci_high": boot[high_index],
    }


def summarize_samples(samples: List[Dict[str, Any]], *, k: int) -> Dict[str, Any]:
    if not samples:
        return {"samples": 0}
    macro_precision = macro_recall = macro_f1 = 0.0
    total_hits = total_pred = total_gold = 0
    rr = ndcg = exact = primary_hit = 0.0
    for sample in samples:
        predicted = _unique(sample.get("predicted") or [])
        gold = set(_unique(sample.get("gold") or []))
        top = predicted[:k]
        metrics = metric_at_k(predicted, gold, k)
        macro_precision += metrics["precision"]
        macro_recall += metrics["recall"]
        macro_f1 += metrics["f1"]
        hits = len(set(top) & gold)
        total_hits += hits
        total_pred += len(top)
        total_gold += len(gold)
        rr += reciprocal_rank(predicted, gold)
        ndcg += ndcg_at_k(predicted, gold, k)
        exact += float(set(predicted) == gold)
        primary = str(sample.get("primary") or "").strip()
        primary_hit += float(bool(primary) and primary in top)
    n = len(samples)
    micro_precision = total_hits / total_pred if total_pred else 0.0
    micro_recall = total_hits / total_gold if total_gold else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    return {
        "samples": n,
        "macro_precision_at_k": macro_precision / n,
        "macro_recall_at_k": macro_recall / n,
        "macro_f1_at_k": macro_f1 / n,
        "micro_precision_at_k": micro_precision,
        "micro_recall_at_k": micro_recall,
        "micro_f1_at_k": micro_f1,
        "mrr": rr / n,
        "ndcg_at_k": ndcg / n,
        "exact_set_match": exact / n,
        "primary_hit_rate": primary_hit / n,
    }
