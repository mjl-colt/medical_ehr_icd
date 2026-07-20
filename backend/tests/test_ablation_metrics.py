from __future__ import annotations

import asyncio

import pytest

from app.services.ablation_metrics import (
    experiment_recorder,
    get_recorder,
    metric_at_k,
    reciprocal_rank,
    ndcg_at_k,
    paired_bootstrap_ci,
    summarize_samples,
)


def test_metric_math():
    predicted = ["A", "B", "C"]
    gold = {"B", "D"}
    metrics = metric_at_k(predicted, gold, 3)
    assert metrics["recall"] == 0.5
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["f1"] == pytest.approx(0.4)
    assert reciprocal_rank(predicted, gold) == 0.5
    assert 0.0 < ndcg_at_k(predicted, gold, 3) < 1.0


def test_summary_computes_macro_and_micro():
    summary = summarize_samples([
        {"predicted": ["A", "B"], "gold": ["A"], "primary": "A"},
        {"predicted": ["C"], "gold": ["D"], "primary": "D"},
    ], k=2)
    assert summary["samples"] == 2
    assert summary["macro_recall_at_k"] == 0.5
    assert summary["micro_precision_at_k"] == pytest.approx(1 / 3)
    assert summary["primary_hit_rate"] == 0.5


@pytest.mark.asyncio
async def test_contextvar_recorder_is_isolated_between_concurrent_tasks():
    async def run(label):
        with experiment_recorder() as recorder:
            get_recorder().record("stage", {"label": label})
            await asyncio.sleep(0)
            return recorder.snapshot()

    left, right = await asyncio.gather(run("left"), run("right"))
    assert left["events"][0]["payload"]["label"] == "left"
    assert right["events"][0]["payload"]["label"] == "right"


def test_default_recorder_is_noop():
    get_recorder().record("ignored", {"secret": "x"})
    assert get_recorder().snapshot() == {"events": []}


def test_paired_bootstrap_ci_is_deterministic_and_reports_difference():
    result = paired_bootstrap_ci(
        [0.9, 0.8, 0.7, 0.6],
        [0.5, 0.4, 0.3, 0.2],
        iterations=200,
        seed=23,
    )
    assert result == paired_bootstrap_ci(
        [0.9, 0.8, 0.7, 0.6],
        [0.5, 0.4, 0.3, 0.2],
        iterations=200,
        seed=23,
    )
    assert result["mean_difference"] == pytest.approx(0.4)
    assert result["ci_low"] > 0
