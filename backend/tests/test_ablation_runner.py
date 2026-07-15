from __future__ import annotations

import json

import pytest

from app.services.ablation_runner import (
    build_matrix_cells,
    file_sha256,
    load_gold,
    redact_config,
    should_skip_completed_cell,
    validate_gold_coverage,
    write_run_artifacts,
)


def test_matrix_cells_are_unique_and_stable():
    matrix = {"ICD_RETRIEVAL_MODE": ["csv", "dual"], "COARSE_RANK_ENABLED": ["false", "true"]}
    cells = build_matrix_cells(matrix, repetitions=2)
    assert len(cells) == 8
    assert len({cell["cell_id"] for cell in cells}) == 8
    assert cells == build_matrix_cells(matrix, repetitions=2)


def test_redact_config_removes_secrets():
    redacted = redact_config({
        "LLM_API_KEY": "secret",
        "DATABASE_URL": "postgresql://u:p@host/db",
        "ICD_RETRIEVAL_MODE": "dual",
    })
    assert redacted["LLM_API_KEY"] == "***REDACTED***"
    assert redacted["DATABASE_URL"] == "***REDACTED***"
    assert redacted["ICD_RETRIEVAL_MODE"] == "dual"


def test_missing_gold_is_dry_run_only(tmp_path):
    inputs = [{"id": "a"}, {"id": "b"}]
    assert validate_gold_coverage(inputs, None) == {"has_gold": False, "accuracy_allowed": False}

    partial = {"a": {"codes": ["A"]}}
    status = validate_gold_coverage(inputs, partial)
    assert status["has_gold"] is True
    assert status["accuracy_allowed"] is False
    assert status["missing_ids"] == ["b"]


def test_load_gold_separates_codes_and_primary(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps([{"id": "x", "codes": ["A", "B"], "primary": "A"}]), encoding="utf-8")
    gold = load_gold(path)
    assert gold["x"]["codes"] == ["A", "B"]
    assert gold["x"]["primary"] == "A"


def test_file_sha256_is_stable(tmp_path):
    path = tmp_path / "input.json"
    path.write_text("中文", encoding="utf-8")
    assert file_sha256(path) == file_sha256(path)
    assert len(file_sha256(path)) == 64


def test_completed_cell_resume_requires_success_artifacts(tmp_path):
    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / "manifest.json").write_text("{}", encoding="utf-8")
    (cell / "metrics.json").write_text("{}", encoding="utf-8")
    (cell / "samples.jsonl").write_text("", encoding="utf-8")
    (cell / "summary.md").write_text("ok", encoding="utf-8")
    (cell / "failures.jsonl").write_text("", encoding="utf-8")
    assert should_skip_completed_cell(cell)
    (cell / "failures.jsonl").write_text('{"error":"x"}\n', encoding="utf-8")
    assert not should_skip_completed_cell(cell)


def test_write_artifacts_marks_no_gold_conclusion_gate(tmp_path):
    output = write_run_artifacts(
        tmp_path,
        manifest={"gold_status": {"accuracy_allowed": False}},
        samples=[{"id": "x", "predicted": ["A"]}],
        metrics={"samples": 1},
        failures=[],
    )
    assert (output / "manifest.json").exists()
    assert (output / "samples.jsonl").exists()
    summary = (output / "summary.md").read_text(encoding="utf-8")
    assert "不得生成最优精度结论" in summary
