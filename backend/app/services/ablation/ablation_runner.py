"""配置驱动的步骤4-8离线消融运行器。"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from app.services.ablation.ablation_metrics import experiment_recorder, summarize_samples


_BACKEND_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = _BACKEND_ROOT.parent
_SECRET_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "DATABASE_URL", "PG_URL")


def file_sha256(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_id(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def build_matrix_cells(matrix: Mapping[str, Sequence[Any]], *, repetitions: int = 1) -> List[Dict[str, Any]]:
    keys = sorted(matrix)
    values = [list(matrix[key]) for key in keys]
    cells: List[Dict[str, Any]] = []
    for combination in itertools.product(*values):
        config = dict(zip(keys, combination))
        for repetition in range(max(1, int(repetitions))):
            identity = {"config": config, "repetition": repetition}
            cells.append({"cell_id": _stable_id(identity), "config": dict(config), "repetition": repetition})
    return cells


def redact_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in config.items():
        upper = str(key).upper()
        out[str(key)] = "***REDACTED***" if any(marker in upper for marker in _SECRET_MARKERS) else value
    return out


def load_gold(path: Path | None) -> Dict[str, Dict[str, Any]] | None:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("samples", [])
    gold: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("id") or "").strip()
        if sample_id:
            gold[sample_id] = {
                "codes": list(dict.fromkeys(str(code).strip() for code in row.get("codes", []) if str(code).strip())),
                "primary": str(row.get("primary") or "").strip(),
                "icd_version": str(row.get("icd_version") or ""),
                "review_status": str(row.get("review_status") or ""),
            }
    return gold


def validate_gold_coverage(
    inputs: Sequence[Mapping[str, Any]],
    gold: Mapping[str, Mapping[str, Any]] | None,
) -> Dict[str, Any]:
    if gold is None:
        return {"has_gold": False, "accuracy_allowed": False}
    ids = [str(row.get("id") or "").strip() for row in inputs]
    missing = [sample_id for sample_id in ids if sample_id and sample_id not in gold]
    reviewed = [
        sample_id for sample_id in ids
        if sample_id in gold and str(gold[sample_id].get("review_status") or "").lower() in {"reviewed", "adjudicated", "approved"}
    ]
    return {
        "has_gold": True,
        "accuracy_allowed": not missing and len(reviewed) == len([x for x in ids if x]),
        "missing_ids": missing,
        "reviewed_ids": reviewed,
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_run_artifacts(
    output: Path,
    *,
    manifest: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
    failures: Sequence[Mapping[str, Any]],
) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "manifest.json", manifest)
    _write_jsonl(output / "samples.jsonl", samples)
    _write_json(output / "metrics.json", metrics)
    _write_jsonl(output / "failures.jsonl", failures)
    accuracy_allowed = bool((manifest.get("gold_status") or {}).get("accuracy_allowed"))
    gate = "允许基于已审核 gold 报告精度。" if accuracy_allowed else "缺少完整已审核 gold：不得生成最优精度结论。"
    summary = "# 消融实验摘要\n\n" + gate + "\n\n```json\n" + json.dumps(metrics, ensure_ascii=False, indent=2) + "\n```\n"
    (output / "summary.md").write_text(summary, encoding="utf-8")
    return output


async def _run_sample(sample: Mapping[str, Any]) -> Dict[str, Any]:
    from app.agents.nodes import clinician_step, coordinator_step, expert_step, outpatient_step, retrieve_step

    state: Dict[str, Any] = {
        "ehr_text": str(sample.get("ehr_text") or ""),
        "normalized": list(sample.get("normalized") or []),
        "knowledge_cards": dict(sample.get("knowledge_cards") or {}),
    }
    with experiment_recorder() as recorder:
        for step in (retrieve_step, expert_step, clinician_step, outpatient_step):
            state.update(await step(state))
        state.update(await coordinator_step(state, fast_mode=False))
        trace = recorder.snapshot()
        events = trace.get("events") or []
        retrieval_output = next(
            (event.get("payload") or {} for event in reversed(events) if event.get("stage") == "retrieval.output"),
            {},
        )
        candidates = list(retrieval_output.get("candidates") or state.get("candidates") or [])
        return {
            "id": str(sample.get("id") or ""),
            "predicted": [str(row.get("code") or "") for row in state.get("final_codes") or []],
            "retrieved": [str(row.get("code") or "") for row in candidates],
            "final_codes": state.get("final_codes") or [],
            "trace": trace,
        }


async def run_cell(inputs: Sequence[Mapping[str, Any]], gold: Mapping[str, Mapping[str, Any]] | None) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    samples: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    for sample in inputs:
        sample_id = str(sample.get("id") or "")
        try:
            result = await _run_sample(sample)
            if gold and sample_id in gold:
                result["gold"] = list(gold[sample_id].get("codes") or [])
                result["primary"] = str(gold[sample_id].get("primary") or "")
            samples.append(result)
        except Exception as exc:  # noqa: BLE001
            failures.append({"id": sample_id, "error": f"{type(exc).__name__}: {exc}"})
    return samples, failures


def _git_metadata() -> Dict[str, Any]:
    def command(*args: str) -> str:
        try:
            return subprocess.check_output(args, cwd=str(_PROJECT_ROOT), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": command("git", "rev-parse", "HEAD"), "dirty": bool(command("git", "status", "--porcelain"))}


def _package_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for name in ("pydantic", "fastapi", "openai", "numpy", "faiss-cpu", "sentence-transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _prompt_hashes() -> Dict[str, str]:
    from app.core import prompts

    names = (
        "COARSE_RANK_V1",
        "COARSE_RANK_V2_NO_EXAMPLE",
        "COARSE_RANK_V2_EXAMPLE",
        "EXPERT_RANK_V1",
        "EXPERT_RANK_V2",
        "CLINICIAN_RANK_V1",
        "CLINICIAN_RANK_V2",
        "OUTPATIENT_RANK_V1",
        "OUTPATIENT_RANK_V2",
        "COORDINATOR_CODES_V1",
        "COORDINATOR_CODES_V2",
    )
    return {
        name: hashlib.sha256(str(getattr(prompts, name, "")).encode("utf-8")).hexdigest()
        for name in names
    }


def _asset_hashes() -> Dict[str, str]:
    from app.services.icd import icd_catalog, icd_rag_engine

    return {
        "icd_csv_sha256": file_sha256(icd_catalog.icd_csv_path()),
        "faiss_index_sha256": file_sha256(icd_rag_engine.resolved_index_path()),
        "faiss_meta_sha256": file_sha256(icd_rag_engine.resolved_meta_path()),
    }


def _run_worker(args: argparse.Namespace) -> int:
    inputs = json.loads(Path(args.input).read_text(encoding="utf-8"))
    gold = load_gold(Path(args.gold) if args.gold else None)
    gold_status = validate_gold_coverage(inputs, gold)
    samples, failures = asyncio.run(run_cell(inputs, gold))
    metrics = summarize_samples(samples, k=int(args.metric_k)) if gold_status["accuracy_allowed"] else {
        "samples": len(samples),
        "failures": len(failures),
        "accuracy_withheld": True,
    }
    if gold_status["accuracy_allowed"]:
        retrieval_samples = [
            {"predicted": row.get("retrieved") or [], "gold": row.get("gold") or [], "primary": row.get("primary") or ""}
            for row in samples
        ]
        metrics["retrieval"] = summarize_samples(retrieval_samples, k=int(args.metric_k))
        metrics["final"] = {key: value for key, value in metrics.items() if key not in {"retrieval", "final"}}
    manifest = {
        "cell_id": args.cell_id,
        "config": redact_config({key: value for key, value in os.environ.items() if key.startswith(("ICD_", "COARSE_", "FINE_", "COORDINATOR_", "FINAL_"))}),
        "gold_status": gold_status,
        "python": sys.version,
        "packages": _package_versions(),
        "git": _git_metadata(),
        "prompt_hashes": _prompt_hashes(),
        "hashes": {
            "input_sha256": file_sha256(Path(args.input)),
            "gold_sha256": file_sha256(Path(args.gold) if args.gold else None),
            **_asset_hashes(),
        },
    }
    write_run_artifacts(Path(args.output), manifest=manifest, samples=samples, metrics=metrics, failures=failures)
    return 0 if not failures else 1


def should_skip_completed_cell(cell_output: Path) -> bool:
    required = ("manifest.json", "metrics.json", "samples.jsonl", "failures.jsonl", "summary.md")
    if not all((cell_output / name).is_file() for name in required):
        return False
    return not (cell_output / "failures.jsonl").read_text(encoding="utf-8").strip()


def _run_parent(args: argparse.Namespace) -> int:
    matrix = json.loads(Path(args.matrix).read_text(encoding="utf-8"))
    cells = build_matrix_cells(matrix, repetitions=args.repetitions)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    failures = 0
    skipped = 0
    for cell in cells:
        cell_output = root / cell["cell_id"]
        if args.resume and should_skip_completed_cell(cell_output):
            skipped += 1
            continue
        env = os.environ.copy()
        env.update({str(key): str(value) for key, value in cell["config"].items()})
        env["COARSE_RANK_RANDOM_SEED"] = str(
            int(cell["config"].get("COARSE_RANK_RANDOM_SEED", 0)) + int(cell["repetition"])
        )
        command = [
            sys.executable, "-m", "app.services.ablation_runner", "--worker",
            "--input", args.input, "--output", str(cell_output), "--cell-id", cell["cell_id"],
            "--metric-k", str(args.metric_k),
        ]
        if args.gold:
            command.extend(["--gold", args.gold])
        result = subprocess.run(command, cwd=str(_BACKEND_ROOT), env=env, check=False)
        failures += int(result.returncode != 0)
    _write_json(root / "matrix_manifest.json", {"cells": cells, "failed_cells": failures, "skipped_cells": skipped})
    return 0 if not failures else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--gold")
    parser.add_argument("--matrix")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--metric-k", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--cell-id", default="single")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.worker:
        return _run_worker(args)
    if not args.matrix:
        raise SystemExit("父进程模式必须提供 --matrix")
    return _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
