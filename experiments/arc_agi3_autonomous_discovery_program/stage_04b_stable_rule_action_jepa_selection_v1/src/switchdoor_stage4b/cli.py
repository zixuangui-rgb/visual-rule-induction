"""Atomic CLI for server scheduling and the Stage 4B scientific state machine."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .audit import audit_design
from .config import load_config, scientific_config_sha256
from .confirmation import evaluate_confirmation
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    read_json,
    write_new_json,
)
from .design import Job, confirmation_jobs, development_jobs, job_manifest, stabilization_jobs
from .evaluation import evaluate_development_checkpoint
from .freeze import create_confirmation_freeze
from .population import cache_confirmation_latents, prepare_confirmation
from .scoring import score_confirmation
from .selection import (
    create_selection_lock,
    development_capsule,
    final_selection,
    initial_selection,
)
from .training import compute_training_scales, train_job


def _emit(value: Any) -> None:
    print(canonical_json_bytes(value).decode("utf-8"))


def _runtime(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    required = {
        "device",
        "encoder_batch_size",
        "upstream_artifact_root",
        "vjepa_source_root",
        "vjepa_checkpoint_path",
        "encoder_factory",
    }
    if not required <= set(value):
        raise ContractError(f"runtime config must contain {sorted(required)}")
    if isinstance(value["encoder_batch_size"], bool) or int(value["encoder_batch_size"]) <= 0:
        raise ContractError("encoder_batch_size must be positive")
    return value


def _manifest_job(path: str | Path, job_id: str) -> Job:
    value = read_json(path)
    raw_jobs = value.get("jobs")
    if (
        value.get("schema") != "switchdoor-stage4b-job-manifest-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or not isinstance(raw_jobs, list)
        or value.get("job_count") != len(raw_jobs)
        or value.get("jobs_sha256") != canonical_sha256(raw_jobs)
    ):
        raise ContractError("job manifest identity or roster hash changed")
    try:
        parsed = tuple(Job(**row) for row in raw_jobs)
    except (TypeError, KeyError) as exc:
        raise ContractError("job manifest contains a malformed row") from exc
    phase = value.get("phase")
    if phase == "development_screen":
        expected = development_jobs()
    elif phase == "optimizer_refinement":
        candidates = {job.candidate_id for job in parsed}
        if len(candidates) != 1 or None in candidates:
            raise ContractError("stabilization manifest does not name exactly one candidate")
        expected = stabilization_jobs(str(next(iter(candidates))))
    elif phase == "locked_confirmation":
        expected = parsed
        if len(parsed) != 76:
            raise ContractError("confirmation manifest job count changed")
    else:
        raise ContractError("job manifest phase changed")
    if tuple(job.to_dict() for job in parsed) != tuple(job.to_dict() for job in expected):
        raise ContractError("job manifest differs from its canonical phase roster")
    matches = [row for row in raw_jobs if row.get("job_id") == job_id]
    if len(matches) != 1:
        raise ContractError(f"job manifest does not contain exactly one {job_id!r}")
    try:
        return Job(**matches[0])
    except TypeError as exc:
        raise ContractError("job manifest row is malformed") from exc


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="switchdoor-stage4b")
    commands = root.add_subparsers(dest="command", required=True)

    commands.add_parser("audit-design")

    jobs = commands.add_parser("emit-jobs")
    jobs.add_argument(
        "--phase", choices=("development", "stabilization", "confirmation"), required=True
    )
    jobs.add_argument("--selection")
    jobs.add_argument("--output", required=True)

    scales = commands.add_parser("compute-training-scales")
    scales.add_argument("--runtime", required=True)
    scales.add_argument("--output", required=True)

    train = commands.add_parser("train-job")
    train.add_argument("--manifest", required=True)
    train.add_argument("--job-id", required=True)
    train.add_argument("--runtime", required=True)
    train.add_argument("--artifact-root", required=True)
    train.add_argument("--training-scales", required=True)

    evaluate = commands.add_parser("evaluate-development")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--runtime", required=True)
    evaluate.add_argument("--output", required=True)

    initial = commands.add_parser("select-initial")
    initial.add_argument("--metric", action="append", default=[], required=True)
    initial.add_argument("--output", required=True)

    final = commands.add_parser("select-final")
    final.add_argument("--initial", required=True)
    final.add_argument("--metric", action="append", default=[], required=True)
    final.add_argument("--output", required=True)

    capsule = commands.add_parser("development-capsule")
    capsule.add_argument("--selection-lock", required=True)
    capsule.add_argument("--output", required=True)

    lock = commands.add_parser("lock-selection")
    lock.add_argument("--final", required=True)
    lock.add_argument("--metric", action="append", default=[], required=True)
    lock.add_argument("--artifact-root", required=True)
    lock.add_argument("--runtime", required=True)
    lock.add_argument("--training-scales", required=True)
    lock.add_argument("--output", required=True)

    prepare = commands.add_parser("prepare-confirmation")
    prepare.add_argument("--artifact-root", required=True)
    prepare.add_argument("--runtime", required=True)
    prepare.add_argument("--selection-lock", required=True)

    cache = commands.add_parser("cache-confirmation-latents")
    cache.add_argument("--artifact-root", required=True)
    cache.add_argument("--runtime", required=True)

    freeze = commands.add_parser("freeze-confirmation")
    freeze.add_argument("--artifact-root", required=True)
    freeze.add_argument("--runtime", required=True)
    freeze.add_argument("--selection-lock", required=True)
    freeze.add_argument("--output", required=True)

    confirm = commands.add_parser("evaluate-confirmation")
    confirm.add_argument("--artifact-root", required=True)
    confirm.add_argument("--runtime", required=True)
    confirm.add_argument("--freeze-receipt", required=True)
    confirm.add_argument("--output", required=True)

    score = commands.add_parser("score-confirmation")
    score.add_argument("--input", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--artifact-root", required=True)
    score.add_argument("--freeze-receipt", required=True)
    score.add_argument("--deviation", action="append", default=[])
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "audit-design":
        _emit(audit_design())
    elif args.command == "emit-jobs":
        if args.phase == "development":
            jobs = development_jobs()
        elif args.phase == "stabilization":
            if args.selection is None:
                raise ContractError("stabilization jobs require initial selection")
            selected = read_json(args.selection)
            jobs = stabilization_jobs(str(selected["provisional_predictor"]["candidate_id"]))
        else:
            if args.selection is None:
                raise ContractError("confirmation jobs require the selection lock")
            jobs = confirmation_jobs(read_json(args.selection))
        manifest = job_manifest(jobs)
        write_new_json(args.output, manifest)
        _emit({"output": str(Path(args.output)), "job_count": manifest["job_count"]})
    elif args.command == "compute-training-scales":
        runtime = _runtime(args.runtime)
        _emit(compute_training_scales(runtime["upstream_artifact_root"], args.output))
    elif args.command == "train-job":
        runtime = _runtime(args.runtime)
        job = _manifest_job(args.manifest, args.job_id)
        _emit(
            train_job(
                job,
                upstream_artifact_root=runtime["upstream_artifact_root"],
                artifact_root=args.artifact_root,
                training_scales=args.training_scales,
                device=str(runtime["device"]),
            )
        )
    elif args.command == "evaluate-development":
        runtime = _runtime(args.runtime)
        _emit(
            evaluate_development_checkpoint(
                args.checkpoint,
                upstream_artifact_root=runtime["upstream_artifact_root"],
                output_path=args.output,
                device=str(runtime["device"]),
            )
        )
    elif args.command == "select-initial":
        value = initial_selection(args.metric)
        write_new_json(args.output, value)
        _emit(value)
    elif args.command == "select-final":
        value = final_selection(read_json(args.initial), args.metric)
        write_new_json(args.output, value)
        _emit(value)
    elif args.command == "development-capsule":
        value = development_capsule(read_json(args.selection_lock))
        write_new_json(args.output, value)
        _emit(value)
    elif args.command == "lock-selection":
        runtime = _runtime(args.runtime)
        _emit(
            create_selection_lock(
                read_json(args.final),
                metric_paths=args.metric,
                artifact_root=args.artifact_root,
                upstream_artifact_root=runtime["upstream_artifact_root"],
                training_scales=args.training_scales,
                output_path=args.output,
            )
        )
    elif args.command == "prepare-confirmation":
        runtime = _runtime(args.runtime)
        _emit(
            prepare_confirmation(
                args.artifact_root,
                upstream_artifact_root=runtime["upstream_artifact_root"],
                selection_lock=args.selection_lock,
            )
        )
    elif args.command == "cache-confirmation-latents":
        runtime = _runtime(args.runtime)
        _emit(
            cache_confirmation_latents(
                args.artifact_root,
                upstream_artifact_root=runtime["upstream_artifact_root"],
                factory_spec=str(runtime["encoder_factory"]),
                source_root=str(runtime["vjepa_source_root"]),
                checkpoint_path=str(runtime["vjepa_checkpoint_path"]),
                device=str(runtime["device"]),
                batch_size=int(runtime["encoder_batch_size"]),
            )
        )
    elif args.command == "freeze-confirmation":
        runtime = _runtime(args.runtime)
        _emit(
            create_confirmation_freeze(
                args.artifact_root,
                selection_lock=args.selection_lock,
                output_path=args.output,
                runtime_record=runtime,
            )
        )
    elif args.command == "evaluate-confirmation":
        runtime = _runtime(args.runtime)
        _emit(
            evaluate_confirmation(
                args.artifact_root,
                freeze_receipt=args.freeze_receipt,
                output_raw=args.output,
                device=str(runtime["device"]),
            )
        )
    elif args.command == "score-confirmation":
        _emit(
            score_confirmation(
                args.input,
                args.output,
                artifact_root=args.artifact_root,
                freeze_receipt=args.freeze_receipt,
                deviations=list(args.deviation),
            )
        )
    else:  # pragma: no cover
        raise ContractError(f"unknown command: {args.command}")
    return 0


__all__ = ["main", "parser"]
