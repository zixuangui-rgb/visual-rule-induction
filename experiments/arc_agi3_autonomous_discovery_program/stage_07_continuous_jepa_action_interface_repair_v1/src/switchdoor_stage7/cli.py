"""Small orchestration CLI for model-free design, locks, scoring, and capsules."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .binding import create_scientific_freeze
from .capsule import build_confirmation_capsule, build_development_capsule, write_capsule
from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_sha256,
    file_sha256,
    read_json,
    read_jsonl,
    write_json_new,
)
from .design import (
    audit_design,
    confirmation_schedule_manifest,
    development_schedule_manifest,
    training_job_manifest,
)
from .diagnostic import build_stage6_bounded_diagnostic
from .population import (
    audit_confirmation_population,
    audit_population,
    historical_exclusion_union,
    population_manifest,
)
from .replay import build_development_execution_audit, build_execution_audit
from .scoring import invalid_score, score_confirmation
from .selection import create_selection_lock, validate_selection_lock


def _object(path: str, *, label: str) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ContractError(f"{label} must be one JSON object")
    return value


def _write(path: str, value: Mapping[str, Any]) -> None:
    write_json_new(path, value)


def _selection(path: str | None) -> dict[str, Any]:
    if path is None:
        raise ContractError("this operation requires --selection-lock")
    return validate_selection_lock(_object(path, label="selection lock"))


def _require_distinct_outputs(*paths: str) -> None:
    resolved = [Path(path).resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ContractError("output artifact paths must be distinct")


def _cmd_audit(args: argparse.Namespace) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema": "switchdoor-stage7-local-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "population": audit_population(),
        "design": audit_design(),
        "formal_model_result": False,
    }
    if args.selection_lock is not None:
        lock = _selection(args.selection_lock)
        value["confirmation_population"] = audit_confirmation_population(lock)
        value["full_design"] = audit_design(lock)
    _write(args.output, value)
    return value


def _cmd_freeze(args: argparse.Namespace) -> dict[str, Any]:
    return create_scientific_freeze(
        _object(args.runtime, label="runtime"),
        source_revision=args.source_revision,
        output_path=args.output,
    )


def _cmd_manifest(args: argparse.Namespace) -> dict[str, Any]:
    kind = args.kind
    lock = _selection(args.selection_lock) if args.selection_lock is not None else None
    if kind == "training-population":
        value = population_manifest("training")
    elif kind == "historical-exclusion-union":
        value = historical_exclusion_union()
    elif kind == "development-population":
        value = population_manifest("development")
    elif kind == "development-jobs":
        value = training_job_manifest()
    elif kind == "development-schedule":
        value = development_schedule_manifest()
    elif kind == "confirmation-population":
        if lock is None:
            raise ContractError("confirmation population requires --selection-lock")
        value = population_manifest("confirmation", selection_lock=lock)
    elif kind == "confirmation-jobs":
        if lock is None:
            raise ContractError("confirmation jobs require --selection-lock")
        value = training_job_manifest(selection_lock=lock)
    elif kind == "confirmation-schedule":
        if lock is None:
            raise ContractError("confirmation schedule requires --selection-lock")
        value = confirmation_schedule_manifest(lock)
    else:  # pragma: no cover - argparse closes this branch
        raise ContractError("unknown manifest kind")
    _write(args.output, value)
    return value


def _cmd_select(args: argparse.Namespace) -> dict[str, Any]:
    return create_selection_lock(
        read_jsonl(args.rows),
        scientific_freeze=_object(args.scientific_freeze, label="scientific freeze"),
        development_execution_audit=_object(
            args.development_execution_audit, label="development execution audit"
        ),
        development_execution_source_receipt=_object(
            args.development_execution_source_receipt,
            label="development execution source receipt",
        ),
        output_path=args.output,
    )


def _cmd_stage6_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    score = _object(args.source_score, label="Stage 6 formal score")
    value = build_stage6_bounded_diagnostic(
        read_jsonl(args.trajectories),
        source_score=score,
        source_score_sha256=file_sha256(args.source_score),
        source_score_path=args.source_score,
    )
    _write(args.output, value)
    return value


def _cmd_development_capsule(args: argparse.Namespace) -> Mapping[str, Any]:
    capsule = build_development_capsule(
        _object(args.selection_lock, label="selection lock"),
        stage6_bounded_diagnostic=_object(
            args.stage6_bounded_diagnostic, label="Stage 6 bounded diagnostic"
        ),
        development_execution_audit=_object(
            args.development_execution_audit, label="development execution audit"
        ),
        development_execution_source_receipt=_object(
            args.development_execution_source_receipt,
            label="development execution source receipt",
        ),
        source_receipts=_object(args.source_receipts, label="source receipts"),
        execution_incident_counts=_object(args.incident_counts, label="incident counts"),
    )
    write_capsule(args.output, capsule)
    return capsule


def _cmd_development_execution_audit(args: argparse.Namespace) -> dict[str, Any]:
    _require_distinct_outputs(args.output, args.execution_source_receipt)
    value, source_receipt = build_development_execution_audit(
        rows=read_jsonl(args.rows),
        episode_traces=read_jsonl(args.episode_traces),
        scientific_freeze=_object(args.scientific_freeze, label="scientific freeze"),
        stage7_training_receipts=[
            _object(path, label="Stage 7 training receipt") for path in args.training_receipt
        ],
        development_schedule=_object(args.development_schedule, label="development schedule"),
    )
    _write(args.output, value)
    _write(args.execution_source_receipt, source_receipt)
    return value


def _cmd_execution_audit(args: argparse.Namespace) -> dict[str, Any]:
    _require_distinct_outputs(args.output, args.execution_source_receipt)
    value, source_receipt = build_execution_audit(
        rows=read_jsonl(args.rows),
        episode_traces=read_jsonl(args.episode_traces),
        scientific_freeze=_object(args.scientific_freeze, label="scientific freeze"),
        stage7_training_receipts=[
            _object(path, label="Stage 7 training receipt") for path in args.training_receipt
        ],
        selection_lock=_object(args.selection_lock, label="selection lock"),
        confirmation_schedule=_object(args.confirmation_schedule, label="confirmation schedule"),
    )
    _write(args.output, value)
    _write(args.execution_source_receipt, source_receipt)
    return value


def _cmd_score(args: argparse.Namespace) -> dict[str, Any]:
    schedule = _object(args.confirmation_schedule, label="confirmation schedule")
    schedule_sha = schedule.get("schedule_sha256")
    if not isinstance(schedule_sha, str):
        raise ContractError("confirmation schedule lacks its registered digest")
    freeze = _object(args.scientific_freeze, label="scientific freeze")
    incidents = _object(args.incident_counts, label="incident counts")
    value = score_confirmation(
        read_jsonl(args.rows),
        selection_lock=_object(args.selection_lock, label="selection lock"),
        scientific_freeze=freeze,
        confirmation_schedule_sha256=schedule_sha,
        execution_audit=_object(args.execution_audit, label="execution audit"),
        execution_source_receipt=_object(
            args.execution_source_receipt, label="execution source receipt"
        ),
        execution_incident_counts=incidents,  # type: ignore[arg-type]
    )
    _write(args.output, value)
    return value


def _cmd_invalid_score(args: argparse.Namespace) -> dict[str, Any]:
    incidents = (
        _object(args.incident_counts, label="incident counts")
        if args.incident_counts is not None
        else None
    )
    value = invalid_score(args.reason, execution_incident_counts=incidents)  # type: ignore[arg-type]
    _write(args.output, value)
    return value


def _cmd_confirmation_capsule(args: argparse.Namespace) -> Mapping[str, Any]:
    capsule = build_confirmation_capsule(
        _object(args.score, label="confirmation score"),
        source_receipts=_object(args.source_receipts, label="source receipts"),
        execution_source_receipt=(
            _object(args.execution_source_receipt, label="execution source receipt")
            if args.execution_source_receipt is not None
            else None
        ),
    )
    write_capsule(args.output, capsule)
    return capsule


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-stage7")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="run model-free preselection audits")
    audit.add_argument("--selection-lock")
    audit.add_argument("--output", required=True)
    audit.set_defaults(handler=_cmd_audit)

    freeze = subparsers.add_parser("freeze", help="bind upstream artifacts before model calls")
    freeze.add_argument("--runtime", required=True)
    freeze.add_argument("--source-revision", required=True)
    freeze.add_argument("--output", required=True)
    freeze.set_defaults(handler=_cmd_freeze)

    manifest = subparsers.add_parser("manifest", help="materialize one registered job/schedule")
    manifest.add_argument(
        "--kind",
        choices=(
            "training-population",
            "historical-exclusion-union",
            "development-population",
            "development-jobs",
            "development-schedule",
            "confirmation-population",
            "confirmation-jobs",
            "confirmation-schedule",
        ),
        required=True,
    )
    manifest.add_argument("--selection-lock")
    manifest.add_argument("--output", required=True)
    manifest.set_defaults(handler=_cmd_manifest)

    select = subparsers.add_parser("select", help="freeze the complete development winner")
    select.add_argument("--rows", required=True)
    select.add_argument("--scientific-freeze", required=True)
    select.add_argument("--development-execution-audit", required=True)
    select.add_argument("--development-execution-source-receipt", required=True)
    select.add_argument("--output", required=True)
    select.set_defaults(handler=_cmd_select)

    stage6_diagnostic = subparsers.add_parser(
        "stage6-diagnostic",
        help="exactly replay Stage 6 and emit its bounded 12-cell diagnostic",
    )
    stage6_diagnostic.add_argument("--trajectories", required=True)
    stage6_diagnostic.add_argument("--source-score", required=True)
    stage6_diagnostic.add_argument("--output", required=True)
    stage6_diagnostic.set_defaults(handler=_cmd_stage6_diagnostic)

    dev_capsule = subparsers.add_parser(
        "development-capsule", help="build the bounded exposed-development capsule"
    )
    dev_capsule.add_argument("--selection-lock", required=True)
    dev_capsule.add_argument("--stage6-bounded-diagnostic", required=True)
    dev_capsule.add_argument("--development-execution-audit", required=True)
    dev_capsule.add_argument("--development-execution-source-receipt", required=True)
    dev_capsule.add_argument("--source-receipts", required=True)
    dev_capsule.add_argument("--incident-counts", required=True)
    dev_capsule.add_argument("--output", required=True)
    dev_capsule.set_defaults(handler=_cmd_development_capsule)

    development_execution = subparsers.add_parser(
        "development-execution-audit",
        help="exactly replay all 6144 development first-final traces",
    )
    development_execution.add_argument("--rows", required=True)
    development_execution.add_argument("--episode-traces", required=True)
    development_execution.add_argument("--scientific-freeze", required=True)
    development_execution.add_argument("--training-receipt", action="append", required=True)
    development_execution.add_argument("--development-schedule", required=True)
    development_execution.add_argument("--execution-source-receipt", required=True)
    development_execution.add_argument("--output", required=True)
    development_execution.set_defaults(handler=_cmd_development_execution_audit)

    execution = subparsers.add_parser(
        "execution-audit", help="exactly replay all 1152 confirmation first-final traces"
    )
    execution.add_argument("--rows", required=True)
    execution.add_argument("--episode-traces", required=True)
    execution.add_argument("--scientific-freeze", required=True)
    execution.add_argument("--training-receipt", action="append", default=[])
    execution.add_argument("--selection-lock", required=True)
    execution.add_argument("--confirmation-schedule", required=True)
    execution.add_argument("--execution-source-receipt", required=True)
    execution.add_argument("--output", required=True)
    execution.set_defaults(handler=_cmd_execution_audit)

    score = subparsers.add_parser("score", help="score the fixed confirmation denominator")
    score.add_argument("--rows", required=True)
    score.add_argument("--selection-lock", required=True)
    score.add_argument("--scientific-freeze", required=True)
    score.add_argument("--confirmation-schedule", required=True)
    score.add_argument("--execution-audit", required=True)
    score.add_argument("--execution-source-receipt", required=True)
    score.add_argument("--incident-counts", required=True)
    score.add_argument("--output", required=True)
    score.set_defaults(handler=_cmd_score)

    invalid = subparsers.add_parser("invalid-score", help="emit a bounded invalid result")
    invalid.add_argument("--reason", required=True)
    invalid.add_argument("--incident-counts")
    invalid.add_argument("--output", required=True)
    invalid.set_defaults(handler=_cmd_invalid_score)

    confirmation = subparsers.add_parser(
        "confirmation-capsule", help="project one formal score to the return channel"
    )
    confirmation.add_argument("--score", required=True)
    confirmation.add_argument("--source-receipts", required=True)
    confirmation.add_argument("--execution-source-receipt")
    confirmation.add_argument("--output", required=True)
    confirmation.set_defaults(handler=_cmd_confirmation_capsule)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        value = args.handler(args)
    except ContractError as exc:
        parser.error(str(exc))
    digest = canonical_sha256(value)
    sys.stdout.write(f"{args.command}: {digest}\n")
    return 0


__all__ = ["main"]
