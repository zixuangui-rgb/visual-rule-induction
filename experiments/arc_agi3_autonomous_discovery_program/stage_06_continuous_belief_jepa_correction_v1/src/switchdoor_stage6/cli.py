"""Small server-facing CLI; scientific constants live only in experiment.json."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from switchdoor_ab.contracts import ContractError as UpstreamABContractError
from switchdoor_stage5.contracts import ContractError as UpstreamStage5ContractError
from switchdoor_stage5.contracts import InfrastructureError as UpstreamStage5InfrastructureError

from .binding import build_freeze, validate_freeze
from .capsule import build_capsule, write_capsule
from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    file_sha256,
    read_json,
    read_jsonl,
    reject_outputs_within_directory,
    require_exact_fields,
    write_bytes_new,
    write_json_new,
)
from .design import audit_design, schedule_manifest
from .exact_challenge import audit_exact_challenge, exact_headroom_rows, jsonl_bytes
from .execution import run_formal, validate_execution_receipt
from .population import audit_population, population_semantic_sha256, root_manifest_rows
from .scoring import INVALID_REASON_CODES, invalid_score, score_formal_panel


def _write_jsonl_new(path: str | Path, payload: bytes) -> None:
    write_bytes_new(path, payload)


def _require_fresh_distinct_outputs(
    outputs: Sequence[str | Path], *, inputs: Sequence[str | Path] = ()
) -> None:
    resolved_outputs = [Path(path).resolve() for path in outputs]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise ContractError("output paths must be distinct")
    if any(path.exists() for path in resolved_outputs):
        raise ContractError("refusing to overwrite an existing output")
    resolved_inputs = {Path(path).resolve() for path in inputs}
    if any(path in resolved_inputs for path in resolved_outputs):
        raise ContractError("an output path aliases an input")


def _source_state_root(path: str | Path) -> str:
    """Read only the path needed to protect state for an invalid-result capsule."""

    value = read_json(path)
    runtime = value.get("runtime")
    state_root = runtime.get("state_root") if isinstance(runtime, Mapping) else None
    if not isinstance(state_root, str) or not Path(state_root).is_absolute():
        raise ContractError("scientific freeze lacks an absolute durable state_root")
    return state_root


def _audit_counts(path: str | Path) -> dict[str, int]:
    value = read_json(path)
    fields = {
        "schema",
        "protocol_id",
        "scientific_deviations",
        "runtime_adaptations",
        "resolved_infrastructure_incidents",
        "unresolved_infrastructure_incidents",
        "infrastructure_missing_keys",
    }
    require_exact_fields(value, fields, label="execution audit")
    if (
        value.get("schema") != "switchdoor-stage6-execution-audit-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
    ):
        raise ContractError("execution audit belongs to another protocol")
    for key in fields - {"schema", "protocol_id"}:
        items = value.get(key)
        if not isinstance(items, list) or any(not isinstance(item, Mapping) for item in items):
            raise ContractError(f"execution audit {key} must be an object array")
    return {
        "scientific_deviation_count": len(value["scientific_deviations"]),
        "resolved_infrastructure_incident_count": len(value["resolved_infrastructure_incidents"]),
        "unresolved_infrastructure_incident_count": len(
            value["unresolved_infrastructure_incidents"]
        ),
        "infrastructure_missing_key_count": len(value["infrastructure_missing_keys"]),
    }


def _audit_command(args: argparse.Namespace) -> None:
    value = {
        "schema": "switchdoor-stage6-preflight-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "population": audit_population(),
        "design": audit_design(),
        "exact_challenge": audit_exact_challenge(),
    }
    if args.output:
        write_json_new(args.output, value)
    else:
        print(json.dumps(value, indent=2, sort_keys=True))


def _freeze_command(args: argparse.Namespace) -> None:
    _require_fresh_distinct_outputs(
        [args.output, args.root_manifest, args.schedule], inputs=[args.runtime]
    )
    value = build_freeze(args.runtime)
    reject_outputs_within_directory(
        [args.output, args.root_manifest, args.schedule],
        value["runtime"]["state_root"],
        label="durable state_root",
    )
    manifest = {
        "schema": "switchdoor-stage6-root-manifest-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "rows": root_manifest_rows(),
        "row_count": 64,
        "population_semantic_sha256": population_semantic_sha256(),
    }
    write_json_new(args.root_manifest, manifest)
    write_json_new(args.schedule, schedule_manifest())
    write_json_new(args.output, value)


def _exact_command(args: argparse.Namespace) -> None:
    _require_fresh_distinct_outputs([args.output], inputs=[args.freeze])
    freeze = validate_freeze(read_json(args.freeze))
    reject_outputs_within_directory(
        [args.output], freeze["runtime"]["state_root"], label="durable state_root"
    )
    rows = exact_headroom_rows()
    _write_jsonl_new(args.output, jsonl_bytes(rows))


def _run_command(args: argparse.Namespace) -> None:
    _require_fresh_distinct_outputs(
        [args.output, args.execution_receipt], inputs=[args.runtime, args.freeze]
    )
    receipt = run_formal(
        runtime_path=args.runtime,
        freeze_path=args.freeze,
        trajectories_path=args.output,
        execution_receipt_path=args.execution_receipt,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


def _score_command(args: argparse.Namespace) -> None:
    _require_fresh_distinct_outputs(
        [args.output],
        inputs=[
            args.freeze,
            args.execution_receipt,
            args.trajectories,
            args.exact_headroom,
            args.execution_audit,
        ],
    )
    freeze = validate_freeze(read_json(args.freeze))
    reject_outputs_within_directory(
        [args.output], freeze["runtime"]["state_root"], label="durable state_root"
    )
    receipt = read_json(args.execution_receipt)
    validate_execution_receipt(
        receipt,
        freeze_path=args.freeze,
        trajectories_path=args.trajectories,
    )
    trajectories = read_jsonl(args.trajectories)
    if any(
        row.get("scientific_binding_id") != freeze["scientific_binding_id"] for row in trajectories
    ):
        raise ContractError("trajectory rows differ from the scoring freeze")
    exact = read_jsonl(args.exact_headroom)
    score = score_formal_panel(
        trajectories,
        exact,
        execution_incident_counts=_audit_counts(args.execution_audit),
    )
    write_json_new(args.output, score)


def _invalid_score_command(args: argparse.Namespace) -> None:
    inputs = [] if args.execution_audit is None else [args.execution_audit]
    _require_fresh_distinct_outputs([args.output], inputs=inputs)
    counts = None if args.execution_audit is None else _audit_counts(args.execution_audit)
    write_json_new(
        args.output,
        invalid_score(args.reason, execution_incident_counts=counts),
    )


def _valid_capsule_sources(
    args: argparse.Namespace, score: Mapping[str, object]
) -> dict[str, str | Path]:
    required = {
        "stage5_qualified_capsule": args.stage5_qualified_capsule,
        "stage4b_qualified_capsule": args.stage4b_qualified_capsule,
        "root_manifest": args.root_manifest,
        "formal_schedule": args.formal_schedule,
        "trajectory_rows": args.trajectories,
        "exact_headroom_rows": args.exact_headroom,
        "execution_audit": args.execution_audit,
    }
    if any(path is None for path in required.values()):
        raise ContractError("a valid capsule requires all nine registered source artifacts")
    freeze = validate_freeze(read_json(args.scientific_freeze))
    bindings = freeze["bindings"]
    if score.get("scientific_binding_id") != freeze["scientific_binding_id"]:
        raise ContractError("score belongs to another scientific freeze")
    if (
        file_sha256(required["stage5_qualified_capsule"])
        != bindings["stage5_qualified_capsule_sha256"]
        or file_sha256(required["stage4b_qualified_capsule"])
        != bindings["stage4b_qualified_capsule_sha256"]
    ):
        raise ContractError("capsule upstream artifacts differ from the freeze")
    expected_manifest = {
        "schema": "switchdoor-stage6-root-manifest-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "rows": root_manifest_rows(),
        "row_count": 64,
        "population_semantic_sha256": population_semantic_sha256(),
    }
    if read_json(required["root_manifest"]) != expected_manifest:
        raise ContractError("root manifest differs from the registered population")
    if read_json(required["formal_schedule"]) != schedule_manifest():
        raise ContractError("formal schedule differs from the registered design")
    execution_receipt = read_json(args.execution_receipt)
    validate_execution_receipt(
        execution_receipt,
        freeze_path=args.scientific_freeze,
        trajectories_path=required["trajectory_rows"],
    )
    incident_counts = score.get("incident_counts")
    if not isinstance(incident_counts, Mapping) or dict(incident_counts) != _audit_counts(
        required["execution_audit"]
    ):
        raise ContractError("valid score lacks its execution incident counts")
    replayed = score_formal_panel(
        read_jsonl(required["trajectory_rows"]),
        read_jsonl(required["exact_headroom_rows"]),
        execution_incident_counts=incident_counts,
    )
    if canonical_sha256(replayed) != canonical_sha256(score):
        raise ContractError("score does not replay from the supplied raw artifacts")
    return required


def _capsule_command(args: argparse.Namespace) -> None:
    score = read_json(args.score)
    base_paths = {
        "scientific_freeze": args.scientific_freeze,
        "execution_receipt": args.execution_receipt,
    }
    valid = score.get("result_state") != "INVALID_EXECUTION_CONTRACT"
    if valid:
        source_paths = {**base_paths, **_valid_capsule_sources(args, score)}
        freeze = validate_freeze(read_json(args.scientific_freeze))
        reject_outputs_within_directory(
            [args.output], freeze["runtime"]["state_root"], label="durable state_root"
        )
    else:
        valid_only = (
            args.stage5_qualified_capsule,
            args.stage4b_qualified_capsule,
            args.root_manifest,
            args.formal_schedule,
            args.trajectories,
            args.exact_headroom,
            args.execution_audit,
        )
        if any(path is not None for path in valid_only):
            raise ContractError("an invalid capsule forbids valid-only source artifacts")
        source_paths = base_paths
        reject_outputs_within_directory(
            [args.output],
            _source_state_root(args.scientific_freeze),
            label="durable state_root",
        )
    _require_fresh_distinct_outputs(
        [args.output],
        inputs=[args.score, *[path for path in source_paths.values()]],
    )
    capsule = build_capsule(
        score,
        source_receipts={key: file_sha256(path) for key, path in source_paths.items()},
    )
    write_capsule(args.output, capsule)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-stage6")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser(
        "audit", help="replay model-free population, design and exact-challenge audits"
    )
    audit.add_argument("--output")
    audit.set_defaults(func=_audit_command)

    freeze = subparsers.add_parser("freeze", help="bind upstream qualified bytes and the roster")
    freeze.add_argument("--runtime", required=True)
    freeze.add_argument("--output", required=True)
    freeze.add_argument("--root-manifest", required=True)
    freeze.add_argument("--schedule", required=True)
    freeze.set_defaults(func=_freeze_command)

    exact = subparsers.add_parser(
        "exact-challenge", help="write the 64-root model-free continuous headroom assay"
    )
    exact.add_argument("--freeze", required=True)
    exact.add_argument("--output", required=True)
    exact.set_defaults(func=_exact_command)

    run = subparsers.add_parser("run", help="execute all 1536 frozen episode rows")
    run.add_argument("--runtime", required=True)
    run.add_argument("--freeze", required=True)
    run.add_argument("--output", required=True, help="formal trajectory JSONL")
    run.add_argument("--execution-receipt", required=True)
    run.set_defaults(func=_run_command)

    score = subparsers.add_parser("score", help="independently replay and score the fixed panel")
    score.add_argument("--freeze", required=True)
    score.add_argument("--execution-receipt", required=True)
    score.add_argument("--trajectories", required=True)
    score.add_argument("--exact-headroom", required=True)
    score.add_argument("--execution-audit", required=True)
    score.add_argument("--output", required=True)
    score.set_defaults(func=_score_command)

    invalid = subparsers.add_parser(
        "invalid-score", help="write one registered aggregate invalid result"
    )
    invalid.add_argument("--reason", required=True, choices=sorted(INVALID_REASON_CODES))
    invalid.add_argument("--execution-audit")
    invalid.add_argument("--output", required=True)
    invalid.set_defaults(func=_invalid_score_command)

    capsule = subparsers.add_parser("capsule", help="project only bounded aggregates for return")
    capsule.add_argument("--score", required=True)
    capsule.add_argument("--scientific-freeze", required=True)
    capsule.add_argument("--stage5-qualified-capsule")
    capsule.add_argument("--stage4b-qualified-capsule")
    capsule.add_argument("--root-manifest")
    capsule.add_argument("--formal-schedule")
    capsule.add_argument("--execution-receipt", required=True)
    capsule.add_argument("--trajectories")
    capsule.add_argument("--exact-headroom")
    capsule.add_argument("--execution-audit")
    capsule.add_argument("--output", required=True)
    capsule.set_defaults(func=_capsule_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        args.func(args)
    except (
        ContractError,
        InfrastructureError,
        UpstreamABContractError,
        UpstreamStage5ContractError,
        UpstreamStage5InfrastructureError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


__all__ = ["build_parser", "main"]
