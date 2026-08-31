"""Small CLI for the Stage 7B scientific artifact chain."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .capsule import build_invalid_capsule, validate_capsule
from .claims import build_first_final_claim_set
from .config import ARM_ROWS, PROTOCOL_ID, load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    read_json,
    read_jsonl,
    write_bytes_new,
    write_json_new,
)
from .design import (
    build_confirmation_roster,
    build_exclusion_union,
    build_root_manifest,
    validate_confirmation_roster,
    validate_exclusion_union,
    validate_root_manifest,
)
from .diagnostic import validate_diagnostic_summary
from .formal import preflight_formal_output_dir, run_formal_evaluation
from .ledger import (
    build_claim_ledger_snapshot,
    initialize_claim_ledger,
    run_claimed_trace,
    validate_claim_ledger_snapshot,
)
from .locking import (
    build_model_roster_lock,
    build_new_training_receipts,
    build_stage7_checkpoint_registry,
    build_training_roster,
    build_upstream_binding,
)
from .scoring import validate_score
from .source_identity import build_core_source_manifest, validate_core_source_manifest


def _print(value: Mapping[str, Any]) -> None:
    print(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False))


def _receipt_rows(path: str | Path) -> list[Mapping[str, Any]]:
    value = read_json(path)
    rows = value.get("receipts")
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        raise ContractError("training receipt set must contain a receipts array")
    return rows


def _write_jsonl_new(path: str | Path, rows: list[Mapping[str, Any]]) -> None:
    payload = b"".join(canonical_json_bytes(dict(row)) + b"\n" for row in rows)
    write_bytes_new(path, payload)


def _require_new_outputs(*paths: str | Path) -> None:
    resolved = [Path(path).resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ContractError("formal output paths must be distinct")
    if any(path.exists() for path in resolved):
        raise ContractError("refusing to start with an existing formal output")


def _runtime_adapter(spec: str, runtime_config: str | Path) -> Any:
    if ":" not in spec:
        raise ContractError("runtime adapter must use module:factory syntax")
    module_name, attribute = spec.split(":", 1)
    if not module_name or not attribute:
        raise ContractError("runtime adapter must use module:factory syntax")
    try:
        factory = getattr(importlib.import_module(module_name), attribute)
        adapter = factory(read_json(runtime_config))
    except (
        ImportError,
        AttributeError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise InfrastructureError("failed to construct the server runtime adapter") from exc
    return adapter


def _claimed_trace_runner(spec: str, runtime_config: str | Path) -> Any:
    runner = _runtime_adapter(spec, runtime_config)
    if not callable(runner):
        raise InfrastructureError("claimed-trace runner factory did not return a callable")
    return runner


def _cmd_audit_config(_: argparse.Namespace) -> None:
    config = load_config()
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "scientific_config_sha256": scientific_config_sha256(),
            "formal_model_result": config["formal_model_result"],
            "independent_roots": config["population"]["confirmation"]["roots"],
            "episode_rows": config["population"]["confirmation"]["episode_rows"],
            "arm_rows": ARM_ROWS,
            "status": "SCIENTIFIC_CONFIG_VALID",
        }
    )


def _cmd_training_roster(args: argparse.Namespace) -> None:
    write_json_new(args.output, build_training_roster())


def _cmd_core_source_manifest(args: argparse.Namespace) -> None:
    write_json_new(args.output, build_core_source_manifest())


def _cmd_upstream_binding(args: argparse.Namespace) -> None:
    value = build_upstream_binding(
        stage7_scientific_config=read_json(args.stage7_scientific_config),
        stage7_scientific_freeze=read_json(args.stage7_scientific_freeze),
        stage7_formal_score=read_json(args.stage7_formal_score),
        stage7_result_capsule=read_json(args.stage7_result_capsule),
        stage7_execution_source_receipt=read_json(args.stage7_execution_source_receipt),
        stage7_confirmation_manifest=read_json(args.stage7_confirmation_manifest),
        stage7_checkpoint_registry=read_json(args.stage7_checkpoint_registry),
        stage7_historical_union=read_json(args.stage7_historical_union),
        stage7_selection_lock=read_json(args.stage7_selection_lock),
    )
    write_json_new(args.output, value)


def _cmd_model_lock(args: argparse.Namespace) -> None:
    value = build_model_roster_lock(
        upstream=read_json(args.upstream),
        new_training_receipts=_receipt_rows(args.training_receipts),
        stage7_scientific_config=read_json(args.stage7_scientific_config),
        stage7_checkpoint_registry=read_json(args.stage7_checkpoint_registry),
        stage7_scientific_freeze=read_json(args.stage7_scientific_freeze),
        stage7_formal_score=read_json(args.stage7_formal_score),
        stage7_result_capsule=read_json(args.stage7_result_capsule),
        stage7_execution_source_receipt=read_json(args.stage7_execution_source_receipt),
        stage7_confirmation_manifest=read_json(args.stage7_confirmation_manifest),
        stage7_historical_union=read_json(args.stage7_historical_union),
        stage7_selection_lock=read_json(args.stage7_selection_lock),
        core_source_manifest=validate_core_source_manifest(read_json(args.core_source_manifest)),
    )
    write_json_new(args.output, value)


def _cmd_stage7_checkpoint_registry(args: argparse.Namespace) -> None:
    value = build_stage7_checkpoint_registry(
        stage7_scientific_freeze=read_json(args.stage7_scientific_freeze),
        stage7_selection_lock=read_json(args.stage7_selection_lock),
        confirmation_training_receipts=_receipt_rows(args.confirmation_training_receipts),
    )
    write_json_new(args.output, value)


def _cmd_new_training_receipts(args: argparse.Namespace) -> None:
    receipts = build_new_training_receipts(
        stage7_training_receipts=_receipt_rows(args.stage7_training_receipts),
        upstream=read_json(args.upstream),
        stage7_checkpoint_registry=read_json(args.stage7_checkpoint_registry),
        stage7_scientific_freeze=read_json(args.stage7_scientific_freeze),
        stage7_selection_lock=read_json(args.stage7_selection_lock),
    )
    write_json_new(args.output, {"receipts": receipts})


def _cmd_build_exclusions(args: argparse.Namespace) -> None:
    value = build_exclusion_union(
        stage7_historical_union=read_json(args.stage7_historical_union),
        stage7_confirmation_manifest=read_json(args.stage7_confirmation_manifest),
        stage7_selection_lock=read_json(args.stage7_selection_lock),
    )
    write_json_new(args.output, value)


def _cmd_audit_exclusions(args: argparse.Namespace) -> None:
    value = validate_exclusion_union(
        read_json(args.exclusions),
        stage7_historical_union=read_json(args.stage7_historical_union),
        stage7_confirmation_manifest=read_json(args.stage7_confirmation_manifest),
        stage7_selection_lock=read_json(args.stage7_selection_lock),
    )
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "l2_canonical_orbits": len(value["l2_canonical_orbit_ids"]),
            "l3_canonical_orbits": len(value["l3_canonical_orbit_ids"]),
            "status": "HISTORICAL_EXCLUSION_UNION_VALID",
        }
    )


def _cmd_audit_roots(args: argparse.Namespace) -> None:
    value = validate_root_manifest(
        read_json(args.roots),
        exclusion_union=read_json(args.exclusions),
        model_roster_lock=read_json(args.model_lock),
    )
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "root_count": len(value["roots"]),
            "status": "FRESH_CONFIRMATION_ROOTS_VALID",
        }
    )


def _cmd_generate_roots(args: argparse.Namespace) -> None:
    value = build_root_manifest(
        exclusion_union=read_json(args.exclusions),
        model_roster_lock=read_json(args.model_lock),
    )
    write_json_new(args.output, value)


def _cmd_design(args: argparse.Namespace) -> None:
    roster = build_confirmation_roster(
        root_manifest=read_json(args.roots),
        exclusion_union=read_json(args.exclusions),
        model_roster_lock=read_json(args.model_lock),
    )
    write_json_new(args.output, roster)


def _cmd_validate_roster(args: argparse.Namespace) -> None:
    value = validate_confirmation_roster(
        read_json(args.roster),
        root_manifest=read_json(args.roots),
        model_roster_lock=read_json(args.model_lock),
    )
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "root_count": value["root_count"],
            "block_count": value["block_count"],
            "episode_row_count": value["episode_row_count"],
            "confirmation_roster_sha256": value["confirmation_roster_sha256"],
            "status": "CONFIRMATION_ROSTER_VALID",
        }
    )


def _cmd_first_final_claims(args: argparse.Namespace) -> None:
    value = build_first_final_claim_set(roster=read_json(args.roster))
    write_json_new(args.output, value)


def _cmd_init_claim_ledger(args: argparse.Namespace) -> None:
    result = initialize_claim_ledger(
        args.ledger,
        roster=read_json(args.roster),
        first_final_claims=read_json(args.first_final_claims),
    )
    _print(result)


def _cmd_run_claimed_trace(args: argparse.Namespace) -> None:
    runner = _claimed_trace_runner(args.runner_adapter, args.runner_config)
    receipt = run_claimed_trace(
        args.ledger,
        row_id=args.row_id,
        compute=lambda row_id: runner(row_id),
    )
    _print(receipt)


def _cmd_export_claim_ledger(args: argparse.Namespace) -> None:
    _require_new_outputs(
        args.raw_traces_output,
        args.finalization_receipts_output,
        args.snapshot_output,
    )
    snapshot, traces, receipts = build_claim_ledger_snapshot(args.ledger)
    validate_claim_ledger_snapshot(
        snapshot,
        first_final_claims=read_json(args.first_final_claims),
        roster=read_json(args.roster),
        finalization_receipts=receipts,
        raw_traces=traces,
    )
    _write_jsonl_new(args.raw_traces_output, traces)
    _write_jsonl_new(args.finalization_receipts_output, receipts)
    write_json_new(args.snapshot_output, snapshot)


def _cmd_validate_score(args: argparse.Namespace) -> None:
    score = validate_score(read_json(args.score))
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "score_sha256": score["score_sha256"],
            "result_state": score["result_state"],
            "factor_attribution": score["factor_attribution"],
            "status": "SCORE_STRUCTURE_VALID",
        }
    )


def _cmd_formal_evaluate(args: argparse.Namespace) -> None:
    preflight_formal_output_dir(args.output_dir)
    result = run_formal_evaluation(
        raw_traces=read_jsonl(args.raw_traces),
        first_final_claims=read_json(args.first_final_claims),
        finalization_receipts=read_jsonl(args.finalization_receipts),
        claim_ledger_snapshot=read_json(args.claim_ledger_snapshot),
        roster=read_json(args.roster),
        root_manifest=read_json(args.roots),
        exclusion_union=read_json(args.exclusions),
        model_roster_lock=read_json(args.model_lock),
        upstream_binding=read_json(args.upstream),
        new_training_receipts=_receipt_rows(args.training_receipts),
        stage7_scientific_config=read_json(args.stage7_scientific_config),
        stage7_checkpoint_registry=read_json(args.stage7_checkpoint_registry),
        stage7_scientific_freeze=read_json(args.stage7_scientific_freeze),
        stage7_formal_score=read_json(args.stage7_formal_score),
        stage7_result_capsule=read_json(args.stage7_result_capsule),
        stage7_execution_source_receipt=read_json(args.stage7_execution_source_receipt),
        stage7_historical_union=read_json(args.stage7_historical_union),
        stage7_confirmation_manifest=read_json(args.stage7_confirmation_manifest),
        stage7_selection_lock=read_json(args.stage7_selection_lock),
        core_source_manifest=read_json(args.core_source_manifest),
        runtime_adapter_spec=args.runtime_adapter,
        runtime_config=args.runtime_config,
        incidents_and_deviations=read_json(args.incidents),
        output_dir=args.output_dir,
    )
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "formal_run_receipt_sha256": result.receipt["formal_run_receipt_sha256"],
            "capsule_sha256": result.capsule["capsule_sha256"],
            "result_state": result.score["result_state"],
            "status": "FORMAL_EVALUATION_COMPLETE",
        }
    )


def _cmd_validate_diagnostic(args: argparse.Namespace) -> None:
    value = validate_diagnostic_summary(read_json(args.diagnostic_summary))
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "diagnostic_summary_sha256": value["diagnostic_summary_sha256"],
            "diagnostic_status": value["diagnostic_status"],
            "status": "PRIVATE_DIAGNOSTIC_SUMMARY_VALID",
        }
    )


def _cmd_invalid_capsule(args: argparse.Namespace) -> None:
    source = read_json(args.invalid_report)
    required = {"available_provenance", "reason_codes", "incidents_and_deviations"}
    if set(source) != required:
        raise ContractError("invalid report fields are missing or extra")
    result = build_invalid_capsule(
        available_provenance=source["available_provenance"],
        reason_codes=source["reason_codes"],
        incidents=source["incidents_and_deviations"],
    )
    write_json_new(args.output, result)


def _cmd_validate_capsule(args: argparse.Namespace) -> None:
    value = validate_capsule(read_json(args.capsule))
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "capsule_sha256": value["capsule_sha256"],
            "result_state": value["result_state"],
            "status": "BOUNDED_RESULT_CAPSULE_VALID",
        }
    )


def _cmd_smoke(_: argparse.Namespace) -> None:
    _print(
        {
            "protocol_id": PROTOCOL_ID,
            "scientific_config_sha256": scientific_config_sha256(),
            "new_vcost_jobs": build_training_roster()["job_count"],
            "episode_rows": sum(ARM_ROWS.values()),
            "model_calls_made": 0,
            "formal_model_result": False,
            "status": "MODEL_FREE_REFERENCE_SMOKE_VALID",
        }
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    command = subparsers.add_parser("audit-config")
    command.set_defaults(func=_cmd_audit_config)

    command = subparsers.add_parser("training-roster")
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_training_roster)

    command = subparsers.add_parser("core-source-manifest")
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_core_source_manifest)

    command = subparsers.add_parser("upstream-binding")
    command.add_argument("--stage7-scientific-config", required=True)
    command.add_argument("--stage7-scientific-freeze", required=True)
    command.add_argument("--stage7-formal-score", required=True)
    command.add_argument("--stage7-result-capsule", required=True)
    command.add_argument("--stage7-execution-source-receipt", required=True)
    command.add_argument("--stage7-confirmation-manifest", required=True)
    command.add_argument("--stage7-checkpoint-registry", required=True)
    command.add_argument("--stage7-historical-union", required=True)
    command.add_argument("--stage7-selection-lock", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_upstream_binding)

    command = subparsers.add_parser("model-lock")
    command.add_argument("--upstream", required=True)
    command.add_argument("--training-receipts", required=True)
    command.add_argument("--stage7-scientific-config", required=True)
    command.add_argument("--stage7-checkpoint-registry", required=True)
    command.add_argument("--stage7-scientific-freeze", required=True)
    command.add_argument("--stage7-formal-score", required=True)
    command.add_argument("--stage7-result-capsule", required=True)
    command.add_argument("--stage7-execution-source-receipt", required=True)
    command.add_argument("--stage7-confirmation-manifest", required=True)
    command.add_argument("--stage7-historical-union", required=True)
    command.add_argument("--stage7-selection-lock", required=True)
    command.add_argument("--core-source-manifest", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_model_lock)

    command = subparsers.add_parser("stage7-checkpoint-registry")
    command.add_argument("--stage7-scientific-freeze", required=True)
    command.add_argument("--stage7-selection-lock", required=True)
    command.add_argument("--confirmation-training-receipts", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_stage7_checkpoint_registry)

    command = subparsers.add_parser("new-training-receipts")
    command.add_argument("--stage7-training-receipts", required=True)
    command.add_argument("--upstream", required=True)
    command.add_argument("--stage7-checkpoint-registry", required=True)
    command.add_argument("--stage7-scientific-freeze", required=True)
    command.add_argument("--stage7-selection-lock", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_new_training_receipts)

    command = subparsers.add_parser("build-exclusions")
    command.add_argument("--stage7-historical-union", required=True)
    command.add_argument("--stage7-confirmation-manifest", required=True)
    command.add_argument("--stage7-selection-lock", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_build_exclusions)

    command = subparsers.add_parser("audit-exclusions")
    command.add_argument("--exclusions", required=True)
    command.add_argument("--stage7-historical-union", required=True)
    command.add_argument("--stage7-confirmation-manifest", required=True)
    command.add_argument("--stage7-selection-lock", required=True)
    command.set_defaults(func=_cmd_audit_exclusions)

    command = subparsers.add_parser("audit-roots")
    command.add_argument("--roots", required=True)
    command.add_argument("--exclusions", required=True)
    command.add_argument("--model-lock", required=True)
    command.set_defaults(func=_cmd_audit_roots)

    command = subparsers.add_parser("generate-roots")
    command.add_argument("--exclusions", required=True)
    command.add_argument("--model-lock", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_generate_roots)

    command = subparsers.add_parser("design")
    command.add_argument("--roots", required=True)
    command.add_argument("--exclusions", required=True)
    command.add_argument("--model-lock", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_design)

    command = subparsers.add_parser("validate-roster")
    command.add_argument("--roster", required=True)
    command.add_argument("--roots", required=True)
    command.add_argument("--model-lock", required=True)
    command.set_defaults(func=_cmd_validate_roster)

    command = subparsers.add_parser("first-final-claims")
    command.add_argument("--roster", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_first_final_claims)

    command = subparsers.add_parser("init-claim-ledger")
    command.add_argument("--roster", required=True)
    command.add_argument("--first-final-claims", required=True)
    command.add_argument("--ledger", required=True)
    command.set_defaults(func=_cmd_init_claim_ledger)

    command = subparsers.add_parser("run-claimed-trace")
    command.add_argument("--ledger", required=True)
    command.add_argument("--row-id")
    command.add_argument("--runner-adapter", required=True)
    command.add_argument("--runner-config", required=True)
    command.set_defaults(func=_cmd_run_claimed_trace)

    command = subparsers.add_parser("export-claim-ledger")
    command.add_argument("--ledger", required=True)
    command.add_argument("--roster", required=True)
    command.add_argument("--first-final-claims", required=True)
    command.add_argument("--raw-traces-output", required=True)
    command.add_argument("--finalization-receipts-output", required=True)
    command.add_argument("--snapshot-output", required=True)
    command.set_defaults(func=_cmd_export_claim_ledger)

    command = subparsers.add_parser("formal-evaluate")
    command.add_argument("--raw-traces", required=True)
    command.add_argument("--first-final-claims", required=True)
    command.add_argument("--finalization-receipts", required=True)
    command.add_argument("--claim-ledger-snapshot", required=True)
    command.add_argument("--roster", required=True)
    command.add_argument("--roots", required=True)
    command.add_argument("--exclusions", required=True)
    command.add_argument("--model-lock", required=True)
    command.add_argument("--upstream", required=True)
    command.add_argument("--training-receipts", required=True)
    command.add_argument("--stage7-scientific-config", required=True)
    command.add_argument("--stage7-checkpoint-registry", required=True)
    command.add_argument("--stage7-scientific-freeze", required=True)
    command.add_argument("--stage7-formal-score", required=True)
    command.add_argument("--stage7-result-capsule", required=True)
    command.add_argument("--stage7-execution-source-receipt", required=True)
    command.add_argument("--stage7-historical-union", required=True)
    command.add_argument("--stage7-confirmation-manifest", required=True)
    command.add_argument("--stage7-selection-lock", required=True)
    command.add_argument("--core-source-manifest", required=True)
    command.add_argument("--runtime-adapter", required=True)
    command.add_argument("--runtime-config", required=True)
    command.add_argument("--incidents", required=True)
    command.add_argument("--output-dir", required=True)
    command.set_defaults(func=_cmd_formal_evaluate)

    command = subparsers.add_parser("validate-score")
    command.add_argument("--score", required=True)
    command.set_defaults(func=_cmd_validate_score)

    command = subparsers.add_parser("validate-diagnostic")
    command.add_argument("--diagnostic-summary", required=True)
    command.set_defaults(func=_cmd_validate_diagnostic)

    command = subparsers.add_parser("invalid-capsule")
    command.add_argument("--invalid-report", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_invalid_capsule)

    command = subparsers.add_parser("validate-capsule")
    command.add_argument("--capsule", required=True)
    command.set_defaults(func=_cmd_validate_capsule)

    command = subparsers.add_parser("smoke")
    command.set_defaults(func=_cmd_smoke)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        args.func(args)
        return 0
    except (ContractError, InfrastructureError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


__all__ = ["main"]
