"""Server-facing command line for the registered R1D diagnostic."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import torch

from .collision import (
    CollisionContractError,
    audit_exact_public_input_collisions,
    describe_near_public_input_pairs,
    unavailable_near_public_input_pairs,
    validate_exact_collision_groups_artifact,
    write_exact_collision_groups_jsonl,
)
from .config import (
    ADAPTER_SEEDS,
    GRADIENT_CLIP_NORM,
    LEARNING_RATE,
    LINEAGE_SEEDS,
    MILESTONES,
    OPTIMIZER_UPDATES,
    PANEL_SIZES,
    PARENT_CONFIG_SHA256,
    PARENT_GIT_COMMIT,
    PARENT_PROTOCOL_ID,
    PROTOCOL_ID,
    SELECTION_SEED,
    WEIGHT_DECAY,
    load_config,
    scientific_config_sha256,
)
from .contracts import (
    DiagnosticContractError,
    canonical_json_bytes,
    read_json,
    sha256_bytes,
    sha256_file,
    write_json,
)
from .provenance import BoundDiagnosticRuntime, bind_diagnostic_runtime
from .selection import SelectionContractError, select_nested_train_roots, selected_root_ids
from .training import (
    DiagnosticRun,
    build_training_plan,
    freeze_checkpoint_registry,
    load_checkpoint_registry,
    load_diagnostic_checkpoint,
    train_diagnostic_job,
)


def _emit(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))


def _paths(bound: BoundDiagnosticRuntime) -> dict[str, Path]:
    root = bound.output_root
    return {
        "binding": root / "artifacts" / "parent_binding.json",
        "selection": root / "artifacts" / "root_panels.json",
        "collision_groups": root / "artifacts" / "exact_collision_groups.jsonl",
        "collision": root / "results" / "collision_summary.json",
        "near": root / "results" / "near_collision_description.json",
        "registry": root / "artifacts" / "checkpoint_registry.json",
        "evaluation": root / "results" / "evaluation.json",
        "evaluation_dir": root / "results" / "evaluation_rows",
        "final": root / "results" / "final_report.json",
        "checkpoints": root / "checkpoints",
        "train_summaries": root / "results" / "training",
    }


def _write_or_verify_json(path: Path, value: dict[str, Any]) -> Path:
    if path.exists():
        if canonical_json_bytes(read_json(path)) != canonical_json_bytes(value):
            raise DiagnosticContractError(f"immutable artifact differs: {path}")
        return path
    return write_json(path, value)


def _binding_artifact(
    bound: BoundDiagnosticRuntime,
    config: dict[str, Any],
) -> tuple[dict[str, Any], Path]:
    value = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(config),
        "parent": dict(bound.binding_receipt),
    }
    value["content_sha256"] = sha256_bytes(canonical_json_bytes(value))
    path = _write_or_verify_json(_paths(bound)["binding"], value)
    return value, path


def _selection_artifact(
    bound: BoundDiagnosticRuntime,
    config: dict[str, Any],
) -> tuple[dict[str, Any], Path]:
    receipt = select_nested_train_roots(
        bound.train_roots,
        protocol_id=PROTOCOL_ID,
        source_protocol_id=PARENT_PROTOCOL_ID,
        selection_seed=SELECTION_SEED,
        train_manifest_sha256=bound.store.receipt["root_manifest_sha256"],
        expected_train_root_count=4096,
        topology_order=config["data"]["selector"]["registered_orders"]["topology_family"],
        d4_orientation_order=config["data"]["selector"]["registered_orders"]["d4_orientation"],
        palette_order=config["data"]["selector"]["registered_orders"]["palette_slot_permutation"],
    )
    path = _write_or_verify_json(_paths(bound)["selection"], receipt)
    return receipt, path


def _bind(args: argparse.Namespace) -> tuple[BoundDiagnosticRuntime, dict[str, Any]]:
    config = load_config(args.config)
    bound = bind_diagnostic_runtime(args.runtime)
    _binding_artifact(bound, config)
    return bound, config


def _training_plan() -> tuple[DiagnosticRun, ...]:
    return build_training_plan(
        panel_sizes=PANEL_SIZES,
        lineage_seeds=LINEAGE_SEEDS,
        adapter_seeds=ADAPTER_SEEDS,
    )


def _command_validate(args: argparse.Namespace) -> None:
    bound, config = _bind(args)
    binding, path = _binding_artifact(bound, config)
    _emit(
        {
            "status": "valid",
            "binding_path": str(path),
            "binding_sha256": sha256_file(path),
            "content_sha256": binding["content_sha256"],
        }
    )


def _command_select(args: argparse.Namespace) -> None:
    bound, config = _bind(args)
    selection, path = _selection_artifact(bound, config)
    _emit(
        {
            "status": "complete",
            "selection_path": str(path),
            "selection_file_sha256": sha256_file(path),
            "selection_sha256": selection["selection_sha256"],
            "panel_counts": {
                key: value["root_count"] for key, value in selection["panels"].items()
            },
        }
    )


def _command_collisions(args: argparse.Namespace) -> None:
    bound, config = _bind(args)
    selection, _selection_path = _selection_artifact(bound, config)
    paths = _paths(bound)
    scales = {seed: predictor.residual_scale for seed, predictor in bound.predictors.items()}
    report = audit_exact_public_input_collisions(
        bound.store,
        residual_scale_by_lineage=scales,
        chunk_roots=args.chunk_roots,
        max_examples=args.max_examples,
    )
    raw_receipt = write_exact_collision_groups_jsonl(
        paths["collision_groups"], report, overwrite=True
    )
    summary = dict(report)
    summary.pop("complete_duplicate_groups")
    summary["complete_groups_artifact"] = raw_receipt
    summary["scientific_config_sha256"] = scientific_config_sha256(config)
    summary["parent_binding_content_sha256"] = bound.binding_receipt["content_sha256"]
    write_json(paths["collision"], summary, overwrite=True)

    panel_32 = selected_root_ids(selection, 32)
    if args.skip_near:
        near = unavailable_near_public_input_pairs(
            bound.store,
            root_ids=panel_32,
            parent_tau=bound.neutral_tau,
            reason="server_declared_cost_skip_before_near_execution",
        )
    else:
        near = describe_near_public_input_pairs(
            bound.store,
            root_ids=panel_32,
            residual_scale_by_lineage=scales,
            parent_tau=bound.neutral_tau,
        )
    write_json(paths["near"], near, overwrite=True)
    _emit(
        {
            "status": "complete",
            "exact_summary": str(paths["collision"]),
            "exact_hard_gate": summary["hard_gate"],
            "complete_groups": raw_receipt,
            "near_status": near["status"],
            "near_pair_count": near.get("near_pair_count"),
        }
    )


def _existing_checkpoint_matches(
    path: Path,
    *,
    run: DiagnosticRun,
    root_ids: tuple[str, ...],
    config_sha256: str,
    selection_sha256: str,
    bound: BoundDiagnosticRuntime,
) -> dict[str, Any]:
    _adapter, receipt, digest = load_diagnostic_checkpoint(path, device="cpu")
    if (
        receipt.get("run_id") != run.run_id
        or receipt.get("run")
        != {
            "panel_size": run.panel_size,
            "lineage_seed": run.lineage_seed,
            "adapter_seed": run.adapter_seed,
        }
        or receipt.get("root_ids") != sorted(root_ids)
        or receipt.get("scientific_config_sha256") != config_sha256
        or receipt.get("panel_manifest_sha256") != selection_sha256
        or receipt.get("parent", {}).get("confirmation_report_sha256") != bound.parent_report_sha256
    ):
        raise DiagnosticContractError("existing terminal checkpoint belongs to another run")
    return {"run_id": run.run_id, "status": receipt["status"], "sha256": digest}


def _command_train(args: argparse.Namespace) -> None:
    bound, config = _bind(args)
    selection, selection_path = _selection_artifact(bound, config)
    config_sha = scientific_config_sha256(config)
    panel_size = 16 if args.tier == "train16" else 32
    root_ids = selected_root_ids(selection, panel_size)
    runs = [run for run in _training_plan() if run.panel_size == panel_size]
    if args.run_id is not None:
        runs = [run for run in runs if run.run_id == args.run_id]
        if len(runs) != 1:
            raise DiagnosticContractError("--run-id is not registered in the requested tier")
    paths = _paths(bound)
    outcomes: list[dict[str, Any]] = []
    for run in runs:
        checkpoint = paths["checkpoints"] / f"{run.run_id}.pt"
        if checkpoint.exists():
            outcomes.append(
                _existing_checkpoint_matches(
                    checkpoint,
                    run=run,
                    root_ids=root_ids,
                    config_sha256=config_sha,
                    selection_sha256=sha256_file(selection_path),
                    bound=bound,
                )
            )
            continue
        result = train_diagnostic_job(
            protocol_id=PROTOCOL_ID,
            scientific_config_sha256=config_sha,
            parent_protocol_id=PARENT_PROTOCOL_ID,
            parent_config_sha256=PARENT_CONFIG_SHA256,
            parent_commit=PARENT_GIT_COMMIT,
            parent_result_sha256=bound.parent_report_sha256,
            panel_manifest_sha256=sha256_file(selection_path),
            run=run,
            root_ids=root_ids,
            bound_predictor=bound.predictors[run.lineage_seed],
            store=bound.store,
            checkpoint_path=checkpoint,
            updates=OPTIMIZER_UPDATES,
            learning_rate=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            gradient_clip_norm=GRADIENT_CLIP_NORM,
            milestones=MILESTONES,
            micro_roots=int(bound.runtime["microbatch_roots"]),
        )
        outcomes.append(
            {
                "run_id": run.run_id,
                "status": result.receipt["status"],
                "sha256": result.checkpoint_sha256,
            }
        )
    summary = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "tier": args.tier,
        "registered_tier_run_count": 15,
        "outcomes_in_this_invocation": outcomes,
        "performance_based_stop_used": False,
    }
    summary_path = paths["train_summaries"] / f"{args.tier}.json"
    write_json(summary_path, summary, overwrite=True)
    _emit({"status": "complete", "summary": str(summary_path), **summary})


def _checkpoint_paths(bound: BoundDiagnosticRuntime) -> list[Path]:
    return [_paths(bound)["checkpoints"] / f"{run.run_id}.pt" for run in _training_plan()]


def _command_freeze(args: argparse.Namespace) -> None:
    bound, _config = _bind(args)
    registry_path = _paths(bound)["registry"]
    if registry_path.exists():
        registry = load_checkpoint_registry(
            registry_path,
            expected_plan=_training_plan(),
            verify_checkpoints=True,
        )
        digest = registry["registry_sha256"]
    else:
        registry, digest = freeze_checkpoint_registry(
            checkpoint_paths=_checkpoint_paths(bound),
            expected_plan=_training_plan(),
            output_path=registry_path,
        )
    _emit(
        {
            "status": registry["status"],
            "registry_path": str(registry_path),
            "registry_sha256": digest,
            "complete_run_count": registry["complete_run_count"],
            "algorithmic_failure_count": registry["algorithmic_failure_count"],
        }
    )


def _command_evaluate(args: argparse.Namespace) -> None:
    from .evaluation import evaluate_checkpoint_registry

    bound, _config = _bind(args)
    selection, _selection_path = _selection_artifact(bound, load_config(args.config))
    registry = load_checkpoint_registry(
        _paths(bound)["registry"],
        expected_plan=_training_plan(),
        verify_checkpoints=True,
    )
    worlds = (
        {str(row["root_id"]): row["world"] for row in bound.train_roots} if bound.probes else None
    )
    report = evaluate_checkpoint_registry(
        registry=registry,
        root_ids_by_panel={size: selected_root_ids(selection, size) for size in PANEL_SIZES},
        bound_predictors=bound.predictors,
        store=bound.store,
        parent_tau=bound.neutral_tau,
        output_dir=_paths(bound)["evaluation_dir"],
        bound_probes=(bound.probes or None),
        worlds_by_root=worlds,
        overwrite=args.overwrite_derived,
    )
    write_json(
        _paths(bound)["evaluation"],
        report,
        overwrite=args.overwrite_derived,
    )
    _emit(
        {
            "status": "complete",
            "evaluation_path": str(_paths(bound)["evaluation"]),
            "registered_run_count": len(report["run_summaries"]),
        }
    )


def _command_aggregate(args: argparse.Namespace) -> None:
    from .evaluation import validate_evaluation_artifacts
    from .scoring import aggregate_diagnostic

    bound, config = _bind(args)
    selection, selection_path = _selection_artifact(bound, config)
    registry = load_checkpoint_registry(
        _paths(bound)["registry"],
        expected_plan=_training_plan(),
        verify_checkpoints=True,
    )
    collision = read_json(_paths(bound)["collision"])
    evaluation = read_json(_paths(bound)["evaluation"])
    near = read_json(_paths(bound)["near"])
    config_sha256 = scientific_config_sha256(config)
    selection_sha256 = sha256_file(selection_path)
    registry_sha256 = str(registry["registry_sha256"])
    expected_feature_sha256 = bound.store.receipt.get("receipt_sha256")
    if (
        registry.get("scientific_config_sha256") != config_sha256
        or registry.get("panel_manifest_sha256") != selection_sha256
        or registry.get("panel_root_ids")
        != {str(size): sorted(selected_root_ids(selection, size)) for size in PANEL_SIZES}
    ):
        raise DiagnosticContractError("aggregate registry/config/selection binding differs")
    if (
        evaluation.get("scientific_config_sha256") != config_sha256
        or evaluation.get("panel_manifest_sha256") != selection_sha256
        or evaluation.get("checkpoint_registry_sha256") != registry_sha256
        or evaluation.get("parent_train_feature_receipt_sha256") != expected_feature_sha256
    ):
        raise DiagnosticContractError("evaluation is not bound to the frozen diagnostic inputs")
    if (
        collision.get("scientific_config_sha256") != config_sha256
        or collision.get("parent_binding_content_sha256") != bound.binding_receipt["content_sha256"]
        or collision.get("source_train_feature_receipt_sha256") != expected_feature_sha256
    ):
        raise DiagnosticContractError("collision report is not bound to the frozen train input")
    if (
        near.get("audit") != "selected_32_root_real_tensor_near_public_input_description"
        or near.get("status") not in {"complete", "descriptive_near_collision_unavailable"}
        or near.get("descriptive_only") is not True
        or near.get("enters_hard_gate") is not False
        or near.get("source_train_feature_receipt_sha256") != expected_feature_sha256
        or near.get("selected_32_root_set_sha256")
        != sha256_bytes(canonical_json_bytes(sorted(selected_root_ids(selection, 32))))
        or near.get("parent_tau") != bound.neutral_tau
    ):
        raise DiagnosticContractError("near-collision descriptive artifact is invalid")
    collision_verification = validate_exact_collision_groups_artifact(collision)
    selected_root_strata = {
        str(row["root_id"]): str(row["stratum_id"]) for row in selection["panels"]["32"]["roots"]
    }
    evaluation_verification = validate_evaluation_artifacts(
        evaluation,
        registry=registry,
        expected_parent_tau=bound.neutral_tau,
        expected_root_strata=selected_root_strata,
        expected_symbolic_rows=tuple(
            row
            for row in bound.train_context_rows
            if str(row.get("root_id")) in selected_root_strata
        ),
    )
    result = aggregate_diagnostic(
        evaluation,
        exact_collision_report=collision,
        additional_validity=(
            collision_verification.get("status") == "verified"
            and evaluation_verification.get("status") == "verified"
        ),
    )
    state = result["result_state"]
    report = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": config_sha256,
        "parent_binding": dict(bound.binding_receipt),
        "selection_manifest_sha256": selection_sha256,
        "checkpoint_registry_sha256": registry_sha256,
        "collision_summary_sha256": sha256_file(_paths(bound)["collision"]),
        "collision_artifact_verification": collision_verification,
        "near_collision": {
            "path": str(_paths(bound)["near"]),
            "sha256": sha256_file(_paths(bound)["near"]),
            "status": near["status"],
            "descriptive_only": True,
        },
        "evaluation_sha256": sha256_file(_paths(bound)["evaluation"]),
        "evaluation_artifact_verification": evaluation_verification,
        "diagnostic": result,
        "next_step": config["next_step_mapping"][state],
        "claim_boundary": config["claim_boundary"],
        "reader_integration_authorized": False,
        "runtime_environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": bound.runtime["device"],
            "runtime_notes": bound.runtime["runtime_notes"],
        },
    }
    write_json(_paths(bound)["final"], report)
    _emit(
        {
            "status": state,
            "final_report": str(_paths(bound)["final"]),
            "next_step": report["next_step"],
            "reader_integration_authorized": False,
        }
    )


def _command_config_hash(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _emit(
        {
            "protocol_id": PROTOCOL_ID,
            "scientific_config_sha256": scientific_config_sha256(config),
        }
    )


def _command_smoke(_args: argparse.Namespace) -> None:
    config = load_config()
    plan = _training_plan()
    if len(plan) != 30 or len({run.run_id for run in plan}) != 30:
        raise DiagnosticContractError("diagnostic smoke training grid differs")
    _emit(
        {
            "status": "ready",
            "scientific_config_sha256": scientific_config_sha256(config),
            "registered_jobs": len(plan),
            "server_training_executed": False,
        }
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runtime", required=True, help="Runtime JSON with server paths")
    parser.add_argument("--config", help="Scientific config; defaults to the package config")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-r1d",
        description="Train-only SwitchDoor R1 small-panel/collision diagnostic",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, handler in (
        ("validate", _command_validate),
        ("select-roots", _command_select),
        ("freeze-checkpoints", _command_freeze),
        ("evaluate", _command_evaluate),
        ("aggregate", _command_aggregate),
    ):
        command = subparsers.add_parser(name)
        _add_common(command)
        command.set_defaults(handler=handler)
        if name == "evaluate":
            command.add_argument(
                "--overwrite-derived",
                action="store_true",
                help="Recompute deterministic evaluation artifacts without retraining",
            )

    collision = subparsers.add_parser("audit-collisions")
    _add_common(collision)
    collision.add_argument("--chunk-roots", type=int, default=8)
    collision.add_argument("--max-examples", type=int, default=16)
    collision.add_argument(
        "--skip-near",
        action="store_true",
        help="Record the optional near sensitivity as unavailable without running it",
    )
    collision.set_defaults(handler=_command_collisions)

    train = subparsers.add_parser("train")
    _add_common(train)
    train.add_argument("--tier", choices=("train16", "train32"), required=True)
    train.add_argument("--run-id", help="Run one registered job; omitted runs the whole tier")
    train.set_defaults(handler=_command_train)

    config_hash = subparsers.add_parser("config-hash")
    config_hash.add_argument("--config")
    config_hash.set_defaults(handler=_command_config_hash)
    smoke = subparsers.add_parser("smoke-contracts")
    smoke.set_defaults(handler=_command_smoke)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (CollisionContractError, DiagnosticContractError, SelectionContractError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
