from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    PANELS,
    SPLITS,
    ContractError,
    default_config_path,
    experiment_root,
    file_sha256,
    load_config,
    scientific_config_sha256,
    scientific_implementation_sha256,
    write_json,
)
from .data import generate_data, load_roots, verify_data
from .report import write_server_return
from .runner import iter_registered_rows, read_rows, replay_row, run_partition
from .scoring import (
    assemble_report_payload,
    invalidate_report_payload,
    score_panel,
    select_baseline,
)


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _values(value: list[str] | None, registered: tuple[str, ...]) -> tuple[str, ...]:
    if not value:
        return registered
    unknown = set(value) - set(registered)
    if unknown:
        raise ContractError(f"unregistered values: {sorted(unknown)}")
    return tuple(value)


def _load_json_value(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_mapping(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    value = _load_json_value(path)
    if not isinstance(value, dict):
        raise ContractError(f"expected a JSON object: {path}")
    return value


def _utc_timestamp(value: Any, *, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"missing {label} timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError(f"invalid {label} timestamp") from error
    if parsed.tzinfo is None:
        raise ContractError(f"{label} timestamp must include a UTC offset")
    return parsed.astimezone(UTC)


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=experiment_root(),
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "UNKNOWN"


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(experiment_root().resolve()))
    except ValueError:
        return f"<SERVER_ROOT>/{path.name}"


def _receipt(role: str, path: str | Path, producer: str) -> dict[str, Any]:
    value = Path(path)
    return {
        "logical_role": role,
        "present": value.is_file(),
        "source_status": "formal_original" if value.is_file() else "missing",
        "server_relative_path": _relative(value),
        "byte_size": value.stat().st_size if value.is_file() else None,
        "sha256": file_sha256(value) if value.is_file() else None,
        "producer": producer,
        "note": "server-retained evidence; only this Markdown is returned",
    }


def _runtime_metadata(
    path: str | Path | None,
    *,
    require_explicit_ledgers: bool = False,
) -> dict[str, Any]:
    supplied = _load_mapping(path)
    ledger_keys = ("engineering_adaptations", "protocol_deviations", "incidents")
    if require_explicit_ledgers:
        missing = [key for key in ledger_keys if key not in supplied]
        if path is None or missing:
            raise ContractError(
                "formal runtime metadata must explicitly provide engineering_adaptations, "
                "protocol_deviations, and incidents; use one ID=NONE record when empty"
            )
    result = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pytorch": "not_used",
        "cuda": "not_used",
        "device": supplied.get("device", "CPU_or_server_selected_symbolic_runtime"),
    }
    for key, value in supplied.items():
        if key not in result:
            result[key] = value
    for key, id_key in (
        ("engineering_adaptations", "adaptation_id"),
        ("protocol_deviations", "deviation_id"),
        ("incidents", "incident_id"),
    ):
        if key not in result:
            continue
        records = result[key]
        if (
            not isinstance(records, list)
            or not records
            or any(
                not isinstance(record, dict) or not str(record.get(id_key, "")).strip()
                for record in records
            )
        ):
            raise ContractError(f"runtime metadata {key} needs non-empty records with {id_key}")
    return result


def _has_real_deviation(runtime: dict[str, Any]) -> bool:
    deviations = runtime.get("protocol_deviations", [])
    return any(
        not isinstance(value, dict) or str(value.get("deviation_id", "")).strip().upper() != "NONE"
        for value in deviations
    )


def _validate_selection_receipt(
    config: dict[str, Any],
    panel: str,
    path: str | Path,
    *,
    selection_rows: list[str | Path] | None = None,
    base: str | Path | None = None,
) -> dict[str, Any]:
    value = _load_mapping(path)
    if (
        value.get("protocol_id") != config["protocol_id"]
        or value.get("config_sha256") != scientific_config_sha256(config)
        or value.get("panel") != panel
        or value.get("split") != "selection"
    ):
        raise ContractError(f"selection receipt identity mismatch for {panel}")
    if value.get("winner") not in config["statistics"]["selection_baseline_candidates"]:
        raise ContractError(f"selection receipt has an invalid winner for {panel}")
    if value.get("metric") != config["statistics"]["primary_metric"]:
        raise ContractError(f"selection receipt metric mismatch for {panel}")
    candidates = tuple(config["statistics"]["selection_baseline_candidates"])
    scores = value.get("candidate_scores")
    try:
        finite_scores = (
            isinstance(scores, dict)
            and set(scores) == set(candidates)
            and all(math.isfinite(float(scores[arm])) for arm in candidates)
        )
    except (TypeError, ValueError):
        finite_scores = False
    if not finite_scores:
        raise ContractError(f"selection receipt candidate scores are invalid for {panel}")
    tie_order = tuple(value.get("tie_order", ()))
    if tie_order != tuple(config["statistics"]["selection_tie_order"]):
        raise ContractError(f"selection receipt tie order changed for {panel}")
    expected_winner = max(
        candidates,
        key=lambda arm: (float(scores[arm]), -tie_order.index(arm)),
    )
    if value.get("winner") != expected_winner:
        raise ContractError(f"selection receipt winner does not follow scores for {panel}")
    if int(value.get("independent_root_dyads", -1)) != int(
        config["design"]["splits"]["selection"]["independent_root_dyad_count_per_panel"]
    ):
        raise ContractError(f"selection receipt root count mismatch for {panel}")
    checks = value.get("validity_checks")
    if (
        not isinstance(checks, list)
        or not checks
        or any(not isinstance(check, dict) or check.get("status") != "PASS" for check in checks)
    ):
        raise ContractError(f"selection receipt validity checks failed for {panel}")
    current_commit = _git_commit()
    if not str(value.get("package_git_commit", "")).strip():
        raise ContractError(f"selection receipt commit is missing for {panel}")
    current_implementation = scientific_implementation_sha256(config)
    if value.get("scientific_implementation_sha256") != current_implementation:
        raise ContractError(f"scientific implementation changed after selection for {panel}")
    value["confirmation_git_commit"] = current_commit
    value["git_commit_status"] = (
        "MATCH"
        if value["package_git_commit"] == current_commit
        else "CHANGED_WITH_IDENTICAL_SCIENTIFIC_IMPLEMENTATION"
    )
    row_files = value.get("selection_row_files")
    if (
        not isinstance(row_files, list)
        or not row_files
        or any(
            not isinstance(item, dict)
            or not str(item.get("path", "")).strip()
            or len(str(item.get("sha256", ""))) != 64
            or any(character not in "0123456789abcdef" for character in str(item["sha256"]))
            for item in row_files
        )
    ):
        raise ContractError(f"selection row receipts are missing for {panel}")
    _utc_timestamp(value.get("selected_at_utc"), label=f"{panel} selection")
    if selection_rows is not None:
        actual_hashes = sorted(file_sha256(path) for path in selection_rows)
        registered_hashes = sorted(str(item["sha256"]) for item in row_files)
        if actual_hashes != registered_hashes:
            raise ContractError(f"selection row file digest mismatch for {panel}")
        recomputed = select_baseline(
            config,
            panel,
            read_rows(selection_rows),
            base=base,
        )
        for key in (
            "protocol_id",
            "config_sha256",
            "panel",
            "split",
            "independent_root_dyads",
            "metric",
            "candidate_scores",
            "tie_order",
            "winner",
        ):
            if value.get(key) != recomputed.get(key):
                raise ContractError(
                    f"selection receipt differs from replayed rows for {panel}: {key}"
                )
    return value


def _confirmation_freshness(
    manifest: dict[str, Any],
    receipts: dict[str, dict[str, Any]],
) -> dict[str, str]:
    confirmation_times = {
        entry["panel"]: entry.get("generated_at_utc")
        for entry in manifest.get("partitions", [])
        if isinstance(entry, dict) and entry.get("split") == "confirmation"
    }
    selection_freeze_time = max(
        _utc_timestamp(receipts[panel].get("selected_at_utc"), label=f"{panel} selection")
        for panel in PANELS
    )
    for panel in PANELS:
        if panel not in confirmation_times or not confirmation_times[panel]:
            raise ContractError(f"missing confirmation generation receipt for {panel}")
        if (
            _utc_timestamp(confirmation_times[panel], label=f"{panel} confirmation generation")
            <= selection_freeze_time
        ):
            raise ContractError(
                f"{panel} confirmation was not generated after the global selection freeze"
            )
    return {panel: str(confirmation_times[panel]) for panel in PANELS}


def command_validate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _print(
        {
            "protocol_id": config["protocol_id"],
            "config_path": str(Path(args.config or default_config_path())),
            "config_sha256": scientific_config_sha256(config),
            "scientific_implementation_sha256": scientific_implementation_sha256(config),
            "status": "PASS",
        }
    )


def command_generate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if not args.split:
        raise ContractError("generate-data requires an explicit --split")
    if "confirmation" in args.split and len(args.split) != 1:
        raise ContractError("confirmation must be generated in a separate post-freeze command")
    _print(
        generate_data(
            config,
            base=args.base,
            panels=_values(args.panel, PANELS),
            splits=_values(args.split, SPLITS),
            roots_per_cell_override=args.roots_per_cell,
            force=args.force,
        )
    )


def command_verify_data(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _print(
        verify_data(
            config,
            base=args.base,
            panels=_values(args.panel, PANELS),
            splits=_values(args.split, SPLITS),
            expect_formal=not args.allow_smoke,
        )
    )


def command_run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _print(
        run_partition(
            config,
            args.panel,
            args.split,
            output=args.output,
            base=args.base,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            root_limit=args.root_limit,
        )
    )


def command_select(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    rows = read_rows(args.rows)
    receipt = select_baseline(config, args.panel, rows, base=args.base)
    receipt["selected_at_utc"] = datetime.now(UTC).isoformat()
    receipt["package_git_commit"] = _git_commit()
    receipt["scientific_implementation_sha256"] = scientific_implementation_sha256(config)
    receipt["selection_row_files"] = [
        {"path": _relative(Path(path)), "sha256": file_sha256(path)} for path in args.rows
    ]
    write_json(args.output, receipt)
    _print({**receipt, "output": str(args.output), "output_sha256": file_sha256(args.output)})


def command_score(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    runtime = _runtime_metadata(args.runtime_metadata, require_explicit_ledgers=True)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    receipts = {
        "core_uniform": _validate_selection_receipt(
            config,
            "core_uniform",
            args.core_selection_receipt,
            selection_rows=args.core_selection_rows,
            base=args.base,
        ),
        "prior_conditioned_goal_ordering": _validate_selection_receipt(
            config,
            "prior_conditioned_goal_ordering",
            args.ordering_selection_receipt,
            selection_rows=args.ordering_selection_rows,
            base=args.base,
        ),
    }
    manifest_path = Path(args.base or experiment_root()) / "data/manifest.json"
    manifest = _load_mapping(manifest_path)
    data_audit = verify_data(
        config,
        base=args.base,
        panels=PANELS,
        splits=SPLITS,
        expect_formal=True,
    )
    confirmation_times = _confirmation_freshness(manifest, receipts)
    for panel in PANELS:
        receipts[panel]["confirmation_generated_at_utc"] = confirmation_times[panel]
        receipts[panel]["freshness_status"] = "PASS"
    panel_rows = {
        "core_uniform": read_rows(args.core_rows),
        "prior_conditioned_goal_ordering": read_rows(args.ordering_rows),
    }
    scores = {
        panel: score_panel(
            config,
            panel,
            "confirmation",
            panel_rows[panel],
            base=args.base,
            replay=True,
        )
        for panel in PANELS
    }
    for panel in PANELS:
        scores[panel]["validity_checks"].insert(
            0,
            {
                "check_id": f"{panel}.formal_data_audit",
                "expected": "all six formal root banks valid with zero cross-bank D4 overlap",
                "observed": {
                    "formal": data_audit["formal"],
                    "partitions": len(data_audit["partitions"]),
                    "cross_partition_d4_overlap": data_audit["cross_partition_d4_overlap"],
                },
                "status": "PASS",
                "evidence": {
                    "path": _relative(Path(data_audit["audit_path"])),
                    "sha256": data_audit["audit_sha256"],
                },
                "consequence": "none",
            },
        )
    protocol_path = experiment_root() / "EXPERIMENT_PROTOCOL.zh.md"
    payload = assemble_report_payload(
        config,
        scores,
        git_commit=_git_commit(),
        protocol_sha256=file_sha256(protocol_path),
        implementation_sha256=scientific_implementation_sha256(config),
        generated_at_utc=datetime.now(UTC).isoformat(),
    )
    payload["selection_and_freeze"] = receipts
    payload["data_audit_summary"] = data_audit
    if _has_real_deviation(runtime):
        invalidate_report_payload(
            payload,
            conclusion="服务器报告了科学协议偏差；结果保留，但不能按本协议作性能或资格结论。",
            next_step="将偏差注册为新协议，或恢复本协议后完整重跑。",
            source_status="protocol_deviation",
        )
    score_path = output / "score_payload.json"
    write_json(score_path, payload)

    artifact_receipts = [
        _receipt("scientific_config", args.config or default_config_path(), "repository"),
        _receipt("human_protocol", protocol_path, "repository"),
        _receipt(
            "data_audit",
            Path(args.base or experiment_root()) / "data/audits/data_audit.json",
            "verify-data",
        ),
        _receipt("data_manifest", manifest_path, "generate-data"),
        _receipt("core_selection_receipt", args.core_selection_receipt, "select-baseline"),
        _receipt("ordering_selection_receipt", args.ordering_selection_receipt, "select-baseline"),
        _receipt("score_payload", score_path, "score-confirmation"),
    ]
    artifact_receipts.extend(
        _receipt(f"core_selection_rows_shard_{index:04d}", path, "run-panel")
        for index, path in enumerate(args.core_selection_rows)
    )
    artifact_receipts.extend(
        _receipt(f"ordering_selection_rows_shard_{index:04d}", path, "run-panel")
        for index, path in enumerate(args.ordering_selection_rows)
    )
    artifact_receipts.extend(
        _receipt(
            f"core_confirmation_rows_shard_{index:04d}",
            path,
            "run-panel",
        )
        for index, path in enumerate(args.core_rows)
    )
    artifact_receipts.extend(
        _receipt(
            f"ordering_confirmation_rows_shard_{index:04d}",
            path,
            "run-panel",
        )
        for index, path in enumerate(args.ordering_rows)
    )
    if args.runtime_metadata:
        artifact_receipts.append(
            _receipt("runtime_metadata", args.runtime_metadata, "server execution agent")
        )
    report_path = output / config["handoff"]["only_return_file"]
    write_server_return(payload, artifact_receipts, runtime, report_path)
    _print(
        {
            "final_state": payload["identity"]["final_run_state"],
            "score_payload": str(score_path),
            "single_return_document": str(report_path),
            "single_return_document_sha256": file_sha256(report_path),
        }
    )


def command_render(args: argparse.Namespace) -> None:
    payload = _load_mapping(args.score_payload)
    receipts = (
        _load_json_value(args.receipts) if args.receipts else payload.get("artifact_receipts")
    )
    runtime = _runtime_metadata(args.runtime_metadata, require_explicit_ledgers=True)
    path = write_server_return(payload, receipts, runtime, args.output)
    _print({"output": str(path), "sha256": file_sha256(path)})


def command_smoke(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    with tempfile.TemporaryDirectory(prefix="stage01-smoke-") as temporary:
        base = Path(temporary)
        generate_data(
            config,
            base=base,
            panels=PANELS,
            splits=("development",),
            roots_per_cell_override=1,
        )
        audit = verify_data(
            config,
            base=base,
            panels=PANELS,
            splits=("development",),
            expect_formal=False,
        )
        episode_counts = {}
        for panel in PANELS:
            root = load_roots(panel, "development", base=base)[0]
            rows = list(iter_registered_rows(config, root))
            for row in rows:
                replay_row(config, root, row)
            episode_counts[panel] = len(rows)
        _print(
            {
                "status": "PASS",
                "generated_root_dyads": {
                    panel: len(load_roots(panel, "development", base=base)) for panel in PANELS
                },
                "full_registered_rows_replayed_for_one_root": episode_counts,
                "cross_partition_d4_overlap": audit["cross_partition_d4_overlap"],
            }
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=None, help="scientific config; defaults to package config"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config")
    validate.set_defaults(function=command_validate)

    generate = subparsers.add_parser("generate-data")
    generate.add_argument("--base", default=None)
    generate.add_argument("--panel", action="append", choices=PANELS)
    generate.add_argument("--split", action="append", choices=SPLITS)
    generate.add_argument("--roots-per-cell", type=int, default=None, help="smoke only")
    generate.add_argument("--force", action="store_true")
    generate.set_defaults(function=command_generate)

    verify = subparsers.add_parser("verify-data")
    verify.add_argument("--base", default=None)
    verify.add_argument("--panel", action="append", choices=PANELS)
    verify.add_argument("--split", action="append", choices=SPLITS)
    verify.add_argument("--allow-smoke", action="store_true")
    verify.set_defaults(function=command_verify_data)

    run = subparsers.add_parser("run-panel")
    run.add_argument("--base", default=None)
    run.add_argument("--panel", required=True, choices=PANELS)
    run.add_argument("--split", required=True, choices=SPLITS)
    run.add_argument("--output", required=True)
    run.add_argument("--shard-index", type=int, default=0)
    run.add_argument("--shard-count", type=int, default=1)
    run.add_argument("--root-limit", type=int, default=None, help="smoke only")
    run.set_defaults(function=command_run)

    select = subparsers.add_parser("select-baseline")
    select.add_argument("--base", default=None)
    select.add_argument("--panel", required=True, choices=PANELS)
    select.add_argument("--rows", required=True, action="append")
    select.add_argument("--output", required=True)
    select.set_defaults(function=command_select)

    score = subparsers.add_parser("score-confirmation")
    score.add_argument("--base", default=None)
    score.add_argument("--core-rows", required=True, action="append")
    score.add_argument("--ordering-rows", required=True, action="append")
    score.add_argument("--core-selection-receipt", required=True)
    score.add_argument("--ordering-selection-receipt", required=True)
    score.add_argument("--core-selection-rows", required=True, action="append")
    score.add_argument("--ordering-selection-rows", required=True, action="append")
    score.add_argument("--runtime-metadata", required=True)
    score.add_argument("--output-dir", required=True)
    score.set_defaults(function=command_score)

    render = subparsers.add_parser("render-report")
    render.add_argument("--score-payload", required=True)
    render.add_argument("--receipts", default=None)
    render.add_argument("--runtime-metadata", required=True)
    render.add_argument("--output", required=True)
    render.set_defaults(function=command_render)

    smoke = subparsers.add_parser("smoke")
    smoke.set_defaults(function=command_smoke)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except (ContractError, FileNotFoundError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
