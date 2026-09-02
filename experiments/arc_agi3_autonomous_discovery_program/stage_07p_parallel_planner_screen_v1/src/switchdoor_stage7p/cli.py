"""Small artifact-oriented CLI; real model loading is delegated to the server adapter."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    read_json,
    reject_duplicate_json_keys,
    write_bytes_new,
)
from .design import build_confirmation_roster, build_selection_roster, validate_roster
from .model_manifest import build_model_manifest, validate_model_manifest
from .planner import NodeValue, plan_action
from .population import (
    build_confirmation_exclusion_union,
    build_root_manifest,
    build_selection_exclusion_union,
    build_snapshot_manifest,
    validate_exclusion_union,
    validate_root_manifest,
    validate_snapshot_manifest,
)
from .replay import replay_all
from .scoring import (
    build_result_capsule,
    score_confirmation,
    validate_result_capsule,
    validate_score,
)
from .screening import (
    build_shortlist_lock,
    validate_shortlist_lock,
    validate_shortlist_lock_from_sources,
)
from .selection import (
    build_selection_lock,
    validate_selection_lock,
    validate_selection_lock_from_sources,
)


def _mapping(path: str) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, Mapping):
        raise ContractError(f"expected one JSON object: {path}")
    return dict(value)


def _sequence(path: str) -> list[dict[str, Any]]:
    def reject_constant(value: str) -> None:
        raise ContractError(f"non-finite JSON constant is forbidden: {value}")

    try:
        value = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
            parse_constant=reject_constant,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read strict JSON array: {path}") from exc
    if not isinstance(value, list) or any(not isinstance(row, Mapping) for row in value):
        raise ContractError(f"expected one JSON array of objects: {path}")
    return [dict(row) for row in value]


def _write(path: str, value: Any) -> None:
    write_bytes_new(Path(path), canonical_json_bytes(value) + b"\n")
    print(json.dumps({"written": str(Path(path).resolve())}, sort_keys=True))


def _cmd_audit_config(_args: argparse.Namespace) -> None:
    config = load_config()
    print(
        json.dumps(
            {
                "protocol_id": config["protocol_id"],
                "scientific_config_sha256": scientific_config_sha256(),
                "offline_methods": len(config["offline_screen"]["methods"]),
                "snapshot_rows": config["population"]["selection"]["snapshot_count"],
                "live_selection_rows": config["live_selection"]["episode_rows"],
                "confirmation_rows": config["confirmation"]["episode_rows"],
            },
            sort_keys=True,
        )
    )


def _cmd_model_manifest(args: argparse.Namespace) -> None:
    _write(args.output, build_model_manifest(_mapping(args.stage7b_model_roster_lock)))


def _cmd_selection_exclusion(args: argparse.Namespace) -> None:
    _write(
        args.output,
        build_selection_exclusion_union(
            stage7b_exclusion_union=_mapping(args.stage7b_exclusion_union),
            stage7b_root_manifest=_mapping(args.stage7b_root_manifest),
            stage7b_model_roster_lock=_mapping(args.stage7b_model_roster_lock),
            model_manifest=_mapping(args.model_manifest),
        ),
    )


def _cmd_confirmation_exclusion(args: argparse.Namespace) -> None:
    _write(
        args.output,
        build_confirmation_exclusion_union(
            selection_exclusion_union=_mapping(args.selection_exclusion_union),
            selection_root_manifest=_mapping(args.selection_root_manifest),
            shortlist_lock=_mapping(args.shortlist_lock),
            selection_lock=_mapping(args.selection_lock),
        ),
    )


def _cmd_roots(args: argparse.Namespace) -> None:
    if args.phase == "confirmation" and any(
        not item
        for item in (
            args.selection_lock,
            args.selection_exclusion_union,
            args.selection_root_manifest,
            args.shortlist_lock,
        )
    ):
        raise ContractError("confirmation roots require complete S0/S1 lineage arguments")
    selection_lock = _mapping(args.selection_lock) if args.selection_lock else None
    selection_union = (
        _mapping(args.selection_exclusion_union) if args.selection_exclusion_union else None
    )
    selection_roots = (
        _mapping(args.selection_root_manifest) if args.selection_root_manifest else None
    )
    _write(
        args.output,
        build_root_manifest(
            exclusion_union=_mapping(args.exclusion_union),
            phase=args.phase,
            selection_lock=selection_lock,
            selection_exclusion_union=selection_union,
            selection_root_manifest=selection_roots,
            shortlist_lock=_mapping(args.shortlist_lock) if args.shortlist_lock else None,
        ),
    )


def _cmd_snapshots(args: argparse.Namespace) -> None:
    _write(
        args.output,
        build_snapshot_manifest(
            root_manifest=_mapping(args.selection_root_manifest),
            selection_exclusion_union=_mapping(args.selection_exclusion_union),
        ),
    )


def _cmd_shortlist(args: argparse.Namespace) -> None:
    _write(
        args.output,
        build_shortlist_lock(
            screen_rows=_sequence(args.screen_rows),
            screen_receipts=_sequence(args.screen_receipts),
            snapshot_manifest=_mapping(args.snapshot_manifest),
            root_manifest=_mapping(args.selection_root_manifest),
            model_manifest=_mapping(args.model_manifest),
        ),
    )


def _cmd_roster(args: argparse.Namespace) -> None:
    if args.phase == "confirmation" and any(
        not item
        for item in (
            args.selection_lock,
            args.selection_exclusion_union,
            args.selection_root_manifest,
        )
    ):
        raise ContractError("confirmation roster requires complete S0/S1 lineage arguments")
    roots = _mapping(args.root_manifest)
    selection_lock = _mapping(args.selection_lock) if args.selection_lock else None
    selection_union = _mapping(args.selection_exclusion_union or args.exclusion_union)
    selection_roots = _mapping(args.selection_root_manifest or args.root_manifest)
    model = _mapping(args.model_manifest)
    shortlist = validate_shortlist_lock_from_sources(
        _mapping(args.shortlist_lock),
        screen_rows=_sequence(args.screen_rows),
        screen_receipts=_sequence(args.screen_receipts),
        snapshot_manifest=_mapping(args.snapshot_manifest),
        root_manifest=selection_roots,
        model_manifest=model,
    )
    validate_root_manifest(
        roots,
        exclusion_union=_mapping(args.exclusion_union),
        phase=args.phase,
        selection_lock=selection_lock,
        selection_exclusion_union=selection_union if args.phase == "confirmation" else None,
        selection_root_manifest=selection_roots if args.phase == "confirmation" else None,
        shortlist_lock=shortlist if args.phase == "confirmation" else None,
    )
    common = {
        "root_manifest": roots,
        "model_manifest": model,
        "shortlist_lock": shortlist,
    }
    if args.phase == "selection":
        result = build_selection_roster(**common)
    else:
        if selection_lock is None:
            raise ContractError("confirmation roster requires --selection-lock")
        result = build_confirmation_roster(**common, selection_lock=selection_lock)
    _write(args.output, result)


def _cmd_lock_challenger(args: argparse.Namespace) -> None:
    _write(
        args.output,
        build_selection_lock(
            raw_traces=_sequence(args.selection_traces),
            roster=_mapping(args.selection_roster),
            root_manifest=_mapping(args.selection_root_manifest),
            exclusion_union=_mapping(args.selection_exclusion_union),
            model_manifest=_mapping(args.model_manifest),
            shortlist_lock=_mapping(args.shortlist_lock),
            screen_rows=_sequence(args.screen_rows),
            screen_receipts=_sequence(args.screen_receipts),
            snapshot_manifest=_mapping(args.snapshot_manifest),
        ),
    )


def _cmd_replay(args: argparse.Namespace) -> None:
    model = _mapping(args.model_manifest)
    selection_union = _mapping(args.selection_exclusion_union or args.exclusion_union)
    selection_roots = _mapping(args.selection_root_manifest or args.root_manifest)
    screen_rows = _sequence(args.screen_rows)
    screen_receipts = _sequence(args.screen_receipts)
    snapshots = _mapping(args.snapshot_manifest)
    shortlist_lock = validate_shortlist_lock_from_sources(
        _mapping(args.shortlist_lock),
        screen_rows=screen_rows,
        screen_receipts=screen_receipts,
        snapshot_manifest=snapshots,
        root_manifest=selection_roots,
        model_manifest=model,
    )
    selection_lock = _mapping(args.selection_lock) if args.selection_lock else None
    if args.phase == "confirmation" and selection_lock is None:
        raise ContractError("confirmation replay requires --selection-lock")
    if args.phase == "confirmation":
        if not args.selection_traces or not args.selection_roster:
            raise ContractError(
                "confirmation replay requires --selection-traces and --selection-roster"
            )
        selection_lock = validate_selection_lock_from_sources(
            selection_lock,
            raw_traces=_sequence(args.selection_traces),
            roster=_mapping(args.selection_roster),
            root_manifest=selection_roots,
            exclusion_union=selection_union,
            model_manifest=model,
            shortlist_lock=shortlist_lock,
            screen_rows=screen_rows,
            screen_receipts=screen_receipts,
            snapshot_manifest=snapshots,
        )
    _write(
        args.output,
        replay_all(
            _sequence(args.traces),
            roster=_mapping(args.roster),
            root_manifest=_mapping(args.root_manifest),
            exclusion_union=_mapping(args.exclusion_union),
            model_manifest=model,
            phase=args.phase,
            shortlist_lock=shortlist_lock,
            selection_lock=selection_lock,
            selection_exclusion_union=selection_union if args.phase == "confirmation" else None,
            selection_root_manifest=selection_roots if args.phase == "confirmation" else None,
        ),
    )


def _cmd_score(args: argparse.Namespace) -> None:
    incidents = _mapping(args.incident_counts)
    traces = _sequence(args.traces)
    _write(
        args.output,
        score_confirmation(
            raw_traces=traces,
            roster=_mapping(args.confirmation_roster),
            root_manifest=_mapping(args.confirmation_root_manifest),
            exclusion_union=_mapping(args.confirmation_exclusion_union),
            model_manifest=_mapping(args.model_manifest),
            shortlist_lock=_mapping(args.shortlist_lock),
            selection_lock=_mapping(args.selection_lock),
            selection_exclusion_union=_mapping(args.selection_exclusion_union),
            selection_root_manifest=_mapping(args.selection_root_manifest),
            selection_raw_traces=_sequence(args.selection_traces),
            selection_roster=_mapping(args.selection_roster),
            screen_rows=_sequence(args.screen_rows),
            screen_receipts=_sequence(args.screen_receipts),
            snapshot_manifest=_mapping(args.snapshot_manifest),
            stage7b_exclusion_union=_mapping(args.stage7b_exclusion_union),
            stage7b_root_manifest=_mapping(args.stage7b_root_manifest),
            stage7b_model_roster_lock=_mapping(args.stage7b_model_roster_lock),
            incident_counts=incidents,
        ),
    )


def _cmd_capsule(args: argparse.Namespace) -> None:
    _write(
        args.output,
        build_result_capsule(_mapping(args.score), compute_ledger=_mapping(args.compute_ledger)),
    )


def _cmd_validate(args: argparse.Namespace) -> None:
    value = _mapping(args.path)
    validators = {
        "model": validate_model_manifest,
        "shortlist": validate_shortlist_lock,
        "selection-lock": validate_selection_lock,
        "score": validate_score,
        "capsule": validate_result_capsule,
    }
    if args.kind in {"roster", "exclusion", "roots"} and args.phase is None:
        raise ContractError(f"{args.kind} validation requires --phase")
    if args.kind == "roster":
        if not args.shortlist_lock:
            raise ContractError("formal roster validation requires --shortlist-lock")
        if args.phase == "confirmation" and not args.selection_lock:
            raise ContractError("confirmation roster validation requires --selection-lock")
        validate_roster(
            value,
            phase=args.phase,
            shortlist_lock=_mapping(args.shortlist_lock),
            selection_lock=_mapping(args.selection_lock) if args.selection_lock else None,
        )
    elif args.kind == "exclusion":
        validate_exclusion_union(
            value,
            phase=args.phase,
            selection_exclusion_union=(
                _mapping(args.selection_exclusion_union) if args.selection_exclusion_union else None
            ),
            selection_root_manifest=(
                _mapping(args.selection_root_manifest) if args.selection_root_manifest else None
            ),
            shortlist_lock=_mapping(args.shortlist_lock) if args.shortlist_lock else None,
            selection_lock=_mapping(args.selection_lock) if args.selection_lock else None,
        )
    elif args.kind == "roots":
        if not args.exclusion_union:
            raise ContractError("root validation requires --exclusion-union")
        if args.phase == "confirmation" and not args.selection_lock:
            raise ContractError("confirmation root validation requires --selection-lock")
        validate_root_manifest(
            value,
            exclusion_union=_mapping(args.exclusion_union),
            phase=args.phase,
            selection_lock=_mapping(args.selection_lock) if args.selection_lock else None,
            selection_exclusion_union=(
                _mapping(args.selection_exclusion_union) if args.selection_exclusion_union else None
            ),
            selection_root_manifest=(
                _mapping(args.selection_root_manifest) if args.selection_root_manifest else None
            ),
            shortlist_lock=_mapping(args.shortlist_lock) if args.shortlist_lock else None,
        )
    elif args.kind == "snapshots":
        if not args.root_manifest:
            raise ContractError("snapshot validation requires --root-manifest")
        validate_snapshot_manifest(value, root_manifest=_mapping(args.root_manifest))
    elif args.kind == "capsule":
        if not args.score:
            raise ContractError("capsule validation requires --score")
        validate_result_capsule(value, score=_mapping(args.score))
    else:
        validators[args.kind](value)
    print(json.dumps({"valid": True, "kind": args.kind}, sort_keys=True))


def _cmd_smoke(_args: argparse.Namespace) -> None:
    def provider(sequence: tuple[int, ...]) -> NodeValue:
        first = sequence[0]
        tail = sum(sequence[1:]) * 0.01
        return NodeValue(sequence, tuple(float(first) + tail + head * 0.001 for head in range(4)))

    rows = []
    for method_id in load_config()["offline_screen"]["methods"]:
        result = plan_action(method_id["method_id"], provider, seed=7)
        rows.append(
            {
                "method_id": result.method_id,
                "action": result.selected_action,
                "nodes": result.logical_node_count,
                "failure": result.model_output_failure,
            }
        )
    print(json.dumps({"smoke": "ok", "methods": rows}, sort_keys=True))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-stage7p")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("audit-config")
    command.set_defaults(func=_cmd_audit_config)

    command = commands.add_parser("build-model-manifest")
    command.add_argument("--stage7b-model-roster-lock", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_model_manifest)

    command = commands.add_parser("build-selection-exclusion")
    command.add_argument("--stage7b-exclusion-union", required=True)
    command.add_argument("--stage7b-root-manifest", required=True)
    command.add_argument("--stage7b-model-roster-lock", required=True)
    command.add_argument("--model-manifest", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_selection_exclusion)

    command = commands.add_parser("build-confirmation-exclusion")
    command.add_argument("--selection-exclusion-union", required=True)
    command.add_argument("--selection-root-manifest", required=True)
    command.add_argument("--shortlist-lock", required=True)
    command.add_argument("--selection-lock", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_confirmation_exclusion)

    command = commands.add_parser("build-roots")
    command.add_argument("--phase", choices=("selection", "confirmation"), required=True)
    command.add_argument("--exclusion-union", required=True)
    command.add_argument("--selection-lock")
    command.add_argument("--selection-exclusion-union")
    command.add_argument("--selection-root-manifest")
    command.add_argument("--shortlist-lock")
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_roots)

    command = commands.add_parser("build-snapshots")
    command.add_argument("--selection-root-manifest", required=True)
    command.add_argument("--selection-exclusion-union", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_snapshots)

    command = commands.add_parser("build-shortlist")
    command.add_argument("--screen-rows", required=True)
    command.add_argument("--screen-receipts", required=True)
    command.add_argument("--snapshot-manifest", required=True)
    command.add_argument("--selection-root-manifest", required=True)
    command.add_argument("--model-manifest", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_shortlist)

    command = commands.add_parser("build-roster")
    command.add_argument("--phase", choices=("selection", "confirmation"), required=True)
    command.add_argument("--root-manifest", required=True)
    command.add_argument("--exclusion-union", required=True)
    command.add_argument("--model-manifest", required=True)
    command.add_argument("--shortlist-lock", required=True)
    command.add_argument("--screen-rows", required=True)
    command.add_argument("--screen-receipts", required=True)
    command.add_argument("--snapshot-manifest", required=True)
    command.add_argument("--selection-lock")
    command.add_argument("--selection-exclusion-union")
    command.add_argument("--selection-root-manifest")
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_roster)

    command = commands.add_parser("lock-selected-challenger")
    command.add_argument("--selection-traces", required=True)
    command.add_argument("--selection-roster", required=True)
    command.add_argument("--selection-root-manifest", required=True)
    command.add_argument("--selection-exclusion-union", required=True)
    command.add_argument("--model-manifest", required=True)
    command.add_argument("--shortlist-lock", required=True)
    command.add_argument("--screen-rows", required=True)
    command.add_argument("--screen-receipts", required=True)
    command.add_argument("--snapshot-manifest", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_lock_challenger)

    command = commands.add_parser("replay")
    command.add_argument("--phase", choices=("selection", "confirmation"), required=True)
    command.add_argument("--traces", required=True)
    command.add_argument("--roster", required=True)
    command.add_argument("--root-manifest", required=True)
    command.add_argument("--exclusion-union", required=True)
    command.add_argument("--model-manifest", required=True)
    command.add_argument("--shortlist-lock", required=True)
    command.add_argument("--selection-lock")
    command.add_argument("--selection-exclusion-union")
    command.add_argument("--selection-root-manifest")
    command.add_argument("--selection-traces")
    command.add_argument("--selection-roster")
    command.add_argument("--screen-rows", required=True)
    command.add_argument("--screen-receipts", required=True)
    command.add_argument("--snapshot-manifest", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_replay)

    command = commands.add_parser("score-confirmation")
    command.add_argument("--traces", required=True)
    command.add_argument("--confirmation-roster", required=True)
    command.add_argument("--confirmation-root-manifest", required=True)
    command.add_argument("--confirmation-exclusion-union", required=True)
    command.add_argument("--model-manifest", required=True)
    command.add_argument("--shortlist-lock", required=True)
    command.add_argument("--selection-lock", required=True)
    command.add_argument("--selection-exclusion-union", required=True)
    command.add_argument("--selection-root-manifest", required=True)
    command.add_argument("--selection-traces", required=True)
    command.add_argument("--selection-roster", required=True)
    command.add_argument("--screen-rows", required=True)
    command.add_argument("--screen-receipts", required=True)
    command.add_argument("--snapshot-manifest", required=True)
    command.add_argument("--stage7b-exclusion-union", required=True)
    command.add_argument("--stage7b-root-manifest", required=True)
    command.add_argument("--stage7b-model-roster-lock", required=True)
    command.add_argument("--incident-counts", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_score)

    command = commands.add_parser("build-capsule")
    command.add_argument("--score", required=True)
    command.add_argument("--compute-ledger", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(func=_cmd_capsule)

    command = commands.add_parser("validate")
    command.add_argument(
        "--kind",
        choices=(
            "model",
            "exclusion",
            "roots",
            "snapshots",
            "shortlist",
            "roster",
            "selection-lock",
            "score",
            "capsule",
        ),
        required=True,
    )
    command.add_argument("--path", required=True)
    command.add_argument("--phase", choices=("selection", "confirmation"))
    command.add_argument("--exclusion-union")
    command.add_argument("--root-manifest")
    command.add_argument("--selection-lock")
    command.add_argument("--shortlist-lock")
    command.add_argument("--selection-exclusion-union")
    command.add_argument("--selection-root-manifest")
    command.add_argument("--score")
    command.set_defaults(func=_cmd_validate)

    command = commands.add_parser("smoke")
    command.set_defaults(func=_cmd_smoke)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.func(args)
    except ContractError as exc:
        raise SystemExit(f"contract error: {exc}") from exc
    return 0
