"""Artifact CLI; real model execution is supplied by the server adapter."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, read_json, read_jsonl, write_json_new
from .design import build_f1_roster, build_f2_roster, validate_roster
from .population import (
    build_exclusion_union,
    build_population_commitment,
    build_root_plan,
    build_snapshot_manifest,
    validate_population_commitment,
)
from .scoring import build_development_report, build_top2_lock
from .screening import build_family_lock


def _json(path: str) -> dict:
    return read_json(Path(path))


def _rows(path: str) -> list[dict]:
    return read_jsonl(Path(path))


def _emit(value: dict, output: str | None) -> None:
    if output:
        write_json_new(output, value)
    else:
        print(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-stage7f")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("audit-config", help="validate and print the frozen scientific config")

    exclusion = sub.add_parser(
        "build-exclusion", help="exclude Stage 7B and stopped Stage 7P roots"
    )
    exclusion.add_argument("--stage7p-selection-exclusion", required=True)
    exclusion.add_argument("--stage7p-root-manifest", action="append", required=True)
    exclusion.add_argument("--model-manifest", required=True)
    exclusion.add_argument("--out")

    roots = sub.add_parser("build-root-plan", help="precommit both root splits before model calls")
    roots.add_argument("--exclusion", required=True)
    roots.add_argument("--model-manifest", required=True)
    roots.add_argument("--out")

    snapshots = sub.add_parser("build-snapshots", help="build the private F0 snapshot manifest")
    snapshots.add_argument("--root-plan", required=True)
    snapshots.add_argument("--exclusion", required=True)
    snapshots.add_argument("--out")

    commitment = sub.add_parser("build-population-commitment")
    commitment.add_argument("--root-plan", required=True)
    commitment.add_argument("--snapshots", required=True)
    commitment.add_argument("--exclusion", required=True)
    commitment.add_argument("--model-manifest", required=True)
    commitment.add_argument("--out")

    f0 = sub.add_parser("lock-f0", help="select one static method per family")
    f0.add_argument("--screen-rows", required=True)
    f0.add_argument("--snapshots", required=True)
    f0.add_argument("--population-commitment", required=True)
    f0.add_argument("--model-manifest", required=True)
    f0.add_argument("--out")

    f1_roster = sub.add_parser("build-f1-roster")
    f1_roster.add_argument("--root-plan", required=True)
    f1_roster.add_argument("--population-commitment", required=True)
    f1_roster.add_argument("--model-manifest", required=True)
    f1_roster.add_argument("--family-lock", required=True)
    f1_roster.add_argument("--out")

    f1 = sub.add_parser("lock-f1", help="select the two closed-loop challengers")
    f1.add_argument("--traces", required=True)
    f1.add_argument("--roster", required=True)
    f1.add_argument("--root-plan", required=True)
    f1.add_argument("--model-manifest", required=True)
    f1.add_argument("--population-commitment", required=True)
    f1.add_argument("--family-lock", required=True)
    f1.add_argument("--out")

    f2_roster = sub.add_parser("build-f2-roster")
    f2_roster.add_argument("--root-plan", required=True)
    f2_roster.add_argument("--population-commitment", required=True)
    f2_roster.add_argument("--model-manifest", required=True)
    f2_roster.add_argument("--family-lock", required=True)
    f2_roster.add_argument("--top2-lock", required=True)
    f2_roster.add_argument("--out")

    score = sub.add_parser("score-f2", help="exact-replay F2 and emit aggregate-only result")
    score.add_argument("--traces", required=True)
    score.add_argument("--roster", required=True)
    score.add_argument("--root-plan", required=True)
    score.add_argument("--model-manifest", required=True)
    score.add_argument("--population-commitment", required=True)
    score.add_argument("--family-lock", required=True)
    score.add_argument("--top2-lock", required=True)
    score.add_argument("--out")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "audit-config":
            _emit(
                {
                    "scientific_config_sha256": scientific_config_sha256(),
                    "config": load_config(),
                },
                None,
            )
        elif args.command == "build-exclusion":
            _emit(
                build_exclusion_union(
                    stage7p_selection_exclusion_union=_json(args.stage7p_selection_exclusion),
                    stage7p_root_manifests=[_json(path) for path in args.stage7p_root_manifest],
                    model_manifest=_json(args.model_manifest),
                ),
                args.out,
            )
        elif args.command == "build-root-plan":
            _emit(
                build_root_plan(
                    exclusion_union=_json(args.exclusion),
                    model_manifest=_json(args.model_manifest),
                ),
                args.out,
            )
        elif args.command == "build-snapshots":
            _emit(
                build_snapshot_manifest(
                    root_plan=_json(args.root_plan),
                    exclusion_union=_json(args.exclusion),
                ),
                args.out,
            )
        elif args.command == "build-population-commitment":
            value = build_population_commitment(
                root_plan=_json(args.root_plan),
                snapshot_manifest=_json(args.snapshots),
                exclusion_union=_json(args.exclusion),
                model_manifest=_json(args.model_manifest),
            )
            validate_population_commitment(
                value,
                root_plan=_json(args.root_plan),
                snapshot_manifest=_json(args.snapshots),
                exclusion_union=_json(args.exclusion),
                model_manifest=_json(args.model_manifest),
            )
            _emit(value, args.out)
        elif args.command == "lock-f0":
            _emit(
                build_family_lock(
                    screen_rows=_rows(args.screen_rows),
                    snapshot_manifest=_json(args.snapshots),
                    population_commitment=_json(args.population_commitment),
                    model_manifest=_json(args.model_manifest),
                ),
                args.out,
            )
        elif args.command == "build-f1-roster":
            value = build_f1_roster(
                root_plan=_json(args.root_plan),
                population_commitment=_json(args.population_commitment),
                model_manifest=_json(args.model_manifest),
                family_lock=_json(args.family_lock),
            )
            validate_roster(
                value,
                phase="f1",
                root_plan=_json(args.root_plan),
                population_commitment=_json(args.population_commitment),
                model_manifest=_json(args.model_manifest),
                family_lock=_json(args.family_lock),
            )
            _emit(value, args.out)
        elif args.command == "lock-f1":
            _emit(
                build_top2_lock(
                    traces=_rows(args.traces),
                    roster=_json(args.roster),
                    root_plan=_json(args.root_plan),
                    model_manifest=_json(args.model_manifest),
                    population_commitment=_json(args.population_commitment),
                    family_lock=_json(args.family_lock),
                ),
                args.out,
            )
        elif args.command == "build-f2-roster":
            value = build_f2_roster(
                root_plan=_json(args.root_plan),
                population_commitment=_json(args.population_commitment),
                model_manifest=_json(args.model_manifest),
                family_lock=_json(args.family_lock),
                top2_lock=_json(args.top2_lock),
            )
            validate_roster(
                value,
                phase="f2",
                root_plan=_json(args.root_plan),
                population_commitment=_json(args.population_commitment),
                model_manifest=_json(args.model_manifest),
                family_lock=_json(args.family_lock),
                top2_lock=_json(args.top2_lock),
            )
            _emit(value, args.out)
        elif args.command == "score-f2":
            _emit(
                build_development_report(
                    f2_traces=_rows(args.traces),
                    f2_roster=_json(args.roster),
                    root_plan=_json(args.root_plan),
                    model_manifest=_json(args.model_manifest),
                    population_commitment=_json(args.population_commitment),
                    family_lock=_json(args.family_lock),
                    top2_lock=_json(args.top2_lock),
                ),
                args.out,
            )
        else:  # pragma: no cover
            parser.error("unknown command")
    except ContractError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
