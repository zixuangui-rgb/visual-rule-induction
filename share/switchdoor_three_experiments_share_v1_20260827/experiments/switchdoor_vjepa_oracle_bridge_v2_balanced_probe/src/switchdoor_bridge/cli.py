"""Command-line entry point for the complete local J0.5 workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .analysis import analyze_jsonl
from .audit import audit_jsonl
from .experiment import (
    configured_probe_heads,
    default_experiment_root,
    load_experiment_config,
    run_stage_to_jsonl,
    stage_config,
)
from .freeze import (
    create_scientific_freeze,
    verify_scientific_freeze,
)
from .layouts import (
    generate_roots,
    load_forbidden_orbit_hashes,
    load_forbidden_root_orbit_hashes,
    read_roots_jsonl,
    write_roots_jsonl,
)
from .observer import VJEPAProbeObserver


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _root(args: argparse.Namespace) -> Path:
    return Path(args.experiment_root).resolve()


def _cmd_generate(args: argparse.Namespace) -> None:
    root = _root(args)
    config = load_experiment_config(root)
    stage = stage_config(config, args.stage)
    destination = Path(args.output).resolve()
    if destination.exists() and not args.overwrite:
        raise FileExistsError(f"root manifest already exists: {destination}")
    forbidden = load_forbidden_orbit_hashes(args.scorer_only_dir)
    forbidden.update(
        load_forbidden_root_orbit_hashes(args.forbidden_root_file)
    )
    freeze_sha: str | None = None
    if args.stage == "confirmation":
        if args.freeze_manifest is None or args.dev_roots is None:
            raise ValueError(
                "confirmation generation requires --freeze-manifest and --dev-roots"
            )
        freeze = verify_scientific_freeze(root, args.freeze_manifest)
        freeze_sha = str(freeze["bundle_sha256"])
        dev = read_roots_jsonl(args.dev_roots, revalidate=False)
        forbidden.update(record.orbit_hash for record in dev)
    records = generate_roots(
        split=args.stage,
        seed=int(stage["generation_seed"]),
        forbidden_orbit_hashes=forbidden,
    )
    write_roots_jsonl(destination, records)
    _print(
        {
            "protocol_id": config["protocol_id"],
            "stage_id": args.stage,
            "output_path": str(destination),
            "root_count": len(records),
            "generation_seed": stage["generation_seed"],
            "forbidden_orbit_count": len(forbidden),
            "forbidden_root_files": [
                str(Path(path).resolve())
                for path in args.forbidden_root_file
            ],
            "scientific_freeze_bundle_sha256": freeze_sha,
        }
    )


def _cmd_run(args: argparse.Namespace) -> None:
    root = _root(args)
    config = load_experiment_config(root)
    head_specs = configured_probe_heads(
        config,
        experiment_root=root,
        require_frozen=True,
        runtime_directory=args.probe_head_dir,
    )
    probe_paths = {item.seed: item.path for item in head_specs}
    probe_hashes = {
        item.seed: item.sha256
        for item in head_specs
        if item.sha256 is not None
    }
    observer = VJEPAProbeObserver(
        source_root=args.source_root,
        checkpoint_path=args.checkpoint,
        cache_dir=args.cache_dir,
        probe_paths=probe_paths,
        expected_probe_sha256=probe_hashes,
        device=args.device,
    )
    # Identity validation occurs before any result file or model inference.
    observer.validate_artifacts()
    report = run_stage_to_jsonl(
        experiment_root=root,
        stage_id=args.stage,
        output_path=args.output,
        observer=observer,
        roots_path=args.roots,
        freeze_manifest_path=args.freeze_manifest,
        overwrite=args.overwrite,
    )
    _print(report)


def _cmd_analyze(args: argparse.Namespace) -> None:
    root = _root(args)
    config = load_experiment_config(root)
    report = analyze_jsonl(
        config=config,
        stage_id=args.stage,
        results_path=args.results,
        output_path=args.output,
    )
    _print(
        {
            "protocol_id": report["protocol_id"],
            "stage_id": report["stage_id"],
            "root_count": report["root_count"],
            "raw_row_count": report["raw_row_count"],
            "output_path": str(Path(args.output).resolve()),
        }
    )


def _cmd_audit(args: argparse.Namespace) -> None:
    root = _root(args)
    config = load_experiment_config(root)
    report = audit_jsonl(
        experiment_root=root,
        config=config,
        stage_id=args.stage,
        results_path=args.results,
        roots_path=args.roots,
        output_path=args.output,
        freeze_manifest_path=args.freeze_manifest,
        scorer_only_dir=args.scorer_only_dir,
        dev_roots_path=args.dev_roots,
        forbidden_root_files=args.forbidden_root_file,
    )
    _print(report)


def _cmd_freeze(args: argparse.Namespace) -> None:
    root = _root(args)
    config = load_experiment_config(root)
    destination = Path(args.output).resolve()
    if destination.exists() and not args.overwrite:
        raise FileExistsError(f"scientific freeze already exists: {destination}")
    # Freezing is only allowed after the fixed development denominator passes
    # scientific-validity audit.  No accuracy or score is inspected here.
    dev_audit = audit_jsonl(
        experiment_root=root,
        config=config,
        stage_id="dev",
        results_path=args.dev_results,
        roots_path=args.dev_roots,
        scorer_only_dir=args.scorer_only_dir,
        forbidden_root_files=args.forbidden_root_file,
    )
    freeze = create_scientific_freeze(root, destination)
    _print(
        {
            "protocol_id": config["protocol_id"],
            "dev_audit_valid": dev_audit["valid"],
            "dev_raw_row_count": dev_audit["raw_row_count"],
            "dev_forbidden_orbit_count": dev_audit[
                "forbidden_orbit_count"
            ],
            "output_path": str(destination),
            "bundle_sha256": freeze["bundle_sha256"],
            "performance_gate_applied": False,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-j05-v2",
        description=(
            "Local frozen V-JEPA to Switch-Door Oracle bridge experiment; "
            "there is no performance gate."
        ),
    )
    parser.add_argument(
        "--experiment-root",
        default=str(default_experiment_root()),
        help="experiment package root (defaults to the installed source location)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate",
        help="generate the fixed dev or post-freeze confirmation roots",
    )
    generate.add_argument("--stage", choices=("dev", "confirmation"), required=True)
    generate.add_argument("--scorer-only-dir", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--dev-roots")
    generate.add_argument("--freeze-manifest")
    generate.add_argument(
        "--forbidden-root-file",
        action="append",
        default=[],
        help=(
            "repeatable JSONL root manifest whose world_spec orbits must be "
            "excluded"
        ),
    )
    generate.add_argument("--overwrite", action="store_true")
    generate.set_defaults(func=_cmd_generate)

    run = subparsers.add_parser(
        "run",
        help="run all four conditions with complete fixed denominators",
    )
    run.add_argument(
        "--stage",
        choices=("canonical_smoke", "dev", "confirmation"),
        required=True,
    )
    run.add_argument("--roots")
    run.add_argument("--output", required=True)
    run.add_argument("--source-root", required=True)
    run.add_argument("--checkpoint", required=True)
    run.add_argument("--cache-dir", required=True)
    run.add_argument("--probe-head-dir")
    run.add_argument("--device", default="auto")
    run.add_argument("--freeze-manifest")
    run.add_argument("--overwrite", action="store_true")
    run.set_defaults(func=_cmd_run)

    analyze = subparsers.add_parser(
        "analyze",
        help="root-bootstrap a complete already-auditable stage",
    )
    analyze.add_argument(
        "--stage",
        choices=("canonical_smoke", "dev", "confirmation"),
        required=True,
    )
    analyze.add_argument("--results", required=True)
    analyze.add_argument("--output", required=True)
    analyze.set_defaults(func=_cmd_analyze)

    audit = subparsers.add_parser(
        "audit",
        help="audit identities, split isolation, denominator, and scoring",
    )
    audit.add_argument(
        "--stage",
        choices=("canonical_smoke", "dev", "confirmation"),
        required=True,
    )
    audit.add_argument("--results", required=True)
    audit.add_argument("--roots")
    audit.add_argument("--output")
    audit.add_argument("--freeze-manifest")
    audit.add_argument("--scorer-only-dir")
    audit.add_argument("--dev-roots")
    audit.add_argument(
        "--forbidden-root-file",
        action="append",
        default=[],
        help=(
            "repeatable JSONL root manifest whose world_spec orbits must not "
            "appear in this split"
        ),
    )
    audit.set_defaults(func=_cmd_audit)

    freeze = subparsers.add_parser(
        "freeze",
        help="audit dev then freeze config plus src for confirmation",
    )
    freeze.add_argument("--dev-results", required=True)
    freeze.add_argument("--dev-roots", required=True)
    freeze.add_argument("--scorer-only-dir", required=True)
    freeze.add_argument(
        "--forbidden-root-file",
        action="append",
        default=[],
        help=(
            "repeatable JSONL root manifest whose world_spec orbits must not "
            "appear in dev"
        ),
    )
    freeze.add_argument(
        "--output",
        default=str(default_experiment_root() / "artifacts/scientific_freeze.json"),
    )
    freeze.add_argument("--overwrite", action="store_true")
    freeze.set_defaults(func=_cmd_freeze)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
