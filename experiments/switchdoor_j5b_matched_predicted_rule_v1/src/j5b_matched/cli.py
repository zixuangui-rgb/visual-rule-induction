from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .assets import materialize_frozen_assets
from .common import ContractError, package_root
from .config import contract_summary, load_config
from .data import audit_dataset, materialize_dataset
from .evidence import audit_evidence, create_verified_runtime, export_evidence
from .freshness import extend_prior_registry
from .inference import run_adapter
from .panel import audit_panel, build_panel
from .scoring import score_experiment


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _seed_paths(values: Sequence[str], *, label: str) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for value in values:
        seed_text, separator, path_text = value.partition("=")
        if not separator or not path_text:
            raise ContractError(f"each --{label} must be SEED=PATH")
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ContractError(f"each --{label} seed must be an integer") from exc
        if seed in result:
            raise ContractError(f"duplicate --{label} seed: {seed}")
        result[seed] = Path(path_text)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-j5b",
        description="Matched predicted-query versus observed-query SwitchDoor evaluation",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary", help="show the frozen scientific contract")

    assets = commands.add_parser(
        "materialize-assets", help="decode and verify bundled predictor/probe weights"
    )
    assets.add_argument("--output-dir", required=True)

    registry = commands.add_parser(
        "extend-prior-registry", help="add J5A roots/frames to an earlier registry"
    )
    registry.add_argument("--base-registry", required=True)
    registry.add_argument("--source", action="append", required=True)
    registry.add_argument("--output", required=True)

    generate = commands.add_parser("generate-data", help="generate fresh J5B data")
    generate.add_argument("--output", required=True)
    generate.add_argument("--prior-registry")
    generate.add_argument("--smoke-roots-per-split", type=int)

    audit_data_parser = commands.add_parser(
        "audit-data", help="reopen and verify generated data"
    )
    audit_data_parser.add_argument("--data-dir", required=True)
    audit_data_parser.add_argument("--prior-registry")
    audit_data_parser.add_argument(
        "--expect-formal", action="store_true", help="require the frozen 8/64 dataset"
    )

    export = commands.add_parser(
        "export-evidence",
        help="run frozen encoder/predictors/probes and emit both matched conditions",
    )
    export.add_argument("--split", choices=("development", "confirmation"), required=True)
    export.add_argument("--data-dir", required=True)
    export.add_argument("--output-dir", required=True)
    export.add_argument("--vjepa-source-root", required=True)
    export.add_argument("--encoder-checkpoint", required=True)
    export.add_argument("--probe", action="append", required=True, metavar="SEED=PATH")
    export.add_argument("--predictor", action="append", required=True, metavar="SEED=PATH")
    export.add_argument("--feature-cache", required=True)
    export.add_argument(
        "--device",
        default="auto",
        help="runtime device; paths, batching and topology are engineering choices",
    )

    evidence = commands.add_parser(
        "audit-evidence", help="verify matching, provenance and history-mask control"
    )
    evidence.add_argument("--split", choices=("development", "confirmation"), required=True)
    evidence.add_argument("--data-dir", required=True)
    evidence.add_argument("--evidence-dir", required=True)

    panel = commands.add_parser("build-panel", help="build the paired LLM request panel")
    panel.add_argument("--split", choices=("development", "confirmation"), required=True)
    panel.add_argument("--data-dir", required=True)
    panel.add_argument("--evidence-dir", required=True)
    panel.add_argument("--output-dir", required=True)

    audit_panel_parser = commands.add_parser(
        "audit-panel", help="reconstruct and verify a request panel"
    )
    audit_panel_parser.add_argument("--split", choices=("development", "confirmation"), required=True)
    audit_panel_parser.add_argument("--data-dir", required=True)
    audit_panel_parser.add_argument("--evidence-dir", required=True)
    audit_panel_parser.add_argument("--panel-dir", required=True)

    run = commands.add_parser("run", help="run a server-provided frozen-model adapter")
    run.add_argument("--panel-dir", required=True)
    run.add_argument("--runtime", required=True)
    run.add_argument("--output-dir", required=True)

    score = commands.add_parser("score", help="score strict rule outputs and diagnostics")
    score.add_argument("--split", choices=("development", "confirmation"), default="confirmation")
    score.add_argument("--data-dir", required=True)
    score.add_argument("--evidence-dir", required=True)
    score.add_argument("--panel-dir", required=True)
    score.add_argument("--responses", required=True)
    score.add_argument("--run-meta", required=True)
    score.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    root = package_root()
    try:
        if args.command == "summary":
            _print(contract_summary(root))
        elif args.command == "materialize-assets":
            _print(materialize_frozen_assets(args.output_dir, base=root))
        elif args.command == "extend-prior-registry":
            registry = extend_prior_registry(
                args.base_registry, args.source, args.output
            )
            _print(
                {
                    "output": str(Path(args.output).resolve()),
                    "source_count": registry["source_count"],
                    "unique_orbit_count": registry["unique_orbit_count"],
                    "unique_png_count": registry["unique_png_count"],
                    "sources": registry["sources"],
                }
            )
        elif args.command == "generate-data":
            limit = args.smoke_roots_per_split
            if limit is not None and limit <= 0:
                raise ContractError("smoke root limit must be positive")
            limits = None if limit is None else {
                "development": limit,
                "confirmation": limit,
            }
            _print(
                materialize_dataset(
                    args.output,
                    prior_registry_path=args.prior_registry,
                    split_limits=limits,
                )
            )
        elif args.command == "audit-data":
            _print(
                audit_dataset(
                    args.data_dir,
                    prior_registry_path=args.prior_registry,
                    expect_formal=True if args.expect_formal else None,
                )
            )
        elif args.command == "export-evidence":
            observer, predictors, predictor_device = create_verified_runtime(
                vjepa_source_root=args.vjepa_source_root,
                encoder_checkpoint=args.encoder_checkpoint,
                probe_paths=_seed_paths(args.probe, label="probe"),
                predictor_paths=_seed_paths(args.predictor, label="predictor"),
                feature_cache=args.feature_cache,
                device=args.device,
                base=root,
            )
            _print(
                export_evidence(
                    split=args.split,
                    data_dir=args.data_dir,
                    output_dir=args.output_dir,
                    observer=observer,
                    predictors=predictors,
                    predictor_device=predictor_device,
                    base=root,
                )
            )
        elif args.command == "audit-evidence":
            _print(
                audit_evidence(
                    evidence_dir=args.evidence_dir,
                    data_dir=args.data_dir,
                    split=args.split,
                    base=root,
                )
            )
        elif args.command == "build-panel":
            _print(
                build_panel(
                    args.output_dir,
                    data_dir=args.data_dir,
                    evidence_dir=args.evidence_dir,
                    split=args.split,
                    base=root,
                )
            )
        elif args.command == "audit-panel":
            _print(
                audit_panel(
                    panel_dir=args.panel_dir,
                    data_dir=args.data_dir,
                    evidence_dir=args.evidence_dir,
                    split=args.split,
                    base=root,
                )
            )
        elif args.command == "run":
            _print(
                run_adapter(
                    args.panel_dir,
                    args.runtime,
                    args.output_dir,
                    base=root,
                )
            )
        elif args.command == "score":
            _print(
                score_experiment(
                    args.output_dir,
                    data_dir=args.data_dir,
                    evidence_dir=args.evidence_dir,
                    panel_dir=args.panel_dir,
                    responses_path=args.responses,
                    run_meta_path=args.run_meta,
                    split=args.split,
                    base=root,
                )
            )
        else:  # pragma: no cover
            parser.error("unknown command")
        return 0
    except (ContractError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
