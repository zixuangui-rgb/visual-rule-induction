from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .common import ContractError, package_root
from .config import load_config


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _add_data_and_latents(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--latent-dir", required=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-j6",
        description="Direct observed V-JEPA latent to SwitchDoor rule SFT",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary", help="show the machine-readable science contract")

    export = commands.add_parser(
        "export-source-roots",
        help="recreate the compact source-root manifest from the upstream package",
    )
    export.add_argument("--upstream-root", required=True)
    export.add_argument("--output", required=True)

    prepare = commands.add_parser(
        "prepare-data", help="render frames and build Stage A/B datasets"
    )
    prepare.add_argument("--output", required=True)
    prepare.add_argument(
        "--source-manifest",
        default=str(package_root() / "upstream" / "source_roots.jsonl"),
    )
    prepare.add_argument("--smoke-roots-per-split", type=int)

    audit_data = commands.add_parser(
        "audit-data", help="reopen data and verify identities, splits and counts"
    )
    audit_data.add_argument("--data-dir", required=True)
    audit_data.add_argument(
        "--smoke", action="store_true", help="do not require formal dataset counts"
    )

    extract = commands.add_parser(
        "extract-latents", help="run the frozen observed V-JEPA encoder"
    )
    extract.add_argument("--data-dir", required=True)
    extract.add_argument("--cache-dir", required=True)
    extract.add_argument("--vjepa-source-root", required=True)
    extract.add_argument("--vjepa-checkpoint", required=True)
    extract.add_argument("--device", default="auto")
    extract.add_argument("--batch-size", type=int, default=16)

    verify = commands.add_parser(
        "audit-latents", help="verify exact latent coverage, dtype, shape and hashes"
    )
    verify.add_argument("--data-dir", required=True)
    verify.add_argument("--cache-dir", required=True)

    train = commands.add_parser(
        "train-reference",
        help="reference Stage A or Stage B loop; the server may replace its backend",
    )
    train.add_argument("--stage", choices=("stage_a", "stage_b"), required=True)
    train.add_argument(
        "--recipe",
        choices=("projector_only", "projector_plus_lora"),
        required=True,
    )
    _add_data_and_latents(train)
    train.add_argument("--runtime", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--split", action="append", dest="splits", required=True)
    train.add_argument("--epochs", type=int, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--projector-checkpoint")
    train.add_argument("--save-epoch", action="append", type=int, dest="save_epochs")
    train.add_argument(
        "--selection",
        help="required for train+dev final training; frozen output of select-dev",
    )

    state = commands.add_parser(
        "evaluate-state", help="candidate-score the Stage A observable state task"
    )
    _add_data_and_latents(state)
    state.add_argument("--runtime", required=True)
    state.add_argument("--checkpoint-dir", required=True)
    state.add_argument("--split", choices=("dev", "confirmation"), required=True)
    state.add_argument("--output-dir", required=True)
    state.add_argument(
        "--selection",
        help="required for confirmation; frozen output of select-dev",
    )

    rule = commands.add_parser(
        "evaluate-rule", help="candidate-score one Stage B condition"
    )
    _add_data_and_latents(rule)
    rule.add_argument("--runtime", required=True)
    rule.add_argument("--checkpoint-dir", required=True)
    rule.add_argument(
        "--recipe",
        choices=("projector_only", "projector_plus_lora"),
        required=True,
    )
    rule.add_argument("--split", choices=("dev", "confirmation"), required=True)
    rule.add_argument(
        "--condition",
        choices=(
            "full_history",
            "history_masked",
            "middle_frame_only",
            "final_frame_only",
            "cross_episode_swap",
        ),
        required=True,
    )
    rule.add_argument("--output-dir", required=True)
    rule.add_argument(
        "--selection",
        help="required for confirmation; frozen output of select-dev",
    )

    select = commands.add_parser(
        "select-dev", help="apply the frozen development checkpoint selection rule"
    )
    select.add_argument("--report", action="append", required=True)
    select.add_argument("--output", required=True)

    compare = commands.add_parser(
        "compare-reports", help="paired-root bootstrap two rule reports"
    )
    compare.add_argument("--left", required=True)
    compare.add_argument("--right", required=True)
    compare.add_argument(
        "--metric",
        choices=("edge_exact", "full_rule_exact"),
        default="edge_exact",
    )
    compare.add_argument("--output", required=True)

    summarize = commands.add_parser(
        "summarize-confirmation",
        help="aggregate all 3-seed by 5-condition confirmation reports by root",
    )
    summarize.add_argument("--selection", required=True)
    summarize.add_argument("--report", action="append", required=True)
    summarize.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "summary":
            _print(load_config())
        elif args.command == "export-source-roots":
            from .data import export_source_roots

            _print(export_source_roots(args.upstream_root, args.output))
        elif args.command == "prepare-data":
            from .data import prepare_data

            _print(
                prepare_data(
                    args.output,
                    source_manifest=args.source_manifest,
                    smoke_roots_per_split=args.smoke_roots_per_split,
                )
            )
        elif args.command == "audit-data":
            from .data import audit_prepared

            _print(audit_prepared(args.data_dir, formal=not args.smoke))
        elif args.command == "extract-latents":
            from .latent import extract_features

            _print(
                extract_features(
                    args.data_dir,
                    args.cache_dir,
                    source_root=args.vjepa_source_root,
                    checkpoint_path=args.vjepa_checkpoint,
                    device=args.device,
                    batch_size=args.batch_size,
                )
            )
        elif args.command == "audit-latents":
            from .latent import verify_features

            _print(verify_features(args.data_dir, args.cache_dir))
        elif args.command == "train-reference":
            from .training import train_reference

            _print(
                train_reference(
                    stage=args.stage,
                    recipe=args.recipe,
                    data_dir=args.data_dir,
                    latent_dir=args.latent_dir,
                    runtime_path=args.runtime,
                    output_dir=args.output_dir,
                    splits=args.splits,
                    epochs=args.epochs,
                    seed=args.seed,
                    projector_checkpoint=args.projector_checkpoint,
                    save_epochs=args.save_epochs,
                    selection_path=args.selection,
                )
            )
        elif args.command == "evaluate-state":
            from .evaluation import evaluate_state_reference

            _print(
                evaluate_state_reference(
                    data_dir=args.data_dir,
                    latent_dir=args.latent_dir,
                    runtime_path=args.runtime,
                    checkpoint_dir=args.checkpoint_dir,
                    split=args.split,
                    output_dir=args.output_dir,
                    selection_path=args.selection,
                )
            )
        elif args.command == "evaluate-rule":
            from .evaluation import evaluate_rule_reference

            _print(
                evaluate_rule_reference(
                    data_dir=args.data_dir,
                    latent_dir=args.latent_dir,
                    runtime_path=args.runtime,
                    checkpoint_dir=args.checkpoint_dir,
                    recipe=args.recipe,
                    split=args.split,
                    condition=args.condition,
                    output_dir=args.output_dir,
                    selection_path=args.selection,
                )
            )
        elif args.command == "select-dev":
            from .selection import select_development_checkpoint

            _print(
                select_development_checkpoint(
                    args.report, output_path=args.output
                )
            )
        elif args.command == "compare-reports":
            from .selection import compare_reports

            _print(
                compare_reports(
                    args.left,
                    args.right,
                    metric=args.metric,
                    output_path=args.output,
                )
            )
        elif args.command == "summarize-confirmation":
            from .selection import summarize_confirmation

            _print(
                summarize_confirmation(
                    args.report,
                    selection_path=args.selection,
                    output_path=args.output,
                )
            )
        else:  # pragma: no cover
            parser.error("unknown command")
        return 0
    except (ContractError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 2  # pragma: no cover
