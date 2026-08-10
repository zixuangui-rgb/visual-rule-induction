from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from .common import ContractError, read_json, write_json
from .config import DEFAULT_CONFIG_PATH, load_config
from .evaluation import RULE_CONDITIONS


def _config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-j62",
        description="J6.2 factor-balanced observed-latent rule experiment",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-config", help="validate the scientific config")
    _config_argument(validate)

    prepare = commands.add_parser("prepare-data", help="prepare formal or smoke data")
    _config_argument(prepare)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument(
        "--prior-data-dir",
        action="append",
        default=[],
        help=(
            "prior formal prepared-data directory used for disjointness audit; "
            "repeat for every required prior protocol"
        ),
    )
    prepare.add_argument(
        "--smoke-roots-per-partition",
        type=int,
        help="development smoke only; omit for the registered formal counts",
    )

    audit = commands.add_parser("audit-data", help="audit a prepared dataset")
    _config_argument(audit)
    audit.add_argument("--data-dir", required=True)
    audit.add_argument("--smoke", action="store_true")

    extract = commands.add_parser(
        "extract-features", help="extract frozen observed V-JEPA frame features"
    )
    _config_argument(extract)
    extract.add_argument("--data-dir", required=True)
    extract.add_argument("--latent-dir", required=True)
    extract.add_argument("--runtime", required=True)
    extract.add_argument("--encoder-factory", required=True)
    extract.add_argument("--batch-size", type=int, default=16)

    verify = commands.add_parser("verify-features", help="verify latent-cache coverage")
    _config_argument(verify)
    verify.add_argument("--data-dir", required=True)
    verify.add_argument("--latent-dir", required=True)

    train = commands.add_parser("train", help="run the Stage A or B reference loop")
    _config_argument(train)
    train.add_argument("--stage", choices=("a", "b"), required=True)
    train.add_argument("--arm", required=True)
    train.add_argument("--data-dir", required=True)
    train.add_argument("--latent-dir", required=True)
    train.add_argument("--runtime", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--splits", nargs="+", choices=("train", "dev"), required=True)
    train.add_argument("--epochs", type=int, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--checkpoint-dir")
    train.add_argument("--save-epochs", nargs="+", type=int)
    train.add_argument("--selection")

    freeze = commands.add_parser(
        "freeze-final-bundle",
        help="freeze the complete three-seed final checkpoint membership list",
    )
    _config_argument(freeze)
    freeze.add_argument("--checkpoint-dir", nargs="+", required=True)
    freeze.add_argument("--selection", required=True)
    freeze.add_argument("--output", required=True)

    rule = commands.add_parser("evaluate-rule", help="run four-candidate rule evaluation")
    _config_argument(rule)
    rule.add_argument("--data-dir", required=True)
    rule.add_argument("--latent-dir", required=True)
    rule.add_argument("--runtime", required=True)
    rule.add_argument("--checkpoint-dir", required=True)
    rule.add_argument("--arm", required=True)
    rule.add_argument("--split", choices=("dev", "confirmation"), required=True)
    rule.add_argument("--condition", choices=RULE_CONDITIONS, default="normal")
    rule.add_argument("--output-dir", required=True)
    rule.add_argument("--selection")
    rule.add_argument("--final-bundle")

    state = commands.add_parser(
        "evaluate-state", help="evaluate the Stage A 12-way state readout"
    )
    _config_argument(state)
    state.add_argument("--data-dir", required=True)
    state.add_argument("--latent-dir", required=True)
    state.add_argument("--runtime", required=True)
    state.add_argument("--checkpoint-dir", required=True)
    state.add_argument("--arm", required=True)
    state.add_argument("--stage", choices=("a",), default="a")
    state.add_argument("--split", choices=("dev",), default="dev")
    state.add_argument("--output-dir", required=True)

    score_rule = commands.add_parser("score-rule", help="score a rule prediction JSONL")
    score_rule.add_argument("--predictions", required=True)
    score_rule.add_argument("--output")

    score_state = commands.add_parser("score-state", help="score a state prediction JSONL")
    score_state.add_argument("--predictions", required=True)
    score_state.add_argument("--output")

    select = commands.add_parser("select-dev", help="freeze one 2x2 arm and epoch")
    _config_argument(select)
    select.add_argument("--reports", nargs="+", required=True)
    select.add_argument("--output", required=True)

    aggregate = commands.add_parser(
        "aggregate-seeds", help="aggregate the three final seeds inside root"
    )
    _config_argument(aggregate)
    aggregate.add_argument("--reports", nargs="+", required=True)
    aggregate.add_argument("--selection", required=True)
    aggregate.add_argument("--final-bundle", required=True)
    aggregate.add_argument("--output", required=True)

    contrasts = commands.add_parser(
        "dev-contrasts", help="summarize registered diagnostic arm contrasts"
    )
    _config_argument(contrasts)
    contrasts.add_argument(
        "--report",
        action="append",
        required=True,
        metavar="ARM=PATH",
        help="repeat once for every registered contrast arm",
    )
    contrasts.add_argument("--selection", required=True)
    contrasts.add_argument("--output", required=True)
    return parser


def _arm_reports(values: Sequence[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for value in values:
        arm, separator, path = value.partition("=")
        if not separator or not arm or not path or arm in result:
            raise ContractError("--report values must be unique ARM=PATH pairs")
        result[arm] = read_json(path)
    return result


def dispatch(args: argparse.Namespace) -> Any:
    if args.command == "validate-config":
        config = load_config(args.config)
        return {"protocol_id": config["protocol_id"], "valid": True}
    if args.command == "prepare-data":
        from .data import prepare_data

        return prepare_data(
            args.output_dir,
            config=load_config(args.config),
            roots_per_partition=args.smoke_roots_per_partition,
            prior_data_dirs=args.prior_data_dir,
        )
    if args.command == "audit-data":
        from .data import audit_prepared

        return audit_prepared(
            args.data_dir, load_config(args.config), formal=not args.smoke
        )
    if args.command == "extract-features":
        from .latent import extract_features

        return extract_features(
            args.data_dir,
            args.latent_dir,
            encoder_factory=args.encoder_factory,
            runtime=read_json(args.runtime),
            batch_size=args.batch_size,
            config=load_config(args.config),
        )
    if args.command == "verify-features":
        from .latent import verify_features

        return verify_features(
            args.data_dir, args.latent_dir, load_config(args.config)
        )
    if args.command == "train":
        from .training import train_reference

        return train_reference(
            stage=args.stage,
            arm=args.arm,
            data_dir=args.data_dir,
            latent_dir=args.latent_dir,
            runtime_path=args.runtime,
            output_dir=args.output_dir,
            splits=args.splits,
            epochs=args.epochs,
            seed=args.seed,
            checkpoint_dir=args.checkpoint_dir,
            save_epochs=args.save_epochs,
            selection_path=args.selection,
            config_path=args.config,
        )
    if args.command == "freeze-final-bundle":
        from .training import freeze_final_bundle

        return freeze_final_bundle(
            args.checkpoint_dir,
            selection_path=args.selection,
            config=load_config(args.config),
            output_path=args.output,
        )
    if args.command == "evaluate-rule":
        from .evaluation import evaluate_rule_reference

        return evaluate_rule_reference(
            data_dir=args.data_dir,
            latent_dir=args.latent_dir,
            runtime_path=args.runtime,
            checkpoint_dir=args.checkpoint_dir,
            arm=args.arm,
            split=args.split,
            condition=args.condition,
            output_dir=args.output_dir,
            selection_path=args.selection,
            final_bundle_path=args.final_bundle,
            config_path=args.config,
        )
    if args.command == "evaluate-state":
        from .evaluation import evaluate_state_reference

        return evaluate_state_reference(
            data_dir=args.data_dir,
            latent_dir=args.latent_dir,
            runtime_path=args.runtime,
            checkpoint_dir=args.checkpoint_dir,
            arm=args.arm,
            split=args.split,
            output_dir=args.output_dir,
            config_path=args.config,
        )
    if args.command == "score-rule":
        from .evaluation import score_rule_prediction_file

        return score_rule_prediction_file(args.predictions, output_path=args.output)
    if args.command == "score-state":
        from .evaluation import score_state_prediction_file

        return score_state_prediction_file(args.predictions, output_path=args.output)
    if args.command == "select-dev":
        from .selection import select_development_files

        return select_development_files(
            args.reports,
            config=load_config(args.config),
            output_path=args.output,
        )
    if args.command == "aggregate-seeds":
        from .evaluation import aggregate_seed_report_files

        return aggregate_seed_report_files(
            args.reports,
            config=load_config(args.config),
            selection_path=args.selection,
            final_bundle_path=args.final_bundle,
            output_path=args.output,
        )
    if args.command == "dev-contrasts":
        from .selection import summarize_registered_dev_contrasts

        report = summarize_registered_dev_contrasts(
            _arm_reports(args.report),
            config=load_config(args.config),
            selection=read_json(args.selection),
        )
        write_json(args.output, report)
        return report
    raise ContractError(f"unsupported command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = dispatch(args)
    except (ContractError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
