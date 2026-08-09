from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .config import load_config
from .data import audit_panel, build_panel
from .evaluation import evaluate_projector_checkpoint
from .predictor import generate_prediction_bundle
from .scoring import score_latent_bundle, summarize_evaluations


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="j7-predicted-latent",
        description="J7 matched observed-to-predicted latent insertion reference implementation",
    )
    parser.add_argument("--config", help="optional scientific config path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("audit-config")

    prepare = sub.add_parser("prepare-panel")
    prepare.add_argument("--j6-data-dir", required=True)
    prepare.add_argument("--output-dir", required=True)

    panel = sub.add_parser("audit-panel")
    panel.add_argument("--panel", required=True)

    predict = sub.add_parser("predict")
    predict.add_argument("--panel", required=True)
    predict.add_argument("--panel-receipt", required=True)
    predict.add_argument("--j6-data-dir", required=True)
    predict.add_argument("--observed-latent-dir", required=True)
    predict.add_argument("--predictor-checkpoint", required=True)
    predict.add_argument("--predictor-seed", type=int, required=True)
    predict.add_argument("--output-dir", required=True)
    predict.add_argument("--device", default="cuda")
    predict.add_argument("--batch-size", type=int, default=64)

    diagnose = sub.add_parser("diagnose-latents")
    diagnose.add_argument("--panel", required=True)
    diagnose.add_argument("--panel-receipt", required=True)
    diagnose.add_argument("--j6-data-dir", required=True)
    diagnose.add_argument("--observed-latent-dir", required=True)
    diagnose.add_argument("--bundle", required=True)
    diagnose.add_argument("--bundle-receipt", required=True)
    diagnose.add_argument("--output", required=True)

    evaluate = sub.add_parser("evaluate-projector")
    evaluate.add_argument("--panel", required=True)
    evaluate.add_argument("--panel-receipt", required=True)
    evaluate.add_argument("--j6-data-dir", required=True)
    evaluate.add_argument("--observed-latent-dir", required=True)
    evaluate.add_argument("--j6-runtime", required=True)
    evaluate.add_argument("--j6-checkpoint-dir", required=True)
    evaluate.add_argument("--j6-seed", type=int, required=True)
    evaluate.add_argument("--expected-j6-artifact-sha256", required=True)
    evaluate.add_argument(
        "--prediction-receipts", nargs=3, required=True, metavar="RECEIPT"
    )
    evaluate.add_argument("--output-dir", required=True)

    summary = sub.add_parser("summarize")
    summary.add_argument("--evaluation-dir", required=True)
    summary.add_argument("--latent-diagnostics", nargs=3, required=True)
    summary.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    config_path = args.config
    if args.command == "audit-config":
        _print(load_config(config_path))
        return
    if args.command == "prepare-panel":
        _print(build_panel(args.j6_data_dir, args.output_dir, config_path=config_path))
        return
    if args.command == "audit-panel":
        _print(audit_panel(args.panel, config_path=config_path))
        return
    if args.command == "predict":
        _print(
            generate_prediction_bundle(
                panel_path=args.panel,
                panel_receipt_path=args.panel_receipt,
                j6_data_dir=args.j6_data_dir,
                observed_latent_dir=args.observed_latent_dir,
                predictor_checkpoint=args.predictor_checkpoint,
                predictor_seed=args.predictor_seed,
                output_dir=args.output_dir,
                device=args.device,
                batch_size=args.batch_size,
                config_path=config_path,
            )
        )
        return
    if args.command == "diagnose-latents":
        _print(
            score_latent_bundle(
                panel_path=args.panel,
                panel_receipt_path=args.panel_receipt,
                j6_data_dir=args.j6_data_dir,
                observed_latent_dir=args.observed_latent_dir,
                bundle_path=args.bundle,
                receipt_path=args.bundle_receipt,
                output_path=args.output,
                config_path=config_path,
            )
        )
        return
    if args.command == "evaluate-projector":
        _print(
            evaluate_projector_checkpoint(
                panel_path=args.panel,
                panel_receipt_path=args.panel_receipt,
                j6_data_dir=args.j6_data_dir,
                observed_latent_dir=args.observed_latent_dir,
                j6_runtime_path=args.j6_runtime,
                j6_checkpoint_dir=args.j6_checkpoint_dir,
                j6_seed=args.j6_seed,
                prediction_receipt_paths=args.prediction_receipts,
                output_dir=args.output_dir,
                expected_j6_artifact_sha256=args.expected_j6_artifact_sha256,
                config_path=config_path,
            )
        )
        return
    if args.command == "summarize":
        reports = sorted(Path(args.evaluation_dir).glob("j6_*/**/report.json"))
        _print(
            summarize_evaluations(
                reports,
                args.latent_diagnostics,
                args.output,
                config_path=config_path,
            )
        )
        return
    raise AssertionError(f"unhandled command: {args.command}")
