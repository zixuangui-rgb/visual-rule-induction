from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _confirmation_decision(report: dict[str, Any], output_path: str | Path) -> dict[str, Any]:
    """Return the short server-facing decision without replaying raw report rows to stdout."""

    summary = report["summary"]
    qualification = summary["qualification"]
    history_gates = {
        "efficiency": bool(qualification["efficiency_passed"]),
        "mechanism": bool(qualification["mechanism_passed"]),
        "cross_layout": bool(qualification["cross_layout_passed"]),
        "evidence_content": bool(qualification["evidence_content_passed"]),
        "leave_one_seed_out": bool(qualification["leave_one_seed_out_passed"]),
    }
    positive_controls = {
        "fresh_t7_win_including_loso": bool(qualification["fresh_reader_passed"]),
        "oracle_headroom": bool(summary["oracle_minus_uniform_efficiency"]["passed"]),
        "oracle_directional_flip_ceiling": bool(
            summary["oracle_directional_flip_ceiling"]["passed"]
        ),
    }
    source_gate = bool(qualification["source_v3_2_2_qualified"])
    failed = [
        *(name for name, passed in positive_controls.items() if not passed),
        *(name for name, passed in history_gates.items() if not passed),
    ]
    if not source_gate:
        failed.insert(0, "source_v3_2_2")
    output = Path(output_path)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return {
        "status": str(qualification["status"]),
        "qualified_for_v4": bool(qualification["qualified_for_v4"]),
        "source_gate": source_gate,
        "positive_controls": positive_controls,
        "history_gates": history_gates,
        "failed_gates": failed,
        "report_path": str(output.resolve()),
        "report_sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SwitchDoor Action-JEPA V3.3")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate-data")
    generate.add_argument("--force", action="store_true")
    sub.add_parser("verify-data")

    cache = sub.add_parser("cache-latents")
    cache.add_argument(
        "--factory",
        default="switchdoor_action_jepa_v3_3.encoder:create_vjepa_encoder",
    )
    cache.add_argument("--source-root", required=True)
    cache.add_argument("--checkpoint", required=True)
    cache.add_argument("--device", required=True)
    cache.add_argument("--batch-size", type=int, default=32)
    cache.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "selection", "confirmation"),
        default=["train", "selection"],
    )
    cache.add_argument(
        "--checkpoint-dir",
        help="Frozen V3.3 checkpoint grid; required only for confirmation caching.",
    )
    cache.add_argument(
        "--reader-checkpoint-dir",
        required=True,
        help="Frozen seed-matched V3.2.1 t7_repaired checkpoint root.",
    )
    cache.add_argument(
        "--v3-2-checkpoint-dir",
        required=True,
        help="Frozen seed-matched V3.2 Predictor/DualTargetValue checkpoint root.",
    )
    cache.add_argument(
        "--v3-2-2-confirmation-report",
        required=True,
        help="Qualified V3.2.2 final confirmation report bound to both source grids.",
    )

    train = sub.add_parser("train")
    train.add_argument("--device", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--v3-2-checkpoint-dir", required=True)
    train.add_argument("--reader-checkpoint-dir", required=True)
    train.add_argument("--v3-2-2-confirmation-report", required=True)
    train.add_argument("--feature-batch-size", type=int, default=256)

    confirm = sub.add_parser("confirm", aliases=["evaluate"])
    confirm.add_argument("--device", required=True)
    confirm.add_argument("--checkpoint-dir", required=True)
    confirm.add_argument("--v3-2-checkpoint-dir", required=True)
    confirm.add_argument("--reader-checkpoint-dir", required=True)
    confirm.add_argument("--v3-2-2-confirmation-report", required=True)
    confirm.add_argument("--output", required=True)

    arguments = parser.parse_args()
    if arguments.command == "generate-data":
        from .data import generate_data

        _print(generate_data(force=arguments.force))
    elif arguments.command == "verify-data":
        from .data import verify_data

        _print(verify_data())
    elif arguments.command == "cache-latents":
        from .encoder import cache_latents

        _print(
            cache_latents(
                factory_spec=arguments.factory,
                source_root=arguments.source_root,
                checkpoint_path=arguments.checkpoint,
                device=arguments.device,
                batch_size=arguments.batch_size,
                splits=arguments.splits,
                checkpoint_dir=arguments.checkpoint_dir,
                reader_checkpoint_dir=arguments.reader_checkpoint_dir,
                v32_checkpoint_dir=arguments.v3_2_checkpoint_dir,
                v322_final_report=arguments.v3_2_2_confirmation_report,
            )
        )
    elif arguments.command == "train":
        from .train import train_all

        _print(
            train_all(
                device=arguments.device,
                output_dir=Path(arguments.output_dir),
                v32_checkpoint_dir=Path(arguments.v3_2_checkpoint_dir),
                reader_checkpoint_dir=Path(arguments.reader_checkpoint_dir),
                v322_confirmation_report=Path(arguments.v3_2_2_confirmation_report),
                feature_batch_size=arguments.feature_batch_size,
            )
        )
    else:
        from .evaluate import evaluate

        report = evaluate(
            checkpoint_dir=arguments.checkpoint_dir,
            v32_checkpoint_dir=arguments.v3_2_checkpoint_dir,
            reader_checkpoint_dir=arguments.reader_checkpoint_dir,
            v322_confirmation_report=arguments.v3_2_2_confirmation_report,
            device=arguments.device,
            output_path=arguments.output,
        )
        _print(_confirmation_decision(report, arguments.output))
