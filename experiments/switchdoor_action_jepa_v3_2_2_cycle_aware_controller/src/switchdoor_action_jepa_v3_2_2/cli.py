from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .data import generate_data, verify_data
from .encoder import cache_latents
from .evaluate import confirm, file_sha256


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SwitchDoor V3.2.2 controller qualification")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate-data")
    generate.add_argument("--force", action="store_true")

    commands.add_parser("verify-data")

    cache = commands.add_parser("cache-latents")
    cache.add_argument(
        "--factory",
        default="switchdoor_action_jepa_v3_2_2.encoder:create_vjepa_encoder",
    )
    cache.add_argument("--source-root", required=True)
    cache.add_argument("--checkpoint", required=True)
    cache.add_argument("--reader-checkpoint-dir", required=True)
    cache.add_argument("--v32-checkpoint-dir", required=True)
    cache.add_argument("--selection-receipt", required=True)
    cache.add_argument("--source-confirmation-report", required=True)
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--batch-size", type=int, default=32)

    confirmation = commands.add_parser("confirm")
    confirmation.add_argument("--v321-base", required=True)
    confirmation.add_argument("--reader-checkpoint-dir", required=True)
    confirmation.add_argument("--v32-checkpoint-dir", required=True)
    confirmation.add_argument("--selection-receipt", required=True)
    confirmation.add_argument("--source-confirmation-report", required=True)
    confirmation.add_argument("--device", default="cuda")
    confirmation.add_argument("--output", required=True)
    return parser


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _interval(metric: dict[str, Any]) -> str:
    estimate = float(metric["estimate"])
    low, high = (float(value) for value in metric["ci95"])
    return f"{estimate:.4f}，95% CI=[{low:.4f}, {high:.4f}]"


def _decision_block(report: dict[str, Any], output_path: str | Path) -> str:
    score = report["score"]
    metrics = score["qualification_metrics"]
    passes = score["full_data_passes"]
    labels = {
        "source_readout_gate": "旧reader来源",
        "oracle_headroom": "oracle headroom",
        "recovery_ratio": "belief恢复率",
        "opposite_directional_flip": "learned反向翻转",
        "oracle_directional_flip_ceiling": "oracle翻转上限",
        "same_color_donor_minus_uniform": "donor泛化",
        "oracle_pair_routing_goal_reach": "oracle pair routing",
    }
    mechanism = "；".join(
        f"{label}={'PASS' if passes[key] else 'FAIL'}" for key, label in labels.items()
    )
    failed = [key for key, passed in passes.items() if not passed]
    if not score["leave_one_seed_out_pass"]:
        failed.append("leave_one_seed_out")
    failed_text = "无" if not failed else ", ".join(failed)
    qualified = bool(score["qualified"])
    primary = metrics["primary_cycle_aware_gain"]
    fresh = metrics["fresh_twin_both_correct"]
    fresh_gate = "PASS" if passes["fresh_twin_both_correct"] else "FAIL"
    evidence = (
        "主比较为正，fresh reader、机制门和LOSO全部通过。"
        if qualified
        else f"正式资格条件未全部满足：{failed_text}。"
    )
    destination = Path(output_path)
    return "\n".join(
        (
            "=== V3.2.2 FINAL DECISION ===",
            "运行有效：PASS",
            f"主比较 cycle-aware - greedy：{_interval(primary)}",
            f"fresh T7 twin gate：{_interval(fresh)} — {fresh_gate}",
            f"关键机制门：{mechanism}",
            f"LOSO：{'PASS' if score['leave_one_seed_out_pass'] else 'FAIL'}",
            f"最终状态：{score['status']}",
            f"主要失败：{failed_text}",
            f"是否进入 V3.3：{'YES' if qualified else 'NO'}",
            f"依据：{evidence}",
            f"报告：{destination}",
            f"SHA256：{file_sha256(destination)}",
            "=== END ===",
        )
    )


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "generate-data":
        result = generate_data(force=arguments.force)
    elif arguments.command == "verify-data":
        result = verify_data()
    elif arguments.command == "cache-latents":
        result = cache_latents(
            factory_spec=arguments.factory,
            source_root=Path(arguments.source_root),
            checkpoint_path=Path(arguments.checkpoint),
            device=arguments.device,
            batch_size=arguments.batch_size,
            reader_checkpoint_dir=arguments.reader_checkpoint_dir,
            v32_checkpoint_dir=arguments.v32_checkpoint_dir,
            selection_receipt=arguments.selection_receipt,
            source_confirmation_report=arguments.source_confirmation_report,
        )
    elif arguments.command == "confirm":
        result = confirm(
            v321_base=arguments.v321_base,
            reader_checkpoint_dir=arguments.reader_checkpoint_dir,
            v32_checkpoint_dir=arguments.v32_checkpoint_dir,
            selection_receipt=arguments.selection_receipt,
            source_confirmation_report=arguments.source_confirmation_report,
            device=arguments.device,
            output_path=arguments.output,
        )
        print(_decision_block(result, arguments.output))
        return 0
    else:  # pragma: no cover - argparse enforces this.
        raise AssertionError(arguments.command)
    _print(result)
    return 0
