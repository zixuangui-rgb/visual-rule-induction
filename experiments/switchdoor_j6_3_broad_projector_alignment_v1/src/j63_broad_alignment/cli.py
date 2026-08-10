from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from .config import ARMS, default_config_path, load_config, scientific_config_sha256
from .data import audit_data, prepare_data
from .latent import audit_latent_cache


def _base(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=str(default_config_path()))


def _science_inputs(parser: argparse.ArgumentParser) -> None:
    _base(parser)
    parser.add_argument("--upstream-data", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--latents", required=True)


def _training_runtime(parser: argparse.ArgumentParser) -> None:
    _science_inputs(parser)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--micro-batch", type=int, required=True)
    parser.add_argument("--gradient-accumulation", type=int, required=True)
    parser.add_argument("--data-parallel-replicas", type=int, default=1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="j63-align",
        description="J6.3 paired broad projector-alignment reference implementation",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-config")
    _base(validate)

    prepare = commands.add_parser("prepare-data")
    _base(prepare)
    prepare.add_argument("--upstream-data", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--smoke-roots-per-split", type=int)

    audit = commands.add_parser("audit-data")
    _base(audit)
    audit.add_argument("--data", required=True)

    latent = commands.add_parser("audit-latents")
    _science_inputs(latent)

    align = commands.add_parser("train-alignment")
    _training_runtime(align)
    align.add_argument("--initial-projector", required=True)

    rule = commands.add_parser("train-rule-sft")
    _training_runtime(rule)
    rule.add_argument("--aligned-projector", required=True)

    align_eval = commands.add_parser("evaluate-alignment")
    _science_inputs(align_eval)
    align_eval.add_argument("--runtime", required=True)
    align_eval.add_argument("--aligned-projector", required=True)
    align_eval.add_argument("--arm", choices=ARMS, required=True)
    align_eval.add_argument("--seed", type=int, required=True)
    align_eval.add_argument("--split", choices=("dev", "confirmation"), required=True)
    align_eval.add_argument("--output", required=True)

    rule_eval = commands.add_parser("evaluate-rules")
    _science_inputs(rule_eval)
    rule_eval.add_argument("--runtime", required=True)
    rule_eval.add_argument("--aligned-projector", required=True)
    rule_eval.add_argument("--rule-checkpoint", required=True)
    rule_eval.add_argument("--arm", choices=ARMS, required=True)
    rule_eval.add_argument("--seed", type=int, required=True)
    rule_eval.add_argument("--split", choices=("dev", "confirmation"), required=True)
    rule_eval.add_argument("--output", required=True)

    summarize = commands.add_parser("summarize")
    _base(summarize)
    summarize.add_argument("--reports", nargs="+", required=True)
    summarize.add_argument("--output", required=True)

    probe = commands.add_parser("probe-recoverability")
    _science_inputs(probe)
    probe.add_argument(
        "--representation",
        choices=("raw_jepa_latent", "projected_soft_tokens"),
        required=True,
    )
    probe.add_argument("--projector")
    probe.add_argument("--device", default="cpu")
    probe.add_argument("--batch-size", type=int, default=64)
    probe.add_argument("--output", required=True)
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.command == "validate-config":
        config = load_config(args.config)
        return {
            "valid": True,
            "protocol_id": config["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(config),
        }
    if args.command == "prepare-data":
        return prepare_data(
            args.upstream_data,
            args.output,
            config=load_config(args.config),
            roots_per_split=args.smoke_roots_per_split,
        )
    if args.command == "audit-data":
        return audit_data(args.data, load_config(args.config))
    if args.command == "audit-latents":
        return audit_latent_cache(
            args.upstream_data, args.data, args.latents, load_config(args.config)
        )
    if args.command == "train-alignment":
        from .training import train_alignment

        return train_alignment(
            config_path=args.config,
            runtime_path=args.runtime,
            upstream_data=args.upstream_data,
            data_dir=args.data,
            latent_dir=args.latents,
            arm=args.arm,
            seed=args.seed,
            initial_projector_path=args.initial_projector,
            output_dir=args.output,
            micro_batch_size=args.micro_batch,
            gradient_accumulation_steps=args.gradient_accumulation,
            data_parallel_replicas=args.data_parallel_replicas,
        )
    if args.command == "train-rule-sft":
        from .training import train_rule_sft

        return train_rule_sft(
            config_path=args.config,
            runtime_path=args.runtime,
            upstream_data=args.upstream_data,
            data_dir=args.data,
            latent_dir=args.latents,
            aligned_projector_path=args.aligned_projector,
            arm=args.arm,
            seed=args.seed,
            output_dir=args.output,
            micro_batch_size=args.micro_batch,
            gradient_accumulation_steps=args.gradient_accumulation,
            data_parallel_replicas=args.data_parallel_replicas,
        )
    if args.command == "evaluate-alignment":
        from .evaluation import evaluate_alignment

        return evaluate_alignment(
            config_path=args.config,
            runtime_path=args.runtime,
            upstream_data=args.upstream_data,
            data_dir=args.data,
            latent_dir=args.latents,
            aligned_projector_path=args.aligned_projector,
            arm=args.arm,
            seed=args.seed,
            split=args.split,
            output_dir=args.output,
        )
    if args.command == "evaluate-rules":
        from .evaluation import evaluate_rules

        return evaluate_rules(
            config_path=args.config,
            runtime_path=args.runtime,
            upstream_data=args.upstream_data,
            data_dir=args.data,
            latent_dir=args.latents,
            aligned_projector_path=args.aligned_projector,
            rule_checkpoint_dir=args.rule_checkpoint,
            arm=args.arm,
            seed=args.seed,
            split=args.split,
            output_dir=args.output,
        )
    if args.command == "summarize":
        from .scoring import summarize_rule_reports

        return summarize_rule_reports(
            args.reports,
            config_path=args.config,
            output_path=args.output,
        )
    if args.command == "probe-recoverability":
        from .probe import run_recoverability_probe

        return run_recoverability_probe(
            config_path=args.config,
            upstream_data=args.upstream_data,
            data_dir=args.data,
            latent_dir=args.latents,
            representation=args.representation,
            projector_path=args.projector,
            output_dir=args.output,
            device=args.device,
            batch_size=args.batch_size,
        )
    raise AssertionError(f"unhandled command: {args.command}")


def main(argv: Sequence[str] | None = None) -> None:
    result = run(build_parser().parse_args(argv))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
