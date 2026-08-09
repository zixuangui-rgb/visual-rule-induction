"""Thin CLI over the J8 scientific interfaces; servers may replace launch code."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from . import ARMS, ContractError
from .config import load_config, package_root
from .modeling import read_json


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _add_science_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--system-prompt", required=True)
    parser.add_argument("--j6-projector-checkpoint", required=True)
    parser.add_argument("--predictor-checkpoint")


def _add_decision_inputs(parser: argparse.ArgumentParser) -> None:
    _add_science_inputs(parser)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--latent-source", required=True)
    parser.add_argument("--encoder-attestation", required=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="j8-policy",
        description="Frozen-JEPA/J2f short-horizon policy SFT reference",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summary", help="print the machine-readable config")
    summary.add_argument("--config", required=True)

    prepare_data = commands.add_parser("prepare-data", help="generate and audit J8 roots")
    prepare_data.add_argument("--config", required=True)
    prepare_data.add_argument("--prior-registry")
    prepare_data.add_argument("--output-dir", required=True)

    audit_data = commands.add_parser("audit-data", help="replay the complete data audit")
    audit_data.add_argument("--data-dir", required=True)
    audit_data.add_argument(
        "--prior-registry",
        default=str(package_root() / "upstream" / "prior_semantic_orbits.json"),
    )

    records = commands.add_parser(
        "prepare-records", help="join public inputs with private SFT routing labels"
    )
    records.add_argument("--data-dir", required=True)
    records.add_argument("--output", required=True)
    records.add_argument(
        "--splits",
        nargs="+",
        choices=("preflight", "train", "dev", "confirmation"),
        required=True,
    )

    scenarios = commands.add_parser(
        "prepare-scenarios", help="export the private closed-loop environment panel"
    )
    scenarios.add_argument("--data-dir", required=True)
    scenarios.add_argument("--split", choices=("dev", "confirmation"), required=True)
    scenarios.add_argument("--output", required=True)

    cache = commands.add_parser(
        "cache-latents", help="build or strictly reuse the observed JEPA latent cache"
    )
    cache.add_argument("--config", required=True)
    cache.add_argument("--data-dir", required=True)
    cache.add_argument("--output-dir", required=True)
    cache.add_argument("--encoder-attestation", required=True)
    cache.add_argument("--encoder-factory")
    cache.add_argument("--factory-kwargs")
    cache.add_argument("--batch-size", type=int, required=True)

    audit_latents = commands.add_parser(
        "audit-latents", help="verify the exact source-image to latent registry"
    )
    audit_latents.add_argument("--config", required=True)
    audit_latents.add_argument("--data-dir", required=True)
    audit_latents.add_argument("--manifest", required=True)
    audit_latents.add_argument("--encoder-attestation", required=True)

    controls = commands.add_parser(
        "build-controls", help="build the fixed confirmation decision interventions"
    )
    controls.add_argument("--data-dir", required=True)
    controls.add_argument("--split", choices=("confirmation",), required=True)
    controls.add_argument("--output", required=True)

    preflight = commands.add_parser(
        "preflight",
        help="one micro forward/backward/save/reload validity check",
    )
    _add_decision_inputs(preflight)
    preflight.add_argument("--output-dir", required=True)
    preflight.add_argument("--seed", type=int, required=True)

    baseline = commands.add_parser(
        "baseline",
        help="five-action candidate scoring before J8 training",
    )
    _add_decision_inputs(baseline)
    baseline.add_argument("--split", choices=("dev",), required=True)
    baseline.add_argument("--output-dir", required=True)

    train = commands.add_parser(
        "train",
        help="fixed three-epoch projector plus rank-16 LoRA SFT",
    )
    _add_decision_inputs(train)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--seed", type=int, required=True)

    evaluate = commands.add_parser(
        "evaluate-decisions",
        help="five-action candidate scoring for one trained checkpoint",
    )
    _add_decision_inputs(evaluate)
    evaluate.add_argument("--split", choices=("dev", "confirmation"), required=True)
    evaluate.add_argument("--policy-checkpoint", required=True)
    evaluate.add_argument("--output-dir", required=True)

    evaluate_controls = commands.add_parser(
        "evaluate-controls", help="run fixed interventions on a trained predicted policy"
    )
    evaluate_controls.add_argument("--runtime", required=True)
    evaluate_controls.add_argument("--config", required=True)
    evaluate_controls.add_argument("--system-prompt", required=True)
    evaluate_controls.add_argument("--j6-projector-checkpoint", required=True)
    evaluate_controls.add_argument("--predictor-checkpoint", required=True)
    evaluate_controls.add_argument("--records", required=True)
    evaluate_controls.add_argument("--latent-source", required=True)
    evaluate_controls.add_argument("--encoder-attestation", required=True)
    evaluate_controls.add_argument("--data-dir", required=True)
    evaluate_controls.add_argument("--control-plans", required=True)
    evaluate_controls.add_argument("--policy-checkpoint", required=True)
    evaluate_controls.add_argument("--output-dir", required=True)

    rollout = commands.add_parser(
        "evaluate-rollouts",
        help="closed-loop reference agent using a server-supplied environment adapter",
    )
    _add_science_inputs(rollout)
    rollout.add_argument("--data-dir", required=True)
    rollout.add_argument("--split", choices=("dev", "confirmation"), required=True)
    rollout.add_argument("--scenarios", required=True)
    rollout.add_argument("--latent-source", required=True)
    rollout.add_argument("--encoder-attestation", required=True)
    rollout.add_argument("--encoder-factory", required=True)
    rollout.add_argument("--encoder-factory-kwargs")
    rollout.add_argument("--environment-factory", required=True)
    rollout.add_argument("--policy-checkpoint")
    rollout.add_argument("--max-steps", type=int, required=True)
    rollout.add_argument("--output-dir", required=True)

    score = commands.add_parser(
        "score", help="recompute fixed-decision and closed-loop root-level results"
    )
    score.add_argument("--data-dir", required=True)
    score.add_argument("--config", required=True)
    score.add_argument("--split", choices=("confirmation",), required=True)
    score.add_argument("--fixed-predictions", required=True)
    score.add_argument("--closed-loop-episodes", required=True)
    score.add_argument("--checkpoint-registry", required=True)
    score.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "summary":
            _print(load_config(args.config))
        elif args.command == "prepare-data":
            from .data import prepare_data

            _print(
                prepare_data(
                    args.output_dir,
                    prior_registry=args.prior_registry,
                    experiment_config=args.config,
                )
            )
        elif args.command == "audit-data":
            from .data import audit_data

            _print(audit_data(args.data_dir, prior_registry=args.prior_registry))
        elif args.command == "prepare-records":
            from .data import prepare_training_records

            _print(
                prepare_training_records(
                    args.data_dir,
                    args.output,
                    splits=args.splits,
                )
            )
        elif args.command == "prepare-scenarios":
            from .data import prepare_rollout_scenarios

            _print(prepare_rollout_scenarios(args.data_dir, args.split, args.output))
        elif args.command == "cache-latents":
            from .latents import build_latent_cache

            kwargs = read_json(args.factory_kwargs) if args.factory_kwargs else None
            _print(
                build_latent_cache(
                    args.data_dir,
                    args.output_dir,
                    args.encoder_attestation,
                    batch_encoder_factory=args.encoder_factory,
                    factory_kwargs=kwargs,
                    batch_size=args.batch_size,
                    config_path=args.config,
                )
            )
        elif args.command == "audit-latents":
            from .latents import audit_latent_cache

            _print(
                audit_latent_cache(
                    args.data_dir,
                    args.manifest,
                    args.encoder_attestation,
                    config_path=args.config,
                )
            )
        elif args.command == "build-controls":
            from .controls import build_control_plans

            rows = build_control_plans(args.data_dir, args.split, args.output)
            _print({"rows": len(rows), "performance_gate": None})
        elif args.command == "preflight":
            from .training import preflight_reference

            _print(
                preflight_reference(
                    arm=args.arm,
                    data_dir=args.data_dir,
                    records_path=args.records,
                    latent_source=args.latent_source,
                    encoder_attestation_path=args.encoder_attestation,
                    runtime_path=args.runtime,
                    config_path=args.config,
                    system_prompt_path=args.system_prompt,
                    j6_projector_checkpoint=args.j6_projector_checkpoint,
                    predictor_checkpoint=args.predictor_checkpoint,
                    output_dir=args.output_dir,
                    seed=args.seed,
                )
            )
        elif args.command == "baseline":
            from .evaluation import evaluate_decisions_reference

            _print(
                evaluate_decisions_reference(
                    arm=args.arm,
                    data_dir=args.data_dir,
                    records_path=args.records,
                    split=args.split,
                    latent_source=args.latent_source,
                    encoder_attestation_path=args.encoder_attestation,
                    runtime_path=args.runtime,
                    config_path=args.config,
                    system_prompt_path=args.system_prompt,
                    j6_projector_checkpoint=args.j6_projector_checkpoint,
                    predictor_checkpoint=args.predictor_checkpoint,
                    output_dir=args.output_dir,
                    policy_checkpoint=None,
                )
            )
        elif args.command == "train":
            from .training import train_reference

            _print(
                train_reference(
                    arm=args.arm,
                    data_dir=args.data_dir,
                    records_path=args.records,
                    latent_source=args.latent_source,
                    encoder_attestation_path=args.encoder_attestation,
                    runtime_path=args.runtime,
                    config_path=args.config,
                    system_prompt_path=args.system_prompt,
                    j6_projector_checkpoint=args.j6_projector_checkpoint,
                    predictor_checkpoint=args.predictor_checkpoint,
                    output_dir=args.output_dir,
                    seed=args.seed,
                )
            )
        elif args.command == "evaluate-decisions":
            from .evaluation import evaluate_decisions_reference

            _print(
                evaluate_decisions_reference(
                    arm=args.arm,
                    data_dir=args.data_dir,
                    records_path=args.records,
                    split=args.split,
                    latent_source=args.latent_source,
                    encoder_attestation_path=args.encoder_attestation,
                    runtime_path=args.runtime,
                    config_path=args.config,
                    system_prompt_path=args.system_prompt,
                    j6_projector_checkpoint=args.j6_projector_checkpoint,
                    predictor_checkpoint=args.predictor_checkpoint,
                    policy_checkpoint=args.policy_checkpoint,
                    output_dir=args.output_dir,
                )
            )
        elif args.command == "evaluate-controls":
            from .evaluation import evaluate_controls_reference

            _print(
                evaluate_controls_reference(
                    data_dir=args.data_dir,
                    control_plans_path=args.control_plans,
                    records_path=args.records,
                    latent_source=args.latent_source,
                    encoder_attestation_path=args.encoder_attestation,
                    runtime_path=args.runtime,
                    config_path=args.config,
                    system_prompt_path=args.system_prompt,
                    j6_projector_checkpoint=args.j6_projector_checkpoint,
                    predictor_checkpoint=args.predictor_checkpoint,
                    policy_checkpoint=args.policy_checkpoint,
                    output_dir=args.output_dir,
                )
            )
        elif args.command == "evaluate-rollouts":
            from .evaluation import evaluate_rollouts_reference

            encoder_kwargs = (
                read_json(args.encoder_factory_kwargs) if args.encoder_factory_kwargs else None
            )
            _print(
                evaluate_rollouts_reference(
                    arm=args.arm,
                    split=args.split,
                    data_dir=args.data_dir,
                    scenarios_path=args.scenarios,
                    latent_source=args.latent_source,
                    encoder_attestation_path=args.encoder_attestation,
                    encoder_factory_spec=args.encoder_factory,
                    encoder_factory_kwargs=encoder_kwargs,
                    environment_factory_spec=args.environment_factory,
                    runtime_path=args.runtime,
                    config_path=args.config,
                    system_prompt_path=args.system_prompt,
                    j6_projector_checkpoint=args.j6_projector_checkpoint,
                    predictor_checkpoint=args.predictor_checkpoint,
                    policy_checkpoint=args.policy_checkpoint,
                    max_steps=args.max_steps,
                    output_dir=args.output_dir,
                )
            )
        elif args.command == "score":
            from .scoring import score_experiment

            _print(
                score_experiment(
                    args.data_dir,
                    args.split,
                    args.fixed_predictions,
                    args.closed_loop_episodes,
                    config_path=args.config,
                    checkpoint_registry_path=args.checkpoint_registry,
                    output_path=args.output,
                )
            )
        else:  # pragma: no cover
            parser.error("unknown command")
        return 0
    except (ContractError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 2  # pragma: no cover


__all__ = ["main"]
