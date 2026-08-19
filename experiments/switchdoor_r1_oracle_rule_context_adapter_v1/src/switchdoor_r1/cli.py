"""Reference CLI; server-specific model and renderer imports remain adapters."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import (
    experiment_root,
    load_config,
    load_runtime_config,
    scientific_config_sha256,
)
from .contracts import ContractError, sha256_file
from .data import (
    data_paths,
    load_context_rows,
    load_frame_requests,
    load_root_manifest,
    prepare_symbolic_data,
    smoke_symbolic_data,
)
from .evaluation import (
    create_confirmation_unlock,
    evaluate_split,
    freeze_analysis,
    freeze_neutral_tau,
)
from .features import FeatureStore, cache_split_features
from .schedules import build_training_plan
from .sources import bind_runtime_sources
from .splits import audit_split_isolation, load_prior_orbit_commitments, root_to_stratum_map
from .training import freeze_training_collection, train_job


def _base(value: str | None) -> Path:
    return experiment_root() if value is None else Path(value).expanduser().resolve()


def _runtime_sources(runtime: Mapping[str, Any]) -> Any:
    return bind_runtime_sources(
        predictor_paths={
            int(seed): path for seed, path in runtime["predictor_checkpoints"].items()
        },
        probe_paths={int(seed): path for seed, path in runtime["decoder_checkpoints"].items()},
        device=str(runtime.get("device", "cpu")),
    )


def _load_builder(spec: Mapping[str, Any]) -> Callable[..., Any]:
    module_name = spec.get("module")
    callable_name = spec.get("callable")
    if not isinstance(module_name, str) or not isinstance(callable_name, str):
        raise ContractError("runtime factory module/callable is invalid")
    module = importlib.import_module(module_name)
    builder = getattr(module, callable_name, None)
    if not callable(builder):
        raise ContractError(f"runtime factory is not callable: {module_name}:{callable_name}")
    return builder


def _build_feature_factories(
    runtime: Mapping[str, Any],
    config: Mapping[str, Any],
    sources: Any,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    renderer_spec = runtime["renderer_factory"]
    encoder_spec = runtime["encoder_factory"]
    renderer = _load_builder(renderer_spec)(
        runtime_config=runtime,
        scientific_config=config,
        runtime_sources=sources,
    )
    encoder = _load_builder(encoder_spec)(
        runtime_config=runtime,
        scientific_config=config,
        runtime_sources=sources,
    )
    if not callable(renderer) or not callable(encoder):
        raise ContractError("runtime feature builders must return callables")
    encoder_config = config["source_bindings"]["encoder"]
    checkpoint_path = Path(runtime["jepa_checkpoint"]).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise ContractError(f"V-JEPA checkpoint is missing: {checkpoint_path}")
    observed_checkpoint = sha256_file(checkpoint_path)
    if observed_checkpoint != encoder_config["checkpoint_sha256"]:
        raise ContractError("runtime V-JEPA checkpoint identity differs")
    renderer_identity = {
        "visual_condition_id": encoder_config["visual_condition_id"],
        "profile": encoder_config["renderer_profile"],
        "resolution": encoder_config["render_resolution"],
        "factory_identity": renderer_spec["source_identity"],
    }
    encoder_identity = {
        "source_commit": encoder_config["source_commit"],
        "checkpoint_sha256": observed_checkpoint,
        "checkpoint_key": encoder_config["checkpoint_key"],
        "output_shape": encoder_config["pooled_feature_shape"],
        "cache_dtype": encoder_config["cache_dtype"],
        "scoring_dtype": encoder_config["scoring_dtype"],
        "factory_identity": encoder_spec["source_identity"],
    }
    return renderer, encoder, renderer_identity, encoder_identity


def _default(base: Path, *parts: str) -> Path:
    return base.joinpath(*parts)


def _cmd_smoke(args: argparse.Namespace) -> None:
    base = _base(args.base)
    config = load_config(base / "config" / "experiment.json")
    result = smoke_symbolic_data(config, roots_per_split=args.roots)
    print(json.dumps(result, indent=2, sort_keys=True))


def _cmd_prepare_data(args: argparse.Namespace) -> None:
    base = _base(args.base)
    runtime = load_runtime_config(args.runtime)
    prior = load_prior_orbit_commitments(runtime)
    result = prepare_symbolic_data(
        splits=tuple(args.splits),
        base=base,
        prior_orbits=prior,
        prior_overlap_declaration=runtime["prior_overlap_declaration"],
        confirmation_unlock_receipt=args.confirmation_unlock,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def _cmd_verify_data(args: argparse.Namespace) -> None:
    base = _base(args.base)
    config = load_config(base / "config" / "experiment.json")
    manifests: dict[str, list[dict[str, Any]]] = {}
    for split in args.splits:
        roots = load_root_manifest(split, base=base, config=config)
        load_context_rows(split, base=base, roots=roots)
        load_frame_requests(split, base=base)
        manifests[split] = roots
    result: dict[str, Any] = {
        "splits": {split: len(rows) for split, rows in manifests.items()},
        "scientific_config_sha256": scientific_config_sha256(config),
    }
    if set(manifests) == {"train", "validation", "confirmation"}:
        runtime = load_runtime_config(args.runtime)
        result["isolation"] = audit_split_isolation(
            manifests,
            config=config,
            prior_orbits=load_prior_orbit_commitments(runtime),
            formal_counts=True,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


def _cmd_cache_features(args: argparse.Namespace) -> None:
    base = _base(args.base)
    runtime = load_runtime_config(args.runtime)
    config = load_config(base / "config" / "experiment.json")
    sources = _runtime_sources(runtime)
    renderer, encoder, renderer_identity, encoder_identity = _build_feature_factories(
        runtime, config, sources
    )
    result = cache_split_features(
        split=args.split,
        runtime_sources=sources,
        renderer=renderer,
        encoder=encoder,
        renderer_identity=renderer_identity,
        encoder_identity=encoder_identity,
        base=base,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def _cmd_freeze_tau(args: argparse.Namespace) -> None:
    base = _base(args.base)
    output = (
        Path(args.output)
        if args.output
        else _default(base, "artifacts", "thresholds", "neutral_tau.json")
    )
    result = freeze_neutral_tau(base=base, output_path=output, chunk_roots=args.chunk_roots)
    print(json.dumps(result, indent=2, sort_keys=True))


def _cmd_train(args: argparse.Namespace) -> None:
    base = _base(args.base)
    runtime = load_runtime_config(args.runtime)
    config = load_config(base / "config" / "experiment.json")
    sources = _runtime_sources(runtime)
    roots = load_root_manifest("train", base=base, config=config)
    root_ids = tuple(str(row["root_id"]) for row in roots)
    strata = root_to_stratum_map(roots)
    schedule_path = data_paths(base)["schedules"] / "shuffled_rule_train.json"
    schedule_file_sha256 = sha256_file(schedule_path)
    store = FeatureStore(split="train", base=base, runtime_sources=sources)
    plan = build_training_plan()
    if args.run_id:
        plan = tuple(row for row in plan if row.run_id == args.run_id)
        if len(plan) != 1:
            raise ContractError(f"unregistered training run ID: {args.run_id}")
    checkpoint_root = (
        Path(args.checkpoint_dir) if args.checkpoint_dir else _default(base, "checkpoints")
    )
    results: list[dict[str, Any]] = []
    for run in plan:
        result = train_job(
            scientific_config=config,
            bound_predictor=sources.predictors[run.lineage_seed],
            feature_cache_receipt=store.receipt,
            run=run,
            train_root_ids=root_ids,
            root_to_stratum=strata,
            shuffled_schedule_path=schedule_path,
            shuffled_schedule_file_sha256=schedule_file_sha256,
            batch_provider=store.provider(lineage_seed=run.lineage_seed),
            checkpoint_path=checkpoint_root / f"{run.run_id}.pt",
            microbatch_roots=int(runtime["micro_roots"]),
        )
        results.append(
            {
                "run_id": run.run_id,
                "checkpoint_path": result.checkpoint_path,
                "checkpoint_sha256": result.checkpoint_sha256,
            }
        )
    print(json.dumps({"completed": results}, indent=2, sort_keys=True))


def _cmd_freeze_checkpoints(args: argparse.Namespace) -> None:
    base = _base(args.base)
    checkpoint_root = (
        Path(args.checkpoint_dir) if args.checkpoint_dir else _default(base, "checkpoints")
    )
    paths = [checkpoint_root / f"{run.run_id}.pt" for run in build_training_plan()]
    output = (
        Path(args.output)
        if args.output
        else _default(base, "artifacts", "checkpoint_registry.json")
    )
    registry, digest = freeze_training_collection(paths, output)
    print(
        json.dumps(
            {"registry": registry, "registry_path": str(output), "sha256": digest},
            indent=2,
            sort_keys=True,
        )
    )


def _cmd_evaluate(args: argparse.Namespace) -> None:
    base = _base(args.base)
    runtime = load_runtime_config(args.runtime)
    sources = _runtime_sources(runtime)
    registry = (
        Path(args.registry)
        if args.registry
        else _default(base, "artifacts", "checkpoint_registry.json")
    )
    tau = (
        Path(args.neutral_tau)
        if args.neutral_tau
        else _default(base, "artifacts", "thresholds", "neutral_tau.json")
    )
    output = Path(args.output_dir) if args.output_dir else _default(base, "results")
    validation_report = (
        Path(args.validation_report)
        if args.validation_report
        else (
            _default(base, "results", "validation_report.json")
            if args.split == "confirmation"
            else None
        )
    )
    result = evaluate_split(
        split=args.split,
        base=base,
        runtime_sources=sources,
        prior_orbits=load_prior_orbit_commitments(runtime),
        checkpoint_registry_path=registry,
        neutral_tau_path=tau,
        output_dir=output,
        confirmation_unlock_path=args.confirmation_unlock,
        analysis_freeze_path=args.analysis_freeze,
        validation_report_path=validation_report,
    )
    decision = result["decision_handoff"]
    print("R1 FINAL DECISION")
    print(f"split={args.split}")
    print(f"dynamics_status={result['dynamics']['status']}")
    print(f"effect_readout_status={result['effect_readout']['status']}")
    print(f"functional_status={result['functional_projection']['status']}")
    print(
        f"reader_integration_permitted={'YES' if decision['reader_integration_permitted'] else 'NO'}"
    )
    print("independent_r2_reader_permitted=YES")
    print(f"next_action={decision['next_action']}")
    print(f"report={result['report_path']}")
    print(f"report_sha256={result['report_sha256']}")


def _cmd_freeze_analysis(args: argparse.Namespace) -> None:
    base = _base(args.base)
    output = (
        Path(args.output) if args.output else _default(base, "artifacts", "analysis_freeze.json")
    )
    print(json.dumps(freeze_analysis(base=base, output_path=output), indent=2, sort_keys=True))


def _cmd_unlock(args: argparse.Namespace) -> None:
    base = _base(args.base)
    registry = (
        Path(args.registry)
        if args.registry
        else _default(base, "artifacts", "checkpoint_registry.json")
    )
    tau = (
        Path(args.neutral_tau)
        if args.neutral_tau
        else _default(base, "artifacts", "thresholds", "neutral_tau.json")
    )
    analysis = (
        Path(args.analysis_freeze)
        if args.analysis_freeze
        else _default(base, "artifacts", "analysis_freeze.json")
    )
    output = (
        Path(args.output)
        if args.output
        else _default(base, "artifacts", "confirmation_unlock.json")
    )
    validation_report = (
        Path(args.validation_report)
        if args.validation_report
        else _default(base, "results", "validation_report.json")
    )
    result = create_confirmation_unlock(
        base=base,
        checkpoint_registry_path=registry,
        neutral_tau_path=tau,
        analysis_freeze_path=analysis,
        validation_report_path=validation_report,
        output_path=output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


def _common(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument("--base", help="R1 experiment package/workspace root")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-r1")
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("smoke-symbolic")
    _common(smoke)
    smoke.add_argument("--roots", type=int, default=2)
    smoke.set_defaults(func=_cmd_smoke)

    prepare = sub.add_parser("prepare-data")
    _common(prepare)
    prepare.add_argument("--runtime", required=True)
    prepare.add_argument("--splits", nargs="+", required=True)
    prepare.add_argument("--confirmation-unlock")
    prepare.add_argument("--overwrite", action="store_true")
    prepare.set_defaults(func=_cmd_prepare_data)

    verify = sub.add_parser("verify-data")
    _common(verify)
    verify.add_argument("--runtime", required=True)
    verify.add_argument("--splits", nargs="+", required=True)
    verify.set_defaults(func=_cmd_verify_data)

    cache = sub.add_parser("cache-features")
    _common(cache)
    cache.add_argument("--runtime", required=True)
    cache.add_argument("--split", choices=("train", "validation", "confirmation"), required=True)
    cache.add_argument("--batch-size", type=int, default=8)
    cache.add_argument("--overwrite", action="store_true")
    cache.set_defaults(func=_cmd_cache_features)

    tau = sub.add_parser("freeze-neutral-tau")
    _common(tau)
    tau.add_argument("--output")
    tau.add_argument("--chunk-roots", type=int, default=64)
    tau.set_defaults(func=_cmd_freeze_tau)

    train = sub.add_parser("train")
    _common(train)
    train.add_argument("--runtime", required=True)
    train.add_argument("--run-id")
    train.add_argument("--checkpoint-dir")
    train.set_defaults(func=_cmd_train)

    freeze = sub.add_parser("freeze-checkpoints")
    _common(freeze)
    freeze.add_argument("--checkpoint-dir")
    freeze.add_argument("--output")
    freeze.set_defaults(func=_cmd_freeze_checkpoints)

    evaluate = sub.add_parser("evaluate")
    _common(evaluate)
    evaluate.add_argument("--runtime", required=True)
    evaluate.add_argument("--split", choices=("validation", "confirmation"), required=True)
    evaluate.add_argument("--registry")
    evaluate.add_argument("--neutral-tau")
    evaluate.add_argument("--output-dir")
    evaluate.add_argument("--confirmation-unlock")
    evaluate.add_argument("--analysis-freeze")
    evaluate.add_argument("--validation-report")
    evaluate.set_defaults(func=_cmd_evaluate)

    analysis = sub.add_parser("freeze-analysis")
    _common(analysis)
    analysis.add_argument("--output")
    analysis.set_defaults(func=_cmd_freeze_analysis)

    unlock = sub.add_parser("unlock-confirmation")
    _common(unlock)
    unlock.add_argument("--registry")
    unlock.add_argument("--neutral-tau")
    unlock.add_argument("--analysis-freeze")
    unlock.add_argument("--validation-report")
    unlock.add_argument("--output")
    unlock.set_defaults(func=_cmd_unlock)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
