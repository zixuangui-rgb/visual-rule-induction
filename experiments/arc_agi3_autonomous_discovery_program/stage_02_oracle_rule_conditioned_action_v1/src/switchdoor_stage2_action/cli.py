"""Thin reference CLI; server launch/storage details may be adapted and recorded."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import (
    ContractError,
    canonical_config_path,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_json,
    write_json_once,
    write_jsonl_once,
)


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=str(canonical_config_path()))


def _prompt(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--prompt",
        default=str(canonical_config_path().parent.parent / "prompts" / "action_policy.txt"),
    )


def _model_inputs(parser: argparse.ArgumentParser, *, checkpoint: bool) -> None:
    _config(parser)
    _prompt(parser)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--latent-manifest", required=True)
    parser.add_argument("--implementation-files", nargs="+")
    if checkpoint:
        parser.add_argument("--checkpoint-dir", required=True)
        parser.add_argument("--checkpoint-registry")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-stage2-action",
        description="Stage 2 oracle-rule-conditioned visual action reference",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-config", help="validate the scientific contract")
    _config(validate)

    run_order = commands.add_parser("run-order", help="print the registered 21-cell order")
    _config(run_order)

    materialize = commands.add_parser("materialize", help="generate paired roots and RGB")
    _config(materialize)
    materialize.add_argument("--splits", nargs="+", required=True)
    materialize.add_argument("--output-dir", required=True)
    materialize.add_argument("--checkpoint-registry")

    audit = commands.add_parser("audit-data", help="recheck stored data contracts")
    _config(audit)
    audit.add_argument("--data-dir", required=True)
    audit.add_argument(
        "--allow-smoke",
        action="store_true",
        help="audit a receipt-marked non-formal development subset",
    )

    cache = commands.add_parser("cache-latents", help="cache frozen V-JEPA frame latents")
    _config(cache)
    cache.add_argument("--data-dir", required=True)
    cache.add_argument("--output-dir", required=True)
    cache.add_argument("--runtime", required=True)

    freeze = commands.add_parser(
        "freeze-registry", help="freeze the complete 21-checkpoint registry"
    )
    _config(freeze)
    _prompt(freeze)
    freeze.add_argument("--checkpoint-map", required=True)
    freeze.add_argument("--source-commit", required=True)
    freeze.add_argument("--implementation-files", nargs="+")
    freeze.add_argument("--dev-decision-labels", required=True)
    freeze.add_argument("--dev-episode-labels", required=True)
    freeze.add_argument("--dev-decision-results", nargs="+", required=True)
    freeze.add_argument("--dev-episode-results", nargs="+", required=True)
    freeze.add_argument("--output", required=True)

    preflight = commands.add_parser("preflight", help="one finite forward/backward smoke")
    _model_inputs(preflight, checkpoint=False)
    preflight.add_argument("--records", required=True)
    preflight.add_argument("--output", required=True)
    preflight.add_argument("--record-limit", type=int, default=16)

    train = commands.add_parser("train", help="run one registered recipe/seed checkpoint")
    _model_inputs(train, checkpoint=False)
    train.add_argument("--records", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--micro-batch-size", type=int)

    decisions = commands.add_parser(
        "evaluate-decisions", help="score all five actions for one checkpoint/split"
    )
    _model_inputs(decisions, checkpoint=True)
    decisions.add_argument("--records", required=True)
    decisions.add_argument("--output", required=True)

    episodes = commands.add_parser(
        "evaluate-episodes", help="run qwen_full in the gold-rule environment"
    )
    _config(episodes)
    _prompt(episodes)
    episodes.add_argument("--seed", required=True, type=int)
    episodes.add_argument("--runtime", required=True)
    episodes.add_argument("--checkpoint-dir", required=True)
    episodes.add_argument("--checkpoint-registry")
    episodes.add_argument("--implementation-files", nargs="+")
    episodes.add_argument("--scenarios", required=True)
    episodes.add_argument("--frame-dir", required=True)
    episodes.add_argument("--output", required=True)

    score = commands.add_parser("score", help="root-first decision and episode scoring")
    _config(score)
    score.add_argument("--decision-labels", required=True)
    score.add_argument("--decision-predictions", nargs="+", required=True)
    score.add_argument("--episode-labels", required=True)
    score.add_argument("--episode-results", nargs="+", required=True)
    score.add_argument("--split", choices=("dev", "confirmation"), default="confirmation")
    score.add_argument("--checkpoint-registry")
    score.add_argument("--confirmation-exposure-receipt")
    score.add_argument("--output", required=True)

    report = commands.add_parser("report", help="render the sole server-return Markdown")
    _config(report)
    report.add_argument("--identity", required=True)
    report.add_argument("--runtime", required=True)
    report.add_argument("--validity", required=True)
    report.add_argument("--checkpoint-completion", required=True)
    report.add_argument("--score", required=True)
    report.add_argument("--artifacts", required=True)
    report.add_argument("--conclusion", required=True)
    report.add_argument("--next-step", required=True)
    report.add_argument("--output", required=True)
    return parser


def _runtime(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ContractError("runtime config must be one JSON object")
    return value


def _latent_adapter(manifest: str | Path, config: Mapping[str, Any]) -> Any:
    from .latent_cache import validate_encoder_identity
    from .latents import load_latent_cache_adapter

    adapter = load_latent_cache_adapter(
        "switchdoor_stage2_action.latent_cache:create_npy_cache",
        factory_kwargs={"manifest_path": str(Path(manifest).resolve())},
    )
    identity = dict(adapter.identity)
    if (
        identity.get("protocol_id") != config["protocol_id"]
        or identity.get("config_sha256") != sha256_value(config)
        or not isinstance(identity.get("encoder_identity"), dict)
    ):
        raise ContractError("latent cache is bound to a different protocol or config")
    validate_encoder_identity(identity["encoder_identity"], dict(config))
    return adapter


def _build_model(
    recipe_name: str,
    seed: int,
    *,
    config: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    from .models import build_compact_policy_from_config, build_qwen_policy_from_config
    from .training import require_recipe

    recipe = require_recipe(recipe_name)
    if recipe.model_family == "qwen":
        return build_qwen_policy_from_config(
            runtime=runtime,
            config=config,
            initialization_seed=seed,
        )
    model = build_compact_policy_from_config(config, initialization_seed=seed)
    device = runtime.get("execution", {}).get("compact_device")
    if device:
        model = model.to(device)
    return model, {
        "family": "compact",
        "initialization_seed": seed,
        "device": str(device or "default"),
    }


def _records(path: str | Path, config: Mapping[str, Any]) -> Any:
    from .data import load_decision_records

    return load_decision_records(path, max_actions=int(config["public_input"]["maximum_actions"]))


def _scenario_rows(path: str | Path, config: Mapping[str, Any]) -> Any:
    from .data import load_episode_scenarios

    return load_episode_scenarios(
        path, max_actions=int(config["design"]["episode_panel"]["action_cap"])
    )


def _jsonl_input_files(paths: Sequence[str]) -> tuple[Path, ...]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        candidates = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        if not candidates or any(not candidate.is_file() for candidate in candidates):
            raise ContractError(f"no JSONL result files under {path}")
        files.extend(candidate.resolve() for candidate in candidates)
    if len(files) != len(set(files)):
        raise ContractError("JSONL result inputs contain duplicate files")
    return tuple(files)


def _load_rows(paths: Sequence[str]) -> list[dict[str, Any]]:
    return [row for path in _jsonl_input_files(paths) for row in read_jsonl(path)]


def _source_receipts(labels: str, rows: Sequence[str]) -> dict[str, Any]:
    label_path = Path(labels).resolve()
    if not label_path.is_file():
        raise ContractError(f"label JSONL file is missing: {label_path}")
    return {
        "labels": {"path": str(label_path), "sha256": sha256_file(label_path)},
        "rows": [
            {"path": str(path), "sha256": sha256_file(path)} for path in _jsonl_input_files(rows)
        ],
    }


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_evaluation_row_identities(
    decision_rows: Sequence[Mapping[str, Any]],
    episode_rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    checkpoint_registry: str | None,
    confirmation_exposure_receipt: str | None,
    decision_labels_path: str,
    episode_labels_path: str,
    config: Mapping[str, Any],
    config_path: str,
    verify_registry_files: bool = True,
) -> dict[str, Any]:
    """Bind all scored rows to matched checkpoints, prompt, code and visual inputs."""

    relevant_decisions = [row for row in decision_rows if row.get("split") == split]
    relevant_episodes = [row for row in episode_rows if row.get("split") == split]
    roots = int(config["design"]["splits"][split]["roots"])
    decision_rows_per_cell = roots * int(config["design"]["decisions_per_root"])
    episode_rows_per_condition = roots * int(
        config["design"]["episode_panel"]["scenarios_per_root"]
    )
    seeds = tuple(int(seed) for seed in config["training"]["seeds"])
    expected_decision_cells = {
        (recipe, seed): decision_rows_per_cell for recipe in config["recipes"] for seed in seeds
    }
    try:
        observed_decision_cells = Counter(
            (str(row["recipe"]), int(row["seed"])) for row in relevant_decisions
        )
        observed_episode_cells = Counter(
            (str(row["recipe"]), int(row["seed"]), str(row["condition"]))
            for row in relevant_episodes
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("evaluation row grid identity is malformed") from exc
    expected_episode_cells = {
        ("qwen_full", seed, condition): episode_rows_per_condition
        for seed in seeds
        for condition in config["design"]["episode_panel"]["conditions"]
    }
    if dict(observed_decision_cells) != expected_decision_cells:
        raise ContractError("formal decision result grid is incomplete or oversized")
    if dict(observed_episode_cells) != expected_episode_cells:
        raise ContractError("formal episode result grid is incomplete or oversized")
    if any(
        row.get("status") not in {"OK", "MODEL_FAILURE"}
        for row in (*relevant_decisions, *relevant_episodes)
    ):
        raise ContractError("formal evaluation contains an unregistered row status")
    prompt_digests: set[str] = set()
    implementation_digests: set[str] = set()
    latent_digests: set[str] = set()
    encoder_digests: set[str] = set()
    checkpoints: dict[tuple[str, int], set[str]] = {}
    for row in relevant_decisions:
        try:
            cell = (str(row["recipe"]), int(row["seed"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("decision row identity is malformed") from exc
        values = {
            "checkpoint": row.get("checkpoint_sha256"),
            "prompt": row.get("prompt_sha256"),
            "implementation": row.get("implementation_identity_sha256"),
            "latent": row.get("latent_manifest_sha256"),
        }
        if any(not _is_sha256(value) for value in values.values()):
            raise ContractError("decision row lacks a complete execution identity")
        checkpoints.setdefault(cell, set()).add(str(values["checkpoint"]))
        prompt_digests.add(str(values["prompt"]))
        implementation_digests.add(str(values["implementation"]))
        latent_digests.add(str(values["latent"]))
    for row in relevant_episodes:
        try:
            cell = (str(row["recipe"]), int(row["seed"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("episode row identity is malformed") from exc
        values = {
            "checkpoint": row.get("checkpoint_sha256"),
            "prompt": row.get("prompt_sha256"),
            "implementation": row.get("implementation_identity_sha256"),
            "encoder": row.get("online_encoder_identity_sha256"),
        }
        if any(not _is_sha256(value) for value in values.values()):
            raise ContractError("episode row lacks a complete execution identity")
        checkpoints.setdefault(cell, set()).add(str(values["checkpoint"]))
        prompt_digests.add(str(values["prompt"]))
        implementation_digests.add(str(values["implementation"]))
        encoder_digests.add(str(values["encoder"]))
    if (
        any(len(values) != 1 for values in checkpoints.values())
        or len(prompt_digests) != 1
        or len(implementation_digests) != 1
        or len(latent_digests) != 1
        or len(encoder_digests) != 1
    ):
        raise ContractError("evaluation rows used unmatched checkpoint/prompt/code/visual identity")

    registry = None
    exposure_identity: dict[str, Any] | None = None
    if split == "confirmation":
        if not checkpoint_registry:
            raise ContractError("confirmation scoring requires the frozen checkpoint registry")
        if not confirmation_exposure_receipt:
            raise ContractError("confirmation scoring requires its immutable exposure receipt")
        from .registry import load_checkpoint_registry

        registry = load_checkpoint_registry(
            checkpoint_registry,
            config_path=config_path,
            require_complete=True,
            verify_files=verify_registry_files,
        )
        if registry.get("confirmation_opened_at_utc") is None:
            raise ContractError("confirmation scoring began before recorded data exposure")
        frozen = registry["implementation_identity"]
        if prompt_digests != {str(frozen["prompt"]["sha256"])} or implementation_digests != {
            str(frozen["aggregate_sha256"])
        }:
            raise ContractError("scored prompt or implementation differs from the freeze")
        for (recipe, seed), digests in checkpoints.items():
            if recipe not in config["recipes"] or str(seed) not in registry["checkpoints"].get(
                recipe, {}
            ):
                raise ContractError("scored checkpoint cell is not registered")
            if digests != {str(registry["checkpoints"][recipe][str(seed)]["checkpoint_sha256"])}:
                raise ContractError("scored checkpoint bytes differ from the freeze")
        decision_data_dir = Path(decision_labels_path).resolve().parent.parent
        episode_data_dir = Path(episode_labels_path).resolve().parent.parent
        if decision_data_dir != episode_data_dir:
            raise ContractError("confirmation decision and episode labels use different data dirs")
        from .materialize import validate_confirmation_exposure_receipt

        exposure_identity = validate_confirmation_exposure_receipt(
            confirmation_exposure_receipt,
            checkpoint_registry=checkpoint_registry,
            config_path=config_path,
            data_dir=decision_data_dir,
            verify_registry_files=verify_registry_files,
        )
        exposure_files = exposure_identity["confirmation_files"]
        if exposure_files["labels"]["sha256"] != sha256_file(
            decision_labels_path
        ) or exposure_files["episodes"]["sha256"] != sha256_file(episode_labels_path):
            raise ContractError("scored confirmation labels differ from the exposure receipt")
    return {
        "prompt_sha256": next(iter(prompt_digests)),
        "implementation_identity_sha256": next(iter(implementation_digests)),
        "decision_latent_manifest_sha256": next(iter(latent_digests)),
        "episode_online_encoder_identity_sha256": next(iter(encoder_digests)),
        "checkpoint_cells_observed": len(checkpoints),
        "checkpoint_registry_sha256": (
            sha256_file(checkpoint_registry) if checkpoint_registry is not None else None
        ),
        "registry_scientific_sha256": (
            exposure_identity["registry_scientific_sha256"]
            if exposure_identity is not None
            else None
        ),
        "checkpoint_grid_sha256": (
            exposure_identity["checkpoint_grid_sha256"] if exposure_identity is not None else None
        ),
        "confirmation_opened_at_utc": (
            exposure_identity["opened_at_utc"] if exposure_identity is not None else None
        ),
        "confirmation_data_sha256": (
            exposure_identity["confirmation_data_sha256"] if exposure_identity is not None else None
        ),
        "confirmation_exposure_receipt_sha256": (
            exposure_identity["confirmation_exposure_receipt_sha256"]
            if exposure_identity is not None
            else None
        ),
    }


def _command_preflight(args: argparse.Namespace, config: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    from .evaluation import decision_samples, read_system_prompt
    from .identity import trainable_state_sha256
    from .training import build_optimizer, prepare_recipe_samples

    records = _records(args.records, config)
    limit = min(len(records), int(args.record_limit))
    if limit <= 0:
        raise ContractError("preflight record limit must be positive")
    records = records[:limit]
    samples = decision_samples(
        records,
        latents=_latent_adapter(args.latent_manifest, config),
        system_prompt=read_system_prompt(args.prompt),
    )
    model, identity = _build_model(
        args.recipe, args.seed, config=config, runtime=_runtime(args.runtime)
    )
    initial = trainable_state_sha256(model)
    groups = [f"{record.split}:{record.panel}" for record in records]
    prepared = prepare_recipe_samples(
        samples,
        args.recipe,
        shuffle_group_ids=groups,
    )
    optimizer = build_optimizer(model, args.recipe, config=config)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model.optimal_set_marginal_loss(prepared, sample_weights=[1.0] * len(prepared))
    if not torch.isfinite(loss):
        raise ContractError("preflight loss is non-finite")
    loss.backward()
    optimizer.step()
    result = {
        "status": "PASS",
        "recipe": args.recipe,
        "seed": args.seed,
        "records": len(prepared),
        "loss": float(loss.detach().float().cpu()),
        "initial_trainable_state_sha256": initial,
        "model_identity": identity,
        "formal_result": False,
    }
    write_json(args.output, result)
    return result


def _command_train(args: argparse.Namespace, config: Mapping[str, Any]) -> dict[str, Any]:
    from .evaluation import decision_samples, read_system_prompt
    from .identity import trainable_state_sha256
    from .registry import build_implementation_identity
    from .training import (
        build_optimizer,
        save_trainable_checkpoint,
        train_reference,
        validate_formal_training_records,
    )

    training_records_path = Path(args.records).resolve()
    prompt_path = Path(args.prompt).resolve()
    training_records_digest = sha256_file(training_records_path)
    prompt_digest = sha256_file(prompt_path)
    implementation_digest = build_implementation_identity(
        prompt_path,
        implementation_paths=args.implementation_files,
    )["aggregate_sha256"]
    records = _records(args.records, config)
    formal_input = validate_formal_training_records(records, config)
    prompt_text = read_system_prompt(args.prompt)
    latent_adapter = _latent_adapter(args.latent_manifest, config)
    samples = decision_samples(
        records,
        latents=latent_adapter,
        system_prompt=prompt_text,
    )
    runtime = _runtime(args.runtime)
    model, identity = _build_model(args.recipe, args.seed, config=config, runtime=runtime)
    initial_digest = trainable_state_sha256(model)
    optimizer = build_optimizer(model, args.recipe, config=config)
    summary = train_reference(
        model=model,
        samples=samples,
        root_ids=[record.root_id for record in records],
        recipe_name=args.recipe,
        seed=args.seed,
        epochs=int(config["training"]["epochs"]),
        global_batch_size=int(config["training"]["global_effective_batch_size"]),
        micro_batch_size=args.micro_batch_size,
        optimizer=optimizer,
        config=config,
        shuffle_group_ids=[f"{record.split}:{record.panel}" for record in records],
    )
    current_implementation_digest = build_implementation_identity(
        prompt_path,
        implementation_paths=args.implementation_files,
    )["aggregate_sha256"]
    if (
        sha256_file(training_records_path) != training_records_digest
        or sha256_file(prompt_path) != prompt_digest
        or current_implementation_digest != implementation_digest
    ):
        raise ContractError("formal training input bytes changed during execution")
    summary["initial_trainable_state_sha256"] = initial_digest
    summary["family"] = config["recipes"][args.recipe]["family"]
    summary.update(formal_input)
    summary["training_records_path"] = str(training_records_path)
    summary["training_records_sha256"] = training_records_digest
    summary["training_latent_manifest_sha256"] = latent_adapter.identity["manifest_sha256"]
    summary["prompt_path"] = str(prompt_path)
    summary["prompt_sha256"] = prompt_digest
    summary["training_implementation_identity_sha256"] = implementation_digest
    artifact = save_trainable_checkpoint(
        model=model,
        recipe_name=args.recipe,
        seed=args.seed,
        output_dir=args.output_dir,
        training_summary=summary,
        config=config,
        model_identity=identity,
    )
    return {**summary, **artifact}


def _loaded_model(
    args: argparse.Namespace, config: Mapping[str, Any]
) -> tuple[Any, dict[str, Any]]:
    from .training import load_trainable_checkpoint

    model, identity = _build_model(
        args.recipe, args.seed, config=config, runtime=_runtime(args.runtime)
    )
    checkpoint = load_trainable_checkpoint(
        model=model,
        checkpoint_dir=args.checkpoint_dir,
        expected_recipe=args.recipe,
        expected_seed=args.seed,
        config=config,
    )
    return model, {**identity, **checkpoint}


def _evaluation_implementation_digest(
    args: argparse.Namespace,
    *,
    split: str,
    recipe: str,
    seed: int,
    checkpoint_sha256: str,
    prompt_sha256: str,
    config: Mapping[str, Any],
) -> str:
    from .registry import build_implementation_identity, load_checkpoint_registry

    current = build_implementation_identity(
        args.prompt,
        implementation_paths=args.implementation_files,
    )
    if split != "confirmation":
        return str(current["aggregate_sha256"])
    if not args.checkpoint_registry:
        raise ContractError("confirmation evaluation requires the frozen checkpoint registry")
    registry = load_checkpoint_registry(
        args.checkpoint_registry,
        config_path=args.config,
        require_complete=True,
        verify_files=True,
    )
    frozen = registry["implementation_identity"]
    if (
        frozen.get("aggregate_sha256") != current["aggregate_sha256"]
        or frozen.get("prompt", {}).get("sha256") != prompt_sha256
    ):
        raise ContractError("confirmation prompt or implementation differs from the freeze")
    entry = registry["checkpoints"][recipe][str(seed)]
    if entry.get("checkpoint_sha256") != checkpoint_sha256:
        raise ContractError("confirmation checkpoint differs from the frozen registry")
    if registry.get("confirmation_opened_at_utc") is None:
        raise ContractError("confirmation evaluation began before data exposure was recorded")
    return str(current["aggregate_sha256"])


def _command_evaluate_decisions(
    args: argparse.Namespace, config: Mapping[str, Any]
) -> dict[str, Any]:
    from .evaluation import evaluate_decisions, read_system_prompt

    records_digest = sha256_file(args.records)
    prompt_digest = sha256_file(args.prompt)
    records = _records(args.records, config)
    model, checkpoint = _loaded_model(args, config)
    prompt = read_system_prompt(args.prompt)
    training_summary = checkpoint.get("training_summary")
    if (
        not isinstance(training_summary, Mapping)
        or training_summary.get("prompt_sha256") != prompt_digest
    ):
        raise ContractError("evaluation prompt differs from the checkpoint training prompt")
    latent_adapter = _latent_adapter(args.latent_manifest, config)
    split = records[0].split if records else ""
    implementation_digest = _evaluation_implementation_digest(
        args,
        split=split,
        recipe=args.recipe,
        seed=args.seed,
        checkpoint_sha256=str(checkpoint["checkpoint_sha256"]),
        prompt_sha256=prompt_digest,
        config=config,
    )
    rows = evaluate_decisions(
        model,
        records,
        latents=latent_adapter,
        system_prompt=prompt,
        recipe_name=args.recipe,
        seed=args.seed,
        shuffle_seed=int(config["design"]["randomization"]["rule_shuffle_seed"]),
        execution_identity={
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "prompt_sha256": prompt_digest,
            "implementation_identity_sha256": implementation_digest,
            "latent_manifest_sha256": latent_adapter.identity["manifest_sha256"],
        },
        output_path=None,
    )
    from .registry import build_implementation_identity

    if (
        sha256_file(args.records) != records_digest
        or sha256_file(args.prompt) != prompt_digest
        or build_implementation_identity(
            args.prompt,
            implementation_paths=args.implementation_files,
        )["aggregate_sha256"]
        != implementation_digest
        or sha256_file(checkpoint["checkpoint_path"]) != checkpoint["checkpoint_sha256"]
    ):
        raise ContractError("formal decision-evaluation input bytes changed during execution")
    write_jsonl_once(args.output, rows)
    return {
        "status": "PASS",
        "rows": len(rows),
        "model_failures": sum(row["status"] != "OK" for row in rows),
        "checkpoint": checkpoint,
        "output": args.output,
    }


def _command_evaluate_episodes(
    args: argparse.Namespace, config: Mapping[str, Any]
) -> dict[str, Any]:
    from .evaluation import evaluate_episodes, read_system_prompt
    from .latent_cache import validate_encoder_identity, verify_encoder_checkpoint
    from .latents import load_encoder_adapter
    from .models import build_qwen_policy_from_config
    from .training import load_trainable_checkpoint

    scenario_digest = sha256_file(args.scenarios)
    prompt_digest = sha256_file(args.prompt)
    runtime = _runtime(args.runtime)
    model, identity = build_qwen_policy_from_config(
        runtime=runtime, config=config, initialization_seed=args.seed
    )
    checkpoint = load_trainable_checkpoint(
        model=model,
        checkpoint_dir=args.checkpoint_dir,
        expected_recipe="qwen_full",
        expected_seed=args.seed,
        config=config,
    )
    prompt = read_system_prompt(args.prompt)
    training_summary = checkpoint.get("training_summary")
    if (
        not isinstance(training_summary, Mapping)
        or training_summary.get("prompt_sha256") != prompt_digest
    ):
        raise ContractError("evaluation prompt differs from the checkpoint training prompt")
    encoder_runtime = dict(runtime["encoder"])
    verify_encoder_checkpoint(encoder_runtime, dict(config))
    encoder_settings = dict(encoder_runtime)
    reference = encoder_settings.pop("factory")
    encoder_settings.pop("batch_size", None)
    encoder = load_encoder_adapter(reference, factory_kwargs=encoder_settings)
    validate_encoder_identity(dict(encoder.identity), dict(config))
    scenarios = _scenario_rows(args.scenarios, config)
    split = scenarios[0].split if scenarios else ""
    implementation_digest = _evaluation_implementation_digest(
        args,
        split=split,
        recipe="qwen_full",
        seed=args.seed,
        checkpoint_sha256=str(checkpoint["checkpoint_sha256"]),
        prompt_sha256=prompt_digest,
        config=config,
    )
    rows = evaluate_episodes(
        model,
        scenarios,
        online_encoder=encoder,
        system_prompt=prompt,
        seed=args.seed,
        action_cap=int(config["design"]["episode_panel"]["action_cap"]),
        frame_dir=args.frame_dir,
        execution_identity={
            "checkpoint_sha256": checkpoint["checkpoint_sha256"],
            "prompt_sha256": prompt_digest,
            "implementation_identity_sha256": implementation_digest,
            "online_encoder_identity_sha256": sha256_value(dict(encoder.identity)),
        },
        output_path=None,
    )
    from .registry import build_implementation_identity

    if (
        sha256_file(args.scenarios) != scenario_digest
        or sha256_file(args.prompt) != prompt_digest
        or build_implementation_identity(
            args.prompt,
            implementation_paths=args.implementation_files,
        )["aggregate_sha256"]
        != implementation_digest
        or sha256_file(checkpoint["checkpoint_path"]) != checkpoint["checkpoint_sha256"]
    ):
        raise ContractError("formal episode-evaluation input bytes changed during execution")
    verify_encoder_checkpoint(encoder_runtime, dict(config))
    write_jsonl_once(args.output, rows)
    return {
        "status": "PASS",
        "rows": len(rows),
        "model_failures": sum(row["status"] != "OK" for row in rows),
        "model_identity": identity,
        "checkpoint": checkpoint,
        "output": args.output,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "validate-config":
            result = {"status": "PASS", "protocol_id": config["protocol_id"]}
        elif args.command == "run-order":
            from .config import registered_run_order

            result = {
                "status": "PASS",
                "seed": config["design"]["randomization"]["recipe_run_order_seed"],
                "cells": list(registered_run_order(config)),
            }
        elif args.command == "materialize":
            from .materialize import materialize_dataset

            result = materialize_dataset(
                args.output_dir,
                splits=args.splits,
                config_path=args.config,
                checkpoint_registry=args.checkpoint_registry,
            )
        elif args.command == "audit-data":
            from .materialize import audit_materialized_data

            result = audit_materialized_data(
                args.data_dir,
                config_path=args.config,
                require_formal=not args.allow_smoke,
            )
        elif args.command == "cache-latents":
            from .latent_cache import cache_latents

            result = cache_latents(
                args.data_dir,
                args.output_dir,
                args.runtime,
                config_path=args.config,
            )
        elif args.command == "freeze-registry":
            from .registry import build_frozen_registry

            checkpoint_map = read_json(args.checkpoint_map)
            if not isinstance(checkpoint_map, dict):
                raise ContractError("checkpoint map must be one JSON object")
            result = build_frozen_registry(
                checkpoint_map,
                output_path=args.output,
                config_path=args.config,
                prompt_path=args.prompt,
                implementation_paths=args.implementation_files,
                source_commit=args.source_commit,
                dev_decision_labels=args.dev_decision_labels,
                dev_episode_labels=args.dev_episode_labels,
                dev_decision_results=args.dev_decision_results,
                dev_episode_results=args.dev_episode_results,
            )
        elif args.command == "preflight":
            result = _command_preflight(args, config)
        elif args.command == "train":
            result = _command_train(args, config)
        elif args.command == "evaluate-decisions":
            result = _command_evaluate_decisions(args, config)
        elif args.command == "evaluate-episodes":
            result = _command_evaluate_episodes(args, config)
        elif args.command == "score":
            from .scoring import score_decisions, score_episodes

            decision_rows = _load_rows(args.decision_predictions)
            episode_rows = _load_rows(args.episode_results)
            execution_identity = _validate_evaluation_row_identities(
                decision_rows,
                episode_rows,
                split=args.split,
                checkpoint_registry=args.checkpoint_registry,
                confirmation_exposure_receipt=args.confirmation_exposure_receipt,
                decision_labels_path=args.decision_labels,
                episode_labels_path=args.episode_labels,
                config=config,
                config_path=args.config,
            )
            decision = score_decisions(
                read_jsonl(args.decision_labels),
                decision_rows,
                config,
                split=args.split,
            )
            episode = score_episodes(
                read_jsonl(args.episode_labels),
                episode_rows,
                config,
                split=args.split,
            )
            if decision.get("label_roots") != episode.get("label_roots") or decision.get(
                "label_root_ids_sha256"
            ) != episode.get("label_root_ids_sha256"):
                raise ContractError(
                    "decision and episode labels do not use the same independent roots"
                )
            decision["execution_identity"] = execution_identity
            episode["execution_identity"] = execution_identity
            decision["source_receipts"] = _source_receipts(
                args.decision_labels, args.decision_predictions
            )
            episode["source_receipts"] = _source_receipts(args.episode_labels, args.episode_results)
            result = {"decision_score": decision, "episode_score": episode}
            write_json_once(args.output, result)
        elif args.command == "report":
            from .report import build_canonical_result, write_report

            score_payload = read_json(args.score)
            if not isinstance(score_payload, dict) or set(score_payload) != {
                "decision_score",
                "episode_score",
            }:
                raise ContractError("score payload must contain decision_score and episode_score")
            result = build_canonical_result(
                config=config,
                identity=read_json(args.identity),
                runtime=read_json(args.runtime),
                validity=read_json(args.validity),
                checkpoint_completion=read_json(args.checkpoint_completion),
                decision_score=score_payload["decision_score"],
                episode_score=score_payload["episode_score"],
                score_receipt={
                    "path": str(Path(args.score).resolve()),
                    "sha256": sha256_file(args.score),
                },
                artifacts=read_json(args.artifacts),
                operator_conclusion=args.conclusion,
                operator_next_step=args.next_step,
            )
            write_report(args.output, result)
            result = {
                "status": "PASS",
                "output": args.output,
                "result_state": result["adjudication"]["final_result_state"],
            }
        else:  # pragma: no cover
            raise AssertionError(args.command)
        _print(result)
        return 0
    except (ContractError, OSError, ValueError, KeyError) as exc:
        _print({"status": "ERROR", "error_type": type(exc).__name__, "error": str(exc)})
        return 2


__all__ = ["main"]
