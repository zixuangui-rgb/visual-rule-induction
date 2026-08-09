"""Five-candidate decision evaluation and an environment-neutral rollout agent."""

from __future__ import annotations

import importlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import CANONICAL_ACTIONS, PROTOCOL_ID, TRAINING_EPOCHS, ContractError, require_arm
from .common import read_jsonl, sha256_json
from .config import load_config, load_system_prompt
from .datasets import NpyLatentStore, PolicyExampleFactory, load_registered_decision_records
from .modeling import (
    build_policy_model,
    read_json,
    sha256_file,
    verify_policy_artifact,
    write_json,
)
from .soft_prefix import PolicyPrefixSample
from .training import _latent_store


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    dict(row),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
    temporary.replace(path)


def _fresh_output_dir(path: str | Path) -> Path:
    output = Path(path)
    if output.exists() and any(output.iterdir()):
        raise ContractError(f"refusing to overwrite non-empty evaluation output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _checkpoint_meta(
    checkpoint: str | Path | None,
    *,
    arm: str,
    config: Mapping[str, Any],
) -> dict[str, Any] | None:
    if checkpoint is None:
        return None
    meta_path = Path(checkpoint) / "training_meta.json"
    artifact = verify_policy_artifact(checkpoint)
    meta = read_json(meta_path)
    data = config["data"]
    if (
        meta.get("protocol_id") != PROTOCOL_ID
        or meta.get("arm") != arm
        or int(meta.get("epochs", -1)) != TRAINING_EPOCHS
        or int(meta.get("seed", -1)) not in config["training"]["paired_training_seeds"]
        or int(meta.get("records", -1)) != int(data["training_decisions_total"])
        or int(meta.get("roots", -1)) != int(data["root_counts"]["train"])
        or meta.get("paired_training_rng_reset_after_all_arm_specific_loading") is not True
        or meta.get("checkpoint_artifact_identity") != artifact["artifact_identity"]
        or meta.get("performance_gate") is not None
    ):
        raise ContractError("policy checkpoint metadata differs from J8 training")
    result = dict(meta)
    result["verified_checkpoint_identity"] = artifact["checkpoint_identity"]
    return result


def _base_core(model_identity: Mapping[str, Any]) -> dict[str, Any]:
    base = model_identity.get("base_model")
    if not isinstance(base, Mapping):
        raise ContractError("model identity lacks the base language model")
    return {
        "model_id": base.get("model_id"),
        "revision": base.get("revision"),
        "dtype": base.get("dtype"),
    }


def _validate_checkpoint_inputs(
    checkpoint_meta: Mapping[str, Any],
    *,
    config_path: str | Path,
    data_receipt_sha256: str,
    system_prompt_path: str | Path,
    latent_identity: Mapping[str, Any],
    model_identity: Mapping[str, Any],
    predictor_identity: Mapping[str, Any] | None,
) -> str:
    trained_model = checkpoint_meta.get("model")
    if not isinstance(trained_model, Mapping):
        raise ContractError("checkpoint lacks its training model identity")
    trained_predictor = checkpoint_meta.get("predictor")
    predictor_matches = (
        trained_predictor is None
        if predictor_identity is None
        else isinstance(trained_predictor, Mapping)
        and trained_predictor.get("checkpoint_sha256")
        == predictor_identity.get("checkpoint_sha256")
    )
    if (
        checkpoint_meta.get("config_sha256") != sha256_file(config_path)
        or checkpoint_meta.get("data_receipt_sha256") != data_receipt_sha256
        or checkpoint_meta.get("system_prompt_sha256") != sha256_file(system_prompt_path)
        or checkpoint_meta.get("latent_source_identity") != latent_identity
        or _base_core(trained_model) != _base_core(model_identity)
        or trained_model.get("j6_starting_projector_sha256")
        != model_identity.get("j6_starting_projector_sha256")
        or not predictor_matches
    ):
        raise ContractError("evaluation inputs differ from policy training")
    return sha256_json(
        {
            "config_sha256": checkpoint_meta["config_sha256"],
            "data_receipt_sha256": data_receipt_sha256,
            "system_prompt_sha256": checkpoint_meta["system_prompt_sha256"],
            "latent_source_identity": latent_identity,
            "base_model": _base_core(model_identity),
            "j6_starting_projector_sha256": model_identity["j6_starting_projector_sha256"],
        }
    )


def _build_factory(
    *,
    arm: str,
    latent_store: NpyLatentStore,
    system_prompt: str,
    runtime: Mapping[str, Any],
    config: Mapping[str, Any],
    predictor_checkpoint: str | Path | None,
    model_device: Any,
) -> tuple[PolicyExampleFactory, dict[str, Any] | None]:
    arm = require_arm(arm)
    if latent_store.identity.get("mode") != "manifest":
        raise ContractError("formal J8 execution requires a content-bound latent manifest")
    if arm == "current_repeat":
        return (
            PolicyExampleFactory(
                arm=arm,
                latent_store=latent_store,
                system_prompt=system_prompt,
            ),
            None,
        )
    if predictor_checkpoint is None:
        raise ContractError("predicted arm requires a frozen J2f checkpoint")
    from .predictor_model import load_frozen_predictor

    predictor_config = config.get("predictor", {})
    architecture = predictor_config.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ContractError("config predictor.architecture is required")
    predictor_device = runtime.get("predictor_device")
    if predictor_device in {None, "auto"}:
        predictor_device = model_device
    predictor, identity = load_frozen_predictor(
        predictor_checkpoint,
        architecture,
        device=predictor_device,
        expected_sha256=predictor_config.get("checkpoint_sha256"),
        expected_seed=(int(predictor_config["seed"]) if "seed" in predictor_config else None),
        expected_parameter_count=(
            int(predictor_config["parameter_count"])
            if "parameter_count" in predictor_config
            else None
        ),
        expected_protocol_id=predictor_config.get("protocol_id"),
    )
    return (
        PolicyExampleFactory(
            arm=arm,
            latent_store=latent_store,
            system_prompt=system_prompt,
            predictor=predictor,
            predictor_residual_scale=float(identity["residual_scale"]),
            device=predictor_device,
        ),
        identity,
    )


def _root_macro(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_root[str(row["root_id"])].append(row)
    root_values: dict[str, float] = {}
    for root, values in sorted(by_root.items()):
        root_values[root] = sum(float(bool(value["exact"])) for value in values) / len(values)
    move = [row for row in rows if str(row["gold_action"]).startswith("MOVE_")]
    interact = [row for row in rows if row["gold_action"] == "INTERACT"]

    def exact(values: Sequence[Mapping[str, Any]]) -> float | None:
        if not values:
            return None
        return sum(float(bool(value["exact"])) for value in values) / len(values)

    return {
        "roots": len(root_values),
        "decisions": len(rows),
        "root_macro_next_action_exact": sum(root_values.values()) / len(root_values),
        "decision_macro_next_action_exact": exact(rows),
        "move_next_action_exact": exact(move),
        "interact_next_action_exact": exact(interact),
        "root_values": root_values,
    }


def evaluate_decisions_reference(
    *,
    arm: str,
    data_dir: str | Path,
    records_path: str | Path,
    split: str,
    latent_source: str | Path,
    encoder_attestation_path: str | Path,
    runtime_path: str | Path,
    config_path: str | Path,
    system_prompt_path: str | Path,
    j6_projector_checkpoint: str | Path,
    output_dir: str | Path,
    predictor_checkpoint: str | Path | None = None,
    policy_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Score all five actions; baseline is ``policy_checkpoint=None``."""

    arm = require_arm(arm)
    if split not in {"preflight", "dev", "confirmation"}:
        raise ContractError("decision evaluation split is invalid")
    config = load_config(config_path)
    checkpoint_meta = _checkpoint_meta(policy_checkpoint, arm=arm, config=config)
    if checkpoint_meta is None and split != "dev":
        raise ContractError("the untrained baseline is restricted to dev")
    runtime = read_json(runtime_path)
    system_prompt = load_system_prompt(config, system_prompt_path)
    data_config = config["data"]
    from .data import audit_training_records

    record_audit = audit_training_records(data_dir, records_path, split=split)
    records = load_registered_decision_records(
        records_path,
        split=split,
        expected_roots=int(data_config["root_counts"][split]),
        decisions_per_root=int(data_config["training_decisions_per_root"]),
    )
    if checkpoint_meta is not None and checkpoint_meta.get(
        "system_prompt_sha256"
    ) != sha256_file(system_prompt_path):
        raise ContractError("policy checkpoint used a different system prompt")
    model, model_identity = build_policy_model(
        runtime=runtime,
        config=config,
        j6_projector_checkpoint=j6_projector_checkpoint,
        trainable=False,
        policy_checkpoint=policy_checkpoint,
    )
    latent_store = _latent_store(
        latent_source,
        config,
        data_dir=data_dir,
        encoder_attestation_path=encoder_attestation_path,
        config_path=config_path,
        split=split,
    )
    if (
        checkpoint_meta is not None
        and checkpoint_meta.get("latent_source_identity") != latent_store.identity
    ):
        raise ContractError("evaluation latent registry differs from policy training")
    factory, predictor_identity = _build_factory(
        arm=arm,
        latent_store=latent_store,
        system_prompt=system_prompt,
        runtime=runtime,
        config=config,
        predictor_checkpoint=predictor_checkpoint,
        model_device=model_identity["input_device"],
    )
    shared_scientific_identity = None
    if checkpoint_meta is not None:
        shared_scientific_identity = _validate_checkpoint_inputs(
            checkpoint_meta,
            config_path=config_path,
            data_receipt_sha256=str(record_audit["data_receipt_sha256"]),
            system_prompt_path=system_prompt_path,
            latent_identity=latent_store.identity,
            model_identity=model_identity,
            predictor_identity=predictor_identity,
        )
    rows: list[dict[str, Any]] = []
    training_seed: int | str = (
        int(checkpoint_meta["seed"]) if checkpoint_meta is not None else "baseline"
    )
    for record in records:
        scores = model.score_candidates(factory.build(record), CANONICAL_ACTIONS)
        if len(scores) != len(CANONICAL_ACTIONS) or not all(
            math.isfinite(score) for score in scores
        ):
            raise ContractError("policy did not return five finite candidate scores")
        best = max(range(len(scores)), key=lambda index: (scores[index], -index))
        predicted = CANONICAL_ACTIONS[best]
        rows.append(
            {
                "schema_version": 1,
                "sample_id": record.sample_id,
                "root_id": record.root_id,
                "scenario_id": record.scenario_id,
                "decision_index": record.decision_index,
                "split": split,
                "arm": arm,
                "condition": arm,
                "training_seed": training_seed,
                "checkpoint_identity": (
                    checkpoint_meta["verified_checkpoint_identity"]
                    if checkpoint_meta is not None
                    else "baseline"
                ),
                "shared_scientific_identity": (
                    shared_scientific_identity
                    if shared_scientific_identity is not None
                    else "baseline"
                ),
                "training_schedule_sha256": (
                    checkpoint_meta["training_schedule_sha256"]
                    if checkpoint_meta is not None
                    else "baseline"
                ),
                "training_records_sha256": (
                    checkpoint_meta["records_sha256"]
                    if checkpoint_meta is not None
                    else "baseline"
                ),
                "system_prompt_sha256": sha256_file(system_prompt_path),
                "gold_action": record.target_action,
                "predicted_action": predicted,
                "exact": predicted == record.target_action,
                "candidate_mean_log_likelihood": {
                    action: scores[index] for index, action in enumerate(CANONICAL_ACTIONS)
                },
            }
        )
    metrics = _root_macro(rows)
    output = _fresh_output_dir(output_dir)
    predictions_path = output / "decision_predictions.jsonl"
    _write_jsonl(predictions_path, rows)
    report = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "kind": "trained" if policy_checkpoint is not None else "baseline",
        "arm": arm,
        "split": split,
        **metrics,
        "records_sha256": sha256_file(records_path),
        "data_receipt_sha256": record_audit["data_receipt_sha256"],
        "config_sha256": sha256_file(config_path),
        "system_prompt_sha256": sha256_file(system_prompt_path),
        "predictions_file": predictions_path.name,
        "predictions_sha256": sha256_file(predictions_path),
        "model": model_identity,
        "training": checkpoint_meta,
        "predictor": predictor_identity,
        "performance_gate": None,
    }
    write_json(output / "decision_report.json", report)
    return report


def evaluate_controls_reference(
    *,
    data_dir: str | Path,
    control_plans_path: str | Path,
    records_path: str | Path,
    latent_source: str | Path,
    encoder_attestation_path: str | Path,
    runtime_path: str | Path,
    config_path: str | Path,
    system_prompt_path: str | Path,
    j6_projector_checkpoint: str | Path,
    predictor_checkpoint: str | Path,
    policy_checkpoint: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate the three fixed input interventions on one trained predicted policy."""

    from .controls import CONTROL_ORDER, audit_control_plans

    split = "confirmation"
    config = load_config(config_path)
    checkpoint_meta = _checkpoint_meta(
        policy_checkpoint, arm="predicted_branches", config=config
    )
    if checkpoint_meta is None:  # pragma: no cover - required positional argument
        raise ContractError("mechanism controls require a trained predicted checkpoint")
    if checkpoint_meta.get("system_prompt_sha256") != sha256_file(system_prompt_path):
        raise ContractError("control checkpoint used a different prompt")
    from .data import audit_training_records

    record_audit = audit_training_records(data_dir, records_path, split=split)
    records = load_registered_decision_records(
        records_path,
        split=split,
        expected_roots=int(config["data"]["root_counts"][split]),
        decisions_per_root=int(config["data"]["training_decisions_per_root"]),
    )
    plans = read_jsonl(control_plans_path)
    audit_control_plans(data_dir, split, rows=plans)
    plan_by_key = {(str(plan["sample_id"]), str(plan["control"])): plan for plan in plans}
    runtime = read_json(runtime_path)
    system_prompt = load_system_prompt(config, system_prompt_path)
    model, model_identity = build_policy_model(
        runtime=runtime,
        config=config,
        j6_projector_checkpoint=j6_projector_checkpoint,
        trainable=False,
        policy_checkpoint=policy_checkpoint,
    )
    latent_store = _latent_store(
        latent_source,
        config,
        data_dir=data_dir,
        encoder_attestation_path=encoder_attestation_path,
        config_path=config_path,
        split=split,
    )
    if checkpoint_meta.get("latent_source_identity") != latent_store.identity:
        raise ContractError("control latent registry differs from policy training")
    factory, predictor_identity = _build_factory(
        arm="predicted_branches",
        latent_store=latent_store,
        system_prompt=system_prompt,
        runtime=runtime,
        config=config,
        predictor_checkpoint=predictor_checkpoint,
        model_device=model_identity["input_device"],
    )
    shared_scientific_identity = _validate_checkpoint_inputs(
        checkpoint_meta,
        config_path=config_path,
        data_receipt_sha256=str(record_audit["data_receipt_sha256"]),
        system_prompt_path=system_prompt_path,
        latent_identity=latent_store.identity,
        model_identity=model_identity,
        predictor_identity=predictor_identity,
    )
    condition_name = {
        "current_repeat": "predicted_checkpoint_current_repeat_input",
        "action_shuffled": "action_shuffled",
        "cross_rule_history": "cross_rule_history",
    }
    rows: list[dict[str, Any]] = []
    for record in records:
        for control in CONTROL_ORDER:
            plan = plan_by_key[(record.sample_id, control)]
            scores = model.score_candidates(
                factory.build_controlled(record, plan), CANONICAL_ACTIONS
            )
            if len(scores) != 5 or not all(math.isfinite(score) for score in scores):
                raise ContractError("control evaluation returned invalid candidate scores")
            best = max(range(5), key=lambda index: (scores[index], -index))
            predicted = CANONICAL_ACTIONS[best]
            rows.append(
                {
                    "schema_version": 1,
                    "sample_id": record.sample_id,
                    "root_id": record.root_id,
                    "scenario_id": record.scenario_id,
                    "decision_index": record.decision_index,
                    "split": split,
                    "arm": "predicted_branches",
                    "condition": condition_name[control],
                    "training_seed": int(checkpoint_meta["seed"]),
                    "checkpoint_identity": checkpoint_meta["verified_checkpoint_identity"],
                    "shared_scientific_identity": shared_scientific_identity,
                    "training_schedule_sha256": checkpoint_meta["training_schedule_sha256"],
                    "training_records_sha256": checkpoint_meta["records_sha256"],
                    "system_prompt_sha256": sha256_file(system_prompt_path),
                    "gold_action": record.target_action,
                    "predicted_action": predicted,
                    "exact": predicted == record.target_action,
                    "candidate_mean_log_likelihood": {
                        action: scores[index] for index, action in enumerate(CANONICAL_ACTIONS)
                    },
                }
            )
    output = _fresh_output_dir(output_dir)
    predictions_path = output / "control_predictions.jsonl"
    _write_jsonl(predictions_path, rows)
    report = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "training_seed": int(checkpoint_meta["seed"]),
        "conditions": list(condition_name.values()),
        "rows": len(rows),
        "predictions_file": predictions_path.name,
        "predictions_sha256": sha256_file(predictions_path),
        "control_plans_sha256": sha256_file(control_plans_path),
        "records_sha256": record_audit["records_sha256"],
        "data_receipt_sha256": record_audit["data_receipt_sha256"],
        "config_sha256": sha256_file(config_path),
        "model": model_identity,
        "predictor": predictor_identity,
        "performance_gate": None,
    }
    write_json(output / "control_report.json", report)
    return report


@dataclass
class ClosedLoopPolicyAgent:
    """Reference policy that exposes only latents and public text to the LLM."""

    model: Any
    arm: str
    system_prompt: str
    predictor: Any | None = None
    predictor_residual_scale: float | None = None
    predictor_device: Any = "cpu"

    def choose_action(
        self,
        *,
        sample_id: str,
        task_instruction: str,
        support_frames: Sequence[Any],
        support_actions: Sequence[str],
        observed_query_frames: Sequence[Any],
        actual_query_actions: Sequence[str],
    ) -> tuple[str, dict[str, float]]:
        """Choose from five branches rooted at the same current observation."""

        arm = require_arm(self.arm)
        if len(support_frames) != 3 or len(support_actions) != 2:
            raise ContractError("rollout support history is malformed")
        if not observed_query_frames or len(actual_query_actions) + 1 != len(
            observed_query_frames
        ):
            raise ContractError("rollout must pass the complete observed query history")
        current = np.asarray(observed_query_frames[-1], dtype=np.float32)
        if arm == "current_repeat":
            branches = {action: current.copy() for action in CANONICAL_ACTIONS}
        else:
            if self.predictor is None or self.predictor_residual_scale is None:
                raise ContractError("predicted rollout agent lacks frozen J2f")
            try:
                import torch
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("predicted rollout requires PyTorch") from exc
            from .predictor_model import encode_support_context, predict_five_action_branches

            support = torch.as_tensor(
                np.stack(support_frames),
                dtype=torch.float32,
                device=self.predictor_device,
            ).unsqueeze(0)
            observed_current = torch.as_tensor(
                current, dtype=torch.float32, device=self.predictor_device
            ).unsqueeze(0)
            with torch.inference_mode():
                context = encode_support_context(
                    self.predictor, support, tuple(str(x) for x in support_actions)
                )
                values = predict_five_action_branches(
                    self.predictor,
                    context,
                    observed_current,
                    residual_scale=float(self.predictor_residual_scale),
                )
            branches = {
                action: values[action][0].detach().float().cpu().numpy()
                for action in CANONICAL_ACTIONS
            }
        sample = PolicyPrefixSample(
            sample_id=sample_id,
            system_prompt=self.system_prompt,
            task_instruction=task_instruction,
            support_frames=tuple(support_frames),  # type: ignore[arg-type]
            support_actions=tuple(str(x) for x in support_actions),  # type: ignore[arg-type]
            query_frames=tuple(observed_query_frames),
            query_actions=tuple(str(x) for x in actual_query_actions),
            branch_frames=branches,
            target_action=None,
        )
        scores = self.model.score_candidates(sample, CANONICAL_ACTIONS)
        best = max(range(len(scores)), key=lambda index: (scores[index], -index))
        return CANONICAL_ACTIONS[best], {
            action: scores[index] for index, action in enumerate(CANONICAL_ACTIONS)
        }


def run_closed_loop_episode(
    agent: ClosedLoopPolicyAgent,
    environment: Any,
    scenario: Mapping[str, Any],
    *,
    max_steps: int,
    support_frames: Sequence[Any],
    initial_query_latent: Any,
    expected_initial_query_png_sha256: str,
    observation_encoder: Callable[[str | Path, str], Any],
) -> dict[str, Any]:
    """Execute while the environment returns RGB provenance, never prompt/latent."""

    if max_steps <= 0:
        raise ContractError("max_steps must be positive")
    initial = environment.reset(dict(scenario))
    if (
        not isinstance(initial, Mapping)
        or str(initial.get("task_id")) != str(scenario.get("task_id"))
        or not isinstance(initial.get("initial_query_image_path"), (str, Path))
        or str(initial.get("initial_query_png_sha256", ""))
        != expected_initial_query_png_sha256
    ):
        raise ContractError("environment.reset does not satisfy the J8 adapter contract")
    if len(support_frames) != 3:
        raise ContractError("trusted rollout support must contain three latents")
    live_initial = observation_encoder(
        str(initial["initial_query_image_path"]),
        str(initial["initial_query_png_sha256"]),
    )
    if not np.array_equal(
        np.asarray(live_initial, dtype=np.float32),
        np.asarray(initial_query_latent, dtype=np.float32),
    ):
        raise ContractError("environment reset RGB does not reproduce the registered Q0 latent")
    query_frames = [initial_query_latent]
    query_actions: list[str] = []
    trace: list[dict[str, Any]] = []
    success = False
    terminated = False
    episode_cap = int(scenario.get("action_cap", max_steps))
    if episode_cap <= 0 or episode_cap > max_steps:
        raise ContractError("scenario action_cap must be positive and no larger than max_steps")
    for step_index in range(episode_cap):
        action, scores = agent.choose_action(
            sample_id=f"{scenario['task_id']}:{step_index}",
            task_instruction=str(scenario["public_task_instruction"]),
            support_frames=support_frames,
            support_actions=scenario["support_actions"],
            observed_query_frames=query_frames,
            actual_query_actions=query_actions,
        )
        transition = environment.step(action)
        if not isinstance(transition, Mapping) or {
            "query_image_path",
            "query_png_sha256",
            "terminated",
            "success",
        } - set(transition):
            raise ContractError("environment.step does not satisfy the J8 adapter contract")
        next_latent = observation_encoder(
            str(transition["query_image_path"]), str(transition["query_png_sha256"])
        )
        query_actions.append(action)
        query_frames.append(next_latent)
        terminated = bool(transition["terminated"])
        success = bool(transition["success"])
        trace.append(
            {
                "step": step_index,
                "action": action,
                "candidate_mean_log_likelihood": scores,
                "query_png_sha256": str(transition["query_png_sha256"]),
                "terminated": terminated,
                "success": success,
            }
        )
        if terminated:
            break
    return {
        "sample_id": str(scenario["task_id"]),
        "root_id": str(scenario.get("root_id", "")),
        "scenario_id": str(scenario.get("scenario_id") or scenario["task_id"]),
        "success": success,
        "terminated": terminated,
        "steps": len(trace),
        "action_cap": episode_cap,
        "initial_query_png_sha256": expected_initial_query_png_sha256,
        "trace": trace,
        "actions": list(query_actions),
    }


def load_environment_factory(specification: str) -> Callable[[], Any]:
    """Load ``module:function`` so servers can supply their actual environment."""

    try:
        module_name, attribute = specification.split(":", 1)
        factory = getattr(importlib.import_module(module_name), attribute)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ContractError(
            "environment factory must be importable as module:function"
        ) from exc
    if not callable(factory):
        raise ContractError("environment factory is not callable")
    return factory


def evaluate_rollouts_reference(
    *,
    arm: str,
    split: str,
    data_dir: str | Path,
    scenarios_path: str | Path,
    latent_source: str | Path,
    encoder_attestation_path: str | Path,
    encoder_factory_spec: str,
    encoder_factory_kwargs: Mapping[str, Any] | None,
    environment_factory_spec: str,
    runtime_path: str | Path,
    config_path: str | Path,
    system_prompt_path: str | Path,
    j6_projector_checkpoint: str | Path,
    output_dir: str | Path,
    max_steps: int,
    predictor_checkpoint: str | Path | None = None,
    policy_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Run the reference agent; the server supplies only the environment adapter."""

    arm = require_arm(arm)
    if split not in {"dev", "confirmation"}:
        raise ContractError("rollout split must be dev or confirmation")
    config = load_config(config_path)
    checkpoint_meta = _checkpoint_meta(policy_checkpoint, arm=arm, config=config)
    if split == "confirmation" and checkpoint_meta is None:
        raise ContractError("confirmation rollouts require a frozen J8 checkpoint")
    if checkpoint_meta is not None and checkpoint_meta.get(
        "system_prompt_sha256"
    ) != sha256_file(system_prompt_path):
        raise ContractError("rollout checkpoint used a different system prompt")
    runtime = read_json(runtime_path)
    system_prompt = load_system_prompt(config, system_prompt_path)
    model, model_identity = build_policy_model(
        runtime=runtime,
        config=config,
        j6_projector_checkpoint=j6_projector_checkpoint,
        trainable=False,
        policy_checkpoint=policy_checkpoint,
    )
    predictor = None
    predictor_identity = None
    predictor_device = runtime.get("predictor_device")
    if predictor_device in {None, "auto"}:
        predictor_device = model_identity["input_device"]
    if arm == "predicted_branches":
        if predictor_checkpoint is None:
            raise ContractError("predicted rollout requires a frozen J2f checkpoint")
        from .predictor_model import load_frozen_predictor

        predictor_config = config.get("predictor", {})
        architecture = predictor_config.get("architecture")
        if not isinstance(architecture, Mapping):
            raise ContractError("config predictor.architecture is required")
        predictor, predictor_identity = load_frozen_predictor(
            predictor_checkpoint,
            architecture,
            device=predictor_device,
            expected_sha256=predictor_config.get("checkpoint_sha256"),
            expected_seed=(
                int(predictor_config["seed"]) if "seed" in predictor_config else None
            ),
            expected_parameter_count=(
                int(predictor_config["parameter_count"])
                if "parameter_count" in predictor_config
                else None
            ),
            expected_protocol_id=predictor_config.get("protocol_id"),
        )
    agent = ClosedLoopPolicyAgent(
        model=model,
        arm=arm,
        system_prompt=system_prompt,
        predictor=predictor,
        predictor_residual_scale=(
            float(predictor_identity["residual_scale"])
            if predictor_identity is not None
            else None
        ),
        predictor_device=predictor_device,
    )
    from .common import read_jsonl
    from .data import audit_rollout_scenarios
    from .latents import (
        encode_verified_runtime_png,
        load_batch_encoder_factory,
        load_encoder_attestation,
    )

    scenario_audit = audit_rollout_scenarios(data_dir, split, scenarios_path)
    scenario_rows = read_jsonl(scenarios_path)
    latent_store = _latent_store(
        latent_source,
        config,
        data_dir=data_dir,
        encoder_attestation_path=encoder_attestation_path,
        config_path=config_path,
        split=split,
    )
    if (
        checkpoint_meta is not None
        and checkpoint_meta.get("latent_source_identity") != latent_store.identity
    ):
        raise ContractError("rollout latent registry differs from policy training")
    shared_scientific_identity = None
    if checkpoint_meta is not None:
        shared_scientific_identity = _validate_checkpoint_inputs(
            checkpoint_meta,
            config_path=config_path,
            data_receipt_sha256=str(scenario_audit["data_receipt_sha256"]),
            system_prompt_path=system_prompt_path,
            latent_identity=latent_store.identity,
            model_identity=model_identity,
            predictor_identity=predictor_identity,
        )
    load_encoder_attestation(encoder_attestation_path, config_path=config_path)
    batch_encoder = load_batch_encoder_factory(
        encoder_factory_spec, factory_kwargs=encoder_factory_kwargs
    )

    def encode_observation(path: str | Path, digest: str) -> Any:
        return encode_verified_runtime_png(batch_encoder, path, digest)

    calibration_ids = sorted(
        {
            str(frame_id)
            for scenario in scenario_rows
            for frame_id in (
                *scenario["support_frame_ids"],
                scenario["initial_query_frame_id"],
            )
        }
    )[:3]
    if len(calibration_ids) != 3:
        raise ContractError("runtime encoder calibration requires three registered frames")
    for frame_id in calibration_ids:
        artifact = latent_store.artifact_for(frame_id)
        live = encode_observation(
            Path(data_dir) / artifact.source_image_path,
            artifact.source_png_sha256,
        )
        if not np.array_equal(
            np.asarray(live, dtype=np.float32),
            latent_store.load(frame_id),
        ):
            raise ContractError("live rollout encoder differs from the frozen latent cache")
    encoder_calibration = {
        "frames": calibration_ids,
        "count": len(calibration_ids),
        "exact_float16_match": True,
    }

    factory = load_environment_factory(environment_factory_spec)
    rows = []
    for scenario in scenario_rows:
        initial_frame_id = str(scenario["initial_query_frame_id"])
        initial_artifact = latent_store.artifact_for(initial_frame_id)
        environment = factory()
        try:
            rows.append(
                run_closed_loop_episode(
                    agent,
                    environment,
                    scenario,
                    max_steps=max_steps,
                    support_frames=[
                        latent_store.load(str(frame_id))
                        for frame_id in scenario["support_frame_ids"]
                    ],
                    initial_query_latent=latent_store.load(initial_frame_id),
                    expected_initial_query_png_sha256=initial_artifact.source_png_sha256,
                    observation_encoder=encode_observation,
                )
            )
        finally:
            close = getattr(environment, "close", None)
            if callable(close):
                close()
    training_seed: int | str = (
        int(checkpoint_meta["seed"]) if checkpoint_meta is not None else "baseline"
    )
    for row, scenario in zip(rows, scenario_rows, strict=True):
        row["task_id"] = str(scenario["task_id"])
        row["split"] = split
        row["arm"] = arm
        row["condition"] = arm
        row["training_seed"] = training_seed
        row["checkpoint_identity"] = (
            checkpoint_meta["verified_checkpoint_identity"]
            if checkpoint_meta is not None
            else "baseline"
        )
        row["shared_scientific_identity"] = (
            shared_scientific_identity if shared_scientific_identity is not None else "baseline"
        )
        row["training_schedule_sha256"] = (
            checkpoint_meta["training_schedule_sha256"]
            if checkpoint_meta is not None
            else "baseline"
        )
        row["training_records_sha256"] = (
            checkpoint_meta["records_sha256"] if checkpoint_meta is not None else "baseline"
        )
        row["system_prompt_sha256"] = sha256_file(system_prompt_path)
    by_root: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if not row["root_id"]:
            raise ContractError("every rollout scenario must carry root_id")
        by_root[row["root_id"]].append(float(bool(row["success"])))
    root_values = {root: sum(values) / len(values) for root, values in sorted(by_root.items())}
    output = _fresh_output_dir(output_dir)
    traces_path = output / "rollout_traces.jsonl"
    _write_jsonl(traces_path, rows)
    report = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "kind": "trained" if policy_checkpoint is not None else "baseline",
        "arm": arm,
        "roots": len(root_values),
        "episodes": len(rows),
        "root_macro_closed_loop_task_success": sum(root_values.values()) / len(root_values),
        "root_values": root_values,
        "max_steps": max_steps,
        "scenarios_sha256": sha256_file(scenarios_path),
        "data_receipt_sha256": scenario_audit["data_receipt_sha256"],
        "config_sha256": sha256_file(config_path),
        "latent_source_identity": latent_store.identity,
        "system_prompt_sha256": sha256_file(system_prompt_path),
        "traces_file": traces_path.name,
        "traces_sha256": sha256_file(traces_path),
        "model": model_identity,
        "training": checkpoint_meta,
        "predictor": predictor_identity,
        "runtime_encoder_calibration": encoder_calibration,
        "performance_gate": None,
    }
    write_json(output / "rollout_report.json", report)
    return report


__all__ = [
    "ClosedLoopPolicyAgent",
    "evaluate_controls_reference",
    "evaluate_decisions_reference",
    "evaluate_rollouts_reference",
    "load_environment_factory",
    "run_closed_loop_episode",
]
