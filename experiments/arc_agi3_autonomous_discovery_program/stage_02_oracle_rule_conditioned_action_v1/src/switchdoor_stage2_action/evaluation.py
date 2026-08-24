"""Five-candidate fixed-decision and gold-physics closed-loop evaluation."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from visual_rule_baseline.core import Action
from visual_rule_baseline.renderer import render_png

from . import PROTOCOL_ID
from .config import ContractError, sha256_bytes, write_jsonl_once
from .contracts import CANONICAL_ACTIONS, ModelOutputError
from .data import DecisionRecord, EpisodeScenario
from .latents import RuntimeLatentAdapter
from .planning import initial_task_state, public_statuses, response_flip, task_step, task_success
from .soft_prefix import PolicyPrefixSample
from .training import apply_recipe, build_rule_derangement, require_recipe


class InfrastructureEvaluationError(ContractError):
    """A backend/runtime failure that makes the formal evaluation unscorable."""


def read_system_prompt(path: str | Path) -> str:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        raise ContractError("system prompt is empty")
    return text


def decision_samples(
    records: Sequence[DecisionRecord],
    *,
    latents: RuntimeLatentAdapter,
    system_prompt: str,
) -> tuple[PolicyPrefixSample, ...]:
    samples: list[PolicyPrefixSample] = []
    for record in records:
        model_input = record.model_input()
        batch = latents.get_many(model_input.frame_ids)
        frames = tuple(batch[index] for index in range(len(model_input.frame_ids)))
        sample = PolicyPrefixSample(
            sample_id=record.sample_id,
            system_prompt=system_prompt,
            history_latents=frames,
            history_actions=tuple(action.value for action in model_input.actions),
            history_statuses=model_input.statuses_after,
            transition_rule=model_input.rule,
            goal_spec=model_input.goal,
            optimal_actions=tuple(action.value for action in record.optimal_actions),
        )
        sample.validate(require_labels=True)
        samples.append(sample)
    return tuple(samples)


def _evaluation_recipe_samples(
    samples: Sequence[PolicyPrefixSample],
    records: Sequence[DecisionRecord],
    recipe_name: str,
    *,
    shuffle_seed: int,
) -> tuple[PolicyPrefixSample, ...]:
    recipe = require_recipe(recipe_name)
    if len(samples) != len(records):
        raise ContractError("evaluation sample/record counts differ")
    if not recipe.shuffle_rule:
        # The C3 recipe filters C3 only during training, never at evaluation.
        return tuple(apply_recipe(sample, recipe_name) for sample in samples)
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[f"{record.split}:{record.panel}"].append(index)
    assignments: list[Any] = [None] * len(samples)
    for group, indices in sorted(grouped.items()):
        group_seed = int.from_bytes(
            __import__("hashlib").sha256(f"{shuffle_seed}:{group}".encode()).digest()[:8],
            "big",
        )
        rules = build_rule_derangement(
            [samples[index].transition_rule for index in indices], seed=group_seed
        )
        for index, rule in zip(indices, rules, strict=True):
            assignments[index] = rule
    if any(rule is None for rule in assignments):
        raise ContractError("evaluation rule derangement is incomplete")
    return tuple(
        apply_recipe(sample, recipe_name, shuffled_rule=rule)
        for sample, rule in zip(samples, assignments, strict=True)
    )


def _scores(model: Any, sample: PolicyPrefixSample) -> tuple[dict[str, float], str]:
    raw = model.score_candidates(sample)
    if not isinstance(raw, Mapping) or set(raw) != set(CANONICAL_ACTIONS):
        raise ModelOutputError("policy did not return all five registered candidate scores")
    try:
        scores = {action: float(raw[action]) for action in CANONICAL_ACTIONS}
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelOutputError("policy candidate score is not a numeric scalar") from exc
    if any(not math.isfinite(value) for value in scores.values()):
        raise ModelOutputError("policy candidate score is non-finite")
    predicted = max(
        CANONICAL_ACTIONS,
        key=lambda action: (scores[action], -CANONICAL_ACTIONS.index(action)),
    )
    return scores, predicted


def _raise_if_infrastructure(exc: Exception) -> None:
    """Fail closed unless the error is an explicit per-example contract failure.

    CUDA, NCCL, device, timeout and arbitrary backend exceptions must never be
    converted into low model scores.  Reference policy implementations use
    ``ContractError`` for a well-formed request that produces an invalid or
    non-finite candidate output; those failures remain in the fixed denominator.
    Everything else is conservatively an unscorable execution failure.
    """

    if isinstance(exc, InfrastructureEvaluationError):
        raise exc
    if isinstance(exc, ModelOutputError):
        return
    raise InfrastructureEvaluationError(
        "formal evaluation is unscorable after an infrastructure/backend failure: "
        f"{type(exc).__name__}: {exc}"
    ) from exc


def evaluate_decisions(
    model: Any,
    records: Sequence[DecisionRecord],
    *,
    latents: RuntimeLatentAdapter,
    system_prompt: str,
    recipe_name: str,
    seed: int,
    shuffle_seed: int,
    execution_identity: Mapping[str, Any],
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Write one row per registered decision, retaining model failures."""

    if not records:
        raise ContractError("decision evaluation received no records")
    split = records[0].split
    if any(record.split != split for record in records):
        raise ContractError("decision evaluation mixes splits")
    required_identity = {
        "checkpoint_sha256",
        "prompt_sha256",
        "implementation_identity_sha256",
        "latent_manifest_sha256",
    }
    if set(execution_identity) != required_identity:
        raise ContractError("decision evaluation identity fields differ")
    prepared = _evaluation_recipe_samples(
        decision_samples(records, latents=latents, system_prompt=system_prompt),
        records,
        recipe_name,
        shuffle_seed=shuffle_seed,
    )
    model.eval()
    rows: list[dict[str, Any]] = []
    for record, sample in zip(records, prepared, strict=True):
        row: dict[str, Any] = {
            "protocol_id": PROTOCOL_ID,
            "split": split,
            "sample_id": record.sample_id,
            "root_id": record.root_id,
            "panel": record.panel,
            "pair_id": record.pair_id,
            "recipe": recipe_name,
            "seed": int(seed),
            **dict(execution_identity),
        }
        try:
            scores, predicted = _scores(model, sample.without_labels())
            row.update(
                {
                    "status": "OK",
                    "candidate_log_scores": scores,
                    "predicted_action": predicted,
                }
            )
        except Exception as exc:  # noqa: BLE001 - a registered model failure stays in denominator.
            _raise_if_infrastructure(exc)
            row.update(
                {
                    "status": "MODEL_FAILURE",
                    "failure_type": type(exc).__name__,
                    "failure_message": str(exc),
                    "candidate_log_scores": None,
                    "predicted_action": None,
                }
            )
        rows.append(row)
    if output_path is not None:
        write_jsonl_once(output_path, rows)
    return rows


def _encode_world_frame(
    encoder: RuntimeLatentAdapter,
    scenario: EpisodeScenario,
    state: Any,
    frame_dir: Path,
) -> tuple[Any, str]:
    _, png = render_png(scenario.spec, state.world, renderer="salient", resolution=896)
    digest = sha256_bytes(png)
    path = frame_dir / f"{digest}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != png:
        raise ContractError("rollout frame hash collision")
    if not path.exists():
        path.write_bytes(png)
    batch = encoder.get_many((str(path),))
    return batch[0], digest


def evaluate_episodes(
    model: Any,
    scenarios: Sequence[EpisodeScenario],
    *,
    online_encoder: RuntimeLatentAdapter,
    system_prompt: str,
    seed: int,
    action_cap: int,
    frame_dir: str | Path,
    execution_identity: Mapping[str, Any],
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run qwen_full under correct/flipped supplied rules; physics always uses gold."""

    if not scenarios or action_cap <= 0:
        raise ContractError("episode evaluation requires scenarios and a positive cap")
    split = scenarios[0].split
    if any(scenario.split != split for scenario in scenarios):
        raise ContractError("episode evaluation mixes splits")
    required_identity = {
        "checkpoint_sha256",
        "prompt_sha256",
        "implementation_identity_sha256",
        "online_encoder_identity_sha256",
    }
    if set(execution_identity) != required_identity:
        raise ContractError("episode evaluation identity fields differ")
    model.eval()
    rows: list[dict[str, Any]] = []
    destination = Path(frame_dir)
    for scenario in scenarios:
        for condition in ("correct_rule", "paired_response_flipped_rule"):
            supplied = (
                scenario.rule if condition == "correct_rule" else response_flip(scenario.rule)
            )
            state = initial_task_state(scenario.spec)
            states = [state]
            actions: list[Action] = []
            candidate_score_trace: list[dict[str, Any]] = []
            initial_latent, initial_digest = _encode_world_frame(
                online_encoder, scenario, state, destination
            )
            history_latents = [initial_latent]
            observed_frame_digests = [initial_digest]
            status = "OK"
            failure_type: str | None = None
            for step_index in range(action_cap):
                sample = PolicyPrefixSample(
                    sample_id=f"{scenario.episode_id}:{condition}:{step_index}",
                    system_prompt=system_prompt,
                    history_latents=tuple(history_latents),
                    history_actions=tuple(action.value for action in actions),
                    history_statuses=public_statuses(states),
                    transition_rule=supplied,
                    goal_spec=scenario.goal,
                )
                try:
                    scores, predicted = _scores(model, sample)
                except Exception as exc:  # noqa: BLE001 - interface failure is an outcome.
                    _raise_if_infrastructure(exc)
                    status = "MODEL_FAILURE"
                    failure_type = type(exc).__name__
                    break
                action = Action(predicted)
                candidate_score_trace.append(
                    {
                        "step": step_index,
                        "candidate_log_scores": scores,
                        "predicted_action": predicted,
                    }
                )
                state = task_step(
                    scenario.spec,
                    state,
                    action,
                    scenario.rule,
                    scenario.goal,
                )
                actions.append(action)
                states.append(state)
                latent, digest = _encode_world_frame(online_encoder, scenario, state, destination)
                history_latents.append(latent)
                observed_frame_digests.append(digest)
                if state.world.terminated:
                    break
            rows.append(
                {
                    "protocol_id": PROTOCOL_ID,
                    "split": split,
                    "episode_id": scenario.episode_id,
                    "root_id": scenario.root_id,
                    "recipe": "qwen_full",
                    "seed": int(seed),
                    **dict(execution_identity),
                    "condition": condition,
                    "supplied_transition_rule": supplied.public_dict(),
                    "environment_transition_rule": scenario.rule.public_dict(),
                    "environment_uses_gold_rule": True,
                    "status": status,
                    "failure_type": failure_type,
                    "actions": [action.value for action in actions],
                    "candidate_score_trace": candidate_score_trace,
                    "factual_statuses": list(public_statuses(states)),
                    "trace_world_states": [state.world.to_dict() for state in states],
                    "observed_frame_png_sha256": observed_frame_digests,
                    "observed_success": task_success(states[-1], scenario.goal),
                }
            )
    if output_path is not None:
        write_jsonl_once(output_path, rows)
    return rows


__all__ = [
    "InfrastructureEvaluationError",
    "decision_samples",
    "evaluate_decisions",
    "evaluate_episodes",
    "read_system_prompt",
]
