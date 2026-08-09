from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from visual_rule_baseline.renderer import render_png

from . import PROTOCOL_ID
from .common import (
    ContractError,
    canonical_json,
    mean,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json,
)
from .config import load_config
from .data import RENDERER, RESOLUTION
from .domain import ACTION_ORDER, Action, parse_action, parse_spec, rule_from_id
from .planning import TaskSpec, initial_task_state, task_step, task_success

ACTION_NAMES = tuple(action.value for action in ACTION_ORDER)
_BINDING_FIELDS = (
    "checkpoint_identity",
    "shared_scientific_identity",
    "training_schedule_sha256",
    "training_records_sha256",
    "system_prompt_sha256",
)


def _raw_result_identity(source: str | Path | Sequence[Mapping[str, Any]]) -> str:
    """Bind the formal report to the exact raw rows that were scored."""
    if isinstance(source, (str, Path)):
        return sha256_file(source)
    payload = "".join(canonical_json(dict(row)) + "\n" for row in source)
    return sha256_bytes(payload.encode("utf-8"))


def _run_binding(row: Mapping[str, Any]) -> dict[str, str]:
    result = {field: str(row.get(field, "")) for field in _BINDING_FIELDS}
    if any(
        len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
        for value in result.values()
    ):
        raise ContractError("formal result row lacks a valid run/checkpoint binding")
    return result


def _audit_formal_bindings(
    indexed: Mapping[tuple[str, str, str], Mapping[str, Any]],
    *,
    conditions: Sequence[str],
    seeds: Sequence[str],
) -> dict[str, dict[str, dict[str, str]]]:
    by_cell: dict[str, dict[str, dict[str, str]]] = {}
    for condition in conditions:
        by_cell[condition] = {}
        for seed in seeds:
            values = {
                tuple(sorted(_run_binding(row).items()))
                for (unused_id, row_condition, row_seed), row in indexed.items()
                if row_condition == condition and row_seed == seed
            }
            if len(values) != 1:
                raise ContractError("one formal condition/seed mixes run identities")
            by_cell[condition][seed] = dict(next(iter(values)))
    shared = {
        by_cell[condition][seed]["shared_scientific_identity"]
        for condition in conditions
        for seed in seeds
    }
    if len(shared) != 1:
        raise ContractError("formal arms/controls do not share one scientific input identity")
    for seed in seeds:
        predicted = by_cell["predicted_branches"][seed]
        current = by_cell["current_repeat"][seed]
        if (
            predicted["training_schedule_sha256"] != current["training_schedule_sha256"]
            or predicted["training_records_sha256"] != current["training_records_sha256"]
        ):
            raise ContractError("paired arms used different training data or schedules")
        for control in conditions:
            if control in {"predicted_branches", "current_repeat"}:
                continue
            if (
                by_cell[control][seed]["checkpoint_identity"]
                != predicted["checkpoint_identity"]
            ):
                raise ContractError("mechanism control uses the wrong predicted checkpoint")
    main_checkpoints = {
        by_cell[condition][seed]["checkpoint_identity"]
        for condition in ("predicted_branches", "current_repeat")
        for seed in seeds
    }
    if len(main_checkpoints) != 2 * len(seeds):
        raise ContractError("one policy checkpoint is reused across formal arm/seed cells")
    return by_cell


def _rows(value: str | Path | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(value, (str, Path)):
        return read_jsonl(value)
    return [dict(row) for row in value]


def _condition(row: Mapping[str, Any]) -> str:
    condition = row.get("condition", row.get("arm"))
    if not isinstance(condition, str) or not condition:
        raise ContractError("result row lacks a condition/arm")
    return condition


def _seed(row: Mapping[str, Any]) -> str:
    seed = row.get("seed", row.get("training_seed"))
    if isinstance(seed, bool) or not isinstance(seed, (str, int)):
        raise ContractError("result row lacks a training seed")
    return str(seed)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ContractError("cannot take a quantile of no values")
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def paired_root_bootstrap(
    left_by_root: Mapping[str, float],
    right_by_root: Mapping[str, float],
    *,
    resamples: int = 5000,
    seed: int = 2026081091,
) -> dict[str, Any]:
    if set(left_by_root) != set(right_by_root) or not left_by_root:
        raise ContractError("paired bootstrap root sets differ or are empty")
    if isinstance(resamples, bool) or resamples <= 0:
        raise ValueError("bootstrap resamples must be positive")
    roots = sorted(left_by_root)
    deltas = [float(left_by_root[root]) - float(right_by_root[root]) for root in roots]
    rng = random.Random(seed)
    draws = [
        mean([deltas[rng.randrange(len(deltas))] for _ in roots]) for _ in range(resamples)
    ]
    return {
        "estimate": mean(deltas),
        "ci95": [_quantile(draws, 0.025), _quantile(draws, 0.975)],
        "roots": len(roots),
        "resamples": resamples,
        "seed": seed,
    }


def _root_macro(
    rows: Sequence[Mapping[str, Any]], metric: str
) -> tuple[dict[str, float], float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[str(row["root_id"])].append(float(row[metric]))
    root_values = {root: mean(values) for root, values in grouped.items()}
    return root_values, mean(list(root_values.values()))


def _subgroup_metrics(
    rows: Sequence[Mapping[str, Any]], metric: str, field: str
) -> dict[str, float]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    return {key: _root_macro(values, metric)[1] for key, values in sorted(groups.items())}


def score_fixed_decisions(
    data_dir: str | Path,
    split: str,
    predictions: str | Path | Sequence[Mapping[str, Any]],
    *,
    expected_conditions: Sequence[str],
    expected_seeds: Sequence[int | str],
    bootstrap_resamples: int = 5000,
    bootstrap_seed: int = 2026081091,
    expected_roots: int | None = None,
    decisions_per_root: int | None = None,
    require_row_arm: bool = False,
) -> dict[str, Any]:
    root = Path(data_dir)
    labels = read_jsonl(root / "private" / f"{split}.jsonl")
    label_by_id = {str(row["sample_id"]): row for row in labels}
    if len(label_by_id) != len(labels):
        raise ContractError("fixed decision labels contain duplicate sample IDs")
    label_roots = {str(row["root_id"]) for row in labels}
    if expected_roots is not None and len(label_roots) != expected_roots:
        raise ContractError("fixed decision root denominator differs")
    if decisions_per_root is not None:
        counts = Counter(str(row["root_id"]) for row in labels)
        if any(value != decisions_per_root for value in counts.values()):
            raise ContractError("fixed decisions per root differ")
    conditions = tuple(str(value) for value in expected_conditions)
    seeds = tuple(str(value) for value in expected_seeds)
    if not conditions or len(set(conditions)) != len(conditions):
        raise ContractError("expected fixed-decision conditions are empty or duplicated")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ContractError("expected fixed-decision seeds are empty or duplicated")
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in _rows(predictions):
        sample_id, condition, seed = str(row.get("sample_id")), _condition(row), _seed(row)
        if require_row_arm:
            expected_arm = (
                condition
                if condition in {"predicted_branches", "current_repeat"}
                else "predicted_branches"
            )
            if row.get("arm") != expected_arm:
                raise ContractError("fixed decision condition is bound to the wrong arm")
        raw_scores = row.get("candidate_mean_log_likelihood")
        if not isinstance(raw_scores, Mapping) or set(raw_scores) != set(ACTION_NAMES):
            raise ContractError("fixed decision row lacks the five canonical scores")
        scores = {action: float(raw_scores[action]) for action in ACTION_NAMES}
        if any(not math.isfinite(value) for value in scores.values()):
            raise ContractError("fixed decision candidate score is non-finite")
        best = max(
            range(len(ACTION_NAMES)), key=lambda index: (scores[ACTION_NAMES[index]], -index)
        )
        if row.get("predicted_action") != ACTION_NAMES[best]:
            raise ContractError("fixed decision prediction differs from score argmax")
        key = (sample_id, condition, seed)
        if key in indexed:
            raise ContractError("fixed decision prediction is duplicated")
        indexed[key] = row
    expected = {
        (sample_id, condition, seed)
        for sample_id in label_by_id
        for condition in conditions
        for seed in seeds
    }
    if set(indexed) != expected:
        missing, extra = expected - set(indexed), set(indexed) - expected
        raise ContractError(
            f"fixed decision grid differs; missing={len(missing)}, extra={len(extra)}"
        )
    run_bindings = (
        _audit_formal_bindings(indexed, conditions=conditions, seeds=seeds)
        if require_row_arm
        else None
    )
    scored: list[dict[str, Any]] = []
    for key in sorted(indexed):
        sample_id, condition, seed = key
        label = label_by_id[sample_id]
        raw_prediction = indexed[key].get("predicted_action")
        prediction = str(raw_prediction) if isinstance(raw_prediction, str) else None
        valid = prediction in ACTION_NAMES
        gold = str(label["gold_action"])
        scored.append(
            {
                "sample_id": sample_id,
                "root_id": str(label["root_id"]),
                "role": str(label["role"]),
                "rule_id": str(label["gold_rule_id"]),
                "decision_type": str(label["decision_type"]),
                "condition": condition,
                "seed": seed,
                "gold_action": gold,
                "predicted_action": prediction,
                "valid": valid,
                "exact": bool(valid and prediction == gold),
            }
        )
    by_condition: dict[str, Any] = {}
    root_values: dict[str, dict[str, float]] = {}
    for condition in conditions:
        subset = [row for row in scored if row["condition"] == condition]
        roots, macro = _root_macro(subset, "exact")
        root_values[condition] = roots
        by_condition[condition] = {
            "root_macro_exact": macro,
            "root_macro_fixed_decision_next_action_exact": macro,
            "valid_rate": mean([float(row["valid"]) for row in subset]),
            "by_role": _subgroup_metrics(subset, "exact", "role"),
            "by_rule": _subgroup_metrics(subset, "exact", "rule_id"),
            "by_decision_type": _subgroup_metrics(subset, "exact", "decision_type"),
            "by_seed": _subgroup_metrics(subset, "exact", "seed"),
            "prediction_distribution": dict(
                sorted(Counter(str(row["predicted_action"]) for row in subset).items())
            ),
            "confusion": dict(
                sorted(
                    Counter(
                        f"{row['gold_action']}->{row['predicted_action']}" for row in subset
                    ).items()
                )
            ),
        }
    contrasts: dict[str, Any] = {}
    for left_index, left in enumerate(conditions):
        for right in conditions[left_index + 1 :]:
            contrasts[f"{left}_minus_{right}"] = paired_root_bootstrap(
                root_values[left],
                root_values[right],
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            )
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "rows": len(scored),
        "samples": len(labels),
        "conditions": by_condition,
        "root_values": root_values,
        "paired_root_contrasts": contrasts,
        "run_bindings": run_bindings,
        "scored_rows": scored,
        "performance_gate": None,
    }


def _episode_index(data_root: Path, split: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for root_row in read_jsonl(data_root / "roots" / f"{split}.jsonl"):
        for role, role_payload in root_row["roles"].items():
            for rule_id, rule_payload in role_payload["rules"].items():
                task_id = str(rule_payload["task_id"])
                if task_id in result:
                    raise ContractError("closed-loop task ID is duplicated")
                result[task_id] = {
                    "root_id": str(root_row["root_id"]),
                    "role": str(role),
                    "rule_id": str(rule_id),
                    "world_spec": role_payload["world_spec"],
                    "task_spec": role_payload["task_spec"],
                    "gold_shortest_actions": int(rule_payload["gold_shortest_actions"]),
                }
    return result


def _score_episode(
    row: Mapping[str, Any], task_row: Mapping[str, Any], *, require_trace: bool
) -> dict[str, Any]:
    spec = parse_spec(task_row["world_spec"])
    task = TaskSpec.from_mapping(task_row["task_spec"])
    rule = rule_from_id(str(task_row["rule_id"]))
    raw_actions = row.get("actions")
    actions: list[Action] = []
    actions_valid = isinstance(raw_actions, list)
    if actions_valid:
        for raw in raw_actions:
            try:
                actions.append(parse_action(raw))
            except ContractError:
                actions_valid = False
                break
    if require_trace:
        trace = row.get("trace")
        if not isinstance(trace, list) or len(trace) != len(actions):
            raise ContractError("formal closed-loop trace/action lengths differ")
        for index, (step, action) in enumerate(zip(trace, actions, strict=True)):
            if not isinstance(step, Mapping) or int(step.get("step", -1)) != index:
                raise ContractError("formal closed-loop trace index differs")
            raw_scores = step.get("candidate_mean_log_likelihood")
            if not isinstance(raw_scores, Mapping) or set(raw_scores) != set(ACTION_NAMES):
                raise ContractError("formal closed-loop trace lacks five action scores")
            scores = {name: float(raw_scores[name]) for name in ACTION_NAMES}
            if any(not math.isfinite(value) for value in scores.values()):
                raise ContractError("formal closed-loop trace score is non-finite")
            best = max(
                range(len(ACTION_NAMES)),
                key=lambda candidate: (scores[ACTION_NAMES[candidate]], -candidate),
            )
            if step.get("action") != action.value or ACTION_NAMES[best] != action.value:
                raise ContractError("formal closed-loop action differs from score argmax")
    cap = int(task_row["gold_shortest_actions"]) + 8
    if int(row.get("action_cap", -1)) != cap:
        raise ContractError("closed-loop action cap differs from the registered task")
    if len(actions) > cap:
        actions_valid = False
    current = initial_task_state(task)
    if require_trace:
        _, initial_png = render_png(
            spec,
            current.world,
            renderer=RENDERER,
            resolution=RESOLUTION,
        )
        if row.get("initial_query_png_sha256") != sha256_bytes(initial_png):
            raise ContractError("formal closed-loop reset observation differs from Q0")
    collisions = 0
    off_switch_interacts = 0
    reached_at: int | None = None
    if actions_valid:
        for index, action in enumerate(actions, start=1):
            previous = current
            if previous.world.terminated:
                raise ContractError("formal closed-loop trace continues after termination")
            current = task_step(spec, current, action, rule, task)
            if action is Action.INTERACT and spec.switch_at(previous.world.agent) is None:
                off_switch_interacts += 1
            elif action is not Action.INTERACT and current.world.agent == previous.world.agent:
                collisions += 1
            if require_trace:
                step_row = row["trace"][index - 1]
                _, canonical_png = render_png(
                    spec,
                    current.world,
                    renderer=RENDERER,
                    resolution=RESOLUTION,
                )
                if step_row.get("query_png_sha256") != sha256_bytes(canonical_png):
                    raise ContractError("formal closed-loop observation differs from gold replay")
                if (
                    not isinstance(step_row.get("terminated"), bool)
                    or step_row["terminated"] is not current.world.terminated
                ):
                    raise ContractError("formal closed-loop terminated flag differs from replay")
                if (
                    not isinstance(step_row.get("success"), bool)
                    or step_row["success"] is not task_success(current, task)
                ):
                    raise ContractError("formal closed-loop success flag differs from replay")
            if task_success(current, task):
                reached_at = index
                if index != len(actions):
                    actions_valid = False
                break
    if require_trace:
        if not actions_valid:
            raise ContractError("formal closed-loop episode contains invalid actions")
        canonical_success = task_success(current, task)
        canonical_terminated = current.world.terminated
        if (
            not isinstance(row.get("success"), bool)
            or not isinstance(row.get("terminated"), bool)
            or row["success"] is not canonical_success
            or row["terminated"] is not canonical_terminated
        ):
            raise ContractError("formal closed-loop final flags differ from gold replay")
        if not canonical_terminated and len(actions) != cap:
            raise ContractError("formal closed-loop episode is truncated before its action cap")
    objective_success = bool(actions_valid and reached_at is not None)
    action_count = (
        len(actions)
        if actions_valid
        else (len(raw_actions) if isinstance(raw_actions, list) else 0)
    )
    gold_length = int(task_row["gold_shortest_actions"])
    return {
        "actions_valid": actions_valid,
        "objective_success": objective_success,
        "gold_optimal_success": bool(objective_success and action_count == gold_length),
        "action_count": action_count,
        "action_count_regret": action_count - gold_length if objective_success else None,
        "wall_collision_count": collisions,
        "off_switch_interact_count": off_switch_interacts,
        "action_cap": cap,
    }


def score_closed_loop(
    data_dir: str | Path,
    split: str,
    episodes: str | Path | Sequence[Mapping[str, Any]],
    *,
    expected_conditions: Sequence[str],
    expected_seeds: Sequence[int | str],
    bootstrap_resamples: int = 5000,
    bootstrap_seed: int = 2026081091,
    expected_roots: int | None = None,
    tasks_per_root: int | None = None,
    require_row_arm: bool = False,
) -> dict[str, Any]:
    root = Path(data_dir)
    tasks = _episode_index(root, split)
    task_roots = {str(row["root_id"]) for row in tasks.values()}
    if expected_roots is not None and len(task_roots) != expected_roots:
        raise ContractError("closed-loop root denominator differs")
    if tasks_per_root is not None:
        counts = Counter(str(row["root_id"]) for row in tasks.values())
        if any(value != tasks_per_root for value in counts.values()):
            raise ContractError("closed-loop tasks per root differ")
    conditions = tuple(str(value) for value in expected_conditions)
    seeds = tuple(str(value) for value in expected_seeds)
    if not conditions or len(set(conditions)) != len(conditions):
        raise ContractError("expected episode conditions are empty or duplicated")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ContractError("expected episode seeds are empty or duplicated")
    indexed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in _rows(episodes):
        task_id, condition, seed = str(row.get("task_id")), _condition(row), _seed(row)
        if require_row_arm and row.get("arm") != condition:
            raise ContractError("closed-loop condition is bound to the wrong arm")
        key = (task_id, condition, seed)
        if key in indexed:
            raise ContractError("closed-loop episode is duplicated")
        indexed[key] = row
    expected = {
        (task_id, condition, seed)
        for task_id in tasks
        for condition in conditions
        for seed in seeds
    }
    if set(indexed) != expected:
        missing, extra = expected - set(indexed), set(indexed) - expected
        raise ContractError(
            f"closed-loop episode grid differs; missing={len(missing)}, extra={len(extra)}"
        )
    run_bindings = (
        _audit_formal_bindings(indexed, conditions=conditions, seeds=seeds)
        if require_row_arm
        else None
    )
    scored: list[dict[str, Any]] = []
    for key in sorted(indexed):
        task_id, condition, seed = key
        task_row = tasks[task_id]
        raw = indexed[key]
        if str(raw.get("root_id")) != str(task_row["root_id"]):
            raise ContractError("closed-loop row is paired with the wrong root")
        scored.append(
            {
                "task_id": task_id,
                "root_id": task_row["root_id"],
                "role": task_row["role"],
                "rule_id": task_row["rule_id"],
                "condition": condition,
                "seed": seed,
                **_score_episode(raw, task_row, require_trace=require_row_arm),
            }
        )
    by_condition: dict[str, Any] = {}
    roots_by_metric: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    metrics = ("objective_success", "gold_optimal_success")
    for condition in conditions:
        subset = [row for row in scored if row["condition"] == condition]
        values: dict[str, Any] = {
            "valid_episode_rate": mean([float(row["actions_valid"]) for row in subset]),
            "by_role": {
                role: _root_macro(
                    [row for row in subset if row["role"] == role],
                    "objective_success",
                )[1]
                for role in sorted({str(row["role"]) for row in subset})
            },
            "by_seed": _subgroup_metrics(subset, "objective_success", "seed"),
            "mean_wall_collisions": _root_macro(subset, "wall_collision_count")[1],
            "mean_off_switch_interacts": _root_macro(subset, "off_switch_interact_count")[1],
        }
        regrets_by_root: dict[str, list[float]] = defaultdict(list)
        for row in subset:
            if row["action_count_regret"] is not None:
                regrets_by_root[str(row["root_id"])].append(
                    float(row["action_count_regret"])
                )
        values["root_macro_regret_given_success"] = (
            mean([mean(items) for items in regrets_by_root.values()])
            if regrets_by_root
            else None
        )
        for metric in metrics:
            root_values, macro = _root_macro(subset, metric)
            roots_by_metric[metric][condition] = root_values
            values[f"root_macro_{metric}"] = macro
            if metric == "objective_success":
                values["root_macro_closed_loop_task_success"] = macro
        by_condition[condition] = values
    contrasts: dict[str, Any] = {}
    for metric in metrics:
        contrasts[metric] = {}
        for left_index, left in enumerate(conditions):
            for right in conditions[left_index + 1 :]:
                contrasts[metric][f"{left}_minus_{right}"] = paired_root_bootstrap(
                    roots_by_metric[metric][left],
                    roots_by_metric[metric][right],
                    resamples=bootstrap_resamples,
                    seed=bootstrap_seed,
                )
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "rows": len(scored),
        "tasks": len(tasks),
        "conditions": by_condition,
        "root_values_by_metric": {
            metric: dict(values) for metric, values in roots_by_metric.items()
        },
        "paired_root_contrasts": contrasts,
        "run_bindings": run_bindings,
        "scored_rows": scored,
        "performance_gate": None,
    }


def score_experiment(
    data_dir: str | Path,
    split: str,
    fixed_predictions: str | Path | Sequence[Mapping[str, Any]],
    closed_loop_episodes: str | Path | Sequence[Mapping[str, Any]],
    *,
    config_path: str | Path,
    checkpoint_registry_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    fixed_predictions_sha256 = _raw_result_identity(fixed_predictions)
    closed_loop_episodes_sha256 = _raw_result_identity(closed_loop_episodes)
    if split != "confirmation":
        raise ContractError("formal J8 score is defined only on confirmation")
    data_config = config["data"]
    evaluation = config["evaluation"]
    expected_roots = int(data_config["root_counts"]["confirmation"])
    expected_seeds = tuple(config["training"]["paired_training_seeds"])
    closed_loop_conditions = tuple(config["training"]["arms"])
    fixed_conditions = (
        *closed_loop_conditions,
        "predicted_checkpoint_current_repeat_input",
        "action_shuffled",
        "cross_rule_history",
    )
    checkpoint_registry_file = Path(checkpoint_registry_path)
    checkpoint_registry = read_json(checkpoint_registry_file)
    checkpoint_rows = checkpoint_registry.get("checkpoints")
    if (
        checkpoint_registry.get("schema_version") != 1
        or checkpoint_registry.get("protocol_id") != PROTOCOL_ID
        or not isinstance(checkpoint_rows, list)
    ):
        raise ContractError("formal checkpoint registry contract differs")
    from .evaluation import _checkpoint_meta

    verified_checkpoints: dict[tuple[str, str], dict[str, Any]] = {}
    for row in checkpoint_rows:
        if not isinstance(row, Mapping) or set(row) != {"arm", "seed", "path"}:
            raise ContractError("formal checkpoint registry row differs")
        arm, seed = str(row["arm"]), str(row["seed"])
        key = (arm, seed)
        if arm not in closed_loop_conditions or int(seed) not in expected_seeds or key in verified_checkpoints:
            raise ContractError("formal checkpoint registry grid differs")
        checkpoint_path = Path(str(row["path"])).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = checkpoint_registry_file.parent / checkpoint_path
        meta = _checkpoint_meta(checkpoint_path, arm=arm, config=config)
        if meta is None or str(meta["seed"]) != seed:
            raise ContractError("formal checkpoint registry seed differs")
        verified_checkpoints[key] = meta
    expected_checkpoint_grid = {
        (arm, str(seed)) for arm in closed_loop_conditions for seed in expected_seeds
    }
    if set(verified_checkpoints) != expected_checkpoint_grid:
        raise ContractError("formal checkpoint registry must contain exactly six checkpoints")
    data_receipt_path = Path(data_dir) / "receipt.json"
    data_receipt = read_json(data_receipt_path)
    if (
        data_receipt.get("protocol_id") != PROTOCOL_ID
        or data_receipt.get("split_root_counts") != data_config["root_counts"]
        or data_receipt.get("split_seeds") != data_config["split_seeds"]
        or data_receipt.get("renderer") != "salient"
        or data_receipt.get("resolution") != 896
        or data_receipt.get("decisions_per_root")
        != data_config["training_decisions_per_root"]
        or data_receipt.get("prior_registry_sha256")
        != data_config["prior_semantic_orbit_registry"]["sha256"]
        or data_receipt.get("prior_orbit_count")
        != data_config["prior_semantic_orbit_registry"]["unique_orbit_count"]
    ):
        raise ContractError("formal score data receipt differs from config")
    hashes = data_receipt.get("manifest_sha256")
    if not isinstance(hashes, Mapping):
        raise ContractError("formal score data receipt lacks manifest hashes")
    for registered_split in data_config["root_counts"]:
        for kind in ("roots", "tasks", "private", "frames"):
            path = Path(data_dir) / kind / f"{registered_split}.jsonl"
            if hashes.get(f"{kind}_{registered_split}_sha256") != sha256_file(path):
                raise ContractError("formal score data artifact differs from its receipt")
    audit_path = Path(data_dir) / "audit.json"
    validation_path = Path(data_dir) / "validation_receipt.json"
    validation = read_json(validation_path)
    audit = read_json(audit_path)
    if (
        validation.get("protocol_id") != PROTOCOL_ID
        or validation.get("data_receipt_sha256") != sha256_file(data_receipt_path)
        or validation.get("audit_sha256") != sha256_file(audit_path)
        or validation.get("audit_status") != "pass"
        or validation.get("performance_gate") is not None
        or audit.get("status") != "pass"
    ):
        raise ContractError("formal score data validation receipt differs")
    bootstrap_resamples = int(evaluation["paired_bootstrap_resamples"])
    bootstrap_seed = int(evaluation["paired_bootstrap_seed"])
    fixed = score_fixed_decisions(
        data_dir,
        split,
        fixed_predictions,
        expected_conditions=fixed_conditions,
        expected_seeds=expected_seeds,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        expected_roots=expected_roots,
        decisions_per_root=int(data_config["training_decisions_per_root"]),
        require_row_arm=True,
    )
    closed = score_closed_loop(
        data_dir,
        split,
        closed_loop_episodes,
        expected_conditions=closed_loop_conditions,
        expected_seeds=expected_seeds,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
        expected_roots=expected_roots,
        tasks_per_root=8,
        require_row_arm=True,
    )
    expected_prompt_sha256 = str(config["system_prompt"]["sha256"])
    from .data import _training_record_rows
    from .datasets import DecisionRecord
    from .training import _schedule, _schedule_sha256

    official_rows, _ = _training_record_rows(data_dir, ["train"])
    official_records_sha256 = sha256_bytes(
        "".join(canonical_json(row) + "\n" for row in official_rows).encode("utf-8")
    )
    official_records = [DecisionRecord.from_mapping(row) for row in official_rows]
    schedule_by_seed = {
        str(seed): _schedule_sha256(_schedule(official_records, seed=int(seed)))
        for seed in expected_seeds
    }
    for partial in (fixed, closed):
        for condition, condition_bindings in partial["run_bindings"].items():
            for seed, binding in condition_bindings.items():
                if binding["system_prompt_sha256"] != expected_prompt_sha256:
                    raise ContractError("formal result uses a different system prompt")
                if binding["training_records_sha256"] != official_records_sha256:
                    raise ContractError("formal result uses a different training set")
                if binding["training_schedule_sha256"] != schedule_by_seed[seed]:
                    raise ContractError("formal result uses a different training schedule")
                checkpoint_arm = (
                    "current_repeat" if condition == "current_repeat" else "predicted_branches"
                )
                expected_checkpoint = verified_checkpoints[(checkpoint_arm, seed)]
                if (
                    expected_checkpoint.get("config_sha256") != sha256_file(config_path)
                    or expected_checkpoint.get("data_receipt_sha256")
                    != sha256_file(data_receipt_path)
                    or expected_checkpoint.get("system_prompt_sha256")
                    != expected_prompt_sha256
                    or expected_checkpoint.get("records_sha256")
                    != official_records_sha256
                    or expected_checkpoint.get("training_schedule_sha256")
                    != schedule_by_seed[seed]
                    or binding["checkpoint_identity"]
                    != expected_checkpoint["verified_checkpoint_identity"]
                ):
                    raise ContractError("formal checkpoint or result binding differs")
    for condition in closed_loop_conditions:
        for seed in (str(value) for value in expected_seeds):
            if (
                fixed["run_bindings"][condition][seed]
                != closed["run_bindings"][condition][seed]
            ):
                raise ContractError(
                    "fixed-decision and closed-loop rows use different checkpoints or inputs"
                )
    if (
        _raw_result_identity(fixed_predictions) != fixed_predictions_sha256
        or _raw_result_identity(closed_loop_episodes) != closed_loop_episodes_sha256
    ):
        raise ContractError("formal raw result changed while it was being scored")
    report = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "config_sha256": sha256_file(config_path),
        "data_receipt_sha256": sha256_file(data_receipt_path),
        "data_validation_receipt_sha256": sha256_file(validation_path),
        "checkpoint_registry_sha256": sha256_file(checkpoint_registry_file),
        "fixed_predictions_sha256": fixed_predictions_sha256,
        "closed_loop_episodes_sha256": closed_loop_episodes_sha256,
        "verified_checkpoints": {
            f"{arm}:{seed}": meta["verified_checkpoint_identity"]
            for (arm, seed), meta in sorted(verified_checkpoints.items())
        },
        "primary_metric": "root_macro_closed_loop_task_success",
        "primary_contrast": "predicted_branches_minus_current_repeat",
        "primary_result": closed["paired_root_contrasts"]["objective_success"][
            "predicted_branches_minus_current_repeat"
        ],
        "fixed_decisions": {key: value for key, value in fixed.items() if key != "scored_rows"},
        "closed_loop": {key: value for key, value in closed.items() if key != "scored_rows"},
        "performance_gate": None,
    }
    if output_path is not None:
        destination = Path(output_path)
        if destination.exists():
            raise ContractError(f"refusing to overwrite formal score: {destination}")
        write_json(output_path, report)
    return report


__all__ = [
    "paired_root_bootstrap",
    "score_closed_loop",
    "score_experiment",
    "score_fixed_decisions",
]
