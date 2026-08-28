from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .common import (
    ContractError,
    experiment_root,
    load_config,
    paths,
    sha256_file,
    write_json,
)
from .data import MOVE_ACTIONS, verify_evidence
from .dataset import ACTION_TO_INDEX, INTERACT_INDEX, PreparedSplit, load_confirmation
from .dependency import bootstrap_j2a, j2a_root, verify_dependencies
from .metrics import bootstrap_ci, four_move_metrics


def _action_indices(values: Sequence[int]) -> tuple[int, int, int, int]:
    result = tuple(int(value) for value in values)
    if len(result) != 4 or any(value not in range(4) for value in result):
        raise ContractError("J2b action-token schedule must contain four MOVE indices")
    return result  # type: ignore[return-value]


def predict_quartets(
    model: Any,
    data: PreparedSplit,
    *,
    history: bool,
    residual_scale: float,
    batch_size: int,
    branch_action_indices: Sequence[int] = (0, 1, 2, 3),
    reverse_call_order: bool = False,
) -> torch.Tensor:
    """Predict four named branches while keeping support/current fixed.

    ``branch_action_indices[a]`` is the action token supplied for the target
    slot named by ``MOVE_ACTIONS[a]``. Calls may be made in either order, but
    outputs are always restored to the frozen named-action slot order.
    """

    if batch_size <= 0:
        raise ContractError("evaluation batch size must be positive")
    token_indices = _action_indices(branch_action_indices)
    if not np.isfinite(residual_scale) or float(residual_scale) <= 0.0:
        raise ContractError("frozen checkpoint residual scale is invalid")
    invocation_order = range(3, -1, -1) if reverse_call_order else range(4)
    output: list[torch.Tensor] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, data.size, batch_size):
            stop = min(start + batch_size, data.size)
            rows = torch.arange(
                start,
                stop,
                dtype=torch.long,
                device=data.current.device,
            )
            before_ids = data.support_before.index_select(0, rows)
            after_ids = data.support_after.index_select(0, rows)
            before = data.frame_bank[before_ids]
            after = data.frame_bank[after_ids]
            support_action = torch.full(
                before_ids.shape,
                INTERACT_INDEX,
                dtype=torch.long,
                device=data.current.device,
            )
            history_valid = torch.full(
                before_ids.shape,
                bool(history),
                dtype=torch.bool,
                device=data.current.device,
            )
            context = model.encode_history(
                before,
                support_action,
                after,
                history_valid,
            )
            current = data.frame_bank[
                data.current.index_select(0, rows)
            ]
            branches: list[torch.Tensor | None] = [None, None, None, None]
            for branch_index in invocation_order:
                action = torch.full(
                    (stop - start,),
                    token_indices[branch_index],
                    dtype=torch.long,
                    device=data.current.device,
                )
                predicted = model.predict_next(
                    context,
                    current,
                    action,
                    float(residual_scale),
                )
                if not torch.isfinite(predicted).all():
                    raise ContractError("frozen J2a model produced non-finite output")
                branches[branch_index] = predicted.detach().cpu()
            if any(value is None for value in branches):
                raise ContractError("a named MOVE branch was not invoked")
            output.append(
                torch.stack(
                    [value for value in branches if value is not None],
                    dim=1,
                )
            )
    result = torch.cat(output, dim=0)
    expected = (data.size, 4, 49, 768)
    if tuple(result.shape) != expected:
        raise ContractError(
            f"frozen prediction shape differs: {tuple(result.shape)} != {expected}"
        )
    return result


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _metric_inputs(data: PreparedSplit) -> dict[str, Any]:
    return {
        "root_ids": data.root_ids,
        "current": data.frame_bank[data.current].float().cpu(),
        "directions": data.directions,
        "rule_ids": data.rule_ids,
    }


def _opposite_indices(config: Mapping[str, Any]) -> tuple[int, int, int, int]:
    mapping = config["evaluation"]["opposite_action_mapping"]
    if set(mapping) != set(MOVE_ACTIONS):
        raise ContractError("opposite action mapping keys differ")
    values: list[int] = []
    for action in MOVE_ACTIONS:
        opposite = str(mapping[action])
        if opposite not in ACTION_TO_INDEX or opposite == "interact":
            raise ContractError("opposite action mapping contains a non-MOVE token")
        values.append(int(ACTION_TO_INDEX[opposite]))
    result = _action_indices(values)
    if tuple(result[index] for index in result) != tuple(range(4)):
        # An involution is required: applying the declared opposite twice must
        # restore every original action.
        raise ContractError("opposite action mapping is not an involution")
    if any(result[index] == index for index in range(4)):
        raise ContractError("opposite action mapping contains a fixed point")
    return result


def evaluate_checkpoint(
    checkpoint_path: Path,
    data: PreparedSplit,
    *,
    condition: str,
    seed: int,
    device: str,
    batch_size: int,
    base: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    config = load_config(base)
    modules = bootstrap_j2a(base)
    parent = modules["root"]
    j2a_config = json.loads(
        (parent / "config/experiment.json").read_text(encoding="utf-8")
    )
    model, checkpoint = modules["training"].load_checkpoint_model(
        checkpoint_path,
        j2a_config,
        device=device,
        base=parent,
    )
    expected_history = condition == "history"
    if checkpoint.get("condition") != condition:
        raise ContractError("checkpoint condition/path identity differs")
    if int(checkpoint.get("seed", -1)) != int(seed):
        raise ContractError("checkpoint seed/path identity differs")
    if bool(checkpoint.get("history")) is not expected_history:
        raise ContractError("checkpoint history flag differs")
    residual_scale = float(checkpoint.get("residual_scale", float("nan")))
    tolerances = config["evaluation"].get("numerical_tolerances")
    if not isinstance(tolerances, Mapping):
        raise ContractError("frozen numerical tolerances are missing")
    action_order_tolerance = float(
        tolerances.get("action_order_max_abs_difference", float("nan"))
    )
    collapsed_r2_tolerance = float(
        tolerances.get("collapsed_centered_r2_abs", float("nan"))
    )
    if (
        not np.isfinite(action_order_tolerance)
        or not 0.0 <= action_order_tolerance <= 1e-4
        or not np.isfinite(collapsed_r2_tolerance)
        or not 0.0 <= collapsed_r2_tolerance <= 1e-4
    ):
        raise ContractError("frozen numerical tolerance is invalid")

    normal = predict_quartets(
        model,
        data,
        history=expected_history,
        residual_scale=residual_scale,
        batch_size=batch_size,
    )
    reverse = predict_quartets(
        model,
        data,
        history=expected_history,
        residual_scale=residual_scale,
        batch_size=batch_size,
        reverse_call_order=True,
    )
    exact_order_invariance = torch.equal(normal, reverse)
    max_order_difference = float(
        (normal.float() - reverse.float()).abs().max().item()
    )
    if max_order_difference > action_order_tolerance:
        raise ContractError(
            "named MOVE prediction depends on action invocation order"
        )

    target = data.frame_bank[data.targets].float().cpu()
    metric_kwargs = _metric_inputs(data)
    normal_metrics = four_move_metrics(normal, target, **metric_kwargs)

    collapsed_index = int(config["evaluation"]["collapsed_action_index"])
    collapsed_schedule = _action_indices([collapsed_index] * 4)
    collapsed = predict_quartets(
        model,
        data,
        history=expected_history,
        residual_scale=residual_scale,
        batch_size=batch_size,
        branch_action_indices=collapsed_schedule,
    )
    collapsed_metrics = four_move_metrics(collapsed, target, **metric_kwargs)
    collapsed_r2 = float(
        collapsed_metrics["root_macro_centered_four_move_r2"]
    )
    if abs(collapsed_r2) > collapsed_r2_tolerance:
        raise ContractError(
            f"collapsed-token structural baseline is not zero: {collapsed_r2}"
        )

    opposite = predict_quartets(
        model,
        data,
        history=expected_history,
        residual_scale=residual_scale,
        batch_size=batch_size,
        branch_action_indices=_opposite_indices(config),
    )
    opposite_metrics = four_move_metrics(opposite, target, **metric_kwargs)
    oracle_metrics = four_move_metrics(target, target, **metric_kwargs)
    if float(oracle_metrics["root_macro_centered_four_move_r2"]) != 1.0:
        raise ContractError("oracle centered four-MOVE R2 is not one")
    if float(oracle_metrics["strict_nearest_target_accuracy"]) != 1.0:
        raise ContractError("oracle strict nearest-target accuracy is not one")
    if float(oracle_metrics["strict_identity_assignment_rate"]) != 1.0:
        raise ContractError("oracle strict identity assignment is not one")

    evaluation = config["evaluation"]
    primary_roots = np.asarray(
        normal_metrics["centered_four_move_root_values"], dtype=np.float64
    )
    primary = {
        "root_macro_centered_four_move_r2": float(
            normal_metrics["root_macro_centered_four_move_r2"]
        ),
        "ci95": bootstrap_ci(
            primary_roots,
            resamples=int(evaluation["bootstrap_resamples"]),
            seed=int(evaluation["bootstrap_seed"]) + int(seed) % 100,
        ),
        "action_ignored_baseline": 0.0,
    }
    record = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": "confirmation",
        "condition": condition,
        "condition_role": (
            "primary"
            if condition == config["evaluation"]["primary_condition"]
            else "secondary"
        ),
        "history": expected_history,
        "seed": int(seed),
        "checkpoint_path": str(checkpoint_path.relative_to(base.parent)),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "selected_step": int(checkpoint["selected_step"]),
        "residual_scale": residual_scale,
        "root_count": len(data.roots),
        "action_quartet_count": data.size,
        "no_j2b_training": True,
        "primary": primary,
        "normal_metrics": _json_value(normal_metrics),
        "controls": {
            "oracle": _json_value(oracle_metrics),
            "collapsed": _json_value(collapsed_metrics),
            "opposite": _json_value(opposite_metrics),
            "action_order_invariance": {
                "exact_equal": exact_order_invariance,
                "max_abs_difference": max_order_difference,
                "frozen_tolerance": action_order_tolerance,
                "within_frozen_tolerance": True,
            },
            "collapsed_centered_r2_abs_tolerance": collapsed_r2_tolerance,
        },
        "all_outputs_finite": bool(
            torch.isfinite(normal).all()
            and torch.isfinite(collapsed).all()
            and torch.isfinite(opposite).all()
        ),
        "performance_gate": None,
    }
    if not record["all_outputs_finite"]:
        raise ContractError("a scored model output is non-finite")
    return record, primary_roots


def evaluate_all(
    *,
    device: str,
    batch_size: int,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    from .freeze import verify_freeze

    verify_freeze(root)
    verify_dependencies(root, write_snapshot=False)
    verify_evidence(root)
    data = load_confirmation(device=device, base=root, verify_hashes=True)
    config = load_config(root)
    parent = j2a_root(root)

    expected_conditions = tuple(config["models"]["checkpoint_conditions"])
    expected_seeds = tuple(
        int(value) for value in config["models"]["checkpoint_seeds"]
    )
    if set(expected_conditions) != {"query_only", "history"}:
        raise ContractError("J2b must score exactly query_only and history")
    if len(expected_seeds) != 3 or len(set(expected_seeds)) != 3:
        raise ContractError("J2b must score exactly three distinct seeds")

    records: dict[str, Any] = {}
    root_values: dict[str, list[np.ndarray]] = {
        condition: [] for condition in expected_conditions
    }
    for condition in expected_conditions:
        for seed in expected_seeds:
            checkpoint = (
                parent
                / "artifacts/checkpoints"
                / condition
                / f"seed_{seed}.pt"
            )
            key = f"{condition}__{seed}"
            record, values = evaluate_checkpoint(
                checkpoint,
                data,
                condition=condition,
                seed=seed,
                device=device,
                batch_size=batch_size,
                base=root,
            )
            records[key] = record
            root_values[condition].append(values)
            write_json(
                paths(root)["evaluation"]
                / "confirmation"
                / f"{key}.json",
                record,
            )

    condition_summaries: dict[str, Any] = {}
    evaluation = config["evaluation"]
    for condition_index, condition in enumerate(expected_conditions):
        stacked = np.stack(root_values[condition], axis=0)
        if stacked.shape != (3, len(data.roots)):
            raise ContractError("condition root-value matrix shape differs")
        mean_by_root = stacked.mean(axis=0)
        per_seed = {
            str(seed): float(
                records[f"{condition}__{seed}"]["primary"][
                    "root_macro_centered_four_move_r2"
                ]
            )
            for seed in expected_seeds
        }
        condition_summaries[condition] = {
            "role": (
                "primary"
                if condition == config["evaluation"]["primary_condition"]
                else "secondary"
            ),
            "per_seed_root_macro_centered_four_move_r2": per_seed,
            "mean_of_three_seed_root_macro_centered_four_move_r2": float(
                mean_by_root.mean()
            ),
            "ci95_root_bootstrap_of_three_seed_mean": bootstrap_ci(
                mean_by_root,
                resamples=int(evaluation["bootstrap_resamples"]),
                seed=int(evaluation["bootstrap_seed"]) + 1000 + condition_index,
            ),
        }

    summary = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": "confirmation",
        "root_count": len(data.roots),
        "action_quartet_count": data.size,
        "primary_condition": config["evaluation"]["primary_condition"],
        "records": records,
        "condition_summaries": condition_summaries,
        "six_frozen_j2a_checkpoints_scored": len(records) == 6,
        "no_j2b_training": True,
        "j2b_parameter_updates": 0,
        "checkpoint_or_seed_selection": False,
        "performance_gate": None,
    }
    write_json(
        paths(root)["evaluation"] / "confirmation_summary.json",
        summary,
    )
    return summary
