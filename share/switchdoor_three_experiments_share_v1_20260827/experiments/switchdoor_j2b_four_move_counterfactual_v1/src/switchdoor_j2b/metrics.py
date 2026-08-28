from __future__ import annotations

from itertools import permutations
from typing import Any, Sequence

import numpy as np
import torch

from .common import ContractError
from .data import MOVE_ACTIONS


IDENTITY_PERMUTATION = tuple(range(4))
ALL_PERMUTATIONS = tuple(permutations(range(4)))


def _as_root_ids(root_ids: Sequence[object] | np.ndarray | None, size: int) -> np.ndarray:
    if root_ids is None:
        return np.asarray([f"row_{index:06d}" for index in range(size)])
    values = np.asarray(root_ids)
    if values.ndim != 1 or len(values) != size:
        raise ContractError("root_ids must contain one value per action quartet")
    return values.astype(str)


def _groups(root_ids: np.ndarray) -> dict[str, np.ndarray]:
    result: dict[str, list[int]] = {}
    for index, root_id in enumerate(root_ids.tolist()):
        result.setdefault(str(root_id), []).append(index)
    return {
        root_id: np.asarray(indices, dtype=np.int64)
        for root_id, indices in sorted(result.items())
    }


def _root_r2(
    numerator: np.ndarray,
    denominator: np.ndarray,
    groups: dict[str, np.ndarray],
    *,
    mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    if numerator.shape != denominator.shape or numerator.ndim != 1:
        raise ContractError("R2 numerator/denominator shape differs")
    values: list[float] = []
    for root_id, original in groups.items():
        rows = original if mask is None else original[mask[original]]
        if not len(rows):
            if mask is not None:
                continue
            raise ContractError(f"empty root metric group: {root_id}")
        total = float(denominator[rows].sum())
        if not np.isfinite(total) or total <= 0.0:
            raise ContractError(f"non-positive metric denominator: {root_id}")
        error = float(numerator[rows].sum())
        if not np.isfinite(error):
            raise ContractError(f"non-finite metric numerator: {root_id}")
        values.append(1.0 - error / total)
    vector = np.asarray(values, dtype=np.float64)
    if not len(vector) or not np.isfinite(vector).all():
        raise ContractError("root metric produced no finite values")
    return float(vector.mean()), vector


def _root_rate(
    values: np.ndarray,
    groups: dict[str, np.ndarray],
    *,
    mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    if values.ndim < 1:
        raise ContractError("rate input must have a row dimension")
    result: list[float] = []
    for original in groups.values():
        rows = original if mask is None else original[mask[original]]
        if not len(rows):
            if mask is not None:
                continue
            raise ContractError("empty root rate group")
        result.append(float(values[rows].mean()))
    vector = np.asarray(result, dtype=np.float64)
    if not len(vector) or not np.isfinite(vector).all():
        raise ContractError("root rate produced no finite values")
    return float(vector.mean()), vector


def _validate_quartets(
    predicted: torch.Tensor,
    target: torch.Tensor,
    current: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if predicted.shape != target.shape:
        raise ContractError("predicted/target quartet shape differs")
    if predicted.ndim < 3 or predicted.shape[1] != 4 or predicted.shape[0] <= 0:
        raise ContractError("four-MOVE tensors must have shape [N,4,...]")
    if not torch.isfinite(predicted).all() or not torch.isfinite(target).all():
        raise ContractError("four-MOVE tensors contain non-finite values")
    current_value: torch.Tensor | None = None
    if current is not None:
        expected = (predicted.shape[0], *predicted.shape[2:])
        if tuple(current.shape) != expected:
            raise ContractError("current tensor shape differs from action quartets")
        if not torch.isfinite(current).all():
            raise ContractError("current tensor contains non-finite values")
        current_value = current.detach().float().cpu()
    return (
        predicted.detach().float().cpu(),
        target.detach().float().cpu(),
        current_value,
    )


def _pairwise_costs(predicted: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """Squared latent costs [row, predicted_action, target_action].

    The calculation is deliberately branch-by-branch. It avoids constructing a
    potentially large [N,4,4,...] temporary for real 49x768 latents.
    """

    size = int(predicted.shape[0])
    costs = np.empty((size, 4, 4), dtype=np.float64)
    for predicted_action in range(4):
        for target_action in range(4):
            difference = (
                predicted[:, predicted_action] - target[:, target_action]
            )
            costs[:, predicted_action, target_action] = (
                difference.square().flatten(1).sum(1).double().numpy()
            )
    if not np.isfinite(costs).all():
        raise ContractError("nearest-target cost matrix is non-finite")
    return costs


def _strict_correspondence(costs: np.ndarray) -> dict[str, Any]:
    size = int(costs.shape[0])
    if costs.shape != (size, 4, 4):
        raise ContractError("cost matrix must have shape [N,4,4]")

    minima = costs.min(axis=2, keepdims=True)
    is_minimum = costs == minima
    unique = is_minimum.sum(axis=2) == 1
    chosen = costs.argmin(axis=2)
    own = np.arange(4, dtype=np.int64)[None, :]
    strict_correct = unique & (chosen == own)

    confusion = np.zeros((4, 4), dtype=np.int64)
    for predicted_action in range(4):
        for target_action in range(4):
            confusion[predicted_action, target_action] = int(
                (
                    unique[:, predicted_action]
                    & (chosen[:, predicted_action] == target_action)
                ).sum()
            )

    totals = np.empty((size, len(ALL_PERMUTATIONS)), dtype=np.float64)
    for permutation_index, permutation in enumerate(ALL_PERMUTATIONS):
        selected = np.stack(
            [
                costs[:, predicted_action, permutation[predicted_action]]
                for predicted_action in range(4)
            ],
            axis=1,
        )
        # Sorting makes a theoretical tie remain bitwise tied even when the
        # four addends arrive in a different permutation order.
        totals[:, permutation_index] = np.sort(selected, axis=1).sum(axis=1)
    identity_index = ALL_PERMUTATIONS.index(IDENTITY_PERMUTATION)
    identity_cost = totals[:, identity_index]
    alternatives = np.delete(totals, identity_index, axis=1)
    identity_strict = identity_cost < alternatives.min(axis=1)
    identity_tied_for_best = (
        (identity_cost == totals.min(axis=1))
        & ((totals == identity_cost[:, None]).sum(axis=1) > 1)
    )

    return {
        "strict_correct": strict_correct,
        "unique_nearest": unique,
        "chosen": chosen,
        "confusion": confusion,
        "identity_strict": identity_strict,
        "identity_tied_for_best": identity_tied_for_best,
    }


def four_move_metrics(
    predicted: torch.Tensor,
    target: torch.Tensor,
    root_ids: Sequence[object] | np.ndarray | None = None,
    *,
    current: torch.Tensor | None = None,
    directions: Sequence[object] | np.ndarray | None = None,
    rule_ids: Sequence[object] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Score a same-current four-MOVE counterfactual.

    Action axis order is the frozen ``MOVE_ACTIONS`` order. Root IDs define the
    independent macro-averaging unit; if omitted, each row is treated as one
    independent root, which is convenient for unit tests.
    """

    prediction, truth, current_value = _validate_quartets(
        predicted, target, current
    )
    size = int(prediction.shape[0])
    roots = _as_root_ids(root_ids, size)
    groups = _groups(roots)

    predicted_centered = prediction - prediction.mean(dim=1, keepdim=True)
    target_centered = truth - truth.mean(dim=1, keepdim=True)
    centered_error_by_action = (
        (predicted_centered - target_centered)
        .square()
        .flatten(start_dim=2)
        .sum(2)
        .numpy()
    )
    centered_energy_by_action = (
        target_centered.square().flatten(start_dim=2).sum(2).numpy()
    )
    centered_error = centered_error_by_action.sum(axis=1)
    centered_energy = centered_energy_by_action.sum(axis=1)
    centered_score, centered_roots = _root_r2(
        centered_error, centered_energy, groups
    )

    correspondence = _strict_correspondence(
        _pairwise_costs(prediction, truth)
    )
    nearest = correspondence["strict_correct"]
    identity = correspondence["identity_strict"]
    nearest_root_macro, nearest_roots = _root_rate(nearest, groups)
    identity_root_macro, identity_roots = _root_rate(identity, groups)

    result: dict[str, Any] = {
        "root_macro_centered_four_move_r2": centered_score,
        "centered_four_move_root_values": centered_roots,
        "strict_nearest_target_accuracy": float(nearest.mean()),
        "strict_nearest_target_root_macro": nearest_root_macro,
        "strict_nearest_target_root_values": nearest_roots,
        "strict_nearest_target_tie_invalid_count": int(
            (~correspondence["unique_nearest"]).sum()
        ),
        "strict_nearest_target_confusion_counts": correspondence[
            "confusion"
        ].tolist(),
        "strict_identity_assignment_rate": float(identity.mean()),
        "strict_identity_assignment_root_macro": identity_root_macro,
        "strict_identity_assignment_root_values": identity_roots,
        "strict_identity_assignment_tie_invalid_count": int(
            correspondence["identity_tied_for_best"].sum()
        ),
        "root_count": len(groups),
        "action_quartet_count": size,
    }

    absolute_error = (
        (prediction - truth).square().flatten(start_dim=2).sum(2).numpy()
    )
    absolute_copy_energy: np.ndarray | None = None
    if current_value is not None:
        absolute_copy_energy = (
            (current_value[:, None] - truth)
            .square()
            .flatten(start_dim=2)
            .sum(2)
            .numpy()
        )
        absolute_score, absolute_roots = _root_r2(
            absolute_error.sum(axis=1),
            absolute_copy_energy.sum(axis=1),
            groups,
        )
        result["root_macro_absolute_copy_relative_r2"] = absolute_score
        result["absolute_copy_relative_root_values"] = absolute_roots

    action_strata: dict[str, Any] = {}
    for action_index, action_name in enumerate(MOVE_ACTIONS):
        action_score, _ = _root_r2(
            centered_error_by_action[:, action_index],
            centered_energy_by_action[:, action_index],
            groups,
        )
        nearest_values = nearest[:, action_index]
        nearest_macro, _ = _root_rate(nearest_values, groups)
        record: dict[str, Any] = {
            "root_macro_centered_effect_r2": action_score,
            "strict_nearest_target_accuracy": float(nearest_values.mean()),
            "strict_nearest_target_root_macro": nearest_macro,
        }
        if absolute_copy_energy is not None:
            copy_score, _ = _root_r2(
                absolute_error[:, action_index],
                absolute_copy_energy[:, action_index],
                groups,
            )
            record["root_macro_absolute_copy_relative_r2"] = copy_score
        action_strata[action_name] = record

    def categorical_strata(
        values: Sequence[object] | np.ndarray | None,
        label: str,
    ) -> dict[str, Any]:
        if values is None:
            return {}
        array = np.asarray(values).astype(str)
        if array.ndim != 1 or len(array) != size:
            raise ContractError(f"{label} must contain one value per quartet")
        records: dict[str, Any] = {}
        for value in sorted(set(array.tolist())):
            mask = array == value
            score, _ = _root_r2(
                centered_error, centered_energy, groups, mask=mask
            )
            nearest_macro, _ = _root_rate(nearest, groups, mask=mask)
            assignment_macro, _ = _root_rate(identity, groups, mask=mask)
            record = {
                "rows": int(mask.sum()),
                "roots": int(len(set(roots[mask].tolist()))),
                "root_macro_centered_four_move_r2": score,
                "strict_nearest_target_accuracy": float(nearest[mask].mean()),
                "strict_nearest_target_root_macro": nearest_macro,
                "strict_identity_assignment_rate": float(identity[mask].mean()),
                "strict_identity_assignment_root_macro": assignment_macro,
            }
            if absolute_copy_energy is not None:
                absolute_score, _ = _root_r2(
                    absolute_error.sum(axis=1),
                    absolute_copy_energy.sum(axis=1),
                    groups,
                    mask=mask,
                )
                record[
                    "root_macro_absolute_copy_relative_r2"
                ] = absolute_score
            records[value] = record
        return records

    result["strata"] = {
        "action": action_strata,
        "direction": categorical_strata(directions, "directions"),
        "rule": categorical_strata(rule_ids, "rule_ids"),
    }
    return result


# A descriptive alias used by the protocol and tests.
centered_four_move_metrics = four_move_metrics


def bootstrap_ci(
    values: np.ndarray | Sequence[float],
    *,
    resamples: int,
    seed: int,
) -> list[float]:
    vector = np.asarray(values, dtype=np.float64)
    if (
        vector.ndim != 1
        or not len(vector)
        or not np.isfinite(vector).all()
        or resamples <= 0
    ):
        raise ContractError("bootstrap requires a finite root vector and budget")
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, len(vector), size=(int(resamples), len(vector)))
    means = vector[sampled].mean(axis=1)
    return [
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    ]
