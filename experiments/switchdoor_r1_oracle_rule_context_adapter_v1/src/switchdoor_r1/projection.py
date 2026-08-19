from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .bootstrap import stratified_paired_bootstrap
from .contracts import ContractError
from .scoring import DIRECTIONS, FACTORS

FUNCTIONAL_CONDITIONS = ("null", "correct", "real_next")


def _selected_action(
    scores: Sequence[Any],
    *,
    tie_tolerance: float,
    tie_seed: int,
    identity: str,
) -> int:
    if len(scores) != 5:
        raise ContractError("functional projection requires all five actions")
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (5,) or not np.isfinite(values).all():
        raise ContractError("functional action scores must be finite")
    maximum = float(values.max())
    candidates = [
        index for index, value in enumerate(values) if maximum - float(value) <= tie_tolerance
    ]
    if not candidates:
        raise ContractError("functional action tie set is empty")
    digest = hashlib.sha256(f"{tie_seed}:{identity}".encode()).digest()
    return candidates[int.from_bytes(digest[:8], "big") % len(candidates)]


def reduce_functional_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_root_strata: Mapping[str, str],
    lineages: Sequence[str],
    adapter_seeds: Sequence[int],
    pair_ids_by_root_factor: Mapping[str, Mapping[str, Sequence[str]]],
    tie_tolerance: float,
    tie_seed: int,
) -> list[dict[str, Any]]:
    if tie_tolerance < 0.0 or not math.isfinite(tie_tolerance):
        raise ContractError("functional tie tolerance is invalid")
    if set(pair_ids_by_root_factor) != set(expected_root_strata):
        raise ContractError("functional pair registry does not match the root manifest")
    if any(set(value) != set(FACTORS) for value in pair_ids_by_root_factor.values()):
        raise ContractError("functional pair registry must contain both factors per root")
    expected: set[tuple[Any, ...]] = set()
    for root_id in expected_root_strata:
        for factor in FACTORS:
            for condition in FUNCTIONAL_CONDITIONS:
                for lineage in lineages:
                    for seed in adapter_seeds:
                        for pair_id in pair_ids_by_root_factor[root_id][factor]:
                            for direction in DIRECTIONS:
                                expected.add(
                                    (
                                        root_id,
                                        factor,
                                        condition,
                                        lineage,
                                        seed,
                                        pair_id,
                                        direction,
                                    )
                                )

    seen: set[tuple[Any, ...]] = set()
    pairs: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    for row in rows:
        identity = (
            row.get("root_id"),
            row.get("factor"),
            row.get("condition"),
            row.get("lineage"),
            row.get("adapter_seed"),
            row.get("pair_id"),
            row.get("direction"),
        )
        if identity not in expected:
            raise ContractError(f"unexpected functional row: {identity}")
        if identity in seen:
            raise ContractError(f"duplicate functional row: {identity}")
        seen.add(identity)
        root_id, factor, condition, lineage, seed, pair_id, direction = identity
        if row.get("stratum_id") != expected_root_strata[root_id]:
            raise ContractError(f"functional root {root_id} has the wrong stratum")
        gold = row.get("gold_action")
        if not isinstance(gold, int) or isinstance(gold, bool) or gold not in range(5):
            raise ContractError("functional gold action is invalid")
        status = row.get("status")
        if status == "ok":
            chosen = _selected_action(
                row.get("action_scores", []),
                tie_tolerance=tie_tolerance,
                tie_seed=tie_seed,
                identity="/".join(map(str, identity)),
            )
            if row.get("selected_action") != chosen:
                raise ContractError("saved action differs from registered tie rule")
            correct = float(chosen == gold)
        elif status in {"model_failure", "nonfinite", "timeout", "illegal_output"}:
            correct = 0.0
        else:
            raise ContractError(f"unsupported functional status: {status}")
        key = (root_id, factor, condition, lineage, seed, pair_id)
        pairs[key][str(direction)] = correct

    if seen != expected:
        raise ContractError(
            f"functional row grid differs: got {len(seen)}, expected {len(expected)}"
        )
    by_root: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for key, directional in pairs.items():
        if set(directional) != set(DIRECTIONS):
            raise ContractError(f"functional pair lacks both directions: {key}")
        root_id, factor, condition, _lineage, _seed, _pair_id = key
        by_root[str(root_id)][f"action_joint_{factor}_{condition}"].append(
            float(all(directional[name] for name in DIRECTIONS))
        )

    expected_metrics = {
        f"action_joint_{factor}_{condition}"
        for factor in FACTORS
        for condition in FUNCTIONAL_CONDITIONS
    }
    output: list[dict[str, Any]] = []
    for root_id, stratum in sorted(expected_root_strata.items()):
        values = by_root[root_id]
        if set(values) != expected_metrics:
            raise ContractError(f"functional metrics missing for root {root_id}")
        output.append(
            {
                "root_id": root_id,
                "stratum_id": stratum,
                **{name: float(np.mean(metric)) for name, metric in values.items()},
            }
        )
    return output


def score_functional_table(
    root_rows: Sequence[Mapping[str, Any]],
    *,
    draws: int,
    seed: int,
    quantiles: tuple[float, float],
    stratum_weights: Mapping[str, float] | None,
) -> dict[str, Any]:
    metrics = [
        f"action_joint_{factor}_{condition}"
        for factor in FACTORS
        for condition in FUNCTIONAL_CONDITIONS
    ]
    derived: dict[str, dict[str, str]] = {}
    for factor in FACTORS:
        derived[f"headroom_{factor}"] = {
            "kind": "difference",
            "lhs": f"action_joint_{factor}_real_next",
            "rhs": f"action_joint_{factor}_null",
        }
        derived[f"gain_{factor}"] = {
            "kind": "difference",
            "lhs": f"action_joint_{factor}_correct",
            "rhs": f"action_joint_{factor}_null",
        }
        # Recovery is calculated as gain/headroom.  Nonpositive bootstrap
        # denominators enter the lower tail as invalid rather than disappearing.
        derived[f"recovery_{factor}"] = {
            "kind": "ratio",
            "lhs": f"gain_{factor}",
            "rhs": f"headroom_{factor}",
        }

    # The generic bootstrap derives statistics from base metrics only.  Add
    # gain/headroom as explicit root columns so recovery has a valid operand.
    augmented: list[dict[str, Any]] = []
    for row in root_rows:
        value = dict(row)
        for factor in FACTORS:
            value[f"headroom_{factor}"] = float(
                value[f"action_joint_{factor}_real_next"] - value[f"action_joint_{factor}_null"]
            )
            value[f"gain_{factor}"] = float(
                value[f"action_joint_{factor}_correct"] - value[f"action_joint_{factor}_null"]
            )
        augmented.append(value)
    derived = {
        f"recovery_{factor}": {
            "kind": "ratio",
            "lhs": f"gain_{factor}",
            "rhs": f"headroom_{factor}",
        }
        for factor in FACTORS
    }
    return stratified_paired_bootstrap(
        augmented,
        metric_names=[
            *metrics,
            *(f"headroom_{factor}" for factor in FACTORS),
            *(f"gain_{factor}" for factor in FACTORS),
        ],
        derived_specs=derived,
        stratum_weights=stratum_weights,
        draws=draws,
        seed=seed,
        quantiles=quantiles,
    )


def qualify_functional(
    score: Mapping[str, Any] | None,
    *,
    planner_bound: bool,
    headroom_point_minimum: float,
    recovery_lower: float,
    action_joint_lower: float,
) -> dict[str, Any]:
    if not planner_bound or score is None:
        return {
            "status": "indeterminate_no_compatible_planner",
            "qualified": False,
            "failed_gates": [],
        }
    metrics = score.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ContractError("functional score has no metrics")
    passes: dict[str, bool] = {}
    insufficient: list[str] = []
    for factor in FACTORS:
        headroom = metrics[f"headroom_{factor}"]
        point = headroom.get("estimate")
        ci = headroom.get("ci95")
        capable = (
            isinstance(point, (int, float))
            and not isinstance(point, bool)
            and math.isfinite(float(point))
            and float(point) >= headroom_point_minimum
            and isinstance(ci, list)
            and len(ci) == 2
            and float(ci[0]) > 0.0
        )
        if not capable:
            insufficient.append(factor)
            continue
        gain_ci = metrics[f"gain_{factor}"].get("ci95")
        recovery_ci = metrics[f"recovery_{factor}"].get("ci95")
        action_ci = metrics[f"action_joint_{factor}_correct"].get("ci95")
        passes[f"gain_{factor}"] = isinstance(gain_ci, list) and float(gain_ci[0]) > 0.0
        passes[f"recovery_{factor}"] = (
            isinstance(recovery_ci, list) and float(recovery_ci[0]) > recovery_lower
        )
        passes[f"action_joint_{factor}"] = (
            isinstance(action_ci, list) and float(action_ci[0]) > action_joint_lower
        )
    if insufficient:
        return {
            "status": "indeterminate_insufficient_oracle_headroom",
            "qualified": False,
            "insufficient_factors": insufficient,
            "passes": passes,
        }
    qualified = all(passes.values())
    return {
        "status": "pass" if qualified else "fail",
        "qualified": qualified,
        "passes": passes,
        "failed_gates": sorted(name for name, value in passes.items() if not value),
    }
