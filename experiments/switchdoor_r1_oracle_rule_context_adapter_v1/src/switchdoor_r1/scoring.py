from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .bootstrap import stratified_paired_bootstrap
from .contracts import ContractError
from .rule_api import flip_rule

FACTORS = ("mapping", "response")
CONTROL_ARMS = ("rule_blind_capacity", "shuffled_rule_train")
FORMAL_ARMS = ("correct", *CONTROL_ARMS)
REFERENCE_CONDITIONS = ("null_rule", "actual_history_context", "real_next_ceiling")
DIRECTIONS = ("forward", "reverse")


def _finite(value: Any, *, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def _mean(values: Sequence[float], *, label: str) -> float:
    if not values:
        raise ContractError(f"{label} is empty")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _strict_outcomes(row: Mapping[str, Any], *, rank_tie_epsilon: float) -> tuple[float, float]:
    status = row.get("status")
    if status != "ok":
        if status not in {"model_failure", "nonfinite", "timeout", "illegal_output"}:
            raise ContractError(f"unsupported prediction status: {status}")
        return 0.0, 0.0
    target = _finite(row.get("distance_target"), label="distance_target")
    counterfactual = _finite(
        row.get("distance_counterfactual"),
        label="distance_counterfactual",
    )
    latent = float(target + rank_tie_epsilon < counterfactual)
    effect_status = row.get("effect_status")
    if effect_status != "ok":
        if effect_status not in {
            "model_failure",
            "nonfinite",
            "timeout",
            "illegal_output",
        }:
            raise ContractError(f"unsupported effect status: {effect_status}")
        return latent, 0.0
    decoded = row.get("decoded_effect")
    expected = row.get("target_effect")
    if not isinstance(decoded, str) or not isinstance(expected, str):
        raise ContractError("successful strict row lacks decoded/target effect")
    return latent, float(decoded == expected)


def reduce_strict_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_root_strata: Mapping[str, str],
    lineages: Sequence[str],
    adapter_seeds: Sequence[int],
    pair_ids_by_root_factor: Mapping[str, Mapping[str, Sequence[str]]],
    arms: Sequence[str] = FORMAL_ARMS,
    rank_tie_epsilon: float = 1e-12,
) -> list[dict[str, Any]]:
    """Reduce complete directional rows to one paired metric row per root.

    Missing roots, directions, lineages, seeds, arms or registered pairs are a
    contract failure; model failures remain in the fixed denominator as zeros.
    """

    if not expected_root_strata:
        raise ContractError("strict scoring needs a fixed root manifest")
    if set(pair_ids_by_root_factor) != set(expected_root_strata):
        raise ContractError("strict pair registry does not match the root manifest")
    if any(set(value) != set(FACTORS) for value in pair_ids_by_root_factor.values()):
        raise ContractError("strict pair registry must contain both factors per root")
    if len(set(lineages)) != len(lineages) or not lineages:
        raise ContractError("lineage registry is invalid")
    if len(set(adapter_seeds)) != len(adapter_seeds) or not adapter_seeds:
        raise ContractError("Adapter seed registry is invalid")
    if len(set(arms)) != len(arms) or not arms:
        raise ContractError("arm registry is invalid")
    if rank_tie_epsilon < 0.0 or not math.isfinite(rank_tie_epsilon):
        raise ContractError("rank tie epsilon is invalid")

    grouped: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        root_id = row.get("root_id")
        if root_id not in expected_root_strata:
            raise ContractError(f"unexpected strict root: {root_id}")
        if row.get("stratum_id") != expected_root_strata[root_id]:
            raise ContractError(f"strict root {root_id} has the wrong stratum")
        factor = row.get("factor")
        arm = row.get("arm")
        lineage = row.get("lineage")
        seed = row.get("adapter_seed")
        pair_id = row.get("pair_id")
        direction = row.get("direction")
        if factor not in FACTORS:
            raise ContractError(f"unexpected strict factor: {factor}")
        if arm not in arms:
            raise ContractError(f"unexpected strict arm: {arm}")
        if lineage not in lineages:
            raise ContractError(f"unexpected strict lineage: {lineage}")
        if seed not in adapter_seeds:
            raise ContractError(f"unexpected Adapter seed: {seed}")
        if pair_id not in pair_ids_by_root_factor[str(root_id)][str(factor)]:
            raise ContractError(f"unexpected {factor} pair: {pair_id}")
        if direction not in DIRECTIONS:
            raise ContractError(f"unexpected strict direction: {direction}")
        identity = (root_id, factor, arm, lineage, seed, pair_id, direction)
        if identity in seen:
            raise ContractError(f"duplicate strict row: {identity}")
        seen.add(identity)
        pair_key = (root_id, factor, arm, lineage, seed, pair_id)
        grouped[pair_key][str(direction)] = row

    # Factors may register different pair counts; calculate the exact grid.
    expected_count = (
        len(arms)
        * len(lineages)
        * len(adapter_seeds)
        * sum(
            len(pair_ids_by_root_factor[root_id][factor])
            for root_id in expected_root_strata
            for factor in FACTORS
        )
        * len(DIRECTIONS)
    )
    if len(rows) != expected_count or len(seen) != expected_count:
        raise ContractError(f"strict row grid differs: got {len(rows)}, expected {expected_count}")

    root_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for key, directional in grouped.items():
        if set(directional) != set(DIRECTIONS):
            raise ContractError(f"strict pair lacks both directions: {key}")
        root_id, factor, arm, _lineage, _seed, _pair_id = key
        outcomes = [
            _strict_outcomes(directional[name], rank_tie_epsilon=rank_tie_epsilon)
            for name in DIRECTIONS
        ]
        latent = [value[0] for value in outcomes]
        effect = [value[1] for value in outcomes]
        prefix = f"{factor}_{arm}"
        root_values[str(root_id)][f"S_{prefix}"].append(float(np.mean(latent)))
        root_values[str(root_id)][f"J_{prefix}"].append(float(all(latent)))
        root_values[str(root_id)][f"effect_joint_{prefix}"].append(float(all(effect)))

    result: list[dict[str, Any]] = []
    expected_metrics = {
        f"{name}_{factor}_{arm}"
        for name in ("S", "J", "effect_joint")
        for factor in FACTORS
        for arm in arms
    }
    for root_id, stratum in sorted(expected_root_strata.items()):
        values = root_values.get(root_id, {})
        if set(values) != expected_metrics:
            missing = sorted(expected_metrics - set(values))
            extra = sorted(set(values) - expected_metrics)
            raise ContractError(
                f"strict root metric grid differs for {root_id}; missing={missing}, extra={extra}"
            )
        row: dict[str, Any] = {"root_id": root_id, "stratum_id": stratum}
        for name in sorted(expected_metrics):
            row[name] = _mean(values[name], label=f"{root_id}/{name}")
        result.append(row)
    return result


def reduce_reference_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_root_strata: Mapping[str, str],
    lineages: Sequence[str],
    adapter_seeds: Sequence[int],
    pair_ids_by_root_factor: Mapping[str, Mapping[str, Sequence[str]]],
    rank_tie_epsilon: float = 1e-12,
) -> list[dict[str, Any]]:
    """Reduce fixed null, actual-history and real-next reference conditions."""

    converted: list[dict[str, Any]] = []
    for source in rows:
        condition = source.get("condition")
        if condition not in REFERENCE_CONDITIONS:
            raise ContractError(f"unexpected reference condition: {condition}")
        if "arm" in source:
            raise ContractError("reference row must use condition rather than arm")
        row = dict(source)
        row["arm"] = condition
        converted.append(row)
    return reduce_strict_rows(
        converted,
        expected_root_strata=expected_root_strata,
        lineages=lineages,
        adapter_seeds=adapter_seeds,
        pair_ids_by_root_factor=pair_ids_by_root_factor,
        arms=REFERENCE_CONDITIONS,
        rank_tie_epsilon=rank_tie_epsilon,
    )


def reduce_neutral_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_root_strata: Mapping[str, str],
    lineages: Sequence[str],
    adapter_seeds: Sequence[int],
    context_ids: Sequence[str],
    rule_ids: Sequence[str],
    tau: float,
) -> list[dict[str, Any]]:
    """Reduce neutral rows without averaging errors across rule factors.

    Every registered undirected mapping/response pair is a fixed-denominator
    Bernoulli trial.  Its raw float32 MSE must independently satisfy ``tau``;
    mapping error can therefore never be hidden by a small response error (or
    vice versa).  Pair trials and four-rule effect trials are averaged only
    after they have been formed within each complete root.
    """

    if tau < 0.0 or not math.isfinite(tau):
        raise ContractError("frozen neutral tau must be finite and nonnegative")
    registered_pairs: dict[str, set[tuple[str, str]]] = {}
    registered_rule_ids = set(rule_ids)
    if len(registered_rule_ids) != len(rule_ids) or not registered_rule_ids:
        raise ContractError("neutral rule registry is invalid")
    for factor in FACTORS:
        pairs: set[tuple[str, str]] = set()
        for rule_id in rule_ids:
            flipped = flip_rule(str(rule_id), factor).rule_id
            if flipped not in registered_rule_ids or flipped == rule_id:
                raise ContractError(f"neutral {factor} pair registry is not closed")
            pairs.add(tuple(sorted((str(rule_id), flipped))))
        if len(pairs) * 2 != len(rule_ids):
            raise ContractError(f"neutral {factor} pair registry is not a partition")
        registered_pairs[factor] = pairs
    expected: set[tuple[Any, ...]] = set()
    for root_id in expected_root_strata:
        for lineage in lineages:
            for seed in adapter_seeds:
                for context_id in context_ids:
                    for rule_id in rule_ids:
                        expected.add((root_id, lineage, seed, context_id, rule_id))

    by_root: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    effect_by_context: dict[tuple[str, str, int, str], dict[str, float]] = defaultdict(dict)
    real_effect_by_context: dict[tuple[str, str, int, str], dict[str, float]] = defaultdict(dict)
    pair_endpoints: dict[
        tuple[str, str, int, str, str, str, str],
        dict[str, tuple[str, float | None]],
    ] = defaultdict(dict)
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        root_id = row.get("root_id")
        identity = (
            root_id,
            row.get("lineage"),
            row.get("adapter_seed"),
            row.get("context_id"),
            row.get("rule_id"),
        )
        if identity not in expected:
            raise ContractError(f"unexpected neutral row: {identity}")
        if identity in seen:
            raise ContractError(f"duplicate neutral row: {identity}")
        seen.add(identity)
        if row.get("stratum_id") != expected_root_strata[root_id]:
            raise ContractError(f"neutral root {root_id} has the wrong stratum")
        status = row.get("status")
        allowed = {"ok", "model_failure", "nonfinite", "timeout", "illegal_output"}
        real_effect_status = row.get("real_next_effect_status")
        if real_effect_status not in allowed:
            raise ContractError("neutral real-next effect status is unsupported")
        target = row.get("target_effect")
        if not isinstance(target, str):
            raise ContractError("neutral row lacks target effect")
        real_effect_ok = float(real_effect_status == "ok" and row.get("real_next_effect") == target)
        if status == "ok":
            rule_error = _finite(row.get("rule_error"), label="neutral rule_error")
            null_error = _finite(row.get("null_error"), label="neutral null_error")
            if min(rule_error, null_error) < 0.0:
                raise ContractError("neutral distances must be nonnegative")
            base_ok = float(rule_error <= null_error + tau)
            decoded = row.get("decoded_effect")
            effect_status = row.get("effect_status")
            null_effect_status = row.get("null_effect_status")
            if effect_status not in allowed or null_effect_status not in allowed:
                raise ContractError("neutral effect status is unsupported")
            if effect_status != "ok":
                effect_ok = 0.0
            elif not isinstance(decoded, str):
                raise ContractError("neutral row lacks effect labels")
            else:
                effect_ok = float(decoded == target)
        elif status in {"model_failure", "nonfinite", "timeout", "illegal_output"}:
            base_ok = effect_ok = 0.0
        else:
            raise ContractError(f"unsupported neutral status: {status}")
        by_root[str(root_id)]["neutral_base_preservation"].append(base_ok)
        rule_id = str(row.get("rule_id"))
        for factor in FACTORS:
            expected_flip = flip_rule(rule_id, factor).rule_id
            if row.get(f"{factor}_flip_rule_id") != expected_flip:
                raise ContractError(f"neutral {factor} flip endpoint differs from the registry")
            pair_id = row.get(f"{factor}_pair_id")
            if not isinstance(pair_id, str) or not pair_id:
                raise ContractError(f"neutral {factor} pair lacks a registered ID")
            semantic_pair = tuple(sorted((rule_id, expected_flip)))
            if semantic_pair not in registered_pairs[factor]:
                raise ContractError(f"neutral {factor} pair is not registered")
            expected_pair_id = (
                f"{root_id}|{row.get('context_id')}|{factor}|{semantic_pair[0]}-{semantic_pair[1]}"
            )
            if pair_id != expected_pair_id:
                raise ContractError(f"neutral {factor} pair ID differs from the registry")
            distance_value = row.get(f"{factor}_pair_distance")
            if status == "ok":
                distance: float | None = _finite(
                    distance_value,
                    label=f"neutral {factor}_pair_distance",
                )
                if distance < 0.0:
                    raise ContractError("neutral pair distances must be nonnegative")
            else:
                if distance_value is not None:
                    raise ContractError("failed neutral row must not expose a pair distance")
                distance = None
            pair_key = (
                str(root_id),
                str(row.get("lineage")),
                int(row.get("adapter_seed")),
                str(row.get("context_id")),
                factor,
                semantic_pair[0],
                semantic_pair[1],
            )
            endpoints = pair_endpoints[pair_key]
            if rule_id in endpoints:
                raise ContractError(f"duplicate neutral pair endpoint: {pair_key}/{rule_id}")
            endpoints[rule_id] = (pair_id, distance)
        effect_key = (
            str(root_id),
            str(row.get("lineage")),
            int(row.get("adapter_seed")),
            str(row.get("context_id")),
        )
        effect_by_context[effect_key][str(row.get("rule_id"))] = effect_ok
        real_effect_by_context[effect_key][str(row.get("rule_id"))] = real_effect_ok

    if seen != expected:
        raise ContractError(f"neutral row grid differs: got {len(seen)}, expected {len(expected)}")
    expected_pair_keys = {
        (root_id, str(lineage), int(seed), str(context_id), factor, pair[0], pair[1])
        for root_id in expected_root_strata
        for lineage in lineages
        for seed in adapter_seeds
        for context_id in context_ids
        for factor in FACTORS
        for pair in registered_pairs[factor]
    }
    if set(pair_endpoints) != expected_pair_keys:
        raise ContractError(
            f"neutral pair grid differs: got {len(pair_endpoints)}, "
            f"expected {len(expected_pair_keys)}"
        )
    for pair_key, endpoints in pair_endpoints.items():
        root_id, _lineage, _seed, _context, _factor, left, right = pair_key
        if set(endpoints) != {left, right}:
            raise ContractError(f"neutral pair lacks both registered endpoints: {pair_key}")
        if len({endpoints[left][0], endpoints[right][0]}) != 1:
            raise ContractError(f"neutral pair endpoints disagree on pair ID: {pair_key}")
        by_root[root_id]["neutral_pair_invariance"].append(
            float(
                endpoints[left][1] is not None
                and endpoints[right][1] is not None
                and endpoints[left][1] <= tau
                and endpoints[right][1] <= tau
            )
        )
    for (root_id, _lineage, _seed, _context), values in effect_by_context.items():
        if set(values) != set(rule_ids):
            raise ContractError("neutral joint-effect context lacks all registered rules")
        by_root[root_id]["neutral_effect_preservation"].append(
            float(all(values[rule_id] == 1.0 for rule_id in rule_ids))
        )
        real_values = real_effect_by_context[(root_id, _lineage, _seed, _context)]
        if set(real_values) != set(rule_ids):
            raise ContractError("neutral real-next context lacks all registered rules")
        by_root[root_id]["neutral_real_next_effect_preservation"].append(
            float(all(real_values[rule_id] == 1.0 for rule_id in rule_ids))
        )
    output: list[dict[str, Any]] = []
    for root_id, stratum in sorted(expected_root_strata.items()):
        values = by_root[root_id]
        if set(values) != {
            "neutral_base_preservation",
            "neutral_pair_invariance",
            "neutral_effect_preservation",
            "neutral_real_next_effect_preservation",
        }:
            raise ContractError(f"neutral metrics missing for root {root_id}")
        output.append(
            {
                "root_id": root_id,
                "stratum_id": stratum,
                **{
                    name: _mean(metric, label=f"{root_id}/{name}")
                    for name, metric in values.items()
                },
            }
        )
    return output


def merge_root_tables(*tables: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not tables:
        raise ContractError("no root tables to merge")
    merged: dict[str, dict[str, Any]] = {}
    for table in tables:
        table_ids: set[str] = set()
        for source in table:
            root_id = source.get("root_id")
            stratum = source.get("stratum_id")
            if not isinstance(root_id, str) or not isinstance(stratum, str):
                raise ContractError("root table identity is invalid")
            if root_id in table_ids:
                raise ContractError(f"duplicate root in a table: {root_id}")
            table_ids.add(root_id)
            destination = merged.setdefault(root_id, {"root_id": root_id, "stratum_id": stratum})
            if destination["stratum_id"] != stratum:
                raise ContractError(f"root stratum differs across tables: {root_id}")
            overlap = (set(destination) & set(source)) - {"root_id", "stratum_id"}
            if overlap:
                raise ContractError(
                    f"root metrics overlap across tables: {root_id}/{sorted(overlap)}"
                )
            destination.update(
                {
                    key: value
                    for key, value in source.items()
                    if key not in {"root_id", "stratum_id"}
                }
            )
        if table_ids != set(merged):
            raise ContractError("root tables do not have identical fixed denominators")
    return [merged[root_id] for root_id in sorted(merged)]


def score_root_table(
    root_rows: Sequence[Mapping[str, Any]],
    *,
    draws: int,
    seed: int,
    quantiles: tuple[float, float],
    stratum_weights: Mapping[str, float] | None,
) -> dict[str, Any]:
    if not root_rows:
        raise ContractError("cannot score an empty root table")
    identity = {"root_id", "stratum_id"}
    original_metrics = sorted(set(root_rows[0]) - identity)
    if any(set(row) != identity | set(original_metrics) for row in root_rows):
        raise ContractError("root metric columns differ")
    augmented: list[dict[str, Any]] = [dict(row) for row in root_rows]
    for factor in FACTORS:
        null_name = f"S_{factor}_null_rule"
        history_name = f"S_{factor}_actual_history_context"
        correct_name = f"S_{factor}_correct"
        if all(name in original_metrics for name in (null_name, history_name, correct_name)):
            for row in augmented:
                row[f"history_headroom_{factor}"] = float(row[history_name] - row[null_name])
                row[f"adapter_gain_over_null_{factor}"] = float(row[correct_name] - row[null_name])
    metric_names = sorted(set(augmented[0]) - identity)
    derived: dict[str, dict[str, str]] = {}
    for factor in FACTORS:
        for control in CONTROL_ARMS:
            derived[f"delta_S_{factor}_correct_minus_{control}"] = {
                "kind": "difference",
                "lhs": f"S_{factor}_correct",
                "rhs": f"S_{factor}_{control}",
            }
        if f"history_headroom_{factor}" in metric_names:
            derived[f"history_recovery_{factor}"] = {
                "kind": "ratio",
                "lhs": f"adapter_gain_over_null_{factor}",
                "rhs": f"history_headroom_{factor}",
            }
    return stratified_paired_bootstrap(
        augmented,
        metric_names=metric_names,
        derived_specs=derived,
        stratum_weights=stratum_weights,
        draws=draws,
        seed=seed,
        quantiles=quantiles,
    )


def _ci(metric: Mapping[str, Any]) -> tuple[float, float]:
    value = metric.get("ci95")
    if not isinstance(value, list) or len(value) != 2:
        raise ContractError("required qualification CI is unavailable")
    lo = _finite(value[0], label="CI lower")
    hi = _finite(value[1], label="CI upper")
    if lo > hi:
        raise ContractError("qualification CI is reversed")
    return lo, hi


def qualify_dynamics(
    score: Mapping[str, Any],
    *,
    core_validity: Mapping[str, bool],
    equivalence_interval: tuple[float, float],
    correct_lower: float,
    gain_lower: float,
    neutral_lower: float,
    lineage_positive: Mapping[str, Mapping[str, bool]],
    seed_positive: Mapping[str, Mapping[str, bool]],
    minimum_positive_seeds: int,
) -> dict[str, Any]:
    metrics = score.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ContractError("score has no metric mapping")
    if not core_validity or not all(value is True for value in core_validity.values()):
        return {
            "status": "invalid",
            "qualified": False,
            "failed_gates": [name for name, value in core_validity.items() if value is not True],
        }

    passes: dict[str, bool] = {}
    eq_lo, eq_hi = equivalence_interval
    for factor in FACTORS:
        for control in CONTROL_ARMS:
            name = f"S_{factor}_{control}"
            lo, hi = _ci(metrics[name])
            passes[f"{name}_equivalent_to_chance"] = lo >= eq_lo and hi <= eq_hi
        for name in ("S", "J"):
            metric_name = f"{name}_{factor}_correct"
            passes[f"{metric_name}_lower"] = _ci(metrics[metric_name])[0] > correct_lower
        for control in CONTROL_ARMS:
            metric_name = f"delta_S_{factor}_correct_minus_{control}"
            passes[f"{metric_name}_lower"] = _ci(metrics[metric_name])[0] > gain_lower
    for name in (
        "neutral_base_preservation",
        "neutral_pair_invariance",
    ):
        passes[f"{name}_lower"] = _ci(metrics[name])[0] > neutral_lower

    lineage_ok = set(lineage_positive) != set() and all(
        set(values) == set(FACTORS) and all(values.values()) for values in lineage_positive.values()
    )
    seed_count = sum(
        set(values) == set(FACTORS) and all(values.values()) for values in seed_positive.values()
    )
    passes["all_lineages_positive_both_factors"] = lineage_ok
    passes["minimum_seeds_positive_both_factors"] = seed_count >= minimum_positive_seeds

    control_names = [name for name in passes if "equivalent_to_chance" in name]
    if not all(passes[name] for name in control_names):
        status = "negative_control_non_equivalence"
    else:
        signal_present = all(
            _ci(metrics[f"{name}_{factor}_correct"])[0] > 0.5
            for factor in FACTORS
            for name in ("S", "J")
        )
        if not signal_present:
            status = "no_reliable_rule_signal"
        elif all(passes.values()):
            status = "dynamics_adapter_qualified"
        else:
            status = "rule_signal_present_but_not_qualified"
    return {
        "status": status,
        "qualified": status == "dynamics_adapter_qualified",
        "passes": passes,
        "failed_gates": sorted(name for name, value in passes.items() if not value),
        "positive_seed_count": seed_count,
    }


def qualify_effect_readout(
    score: Mapping[str, Any],
    *,
    core_validity: Mapping[str, bool],
    real_next_lower: float,
    correct_lower: float,
    neutral_lower: float,
) -> dict[str, Any]:
    metrics = score.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ContractError("score has no metric mapping")
    if not core_validity or not all(value is True for value in core_validity.values()):
        return {
            "status": "invalid_core",
            "qualified": False,
            "failed_gates": [name for name, value in core_validity.items() if value is not True],
        }
    incapable = [
        factor
        for factor in FACTORS
        if _ci(metrics[f"effect_joint_{factor}_real_next_ceiling"])[0] <= real_next_lower
    ]
    if _ci(metrics["neutral_real_next_effect_preservation"])[0] <= real_next_lower:
        incapable.append("neutral")
    if incapable:
        return {
            "status": "indeterminate_real_next_readout_not_qualified",
            "qualified": False,
            "incapable_factors": incapable,
        }
    passes = {
        **{
            f"effect_joint_{factor}_correct": (
                _ci(metrics[f"effect_joint_{factor}_correct"])[0] > correct_lower
            )
            for factor in FACTORS
        },
        "neutral_effect_preservation": (
            _ci(metrics["neutral_effect_preservation"])[0] > neutral_lower
        ),
    }
    qualified = all(passes.values())
    return {
        "status": "pass" if qualified else "fail",
        "qualified": qualified,
        "passes": passes,
        "failed_gates": sorted(name for name, value in passes.items() if not value),
    }
