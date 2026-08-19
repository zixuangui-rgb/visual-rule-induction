from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .contracts import ContractError


def _finite(value: Any, *, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{label} must be numeric") from exc
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def _weights(strata: Sequence[str], registered: Mapping[str, float] | None) -> dict[str, float]:
    names = sorted(set(strata))
    if not names:
        raise ContractError("bootstrap requires at least one stratum")
    if registered is None:
        return {name: 1.0 / len(names) for name in names}
    if set(registered) != set(names):
        raise ContractError("registered stratum weights do not match the data")
    values = {name: _finite(registered[name], label=f"stratum weight {name}") for name in names}
    if any(value <= 0.0 for value in values.values()):
        raise ContractError("stratum weights must be positive")
    total = sum(values.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ContractError("stratum weights must sum to one")
    return values


def _aggregate(
    rows_by_stratum: Mapping[str, Sequence[Mapping[str, Any]]],
    weights: Mapping[str, float],
    metric_names: Sequence[str],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for metric in metric_names:
        value = 0.0
        for stratum, rows in rows_by_stratum.items():
            if not rows:
                raise ContractError(f"empty bootstrap stratum: {stratum}")
            values = [_finite(row.get(metric), label=f"{metric} in {stratum}") for row in rows]
            value += float(weights[stratum]) * float(np.mean(values))
        result[metric] = value
    return result


def _derived(
    base: Mapping[str, float], specs: Mapping[str, Mapping[str, Any]]
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for name, spec in specs.items():
        kind = spec.get("kind")
        lhs = spec.get("lhs")
        rhs = spec.get("rhs")
        if not isinstance(lhs, str) or not isinstance(rhs, str):
            raise ContractError(f"derived statistic {name} has invalid operands")
        if lhs not in base or rhs not in base:
            raise ContractError(f"derived statistic {name} references a missing metric")
        if kind == "difference":
            result[name] = base[lhs] - base[rhs]
        elif kind == "ratio":
            denominator = base[rhs]
            result[name] = None if denominator <= 0.0 else base[lhs] / denominator
        else:
            raise ContractError(f"unsupported derived statistic kind: {kind}")
    return result


def stratified_paired_bootstrap(
    root_rows: Sequence[Mapping[str, Any]],
    *,
    metric_names: Sequence[str],
    derived_specs: Mapping[str, Mapping[str, Any]] | None = None,
    stratum_weights: Mapping[str, float] | None = None,
    draws: int,
    seed: int,
    quantiles: tuple[float, float] = (0.025, 0.975),
) -> dict[str, Any]:
    """Bootstrap complete root rows while preserving all paired conditions.

    Technical repeats, Adapter seeds, Predictor lineages and event rows must be
    reduced into one row per independent root before calling this function.
    Every metric shares the same root draw.  Resampling is performed inside the
    registered public strata and then recombined with fixed weights.
    """

    if draws < 1:
        raise ContractError("bootstrap draws must be positive")
    if not (0.0 < quantiles[0] < quantiles[1] < 1.0):
        raise ContractError("bootstrap quantiles are invalid")
    if not metric_names or len(set(metric_names)) != len(metric_names):
        raise ContractError("bootstrap metric names must be unique and nonempty")
    if not root_rows:
        raise ContractError("bootstrap requires root rows")

    by_stratum: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    root_ids: set[str] = set()
    for row in root_rows:
        root_id = row.get("root_id")
        stratum = row.get("stratum_id")
        if not isinstance(root_id, str) or not root_id:
            raise ContractError("root row has no root_id")
        if root_id in root_ids:
            raise ContractError(f"duplicate root row: {root_id}")
        root_ids.add(root_id)
        if not isinstance(stratum, str) or not stratum:
            raise ContractError(f"root {root_id} has no stratum_id")
        for metric in metric_names:
            _finite(row.get(metric), label=f"{metric} for root {root_id}")
        by_stratum[stratum].append(row)

    fixed_weights = _weights(list(by_stratum), stratum_weights)
    base_point = _aggregate(by_stratum, fixed_weights, metric_names)
    specs = dict(derived_specs or {})
    point: dict[str, float | None] = dict(base_point)
    point.update(_derived(base_point, specs))

    rng = np.random.default_rng(int(seed))
    samples: dict[str, list[float]] = {name: [] for name in [*metric_names, *specs]}
    invalid_ratio_draws = {name: 0 for name in specs}
    strata = sorted(by_stratum)
    for _ in range(draws):
        sampled: dict[str, list[Mapping[str, Any]]] = {}
        for stratum in strata:
            rows = by_stratum[stratum]
            indices = rng.integers(0, len(rows), size=len(rows))
            sampled[stratum] = [rows[int(index)] for index in indices]
        base_draw = _aggregate(sampled, fixed_weights, metric_names)
        for name, value in base_draw.items():
            samples[name].append(value)
        derived_draw = _derived(base_draw, specs)
        for name, value in derived_draw.items():
            if value is None:
                invalid_ratio_draws[name] += 1
                samples[name].append(float("-inf"))
            else:
                samples[name].append(value)

    output: dict[str, Any] = {}
    for name, values in samples.items():
        array = np.asarray(values, dtype=np.float64)
        lo, hi = np.quantile(array, quantiles, method="linear")
        ci: list[float] | None
        if not math.isfinite(float(lo)) or not math.isfinite(float(hi)):
            ci = None
        else:
            ci = [float(lo), float(hi)]
        output[name] = {
            "estimate": point[name],
            "ci95": ci,
            "root_units": len(root_rows),
            "bootstrap_draws": draws,
            "invalid_denominator_draws": invalid_ratio_draws.get(name, 0),
        }
    return {
        "metrics": output,
        "stratum_root_counts": {name: len(by_stratum[name]) for name in strata},
        "stratum_weights": fixed_weights,
        "bootstrap_seed": int(seed),
        "quantiles": list(quantiles),
        "method": "stratified_paired_percentile_root_bootstrap",
    }
