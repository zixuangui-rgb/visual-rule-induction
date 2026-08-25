"""Root-level statistics shared by the model-free assay and confirmation scorer."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def factor_cell_key(value: Mapping[str, Any]) -> tuple[str, str, str]:
    """Return the registered 36-cell blocking key."""

    return (
        str(value["topology"]),
        str(value["probe_cost_direction"]),
        str(value["button_position"]),
    )


def stratified_root_bootstrap(
    root_values: Sequence[tuple[tuple[str, str, str], float]],
    *,
    replicates: int,
    seed: int,
    confidence_level: float,
) -> dict[str, float | int]:
    """Bootstrap complete roots within the registered factor-cell blocks.

    ``root_values`` must contain exactly one scalar per independent root. Repeated
    histories, interventions, reader seeds and primitive steps must be reduced
    before this function is called.
    """

    if not root_values:
        raise ValueError("root bootstrap requires at least one independent root")
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for cell, raw in root_values:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("root bootstrap received a non-finite value")
        grouped[cell].append(value)
    if not grouped:
        raise ValueError("root bootstrap contains no factor cells")
    sizes = {len(values) for values in grouped.values()}
    if len(sizes) != 1:
        raise ValueError("factor-cell root counts are not exactly balanced")
    roots_per_cell = next(iter(sizes))
    if roots_per_cell <= 0:
        raise ValueError("a factor cell contains no independent roots")

    ordered = [np.asarray(grouped[cell], dtype=np.float64) for cell in sorted(grouped)]
    flat = np.concatenate(ordered)
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(replicates), dtype=np.float64)
    for index in range(int(replicates)):
        cell_means = []
        for values in ordered:
            sampled = rng.integers(0, values.size, size=values.size)
            cell_means.append(float(values[sampled].mean()))
        draws[index] = float(np.mean(cell_means))
    alpha = (1.0 - float(confidence_level)) / 2.0
    return {
        "estimate": float(np.mean([values.mean() for values in ordered])),
        "ci_lower": float(np.quantile(draws, alpha)),
        "ci_upper": float(np.quantile(draws, 1.0 - alpha)),
        "root_sd": float(flat.std(ddof=1)) if flat.size > 1 else 0.0,
        "independent_roots": int(flat.size),
        "factor_cells": len(ordered),
        "roots_per_factor_cell": int(roots_per_cell),
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
        "confidence_level": float(confidence_level),
    }


def gate_at_least(
    summary: Mapping[str, Any],
    *,
    point_min: float,
    ci_lower_min: float,
    strict_ci: bool = False,
) -> bool:
    point = float(summary["estimate"])
    lower = float(summary["ci_lower"])
    return point >= float(point_min) and (
        lower > float(ci_lower_min) if strict_ci else lower >= float(ci_lower_min)
    )


__all__ = ["factor_cell_key", "gate_at_least", "stratified_root_bootstrap"]
