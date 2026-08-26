"""Small root-first statistics helpers; frames, mappings, and seeds are not n."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .contracts import ContractError


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if total <= 0 or not 0 <= successes <= total:
        raise ContractError("invalid Wilson interval counts")
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def root_first_paired_bootstrap(
    root_differences: Mapping[str, float],
    *,
    draws: int = 10_000,
    seed: int = 20260826,
) -> dict[str, Any]:
    """Bootstrap independent roots after all within-root averaging is complete."""

    if not root_differences or draws < 100:
        raise ContractError("root bootstrap needs non-empty roots and at least 100 draws")
    roots = sorted(root_differences)
    values = [float(root_differences[root]) for root in roots]
    if any(not math.isfinite(value) for value in values):
        raise ContractError("root differences must be finite")
    rng = random.Random(seed)
    samples = sorted(
        sum(values[rng.randrange(len(values))] for _ in values) / len(values) for _ in range(draws)
    )

    def quantile(probability: float) -> float:
        position = probability * (draws - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return samples[lower]
        weight = position - lower
        return samples[lower] * (1 - weight) + samples[upper] * weight

    return {
        "independent_roots_n": len(roots),
        "mean_paired_difference": sum(values) / len(values),
        "ci95": [quantile(0.025), quantile(0.975)],
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def finite_function_census(
    observations_by_seed_signature: Mapping[str, Mapping[str, Sequence[bool]]],
) -> dict[str, Any]:
    """Score each model-visible function input once; repeats cannot enlarge n.

    A signature passes only when every registered technical repeat passes.  This
    retains timeouts/format failures without pretending that duplicate prompts
    are independent samples.
    """

    if not observations_by_seed_signature:
        raise ContractError("finite function census needs registered model seeds")
    reference_signatures: set[str] | None = None
    per_seed: dict[str, Any] = {}
    for seed in sorted(observations_by_seed_signature):
        by_signature = observations_by_seed_signature[seed]
        signatures = set(by_signature)
        if not signatures or any(
            not isinstance(signature, str) or not signature for signature in signatures
        ):
            raise ContractError("finite function census has an invalid signature")
        if reference_signatures is None:
            reference_signatures = signatures
        elif signatures != reference_signatures:
            raise ContractError("finite function census signatures differ across model seeds")
        exact = 0
        raw_observations = 0
        nonunanimous: list[str] = []
        for signature in sorted(signatures):
            values = by_signature[signature]
            if not values or any(not isinstance(value, bool) for value in values):
                raise ContractError("finite function census observations must be booleans")
            raw_observations += len(values)
            exact += all(values)
            if len(set(values)) > 1:
                nonunanimous.append(signature)
        total = len(signatures)
        per_seed[seed] = {
            "exact_signatures": exact,
            "registered_signatures": total,
            "exact_rate": exact / total,
            "raw_technical_repeats": raw_observations,
            "nonunanimous_signatures": nonunanimous,
        }
    assert reference_signatures is not None
    rates = [row["exact_rate"] for row in per_seed.values()]
    return {
        "scope": "finite_train_seen_prompt_functional_fit_not_held_out_generalization",
        "unique_model_visible_signatures": len(reference_signatures),
        "registered_model_seeds": len(per_seed),
        "per_model_seed": per_seed,
        "mean_exact_rate_over_registered_model_seeds": sum(rates) / len(rates),
        "sampling_interval": None,
    }


def deterministic_query_census(observations: Mapping[str, bool]) -> dict[str, Any]:
    """Report an exact finite deterministic-query census without an interval."""

    if not observations or any(
        not isinstance(query, str) or not query or not isinstance(value, bool)
        for query, value in observations.items()
    ):
        raise ContractError("deterministic query census is empty or malformed")
    exact = sum(observations.values())
    total = len(observations)
    return {
        "scope": "finite_registered_deterministic_query_census",
        "exact_queries": exact,
        "registered_queries": total,
        "exact_rate": exact / total,
        "sampling_interval": None,
    }


def full_vs_reset_root_differences(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Average mappings and model seeds inside root, then subtract Full from Reset."""

    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    observed_design: dict[str, set[tuple[str, int]]] = defaultdict(set)
    for row in rows:
        try:
            root = str(row["root_id"])
            arm = str(row["arm"])
            mapping = str(row["mapping"])
            seed = int(row["model_seed"])
            cost = float(row["primary_cost_l2_l3"])
        except (KeyError, TypeError, ValueError) as error:
            raise ContractError("malformed Experiment A result row") from error
        if arm not in {"full_carry", "level_reset"}:
            continue
        if not math.isfinite(cost):
            raise ContractError("result cost must be finite")
        cell = (root, arm)
        replicate = (mapping, seed)
        if replicate in observed_design[f"{root}:{arm}"]:
            raise ContractError("duplicate root/arm/mapping/seed result")
        observed_design[f"{root}:{arm}"].add(replicate)
        cells[cell].append(cost)
    roots = sorted({root for root, _arm in cells})
    differences: dict[str, float] = {}
    for root in roots:
        full_key = (root, "full_carry")
        reset_key = (root, "level_reset")
        if full_key not in cells or reset_key not in cells:
            raise ContractError(f"root {root} lacks a paired Full/Reset arm")
        if observed_design[f"{root}:full_carry"] != observed_design[f"{root}:level_reset"]:
            raise ContractError(f"root {root} has mismatched within-root replicates")
        full = sum(cells[full_key]) / len(cells[full_key])
        reset = sum(cells[reset_key]) / len(cells[reset_key])
        differences[root] = reset - full
    if not differences:
        raise ContractError("no Full/Reset pairs found")
    return differences
