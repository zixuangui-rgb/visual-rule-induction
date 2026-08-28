"""Pre-run scientific design audit with no learned-performance gate."""

from __future__ import annotations

from typing import Any

from switchdoor_stage4.topology import (
    materialize_spec,
    optimal_first_actions,
    robust_remaining_distance,
)
from switchdoor_three_level.model import ACTIONS, Rule, SwitchMapping, WorldState, step

from .config import load_config, scientific_config_sha256
from .contracts import ContractError
from .design import development_jobs
from .population import audit_population, confirmation_registry


def audit_design() -> dict[str, Any]:
    config = load_config()
    population = audit_population()
    exact_cells = 0
    gaps = []
    move_gaps = []
    for root in confirmation_registry():
        for visual_twin in (0, 1):
            _transform, spec = materialize_spec(root, visual_twin)
            for position in (spec.red_switch, spec.blue_switch):
                state = WorldState(agent=position)
                for mapping in SwitchMapping:
                    gold = optimal_first_actions(spec, state, Rule(mapping))
                    if len(gold) != 1:
                        raise ContractError("fresh confirmation cell lacks one exact gold action")
                    scores = []
                    for action in ACTIONS:
                        successor = step(spec, state, action, Rule(mapping))
                        distance = robust_remaining_distance(spec, successor)
                        if distance is None:
                            raise ContractError("fresh exact H1 potential is undefined")
                        scores.append(0.95**distance)
                    ordered = sorted(scores, reverse=True)
                    winners = {
                        action
                        for action, score in zip(ACTIONS, scores, strict=True)
                        if score == ordered[0]
                    }
                    if winners != gold:
                        raise ContractError("fresh exact H1 potential does not reproduce gold")
                    gap = ordered[0] - ordered[1]
                    gaps.append(gap)
                    if next(iter(gold)).value != "INTERACT":
                        move_gaps.append(gap)
                    exact_cells += 1
    if exact_cells != 256 * 8:
        raise ContractError("fresh exact H1 preflight denominator changed")
    jobs = development_jobs()
    return {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "population": population,
        "development_job_count": len(jobs),
        "fresh_exact_h1_decision_cells": exact_cells,
        "fresh_exact_h1_all_unique_gold": True,
        "exact_score_gap": {
            "min": min(gaps),
            "mean": sum(gaps) / len(gaps),
            "max": max(gaps),
        },
        "gold_move_exact_score_gap": {
            "min": min(move_gaps),
            "mean": sum(move_gaps) / len(move_gaps),
            "max": max(move_gaps),
        },
        "recursive_rollout_required_by_registered_population": False,
        "learned_performance_gate_applied": False,
    }


__all__ = ["audit_design"]
