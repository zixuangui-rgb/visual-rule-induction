"""Pre-score scientific-contract audit with no learned-model performance gate."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

from switchdoor_three_level.model import ACTIONS, Rule, SwitchMapping, WorldState, step

from .config import SPLITS, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_json_bytes
from .data import build_causal_cube, root_record, transition_semantic_record
from .topology import (
    materialize_spec,
    optimal_first_actions,
    registry,
    robust_remaining_distance,
)


def audit_design(*, full_cubes: bool) -> dict[str, Any]:
    config = load_config()
    roots = registry()
    root_counts = Counter(root.split for root in roots)
    level_counts = Counter((root.split, root.level_id) for root in roots)
    for split in SPLITS:
        if root_counts[split] != int(config["population"]["root_counts"][split]):
            raise ContractError(f"{split} root denominator changed")
        for level in ("L1", "L2", "L3"):
            if level_counts[(split, level)] != int(
                config["population"]["level_counts"][split][level]
            ):
                raise ContractError(f"{split}/{level} allocation changed")
    exact_cells = 0
    gamma = float(config["value"]["gamma"])
    for root in registry("confirmation"):
        for visual_twin in (0, 1):
            _transform, spec = materialize_spec(root, visual_twin)
            for position in (spec.red_switch, spec.blue_switch):
                state = WorldState(agent=position)
                for mapping in SwitchMapping:
                    gold = optimal_first_actions(spec, state, Rule(mapping))
                    if len(gold) != 1:
                        raise ContractError("confirmation decision does not have one gold action")
                    scores = []
                    for action in ACTIONS:
                        candidate = step(spec, state, action, Rule(mapping))
                        distance = robust_remaining_distance(spec, candidate)
                        if distance is None:
                            raise ContractError("robust potential is undefined in a decision cell")
                        scores.append(gamma**distance)
                    maximum = max(scores)
                    winners = {
                        action for action, score in zip(ACTIONS, scores, strict=True) if score == maximum
                    }
                    if winners != gold:
                        raise ContractError("exact robust-potential ranking changed the gold action")
                    exact_cells += 1
    if exact_cells != 128 * 2 * 2 * 2:
        raise ContractError("exact decision preflight denominator changed")
    cube_rows = 0
    manifest_digests_checked = False
    if full_cubes:
        root_hashes = {split: hashlib.sha256() for split in SPLITS}
        transition_hashes = {split: hashlib.sha256() for split in SPLITS}
        for root in roots:
            root_hashes[root.split].update(canonical_json_bytes(root_record(root)) + b"\n")
            cube = build_causal_cube(root)
            cube_rows += len(cube)
            for transition in cube:
                transition_hashes[root.split].update(
                    canonical_json_bytes(transition_semantic_record(transition.record)) + b"\n"
                )
        if cube_rows != sum(config["fixed_denominator"]["transition_rows"].values()):
            raise ContractError("full causal-cube denominator changed")
        for split in SPLITS:
            registered = config["population"]["registered_manifest_sha256"][split]
            if (
                root_hashes[split].hexdigest() != registered["root"]
                or transition_hashes[split].hexdigest()
                != registered["transition_semantic"]
            ):
                raise ContractError(f"{split} preregistered manifest identity changed")
        manifest_digests_checked = True
    return {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "roots": len(roots),
        "root_counts": dict(root_counts),
        "exact_robust_potential_decision_cells": exact_cells,
        "full_cubes_checked": full_cubes,
        "causal_cube_rows_checked": cube_rows,
        "registered_manifest_digests_checked": manifest_digests_checked,
        "performance_gate_applied": False,
    }


__all__ = ["audit_design"]
