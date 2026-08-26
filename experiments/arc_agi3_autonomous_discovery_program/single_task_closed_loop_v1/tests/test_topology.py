from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from switchdoor_three_level.config import load_config
from switchdoor_three_level.layouts import TRANSFORMS, transform_rows
from switchdoor_three_level.model import Color, Rule, SwitchMapping, initial_state
from switchdoor_three_level.render import render_rgb
from switchdoor_three_level.solver import first_effective_switch, first_opened_door, shortest_plan

from switchdoor_ab.topology import (
    CONFIRMATION_D4_SEED,
    LEVEL_IDS,
    PROTOCOL_ID,
    SPLIT_ASSIGNMENT_SEED,
    SPLIT_SIZES,
    TOPOLOGY_GENERATION_SEED,
    TOTAL_ROOTS,
    TopologyError,
    audit_level,
    audit_registry,
    build_registry,
    canonical_root_id,
    canonicalize_level_rows,
    confirmation_transforms,
    get_root,
    materialize_root,
    materialize_twins,
    registry,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def test_topology_registry_matches_the_machine_contract() -> None:
    contract = json.loads((PACKAGE_ROOT / "config" / "experiment.json").read_text(encoding="utf-8"))
    shared = contract["shared_scientific_contract"]
    assert PROTOCOL_ID == shared["environment_protocol_id"]
    assert dict(SPLIT_SIZES) == shared["split_roots"]
    assert TOPOLOGY_GENERATION_SEED == shared["randomization"]["topology_generation_seed"]
    assert SPLIT_ASSIGNMENT_SEED == shared["randomization"]["split_assignment_seed"]
    assert CONFIRMATION_D4_SEED == shared["randomization"]["confirmation_d4_seed"]


def test_registry_is_deterministic_and_has_exact_split_denominators() -> None:
    roots = build_registry()
    assert len(roots) == TOTAL_ROOTS == 288
    assert Counter(root.split for root in roots) == dict(SPLIT_SIZES)
    assert tuple(root.root_id for root in roots) == tuple(
        root.root_id for split, _size in SPLIT_SIZES for root in registry(split)
    )
    assert len({root.root_id for root in roots}) == TOTAL_ROOTS
    assert get_root(roots[17].root_id) == roots[17]


def test_every_level_has_true_canonical_topology_variation() -> None:
    roots = build_registry()
    sibling_config = load_config()
    sibling_canonical = {
        level["level_id"]: canonicalize_level_rows(level["template"])
        for level in sibling_config["levels"]
    }
    unique = {
        level_id: {
            root.levels[index].rows
            for root in roots
            for index, candidate_id in enumerate(LEVEL_IDS)
            if candidate_id == level_id
        }
        for level_id in LEVEL_IDS
    }
    assert all(len(unique[level_id]) >= 12 for level_id in LEVEL_IDS)
    assert all(sibling_canonical[level_id] not in unique[level_id] for level_id in LEVEL_IDS)


def test_mapping_twins_share_exact_initial_specs_and_rgb() -> None:
    config = load_config()
    root = registry("confirmation")[9]
    same, cross = materialize_twins(root, d4_seed=41)

    assert same.mapping is SwitchMapping.SAME_COLOR
    assert cross.mapping is SwitchMapping.CROSS_COLOR
    assert same.root is cross.root
    for same_level, cross_level in zip(same.root.levels, cross.root.levels, strict=True):
        assert same_level.spec == cross_level.spec
        same_rgb = render_rgb(same_level.spec, initial_state(same_level.spec), config["render"])
        cross_rgb = render_rgb(cross_level.spec, initial_state(cross_level.spec), config["render"])
        assert same_rgb == cross_rgb


def test_all_registered_topologies_meet_oracle_pairing_contracts() -> None:
    report = audit_registry()
    assert report == {
        "protocol_id": "switchdoor-three-level-canonical-topology-v2",
        "status": "TOPOLOGY_REGISTRY_VALID",
        "total_roots": 288,
        "split_counts": {"train": 128, "development": 32, "confirmation": 128},
        "unique_canonical_roots": 288,
        "unique_level_topologies": {"L1": 24, "L2": 16, "L3": 32},
        "unique_reachable_topologies": {"L1": 19, "L2": 14, "L3": 32},
        "confirmation_d4_per_transform_per_level": 16,
        "paired_headroom_roots": 288,
        "minimum_model_free_normalized_headroom": pytest.approx(0.2170138888888889),
        "l1_registered_policy_cells": 576,
        "orbit_members_audited": 0,
        "mapping_twins_per_root": 2,
    }

    for root in build_registry():
        for level in root.levels:
            plans = {
                mapping: shortest_plan(
                    level.spec,
                    Rule(mapping),
                    required_first_switch=Color.RED if level.level_id == "L1" else None,
                )
                for mapping in SwitchMapping
            }
            assert all(plan is not None for plan in plans.values())
            same_plan = plans[SwitchMapping.SAME_COLOR]
            cross_plan = plans[SwitchMapping.CROSS_COLOR]
            assert same_plan is not None and cross_plan is not None
            assert len(same_plan) == len(cross_plan)
            if level.level_id == "L1":
                assert (
                    first_effective_switch(level.spec, Rule(SwitchMapping.SAME_COLOR), same_plan)
                    is Color.RED
                )
                assert (
                    first_effective_switch(level.spec, Rule(SwitchMapping.CROSS_COLOR), cross_plan)
                    is Color.RED
                )
                assert (
                    first_opened_door(level.spec, Rule(SwitchMapping.SAME_COLOR), same_plan)
                    is Color.RED
                )
                assert (
                    first_opened_door(level.spec, Rule(SwitchMapping.CROSS_COLOR), cross_plan)
                    is Color.BLUE
                )
            else:
                assert (
                    first_effective_switch(level.spec, Rule(SwitchMapping.SAME_COLOR), same_plan)
                    is Color.RED
                )
                assert (
                    first_effective_switch(level.spec, Rule(SwitchMapping.CROSS_COLOR), cross_plan)
                    is Color.BLUE
                )
                assert (
                    first_opened_door(level.spec, Rule(SwitchMapping.SAME_COLOR), same_plan)
                    is Color.RED
                )
                assert (
                    first_opened_door(level.spec, Rule(SwitchMapping.CROSS_COLOR), cross_plan)
                    is Color.RED
                )


def test_canonical_root_identity_contains_every_independent_d4_orbit() -> None:
    split_ids = {split: {root.root_id for root in registry(split)} for split, _size in SPLIT_SIZES}
    assert split_ids["train"].isdisjoint(split_ids["development"])
    assert split_ids["train"].isdisjoint(split_ids["confirmation"])
    assert split_ids["development"].isdisjoint(split_ids["confirmation"])

    for root_index, root in enumerate(build_registry()):
        transformed_rows = tuple(
            tuple(transform_rows(level.rows, TRANSFORMS[(root_index + level_index) % 8]))
            for level_index, level in enumerate(root.levels)
        )
        assert canonical_root_id(transformed_rows) == root.root_id
        for level in root.levels:
            for transform in TRANSFORMS:
                assert canonicalize_level_rows(transform_rows(level.rows, transform)) == level.rows


def test_materialization_is_seeded_and_stays_in_the_registered_orbit() -> None:
    root = registry("development")[0]
    left = materialize_root(root, d4_seed=808)
    right = materialize_root(root.root_id, d4_seed=808)
    assert left == right
    assert canonical_root_id(tuple(level.rows for level in left.levels)) == root.root_id
    assert left.transforms == right.transforms

    with pytest.raises(TopologyError, match="not both"):
        materialize_root(root, transforms=("identity",) * 3, d4_seed=2)
    with pytest.raises(TopologyError, match="three registered"):
        materialize_root(root, transforms=("identity", "identity", "not-d4"))


def test_confirmation_d4_assignment_is_frozen_and_exactly_balanced() -> None:
    roots = registry("confirmation")
    triples = [confirmation_transforms(root) for root in roots]
    for level_index in range(3):
        counts = Counter(triple[level_index] for triple in triples)
        assert counts == Counter({transform: 16 for transform in TRANSFORMS})
    with pytest.raises(TopologyError, match="confirmation root"):
        confirmation_transforms(registry("train")[0])


def test_invalid_topology_and_registry_queries_fail_clearly() -> None:
    broken = (
        "#######",
        "#..G..#",
        "#R###B#",
        "#######",
        "#..r..#",
        "#..A.b#",
        "#######",
    )
    with pytest.raises(TopologyError, match="unsolvable"):
        audit_level("L1", broken)
    with pytest.raises(TopologyError, match="unknown split"):
        registry("test")
    with pytest.raises(TopologyError, match="unknown canonical root_id"):
        get_root("topology_v2_missing")
