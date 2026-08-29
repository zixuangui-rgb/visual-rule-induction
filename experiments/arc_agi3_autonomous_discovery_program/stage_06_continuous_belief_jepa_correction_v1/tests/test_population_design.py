from __future__ import annotations

from collections import Counter, defaultdict

from switchdoor_stage3.config import load_config as load_stage3_config
from switchdoor_stage5.config import load_config as load_stage5_config
from switchdoor_three_level.layouts import TRANSFORMS

from switchdoor_stage6.config import load_config
from switchdoor_stage6.design import (
    ARMS,
    MAPPINGS,
    audit_design,
    build_formal_schedule,
    expected_block_keys,
    expected_trajectory_keys,
    registered_primary_lineages,
    schedule_manifest,
)
from switchdoor_stage6.population import (
    RULES,
    audit_population,
    build_stage6_registry,
    materialize_stage6_root,
    population_semantic_sha256,
    prior_assignment,
    root_manifest_rows,
    selected_source_positions,
    stage6_transforms,
)


def test_frozen_first_64_fresh_pair_selector() -> None:
    config = load_config()
    positions = selected_source_positions()
    assert positions == tuple(config["population"]["selected_source_candidate_positions"])
    assert len(positions) == 64
    assert positions[0] == 418
    assert positions[-1] == 562
    assert len(set(positions)) == 64
    assert all(position >= 418 for position in positions)


def test_composite_roots_are_unique_and_keep_the_stage3_diagnostic() -> None:
    roots = build_stage6_registry()
    diagnostic = tuple(load_stage3_config()["population"]["diagnostic_canonical_rows"])
    assert len(roots) == 64
    assert len({root.root_id for root in roots}) == 64
    assert len({root.source_root_id for root in roots}) == 64
    assert len({root.execution_pair_id for root in roots}) == 64
    assert all(root.canonical.split == "stage6_formal" for root in roots)
    assert all(root.canonical.levels[0].rows == diagnostic for root in roots)
    assert all(
        tuple(level.level_id for level in root.canonical.levels) == ("L1", "L2", "L3")
        for root in roots
    )
    assert all(
        tuple(level.spec.grid_size for level in materialize_stage6_root(root).levels) == (7, 7, 11)
        for root in roots
    )
    audit = audit_population()
    assert audit["historical_execution_pair_overlap"] == 0
    assert audit["learned_score_used_for_selection"] is False
    assert audit["population_semantic_sha256"] == population_semantic_sha256()
    assert audit["task_semantics"] == {
        "mapping_twin_initial_public_observation_checks": 192,
        "mapping_twin_initial_public_observation_equal": True,
        "solvable_execution_mapping_cells": 256,
        "all_execution_mapping_cells_solvable": True,
        "diagnostic_bypass_probe_checks": 64,
        "diagnostic_bypass_and_probe_valid": True,
    }


def test_d4_and_prior_strata_are_exactly_balanced() -> None:
    roots = build_stage6_registry()
    assert Counter(root.prior_stratum for root in roots) == Counter({"uniform": 32, "skew": 32})
    for level_index in range(3):
        assert Counter(stage6_transforms(root)[level_index] for root in roots) == Counter(
            {transform: 8 for transform in TRANSFORMS}
        )
    assert all(len(set(stage6_transforms(root))) >= 1 for root in roots)


def test_prior_weights_and_registered_top_are_lineage_balanced() -> None:
    roots = build_stage6_registry()
    for lineage in registered_primary_lineages():
        assignments = [prior_assignment(root, lineage.lineage_id) for root in roots]
        assert Counter(value.top_rule for value in assignments) == Counter(
            {"SAME_COLOR": 32, "CROSS_COLOR": 32}
        )
        for root, value in zip(roots, assignments, strict=True):
            assert value.reader_seed == lineage.reader_seed
            assert value.map_rule == value.top_rule
            assert set(value.weights_dict()) == set(RULES)
            if root.prior_stratum == "uniform":
                assert value.weights_dict() == {
                    "SAME_COLOR": "1/2",
                    "CROSS_COLOR": "1/2",
                }
            else:
                assert value.weights_dict()[value.top_rule] == "2/3"
                other = "CROSS_COLOR" if value.top_rule == "SAME_COLOR" else "SAME_COLOR"
                assert value.weights_dict()[other] == "1/3"


def test_root_manifest_has_only_registered_closed_fields() -> None:
    rows = root_manifest_rows()
    expected_fields = {
        "root_id",
        "source_candidate_position",
        "source_root_id",
        "execution_pair_id",
        "prior_stratum",
        "transforms",
    }
    assert len(rows) == 64
    assert all(set(row) == expected_fields for row in rows)
    assert len({row["root_id"] for row in rows}) == 64
    assert all(len(row["transforms"]) == 3 for row in rows)


def test_primary_lineages_are_exactly_the_stage5_primary_order_stacks() -> None:
    stage5 = load_stage5_config()
    primary_order_seed = stage5["jepa"]["bridge_primary_order_seed"]
    expected = {
        (row["stack_id"], row["reader_seed"])
        for row in stage5["jepa"]["stacks"]
        if row["order_seed"] == primary_order_seed
    }
    observed = {
        (lineage.lineage_id, lineage.reader_seed) for lineage in registered_primary_lineages()
    }
    assert observed == expected
    assert len(observed) == 3
    assert {lineage.reader_seed for lineage in registered_primary_lineages()} == {0, 1, 2}


def test_schedule_is_complete_paired_and_four_by_four_balanced() -> None:
    blocks = build_formal_schedule()
    assert len(blocks) == 64 * 2 * 3 == 384
    assert len({block.block_id for block in blocks}) == 384
    assert {block.block_index for block in blocks} == set(range(384))
    assert {
        (block.root_id, block.mapping, block.lineage_id) for block in blocks
    } == expected_block_keys()
    assert len(expected_trajectory_keys(blocks)) == 1536
    assert all(set(block.arm_order) == set(ARMS) and len(block.arm_order) == 4 for block in blocks)

    by_lineage: dict[str, Counter[tuple[str, int]]] = defaultdict(Counter)
    for block in blocks:
        for position, arm in enumerate(block.arm_order):
            by_lineage[block.lineage_id][(arm, position)] += 1
    assert set(by_lineage) == {lineage.lineage_id for lineage in registered_primary_lineages()}
    for counts in by_lineage.values():
        assert len(counts) == 16
        assert set(counts.values()) == {32}


def test_mapping_twins_share_prior_assignment() -> None:
    blocks = build_formal_schedule()
    by_key: dict[tuple[str, str], dict[str, object]] = defaultdict(dict)
    for block in blocks:
        key = (block.root_id, block.lineage_id)
        by_key[key][block.mapping] = (
            block.prior_stratum,
            block.prior_top_rule,
            block.prior_weights,
        )
    assert len(by_key) == 64 * 3
    assert all(set(twins) == set(MAPPINGS) for twins in by_key.values())
    assert all(twins[MAPPINGS[0]] == twins[MAPPINGS[1]] for twins in by_key.values())


def test_schedule_manifest_and_audits_are_deterministic() -> None:
    first = schedule_manifest()
    second = schedule_manifest()
    assert first == second
    assert first["block_count"] == 384
    assert first["trajectory_row_count"] == 1536
    assert first["mapping_twins_and_lineages_are_repeated_measurements_not_independent_n"] is True
    assert len(first["schedule_sha256"]) == 64
    assert audit_design()["status"] == "STAGE6_DESIGN_VALID"
    assert audit_population()["status"] == "STAGE6_POPULATION_VALID"
