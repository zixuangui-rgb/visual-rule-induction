from __future__ import annotations

from collections import Counter

from switchdoor_ab.topology import LEVEL_IDS, canonical_root_id
from switchdoor_ab.topology import registry as source_registry
from switchdoor_three_level.layouts import TRANSFORMS
from switchdoor_three_level.model import SwitchMapping

from switchdoor_c.config import load_config
from switchdoor_c.topology import (
    ARMS,
    audit_protocol_c_topology,
    build_protocol_c_registry,
    build_run_schedule,
    candidate_position,
    materialize_protocol_c_root,
    protocol_c_transforms,
    run_schedule_sha256,
)


def test_frozen_candidate_slice_is_fresh_canonical_and_d4_balanced() -> None:
    config = load_config()
    population = config["population"]
    roots = build_protocol_c_registry()
    source_ids = {root.root_id for root in source_registry()}

    assert build_protocol_c_registry() == roots
    assert len(roots) == population["confirmation_canonical_roots"] == 64
    assert len({root.root_id for root in roots}) == 64
    assert source_ids.isdisjoint(root.root_id for root in roots)
    assert {root.split for root in roots} == {population["split_label"]}
    assert [candidate_position(root) for root in roots] == list(range(288, 352))
    assert all(
        canonical_root_id(tuple(level.rows for level in root.levels)) == root.root_id
        for root in roots
    )

    expected = Counter({transform: 8 for transform in TRANSFORMS})
    for level_index, _level_id in enumerate(LEVEL_IDS):
        assert Counter(protocol_c_transforms(root)[level_index] for root in roots) == expected
    assert all(materialize_protocol_c_root(root).root_id == root.root_id for root in roots)


def test_model_free_audit_and_blocked_arm_schedule_close_the_frozen_design() -> None:
    config = load_config()
    population = config["population"]
    denominator = config["fixed_denominator"]
    blocks = build_run_schedule()

    assert build_run_schedule() == blocks
    assert len(blocks) == denominator["registered_acquisition_receipts"] == 384
    assert [block.block_index for block in blocks] == list(range(1, 385))
    assert len({block.block_id for block in blocks}) == 384
    assert len({(block.root_id, block.mapping, block.model_seed) for block in blocks}) == 384
    assert all(set(block.arm_order) == set(ARMS) for block in blocks)
    assert sum(len(block.arm_order) for block in blocks) == 768
    assert run_schedule_sha256(blocks) == run_schedule_sha256()
    assert [block.model_seed for block in blocks] == [0] * 128 + [1] * 128 + [2] * 128
    for seed in population["model_seeds"]:
        assert Counter(
            block.arm_order[0] for block in blocks if block.model_seed == seed
        ) == Counter({"full_carry": 64, "level_reset": 64})

    root_counts = Counter(block.root_id for block in blocks)
    assert set(root_counts.values()) == {6}
    for root_id in root_counts:
        cells = {(block.mapping, block.model_seed) for block in blocks if block.root_id == root_id}
        assert cells == {
            (mapping, seed) for mapping in SwitchMapping for seed in population["model_seeds"]
        }

    report = audit_protocol_c_topology()
    assert report["status"] == "PROTOCOL_C_TOPOLOGY_VALID"
    assert report["candidate_positions"] == [288, 352]
    assert report["confirmation_roots"] == 64
    assert report["unique_canonical_roots"] == 64
    assert report["overlap_with_source_roots"] == 0
    assert report["audited_materialized_levels"] == 64 * 3
    assert report["twin_initial_rgb_cells"] == 64 * 3
    assert report["paired_headroom_roots"] == 64
    assert report["minimum_model_free_normalized_headroom"] > 0
    assert report["run_blocks"] == 384
    assert report["trajectory_rows"] == 768
    assert report["run_schedule_sha256"] == run_schedule_sha256()
    for counts in report["d4_per_transform_per_level"].values():
        assert counts == {transform: 8 for transform in sorted(TRANSFORMS)}
