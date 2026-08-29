from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from switchdoor_c.binding import tree_sha256 as protocol_c_tree_sha256

from switchdoor_stage5.config import ARMS, load_config, scientific_config_sha256
from switchdoor_stage5.contracts import tree_sha256
from switchdoor_stage5.design import build_formal_schedule, schedule_manifest
from switchdoor_stage5.population import formal_registry


def test_config_is_one_frozen_machine_fact_source() -> None:
    config = load_config()
    assert config["protocol_status"] == "FROZEN_DESIGN_NO_FORMAL_RESULT"
    assert config["machine_fact_source"] == "config/experiment.json"
    assert config["design"]["trained_modules"] == []
    assert config["design"]["probe_selection_uses_jepa"] is False
    assert config["design"]["recursive_latent_rollout"] is False
    assert len(config["history"]["templates"]) == 16
    assert len(config["jepa"]["stacks"]) == 6
    assert config["fixed_denominator"]["formal_acquisition_rows"] == 384
    assert config["fixed_denominator"]["formal_unique_reader_calls"] == 768
    assert config["fixed_denominator"]["formal_decision_rows"] == 3072
    assert (
        config["analysis"]["independent_jepa_replay"]["scientific_gate"]
        == "action_route_rule_status_cost_exact"
    )
    assert (
        config["analysis"]["independent_jepa_replay"]["finite_action_score_drift"]
        == "diagnostic_only_no_tolerance_gate"
    )
    assert scientific_config_sha256() == scientific_config_sha256()


def test_schedule_is_paired_unique_and_arm_order_balanced() -> None:
    blocks = build_formal_schedule(formal_registry())
    assert len(blocks) == 64 * 2 * 6
    assert len({block.block_id for block in blocks}) == len(blocks)
    assert all(set(block.arm_order) == set(ARMS) for block in blocks)
    by_stack_position: dict[str, Counter[tuple[int, str]]] = defaultdict(Counter)
    for block in blocks:
        for position, arm in enumerate(block.arm_order):
            by_stack_position[block.stack_id][(position, arm)] += 1
    for counts in by_stack_position.values():
        assert set(counts.values()) == {32}
        assert len(counts) == 16
    manifest = schedule_manifest(formal_registry())
    assert manifest["block_count"] == 768
    assert manifest["decision_row_count"] == 3072
    assert manifest["seeds_are_repeated_measurements_not_independent_n"] is True


def test_reader_adapter_tree_hash_is_protocol_c_compatible(tmp_path: Path) -> None:
    (tmp_path / "adapter.json").write_text("{}\n", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "weights.bin").write_bytes(b"frozen")
    assert tree_sha256(tmp_path) == protocol_c_tree_sha256(tmp_path)
