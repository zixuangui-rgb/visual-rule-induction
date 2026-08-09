from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from j8_policy import CANONICAL_ACTIONS, ContractError
from j8_policy.common import sha256_file
from j8_policy.config import load_config, validate_config
from j8_policy.controls import audit_control_plans, build_control_plans
from j8_policy.data import (
    audit_data,
    build_root_bundles,
    load_prior_orbits,
    prepare_rollout_scenarios,
    prepare_training_records,
)
from j8_policy.datasets import DecisionRecord, load_registered_decision_records
from j8_policy.domain import ALL_RULES, state_identity, support_history
from j8_policy.soft_prefix import PolicyPrefixSample, policy_user_content

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PACKAGE_ROOT / "config" / "experiment.json"


def test_config_freezes_scale_seeds_and_no_performance_gate() -> None:
    config = load_config(CONFIG)
    assert config["data"]["root_counts"] == {
        "preflight": 16,
        "train": 1024,
        "dev": 128,
        "confirmation": 256,
    }
    assert config["data"]["split_seeds"] == {
        "preflight": 2026081101,
        "train": 2026081102,
        "dev": 2026081103,
        "confirmation": 2026081104,
    }
    assert config["training"]["performance_gate"] is None
    assert config["training"]["paired_training_rng_reset_after_all_arm_specific_loading"] is True
    assert config["evaluation"]["performance_gate"] is None
    registry = config["data"]["prior_semantic_orbit_registry"]
    registry_path = PACKAGE_ROOT / registry["file"]
    assert sha256_file(registry_path) == registry["sha256"]
    assert len(load_prior_orbits(registry_path)) == registry["unique_orbit_count"]


def test_config_rejects_scientific_mutations() -> None:
    config = load_config(CONFIG)
    changed = copy.deepcopy(config)
    changed["training"]["epochs"] = 2
    with pytest.raises(ContractError):
        validate_config(changed)
    changed = copy.deepcopy(config)
    changed["data"]["split_seeds"]["confirmation"] += 1
    with pytest.raises(ContractError):
        validate_config(changed)


def test_builder_has_mapping_probe_and_honest_response_fallback() -> None:
    bundle = build_root_bundles(
        split_counts={"preflight": 1},
        split_seeds={"preflight": 2026081101},
    )[0]
    assert bundle.validation["mapping_critical"]["factor_probe"]["mode"] == (
        "matched_task_state_optimal_action"
    )
    response = bundle.validation["response_critical"]
    assert response["factor_probe"]["mode"] == "matched_initial_state_fallback"
    for edge in response["factor_transfer"]["edges"]:
        assert edge["at_least_one_direction_fails"] is True
        assert not (
            edge["left_gold_plan_under_right_rule_success"]
            and edge["right_gold_plan_under_left_rule_success"]
        )


def test_support_history_uniquely_identifies_all_four_rules() -> None:
    bundle = build_root_bundles(
        split_counts={"preflight": 1},
        split_seeds={"preflight": 2026081101},
    )[0]
    for spec in bundle.specs.values():
        signatures = {
            tuple(
                state_identity(spec, state)
                for state in support_history(spec, rule, bundle.support_switch)
            )
            for rule in ALL_RULES
        }
        assert len(signatures) == 4


def test_complete_mini_data_audit_and_join(mini_data: Path, tmp_path: Path) -> None:
    audit = audit_data(mini_data)
    assert audit["status"] == "pass"
    assert audit["roots"] == 1
    assert audit["public_decisions"] == 16
    assert audit["response_factor_probe_mode"] == "matched_initial_state_fallback"

    records_path = tmp_path / "records.jsonl"
    receipt = prepare_training_records(mini_data, records_path, splits=["preflight"])
    assert receipt["records"] == 16
    records = load_registered_decision_records(
        records_path,
        split="preflight",
        expected_roots=1,
        decisions_per_root=16,
    )
    assert len(records) == 16
    # H1==H2 is meaningful evidence for open_only and must not be rejected.
    assert any(len(set(record.support_frame_ids)) < 3 for record in records)


def test_rollout_scenarios_and_controls_preserve_denominators(
    mini_data: Path, tmp_path: Path
) -> None:
    scenarios_path = tmp_path / "scenarios.jsonl"
    scenario_receipt = prepare_rollout_scenarios(mini_data, "preflight", scenarios_path)
    assert scenario_receipt["scenarios"] == 8
    plans = build_control_plans(mini_data, "preflight")
    assert len(plans) == 48
    assert audit_control_plans(mini_data, "preflight", rows=plans)["status"] == "pass"


def test_public_soft_prefix_hides_ids_labels_and_target() -> None:
    import numpy as np

    frame = np.zeros((49, 768), dtype=np.float32)
    sample = PolicyPrefixSample(
        sample_id="SECRET_SAMPLE",
        system_prompt="Choose one action.",
        task_instruction="Reach the visible goal.",
        support_frames=(frame, frame, frame),
        support_actions=("INTERACT", "INTERACT"),
        query_frames=(frame, frame),
        query_actions=("MOVE_UP",),
        branch_frames={action: frame for action in CANONICAL_ACTIONS},
        target_action="MOVE_DOWN",
    )
    rendered = policy_user_content(sample)
    assert "SECRET_SAMPLE" not in rendered
    assert "MOVE_DOWN" in rendered  # candidate list, never identified as the target
    assert "target" not in rendered.lower()
    assert "C0" not in rendered


def test_decision_record_allows_repeated_ordered_support() -> None:
    record = DecisionRecord.from_mapping(
        {
            "sample_id": "s",
            "root_id": "r",
            "scenario_id": "e",
            "split": "preflight",
            "decision_index": 0,
            "support_frame_ids": ["h0", "h1", "h1"],
            "support_actions": ["INTERACT", "INTERACT"],
            "query_frame_ids": ["q0"],
            "query_actions": [],
            "task_instruction": "Reach the visible goal.",
            "target_action": "MOVE_UP",
        }
    )
    assert record.support_frame_ids == ("h0", "h1", "h1")


def test_public_task_json_has_no_private_labels(mini_data: Path) -> None:
    rows = [
        json.loads(line)
        for line in (mini_data / "tasks" / "preflight.jsonl").read_text().splitlines()
    ]
    serialized = json.dumps(rows, sort_keys=True)
    for forbidden in ("gold_action", "gold_rule_id", "root_id", '"C0"'):
        assert forbidden not in serialized
