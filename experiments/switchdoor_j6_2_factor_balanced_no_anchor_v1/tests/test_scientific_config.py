from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from j62_factor_balanced.config import ConfigError, load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "experiment.json"


def _performance_gates(value: Any) -> list[Any]:
    result: list[Any] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "performance_gate":
                result.append(item)
            result.extend(_performance_gates(item))
    elif isinstance(value, list):
        for item in value:
            result.extend(_performance_gates(item))
    return result


def test_config_freezes_the_j62_scientific_contract_without_a_gate() -> None:
    config = load_config(CONFIG)
    assert config["data"]["root_counts"] == {
        "train": 2048,
        "dev": 256,
        "confirmation": 512,
    }
    assert config["data"]["rule_episode_counts"] == {
        "train": 8192,
        "dev": 1024,
        "confirmation": 2048,
    }
    assert sum(
        item["roots"] for item in config["data"]["confirmation_strata"].values()
    ) == 512
    assert config["data"]["required_prior_protocol_ids"]
    assert config["data"]["state_prealignment"]["sampling_unit"] == (
        "unique_root_frame_observation"
    )
    assert "minimum_unique_occurrences_required" not in config["data"][
        "state_prealignment"
    ]
    assert config["encoder"]["latent_shape"] == [49, 768]
    assert config["projector"]["soft_tokens_per_frame"] == 16
    assert config["projector"]["state_head"] is None
    stage_b = config["training"]["stage_b_rule_sft"]
    assert stage_b["candidate_epochs"] == [1, 3, 5]
    assert stage_b["trajectory_horizon_epochs"] == 5
    assert stage_b["state_head"] is None
    assert stage_b["state_loss"] is None
    assert stage_b["state_anchor"] is None
    arms = config["training"]["development_arms"]
    assert {
        (arm["state_prealignment"], arm["recipe"]) for arm in arms.values()
    } == {
        (False, "projector_only"),
        (False, "projector_plus_lora"),
        (True, "projector_only"),
        (True, "projector_plus_lora"),
    }
    assert all(arm["selection_eligible"] for arm in arms.values())
    assert len(config["training"]["final_training"]["training_seeds"]) == 3
    gates = _performance_gates(config)
    assert gates and all(value is None for value in gates)


def test_config_rejects_scientifically_different_candidate_schedule() -> None:
    config = deepcopy(load_config(CONFIG))
    config["training"]["stage_b_rule_sft"]["candidate_epochs"] = [1, 2, 3, 4, 5]
    with pytest.raises(ConfigError, match="Stage B"):
        validate_config(config)


def test_prompts_keep_private_state_out_of_rule_input() -> None:
    rule = (ROOT / "prompts" / "rule_inference.txt").read_text(encoding="utf-8")
    state = (ROOT / "prompts" / "state_alignment.txt").read_text(encoding="utf-8")
    assert "C0" not in rule and "C1" not in rule
    assert "agent_on_switch" not in rule
    for field in ("agent_on_switch", "red_door", "blue_door"):
        assert field in state
