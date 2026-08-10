from __future__ import annotations

from pathlib import Path
from typing import Any

from j61_long_history.config import load_config

ROOT = Path(__file__).resolve().parents[1]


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


def test_config_freezes_the_scientific_contract_without_a_gate() -> None:
    config = load_config(ROOT / "config" / "experiment.json")
    assert config["data"]["root_counts"] == {
        "train": 1024,
        "dev": 128,
        "confirmation": 256,
    }
    assert sum(
        item["roots"] for item in config["data"]["confirmation_strata"].values()
    ) == 256
    assert set(config["data"]["confirmation_strata"]) == {
        "iid",
        "layout_ood",
        "action_ood",
        "combined_ood",
    }
    assert config["encoder"]["latent_shape"] == [49, 768]
    assert config["bridge"]["soft_tokens_per_frame"] == 16
    assert config["bridge"]["four_token_ablation_soft_tokens_per_frame"] == 4
    assert config["bridge"]["temporal_transformer"] is False
    assert config["bridge"]["action_encoding"]["vocabulary"][0] == "START"
    assert config["bridge"]["state_head"]["frozen_after_stage_a1"] is True
    assert len(config["data"]["state_target_fields"]) == 7
    assert config["training"]["stage_a1_direct_state"]["bridge_learning_rate"] == 0.0002
    assert config["training"]["stage_a2_language_alignment"]["epochs"] == 1
    assert config["training"]["stage_a2_language_alignment"]["loss_weights"][
        "frozen_state_head_anchor"
    ] == 0.5
    stage_b = config["training"]["stage_b_rule_sft"]
    assert stage_b["candidate_epochs"] == [1, 2, 3, 4]
    assert stage_b["trajectory_horizon_epochs"] == 4
    assert stage_b["loss_weights"]["frozen_state_head_anchor"] == 0.25
    eligible = {
        name
        for name, arm in config["training"]["development_arms"].items()
        if arm["selection_eligible"]
    }
    assert eligible == {"full_projector_only", "full_projector_plus_lora"}
    assert len(config["training"]["final_training"]["training_seeds"]) == 3
    assert config["evaluation"]["primary_metric"] == (
        "root_macro_single_factor_edge_exact"
    )
    gates = _performance_gates(config)
    assert gates and all(value is None for value in gates)


def test_prompts_do_not_expose_rule_labels_or_structured_state_to_rule_input() -> None:
    rule = (ROOT / "prompts" / "rule_inference.txt").read_text(encoding="utf-8")
    state = (ROOT / "prompts" / "state_alignment.txt").read_text(encoding="utf-8")
    legacy = (ROOT / "prompts" / "legacy_state_alignment.txt").read_text(
        encoding="utf-8"
    )
    assert "C0" not in rule and "C1" not in rule
    assert "agent_position" not in rule
    for field in load_config(ROOT / "config" / "experiment.json")["data"][
        "state_target_fields"
    ]:
        assert field in state
    assert "agent_on_switch" in legacy
