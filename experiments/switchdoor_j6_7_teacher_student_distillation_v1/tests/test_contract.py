from __future__ import annotations

import json

import pytest

from j67_teacher_student.config import DEFAULT_CONFIG, ConfigError, load_config


def test_registered_contract() -> None:
    config = load_config()
    assert list(config["arms"]) == [
        "global16_baseline",
        "direct49_teacher",
        "global16_distilled_student",
    ]
    assert "training" not in config
    assert config["paired_design"]["all_three_arms_run_regardless_of_teacher_score"]
    assert not config["distillation"]["latent_or_rgb_reconstruction"]
    assert config["distillation"]["active_only_during_student_alignment"]
    assert not config["distillation"]["active_during_rule_sft"]
    assert config["arms"]["global16_baseline"]["checkpoint_source"] == (
        "suite_registry_recipe:common.global16_reference"
    )


def test_rejects_teacher_gate(tmp_path) -> None:
    value = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    value["performance_gate"] = {"teacher_minimum": 0.8}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_runtime_example_points_to_shared_template_and_training_receipts() -> None:
    path = DEFAULT_CONFIG.parent / "runtime.example.json"
    runtime = json.loads(path.read_text(encoding="utf-8"))
    assert (path.parent / runtime["base_template"]).resolve().is_file()
    assert set(runtime["teacher_training_receipts"]) == {
        "2026081601",
        "2026081602",
        "2026081603",
    }
