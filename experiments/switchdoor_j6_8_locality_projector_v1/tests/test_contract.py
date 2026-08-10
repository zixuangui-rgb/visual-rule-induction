from __future__ import annotations

import json

import pytest

from j68_locality_projector.config import DEFAULT_CONFIG, ConfigError, load_config


def test_registered_contract() -> None:
    config = load_config()
    assert list(config["arms"]) == ["global16_reference", "local16_soft_grid"]
    assert "training" not in config
    assert config["locality_projector"]["attention_source"] == "all_49_patches"
    assert not config["locality_projector"]["hard_attention_window"]
    assert config["arms"]["global16_reference"]["checkpoint_source"] == (
        "suite_registry_recipe:common.global16_reference"
    )


def test_rejects_extra_mixer(tmp_path) -> None:
    value = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    value["locality_projector"]["additional_global_mixer"] = True
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_runtime_example_points_to_the_shared_template() -> None:
    path = DEFAULT_CONFIG.parent / "runtime.example.json"
    runtime = json.loads(path.read_text(encoding="utf-8"))
    assert (path.parent / runtime["base_template"]).resolve().is_file()
