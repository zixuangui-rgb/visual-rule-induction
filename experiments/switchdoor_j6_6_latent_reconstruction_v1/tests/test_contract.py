from __future__ import annotations

import json

import pytest

from j66_latent_reconstruction.config import DEFAULT_CONFIG, ConfigError, load_config


def test_frozen_contract() -> None:
    config = load_config()
    assert list(config["arms"]) == [
        "alignment_only",
        "alignment_plus_latent_reconstruction",
    ]
    assert "training" not in config
    assert config["paired_design"]["control_reused_not_retrained"] == (
        "common.global16_reference"
    )


def test_rejects_decoder_skip(tmp_path) -> None:
    value = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    value["reconstruction"]["target_or_latent_skip_connection"] = True
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_docs_do_not_claim_rgb_or_predictor_input() -> None:
    config = load_config()
    assert not config["reconstruction"]["rgb_reconstruction"]
    assert not config["reconstruction"]["time_or_action_visible_to_decoder"]


def test_runtime_example_points_to_the_shared_template() -> None:
    path = DEFAULT_CONFIG.parent / "runtime.example.json"
    runtime = json.loads(path.read_text(encoding="utf-8"))
    assert (path.parent / runtime["base_template"]).resolve().is_file()
