from __future__ import annotations

from copy import deepcopy

import pytest

from j64_multitask_alignment.config import ConfigError, load_config, validate_config


def test_config_contains_only_method_facts_and_reuses_control() -> None:
    config = load_config()
    assert config["shared_suite_contract"]["treatment_recipe_id"] == (
        "j64.multitask_qformer"
    )
    assert config["shared_suite_contract"]["control_reused_not_retrained"] is True
    assert config["arms"]["generation_only"]["trained_by_this_package"] is False
    assert config["arms"]["generation_plus_itc_itm"]["itc_loss_weight"] == 0.25
    for duplicated in (
        "data",
        "encoder",
        "language_model",
        "projector",
        "training",
        "output_contract",
    ):
        assert duplicated not in config


def test_loss_or_gate_drift_fails_closed() -> None:
    config = load_config()
    drifted = deepcopy(config)
    drifted["arms"]["generation_plus_itc_itm"]["itc_loss_weight"] = 0.5
    with pytest.raises(ConfigError):
        validate_config(drifted)
    gated = deepcopy(config)
    gated["performance_gate"] = {"minimum": 0.5}
    with pytest.raises(ConfigError):
        validate_config(gated)
