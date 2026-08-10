from __future__ import annotations

from copy import deepcopy

import pytest

from j65_semantic_alignment.config import ConfigError, load_config, validate_config


def test_config_contains_only_method_facts_and_reuses_core_atom_schema() -> None:
    config = load_config()
    assert config["shared_suite_contract"]["treatment_recipe_id"] == (
        "j65.semantic_embedding"
    )
    assert config["arms"]["generation_only"]["trained_by_this_package"] is False
    assert config["semantic_annotations"]["field_schema_source"] == (
        "switchdoor_j6_method_core.OBSERVABLE_ATOM_FIELDS"
    )
    assert config["semantic_target"]["hidden_state_layer_index"] == -2
    assert config["semantic_target"]["stop_gradient"] is True
    assert config["excluded_objectives"] == [
        "itc",
        "itm",
        "latent_reconstruction",
        "distillation",
    ]
    for duplicated in (
        "data",
        "encoder",
        "language_model",
        "projector",
        "training",
        "output_contract",
    ):
        assert duplicated not in config


def test_layer_objective_or_gate_drift_fails_closed() -> None:
    config = load_config()
    wrong_layer = deepcopy(config)
    wrong_layer["semantic_target"]["hidden_state_layer_index"] = -1
    with pytest.raises(ConfigError):
        validate_config(wrong_layer)
    wrong_objective = deepcopy(config)
    wrong_objective["excluded_objectives"].remove("itc")
    with pytest.raises(ConfigError):
        validate_config(wrong_objective)
    gated = deepcopy(config)
    gated["performance_gate"] = 0.5
    with pytest.raises(ConfigError):
        validate_config(gated)
