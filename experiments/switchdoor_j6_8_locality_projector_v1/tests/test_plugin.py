from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("switchdoor_j6_method_core")

from j68_locality_projector.adapter import build_paired_projectors
from j68_locality_projector.config import DEFAULT_CONFIG, load_config
from j68_locality_projector.method import trainable_parameter_signature
from j68_locality_projector.plugin import build_plugin


def _minimal_suite() -> dict:
    return {
        "protocol_id": "switchdoor-j6-method-suite-v1",
        "training": {"lora_rank": 16},
        "recipe_contracts": {
            "j68.local16_soft_grid": {"projector_frozen_during_rule_sft": True}
        },
    }


def test_plugin_builds_exactly_parameter_paired_local_projector() -> None:
    from switchdoor_j6_method_core import load_suite_config

    plugin = build_plugin()
    method = load_config()
    suite_path = (
        DEFAULT_CONFIG.parent.parent
        / method["shared_suite_contract"]["config_relative_path"]
    ).resolve()
    suite = load_suite_config(suite_path)
    projector, receipt = plugin.build_projector(llm_hidden_size=64, suite_config=suite)
    assert plugin.recipe_id == "j68.local16_soft_grid"
    assert set(plugin.method_config) == {"protocol_id", "locality_projector"}
    assert projector.soft_tokens_per_frame == 16
    assert receipt["paired_initialization_equal"] is True
    assert receipt["trainable_parameter_count_equal"] is True
    assert (
        receipt["reference_trainable_parameter_count"]
        == receipt["treatment_trainable_parameter_count"]
    )
    assert receipt["treatment_trainable_parameter_count"] > 0
    assert receipt["shared_nontrainable_buffers_equal"] is True
    assert receipt["treatment_only_buffer"] == "locality_bias"


def test_all_trainable_names_shapes_values_and_counts_are_paired() -> None:
    import torch
    from switchdoor_j6_method_core import load_suite_config

    method = load_config()
    suite_path = (
        DEFAULT_CONFIG.parent.parent
        / method["shared_suite_contract"]["config_relative_path"]
    ).resolve()
    suite = load_suite_config(suite_path)
    global16, local16 = build_paired_projectors(
        llm_hidden_size=64,
        suite_config=suite,
    )
    assert trainable_parameter_signature(global16) == trainable_parameter_signature(
        local16
    )
    global_parameters = dict(global16.named_parameters())
    local_parameters = dict(local16.named_parameters())
    assert set(global_parameters) == set(local_parameters)
    assert sum(value.numel() for value in global_parameters.values()) == sum(
        value.numel() for value in local_parameters.values()
    )
    for name, parameter in global_parameters.items():
        assert parameter.equal(local_parameters[name])

    frames = torch.randn(2, 49, 768)
    local16.locality_bias.zero_()
    global16.eval()
    local16.eval()
    with torch.no_grad():
        reference = global16.base_tokens(frames)
        treatment_without_bias = local16.base_tokens(frames)
    torch.testing.assert_close(treatment_without_bias, reference)


def test_plugin_delegates_scientific_flow_to_core_runner(monkeypatch) -> None:
    calls = []
    backend = object()
    monkeypatch.setattr(
        "switchdoor_j6_method_core.runner.load_tensor_backend",
        lambda runtime, **kwargs: calls.append(("load", runtime, kwargs)) or backend,
    )
    monkeypatch.setattr(
        "switchdoor_j6_method_core.runner.run_two_stage_training",
        lambda request, **kwargs: (
            calls.append(("run", request, kwargs))
            or {"recipe_id": "j68.local16_soft_grid"}
        ),
    )
    result = build_plugin().train(
        SimpleNamespace(runtime={}, suite_config=_minimal_suite())
    )
    assert result["recipe_id"] == "j68.local16_soft_grid"
    assert [call[0] for call in calls] == ["load", "run"]
    assert calls[1][2]["backend"] is backend
    assert calls[1][2]["method"].recipe_id == "j68.local16_soft_grid"
