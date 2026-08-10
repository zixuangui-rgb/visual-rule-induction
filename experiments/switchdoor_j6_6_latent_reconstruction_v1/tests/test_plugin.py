from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from j66_latent_reconstruction.config import DEFAULT_CONFIG, load_config
from j66_latent_reconstruction.plugin import build_plugin


def _suite() -> dict:
    return {
        "protocol_id": "switchdoor-j6-method-suite-v1",
        "encoder": {"latent_shape": [49, 768]},
        "global16_reference": {"soft_tokens_per_frame": 16},
        "training": {"lora_rank": 16},
        "recipe_contracts": {
            "j66.latent_reconstruction": {"projector_frozen_during_rule_sft": True}
        },
    }


def test_plugin_recipe_and_decoder_hook() -> None:
    from switchdoor_j6_method_core import load_suite_config

    plugin = build_plugin()
    assert plugin.recipe_id == "j66.latent_reconstruction"
    assert set(plugin.method_config) == {"protocol_id", "reconstruction"}
    decoder = plugin.build_decoder(llm_hidden_size=64, suite_config=_suite())
    assert decoder.input_tokens == 16
    assert decoder.output_tokens == 49
    method = load_config()
    suite_path = (
        DEFAULT_CONFIG.parent.parent
        / method["shared_suite_contract"]["config_relative_path"]
    ).resolve()
    suite = load_suite_config(suite_path)
    projector = plugin.build_projector(llm_hidden_size=64, suite_config=suite)
    assert projector.soft_tokens_per_frame == 16
    assert projector.patch_count == 49


def _write_component_manifests(tmp_path, *, export_decoder_in_final: bool = False):
    alignment = tmp_path / "alignment"
    final = tmp_path / "final"
    alignment.mkdir()
    final.mkdir()
    diagnostic = {
        "schema_version": 1,
        "recipe_id": "j66.latent_reconstruction",
        "scope": "training_trajectory_diagnostics",
        "metrics": {},
        "enters_loss_or_selection": False,
    }
    diagnostic_bytes = (json.dumps(diagnostic, sort_keys=True) + "\n").encode()
    (alignment / "method_diagnostics.json").write_bytes(diagnostic_bytes)
    (alignment / "alignment_meta.json").write_text(
        json.dumps(
            {
                "weight_files": ["alignment.bin"],
                "method_metadata": {
                    "reconstruction_decoder_exported_for_rule_sft_or_inference": False,
                    "weight_file_roles": {
                        "alignment.bin": ["projector", "reconstruction_decoder"]
                    },
                    "method_diagnostics": diagnostic,
                    "method_diagnostics_sidecar": {
                        "path": "method_diagnostics.json",
                        "sha256": hashlib.sha256(diagnostic_bytes).hexdigest(),
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    final_roles = ["projector", "rank16_lora"]
    if export_decoder_in_final:
        final_roles.append("reconstruction_decoder")
    (final / "training_meta.json").write_text(
        json.dumps(
            {
                "weight_files": ["final.bin"],
                "runner_audit": {
                    "method_metadata": {
                        "reconstruction_decoder_exported_for_rule_sft_or_inference": (
                            export_decoder_in_final
                        ),
                        "weight_file_roles": {"final.bin": final_roles},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return alignment, final


def test_plugin_delegates_scientific_flow_to_core_runner(tmp_path, monkeypatch) -> None:
    calls = []
    backend = object()
    alignment, final = _write_component_manifests(tmp_path)
    monkeypatch.setattr(
        "switchdoor_j6_method_core.runner.load_tensor_backend",
        lambda runtime, **kwargs: calls.append(("load", runtime, kwargs)) or backend,
    )
    monkeypatch.setattr(
        "switchdoor_j6_method_core.runner.run_two_stage_training",
        lambda request, **kwargs: (
            calls.append(("run", request, kwargs))
            or {
                "recipe_id": "j66.latent_reconstruction",
                "alignment_checkpoint_path": str(alignment),
                "checkpoint_path": str(final),
            }
        ),
    )
    result = build_plugin().train(SimpleNamespace(runtime={}, suite_config=_suite()))
    assert result["recipe_id"] == "j66.latent_reconstruction"
    assert [call[0] for call in calls] == ["load", "run"]
    assert calls[1][2]["backend"] is backend
    assert calls[1][2]["method"].recipe_id == "j66.latent_reconstruction"


def test_plugin_rejects_decoder_in_final_checkpoint(tmp_path) -> None:
    alignment, final = _write_component_manifests(
        tmp_path,
        export_decoder_in_final=True,
    )
    with pytest.raises(RuntimeError, match="final component manifest"):
        build_plugin()._validate_component_manifest(str(final), stage="final")

    path = alignment / "alignment_meta.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["method_metadata"][
        "reconstruction_decoder_exported_for_rule_sft_or_inference"
    ] = True
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(RuntimeError, match="alignment component manifest"):
        build_plugin()._validate_component_manifest(str(alignment), stage="alignment")
