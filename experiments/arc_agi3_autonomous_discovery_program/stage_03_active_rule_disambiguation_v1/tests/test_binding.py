from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import switchdoor_ab.config as ab_config_module
import switchdoor_three_level.config as environment_config_module
from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import Consequence, ExactNextControl, finite_table_prediction_rows

import switchdoor_stage3.binding as binding_module
from switchdoor_stage3.binding import (
    file_sha256,
    freeze_stage3,
    validate_freeze,
    validate_runtime_config,
)


def _runtime_fixture(monkeypatch: pytest.MonkeyPatch, tmp_path):
    semantic_hash = "9" * 64
    checkpoints = {}
    checkpoint_hashes = {}
    for seed in range(3):
        path = tmp_path / f"seed{seed}.pt"
        path.write_bytes(f"checkpoint-{seed}".encode())
        checkpoints[str(seed)] = path
        checkpoint_hashes[str(seed)] = file_sha256(path)

    def fake_load(path, *, expected_sha256=None):
        seed = int(str(path).split("seed")[-1].split(".")[0])
        assert expected_sha256 == checkpoint_hashes[str(seed)]
        return SimpleNamespace(
            info=SimpleNamespace(
                model_config=SimpleNamespace(rule_conditioned=True),
                training_config=SimpleNamespace(seed=seed),
                semantic_space_sha256=semantic_hash,
            ),
            model=ExactNextControl(),
        )

    monkeypatch.setattr(binding_module, "load_checkpoint", fake_load)
    monkeypatch.setattr(binding_module, "semantic_space_sha256", lambda: semantic_hash)

    config_identity = "7" * 64
    implementation_identity = "8" * 64
    exact_rows = finite_table_prediction_rows(ExactNextControl())
    predictions = []
    for seed in range(3):
        for arm in ("rule_conditioned", "rule_blind"):
            checkpoint = (
                checkpoint_hashes[str(seed)] if arm == "rule_conditioned" else str(seed + 3) * 64
            )
            predictions.extend(
                {
                    **row,
                    "arm": arm,
                    "model_seed": seed,
                    "scientific_config_sha256": config_identity,
                    "scientific_implementation_sha256": implementation_identity,
                    "semantic_space_sha256": semantic_hash,
                    "checkpoint_sha256": checkpoint,
                }
                for row in exact_rows
            )
    predictions.extend(
        {
            **row,
            "arm": "exact_next",
            "model_seed": None,
            "scientific_config_sha256": config_identity,
            "scientific_implementation_sha256": implementation_identity,
            "semantic_space_sha256": semantic_hash,
            "checkpoint_sha256": None,
        }
        for row in exact_rows
    )
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions),
        encoding="utf-8",
    )
    manifest = {
        "status": "EXPERIMENT_B_FINITE_TABLE_COMPLETE",
        "finite_semantic_cells": 120,
        "raw_prediction_rows_count": 840,
        "scientific_config_sha256": config_identity,
        "scientific_implementation_sha256": implementation_identity,
        "capacity_matched": True,
        "primary_claim_supported_under_preregistered_rule": True,
        "raw_prediction_rows_sha256": file_sha256(predictions_path),
        "semantic_space_sha256": semantic_hash,
        "seeds": {
            str(seed): {
                "rule_conditioned": {
                    "checkpoint_sha256": checkpoint_hashes[str(seed)],
                    "complete_table_exact": 1.0,
                }
            }
            for seed in range(3)
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    runtime = {
        "schema": "switchdoor-stage3-runtime-v1",
        "run_nonce": "registered-before-results",
        "source_revision": "deadbeef",
        "confirmation_lease_path": str(tmp_path / "lease.json"),
        "artifacts": {
            "b_manifest": {
                "path": str(manifest_path),
                "sha256": file_sha256(manifest_path),
            },
            "b_raw_predictions": {
                "path": str(predictions_path),
                "sha256": file_sha256(predictions_path),
            },
        },
        "conditioned_predictors": {
            str(seed): {
                "path": str(checkpoints[str(seed)]),
                "sha256": checkpoint_hashes[str(seed)],
            }
            for seed in range(3)
        },
        "environment": {"device": "cpu", "runtime_notes": "test"},
    }
    runtime_path = tmp_path / "runtime.json"
    runtime_path.write_text(json.dumps(runtime), encoding="utf-8")
    return runtime_path, checkpoints


def test_runtime_binding_and_freeze_are_closed(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    runtime_path, _checkpoints = _runtime_fixture(monkeypatch, tmp_path)
    checked = validate_runtime_config(runtime_path)
    assert set(checked["conditioned_predictors"]) == {"0", "1", "2"}
    output = tmp_path / "output"
    freeze = freeze_stage3(runtime_path, output)
    assert freeze["status"] == "STAGE3_FROZEN"
    assert len(freeze["scientific_binding_id"]) == 64
    assert validate_freeze(output / "stage3_freeze.json") == freeze
    assert len((output / "stage3_root_manifest.jsonl").read_text().splitlines()) == 32


def test_checkpoint_drift_after_freeze_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    runtime_path, checkpoints = _runtime_fixture(monkeypatch, tmp_path)
    output = tmp_path / "output"
    freeze_stage3(runtime_path, output)
    checkpoints["0"].write_bytes(b"tampered")
    with pytest.raises(ContractError, match="SHA-256"):
        validate_freeze(output / "stage3_freeze.json")


def _reseal_prediction_artifacts(runtime_path, mutate) -> None:
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    predictions_path = runtime_path.parent / "predictions.jsonl"
    rows = [json.loads(line) for line in predictions_path.read_text().splitlines()]
    mutate(rows)
    predictions_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest_path = runtime_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["raw_prediction_rows_sha256"] = file_sha256(predictions_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    runtime["artifacts"]["b_raw_predictions"]["sha256"] = file_sha256(predictions_path)
    runtime["artifacts"]["b_manifest"]["sha256"] = file_sha256(manifest_path)
    runtime_path.write_text(json.dumps(runtime), encoding="utf-8")


def test_incomplete_raw_prediction_schema_cannot_be_resealed(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    runtime_path, _checkpoints = _runtime_fixture(monkeypatch, tmp_path)

    def remove_prediction(rows):
        rows[0].pop("prediction")

    _reseal_prediction_artifacts(runtime_path, remove_prediction)
    with pytest.raises(ContractError, match="row schema"):
        validate_runtime_config(runtime_path)


def test_raw_claim_is_replayed_from_the_bound_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    runtime_path, _checkpoints = _runtime_fixture(monkeypatch, tmp_path)
    original_loader = binding_module.load_checkpoint

    class WrongControl:
        def predict(self, _inputs):
            return Consequence.NO_CHANGE

    def wrong_loader(path, *, expected_sha256=None):
        loaded = original_loader(path, expected_sha256=expected_sha256)
        return SimpleNamespace(info=loaded.info, model=WrongControl())

    monkeypatch.setattr(binding_module, "load_checkpoint", wrong_loader)
    with pytest.raises(ContractError, match="checkpoint replay"):
        validate_runtime_config(runtime_path)


def test_duplicate_json_keys_are_rejected(tmp_path) -> None:
    duplicate_json = tmp_path / "duplicate.json"
    duplicate_json.write_text('{"value":1,"value":2}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="cannot read JSON"):
        binding_module.read_json(duplicate_json)

    duplicate_jsonl = tmp_path / "duplicate.jsonl"
    duplicate_jsonl.write_text('{"value":1,"value":2}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="cannot read JSONL"):
        binding_module.read_jsonl(duplicate_jsonl)


@pytest.mark.parametrize(
    "changed_module",
    (
        "switchdoor_ab.experiment_a",
        "switchdoor_ab.stats",
        "switchdoor_three_level.model",
    ),
)
def test_scientific_implementation_identity_includes_dependency_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path, changed_module: str
) -> None:
    baseline = binding_module.scientific_implementation_sha256()
    changed_source = tmp_path / f"{changed_module.rsplit('.', maxsplit=1)[-1]}.py"
    changed_source.write_text("# changed scientific dependency\n", encoding="utf-8")
    original_import = binding_module.importlib.import_module

    def import_with_changed_model(name):
        if name == changed_module:
            return SimpleNamespace(__file__=str(changed_source))
        return original_import(name)

    monkeypatch.setattr(binding_module.importlib, "import_module", import_with_changed_model)
    assert binding_module.scientific_implementation_sha256() != baseline


def test_scientific_implementation_identity_includes_dependency_configs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = binding_module.scientific_implementation_sha256()
    monkeypatch.setattr(
        ab_config_module,
        "scientific_config_sha256",
        lambda: "f" * 64,
    )
    assert binding_module.scientific_implementation_sha256() != baseline
    monkeypatch.undo()

    baseline = binding_module.scientific_implementation_sha256()
    monkeypatch.setattr(
        environment_config_module,
        "load_config",
        lambda: {"changed_environment_config": True},
    )
    assert binding_module.scientific_implementation_sha256() != baseline
