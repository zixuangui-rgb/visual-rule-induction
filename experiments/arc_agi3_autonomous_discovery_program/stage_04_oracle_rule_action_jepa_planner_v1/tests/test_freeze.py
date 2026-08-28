from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from switchdoor_stage4.config import load_config
from switchdoor_stage4.contracts import ContractError
from switchdoor_stage4.data import data_paths, prepare_split
from switchdoor_stage4.freeze import (
    _load_and_verify_state,
    _validate_pre_freeze_artifacts,
    create_freeze_receipt,
    validate_freeze_receipt,
)
from switchdoor_stage4.model import parameter_count, state_dict_sha256


def _touch(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_freeze_receipt_binds_checkpoints_and_rejects_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = data_paths(tmp_path)
    for name in (
        "dataset_train.json",
        "dataset_validation.json",
        "dataset_reserved_smoke.json",
        "latent_cache_train.json",
        "latent_cache_validation.json",
        "latent_cache_reserved_smoke.json",
        "reserved_smoke_execution.json",
        "training_summary.json",
    ):
        _touch(paths["audits"] / name, name.encode())
    _touch(paths["results"] / "validation_raw.jsonl", b"validation")
    for seed in load_config()["training"]["seeds"]:
        for name in ("oracle_rule_jepa.pt", "rule_blind_jepa.pt", "value.pt"):
            _touch(paths["checkpoints"] / f"seed_{seed}" / name, f"{seed}/{name}".encode())
    receipt_path = tmp_path / "freeze.json"
    monkeypatch.setattr(
        "switchdoor_stage4.freeze._validate_pre_freeze_artifacts",
        lambda _root, _runtime: None,
    )
    runtime = {
        "device": "test",
        "encoder_factory": "switchdoor_stage4.encoder:create_vjepa_encoder",
    }
    create_freeze_receipt(tmp_path, receipt_path, runtime_record=runtime)
    validate_freeze_receipt(
        receipt_path, artifact_root=tmp_path, require_checkpoints=True
    )
    original_receipt = receipt_path.read_bytes()
    edited = json.loads(original_receipt)
    edited["code_registry"] = {}
    receipt_path.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ContractError):
        validate_freeze_receipt(
            receipt_path, artifact_root=tmp_path, require_checkpoints=True
        )
    receipt_path.write_bytes(original_receipt)
    changed = paths["checkpoints"] / f"seed_{load_config()['training']['seeds'][0]}" / "value.pt"
    changed.write_bytes(b"changed")
    with pytest.raises(ContractError):
        validate_freeze_receipt(
            receipt_path, artifact_root=tmp_path, require_checkpoints=True
        )


def test_freeze_receipt_rejects_another_artifact_root_and_prerequisite_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = data_paths(tmp_path)
    for path in (
        *(paths["audits"] / name for name in (
            "dataset_train.json",
            "dataset_validation.json",
            "dataset_reserved_smoke.json",
            "latent_cache_train.json",
            "latent_cache_validation.json",
            "latent_cache_reserved_smoke.json",
            "reserved_smoke_execution.json",
            "training_summary.json",
        )),
        paths["results"] / "validation_raw.jsonl",
    ):
        _touch(path, path.name.encode())
    for seed in load_config()["training"]["seeds"]:
        for name in ("oracle_rule_jepa.pt", "rule_blind_jepa.pt", "value.pt"):
            _touch(paths["checkpoints"] / f"seed_{seed}" / name, name.encode())
    monkeypatch.setattr(
        "switchdoor_stage4.freeze._validate_pre_freeze_artifacts",
        lambda _root, _runtime: None,
    )
    receipt = tmp_path / "freeze.json"
    create_freeze_receipt(
        tmp_path,
        receipt,
        runtime_record={
            "device": "test",
            "encoder_factory": "switchdoor_stage4.encoder:create_vjepa_encoder",
        },
    )
    with pytest.raises(ContractError):
        validate_freeze_receipt(
            receipt, artifact_root=tmp_path / "another_run", require_checkpoints=True
        )
    (paths["audits"] / "dataset_train.json").write_bytes(b"changed")
    with pytest.raises(ContractError):
        validate_freeze_receipt(
            receipt, artifact_root=tmp_path, require_checkpoints=True
        )


def test_confirmation_cannot_be_prepared_without_freeze(tmp_path: Path) -> None:
    with pytest.raises(ContractError):
        prepare_split("confirmation", tmp_path)


def test_checkpoint_tensor_state_must_match_training_lineage() -> None:
    model = torch.nn.Linear(3, 2)
    payload = {"model_state": model.state_dict()}
    _load_and_verify_state(
        torch.nn.Linear(3, 2),
        payload,
        expected_sha=state_dict_sha256(model.state_dict()),
        expected_parameters=parameter_count(model),
        label="unit-test",
    )
    with pytest.raises(ContractError, match="training lineage"):
        _load_and_verify_state(
            torch.nn.Linear(3, 2),
            payload,
            expected_sha="0" * 64,
            expected_parameters=parameter_count(model),
            label="unit-test",
        )


def test_freeze_rejects_adapter_source_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text("def factory():\n    return None\n", encoding="utf-8")
    factory = "server_adapter:factory"
    monkeypatch.setattr("switchdoor_stage4.freeze._adapter_path", lambda _spec: adapter)
    monkeypatch.setattr(
        "switchdoor_stage4.freeze.require_dataset_receipt", lambda _split, _root: {}
    )
    monkeypatch.setattr(
        "switchdoor_stage4.freeze.require_latent_receipt",
        lambda _split, _root: {
            "factory": factory,
            "factory_source_sha256": "0" * 64,
        },
    )
    with pytest.raises(ContractError, match="different encoder adapters"):
        _validate_pre_freeze_artifacts(tmp_path, {"encoder_factory": factory})
