from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("torch")

from j62_factor_balanced import selection as selection_module
from j62_factor_balanced import training
from j62_factor_balanced.common import (
    ContractError,
    projector_contract_identity,
    sha256_file,
    write_json,
)
from j62_factor_balanced.config import load_config
from j62_factor_balanced.evaluation import _checkpoint_context

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "experiment.json"


def _minimal_selection(config: dict) -> dict:
    arm = "direct_projector_only"
    arm_config = config["training"]["development_arms"][arm]
    return {
        "selected": {
            "arm": arm,
            "recipe": arm_config["recipe"],
            "state_prealignment": arm_config["state_prealignment"],
            "epoch": 3,
        },
        "input_artifact_identity": "a" * 64,
    }


def _checkpoint(
    root: Path,
    *,
    seed: int,
    payload: bytes,
    selection: dict,
    config: dict,
) -> Path:
    root.mkdir(parents=True)
    (root / "projector.pt").write_bytes(payload)
    selected = selection["selected"]
    stage_config = config["training"]["stage_b_rule_sft"]
    roots = sum(config["data"]["root_counts"][split] for split in ("train", "dev"))
    training_examples = sum(
        config["data"]["rule_episode_counts"][split]
        for split in ("train", "dev")
    )
    raw_initialization = "b" * 64
    trainable_scope = {
        "trainable_parameter_names": ["projector.weight"],
        "trainable_parameter_count": 1,
    }
    metadata = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "stage": "b",
        "arm": selected["arm"],
        "recipe": selected["recipe"],
        "state_prealignment": selected["state_prealignment"],
        "seed": seed,
        "epochs": selected["epoch"],
        "trajectory_horizon_epochs": stage_config["scheduler_horizon_epochs"],
        "scheduler_horizon_epochs": stage_config["scheduler_horizon_epochs"],
        "trajectory_run_id": f"final-{seed}",
        "splits": ["train", "dev"],
        "training_examples": training_examples,
        "sampling": {
            "unit": "root_quartet",
            "roots": roots,
            "examples": training_examples,
            "quartets_kept_contiguous": True,
        },
        "global_effective_batch": stage_config["global_effective_batch"],
        "optimizer_steps_so_far": (
            training_examples
            // stage_config["global_effective_batch"]
            * selected["epoch"]
        ),
        "semantic_loss_type": stage_config["loss"]["type"],
        "field_weights": stage_config["loss"]["factor_weights"],
        "projector_contract_identity": projector_contract_identity(config),
        "raw_projector_initialization_sha256": raw_initialization,
        "predecessor_projector_sha256": raw_initialization,
        "initial_projector_sha256": raw_initialization,
        "checkpoint_projector_sha256": f"{seed:064x}",
        "stage_b_data_order_sha256": "c" * 64,
        "model": {
            "model_id": config["language_model"]["model_id"],
            "model_revision": config["language_model"]["revision"],
            "stage": "b",
            "arm": selected["arm"],
            "recipe": selected["recipe"],
            "state_prealignment": selected["state_prealignment"],
            "projector_contract_identity": projector_contract_identity(config),
            "raw_projector_initialization_sha256": raw_initialization,
            "predecessor_projector_sha256": raw_initialization,
            "state_head_present": False,
            "trainable_scope": trainable_scope,
        },
        "trainable_parameter_count": 1,
        "active_lora_dropout_modules": [],
        "input_artifact_identity": selection["input_artifact_identity"],
        "initialized_from_checkpoint_artifact": None,
        "stage_a_predecessor_receipt": None,
        "state_head": None,
        "state_loss": None,
        "state_anchor": None,
        "performance_gate": None,
    }
    metadata["checkpoint_artifacts"] = training._weight_artifact_manifest(root)
    metadata["checkpoint_contract_sha256"] = training.checkpoint_contract_sha256(
        metadata
    )
    write_json(root / "training_meta.json", metadata)
    return root


def _frozen_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = load_config(CONFIG)
    selection = _minimal_selection(config)
    selection_path = tmp_path / "selection.json"
    write_json(selection_path, selection)
    monkeypatch.setattr(training, "validate_frozen_selection", lambda *_: None)
    monkeypatch.setattr(
        selection_module, "validate_frozen_selection", lambda *_: None
    )
    checkpoints = [
        _checkpoint(
            tmp_path / f"checkpoint_{seed}",
            seed=seed,
            payload=f"projector-{seed}".encode(),
            selection=selection,
            config=config,
        )
        for seed in config["training"]["final_training"]["training_seeds"]
    ]
    bundle_path = tmp_path / "final_bundle.json"
    bundle = training.freeze_final_bundle(
        checkpoints,
        selection_path=selection_path,
        config=config,
        output_path=bundle_path,
    )
    return config, selection, selection_path, checkpoints, bundle_path, bundle


def test_freeze_final_bundle_and_validate_membership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, selection, selection_path, checkpoints, bundle_path, bundle = (
        _frozen_fixture(tmp_path, monkeypatch)
    )
    expected_seeds = sorted(
        config["training"]["final_training"]["training_seeds"]
    )
    assert bundle["registered_seeds"] == expected_seeds
    assert [item["seed"] for item in bundle["checkpoints"]] == expected_seeds
    assert len(
        {item["weight_artifact_identity"] for item in bundle["checkpoints"]}
    ) == 3
    assert len(
        {item["full_checkpoint_identity"] for item in bundle["checkpoints"]}
    ) == 3
    assert training.validate_checkpoint_against_final_bundle(
        checkpoints[0],
        final_bundle_path=bundle_path,
        selection_path=selection_path,
        config=config,
    ) == sha256_file(bundle_path)

    metadata = training.read_json(checkpoints[0] / "training_meta.json")
    metadata["epochs"] = int(selection["selected"]["epoch"]) + 1
    write_json(checkpoints[0] / "training_meta.json", metadata)
    with pytest.raises(ContractError):
        training.validate_checkpoint_against_final_bundle(
            checkpoints[0],
            final_bundle_path=bundle_path,
            selection_path=selection_path,
            config=config,
        )


def test_bundle_rejects_duplicate_weight_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(CONFIG)
    selection = _minimal_selection(config)
    selection_path = tmp_path / "selection.json"
    write_json(selection_path, selection)
    monkeypatch.setattr(training, "validate_frozen_selection", lambda *_: None)
    checkpoints = [
        _checkpoint(
            tmp_path / f"checkpoint_{seed}",
            seed=seed,
            payload=(b"duplicate" if index < 2 else b"unique"),
            selection=selection,
            config=config,
        )
        for index, seed in enumerate(
            config["training"]["final_training"]["training_seeds"]
        )
    ]
    with pytest.raises(ContractError, match="distinct weight identities"):
        training.freeze_final_bundle(
            checkpoints,
            selection_path=selection_path,
            config=config,
            output_path=tmp_path / "bundle.json",
        )


def test_confirmation_requires_bundle_and_dev_rejects_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, selection, selection_path, checkpoints, bundle_path, _ = _frozen_fixture(
        tmp_path, monkeypatch
    )
    arm = selection["selected"]["arm"]
    _, _, _, bundle_sha256 = _checkpoint_context(
        checkpoints[0],
        config=config,
        arm=arm,
        stage="b",
        split="confirmation",
        current_input_identity=selection["input_artifact_identity"],
        selection_path=selection_path,
        final_bundle_path=bundle_path,
    )
    assert bundle_sha256 == sha256_file(bundle_path)
    with pytest.raises(ContractError, match="requires a final checkpoint bundle"):
        _checkpoint_context(
            checkpoints[0],
            config=config,
            arm=arm,
            stage="b",
            split="confirmation",
            current_input_identity=selection["input_artifact_identity"],
            selection_path=selection_path,
            final_bundle_path=None,
        )
    with pytest.raises(ContractError, match="dev evaluation must not use"):
        _checkpoint_context(
            checkpoints[0],
            config=config,
            arm=arm,
            stage="b",
            split="dev",
            current_input_identity=selection["input_artifact_identity"],
            selection_path=None,
            final_bundle_path=bundle_path,
        )


def test_checkpoint_contract_rejects_rehashed_semantic_loss_attack(
    tmp_path: Path,
) -> None:
    config = load_config(CONFIG)
    selection = _minimal_selection(config)
    seed = config["training"]["final_training"]["training_seeds"][0]
    checkpoint = _checkpoint(
        tmp_path / "checkpoint",
        seed=seed,
        payload=b"projector",
        selection=selection,
        config=config,
    )
    metadata = training.read_json(checkpoint / "training_meta.json")
    metadata["field_weights"] = {
        "switch_mapping": 1.0,
        "door_response": 0.0,
    }
    metadata["checkpoint_contract_sha256"] = training.checkpoint_contract_sha256(
        metadata
    )
    write_json(checkpoint / "training_meta.json", metadata)
    with pytest.raises(ContractError, match="stage contract"):
        training.validate_checkpoint_contract(checkpoint, config=config)


def test_checkpoint_contract_rejects_rehashed_subsampling_attack(
    tmp_path: Path,
) -> None:
    config = load_config(CONFIG)
    selection = _minimal_selection(config)
    seed = config["training"]["final_training"]["training_seeds"][0]
    checkpoint = _checkpoint(
        tmp_path / "checkpoint",
        seed=seed,
        payload=b"projector",
        selection=selection,
        config=config,
    )
    metadata = training.read_json(checkpoint / "training_meta.json")
    metadata["sampling"]["examples"] -= 4
    metadata["training_examples"] -= 4
    metadata["optimizer_steps_so_far"] = (
        metadata["training_examples"]
        // metadata["global_effective_batch"]
        * metadata["epochs"]
    )
    metadata["checkpoint_contract_sha256"] = training.checkpoint_contract_sha256(
        metadata
    )
    write_json(checkpoint / "training_meta.json", metadata)
    with pytest.raises(ContractError, match="complete root quartets"):
        training.validate_checkpoint_contract(checkpoint, config=config)
