from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from j8_policy import PROTOCOL_ID, ContractError
from j8_policy.config import load_config
from j8_policy.data import audit_training_records, build_root_bundles, prepare_training_records
from j8_policy.datasets import NpyLatentStore
from j8_policy.evaluation import run_closed_loop_episode
from j8_policy.modeling import sha256_file, verify_policy_artifact, write_json
from j8_policy.scoring import _audit_formal_bindings
from j8_policy.training import _latent_store

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PACKAGE_ROOT / "config" / "experiment.json"
ATTESTATION = PACKAGE_ROOT / "config" / "encoder_attestation.example.json"


def _identity(files: dict[str, str]) -> str:
    payload = json.dumps(
        dict(sorted(files.items())), separators=(",", ":"), sort_keys=True
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def test_minimal_unattested_latent_manifest_is_rejected(tmp_path: Path) -> None:
    value = np.zeros((49, 768), dtype=np.float16)
    latent = tmp_path / "frame.npy"
    np.save(latent, value, allow_pickle=False)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "frame_id": "frame",
                "path": latent.name,
                "sha256": sha256_file(latent),
            }
        )
        + "\n"
    )
    with pytest.raises(ContractError, match="manifest fields"):
        NpyLatentStore(manifest)


def test_latent_encoder_identity_and_official_record_join_are_bound(
    mini_data: Path, mini_latents: Path, tmp_path: Path
) -> None:
    with pytest.raises(ContractError, match="encoder identity"):
        NpyLatentStore(mini_latents, expected_encoder_identity_sha256="0" * 64)
    records = tmp_path / "records.jsonl"
    prepare_training_records(mini_data, records, splits=["preflight"])
    assert audit_training_records(mini_data, records, split="preflight")["valid"] is True
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    rows[0]["target_action"] = "MOVE_UP"
    records.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ContractError, match="official deterministic"):
        audit_training_records(mini_data, records, split="preflight")


def test_formal_latent_open_rechecks_official_png_binding(
    mini_data: Path, mini_latents: Path, tmp_path: Path
) -> None:
    copied = tmp_path / "cache"
    shutil.copytree(mini_latents.parent, copied)
    manifest = copied / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows[0]["source_image_path"] = "images/invented.png"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ContractError, match="latent/source binding"):
        _latent_store(
            manifest,
            load_config(CONFIG),
            data_dir=mini_data,
            encoder_attestation_path=ATTESTATION,
            config_path=CONFIG,
            split="preflight",
        )


def test_checkpoint_metadata_is_cryptographically_bound(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "lora").mkdir(parents=True)
    (checkpoint / "projector.pt").write_bytes(b"projector")
    (checkpoint / "lora" / "adapter.safetensors").write_bytes(b"adapter")
    files = {
        "projector.pt": sha256_file(checkpoint / "projector.pt"),
        "lora/adapter.safetensors": sha256_file(checkpoint / "lora" / "adapter.safetensors"),
    }
    weights_identity = _identity(files)
    write_json(
        checkpoint / "training_meta.json",
        {
            "protocol_id": PROTOCOL_ID,
            "arm": "predicted_branches",
            "seed": 2026081001,
            "checkpoint_artifact_identity": weights_identity,
        },
    )
    metadata_sha = sha256_file(checkpoint / "training_meta.json")
    write_json(
        checkpoint / "artifact_manifest.json",
        {
            "schema_version": 1,
            "files": files,
            "artifact_identity": weights_identity,
            "training_meta_sha256": metadata_sha,
            "checkpoint_identity": _identity(
                {"weights": weights_identity, "training_meta": metadata_sha}
            ),
        },
    )
    assert verify_policy_artifact(checkpoint)["checkpoint_identity"]
    metadata = json.loads((checkpoint / "training_meta.json").read_text())
    metadata["arm"] = "current_repeat"
    write_json(checkpoint / "training_meta.json", metadata)
    with pytest.raises(ContractError, match="metadata differs"):
        verify_policy_artifact(checkpoint)


def test_formal_binding_accepts_controls_but_rejects_checkpoint_relabelling() -> None:
    conditions = (
        "predicted_branches",
        "current_repeat",
        "predicted_checkpoint_current_repeat_input",
        "action_shuffled",
        "cross_rule_history",
    )
    seeds = ("2026081001", "2026081002", "2026081003")
    indexed = {}
    for seed_index, seed in enumerate(seeds):
        predicted_checkpoint = str(seed_index + 1) * 64
        current_checkpoint = str(seed_index + 4) * 64
        for condition in conditions:
            checkpoint = (
                current_checkpoint if condition == "current_repeat" else predicted_checkpoint
            )
            indexed[("sample", condition, seed)] = {
                "checkpoint_identity": checkpoint,
                "shared_scientific_identity": "a" * 64,
                "training_schedule_sha256": str(seed_index + 7) * 64,
                "training_records_sha256": "b" * 64,
                "system_prompt_sha256": "c" * 64,
            }
    result = _audit_formal_bindings(indexed, conditions=conditions, seeds=seeds)
    assert result["action_shuffled"][seeds[0]]["checkpoint_identity"] == "1" * 64
    attacked = {key: dict(value) for key, value in indexed.items()}
    attacked[("sample", "action_shuffled", seeds[0])]["checkpoint_identity"] = "f" * 64
    with pytest.raises(ContractError, match="wrong predicted checkpoint"):
        _audit_formal_bindings(attacked, conditions=conditions, seeds=seeds)


def test_rollout_ignores_environment_text_and_latents(tmp_path: Path) -> None:
    captured: dict[str, object] = {}
    trusted_support = [np.zeros((49, 768), dtype=np.float32) for _ in range(3)]
    trusted_q0 = np.ones((49, 768), dtype=np.float32)
    trusted_next = np.full((49, 768), 2.0, dtype=np.float32)

    class Agent:
        def choose_action(self, **kwargs):
            captured.update(kwargs)
            return "INTERACT", {"INTERACT": 0.0}

    class Environment:
        def reset(self, scenario):
            return {
                "task_id": scenario["task_id"],
                "initial_query_image_path": str(tmp_path / "runtime-q0.png"),
                "initial_query_png_sha256": "1" * 64,
                "task_instruction": "GOLD RULE IS C0",
                "support_frames": ["poison"],
                "initial_query_latent": "poison",
            }

        def step(self, action):
            return {
                "query_image_path": str(tmp_path / "runtime.png"),
                "query_png_sha256": "0" * 64,
                "terminated": True,
                "success": True,
            }

    scenario = {
        "task_id": "task",
        "scenario_id": "task",
        "root_id": "root",
        "public_task_instruction": "Reach the visible goal.",
        "support_actions": ["INTERACT", "INTERACT"],
        "action_cap": 1,
    }
    encoded = iter((trusted_q0, trusted_next))
    result = run_closed_loop_episode(
        Agent(),
        Environment(),
        scenario,
        max_steps=1,
        support_frames=trusted_support,
        initial_query_latent=trusted_q0,
        expected_initial_query_png_sha256="1" * 64,
        observation_encoder=lambda path, digest: next(encoded),
    )
    assert result["actions"] == ["INTERACT"]
    assert captured["task_instruction"] == "Reach the visible goal."
    assert captured["support_frames"] is trusted_support
    observed = captured["observed_query_frames"]
    assert isinstance(observed, list) and len(observed) == 2
    assert observed[0] is trusted_q0
    assert observed[1] is trusted_next


def test_seeded_d4_orientations_remove_single_direction_template() -> None:
    bundles = build_root_bundles(
        split_counts={"preflight": 4},
        split_seeds={"preflight": 2026081101},
    )
    transforms = {bundle.d4_transforms["mapping_critical"] for bundle in bundles}
    move_targets = {
        validation["gold_plan"][validation["decision_indices"]["move"]]
        for bundle in bundles
        for role in ("mapping_critical", "response_critical")
        for validation in bundle.validation[role]["rules"].values()
    }
    assert len(transforms) > 1
    assert move_targets == {"MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT"}
