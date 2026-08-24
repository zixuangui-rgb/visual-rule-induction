from __future__ import annotations

import copy

import pytest

import switchdoor_stage2_action.materialize as materialize_module
import switchdoor_stage2_action.registry as registry_module
from switchdoor_stage2_action import PROTOCOL_ID
from switchdoor_stage2_action.cli import _validate_evaluation_row_identities
from switchdoor_stage2_action.config import (
    ContractError,
    config_sha256,
    load_config,
    read_json,
    sha256_file,
    sha256_value,
    write_json,
)
from switchdoor_stage2_action.materialize import (
    CONFIRMATION_EXPOSURE_CLAIM,
    CONFIRMATION_EXPOSURE_RECEIPT,
    materialize_dataset,
    validate_confirmation_exposure_receipt,
)


def _summary(path, base):
    return {
        "relative_path": path.relative_to(base).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def test_confirmation_exposure_receipt_closes_files_and_registry(tmp_path, monkeypatch) -> None:
    config = load_config()
    roles = {
        "labels": tmp_path / "decisions" / "confirmation.jsonl",
        "frames": tmp_path / "frames" / "confirmation.jsonl",
        "roots": tmp_path / "roots" / "confirmation.jsonl",
        "episodes": tmp_path / "episodes" / "confirmation.jsonl",
    }
    for role, path in roles.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'{{"role":"{role}"}}\n', encoding="utf-8")
    files = {role: _summary(path, tmp_path) for role, path in roles.items()}
    materialize_receipt_path = tmp_path / "receipts" / "materialize_confirmation.json"
    materialize_receipt = {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": config_sha256(),
        "formal": True,
        "requested_splits": ["confirmation"],
        "generation_limits": {
            split: int(spec["roots"]) for split, spec in config["design"]["splits"].items()
        },
        "dataset_audit": {},
        "splits": [
            {
                "split": "confirmation",
                "roots": config["design"]["splits"]["confirmation"]["roots"],
                "decisions": config["design"]["splits"]["confirmation"]["roots"]
                * config["design"]["decisions_per_root"],
                "episodes": config["design"]["splits"]["confirmation"]["roots"]
                * config["design"]["episode_panel"]["scenarios_per_root"],
                "unique_frames": 1,
                "files": {
                    "decisions": {
                        "path": str(roles["labels"]),
                        "sha256": files["labels"]["sha256"],
                    },
                    "frames": {
                        "path": str(roles["frames"]),
                        "sha256": files["frames"]["sha256"],
                    },
                    "roots": {
                        "path": str(roles["roots"]),
                        "sha256": files["roots"]["sha256"],
                    },
                    "episodes": {
                        "path": str(roles["episodes"]),
                        "sha256": files["episodes"]["sha256"],
                    },
                },
            }
        ],
    }
    materialize_receipt["receipt_sha256"] = sha256_value(materialize_receipt)
    write_json(materialize_receipt_path, materialize_receipt)
    opened_at = "2026-08-24T01:02:03+00:00"
    pre_open_registry = {
        "registry_scientific_sha256": "a" * 64,
        "frozen_at_utc": "2026-08-24T00:00:00+00:00",
        "checkpoint_grid_sha256": "b" * 64,
    }
    claim = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": config_sha256(),
        "opened_at_utc": opened_at,
        "pre_open_registry": pre_open_registry,
    }
    claim["claim_sha256"] = sha256_value(claim)
    claim_path = tmp_path / CONFIRMATION_EXPOSURE_CLAIM
    write_json(claim_path, claim)
    exposure = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": config_sha256(),
        "opened_at_utc": opened_at,
        "pre_open_registry": pre_open_registry,
        "confirmation_files": files,
        "exposure_claim": {
            **_summary(claim_path, tmp_path),
            "claim_sha256": claim["claim_sha256"],
        },
        "materialize_receipt": {
            **_summary(materialize_receipt_path, tmp_path),
            "receipt_sha256": materialize_receipt["receipt_sha256"],
        },
    }
    exposure["exposure_sha256"] = sha256_value(exposure)
    exposure_path = tmp_path / CONFIRMATION_EXPOSURE_RECEIPT
    write_json(exposure_path, exposure)
    registry = {
        "registry_scientific_sha256": "a" * 64,
        "frozen_at_utc": "2026-08-24T00:00:00+00:00",
        "checkpoint_grid_sha256": "b" * 64,
        "confirmation_opened_at_utc": opened_at,
        "confirmation_data_sha256": exposure["exposure_sha256"],
    }
    monkeypatch.setattr(materialize_module, "load_checkpoint_registry", lambda *a, **k: registry)
    monkeypatch.setattr(
        materialize_module,
        "audit_materialized_data",
        lambda *a, **k: {"status": "PASS", "splits": {"confirmation": {}}},
    )
    validated = validate_confirmation_exposure_receipt(
        exposure_path,
        checkpoint_registry=tmp_path / "registry.json",
        data_dir=tmp_path,
    )
    assert validated["confirmation_data_sha256"] == exposure["exposure_sha256"]
    assert validated["confirmation_exposure_receipt_sha256"] == sha256_file(exposure_path)

    roles["labels"].write_text('{"tampered":true}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="file bytes differ"):
        validate_confirmation_exposure_receipt(
            exposure_path,
            checkpoint_registry=tmp_path / "registry.json",
            data_dir=tmp_path,
        )


def test_repeated_confirmation_exposure_is_rejected_before_regeneration(tmp_path) -> None:
    exposure_path = tmp_path / CONFIRMATION_EXPOSURE_RECEIPT
    exposure_path.parent.mkdir(parents=True)
    write_json(exposure_path, {"already": "exposed"})
    with pytest.raises(ContractError, match="already been attempted"):
        materialize_dataset(
            tmp_path,
            splits=["confirmation"],
            checkpoint_registry=tmp_path / "registry.json",
        )


def test_confirmation_is_marked_open_before_any_data_generation(tmp_path, monkeypatch) -> None:
    registry_path = tmp_path / "registry.json"
    registry = {
        "registry_scientific_sha256": "a" * 64,
        "checkpoint_grid_sha256": "b" * 64,
        "frozen_at_utc": "2026-08-24T00:00:00+00:00",
        "confirmation_opened_at_utc": None,
        "confirmation_data_sha256": None,
    }
    write_json(registry_path, registry)
    monkeypatch.setattr(
        materialize_module,
        "load_checkpoint_registry",
        lambda path, **kwargs: read_json(path),
    )
    monkeypatch.setattr(
        registry_module,
        "validate_checkpoint_registry",
        lambda *args, **kwargs: {"status": "PASS"},
    )

    def fail_after_checking_claim(*args, **kwargs):
        claimed_registry = read_json(registry_path)
        claim = read_json(tmp_path / CONFIRMATION_EXPOSURE_CLAIM)
        assert claimed_registry["confirmation_opened_at_utc"] == claim["opened_at_utc"]
        assert claimed_registry["confirmation_data_sha256"] == claim["claim_sha256"]
        raise RuntimeError("simulated generation failure")

    monkeypatch.setattr(materialize_module, "build_dataset", fail_after_checking_claim)
    with pytest.raises(RuntimeError, match="generation failure"):
        materialize_dataset(
            tmp_path,
            splits=["confirmation"],
            checkpoint_registry=registry_path,
        )
    with pytest.raises(ContractError, match="already been attempted"):
        materialize_dataset(
            tmp_path,
            splits=["confirmation"],
            checkpoint_registry=registry_path,
        )


def test_confirmation_score_requires_and_inherits_exposure_identity(tmp_path, monkeypatch) -> None:
    decision_labels = tmp_path / "decisions" / "confirmation.jsonl"
    episode_labels = tmp_path / "episodes" / "confirmation.jsonl"
    decision_labels.parent.mkdir(parents=True)
    episode_labels.parent.mkdir(parents=True)
    decision_labels.write_text("{}\n", encoding="utf-8")
    episode_labels.write_text("{}\n", encoding="utf-8")
    registry_path = tmp_path / "registry.json"
    write_json(registry_path, {})
    digest = "1" * 64
    implementation_digest = "2" * 64
    prompt_digest = "3" * 64
    registry = {
        "confirmation_opened_at_utc": "2026-08-24T01:02:03+00:00",
        "implementation_identity": {
            "prompt": {"sha256": prompt_digest},
            "aggregate_sha256": implementation_digest,
        },
        "checkpoints": {"qwen_full": {"7": {"checkpoint_sha256": digest}}},
    }
    monkeypatch.setattr(registry_module, "load_checkpoint_registry", lambda *a, **k: registry)
    exposure_identity = {
        "opened_at_utc": registry["confirmation_opened_at_utc"],
        "registry_scientific_sha256": "4" * 64,
        "checkpoint_grid_sha256": "5" * 64,
        "confirmation_data_sha256": "6" * 64,
        "confirmation_exposure_receipt_sha256": "7" * 64,
        "confirmation_files": {
            "labels": {"sha256": sha256_file(decision_labels)},
            "episodes": {"sha256": sha256_file(episode_labels)},
        },
    }
    monkeypatch.setattr(
        materialize_module,
        "validate_confirmation_exposure_receipt",
        lambda *a, **k: copy.deepcopy(exposure_identity),
    )
    decision_rows = [
        {
            "split": "confirmation",
            "recipe": "qwen_full",
            "seed": 7,
            "status": "OK",
            "checkpoint_sha256": digest,
            "prompt_sha256": prompt_digest,
            "implementation_identity_sha256": implementation_digest,
            "latent_manifest_sha256": "8" * 64,
        }
    ]
    episode_rows = [
        {
            "split": "confirmation",
            "recipe": "qwen_full",
            "seed": 7,
            "condition": "correct_rule",
            "status": "OK",
            "checkpoint_sha256": digest,
            "prompt_sha256": prompt_digest,
            "implementation_identity_sha256": implementation_digest,
            "online_encoder_identity_sha256": "9" * 64,
        }
    ]
    score_config = {
        "design": {
            "splits": {"confirmation": {"roots": 1}},
            "decisions_per_root": 1,
            "episode_panel": {
                "scenarios_per_root": 1,
                "conditions": ["correct_rule"],
            },
        },
        "training": {"seeds": [7]},
        "recipes": {"qwen_full": {}},
    }
    with pytest.raises(ContractError, match="exposure receipt"):
        _validate_evaluation_row_identities(
            decision_rows,
            episode_rows,
            split="confirmation",
            checkpoint_registry=str(registry_path),
            confirmation_exposure_receipt=None,
            decision_labels_path=str(decision_labels),
            episode_labels_path=str(episode_labels),
            config=score_config,
            config_path="unused.json",
        )
    forged_checkpoint_decisions = copy.deepcopy(decision_rows)
    forged_checkpoint_episodes = copy.deepcopy(episode_rows)
    forged_checkpoint_decisions[0]["checkpoint_sha256"] = "0" * 64
    forged_checkpoint_episodes[0]["checkpoint_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="checkpoint bytes differ from the freeze"):
        _validate_evaluation_row_identities(
            forged_checkpoint_decisions,
            forged_checkpoint_episodes,
            split="confirmation",
            checkpoint_registry=str(registry_path),
            confirmation_exposure_receipt=str(tmp_path / "exposure.json"),
            decision_labels_path=str(decision_labels),
            episode_labels_path=str(episode_labels),
            config=score_config,
            config_path="unused.json",
        )
    forged_prompt_decisions = copy.deepcopy(decision_rows)
    forged_prompt_episodes = copy.deepcopy(episode_rows)
    forged_prompt_decisions[0]["prompt_sha256"] = "0" * 64
    forged_prompt_episodes[0]["prompt_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="prompt or implementation differs"):
        _validate_evaluation_row_identities(
            forged_prompt_decisions,
            forged_prompt_episodes,
            split="confirmation",
            checkpoint_registry=str(registry_path),
            confirmation_exposure_receipt=str(tmp_path / "exposure.json"),
            decision_labels_path=str(decision_labels),
            episode_labels_path=str(episode_labels),
            config=score_config,
            config_path="unused.json",
        )
    identity = _validate_evaluation_row_identities(
        decision_rows,
        episode_rows,
        split="confirmation",
        checkpoint_registry=str(registry_path),
        confirmation_exposure_receipt=str(tmp_path / "exposure.json"),
        decision_labels_path=str(decision_labels),
        episode_labels_path=str(episode_labels),
        config=score_config,
        config_path="unused.json",
    )
    assert identity["registry_scientific_sha256"] == exposure_identity["registry_scientific_sha256"]
    assert identity["confirmation_exposure_receipt_sha256"] == "7" * 64
