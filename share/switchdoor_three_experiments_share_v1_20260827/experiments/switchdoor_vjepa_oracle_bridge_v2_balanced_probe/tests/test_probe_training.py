"""Scientific-contract tests for balanced probe training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import pytest
import torch

from switchdoor_bridge import probe_training as probe


def config() -> dict:
    return {
        "protocol_id": "switchdoor-vjepa-oracle-bridge-v2-balanced-probe",
        "visual_observer": {
            "visual_condition_id": "r896__salient__operational",
            "renderer_id": "switchdoor-salient-native-v1",
            "render_resolution": 896,
            "model_input_size": 384,
            "native_patch_grid": [24, 24],
            "fixed_pool_grid": [7, 7],
            "pool_device": "cpu",
            "feature_cache_dtype": "float16",
            "encoder": {
                "model_id": "facebookresearch/vjepa2_1_vit_base_384",
                "architecture": "ViT-B/16",
                "source_commit": probe.VJEPA_SOURCE_COMMIT,
                "checkpoint_sha256": probe.VJEPA_CHECKPOINT_SHA256,
                "checkpoint_key": "ema_encoder",
                "image_temporal_size": 1,
                "frozen": True,
            },
        },
        "probe_training": {
            "expected_root_counts": {
                "probe_train": 512,
                "probe_selection": 128,
                "probe_confirmation": 128,
            },
            "expected_images_per_root": {
                "probe_train": 6,
                "probe_selection": 6,
                "probe_confirmation": 8,
            },
            "expected_image_counts": {
                "probe_train": 3072,
                "probe_selection": 768,
                "probe_confirmation": 1024,
            },
            "probe": {
                "type": "shared_spatial_linear",
                "input_dim": 768,
                "output_channels": 7,
                "door_target": "joint_position_x_binary_state",
                "loss": (
                    "sum_of_agent_switch_position_and_joint_door_"
                    "cross_entropies"
                ),
                "optimizer": "AdamW",
                "learning_rate": 0.03,
                "weight_decay": 0.0001,
                "steps": 200,
                "selection_check_every_steps": 10,
                "selection_split": "probe_selection",
                "selection_metric": "group_macro_state_exact",
                "selection_tie_break": "earliest_step",
                "group_equal_weighted_training": True,
                "seeds": list(probe.PROBE_SEEDS),
            },
            "legacy_paired_control": {
                "may_enter_v2_closed_loop": False,
                "heads": [
                    {
                        "seed": seed,
                        "path": f"legacy/seed_{seed}.pt",
                        "sha256": probe.LEGACY_V1_HEAD_SHA256[seed],
                    }
                    for seed in probe.PROBE_SEEDS
                ],
            },
        },
        "execution_policy": {"performance_gate": False},
    }


def png_bytes(color: tuple[int, int, int]) -> bytes:
    import io

    buffer = io.BytesIO()
    Image.new("RGB", (896, 896), color).save(buffer, format="PNG")
    return buffer.getvalue()


def manifest_row(
    root: Path,
    *,
    split: str,
    root_id: str,
    orbit_digit: str,
    color: tuple[int, int, int],
) -> dict:
    payload = png_bytes(color)
    sample_id = hashlib.sha256(payload).hexdigest()
    relative = Path("data") / "images" / f"{sample_id}.png"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "sample_id": sample_id,
        "split": split,
        "root_id": root_id,
        "orbit_hash": orbit_digit * 64,
        "context": "ordinary",
        "image_path": relative.as_posix(),
        "labels": {
            "agent_position": 1,
            "red_switch_position": 2,
            "blue_switch_position": 3,
            "red_door_position": 4,
            "red_door_state": 0,
            "blue_door_position": 5,
            "blue_door_state": 1,
        },
    }


def write_manifest(root: Path, split: str, rows: list[dict]) -> None:
    path = probe.manifest_path(root, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_config_locks_v1_encoder_pool_head_loss_and_seeds() -> None:
    probe.validate_training_config(config())
    changed = config()
    changed["probe_training"]["probe"]["seeds"][0] = 1
    with pytest.raises(probe.ProbeContractError, match="seeds"):
        probe.validate_training_config(changed)
    changed = config()
    changed["visual_observer"]["fixed_pool_grid"] = [8, 8]
    with pytest.raises(probe.ProbeContractError, match="pool_grid"):
        probe.validate_training_config(changed)


def test_manifest_audit_rejects_cross_split_root_orbit_and_png() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        train = manifest_row(
            root,
            split="probe_train",
            root_id="shared-root",
            orbit_digit="a",
            color=(1, 2, 3),
        )
        selection = manifest_row(
            root,
            split="probe_selection",
            root_id="shared-root",
            orbit_digit="b",
            color=(4, 5, 6),
        )
        write_manifest(root, "probe_train", [train])
        write_manifest(root, "probe_selection", [selection])
        with pytest.raises(probe.ProbeContractError, match="root_id crosses"):
            probe.audit_manifests(
                root, ("probe_train", "probe_selection")
            )

        selection["root_id"] = "selection-root"
        selection["orbit_hash"] = train["orbit_hash"]
        write_manifest(root, "probe_selection", [selection])
        with pytest.raises(probe.ProbeContractError, match="orbit_hash crosses"):
            probe.audit_manifests(
                root, ("probe_train", "probe_selection")
            )

        duplicate = dict(train)
        duplicate["split"] = "probe_selection"
        duplicate["root_id"] = "selection-root"
        duplicate["orbit_hash"] = "c" * 64
        write_manifest(root, "probe_selection", [duplicate])
        with pytest.raises(probe.ProbeContractError, match="sample_id crosses"):
            probe.audit_manifests(
                root, ("probe_train", "probe_selection")
            )


def test_feature_cache_is_bound_to_full_feature_contract() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        cache = Path(temporary)
        original = config()
        probe.ensure_feature_cache_contract(cache, original)
        metadata_path = cache / "FEATURE_CONTRACT.json"
        changed = json.loads(metadata_path.read_text(encoding="utf-8"))
        changed["feature_contract"]["preprocess"]["resize"] = 999
        metadata_path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(probe.FeatureIdentityError):
            probe.ensure_feature_cache_contract(cache, original)


def test_joint_door_loss_and_decode_match_v1() -> None:
    logits = torch.full((1, 49, 7), -10.0)
    logits[0, 8, 0] = 3
    logits[0, 9, 1] = 4
    logits[0, 10, 2] = 5
    logits[0, 12, 4] = 7
    logits[0, 13, 5] = 8
    predicted = probe.decode_predictions(logits)
    assert {key: int(value[0]) for key, value in predicted.items()} == {
        "agent_position": 8,
        "red_switch_position": 9,
        "blue_switch_position": 10,
        "red_door_position": 12,
        "red_door_state": 1,
        "blue_door_position": 13,
        "blue_door_state": 0,
    }
    labels = {
        key: value.clone() for key, value in predicted.items()
    }
    loss = probe.training_loss(logits, labels, torch.ones(1))
    assert torch.isfinite(loss)
    assert float(loss) >= 0


def test_root_macro_does_not_treat_frames_as_independent_units() -> None:
    macro, by_root = probe.group_macro(
        [1, 1, 1, 0],
        ["long", "long", "long", "short"],
    )
    assert by_root == {"long": 1.0, "short": 0.0}
    assert macro == 0.5


def test_earliest_selection_tie_is_not_replaced() -> None:
    assert probe.should_replace_selected(0.5, 0.4)
    assert not probe.should_replace_selected(0.5, 0.5)


def test_paired_confirmation_keeps_identical_sample_denominator() -> None:
    base = {
        "sample_id": "a" * 64,
        "root_id": "root-a",
        "context": "ordinary",
        "true": {field: 0 for field in probe.LABEL_FIELDS},
        "predicted": {field: 0 for field in probe.LABEL_FIELDS},
    }
    new = {
        **base,
        "correct": {field: True for field in probe.METRIC_FIELDS},
    }
    legacy = {
        **base,
        "correct": {
            field: field != "agent_position"
            for field in probe.METRIC_FIELDS
        },
    }
    legacy["correct"]["state_exact"] = False
    metrics, rows = probe._paired_summary([new], [legacy])
    assert metrics["agent_position"]["new_minus_legacy"] == 1.0
    assert metrics["state_exact"]["root_wins"] == 1
    assert rows[0]["sample_id"] == base["sample_id"]
    mismatched = dict(legacy)
    mismatched["sample_id"] = "b" * 64
    with pytest.raises(probe.ProbeContractError, match="denominators"):
        probe._paired_summary([new], [mismatched])


def test_fit_opens_only_train_and_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A corrupt confirmation file cannot influence fitting or selection."""

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        feature_dir = root / "features"
        artifact_dir = root / "artifacts" / "probe_heads"
        result_dir = root / "results"
        for index, split in enumerate(
            ("probe_train", "probe_selection")
        ):
            row = manifest_row(
                root,
                split=split,
                root_id=f"{split}-root",
                orbit_digit=("d" if split == "probe_train" else "e"),
                color=(index + 10, index + 20, index + 30),
            )
            write_manifest(root, split, [row])
            feature_dir.mkdir(parents=True, exist_ok=True)
            np.save(
                feature_dir / f"{split}.npy",
                np.zeros((1, 49, 768), dtype=np.float16),
            )
            (feature_dir / f"{split}.index.json").write_text(
                json.dumps(
                    {
                        "split": split,
                        "sample_ids": [row["sample_id"]],
                        "feature_contract_sha256": (
                            probe.feature_contract_sha256(config())
                        ),
                    }
                ),
                encoding="utf-8",
            )
        confirmation = probe.manifest_path(root, "probe_confirmation")
        confirmation.parent.mkdir(parents=True, exist_ok=True)
        confirmation.write_text("this is deliberately invalid\n", encoding="utf-8")

        original_training_config = probe._training_config

        def short_training_config(value):
            result = dict(original_training_config(value))
            result["steps"] = 1
            result["selection_check_every_steps"] = 1
            return result

        monkeypatch.setattr(probe, "_training_config", short_training_config)
        # The fixed-config validator is tested separately; bypass it only to
        # make this path test one optimizer step rather than 200.
        monkeypatch.setattr(probe, "validate_training_config", lambda value: None)
        result = probe.fit_probe_seed(
            config=config(),
            experiment_root=root,
            feature_dir=feature_dir,
            artifact_dir=artifact_dir,
            result_dir=result_dir,
            seed=probe.PROBE_SEEDS[0],
        )
        assert result["information_not_opened"] == ["probe_confirmation"]
        assert (artifact_dir / f"seed_{probe.PROBE_SEEDS[0]}.pt").is_file()
