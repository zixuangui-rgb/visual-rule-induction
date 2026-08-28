from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from switchdoor_stage4.config import scientific_config_sha256 as upstream_config_sha256

from switchdoor_stage4b.config import scientific_config_sha256
from switchdoor_stage4b.contracts import ContractError, canonical_sha256
from switchdoor_stage4b.design import Job
from switchdoor_stage4b.freeze import _validate_confirmation_job_artifacts
from switchdoor_stage4b.model import state_dict_sha256


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(2))


def _write_confirmation_job(artifact_root: Path, job: Job) -> tuple[Path, dict[str, float]]:
    scale_sha = "a" * 64
    scales = {
        "residual_rms": 1.0,
        "rule_delta_rms": 2.0,
        "robust_distance_mean": 3.0,
        "robust_distance_std": 4.0,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(job.model_seed))
        initial_model = _TinyModel()
    initial_sha = state_dict_sha256(initial_model.state_dict())
    schedule_sha = "b" * 64
    checkpoint_rows = []
    for epoch in (20, 40):
        checkpoint_path = artifact_root / "checkpoints" / job.job_id / f"epoch_{epoch}_raw.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        state = {"weight": torch.tensor([float(epoch), float(epoch + 1)])}
        torch.save(
            {
                "protocol_id": "switchdoor-stage4b-stable-rule-action-jepa-selection-v1",
                "scientific_config_sha256": scientific_config_sha256(),
                "job": job.to_dict(),
                "epoch": epoch,
                "weight_mode": "raw",
                "training_scales_sha256": scale_sha,
                "residual_scale": scales["residual_rms"],
                "rule_delta_scale": scales["rule_delta_rms"],
                "robust_distance_mean": scales["robust_distance_mean"],
                "robust_distance_std": scales["robust_distance_std"],
                "training_lineage": {
                    "initial_state_sha256": initial_sha,
                    "schedule_sha256": schedule_sha,
                    "optimizer_steps": epoch * 10,
                    "parameter_count": 2,
                },
                "model_state": state,
            },
            checkpoint_path,
        )
        checkpoint_rows.append(
            {
                "epoch": epoch,
                "weight_mode": "raw",
                "path": str(checkpoint_path.resolve()),
                "model_state_sha256": state_dict_sha256(state),
            }
        )
    receipt_path = artifact_root / "job_receipts" / f"{job.job_id}.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(
            {
                "schema": "switchdoor-stage4b-training-job-v1",
                "protocol_id": "switchdoor-stage4b-stable-rule-action-jepa-selection-v1",
                "scientific_config_sha256": scientific_config_sha256(),
                "upstream_scientific_config_sha256": upstream_config_sha256(),
                "job": job.to_dict(),
                "job_identity_sha256": canonical_sha256(job.to_dict()),
                "training_scales_sha256": scale_sha,
                "scales": scales,
                "details": {
                    "training_examples": 1_280,
                    "parameter_count": 2,
                    "initial_state_sha256": initial_sha,
                    "schedule_sha256": schedule_sha,
                    "optimizer_steps": 400,
                    "checkpoints": checkpoint_rows,
                    "trace": [
                        {"epoch": epoch, "train_loss": 1.0 / epoch} for epoch in range(1, 41)
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    return artifact_root / "checkpoints" / job.job_id / "epoch_40_raw.pt", scales


def test_confirmation_audit_requires_every_registered_checkpoint_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = Job(
        job_id="confirm_readout__reference__V0_gamma_distance_mse__s7",
        phase="locked_confirmation",
        kind="readout",
        readout_id="V0_gamma_distance_mse",
        model_seed=7,
        max_epochs=40,
    )
    missing_target, scales = _write_confirmation_job(tmp_path, job)
    monkeypatch.setattr("switchdoor_stage4b.freeze._registered_model", lambda _job: _TinyModel())
    monkeypatch.setattr(
        "switchdoor_stage4b.freeze.expected_schedule_sha", lambda _job, _root: "b" * 64
    )
    denominators = {
        "train_rows": 15_360,
        "rule_pairs": 7_680,
        "unique_successor_frames": 1_280,
        "decision_cells": 1_280,
    }
    _validate_confirmation_job_artifacts(
        job,
        artifact_root=tmp_path,
        expected_scale_sha256="a" * 64,
        expected_scales=scales,
        denominators=denominators,
        upstream_artifact_root=tmp_path,
    )
    receipt_path = tmp_path / "job_receipts" / f"{job.job_id}.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["details"]["training_examples"] = 1
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ContractError, match="readout training denominator"):
        _validate_confirmation_job_artifacts(
            job,
            artifact_root=tmp_path,
            expected_scale_sha256="a" * 64,
            expected_scales=scales,
            denominators=denominators,
            upstream_artifact_root=tmp_path,
        )
    receipt["details"]["training_examples"] = 1_280
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    missing_target.unlink()
    with pytest.raises(ContractError, match="checkpoint file is missing"):
        _validate_confirmation_job_artifacts(
            job,
            artifact_root=tmp_path,
            expected_scale_sha256="a" * 64,
            expected_scales=scales,
            denominators=denominators,
            upstream_artifact_root=tmp_path,
        )
