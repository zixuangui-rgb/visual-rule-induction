from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
from switchdoor_stage4.config import scientific_config_sha256 as upstream_config_sha256

from switchdoor_stage4b.config import PREDICTOR_IDS, READOUT_IDS, scientific_config_sha256
from switchdoor_stage4b.contracts import ContractError, canonical_sha256, file_sha256
from switchdoor_stage4b.design import Job, development_jobs, stabilization_jobs
from switchdoor_stage4b.model import state_dict_sha256
from switchdoor_stage4b.population import validate_selection_lock_value
from switchdoor_stage4b.selection import (
    _development_metric_coverage,
    _validate_development_metric_payload,
    create_selection_lock,
    development_capsule,
    final_selection,
    initial_selection,
)
from switchdoor_stage4b.training import require_training_scales

SCALE_SHA = "a" * 64


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(2))


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _metric(job: Job, epoch: int, weight_mode: str, *, strong: bool) -> dict[str, object]:
    architecture_key = "broadcast" if job.candidate_id in PREDICTOR_IDS[:3] else job.candidate_id
    lineage = {
        "initial_state_sha256": _digest(
            (architecture_key, job.initialization_seed, job.model_seed)
        ),
        "schedule_sha256": _digest((job.candidate_id, job.order_seed, job.model_seed)),
        "optimizer_steps": epoch * 120,
        "parameter_count": 1000
        + (
            0
            if job.candidate_id in PREDICTOR_IDS[:3]
            else PREDICTOR_IDS.index(job.candidate_id)
            if job.candidate_id
            else 0
        ),
    }
    if job.kind == "predictor":
        oracle = job.arm_id == "oracle_rule_jepa"
        if strong and oracle:
            absolute, delta, assignment = 0.40, 0.35, 0.85
        else:
            absolute, delta, assignment = 0.75, 0.80, 0.50
        metrics: dict[str, object] = {
            "kind": "predictor",
            "candidate_id": job.candidate_id,
            "optimizer_recipe": job.optimizer_recipe,
            "initialization_seed": job.initialization_seed,
            "order_seed": job.order_seed,
            "arm_id": job.arm_id,
            "aggregate": {
                "informative_absolute_nrmse": absolute,
                "informative_rule_delta_nrmse": delta,
                "decoder_free_rule_assignment": assignment,
                "neutral_absolute_nrmse": 0.50,
                "five_action_successor_assignment": 0.80,
                "state_donor_assignment": 0.90,
            },
        }
    elif job.kind == "readout":
        score = {
            READOUT_IDS[0]: 0.90,
            READOUT_IDS[1]: 0.97,
            READOUT_IDS[2]: 0.95,
        }[str(job.readout_id)]
        metrics = {
            "kind": "readout",
            "readout_id": job.readout_id,
            "model_seed": job.model_seed,
            "aggregate": {
                "real_next_first_action_accuracy": score,
                "gold_move_accuracy": score - 0.01,
            },
        }
    else:
        score = 0.82 if job.arm_id == "oracle_rule_policy" else 0.58
        metrics = {
            "kind": "direct_policy",
            "arm_id": job.arm_id,
            "model_seed": job.model_seed,
            "aggregate": {"first_action_accuracy": score},
        }
    identity = (job.job_id, epoch, weight_mode)
    return {
        "schema": "switchdoor-stage4b-development-metrics-v1",
        "protocol_id": "switchdoor-stage4b-stable-rule-action-jepa-selection-v1",
        "scientific_config_sha256": scientific_config_sha256(),
        "job_id": job.job_id,
        "checkpoint_epoch": epoch,
        "weight_mode": weight_mode,
        "checkpoint_sha256": _digest(identity),
        "training_scales_sha256": SCALE_SHA,
        "training_lineage": lineage,
        "development_splits": ["validation", "exposed_confirmation"],
        "development_input_receipts": {
            "validation": {"dataset_sha256": "1" * 64, "latent_sha256": "2" * 64},
            "confirmation": {"dataset_sha256": "3" * 64, "latent_sha256": "4" * 64},
        },
        "confirmation_data_used": False,
        "metrics": metrics,
    }


def _rows_for_jobs(
    jobs: tuple[Job, ...], *, selected: str | None = None
) -> list[dict[str, object]]:
    rows = []
    for job in jobs:
        modes = ("raw", "ema") if job.optimizer_recipe == "stabilized" else ("raw",)
        for epoch in (20, 40):
            if epoch > job.max_epochs:
                continue
            for mode in modes:
                rows.append(
                    _metric(
                        job,
                        epoch,
                        mode,
                        strong=job.kind == "predictor" and job.candidate_id == selected,
                    )
                )
    return rows


def _write_rows(tmp_path: Path, rows: list[dict[str, object]], prefix: str) -> list[Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, row in enumerate(rows):
        path = tmp_path / f"{prefix}_{index:04d}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
        paths.append(path)
    return paths


def _write_upstream_and_scales(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    upstream_root = tmp_path / "upstream"
    audits = upstream_root / "audits"
    audits.mkdir(parents=True)
    transitions = upstream_root / "transitions"
    transitions.mkdir()
    for split in ("train", "validation", "confirmation"):
        (audits / f"dataset_{split}.json").write_text(
            json.dumps({"kind": "dataset", "split": split}), encoding="utf-8"
        )
        (audits / f"latent_cache_{split}.json").write_text(
            json.dumps({"kind": "latent", "split": split}), encoding="utf-8"
        )
    for split, root_count, decision_count in (
        ("validation", 64, 56),
        ("confirmation", 128, 112),
    ):
        (transitions / f"{split}.jsonl").write_text(
            "".join(
                json.dumps(row) + "\n"
                for index in range(root_count)
                for row in (
                    {
                        "root_id": f"{split}_root_{index:03d}",
                        "decision": index < decision_count,
                        "informative_rule_twin": True,
                        "role": "door_state",
                        "gold_action": "MOVE_UP" if index < decision_count else "None",
                    },
                    {
                        "root_id": f"{split}_root_{index:03d}",
                        "decision": False,
                        "informative_rule_twin": False,
                        "role": "other",
                        "gold_action": "None",
                    },
                )
            ),
            encoding="utf-8",
        )
    development_receipts = {
        split: {
            "dataset_sha256": file_sha256(audits / f"dataset_{split}.json"),
            "latent_sha256": file_sha256(audits / f"latent_cache_{split}.json"),
        }
        for split in ("validation", "confirmation")
    }
    scale_path = tmp_path / "training_scales.json"
    scale_path.write_text(
        json.dumps(
            {
                "schema": "switchdoor-stage4b-training-scales-v1",
                "protocol_id": "switchdoor-stage4b-stable-rule-action-jepa-selection-v1",
                "scientific_config_sha256": scientific_config_sha256(),
                "upstream_scientific_config_sha256": upstream_config_sha256(),
                "train_dataset_receipt_sha256": file_sha256(audits / "dataset_train.json"),
                "train_latent_receipt_sha256": file_sha256(audits / "latent_cache_train.json"),
                "train_rows": 15_360,
                "train_rule_pairs": 7_680,
                "informative_rule_pairs": 1_024,
                "residual_rms": 1.0,
                "rule_delta_rms": 1.0,
                "robust_distance_mean": 1.0,
                "robust_distance_std": 1.0,
                "statistics_use_train_only": True,
            }
        ),
        encoding="utf-8",
    )
    return upstream_root, scale_path, development_receipts


def _complete_metric_payload(row: dict[str, object]) -> None:
    metrics = row["metrics"]
    assert isinstance(metrics, dict)
    aggregate = metrics["aggregate"]
    assert isinstance(aggregate, dict)
    if metrics["kind"] == "predictor":
        aggregate.update(
            {
                "neutral_false_rule_contrast": 0.1,
                "predicted_rule_contrast": 0.2,
                "true_rule_contrast": 0.3,
            }
        )
        root_ids = [
            *[f"validation_root_{index:03d}" for index in range(64)],
            *[f"confirmation_root_{index:03d}" for index in range(128)],
        ]
    elif metrics["kind"] == "readout":
        aggregate.update(
            {
                "false_interact_rate_when_gold_move": 0.02,
                "gold_minus_best_other_margin": 0.1,
                "gold_minus_interact_margin": 0.1,
            }
        )
        root_ids = [
            *[f"validation_root_{index:03d}" for index in range(56)],
            *[f"confirmation_root_{index:03d}" for index in range(112)],
        ]
    else:
        root_ids = [
            *[f"validation_root_{index:03d}" for index in range(56)],
            *[f"confirmation_root_{index:03d}" for index in range(112)],
        ]
    metrics["root_count"] = len(root_ids)
    metrics["root_metrics"] = {root_id: dict(aggregate) for root_id in root_ids}
    if metrics["kind"] == "predictor":
        for split, start in (("validation", 56), ("confirmation", 112)):
            limit = 64 if split == "validation" else 128
            for index in range(start, limit):
                metrics["root_metrics"][f"{split}_root_{index:03d}"].pop(
                    "five_action_successor_assignment"
                )


def _materialize_development_artifacts(
    rows: list[dict[str, object]],
    jobs: tuple[Job, ...],
    *,
    artifact_root: Path,
    scale_sha: str,
    scale_values: dict[str, float],
    development_receipts: dict[str, object],
) -> None:
    by_job: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_job.setdefault(str(row["job_id"]), []).append(row)
    counter = 0
    for job in jobs:
        job_rows = by_job[job.job_id]
        seed = job.initialization_seed if job.kind == "predictor" else job.model_seed
        assert seed is not None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            initial_model = _TinyModel()
        initial_sha = state_dict_sha256(initial_model.state_dict())
        steps_per_epoch = (
            120
            if job.kind == "predictor"
            or (job.kind == "readout" and job.readout_id != READOUT_IDS[2])
            else 10
        )
        checkpoint_rows = []
        for row in job_rows:
            _complete_metric_payload(row)
            row["training_scales_sha256"] = scale_sha
            row["development_input_receipts"] = development_receipts
            lineage = row["training_lineage"]
            assert isinstance(lineage, dict)
            lineage["initial_state_sha256"] = initial_sha
            lineage["parameter_count"] = 2
            lineage["optimizer_steps"] = int(row["checkpoint_epoch"]) * steps_per_epoch
            checkpoint_path = (
                artifact_root
                / "checkpoints"
                / job.job_id
                / f"epoch_{row['checkpoint_epoch']}_{row['weight_mode']}.pt"
            )
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            counter += 1
            model_state = {"weight": torch.tensor([float(counter + 100), float(counter + 200)])}
            torch.save(
                {
                    "protocol_id": "switchdoor-stage4b-stable-rule-action-jepa-selection-v1",
                    "scientific_config_sha256": scientific_config_sha256(),
                    "job": job.to_dict(),
                    "epoch": row["checkpoint_epoch"],
                    "weight_mode": row["weight_mode"],
                    "training_scales_sha256": scale_sha,
                    "residual_scale": scale_values["residual_rms"],
                    "rule_delta_scale": scale_values["rule_delta_rms"],
                    "robust_distance_mean": scale_values["robust_distance_mean"],
                    "robust_distance_std": scale_values["robust_distance_std"],
                    "training_lineage": lineage,
                    "model_state": model_state,
                },
                checkpoint_path,
            )
            row["checkpoint_sha256"] = file_sha256(checkpoint_path)
            checkpoint_rows.append(
                {
                    "epoch": row["checkpoint_epoch"],
                    "weight_mode": row["weight_mode"],
                    "path": str(checkpoint_path.resolve()),
                    "model_state_sha256": state_dict_sha256(model_state),
                }
            )
        first_lineage = job_rows[0]["training_lineage"]
        assert isinstance(first_lineage, dict)
        details: dict[str, object] = {
            "parameter_count": 2,
            "initial_state_sha256": initial_sha,
            "schedule_sha256": first_lineage["schedule_sha256"],
            "optimizer_steps": max(
                int(row["training_lineage"]["optimizer_steps"]) for row in job_rows
            ),
            "checkpoints": checkpoint_rows,
            "trace": [
                {"epoch": epoch, "train_loss": 1.0 / epoch}
                for epoch in range(1, job.max_epochs + 1)
            ],
        }
        if job.kind == "readout" and job.readout_id != READOUT_IDS[2]:
            details["training_examples"] = 15_360
        elif job.kind in {"readout", "direct_policy"}:
            details["training_examples"] = 1_280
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
                    "scales": scale_values,
                    "details": details,
                }
            ),
            encoding="utf-8",
        )


def _full_selection(tmp_path: Path) -> tuple[list[Path], dict[str, object], dict[str, object]]:
    initial_rows = _rows_for_jobs(development_jobs(), selected=PREDICTOR_IDS[2])
    initial_paths = _write_rows(tmp_path, initial_rows, "initial")
    initial = initial_selection(initial_paths)
    stable_rows = _rows_for_jobs(stabilization_jobs(PREDICTOR_IDS[2]), selected=PREDICTOR_IDS[2])
    stable_paths = _write_rows(tmp_path, stable_rows, "stable")
    all_paths = [*initial_paths, *stable_paths]
    final = final_selection(initial, all_paths)
    return all_paths, initial, final


def test_two_stage_selection_is_exact_deterministic_and_confirmation_free(
    tmp_path: Path,
) -> None:
    paths, initial, final = _full_selection(tmp_path)
    assert len(paths) == 396
    assert initial["provisional_predictor"]["candidate_id"] == PREDICTOR_IDS[2]
    assert initial["selected_readout"]["readout_id"] == READOUT_IDS[1]
    assert len(initial["direct_policy_diagnostics"]) == 4
    assert final["selected_pipeline"]["candidate_id"] == PREDICTOR_IDS[2]
    assert final["selected_pipeline"]["readout_id"] == READOUT_IDS[1]
    assert final["fresh_confirmation_used"] is False


def test_selection_rejects_missing_metric_scale_or_arm_lineage(tmp_path: Path) -> None:
    rows = _rows_for_jobs(development_jobs(), selected=PREDICTOR_IDS[2])
    with pytest.raises(ContractError, match="exact registered Cartesian"):
        initial_selection(_write_rows(tmp_path / "missing", rows[:-1], "metric"))

    wrong_scale = copy.deepcopy(rows)
    wrong_scale[-1]["training_scales_sha256"] = "b" * 64
    with pytest.raises(ContractError, match="shared training-scale"):
        initial_selection(_write_rows(tmp_path / "scale", wrong_scale, "metric"))

    wrong_lineage = copy.deepcopy(rows)
    target = next(
        row
        for row in wrong_lineage
        if row["metrics"]["kind"] == "predictor" and row["metrics"]["arm_id"] == "rule_blind_jepa"
    )
    target["training_lineage"]["schedule_sha256"] = "c" * 64
    with pytest.raises(ContractError, match="lineage is not paired"):
        initial_selection(_write_rows(tmp_path / "lineage", wrong_lineage, "metric"))

    wrong_broadcast_initial = copy.deepcopy(rows)
    init_seed = development_jobs()[0].initialization_seed
    for row in wrong_broadcast_initial:
        if (
            row["metrics"].get("kind") == "predictor"
            and row["metrics"].get("candidate_id") == PREDICTOR_IDS[1]
            and row["metrics"].get("initialization_seed") == init_seed
        ):
            row["training_lineage"]["initial_state_sha256"] = "d" * 64
    with pytest.raises(ContractError, match="P0/P1/P2 do not share"):
        initial_selection(
            _write_rows(tmp_path / "broadcast_initial", wrong_broadcast_initial, "metric")
        )


def test_metric_payload_rejects_one_root_selection_denominator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "switchdoor_stage4b.selection.require_dataset_receipt", lambda split, root: {}
    )
    monkeypatch.setattr(
        "switchdoor_stage4b.selection.require_latent_receipt", lambda split, root: {}
    )
    upstream_root, _scale_path, _development_receipts = _write_upstream_and_scales(tmp_path)
    job = next(job for job in development_jobs() if job.kind == "predictor")
    row = _metric(job, 20, "raw", strong=True)
    _complete_metric_payload(row)
    metrics = row["metrics"]
    assert isinstance(metrics, dict)
    root_metrics = metrics["root_metrics"]
    assert isinstance(root_metrics, dict)
    root_metrics["validation_root_000"].pop("informative_rule_delta_nrmse")
    coverage = _development_metric_coverage(upstream_root)
    with pytest.raises(ContractError, match="registered root denominator"):
        _validate_development_metric_payload(row, job, coverage["predictor"])


def test_training_scale_lock_recomputes_frozen_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream_root, scale_path, _development_receipts = _write_upstream_and_scales(tmp_path)
    expected = json.loads(scale_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(
        "switchdoor_stage4b.training._training_scale_receipt", lambda _root: expected
    )
    require_training_scales(scale_path, upstream_artifact_root=upstream_root, recompute=True)
    forged = dict(expected)
    forged["residual_rms"] = 1e-300
    scale_path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(ContractError, match="do not match the frozen train data"):
        require_training_scales(scale_path, upstream_artifact_root=upstream_root, recompute=True)


def test_selection_lock_recomputes_winner(tmp_path: Path) -> None:
    paths, _initial, final = _full_selection(tmp_path)
    forged = copy.deepcopy(final)
    forged["selected_pipeline"]["candidate_id"] = PREDICTOR_IDS[-1]
    with pytest.raises(ContractError, match="not derivable"):
        create_selection_lock(
            forged,
            metric_paths=paths,
            artifact_root=tmp_path / "artifacts",
            upstream_artifact_root=tmp_path / "upstream",
            training_scales=tmp_path / "training_scales.json",
            output_path=tmp_path / "forged_lock.json",
        )


def test_selection_lock_binds_real_receipts_checkpoints_and_scale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "switchdoor_stage4b.selection.build_predictor", lambda candidate_id, config: _TinyModel()
    )
    monkeypatch.setattr("switchdoor_stage4b.selection.build_readout", lambda config: _TinyModel())
    monkeypatch.setattr("switchdoor_stage4b.selection.DirectPolicy", lambda config: _TinyModel())
    monkeypatch.setattr(
        "switchdoor_stage4b.selection.require_dataset_receipt", lambda split, root: {}
    )
    monkeypatch.setattr(
        "switchdoor_stage4b.selection.require_latent_receipt", lambda split, root: {}
    )
    monkeypatch.setattr(
        "switchdoor_stage4b.training.training_denominators",
        lambda _root: {
            "train_rows": 15_360,
            "rule_pairs": 7_680,
            "unique_successor_frames": 15_360,
            "decision_cells": 1_280,
        },
    )
    monkeypatch.setattr(
        "switchdoor_stage4b.training.expected_schedule_sha",
        lambda job, _root: _digest((job.candidate_id, job.order_seed, job.model_seed)),
    )
    upstream_root, scale_path, development_receipts = _write_upstream_and_scales(tmp_path)
    scale_sha = file_sha256(scale_path)
    scale_receipt = json.loads(scale_path.read_text(encoding="utf-8"))
    scale_values = {
        key: float(scale_receipt[key])
        for key in (
            "residual_rms",
            "rule_delta_rms",
            "robust_distance_mean",
            "robust_distance_std",
        )
    }
    monkeypatch.setattr(
        "switchdoor_stage4b.training._training_scale_receipt", lambda _root: scale_receipt
    )
    development = development_jobs()
    stabilization = stabilization_jobs(PREDICTOR_IDS[2])
    initial_rows = _rows_for_jobs(development, selected=PREDICTOR_IDS[2])
    stable_rows = _rows_for_jobs(stabilization, selected=PREDICTOR_IDS[2])
    artifact_root = tmp_path / "artifacts"
    _materialize_development_artifacts(
        [*initial_rows, *stable_rows],
        (*development, *stabilization),
        artifact_root=artifact_root,
        scale_sha=scale_sha,
        scale_values=scale_values,
        development_receipts=development_receipts,
    )
    initial_paths = _write_rows(tmp_path / "metrics", initial_rows, "initial")
    stable_paths = _write_rows(tmp_path / "metrics", stable_rows, "stable")
    all_paths = [*initial_paths, *stable_paths]
    initial = initial_selection(initial_paths)
    final = final_selection(initial, all_paths)
    first_job = min((*development, *stabilization), key=lambda item: item.job_id)
    first_receipt_path = artifact_root / "job_receipts" / f"{first_job.job_id}.json"
    first_receipt = json.loads(first_receipt_path.read_text(encoding="utf-8"))
    forged_receipt = copy.deepcopy(first_receipt)
    forged_receipt["scales"]["residual_rms"] = 2.0
    first_receipt_path.write_text(json.dumps(forged_receipt), encoding="utf-8")
    with pytest.raises(ContractError, match="job receipt changed"):
        create_selection_lock(
            final,
            metric_paths=all_paths,
            artifact_root=artifact_root,
            upstream_artifact_root=upstream_root,
            training_scales=scale_path,
            output_path=tmp_path / "forged_scale_lock.json",
        )
    first_receipt_path.write_text(json.dumps(first_receipt), encoding="utf-8")
    lock = create_selection_lock(
        final,
        metric_paths=all_paths,
        artifact_root=artifact_root,
        upstream_artifact_root=upstream_root,
        training_scales=scale_path,
        output_path=tmp_path / "selection_lock.json",
    )
    assert len(lock["development_job_receipts"]) == 174
    assert len(lock["development_checkpoint_receipts"]) == 396
    assert validate_selection_lock_value(lock) == lock
    capsule = development_capsule(lock)
    assert len(capsule["optimizer_refinement_rows"]) == 6
    assert len(capsule["direct_policy_diagnostics"]) == 4
    assert str(artifact_root.resolve()) not in json.dumps(capsule)

    checkpoint = Path(
        lock["development_checkpoint_receipts"][0]["checkpoint_server_internal_path_record"]
    )
    checkpoint.write_bytes(b"tampered")
    with pytest.raises(ContractError, match="checkpoint"):
        validate_selection_lock_value(lock)
