"""Bind the selected pipeline, fresh data and confirmation checkpoints before scoring."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from switchdoor_stage4.config import scientific_config_sha256 as upstream_config_sha256

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, canonical_json_bytes, canonical_sha256, file_sha256, read_json
from .design import Job, confirmation_jobs
from .model import build_predictor, build_readout, parameter_count, state_dict_sha256
from .population import (
    artifact_paths,
    require_confirmation_dataset,
    require_confirmation_latents,
    validate_selection_lock,
    validate_selection_lock_value,
)
from .training import expected_schedule_sha, expected_training_contract, training_denominators


def _checkpoint_choice(job: Job, selection: dict[str, Any]) -> tuple[int, str, str]:
    selected = selection["selected_pipeline"]
    if job.kind == "predictor":
        role = "reference" if "__reference__" in job.job_id else "selected"
        if role == "reference":
            return 20, "raw", role
        return int(selected["checkpoint_epoch"]), str(selected["weight_mode"]), role
    if job.kind == "readout":
        role = "reference" if "__reference__" in job.job_id else "selected"
        if role == "reference":
            return 20, "raw", role
        return (
            int(selected["readout_checkpoint_epoch"]),
            str(selected["readout_weight_mode"]),
            role,
        )
    raise ContractError("confirmation freeze encountered a non-confirmation job kind")


def _registered_model(job: Job) -> torch.nn.Module:
    if job.kind == "predictor" and job.candidate_id is not None:
        return build_predictor(job.candidate_id, load_config()["predictor_model"])
    if job.kind == "readout" and job.readout_id is not None:
        return build_readout(load_config()["readout_model"])
    raise ContractError("confirmation job does not name a registered model")


def _model_key_and_seed(job: Job) -> tuple[tuple[str, str], int]:
    if (
        job.kind == "predictor"
        and job.candidate_id is not None
        and job.initialization_seed is not None
    ):
        return (job.kind, job.candidate_id), int(job.initialization_seed)
    if job.kind == "readout" and job.model_seed is not None:
        return (job.kind, "shared_scalar_readout"), int(job.model_seed)
    raise ContractError("confirmation job lacks its model initialization seed")


def _validate_confirmation_job_artifacts(
    job: Job,
    *,
    artifact_root: str | Path,
    expected_scale_sha256: str,
    expected_scales: dict[str, Any],
    denominators: dict[str, int],
    upstream_artifact_root: str | Path,
) -> tuple[Path, dict[str, Any], dict[tuple[int, str], dict[str, Any]]]:
    """Validate the full registered training trajectory, not only the chosen checkpoint."""

    paths = artifact_paths(artifact_root)
    receipt_path = paths["job_receipts"] / f"{job.job_id}.json"
    receipt = read_json(receipt_path)
    details = receipt.get("details")
    scales = receipt.get("scales")
    if (
        receipt.get("schema") != "switchdoor-stage4b-training-job-v1"
        or receipt.get("protocol_id") != load_config()["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("upstream_scientific_config_sha256") != upstream_config_sha256()
        or receipt.get("job") != job.to_dict()
        or receipt.get("job_identity_sha256") != canonical_sha256(job.to_dict())
        or receipt.get("training_scales_sha256") != expected_scale_sha256
        or not isinstance(details, dict)
        or not isinstance(scales, dict)
    ):
        raise ContractError(f"confirmation job receipt changed: {job.job_id}")
    scale_names = (
        "residual_rms",
        "rule_delta_rms",
        "robust_distance_mean",
        "robust_distance_std",
    )
    if {key: scales.get(key) for key in scale_names} != {
        key: expected_scales.get(key) for key in scale_names
    } or any(
        isinstance(scales.get(key), bool)
        or not isinstance(scales.get(key), (int, float))
        or not math.isfinite(float(scales[key]))
        for key in scale_names
    ):
        raise ContractError("confirmation job receipt has invalid training scales")

    expected_examples, expected_steps_per_epoch = expected_training_contract(job, denominators)
    registered_schedule_sha256 = expected_schedule_sha(job, upstream_artifact_root)
    if job.kind == "readout" and details.get("training_examples") != expected_examples:
        raise ContractError("confirmation readout training denominator changed")
    trace = details.get("trace")
    if (
        details.get("optimizer_steps") != job.max_epochs * expected_steps_per_epoch
        or not isinstance(trace, list)
        or len(trace) != job.max_epochs
        or [item.get("epoch") for item in trace if isinstance(item, dict)]
        != list(range(1, job.max_epochs + 1))
        or any(
            not isinstance(item, dict)
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                for key, value in item.items()
                if key != "epoch"
            )
            for item in trace
        )
    ):
        raise ContractError("confirmation training trace or optimizer denominator changed")

    checkpoint_rows = details.get("checkpoints")
    if not isinstance(checkpoint_rows, list):
        raise ContractError("confirmation job checkpoint receipt is malformed")
    expected_checkpoint_keys = {
        (epoch, mode)
        for epoch in load_config()["training"]["registered_checkpoint_epochs"]
        if epoch <= job.max_epochs
        for mode in (("raw", "ema") if job.optimizer_recipe == "stabilized" else ("raw",))
    }
    try:
        by_key = {(int(item["epoch"]), str(item["weight_mode"])): item for item in checkpoint_rows}
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("confirmation job checkpoint receipt is malformed") from exc
    if set(by_key) != expected_checkpoint_keys or len(by_key) != len(checkpoint_rows):
        raise ContractError("confirmation job checkpoint roster changed")

    _, model_seed = _model_key_and_seed(job)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_seed)
        model = _registered_model(job)
    expected_initial_sha = state_dict_sha256(model.state_dict())
    expected_parameters = parameter_count(model)
    if (
        details.get("initial_state_sha256") != expected_initial_sha
        or details.get("parameter_count") != expected_parameters
        or details.get("schedule_sha256") != registered_schedule_sha256
    ):
        raise ContractError("confirmation job model initialization changed")

    validated: dict[tuple[int, str], dict[str, Any]] = {}
    for key, checkpoint_row in by_key.items():
        epoch, weight_mode = key
        checkpoint_path = paths["checkpoints"] / job.job_id / f"epoch_{epoch}_{weight_mode}.pt"
        if (
            Path(str(checkpoint_row.get("path"))).resolve() != checkpoint_path.resolve()
            or not checkpoint_path.is_file()
        ):
            raise ContractError("confirmation registered checkpoint file is missing")
        try:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ContractError("cannot load a registered confirmation checkpoint") from exc
        lineage = payload.get("training_lineage") if isinstance(payload, dict) else None
        if (
            not isinstance(payload, dict)
            or payload.get("protocol_id") != load_config()["protocol_id"]
            or payload.get("scientific_config_sha256") != scientific_config_sha256()
            or payload.get("job") != job.to_dict()
            or payload.get("epoch") != epoch
            or payload.get("weight_mode") != weight_mode
            or payload.get("training_scales_sha256") != expected_scale_sha256
            or payload.get("residual_scale") != scales["residual_rms"]
            or payload.get("rule_delta_scale") != scales["rule_delta_rms"]
            or payload.get("robust_distance_mean") != scales["robust_distance_mean"]
            or payload.get("robust_distance_std") != scales["robust_distance_std"]
            or not isinstance(lineage, dict)
            or lineage.get("initial_state_sha256") != expected_initial_sha
            or lineage.get("schedule_sha256") != details["schedule_sha256"]
            or lineage.get("optimizer_steps") != epoch * expected_steps_per_epoch
            or lineage.get("parameter_count") != expected_parameters
            or not isinstance(payload.get("model_state"), dict)
            or state_dict_sha256(payload["model_state"]) != checkpoint_row.get("model_state_sha256")
        ):
            raise ContractError("confirmation registered checkpoint lineage changed")
        try:
            model.load_state_dict(payload["model_state"], strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ContractError(
                "confirmation checkpoint does not fit its registered model"
            ) from exc
        if state_dict_sha256(payload["model_state"]) == expected_initial_sha or any(
            not torch.isfinite(tensor).all()
            for tensor in payload["model_state"].values()
            if isinstance(tensor, torch.Tensor)
        ):
            raise ContractError("confirmation checkpoint is non-finite or still initial")
        validated[key] = {
            "path": checkpoint_path,
            "payload": payload,
            "model_state_sha256": checkpoint_row["model_state_sha256"],
        }
    return receipt_path, receipt, validated


def create_confirmation_freeze(
    artifact_root: str | Path,
    *,
    selection_lock: str | Path,
    output_path: str | Path,
    runtime_record: dict[str, Any],
) -> dict[str, Any]:
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("refusing to overwrite confirmation freeze")
    selection = validate_selection_lock(selection_lock)
    dataset = require_confirmation_dataset(artifact_root)
    paths = artifact_paths(artifact_root)
    selection_sha = file_sha256(selection_lock)
    if (
        dataset.get("selection_lock_sha256") != selection_sha
        or dataset.get("selection_lock_winner_id") != selection["selected_pipeline"]["candidate_id"]
    ):
        raise ContractError("fresh confirmation data belongs to a different selection lock")
    latent_receipt = require_confirmation_latents(artifact_root)
    if (
        latent_receipt.get("protocol_id") != load_config()["protocol_id"]
        or latent_receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or latent_receipt.get("unique_frames") != dataset["unique_frames"]
        or latent_receipt.get("dataset_receipt_sha256")
        != file_sha256(paths["audits"] / "dataset_confirmation.json")
    ):
        raise ContractError("fresh latent cache is not bound to the confirmation dataset")

    expected_jobs = confirmation_jobs(selection)
    expected_scales = read_json(selection["training_scales_receipt"]["server_internal_path_record"])
    denominators = training_denominators(
        selection["upstream_artifact_root_server_internal_path_record"]
    )
    upstream_artifact_root = selection["upstream_artifact_root_server_internal_path_record"]
    registry = []
    training_scales_sha256: str | None = None
    for job in expected_jobs:
        job_scale_sha = str(selection["training_scales_sha256"])
        receipt_path, _receipt, checkpoints = _validate_confirmation_job_artifacts(
            job,
            artifact_root=artifact_root,
            expected_scale_sha256=job_scale_sha,
            expected_scales=expected_scales,
            denominators=denominators,
            upstream_artifact_root=upstream_artifact_root,
        )
        if training_scales_sha256 is None:
            training_scales_sha256 = job_scale_sha
        elif training_scales_sha256 != job_scale_sha:
            raise ContractError("confirmation jobs used different training-scale receipts")
        epoch, weight_mode, role = _checkpoint_choice(job, selection)
        candidate = checkpoints.get((epoch, weight_mode))
        if candidate is None:
            raise ContractError(f"confirmation checkpoint choice is missing: {job.job_id}")
        checkpoint_path = candidate["path"]
        registry.append(
            {
                "job_id": job.job_id,
                "kind": job.kind,
                "role": role,
                "arm_id": job.arm_id,
                "candidate_id": job.candidate_id,
                "readout_id": job.readout_id,
                "initialization_seed": job.initialization_seed,
                "order_seed": job.order_seed,
                "model_seed": job.model_seed,
                "checkpoint_epoch": epoch,
                "weight_mode": weight_mode,
                "checkpoint_path_record": str(checkpoint_path.resolve()),
                "checkpoint_sha256": file_sha256(checkpoint_path),
                "model_state_sha256": candidate["model_state_sha256"],
                "job_receipt_sha256": file_sha256(receipt_path),
                "training_scales_sha256": job_scale_sha,
            }
        )
    value = {
        "schema": "switchdoor-stage4b-confirmation-freeze-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "selection_lock_sha256": selection_sha,
        "selection_lock": selection,
        "dataset_receipt_sha256": file_sha256(paths["audits"] / "dataset_confirmation.json"),
        "latent_receipt_sha256": file_sha256(paths["audits"] / "latent_cache_confirmation.json"),
        "checkpoint_registry": registry,
        "checkpoint_count": len(registry),
        "training_scales_sha256": training_scales_sha256,
        "runtime_record": runtime_record,
        "runtime_adaptation_is_not_scientific": True,
        "source_git_clean_required": False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(value) + b"\n")
    return value


def validate_confirmation_freeze(
    path: str | Path, *, artifact_root: str | Path | None = None
) -> dict[str, Any]:
    value = read_json(path)
    if (
        value.get("schema") != "switchdoor-stage4b-confirmation-freeze-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or not isinstance(value.get("checkpoint_registry"), list)
    ):
        raise ContractError("confirmation freeze is malformed")
    selection = value.get("selection_lock")
    if not isinstance(selection, dict):
        raise ContractError("embedded selection lock changed after freezing")
    selection = validate_selection_lock_value(selection)
    if (
        value.get("selection_lock_sha256")
        != hashlib.sha256(canonical_json_bytes(selection) + b"\n").hexdigest()
    ):
        raise ContractError("embedded selection lock changed after freezing")
    if artifact_root is not None:
        paths = artifact_paths(artifact_root)
        dataset = require_confirmation_dataset(artifact_root)
        latents = require_confirmation_latents(artifact_root)
        if value.get("dataset_receipt_sha256") != file_sha256(
            paths["audits"] / "dataset_confirmation.json"
        ) or value.get("latent_receipt_sha256") != file_sha256(
            paths["audits"] / "latent_cache_confirmation.json"
        ):
            raise ContractError("confirmation data changed after freeze")
        if (
            dataset.get("selection_lock_sha256") != value["selection_lock_sha256"]
            or latents.get("dataset_receipt_sha256") != value["dataset_receipt_sha256"]
        ):
            raise ContractError("confirmation data is not bound to the frozen selection")
    expected = confirmation_jobs(selection)
    expected_by_id = {job.job_id: job for job in expected}
    registry = value["checkpoint_registry"]
    if (
        value.get("checkpoint_count") != len(expected)
        or len(registry) != len(expected)
        or {row.get("job_id") for row in registry} != set(expected_by_id)
    ):
        raise ContractError("confirmation checkpoint roster changed")
    if (
        not isinstance(value.get("training_scales_sha256"), str)
        or len(value["training_scales_sha256"]) != 64
        or value["training_scales_sha256"] != selection.get("training_scales_sha256")
        or {row.get("training_scales_sha256") for row in registry}
        != {value["training_scales_sha256"]}
    ):
        raise ContractError("confirmation jobs do not share one training-scale receipt")
    validated_artifacts: dict[
        str, tuple[Path, dict[str, Any], dict[tuple[int, str], dict[str, Any]]]
    ] = {}
    if artifact_root is not None:
        expected_scales = read_json(
            selection["training_scales_receipt"]["server_internal_path_record"]
        )
        denominators = training_denominators(
            selection["upstream_artifact_root_server_internal_path_record"]
        )
        validated_artifacts = {
            job.job_id: _validate_confirmation_job_artifacts(
                job,
                artifact_root=artifact_root,
                expected_scale_sha256=value["training_scales_sha256"],
                expected_scales=expected_scales,
                denominators=denominators,
                upstream_artifact_root=selection[
                    "upstream_artifact_root_server_internal_path_record"
                ],
            )
            for job in expected
        }
    paired_lineages: dict[tuple[Any, ...], dict[str, tuple[Any, ...]]] = defaultdict(dict)
    initialization_hashes: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    model_templates: dict[tuple[str, str], torch.nn.Module] = {}
    initial_states: dict[tuple[tuple[str, str], int], tuple[str, int]] = {}
    for row in registry:
        job = expected_by_id[str(row["job_id"])]
        epoch, weight_mode, role = _checkpoint_choice(job, selection)
        expected_fields = {
            "kind": job.kind,
            "role": role,
            "arm_id": job.arm_id,
            "candidate_id": job.candidate_id,
            "readout_id": job.readout_id,
            "initialization_seed": job.initialization_seed,
            "order_seed": job.order_seed,
            "model_seed": job.model_seed,
            "checkpoint_epoch": epoch,
            "weight_mode": weight_mode,
        }
        if any(row.get(key) != expected_value for key, expected_value in expected_fields.items()):
            raise ContractError("confirmation checkpoint metadata changed after freeze")
        checkpoint = Path(str(row["checkpoint_path_record"]))
        if not checkpoint.is_file() or file_sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ContractError("confirmation checkpoint changed after freeze")
        try:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ContractError("cannot load a frozen confirmation checkpoint") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("protocol_id") != load_config()["protocol_id"]
            or payload.get("scientific_config_sha256") != scientific_config_sha256()
            or payload.get("job") != job.to_dict()
            or payload.get("epoch") != epoch
            or payload.get("weight_mode") != weight_mode
            or payload.get("training_scales_sha256") != value["training_scales_sha256"]
            or not isinstance(payload.get("training_lineage"), dict)
            or not isinstance(payload.get("model_state"), dict)
            or state_dict_sha256(payload["model_state"]) != row.get("model_state_sha256")
        ):
            raise ContractError("frozen checkpoint contents differ from their registered job")
        model_key, model_seed = _model_key_and_seed(job)
        if model_key not in model_templates:
            model_templates[model_key] = _registered_model(job)
        template = model_templates[model_key]
        initial_key = (model_key, model_seed)
        if initial_key not in initial_states:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(model_seed)
                initial_model = _registered_model(job)
            initial_states[initial_key] = (
                state_dict_sha256(initial_model.state_dict()),
                parameter_count(initial_model),
            )
        expected_initial_sha, expected_parameters = initial_states[initial_key]
        try:
            template.load_state_dict(payload["model_state"], strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ContractError(
                "confirmation checkpoint does not fit its registered model"
            ) from exc
        if (
            payload["training_lineage"].get("initial_state_sha256") != expected_initial_sha
            or payload["training_lineage"].get("parameter_count") != expected_parameters
            or parameter_count(template) != expected_parameters
            or state_dict_sha256(payload["model_state"]) == expected_initial_sha
            or any(
                not torch.isfinite(tensor).all()
                for tensor in payload["model_state"].values()
                if isinstance(tensor, torch.Tensor)
            )
        ):
            raise ContractError("confirmation checkpoint model lineage changed")
        if job.kind == "predictor":
            lineage = payload["training_lineage"]
            pair_key = (
                role,
                job.candidate_id,
                job.optimizer_recipe,
                job.initialization_seed,
                job.order_seed,
                epoch,
                weight_mode,
            )
            paired_lineages[pair_key][str(job.arm_id)] = tuple(
                lineage.get(key)
                for key in (
                    "initial_state_sha256",
                    "schedule_sha256",
                    "optimizer_steps",
                    "parameter_count",
                )
            )
            initialization_hashes[(role, job.candidate_id, job.initialization_seed)].add(
                str(lineage.get("initial_state_sha256"))
            )
        if artifact_root is not None:
            receipt_path, receipt, checkpoints = validated_artifacts[job.job_id]
            selected_checkpoint = checkpoints.get((epoch, weight_mode))
            if (
                file_sha256(receipt_path) != row.get("job_receipt_sha256")
                or receipt.get("training_scales_sha256") != value["training_scales_sha256"]
                or selected_checkpoint is None
                or selected_checkpoint["path"].resolve() != checkpoint.resolve()
                or selected_checkpoint["model_state_sha256"] != row.get("model_state_sha256")
            ):
                raise ContractError("confirmation training receipt changed after freeze")
    if any(
        set(arms) != {"oracle_rule_jepa", "rule_blind_jepa"} or len(set(arms.values())) != 1
        for arms in paired_lineages.values()
    ) or any(len(values) != 1 for values in initialization_hashes.values()):
        raise ContractError("confirmation oracle/blind training lineage is not paired")
    return value


__all__ = ["create_confirmation_freeze", "validate_confirmation_freeze"]
