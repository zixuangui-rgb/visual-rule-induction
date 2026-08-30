"""Compact receipts that prove each registered Stage 7 training job was followed."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import torch

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    read_json,
    require_sha256,
    write_bytes_new,
    write_json_new,
)
from .design import TrainingJob, confirmation_training_jobs, development_training_jobs
from .journals import (
    validate_training_claim_receipt,
    validate_training_first_result_receipt,
)
from .model import (
    model_state_schema_sha256,
    prepare_registered_initial_model,
    validate_registered_final_model_state,
)
from .training import (
    PREDICTOR_INPUT_FIELDS,
    READOUT_INPUT_FIELDS,
    sampler_contract,
    validate_training_execution_receipt,
    validate_training_materialization_receipt,
    validate_training_schedule_receipt,
)

TRAINING_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "job",
    "selection_lock_sha256",
    "training_population_manifest_sha256",
    "training_data_roster_sha256",
    "training_schedule_receipt",
    "training_materialization_receipt",
    "training_execution_receipt",
    "upstream_base_checkpoint_sha256",
    "upstream_base_model_state_sha256",
    "upstream_training_receipt_sha256",
    "dependency_training_receipt_sha256_by_job_id",
    "vjepa_identity_receipt_sha256",
    "p0_predictor_checkpoint_sha256",
    "deployment_input_allowlist",
    "schedule_sha256",
    "sampler_contract",
    "loss_contract_sha256",
    "optimizer_contract_sha256",
    "optimizer_updates_expected_observed",
    "job_rng_seed",
    "initial_model_state_sha256",
    "initial_model_state_receipt",
    "training_claim_receipt",
    "training_first_result_receipt",
    "final_checkpoint_sha256",
    "final_checkpoint_binding_receipt",
    "final_model_state_sha256",
    "registered_final_checkpoint_only",
    "performance_selection_performed",
}

INITIAL_MODEL_STATE_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "job",
    "training_job_sha256",
    "job_rng_seed",
    "component",
    "warm_start_contract",
    "upstream_base_model_state_sha256",
    "initial_model_state_sha256",
    "predictor_residual_scale",
    "warm_start_complete",
    "receipt_sha256",
}

FINAL_CHECKPOINT_PAYLOAD_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "training_job_sha256",
    "component",
    "model_state",
    "model_state_sha256",
    "model_state_schema_sha256",
    "predictor_residual_scale",
}

FINAL_CHECKPOINT_BINDING_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "training_job_sha256",
    "component",
    "checkpoint_format",
    "checkpoint_sha256",
    "model_state_sha256",
    "model_state_schema_sha256",
    "predictor_residual_scale",
    "receipt_sha256",
}


def _job_from_value(value: Mapping[str, Any]) -> TrainingJob:
    expected_fields = {
        "job_id",
        "phase",
        "component",
        "lineage_id",
        "base_lineage_id",
        "order_seed",
        "deployment_role",
        "depends_on_job_ids",
    }
    if set(value) != expected_fields:
        raise ContractError("training receipt job has missing or extra fields")
    order_seed = value.get("order_seed")
    dependencies = value.get("depends_on_job_ids")
    if (
        isinstance(order_seed, bool)
        or not isinstance(order_seed, int)
        or order_seed < 0
        or not isinstance(dependencies, list)
        or any(not isinstance(item, str) or not item for item in dependencies)
        or len(set(dependencies)) != len(dependencies)
    ):
        raise ContractError("training receipt job seed or dependency roster is malformed")
    try:
        job = TrainingJob(
            job_id=str(value["job_id"]),
            phase=value["phase"],
            component=value["component"],
            lineage_id=str(value["lineage_id"]),
            base_lineage_id=str(value["base_lineage_id"]),
            order_seed=order_seed,
            deployment_role=value["deployment_role"],
            depends_on_job_ids=tuple(dependencies),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("training receipt job is malformed") from exc
    serialized = job.to_dict()
    serialized["depends_on_job_ids"] = list(job.depends_on_job_ids)
    if serialized != dict(value):
        raise ContractError("training receipt job fields differ from the registered schema")
    return job


def _loss_contract(component: str) -> str:
    config = load_config()
    if component == "p_cont":
        return canonical_sha256(
            {
                "loss": config["predictors"]["p_cont"]["loss"],
                "architecture": config["predictors"]["p_cont"]["architecture"],
            }
        )
    if component == "v_cost":
        return canonical_sha256(
            {
                "pointwise": config["readouts"]["v_cost"]["pointwise_loss"],
                "listwise": config["readouts"]["v_cost"]["listwise_loss"],
                "architecture": config["readouts"]["v_cost"]["architecture"],
            }
        )
    raise ContractError("unknown training component")


def _input_allowlist(component: str) -> list[str]:
    if component == "p_cont":
        return sorted(PREDICTOR_INPUT_FIELDS)
    if component == "v_cost":
        return sorted(READOUT_INPUT_FIELDS)
    raise ContractError("unknown training component")


def _optimizer_contract_sha256() -> str:
    training = load_config()["training"]
    return canonical_sha256(
        {
            "effective_examples_per_optimizer_update": training[
                "effective_examples_per_optimizer_update"
            ],
            "optimizer_contract": training["optimizer_contract"],
        }
    )


def _expected_training_population_sha256() -> str:
    from .population import population_manifest

    return canonical_sha256(population_manifest("training"))


def _selection_lock_sha256(
    job: TrainingJob, selection_lock: Mapping[str, Any] | None
) -> str | None:
    if job.phase == "development":
        if selection_lock is not None:
            raise ContractError("development training cannot bind a selection lock")
        return None
    if job.phase != "confirmation" or selection_lock is None:
        raise ContractError("confirmation training requires the complete selection lock")
    from .selection import validate_selection_lock

    return str(validate_selection_lock(selection_lock)["selection_lock_sha256"])


def _with_receipt_sha256(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["receipt_sha256"] = canonical_sha256(result)
    return result


def build_initial_model_state_receipt(
    job: TrainingJob,
    *,
    model: torch.nn.Module,
    upstream_checkpoint: Mapping[str, Any],
) -> dict[str, Any]:
    """Perform the registered strict warm start, then hash the actual model."""

    prepared = prepare_registered_initial_model(
        component=job.component,
        job_rng_seed=job.order_seed,
        model=model,
        upstream_checkpoint=upstream_checkpoint,
    )
    upstream = require_sha256(
        prepared["upstream_base_model_state_sha256"], label="upstream base model state"
    )
    return _with_receipt_sha256(
        {
            "schema": "switchdoor-stage7-initial-model-state-receipt-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "job": job.to_dict(),
            "training_job_sha256": canonical_sha256(job.to_dict()),
            "job_rng_seed": job.order_seed,
            "component": job.component,
            "warm_start_contract": prepared["warm_start_contract"],
            "upstream_base_model_state_sha256": upstream,
            "initial_model_state_sha256": prepared["initial_model_state_sha256"],
            "predictor_residual_scale": prepared["predictor_residual_scale"],
            "warm_start_complete": True,
        }
    )


def validate_initial_model_state_receipt(
    value: Any,
    *,
    expected_job: TrainingJob,
    upstream_base_model_state_sha256: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != INITIAL_MODEL_STATE_RECEIPT_FIELDS:
        raise ContractError("initial model state receipt has missing or extra fields")
    result = dict(value)
    digest = require_sha256(result.pop("receipt_sha256"), label="initial model state receipt")
    if digest != canonical_sha256(result):
        raise ContractError("initial model state receipt digest differs from its payload")
    result["receipt_sha256"] = digest
    upstream = require_sha256(upstream_base_model_state_sha256, label="upstream base model state")
    initial = require_sha256(result.get("initial_model_state_sha256"), label="initial model state")
    expected_contract = (
        "complete_p0_state_strict_load"
        if expected_job.component == "p_cont"
        else "v2_state_output_strict_load_plus_zero_effect_rule_branch"
    )
    residual_scale = result.get("predictor_residual_scale")
    if expected_job.component == "p_cont":
        if (
            isinstance(residual_scale, bool)
            or not isinstance(residual_scale, (int, float))
            or not float(residual_scale) > 0
            or not torch.isfinite(torch.tensor(float(residual_scale)))
        ):
            raise ContractError("initial P-cont receipt lacks its bound residual scale")
    elif residual_scale is not None:
        raise ContractError("initial V-cost receipt cannot bind a predictor residual scale")
    if (
        result.get("schema") != "switchdoor-stage7-initial-model-state-receipt-v1"
        or result.get("protocol_id") != load_config()["protocol_id"]
        or result.get("scientific_config_sha256") != scientific_config_sha256()
        or result.get("job") != expected_job.to_dict()
        or result.get("training_job_sha256") != canonical_sha256(expected_job.to_dict())
        or result.get("job_rng_seed") != expected_job.order_seed
        or result.get("component") != expected_job.component
        or result.get("warm_start_contract") != expected_contract
        or result.get("upstream_base_model_state_sha256") != upstream
        or result.get("warm_start_complete") is not True
        or (expected_job.component == "p_cont" and initial != upstream)
    ):
        raise ContractError("initial model state is not the registered strict warm start")
    return result


def _checkpoint_residual_scale(job: TrainingJob, value: Any) -> float | None:
    if job.component == "p_cont":
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not float(value) > 0
            or not torch.isfinite(torch.tensor(float(value)))
        ):
            raise ContractError("final P-cont checkpoint lacks its finite residual scale")
        return float(value)
    if job.component == "v_cost":
        if value is not None:
            raise ContractError("final V-cost checkpoint cannot carry a predictor residual scale")
        return None
    raise ContractError("unknown training component")


def write_registered_final_checkpoint(
    job: TrainingJob,
    *,
    model: torch.nn.Module,
    predictor_residual_scale: float | None,
    output_path: str | Path,
) -> dict[str, Any]:
    """Publish one portable, create-once final checkpoint and bind its actual state."""

    state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    model_state_sha256 = validate_registered_final_model_state(
        component=job.component,
        job_rng_seed=job.order_seed,
        model_state=state,
    )
    payload = {
        "schema": "switchdoor-stage7-registered-final-checkpoint-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "training_job_sha256": canonical_sha256(job.to_dict()),
        "component": job.component,
        "model_state": state,
        "model_state_sha256": model_state_sha256,
        "model_state_schema_sha256": model_state_schema_sha256(state),
        "predictor_residual_scale": _checkpoint_residual_scale(job, predictor_residual_scale),
    }
    buffer = BytesIO()
    try:
        torch.save(payload, buffer)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ContractError("cannot serialize the registered final checkpoint") from exc
    write_bytes_new(output_path, buffer.getvalue())
    return validate_registered_final_checkpoint_file(job, checkpoint_path=output_path)


def validate_registered_final_checkpoint_file(
    job: TrainingJob, *, checkpoint_path: str | Path
) -> dict[str, Any]:
    """Load the exact saved artifact and bind its file bytes to its model-state tensors."""

    checkpoint_sha256 = file_sha256(checkpoint_path)
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, TypeError, ValueError) as exc:
        raise ContractError("cannot load the registered final checkpoint") from exc
    if not isinstance(payload, Mapping) or set(payload) != FINAL_CHECKPOINT_PAYLOAD_FIELDS:
        raise ContractError("final checkpoint payload has missing or extra fields")
    if (
        payload.get("schema") != "switchdoor-stage7-registered-final-checkpoint-v1"
        or payload.get("protocol_id") != load_config()["protocol_id"]
        or payload.get("scientific_config_sha256") != scientific_config_sha256()
        or payload.get("training_job_sha256") != canonical_sha256(job.to_dict())
        or payload.get("component") != job.component
    ):
        raise ContractError("final checkpoint belongs to a different registered job")
    state = payload.get("model_state")
    if not isinstance(state, Mapping):
        raise ContractError("final checkpoint model state is malformed")
    actual_model_state_sha256 = validate_registered_final_model_state(
        component=job.component,
        job_rng_seed=job.order_seed,
        model_state=state,
    )
    declared_model_state_sha256 = require_sha256(
        payload.get("model_state_sha256"), label="final checkpoint model state"
    )
    actual_model_state_schema_sha256 = model_state_schema_sha256(state)
    declared_model_state_schema_sha256 = require_sha256(
        payload.get("model_state_schema_sha256"), label="final checkpoint model state schema"
    )
    if actual_model_state_sha256 != declared_model_state_sha256:
        raise ContractError("final checkpoint tensors differ from their declared state")
    if actual_model_state_schema_sha256 != declared_model_state_schema_sha256:
        raise ContractError("final checkpoint tensor schema differs from its declared identity")
    return _with_receipt_sha256(
        {
            "schema": "switchdoor-stage7-final-checkpoint-binding-receipt-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "training_job_sha256": canonical_sha256(job.to_dict()),
            "component": job.component,
            "checkpoint_format": "torch-save-weights-only-registered-state-v1",
            "checkpoint_sha256": checkpoint_sha256,
            "model_state_sha256": actual_model_state_sha256,
            "model_state_schema_sha256": actual_model_state_schema_sha256,
            "predictor_residual_scale": _checkpoint_residual_scale(
                job, payload.get("predictor_residual_scale")
            ),
        }
    )


def validate_final_checkpoint_binding_receipt(
    value: Any, *, expected_job: TrainingJob
) -> dict[str, Any]:
    """Validate the bounded proof emitted from inspecting the actual checkpoint file."""

    if not isinstance(value, Mapping) or set(value) != FINAL_CHECKPOINT_BINDING_RECEIPT_FIELDS:
        raise ContractError("final checkpoint binding receipt has missing or extra fields")
    result = dict(value)
    receipt_sha256 = require_sha256(
        result.pop("receipt_sha256"), label="final checkpoint binding receipt"
    )
    if receipt_sha256 != canonical_sha256(result):
        raise ContractError("final checkpoint binding receipt digest differs from its payload")
    result["receipt_sha256"] = receipt_sha256
    require_sha256(result.get("checkpoint_sha256"), label="final checkpoint")
    require_sha256(result.get("model_state_sha256"), label="final checkpoint model state")
    require_sha256(
        result.get("model_state_schema_sha256"), label="final checkpoint model state schema"
    )
    _checkpoint_residual_scale(expected_job, result.get("predictor_residual_scale"))
    if (
        result.get("schema") != "switchdoor-stage7-final-checkpoint-binding-receipt-v1"
        or result.get("protocol_id") != load_config()["protocol_id"]
        or result.get("scientific_config_sha256") != scientific_config_sha256()
        or result.get("training_job_sha256") != canonical_sha256(expected_job.to_dict())
        or result.get("component") != expected_job.component
        or result.get("checkpoint_format") != "torch-save-weights-only-registered-state-v1"
    ):
        raise ContractError("final checkpoint binding receipt changed")
    return result


def _p0_predictor_checkpoint_sha256(job: TrainingJob, value: str | None) -> str | None:
    if job.component == "p_cont":
        if value is not None:
            raise ContractError("P-cont materialization cannot bind a separate P0 producer")
        return None
    if job.component != "v_cost":
        raise ContractError("unknown training component")
    return require_sha256(value, label="P0 predictor checkpoint")


def _expected_latent_producers(
    job: TrainingJob,
    *,
    vjepa_identity_receipt_sha256: str,
    dependency_training_receipt_sha256_by_job_id: Mapping[str, str],
    p0_predictor_checkpoint_sha256: str | None,
) -> dict[str, str]:
    vjepa = require_sha256(vjepa_identity_receipt_sha256, label="V-JEPA identity receipt")
    p0 = _p0_predictor_checkpoint_sha256(job, p0_predictor_checkpoint_sha256)
    if job.component == "p_cont":
        return {"real": vjepa}
    if len(job.depends_on_job_ids) != 1:
        raise ContractError("V-cost must have exactly one matching P-cont dependency")
    dependency = job.depends_on_job_ids[0]
    return {
        "real": vjepa,
        "p0_predicted": str(p0),
        "pcont_predicted": require_sha256(
            dependency_training_receipt_sha256_by_job_id.get(dependency),
            label="matching P-cont training receipt",
        ),
    }


def training_inputs_sha256(
    job: TrainingJob,
    *,
    training_schedule_receipt: Mapping[str, Any],
    training_materialization_receipt: Mapping[str, Any],
    materialized_row_content_sha256_by_row_id: Mapping[str, str] | None,
    upstream_base_checkpoint_sha256: str,
    upstream_base_model_state_sha256: str,
    upstream_training_receipt_sha256: str,
    dependency_training_receipt_sha256_by_job_id: Mapping[str, str],
    vjepa_identity_receipt_sha256: str,
    p0_predictor_checkpoint_sha256: str | None,
    optimizer_updates_expected: int,
    initial_model_state_receipt: Mapping[str, Any],
    selection_lock: Mapping[str, Any] | None = None,
) -> str:
    """Identity of every registered input fixed before a training job starts."""

    schedule = validate_training_schedule_receipt(
        training_schedule_receipt,
        expected_job=job,
        expected_optimizer_updates=optimizer_updates_expected,
    )
    initial_receipt = validate_initial_model_state_receipt(
        initial_model_state_receipt,
        expected_job=job,
        upstream_base_model_state_sha256=upstream_base_model_state_sha256,
    )
    if set(dependency_training_receipt_sha256_by_job_id) != set(job.depends_on_job_ids):
        raise ContractError("training input dependency roster differs from its job")
    dependencies = {
        dependency: require_sha256(
            dependency_training_receipt_sha256_by_job_id[dependency],
            label=f"dependency training receipt {dependency}",
        )
        for dependency in sorted(job.depends_on_job_ids)
    }
    p0_checkpoint = _p0_predictor_checkpoint_sha256(job, p0_predictor_checkpoint_sha256)
    producers = _expected_latent_producers(
        job,
        vjepa_identity_receipt_sha256=vjepa_identity_receipt_sha256,
        dependency_training_receipt_sha256_by_job_id=dependencies,
        p0_predictor_checkpoint_sha256=p0_checkpoint,
    )
    materialization = validate_training_materialization_receipt(
        training_materialization_receipt,
        expected_job=job,
        expected_producer_identity_sha256_by_source=producers,
        row_content_sha256_by_row_id=materialized_row_content_sha256_by_row_id,
    )
    digest_fields = {
        "training_population_manifest_sha256": _expected_training_population_sha256(),
        "training_data_roster_sha256": schedule["training_data_roster_sha256"],
        "upstream_base_checkpoint_sha256": upstream_base_checkpoint_sha256,
        "upstream_base_model_state_sha256": upstream_base_model_state_sha256,
        "upstream_training_receipt_sha256": upstream_training_receipt_sha256,
        "vjepa_identity_receipt_sha256": vjepa_identity_receipt_sha256,
        "schedule_sha256": schedule["sampled_row_ids_sha256"],
        "initial_model_state_sha256": initial_receipt["initial_model_state_sha256"],
    }
    for label, digest in digest_fields.items():
        require_sha256(digest, label=label)
    if (
        isinstance(optimizer_updates_expected, bool)
        or not isinstance(optimizer_updates_expected, int)
        or optimizer_updates_expected <= 0
    ):
        raise ContractError("registered optimizer update budget must be a positive integer")
    return canonical_sha256(
        {
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "job": job.to_dict(),
            "job_rng_seed": job.order_seed,
            "selection_lock_sha256": _selection_lock_sha256(job, selection_lock),
            **digest_fields,
            "training_schedule_receipt_sha256": schedule["receipt_sha256"],
            "training_materialization_receipt_sha256": materialization["receipt_sha256"],
            "initial_model_state_receipt_sha256": initial_receipt["receipt_sha256"],
            "p0_predictor_checkpoint_sha256": p0_checkpoint,
            "dependency_training_receipt_sha256_by_job_id": dependencies,
            "deployment_input_allowlist": _input_allowlist(job.component),
            "sampler_contract": sampler_contract(job.component),
            "loss_contract_sha256": _loss_contract(job.component),
            "optimizer_contract_sha256": _optimizer_contract_sha256(),
            "optimizer_updates_expected": optimizer_updates_expected,
        }
    )


def build_training_receipt(
    job: TrainingJob,
    *,
    training_schedule_receipt: Mapping[str, Any],
    training_materialization_receipt: Mapping[str, Any],
    materialized_row_content_sha256_by_row_id: Mapping[str, str],
    training_execution_receipt: Mapping[str, Any],
    upstream_base_checkpoint_sha256: str,
    upstream_base_model_state_sha256: str,
    upstream_training_receipt_sha256: str,
    dependency_training_receipt_sha256_by_job_id: Mapping[str, str],
    vjepa_identity_receipt_sha256: str,
    p0_predictor_checkpoint_sha256: str | None,
    optimizer_updates_expected: int,
    optimizer_updates_observed: int,
    initial_model_state_receipt: Mapping[str, Any],
    training_claim_receipt: Mapping[str, Any],
    training_first_result_receipt: Mapping[str, Any],
    final_checkpoint_path: str | Path,
    final_checkpoint_sha256: str,
    final_model_state_sha256: str,
    selection_lock: Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    if (
        isinstance(optimizer_updates_expected, bool)
        or not isinstance(optimizer_updates_expected, int)
        or optimizer_updates_expected <= 0
        or optimizer_updates_observed != optimizer_updates_expected
    ):
        raise ContractError("optimizer update denominator differs from the upstream budget")
    schedule = validate_training_schedule_receipt(
        training_schedule_receipt,
        expected_job=job,
        expected_optimizer_updates=optimizer_updates_expected,
    )
    initial_receipt = validate_initial_model_state_receipt(
        initial_model_state_receipt,
        expected_job=job,
        upstream_base_model_state_sha256=upstream_base_model_state_sha256,
    )
    checkpoint_binding = validate_registered_final_checkpoint_file(
        job, checkpoint_path=final_checkpoint_path
    )
    digests = {
        "training_population_manifest_sha256": _expected_training_population_sha256(),
        "training_data_roster_sha256": schedule["training_data_roster_sha256"],
        "upstream_base_checkpoint_sha256": upstream_base_checkpoint_sha256,
        "upstream_base_model_state_sha256": upstream_base_model_state_sha256,
        "upstream_training_receipt_sha256": upstream_training_receipt_sha256,
        "vjepa_identity_receipt_sha256": vjepa_identity_receipt_sha256,
        "schedule_sha256": schedule["sampled_row_ids_sha256"],
        "initial_model_state_sha256": initial_receipt["initial_model_state_sha256"],
        "final_checkpoint_sha256": final_checkpoint_sha256,
        "final_model_state_sha256": final_model_state_sha256,
    }
    for label, digest in digests.items():
        require_sha256(digest, label=label)
    if (
        checkpoint_binding["checkpoint_sha256"] != final_checkpoint_sha256
        or checkpoint_binding["model_state_sha256"] != final_model_state_sha256
        or checkpoint_binding["predictor_residual_scale"]
        != initial_receipt["predictor_residual_scale"]
    ):
        raise ContractError("final checkpoint file differs from the actual trained model")
    expected_dependencies = set(job.depends_on_job_ids)
    if set(dependency_training_receipt_sha256_by_job_id) != expected_dependencies:
        raise ContractError("training receipt dependency roster differs from its registered job")
    dependencies = {
        dependency: require_sha256(
            dependency_training_receipt_sha256_by_job_id[dependency],
            label=f"dependency training receipt {dependency}",
        )
        for dependency in sorted(expected_dependencies)
    }
    p0_checkpoint = _p0_predictor_checkpoint_sha256(job, p0_predictor_checkpoint_sha256)
    producers = _expected_latent_producers(
        job,
        vjepa_identity_receipt_sha256=vjepa_identity_receipt_sha256,
        dependency_training_receipt_sha256_by_job_id=dependencies,
        p0_predictor_checkpoint_sha256=p0_checkpoint,
    )
    materialization = validate_training_materialization_receipt(
        training_materialization_receipt,
        expected_job=job,
        expected_producer_identity_sha256_by_source=producers,
        row_content_sha256_by_row_id=materialized_row_content_sha256_by_row_id,
    )
    execution = validate_training_execution_receipt(
        training_execution_receipt,
        expected_job=job,
        training_schedule_receipt=schedule,
        training_materialization_receipt=materialization,
        expected_initial_model_state_receipt_sha256=initial_receipt["receipt_sha256"],
        expected_initial_model_state_sha256=initial_receipt["initial_model_state_sha256"],
        expected_upstream_base_model_state_sha256=initial_receipt[
            "upstream_base_model_state_sha256"
        ],
        expected_predictor_residual_scale=initial_receipt["predictor_residual_scale"],
    )
    if execution["final_model_state_sha256"] != final_model_state_sha256:
        raise ContractError("final checkpoint state differs from the actual trained model")
    inputs_sha256 = training_inputs_sha256(
        job,
        training_schedule_receipt=schedule,
        training_materialization_receipt=materialization,
        materialized_row_content_sha256_by_row_id=materialized_row_content_sha256_by_row_id,
        upstream_base_checkpoint_sha256=upstream_base_checkpoint_sha256,
        upstream_base_model_state_sha256=upstream_base_model_state_sha256,
        upstream_training_receipt_sha256=upstream_training_receipt_sha256,
        dependency_training_receipt_sha256_by_job_id=dependencies,
        vjepa_identity_receipt_sha256=vjepa_identity_receipt_sha256,
        p0_predictor_checkpoint_sha256=p0_checkpoint,
        optimizer_updates_expected=optimizer_updates_expected,
        initial_model_state_receipt=initial_receipt,
        selection_lock=selection_lock,
    )
    claim = validate_training_claim_receipt(
        training_claim_receipt,
        expected_job=job,
        expected_training_inputs_sha256=inputs_sha256,
    )
    first = validate_training_first_result_receipt(
        training_first_result_receipt,
        expected_job=job,
        claim_receipt_sha256=claim["receipt_sha256"],
        final_checkpoint_sha256=final_checkpoint_sha256,
        final_model_state_sha256=final_model_state_sha256,
    )
    value = {
        "schema": "switchdoor-stage7-training-job-receipt-v3",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "job": job.to_dict(),
        "selection_lock_sha256": _selection_lock_sha256(job, selection_lock),
        **digests,
        "training_schedule_receipt": schedule,
        "training_materialization_receipt": materialization,
        "training_execution_receipt": execution,
        "final_checkpoint_binding_receipt": checkpoint_binding,
        "p0_predictor_checkpoint_sha256": p0_checkpoint,
        "dependency_training_receipt_sha256_by_job_id": dependencies,
        "deployment_input_allowlist": _input_allowlist(job.component),
        "sampler_contract": sampler_contract(job.component),
        "loss_contract_sha256": _loss_contract(job.component),
        "optimizer_contract_sha256": _optimizer_contract_sha256(),
        "optimizer_updates_expected_observed": [
            optimizer_updates_expected,
            optimizer_updates_observed,
        ],
        "job_rng_seed": job.order_seed,
        "initial_model_state_receipt": initial_receipt,
        "training_claim_receipt": claim,
        "training_first_result_receipt": first,
        "registered_final_checkpoint_only": True,
        "performance_selection_performed": False,
    }
    if output_path is not None:
        write_json_new(output_path, value)
    return value


def validate_training_receipt(
    value: Mapping[str, Any],
    *,
    expected_job: TrainingJob,
    selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if (
        set(value) != TRAINING_RECEIPT_FIELDS
        or value.get("schema") != "switchdoor-stage7-training-job-receipt-v3"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
    ):
        raise ContractError("training job receipt identity or fields changed")
    job_value = value.get("job")
    if not isinstance(job_value, Mapping) or _job_from_value(job_value) != expected_job:
        raise ContractError("training receipt belongs to a different registered job")
    expected_lock_sha = _selection_lock_sha256(expected_job, selection_lock)
    for key in (
        "training_population_manifest_sha256",
        "training_data_roster_sha256",
        "upstream_base_checkpoint_sha256",
        "upstream_base_model_state_sha256",
        "upstream_training_receipt_sha256",
        "vjepa_identity_receipt_sha256",
        "schedule_sha256",
        "initial_model_state_sha256",
        "final_checkpoint_sha256",
        "final_model_state_sha256",
    ):
        require_sha256(value.get(key), label=key)
    dependencies = value.get("dependency_training_receipt_sha256_by_job_id")
    if not isinstance(dependencies, Mapping) or set(dependencies) != set(
        expected_job.depends_on_job_ids
    ):
        raise ContractError("training receipt dependency roster changed")
    for dependency, digest in dependencies.items():
        if not isinstance(dependency, str):
            raise ContractError("training receipt dependency identity is malformed")
        require_sha256(digest, label=f"dependency training receipt {dependency}")
    normalized_dependencies = {str(key): str(digest) for key, digest in dependencies.items()}
    p0_checkpoint = _p0_predictor_checkpoint_sha256(
        expected_job, value.get("p0_predictor_checkpoint_sha256")
    )
    producers = _expected_latent_producers(
        expected_job,
        vjepa_identity_receipt_sha256=str(value["vjepa_identity_receipt_sha256"]),
        dependency_training_receipt_sha256_by_job_id=normalized_dependencies,
        p0_predictor_checkpoint_sha256=p0_checkpoint,
    )
    updates = value.get("optimizer_updates_expected_observed")
    if (
        not isinstance(updates, list)
        or len(updates) != 2
        or isinstance(updates[0], bool)
        or not isinstance(updates[0], int)
        or updates[0] <= 0
        or isinstance(updates[1], bool)
        or not isinstance(updates[1], int)
        or updates[1] != updates[0]
    ):
        raise ContractError("training update receipt is malformed")
    schedule = validate_training_schedule_receipt(
        value.get("training_schedule_receipt"),
        expected_job=expected_job,
        expected_optimizer_updates=updates[0],
    )
    initial_receipt = validate_initial_model_state_receipt(
        value.get("initial_model_state_receipt"),
        expected_job=expected_job,
        upstream_base_model_state_sha256=str(value["upstream_base_model_state_sha256"]),
    )
    checkpoint_binding = validate_final_checkpoint_binding_receipt(
        value.get("final_checkpoint_binding_receipt"), expected_job=expected_job
    )
    materialization = validate_training_materialization_receipt(
        value.get("training_materialization_receipt"),
        expected_job=expected_job,
        expected_producer_identity_sha256_by_source=producers,
    )
    execution = validate_training_execution_receipt(
        value.get("training_execution_receipt"),
        expected_job=expected_job,
        training_schedule_receipt=schedule,
        training_materialization_receipt=materialization,
        expected_initial_model_state_receipt_sha256=initial_receipt["receipt_sha256"],
        expected_initial_model_state_sha256=initial_receipt["initial_model_state_sha256"],
        expected_upstream_base_model_state_sha256=initial_receipt[
            "upstream_base_model_state_sha256"
        ],
        expected_predictor_residual_scale=initial_receipt["predictor_residual_scale"],
    )
    if (
        value.get("selection_lock_sha256") != expected_lock_sha
        or value.get("training_population_manifest_sha256")
        != _expected_training_population_sha256()
        or value.get("training_data_roster_sha256") != schedule["training_data_roster_sha256"]
        or value.get("schedule_sha256") != schedule["sampled_row_ids_sha256"]
        or value.get("initial_model_state_sha256") != initial_receipt["initial_model_state_sha256"]
        or value.get("final_model_state_sha256") != execution["final_model_state_sha256"]
        or value.get("final_checkpoint_sha256") != checkpoint_binding["checkpoint_sha256"]
        or value.get("final_model_state_sha256") != checkpoint_binding["model_state_sha256"]
        or checkpoint_binding["predictor_residual_scale"]
        != initial_receipt["predictor_residual_scale"]
    ):
        raise ContractError("training receipt is detached from its canonical inputs")
    inputs_sha256 = training_inputs_sha256(
        expected_job,
        training_schedule_receipt=schedule,
        training_materialization_receipt=materialization,
        materialized_row_content_sha256_by_row_id=None,
        upstream_base_checkpoint_sha256=str(value["upstream_base_checkpoint_sha256"]),
        upstream_base_model_state_sha256=str(value["upstream_base_model_state_sha256"]),
        upstream_training_receipt_sha256=str(value["upstream_training_receipt_sha256"]),
        dependency_training_receipt_sha256_by_job_id=normalized_dependencies,
        vjepa_identity_receipt_sha256=str(value["vjepa_identity_receipt_sha256"]),
        p0_predictor_checkpoint_sha256=p0_checkpoint,
        optimizer_updates_expected=updates[0],
        initial_model_state_receipt=initial_receipt,
        selection_lock=selection_lock,
    )
    claim = validate_training_claim_receipt(
        value.get("training_claim_receipt"),
        expected_job=expected_job,
        expected_training_inputs_sha256=inputs_sha256,
    )
    validate_training_first_result_receipt(
        value.get("training_first_result_receipt"),
        expected_job=expected_job,
        claim_receipt_sha256=claim["receipt_sha256"],
        final_checkpoint_sha256=str(value["final_checkpoint_sha256"]),
        final_model_state_sha256=str(value["final_model_state_sha256"]),
    )
    if (
        value.get("deployment_input_allowlist") != _input_allowlist(expected_job.component)
        or value.get("sampler_contract") != sampler_contract(expected_job.component)
        or value.get("loss_contract_sha256") != _loss_contract(expected_job.component)
        or value.get("optimizer_contract_sha256") != _optimizer_contract_sha256()
        or value.get("job_rng_seed") != expected_job.order_seed
        or value.get("registered_final_checkpoint_only") is not True
        or value.get("performance_selection_performed") is not False
    ):
        raise ContractError("training budget, data, loss, or checkpoint contract changed")
    return dict(value)


def _serialized_receipt_sha256(value: Mapping[str, Any]) -> str:
    """Hash the exact canonical newline-terminated receipt representation."""

    return hashlib.sha256(canonical_json_bytes(dict(value)) + b"\n").hexdigest()


def _registered_jobs(
    *, phase: str, selection_lock: Mapping[str, Any] | None
) -> tuple[TrainingJob, ...]:
    if phase == "development" and selection_lock is None:
        return development_training_jobs()
    if phase == "confirmation" and selection_lock is not None:
        return confirmation_training_jobs(selection_lock)
    raise ContractError("training receipt phase/selection-lock combination is invalid")


def validate_training_receipt_values(
    values: Sequence[Mapping[str, Any]],
    *,
    phase: str,
    selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate a complete roster and close every Stage 7 job dependency by digest."""

    expected = _registered_jobs(phase=phase, selection_lock=selection_lock)
    by_id = {job.job_id: job for job in expected}
    if len(values) != len(expected):
        raise ContractError("training receipt denominator changed")
    observed: dict[str, dict[str, Any]] = {}
    digests: dict[str, str] = {}
    for source in values:
        job_value = source.get("job")
        if not isinstance(job_value, Mapping) or not isinstance(job_value.get("job_id"), str):
            raise ContractError("training receipt does not identify its job")
        job_id = str(job_value["job_id"])
        if job_id in observed or job_id not in by_id:
            raise ContractError("training receipt job is duplicated or unregistered")
        value = validate_training_receipt(
            source,
            expected_job=by_id[job_id],
            selection_lock=selection_lock,
        )
        observed[job_id] = value
        digests[job_id] = _serialized_receipt_sha256(value)
    if set(observed) != set(by_id):
        raise ContractError("training receipt roster is incomplete")
    for job_id, job in by_id.items():
        expected_dependencies = {
            dependency: digests[dependency] for dependency in job.depends_on_job_ids
        }
        if (
            observed[job_id]["dependency_training_receipt_sha256_by_job_id"]
            != expected_dependencies
        ):
            raise ContractError("training receipt does not bind the exact dependency receipt")
    return observed


def validate_training_receipt_files(
    paths: Sequence[str | Path],
    *,
    phase: str,
    selection_lock: Mapping[str, Any] | None = None,
) -> list[str]:
    """Close a complete development or selected confirmation receipt roster."""

    expected = _registered_jobs(phase=phase, selection_lock=selection_lock)
    if len(paths) != len(expected):
        raise ContractError("training receipt file denominator changed")
    values: list[dict[str, Any]] = []
    path_digests: list[str] = []
    for path in paths:
        value = read_json(path)
        digest = file_sha256(path)
        if digest != _serialized_receipt_sha256(value):
            raise ContractError("training receipt file is not the canonical registered artifact")
        values.append(value)
        path_digests.append(digest)
    validate_training_receipt_values(values, phase=phase, selection_lock=selection_lock)
    return sorted(path_digests)


def _base_receipts(scientific_freeze: Mapping[str, Any]) -> Mapping[str, Any]:
    from .binding import validate_scientific_freeze

    freeze = validate_scientific_freeze(scientific_freeze)
    binding = freeze["runtime_binding"]
    if not isinstance(binding, Mapping) or not isinstance(
        binding.get("base_checkpoint_receipts"), Mapping
    ):
        raise ContractError("scientific freeze lacks base checkpoint receipts")
    return binding["base_checkpoint_receipts"]


def _compatible_base_component(
    bases: Mapping[str, Any], *, lineage_ids: Sequence[str], component: str
) -> dict[str, Any]:
    values: list[dict[str, Any]] = []
    for lineage_id in lineage_ids:
        lineage = bases.get(lineage_id)
        receipt = None if not isinstance(lineage, Mapping) else lineage.get(component)
        if not isinstance(receipt, Mapping):
            raise ContractError(f"missing base checkpoint receipt: {lineage_id}/{component}")
        values.append(dict(receipt))
    if not values or any(value != values[0] for value in values[1:]):
        raise ContractError(
            f"shared Stage 7 job has incompatible base {component} checkpoint lineages"
        )
    return values[0]


def _validate_receipt_base_provenance(
    *,
    receipt: Mapping[str, Any],
    job: TrainingJob,
    bases: Mapping[str, Any],
    vjepa_identity_receipt_sha256: str,
) -> None:
    if job.component == "p_cont":
        lineages = (job.base_lineage_id,)
        base_component = "p_old"
    else:
        lineages = tuple(job.base_lineage_id.split("+"))
        base_component = "v2"
    if not lineages or any(not lineage for lineage in lineages):
        raise ContractError("training job base lineage identity is malformed")
    base = _compatible_base_component(bases, lineage_ids=lineages, component=base_component)
    p0_base = (
        None
        if job.component == "p_cont"
        else _compatible_base_component(bases, lineage_ids=lineages, component="p_old")
    )
    updates = receipt.get("optimizer_updates_expected_observed")
    initial_receipt = receipt.get("initial_model_state_receipt")
    if (
        receipt.get("upstream_base_checkpoint_sha256") != base["checkpoint_sha256"]
        or receipt.get("upstream_base_model_state_sha256") != base["model_state_sha256"]
        or receipt.get("upstream_training_receipt_sha256") != base["training_receipt_sha256"]
        or receipt.get("vjepa_identity_receipt_sha256") != vjepa_identity_receipt_sha256
        or (
            p0_base is not None
            and receipt.get("p0_predictor_checkpoint_sha256") != p0_base["checkpoint_sha256"]
        )
        or (
            job.component == "p_cont"
            and (
                not isinstance(initial_receipt, Mapping)
                or initial_receipt.get("predictor_residual_scale")
                != base["predictor_residual_scale"]
            )
        )
        or not isinstance(updates, list)
        or updates != [base["optimizer_updates"], base["optimizer_updates"]]
    ):
        raise ContractError("Stage 7 training receipt is not derived from its frozen base budget")


def derive_checkpoint_stack_manifest(
    scientific_freeze: Mapping[str, Any],
    training_receipts: Sequence[Mapping[str, Any]],
    *,
    phase: str,
    selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive every evaluation stack from the freeze and closed training receipts.

    No execution row supplies an "expected" digest.  The replay layer can look
    up ``(lineage_id, arm_id)`` here and compare the actually loaded stack with
    this independently derived identity.
    """

    from .binding import validate_scientific_freeze

    freeze = validate_scientific_freeze(scientific_freeze)
    bases = _base_receipts(freeze)
    validated = validate_training_receipt_values(
        training_receipts, phase=phase, selection_lock=selection_lock
    )
    receipt_digests = {
        job_id: _serialized_receipt_sha256(receipt) for job_id, receipt in validated.items()
    }
    binding = freeze["runtime_binding"]
    scientific_sources = binding["scientific_file_receipts"]
    vjepa_identity_receipt_sha256 = scientific_sources["stage4b_vjepa_identity_receipt"]
    for job in _registered_jobs(phase=phase, selection_lock=selection_lock):
        _validate_receipt_base_provenance(
            receipt=validated[job.job_id],
            job=job,
            bases=bases,
            vjepa_identity_receipt_sha256=vjepa_identity_receipt_sha256,
        )

    recipes = {
        str(row["arm_id"]): {
            "predictor": str(row["predictor"]),
            "readout": str(row["readout"]),
            "controller": str(row["controller"]),
        }
        for row in load_config()["recipes"]
    }

    def base_component(lineage_id: str, component: str) -> dict[str, Any]:
        lineage = bases.get(lineage_id)
        value = None if not isinstance(lineage, Mapping) else lineage.get(component)
        if not isinstance(value, Mapping):
            raise ContractError(f"missing frozen base component: {lineage_id}/{component}")
        return {
            "component": component,
            "checkpoint_sha256": value["checkpoint_sha256"],
            "model_state_sha256": value["model_state_sha256"],
            "training_receipt_sha256": value["training_receipt_sha256"],
            "predictor_residual_scale": value["predictor_residual_scale"],
            "provenance": "qualified_stage4b_base",
        }

    def trained_component(job_id: str, component: str) -> dict[str, Any]:
        receipt = validated.get(job_id)
        if receipt is None:
            raise ContractError(f"missing registered Stage 7 training receipt: {job_id}")
        return {
            "component": component,
            "checkpoint_sha256": receipt["final_checkpoint_sha256"],
            "model_state_sha256": receipt["final_model_state_sha256"],
            "training_receipt_sha256": receipt_digests[job_id],
            "predictor_residual_scale": (
                receipt["initial_model_state_receipt"]["predictor_residual_scale"]
                if component == "p_cont"
                else None
            ),
            "provenance": "registered_stage7_final_update",
        }

    def stack(
        *,
        recipe: Mapping[str, str],
        lineage_id: str,
        base_lineage_id: str,
        predictor_job_id: str | None,
        vcost_job_id: str | None,
    ) -> dict[str, Any]:
        predictor = (
            base_component(base_lineage_id, "p_old")
            if recipe["predictor"] == "p_old"
            else trained_component(str(predictor_job_id), "p_cont")
        )
        readout = (
            base_component(base_lineage_id, "v2")
            if recipe["readout"] == "v2"
            else trained_component(str(vcost_job_id), "v_cost")
        )
        payload = {
            "vjepa_checkpoint_sha256": binding["vjepa_checkpoint_sha256"],
            "vjepa_identity_receipt_sha256": vjepa_identity_receipt_sha256,
            "predictor": predictor,
            "readout": readout,
            "controller": recipe["controller"],
            "lineage_id": lineage_id,
            "base_lineage_id": base_lineage_id,
        }
        return {"stack": payload, "checkpoint_stack_sha256": canonical_sha256(payload)}

    rows: list[dict[str, Any]] = []
    if phase == "development":
        specs = load_config()["population"]["development"]["lineage_specs"]
        for lineage_id in (str(row["lineage_id"]) for row in specs):
            for arm_id, recipe in recipes.items():
                derived = stack(
                    recipe=recipe,
                    lineage_id=lineage_id,
                    base_lineage_id=lineage_id,
                    predictor_job_id=f"dev__pcont__{lineage_id}",
                    vcost_job_id=f"dev__vcost__{lineage_id}",
                )
                rows.append(
                    {
                        "lineage_id": lineage_id,
                        "base_lineage_id": lineage_id,
                        "arm_id": arm_id,
                        "recipe": recipe,
                        **derived,
                    }
                )
    elif phase == "confirmation" and selection_lock is not None:
        from .selection import validate_selection_lock

        lock = validate_selection_lock(selection_lock)
        selected_arm_id = str(lock["selected_arm_id"])
        selected_recipe = recipes[selected_arm_id]
        specs = load_config()["population"]["confirmation"]["lineages"]
        for spec in specs:
            lineage_id = str(spec["lineage_id"])
            base_lineage_id = str(spec["base_lineage_id"])
            arm_recipes = {
                "baseline_true_rule": recipes["p0__v2__stateless"],
                "selected_true_rule": selected_recipe,
                "selected_wrong_rule": selected_recipe,
            }
            for arm_id, recipe in arm_recipes.items():
                derived = stack(
                    recipe=recipe,
                    lineage_id=lineage_id,
                    base_lineage_id=base_lineage_id,
                    predictor_job_id=f"confirm__pcont__{lineage_id}",
                    vcost_job_id=f"confirm__vcost__{lineage_id}",
                )
                rows.append(
                    {
                        "lineage_id": lineage_id,
                        "base_lineage_id": base_lineage_id,
                        "arm_id": arm_id,
                        "recipe": recipe,
                        **derived,
                    }
                )
        for lineage_id in (str(row["lineage_id"]) for row in specs):
            by_arm = {
                row["arm_id"]: row["checkpoint_stack_sha256"]
                for row in rows
                if row["lineage_id"] == lineage_id
            }
            if by_arm["selected_true_rule"] != by_arm["selected_wrong_rule"]:
                raise ContractError("selected true/wrong confirmation stacks differ")
    else:
        raise ContractError("checkpoint stack phase/selection-lock combination is invalid")

    rows.sort(key=lambda row: (str(row["lineage_id"]), str(row["arm_id"])))
    source_receipts = {
        "scientific_freeze_sha256": freeze["scientific_freeze_sha256"],
        "stage4b_qualified_capsule_sha256": scientific_sources["stage4b_qualified_capsule"],
        "stage4b_selection_lock_sha256": scientific_sources["stage4b_selection_lock"],
        "stage6_result_capsule_sha256": scientific_sources["stage6_result_capsule"],
        "stage6_formal_score_sha256": scientific_sources["stage6_formal_score"],
    }
    manifest: dict[str, Any] = {
        "schema": f"switchdoor-stage7-{phase}-checkpoint-stack-manifest-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": phase,
        "source_receipts": source_receipts,
        "training_receipt_sha256_by_job_id": dict(sorted(receipt_digests.items())),
        "rows": rows,
        "row_count": len(rows),
        "rows_sha256": canonical_sha256(rows),
    }
    if phase == "confirmation":
        manifest["selection_lock_sha256"] = selection_lock["selection_lock_sha256"]
        manifest["selected_true_wrong_stack_equal_per_lineage"] = True
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    return manifest


def checkpoint_stack_sha256(manifest: Mapping[str, Any], *, lineage_id: str, arm_id: str) -> str:
    """Look up exactly one independently derived execution-stack digest."""

    rows = manifest.get("rows")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ContractError("checkpoint stack manifest rows are malformed")
    matches = [
        row
        for row in rows
        if isinstance(row, Mapping)
        and row.get("lineage_id") == lineage_id
        and row.get("arm_id") == arm_id
    ]
    if len(matches) != 1:
        raise ContractError("checkpoint stack lookup is absent or ambiguous")
    return require_sha256(
        matches[0].get("checkpoint_stack_sha256"), label="checkpoint_stack_sha256"
    )


__all__ = [
    "FINAL_CHECKPOINT_BINDING_RECEIPT_FIELDS",
    "FINAL_CHECKPOINT_PAYLOAD_FIELDS",
    "INITIAL_MODEL_STATE_RECEIPT_FIELDS",
    "TRAINING_RECEIPT_FIELDS",
    "build_initial_model_state_receipt",
    "build_training_receipt",
    "checkpoint_stack_sha256",
    "derive_checkpoint_stack_manifest",
    "training_inputs_sha256",
    "validate_final_checkpoint_binding_receipt",
    "validate_initial_model_state_receipt",
    "validate_registered_final_checkpoint_file",
    "validate_training_receipt",
    "validate_training_receipt_files",
    "validate_training_receipt_values",
    "write_registered_final_checkpoint",
]
