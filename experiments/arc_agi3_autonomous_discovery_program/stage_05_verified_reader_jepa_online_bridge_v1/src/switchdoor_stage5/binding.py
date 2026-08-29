"""Relocatable content binding for the frozen Stage 4B pipeline."""

from __future__ import annotations

import hashlib
import inspect
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from switchdoor_stage4.config import load_config as load_stage4_config
from switchdoor_stage4.encoder import encoder_factory_source_sha256
from switchdoor_stage4b.config import (
    load_config as load_stage4b_config,
)
from switchdoor_stage4b.config import (
    scientific_config_sha256 as stage4b_scientific_config_sha256,
)
from switchdoor_stage4b.design import Job, confirmation_jobs
from switchdoor_stage4b.model import build_predictor, build_readout, state_dict_sha256

from .config import load_config
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    read_json,
    require_sha256,
)
from .design import JepaStack, registered_stacks

VJEPA_FACTORY = "switchdoor_stage4.encoder:create_vjepa_encoder"
QUALIFIED_STAGE4B_RULE_KEYS = frozenset(
    {
        "readout_ok",
        "primary_upgrade_confirmed",
        "stable_across_initializations",
        "stable_across_order_seeds",
        "stable_across_readout_seeds",
        "rule_action_positive",
        "nrmse_positive",
        "rule_delta_nrmse_positive",
        "assignment_positive",
        "neutral_noninferior",
        "state_noncollapsed",
        "action_noncollapsed",
        "bridge_efficient",
        "model_outputs_complete",
        "stable",
        "predictor_mechanism_positive",
    }
)


@dataclass(frozen=True, slots=True)
class CheckpointBinding:
    path: Path
    checkpoint_sha256: str
    model_state_sha256: str
    registry: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FrozenStackBinding:
    stack: JepaStack
    oracle_predictor: CheckpointBinding
    blind_predictor: CheckpointBinding
    readout: CheckpointBinding


def jepa_source_implementation_sha256() -> str:
    """Hash the Stage 4/4B Python implementation actually used by Stage 5."""

    roots = {
        "stage4": (
            Path(inspect.getfile(load_stage4_config)).resolve().parent,
            ("config.py", "contracts.py", "data.py", "encoder.py", "model.py", "topology.py"),
        ),
        "stage4b": (
            Path(inspect.getfile(load_stage4b_config)).resolve().parent,
            ("config.py", "contracts.py", "design.py", "model.py", "population.py"),
        ),
    }
    files = {
        f"{label}/{filename}": file_sha256(root / filename)
        for label, (root, filenames) in roots.items()
        for filename in filenames
    }
    if not files:
        raise InfrastructureError("cannot locate the installed Stage 4/4B implementation")
    return canonical_sha256(files)


def _external_json(spec: Mapping[str, Any], *, label: str) -> tuple[Path, dict[str, Any]]:
    path_value = spec.get("path")
    if not isinstance(path_value, str) or not path_value:
        raise ContractError(f"{label}.path is missing")
    expected = require_sha256(spec.get("sha256"), label=f"{label}.sha256")
    path = Path(path_value)
    if not path.is_file():
        raise InfrastructureError(f"{label} is unavailable: {path}")
    if file_sha256(path) != expected:
        raise ContractError(f"{label} content hash changed")
    return path, read_json(path)


def _selection_matches(value: Mapping[str, Any]) -> None:
    config = load_config()["jepa"]
    if (
        value.get("candidate_id") != config["selected_predictor_id"]
        or value.get("optimizer_recipe") != config["selected_predictor_optimizer"]
        or value.get("checkpoint_epoch") != config["selected_predictor_checkpoint_epoch"]
        or value.get("weight_mode") != config["selected_predictor_weight_mode"]
        or value.get("readout_id") != config["selected_readout_id"]
        or value.get("readout_checkpoint_epoch") != config["selected_readout_checkpoint_epoch"]
        or value.get("readout_weight_mode") != config["selected_readout_weight_mode"]
    ):
        raise ContractError("Stage 4B selected pipeline differs from the registered Stage 5 input")


def _registry_row(
    registry: list[dict[str, Any]],
    *,
    kind: str,
    role: str,
    arm_id: str | None = None,
    candidate_id: str | None = None,
    initialization_seed: int | None = None,
    order_seed: int | None = None,
    readout_id: str | None = None,
    model_seed: int | None = None,
) -> dict[str, Any]:
    expected = {
        "kind": kind,
        "role": role,
        "arm_id": arm_id,
        "candidate_id": candidate_id,
        "initialization_seed": initialization_seed,
        "order_seed": order_seed,
        "readout_id": readout_id,
        "model_seed": model_seed,
    }
    matches = [
        row for row in registry if all(row.get(key) == value for key, value in expected.items())
    ]
    if len(matches) != 1:
        raise ContractError(f"Stage 4B freeze has {len(matches)} matches for {expected}")
    return dict(matches[0])


def _bind_checkpoint(
    runtime: Mapping[str, Any],
    registry: Mapping[str, Any],
    *,
    label: str,
) -> CheckpointBinding:
    path_value = runtime.get("path")
    if not isinstance(path_value, str) or not path_value:
        raise ContractError(f"{label}.path is missing")
    expected_file = require_sha256(runtime.get("sha256"), label=f"{label}.sha256")
    expected_state = require_sha256(
        runtime.get("model_state_sha256"), label=f"{label}.model_state_sha256"
    )
    if expected_file != registry.get("checkpoint_sha256") or expected_state != registry.get(
        "model_state_sha256"
    ):
        raise ContractError(f"{label} runtime binding differs from the frozen registry")
    path = Path(path_value)
    if not path.is_file():
        raise InfrastructureError(f"{label} checkpoint is unavailable: {path}")
    if file_sha256(path) != expected_file:
        raise ContractError(f"{label} checkpoint content changed")
    return CheckpointBinding(path, expected_file, expected_state, dict(registry))


def _expected_feature_contract() -> dict[str, Any]:
    stage4 = load_stage4_config()
    encoder = stage4["encoder"]
    return {
        key: encoder[key]
        for key in (
            "model_id",
            "architecture",
            "checkpoint_key",
            "source_model_tree_must_match_commit",
            "model_factory_kwargs",
            "preprocess",
            "model_input_size",
            "native_patch_grid",
            "pool_grid",
            "pooling",
            "output_shape",
            "frozen",
        )
    } | {
        "source_commit": encoder["source_commit"],
        "checkpoint_sha256": encoder["checkpoint_sha256"],
    }


def _validate_vjepa_identity(receipt: Mapping[str, Any]) -> None:
    stage4 = load_stage4_config()
    if (
        receipt.get("schema") != "switchdoor-stage4b-confirmation-latents-v1"
        or receipt.get("protocol_id") != load_stage4b_config()["protocol_id"]
        or receipt.get("scientific_config_sha256") != stage4b_scientific_config_sha256()
        or receipt.get("split") != "confirmation"
        or receipt.get("feature_contract") != _expected_feature_contract()
        or receipt.get("source_commit") != stage4["encoder"]["source_commit"]
        or receipt.get("factory") != VJEPA_FACTORY
        or receipt.get("factory_source_sha256") != encoder_factory_source_sha256(VJEPA_FACTORY)
        or receipt.get("cache_dtype") != "float16"
        or not isinstance(receipt.get("unique_frames"), int)
        or isinstance(receipt.get("unique_frames"), bool)
        or int(receipt["unique_frames"]) <= 0
    ):
        raise ContractError("V-JEPA identity receipt differs from the frozen Stage 4B encoder")
    for field in ("dataset_receipt_sha256", "frame_set_sha256", "latent_set_sha256"):
        require_sha256(receipt.get(field), label=f"V-JEPA {field}")


def _validate_qualified_stage4b_capsule(capsule: Mapping[str, Any]) -> None:
    execution = capsule.get("execution")
    qualification = capsule.get("qualification")
    if not isinstance(execution, Mapping) or not isinstance(qualification, Mapping):
        raise ContractError("Stage 4B qualified capsule lacks execution or qualification")
    expected_counts = {
        "true_next_readout": 12 * 256,
        "predictor_support": 64 * 256,
        "privileged_decision": 64 * 256,
        "pipeline_action": 64 * 12 * 256,
    }
    record_counts = execution.get("record_counts_expected_observed")
    if (
        capsule.get("execution_contract_valid") is not True
        or execution.get("fresh_l3_roots_expected_observed") != [256, 256]
        or execution.get("initialization_seeds_expected_observed") != [8, 8]
        or execution.get("readout_seeds_expected_observed") != [6, 6]
        or not isinstance(record_counts, Mapping)
        or dict(record_counts) != {key: [count, count] for key, count in expected_counts.items()}
        or execution.get("scientific_deviation_count") != 0
    ):
        raise ContractError("Stage 4B qualified capsule has an invalid execution contract")
    failures = execution.get("model_output_failures")
    if (
        not isinstance(failures, Mapping)
        or set(failures) != set(expected_counts)
        or any(
            not isinstance(value, int) or isinstance(value, bool) or value != 0
            for value in failures.values()
        )
    ):
        raise ContractError("Stage 4B qualified capsule retained model-output failures")
    rules = qualification.get("rules")
    if (
        qualification.get("all_pass") is not True
        or qualification.get("rules_are_not_execution_gates") is not True
        or not isinstance(rules, Mapping)
        or set(rules) != QUALIFIED_STAGE4B_RULE_KEYS
        or any(rules.get(key) is not True for key in QUALIFIED_STAGE4B_RULE_KEYS)
    ):
        raise ContractError("Stage 4B qualification fields contradict its qualified state")


def _checkpoint_choice(job: Job, selected: Mapping[str, Any]) -> tuple[int, str, str]:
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
    raise ContractError("Stage 4B selected binding names an unsupported job kind")


def _validate_registry_metadata(
    row: Mapping[str, Any],
    *,
    expected_jobs: Mapping[str, Job],
    selected: Mapping[str, Any],
    training_scales_sha256: str,
) -> Job:
    job_id = row.get("job_id")
    job = expected_jobs.get(str(job_id))
    if job is None:
        raise ContractError("Stage 4B selected checkpoint does not name a registered job")
    epoch, weight_mode, role = _checkpoint_choice(job, selected)
    expected = {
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
        "training_scales_sha256": training_scales_sha256,
    }
    if any(row.get(key) != value for key, value in expected.items()):
        raise ContractError("Stage 4B selected checkpoint metadata changed after freeze")
    require_sha256(row.get("job_receipt_sha256"), label="Stage 4B job receipt")
    return job


def _validate_checkpoint_payload(
    binding: CheckpointBinding,
    *,
    job: Job,
    epoch: int,
    weight_mode: str,
    training_scales_sha256: str,
) -> tuple[Any, ...]:
    try:
        payload = torch.load(binding.path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ContractError("cannot load a bound Stage 4B checkpoint") from exc
    lineage = payload.get("training_lineage") if isinstance(payload, Mapping) else None
    if (
        not isinstance(payload, Mapping)
        or payload.get("protocol_id") != load_stage4b_config()["protocol_id"]
        or payload.get("scientific_config_sha256") != stage4b_scientific_config_sha256()
        or payload.get("job") != job.to_dict()
        or payload.get("epoch") != epoch
        or payload.get("weight_mode") != weight_mode
        or payload.get("training_scales_sha256") != training_scales_sha256
        or not isinstance(lineage, Mapping)
        or not isinstance(payload.get("model_state"), Mapping)
        or state_dict_sha256(payload["model_state"]) != binding.model_state_sha256
    ):
        raise ContractError("bound Stage 4B checkpoint contents differ from their frozen job")
    signature = tuple(
        lineage.get(key)
        for key in ("initial_state_sha256", "schedule_sha256", "optimizer_steps", "parameter_count")
    )
    if (
        any(value is None for value in signature)
        or not isinstance(signature[2], int)
        or isinstance(signature[2], bool)
        or int(signature[2]) <= 0
        or not isinstance(signature[3], int)
        or isinstance(signature[3], bool)
        or int(signature[3]) <= 0
    ):
        raise ContractError("bound Stage 4B checkpoint lacks a valid training lineage")
    require_sha256(signature[0], label="Stage 4B initial state")
    require_sha256(signature[1], label="Stage 4B training schedule")
    return signature


def _validate_stage4b_binding(
    runtime: Mapping[str, Any], *, validate_checkpoint_payloads: bool
) -> tuple[FrozenStackBinding, ...]:
    stage4b = runtime.get("stage4b")
    if not isinstance(stage4b, Mapping):
        raise ContractError("runtime.stage4b must be an object")
    expected_implementation = load_config()["jepa"].get("source_implementation_sha256")
    if (
        require_sha256(expected_implementation, label="Stage 4/4B implementation")
        != jepa_source_implementation_sha256()
    ):
        raise ContractError("installed Stage 4/4B scientific implementation changed")
    freeze_path, freeze = _external_json(stage4b.get("confirmation_freeze", {}), label="freeze")
    _capsule_path, capsule = _external_json(
        stage4b.get("confirmation_capsule", {}), label="capsule"
    )
    selection_path, selection_lock = _external_json(
        stage4b.get("selection_lock", {}), label="selection_lock"
    )
    vjepa_path, vjepa_receipt = _external_json(
        stage4b.get("vjepa_identity_receipt", {}), label="vjepa_identity_receipt"
    )
    _validate_vjepa_identity(vjepa_receipt)
    source_id = load_config()["jepa"]["source_protocol_id"]
    if (
        freeze.get("schema") != "switchdoor-stage4b-confirmation-freeze-v1"
        or freeze.get("protocol_id") != source_id
        or capsule.get("schema") != "switchdoor-stage4b-confirmation-capsule-v1"
        or capsule.get("protocol_id") != source_id
        or capsule.get("result_state") != load_config()["jepa"]["required_source_result_state"]
    ):
        raise ContractError("Stage 4B source is not the required qualified confirmation")
    _validate_qualified_stage4b_capsule(capsule)
    source_config_sha256 = stage4b_scientific_config_sha256()
    if (
        freeze.get("scientific_config_sha256") != source_config_sha256
        or capsule.get("scientific_config_sha256") != source_config_sha256
    ):
        raise ContractError("Stage 4B source is not bound to the installed scientific config")
    if require_sha256(
        freeze.get("latent_receipt_sha256"), label="Stage 4B latent receipt"
    ) != file_sha256(vjepa_path):
        raise ContractError("V-JEPA identity receipt is not the one frozen by Stage 4B")
    selection_file_sha256 = file_sha256(selection_path)
    selection_contract_sha256 = hashlib.sha256(
        canonical_json_bytes(selection_lock) + b"\n"
    ).hexdigest()
    freeze_file_sha256 = file_sha256(freeze_path)
    capsule_identity = capsule.get("identity")
    if (
        selection_file_sha256 != selection_contract_sha256
        or freeze.get("selection_lock_sha256") != selection_contract_sha256
        or not isinstance(capsule_identity, Mapping)
        or capsule_identity.get("selection_lock_sha256") != selection_contract_sha256
        or capsule_identity.get("confirmation_freeze_sha256") != freeze_file_sha256
    ):
        raise ContractError("Stage 4B capsule, freeze, and selection identities do not compose")
    embedded = freeze.get("selection_lock")
    if not isinstance(embedded, Mapping) or canonical_sha256(embedded) != canonical_sha256(
        selection_lock
    ):
        raise ContractError("standalone and frozen Stage 4B selection locks differ")
    selected = selection_lock.get("selected_pipeline")
    if not isinstance(selected, Mapping):
        raise ContractError("Stage 4B selection lock lacks selected_pipeline")
    _selection_matches(selected)
    training_scales_sha256 = require_sha256(
        freeze.get("training_scales_sha256"), label="Stage 4B training scales"
    )
    if selection_lock.get("training_scales_sha256") != training_scales_sha256:
        raise ContractError("Stage 4B selection and freeze use different training scales")
    capsule_selected = capsule.get("selected_pipeline")
    if not isinstance(capsule_selected, Mapping) or canonical_sha256(
        capsule_selected
    ) != canonical_sha256(selected):
        raise ContractError("Stage 4B capsule and selection lock name different pipelines")
    raw_registry = freeze.get("checkpoint_registry")
    if not isinstance(raw_registry, list) or any(not isinstance(row, dict) for row in raw_registry):
        raise ContractError("Stage 4B checkpoint registry is malformed")
    registry: list[dict[str, Any]] = list(raw_registry)
    if {row.get("training_scales_sha256") for row in registry} != {training_scales_sha256}:
        raise ContractError("Stage 4B freeze registry does not share one training-scale receipt")
    expected_jobs = {job.job_id: job for job in confirmation_jobs(dict(selection_lock))}

    raw_bindings = stage4b.get("checkpoint_bindings")
    if not isinstance(raw_bindings, list) or len(raw_bindings) != 6:
        raise ContractError("runtime must bind exactly six Stage 4B stacks")
    runtime_by_stack = {
        str(row.get("stack_id")): row
        for row in raw_bindings
        if isinstance(row, Mapping) and isinstance(row.get("stack_id"), str)
    }
    if set(runtime_by_stack) != {stack.stack_id for stack in registered_stacks()}:
        raise ContractError("runtime checkpoint stack roster changed")

    result: list[FrozenStackBinding] = []
    predictor_id = str(load_config()["jepa"]["selected_predictor_id"])
    readout_id = str(load_config()["jepa"]["selected_readout_id"])
    for stack in registered_stacks():
        row = runtime_by_stack[stack.stack_id]
        oracle_registry = _registry_row(
            registry,
            kind="predictor",
            role="selected",
            arm_id="oracle_rule_jepa",
            candidate_id=predictor_id,
            initialization_seed=stack.initialization_seed,
            order_seed=stack.order_seed,
        )
        blind_registry = _registry_row(
            registry,
            kind="predictor",
            role="selected",
            arm_id="rule_blind_jepa",
            candidate_id=predictor_id,
            initialization_seed=stack.initialization_seed,
            order_seed=stack.order_seed,
        )
        readout_registry = _registry_row(
            registry,
            kind="readout",
            role="selected",
            readout_id=readout_id,
            model_seed=stack.readout_seed,
        )
        oracle_job = _validate_registry_metadata(
            oracle_registry,
            expected_jobs=expected_jobs,
            selected=selected,
            training_scales_sha256=training_scales_sha256,
        )
        blind_job = _validate_registry_metadata(
            blind_registry,
            expected_jobs=expected_jobs,
            selected=selected,
            training_scales_sha256=training_scales_sha256,
        )
        readout_job = _validate_registry_metadata(
            readout_registry,
            expected_jobs=expected_jobs,
            selected=selected,
            training_scales_sha256=training_scales_sha256,
        )
        if oracle_registry.get("training_scales_sha256") != blind_registry.get(
            "training_scales_sha256"
        ):
            raise ContractError("oracle/blind pair does not share registered training lineage")
        oracle_binding = _bind_checkpoint(
            row.get("oracle_predictor", {}), oracle_registry, label="oracle"
        )
        blind_binding = _bind_checkpoint(
            row.get("blind_predictor", {}), blind_registry, label="blind"
        )
        readout_binding = _bind_checkpoint(
            row.get("readout", {}), readout_registry, label="readout"
        )
        if validate_checkpoint_payloads:
            predictor_epoch = int(selected["checkpoint_epoch"])
            predictor_weight = str(selected["weight_mode"])
            oracle_lineage = _validate_checkpoint_payload(
                oracle_binding,
                job=oracle_job,
                epoch=predictor_epoch,
                weight_mode=predictor_weight,
                training_scales_sha256=training_scales_sha256,
            )
            blind_lineage = _validate_checkpoint_payload(
                blind_binding,
                job=blind_job,
                epoch=predictor_epoch,
                weight_mode=predictor_weight,
                training_scales_sha256=training_scales_sha256,
            )
            _validate_checkpoint_payload(
                readout_binding,
                job=readout_job,
                epoch=int(selected["readout_checkpoint_epoch"]),
                weight_mode=str(selected["readout_weight_mode"]),
                training_scales_sha256=training_scales_sha256,
            )
            if oracle_lineage != blind_lineage:
                raise ContractError("oracle/blind payload training lineage is not paired")
        result.append(
            FrozenStackBinding(
                stack,
                oracle_binding,
                blind_binding,
                readout_binding,
            )
        )
    return tuple(result)


def validate_stage4b_binding_metadata(
    runtime: Mapping[str, Any],
) -> tuple[FrozenStackBinding, ...]:
    """Bind receipts, registry metadata and checkpoint bytes without deserializing tensors."""

    return _validate_stage4b_binding(runtime, validate_checkpoint_payloads=False)


def validate_stage4b_binding(runtime: Mapping[str, Any]) -> tuple[FrozenStackBinding, ...]:
    """Fully validate receipts, checkpoint payloads and paired training lineage."""

    return _validate_stage4b_binding(runtime, validate_checkpoint_payloads=True)


def _load_checkpoint(binding: CheckpointBinding) -> dict[str, Any]:
    try:
        value = torch.load(binding.path, map_location="cpu", weights_only=True)
    except OSError as exc:
        raise InfrastructureError(f"cannot load checkpoint: {binding.path}") from exc
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ContractError("bound checkpoint payload cannot be deserialized") from exc
    if not isinstance(value, dict) or not isinstance(value.get("model_state"), dict):
        raise ContractError("checkpoint payload lacks model_state")
    if state_dict_sha256(value["model_state"]) != binding.model_state_sha256:
        raise ContractError("checkpoint model state differs from frozen receipt")
    return value


def instantiate_frozen_stack(
    binding: FrozenStackBinding, *, device: str
) -> tuple[torch.nn.Module, float, torch.nn.Module, float, torch.nn.Module]:
    """Load the paired predictors and shared readout without recursive artifact validation."""

    config = load_config()["jepa"]
    model_config = load_stage4b_config()
    oracle_payload = _load_checkpoint(binding.oracle_predictor)
    blind_payload = _load_checkpoint(binding.blind_predictor)
    readout_payload = _load_checkpoint(binding.readout)
    oracle = build_predictor(str(config["selected_predictor_id"]), model_config["predictor_model"])
    blind = build_predictor(str(config["selected_predictor_id"]), model_config["predictor_model"])
    readout = build_readout(model_config["readout_model"])
    try:
        oracle.load_state_dict(oracle_payload["model_state"], strict=True)
        blind.load_state_dict(blind_payload["model_state"], strict=True)
        readout.load_state_dict(readout_payload["model_state"], strict=True)
    except RuntimeError as exc:
        raise ContractError(
            "bound checkpoint is incompatible with its frozen architecture"
        ) from exc
    torch_device = torch.device(device)
    for model in (oracle, blind, readout):
        model.eval().to(torch_device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if model.training or any(parameter.requires_grad for parameter in model.parameters()):
            raise ContractError("a Stage 4B component is not frozen")
    oracle_scale = float(oracle_payload.get("residual_scale", 0.0))
    blind_scale = float(blind_payload.get("residual_scale", 0.0))
    if (
        not math.isfinite(oracle_scale)
        or not math.isfinite(blind_scale)
        or oracle_scale <= 0
        or blind_scale <= 0
    ):
        raise ContractError("predictor residual scale is missing or non-positive")
    return oracle, oracle_scale, blind, blind_scale, readout


__all__ = [
    "QUALIFIED_STAGE4B_RULE_KEYS",
    "CheckpointBinding",
    "FrozenStackBinding",
    "instantiate_frozen_stack",
    "jepa_source_implementation_sha256",
    "validate_stage4b_binding",
    "validate_stage4b_binding_metadata",
]
