"""Path-adaptive runtime validation and path-free Stage 7 scientific freeze."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from switchdoor_stage4.config import load_config as load_stage4_config
from switchdoor_stage4b.config import scientific_config_sha256 as stage4b_config_sha256
from switchdoor_stage4b.freeze import validate_confirmation_freeze
from switchdoor_stage5.design import registered_stacks
from switchdoor_stage6.binding import validate_freeze as validate_stage6_freeze
from switchdoor_stage6.config import load_config as load_stage6_config
from switchdoor_stage6.design import schedule_manifest as stage6_schedule_manifest
from switchdoor_stage6.population import (
    population_semantic_sha256 as stage6_population_semantic_sha256,
)
from switchdoor_stage6.population import root_manifest_rows as stage6_root_manifest_rows

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    file_sha256,
    read_json,
    require_sha256,
    write_json_new,
)
from .design import audit_design, training_job_manifest
from .population import (
    audit_population,
    historical_exclusion_union,
    validate_historical_exclusion_union,
)
from .training import PREDICTOR_INPUT_FIELDS, READOUT_INPUT_FIELDS


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"runtime.{label} must be an object")
    return value


def _bound_file(value: Any, *, label: str) -> tuple[Path, str]:
    spec = _mapping(value, label=label)
    path = spec.get("path")
    expected = require_sha256(spec.get("sha256"), label=f"runtime.{label}.sha256")
    if not isinstance(path, str) or not path:
        raise ContractError(f"runtime.{label}.path must be non-empty")
    artifact = Path(path)
    if not artifact.is_file():
        raise InfrastructureError(f"runtime.{label} is unavailable")
    if file_sha256(artifact) != expected:
        raise ContractError(f"runtime.{label} content differs from its receipt")
    return artifact, expected


def _required_path(value: Any, *, label: str, directory: bool = False) -> Path:
    if not isinstance(value, str) or not value:
        raise ContractError(f"runtime.{label} must be a non-empty path")
    path = Path(value)
    exists = path.is_dir() if directory else path.is_file()
    if not exists:
        kind = "directory" if directory else "file"
        raise InfrastructureError(f"runtime.{label} {kind} is unavailable")
    return path


def _validate_upstream_capsules(stage4b_path: Path, stage6_path: Path) -> None:
    config = load_config()
    stage4b = read_json(stage4b_path)
    stage6 = read_json(stage6_path)
    if (
        stage4b.get("schema") != "switchdoor-stage4b-confirmation-capsule-v1"
        or stage4b.get("protocol_id") != config["upstream"]["stage4b"]["protocol_id"]
        or stage4b.get("scientific_config_sha256")
        != config["upstream"]["stage4b"]["canonical_config_sha256"]
        or stage4b.get("execution_contract_valid") is not True
        or stage4b.get("result_state") != config["upstream"]["stage4b"]["required_result_state"]
        or stage4b.get("raw_artifacts_remain_server_internal") is not True
    ):
        raise ContractError("bound Stage 4B capsule is not the qualified input")
    if (
        stage6.get("schema") != "switchdoor-stage6-result-capsule-v1"
        or stage6.get("protocol_id") != config["upstream"]["stage6"]["protocol_id"]
        or stage6.get("scientific_config_sha256")
        != config["upstream"]["stage6"]["canonical_config_sha256"]
        or stage6.get("result_state") != config["upstream"]["stage6"]["required_result_state"]
        or stage6.get("raw_artifacts_remain_server_internal") is not True
    ):
        raise ContractError("bound Stage 6 capsule is not the registered negative result")


def _upstream_optimizer_updates(
    receipt_path: Path,
    *,
    component: str,
    checkpoint_model_state_sha256: str,
    expected_job_id: str,
) -> int:
    """Read the qualified Stage 4B job budget and bind the selected model state."""

    receipt = read_json(receipt_path)
    details = receipt.get("details")
    if (
        receipt.get("schema") != "switchdoor-stage4b-training-job-v1"
        or receipt.get("protocol_id") != load_config()["upstream"]["stage4b"]["protocol_id"]
        or receipt.get("scientific_config_sha256") != stage4b_config_sha256()
        or not isinstance(details, Mapping)
        or not isinstance(receipt.get("job"), Mapping)
        or receipt["job"].get("job_id") != expected_job_id
    ):
        raise ContractError("bound Stage 4B training receipt identity changed")
    expected_identifier = (
        ("candidate_id", "P0_stage4_broadcast_weighted_mse")
        if component == "p_old"
        else ("readout_id", "V2_five_action_listwise_ce")
    )
    if details.get(expected_identifier[0]) != expected_identifier[1]:
        raise ContractError(f"bound Stage 4B receipt is not the registered {component} model")
    updates = details.get("optimizer_steps")
    checkpoints = details.get("checkpoints")
    if (
        isinstance(updates, bool)
        or not isinstance(updates, int)
        or updates <= 0
        or not isinstance(checkpoints, Sequence)
        or isinstance(checkpoints, (str, bytes))
        or not any(
            isinstance(row, Mapping)
            and row.get("model_state_sha256") == checkpoint_model_state_sha256
            for row in checkpoints
        )
    ):
        raise ContractError("bound Stage 4B checkpoint is absent from its training receipt")
    return updates


def _qualified_stage4b_registry(
    confirmation_freeze: Mapping[str, Any], *, lineages: Sequence[str]
) -> dict[str, dict[str, Mapping[str, Any]]]:
    """Project the qualified Stage 4B registry to Stage 7's six named stacks."""

    stack_by_id = {stack.stack_id: stack for stack in registered_stacks()}
    if set(lineages) != set(stack_by_id):
        raise ContractError("Stage 7 base lineages differ from Stage 5's registered stacks")
    registry = confirmation_freeze.get("checkpoint_registry")
    if not isinstance(registry, Sequence) or isinstance(registry, (str, bytes)):
        raise ContractError("qualified Stage 4B freeze lacks its checkpoint registry")

    def one(**expected: Any) -> Mapping[str, Any]:
        matches = [
            row
            for row in registry
            if isinstance(row, Mapping)
            and all(row.get(key) == value for key, value in expected.items())
        ]
        if len(matches) != 1:
            raise ContractError("qualified Stage 4B checkpoint projection is absent or ambiguous")
        row = matches[0]
        for key in ("checkpoint_sha256", "model_state_sha256", "job_receipt_sha256"):
            require_sha256(row.get(key), label=f"qualified Stage 4B {key}")
        if not isinstance(row.get("job_id"), str) or not row["job_id"]:
            raise ContractError("qualified Stage 4B checkpoint lacks its job identity")
        return row

    result: dict[str, dict[str, Mapping[str, Any]]] = {}
    for lineage_id in lineages:
        stack = stack_by_id[lineage_id]
        common_predictor = {
            "kind": "predictor",
            "role": "reference",
            "candidate_id": "P0_stage4_broadcast_weighted_mse",
            "initialization_seed": stack.initialization_seed,
            "order_seed": stack.order_seed,
        }
        result[lineage_id] = {
            "p_old": one(**common_predictor, arm_id="oracle_rule_jepa"),
            "p_old_blind_control": one(**common_predictor, arm_id="rule_blind_jepa"),
            "v2": one(
                kind="readout",
                role="selected",
                readout_id="V2_five_action_listwise_ce",
                model_seed=stack.readout_seed,
            ),
        }
    return result


def validate_runtime(runtime: Mapping[str, Any]) -> dict[str, Any]:
    """Validate scientific identities while leaving scheduler/GPU choices adaptable."""

    config = load_config()
    stage4b = _mapping(runtime.get("stage4b"), label="stage4b")
    stage6 = _mapping(runtime.get("stage6"), label="stage6")
    environment = _mapping(runtime.get("environment"), label="environment")
    if not isinstance(runtime.get("run_nonce"), str) or not runtime["run_nonce"]:
        raise ContractError("runtime.run_nonce must be frozen before formal model calls")
    state_root = _required_path(runtime.get("state_root"), label="state_root", directory=True)
    artifact_root = _required_path(
        runtime.get("artifact_root"), label="artifact_root", directory=True
    )
    if state_root.resolve() == artifact_root.resolve():
        raise ContractError("durable state and derived artifact roots must be distinct")

    stage4b_capsule_path, stage4b_capsule_sha = _bound_file(
        stage4b.get("qualified_capsule"), label="stage4b.qualified_capsule"
    )
    stage6_capsule_path, stage6_capsule_sha = _bound_file(
        stage6.get("result_capsule"), label="stage6.result_capsule"
    )
    _validate_upstream_capsules(stage4b_capsule_path, stage6_capsule_path)
    file_bindings: dict[str, str] = {
        "stage4b_qualified_capsule": stage4b_capsule_sha,
        "stage6_result_capsule": stage6_capsule_sha,
    }
    for namespace, source, keys in (
        (
            "stage4b",
            stage4b,
            ("scientific_freeze", "selection_lock", "vjepa_identity_receipt"),
        ),
        (
            "stage6",
            stage6,
            (
                "formal_score",
                "scientific_freeze",
                "root_manifest",
                "formal_schedule",
                "execution_receipt",
                "trajectory_rows_receipt",
            ),
        ),
        (
            "environment",
            environment,
            ("canonical_registry", "exact_solver_receipt", "historical_exclusion_union"),
        ),
    ):
        for key in keys:
            _path, digest = _bound_file(source.get(key), label=f"{namespace}.{key}")
            file_bindings[f"{namespace}_{key}"] = digest

    historical_union_path, _ = _bound_file(
        environment.get("historical_exclusion_union"),
        label="environment.historical_exclusion_union",
    )
    historical_union = validate_historical_exclusion_union(read_json(historical_union_path))
    historical_union_semantic_sha256 = require_sha256(
        historical_union.get("historical_exclusion_union_sha256"),
        label="historical exclusion union semantic identity",
    )

    stage4b_freeze_path, _ = _bound_file(
        stage4b.get("scientific_freeze"), label="stage4b.scientific_freeze"
    )
    stage6_freeze_path, _ = _bound_file(
        stage6.get("scientific_freeze"), label="stage6.scientific_freeze"
    )
    stage4b_freeze = validate_confirmation_freeze(stage4b_freeze_path)
    stage6_freeze = validate_stage6_freeze(read_json(stage6_freeze_path))
    stage6_frozen_bindings = stage6_freeze.get("bindings")
    if (
        stage4b_freeze.get("selection_lock_sha256") != file_bindings["stage4b_selection_lock"]
        or not isinstance(stage6_frozen_bindings, Mapping)
        or stage6_frozen_bindings.get("stage4b_qualified_capsule_sha256")
        != file_bindings["stage4b_qualified_capsule"]
    ):
        raise ContractError("Stage 4B/Stage 6 frozen provenance chain changed")

    stage4b_capsule = read_json(stage4b_capsule_path)
    stage4b_identity = stage4b_capsule.get("identity")
    if (
        not isinstance(stage4b_identity, Mapping)
        or stage4b_identity.get("selection_lock_sha256") != file_bindings["stage4b_selection_lock"]
        or stage4b_identity.get("confirmation_freeze_sha256")
        != file_bindings["stage4b_scientific_freeze"]
    ):
        raise ContractError("Stage 4B capsule is not bound to the supplied freeze/selection")
    stage6_capsule = read_json(stage6_capsule_path)
    stage6_score_path, _stage6_score_file_sha = _bound_file(
        stage6.get("formal_score"), label="stage6.formal_score"
    )
    stage6_root_manifest_path, _ = _bound_file(
        stage6.get("root_manifest"), label="stage6.root_manifest"
    )
    stage6_schedule_path, _ = _bound_file(
        stage6.get("formal_schedule"), label="stage6.formal_schedule"
    )
    stage6_score = read_json(stage6_score_path)
    expected_stage6_root_manifest = {
        "schema": "switchdoor-stage6-root-manifest-v1",
        "protocol_id": load_stage6_config()["protocol_id"],
        "scientific_config_sha256": config["upstream"]["stage6"]["canonical_config_sha256"],
        "rows": stage6_root_manifest_rows(),
        "row_count": 64,
        "population_semantic_sha256": stage6_population_semantic_sha256(),
    }
    expected_stage6_schedule = stage6_schedule_manifest()
    if (
        read_json(stage6_root_manifest_path) != expected_stage6_root_manifest
        or read_json(stage6_schedule_path) != expected_stage6_schedule
        or stage6_score.get("schema") != "switchdoor-stage6-formal-score-v1"
        or stage6_score.get("protocol_id") != load_stage6_config()["protocol_id"]
        or stage6_score.get("scientific_config_sha256")
        != config["upstream"]["stage6"]["canonical_config_sha256"]
        or stage6_score.get("result_state") != config["upstream"]["stage6"]["required_result_state"]
        or stage6_score.get("root_manifest_sha256") != stage6_population_semantic_sha256()
        or stage6_score.get("formal_schedule_sha256") != expected_stage6_schedule["schedule_sha256"]
    ):
        raise ContractError("Stage 6 score/root/schedule artifacts differ from their registry")
    stage6_sources = stage6_capsule.get("source_receipts")
    if (
        stage6_capsule.get("source_score_sha256") != canonical_sha256(stage6_score)
        or not isinstance(stage6_sources, Mapping)
        or stage6_sources.get("scientific_freeze") != file_bindings["stage6_scientific_freeze"]
        or stage6_sources.get("root_manifest") != file_bindings["stage6_root_manifest"]
        or stage6_sources.get("formal_schedule") != file_bindings["stage6_formal_schedule"]
        or stage6_sources.get("execution_receipt") != file_bindings["stage6_execution_receipt"]
        or stage6_sources.get("trajectory_rows") != file_bindings["stage6_trajectory_rows_receipt"]
    ):
        raise ContractError("Stage 6 capsule is not bound to the supplied score/design inputs")

    checkpoint_rows = stage4b.get("base_checkpoint_bindings")
    expected_lineages = load_config()["population"]["development"]["lineages"]
    qualified_registry = _qualified_stage4b_registry(stage4b_freeze, lineages=expected_lineages)
    if not isinstance(checkpoint_rows, Sequence) or isinstance(checkpoint_rows, (str, bytes)):
        raise ContractError("runtime.stage4b.base_checkpoint_bindings must be an array")
    by_lineage: dict[str, dict[str, Any]] = {}
    for source in checkpoint_rows:
        row = _mapping(source, label="stage4b.base_checkpoint_bindings[]")
        lineage = row.get("lineage_id")
        if not isinstance(lineage, str) or lineage in by_lineage:
            raise ContractError("base checkpoint lineage is missing or duplicated")
        component_receipts: dict[str, Any] = {}
        for component in ("p_old", "v2"):
            expected_component = qualified_registry[lineage][component]
            spec = _mapping(row.get(component), label=f"base checkpoint {component}")
            checkpoint_path = spec.get("path")
            checkpoint_sha = require_sha256(
                spec.get("sha256"), label=f"{lineage}.{component}.sha256"
            )
            model_sha = require_sha256(
                spec.get("model_state_sha256"),
                label=f"{lineage}.{component}.model_state_sha256",
            )
            if not isinstance(checkpoint_path, str) or not Path(checkpoint_path).is_file():
                raise InfrastructureError(f"base checkpoint is unavailable: {lineage}/{component}")
            if file_sha256(checkpoint_path) != checkpoint_sha:
                raise ContractError(f"base checkpoint bytes changed: {lineage}/{component}")
            receipt_path, receipt_sha = _bound_file(
                spec.get("training_receipt"),
                label=f"stage4b.base_checkpoint_bindings.{lineage}.{component}.training_receipt",
            )
            if (
                checkpoint_sha != expected_component["checkpoint_sha256"]
                or model_sha != expected_component["model_state_sha256"]
                or receipt_sha != expected_component["job_receipt_sha256"]
            ):
                raise ContractError(
                    f"base checkpoint is not the qualified Stage 4B {lineage}/{component}"
                )
            optimizer_updates = _upstream_optimizer_updates(
                receipt_path,
                component=component,
                checkpoint_model_state_sha256=model_sha,
                expected_job_id=str(expected_component["job_id"]),
            )
            predictor_residual_scale: float | None = None
            if component == "p_old":
                try:
                    checkpoint_payload = torch.load(
                        checkpoint_path, map_location="cpu", weights_only=True
                    )
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    raise ContractError("cannot load a bound P0 checkpoint") from exc
                if not isinstance(checkpoint_payload, Mapping):
                    raise ContractError("bound P0 checkpoint payload is malformed")
                raw_scale = checkpoint_payload.get("residual_scale")
                if (
                    isinstance(raw_scale, bool)
                    or not isinstance(raw_scale, (int, float))
                    or not math.isfinite(float(raw_scale))
                    or float(raw_scale) <= 0
                ):
                    raise ContractError("bound P0 checkpoint lacks a valid residual scale")
                predictor_residual_scale = float(raw_scale)
            component_receipts[component] = {
                "checkpoint_sha256": checkpoint_sha,
                "model_state_sha256": model_sha,
                "training_receipt_sha256": receipt_sha,
                "optimizer_updates": optimizer_updates,
                "predictor_residual_scale": predictor_residual_scale,
            }
        by_lineage[lineage] = component_receipts
    if list(by_lineage) != list(expected_lineages):
        raise ContractError("base checkpoint lineage roster or order changed")
    stage6_bindings = stage6_freeze.get("bindings")
    stage6_stacks = (
        stage6_bindings.get("checkpoint_binding_identities")
        if isinstance(stage6_bindings, Mapping)
        else None
    )
    if not isinstance(stage6_stacks, Mapping):
        raise ContractError("Stage 6 freeze lacks primary JEPA stack identities")
    expected_stage6_lineages = {
        str(row["lineage_id"]) for row in load_stage6_config()["population"]["lineages"]
    }
    if set(stage6_stacks) != expected_stage6_lineages:
        raise ContractError("Stage 6 primary JEPA lineage roster changed")
    for lineage, expected_identity in stage6_stacks.items():
        if lineage not in qualified_registry:
            raise ContractError("Stage 6 primary lineage is absent from Stage 7 bases")
        stage4_rows = qualified_registry[str(lineage)]
        actual_identity = canonical_sha256(
            {
                "stack_id": lineage,
                "oracle": by_lineage[str(lineage)]["p_old"]["checkpoint_sha256"],
                "blind": stage4_rows["p_old_blind_control"]["checkpoint_sha256"],
                "readout": by_lineage[str(lineage)]["v2"]["checkpoint_sha256"],
            }
        )
        if actual_identity != expected_identity:
            raise ContractError("Stage 7 base stack differs from its Stage 6 execution identity")

    vjepa_checkpoint = _required_path(
        stage4b.get("vjepa_checkpoint_path"), label="stage4b.vjepa_checkpoint_path"
    )
    expected_vjepa_sha = load_stage4_config()["encoder"]["checkpoint_sha256"]
    if file_sha256(vjepa_checkpoint) != expected_vjepa_sha:
        raise ContractError("runtime V-JEPA checkpoint differs from the frozen Stage 4 identity")
    _required_path(
        stage4b.get("vjepa_source_root"),
        label="stage4b.vjepa_source_root",
        directory=True,
    )
    _required_path(stage4b.get("source_root"), label="stage4b.source_root", directory=True)
    _required_path(stage6.get("source_root"), label="stage6.source_root", directory=True)
    _required_path(environment.get("source_root"), label="environment.source_root", directory=True)

    _required_path(
        stage6.get("raw_trajectory_root"),
        label="stage6.raw_trajectory_root",
        directory=True,
    )
    return {
        "scientific_file_receipts": dict(sorted(file_bindings.items())),
        "base_checkpoint_receipts": by_lineage,
        "vjepa_checkpoint_sha256": expected_vjepa_sha,
        "stage6_diagnostic_source_receipts": {
            "execution_receipt": file_bindings["stage6_execution_receipt"],
            "trajectory_rows": file_bindings["stage6_trajectory_rows_receipt"],
        },
        "stage6_diagnostic_is_read_only_non_scoring_input": True,
        "historical_exclusion_union_semantic_sha256": historical_union_semantic_sha256,
        "run_nonce": runtime["run_nonce"],
        "runtime_binding_sha256": canonical_sha256(
            {
                "scientific_file_receipts": file_bindings,
                "base_checkpoint_receipts": by_lineage,
                "vjepa_checkpoint_sha256": expected_vjepa_sha,
                "stage6_diagnostic_source_receipts": {
                    "execution_receipt": file_bindings["stage6_execution_receipt"],
                    "trajectory_rows": file_bindings["stage6_trajectory_rows_receipt"],
                },
                "historical_exclusion_union_semantic_sha256": historical_union_semantic_sha256,
                "run_nonce": runtime["run_nonce"],
            }
        ),
    }


def create_scientific_freeze(
    runtime: Mapping[str, Any],
    *,
    source_revision: str,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Bind the preselection design before any Stage 7 formal model call."""

    if (
        not isinstance(source_revision, str)
        or not source_revision
        or len(source_revision) > 128
        or source_revision.startswith(("/", "~"))
    ):
        raise ContractError("source revision must be one bounded non-path identity")
    binding = validate_runtime(runtime)
    population = audit_population()
    design = audit_design()
    training_jobs = training_job_manifest()
    value = {
        "schema": "switchdoor-stage7-scientific-freeze-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "source_revision": source_revision,
        "runtime_binding": binding,
        "population_audit_sha256": canonical_sha256(population),
        "development_design_audit_sha256": canonical_sha256(design),
        "development_training_job_manifest_sha256": canonical_sha256(training_jobs),
        "deployment_input_allowlists": {
            "p_cont": sorted(PREDICTOR_INPUT_FIELDS),
            "v_cost": sorted(READOUT_INPUT_FIELDS),
        },
        "vjepa_encoder_updates": 0,
        "confirmation_population_materialized": False,
        "reader_or_llm_loaded": False,
    }
    value["scientific_freeze_sha256"] = canonical_sha256(value)
    if output_path is not None:
        write_json_new(output_path, value)
    return value


def validate_scientific_freeze(value: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute every path-free scientific identity in a Stage 7 freeze."""

    expected_fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "source_revision",
        "runtime_binding",
        "population_audit_sha256",
        "development_design_audit_sha256",
        "development_training_job_manifest_sha256",
        "deployment_input_allowlists",
        "vjepa_encoder_updates",
        "confirmation_population_materialized",
        "reader_or_llm_loaded",
        "scientific_freeze_sha256",
    }
    if (
        set(value) != expected_fields
        or value.get("schema") != "switchdoor-stage7-scientific-freeze-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
    ):
        raise ContractError("Stage 7 scientific freeze identity or fields changed")
    source_revision = value.get("source_revision")
    if (
        not isinstance(source_revision, str)
        or not source_revision
        or len(source_revision) > 128
        or source_revision.startswith(("/", "~"))
    ):
        raise ContractError("Stage 7 scientific freeze source revision is malformed")
    expected_allowlists = {
        "p_cont": sorted(PREDICTOR_INPUT_FIELDS),
        "v_cost": sorted(READOUT_INPUT_FIELDS),
    }
    if (
        value.get("population_audit_sha256") != canonical_sha256(audit_population())
        or value.get("development_design_audit_sha256") != canonical_sha256(audit_design())
        or value.get("development_training_job_manifest_sha256")
        != canonical_sha256(training_job_manifest())
        or value.get("deployment_input_allowlists") != expected_allowlists
        or value.get("vjepa_encoder_updates") != 0
        or value.get("confirmation_population_materialized") is not False
        or value.get("reader_or_llm_loaded") is not False
    ):
        raise ContractError("Stage 7 scientific freeze no longer matches the registered design")

    binding = value.get("runtime_binding")
    expected_binding_fields = {
        "scientific_file_receipts",
        "base_checkpoint_receipts",
        "vjepa_checkpoint_sha256",
        "stage6_diagnostic_source_receipts",
        "stage6_diagnostic_is_read_only_non_scoring_input",
        "historical_exclusion_union_semantic_sha256",
        "run_nonce",
        "runtime_binding_sha256",
    }
    if not isinstance(binding, Mapping) or set(binding) != expected_binding_fields:
        raise ContractError("Stage 7 runtime binding fields changed")
    receipts = binding.get("scientific_file_receipts")
    expected_receipt_keys = {
        "stage4b_qualified_capsule",
        "stage6_result_capsule",
        "stage4b_scientific_freeze",
        "stage4b_selection_lock",
        "stage4b_vjepa_identity_receipt",
        "stage6_formal_score",
        "stage6_scientific_freeze",
        "stage6_root_manifest",
        "stage6_formal_schedule",
        "stage6_execution_receipt",
        "stage6_trajectory_rows_receipt",
        "environment_canonical_registry",
        "environment_exact_solver_receipt",
        "environment_historical_exclusion_union",
    }
    if not isinstance(receipts, Mapping) or set(receipts) != expected_receipt_keys:
        raise ContractError("Stage 7 upstream scientific receipt roster changed")
    for label, digest in receipts.items():
        require_sha256(digest, label=f"scientific_file_receipts.{label}")

    expected_lineages = tuple(load_config()["population"]["development"]["lineages"])
    bases = binding.get("base_checkpoint_receipts")
    if not isinstance(bases, Mapping) or tuple(bases) != expected_lineages:
        raise ContractError("Stage 7 base checkpoint lineage roster changed")
    for lineage, components in bases.items():
        if not isinstance(components, Mapping) or set(components) != {"p_old", "v2"}:
            raise ContractError(f"base checkpoint components changed for {lineage}")
        for component, receipt in components.items():
            if not isinstance(receipt, Mapping) or set(receipt) != {
                "checkpoint_sha256",
                "model_state_sha256",
                "training_receipt_sha256",
                "optimizer_updates",
                "predictor_residual_scale",
            }:
                raise ContractError(f"base checkpoint receipt changed for {lineage}/{component}")
            for key in (
                "checkpoint_sha256",
                "model_state_sha256",
                "training_receipt_sha256",
            ):
                require_sha256(receipt.get(key), label=f"{lineage}.{component}.{key}")
            updates = receipt.get("optimizer_updates")
            if isinstance(updates, bool) or not isinstance(updates, int) or updates <= 0:
                raise ContractError("base optimizer update budget must be positive")
            residual_scale = receipt.get("predictor_residual_scale")
            if component == "p_old":
                if (
                    isinstance(residual_scale, bool)
                    or not isinstance(residual_scale, (int, float))
                    or not math.isfinite(float(residual_scale))
                    or float(residual_scale) <= 0
                ):
                    raise ContractError("base P0 residual scale must be finite and positive")
            elif residual_scale is not None:
                raise ContractError("base V2 receipt cannot carry a predictor residual scale")
    expected_vjepa_sha = load_stage4_config()["encoder"]["checkpoint_sha256"]
    diagnostics = binding.get("stage6_diagnostic_source_receipts")
    if (
        binding.get("vjepa_checkpoint_sha256") != expected_vjepa_sha
        or not isinstance(diagnostics, Mapping)
        or dict(diagnostics)
        != {
            "execution_receipt": receipts["stage6_execution_receipt"],
            "trajectory_rows": receipts["stage6_trajectory_rows_receipt"],
        }
        or binding.get("stage6_diagnostic_is_read_only_non_scoring_input") is not True
        or binding.get("historical_exclusion_union_semantic_sha256")
        != historical_exclusion_union()["historical_exclusion_union_sha256"]
        or not isinstance(binding.get("run_nonce"), str)
        or not binding["run_nonce"]
    ):
        raise ContractError("Stage 7 V-JEPA or Stage 6 diagnostic binding changed")
    runtime_payload = {
        "scientific_file_receipts": dict(receipts),
        "base_checkpoint_receipts": dict(bases),
        "vjepa_checkpoint_sha256": expected_vjepa_sha,
        "stage6_diagnostic_source_receipts": dict(diagnostics),
        "historical_exclusion_union_semantic_sha256": binding[
            "historical_exclusion_union_semantic_sha256"
        ],
        "run_nonce": binding["run_nonce"],
    }
    if binding.get("runtime_binding_sha256") != canonical_sha256(runtime_payload):
        raise ContractError("Stage 7 runtime binding digest changed")
    frozen_payload = dict(value)
    declared_freeze_sha = require_sha256(
        frozen_payload.pop("scientific_freeze_sha256"), label="scientific_freeze_sha256"
    )
    if declared_freeze_sha != canonical_sha256(frozen_payload):
        raise ContractError("Stage 7 scientific freeze digest changed")
    return dict(value)


__all__ = ["create_scientific_freeze", "validate_runtime", "validate_scientific_freeze"]
