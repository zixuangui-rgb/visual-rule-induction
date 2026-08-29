"""Bind qualified upstream components and the Stage 6 scientific roster by content."""

from __future__ import annotations

import hashlib
import importlib
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from switchdoor_stage5.binding import jepa_source_implementation_sha256
from switchdoor_stage5.capsule import SOURCE_RECEIPT_KEYS as STAGE5_SOURCE_RECEIPT_KEYS
from switchdoor_stage5.capsule import VALIDITY_CHECK_KEYS as STAGE5_VALIDITY_CHECK_KEYS
from switchdoor_stage5.config import DEFAULT_CONFIG_PATH as STAGE5_CONFIG_PATH
from switchdoor_stage5.config import load_config as load_stage5_config
from switchdoor_stage5.config import scientific_config_sha256 as stage5_config_sha256
from switchdoor_stage5.runtime import (
    load_runtime,
    validate_reader_source,
    validated_checkpoint_binding_identities,
)

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    file_sha256,
    read_json,
    require_sha256,
)
from .design import audit_design, schedule_manifest
from .exact_challenge import audit_exact_challenge
from .population import audit_population, population_semantic_sha256

_SCIENTIFIC_UPSTREAM_MODULES = (
    "switchdoor_ab.contracts",
    "switchdoor_ab.environment",
    "switchdoor_ab.experiment_a",
    "switchdoor_ab.parser",
    "switchdoor_ab.planning",
    "switchdoor_ab.reader",
    "switchdoor_ab.topology",
    "switchdoor_stage3.config",
    "switchdoor_stage5.belief",
    "switchdoor_stage5.binding",
    "switchdoor_stage5.bridge",
    "switchdoor_stage5.config",
    "switchdoor_stage5.contracts",
    "switchdoor_stage5.design",
    "switchdoor_stage5.reader_execution",
    "switchdoor_stage5.runtime",
    "switchdoor_three_level.layouts",
    "switchdoor_three_level.model",
    "switchdoor_three_level.solver",
)

_STAGE5_QUALIFICATION_CHECK_KEYS = {
    "execution_contract_valid",
    "structural_headroom_all_roots",
    "exact_headroom_estimate_positive",
    "exact_headroom_ci_lower_positive",
    "primary_estimate_positive",
    "primary_ci_lower_positive",
    "all_six_stack_directions_positive",
    "qualified",
}


def scientific_implementation_sha256() -> str:
    """Hash this implementation and every imported upstream scientific interface."""

    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py"), key=lambda item: item.name):
        digest.update(f"switchdoor_stage6.{path.name}".encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    for module_name in _SCIENTIFIC_UPSTREAM_MODULES:
        module = importlib.import_module(module_name)
        source_path = Path(inspect.getfile(module)).resolve()
        if not source_path.is_file():
            raise InfrastructureError(f"scientific source is unavailable: {module_name}")
        digest.update(module_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def reader_model_binding(reader: Mapping[str, Any]) -> dict[str, Any]:
    """Project the frozen Reader model identities without server paths."""

    adapters = reader.get("adapters")
    if not isinstance(adapters, Mapping) or set(adapters) != {0, 1, 2}:
        raise ContractError("validated Reader source lacks its three adapter identities")
    value = {
        "base_model_identity": reader.get("base_model_identity"),
        "reader_prompt_sha256": reader.get("reader_prompt_sha256"),
        "adapter_tree_sha256_by_seed": {
            str(seed): adapters[seed].get("tree_sha256")
            for seed in range(3)
            if isinstance(adapters[seed], Mapping)
        },
    }
    if (
        not isinstance(value["base_model_identity"], str)
        or not value["base_model_identity"]
        or len(value["adapter_tree_sha256_by_seed"]) != 3
    ):
        raise ContractError("validated Reader model identity is incomplete")
    require_sha256(value["reader_prompt_sha256"], label="Reader prompt identity")
    for seed, digest in value["adapter_tree_sha256_by_seed"].items():
        require_sha256(digest, label=f"Reader adapter {seed}")
    return value


def model_free_preflight_sha256() -> str:
    return canonical_sha256(
        {
            "population": audit_population(),
            "design": audit_design(),
            "exact_challenge": audit_exact_challenge(),
        }
    )


def reader_binding_identity(reader: Mapping[str, Any]) -> str:
    """Bind Reader and Protocol C identities without binding server paths."""

    return canonical_sha256(
        {
            "reader_model_binding": reader_model_binding(reader),
            "protocol_c_binding_id": reader.get("protocol_c_binding_id"),
            "protocol_c_confirmation_run_id": reader.get("protocol_c_confirmation_run_id"),
        }
    )


def _stage5_source_sha256() -> str:
    """Reproduce Stage 5's path-free source-tree receipt from installed bytes."""

    module_root = Path(inspect.getfile(load_stage5_config)).resolve().parent
    files = {
        f"switchdoor_stage5/{path.name}": file_sha256(path)
        for path in sorted(module_root.glob("*.py"), key=lambda item: item.name)
    }
    files["config/experiment.json"] = file_sha256(STAGE5_CONFIG_PATH)
    return canonical_sha256(files)


def _runtime_receipt(runtime: Mapping[str, Any], *keys: str) -> str:
    value: Any = runtime
    for key in keys:
        if not isinstance(value, Mapping):
            raise ContractError("upstream runtime receipt structure changed")
        value = value.get(key)
    if not isinstance(value, Mapping):
        raise ContractError("upstream runtime receipt entry is missing")
    return require_sha256(value.get("sha256"), label="upstream runtime receipt")


def _expected_stage5_component_receipts(
    runtime: Mapping[str, Any],
    reader: Mapping[str, Any],
    checkpoint_bindings: Mapping[str, str],
) -> dict[str, str]:
    """Rebind every Stage 5 receipt that identifies a reused Stage 6 component."""

    adapters = reader.get("adapters")
    if not isinstance(adapters, Mapping) or set(adapters) != {0, 1, 2}:
        raise ContractError("validated Reader adapter roster changed")
    adapter_set = {
        str(seed): require_sha256(adapters[seed].get("tree_sha256"), label=f"Reader adapter {seed}")
        for seed in range(3)
        if isinstance(adapters[seed], Mapping)
    }
    if set(adapter_set) != {"0", "1", "2"}:
        raise ContractError("validated Reader adapter identities are incomplete")
    return {
        "stage5_source": _stage5_source_sha256(),
        "protocol_c_freeze": _runtime_receipt(runtime, "protocol_c_freeze"),
        "protocol_c_score": _runtime_receipt(runtime, "protocol_c_score"),
        "protocol_c_confirmation_receipt": _runtime_receipt(
            runtime, "protocol_c_confirmation_receipt"
        ),
        "qwen_base_model_identity": canonical_sha256(
            {"identity": reader.get("base_model_identity")}
        ),
        "reader_prompt": require_sha256(
            reader.get("reader_prompt_sha256"), label="Reader prompt receipt"
        ),
        "reader_adapter_set": canonical_sha256(adapter_set),
        "stage4b_confirmation_freeze": _runtime_receipt(runtime, "stage4b", "confirmation_freeze"),
        "stage4b_confirmation_capsule": _runtime_receipt(
            runtime, "stage4b", "confirmation_capsule"
        ),
        "stage4b_selection_lock": _runtime_receipt(runtime, "stage4b", "selection_lock"),
        "stage4b_vjepa_identity": _runtime_receipt(runtime, "stage4b", "vjepa_identity_receipt"),
        "stage4b_checkpoint_binding_set": canonical_sha256(
            dict(sorted(checkpoint_bindings.items()))
        ),
        "stage4_stage4b_implementation": jepa_source_implementation_sha256(),
    }


def _bound_json(runtime: Mapping[str, Any], key: str) -> tuple[dict[str, Any], str]:
    spec = runtime.get(key)
    if not isinstance(spec, Mapping):
        raise ContractError(f"runtime.{key} must bind one JSON artifact")
    path = spec.get("path")
    expected = require_sha256(spec.get("sha256"), label=key)
    if not isinstance(path, str) or not Path(path).is_file():
        raise InfrastructureError(f"runtime.{key} is unavailable")
    if file_sha256(path) != expected:
        raise ContractError(f"runtime.{key} content changed")
    return read_json(path), expected


def validate_upstream(runtime: Mapping[str, Any]) -> dict[str, Any]:
    stage5, stage5_sha = _bound_json(runtime, "stage5_qualified_capsule")
    stage4b, stage4b_sha = _bound_json(runtime, "stage4b_qualified_capsule")
    if (
        stage5.get("schema") != "switchdoor-stage5-result-capsule-v1"
        or stage5.get("protocol_id") != load_stage5_config()["protocol_id"]
        or stage5.get("scientific_config_sha256") != stage5_config_sha256()
        or stage5.get("result_state") != "QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE"
        or stage5.get("raw_artifacts_remain_server_internal") is not True
        or stage5.get("claim_boundary") != load_stage5_config()["claim_boundary"]
    ):
        raise ContractError("Stage 5 capsule is not the required qualified result")
    stage5_validity = stage5.get("validity_checks")
    stage5_qualification = stage5.get("qualification_checks")
    if (
        not isinstance(stage5_validity, Mapping)
        or set(stage5_validity) != set(STAGE5_VALIDITY_CHECK_KEYS)
        or any(value is not True for value in stage5_validity.values())
        or not isinstance(stage5_qualification, Mapping)
        or set(stage5_qualification) != _STAGE5_QUALIFICATION_CHECK_KEYS
        or any(value is not True for value in stage5_qualification.values())
    ):
        raise ContractError("Stage 5 qualified capsule fails its own validity checks")
    if (
        stage4b.get("schema") != "switchdoor-stage4b-confirmation-capsule-v1"
        or stage4b.get("result_state") != "QUALIFIED_STABLE_RULE_JEPA_PIPELINE"
    ):
        raise ContractError("Stage 4B capsule is not the required qualified result")
    stage4b_runtime = runtime.get("stage4b")
    nested_capsule = (
        stage4b_runtime.get("confirmation_capsule")
        if isinstance(stage4b_runtime, Mapping)
        else None
    )
    if not isinstance(nested_capsule, Mapping) or nested_capsule.get("sha256") != stage4b_sha:
        raise ContractError("top-level and checkpoint-bound Stage 4B capsules differ")
    reader = validate_reader_source(runtime)
    reader_model = reader_model_binding(reader)
    reader_identity = reader_binding_identity(reader)
    stacks = validated_checkpoint_binding_identities(runtime)
    stage5_receipts = stage5.get("source_receipt_sha256")
    if not isinstance(stage5_receipts, Mapping) or set(stage5_receipts) != set(
        STAGE5_SOURCE_RECEIPT_KEYS
    ):
        raise ContractError("Stage 5 capsule source-receipt roster changed")
    for key, digest in stage5_receipts.items():
        require_sha256(digest, label=f"Stage 5 source receipt {key}")
    expected_receipts = _expected_stage5_component_receipts(runtime, reader, stacks)
    for key, expected in expected_receipts.items():
        if stage5_receipts.get(key) != expected:
            raise ContractError(f"Stage 5 capsule reused component differs: {key}")
    configured = {str(row["lineage_id"]) for row in load_config()["population"]["lineages"]}
    if not configured <= set(stacks):
        raise ContractError("runtime does not contain every registered primary JEPA lineage")
    return {
        "stage5_qualified_capsule_sha256": stage5_sha,
        "stage4b_qualified_capsule_sha256": stage4b_sha,
        "reader": reader,
        "reader_source_identity": reader_identity,
        "reader_model_binding": reader_model,
        "stage5_reused_component_receipts_sha256": canonical_sha256(expected_receipts),
        "checkpoint_binding_identities": {key: stacks[key] for key in sorted(configured)},
    }


def build_freeze(runtime_path: str | Path) -> dict[str, Any]:
    runtime = load_runtime(runtime_path)
    state_root = runtime.get("state_root")
    run_nonce = runtime.get("run_nonce")
    if (
        not isinstance(state_root, str)
        or not Path(state_root).is_absolute()
        or not isinstance(run_nonce, str)
        or not run_nonce
    ):
        raise ContractError("runtime must provide an absolute durable state_root and run_nonce")
    upstream = validate_upstream(runtime)
    schedule = schedule_manifest()
    bindings = {
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "population_semantic_sha256": population_semantic_sha256(),
        "formal_schedule_sha256": schedule["schedule_sha256"],
        "model_free_preflight_sha256": model_free_preflight_sha256(),
        "run_nonce_sha256": hashlib.sha256(run_nonce.encode()).hexdigest(),
        "stage5_qualified_capsule_sha256": upstream["stage5_qualified_capsule_sha256"],
        "stage4b_qualified_capsule_sha256": upstream["stage4b_qualified_capsule_sha256"],
        "reader_source_identity": upstream["reader_source_identity"],
        "reader_model_binding": upstream["reader_model_binding"],
        "stage5_reused_component_receipts_sha256": upstream[
            "stage5_reused_component_receipts_sha256"
        ],
        "checkpoint_binding_identities": upstream["checkpoint_binding_identities"],
    }
    return {
        "schema": "switchdoor-stage6-scientific-freeze-v1",
        "protocol_id": load_config()["protocol_id"],
        "status": "STAGE6_FROZEN_NOT_YET_RUN",
        "scientific_binding_id": canonical_sha256(bindings),
        "bindings": bindings,
        "runtime": {"state_root": state_root},
        "scientific_items_changed": [],
    }


def validate_freeze(value: Mapping[str, Any]) -> dict[str, Any]:
    bindings = value.get("bindings")
    runtime = value.get("runtime")
    if (
        value.get("schema") != "switchdoor-stage6-scientific-freeze-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("status") != "STAGE6_FROZEN_NOT_YET_RUN"
        or value.get("scientific_items_changed") != []
        or not isinstance(bindings, Mapping)
        or bindings.get("scientific_config_sha256") != scientific_config_sha256()
        or bindings.get("scientific_implementation_sha256") != scientific_implementation_sha256()
        or bindings.get("population_semantic_sha256") != population_semantic_sha256()
        or bindings.get("formal_schedule_sha256") != schedule_manifest()["schedule_sha256"]
        or bindings.get("model_free_preflight_sha256") != model_free_preflight_sha256()
        or value.get("scientific_binding_id") != canonical_sha256(dict(bindings))
        or not isinstance(runtime, Mapping)
        or not isinstance(runtime.get("state_root"), str)
        or not Path(str(runtime["state_root"])).is_absolute()
    ):
        raise ContractError("scientific freeze differs from the current Stage 6 contract")
    for key in (
        "scientific_config_sha256",
        "scientific_implementation_sha256",
        "population_semantic_sha256",
        "formal_schedule_sha256",
        "model_free_preflight_sha256",
        "run_nonce_sha256",
        "stage5_qualified_capsule_sha256",
        "stage4b_qualified_capsule_sha256",
        "reader_source_identity",
        "stage5_reused_component_receipts_sha256",
    ):
        require_sha256(bindings.get(key), label=f"freeze {key}")
    stacks = bindings.get("checkpoint_binding_identities")
    if not isinstance(stacks, Mapping) or len(stacks) != 3:
        raise ContractError("freeze lacks the three primary JEPA lineage identities")
    for key, digest in stacks.items():
        if not isinstance(key, str):
            raise ContractError("freeze JEPA lineage key is malformed")
        require_sha256(digest, label=f"freeze JEPA lineage {key}")
    reader_model = bindings.get("reader_model_binding")
    if (
        not isinstance(reader_model, Mapping)
        or set(reader_model)
        != {
            "base_model_identity",
            "reader_prompt_sha256",
            "adapter_tree_sha256_by_seed",
        }
        or not isinstance(reader_model.get("base_model_identity"), str)
        or not reader_model.get("base_model_identity")
    ):
        raise ContractError("freeze lacks the path-free Reader model binding")
    require_sha256(reader_model.get("reader_prompt_sha256"), label="freeze Reader prompt")
    adapters = reader_model.get("adapter_tree_sha256_by_seed")
    if not isinstance(adapters, Mapping) or set(adapters) != {"0", "1", "2"}:
        raise ContractError("freeze Reader adapter roster changed")
    for seed, digest in adapters.items():
        require_sha256(digest, label=f"freeze Reader adapter {seed}")
    return dict(value)


__all__ = [
    "build_freeze",
    "model_free_preflight_sha256",
    "reader_binding_identity",
    "reader_model_binding",
    "scientific_implementation_sha256",
    "validate_freeze",
    "validate_upstream",
]
