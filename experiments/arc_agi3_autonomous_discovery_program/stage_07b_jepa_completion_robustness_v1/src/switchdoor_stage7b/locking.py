"""Bind the inherited and newly trained checkpoint roster before fresh roots exist."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .config import BASE_FAMILIES, HEAD_SLOTS, PROTOCOL_ID, load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    require_exact_fields,
    require_sha256,
)
from .source_identity import build_core_source_manifest, validate_core_source_manifest

UPSTREAM_SCHEMA = "switchdoor-stage7b-upstream-binding-v1"
TRAINING_RECEIPT_SCHEMA = "switchdoor-stage7b-vcost-training-receipt-v2"
MODEL_ROSTER_LOCK_SCHEMA = "switchdoor-stage7b-model-roster-lock-v1"
STAGE7_CHECKPOINT_REGISTRY_SCHEMA = "switchdoor-stage7b-stage7-checkpoint-registry-v1"
UPSTREAM_DIGEST_KEYS = {
    "stage7_scientific_config",
    "stage7_scientific_freeze",
    "stage7_formal_score",
    "stage7_result_capsule",
    "stage7_execution_source_receipt",
    "stage7_confirmation_root_manifest",
    "stage7_checkpoint_registry",
    "stage7_historical_exclusion_union",
    "stage7_selection_lock",
}
BASE_BINDING_FIELDS = {
    "base_family_id",
    "stage7_lineage_id",
    "vjepa_encoder_checkpoint_sha256",
    "p0_checkpoint_sha256",
    "p0_model_state_sha256",
    "predictor_residual_scale",
    "v2_checkpoint_sha256",
    "s0_vcost_checkpoint_sha256",
    "s0_vcost_model_state_sha256",
    "aux_pcont_checkpoint_sha256",
    "training_materialization_sha256",
}
TRAINING_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "job_id",
    "base_family_id",
    "stage7_lineage_id",
    "head_slot",
    "order_seed",
    "aux_pcont_checkpoint_sha256",
    "training_materialization_sha256",
    "checkpoint_sha256",
    "model_state_sha256",
    "stage7_training_receipt",
    "stage7_training_receipt_sha256",
    "stage7_training_execution_receipt_sha256",
    "status",
}
MODEL_ROSTER_LOCK_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "upstream_binding_sha256",
    "training_roster_sha256",
    "new_training_receipt_set_sha256",
    "source_revision",
    "core_source_manifest_sha256",
    "base_families",
    "root_materialization_authorized",
    "model_roster_lock_sha256",
}
MODEL_FAMILY_FIELDS = {
    "base_family_id",
    "stage7_lineage_id",
    "vjepa_encoder_checkpoint_sha256",
    "p0_checkpoint_sha256",
    "p0_model_state_sha256",
    "predictor_residual_scale",
    "v2_checkpoint_sha256",
    "aux_pcont_checkpoint_sha256",
    "training_materialization_sha256",
    "vcost_checkpoint_sha256_by_slot",
    "vcost_model_state_sha256_by_slot",
    "vcost_source_by_slot",
    "mean4_membership",
}
VCOST_SOURCE_BY_SLOT = {
    "s0": "stage7_existing_vcost",
    "s1": "new_stage7_contract_vcost",
    "s2": "new_stage7_contract_vcost",
    "s3": "new_stage7_contract_vcost",
}
STAGE7_CHECKPOINT_REGISTRY_FIELDS = {
    "schema",
    "stage7_protocol_id",
    "scientific_freeze_sha256",
    "selection_lock_sha256",
    "confirmation_training_receipts",
    "confirmation_checkpoint_stack_manifest",
}
STAGE7_BASELINE_RECIPE = {
    "predictor": "p_old",
    "readout": "v2",
    "controller": "stateless",
}
STAGE7_SELECTED_RECIPE = {
    "predictor": "p_old",
    "readout": "v_cost",
    "controller": "g_guard",
}
STAGE7_VCOST_INVARIANT_FIELDS = {
    "selection_lock_sha256",
    "training_population_manifest_sha256",
    "upstream_base_checkpoint_sha256",
    "upstream_base_model_state_sha256",
    "upstream_training_receipt_sha256",
    "vjepa_identity_receipt_sha256",
    "p0_predictor_checkpoint_sha256",
    "deployment_input_allowlist",
    "sampler_contract",
    "loss_contract_sha256",
    "optimizer_contract_sha256",
    "optimizer_updates_expected_observed",
    "registered_final_checkpoint_only",
    "performance_selection_performed",
}
STAGE7_MATERIALIZATION_CONTENT_FIELDS = {
    "component",
    "row_count",
    "semantic_row_ids_sha256",
    "row_content_manifest_sha256",
    "vjepa_identity_receipt_sha256",
    "producer_identity_sha256_by_source",
}
STAGE7_INITIAL_STATE_INVARIANT_FIELDS = {
    "component",
    "warm_start_contract",
    "upstream_base_model_state_sha256",
    "initial_model_state_sha256",
    "predictor_residual_scale",
    "warm_start_complete",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _source_revision(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or "/" in value or "\\" in value:
        _fail("source revision must be one bounded non-path identity")
    return value


def _positive_finite(value: Any, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        _fail(f"{label} must be finite and positive")
    return float(value)


def _serialized_stage7_receipt_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(dict(value)) + b"\n").hexdigest()


def build_training_roster() -> dict[str, Any]:
    config = load_config()
    jobs: list[dict[str, Any]] = []
    for family in config["training"]["base_families"]:
        for slot in family["head_slots"][1:]:
            jobs.append(
                {
                    "job_id": f"vcost_{family['base_family_id']}_{slot['head_slot']}",
                    "base_family_id": family["base_family_id"],
                    "stage7_lineage_id": family["stage7_lineage_id"],
                    "head_slot": slot["head_slot"],
                    "order_seed": slot["order_seed"],
                    "training_contract": config["training"]["vcost_contract"],
                    "auxiliary_pcont_policy": config["training"]["auxiliary_pcont_producer"],
                }
            )
    result = {
        "schema": "switchdoor-stage7b-training-roster-v1",
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "job_count": len(jobs),
        "jobs": jobs,
    }
    result["training_roster_sha256"] = canonical_sha256(result)
    return result


def _stage7_stack_component(
    row: Mapping[str, Any], component: str, *, label: str
) -> Mapping[str, Any]:
    stack = row.get("stack")
    if not isinstance(stack, Mapping):
        _fail(f"{label} lacks its derived Stage 7 stack")
    value = stack.get(component)
    if not isinstance(value, Mapping):
        _fail(f"{label} lacks its Stage 7 {component}")
    return value


def _stage7_registry_and_projection(
    value: Mapping[str, Any],
    *,
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from switchdoor_stage7.binding import validate_scientific_freeze
    from switchdoor_stage7.selection import validate_selection_lock
    from switchdoor_stage7.training_receipt import (
        derive_checkpoint_stack_manifest,
        validate_training_receipt_values,
    )

    require_exact_fields(
        value,
        STAGE7_CHECKPOINT_REGISTRY_FIELDS,
        label="Stage 7 checkpoint registry",
    )
    freeze = validate_scientific_freeze(stage7_scientific_freeze)
    selection = validate_selection_lock(stage7_selection_lock)
    config = load_config()
    if (
        value.get("schema") != STAGE7_CHECKPOINT_REGISTRY_SCHEMA
        or value.get("stage7_protocol_id") != config["upstream"]["stage7_protocol_id"]
        or value.get("scientific_freeze_sha256") != freeze["scientific_freeze_sha256"]
        or value.get("selection_lock_sha256") != selection["selection_lock_sha256"]
        or selection.get("selected_arm_id") != config["upstream"]["required_stage7_recipe"]
    ):
        _fail("Stage 7 checkpoint registry metadata or selected recipe changed")
    receipts = value.get("confirmation_training_receipts")
    if not isinstance(receipts, list) or any(not isinstance(row, Mapping) for row in receipts):
        _fail("Stage 7 checkpoint registry lacks its confirmation training receipts")
    validated_receipts = validate_training_receipt_values(
        receipts,
        phase="confirmation",
        selection_lock=selection,
    )
    expected_manifest = derive_checkpoint_stack_manifest(
        freeze,
        receipts,
        phase="confirmation",
        selection_lock=selection,
    )
    manifest = value.get("confirmation_checkpoint_stack_manifest")
    if not isinstance(manifest, Mapping) or dict(manifest) != expected_manifest:
        _fail("Stage 7 checkpoint stack manifest does not derive from freeze and receipts")
    rows = expected_manifest.get("rows")
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        _fail("Stage 7 checkpoint stack manifest rows are malformed")
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row.get("lineage_id")), str(row.get("arm_id")))
        if key in by_key:
            _fail("Stage 7 checkpoint stack manifest contains a duplicate arm")
        by_key[key] = row
    expected_lineages = {
        str(row["stage7_lineage_id"]) for row in config["training"]["base_families"]
    }
    expected_keys = {
        (lineage, arm)
        for lineage in expected_lineages
        for arm in ("baseline_true_rule", "selected_true_rule", "selected_wrong_rule")
    }
    if set(by_key) != expected_keys:
        _fail("Stage 7 checkpoint stack registry lineage/arm roster changed")

    projection: list[dict[str, Any]] = []
    encoder_values: set[str] = set()
    for family in config["training"]["base_families"]:
        base = str(family["base_family_id"])
        lineage = str(family["stage7_lineage_id"])
        baseline = by_key[(lineage, "baseline_true_rule")]
        selected = by_key[(lineage, "selected_true_rule")]
        wrong = by_key[(lineage, "selected_wrong_rule")]
        if (
            baseline.get("recipe") != STAGE7_BASELINE_RECIPE
            or selected.get("recipe") != STAGE7_SELECTED_RECIPE
            or wrong.get("recipe") != STAGE7_SELECTED_RECIPE
            or selected.get("stack") != wrong.get("stack")
            or selected.get("checkpoint_stack_sha256") != wrong.get("checkpoint_stack_sha256")
        ):
            _fail("Stage 7 baseline/selected/true-wrong stack contract changed")
        baseline_stack = baseline.get("stack")
        selected_stack = selected.get("stack")
        if not isinstance(baseline_stack, Mapping) or not isinstance(selected_stack, Mapping):
            _fail("Stage 7 checkpoint stack payload is malformed")
        encoder = require_sha256(
            baseline_stack.get("vjepa_checkpoint_sha256"), label=f"{base}.Stage7 V-JEPA"
        )
        if selected_stack.get("vjepa_checkpoint_sha256") != encoder:
            _fail("Stage 7 selected stack changed the frozen V-JEPA encoder")
        encoder_values.add(encoder)
        p0 = _stage7_stack_component(baseline, "predictor", label=f"{base}.baseline")
        selected_p0 = _stage7_stack_component(selected, "predictor", label=f"{base}.selected")
        v2 = _stage7_stack_component(baseline, "readout", label=f"{base}.baseline")
        vcost = _stage7_stack_component(selected, "readout", label=f"{base}.selected")
        if (
            p0.get("component") != "p_old"
            or selected_p0 != p0
            or v2.get("component") != "v2"
            or vcost.get("component") != "v_cost"
        ):
            _fail("Stage 7 checkpoint registry component identities changed")
        pcont_job = f"confirm__pcont__{lineage}"
        vcost_job = f"confirm__vcost__{lineage}"
        pcont_receipt = validated_receipts.get(pcont_job)
        vcost_receipt = validated_receipts.get(vcost_job)
        if not isinstance(pcont_receipt, Mapping) or not isinstance(vcost_receipt, Mapping):
            _fail("Stage 7 checkpoint registry lacks paired P-cont/V-cost receipts")
        materialization = vcost_receipt.get("training_materialization_receipt")
        if not isinstance(materialization, Mapping):
            _fail("Stage 7 V-cost receipt lacks its training materialization")
        projection.append(
            {
                "base_family_id": base,
                "stage7_lineage_id": lineage,
                "vjepa_encoder_checkpoint_sha256": encoder,
                "p0_checkpoint_sha256": require_sha256(
                    p0.get("checkpoint_sha256"), label=f"{base}.Stage7 P0"
                ),
                "p0_model_state_sha256": require_sha256(
                    p0.get("model_state_sha256"), label=f"{base}.Stage7 P0 state"
                ),
                "predictor_residual_scale": _positive_finite(
                    p0.get("predictor_residual_scale"),
                    label=f"{base}.Stage7 P0 residual scale",
                ),
                "v2_checkpoint_sha256": require_sha256(
                    v2.get("checkpoint_sha256"), label=f"{base}.Stage7 V2"
                ),
                "s0_vcost_checkpoint_sha256": require_sha256(
                    vcost.get("checkpoint_sha256"), label=f"{base}.Stage7 V-cost"
                ),
                "s0_vcost_model_state_sha256": require_sha256(
                    vcost.get("model_state_sha256"), label=f"{base}.Stage7 V-cost state"
                ),
                "aux_pcont_checkpoint_sha256": require_sha256(
                    pcont_receipt.get("final_checkpoint_sha256"),
                    label=f"{base}.Stage7 auxiliary P-cont",
                ),
                "training_materialization_sha256": require_sha256(
                    materialization.get("row_content_manifest_sha256"),
                    label=f"{base}.Stage7 V-cost materialized content",
                ),
            }
        )
    if len(encoder_values) != 1:
        _fail("Stage 7 checkpoint registry base families use different V-JEPA encoders")
    return dict(value), projection


def validate_stage7_checkpoint_registry(
    value: Mapping[str, Any],
    *,
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
) -> dict[str, Any]:
    registry, _projection = _stage7_registry_and_projection(
        value,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_selection_lock=stage7_selection_lock,
    )
    return registry


def build_stage7_checkpoint_registry(
    *,
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
    confirmation_training_receipts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Derive the bounded Stage 7 checkpoint registry from validated artifacts."""

    from switchdoor_stage7.binding import validate_scientific_freeze
    from switchdoor_stage7.selection import validate_selection_lock
    from switchdoor_stage7.training_receipt import derive_checkpoint_stack_manifest

    freeze = validate_scientific_freeze(stage7_scientific_freeze)
    selection = validate_selection_lock(stage7_selection_lock)
    receipts = [dict(receipt) for receipt in confirmation_training_receipts]
    manifest = derive_checkpoint_stack_manifest(
        freeze,
        receipts,
        phase="confirmation",
        selection_lock=selection,
    )
    result = {
        "schema": STAGE7_CHECKPOINT_REGISTRY_SCHEMA,
        "stage7_protocol_id": load_config()["upstream"]["stage7_protocol_id"],
        "scientific_freeze_sha256": freeze["scientific_freeze_sha256"],
        "selection_lock_sha256": selection["selection_lock_sha256"],
        "confirmation_training_receipts": receipts,
        "confirmation_checkpoint_stack_manifest": manifest,
    }
    return validate_stage7_checkpoint_registry(
        result,
        stage7_scientific_freeze=freeze,
        stage7_selection_lock=selection,
    )


def _validate_stage7_result_evidence(
    *,
    stage7_scientific_config: Mapping[str, Any],
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_formal_score: Mapping[str, Any],
    stage7_result_capsule: Mapping[str, Any],
    stage7_execution_source_receipt: Mapping[str, Any],
    stage7_confirmation_manifest: Mapping[str, Any],
    stage7_checkpoint_registry: Mapping[str, Any],
    stage7_historical_union: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Rebuild the actual Stage 7 result and all downstream-used provenance."""

    from switchdoor_stage7.binding import validate_scientific_freeze
    from switchdoor_stage7.capsule import build_confirmation_capsule
    from switchdoor_stage7.config import load_config as load_stage7_config
    from switchdoor_stage7.config import scientific_config_sha256 as stage7_config_sha256
    from switchdoor_stage7.config import validate_config as validate_stage7_config
    from switchdoor_stage7.population import (
        population_manifest,
        validate_historical_exclusion_union,
    )
    from switchdoor_stage7.replay import validate_execution_source_receipt
    from switchdoor_stage7.selection import validate_selection_lock

    config = validate_stage7_config(dict(stage7_scientific_config))
    if config != load_stage7_config():
        _fail("Stage 7 scientific config differs from the installed upstream package")
    freeze = validate_scientific_freeze(stage7_scientific_freeze)
    selection = validate_selection_lock(stage7_selection_lock)
    execution_source = validate_execution_source_receipt(
        stage7_execution_source_receipt,
        phase="confirmation",
    )
    historical = validate_historical_exclusion_union(stage7_historical_union)
    expected_confirmation = population_manifest(
        "confirmation",
        selection_lock=selection,
    )
    if dict(stage7_confirmation_manifest) != expected_confirmation:
        _fail("Stage 7 confirmation manifest does not rebuild from its selection lock")
    registry, projection = _stage7_registry_and_projection(
        stage7_checkpoint_registry,
        stage7_scientific_freeze=freeze,
        stage7_selection_lock=selection,
    )
    score = dict(stage7_formal_score)
    capsule = dict(stage7_result_capsule)
    source_receipts = capsule.get("source_receipts")
    if not isinstance(source_receipts, Mapping):
        _fail("Stage 7 result capsule lacks its bounded source receipts")
    rebuilt_capsule = build_confirmation_capsule(
        score,
        source_receipts=source_receipts,
        execution_source_receipt=execution_source,
    )
    stage7_contract = load_config()["upstream"]
    config_sha = stage7_config_sha256()
    if (
        capsule != dict(rebuilt_capsule)
        or score.get("scientific_config_sha256") != config_sha
        or score.get("scientific_freeze_sha256") != freeze["scientific_freeze_sha256"]
        or score.get("selection_lock_sha256") != selection["selection_lock_sha256"]
        or score.get("selected_arm_id") != stage7_contract["required_stage7_recipe"]
        or score.get("result_state") != stage7_contract["required_stage7_result_state"]
        or capsule.get("result_state") != score.get("result_state")
        or execution_source.get("selection_lock_sha256") != selection["selection_lock_sha256"]
        or execution_source["source_bindings"]["scientific_freeze"]
        != freeze["scientific_freeze_sha256"]
        or execution_source["source_bindings"]["population_manifest"]
        != canonical_sha256(expected_confirmation)
    ):
        _fail("Stage 7 score, capsule, execution receipt, or frozen sources do not cross-bind")
    digests = {
        "stage7_scientific_config": canonical_sha256(config),
        "stage7_scientific_freeze": canonical_sha256(freeze),
        "stage7_formal_score": canonical_sha256(score),
        "stage7_result_capsule": canonical_sha256(capsule),
        "stage7_execution_source_receipt": canonical_sha256(execution_source),
        "stage7_confirmation_root_manifest": canonical_sha256(expected_confirmation),
        "stage7_checkpoint_registry": canonical_sha256(registry),
        "stage7_historical_exclusion_union": canonical_sha256(historical),
        "stage7_selection_lock": canonical_sha256(selection),
    }
    return digests, projection


def build_upstream_binding(
    *,
    stage7_scientific_config: Mapping[str, Any],
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_formal_score: Mapping[str, Any],
    stage7_result_capsule: Mapping[str, Any],
    stage7_execution_source_receipt: Mapping[str, Any],
    stage7_confirmation_manifest: Mapping[str, Any],
    stage7_checkpoint_registry: Mapping[str, Any],
    stage7_historical_union: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the only accepted Stage 7 binding from actual validated artifacts."""

    digests, projection = _validate_stage7_result_evidence(
        stage7_scientific_config=stage7_scientific_config,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_formal_score=stage7_formal_score,
        stage7_result_capsule=stage7_result_capsule,
        stage7_execution_source_receipt=stage7_execution_source_receipt,
        stage7_confirmation_manifest=stage7_confirmation_manifest,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_historical_union=stage7_historical_union,
        stage7_selection_lock=stage7_selection_lock,
    )
    upstream = load_config()["upstream"]
    result = {
        "schema": UPSTREAM_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "stage7_protocol_id": upstream["stage7_protocol_id"],
        "stage7_result_state": upstream["required_stage7_result_state"],
        "stage7_selected_recipe": upstream["required_stage7_recipe"],
        "stage7_artifact_digests": digests,
        "base_families": projection,
    }
    return validate_upstream_binding(
        result,
        stage7_scientific_config=stage7_scientific_config,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_formal_score=stage7_formal_score,
        stage7_result_capsule=stage7_result_capsule,
        stage7_execution_source_receipt=stage7_execution_source_receipt,
        stage7_confirmation_manifest=stage7_confirmation_manifest,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_historical_union=stage7_historical_union,
        stage7_selection_lock=stage7_selection_lock,
    )


def validate_upstream_binding(
    value: Mapping[str, Any],
    *,
    stage7_scientific_config: Mapping[str, Any] | None = None,
    stage7_checkpoint_registry: Mapping[str, Any] | None = None,
    stage7_scientific_freeze: Mapping[str, Any] | None = None,
    stage7_formal_score: Mapping[str, Any] | None = None,
    stage7_result_capsule: Mapping[str, Any] | None = None,
    stage7_execution_source_receipt: Mapping[str, Any] | None = None,
    stage7_confirmation_manifest: Mapping[str, Any] | None = None,
    stage7_historical_union: Mapping[str, Any] | None = None,
    stage7_selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    required = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "stage7_protocol_id",
        "stage7_result_state",
        "stage7_selected_recipe",
        "stage7_artifact_digests",
        "base_families",
    }
    require_exact_fields(value, required, label="Stage 7 upstream binding")
    config = load_config()
    if (
        value.get("schema") != UPSTREAM_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("stage7_protocol_id") != config["upstream"]["stage7_protocol_id"]
        or value.get("stage7_result_state") != config["upstream"]["required_stage7_result_state"]
        or value.get("stage7_selected_recipe") != config["upstream"]["required_stage7_recipe"]
    ):
        _fail("upstream binding does not identify the registered Stage 7 result")
    digests = value.get("stage7_artifact_digests")
    if not isinstance(digests, Mapping) or set(digests) != UPSTREAM_DIGEST_KEYS:
        _fail("upstream artifact digest roster is incomplete")
    for key, digest in digests.items():
        require_sha256(digest, label=f"upstream artifact {key}")
    families = value.get("base_families")
    if not isinstance(families, list) or len(families) != 3:
        _fail("upstream binding must contain three base families")
    expected = {row["base_family_id"]: row for row in config["training"]["base_families"]}
    observed: set[str] = set()
    for row in families:
        if not isinstance(row, Mapping):
            _fail("upstream base binding must be an object")
        require_exact_fields(row, BASE_BINDING_FIELDS, label="upstream base binding")
        base = row.get("base_family_id")
        if base not in expected or base in observed:
            _fail("upstream base family IDs are duplicated or unknown")
        observed.add(str(base))
        if row.get("stage7_lineage_id") != expected[base]["stage7_lineage_id"]:
            _fail("upstream Stage 7 lineage changed")
        for key in BASE_BINDING_FIELDS - {
            "base_family_id",
            "stage7_lineage_id",
            "predictor_residual_scale",
        }:
            require_sha256(row.get(key), label=f"{base}.{key}")
        _positive_finite(
            row.get("predictor_residual_scale"), label=f"{base}.predictor_residual_scale"
        )
    if observed != set(BASE_FAMILIES):
        _fail("upstream base family roster is incomplete")
    if len({row["vjepa_encoder_checkpoint_sha256"] for row in families}) != 1:
        _fail("all base families must share the same frozen V-JEPA encoder")
    registry_sources = (
        stage7_checkpoint_registry,
        stage7_scientific_freeze,
        stage7_selection_lock,
    )
    result_sources = (
        stage7_scientific_config,
        stage7_formal_score,
        stage7_result_capsule,
        stage7_execution_source_receipt,
        stage7_confirmation_manifest,
        stage7_historical_union,
    )
    if any(source is not None for source in result_sources):
        if not all(source is not None for source in (*registry_sources, *result_sources)):
            _fail("full Stage 7 result replay requires every registered upstream artifact")
        expected_digests, projection = _validate_stage7_result_evidence(
            stage7_scientific_config=stage7_scientific_config,  # type: ignore[arg-type]
            stage7_scientific_freeze=stage7_scientific_freeze,  # type: ignore[arg-type]
            stage7_formal_score=stage7_formal_score,  # type: ignore[arg-type]
            stage7_result_capsule=stage7_result_capsule,  # type: ignore[arg-type]
            stage7_execution_source_receipt=(
                stage7_execution_source_receipt  # type: ignore[arg-type]
            ),
            stage7_confirmation_manifest=stage7_confirmation_manifest,  # type: ignore[arg-type]
            stage7_checkpoint_registry=stage7_checkpoint_registry,  # type: ignore[arg-type]
            stage7_historical_union=stage7_historical_union,  # type: ignore[arg-type]
            stage7_selection_lock=stage7_selection_lock,  # type: ignore[arg-type]
        )
        if dict(digests) != expected_digests or [dict(row) for row in families] != projection:
            _fail("upstream binding does not project from the actual Stage 7 result artifacts")
        return dict(value)
    if any(source is None for source in registry_sources) and any(
        source is not None for source in registry_sources
    ):
        _fail("upstream checkpoint replay requires registry, freeze, and selection lock")
    if all(source is not None for source in registry_sources):
        registry, projection = _stage7_registry_and_projection(
            stage7_checkpoint_registry,  # type: ignore[arg-type]
            stage7_scientific_freeze=stage7_scientific_freeze,  # type: ignore[arg-type]
            stage7_selection_lock=stage7_selection_lock,  # type: ignore[arg-type]
        )
        if (
            digests["stage7_checkpoint_registry"] != canonical_sha256(registry)
            or digests["stage7_scientific_freeze"] != canonical_sha256(stage7_scientific_freeze)
            or digests["stage7_selection_lock"] != canonical_sha256(stage7_selection_lock)
        ):
            _fail("upstream checkpoint sources do not match their canonical artifact digests")
        if [dict(row) for row in families] != projection:
            _fail("upstream base families do not project from the Stage 7 checkpoint registry")
    return dict(value)


def _expected_jobs() -> dict[str, dict[str, Any]]:
    return {row["job_id"]: row for row in build_training_roster()["jobs"]}


def validate_new_training_receipts(
    receipts: Sequence[Mapping[str, Any]],
    upstream: Mapping[str, Any],
    *,
    stage7_checkpoint_registry: Mapping[str, Any],
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
) -> list[dict[str, Any]]:
    from switchdoor_stage7.design import TrainingJob
    from switchdoor_stage7.selection import validate_selection_lock
    from switchdoor_stage7.training_receipt import (
        validate_training_receipt,
        validate_training_receipt_values,
    )

    binding = validate_upstream_binding(
        upstream,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_selection_lock=stage7_selection_lock,
    )
    registry = validate_stage7_checkpoint_registry(
        stage7_checkpoint_registry,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_selection_lock=stage7_selection_lock,
    )
    selection = validate_selection_lock(stage7_selection_lock)
    stage7_receipts = validate_training_receipt_values(
        registry["confirmation_training_receipts"],
        phase="confirmation",
        selection_lock=selection,
    )
    expected = _expected_jobs()
    base_bindings = {row["base_family_id"]: row for row in binding["base_families"]}
    if len(receipts) != 9:
        _fail("exactly nine new V-cost first-final receipts are required")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for receipt in receipts:
        require_exact_fields(receipt, TRAINING_RECEIPT_FIELDS, label="training receipt")
        job_id = receipt.get("job_id")
        if job_id not in expected or job_id in seen:
            _fail("training receipt job roster is duplicated or unknown")
        seen.add(str(job_id))
        job = expected[str(job_id)]
        base = job["base_family_id"]
        base_binding = base_bindings[base]
        lineage = str(job["stage7_lineage_id"])
        pcont_job_id = f"confirm__pcont__{lineage}"
        vcost_job_id = f"confirm__vcost__{lineage}"
        pcont_source = stage7_receipts.get(pcont_job_id)
        vcost_source = stage7_receipts.get(vcost_job_id)
        nested = receipt.get("stage7_training_receipt")
        if not all(isinstance(value, Mapping) for value in (pcont_source, vcost_source, nested)):
            _fail("new V-cost receipt lacks its complete Stage 7 training provenance")
        source_job = vcost_source.get("job")
        if (
            not isinstance(source_job, Mapping)
            or not isinstance(source_job.get("base_lineage_id"), str)
            or not source_job["base_lineage_id"]
        ):
            _fail("Stage 7 source V-cost receipt lacks its registered job")
        expected_stage7_job = TrainingJob(
            job_id=str(job_id),
            phase="confirmation",
            component="v_cost",
            lineage_id=lineage,
            base_lineage_id=str(source_job.get("base_lineage_id")),
            order_seed=int(job["order_seed"]),
            deployment_role="selected_pipeline_component",
            depends_on_job_ids=(pcont_job_id,),
        )
        validated_nested = validate_training_receipt(
            nested,
            expected_job=expected_stage7_job,
            selection_lock=selection,
        )
        if validated_nested.get("job") != expected_stage7_job.to_dict():
            _fail("new V-cost receipt belongs to a different registered order-seed job")
        serialized_nested = _serialized_stage7_receipt_sha256(validated_nested)
        source_pcont_digest = _serialized_stage7_receipt_sha256(pcont_source)
        if validated_nested.get("dependency_training_receipt_sha256_by_job_id") != {
            pcont_job_id: source_pcont_digest
        }:
            _fail("new V-cost head does not bind the frozen Stage 7 auxiliary P-cont receipt")
        if any(
            validated_nested.get(field) != vcost_source.get(field)
            for field in STAGE7_VCOST_INVARIANT_FIELDS
        ):
            _fail("new V-cost head changed the inherited Stage 7 training contract")
        source_materialization = vcost_source.get("training_materialization_receipt")
        nested_materialization = validated_nested.get("training_materialization_receipt")
        if (
            not isinstance(source_materialization, Mapping)
            or not isinstance(nested_materialization, Mapping)
            or any(
                nested_materialization.get(field) != source_materialization.get(field)
                for field in STAGE7_MATERIALIZATION_CONTENT_FIELDS
            )
        ):
            _fail("new V-cost head changed the frozen Stage 7 materialized training content")
        source_initial = vcost_source.get("initial_model_state_receipt")
        nested_initial = validated_nested.get("initial_model_state_receipt")
        if (
            not isinstance(source_initial, Mapping)
            or not isinstance(nested_initial, Mapping)
            or any(
                nested_initial.get(field) != source_initial.get(field)
                for field in STAGE7_INITIAL_STATE_INVARIANT_FIELDS
            )
        ):
            _fail("new V-cost head did not use the inherited strict warm start")
        source_checkpoint = vcost_source.get("final_checkpoint_binding_receipt")
        nested_checkpoint = validated_nested.get("final_checkpoint_binding_receipt")
        if (
            not isinstance(source_checkpoint, Mapping)
            or not isinstance(nested_checkpoint, Mapping)
            or nested_checkpoint.get("model_state_schema_sha256")
            != source_checkpoint.get("model_state_schema_sha256")
        ):
            _fail("new V-cost head changed the registered Stage 7 model architecture")
        execution = validated_nested.get("training_execution_receipt")
        if not isinstance(execution, Mapping):
            _fail("new V-cost head lacks its Stage 7 training execution receipt")
        if (
            receipt.get("schema") != TRAINING_RECEIPT_SCHEMA
            or receipt.get("protocol_id") != PROTOCOL_ID
            or receipt.get("scientific_config_sha256") != scientific_config_sha256()
            or receipt.get("base_family_id") != base
            or receipt.get("stage7_lineage_id") != job["stage7_lineage_id"]
            or receipt.get("head_slot") != job["head_slot"]
            or receipt.get("order_seed") != job["order_seed"]
            or receipt.get("status") != "FIRST_FINAL_COMPLETE"
            or receipt.get("stage7_training_receipt_sha256") != serialized_nested
            or receipt.get("stage7_training_execution_receipt_sha256")
            != execution.get("receipt_sha256")
            or receipt.get("checkpoint_sha256") != validated_nested.get("final_checkpoint_sha256")
            or receipt.get("model_state_sha256") != validated_nested.get("final_model_state_sha256")
        ):
            _fail("training receipt identity differs from its registered job")
        if (
            receipt.get("aux_pcont_checkpoint_sha256")
            != base_binding["aux_pcont_checkpoint_sha256"]
        ):
            _fail("new V-cost head did not reuse the base Stage 7 auxiliary P-cont")
        if (
            receipt.get("training_materialization_sha256")
            != base_binding["training_materialization_sha256"]
        ):
            _fail("new V-cost head did not reuse the base training materialization")
        for key in {
            "checkpoint_sha256",
            "model_state_sha256",
            "stage7_training_execution_receipt_sha256",
        }:
            require_sha256(receipt.get(key), label=f"{job_id}.{key}")
        result.append(dict(receipt))
    if seen != set(expected):
        _fail("training receipt roster is incomplete")
    for field in (
        "checkpoint_sha256",
        "model_state_sha256",
        "stage7_training_receipt_sha256",
        "stage7_training_execution_receipt_sha256",
    ):
        identities = [str(row[field]) for row in result]
        if len(set(identities)) != len(identities):
            _fail(f"nine new V-cost training outputs must have distinct {field} values")
    return sorted(result, key=lambda row: row["job_id"])


def build_new_training_receipts(
    *,
    stage7_training_receipts: Sequence[Mapping[str, Any]],
    upstream: Mapping[str, Any],
    stage7_checkpoint_registry: Mapping[str, Any],
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Project complete Stage 7-format jobs into the exact Stage 7B receipt roster."""

    expected = _expected_jobs()
    by_job: dict[str, Mapping[str, Any]] = {}
    for value in stage7_training_receipts:
        job = value.get("job")
        job_id = job.get("job_id") if isinstance(job, Mapping) else None
        if job_id not in expected or str(job_id) in by_job:
            _fail("Stage 7-format new-head receipt roster is duplicated or unknown")
        by_job[str(job_id)] = value
    if set(by_job) != set(expected):
        _fail("Stage 7-format new-head receipt roster is incomplete")
    binding = validate_upstream_binding(
        upstream,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_selection_lock=stage7_selection_lock,
    )
    bases = {row["base_family_id"]: row for row in binding["base_families"]}
    result: list[dict[str, Any]] = []
    for job_id, job in expected.items():
        nested = by_job[job_id]
        execution = nested.get("training_execution_receipt")
        if not isinstance(execution, Mapping):
            _fail("Stage 7-format new-head receipt lacks its execution receipt")
        base = bases[job["base_family_id"]]
        result.append(
            {
                "schema": TRAINING_RECEIPT_SCHEMA,
                "protocol_id": PROTOCOL_ID,
                "scientific_config_sha256": scientific_config_sha256(),
                "job_id": job_id,
                "base_family_id": job["base_family_id"],
                "stage7_lineage_id": job["stage7_lineage_id"],
                "head_slot": job["head_slot"],
                "order_seed": job["order_seed"],
                "aux_pcont_checkpoint_sha256": base["aux_pcont_checkpoint_sha256"],
                "training_materialization_sha256": base["training_materialization_sha256"],
                "checkpoint_sha256": nested.get("final_checkpoint_sha256"),
                "model_state_sha256": nested.get("final_model_state_sha256"),
                "stage7_training_receipt": dict(nested),
                "stage7_training_receipt_sha256": _serialized_stage7_receipt_sha256(nested),
                "stage7_training_execution_receipt_sha256": execution.get("receipt_sha256"),
                "status": "FIRST_FINAL_COMPLETE",
            }
        )
    return validate_new_training_receipts(
        result,
        binding,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_selection_lock=stage7_selection_lock,
    )


def build_model_roster_lock(
    *,
    upstream: Mapping[str, Any],
    new_training_receipts: Sequence[Mapping[str, Any]],
    stage7_scientific_config: Mapping[str, Any],
    stage7_checkpoint_registry: Mapping[str, Any],
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_formal_score: Mapping[str, Any],
    stage7_result_capsule: Mapping[str, Any],
    stage7_execution_source_receipt: Mapping[str, Any],
    stage7_confirmation_manifest: Mapping[str, Any],
    stage7_historical_union: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
    core_source_manifest: Mapping[str, Any] | None = None,
    source_revision: str | None = None,
) -> dict[str, Any]:
    source_manifest = validate_core_source_manifest(
        core_source_manifest or build_core_source_manifest()
    )
    derived_source_revision = str(source_manifest["source_revision"])
    if source_revision is not None and _source_revision(source_revision) != derived_source_revision:
        _fail("source revision must be derived from the current core source manifest")
    binding = validate_upstream_binding(
        upstream,
        stage7_scientific_config=stage7_scientific_config,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_formal_score=stage7_formal_score,
        stage7_result_capsule=stage7_result_capsule,
        stage7_execution_source_receipt=stage7_execution_source_receipt,
        stage7_confirmation_manifest=stage7_confirmation_manifest,
        stage7_historical_union=stage7_historical_union,
        stage7_selection_lock=stage7_selection_lock,
    )
    receipts = validate_new_training_receipts(
        new_training_receipts,
        binding,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_selection_lock=stage7_selection_lock,
    )
    receipt_by_key = {(row["base_family_id"], row["head_slot"]): row for row in receipts}
    families: list[dict[str, Any]] = []
    for base in binding["base_families"]:
        head_digests = {"s0": base["s0_vcost_checkpoint_sha256"]}
        head_states = {"s0": base["s0_vcost_model_state_sha256"]}
        for slot in HEAD_SLOTS[1:]:
            receipt = receipt_by_key[(base["base_family_id"], slot)]
            head_digests[slot] = receipt["checkpoint_sha256"]
            head_states[slot] = receipt["model_state_sha256"]
        families.append(
            {
                "base_family_id": base["base_family_id"],
                "stage7_lineage_id": base["stage7_lineage_id"],
                "vjepa_encoder_checkpoint_sha256": base["vjepa_encoder_checkpoint_sha256"],
                "p0_checkpoint_sha256": base["p0_checkpoint_sha256"],
                "p0_model_state_sha256": base["p0_model_state_sha256"],
                "predictor_residual_scale": _positive_finite(
                    base["predictor_residual_scale"],
                    label=f"{base['base_family_id']}.predictor_residual_scale",
                ),
                "v2_checkpoint_sha256": base["v2_checkpoint_sha256"],
                "aux_pcont_checkpoint_sha256": base["aux_pcont_checkpoint_sha256"],
                "training_materialization_sha256": base["training_materialization_sha256"],
                "vcost_checkpoint_sha256_by_slot": head_digests,
                "vcost_model_state_sha256_by_slot": head_states,
                "vcost_source_by_slot": dict(VCOST_SOURCE_BY_SLOT),
                "mean4_membership": list(HEAD_SLOTS),
            }
        )
    result = {
        "schema": MODEL_ROSTER_LOCK_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "upstream_binding_sha256": canonical_sha256(binding),
        "training_roster_sha256": build_training_roster()["training_roster_sha256"],
        "new_training_receipt_set_sha256": canonical_sha256(receipts),
        "source_revision": derived_source_revision,
        "core_source_manifest_sha256": source_manifest["core_source_manifest_sha256"],
        "base_families": families,
        "root_materialization_authorized": True,
    }
    result["model_roster_lock_sha256"] = canonical_sha256(result)
    return result


def validate_model_roster_lock(
    value: Mapping[str, Any],
    *,
    upstream: Mapping[str, Any] | None = None,
    new_training_receipts: Sequence[Mapping[str, Any]] | None = None,
    stage7_scientific_config: Mapping[str, Any] | None = None,
    stage7_checkpoint_registry: Mapping[str, Any] | None = None,
    stage7_scientific_freeze: Mapping[str, Any] | None = None,
    stage7_formal_score: Mapping[str, Any] | None = None,
    stage7_result_capsule: Mapping[str, Any] | None = None,
    stage7_execution_source_receipt: Mapping[str, Any] | None = None,
    stage7_confirmation_manifest: Mapping[str, Any] | None = None,
    stage7_historical_union: Mapping[str, Any] | None = None,
    stage7_selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    require_exact_fields(value, MODEL_ROSTER_LOCK_FIELDS, label="model roster lock")
    digest = value.get("model_roster_lock_sha256")
    require_sha256(digest, label="model roster lock")
    unsigned = dict(value)
    unsigned.pop("model_roster_lock_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("model roster lock digest does not match its content")
    if (
        value.get("schema") != MODEL_ROSTER_LOCK_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("root_materialization_authorized") is not True
    ):
        _fail("model roster lock metadata is invalid")
    for field in (
        "upstream_binding_sha256",
        "training_roster_sha256",
        "new_training_receipt_set_sha256",
        "core_source_manifest_sha256",
    ):
        require_sha256(value.get(field), label=f"model roster lock {field}")
    if value.get("training_roster_sha256") != build_training_roster()["training_roster_sha256"]:
        _fail("model roster lock training roster source changed")
    source_manifest = validate_core_source_manifest(build_core_source_manifest())
    if (
        _source_revision(value.get("source_revision")) != source_manifest["source_revision"]
        or value.get("core_source_manifest_sha256")
        != source_manifest["core_source_manifest_sha256"]
    ):
        _fail("model roster lock differs from the current core source manifest")
    families = value.get("base_families")
    if (
        not isinstance(families, list)
        or any(not isinstance(row, Mapping) for row in families)
        or [row.get("base_family_id") for row in families] != list(BASE_FAMILIES)
    ):
        _fail("model roster lock base families are invalid")
    expected_lineages = {
        row["base_family_id"]: row["stage7_lineage_id"]
        for row in load_config()["training"]["base_families"]
    }
    for row in families:
        require_exact_fields(row, MODEL_FAMILY_FIELDS, label="model roster lock family")
        base = str(row["base_family_id"])
        if row.get("stage7_lineage_id") != expected_lineages[base]:
            _fail("model roster lock Stage 7 lineage changed")
        for field in (
            "vjepa_encoder_checkpoint_sha256",
            "p0_checkpoint_sha256",
            "p0_model_state_sha256",
            "v2_checkpoint_sha256",
            "aux_pcont_checkpoint_sha256",
            "training_materialization_sha256",
        ):
            require_sha256(row.get(field), label=f"{base}.{field}")
        _positive_finite(
            row.get("predictor_residual_scale"),
            label=f"{base}.predictor_residual_scale",
        )
        if row.get("mean4_membership") != list(HEAD_SLOTS):
            _fail("mean4 membership changed")
        if row.get("vcost_source_by_slot") != VCOST_SOURCE_BY_SLOT:
            _fail("V-cost inherited/new source roster changed")
        for field in ("vcost_checkpoint_sha256_by_slot", "vcost_model_state_sha256_by_slot"):
            digests = row.get(field)
            if not isinstance(digests, Mapping) or set(digests) != set(HEAD_SLOTS):
                _fail("model roster lock lacks four V-cost members")
            for slot, member_digest in digests.items():
                require_sha256(member_digest, label=f"{row['base_family_id']}.{slot}.{field}")
            if len(set(digests.values())) != len(HEAD_SLOTS):
                _fail(f"four V-cost heads within {base} must have distinct {field} values")
    if len({row["vjepa_encoder_checkpoint_sha256"] for row in families}) != 1:
        _fail("model lock base families must share the frozen V-JEPA encoder")
    replay_sources = (
        upstream,
        new_training_receipts,
        stage7_scientific_config,
        stage7_checkpoint_registry,
        stage7_scientific_freeze,
        stage7_formal_score,
        stage7_result_capsule,
        stage7_execution_source_receipt,
        stage7_confirmation_manifest,
        stage7_historical_union,
        stage7_selection_lock,
    )
    if any(source is None for source in replay_sources) and any(
        source is not None for source in replay_sources
    ):
        _fail("full model-lock replay requires all Stage 7 sources and new receipts")
    if all(source is not None for source in replay_sources):
        rebuilt = build_model_roster_lock(
            upstream=upstream,  # type: ignore[arg-type]
            new_training_receipts=new_training_receipts,  # type: ignore[arg-type]
            stage7_scientific_config=stage7_scientific_config,  # type: ignore[arg-type]
            stage7_checkpoint_registry=stage7_checkpoint_registry,  # type: ignore[arg-type]
            stage7_scientific_freeze=stage7_scientific_freeze,  # type: ignore[arg-type]
            stage7_formal_score=stage7_formal_score,  # type: ignore[arg-type]
            stage7_result_capsule=stage7_result_capsule,  # type: ignore[arg-type]
            stage7_execution_source_receipt=(
                stage7_execution_source_receipt  # type: ignore[arg-type]
            ),
            stage7_confirmation_manifest=stage7_confirmation_manifest,  # type: ignore[arg-type]
            stage7_historical_union=stage7_historical_union,  # type: ignore[arg-type]
            stage7_selection_lock=stage7_selection_lock,  # type: ignore[arg-type]
            core_source_manifest=source_manifest,
        )
        if dict(value) != rebuilt:
            _fail("model roster lock does not rebuild from upstream and all nine receipts")
    return dict(value)


def expected_model_stack_sha256(
    model_roster_lock: Mapping[str, Any],
    base_family_id: str,
    head_or_ensemble_id: str,
    readout_aggregation: str,
) -> str:
    """Return the path-free identity of one registered deployed model stack.

    A valid stack is either one single head or the exact ordered four-head mean4
    membership.  The identity deliberately binds the shared encoder, P0,
    predictor residual scale and each ordered readout checkpoint/state pair.
    """

    lock = validate_model_roster_lock(model_roster_lock)
    if base_family_id not in BASE_FAMILIES:
        _fail("model stack base family is not registered")
    if readout_aggregation == "single" and head_or_ensemble_id in HEAD_SLOTS:
        slots = [head_or_ensemble_id]
    elif readout_aggregation == "mean4" and head_or_ensemble_id == "mean4":
        slots = list(HEAD_SLOTS)
    else:
        _fail("model stack aggregation and head identity are inconsistent")
    family = next(row for row in lock["base_families"] if row["base_family_id"] == base_family_id)
    payload = {
        "schema": "switchdoor-stage7b-expected-model-stack-v1",
        "protocol_id": PROTOCOL_ID,
        "base_family_id": base_family_id,
        "stage7_lineage_id": family["stage7_lineage_id"],
        "vjepa_encoder_checkpoint_sha256": family["vjepa_encoder_checkpoint_sha256"],
        "p0_checkpoint_sha256": family["p0_checkpoint_sha256"],
        "p0_model_state_sha256": family["p0_model_state_sha256"],
        "predictor_residual_scale": family["predictor_residual_scale"],
        "ordered_vcost_heads": [
            {
                "head_slot": slot,
                "checkpoint_sha256": family["vcost_checkpoint_sha256_by_slot"][slot],
                "model_state_sha256": family["vcost_model_state_sha256_by_slot"][slot],
            }
            for slot in slots
        ],
    }
    return canonical_sha256(payload)


__all__ = [
    "MODEL_ROSTER_LOCK_SCHEMA",
    "STAGE7_CHECKPOINT_REGISTRY_SCHEMA",
    "TRAINING_RECEIPT_SCHEMA",
    "UPSTREAM_SCHEMA",
    "build_upstream_binding",
    "build_stage7_checkpoint_registry",
    "build_model_roster_lock",
    "build_new_training_receipts",
    "build_training_roster",
    "expected_model_stack_sha256",
    "validate_model_roster_lock",
    "validate_new_training_receipts",
    "validate_stage7_checkpoint_registry",
    "validate_upstream_binding",
]
