from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import (
    REQUIRED_BINDINGS,
    validate_alignment_artifact,
    validate_checkpoint_artifact,
)
from .contract import EXPECTED_RECIPE_IDS, suite_config_identity, validate_suite_config
from .errors import ContractError
from .initialization import GLOBAL16_RECIPES
from .io import is_sha256, read_json, sha256_json, write_json

CONFIRMATION_PANEL_STATUSES = (
    "protocol_frozen_fresh",
    "suite_train_selection_isolated",
    "post_unblinding_holdout",
)


def confirmation_panel_claim_contract(panel_status: str) -> dict[str, Any]:
    """Translate one explicit panel-history statement into claim boundaries."""

    scopes = {
        "protocol_frozen_fresh": "fresh_independent_confirmation_for_this_protocol",
        "suite_train_selection_isolated": "current_suite_isolation_only",
        "post_unblinding_holdout": "post_unblinding_holdout_only",
    }
    if panel_status not in scopes:
        raise ContractError("confirmation panel status is not registered")
    return {
        "panel_status": panel_status,
        "labels_sealed": panel_status != "post_unblinding_holdout",
        "independent_confirmation_claim_allowed": (
            panel_status == "protocol_frozen_fresh"
        ),
        "claim_scope": scopes[panel_status],
    }


def _as_mapping(value: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else read_json(value)


def freeze_checkpoint_registry(
    records: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    destination: str | Path | None = None,
) -> dict[str, Any]:
    validate_suite_config(config)
    seeds = tuple(config["training"]["training_seeds"])
    expected = {(recipe, seed) for recipe in EXPECTED_RECIPE_IDS for seed in seeds}
    entries: dict[tuple[str, int], dict[str, Any]] = {}
    identities: set[str] = set()
    for record in records:
        recipe = record.get("recipe_id")
        seed = record.get("training_seed")
        identity = record.get("checkpoint_identity")
        if (
            recipe not in EXPECTED_RECIPE_IDS
            or isinstance(seed, bool)
            or not isinstance(seed, int)
            or (recipe, seed) in entries
            or not is_sha256(identity)
            or identity in identities
            or record.get("completed") is not True
            or record.get("non_finite_steps") != 0
            or record.get("alignment_epochs") != 2
            or record.get("rule_sft_epochs") != 5
            or record.get("performance_gate") is not None
        ):
            raise ContractError("checkpoint training receipt is incomplete or invalid")
        checkpoint_path = record.get("checkpoint_path")
        if not isinstance(checkpoint_path, str) or not checkpoint_path:
            raise ContractError(
                "checkpoint receipt lacks a path recorded by the server"
            )
        bindings = record.get("scientific_bindings")
        if (
            not isinstance(bindings, Mapping)
            or set(bindings) != set(REQUIRED_BINDINGS)
            or bindings.get("suite_config_identity") != suite_config_identity(config)
            or bindings.get("recipe_contract_identity")
            != sha256_json(config["recipe_contracts"][str(recipe)])
        ):
            raise ContractError("checkpoint receipt scientific bindings differ")
        recipe_scope = config["recipe_contracts"][str(recipe)]
        trainable_scope = [
            *(
                f"alignment:{value}"
                for value in recipe_scope["alignment_trainable_scope"]
            ),
            *(f"rule_sft:{value}" for value in recipe_scope["rule_trainable_scope"]),
        ]
        metadata = validate_checkpoint_artifact(
            checkpoint_path,
            expected_identity=str(identity),
            expected_protocol_id=config["protocol_id"],
            expected_recipe_id=str(recipe),
            expected_seed=seed,
            expected_bindings=bindings,
            expected_trainable_scope=trainable_scope,
        )
        runner_audit = metadata.get("runner_audit")
        alignment_path = record.get("alignment_checkpoint_path")
        alignment_identity = record.get("alignment_checkpoint_identity")
        if (
            not isinstance(runner_audit, Mapping)
            or runner_audit.get("raw_initialization_identity")
            != bindings["raw_initialization_identity"]
            or runner_audit.get("lora_initialization_identity")
            != bindings["lora_initialization_identity"]
            or runner_audit.get("paired_stochastic_stream_identity")
            != bindings["paired_stochastic_stream_identity"]
            or runner_audit.get("alignment_checkpoint_identity") != alignment_identity
            or not is_sha256(runner_audit.get("method_config_identity"))
            or not isinstance(alignment_path, str)
            or not alignment_path
            or not is_sha256(alignment_identity)
        ):
            raise ContractError("core runner/checkpoint lineage audit differs")
        alignment_metadata = validate_alignment_artifact(
            alignment_path,
            expected_identity=str(alignment_identity),
            expected_protocol_id=config["protocol_id"],
            expected_recipe_id=str(recipe),
            expected_seed=seed,
            expected_bindings=bindings,
        )
        if alignment_metadata.get("method_config_identity") != runner_audit.get(
            "method_config_identity"
        ):
            raise ContractError("alignment/final method configuration identity differs")
        entry = dict(record)
        entry.update(
            {
                "recipe_id": str(recipe),
                "training_seed": seed,
                "checkpoint_identity": str(identity),
                "checkpoint_path": str(Path(checkpoint_path).resolve()),
                "completed": True,
                "alignment_epochs": 2,
                "rule_sft_epochs": 5,
                "non_finite_steps": 0,
                "performance_gate": None,
                "scientific_bindings": dict(bindings),
                "runner_audit": dict(runner_audit),
                "alignment_checkpoint_path": str(Path(alignment_path).resolve()),
                "alignment_checkpoint_identity": str(alignment_identity),
            }
        )
        entries[(str(recipe), seed)] = entry
        identities.add(str(identity))
    if set(entries) != expected:
        missing = sorted(expected - set(entries))
        extra = sorted(set(entries) - expected)
        raise ContractError(
            f"21-checkpoint grid differs; missing={missing}, extra={extra}"
        )
    static_binding_names = (
        "suite_config_identity",
        "input_artifact_identity",
        "alignment_source_identity",
        "encoder_contract_identity",
        "language_model_identity",
        "prompt_contract_identity",
        "execution_attestation_identity",
    )
    if any(
        len({entry["scientific_bindings"][name] for entry in entries.values()}) != 1
        for name in static_binding_names
    ):
        raise ContractError("static scientific bindings differ across the 21-grid")
    for recipe in EXPECTED_RECIPE_IDS:
        method_config_identities = {
            entries[(recipe, seed)]["runner_audit"]["method_config_identity"]
            for seed in seeds
        }
        if len(method_config_identities) != 1:
            raise ContractError(
                f"method configuration changed across seeds for {recipe}"
            )
    if {
        entries[("common.global16_reference", seed)]["runner_audit"][
            "method_config_identity"
        ]
        for seed in seeds
    } != {sha256_json({})}:
        raise ContractError("common control must use the empty method configuration")
    paired_seed_binding_names = (
        "alignment_data_order_identity",
        "rule_data_order_identity",
        "lora_initialization_identity",
        "paired_stochastic_stream_identity",
    )
    for seed in seeds:
        same_seed = [entries[(recipe, seed)] for recipe in EXPECTED_RECIPE_IDS]
        for name in paired_seed_binding_names:
            if len({entry["scientific_bindings"][name] for entry in same_seed}) != 1:
                raise ContractError(f"same-seed paired binding differs: {name}")
        global_raw = {
            entries[(recipe, seed)]["scientific_bindings"][
                "raw_initialization_identity"
            ]
            for recipe in GLOBAL16_RECIPES
        }
        if len(global_raw) != 1:
            raise ContractError(
                "same-seed global16/local16 recipes do not share raw projector bytes"
            )
        teacher = entries[("j67.direct49_teacher", seed)]
        student = entries[("j67.global16_distilled_student", seed)]
        student_lineage = student.get("runner_audit", {}).get("lineage")
        if (
            not isinstance(student_lineage, Mapping)
            or set(student_lineage)
            != {
                "teacher_alignment_checkpoint_path",
                "teacher_alignment_checkpoint_identity",
            }
            or student_lineage["teacher_alignment_checkpoint_identity"]
            != teacher["alignment_checkpoint_identity"]
        ):
            raise ContractError("J6.7 student lineage is not the same-seed teacher")
    ordered = [
        entries[(recipe, seed)] for recipe in EXPECTED_RECIPE_IDS for seed in seeds
    ]
    registry = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "core_protocol_id": "switchdoor-j6-method-core-v1",
        "suite_config_sha256": suite_config_identity(config),
        "checkpoint_count": len(ordered),
        "entries": ordered,
        "all_checkpoints_frozen": True,
        "confirmation_scored": False,
        "performance_gate": None,
    }
    registry["registry_sha256"] = sha256_json(registry)
    if destination is not None:
        write_json(destination, registry)
    return registry


def validate_checkpoint_registry(
    registry: Mapping[str, Any] | str | Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    value = dict(_as_mapping(registry))
    recorded_digest = value.pop("registry_sha256", None)
    if (
        value.get("schema_version") != 1
        or value.get("protocol_id") != config.get("protocol_id")
        or value.get("core_protocol_id") != "switchdoor-j6-method-core-v1"
        or value.get("suite_config_sha256") != suite_config_identity(config)
        or value.get("checkpoint_count") != 21
        or value.get("all_checkpoints_frozen") is not True
        or value.get("confirmation_scored") is not False
        or value.get("performance_gate") is not None
        or not is_sha256(recorded_digest)
        or recorded_digest != sha256_json(value)
    ):
        raise ContractError("frozen checkpoint registry identity differs")
    entries = value.get("entries")
    if not isinstance(entries, list):
        raise ContractError("checkpoint registry entries are missing")
    rebuilt = freeze_checkpoint_registry(entries, config)
    if rebuilt != {**value, "registry_sha256": recorded_digest}:
        raise ContractError("checkpoint registry is not canonical")
    return {**value, "registry_sha256": recorded_digest}


def make_confirmation_registry(
    *,
    panel_id: str,
    panel_status: str,
    data_identity: str,
    root_ids_by_stratum: Mapping[str, Sequence[str]],
    config: Mapping[str, Any],
    destination: str | Path | None = None,
) -> dict[str, Any]:
    validate_suite_config(config)
    if not isinstance(panel_id, str) or not panel_id or not is_sha256(data_identity):
        raise ContractError("confirmation panel ID or data identity is invalid")
    claim_contract = confirmation_panel_claim_contract(panel_status)
    expected_strata = config["data"]["confirmation_strata"]
    if tuple(root_ids_by_stratum) != tuple(expected_strata):
        raise ContractError("confirmation registry strata differ")
    normalized: dict[str, list[str]] = {}
    all_roots: set[str] = set()
    for stratum, expected_count in expected_strata.items():
        values = [str(value) for value in root_ids_by_stratum[stratum]]
        if (
            len(values) != expected_count
            or len(set(values)) != len(values)
            or any(not value for value in values)
            or all_roots & set(values)
        ):
            raise ContractError("confirmation root identity/count differs")
        normalized[stratum] = sorted(values)
        all_roots.update(values)
    registry = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "panel_id": panel_id,
        "data_identity": data_identity,
        "root_count": len(all_roots),
        "root_ids_by_stratum": normalized,
        **claim_contract,
        "scored": False,
        "performance_gate": None,
    }
    registry["registry_sha256"] = sha256_json(registry)
    if destination is not None:
        write_json(destination, registry)
    return registry


def validate_confirmation_registry(
    registry: Mapping[str, Any] | str | Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    raw = dict(_as_mapping(registry))
    digest = raw.pop("registry_sha256", None)
    if (
        raw.get("schema_version") != 1
        or raw.get("protocol_id") != config.get("protocol_id")
        or not isinstance(raw.get("panel_id"), str)
        or not raw["panel_id"]
        or not is_sha256(raw.get("data_identity"))
        or raw.get("root_count") != 512
        or raw.get("panel_status") not in CONFIRMATION_PANEL_STATUSES
        or raw.get("scored") is not False
        or raw.get("performance_gate") is not None
        or not is_sha256(digest)
        or digest != sha256_json(raw)
    ):
        raise ContractError("confirmation registry identity differs")
    rebuilt = make_confirmation_registry(
        panel_id=str(raw["panel_id"]),
        panel_status=str(raw["panel_status"]),
        data_identity=str(raw["data_identity"]),
        root_ids_by_stratum=raw["root_ids_by_stratum"],
        config=config,
    )
    if rebuilt != {**raw, "registry_sha256": digest}:
        raise ContractError("confirmation registry is not canonical")
    return {**raw, "registry_sha256": digest}


def authorize_confirmation(
    checkpoint_registry: Mapping[str, Any] | str | Path,
    confirmation_registry: Mapping[str, Any] | str | Path,
    config: Mapping[str, Any],
    *,
    destination: str | Path | None = None,
) -> dict[str, Any]:
    checkpoints = validate_checkpoint_registry(checkpoint_registry, config)
    confirmation = validate_confirmation_registry(confirmation_registry, config)
    input_identities = {
        entry["scientific_bindings"]["input_artifact_identity"]
        for entry in checkpoints["entries"]
    }
    if input_identities != {confirmation["data_identity"]}:
        raise ContractError(
            "checkpoint grid and confirmation panel bind different data"
        )
    authorization = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "checkpoint_registry_sha256": checkpoints["registry_sha256"],
        "confirmation_registry_sha256": confirmation["registry_sha256"],
        "panel_status": confirmation["panel_status"],
        "labels_sealed": confirmation["labels_sealed"],
        "independent_confirmation_claim_allowed": confirmation[
            "independent_confirmation_claim_allowed"
        ],
        "claim_scope": confirmation["claim_scope"],
        "checkpoint_count": 21,
        "confirmation_root_count": 512,
        "authorization": "score_shared_confirmation_once",
        "performance_gate": None,
    }
    authorization["authorization_sha256"] = sha256_json(authorization)
    if destination is not None:
        write_json(destination, authorization)
    return authorization


def validate_confirmation_authorization(
    authorization: Mapping[str, Any] | str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    raw = dict(_as_mapping(authorization))
    digest = raw.pop("authorization_sha256", None)
    if (
        raw.get("schema_version") != 1
        or raw.get("protocol_id") != config.get("protocol_id")
        or not is_sha256(raw.get("checkpoint_registry_sha256"))
        or not is_sha256(raw.get("confirmation_registry_sha256"))
        or raw.get("panel_status") not in CONFIRMATION_PANEL_STATUSES
        or {
            key: raw.get(key)
            for key in (
                "panel_status",
                "labels_sealed",
                "independent_confirmation_claim_allowed",
                "claim_scope",
            )
        }
        != confirmation_panel_claim_contract(str(raw.get("panel_status")))
        or raw.get("checkpoint_count") != 21
        or raw.get("confirmation_root_count") != 512
        or raw.get("authorization") != "score_shared_confirmation_once"
        or raw.get("performance_gate") is not None
        or not is_sha256(digest)
        or digest != sha256_json(raw)
    ):
        raise ContractError("confirmation authorization identity differs")
    return {**raw, "authorization_sha256": digest}
