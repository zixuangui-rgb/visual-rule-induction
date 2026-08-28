"""Canonical limited-egress decision capsule."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from switchdoor_ab.contracts import ContractError

from .binding import file_sha256, write_json
from .config import canonical_json_bytes, canonical_sha256, load_config


def build_decision_capsule(
    freeze: Mapping[str, Any],
    score: Mapping[str, Any],
    *,
    execution_receipt_sha256: str,
    essential_artifact_manifest_sha256: str,
) -> dict[str, Any]:
    config = load_config()
    binding_id = freeze.get("scientific_binding_id")
    payload = freeze.get("binding_payload")
    if not isinstance(payload, Mapping) or score.get("scientific_binding_id") != binding_id:
        raise ContractError("capsule score and freeze bindings differ")
    required_matches = {
        "scientific_config_sha256": payload.get("scientific_config_sha256"),
        "root_manifest_sha256": payload.get("root_manifest_sha256"),
        "run_schedule_sha256": payload.get("run_schedule_sha256"),
        "predictor_checkpoint_sha256_by_seed": payload.get("predictor_checkpoint_sha256_by_seed"),
    }
    if any(score.get(field) != expected for field, expected in required_matches.items()):
        raise ContractError("score identity differs from the frozen binding")
    if score.get("status") != "STAGE3_SCORED":
        raise ContractError("only a complete formal score can produce a scored capsule")
    validity = score.get("validity")
    if not isinstance(validity, Mapping) or validity.get("scientific_deviations") != []:
        raise ContractError("scientific deviations prevent a scored capsule")
    if any(
        validity.get(field) is not True
        for field in (
            "binding_closed",
            "schedule_exact",
            "paired_cells_exact",
            "public_only_action_selection",
            "real_observation_only_belief_update",
            "frozen_models_zero_updates",
            "raw_transition_replay_exact",
            "root_first_analysis_exact",
        )
    ):
        raise ContractError("a registered validity check failed")
    for digest, label in (
        (execution_receipt_sha256, "execution receipt"),
        (essential_artifact_manifest_sha256, "artifact manifest"),
    ):
        if not isinstance(digest, str) or len(digest) != 64:
            raise ContractError(f"{label} SHA-256 is malformed")

    capsule = {
        "schema": config["capsule"]["schema"],
        "status": "STAGE3_SCORED",
        "evidence_scope": {
            "raw_artifacts_retained_on_server": True,
            "server_internal_deep_replay": True,
            "independent_local_replay": False,
        },
        "identity": {
            "protocol_id": config["protocol_id"],
            "run_nonce": payload["run_nonce"],
            "scientific_binding_id": binding_id,
            "source_revision": payload["source_revision"],
            "scientific_config_sha256": payload["scientific_config_sha256"],
            "scientific_implementation_sha256": payload["scientific_implementation_sha256"],
            "root_manifest_sha256": payload["root_manifest_sha256"],
            "run_schedule_sha256": payload["run_schedule_sha256"],
            "predictor_checkpoint_sha256_by_seed": payload["predictor_checkpoint_sha256_by_seed"],
        },
        "integrity": {
            "source_score_sha256": canonical_sha256(score),
            "execution_receipt_sha256": execution_receipt_sha256,
            "essential_artifact_manifest_sha256": essential_artifact_manifest_sha256,
        },
        "validity": {
            "registered_check_set_sha256": canonical_sha256(config["validity_fail_closed"]),
            "checks": {
                field: validity[field]
                for field in (
                    "binding_closed",
                    "schedule_exact",
                    "paired_cells_exact",
                    "public_only_action_selection",
                    "real_observation_only_belief_update",
                    "frozen_models_zero_updates",
                    "raw_transition_replay_exact",
                    "root_first_analysis_exact",
                )
            },
            "scientific_deviations": [],
        },
        "denominator": score["denominator"],
        "primary": score["primary"],
        "arms": score["arms"],
        "mechanism": score["mechanism"],
        "technical_diagnostics": score["technical_diagnostics"],
        "registered_subgroups": score["registered_subgroups"],
        "decision": score["decision"],
        "claim_boundary": score["claim_boundary"],
    }
    serialized = canonical_json_bytes(capsule) + b"\n"
    maximum = int(config["capsule"]["maximum_transport_bytes"])
    if len(serialized) > maximum:
        raise ContractError(
            f"capsule exceeds the registered transport envelope: {len(serialized)} > {maximum}"
        )
    return capsule


def write_decision_capsule(path: str | Path, capsule: Mapping[str, Any]) -> str:
    destination = Path(path)
    if destination.name != load_config()["capsule"]["filename"]:
        raise ContractError("decision capsule filename changed")
    write_json(destination, dict(capsule), compact=True)
    return file_sha256(destination)


__all__ = ["build_decision_capsule", "write_decision_capsule"]
