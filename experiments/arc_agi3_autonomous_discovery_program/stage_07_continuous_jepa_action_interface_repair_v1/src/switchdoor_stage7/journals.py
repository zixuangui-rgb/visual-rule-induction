"""Create-once journals for Stage 7 training jobs and real trajectories.

The journal owns the sampling boundary: a claim is durably published before
the supplied computation is invoked.  A crash after that point leaves an
unresolved claim and therefore fails closed instead of silently resampling.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    read_json,
    require_exact_fields,
    require_sha256,
    write_json_new,
)
from .design import TrainingJob

TRAINING_CLAIM_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "job",
    "training_job_sha256",
    "job_rng_seed",
    "training_inputs_sha256",
    "claim_sequence",
    "claim_state",
    "claim_nonce_sha256",
    "receipt_sha256",
}
TRAINING_FIRST_RESULT_FIELDS = {
    "schema",
    "training_job_sha256",
    "claim_receipt_sha256",
    "final_checkpoint_sha256",
    "final_model_state_sha256",
    "final_sequence",
    "artifact_state",
    "competing_final_count",
    "receipt_sha256",
}
TRAJECTORY_CLAIM_FIELDS = {
    "schema",
    "work_key_sha256",
    "claim_sequence",
    "claim_state",
    "claim_nonce_sha256",
    "receipt_sha256",
}
TRAJECTORY_FIRST_RESULT_FIELDS = {
    "schema",
    "work_key_sha256",
    "claim_receipt_sha256",
    "trajectory_sha256",
    "final_sequence",
    "artifact_state",
    "access_mode",
    "competing_final_count",
    "receipt_sha256",
}


def _self_hash(value: Mapping[str, Any]) -> dict[str, Any]:
    receipt = dict(value)
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    return receipt


def _validate_self_hash(value: Any, *, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} is not an object")
    require_exact_fields(value, fields, label=label)
    receipt = dict(value)
    digest = require_sha256(receipt.pop("receipt_sha256"), label=f"{label} digest")
    if digest != canonical_sha256(receipt):
        raise ContractError(f"{label} digest differs from its payload")
    receipt["receipt_sha256"] = digest
    return receipt


def _nonce_sha256() -> str:
    return hashlib.sha256(secrets.token_bytes(32)).hexdigest()


def _ensure_marker(root: Path) -> None:
    path = root / "journal-marker.json"
    expected = {
        "schema": "switchdoor-stage7-create-once-journal-marker-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
    }
    if path.exists():
        if read_json(path) != expected:
            raise ContractError("journal root belongs to another Stage 7 scientific contract")
    else:
        try:
            write_json_new(path, expected)
        except ContractError:
            # Parallel registered jobs may race only on the common immutable marker.
            if not path.is_file() or read_json(path) != expected:
                raise


def validate_training_claim_receipt(
    value: Any, *, expected_job: TrainingJob, expected_training_inputs_sha256: str
) -> dict[str, Any]:
    receipt = _validate_self_hash(
        value, fields=TRAINING_CLAIM_FIELDS, label="training claim receipt"
    )
    job_value = expected_job.to_dict()
    if (
        receipt.get("schema") != "switchdoor-stage7-training-claim-receipt-v1"
        or receipt.get("protocol_id") != load_config()["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("job") != job_value
        or receipt.get("training_job_sha256") != canonical_sha256(job_value)
        or receipt.get("job_rng_seed") != expected_job.order_seed
        or receipt.get("training_inputs_sha256")
        != require_sha256(expected_training_inputs_sha256, label="training inputs")
        or receipt.get("claim_sequence") != 0
        or receipt.get("claim_state") != "CLAIMED_BEFORE_TRAINING"
    ):
        raise ContractError("training claim differs from its registered job and inputs")
    require_sha256(receipt.get("claim_nonce_sha256"), label="training claim nonce")
    return receipt


def validate_training_first_result_receipt(
    value: Any,
    *,
    expected_job: TrainingJob,
    claim_receipt_sha256: str,
    final_checkpoint_sha256: str,
    final_model_state_sha256: str,
) -> dict[str, Any]:
    receipt = _validate_self_hash(
        value,
        fields=TRAINING_FIRST_RESULT_FIELDS,
        label="training first-result receipt",
    )
    if (
        receipt.get("schema") != "switchdoor-stage7-training-first-result-receipt-v1"
        or receipt.get("training_job_sha256") != canonical_sha256(expected_job.to_dict())
        or receipt.get("claim_receipt_sha256")
        != require_sha256(claim_receipt_sha256, label="training claim receipt")
        or receipt.get("final_checkpoint_sha256")
        != require_sha256(final_checkpoint_sha256, label="final checkpoint")
        or receipt.get("final_model_state_sha256")
        != require_sha256(final_model_state_sha256, label="final model state")
        or receipt.get("final_sequence") != 1
        or receipt.get("artifact_state") != "FIRST_FINAL"
        or receipt.get("competing_final_count") != 0
    ):
        raise ContractError("training result is not the unique registered first final")
    return receipt


class TrainingJobJournal:
    """Run one registered training job once, or reuse its immutable first final."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        _ensure_marker(self.root)

    def _paths(self, job: TrainingJob) -> tuple[Path, Path]:
        identity = canonical_sha256(job.to_dict())
        directory = self.root / "training-jobs"
        return directory / f"{identity}.claim.json", directory / f"{identity}.final.json"

    def run(
        self,
        job: TrainingJob,
        *,
        training_inputs_sha256: str,
        compute: Callable[[], Mapping[str, str]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        training_inputs = require_sha256(training_inputs_sha256, label="training inputs")
        claim_path, final_path = self._paths(job)
        if final_path.exists():
            if not claim_path.is_file():
                raise ContractError("training final exists without its durable claim")
            claim = validate_training_claim_receipt(
                read_json(claim_path),
                expected_job=job,
                expected_training_inputs_sha256=training_inputs,
            )
            final = read_json(final_path)
            return claim, validate_training_first_result_receipt(
                final,
                expected_job=job,
                claim_receipt_sha256=claim["receipt_sha256"],
                final_checkpoint_sha256=str(final.get("final_checkpoint_sha256")),
                final_model_state_sha256=str(final.get("final_model_state_sha256")),
            )
        if claim_path.exists():
            raise InfrastructureError(
                "training job has a durable unresolved claim; resampling is forbidden"
            )
        claim = _self_hash(
            {
                "schema": "switchdoor-stage7-training-claim-receipt-v1",
                "protocol_id": load_config()["protocol_id"],
                "scientific_config_sha256": scientific_config_sha256(),
                "job": job.to_dict(),
                "training_job_sha256": canonical_sha256(job.to_dict()),
                "job_rng_seed": job.order_seed,
                "training_inputs_sha256": training_inputs,
                "claim_sequence": 0,
                "claim_state": "CLAIMED_BEFORE_TRAINING",
                "claim_nonce_sha256": _nonce_sha256(),
            }
        )
        write_json_new(claim_path, claim)
        result = compute()
        if not isinstance(result, Mapping) or set(result) != {
            "final_checkpoint_sha256",
            "final_model_state_sha256",
        }:
            raise ContractError("training computation returned an invalid final identity")
        checkpoint = require_sha256(result.get("final_checkpoint_sha256"), label="final checkpoint")
        model_state = require_sha256(
            result.get("final_model_state_sha256"), label="final model state"
        )
        final = _self_hash(
            {
                "schema": "switchdoor-stage7-training-first-result-receipt-v1",
                "training_job_sha256": canonical_sha256(job.to_dict()),
                "claim_receipt_sha256": claim["receipt_sha256"],
                "final_checkpoint_sha256": checkpoint,
                "final_model_state_sha256": model_state,
                "final_sequence": 1,
                "artifact_state": "FIRST_FINAL",
                "competing_final_count": 0,
            }
        )
        write_json_new(final_path, final)
        return claim, final


def validate_trajectory_claim_receipt(
    value: Any, *, expected_work_key_sha256: str
) -> dict[str, Any]:
    receipt = _validate_self_hash(
        value, fields=TRAJECTORY_CLAIM_FIELDS, label="trajectory claim receipt"
    )
    if (
        receipt.get("schema") != "switchdoor-stage7-work-claim-receipt-v1"
        or receipt.get("work_key_sha256")
        != require_sha256(expected_work_key_sha256, label="trajectory work key")
        or receipt.get("claim_sequence") != 0
        or receipt.get("claim_state") != "CLAIMED_BEFORE_MODEL_CALL"
    ):
        raise ContractError("trajectory claim differs from its registered work key")
    require_sha256(receipt.get("claim_nonce_sha256"), label="trajectory claim nonce")
    return receipt


def validate_trajectory_first_result_receipt(
    value: Any,
    *,
    expected_work_key_sha256: str,
    claim_receipt_sha256: str,
    trajectory_sha256: str,
) -> dict[str, Any]:
    receipt = _validate_self_hash(
        value,
        fields=TRAJECTORY_FIRST_RESULT_FIELDS,
        label="trajectory first-result receipt",
    )
    if (
        receipt.get("schema") != "switchdoor-stage7-first-result-receipt-v1"
        or receipt.get("work_key_sha256") != expected_work_key_sha256
        or receipt.get("claim_receipt_sha256")
        != require_sha256(claim_receipt_sha256, label="trajectory claim receipt")
        or receipt.get("trajectory_sha256") != require_sha256(trajectory_sha256, label="trajectory")
        or receipt.get("final_sequence") != 1
        or receipt.get("artifact_state") != "FIRST_FINAL"
        or receipt.get("access_mode") != "CREATED"
        or receipt.get("competing_final_count") != 0
    ):
        raise ContractError("trajectory result is not the unique registered first final")
    return receipt


class TrajectoryJournal:
    """Create one immutable raw step sequence for a registered episode work key."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        _ensure_marker(self.root)

    def _paths(self, work_key_sha256: str) -> tuple[Path, Path]:
        work_key = require_sha256(work_key_sha256, label="trajectory work key")
        directory = self.root / "trajectories"
        return directory / f"{work_key}.claim.json", directory / f"{work_key}.final.json"

    def run(
        self,
        work_key_sha256: str,
        *,
        compute: Callable[[], Sequence[Mapping[str, Any]]],
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        work_key = require_sha256(work_key_sha256, label="trajectory work key")
        claim_path, final_path = self._paths(work_key)
        if final_path.exists():
            if not claim_path.is_file():
                raise ContractError("trajectory final exists without its durable claim")
            claim = validate_trajectory_claim_receipt(
                read_json(claim_path), expected_work_key_sha256=work_key
            )
            leaf = read_json(final_path)
            require_exact_fields(
                leaf,
                {"schema", "claim_receipt", "first_result_receipt", "steps"},
                label="trajectory journal final",
            )
            steps = leaf.get("steps")
            if (
                leaf.get("schema") != "switchdoor-stage7-trajectory-journal-final-v1"
                or leaf.get("claim_receipt") != claim
                or not isinstance(steps, list)
                or not steps
                or any(not isinstance(step, Mapping) for step in steps)
            ):
                raise ContractError("trajectory journal final is malformed")
            rows = [dict(step) for step in steps]
            first = validate_trajectory_first_result_receipt(
                leaf.get("first_result_receipt"),
                expected_work_key_sha256=work_key,
                claim_receipt_sha256=claim["receipt_sha256"],
                trajectory_sha256=canonical_sha256(rows),
            )
            return claim, first, rows
        if claim_path.exists():
            raise InfrastructureError(
                "trajectory has a durable unresolved claim; resampling is forbidden"
            )
        claim = _self_hash(
            {
                "schema": "switchdoor-stage7-work-claim-receipt-v1",
                "work_key_sha256": work_key,
                "claim_sequence": 0,
                "claim_state": "CLAIMED_BEFORE_MODEL_CALL",
                "claim_nonce_sha256": _nonce_sha256(),
            }
        )
        write_json_new(claim_path, claim)
        result = compute()
        if (
            not isinstance(result, Sequence)
            or isinstance(result, (str, bytes))
            or not result
            or any(not isinstance(step, Mapping) for step in result)
        ):
            raise ContractError("trajectory computation returned invalid raw steps")
        steps = [dict(step) for step in result]
        trajectory_sha = canonical_sha256(steps)
        first = _self_hash(
            {
                "schema": "switchdoor-stage7-first-result-receipt-v1",
                "work_key_sha256": work_key,
                "claim_receipt_sha256": claim["receipt_sha256"],
                "trajectory_sha256": trajectory_sha,
                "final_sequence": 1,
                "artifact_state": "FIRST_FINAL",
                "access_mode": "CREATED",
                "competing_final_count": 0,
            }
        )
        write_json_new(
            final_path,
            {
                "schema": "switchdoor-stage7-trajectory-journal-final-v1",
                "claim_receipt": claim,
                "first_result_receipt": first,
                "steps": steps,
            },
        )
        return claim, first, steps


__all__ = [
    "TRAINING_CLAIM_FIELDS",
    "TRAINING_FIRST_RESULT_FIELDS",
    "TRAJECTORY_CLAIM_FIELDS",
    "TRAJECTORY_FIRST_RESULT_FIELDS",
    "TrainingJobJournal",
    "TrajectoryJournal",
    "validate_training_claim_receipt",
    "validate_training_first_result_receipt",
    "validate_trajectory_claim_receipt",
    "validate_trajectory_first_result_receipt",
]
