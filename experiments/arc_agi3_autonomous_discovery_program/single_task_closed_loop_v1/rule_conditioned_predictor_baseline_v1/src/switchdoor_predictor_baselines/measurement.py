from __future__ import annotations

from pathlib import Path
from statistics import fmean
from typing import Any, Mapping

from .contracts import (
    J2B_CHECKPOINTS,
    J2B_SEEDS,
    J2H_CHECKPOINTS,
    J2H_LINEAGES,
    PROTOCOL_ID,
    ContractError,
    canonical_json_sha256,
    mapping,
    require_root_measurement,
    validate_config,
)


def measure_baselines(
    j2b_root: str | Path,
    j2h_root: str | Path,
    *,
    device: str,
    batch_size: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Run both registered controls from frozen source data and checkpoints."""
    validate_config(config)
    if batch_size <= 0:
        raise ContractError("batch size must be positive")

    # Imported lazily so config validation and unit tests do not require the
    # source experiments' heavyweight runtime dependencies.
    from .source_backend import measure_j2b, measure_j2h

    try:
        j2b_evidence = measure_j2b(
            Path(j2b_root), config=config, device=device, batch_size=batch_size
        )
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError(f"J2b source measurement failed: {exc}") from exc
    try:
        j2h_evidence = measure_j2h(
            Path(j2h_root), config=config, device=device, batch_size=batch_size
        )
    except ContractError:
        raise
    except Exception as exc:
        raise ContractError(f"J2h source measurement failed: {exc}") from exc
    return aggregate_measurements(j2b_evidence, j2h_evidence, config)


def aggregate_measurements(
    j2b_evidence: Mapping[str, Any],
    j2h_evidence: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate per-root inference evidence and compute two root-macro rates."""
    validate_config(config)
    sources = mapping(config.get("sources"), "sources")
    single_source = _validated_evidence(
        j2b_evidence, "J2b", mapping(sources.get("j2b"), "J2b source")
    )
    two_source = _validated_evidence(
        j2h_evidence, "J2h", mapping(sources.get("j2h"), "J2h source")
    )

    single_records = require_root_measurement(
        _records_view(single_source),
        identities=J2B_SEEDS,
        root_count=128,
        label="J2b measurement",
    )
    two_records = require_root_measurement(
        _records_view(two_source),
        identities=J2H_LINEAGES,
        root_count=128,
        label="J2h measurement",
    )

    _require_checkpoint_receipts(single_records, J2B_CHECKPOINTS, "J2b")
    _require_checkpoint_receipts(two_records, J2H_CHECKPOINTS, "J2h")
    single_root_order = _require_shared_root_order(single_records, "J2b")
    two_root_order = _require_shared_root_order(two_records, "J2h")

    single_root_values = _mean_repetitions_within_root(single_records)
    two_root_values = _mean_repetitions_within_root(two_records)
    return {
        "schema_version": 3,
        "protocol_id": PROTOCOL_ID,
        "status": "VALID",
        "measurement_mode": "frozen_forward_or_provenance_bound_raw_predictions",
        "single_step_baseline_accuracy": fmean(single_root_values),
        "two_step_baseline_accuracy": fmean(two_root_values),
        "aggregation_receipt": {
            "single_step": {
                "root_count": len(single_root_order),
                "repetition_count": len(single_records),
                "root_order": single_root_order,
                "root_values_after_repetition_mean": single_root_values,
            },
            "two_step": {
                "root_count": len(two_root_order),
                "repetition_count": len(two_records),
                "root_order": two_root_order,
                "root_values_after_repetition_mean": two_root_values,
            },
        },
        "measurement_evidence": {
            "j2b": dict(single_source),
            "j2h": dict(two_source),
        },
        "historical_results_used": False,
        "parameter_updates": 0,
        "config_sha256": canonical_json_sha256(config),
    }


def _validated_evidence(
    value: Mapping[str, Any],
    label: str,
    expected_source: Mapping[str, Any],
) -> Mapping[str, Any]:
    evidence = mapping(value, f"{label} evidence")
    if evidence.get("historical_results_used") is not False:
        raise ContractError(f"{label} must not use historical scored results")
    if evidence.get("parameter_updates") != 0:
        raise ContractError(f"{label} must perform zero parameter updates")
    receipt = mapping(evidence.get("source_receipt"), f"{label} source receipt")
    for field in (
        "protocol_id",
        "config_sha256",
        "scientific_freeze_sha256",
        "confirmation_roots_sha256",
        "confirmation_frames_sha256",
        "confirmation_episodes_sha256",
        "feature_index_sha256",
    ):
        if receipt.get(field) != expected_source.get(field):
            raise ContractError(f"{label} source identity changed: {field}")
    return evidence


def _records_view(evidence: Mapping[str, Any]) -> Mapping[str, Any]:
    records = evidence.get("records")
    repeats = evidence.get("repeats")
    if records is not None and repeats is not None:
        raise ContractError("measurement evidence contains two repetition sources")
    if records is None:
        records = repeats
    return {"records": records}


def _require_checkpoint_receipts(
    records: list[dict[str, Any]], expected: Mapping[str, str], label: str
) -> None:
    for record in records:
        identity = str(record["identity"])
        observed = record.get("checkpoint_sha256")
        if observed is None and isinstance(record.get("checkpoint_receipt"), Mapping):
            observed = record["checkpoint_receipt"].get("sha256")
        if observed != expected[identity]:
            raise ContractError(f"{label} checkpoint identity changed for {identity}")


def _require_shared_root_order(
    records: list[dict[str, Any]], label: str
) -> list[str]:
    reference = records[0]["root_order"]
    if any(record["root_order"] != reference for record in records[1:]):
        raise ContractError(f"{label} root order differs across repetitions")
    return list(reference)


def _mean_repetitions_within_root(records: list[dict[str, Any]]) -> list[float]:
    return [
        fmean(record["root_values"][root_index] for record in records)
        for root_index in range(len(records[0]["root_values"]))
    ]
