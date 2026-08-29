"""Small, non-sensitive execution/deviation record supplied by the server operator."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, file_sha256, read_json, require_exact_fields

FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "scientific_deviation_count",
    "resolved_infrastructure_incident_count",
    "unresolved_infrastructure_incident_count",
}


def validate_execution_audit(path: str | Path) -> tuple[dict[str, int], str]:
    value = read_json(path)
    require_exact_fields(value, FIELDS, label="execution audit")
    if (
        value.get("schema") != "switchdoor-stage5-execution-audit-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
    ):
        raise ContractError("execution audit identity changed")
    counts: dict[str, int] = {}
    for field in (
        "scientific_deviation_count",
        "resolved_infrastructure_incident_count",
        "unresolved_infrastructure_incident_count",
    ):
        count = value.get(field)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ContractError("execution audit counts must be non-negative integers")
        counts[field] = count
    counts["infrastructure_missing_key_count"] = 0
    return counts, file_sha256(path)


def execution_is_scientifically_valid(counts: Mapping[str, Any]) -> bool:
    return (
        counts.get("scientific_deviation_count") == 0
        and counts.get("unresolved_infrastructure_incident_count") == 0
    )


__all__ = ["execution_is_scientifically_valid", "validate_execution_audit"]
