"""Shared strict JSON and identity helpers inherited from the qualified Stage 7 package."""

from switchdoor_stage7.contracts import (  # re-export instead of duplicating the implementation
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    finite_number,
    read_json,
    read_jsonl,
    require_exact_fields,
    require_sha256,
    write_bytes_new,
    write_json_new,
)

__all__ = [
    "ContractError",
    "InfrastructureError",
    "canonical_json_bytes",
    "canonical_sha256",
    "file_sha256",
    "finite_number",
    "read_json",
    "read_jsonl",
    "require_exact_fields",
    "require_sha256",
    "write_bytes_new",
    "write_json_new",
]
