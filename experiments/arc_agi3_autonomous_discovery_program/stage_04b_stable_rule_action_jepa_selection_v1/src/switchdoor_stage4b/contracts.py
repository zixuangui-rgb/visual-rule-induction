"""Small scientific-contract primitives for Stage 4B."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """Raised when execution would change or invalidate the registered experiment."""


class ModelOutputError(ContractError):
    """A learned module failed; retain the registered row and score it as wrong."""


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ContractError("value is not canonical finite JSON") from exc


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"cannot hash file: {path}") from exc
    return digest.hexdigest()


def write_new_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    if destination.exists():
        raise ContractError(f"refusing to overwrite registered artifact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(value) + b"\n")


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSON: {source}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"JSON artifact must be an object: {source}")
    return value


__all__ = [
    "ContractError",
    "ModelOutputError",
    "canonical_json_bytes",
    "canonical_sha256",
    "file_sha256",
    "read_json",
    "write_new_json",
]
