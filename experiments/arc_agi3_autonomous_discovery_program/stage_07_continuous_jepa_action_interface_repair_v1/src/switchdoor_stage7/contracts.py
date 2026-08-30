"""Small fail-closed serialization and identity helpers for Stage 7."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """A scientific input or output violates the registered contract."""


class InfrastructureError(RuntimeError):
    """The runtime failed before a valid scientific outcome existed."""


def reject_duplicate_json_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError) as exc:
        raise ContractError("value is not canonical finite JSON") from exc


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{label} must be a lowercase SHA-256 digest")
    return value


def read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except OSError as exc:
        raise InfrastructureError(f"cannot read JSON: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ContractError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ContractError("JSON document must be one object")
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InfrastructureError(f"cannot read JSONL: {path}") from exc
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            raise ContractError(f"blank JSONL line {index}")
        try:
            value = json.loads(line, object_pairs_hook=reject_duplicate_json_keys)
        except json.JSONDecodeError as exc:
            raise ContractError(f"invalid JSONL line {index}") from exc
        if not isinstance(value, dict):
            raise ContractError(f"JSONL line {index} is not an object")
        rows.append(value)
    return rows


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise InfrastructureError(f"cannot hash file: {path}") from exc
    return digest.hexdigest()


def finite_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractError(f"{label} must be finite")
    return float(value)


def require_exact_fields(value: Mapping[str, Any], fields: set[str], *, label: str) -> None:
    if set(value) != fields:
        raise ContractError(f"{label} has missing or extra fields")


def reject_outputs_within_directory(
    outputs: Iterable[str | Path], directory: str | Path, *, label: str
) -> None:
    """Protect durable state from command outputs that would mutate its tree."""

    reserved = Path(directory).resolve()
    for output in outputs:
        candidate = Path(output).resolve()
        if candidate == reserved or reserved in candidate.parents:
            raise ContractError(f"{label} cannot contain an output artifact")


def write_bytes_new(path: str | Path, payload: bytes) -> None:
    """Fsync complete bytes and publish once without overwriting."""

    destination = Path(path)
    temporary: Path | None = None
    try:
        parent_was_present = destination.parent.is_dir()
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        temporary = Path(temporary_name)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError as exc:
            raise ContractError(f"refusing to overwrite: {destination}") from exc
        temporary.unlink()
        temporary = None
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        if not parent_was_present:
            parent_directory = os.open(destination.parent.parent, os.O_RDONLY)
            try:
                os.fsync(parent_directory)
            finally:
                os.close(parent_directory)
    except ContractError:
        raise
    except OSError as exc:
        raise InfrastructureError(f"cannot publish artifact: {destination}") from exc
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()


def write_json_new(path: str | Path, value: Mapping[str, Any]) -> None:
    write_bytes_new(path, canonical_json_bytes(dict(value)) + b"\n")


__all__ = [
    "ContractError",
    "InfrastructureError",
    "canonical_json_bytes",
    "canonical_sha256",
    "file_sha256",
    "finite_number",
    "read_json",
    "read_jsonl",
    "reject_duplicate_json_keys",
    "reject_outputs_within_directory",
    "require_exact_fields",
    "require_sha256",
    "write_bytes_new",
    "write_json_new",
]
