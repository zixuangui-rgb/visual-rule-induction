"""Small scientific-contract primitives for Stage 5."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """The execution would change or invalidate the registered experiment."""


class InfrastructureError(RuntimeError):
    """A missing external resource must be resumed, never scored as a model row."""


class ModelOutputError(RuntimeError):
    """A learned module failed; its registered row remains in the denominator."""


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects consistently across config and runtime artifacts."""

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
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise InfrastructureError(f"cannot hash external artifact: {path}") from exc
    return digest.hexdigest()


def tree_sha256(path: str | Path) -> str:
    root = Path(path)
    files = sorted(candidate for candidate in root.rglob("*") if candidate.is_file())
    if not root.is_dir() or not files:
        raise InfrastructureError(f"artifact tree is missing or empty: {root}")
    digest = hashlib.sha256()
    for candidate in files:
        digest.update(candidate.relative_to(root).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(file_sha256(candidate)))
    return digest.hexdigest()


def read_json(path: str | Path) -> dict[str, Any]:
    try:
        payload = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise InfrastructureError(f"cannot read JSON artifact: {path}") from exc
    try:
        value = json.loads(payload, object_pairs_hook=reject_duplicate_json_keys)
    except json.JSONDecodeError as exc:
        raise ContractError("JSON artifact is malformed") from exc
    if not isinstance(value, dict):
        raise ContractError("JSON artifact must be an object")
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InfrastructureError(f"cannot read JSONL artifact: {path}") from exc
    for index, line in enumerate(lines, start=1):
        try:
            value = json.loads(line, object_pairs_hook=reject_duplicate_json_keys)
        except json.JSONDecodeError as exc:
            raise ContractError(f"malformed JSONL row {index}") from exc
        if not isinstance(value, dict):
            raise ContractError(f"JSONL row {index} must be an object")
        rows.append(value)
    return rows


def _atomic_write_new(path: str | Path, payload: bytes) -> None:
    destination = Path(path)
    if destination.exists():
        raise ContractError(f"refusing to overwrite artifact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError as exc:
            raise ContractError(f"refusing to overwrite artifact: {destination}") from exc
        except OSError as exc:
            raise InfrastructureError(f"cannot publish artifact: {destination}") from exc
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError as exc:
            raise InfrastructureError(
                f"cannot sync artifact directory: {destination.parent}"
            ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def write_new_json(path: str | Path, value: Any) -> None:
    _atomic_write_new(path, canonical_json_bytes(value) + b"\n")


def write_new_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    payload = b"".join(canonical_json_bytes(dict(row)) + b"\n" for row in rows)
    _atomic_write_new(path, payload)


def require_exact_fields(value: Mapping[str, Any], expected: set[str], *, label: str) -> None:
    observed = set(value)
    if observed != expected:
        raise ContractError(
            f"{label} fields differ: missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)}"
        )


def require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractError(f"{label} must be a lowercase SHA-256")
    return value


__all__ = [
    "ContractError",
    "InfrastructureError",
    "ModelOutputError",
    "canonical_json_bytes",
    "canonical_sha256",
    "file_sha256",
    "read_json",
    "read_jsonl",
    "reject_duplicate_json_keys",
    "require_exact_fields",
    "require_sha256",
    "tree_sha256",
    "write_new_json",
    "write_new_jsonl",
]
