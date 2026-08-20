"""Small, path-neutral receipt helpers used by the diagnostic package."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class DiagnosticContractError(RuntimeError):
    """A scientific diagnostic contract was violated."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise DiagnosticContractError(f"{label} must be a lowercase SHA-256")
    return value


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise DiagnosticContractError(f"JSON artifact is missing: {source}")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiagnosticContractError(f"invalid JSON artifact: {source}") from exc
    if not isinstance(value, dict):
        raise DiagnosticContractError(f"JSON artifact must be an object: {source}")
    return value


def write_json(path: str | Path, value: Mapping[str, Any], *, overwrite: bool = False) -> Path:
    target = Path(path).expanduser().resolve()
    if target.exists() and not overwrite:
        raise DiagnosticContractError(f"artifact already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        raise DiagnosticContractError(f"temporary artifact already exists: {temporary}")
    temporary.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)
    return target


def write_jsonl(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> Path:
    target = Path(path).expanduser().resolve()
    if target.exists() and not overwrite:
        raise DiagnosticContractError(f"artifact already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        raise DiagnosticContractError(f"temporary artifact already exists: {temporary}")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    dict(row),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
    temporary.replace(target)
    return target
