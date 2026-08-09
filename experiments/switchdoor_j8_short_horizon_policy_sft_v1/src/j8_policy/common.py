from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


class ContractError(RuntimeError):
    """Raised when an artifact no longer answers the registered experiment."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_exact_keys(
    value: Mapping[str, Any], expected: Iterable[str], *, label: str
) -> None:
    expected_set = set(expected)
    if set(value) != expected_set:
        missing = sorted(expected_set - set(value))
        extra = sorted(set(value) - expected_set)
        raise ContractError(f"{label} fields differ; missing={missing}, extra={extra}")


def require_finite(values: Iterable[float], *, label: str) -> None:
    if any(not math.isfinite(float(value)) for value in values):
        raise ContractError(f"{label} contains a non-finite value")


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ContractError(f"JSONL row at {path}:{line_number} is not an object")
            rows.append(value)
    return rows


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_bytes(path: str | Path, payload: bytes, *, overwrite: bool = False) -> None:
    destination = Path(path)
    if destination.exists() and not overwrite:
        raise ContractError(f"refusing to overwrite existing artifact: {destination}")
    _atomic_write(destination, payload)


def write_json(path: str | Path, value: Any, *, overwrite: bool = False) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    write_bytes(path, payload, overwrite=overwrite)


def write_jsonl(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> None:
    payload = "".join(canonical_json(dict(row)) + "\n" for row in rows).encode("utf-8")
    write_bytes(path, payload, overwrite=overwrite)


def refuse_nonempty_directory(path: str | Path) -> Path:
    destination = Path(path)
    if destination.exists() and any(destination.iterdir()):
        raise ContractError(f"refusing to use non-empty output directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ContractError("cannot average an empty sequence")
    require_finite(values, label="mean input")
    return sum(float(value) for value in values) / len(values)
