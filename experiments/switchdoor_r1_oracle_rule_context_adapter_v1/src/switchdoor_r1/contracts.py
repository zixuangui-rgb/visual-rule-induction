from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """A registered scientific identity, data, or scoring contract failed."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def require_exact_keys(value: Mapping[str, Any], expected: set[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise ContractError(
            f"{label} fields differ: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def require_unique(values: Sequence[Any], *, label: str) -> None:
    if len(set(values)) != len(values):
        raise ContractError(f"{label} must be unique")


def require_finite(value: Any, *, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ContractError(f"{label} must be numeric") from error
    if not math.isfinite(result):
        raise ContractError(f"{label} must be finite")
    return result


def canonical_json_bytes(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ContractError("value is not canonical finite JSON") from error
    return text.encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ContractError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_constant(token: str) -> Any:
    raise ContractError(f"non-finite JSON constant: {token}")


def loads_json(text: str, *, label: str = "JSON") -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, TypeError) as error:
        raise ContractError(f"invalid {label}") from error


def read_json(path: str | Path) -> Any:
    source = Path(path)
    try:
        return loads_json(source.read_text(encoding="utf-8"), label=str(source))
    except OSError as error:
        raise ContractError(f"cannot read JSON: {source}") from error


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise ContractError(f"blank JSONL row: {source}:{line_number}")
                value = loads_json(line, label=f"{source}:{line_number}")
                if not isinstance(value, dict):
                    raise ContractError(f"JSON object required: {source}:{line_number}")
                rows.append(value)
    except OSError as error:
        raise ContractError(f"cannot read JSONL: {source}") from error
    if not rows:
        raise ContractError(f"empty JSONL: {source}")
    return rows


def _atomic_text(path: Path, text: str, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise ContractError(f"refusing to overwrite artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: str | Path, value: Any, *, overwrite: bool = False) -> None:
    destination = Path(path)
    canonical_json_bytes(value)
    text = (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    _atomic_text(destination, text, overwrite=overwrite)


def write_jsonl(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> None:
    destination = Path(path)
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ContractError(f"refusing to write empty JSONL: {destination}")
    lines = [canonical_json_bytes(row).decode("utf-8") for row in materialized]
    _atomic_text(destination, "\n".join(lines) + "\n", overwrite=overwrite)
