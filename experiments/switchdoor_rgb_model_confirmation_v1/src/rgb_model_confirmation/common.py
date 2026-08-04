"""Small deterministic I/O and hashing helpers for the confirmation package."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


class ContractError(ValueError):
    """A scientific-contract or artifact-identity check failed."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_value(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: str | Path) -> Any:
    source = Path(path)

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ContractError(f"duplicate JSON key {key!r} in {source}")
            result[key] = value
        return result

    try:
        return json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=hook,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ContractError(f"non-finite JSON value {value!r} in {source}")
            ),
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read strict JSON: {source}") from exc


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ContractError(f"cannot read JSONL: {source}") from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ContractError(f"blank JSONL line {number} in {source}")
        def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            value: dict[str, Any] = {}
            for key, item in pairs:
                if key in value:
                    raise ContractError(
                        f"duplicate JSON key {key!r} on line {number} in {source}"
                    )
                value[key] = item
            return value

        try:
            value = json.loads(
                line,
                object_pairs_hook=hook,
                parse_constant=lambda item: (_ for _ in ()).throw(
                    ContractError(
                        f"non-finite JSON value {item!r} on line {number} in {source}"
                    )
                ),
            )
        except json.JSONDecodeError as exc:
            raise ContractError(f"invalid JSONL line {number} in {source}") from exc
        if not isinstance(value, dict):
            raise ContractError(f"JSONL line {number} is not an object in {source}")
        rows.append(value)
    return rows


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(canonical_json(dict(row)) + "\n" for row in rows)
    destination.write_text(payload, encoding="utf-8")


def index_unique(
    rows: Iterable[Mapping[str, Any]], key: str, *, label: str
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ContractError(f"{label} has invalid {key}")
        if value in result:
            raise ContractError(f"duplicate {label} {key}: {value}")
        result[value] = row
    return result
