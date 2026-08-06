from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


class ContractError(RuntimeError):
    """A scientific identity, isolation, denominator, or scoring rule failed."""


def package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                raise ContractError(f"blank JSONL row: {source}:{line_number}")
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ContractError(
                    f"invalid JSONL row: {source}:{line_number}"
                ) from exc
            if not isinstance(value, dict):
                raise ContractError(
                    f"JSON object required: {source}:{line_number}"
                )
            rows.append(value)
    if not rows:
        raise ContractError(f"empty JSONL file: {source}")
    return rows


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    destination = Path(path)
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise ContractError(f"refusing to write empty JSONL: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in materialized:
            handle.write(canonical_json(row))
            handle.write("\n")
    temporary.replace(destination)


def unique_by(
    rows: Iterable[Mapping[str, Any]], key: str, *, label: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        raw = row.get(key)
        if not isinstance(raw, str) or not raw:
            raise ContractError(f"{label} has invalid {key}")
        if raw in result:
            raise ContractError(f"duplicate {label} {key}: {raw}")
        result[raw] = dict(row)
    return result


def safe_resolve(root: str | Path, relative: str) -> Path:
    base = Path(root).resolve()
    candidate = (base / relative).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ContractError(f"path escapes package root: {relative}") from exc
    return candidate


def refuse_nonempty_directory(path: str | Path) -> Path:
    destination = Path(path)
    if destination.exists() and any(destination.iterdir()):
        raise ContractError(f"refusing to overwrite non-empty directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    return destination
