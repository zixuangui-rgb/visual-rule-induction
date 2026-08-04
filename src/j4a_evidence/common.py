from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


class ContractError(RuntimeError):
    """The frozen scientific or input/output contract was violated."""


def package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ContractError(f"blank JSONL line: {path}:{line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ContractError(
                    f"JSONL row must be an object: {path}:{line_number}"
                )
            rows.append(value)
    return rows


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: str | Path, value: Any) -> None:
    _atomic_text(
        Path(path),
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = [canonical_json(dict(row)) for row in rows]
    _atomic_text(Path(path), "".join(f"{line}\n" for line in materialized))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_digest(salt: str, value: str) -> str:
    return sha256_bytes(f"{salt}\0{value}".encode("utf-8"))


def stable_select(values: Iterable[str], count: int, *, salt: str) -> list[str]:
    unique = set(values)
    if len(unique) < count:
        raise ContractError(f"cannot select {count} values from {len(unique)}")
    return sorted(unique, key=lambda value: (stable_digest(salt, value), value))[:count]


def request_seed(base_seed: int, sample_id: str) -> int:
    """Return one common random seed for paired conditions within a profile."""

    digest = sha256_bytes(f"{base_seed}\0{sample_id}".encode("utf-8"))
    return int(digest[:8], 16)


def unique_by(rows: Iterable[Mapping[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row[key])
        if identity in result:
            raise ContractError(f"duplicate {key}: {identity}")
        result[identity] = dict(row)
    return result
