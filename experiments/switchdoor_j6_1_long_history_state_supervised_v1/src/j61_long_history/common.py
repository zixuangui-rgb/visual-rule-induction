from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """A scientific, data, or checkpoint contract was violated."""


def package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ContractError(f"{source} must contain one JSON object")
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ContractError(f"blank JSONL row at {source}:{line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ContractError(
                    f"JSONL row must be an object at {source}:{line_number}"
                )
            rows.append(value)
    return rows


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    dict(row),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
    temporary.replace(destination)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def checkpoint_artifact_sha256(path: str | Path) -> str:
    """Bind the learned bridge, optional state head, metadata, and optional LoRA."""

    root = Path(path)
    required = (root / "projector.pt", root / "training_meta.json")
    if any(not item.is_file() for item in required):
        raise ContractError("checkpoint is missing projector.pt or training_meta.json")
    files = list(required)
    state_head = root / "state_head.pt"
    if state_head.exists():
        if not state_head.is_file():
            raise ContractError("checkpoint state_head.pt is not a file")
        files.append(state_head)
    lora = root / "lora"
    if lora.exists():
        if not lora.is_dir():
            raise ContractError("checkpoint lora artifact is not a directory")
        lora_files = sorted(item for item in lora.rglob("*") if item.is_file())
        if not lora_files:
            raise ContractError("checkpoint lora directory is empty")
        files.extend(lora_files)
    manifest = {
        str(item.relative_to(root)): sha256_file(item) for item in sorted(files)
    }
    return sha256_json({"schema_version": 1, "files": manifest})


def refuse_nonempty_directory(path: str | Path) -> Path:
    destination = Path(path)
    if destination.exists() and any(destination.iterdir()):
        raise ContractError(f"refusing to mix artifacts in non-empty directory: {path}")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def require_exact_keys(
    value: Mapping[str, Any], expected: set[str], *, label: str
) -> None:
    if set(value) != expected:
        raise ContractError(
            f"{label} keys differ; missing={sorted(expected - set(value))}, "
            f"extra={sorted(set(value) - expected)}"
        )


def balanced_cross_episode_donor_plan(
    root_ids: Iterable[str], rule_ids: Iterable[str]
) -> dict[str, tuple[str, str]]:
    """Assign one label-independent donor history to every complete target root."""

    roots = tuple(sorted(str(item) for item in root_ids))
    rules = tuple(str(item) for item in rule_ids)
    if len(roots) < 2 or not rules or len(roots) % len(rules):
        raise ContractError(
            "balanced cross-episode control needs multiple roots divisible by rules"
        )
    if len(set(roots)) != len(roots) or len(set(rules)) != len(rules):
        raise ContractError("cross-episode roots and rules must be unique")
    return {
        root_id: (roots[(index + 1) % len(roots)], rules[index % len(rules)])
        for index, root_id in enumerate(roots)
    }
