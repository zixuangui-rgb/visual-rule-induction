from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


class ContractError(RuntimeError):
    """A scientific identity, data, denominator, or scoring contract failed."""


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    value = json.loads(
        (root / "config/experiment.json").read_text(encoding="utf-8")
    )
    if not isinstance(value, dict):
        raise ContractError("experiment config must be an object")
    return value


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ContractError(f"blank JSONL row at {path}:{line_number}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ContractError(
                    f"JSON object required at {path}:{line_number}"
                )
            rows.append(value)
    if not rows:
        raise ContractError(f"empty JSONL: {path}")
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    values = list(rows)
    if not values:
        raise ContractError(f"refusing to write empty JSONL: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in values:
            handle.write(
                json.dumps(
                    row, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
                + "\n"
            )
    temporary.replace(path)


def paths(base: Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else base
    return {
        "root": root,
        "roots": root / "data/roots",
        "frames": root / "data/frames",
        "episodes": root / "data/episodes",
        "images": root / "data/images/confirmation",
        "features": root / "artifacts/features",
        "snapshot": root / "artifacts/DEPENDENCY_SNAPSHOT.json",
        "evidence": root / "artifacts/CONFIRMATION_EVIDENCE.json",
        "freeze": root / "SCIENTIFIC_FREEZE.json",
        "evaluation": root / "results/evaluation",
    }

