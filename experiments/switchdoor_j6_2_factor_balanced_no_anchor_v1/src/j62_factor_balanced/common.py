from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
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


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def projector_contract_identity(config: Mapping[str, Any]) -> str:
    projector = config["projector"]
    payload = {
        "input_tokens_per_frame": int(projector["input_tokens_per_frame"]),
        "input_dim": int(projector["input_dim"]),
        "soft_tokens_per_frame": int(projector["soft_tokens_per_frame"]),
        "resampler_heads": int(projector["resampler_heads"]),
        "mlp_width": int(projector["mlp_width"]),
        "dropout": float(projector["dropout"]),
        "time_encoding": dict(projector["time_encoding"]),
        "action_encoding": dict(projector["action_encoding"]),
        "maximum_frames": int(config["data"]["history_contract"]["maximum_frames"]),
    }
    return sha256_json(payload)


def validate_stage_a_lineage_receipt(
    receipt: Any,
    *,
    config: Mapping[str, Any],
    expected_seed: int,
    expected_splits: Sequence[str],
    expected_input_identity: str,
    expected_raw_initialization: str,
    expected_projector: str,
) -> None:
    """Validate the path-independent Stage-A ancestry embedded in Stage B."""

    expected_keys = {
        "schema_version",
        "protocol_id",
        "stage",
        "arm",
        "recipe",
        "state_prealignment",
        "seed",
        "epochs",
        "splits",
        "input_artifact_identity",
        "projector_contract_identity",
        "raw_projector_initialization_sha256",
        "checkpoint_projector_sha256",
        "weight_artifact_identity",
        "full_checkpoint_identity",
        "checkpoint_contract_sha256",
    }
    if not isinstance(receipt, Mapping) or set(receipt) != expected_keys:
        raise ContractError("state-prealigned Stage B lacks a complete Stage-A receipt")
    source_arm = receipt.get("arm")
    arms = config["training"]["development_arms"]
    source_config = arms.get(source_arm)
    if (
        not isinstance(source_config, Mapping)
        or source_config.get("state_prealignment") is not True
        or receipt.get("recipe") != source_config.get("recipe")
    ):
        raise ContractError("Stage-A receipt names a non-prealigned source arm")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("stage") != "a"
        or receipt.get("state_prealignment") is not True
        or receipt.get("seed") != expected_seed
        or receipt.get("epochs")
        != int(config["training"]["stage_a_state_prealignment"]["epochs"])
        or receipt.get("splits") != list(expected_splits)
        or receipt.get("input_artifact_identity") != expected_input_identity
        or receipt.get("projector_contract_identity")
        != projector_contract_identity(config)
        or receipt.get("raw_projector_initialization_sha256")
        != expected_raw_initialization
        or receipt.get("checkpoint_projector_sha256") != expected_projector
    ):
        raise ContractError("Stage-A receipt differs from the Stage-B lineage")
    for name in (
        "raw_projector_initialization_sha256",
        "checkpoint_projector_sha256",
        "weight_artifact_identity",
        "full_checkpoint_identity",
        "checkpoint_contract_sha256",
    ):
        if not is_sha256(receipt.get(name)):
            raise ContractError(f"Stage-A receipt has invalid {name}")


def checkpoint_artifact_sha256(path: str | Path) -> str:
    """Bind the learned projector, metadata, and optional LoRA."""

    root = Path(path)
    required = (root / "projector.pt", root / "training_meta.json")
    if any(not item.is_file() for item in required):
        raise ContractError("checkpoint is missing projector.pt or training_meta.json")
    files = list(required)
    state_head = root / "state_head.pt"
    if state_head.exists():
        raise ContractError("J6.2 checkpoints must not contain state_head.pt")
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
