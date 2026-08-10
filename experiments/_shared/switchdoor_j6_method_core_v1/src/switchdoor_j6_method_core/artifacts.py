from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .errors import ContractError
from .io import is_sha256, read_json, sha256_file, sha256_json, write_json

REQUIRED_BINDINGS = (
    "suite_config_identity",
    "recipe_contract_identity",
    "input_artifact_identity",
    "alignment_source_identity",
    "encoder_contract_identity",
    "language_model_identity",
    "prompt_contract_identity",
    "alignment_data_order_identity",
    "rule_data_order_identity",
    "execution_attestation_identity",
    "raw_initialization_identity",
    "lora_initialization_identity",
    "paired_stochastic_stream_identity",
)


def _safe_weight_paths(checkpoint_dir: Path, values: Sequence[str]) -> list[Path]:
    if not values or len(set(values)) != len(values):
        raise ContractError("checkpoint weight_files must be nonempty and unique")
    result: list[Path] = []
    for value in values:
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ContractError("checkpoint weight file path is unsafe")
        path = checkpoint_dir / relative
        if not path.is_file() or path.name in {
            "training_meta.json",
            "alignment_meta.json",
        }:
            raise ContractError("declared checkpoint weight file is missing or invalid")
        result.append(path)
    return result


def write_training_meta(
    checkpoint_dir: str | Path,
    *,
    protocol_id: str,
    recipe_id: str,
    training_seed: int,
    alignment_epochs: int,
    rule_sft_epochs: int,
    bindings: Mapping[str, str],
    trainable_scope: Sequence[str],
    weight_files: Sequence[str],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    root.mkdir(parents=True, exist_ok=True)
    if set(bindings) != set(REQUIRED_BINDINGS) or any(
        not is_sha256(value) for value in bindings.values()
    ):
        raise ContractError("training metadata scientific bindings differ")
    _safe_weight_paths(root, weight_files)
    if not trainable_scope or any(
        not isinstance(value, str) or not value for value in trainable_scope
    ):
        raise ContractError("training metadata trainable scope is invalid")
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "recipe_id": recipe_id,
        "training_seed": training_seed,
        "alignment_epochs": alignment_epochs,
        "rule_sft_epochs": rule_sft_epochs,
        "bindings": dict(bindings),
        "trainable_scope": list(trainable_scope),
        "weight_files": list(weight_files),
        "non_finite_steps": 0,
        "performance_gate": None,
    }
    if extra:
        overlap = set(metadata) & set(extra)
        if overlap:
            raise ContractError(
                f"training metadata extra fields overlap: {sorted(overlap)}"
            )
        metadata.update(dict(extra))
    write_json(root / "training_meta.json", metadata)
    return metadata


def checkpoint_artifact_identity(checkpoint_dir: str | Path) -> str:
    root = Path(checkpoint_dir)
    meta_path = root / "training_meta.json"
    metadata = read_json(meta_path)
    weight_files = metadata.get("weight_files")
    if not isinstance(weight_files, list):
        raise ContractError("training metadata lacks weight_files")
    paths = _safe_weight_paths(root, [str(value) for value in weight_files])
    manifest = {str(path.relative_to(root)): sha256_file(path) for path in paths}
    return sha256_json(
        {
            "training_meta_sha256": sha256_file(meta_path),
            "weight_files": manifest,
        }
    )


def write_alignment_meta(
    alignment_dir: str | Path,
    *,
    protocol_id: str,
    recipe_id: str,
    training_seed: int,
    bindings: Mapping[str, str],
    trainable_scope: Sequence[str],
    weight_files: Sequence[str],
    raw_initialization_identity: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(alignment_dir)
    root.mkdir(parents=True, exist_ok=True)
    if set(bindings) != set(REQUIRED_BINDINGS) or any(
        not is_sha256(value) for value in bindings.values()
    ):
        raise ContractError("alignment metadata scientific bindings differ")
    _safe_weight_paths(root, weight_files)
    if not is_sha256(raw_initialization_identity):
        raise ContractError("alignment raw initialization identity differs")
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "recipe_id": recipe_id,
        "training_seed": training_seed,
        "alignment_epochs": 2,
        "bindings": dict(bindings),
        "trainable_scope": list(trainable_scope),
        "weight_files": list(weight_files),
        "raw_initialization_identity": raw_initialization_identity,
        "non_finite_steps": 0,
        "performance_gate": None,
    }
    if extra:
        if set(metadata) & set(extra):
            raise ContractError("alignment metadata extras overlap core fields")
        metadata.update(dict(extra))
    write_json(root / "alignment_meta.json", metadata)
    return metadata


def alignment_artifact_identity(alignment_dir: str | Path) -> str:
    root = Path(alignment_dir)
    meta_path = root / "alignment_meta.json"
    metadata = read_json(meta_path)
    weight_files = metadata.get("weight_files")
    if not isinstance(weight_files, list):
        raise ContractError("alignment metadata lacks weight_files")
    paths = _safe_weight_paths(root, [str(value) for value in weight_files])
    payload: dict[str, Any] = {
        "alignment_meta_sha256": sha256_file(meta_path),
        "weight_files": {
            str(path.relative_to(root)): sha256_file(path) for path in paths
        },
    }
    method_metadata = metadata.get("method_metadata")
    sidecar = (
        method_metadata.get("method_diagnostics_sidecar")
        if isinstance(method_metadata, Mapping)
        else None
    )
    if sidecar is not None:
        if (
            not isinstance(sidecar, Mapping)
            or set(sidecar) != {"path", "sha256"}
            or not is_sha256(sidecar.get("sha256"))
        ):
            raise ContractError("alignment diagnostic sidecar receipt differs")
        relative = Path(str(sidecar.get("path")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ContractError("alignment diagnostic sidecar path is unsafe")
        diagnostic_path = root / relative
        if (
            not diagnostic_path.is_file()
            or sha256_file(diagnostic_path) != sidecar["sha256"]
        ):
            raise ContractError("alignment diagnostic sidecar bytes differ")
        payload["method_diagnostics"] = {relative.as_posix(): sidecar["sha256"]}
    return sha256_json(payload)


def validate_alignment_artifact(
    alignment_dir: str | Path,
    *,
    expected_identity: str,
    expected_protocol_id: str,
    expected_recipe_id: str,
    expected_seed: int,
    expected_bindings: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    metadata = read_json(Path(alignment_dir) / "alignment_meta.json")
    bindings = metadata.get("bindings")
    if (
        metadata.get("schema_version") != 1
        or metadata.get("protocol_id") != expected_protocol_id
        or metadata.get("recipe_id") != expected_recipe_id
        or metadata.get("training_seed") != expected_seed
        or metadata.get("alignment_epochs") != 2
        or metadata.get("non_finite_steps") != 0
        or metadata.get("performance_gate") is not None
        or not isinstance(bindings, Mapping)
        or set(bindings) != set(REQUIRED_BINDINGS)
        or any(not is_sha256(value) for value in bindings.values())
        or not is_sha256(metadata.get("raw_initialization_identity"))
    ):
        raise ContractError("alignment checkpoint metadata differs")
    if expected_bindings is not None and any(
        bindings.get(key) != value for key, value in expected_bindings.items()
    ):
        raise ContractError("alignment checkpoint scientific bindings differ")
    if alignment_artifact_identity(alignment_dir) != expected_identity:
        raise ContractError("alignment checkpoint identity differs from live bytes")
    return metadata


def validate_checkpoint_artifact(
    checkpoint_dir: str | Path,
    *,
    expected_identity: str,
    expected_protocol_id: str,
    expected_recipe_id: str,
    expected_seed: int,
    expected_bindings: Mapping[str, str] | None = None,
    expected_trainable_scope: Sequence[str] | None = None,
) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    metadata = read_json(root / "training_meta.json")
    if (
        metadata.get("schema_version") != 1
        or metadata.get("protocol_id") != expected_protocol_id
        or metadata.get("recipe_id") != expected_recipe_id
        or metadata.get("training_seed") != expected_seed
        or metadata.get("alignment_epochs") != 2
        or metadata.get("rule_sft_epochs") != 5
        or metadata.get("non_finite_steps") != 0
        or metadata.get("performance_gate") is not None
        or not isinstance(metadata.get("bindings"), Mapping)
        or set(metadata["bindings"]) != set(REQUIRED_BINDINGS)
        or any(not is_sha256(value) for value in metadata["bindings"].values())
    ):
        raise ContractError("checkpoint training metadata differs")
    if expected_bindings is not None and any(
        metadata["bindings"].get(key) != value
        for key, value in expected_bindings.items()
    ):
        raise ContractError("checkpoint scientific bindings differ")
    if expected_trainable_scope is not None and metadata.get("trainable_scope") != list(
        expected_trainable_scope
    ):
        raise ContractError("checkpoint trainable scope differs")
    actual = checkpoint_artifact_identity(root)
    if not is_sha256(expected_identity) or actual != expected_identity:
        raise ContractError("checkpoint identity differs from live weights/metadata")
    return metadata
