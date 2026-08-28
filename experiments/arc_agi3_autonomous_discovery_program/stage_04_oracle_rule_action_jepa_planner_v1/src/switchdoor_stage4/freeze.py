"""Freeze and execution receipts for one artifact-root-bound formal run."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from switchdoor_three_level import config as environment_config_module
from switchdoor_three_level import layouts as environment_layouts_module
from switchdoor_three_level import model as environment_model_module
from switchdoor_three_level import render as environment_render_module

from .config import (
    DEFAULT_CONFIG_PATH,
    LEARNED_ARMS,
    experiment_root,
    load_config,
    scientific_config_sha256,
)
from .contracts import ContractError, canonical_json_bytes, canonical_sha256
from .data import data_paths, read_jsonl, require_dataset_receipt
from .encoder import require_latent_receipt
from .model import (
    RuleConditionedActionPredictor,
    StateValue,
    parameter_count,
    state_dict_sha256,
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"cannot hash frozen artifact: {path}") from exc
    return digest.hexdigest()


def _module_path(module: Any, label: str) -> Path:
    source = inspect.getsourcefile(module)
    if source is None:
        raise ContractError(f"cannot bind {label} implementation to a source file")
    return Path(source).resolve()


def _adapter_path(factory_spec: str) -> Path:
    try:
        module_name, function_name = factory_spec.split(":", maxsplit=1)
        module = importlib.import_module(module_name)
        factory = getattr(module, function_name)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ContractError("cannot bind the configured encoder adapter") from exc
    source = inspect.getsourcefile(factory)
    if source is None:
        raise ContractError("encoder adapter must have a hashable Python source file")
    return Path(source).resolve()


def _code_registry(runtime_record: dict[str, Any]) -> dict[str, Path]:
    package = Path(__file__).resolve().parent
    internal = {
        name: package / f"{name}.py"
        for name in (
            "audit",
            "cli",
            "config",
            "contracts",
            "data",
            "encoder",
            "evaluation",
            "freeze",
            "model",
            "planner",
            "scoring",
            "topology",
            "training",
        )
    }
    environment = {
        "environment_config": _module_path(environment_config_module, "environment config"),
        "environment_layouts": _module_path(environment_layouts_module, "environment layouts"),
        "environment_model": _module_path(environment_model_module, "environment model"),
        "environment_render": _module_path(environment_render_module, "environment renderer"),
    }
    factory_spec = runtime_record.get("encoder_factory")
    if not isinstance(factory_spec, str) or not factory_spec:
        raise ContractError("runtime record is missing encoder_factory")
    return (
        internal
        | environment
        | {
            "scientific_config": DEFAULT_CONFIG_PATH,
            "encoder_adapter": _adapter_path(factory_spec),
        }
    )


def _source_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=experiment_root(),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _checkpoint_specs(artifact_root: str | Path) -> dict[str, Path]:
    config = load_config()
    checkpoint_root = data_paths(artifact_root)["checkpoints"]
    result: dict[str, Path] = {}
    for seed in config["training"]["seeds"]:
        seed_dir = checkpoint_root / f"seed_{int(seed)}"
        result[f"seed_{seed}/oracle_rule_jepa"] = seed_dir / "oracle_rule_jepa.pt"
        result[f"seed_{seed}/rule_blind_jepa"] = seed_dir / "rule_blind_jepa.pt"
        result[f"seed_{seed}/value"] = seed_dir / "value.pt"
    return result


def _checkpoint_registry(artifact_root: str | Path) -> list[dict[str, str]]:
    return [
        {
            "logical_id": logical_id,
            "path": str(path.resolve()),
            "sha256": file_sha256(path),
        }
        for logical_id, path in _checkpoint_specs(artifact_root).items()
    ]


def _prerequisite_specs(artifact_root: str | Path) -> dict[str, Path]:
    paths = data_paths(artifact_root)
    return {
        "dataset_train": paths["audits"] / "dataset_train.json",
        "dataset_validation": paths["audits"] / "dataset_validation.json",
        "dataset_reserved_smoke": paths["audits"] / "dataset_reserved_smoke.json",
        "latent_cache_train": paths["audits"] / "latent_cache_train.json",
        "latent_cache_validation": paths["audits"] / "latent_cache_validation.json",
        "latent_cache_reserved_smoke": paths["audits"] / "latent_cache_reserved_smoke.json",
        "reserved_smoke_execution": paths["audits"] / "reserved_smoke_execution.json",
        "training_summary": paths["audits"] / "training_summary.json",
        "validation_raw": paths["results"] / "validation_raw.jsonl",
    }


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ContractError(f"duplicate JSON key in {label}: {key}")
            result[key] = item
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read {label}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{label} must be one JSON object")
    return value


def _validate_training_summary(artifact_root: str | Path) -> None:
    """Audit the pairing/update lineage before it becomes immutable."""

    config = load_config()
    training = config["training"]
    path = _prerequisite_specs(artifact_root)["training_summary"]
    summary = _load_json_object(path, "training summary")
    if (
        summary.get("protocol_id") != config["protocol_id"]
        or summary.get("scientific_config_sha256") != scientific_config_sha256()
    ):
        raise ContractError("training summary is bound to another protocol")
    try:
        residual_scale = float(summary["residual_scale"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("training summary residual scale is missing") from exc
    if not math.isfinite(residual_scale) or residual_scale <= 0:
        raise ContractError("training summary residual scale is invalid")
    lineages = summary.get("lineages")
    if not isinstance(lineages, list) or len(lineages) != len(training["seeds"]):
        raise ContractError("training summary seed denominator changed")
    expected_steps = int(training["predictor_optimizer_updates_total_per_job"])
    expected_specs = _checkpoint_specs(artifact_root)
    observed_seeds: set[int] = set()
    for lineage in lineages:
        if not isinstance(lineage, dict):
            raise ContractError("training lineage must be an object")
        seed = int(lineage.get("seed", -1))
        if seed not in training["seeds"] or seed in observed_seeds:
            raise ContractError("training lineage seed roster changed")
        observed_seeds.add(seed)
        if (
            lineage.get("protocol_id") != config["protocol_id"]
            or lineage.get("residual_scale") != residual_scale
        ):
            raise ContractError("training lineage metadata changed")
        arms = lineage.get("arms")
        if not isinstance(arms, list) or len(arms) != len(LEARNED_ARMS):
            raise ContractError("predictor job denominator changed")
        by_arm = {
            str(row.get("arm_id")): row for row in arms if isinstance(row, dict)
        }
        if set(by_arm) != set(LEARNED_ARMS):
            raise ContractError("predictor arm roster changed")
        for field in (
            "parameter_count",
            "initial_state_sha256",
            "sampler_schedule_sha256",
            "optimizer_steps",
        ):
            if len({row.get(field) for row in by_arm.values()}) != 1:
                raise ContractError(f"paired predictors differ in {field}")
        for arm_id, row in by_arm.items():
            if int(row.get("optimizer_steps", -1)) != expected_steps:
                raise ContractError("predictor optimizer-update budget changed")
            expected_path = expected_specs[f"seed_{seed}/{arm_id}"].resolve()
            if Path(str(row.get("checkpoint"))).resolve() != expected_path:
                raise ContractError("predictor training receipt points to another checkpoint")
            payload = _load_checkpoint(expected_path, f"seed {seed} {arm_id}")
            if (
                payload.get("protocol_id") != config["protocol_id"]
                or payload.get("scientific_config_sha256") != scientific_config_sha256()
                or payload.get("kind") != "predictor"
                or payload.get("arm_id") != arm_id
                or int(payload.get("seed", -1)) != seed
                or payload.get("residual_scale") != residual_scale
            ):
                raise ContractError("predictor checkpoint metadata changed")
            model = RuleConditionedActionPredictor(config["predictor"])
            _load_and_verify_state(
                model,
                payload,
                expected_sha=row.get("final_state_sha256"),
                expected_parameters=row.get("parameter_count"),
                label=f"seed {seed} {arm_id}",
            )
        value = lineage.get("value")
        if not isinstance(value, dict) or value.get("trained_on") != "real_successor_latent_only":
            raise ContractError("Value training provenance changed")
        unique_frames = int(value.get("unique_real_successor_frames_per_epoch", 0))
        expected_value_steps = int(training["epochs"]) * (
            (unique_frames + int(training["batch_size"]) - 1) // int(training["batch_size"])
        )
        if unique_frames <= 0 or int(value.get("optimizer_steps", -1)) != expected_value_steps:
            raise ContractError("Value update budget changed")
        expected_value = expected_specs[f"seed_{seed}/value"].resolve()
        if Path(str(value.get("checkpoint"))).resolve() != expected_value:
            raise ContractError("Value training receipt points to another checkpoint")
        value_payload = _load_checkpoint(expected_value, f"seed {seed} value")
        if (
            value_payload.get("protocol_id") != config["protocol_id"]
            or value_payload.get("scientific_config_sha256") != scientific_config_sha256()
            or value_payload.get("kind") != "value"
            or int(value_payload.get("seed", -1)) != seed
        ):
            raise ContractError("Value checkpoint metadata changed")
        value_model = StateValue(config["predictor"])
        _load_and_verify_state(
            value_model,
            value_payload,
            expected_sha=value.get("final_state_sha256"),
            expected_parameters=value.get("parameter_count"),
            label=f"seed {seed} value",
        )
    if observed_seeds != {int(seed) for seed in training["seeds"]}:
        raise ContractError("training summary is missing a registered seed")


def _validate_smoke_receipt(artifact_root: str | Path) -> None:
    config = load_config()
    receipt = _load_json_object(
        _prerequisite_specs(artifact_root)["reserved_smoke_execution"],
        "reserved smoke execution receipt",
    )
    if (
        receipt.get("schema") != "switchdoor-stage4-reserved-smoke-v1"
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("rows") != 8
        or receipt.get("predictor_output_shape") != [8, 49, 768]
        or receipt.get("value_output_shape") != [8]
        or receipt.get("optimizer_updates") != 0
        or receipt.get("predictor_forward_backward_finite") is not True
        or receipt.get("value_forward_backward_finite") is not True
        or receipt.get("performance_interpreted") is not False
    ):
        raise ContractError("reserved smoke execution contract failed")


def _validate_validation_raw(artifact_root: str | Path) -> None:
    config = load_config()
    rows = read_jsonl(_prerequisite_specs(artifact_root)["validation_raw"])
    eligible = sum(
        int(config["population"]["level_counts"]["validation"][level])
        for level in ("L2", "L3")
    )
    seeds = config["training"]["seeds"]
    expected = {
        "decision": eligible * 8 * len(seeds) * len(LEARNED_ARMS),
        "rule_pair": int(config["population"]["root_counts"]["validation"])
        * 30
        * len(seeds)
        * len(LEARNED_ARMS),
        "state_pair": int(config["population"]["root_counts"]["validation"])
        * 4
        * len(seeds)
        * len(LEARNED_ARMS),
        "reference_decision": eligible * 8 * len(seeds),
    }
    observed = Counter(str(row.get("record_type")) for row in rows)
    if dict(observed) != expected:
        raise ContractError("validation evaluation denominator changed")


def _load_checkpoint(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ContractError(f"cannot safely load {label} checkpoint") from exc
    if not isinstance(payload, dict):
        raise ContractError(f"{label} checkpoint must contain one object")
    return payload


def _load_and_verify_state(
    model: torch.nn.Module,
    payload: dict[str, Any],
    *,
    expected_sha: Any,
    expected_parameters: Any,
    label: str,
) -> None:
    state = payload.get("model_state")
    if not isinstance(state, dict):
        raise ContractError(f"{label} checkpoint lacks model_state")
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ContractError(f"{label} checkpoint does not match the registered model") from exc
    if state_dict_sha256(state) != expected_sha:
        raise ContractError(f"{label} checkpoint state differs from its training lineage")
    if parameter_count(model) != expected_parameters:
        raise ContractError(f"{label} checkpoint parameter count changed")


def _validate_pre_freeze_artifacts(
    artifact_root: str | Path, runtime_record: dict[str, Any]
) -> None:
    latent_receipts = []
    for split in ("train", "validation", "reserved_smoke"):
        require_dataset_receipt(split, artifact_root)
        latent_receipts.append(require_latent_receipt(split, artifact_root))
    factory = runtime_record.get("encoder_factory")
    if not isinstance(factory, str) or not factory:
        raise ContractError("runtime record is missing encoder_factory")
    adapter_sha256 = file_sha256(_adapter_path(factory))
    if any(
        receipt.get("factory") != factory
        or receipt.get("factory_source_sha256") != adapter_sha256
        for receipt in latent_receipts
    ):
        raise ContractError("pre-freeze splits used different encoder adapters")
    _validate_smoke_receipt(artifact_root)
    _validate_training_summary(artifact_root)
    _validate_validation_raw(artifact_root)


def create_freeze_receipt(
    artifact_root: str | Path,
    output: str | Path,
    *,
    runtime_record: dict[str, Any],
) -> dict[str, Any]:
    destination = Path(output)
    if destination.exists():
        raise ContractError("refusing to overwrite an execution freeze receipt")
    root = Path(artifact_root).resolve()
    prerequisites = _prerequisite_specs(root)
    missing = [str(path) for path in prerequisites.values() if not path.is_file()]
    if missing:
        raise ContractError(f"cannot freeze before train/validation preparation: {missing}")
    paths = data_paths(root)
    forbidden = (
        paths["roots"] / "confirmation.jsonl",
        paths["transitions"] / "confirmation.jsonl",
        paths["audits"] / "dataset_confirmation.json",
        paths["audits"] / "latent_cache_confirmation.json",
        paths["results"] / "confirmation_raw.jsonl",
        paths["audits"] / "confirmation_execution_receipt.json",
    )
    if any(path.exists() for path in forbidden):
        raise ContractError("confirmation was materialized before the formal freeze")
    _validate_pre_freeze_artifacts(root, runtime_record)
    code = _code_registry(runtime_record)
    if any(not path.is_file() for path in code.values()):
        raise ContractError("a registered scientific implementation file is missing")
    config = load_config()
    receipt = {
        "schema": "switchdoor-stage4-freeze-v2",
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "artifact_root_record": str(root),
        "source_revision_record": _source_revision(),
        "checkpoint_registry": _checkpoint_registry(root),
        "code_registry": {
            name: {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for name, path in code.items()
        },
        "prerequisite_receipts": [
            {
                "logical_id": logical_id,
                "path": str(path.resolve()),
                "sha256": file_sha256(path),
            }
            for logical_id, path in prerequisites.items()
        ],
        "runtime_record": runtime_record,
        "runtime_record_sha256": canonical_sha256(runtime_record),
        "confirmation_not_materialized_at_freeze": True,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


def validate_freeze_receipt(
    receipt_path: str | Path,
    *,
    artifact_root: str | Path | None = None,
    require_checkpoints: bool,
) -> dict[str, Any]:
    source = Path(receipt_path)
    receipt = _load_json_object(source, "execution freeze receipt")
    config = load_config()
    if (
        receipt.get("schema") != "switchdoor-stage4-freeze-v2"
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("confirmation_not_materialized_at_freeze") is not True
    ):
        raise ContractError("freeze receipt is bound to a different scientific config")
    recorded_root = Path(str(receipt.get("artifact_root_record"))).resolve()
    if artifact_root is not None and recorded_root != Path(artifact_root).resolve():
        raise ContractError("freeze receipt belongs to another artifact root")
    runtime = receipt.get("runtime_record")
    if not isinstance(runtime, dict) or receipt.get("runtime_record_sha256") != canonical_sha256(runtime):
        raise ContractError("freeze runtime record changed")
    expected_code = _code_registry(runtime)
    recorded_code = receipt.get("code_registry")
    if not isinstance(recorded_code, dict) or set(recorded_code) != set(expected_code):
        raise ContractError("freeze code registry roster changed")
    for name, path in expected_code.items():
        entry = recorded_code[name]
        if (
            not isinstance(entry, dict)
            or Path(str(entry.get("path"))).resolve() != path.resolve()
            or entry.get("sha256") != file_sha256(path)
        ):
            raise ContractError(f"frozen implementation changed: {name}")
    expected_prerequisites = _prerequisite_specs(recorded_root)
    recorded_prerequisites = receipt.get("prerequisite_receipts")
    if not isinstance(recorded_prerequisites, list):
        raise ContractError("freeze prerequisite registry is missing")
    by_id = {
        str(entry.get("logical_id")): entry
        for entry in recorded_prerequisites
        if isinstance(entry, dict)
    }
    if len(by_id) != len(recorded_prerequisites) or set(by_id) != set(expected_prerequisites):
        raise ContractError("freeze prerequisite registry roster changed")
    for logical_id, path in expected_prerequisites.items():
        entry = by_id[logical_id]
        if (
            Path(str(entry.get("path"))).resolve() != path.resolve()
            or entry.get("sha256") != file_sha256(path)
        ):
            raise ContractError(f"frozen prerequisite changed: {logical_id}")
    if require_checkpoints:
        expected_checkpoints = _checkpoint_specs(recorded_root)
        entries = receipt.get("checkpoint_registry")
        if not isinstance(entries, list):
            raise ContractError("freeze checkpoint registry is missing")
        checkpoints = {
            str(entry.get("logical_id")): entry for entry in entries if isinstance(entry, dict)
        }
        if len(checkpoints) != len(entries) or set(checkpoints) != set(expected_checkpoints):
            raise ContractError("freeze checkpoint registry roster changed")
        for logical_id, path in expected_checkpoints.items():
            entry = checkpoints[logical_id]
            if (
                Path(str(entry.get("path"))).resolve() != path.resolve()
                or entry.get("sha256") != file_sha256(path)
            ):
                raise ContractError(f"frozen checkpoint changed: {logical_id}")
    return receipt


def _execution_receipt_path(artifact_root: str | Path) -> Path:
    return data_paths(artifact_root)["audits"] / "confirmation_execution_receipt.json"


def create_confirmation_execution_receipt(
    artifact_root: str | Path,
    *,
    freeze_receipt: str | Path,
    raw_path: str | Path,
) -> dict[str, Any]:
    root = Path(artifact_root).resolve()
    freeze = validate_freeze_receipt(
        freeze_receipt,
        artifact_root=root,
        require_checkpoints=True,
    )
    dataset = require_dataset_receipt("confirmation", root)
    latent = require_latent_receipt("confirmation", root)
    expected_raw = data_paths(root)["results"] / "confirmation_raw.jsonl"
    raw = Path(raw_path).resolve()
    if raw != expected_raw.resolve():
        raise ContractError("confirmation raw output is outside the bound artifact root")
    rows = read_jsonl(raw)
    counts = Counter(str(row.get("record_type")) for row in rows)
    destination = _execution_receipt_path(root)
    if destination.exists():
        raise ContractError("refusing to overwrite confirmation execution receipt")
    paths = data_paths(root)
    config = load_config()
    receipt = {
        "schema": "switchdoor-stage4-confirmation-execution-v1",
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "artifact_root_record": str(root),
        "freeze_receipt_sha256": file_sha256(freeze_receipt),
        "dataset_receipt_sha256": file_sha256(paths["audits"] / "dataset_confirmation.json"),
        "latent_receipt_sha256": file_sha256(paths["audits"] / "latent_cache_confirmation.json"),
        "confirmation_transition_rows": int(dataset["transition_rows"]),
        "confirmation_unique_frames": int(latent["unique_frames"]),
        "raw": {
            "path": str(raw),
            "bytes": raw.stat().st_size,
            "sha256": file_sha256(raw),
            "rows": len(rows),
            "record_counts": dict(counts),
        },
        "checkpoint_registry_sha256": canonical_sha256(freeze["checkpoint_registry"]),
        "code_registry_sha256": canonical_sha256(freeze["code_registry"]),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


def validate_confirmation_execution_receipt(
    artifact_root: str | Path,
    *,
    freeze_receipt: str | Path,
    raw_path: str | Path,
) -> dict[str, Any]:
    root = Path(artifact_root).resolve()
    freeze = validate_freeze_receipt(
        freeze_receipt,
        artifact_root=root,
        require_checkpoints=True,
    )
    receipt_path = _execution_receipt_path(root)
    receipt = _load_json_object(receipt_path, "confirmation execution receipt")
    config = load_config()
    if (
        receipt.get("schema") != "switchdoor-stage4-confirmation-execution-v1"
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or Path(str(receipt.get("artifact_root_record"))).resolve() != root
        or receipt.get("freeze_receipt_sha256") != file_sha256(freeze_receipt)
        or receipt.get("checkpoint_registry_sha256")
        != canonical_sha256(freeze["checkpoint_registry"])
        or receipt.get("code_registry_sha256") != canonical_sha256(freeze["code_registry"])
    ):
        raise ContractError("confirmation execution receipt binding changed")
    dataset = require_dataset_receipt("confirmation", root)
    latent = require_latent_receipt("confirmation", root)
    paths = data_paths(root)
    if (
        receipt.get("dataset_receipt_sha256")
        != file_sha256(paths["audits"] / "dataset_confirmation.json")
        or receipt.get("latent_receipt_sha256")
        != file_sha256(paths["audits"] / "latent_cache_confirmation.json")
        or receipt.get("confirmation_transition_rows") != dataset.get("transition_rows")
        or receipt.get("confirmation_unique_frames") != latent.get("unique_frames")
    ):
        raise ContractError("confirmation dataset or latent receipt changed")
    raw = Path(raw_path).resolve()
    expected_raw = paths["results"] / "confirmation_raw.jsonl"
    raw_entry = receipt.get("raw")
    if not isinstance(raw_entry, dict) or raw != expected_raw.resolve():
        raise ContractError("formal raw path is outside the bound artifact root")
    rows = read_jsonl(raw)
    counts = Counter(str(row.get("record_type")) for row in rows)
    if (
        Path(str(raw_entry.get("path"))).resolve() != raw
        or raw_entry.get("bytes") != raw.stat().st_size
        or raw_entry.get("sha256") != file_sha256(raw)
        or raw_entry.get("rows") != len(rows)
        or raw_entry.get("record_counts") != dict(counts)
    ):
        raise ContractError("formal raw evaluation changed after execution")
    return receipt


__all__ = [
    "create_confirmation_execution_receipt",
    "create_freeze_receipt",
    "file_sha256",
    "validate_confirmation_execution_receipt",
    "validate_freeze_receipt",
]
