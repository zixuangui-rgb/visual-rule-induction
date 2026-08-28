"""Minimal B-artifact binding and immutable Stage 3 freeze."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import (
    Consequence,
    ExactNextControl,
    finite_table_prediction_rows,
    load_checkpoint,
    semantic_space_sha256,
)

from .config import canonical_json_bytes, canonical_sha256, load_config, scientific_config_sha256
from .topology import audit_stage3_topology, root_manifest_rows, run_schedule_sha256

RUNTIME_FIELDS = frozenset(
    {
        "schema",
        "run_nonce",
        "source_revision",
        "confirmation_lease_path",
        "artifacts",
        "conditioned_predictors",
        "environment",
    }
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_strict_json_object,
        )
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise ContractError(f"cannot read JSON: {path}") from error
    if not isinstance(value, dict):
        raise ContractError(f"JSON must contain one object: {path}")
    return value


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        for line in lines:
            value = json.loads(line, object_pairs_hook=_strict_json_object)
            if not isinstance(value, dict):
                raise ContractError("JSONL row must be an object")
            rows.append(value)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise ContractError(f"cannot read JSONL: {path}") from error
    return rows


def _serialized(value: Any, *, compact: bool = False) -> str:
    if compact:
        return canonical_json_bytes(value).decode("utf-8") + "\n"
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_json(path: str | Path, value: Any, *, compact: bool = False) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _serialized(value, compact=compact)
    if destination.exists():
        if destination.read_text(encoding="utf-8") != payload:
            raise ContractError(f"refusing to overwrite a different artifact: {destination}")
        return
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, destination)


def write_jsonl(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    payload = "".join(canonical_json_bytes(dict(row)).decode("utf-8") + "\n" for row in rows)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_text(encoding="utf-8") != payload:
            raise ContractError(f"refusing to overwrite a different artifact: {destination}")
        return
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, destination)


def scientific_implementation_sha256() -> str:
    package_root = Path(__file__).resolve().parent
    records: list[dict[str, str]] = []
    for path in sorted(package_root.glob("*.py")):
        records.append(
            {
                "component": f"switchdoor_stage3.{path.stem}",
                "sha256": file_sha256(path),
            }
        )
    dependency_modules = (
        "switchdoor_ab.config",
        "switchdoor_ab.contracts",
        "switchdoor_ab.environment",
        "switchdoor_ab.experiment_a",
        "switchdoor_ab.experiment_b",
        "switchdoor_ab.parser",
        "switchdoor_ab.planning",
        "switchdoor_ab.stats",
        "switchdoor_ab.topology",
        "switchdoor_three_level.config",
        "switchdoor_three_level.layouts",
        "switchdoor_three_level.model",
        "switchdoor_three_level.render",
        "switchdoor_three_level.solver",
    )
    for module_name in dependency_modules:
        module_path = Path(str(importlib.import_module(module_name).__file__)).resolve()
        if not module_path.is_file():
            raise ContractError(f"scientific dependency source is unavailable: {module_name}")
        records.append({"component": module_name, "sha256": file_sha256(module_path)})
    ab_config = importlib.import_module("switchdoor_ab.config")
    environment_config = importlib.import_module("switchdoor_three_level.config")
    records.extend(
        (
            {
                "component": "switchdoor_ab.config:validated_content",
                "sha256": str(ab_config.scientific_config_sha256()),
            },
            {
                "component": "switchdoor_three_level.config:validated_content",
                "sha256": canonical_sha256(environment_config.load_config()),
            },
        )
    )
    return canonical_sha256(records)


def _artifact(value: Any, label: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise ContractError(f"{label} must contain path and sha256")
    path = Path(str(value["path"])).expanduser().resolve()
    expected = str(value["sha256"])
    if len(expected) != 64 or file_sha256(path) != expected:
        raise ContractError(f"{label} SHA-256 mismatch")
    return {"path": str(path), "sha256": expected}


def validate_runtime_value(runtime: Mapping[str, Any]) -> dict[str, Any]:
    if set(runtime) != RUNTIME_FIELDS or runtime.get("schema") != "switchdoor-stage3-runtime-v1":
        raise ContractError("runtime schema or fields changed")
    nonce = runtime.get("run_nonce")
    revision = runtime.get("source_revision")
    if (
        not isinstance(nonce, str)
        or not nonce
        or nonce.startswith("<")
        or not isinstance(revision, str)
        or not revision
        or revision.startswith("<")
    ):
        raise ContractError("run_nonce and source_revision must be registered before freeze")
    lease = runtime.get("confirmation_lease_path")
    if not isinstance(lease, str) or not lease or not Path(lease).suffix == ".json":
        raise ContractError("confirmation_lease_path must identify one JSON file")
    lease_path = Path(lease).expanduser().resolve()

    artifacts = runtime.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != {
        "b_manifest",
        "b_raw_predictions",
    }:
        raise ContractError("runtime must bind exactly the two Experiment B artifacts")
    checked_artifacts = {name: _artifact(value, name) for name, value in artifacts.items()}

    predictors = runtime.get("conditioned_predictors")
    if not isinstance(predictors, Mapping) or set(predictors) != {"0", "1", "2"}:
        raise ContractError("runtime must bind conditioned predictor seeds 0,1,2")
    checked_predictors: dict[str, dict[str, str]] = {}
    loaded_predictors: dict[int, Any] = {}
    semantic_identity = semantic_space_sha256()
    for seed in ("0", "1", "2"):
        checked = _artifact(predictors[seed], f"conditioned predictor seed {seed}")
        loaded = load_checkpoint(checked["path"], expected_sha256=checked["sha256"])
        if loaded.info.model_config.rule_conditioned is not True:
            raise ContractError(f"predictor seed {seed} is not rule-conditioned")
        if loaded.info.training_config.seed != int(seed):
            raise ContractError(f"predictor seed {seed} training seed differs")
        if loaded.info.semantic_space_sha256 != semantic_identity:
            raise ContractError(f"predictor seed {seed} semantic space differs")
        checked_predictors[seed] = checked
        loaded_predictors[int(seed)] = loaded.model

    manifest = read_json(checked_artifacts["b_manifest"]["path"])
    if (
        manifest.get("status") != "EXPERIMENT_B_FINITE_TABLE_COMPLETE"
        or manifest.get("finite_semantic_cells") != 120
        or manifest.get("raw_prediction_rows_count") != 840
        or manifest.get("capacity_matched") is not True
        or manifest.get("primary_claim_supported_under_preregistered_rule") is not True
        or manifest.get("raw_prediction_rows_sha256")
        != checked_artifacts["b_raw_predictions"]["sha256"]
        or manifest.get("semantic_space_sha256") != semantic_identity
    ):
        raise ContractError("Experiment B prerequisite manifest is not closed")
    manifest_config_identity = manifest.get("scientific_config_sha256")
    manifest_implementation_identity = manifest.get("scientific_implementation_sha256")
    if any(
        not isinstance(digest, str) or len(digest) != 64
        for digest in (manifest_config_identity, manifest_implementation_identity)
    ):
        raise ContractError("Experiment B scientific identities are malformed")
    seed_rows = manifest.get("seeds")
    if not isinstance(seed_rows, Mapping) or set(seed_rows) != {"0", "1", "2"}:
        raise ContractError("Experiment B manifest seed coverage changed")
    for seed in ("0", "1", "2"):
        row = seed_rows[seed]
        conditioned = row.get("rule_conditioned") if isinstance(row, Mapping) else None
        if (
            not isinstance(conditioned, Mapping)
            or conditioned.get("checkpoint_sha256") != checked_predictors[seed]["sha256"]
            or conditioned.get("complete_table_exact") != 1.0
        ):
            raise ContractError(f"Experiment B seed {seed} checkpoint prerequisite failed")

    predictions = read_jsonl(checked_artifacts["b_raw_predictions"]["path"])
    row_fields = {
        "cell_id",
        "switch_color",
        "red_door_open",
        "blue_door_open",
        "action",
        "typed_rule",
        "target",
        "prediction",
        "correct",
        "arm",
        "model_seed",
        "scientific_config_sha256",
        "scientific_implementation_sha256",
        "semantic_space_sha256",
        "checkpoint_sha256",
    }
    if any(set(row) != row_fields for row in predictions):
        raise ContractError("Experiment B raw prediction row schema changed")
    expected_identities = {
        (arm, seed, f"b{cell:03d}")
        for arm in ("rule_conditioned", "rule_blind")
        for seed in (0, 1, 2)
        for cell in range(120)
    } | {("exact_next", None, f"b{cell:03d}") for cell in range(120)}
    identities = {(row["arm"], row["model_seed"], row["cell_id"]) for row in predictions}
    if len(predictions) != 840 or identities != expected_identities:
        raise ContractError("Experiment B raw finite-table denominator is incomplete")

    canonical_cells = {
        row["cell_id"]: row for row in finite_table_prediction_rows(ExactNextControl())
    }
    semantic_fields = (
        "cell_id",
        "switch_color",
        "red_door_open",
        "blue_door_open",
        "action",
        "typed_rule",
        "target",
    )
    for row in predictions:
        canonical = canonical_cells[row["cell_id"]]
        if any(row[field] != canonical[field] for field in semantic_fields):
            raise ContractError("Experiment B raw semantic cell differs from the registry")
        try:
            prediction = Consequence(row["prediction"])
        except (TypeError, ValueError) as error:
            raise ContractError("Experiment B raw prediction enum is invalid") from error
        if row["correct"] is not (prediction.value == row["target"]):
            raise ContractError("Experiment B raw correctness flag is inconsistent")
        if (
            row["scientific_config_sha256"] != manifest_config_identity
            or row["scientific_implementation_sha256"] != manifest_implementation_identity
            or row["semantic_space_sha256"] != semantic_identity
        ):
            raise ContractError("Experiment B raw scientific identity differs from the manifest")
        if row["arm"] == "exact_next":
            if row["checkpoint_sha256"] is not None or any(
                row[field] != canonical[field] for field in canonical
            ):
                raise ContractError("Experiment B exact-next census changed")
        elif not isinstance(row["checkpoint_sha256"], str) or len(row["checkpoint_sha256"]) != 64:
            raise ContractError("Experiment B learned checkpoint identity is malformed")

    for seed in (0, 1, 2):
        rows = [
            row
            for row in predictions
            if row.get("arm") == "rule_conditioned" and row.get("model_seed") == seed
        ]
        if (
            len(rows) != 120
            or any(row.get("correct") is not True for row in rows)
            or {row.get("checkpoint_sha256") for row in rows}
            != {checked_predictors[str(seed)]["sha256"]}
        ):
            raise ContractError(f"Experiment B raw conditioned census failed for seed {seed}")
        expected_rows = {
            row["cell_id"]: row for row in finite_table_prediction_rows(loaded_predictors[seed])
        }
        for row in rows:
            if any(
                row[field] != expected_rows[row["cell_id"]][field]
                for field in expected_rows[row["cell_id"]]
            ):
                raise ContractError(
                    f"Experiment B conditioned checkpoint replay failed for seed {seed}"
                )

    environment = runtime.get("environment")
    if not isinstance(environment, Mapping):
        raise ContractError("runtime environment notes must be an object")
    return {
        "schema": runtime["schema"],
        "run_nonce": nonce,
        "source_revision": revision,
        "confirmation_lease_path": str(lease_path),
        "artifacts": checked_artifacts,
        "conditioned_predictors": checked_predictors,
        "environment": dict(environment),
    }


def validate_runtime_config(path: str | Path) -> dict[str, Any]:
    return validate_runtime_value(read_json(path))


def _binding_payload(runtime: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "protocol_id": load_config()["protocol_id"],
        "run_nonce": runtime["run_nonce"],
        "source_revision": runtime["source_revision"],
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "root_manifest_sha256": canonical_sha256(root_manifest_rows()),
        "run_schedule_sha256": run_schedule_sha256(),
        "b_manifest_sha256": runtime["artifacts"]["b_manifest"]["sha256"],
        "b_raw_predictions_sha256": runtime["artifacts"]["b_raw_predictions"]["sha256"],
        "predictor_checkpoint_sha256_by_seed": {
            seed: runtime["conditioned_predictors"][seed]["sha256"] for seed in ("0", "1", "2")
        },
    }


def freeze_stage3(runtime_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    allowed_existing = {"stage3_root_manifest.jsonl", "stage3_freeze.json"}
    if any(path.name not in allowed_existing for path in output.iterdir()):
        raise ContractError("freeze output must be empty except for an identical prior freeze")
    runtime = validate_runtime_config(runtime_path)
    topology_audit = audit_stage3_topology()
    payload = _binding_payload(runtime)
    freeze = {
        "schema": "switchdoor-stage3-freeze-v1",
        "status": "STAGE3_FROZEN",
        "scientific_binding_id": canonical_sha256(payload),
        "binding_payload": payload,
        "runtime": runtime,
        "topology_audit": topology_audit,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    manifest_path = output / "stage3_root_manifest.jsonl"
    freeze_path = output / "stage3_freeze.json"
    write_jsonl(manifest_path, root_manifest_rows())
    if freeze_path.exists():
        existing = read_json(freeze_path)
        if existing.get("scientific_binding_id") != freeze["scientific_binding_id"]:
            raise ContractError("existing freeze binds a different scientific run")
        return validate_freeze(freeze_path)
    write_json(freeze_path, freeze)
    return freeze


def validate_freeze(path: str | Path) -> dict[str, Any]:
    freeze = read_json(path)
    if set(freeze) != {
        "schema",
        "status",
        "scientific_binding_id",
        "binding_payload",
        "runtime",
        "topology_audit",
        "created_at_utc",
    }:
        raise ContractError("freeze has missing or extra fields")
    if (
        freeze.get("schema") != "switchdoor-stage3-freeze-v1"
        or freeze.get("status") != "STAGE3_FROZEN"
    ):
        raise ContractError("freeze schema or status changed")
    runtime = validate_runtime_value(freeze["runtime"])
    expected_payload = _binding_payload(runtime)
    if freeze.get("binding_payload") != expected_payload:
        raise ContractError("freeze binding payload differs from current artifacts")
    if freeze.get("scientific_binding_id") != canonical_sha256(expected_payload):
        raise ContractError("freeze scientific_binding_id is invalid")
    if freeze.get("topology_audit") != audit_stage3_topology():
        raise ContractError("freeze topology audit differs from the frozen roster")
    manifest = Path(path).resolve().parent / "stage3_root_manifest.jsonl"
    if read_jsonl(manifest) != root_manifest_rows():
        raise ContractError("root manifest differs from the freeze")
    return freeze


__all__ = [
    "file_sha256",
    "freeze_stage3",
    "read_json",
    "read_jsonl",
    "scientific_implementation_sha256",
    "validate_freeze",
    "validate_runtime_config",
    "validate_runtime_value",
    "write_json",
    "write_jsonl",
]
