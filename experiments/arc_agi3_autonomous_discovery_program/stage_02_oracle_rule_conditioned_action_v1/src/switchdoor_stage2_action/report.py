"""Validate and render the sole Stage 2 server-return Markdown."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from . import PROTOCOL_ID
from .config import (
    ContractError,
    canonical_config_path,
    experiment_root,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_value,
)
from .identity import implementation_identity_sha256

REPORT_SCHEMA = "stage2-server-report-v1"
_VALIDITY_STATUSES = {"PASS", "FAIL", "UNKNOWN"}
_DIRECTION_STATUSES = {"PASS", "FAIL", "INDETERMINATE"}
_RUNTIME_SECRET_KEYS = {
    "access_token",
    "api_key",
    "api_token",
    "auth_token",
    "authorization",
    "bearer_token",
    "client_secret",
    "credential",
    "credentials",
    "hf_token",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "password",
    "private_key",
    "proxy",
    "proxies",
    "secret",
    "token",
}


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _required_text(value: Mapping[str, Any], field: str, *, label: str) -> str:
    raw = value.get(field)
    if not isinstance(raw, str) or not raw.strip():
        raise ContractError(f"{label} lacks {field}")
    return raw.strip()


def _receipt(value: object, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be a receipt mapping")
    path = value.get("path")
    digest = value.get("sha256")
    if not isinstance(path, str) or not path.strip() or not _is_sha256(digest):
        raise ContractError(f"{label} lacks a server path or SHA-256")
    return dict(value)


def _verified_receipt(value: object, *, label: str) -> dict[str, Any]:
    """Resolve one claimed server file and recompute its content digest."""

    receipt = _receipt(value, label=label)
    path = Path(str(receipt["path"]))
    if not path.is_file() or sha256_file(path) != receipt["sha256"]:
        raise ContractError(f"{label} file is missing or its SHA-256 differs")
    return receipt


def _finite_json(value: Any, *, path: str = "result") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError(f"non-finite report value at {path}")
    if isinstance(value, Mapping):
        for key, nested in value.items():
            _finite_json(nested, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, nested in enumerate(value):
            _finite_json(nested, path=f"{path}[{index}]")


def _report_summary(value: Any) -> Any:
    """Retain aggregates while raw root and step rows remain on the server."""

    if isinstance(value, Mapping):
        return {
            str(key): _report_summary(nested)
            for key, nested in value.items()
            if key not in {"root_values", "root_values_nonflip", "scored_rows"}
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_report_summary(item) for item in value]
    return value


def _redact_runtime_environment(value: Any) -> Any:
    """Keep environment evidence useful without copying credentials into the report."""

    if isinstance(value, Mapping):
        return {
            str(key): (
                "[REDACTED]"
                if str(key).casefold() in _RUNTIME_SECRET_KEYS
                or str(key)
                .casefold()
                .endswith(("_token", "_secret", "_password", "_proxy", "_proxies"))
                else _redact_runtime_environment(nested)
            )
            for key, nested in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_redact_runtime_environment(item) for item in value]
    return value


def _ledger(runtime: Mapping[str, Any], field: str, identity: str) -> list[dict[str, Any]]:
    raw = runtime.get(field)
    if not isinstance(raw, list) or not raw:
        raise ContractError(f"runtime requires a non-empty {field} ledger")
    result: list[dict[str, Any]] = []
    for row in raw:
        if not isinstance(row, Mapping) or not str(row.get(identity, "")).strip():
            raise ContractError(f"{field} row lacks {identity}")
        result.append(dict(row))
    return result


def _has_deviation(rows: Sequence[Mapping[str, Any]]) -> bool:
    none_values = {"none", "no_deviation", "no_deviations"}
    return any(
        str(row.get("deviation_id", "")).strip().lower().replace("-", "_") not in none_values
        for row in rows
    )


def _parse_timestamp(value: object, *, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ContractError(f"{label} is not ISO-8601") from exc
    if (
        parsed.tzinfo is None
        or parsed.utcoffset() is None
        or parsed.utcoffset().total_seconds() != 0
    ):
        raise ContractError(f"{label} must be timezone-aware UTC")
    return parsed


def _validate_implementation_identity(value: object) -> dict[str, Any]:
    """Validate the exact schema emitted by registry.build_implementation_identity."""

    if not isinstance(value, Mapping):
        raise ContractError("report implementation identity is missing")
    prompt = _verified_receipt(value.get("prompt"), label="frozen prompt identity")
    files = value.get("implementation_files")
    if not isinstance(files, list) or not files:
        raise ContractError("registry implementation file identity is incomplete")
    normalized_files: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for index, row in enumerate(files):
        receipt = _verified_receipt(row, label=f"implementation file identity {index}")
        if receipt["path"] in seen_paths:
            raise ContractError("registry implementation identity repeats a file path")
        seen_paths.add(receipt["path"])
        normalized_files.append({"path": str(receipt["path"]), "sha256": str(receipt["sha256"])})
    payload = {
        "prompt": {"path": str(prompt["path"]), "sha256": str(prompt["sha256"])},
        "implementation_files": normalized_files,
    }
    if value.get("aggregate_sha256") != implementation_identity_sha256(
        payload["prompt"]["sha256"],
        (row["sha256"] for row in normalized_files),
    ):
        raise ContractError("registry implementation aggregate digest differs")
    return {**payload, "aggregate_sha256": str(value["aggregate_sha256"])}


def _validate_base_identity(
    config: Mapping[str, Any], identity: Mapping[str, Any]
) -> dict[str, Any]:
    if identity.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("report identity protocol differs")
    for field in (
        "run_id",
        "source_commit",
        "run_started_at_utc",
        "run_finished_at_utc",
        "generated_at_utc",
    ):
        _required_text(identity, field, label="report identity")
    if identity.get("config_sha256") != sha256_value(config):
        raise ContractError("report config digest differs")
    protocol_path = experiment_root() / "EXPERIMENT_PROTOCOL.zh.md"
    if identity.get("protocol_sha256") != sha256_file(protocol_path):
        raise ContractError("report protocol digest differs from the actual protocol")
    started = _parse_timestamp(identity["run_started_at_utc"], label="run start")
    finished = _parse_timestamp(identity["run_finished_at_utc"], label="run finish")
    generated = _parse_timestamp(identity["generated_at_utc"], label="report generation")
    if not started <= finished <= generated:
        raise ContractError("run/report timestamps are not monotonic")
    return dict(identity)


def _unavailable_identity(value: object, *, label: str) -> dict[str, Any]:
    if (
        not isinstance(value, Mapping)
        or set(value) != {"status", "reason"}
        or value.get("status") not in {"NOT_AVAILABLE", "INVALID"}
        or not isinstance(value.get("reason"), str)
        or not value["reason"].strip()
    ):
        raise ContractError(f"early-invalid {label} must explain NOT_AVAILABLE or INVALID")
    return dict(value)


def _validate_model_bindings(
    config: Mapping[str, Any],
    value: object,
    execution: Mapping[str, Any] | None,
    checkpoint_completion: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Close the report summary against encoder and Qwen receipts already used."""

    if not isinstance(value, Mapping):
        raise ContractError("report model bindings are missing")
    encoder = value.get("encoder")
    language = value.get("language_model")
    frozen = value.get("frozen_parameter_audit")
    if any(not isinstance(item, Mapping) for item in (encoder, language, frozen)):
        raise ContractError("report model bindings are incomplete")

    encoder_expected = dict(config["encoder"])
    encoder_observed = encoder.get("observed")
    if (
        encoder.get("status") != "PASS"
        or encoder.get("expected") != encoder_expected
        or not isinstance(encoder_observed, Mapping)
    ):
        raise ContractError("report encoder binding differs from the registered contract")
    from .latent_cache import validate_encoder_identity

    validate_encoder_identity(dict(encoder_observed), dict(config))
    encoder_digest = sha256_value(encoder_observed)
    if encoder.get("observed_sha256") != encoder_digest or (
        execution is not None
        and execution.get("episode_online_encoder_identity_sha256") != encoder_digest
    ):
        raise ContractError("report encoder identity digest differs from episode execution")
    cache_receipt = _verified_receipt(
        encoder.get("decision_latent_cache_receipt"),
        label="decision latent-cache receipt",
    )
    cache_payload = read_json(cache_receipt["path"])
    if (
        not isinstance(cache_payload, Mapping)
        or cache_payload.get("protocol_id") != PROTOCOL_ID
        or cache_payload.get("config_sha256") != sha256_value(config)
        or cache_payload.get("encoder_identity") != dict(encoder_observed)
        or (
            execution is not None
            and cache_payload.get("manifest_sha256")
            != execution.get("decision_latent_manifest_sha256")
        )
    ):
        raise ContractError("decision latent-cache receipt differs from the report encoder")
    encoder_checkpoint = _receipt(
        cache_payload.get("encoder_checkpoint_receipt"),
        label="latent-cache encoder checkpoint receipt",
    )
    if encoder_checkpoint["sha256"] != config["encoder"]["checkpoint_sha256"]:
        raise ContractError("latent-cache encoder checkpoint digest differs")

    reference_seed = int(config["training"]["seeds"][0])
    language_expected = {
        key: config["language_model"][key]
        for key in (
            "model_id",
            "revision",
            "text_hidden_size",
            "num_hidden_layers",
            "base_weights_frozen",
            "token_embeddings_frozen",
            "lm_head_frozen",
            "thinking",
        )
    }
    language_observed = language.get("observed")
    if (
        language.get("status") != "PASS"
        or language.get("expected") != language_expected
        or language.get("reference_recipe") != "qwen_full"
        or language.get("reference_seed") != reference_seed
        or not isinstance(language_observed, Mapping)
    ):
        raise ContractError("report language-model binding differs from the registered contract")
    matching_completion = [
        row
        for row in checkpoint_completion
        if row.get("recipe") == "qwen_full" and row.get("seed") == reference_seed
    ]
    if len(matching_completion) != 1:
        raise ContractError("report model binding lacks its registered checkpoint cell")
    model_receipt = _verified_receipt(
        language.get("model_identity_receipt"), label="Qwen model-identity receipt"
    )
    completion_row = matching_completion[0]
    if (
        Path(str(model_receipt["path"])).resolve()
        != Path(str(completion_row["training_receipt_path"])).resolve()
        or model_receipt["sha256"] != completion_row["training_receipt_sha256"]
    ):
        raise ContractError("Qwen model-identity receipt differs from checkpoint completion")
    model_receipt_payload = read_json(model_receipt["path"])
    training_summary = (
        model_receipt_payload.get("training_summary")
        if isinstance(model_receipt_payload, Mapping)
        else None
    )
    state_schema = (
        model_receipt_payload.get("trainable_state_schema")
        if isinstance(model_receipt_payload, Mapping)
        else None
    )
    if (
        not isinstance(model_receipt_payload, Mapping)
        or model_receipt_payload.get("schema_version") != 1
        or model_receipt_payload.get("protocol_id") != PROTOCOL_ID
        or model_receipt_payload.get("recipe") != "qwen_full"
        or model_receipt_payload.get("seed") != reference_seed
        or model_receipt_payload.get("final_epoch") != int(config["training"]["epochs"])
        or model_receipt_payload.get("model_family") != "qwen"
        or model_receipt_payload.get("config_sha256") != sha256_value(config)
        or model_receipt_payload.get("checkpoint_sha256") != completion_row["checkpoint_sha256"]
        or not isinstance(model_receipt_payload.get("checkpoint_file"), str)
        or not model_receipt_payload["checkpoint_file"].strip()
        or not isinstance(training_summary, Mapping)
        or training_summary.get("initial_trainable_state_sha256")
        != completion_row["initial_trainable_state_sha256"]
        or not isinstance(state_schema, Mapping)
        or not isinstance(state_schema.get("sections"), Mapping)
        or not _is_sha256(state_schema.get("schema_sha256"))
        or model_receipt_payload.get("model_identity") != dict(language_observed)
    ):
        raise ContractError("Qwen model-identity receipt contents differ")
    from .training import validate_formal_training_summary

    validate_formal_training_summary(
        training_summary,
        recipe_name="qwen_full",
        seed=reference_seed,
        config=config,
    )
    if execution is not None and (
        training_summary.get("training_implementation_identity_sha256")
        != execution.get("implementation_identity_sha256")
        or training_summary.get("prompt_sha256") != execution.get("prompt_sha256")
    ):
        raise ContractError("Qwen training receipt used different frozen inputs")
    from .registry import _validate_model_identity

    _validate_model_identity(
        language_observed,
        family="qwen",
        seed=reference_seed,
        config=config,
    )
    from .registry import _load_checkpoint_payload, _validate_qwen_checkpoint_state
    from .training import trainable_state_schema

    reference_checkpoint = Path(str(completion_row["checkpoint_path"]))
    state = _load_checkpoint_payload(reference_checkpoint)
    expected_header = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "recipe": "qwen_full",
        "seed": reference_seed,
        "final_epoch": int(config["training"]["epochs"]),
        "config_sha256": sha256_value(config),
        "model_family": "qwen",
    }
    expected_state_keys = {*expected_header, "projector_state", "lora_state"}
    projector_state = state.get("projector_state")
    lora_state = state.get("lora_state")
    if (
        set(state) != expected_state_keys
        or any(state.get(key) != nested for key, nested in expected_header.items())
        or not isinstance(projector_state, Mapping)
        or not projector_state
        or not isinstance(lora_state, Mapping)
        or not lora_state
    ):
        raise ContractError("Qwen reference checkpoint payload differs")
    sections = {"projector_state": projector_state, "lora_state": lora_state}
    if state_schema != trainable_state_schema(sections):
        raise ContractError("Qwen reference checkpoint state schema differs")
    _validate_qwen_checkpoint_state(
        projector_state=projector_state,
        lora_state=lora_state,
        identity=language_observed,
        config=config,
    )

    frozen_expected = {
        "base_weights_frozen": True,
        "token_embeddings_frozen": True,
        "lm_head_frozen": True,
        "projector_trainable": True,
        "language_lora_trainable": True,
        "lora_rank": int(config["training"]["lora"]["rank"]),
        "paired_qwen_initialization_verified": True,
    }
    if (
        frozen.get("status") != "PASS"
        or frozen.get("expected") != frozen_expected
        or frozen.get("observed") != frozen_expected
    ):
        raise ContractError("frozen/trainable parameter audit differs")
    return {
        "encoder": dict(encoder),
        "language_model": dict(language),
        "frozen_parameter_audit": dict(frozen),
    }


def _validate_freeze_identity(
    value: object,
    *,
    config: Mapping[str, Any],
    implementation: Mapping[str, Any],
    source_commit: str,
    checkpoint_completion: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not isinstance(value, Mapping) or value.get("status") != "PASS":
        raise ContractError("report freeze/freshness identity is incomplete")
    freeze = dict(value)
    registry_receipt = _verified_receipt(
        freeze.get("checkpoint_registry_receipt"), label="checkpoint registry receipt"
    )
    exposure_receipt = _verified_receipt(
        freeze.get("confirmation_exposure_receipt"), label="confirmation exposure receipt"
    )
    for field in (
        "registry_scientific_sha256",
        "checkpoint_grid_sha256",
        "confirmation_data_sha256",
    ):
        if not _is_sha256(freeze.get(field)):
            raise ContractError(f"freeze/freshness lacks {field}")
    frozen_at = _parse_timestamp(freeze.get("frozen_at_utc"), label="registry freeze time")
    opened_at = _parse_timestamp(
        freeze.get("confirmation_opened_at_utc"), label="confirmation open time"
    )
    if opened_at < frozen_at:
        raise ContractError("confirmation was opened before the registry freeze")
    registry = read_json(registry_receipt["path"])
    if not isinstance(registry, Mapping):
        raise ContractError("checkpoint registry receipt is not one JSON object")
    if (
        registry.get("protocol_id") != PROTOCOL_ID
        or registry.get("config_sha256") != sha256_value(config)
        or registry.get("source_commit") != source_commit
        or registry.get("implementation_identity") != implementation
        or registry.get("frozen_at_utc") != freeze.get("frozen_at_utc")
        or registry.get("confirmation_opened_at_utc") != freeze.get("confirmation_opened_at_utc")
        or registry.get("confirmation_data_sha256") != freeze.get("confirmation_data_sha256")
    ):
        raise ContractError("checkpoint registry contents differ from report identity")

    from .registry import (
        _validate_dev_completion_receipt,
        checkpoint_grid_scientific_sha256,
        registry_scientific_sha256,
    )

    checkpoints = registry.get("checkpoints")
    if not isinstance(checkpoints, Mapping):
        raise ContractError("checkpoint registry lacks its complete grid")
    expected_cells = {(str(row["recipe"]), int(row["seed"])): row for row in checkpoint_completion}
    registered_cells: dict[tuple[str, int], Mapping[str, Any]] = {}
    scientific_fields = (
        "training_records_sha256",
        "training_latent_manifest_sha256",
        "training_implementation_identity_sha256",
    )
    for recipe, seed_grid in checkpoints.items():
        if not isinstance(seed_grid, Mapping):
            raise ContractError("checkpoint registry contains a malformed recipe grid")
        for raw_seed, entry in seed_grid.items():
            if not isinstance(entry, Mapping):
                raise ContractError("checkpoint registry contains an incomplete cell")
            try:
                cell = (str(recipe), int(raw_seed))
            except (TypeError, ValueError) as exc:
                raise ContractError("checkpoint registry contains a malformed seed") from exc
            if cell in registered_cells:
                raise ContractError("checkpoint registry contains a duplicate cell")
            completion = expected_cells.get(cell)
            if completion is None:
                raise ContractError("checkpoint registry grid differs from report completion")
            shared_fields = (
                "recipe",
                "seed",
                "family",
                "final_epoch",
                "checkpoint_path",
                "checkpoint_sha256",
                "training_receipt_path",
                "training_receipt_sha256",
                "initial_trainable_state_sha256",
            )
            if any(entry.get(field) != completion.get(field) for field in shared_fields):
                raise ContractError(
                    f"checkpoint registry differs from report completion: {cell[0]}/{cell[1]}"
                )
            if any(not _is_sha256(entry.get(field)) for field in scientific_fields):
                raise ContractError("checkpoint registry cell lacks scientific data identity")
            if (
                entry.get("training_implementation_identity_sha256")
                != implementation["aggregate_sha256"]
            ):
                raise ContractError("checkpoint registry used a different implementation")
            checkpoint_path = Path(str(entry["checkpoint_path"]))
            if (
                not checkpoint_path.is_file()
                or sha256_file(checkpoint_path) != entry["checkpoint_sha256"]
            ):
                raise ContractError(f"registered checkpoint bytes differ: {cell[0]}/{cell[1]}")
            training_receipt = _verified_receipt(
                {
                    "path": entry["training_receipt_path"],
                    "sha256": entry["training_receipt_sha256"],
                },
                label=f"registered training receipt {cell[0]}/{cell[1]}",
            )
            receipt_payload = read_json(training_receipt["path"])
            summary = (
                receipt_payload.get("training_summary")
                if isinstance(receipt_payload, Mapping)
                else None
            )
            if (
                not isinstance(receipt_payload, Mapping)
                or receipt_payload.get("schema_version") != 1
                or receipt_payload.get("protocol_id") != PROTOCOL_ID
                or receipt_payload.get("config_sha256") != sha256_value(config)
                or receipt_payload.get("recipe") != cell[0]
                or receipt_payload.get("seed") != cell[1]
                or receipt_payload.get("final_epoch") != entry["final_epoch"]
                or receipt_payload.get("model_family") != entry["family"]
                or receipt_payload.get("checkpoint_sha256") != entry["checkpoint_sha256"]
                or receipt_payload.get("checkpoint_file") != checkpoint_path.name
                or not isinstance(summary, Mapping)
                or any(
                    summary.get(field) != entry[field]
                    for field in (
                        "initial_trainable_state_sha256",
                        "training_records_sha256",
                        "training_latent_manifest_sha256",
                        "training_implementation_identity_sha256",
                    )
                )
                or summary.get("prompt_sha256") != implementation["prompt"]["sha256"]
            ):
                raise ContractError(
                    f"registered training receipt contents differ: {cell[0]}/{cell[1]}"
                )
            from .registry import _validate_model_identity
            from .training import validate_formal_training_summary

            validate_formal_training_summary(
                summary,
                recipe_name=cell[0],
                seed=cell[1],
                config=config,
            )
            _validate_model_identity(
                receipt_payload.get("model_identity"),
                family=str(entry["family"]),
                seed=cell[1],
                config=config,
            )
            registered_cells[cell] = entry
    if set(registered_cells) != set(expected_cells):
        raise ContractError("checkpoint registry does not contain the reported 21-cell grid")
    if (
        len({entry["training_records_sha256"] for entry in registered_cells.values()}) != 1
        or len({entry["training_latent_manifest_sha256"] for entry in registered_cells.values()})
        != 1
    ):
        raise ContractError("checkpoint registry cells used unmatched train inputs")
    dev_completion = registry.get("dev_completion")
    _validate_dev_completion_receipt(
        dev_completion,
        config=config,
        implementation=implementation,
        verify_files=False,
    )
    if not isinstance(dev_completion, Mapping) or dev_completion.get(
        "decision_latent_manifest_sha256"
    ) != next(
        iter({entry["training_latent_manifest_sha256"] for entry in registered_cells.values()})
    ):
        raise ContractError("checkpoint registry dev and train latent identities differ")
    grid_digest = checkpoint_grid_scientific_sha256(checkpoints)
    scientific_digest = registry_scientific_sha256(registry)
    if (
        registry.get("checkpoint_grid_sha256") != grid_digest
        or freeze.get("checkpoint_grid_sha256") != grid_digest
        or registry.get("registry_scientific_sha256") != scientific_digest
        or freeze.get("registry_scientific_sha256") != scientific_digest
    ):
        raise ContractError("checkpoint registry scientific identity differs")

    exposure = read_json(exposure_receipt["path"])
    if not isinstance(exposure, Mapping):
        raise ContractError("confirmation exposure receipt is not one JSON object")
    exposure_unsigned = {
        key: nested for key, nested in exposure.items() if key != "exposure_sha256"
    }
    pre_open = exposure.get("pre_open_registry")
    expected_pre_open = {
        "registry_scientific_sha256": scientific_digest,
        "frozen_at_utc": freeze["frozen_at_utc"],
        "checkpoint_grid_sha256": grid_digest,
    }
    if (
        exposure.get("schema_version") != 1
        or exposure.get("protocol_id") != PROTOCOL_ID
        or exposure.get("config_sha256") != sha256_value(config)
        or exposure.get("opened_at_utc") != freeze.get("confirmation_opened_at_utc")
        or exposure.get("exposure_sha256") != sha256_value(exposure_unsigned)
        or exposure.get("exposure_sha256") != freeze.get("confirmation_data_sha256")
        or pre_open != expected_pre_open
    ):
        raise ContractError("confirmation exposure receipt contents differ")
    from .materialize import validate_confirmation_exposure_receipt

    exposure_path = Path(str(exposure_receipt["path"])).resolve()
    exposure_identity = validate_confirmation_exposure_receipt(
        exposure_path,
        checkpoint_registry=Path(str(registry_receipt["path"])).resolve(),
        data_dir=exposure_path.parent.parent,
        verify_registry_files=False,
    )
    expected_exposure_identity = {
        "opened_at_utc": freeze["confirmation_opened_at_utc"],
        "registry_scientific_sha256": scientific_digest,
        "checkpoint_grid_sha256": grid_digest,
        "confirmation_data_sha256": freeze["confirmation_data_sha256"],
        "confirmation_exposure_receipt_sha256": exposure_receipt["sha256"],
    }
    if any(
        exposure_identity.get(field) != expected
        for field, expected in expected_exposure_identity.items()
    ):
        raise ContractError("formal confirmation exposure validation differs from report")
    return freeze, registry_receipt, exposure_receipt


def _validate_identity(
    config: Mapping[str, Any],
    identity: Mapping[str, Any],
    decision_score: Mapping[str, Any],
    episode_score: Mapping[str, Any],
    checkpoint_completion: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    identity_out = _validate_base_identity(config, identity)
    implementation = _validate_implementation_identity(identity.get("implementation_identity"))
    prompt_receipt = implementation["prompt"]

    freeze, registry_receipt, exposure_receipt = _validate_freeze_identity(
        identity.get("freeze_and_freshness"),
        config=config,
        implementation=implementation,
        source_commit=str(identity_out["source_commit"]),
        checkpoint_completion=checkpoint_completion,
    )

    decision_execution = decision_score.get("execution_identity")
    episode_execution = episode_score.get("execution_identity")
    if not isinstance(decision_execution, Mapping) or decision_execution != episode_execution:
        raise ContractError("decision and episode score execution identities differ")
    required_execution = {
        "checkpoint_registry_sha256": registry_receipt["sha256"],
        "registry_scientific_sha256": freeze["registry_scientific_sha256"],
        "checkpoint_grid_sha256": freeze["checkpoint_grid_sha256"],
        "confirmation_opened_at_utc": freeze["confirmation_opened_at_utc"],
        "confirmation_exposure_receipt_sha256": exposure_receipt["sha256"],
        "confirmation_data_sha256": freeze["confirmation_data_sha256"],
        "prompt_sha256": prompt_receipt["sha256"],
        "implementation_identity_sha256": implementation["aggregate_sha256"],
    }
    if any(decision_execution.get(key) != value for key, value in required_execution.items()):
        raise ContractError("score execution identity differs from report freeze identity")
    if decision_execution.get("checkpoint_cells_observed") != int(
        config["training"]["checkpoint_count"]
    ):
        raise ContractError("score execution identity does not cover the 21-cell grid")
    for field in (
        "decision_latent_manifest_sha256",
        "episode_online_encoder_identity_sha256",
    ):
        if not _is_sha256(decision_execution.get(field)):
            raise ContractError(f"score execution identity lacks {field}")
    model_bindings = _validate_model_bindings(
        config,
        identity.get("model_bindings"),
        decision_execution,
        checkpoint_completion,
    )
    identity_out["implementation_identity"] = implementation
    return identity_out, model_bindings, dict(freeze)


def _validate_early_identity(
    config: Mapping[str, Any],
    identity: Mapping[str, Any],
    checkpoint_completion: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Retain available identity without pretending an interrupted freeze completed."""

    identity_out = _validate_base_identity(config, identity)
    implementation_raw = identity.get("implementation_identity")
    if isinstance(implementation_raw, Mapping) and {
        "prompt",
        "implementation_files",
        "aggregate_sha256",
    } <= set(implementation_raw):
        implementation = _validate_implementation_identity(implementation_raw)
    else:
        implementation = _unavailable_identity(implementation_raw, label="implementation identity")
    model_bindings = identity.get("model_bindings")
    if not isinstance(model_bindings, Mapping) or not model_bindings:
        raise ContractError("early-invalid report must retain model-binding status")
    if model_bindings.get("status") in {"NOT_AVAILABLE", "INVALID"}:
        model_bindings_out = _unavailable_identity(model_bindings, label="model bindings")
    else:
        model_bindings_out = _validate_model_bindings(
            config, model_bindings, None, checkpoint_completion
        )
    freeze = identity.get("freeze_and_freshness")
    if not isinstance(freeze, Mapping) or not freeze:
        raise ContractError("early-invalid report must retain freeze/freshness status")
    if freeze.get("status") in {"NOT_AVAILABLE", "INVALID"}:
        freeze_out = _unavailable_identity(freeze, label="freeze/freshness")
    else:
        if not isinstance(implementation, Mapping) or implementation.get("status") in {
            "NOT_AVAILABLE",
            "INVALID",
        }:
            raise ContractError("a passing freeze requires a verified implementation identity")
        freeze_out, _, _ = _validate_freeze_identity(
            freeze,
            config=config,
            implementation=implementation,
            source_commit=str(identity_out["source_commit"]),
            checkpoint_completion=checkpoint_completion,
        )
    identity_out["implementation_identity"] = implementation
    return identity_out, model_bindings_out, freeze_out


def _validate_validity(
    config: Mapping[str, Any], validity: Mapping[str, Any]
) -> tuple[dict[str, Any], bool]:
    required_ids = tuple(config["reporting"]["required_validity_check_ids"])
    checks = validity.get("checks")
    if not isinstance(checks, list):
        raise ContractError("validity checks must be a list")
    by_id: dict[str, dict[str, Any]] = {}
    for row in checks:
        if not isinstance(row, Mapping):
            raise ContractError("validity check row is malformed")
        check_id = str(row.get("check_id", ""))
        if not check_id or check_id in by_id or row.get("status") not in _VALIDITY_STATUSES:
            raise ContractError("validity check identity/status is missing or duplicated")
        if "expected" not in row or "observed" not in row:
            raise ContractError(f"validity check lacks expected/observed: {check_id}")
        _verified_receipt(row.get("evidence"), label=f"validity check {check_id} evidence")
        _required_text(row, "consequence", label=f"validity check {check_id}")
        by_id[check_id] = dict(row)
    if set(by_id) != set(required_ids) or len(by_id) != len(required_ids):
        raise ContractError("validity check IDs differ from the registered set")

    split_rows = validity.get("split_denominators")
    if not isinstance(split_rows, list):
        raise ContractError("split denominators must be a list")
    denominators: dict[str, dict[str, Any]] = {}
    for row in split_rows:
        if not isinstance(row, Mapping):
            raise ContractError("split denominator row is malformed")
        split = str(row.get("split", ""))
        if split in denominators or split not in config["design"]["splits"]:
            raise ContractError("split denominator identity is missing or duplicated")
        roots = int(config["design"]["splits"][split]["roots"])
        expected = {
            "roots": roots,
            "decisions": roots * int(config["design"]["decisions_per_root"]),
            "episodes": roots * int(config["design"]["episode_panel"]["scenarios_per_root"]),
        }
        observed = row.get("observed")
        if row.get("expected") != expected or not isinstance(observed, Mapping):
            raise ContractError(f"split denominator expected shape differs: {split}")
        if set(observed) != set(expected) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in observed.values()
        ):
            raise ContractError(f"split denominator observed shape differs: {split}")
        expected_status = "PASS" if dict(observed) == expected else "FAIL"
        if row.get("status") != expected_status:
            raise ContractError(f"split denominator status disagrees with counts: {split}")
        _verified_receipt(row.get("evidence"), label=f"split {split} denominator evidence")
        denominators[split] = dict(row)
    if set(denominators) != set(config["design"]["splits"]):
        raise ContractError("report requires exact denominators for all four splits")

    statuses = [row["status"] for row in by_id.values()] + [
        row["status"] for row in denominators.values()
    ]
    derived = "FAIL" if "FAIL" in statuses else "UNKNOWN" if "UNKNOWN" in statuses else "PASS"
    if validity.get("status") != derived:
        raise ContractError("validity summary status disagrees with registered checks")
    return {
        "status": derived,
        "checks": [by_id[check_id] for check_id in required_ids],
        "split_denominators": [denominators[split] for split in config["design"]["splits"]],
    }, derived == "PASS"


def _validate_early_stop(config: Mapping[str, Any], value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("unavailable formal scores require validity.early_stop")
    stopped_at_stage = value.get("stopped_at_stage")
    reason = value.get("registered_stop_reason")
    detail = value.get("detail")
    missing = value.get("missing_registered_work")
    if not isinstance(stopped_at_stage, str) or not stopped_at_stage.strip():
        raise ContractError("early stop lacks stopped_at_stage")
    if reason not in config["stopping"]["valid_stop_reasons"]:
        raise ContractError("early stop reason is not registered")
    if not isinstance(detail, str) or not detail.strip():
        raise ContractError("early stop lacks factual detail")
    if (
        not isinstance(missing, list)
        or not missing
        or any(not isinstance(item, str) or not item.strip() for item in missing)
        or len(set(missing)) != len(missing)
    ):
        raise ContractError("early stop requires unique missing_registered_work entries")
    return {
        "stopped_at_stage": stopped_at_stage.strip(),
        "registered_stop_reason": str(reason),
        "detail": detail.strip(),
        "missing_registered_work": [item.strip() for item in missing],
        "unrun_work_interpretation": "NOT_MODEL_EVIDENCE",
    }


def _validate_checkpoint_completion(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    allow_subset: bool = False,
) -> list[dict[str, Any]]:
    expected_cells = {
        (recipe, int(seed)) for recipe in config["recipes"] for seed in config["training"]["seeds"]
    }
    if (not allow_subset and len(rows) != len(expected_cells)) or len(rows) > len(expected_cells):
        expectation = "a completed subset" if allow_subset else "exactly 21 rows"
        raise ContractError(f"checkpoint completion must contain {expectation}")
    observed: dict[tuple[str, int], dict[str, Any]] = {}
    qwen_initializations: dict[int, set[str]] = {}
    train_roots = int(config["design"]["splits"]["train"]["roots"])
    decisions = int(config["design"]["decisions_per_root"])
    c3_records = int(config["training"]["expected_rule_records_per_root"]["C3"])
    confirmation_roots = int(config["design"]["splits"]["confirmation"]["roots"])
    confirmation_decisions = confirmation_roots * decisions
    confirmation_episodes = confirmation_roots * int(
        config["design"]["episode_panel"]["scenarios_per_root"]
    )
    confirmation_episodes *= len(config["design"]["episode_panel"]["conditions"])
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise ContractError("checkpoint completion row is malformed")
        try:
            cell = (str(raw["recipe"]), int(raw["seed"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("checkpoint completion identity is malformed") from exc
        if cell in observed:
            raise ContractError("checkpoint completion grid contains a duplicate")
        recipe, seed = cell
        expected_records = train_roots * (
            decisions - c3_records if recipe == "qwen_c3_composition" else decisions
        )
        expected_episode_rows = confirmation_episodes if recipe == "qwen_full" else 0
        expected_family = config["recipes"].get(recipe, {}).get("family")
        common_complete = (
            raw.get("family") == expected_family
            and raw.get("train_roots") == train_roots
            and raw.get("train_records") == expected_records
            and raw.get("final_epoch") == int(config["training"]["epochs"])
            and raw.get("train_status") == "PASS"
        )
        if allow_subset:
            dev_status = raw.get("dev_status")
            decision_count = raw.get("confirmation_decisions")
            episode_count = raw.get("confirmation_episodes")
            partial_complete = (
                dev_status in ("PASS", "FAIL", "NOT_RUN")
                and decision_count in (0, confirmation_decisions)
                and episode_count in (0, expected_episode_rows)
                and (dev_status == "PASS" or (decision_count == 0 and episode_count == 0))
            )
        else:
            partial_complete = (
                raw.get("dev_status") == "PASS"
                and raw.get("confirmation_decisions") == confirmation_decisions
                and raw.get("confirmation_episodes") == expected_episode_rows
            )
        if not common_complete or not partial_complete:
            raise ContractError(f"checkpoint completion counts/status differ: {recipe}/{seed}")
        for field in (
            "initial_trainable_state_sha256",
            "checkpoint_sha256",
            "training_receipt_sha256",
        ):
            if not _is_sha256(raw.get(field)):
                raise ContractError(f"checkpoint completion lacks {field}: {recipe}/{seed}")
        for field in ("checkpoint_path", "training_receipt_path"):
            _required_text(raw, field, label=f"checkpoint completion {recipe}/{seed}")
        if allow_subset and (
            not Path(str(raw["checkpoint_path"])).is_file()
            or sha256_file(raw["checkpoint_path"]) != raw["checkpoint_sha256"]
            or not Path(str(raw["training_receipt_path"])).is_file()
            or sha256_file(raw["training_receipt_path"]) != raw["training_receipt_sha256"]
        ):
            raise ContractError(f"early checkpoint completion files differ: {recipe}/{seed}")
        if raw["family"] == "qwen":
            qwen_initializations.setdefault(seed, set()).add(
                str(raw["initial_trainable_state_sha256"])
            )
        observed[cell] = dict(raw)
    if not set(observed) <= expected_cells or (
        not allow_subset and set(observed) != expected_cells
    ):
        raise ContractError("checkpoint completion recipe/seed grid differs")
    expected_qwen_seeds = (
        set(config["training"]["seeds"])
        if not allow_subset
        else {seed for recipe, seed in observed if config["recipes"][recipe]["family"] == "qwen"}
    )
    if set(qwen_initializations) != expected_qwen_seeds or any(
        len(values) != 1 for values in qwen_initializations.values()
    ):
        raise ContractError("Qwen checkpoint rows do not share one initialization per seed")
    return [observed[cell] for cell in sorted(observed)]


def _validate_artifacts(
    config: Mapping[str, Any],
    artifacts: Sequence[Mapping[str, Any]],
    *,
    require_registered_roles: bool = True,
) -> list[dict[str, Any]]:
    required = set(config["reporting"]["required_artifact_roles"])
    by_role: dict[str, dict[str, Any]] = {}
    for raw in artifacts:
        if not isinstance(raw, Mapping):
            raise ContractError("artifact index row is malformed")
        role = str(raw.get("logical_role", ""))
        if not role or role in by_role:
            raise ContractError("artifact logical role is missing or duplicated")
        if (
            raw.get("present") is not True
            or not isinstance(raw.get("path"), str)
            or not raw["path"].strip()
            or isinstance(raw.get("bytes"), bool)
            or not isinstance(raw.get("bytes"), int)
            or raw["bytes"] < 0
            or not _is_sha256(raw.get("sha256"))
            or not isinstance(raw.get("producer"), str)
            or not raw["producer"].strip()
            or raw.get("verification_status") != "PASS"
        ):
            raise ContractError(f"artifact evidence is incomplete: {role}")
        path = Path(str(raw["path"]))
        if (
            not path.is_file()
            or path.stat().st_size != raw["bytes"]
            or sha256_file(path) != raw["sha256"]
        ):
            raise ContractError(f"artifact bytes differ from the report index: {role}")
        by_role[role] = dict(raw)
    if not by_role and require_registered_roles:
        raise ContractError("artifact index is empty")
    if require_registered_roles and not required <= set(by_role):
        raise ContractError("artifact index lacks one or more registered evidence roles")
    return [by_role[role] for role in sorted(by_role)]


def _bind_score_artifact(
    score_receipt: Mapping[str, Any], artifact_index: Sequence[Mapping[str, Any]]
) -> None:
    matches = [
        row for row in artifact_index if row.get("logical_role") == "canonical_score_payload"
    ]
    if len(matches) != 1:
        raise ContractError("artifact index lacks the unique canonical score payload")
    artifact = matches[0]
    if (
        Path(str(score_receipt["path"])).resolve() != Path(str(artifact["path"])).resolve()
        or score_receipt["sha256"] != artifact["sha256"]
    ):
        raise ContractError("report score input differs from the canonical score artifact")


def _bind_identity_artifacts(
    artifact_index: Sequence[Mapping[str, Any]],
    *,
    freeze: Mapping[str, Any],
    model_bindings: Mapping[str, Any],
) -> None:
    expected = {
        "checkpoint_registry": freeze.get("checkpoint_registry_receipt"),
        "latent_receipt": model_bindings.get("encoder", {}).get("decision_latent_cache_receipt"),
    }
    by_role = {str(row.get("logical_role")): row for row in artifact_index}
    for role, receipt in expected.items():
        artifact = by_role.get(role)
        if not isinstance(receipt, Mapping) or not isinstance(artifact, Mapping):
            raise ContractError(f"artifact index lacks its identity-bound {role}")
        if Path(str(artifact["path"])).resolve() != Path(
            str(receipt.get("path"))
        ).resolve() or artifact.get("sha256") != receipt.get("sha256"):
            raise ContractError(f"artifact index {role} differs from report identity")


def _unavailable_score(value: object, *, label: str, fallback_reason: str) -> dict[str, Any]:
    if value == {}:
        return {"status": "NOT_AVAILABLE", "reason": fallback_reason}
    if (
        not isinstance(value, Mapping)
        or set(value) != {"status", "reason"}
        or value.get("status") != "NOT_AVAILABLE"
        or not isinstance(value.get("reason"), str)
        or not value["reason"].strip()
    ):
        raise ContractError(f"early-invalid {label} must be empty or explicitly NOT_AVAILABLE")
    return dict(value)


def _scores_are_unavailable(decision_score: object, episode_score: object) -> bool:
    def unavailable(value: object) -> bool:
        return value == {} or (
            isinstance(value, Mapping) and value.get("status") == "NOT_AVAILABLE"
        )

    decision_unavailable = unavailable(decision_score)
    episode_unavailable = unavailable(episode_score)
    if decision_unavailable != episode_unavailable:
        raise ContractError("decision and episode scores cannot be only partially available")
    return decision_unavailable


def _contrast_from_source(
    criterion: Mapping[str, Any],
    decision_score: Mapping[str, Any],
    episode_score: Mapping[str, Any],
) -> Mapping[str, Any]:
    source = criterion["source"]
    container = decision_score if source["object"] == "decision_score" else episode_score
    kind = source["kind"]
    if kind == "primary_contrast":
        value = container.get("primary", {}).get(source["key"])
    elif kind == "recipe_contrast":
        matches = [
            row
            for row in container.get("recipe_contrasts", [])
            if isinstance(row, Mapping) and row.get("contrast_id") == source["contrast_id"]
        ]
        if len(matches) != 1:
            raise ContractError(f"score lacks unique contrast {source['contrast_id']}")
        value = matches[0].get("paired_root_bootstrap")
    elif kind == "specificity_contrast":
        value = container.get("specificity_contrast", {}).get(source["key"])
    elif kind == "paired_contrast":
        value = container.get(source["key"])
    else:
        raise ContractError(f"unsupported adjudication source kind: {kind}")
    if not isinstance(value, Mapping):
        raise ContractError(f"score lacks criterion source {criterion['criterion_id']}")
    return value


def _direction(
    contrast: Mapping[str, Any],
    *,
    criterion: Mapping[str, Any],
    ci_rules: Mapping[str, Any],
) -> dict[str, Any]:
    estimate = contrast.get("estimate")
    interval = contrast.get("ci95")
    if (
        isinstance(estimate, bool)
        or not isinstance(estimate, (int, float))
        or not math.isfinite(float(estimate))
        or not isinstance(interval, list)
        or len(interval) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in interval
        )
    ):
        raise ContractError(f"adjudication contrast is malformed: {criterion['criterion_id']}")
    lower, upper = float(interval[0]), float(interval[1])
    if lower > upper:
        raise ContractError("adjudication CI bounds are reversed")
    rule = ci_rules[criterion["ci_rule"]]
    if rule != {
        "pass": "ci95_lower_gt_0",
        "fail": "ci95_upper_lte_0",
        "otherwise": "INDETERMINATE",
    }:
        raise ContractError("unsupported registered CI rule")
    status = "PASS" if lower > 0.0 else "FAIL" if upper <= 0.0 else "INDETERMINATE"
    return {
        "criterion_id": criterion["criterion_id"],
        "role": criterion["role"],
        "status": status,
        "estimate": float(estimate),
        "ci95": [lower, upper],
        "roots": contrast.get("roots"),
        "replicates": contrast.get("replicates"),
        "bootstrap_seed": contrast.get("seed"),
        "source": dict(criterion["source"]),
        "decision_rule": dict(rule),
    }


def _priority_matches(
    when: Mapping[str, Any], statuses: Mapping[str, str], *, invalid_contract: bool
) -> bool:
    if "contract" in when:
        observed_contract = "INVALID" if invalid_contract else "VALID"
        if when["contract"] != observed_contract:
            return False
    if "all" in when and not all(
        statuses.get(criterion) == status for criterion, status in when["all"].items()
    ):
        return False
    return "any" not in when or any(
        statuses.get(criterion) == status for criterion, status in when["any"].items()
    )


def adjudicate_result_state(
    config: Mapping[str, Any],
    decision_score: Mapping[str, Any],
    episode_score: Mapping[str, Any],
    *,
    invalid_contract: bool,
) -> tuple[str, list[dict[str, Any]], int]:
    """Read the registered CI rules and return the first matching state."""

    adjudication = config["evaluation"]["adjudication"]
    trace = [
        _direction(
            _contrast_from_source(criterion, decision_score, episode_score),
            criterion=criterion,
            ci_rules=adjudication["ci_rules"],
        )
        for criterion in adjudication["criteria"]
    ]
    statuses = {row["criterion_id"]: row["status"] for row in trace}
    if set(statuses) != {str(row["criterion_id"]) for row in adjudication["criteria"]} or any(
        status not in _DIRECTION_STATUSES for status in statuses.values()
    ):
        raise ContractError("automatic adjudication trace is incomplete")
    for index, rule in enumerate(adjudication["state_priority"]):
        if _priority_matches(rule["when"], statuses, invalid_contract=invalid_contract):
            return str(rule["state"]), trace, index
    raise ContractError("no registered automatic result-state rule matched")


def _adjudicate_contract_invalid(config: Mapping[str, Any]) -> tuple[str, int]:
    """Use the same registered priority without inventing score effects for unrun work."""

    priority = config["evaluation"]["adjudication"]["state_priority"]
    for index, rule in enumerate(priority):
        if _priority_matches(rule["when"], {}, invalid_contract=True):
            state = str(rule["state"])
            if state != "CONTRACT_INVALID":
                raise ContractError(
                    "contract-invalid priority does not resolve to CONTRACT_INVALID"
                )
            return state, index
    raise ContractError("registered priority lacks a contract-invalid branch")


def _score_source_rows(
    value: object, *, label: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if not isinstance(value, Mapping) or set(value) != {"labels", "rows"}:
        raise ContractError(f"{label} score lacks exact source receipts")
    labels_receipt = _verified_receipt(value.get("labels"), label=f"{label} labels")
    row_receipts = value.get("rows")
    if not isinstance(row_receipts, list) or not row_receipts:
        raise ContractError(f"{label} score lacks source row receipts")
    verified_rows = [
        _verified_receipt(receipt, label=f"{label} rows {index}")
        for index, receipt in enumerate(row_receipts)
    ]
    paths = [Path(str(receipt["path"])).resolve() for receipt in verified_rows]
    if len(paths) != len(set(paths)):
        raise ContractError(f"{label} score repeats a source row file")
    labels = read_jsonl(labels_receipt["path"])
    rows = [row for path in paths for row in read_jsonl(path)]
    return labels, rows, str(Path(str(labels_receipt["path"])).resolve())


def _validate_score_reproduction(
    config: Mapping[str, Any],
    decision_score: Mapping[str, Any],
    episode_score: Mapping[str, Any],
    *,
    checkpoint_registry: str,
    confirmation_exposure_receipt: str,
) -> None:
    """Re-bind raw rows to the freeze, then re-run the deterministic scorers."""

    decision_labels, decision_rows, decision_labels_path = _score_source_rows(
        decision_score.get("source_receipts"), label="decision"
    )
    episode_labels, episode_rows, episode_labels_path = _score_source_rows(
        episode_score.get("source_receipts"), label="episode"
    )
    from .cli import _validate_evaluation_row_identities

    source_identity = _validate_evaluation_row_identities(
        decision_rows,
        episode_rows,
        split="confirmation",
        checkpoint_registry=checkpoint_registry,
        confirmation_exposure_receipt=confirmation_exposure_receipt,
        decision_labels_path=decision_labels_path,
        episode_labels_path=episode_labels_path,
        config=config,
        config_path=str(canonical_config_path()),
        verify_registry_files=False,
    )
    if source_identity != decision_score.get(
        "execution_identity"
    ) or source_identity != episode_score.get("execution_identity"):
        raise ContractError("canonical score raw inputs execution identity differs from its freeze")
    from .scoring import score_decisions, score_episodes

    reproduced_decision = score_decisions(
        decision_labels,
        decision_rows,
        config,
        split="confirmation",
    )
    reproduced_episode = score_episodes(
        episode_labels,
        episode_rows,
        config,
        split="confirmation",
    )
    observed_decision = {
        key: value
        for key, value in decision_score.items()
        if key not in {"execution_identity", "source_receipts"}
    }
    observed_episode = {
        key: value
        for key, value in episode_score.items()
        if key not in {"execution_identity", "source_receipts"}
    }
    if reproduced_decision != observed_decision or reproduced_episode != observed_episode:
        raise ContractError("canonical score is not reproducible from its bound raw inputs")


def _validate_scores(
    config: Mapping[str, Any],
    decision_score: Mapping[str, Any],
    episode_score: Mapping[str, Any],
) -> None:
    roots = int(config["design"]["splits"]["confirmation"]["roots"])
    expected_decisions = roots * int(config["design"]["decisions_per_root"])
    expected_decisions *= len(config["recipes"]) * len(config["training"]["seeds"])
    expected_episodes = roots * int(config["design"]["episode_panel"]["scenarios_per_root"])
    expected_episodes *= len(config["training"]["seeds"])
    expected_episodes *= len(config["design"]["episode_panel"]["conditions"])
    if (
        decision_score.get("protocol_id") != PROTOCOL_ID
        or decision_score.get("split") != "confirmation"
        or decision_score.get("registered_prediction_rows") != expected_decisions
        or decision_score.get("observed_prediction_rows") != expected_decisions
        or decision_score.get("label_roots") != roots
        or set(decision_score.get("recipes", {})) != set(config["recipes"])
    ):
        raise ContractError("decision score is incomplete or not confirmation-bound")
    if (
        episode_score.get("protocol_id") != PROTOCOL_ID
        or episode_score.get("split") != "confirmation"
        or episode_score.get("registered_rows") != expected_episodes
        or episode_score.get("observed_rows") != expected_episodes
        or episode_score.get("label_roots") != roots
        or set(episode_score.get("conditions", {}))
        != set(config["design"]["episode_panel"]["conditions"])
    ):
        raise ContractError("episode score is incomplete or not confirmation-bound")
    if decision_score.get("label_root_ids_sha256") != episode_score.get(
        "label_root_ids_sha256"
    ) or not _is_sha256(decision_score.get("label_root_ids_sha256")):
        raise ContractError("decision and episode scores do not bind the same roots")
    base_seed = int(config["design"]["randomization"]["bootstrap_seed"])
    seed_offsets = config["evaluation"]["bootstrap_seed_offsets"]
    replicates = int(config["evaluation"]["bootstrap_replicates"])
    for criterion in config["evaluation"]["adjudication"]["criteria"]:
        contrast = _contrast_from_source(criterion, decision_score, episode_score)
        criterion_id = str(criterion["criterion_id"])
        if (
            contrast.get("roots") != roots
            or contrast.get("replicates") != replicates
            or contrast.get("seed") != base_seed + int(seed_offsets[criterion_id])
        ):
            raise ContractError(f"registered root/bootstrap identity differs: {criterion_id}")
    trace_receipt = episode_score.get("trace_receipt")
    if (
        not isinstance(trace_receipt, Mapping)
        or trace_receipt.get("observed_rows") != expected_episodes
        or trace_receipt.get("invalid_trace_receipts") != 0
        or trace_receipt.get("gold_environment_rule_checked_by_independent_replay") is not True
    ):
        raise ContractError("episode score lacks a complete gold-physics trace receipt")


def _automatic_supported_claims(config: Mapping[str, Any], state: str) -> list[str]:
    policy = config["reporting"]["supported_claim_policy"][state]
    if policy == "none":
        return []
    if policy == "scope.highest_claim":
        return [str(config["scope"]["highest_claim"])]
    raise ContractError("unsupported automatic claim policy")


def build_canonical_result(
    *,
    config: Mapping[str, Any],
    identity: Mapping[str, Any],
    runtime: Mapping[str, Any],
    validity: Mapping[str, Any],
    checkpoint_completion: Sequence[Mapping[str, Any]],
    decision_score: Mapping[str, Any],
    episode_score: Mapping[str, Any],
    score_receipt: Mapping[str, Any],
    artifacts: Sequence[Mapping[str, Any]],
    operator_conclusion: str,
    operator_next_step: str,
) -> dict[str, Any]:
    """Build one canonical object; operator prose cannot alter state or claims."""

    if not isinstance(operator_conclusion, str) or not operator_conclusion.strip():
        raise ContractError("report requires non-empty operator conclusion prose")
    if not isinstance(operator_next_step, str) or not operator_next_step.strip():
        raise ContractError("report requires non-empty operator next-step prose")
    adaptations = _redact_runtime_environment(
        _ledger(runtime, "engineering_adaptations", "adaptation_id")
    )
    deviations = _redact_runtime_environment(
        _ledger(runtime, "protocol_deviations", "deviation_id")
    )
    incidents = _redact_runtime_environment(_ledger(runtime, "incidents", "incident_id"))
    verified_score_receipt = _verified_receipt(score_receipt, label="report score input")
    score_payload = read_json(verified_score_receipt["path"])
    if (
        not isinstance(score_payload, Mapping)
        or set(score_payload) != {"decision_score", "episode_score"}
        or score_payload["decision_score"] != decision_score
        or score_payload["episode_score"] != episode_score
    ):
        raise ContractError("report score objects differ from the consumed score file")
    validity_out, validity_pass = _validate_validity(config, validity)
    deviation_present = _has_deviation(deviations)
    protocol_check = next(
        row for row in validity_out["checks"] if row["check_id"] == "protocol_deviation_free"
    )
    if protocol_check["status"] != ("FAIL" if deviation_present else "PASS"):
        raise ContractError("protocol-deviation validity check disagrees with the ledger")
    invalid_contract = not validity_pass or deviation_present
    early_invalid = _scores_are_unavailable(decision_score, episode_score)
    if early_invalid:
        if not invalid_contract:
            raise ContractError("formal scores cannot be unavailable for a valid contract")
        early_stop = _validate_early_stop(config, validity.get("early_stop"))
        validity_out["early_stop"] = early_stop
        completion = _validate_checkpoint_completion(
            config, checkpoint_completion, allow_subset=True
        )
        identity_out, model_bindings, freeze = _validate_early_identity(
            config, identity, completion
        )
        artifact_index = _validate_artifacts(config, artifacts, require_registered_roles=False)
        _bind_score_artifact(verified_score_receipt, artifact_index)
        state, matched_priority = _adjudicate_contract_invalid(config)
        trace: list[dict[str, Any]] = []
        results = {
            "status": "NOT_AVAILABLE",
            "reason": "registered validity stop occurred before complete formal scoring",
            "decision_score": _unavailable_score(
                decision_score,
                label="decision score",
                fallback_reason=early_stop["detail"],
            ),
            "episode_score": _unavailable_score(
                episode_score,
                label="episode score",
                fallback_reason=early_stop["detail"],
            ),
            "missing_registered_work": early_stop["missing_registered_work"],
            "unrun_work_interpretation": "NOT_MODEL_EVIDENCE",
        }
    else:
        if validity.get("early_stop") is not None:
            raise ContractError("validity.early_stop is only for unavailable formal scores")
        _validate_scores(config, decision_score, episode_score)
        completion = _validate_checkpoint_completion(config, checkpoint_completion)
        identity_out, model_bindings, freeze = _validate_identity(
            config, identity, decision_score, episode_score, completion
        )
        _validate_score_reproduction(
            config,
            decision_score,
            episode_score,
            checkpoint_registry=str(freeze["checkpoint_registry_receipt"]["path"]),
            confirmation_exposure_receipt=str(freeze["confirmation_exposure_receipt"]["path"]),
        )
        artifact_index = _validate_artifacts(config, artifacts)
        _bind_score_artifact(verified_score_receipt, artifact_index)
        _bind_identity_artifacts(
            artifact_index,
            freeze=freeze,
            model_bindings=model_bindings,
        )
        state, trace, matched_priority = adjudicate_result_state(
            config, decision_score, episode_score, invalid_contract=invalid_contract
        )
        results = {
            "primary_mapping": _report_summary(decision_score["primary"]),
            "decision_recipes": _report_summary(decision_score["recipes"]),
            "recipe_contrasts": _report_summary(decision_score["recipe_contrasts"]),
            "specificity_contrast": _report_summary(decision_score["specificity_contrast"]),
            "response_episodes": _report_summary(episode_score),
            "composition_diagnostic": {
                "role": "DIAGNOSTIC",
                "blocks_qualification": False,
                "result": _report_summary(decision_score["composition_challenge"]),
            },
        }
    if state not in config["result_states"]:
        raise ContractError("automatic result state is not registered")
    result = {
        "schema_version": REPORT_SCHEMA,
        "execution_mode": "EARLY_INVALID" if early_invalid else "COMPLETE",
        "identity": identity_out,
        "environment": _redact_runtime_environment(
            {
                key: value
                for key, value in runtime.items()
                if key not in {"engineering_adaptations", "protocol_deviations", "incidents"}
            }
        ),
        "model_bindings": _report_summary(model_bindings),
        "freeze_and_freshness": _report_summary(freeze),
        "validity": validity_out,
        "checkpoint_completion": completion,
        "results": results,
        "adjudication": {
            "ci_rules": config["evaluation"]["adjudication"]["ci_rules"],
            "state_priority": config["evaluation"]["adjudication"]["state_priority"],
            "trace": trace,
            "score_criteria_status": "NOT_AVAILABLE" if early_invalid else "AVAILABLE",
            "matched_priority_index": matched_priority,
            "final_result_state": state,
            "overall_status": "INVALID" if invalid_contract else "VALID",
        },
        "ledgers": {
            "engineering_adaptations": adaptations,
            "protocol_deviations": deviations,
            "incidents": incidents,
        },
        "artifact_index": artifact_index,
        "claim_boundary": {
            "supported": _automatic_supported_claims(config, state),
            "not_supported": list(config["scope"]["excluded"]),
            "evidence_boundary": config["scope"]["highest_claim"],
            "policy": "generated_from_automatic_result_state",
        },
        "operator_prose": {
            "conclusion": {
                "value": operator_conclusion.strip(),
                "role": "operator_prose_not_used_for_adjudication",
            },
            "next_step": {
                "value": operator_next_step.strip(),
                "role": "operator_prose_not_used_for_adjudication",
            },
        },
    }
    _finite_json(result)
    return result


def _cell(value: Any) -> str:
    if isinstance(value, float):
        text = format(value, ".6g")
    elif isinstance(value, (Mapping, list, tuple)):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def _append_ledger(lines: list[str], title: str, rows: Sequence[Mapping[str, Any]]) -> None:
    lines.extend([f"### {title}", "", "| ID | record |", "|---|---|"])
    for row in rows:
        identity = next((value for key, value in row.items() if key.endswith("_id")), "UNKNOWN")
        lines.append(f"| {_cell(identity)} | {_cell(row)} |")
    lines.append("")


def render_report(result: Mapping[str, Any]) -> str:
    """Render every human section and the sole machine block from one object."""

    if result.get("schema_version") != REPORT_SCHEMA:
        raise ContractError("report object schema differs")
    identity = result["identity"]
    validity = result["validity"]
    results = result["results"]
    adjudication = result["adjudication"]
    early_invalid = result.get("execution_mode") == "EARLY_INVALID"
    checkpoint_title = (
        f"已完成 checkpoint 子集（{len(result.get('checkpoint_completion', []))}/21）"
        if early_invalid
        else "21-cell checkpoint grid"
    )
    lines = [
        "# Stage 2 服务器结果",
        "",
        "## 1. Run identity、模型与冻结",
        "",
        f"- Execution mode：`{_cell(result.get('execution_mode'))}`",
        f"- Protocol：`{_cell(identity.get('protocol_id'))}`",
        f"- Run ID：`{_cell(identity.get('run_id'))}`",
        f"- Source commit：`{_cell(identity.get('source_commit'))}`",
        f"- Config SHA-256：`{_cell(identity.get('config_sha256'))}`",
        f"- Protocol SHA-256：`{_cell(identity.get('protocol_sha256'))}`",
        (
            f"- Run interval：`{_cell(identity.get('run_started_at_utc'))}` → "
            f"`{_cell(identity.get('run_finished_at_utc'))}`"
        ),
        f"- Generated at：`{_cell(identity.get('generated_at_utc'))}`",
        f"- Implementation identity：{_cell(identity.get('implementation_identity'))}",
        f"- Model bindings：{_cell(result.get('model_bindings'))}",
        f"- Freeze/freshness：{_cell(result.get('freeze_and_freshness'))}",
        f"- Environment：{_cell(result.get('environment'))}",
        "",
        "## 2. Validity 与四 split 精确分母",
        "",
        f"Overall validity：`{_cell(validity.get('status'))}`",
        "",
        "| check ID | expected | observed | status | evidence | consequence |",
        "|---|---|---|---|---|---|",
    ]
    for row in validity.get("checks", []):
        lines.append(
            f"| {_cell(row.get('check_id'))} | {_cell(row.get('expected'))} | "
            f"{_cell(row.get('observed'))} | {_cell(row.get('status'))} | "
            f"{_cell(row.get('evidence'))} | {_cell(row.get('consequence'))} |"
        )
    lines.extend(
        [
            "",
            "| split | expected roots/decisions/episodes | observed | status | evidence |",
            "|---|---|---|---|---|",
        ]
    )
    for row in validity.get("split_denominators", []):
        lines.append(
            f"| {_cell(row.get('split'))} | {_cell(row.get('expected'))} | "
            f"{_cell(row.get('observed'))} | {_cell(row.get('status'))} | "
            f"{_cell(row.get('evidence'))} |"
        )

    lines.extend(
        [
            "",
            f"## 3. {checkpoint_title}",
            "",
            (
                "| recipe | seed | family | init SHA | train roots/records | epoch | checkpoint "
                "path / SHA | receipt path / SHA | train | dev | "
                "confirmation decisions/episodes |"
            ),
            "|---|---:|---|---|---|---:|---|---|---|---|---|",
        ]
    )
    for row in result.get("checkpoint_completion", []):
        lines.append(
            f"| {_cell(row.get('recipe'))} | {_cell(row.get('seed'))} | "
            f"{_cell(row.get('family'))} | {_cell(row.get('initial_trainable_state_sha256'))} | "
            f"{_cell(row.get('train_roots'))}/{_cell(row.get('train_records'))} | "
            f"{_cell(row.get('final_epoch'))} | {_cell(row.get('checkpoint_path'))} / "
            f"{_cell(row.get('checkpoint_sha256'))} | {_cell(row.get('training_receipt_path'))} / "
            f"{_cell(row.get('training_receipt_sha256'))} | {_cell(row.get('train_status'))} | "
            f"{_cell(row.get('dev_status'))} | {_cell(row.get('confirmation_decisions'))}/"
            f"{_cell(row.get('confirmation_episodes'))} |"
        )

    complete_lines = [] if early_invalid else lines
    primary = results.get("primary_mapping", {})
    contrast = primary.get("qwen_full_minus_qwen_rule_blind", {})
    complete_lines.extend(
        [
            "",
            "## 4. Primary、直接面板与控制",
            "",
            (
                "| qwen_full | qwen_rule_blind | paired contrast | 95% CI | roots | "
                "bootstrap replicates/seed |"
            ),
            "|---:|---:|---:|---|---:|---|",
            (
                f"| {_cell(primary.get('qwen_full'))} | "
                f"{_cell(primary.get('qwen_rule_blind'))} | "
                f"{_cell(contrast.get('estimate'))} | {_cell(contrast.get('ci95'))} | "
                f"{_cell(contrast.get('roots'))} | {_cell(contrast.get('replicates'))}/"
                f"{_cell(contrast.get('seed'))} |"
            ),
            "",
            "| recipe | optimal-set mass | missing/invalid | five-action confusion |",
            "|---|---:|---:|---|",
        ]
    )
    for recipe, payload in sorted(results.get("decision_recipes", {}).items()):
        complete_lines.append(
            f"| {_cell(recipe)} | {_cell(payload.get('optimal_action_probability_mass'))} | "
            f"{_cell(payload.get('missing_or_invalid_predictions'))} | "
            f"{_cell(payload.get('confusion'))} |"
        )
    complete_lines.extend(
        [
            "",
            "| recipe | panel | roots | joint exact | per seed | non-flip | root distribution |",
            "|---|---|---:|---:|---|---:|---|",
        ]
    )
    for recipe, payload in sorted(results.get("decision_recipes", {}).items()):
        for panel, panel_result in sorted(payload.get("panels", {}).items()):
            complete_lines.append(
                f"| {_cell(recipe)} | {_cell(panel)} | {_cell(panel_result.get('roots'))} | "
                f"{_cell(panel_result.get('root_macro_paired_rule_action_joint_exact'))} | "
                f"{_cell(panel_result.get('per_seed'))} | "
                f"{_cell(panel_result.get('root_macro_prediction_nonflip'))} | "
                f"{_cell(panel_result.get('root_distribution'))} |"
            )
    complete_lines.extend(
        [
            "",
            "| recipe contrast | estimate | 95% CI | roots | bootstrap replicates/seed |",
            "|---|---:|---|---:|---|",
        ]
    )
    for row in results.get("recipe_contrasts", []):
        payload = row.get("paired_root_bootstrap", {})
        complete_lines.append(
            f"| {_cell(row.get('contrast_id'))} | {_cell(payload.get('estimate'))} | "
            f"{_cell(payload.get('ci95'))} | {_cell(payload.get('roots'))} | "
            f"{_cell(payload.get('replicates'))}/{_cell(payload.get('seed'))} |"
        )
    complete_lines.extend(
        [
            "",
            f"Specificity contrast：{_cell(results.get('specificity_contrast'))}",
            "",
            (
                f"Composition：`DIAGNOSTIC / non-blocking`；"
                f"{_cell(results.get('composition_diagnostic', {}).get('result'))}"
            ),
            "",
            "## 5. Natural response episodes",
            "",
            (
                "| condition | success | mean capped actions | capped failure | regret | "
                "missing/invalid | per seed | failures | distribution |"
            ),
            "|---|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    episodes = results.get("response_episodes", {})
    for condition, payload in sorted(episodes.get("conditions", {}).items()):
        complete_lines.append(
            f"| {_cell(condition)} | {_cell(payload.get('success_rate'))} | "
            f"{_cell(payload.get('mean_capped_action_cost'))} | "
            f"{_cell(payload.get('capped_failure_rate'))} | "
            f"{_cell(payload.get('root_macro_action_regret'))} | "
            f"{_cell(payload.get('missing_or_invalid'))} | {_cell(payload.get('per_seed'))} | "
            f"{_cell(payload.get('failure_counts'))} | {_cell(payload.get('root_distribution'))} |"
        )
    complete_lines.extend(
        [
            "",
            (
                "Paired regret contrast："
                f"{_cell(episodes.get('paired_response_flipped_minus_correct_action_regret'))}"
            ),
            "",
            f"Trace receipt：{_cell(episodes.get('trace_receipt'))}",
        ]
    )
    if early_invalid:
        stop = validity.get("early_stop", {})
        lines.extend(
            [
                "",
                "## 4. 注册的提前失效停止",
                "",
                f"- Stopped at stage：`{_cell(stop.get('stopped_at_stage'))}`",
                f"- Registered stop reason：{_cell(stop.get('registered_stop_reason'))}",
                f"- Factual detail：{_cell(stop.get('detail'))}",
                f"- Missing registered work：{_cell(stop.get('missing_registered_work'))}",
                "- 未运行工作解释：`NOT_MODEL_EVIDENCE`；不得写成模型阴性结果。",
                "",
                "## 5. Formal scores",
                "",
                f"- Decision score：{_cell(results.get('decision_score'))}",
                f"- Episode score：{_cell(results.get('episode_score'))}",
            ]
        )
    lines.extend(
        [
            "",
            "## 6. Automatic adjudication",
            "",
            f"Score criteria：`{_cell(adjudication.get('score_criteria_status'))}`",
            "",
            "| criterion | role | estimate | 95% CI | status | source | rule |",
            "|---|---|---:|---|---|---|---|",
        ]
    )
    for row in adjudication.get("trace", []):
        lines.append(
            f"| {_cell(row.get('criterion_id'))} | {_cell(row.get('role'))} | "
            f"{_cell(row.get('estimate'))} | {_cell(row.get('ci95'))} | "
            f"{_cell(row.get('status'))} | {_cell(row.get('source'))} | "
            f"{_cell(row.get('decision_rule'))} |"
        )
    lines.extend(
        [
            "",
            f"- Matched priority index：`{_cell(adjudication.get('matched_priority_index'))}`",
            f"- Final result state：`{_cell(adjudication.get('final_result_state'))}`",
            f"- Overall status：`{_cell(adjudication.get('overall_status'))}`",
            "",
            "## 7. Runtime ledgers 与 artifact index",
            "",
        ]
    )
    _append_ledger(
        lines,
        "Engineering adaptations",
        result.get("ledgers", {}).get("engineering_adaptations", []),
    )
    _append_ledger(
        lines,
        "Protocol deviations",
        result.get("ledgers", {}).get("protocol_deviations", []),
    )
    _append_ledger(lines, "Incidents", result.get("ledgers", {}).get("incidents", []))
    lines.extend(
        [
            "| logical role | present | path | bytes | SHA-256 | producer | verification | note |",
            "|---|---|---|---:|---|---|---|---|",
        ]
    )
    for row in result.get("artifact_index", []):
        lines.append(
            f"| {_cell(row.get('logical_role'))} | {_cell(row.get('present'))} | "
            f"{_cell(row.get('path'))} | "
            f"{_cell(row.get('bytes'))} | {_cell(row.get('sha256'))} | "
            f"{_cell(row.get('producer'))} | {_cell(row.get('verification_status'))} | "
            f"{_cell(row.get('note', ''))} |"
        )
    claim = result.get("claim_boundary", {})
    prose = result.get("operator_prose", {})
    lines.extend(
        [
            "",
            "## 8. Claim boundary 与 operator prose",
            "",
            f"- 自动支持：{_cell(claim.get('supported'))}",
            f"- 明确不支持：{_cell(claim.get('not_supported'))}",
            f"- Evidence boundary：{_cell(claim.get('evidence_boundary'))}",
            f"- Operator conclusion（不参与判定）：{_cell(prose.get('conclusion'))}",
            f"- Operator next step（不参与判定）：{_cell(prose.get('next_step'))}",
            "",
            "## 9. 唯一机器可读结果块",
            "",
            "```canonical_result_json",
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(path: str | Path, result: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = render_report(result)
    if target.exists():
        if target.read_text(encoding="utf-8") != payload:
            raise ContractError("refusing to overwrite a changed formal report")
        return
    target.write_text(payload, encoding="utf-8")


__all__ = [
    "REPORT_SCHEMA",
    "adjudicate_result_state",
    "build_canonical_result",
    "render_report",
    "write_report",
]
