"""Resumable, immutable two-stage experiment execution."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .audit import audit_prepared_dataset
from .backend import GenerationBackend
from .common import (
    atomic_write_json,
    canonical_json_text,
    read_json,
    read_jsonl,
    resolve_under,
    sha256_bytes,
    sha256_file,
    write_jsonl,
)
from .contracts import all_conditions, condition_by_id
from .dataset import _assert_schedule_balance, build_schedule
from .protocol import load_protocol, scientific_input_hashes
from .scoring import (
    confirmation_comparison,
    confirmation_condition_ids,
    descriptive_factorial_effects,
    prediction_rows_sha256,
    rank_condition_scores,
    score_condition,
    selection_diagnostics,
)


PREDICTION_SCHEMA = "switchdoor-state-raw-prediction-v1"
OPAQUE_REQUEST_ID = re.compile(r"^req_[0-9a-f]{20}$")


def _write_or_verify_json(path: Path, value: Any) -> None:
    if path.exists():
        existing = read_json(path)
        if existing != value:
            raise ValueError(f"existing immutable JSON artifact differs: {path}")
        return
    atomic_write_json(path, value)


def _write_or_verify_jsonl(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    materialized = [dict(row) for row in rows]
    if path.exists():
        if read_jsonl(path) != materialized:
            raise ValueError(f"existing immutable JSONL artifact differs: {path}")
        return
    write_jsonl(path, materialized)


def _prediction_record(
    *,
    scheduled: Mapping[str, Any],
    result: Any,
    runtime_fingerprint_sha256: str,
) -> dict[str, Any]:
    raw_text = result.raw_text
    if not isinstance(raw_text, str):
        raise ValueError("backend returned no raw text")
    backend_metadata = result.backend_metadata
    if (
        not isinstance(backend_metadata, Mapping)
        or backend_metadata.get("request_id") != scheduled["request_id"]
        or backend_metadata.get("runtime_fingerprint_sha256")
        != runtime_fingerprint_sha256
    ):
        raise ValueError("backend result runtime/request binding differs")
    return {
        "schema_version": PREDICTION_SCHEMA,
        "request_id": scheduled["request_id"],
        "split": scheduled["split"],
        "execution_index": scheduled["execution_index"],
        "scene_id": scheduled["scene_id"],
        "layout_id": scheduled["layout_id"],
        "condition_id": scheduled["condition_id"],
        "request_input_sha256": scheduled["request_input_sha256"],
        "raw_text": raw_text,
        "raw_output_sha256": sha256_bytes(raw_text.encode("utf-8")),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "telemetry": result.telemetry,
        "backend_metadata": dict(backend_metadata),
    }


def _validate_existing_prediction(
    row: Mapping[str, Any],
    *,
    scheduled: Mapping[str, Any],
    runtime_fingerprint_sha256: str,
) -> dict[str, Any]:
    expected = {
        "schema_version",
        "request_id",
        "split",
        "execution_index",
        "scene_id",
        "layout_id",
        "condition_id",
        "request_input_sha256",
        "raw_text",
        "raw_output_sha256",
        "prompt_tokens",
        "completion_tokens",
        "telemetry",
        "backend_metadata",
    }
    if set(row) != expected or row["schema_version"] != PREDICTION_SCHEMA:
        raise ValueError("existing raw prediction schema differs")
    for field in (
        "request_id",
        "split",
        "execution_index",
        "scene_id",
        "layout_id",
        "condition_id",
        "request_input_sha256",
    ):
        if row[field] != scheduled[field]:
            raise ValueError(f"existing prediction {field} differs")
    raw_text = row["raw_text"]
    if (
        not isinstance(raw_text, str)
        or row["raw_output_sha256"]
        != sha256_bytes(raw_text.encode("utf-8"))
    ):
        raise ValueError("existing prediction raw output integrity differs")
    backend_metadata = row["backend_metadata"]
    if (
        not isinstance(backend_metadata, Mapping)
        or backend_metadata.get("request_id") != scheduled["request_id"]
        or backend_metadata.get("runtime_fingerprint_sha256")
        != runtime_fingerprint_sha256
    ):
        raise ValueError("existing prediction runtime fingerprint differs")
    return dict(row)


def run_schedule(
    *,
    backend: GenerationBackend,
    prepared_root: Path,
    run_stage_root: Path,
    schedule_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Run only missing request IDs; never overwrite or retry a recorded output."""

    if not schedule_rows:
        raise ValueError("cannot run an empty schedule")
    raw_root = run_stage_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    environment = dict(backend.environment_report)
    runtime_fingerprint = environment.get("runtime_fingerprint_sha256")
    if (
        not isinstance(runtime_fingerprint, str)
        or not re.fullmatch(r"[0-9a-f]{64}", runtime_fingerprint)
    ):
        raise ValueError("backend lacks a valid runtime fingerprint")
    ordered = sorted(schedule_rows, key=lambda row: int(row["execution_index"]))
    if [row["execution_index"] for row in ordered] != list(range(len(ordered))):
        raise ValueError("schedule execution indices are not contiguous")
    expected_raw_names = {f"{row['request_id']}.json" for row in ordered}
    existing_raw_names = {
        path.name for path in raw_root.iterdir() if path.is_file()
    }
    unexpected_raw_names = sorted(existing_raw_names - expected_raw_names)
    if unexpected_raw_names:
        raise ValueError(
            "raw directory contains files outside the frozen schedule: "
            f"{unexpected_raw_names}"
        )
    predictions: list[dict[str, Any]] = []
    for scheduled in ordered:
        request_id = scheduled.get("request_id")
        if not isinstance(request_id, str) or not OPAQUE_REQUEST_ID.fullmatch(
            request_id
        ):
            raise ValueError("schedule request ID is not a safe opaque ID")
        raw_path = raw_root / f"{request_id}.json"
        if raw_path.exists():
            predictions.append(
                _validate_existing_prediction(
                    read_json(raw_path),
                    scheduled=scheduled,
                    runtime_fingerprint_sha256=runtime_fingerprint,
                )
            )
            continue
        image_path = resolve_under(
            prepared_root / "public",
            scheduled["image_path"],
            must_exist=True,
        )
        if sha256_file(image_path) != scheduled["image_png_sha256"]:
            raise ValueError("scheduled image hash differs immediately before call")
        prompt_path = (
            Path(__file__).resolve().parents[2]
            / "prompts"
            / f"{scheduled['prompt_id']}.txt"
        )
        if sha256_file(prompt_path) != scheduled["prompt_sha256"]:
            raise ValueError("scheduled prompt hash differs immediately before call")
        prompt_text = prompt_path.read_text(encoding="utf-8")
        result = backend.generate(
            request=scheduled,
            image_path=image_path,
            prompt_text=prompt_text,
        )
        record = _prediction_record(
            scheduled=scheduled,
            result=result,
            runtime_fingerprint_sha256=runtime_fingerprint,
        )
        atomic_write_json(raw_path, record)
        predictions.append(record)
    actual_raw_names = {path.name for path in raw_root.iterdir() if path.is_file()}
    if actual_raw_names != expected_raw_names:
        raise ValueError("raw directory does not exactly match the frozen schedule")
    compiled = run_stage_root / "predictions.jsonl"
    _write_or_verify_jsonl(compiled, predictions)
    return predictions


def _processor_manipulation_check(
    *,
    backend: GenerationBackend,
    prepared_root: Path,
) -> dict[str, Any]:
    public_rows = read_jsonl(prepared_root / "public" / "selection.jsonl")
    first = public_rows[0]
    images = {item["profile_id"]: item for item in first["images"]}
    prompt_path = Path(__file__).resolve().parents[2] / "prompts" / "legacy.txt"
    prompt_text = prompt_path.read_text(encoding="utf-8")
    rows: dict[str, Any] = {}
    for profile in ("r448__legacy", "r896__legacy"):
        image = images[profile]
        image_path = resolve_under(
            prepared_root / "public",
            image["path"],
            must_exist=True,
        )
        result = backend.generate(
            request={
                "request_id": f"warmup_{profile}",
                "scene_id": first["scene_id"],
                "layout_id": first["layout_id"],
                "condition_id": f"{profile}__legacy",
                "split": "warmup",
            },
            image_path=image_path,
            prompt_text=prompt_text,
        )
        template = result.backend_metadata.get("template")
        if not isinstance(template, Mapping):
            raise ValueError("warmup generation lacks serialized template evidence")
        rows[profile] = {
            "telemetry": result.telemetry,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "raw_text": result.raw_text,
            "raw_output_sha256": sha256_bytes(result.raw_text.encode("utf-8")),
            "template_metadata": dict(template),
            "runtime_fingerprint_sha256": result.backend_metadata.get(
                "runtime_fingerprint_sha256"
            ),
        }
    low = rows["r448__legacy"]["telemetry"]
    high = rows["r896__legacy"]["telemetry"]
    if (
        low["image_grid_thw"] == high["image_grid_thw"]
        or int(high["visual_token_count"]) <= int(low["visual_token_count"])
    ):
        raise ValueError(
            "resolution manipulation collapsed inside the processor; "
            "accuracy results would not test the registered resolution factor"
        )
    if (
        rows["r448__legacy"]["template_metadata"].get("thinking_enabled") is not False
        or rows["r896__legacy"]["template_metadata"].get("thinking_enabled") is not False
    ):
        raise ValueError("processor manipulation check did not prove thinking-off")
    return {
        "status": "PASS",
        "same_semantic_scene_id": first["scene_id"],
        "profiles": rows,
        "unscored_warmup_generation_count": 2,
        "visual_token_ratio_896_over_448": (
            high["visual_token_count"] / low["visual_token_count"]
        ),
        "score_threshold_used": False,
    }


def _score_stage(
    *,
    condition_ids: Sequence[str],
    schedule_rows: Sequence[Mapping[str, Any]],
    prediction_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        score_condition(
            condition_id=condition_id,
            schedule_rows=schedule_rows,
            prediction_rows=prediction_rows,
            label_rows=label_rows,
        )
        for condition_id in condition_ids
    ]


def _assert_resolution_telemetry(scores: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_resolution: dict[int, set[int]] = {}
    for score in scores:
        resolution = int(score["condition"]["resolution"])
        counts = {
            int(item)
            for item in score["processor_runtime"]["visual_token_counts"]
        }
        by_resolution.setdefault(resolution, set()).update(counts)
    if set(by_resolution) != {448, 896}:
        raise ValueError("selection scores lack both resolution levels")
    if by_resolution[448] & by_resolution[896]:
        raise ValueError("resolution levels share visual-token counts unexpectedly")
    if min(by_resolution[896]) <= max(by_resolution[448]):
        raise ValueError("896 processor token count is not larger than 448")
    return {
        str(resolution): sorted(values)
        for resolution, values in sorted(by_resolution.items())
    }


def _selection_attestation(
    *,
    protocol: Mapping[str, Any],
    prepared_root: Path,
    schedule_path: Path,
    prediction_path: Path,
    scores: Sequence[Mapping[str, Any]],
    ranking: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    confirmation_ids = confirmation_condition_ids(ranking)
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "dataset_manifest_sha256": sha256_file(
            prepared_root / "dataset_manifest.json"
        ),
        "artifact_manifest_sha256": sha256_file(
            prepared_root / "artifact_manifest.json"
        ),
        "selection_schedule_sha256": sha256_file(schedule_path),
        "selection_predictions_sha256": sha256_file(prediction_path),
        "selection_prediction_rows_canonical_sha256": prediction_rows_sha256(
            read_jsonl(prediction_path)
        ),
        "all_eight_conditions_completed": len(scores) == 8,
        "ranking": list(ranking),
        "selected_top2_condition_ids": [
            ranking[0]["condition_id"],
            ranking[1]["condition_id"],
        ],
        "confirmation_condition_ids": list(confirmation_ids),
        "baseline_condition_id": protocol["factors"]["baseline_condition_id"],
        "accuracy_gate_applied": False,
        "adaptive_prompt_or_renderer_change_allowed": False,
    }


def _verify_selection_attestation(
    *,
    attestation: Mapping[str, Any],
    protocol: Mapping[str, Any],
    prepared_root: Path,
    schedule_path: Path,
    prediction_path: Path,
) -> None:
    if (
        attestation["protocol_id"] != protocol["protocol_id"]
        or attestation["dataset_manifest_sha256"]
        != sha256_file(prepared_root / "dataset_manifest.json")
        or attestation["artifact_manifest_sha256"]
        != sha256_file(prepared_root / "artifact_manifest.json")
        or attestation["selection_schedule_sha256"] != sha256_file(schedule_path)
        or attestation["selection_predictions_sha256"]
        != sha256_file(prediction_path)
        or attestation["all_eight_conditions_completed"] is not True
        or attestation["accuracy_gate_applied"] is not False
        or attestation["adaptive_prompt_or_renderer_change_allowed"] is not False
    ):
        raise ValueError("selection attestation no longer binds current artifacts")


def _load_or_create_preflight(
    *,
    backend: GenerationBackend,
    prepared_root: Path,
    run_root: Path,
    protocol: Mapping[str, Any],
    data_audit: Mapping[str, Any],
) -> dict[str, Any]:
    path = run_root / "preflight.json"
    static = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "scientific_input_hashes": scientific_input_hashes(),
        "data_audit": dict(data_audit),
        "backend_environment": dict(backend.environment_report),
        "accuracy_gate_applied": False,
    }
    if path.exists():
        existing = read_json(path)
        manipulation = (
            existing.get("processor_manipulation")
            if isinstance(existing, Mapping)
            else None
        )
        profiles = (
            manipulation.get("profiles")
            if isinstance(manipulation, Mapping)
            else None
        )
        if (
            not isinstance(existing, Mapping)
            or set(existing) != set(static) | {"processor_manipulation"}
            or any(existing[key] != value for key, value in static.items())
        ):
            raise ValueError(
                "existing preflight does not match the current data/runtime"
            )
        fingerprint = static["backend_environment"].get(
            "runtime_fingerprint_sha256"
        )
        if (
            not isinstance(manipulation, Mapping)
            or manipulation.get("status") != "PASS"
            or manipulation.get("unscored_warmup_generation_count") != 2
            or manipulation.get("score_threshold_used") is not False
            or not isinstance(profiles, Mapping)
            or set(profiles) != {"r448__legacy", "r896__legacy"}
            or any(
                not isinstance(row, Mapping)
                or row.get("runtime_fingerprint_sha256") != fingerprint
                for row in profiles.values()
            )
        ):
            raise ValueError("existing preflight warmup evidence differs")
        return dict(existing)
    created = {
        **static,
        "processor_manipulation": _processor_manipulation_check(
            backend=backend,
            prepared_root=prepared_root,
        ),
    }
    atomic_write_json(path, created)
    return created


def execute_experiment(
    *,
    backend: GenerationBackend,
    prepared_root: Path,
    run_root: Path,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run under a non-blocking process lock; shared multi-worker roots are forbidden."""

    run = run_root.resolve()
    run.mkdir(parents=True, exist_ok=True)
    lock_path = run / ".exclusive-run.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "run root is already owned by another process; "
                "this reference executor is single-process only"
            ) from exc
        return _execute_experiment_body(
            backend=backend,
            prepared_root=prepared_root,
            run_root=run,
            protocol=protocol,
        )
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _execute_experiment_body(
    *,
    backend: GenerationBackend,
    prepared_root: Path,
    run_root: Path,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    active = dict(protocol or load_protocol())
    prepared = prepared_root.resolve(strict=True)
    run = run_root.resolve()
    run.mkdir(parents=True, exist_ok=True)

    data_audit = audit_prepared_dataset(prepared, protocol=active)
    preflight = _load_or_create_preflight(
        backend=backend,
        prepared_root=prepared,
        run_root=run,
        protocol=active,
        data_audit=data_audit,
    )

    selection_schedule_path = prepared / "schedules" / "selection.jsonl"
    selection_schedule = read_jsonl(selection_schedule_path)
    selection_predictions = run_schedule(
        backend=backend,
        prepared_root=prepared,
        run_stage_root=run / "selection",
        schedule_rows=selection_schedule,
    )
    selection_labels = read_jsonl(
        prepared / "private" / "selection_labels.jsonl"
    )
    selection_scores = _score_stage(
        condition_ids=[item.condition_id for item in all_conditions()],
        schedule_rows=selection_schedule,
        prediction_rows=selection_predictions,
        label_rows=selection_labels,
    )
    processor_tokens = _assert_resolution_telemetry(selection_scores)
    selection_ranking = rank_condition_scores(selection_scores)
    diagnostics = selection_diagnostics(
        selection_scores,
        selection_ranking,
        small_margin_cases=int(active["ranking"]["small_margin_cases"]),
    )
    selection_result = {
        "schema_version": 1,
        "protocol_id": active["protocol_id"],
        "scores": selection_scores,
        "ranking": selection_ranking,
        "selection_diagnostics": diagnostics,
        "factorial_effects": descriptive_factorial_effects(selection_scores),
        "processor_visual_token_counts_by_resolution": processor_tokens,
        "chance_reference": {
            "full_state_uniform": 1 / 12,
            "agent_uniform": 1 / 3,
            "red_door_uniform": 1 / 2,
            "blue_door_uniform": 1 / 2,
        },
        "accuracy_gate_applied": False,
    }
    _write_or_verify_json(run / "selection" / "scores.json", selection_result)
    attestation = _selection_attestation(
        protocol=active,
        prepared_root=prepared,
        schedule_path=selection_schedule_path,
        prediction_path=run / "selection" / "predictions.jsonl",
        scores=selection_scores,
        ranking=selection_ranking,
    )
    attestation_path = run / "selection" / "attestation.json"
    _write_or_verify_json(attestation_path, attestation)
    _verify_selection_attestation(
        attestation=read_json(attestation_path),
        protocol=active,
        prepared_root=prepared,
        schedule_path=selection_schedule_path,
        prediction_path=run / "selection" / "predictions.jsonl",
    )

    confirmation_public = read_jsonl(
        prepared / "public" / "confirmation.jsonl"
    )
    confirmation_ids = tuple(attestation["confirmation_condition_ids"])
    confirmation_conditions = [
        condition_by_id(condition_id) for condition_id in confirmation_ids
    ]
    confirmation_schedule = build_schedule(
        public_rows=confirmation_public,
        conditions=confirmation_conditions,
        protocol=active,
        split="confirmation",
    )
    _assert_schedule_balance(
        confirmation_schedule,
        scene_count=36,
        condition_count=len(confirmation_conditions),
    )
    confirmation_schedule_path = run / "confirmation" / "schedule.jsonl"
    _write_or_verify_jsonl(
        confirmation_schedule_path,
        confirmation_schedule,
    )
    confirmation_predictions = run_schedule(
        backend=backend,
        prepared_root=prepared,
        run_stage_root=run / "confirmation",
        schedule_rows=confirmation_schedule,
    )
    confirmation_labels = read_jsonl(
        prepared / "private" / "confirmation_labels.jsonl"
    )
    confirmation_scores = _score_stage(
        condition_ids=confirmation_ids,
        schedule_rows=confirmation_schedule,
        prediction_rows=confirmation_predictions,
        label_rows=confirmation_labels,
    )
    confirmation_result = {
        "schema_version": 1,
        "protocol_id": active["protocol_id"],
        "condition_ids": list(confirmation_ids),
        "scores": confirmation_scores,
        "comparison": confirmation_comparison(confirmation_scores),
        "selection_scores_not_pooled": True,
        "replacement_or_adaptive_rerun_allowed": False,
        "accuracy_gate_applied": False,
    }
    _write_or_verify_json(
        run / "confirmation" / "scores.json",
        confirmation_result,
    )

    summary = {
        "schema_version": 1,
        "protocol_id": active["protocol_id"],
        "dataset_id": data_audit["dataset_id"],
        "selection_scored_requests": len(selection_predictions),
        "confirmation_scored_requests": len(confirmation_predictions),
        "total_scored_requests": (
            len(selection_predictions) + len(confirmation_predictions)
        ),
        "selection_top2": attestation["selected_top2_condition_ids"],
        "confirmation_conditions": list(confirmation_ids),
        "selection_interpretation": diagnostics["selection_interpretation"],
        "confirmation_interpretation": confirmation_result["comparison"][
            "interpretation"
        ],
        "accuracy_gate_applied": False,
        "training_performed": False,
        "jepa_used": False,
    }
    _write_or_verify_json(run / "summary.json", summary)
    return {
        "summary": summary,
        "preflight": preflight,
        "selection": selection_result,
        "selection_attestation": attestation,
        "confirmation": confirmation_result,
    }
