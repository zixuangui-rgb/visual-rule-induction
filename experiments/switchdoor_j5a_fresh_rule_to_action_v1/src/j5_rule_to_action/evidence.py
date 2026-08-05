from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, read_jsonl, unique_by
from .config import ALLOWED_STRUCTURED_PATHS, load_config


EXPECTED_OBSERVER_COUNTS = {
    "structured_observed_support": 3,
    "structured_predicted_query": 9,
}
ALLOWED_WARNINGS = {
    "agent_switch_relation_unresolved",
    "object_position_collision",
}
FORBIDDEN_KEY_FRAGMENTS = (
    "answer",
    "artifact",
    "condition",
    "gold",
    "label",
    "root_id",
    "rule_id",
    "sample_id",
    "target",
    "task",
)
FORBIDDEN_VALUES = {
    "C0",
    "C1",
    "C2",
    "C3",
    "same_color",
    "cross_color",
    "open_only",
    "toggle",
    *ALLOWED_STRUCTURED_PATHS,
}


def _cell(value: Any, *, label: str) -> None:
    if value is None:
        return
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(not 0 <= item < 7 for item in value)
    ):
        raise ContractError(f"invalid 7x7 cell: {label}")


def validate_observer_bundle(
    value: Mapping[str, Any], *, path_id: str
) -> dict[str, Any]:
    if path_id not in EXPECTED_OBSERVER_COUNTS:
        raise ContractError(f"unsupported structured evidence path: {path_id}")
    expected_count = EXPECTED_OBSERVER_COUNTS[path_id]
    if set(value) != {
        "schema_version",
        "source",
        "observer_count",
        "observer_records",
    }:
        raise ContractError("observer bundle fields differ")
    records = value.get("observer_records")
    if (
        value.get("schema_version") != 1
        or value.get("observer_count") != expected_count
        or not isinstance(records, list)
        or len(records) != expected_count
    ):
        raise ContractError("observer bundle count differs from selected J4C path")
    if not isinstance(value.get("source"), str) or not value["source"]:
        raise ContractError("observer bundle source must be a non-empty string")
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != {
            "record_id",
            "actions",
            "low_level_warnings",
            "scene",
            "trajectory",
        }:
            raise ContractError(f"observer record fields differ: {index}")
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id or record_id in seen:
            raise ContractError(f"observer record identity differs: {index}")
        seen.add(record_id)
        if record.get("actions") != ["interact", "interact"]:
            raise ContractError(f"observer action alignment differs: {index}")
        warnings = record.get("low_level_warnings")
        if (
            not isinstance(warnings, list)
            or any(not isinstance(item, str) for item in warnings)
            or not set(warnings).issubset(ALLOWED_WARNINGS)
        ):
            raise ContractError(f"observer warning contract differs: {index}")
        scene = record.get("scene")
        if not isinstance(scene, Mapping) or set(scene) != {
            "red_switch_cell",
            "blue_switch_cell",
            "red_door_cell",
            "blue_door_cell",
        }:
            raise ContractError(f"observer scene fields differ: {index}")
        for key, cell in scene.items():
            _cell(cell, label=f"record[{index}].scene.{key}")
        trajectory = record.get("trajectory")
        if not isinstance(trajectory, list) or len(trajectory) != 3:
            raise ContractError(f"observer trajectory length differs: {index}")
        for time_index, state in enumerate(trajectory):
            if (
                not isinstance(state, Mapping)
                or set(state) != {"t", "agent_cell", "doors"}
                or state.get("t") != time_index
            ):
                raise ContractError(
                    f"observer trajectory state differs: {index}/{time_index}"
                )
            _cell(
                state.get("agent_cell"),
                label=f"record[{index}].trajectory[{time_index}].agent_cell",
            )
            doors = state.get("doors")
            if (
                not isinstance(doors, Mapping)
                or set(doors) != {"red", "blue"}
                or any(item not in {"open", "closed", None} for item in doors.values())
            ):
                raise ContractError(
                    f"observer door state differs: {index}/{time_index}"
                )
    return copy.deepcopy(dict(value))


def anonymous_model_payload(bundle: Mapping[str, Any], *, path_id: str) -> dict[str, Any]:
    value = validate_observer_bundle(bundle, path_id=path_id)
    value["source"] = "anonymous_low_level_readings"
    for index, record in enumerate(value["observer_records"]):
        record["record_id"] = f"reading_{index:02d}"
    assert_model_payload_safe(value)
    return value


def assert_model_payload_safe(value: Any, *, path: str = "payload") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            if any(fragment in lowered for fragment in FORBIDDEN_KEY_FRAGMENTS):
                raise ContractError(f"model payload contains forbidden key: {path}.{key}")
            assert_model_payload_safe(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_model_payload_safe(child, path=f"{path}[{index}]")
    elif isinstance(value, str) and value in FORBIDDEN_VALUES:
        raise ContractError(f"model payload contains a forbidden answer value at {path}")


def load_evidence(
    input_path: str | Path,
    *,
    expected_samples: Mapping[str, Mapping[str, Any]],
    path_id: str,
    frontend_binding_id: str,
) -> dict[str, dict[str, Any]]:
    rows = unique_by(read_jsonl(input_path), "sample_id", label="evidence rows")
    if set(rows) != set(expected_samples):
        missing = len(set(expected_samples) - set(rows))
        extra = len(set(rows) - set(expected_samples))
        raise ContractError(
            f"evidence sample set differs: missing={missing}, extra={extra}"
        )
    result: dict[str, dict[str, Any]] = {}
    for sample_id, row in rows.items():
        if set(row) != {
            "schema_version",
            "sample_id",
            "path_id",
            "frontend_binding_id",
            "source_frame_sha256",
            "payload",
        }:
            raise ContractError(f"evidence row fields differ: {sample_id}")
        if row.get("schema_version") != 1 or row.get("path_id") != path_id:
            raise ContractError(f"evidence path identity differs: {sample_id}")
        if row.get("frontend_binding_id") != frontend_binding_id:
            raise ContractError(f"evidence front-end binding differs: {sample_id}")
        sample = expected_samples[sample_id]
        paths = sample.get("paths")
        direct = paths.get("direct_rgb_public_input") if isinstance(paths, Mapping) else None
        direct_payload = direct.get("payload") if isinstance(direct, Mapping) else None
        support = direct_payload.get("support_history") if isinstance(direct_payload, Mapping) else None
        query = direct_payload.get("query_context") if isinstance(direct_payload, Mapping) else None
        frames = support.get("frames") if isinstance(support, Mapping) else None
        current = query.get("current_frame") if isinstance(query, Mapping) else None
        if not isinstance(frames, list) or len(frames) != 3 or not isinstance(current, Mapping):
            raise ContractError(f"public source frames are incomplete: {sample_id}")
        expected_hashes = (
            [frame.get("png_sha256") for frame in frames]
            if path_id == "structured_observed_support"
            else [
                *[frame.get("png_sha256") for frame in frames],
                current.get("png_sha256"),
            ]
        )
        if row.get("source_frame_sha256") != expected_hashes:
            raise ContractError(
                f"structured evidence is not bound to the registered source frames: {sample_id}"
            )
        payload = row.get("payload")
        if not isinstance(payload, Mapping):
            raise ContractError(f"evidence payload must be an object: {sample_id}")
        result[sample_id] = anonymous_model_payload(payload, path_id=path_id)
    return result


def validate_evidence_file(
    input_path: str | Path,
    *,
    public_sample_path: str | Path,
    base: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(base)
    selected = config["j4c_selection"]["selected_structured_path"]
    if selected not in ALLOWED_STRUCTURED_PATHS:
        raise ContractError("J4C structured evidence path has not been frozen")
    samples = unique_by(
        read_jsonl(public_sample_path), "sample_id", label="public samples"
    )
    frontend = config["j4c_selection"].get("structured_frontend_binding")
    if not isinstance(frontend, Mapping) or not isinstance(
        frontend.get("binding_id"), str
    ):
        raise ContractError("J4C structured front-end binding has not been frozen")
    evidence = load_evidence(
        input_path,
        expected_samples=samples,
        path_id=str(selected),
        frontend_binding_id=str(frontend["binding_id"]),
    )
    warning_counts: Counter[str] = Counter()
    for bundle in evidence.values():
        for record in bundle["observer_records"]:
            warning_counts.update(record["low_level_warnings"])
    return {
        "selected_structured_path": selected,
        "frontend_binding_id": frontend["binding_id"],
        "sample_count": len(evidence),
        "observer_records_per_sample": EXPECTED_OBSERVER_COUNTS[str(selected)],
        "warning_counts": dict(sorted(warning_counts.items())),
        "valid": True,
    }
