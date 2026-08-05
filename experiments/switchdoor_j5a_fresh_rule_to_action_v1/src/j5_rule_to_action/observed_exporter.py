"""Export J5 structured-observed evidence with the frozen J4C front end.

Only the three public support frames H0/H1/H2 are observed.  The public,
rule-neutral Q0 frame identity is used solely to reproduce J4C's anonymized
probe-record ordering; Q0 pixels are never passed to the observer.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .common import (
    ContractError,
    read_json,
    read_jsonl,
    safe_resolve,
    sha256_file,
    write_jsonl,
)
from .config import PROTOCOL_ID, observed_frontend_spec_sha256, validate_config
from .evidence import assert_model_payload_safe, validate_observer_bundle
from .selection import EXPECTED_J4C_LABELS_SHA256
from .vjepa_observer import (
    FIELD_NAMES,
    PROBE_SEEDS,
    VISUAL_CONDITION_ID,
    VJEPAProbeObserver,
)


OBSERVED_PATH_ID = "structured_observed_support"
OBSERVED_SOURCE = "observed_support"
ANONYMOUS_SOURCE = "anonymous_low_level_readings"
_SHA256_CHARS = frozenset("0123456789abcdef")
FORMAL_J4C_SAMPLE_COUNT = 256
PARITY_RECEIPT_FIELDS = {
    "schema_version",
    "protocol_id",
    "path_id",
    "checked_samples",
    "exact_payload_matches",
    "formal_full_parity",
    "j4c_source_receipt_sha256",
    "j4c_aligned_samples_sha256",
    "frontend_binding_id",
    "frontend_spec_sha256",
    "source_j4c_report_sha256",
    "performance_gate",
    "valid",
}
J4C_SOURCE_RECEIPT_FIELDS = {
    "schema_version",
    "protocol_id",
    "build_stage",
    "candidate_data_role",
    "source_split",
    "counts",
    "selected_root_ids",
    "output_files_sha256",
    "source_files_sha256",
    "formal_model_bound",
    "formal_requests_built",
    "performance_gate",
}


class StateObserver(Protocol):
    """Minimal injectable observer interface used by the exporter."""

    def predict_with_metadata(self, image: Any) -> Mapping[str, Any]: ...


def create_verified_vjepa_observer(
    *,
    source_root: str | Path,
    checkpoint_path: str | Path,
    cache_dir: str | Path,
    probe_paths: Mapping[int, str | Path],
    expected_source_commit: str,
    expected_checkpoint_sha256: str,
    expected_probe_sha256: Mapping[int, str],
    device: str = "auto",
) -> VJEPAProbeObserver:
    """Build the faithful J4C observer and verify every frozen artifact.

    Paths and device are server choices.  Source/checkpoint/probe identities
    come from the frozen J4C front-end binding and are scientific inputs.
    """

    observer = VJEPAProbeObserver(
        source_root=source_root,
        checkpoint_path=checkpoint_path,
        cache_dir=cache_dir,
        probe_paths=probe_paths,
        expected_source_commit=expected_source_commit,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_probe_sha256=expected_probe_sha256,
        device=device,
    )
    observer.validate_artifacts()
    return observer


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(_SHA256_CHARS)
    )


def _assert_no_scorer_only(value: Any, *, location: str = "public_row") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if "scorer_only" in str(key).lower():
                raise ContractError(
                    f"scorer-only field reached exporter: {location}.{key}"
                )
            _assert_no_scorer_only(child, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_scorer_only(child, location=f"{location}[{index}]")


def _frame_descriptor(value: Any, *, t: int | None, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"frame descriptor must be an object: {label}")
    expected = {"frame_id", "image_path", "png_sha256"}
    if t is not None:
        expected.add("t")
    if set(value) != expected or (t is not None and value.get("t") != t):
        raise ContractError(f"frame descriptor fields differ: {label}")
    frame_id = value.get("frame_id")
    png_sha256 = value.get("png_sha256")
    image_path = value.get("image_path")
    if (
        not _is_sha256(frame_id)
        or png_sha256 != frame_id
        or not isinstance(image_path, str)
        or not image_path
    ):
        raise ContractError(f"frame identity differs: {label}")
    return dict(value)


def _direct_trace(row: Mapping[str, Any], *, strict_j5: bool) -> dict[str, Any]:
    _assert_no_scorer_only(row)
    if strict_j5 and set(row) != {"schema_version", "sample_id", "split", "paths"}:
        raise ContractError("J5 public sample fields differ")
    if row.get("schema_version") != 1:
        raise ContractError("public sample schema differs")
    sample_id = row.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id:
        raise ContractError("public sample_id is invalid")
    paths = row.get("paths")
    if not isinstance(paths, Mapping):
        raise ContractError(f"public paths are missing: {sample_id}")
    direct = paths.get("direct_rgb_public_input")
    payload = direct.get("payload") if isinstance(direct, Mapping) else None
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "support_history",
        "query_context",
    }:
        raise ContractError(f"direct RGB payload differs: {sample_id}")
    if payload.get("schema_version") != 1:
        raise ContractError(f"direct RGB schema differs: {sample_id}")
    support = payload.get("support_history")
    query = payload.get("query_context")
    if (
        not isinstance(support, Mapping)
        or set(support) != {"frames", "actions"}
        or support.get("actions") != ["interact", "interact"]
        or not isinstance(query, Mapping)
        or set(query) != {"current_frame", "actions"}
        or query.get("actions") != ["interact", "interact"]
    ):
        raise ContractError(f"public action history differs: {sample_id}")
    frames = support.get("frames")
    if not isinstance(frames, list) or len(frames) != 3:
        raise ContractError(f"support must contain H0/H1/H2: {sample_id}")
    support_frames = [
        _frame_descriptor(frame, t=index, label=f"{sample_id}.H{index}")
        for index, frame in enumerate(frames)
    ]
    q0 = _frame_descriptor(
        query.get("current_frame"), t=None, label=f"{sample_id}.Q0"
    )
    return {
        "sample_id": sample_id,
        "support_frames": support_frames,
        # The exporter deliberately retains no Q0 path.  Only this public,
        # answer-neutral identity is used for the legacy ordering algorithm.
        "q0_order_key": q0["frame_id"],
    }


def _validated_prediction(
    observer: StateObserver,
    image_path: Path,
    *,
    expected_png_sha256: str,
    label: str,
) -> dict[int, dict[str, int]]:
    if sha256_file(image_path) != expected_png_sha256:
        raise ContractError(f"source PNG SHA-256 differs: {label}")
    metadata = observer.predict_with_metadata(image_path)
    if not isinstance(metadata, Mapping):
        raise ContractError(f"observer metadata must be an object: {label}")
    if metadata.get("png_sha256") != expected_png_sha256:
        raise ContractError(f"observer reported the wrong PNG identity: {label}")
    if metadata.get("visual_condition_id") != VISUAL_CONDITION_ID:
        raise ContractError(f"observer visual condition differs: {label}")
    raw = metadata.get("predictions")
    if not isinstance(raw, Mapping):
        raise ContractError(f"observer predictions are missing: {label}")
    normalized: dict[int, dict[str, int]] = {}
    for raw_seed, raw_state in raw.items():
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"observer seed is invalid: {label}") from exc
        if seed in normalized or not isinstance(raw_state, Mapping):
            raise ContractError(f"observer prediction identity differs: {label}")
        if set(raw_state) != set(FIELD_NAMES):
            raise ContractError(f"observer state fields differ: {label}/{seed}")
        state: dict[str, int] = {}
        for field in FIELD_NAMES:
            value = raw_state[field]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ContractError(
                    f"observer state must be integer: {label}/{seed}/{field}"
                )
            if field.endswith("_state"):
                if value not in {0, 1}:
                    raise ContractError(
                        f"observer door state differs: {label}/{seed}/{field}"
                    )
            elif not 0 <= value < 49:
                raise ContractError(f"observer cell differs: {label}/{seed}/{field}")
            state[field] = value
        normalized[seed] = state
    if tuple(sorted(normalized)) != PROBE_SEEDS:
        raise ContractError(
            f"observer must return exactly the three frozen probes: {label}"
        )
    return normalized


def _cell(index: int) -> list[int]:
    return [index // 7, index % 7]


def _observer_record(
    sequence: Sequence[Mapping[str, int]], *, record_id: str
) -> dict[str, Any]:
    if len(sequence) != 3:
        raise ContractError("one observed record needs H0/H1/H2")
    h0 = sequence[0]
    positions = {
        field: h0[field]
        for field in (
            "red_switch_position",
            "blue_switch_position",
            "red_door_position",
            "blue_door_position",
        )
    }
    warnings: list[str] = []
    if len(set(positions.values())) != 4:
        warnings.append("object_position_collision")
    on_red = h0["agent_position"] == positions["red_switch_position"]
    on_blue = h0["agent_position"] == positions["blue_switch_position"]
    if on_red == on_blue:
        warnings.append("agent_switch_relation_unresolved")
    trajectory = [
        {
            "t": t,
            # INTERACT does not move the agent.  This deliberately reproduces
            # J4C: localize it at H0 and do not splice H1/H2 positions.
            "agent_cell": _cell(h0["agent_position"]),
            "doors": {
                "red": "open" if state["red_door_state"] == 1 else "closed",
                "blue": "open" if state["blue_door_state"] == 1 else "closed",
            },
        }
        for t, state in enumerate(sequence)
    ]
    return {
        "record_id": record_id,
        "actions": ["interact", "interact"],
        "low_level_warnings": sorted(warnings),
        "scene": {
            "red_switch_cell": _cell(positions["red_switch_position"]),
            "blue_switch_cell": _cell(positions["blue_switch_position"]),
            "red_door_cell": _cell(positions["red_door_position"]),
            "blue_door_cell": _cell(positions["blue_door_position"]),
        },
        "trajectory": trajectory,
    }


def build_observed_bundle(
    decoded_by_probe: Mapping[int, Sequence[Mapping[str, int]]],
    *,
    q0_order_key: str,
) -> dict[str, Any]:
    """Reproduce J4C ordering and anonymization for one sample."""

    if not _is_sha256(q0_order_key) or tuple(sorted(decoded_by_probe)) != PROBE_SEEDS:
        raise ContractError("observed bundle probe or Q0 identity differs")
    seeds = sorted(decoded_by_probe, key=str)
    digest = hashlib.sha256(
        f"{q0_order_key}|{OBSERVED_SOURCE}".encode("utf-8")
    ).digest()
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(seeds)
    bundle = {
        "schema_version": 1,
        "source": ANONYMOUS_SOURCE,
        "observer_count": 3,
        "observer_records": [
            _observer_record(decoded_by_probe[seed], record_id=f"reading_{index:02d}")
            for index, seed in enumerate(seeds)
        ],
    }
    validate_observer_bundle(bundle, path_id=OBSERVED_PATH_ID)
    assert_model_payload_safe(bundle)
    return bundle


def _observe_trace(
    trace: Mapping[str, Any],
    *,
    public_data_root: Path,
    observer: StateObserver,
) -> tuple[dict[str, Any], list[str]]:
    by_seed: dict[int, list[dict[str, int]]] = {seed: [] for seed in PROBE_SEEDS}
    source_hashes: list[str] = []
    for t, frame in enumerate(trace["support_frames"]):
        image_path = safe_resolve(public_data_root, frame["image_path"])
        if not image_path.is_file():
            raise ContractError(f"support PNG is missing: {trace['sample_id']}.H{t}")
        prediction = _validated_prediction(
            observer,
            image_path,
            expected_png_sha256=frame["png_sha256"],
            label=f"{trace['sample_id']}.H{t}",
        )
        source_hashes.append(frame["png_sha256"])
        for seed in PROBE_SEEDS:
            by_seed[seed].append(prediction[seed])
    return (
        build_observed_bundle(by_seed, q0_order_key=trace["q0_order_key"]),
        source_hashes,
    )


def export_observed_evidence(
    *,
    public_sample_path: str | Path,
    public_data_root: str | Path,
    output_path: str | Path,
    observer: StateObserver,
    frontend_binding_id: str,
) -> dict[str, Any]:
    """Export one three-record evidence row for every J5 public sample."""

    if not isinstance(frontend_binding_id, str) or not frontend_binding_id.strip():
        raise ContractError("frontend_binding_id must be non-empty")
    rows = read_jsonl(public_sample_path)
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    unique_support_hashes: set[str] = set()
    public_root = Path(public_data_root).resolve()
    for row in rows:
        trace = _direct_trace(row, strict_j5=True)
        sample_id = trace["sample_id"]
        if sample_id in seen:
            raise ContractError(f"duplicate public sample_id: {sample_id}")
        seen.add(sample_id)
        bundle, source_hashes = _observe_trace(
            trace, public_data_root=public_root, observer=observer
        )
        unique_support_hashes.update(source_hashes)
        output.append(
            {
                "schema_version": 1,
                "sample_id": sample_id,
                "path_id": OBSERVED_PATH_ID,
                "frontend_binding_id": frontend_binding_id,
                "source_frame_sha256": source_hashes,
                "payload": bundle,
            }
        )
    write_jsonl(output_path, output)
    return {
        "path_id": OBSERVED_PATH_ID,
        "frontend_binding_id": frontend_binding_id,
        "sample_count": len(output),
        "observer_records_per_sample": 3,
        "support_observations": 3 * len(output),
        "unique_support_pngs": len(unique_support_hashes),
        "q0_pixels_observed": 0,
    }


def check_j4c_parity(
    *,
    j4c_aligned_sample_path: str | Path,
    j4c_public_data_root: str | Path,
    observer: StateObserver,
    sample_ids: Sequence[str] | None = None,
    limit: int | None = None,
    expected_sample_count: int | None = None,
) -> dict[str, Any]:
    """Recompute selected J4C rows and require byte-semantic payload parity.

    This server-side check reads only J4C's public aligned samples and PNGs.
    It never reads labels or any ``scorer_only`` artifact.
    """

    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
    ):
        raise ContractError("parity limit must be a positive integer")
    if isinstance(sample_ids, (str, bytes)):
        raise ContractError("parity sample_ids must be a sequence of IDs")
    if sample_ids is not None and limit is not None:
        raise ContractError("choose either parity sample_ids or limit, not both")
    if expected_sample_count is not None:
        if (
            isinstance(expected_sample_count, bool)
            or not isinstance(expected_sample_count, int)
            or expected_sample_count <= 0
        ):
            raise ContractError("expected parity sample count must be positive")
        if sample_ids is not None or limit is not None:
            raise ContractError(
                "a full parity count cannot be combined with a subset selection"
            )
    requested = None if sample_ids is None else set(sample_ids)
    if requested is not None and (not requested or len(requested) != len(sample_ids)):
        raise ContractError("parity sample_ids must be unique and non-empty")
    rows = read_jsonl(j4c_aligned_sample_path)
    all_sample_ids: set[str] = set()
    for row in rows:
        sample_id = row.get("sample_id")
        if (
            not isinstance(sample_id, str)
            or not sample_id
            or sample_id in all_sample_ids
        ):
            raise ContractError("J4C parity sample IDs must be unique and non-empty")
        all_sample_ids.add(sample_id)
    if expected_sample_count is not None and len(rows) != expected_sample_count:
        raise ContractError(
            "J4C full parity denominator differs: "
            f"expected {expected_sample_count}, got {len(rows)}"
        )
    selected: list[Mapping[str, Any]] = []
    for row in rows:
        sample_id = row.get("sample_id")
        if requested is None or sample_id in requested:
            selected.append(row)
            if limit is not None and len(selected) >= limit:
                break
    if requested is not None:
        found = {row.get("sample_id") for row in selected}
        if found != requested:
            raise ContractError("requested J4C parity sample set is incomplete")
    if not selected:
        raise ContractError("no J4C rows selected for parity")
    public_root = Path(j4c_public_data_root).resolve()
    for row in selected:
        trace = _direct_trace(row, strict_j5=False)
        paths = row.get("paths")
        structured = (
            paths.get(OBSERVED_PATH_ID) if isinstance(paths, Mapping) else None
        )
        reference = (
            structured.get("payload") if isinstance(structured, Mapping) else None
        )
        if not isinstance(reference, Mapping):
            raise ContractError(
                f"J4C observed reference is missing: {trace['sample_id']}"
            )
        validate_observer_bundle(reference, path_id=OBSERVED_PATH_ID)
        generated, _ = _observe_trace(
            trace, public_data_root=public_root, observer=observer
        )
        if generated != reference:
            raise ContractError(f"J4C observed parity failed: {trace['sample_id']}")
    return {
        "path_id": OBSERVED_PATH_ID,
        "checked_samples": len(selected),
        "exact_payload_matches": len(selected),
        "valid": True,
    }


def validate_j4c_public_source(
    j4c_package: str | Path,
    *,
    expected_receipt_sha256: str,
) -> dict[str, Any]:
    """Bind parity to the exact public J4C dataset named by its source receipt.

    This deliberately does not open ``scorer_only/labels.jsonl``.  It checks
    the label identity recorded by J4C's source receipt while parity itself
    remains a public-data-only operation.
    """

    package = Path(j4c_package)
    receipt_path = package / "data/source_receipt.json"
    aligned_path = package / "data/public/aligned_samples.jsonl"
    frames_path = package / "data/public/frames.jsonl"
    if not all(path.is_file() for path in (receipt_path, aligned_path, frames_path)):
        raise ContractError("J4C public source package is incomplete")
    if not _is_sha256(expected_receipt_sha256) or sha256_file(
        receipt_path
    ) != expected_receipt_sha256:
        raise ContractError("J4C source receipt SHA-256 differs")
    receipt = read_json(receipt_path)
    if not isinstance(receipt, Mapping) or set(receipt) != J4C_SOURCE_RECEIPT_FIELDS:
        raise ContractError("J4C source receipt fields differ")
    counts = receipt.get("counts")
    output_hashes = receipt.get("output_files_sha256")
    root_ids = receipt.get("selected_root_ids")
    source_hashes = receipt.get("source_files_sha256")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id")
        != "switchdoor-j4c-evidence-path-comparison-v1"
        or receipt.get("build_stage") != "pre_result_preparation"
        or receipt.get("candidate_data_role")
        != "paired_diagnostic_pool_reused_from_j4a_not_a_new_confirmation_split"
        or receipt.get("source_split") != "upstream_confirmation_v3"
        or receipt.get("formal_model_bound") is not False
        or receipt.get("formal_requests_built") is not False
        or receipt.get("performance_gate") is not None
        or not isinstance(counts, Mapping)
        or counts.get("roots") != 64
        or counts.get("tasks") != FORMAL_J4C_SAMPLE_COUNT
        or counts.get("paths_per_task") != 4
        or counts.get("unique_images") != FORMAL_J4C_SAMPLE_COUNT
        or counts.get("rule_ids") != {key: 64 for key in ("C0", "C1", "C2", "C3")}
        or not isinstance(root_ids, list)
        or len(root_ids) != 64
        or any(not isinstance(item, str) or not item for item in root_ids)
        or len(set(root_ids)) != 64
        or not isinstance(output_hashes, Mapping)
        or set(output_hashes)
        != {
            "public/aligned_samples.jsonl",
            "public/frames.jsonl",
            "scorer_only/labels.jsonl",
        }
        or output_hashes.get("public/aligned_samples.jsonl")
        != sha256_file(aligned_path)
        or output_hashes.get("public/frames.jsonl") != sha256_file(frames_path)
        or output_hashes.get("scorer_only/labels.jsonl")
        != EXPECTED_J4C_LABELS_SHA256
        or not isinstance(source_hashes, Mapping)
        or not source_hashes
        or any(not _is_sha256(value) for value in source_hashes.values())
    ):
        raise ContractError("J4C public source receipt identity differs")
    return {
        "source_receipt_sha256": sha256_file(receipt_path),
        "aligned_samples_sha256": sha256_file(aligned_path),
        "aligned_sample_path": str(aligned_path.resolve()),
        "valid": True,
    }


def build_j4c_parity_receipt(
    *,
    parity_result: Mapping[str, Any],
    j4c_package: str | Path,
    config: Mapping[str, Any],
    formal_full_parity: bool,
) -> dict[str, Any]:
    """Bind a successful public J4C replay to the frozen observed front end."""

    validate_config(config, require_frozen=formal_full_parity)
    if (
        parity_result.get("path_id") != OBSERVED_PATH_ID
        or parity_result.get("valid") is not True
        or parity_result.get("checked_samples")
        != parity_result.get("exact_payload_matches")
    ):
        raise ContractError("cannot issue a receipt for an incomplete parity result")
    checked = parity_result.get("checked_samples")
    if isinstance(checked, bool) or not isinstance(checked, int) or checked <= 0:
        raise ContractError("parity receipt sample count is invalid")
    if formal_full_parity and checked != FORMAL_J4C_SAMPLE_COUNT:
        raise ContractError(
            f"formal J4C parity must cover exactly {FORMAL_J4C_SAMPLE_COUNT} samples"
        )
    selection = config["j4c_selection"]
    source = validate_j4c_public_source(
        j4c_package,
        expected_receipt_sha256=str(selection["source_data_receipt_sha256"]),
    )
    aligned_path = Path(source["aligned_sample_path"])
    aligned_rows = read_jsonl(aligned_path)
    aligned_ids = [row.get("sample_id") for row in aligned_rows]
    if any(not isinstance(item, str) or not item for item in aligned_ids) or len(
        set(aligned_ids)
    ) != len(aligned_ids):
        raise ContractError("J4C receipt source sample IDs differ")
    if formal_full_parity and len(aligned_rows) != checked:
        raise ContractError("formal parity receipt source denominator differs")
    if not formal_full_parity and checked > len(aligned_rows):
        raise ContractError("parity receipt checked more samples than its source")

    spec_sha256 = observed_frontend_spec_sha256(selection)
    if spec_sha256 is None:
        raise ContractError("observed front-end spec is absent")
    binding = selection.get("structured_frontend_binding")
    result_receipt = selection.get("source_result_receipt")
    binding_id = (
        binding.get("binding_id") if isinstance(binding, Mapping) else None
    )
    report_sha256 = (
        result_receipt.get("report_sha256")
        if isinstance(result_receipt, Mapping)
        else None
    )
    if formal_full_parity and (
        not isinstance(binding_id, str) or not _is_sha256(report_sha256)
    ):
        raise ContractError("formal J4C/front-end binding is incomplete")
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "path_id": OBSERVED_PATH_ID,
        "checked_samples": checked,
        "exact_payload_matches": checked,
        "formal_full_parity": formal_full_parity,
        "j4c_source_receipt_sha256": source["source_receipt_sha256"],
        "j4c_aligned_samples_sha256": source["aligned_samples_sha256"],
        "frontend_binding_id": binding_id,
        "frontend_spec_sha256": spec_sha256,
        "source_j4c_report_sha256": report_sha256,
        "performance_gate": None,
        "valid": True,
    }


def validate_formal_j4c_parity_receipt(
    receipt_path: str | Path,
    *,
    config: Mapping[str, Any],
    j4c_package: str | Path,
) -> dict[str, Any]:
    """Validate the machine receipt required before confirmation export."""

    validate_config(config, require_frozen=True)
    value = read_json(receipt_path)
    if not isinstance(value, Mapping) or set(value) != PARITY_RECEIPT_FIELDS:
        raise ContractError("formal J4C parity receipt fields differ")
    selection = config["j4c_selection"]
    frontend = selection["structured_frontend_binding"]
    result_receipt = selection["source_result_receipt"]
    source = validate_j4c_public_source(
        j4c_package,
        expected_receipt_sha256=str(selection["source_data_receipt_sha256"]),
    )
    aligned_path = Path(source["aligned_sample_path"])
    aligned_rows = read_jsonl(aligned_path)
    aligned_ids = [row.get("sample_id") for row in aligned_rows]
    if (
        len(aligned_rows) != FORMAL_J4C_SAMPLE_COUNT
        or any(not isinstance(item, str) or not item for item in aligned_ids)
        or len(set(aligned_ids)) != len(aligned_ids)
    ):
        raise ContractError("J4C aligned sample source differs during receipt check")
    if (
        value.get("schema_version") != 1
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("path_id") != OBSERVED_PATH_ID
        or value.get("checked_samples") != FORMAL_J4C_SAMPLE_COUNT
        or value.get("exact_payload_matches") != FORMAL_J4C_SAMPLE_COUNT
        or value.get("formal_full_parity") is not True
        or value.get("j4c_source_receipt_sha256")
        != source["source_receipt_sha256"]
        or value.get("j4c_aligned_samples_sha256")
        != source["aligned_samples_sha256"]
        or value.get("frontend_binding_id") != frontend["binding_id"]
        or value.get("frontend_spec_sha256") != frontend["spec_sha256"]
        or value.get("source_j4c_report_sha256")
        != result_receipt["report_sha256"]
        or value.get("performance_gate") is not None
        or value.get("valid") is not True
    ):
        raise ContractError("formal J4C parity receipt identity differs")
    return dict(value)
