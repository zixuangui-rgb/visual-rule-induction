"""Independent, fail-closed recomputation of the deterministic G0-G4 gates.

The attestation is never treated as a source of truth.  It merely declares
which immutable prediction files were scored and what the producer believes
the result was.  This module:

* regenerates and audits the complete formal scenario panel for G0/G1;
* audits the prepared release on disk for G2;
* validates every raw prediction record and recomputes G3/G4 with the frozen
  scorers; and
* requires every declared count/status to equal the recomputed value.

Model-lock identity is deliberately outside this module because it requires a
server-specific model cache.  ``cli._validate_gate_attestation`` remains
responsible for recomputing those lock hashes before calling this validator.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .artifacts import atomic_write_json
from .audits import audit_prepared_tree, audit_scenario_groups
from .generator import build_formal_groups
from .protocol import canonical_json_bytes, sha256_file
from .scoring import (
    ProbeEvaluator,
    score_perception_predictions,
    score_rule_predictions,
)


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PREDICTION_KEYS = {
    "schema_version",
    "condition",
    "seed",
    "raw_text",
    "request",
    "request_sha256",
    "completion_sha256",
    "generation",
}
_REQUEST_KEYS = {
    "request_id",
    "messages",
    "max_new_tokens",
    "do_sample",
    "num_beams",
    "seed",
}
_GENERATION_KEYS = {
    "prompt_tokens",
    "completion_tokens",
    "backend",
    "metadata",
}
_PERCEPTION_FIELDS = {
    "agent_pos",
    "red_switch_pos",
    "blue_switch_pos",
    "red_door_pos",
    "red_door_state",
    "blue_door_pos",
    "blue_door_state",
}
_MODEL_LOCK_FILES = {
    "lora_target_lock_sha256": "lora_target_lock.json",
    "processor_interface_lock_sha256": "processor_interface_lock.json",
    "model_asset_manifest_sha256": "model_asset_manifest.json",
}


@dataclass(frozen=True, slots=True)
class GateValidationResult:
    """Validated source files and authoritative recomputed gate metrics."""

    evidence_paths: dict[str, Path]
    recomputed_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_paths": {
                key: str(path) for key, path in sorted(self.evidence_paths.items())
            },
            "recomputed_report": self.recomputed_report,
        }


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json_value(text: str, *, label: str) -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_object_pairs,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid JSON in {label}") from exc


def _require_absolute_regular_file(path: Path, *, label: str) -> Path:
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute path")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be an absolute regular file, not a symlink")
    return path.resolve(strict=True)


def _require_prepared_root(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("prepared_root must be absolute")
    if path.is_symlink() or not path.is_dir():
        raise ValueError("prepared_root must be an existing non-symlink directory")
    return path.resolve(strict=True)


def _strict_read_json(path: Path, *, label: str) -> dict[str, Any]:
    resolved = _require_absolute_regular_file(path, label=label)
    try:
        text = resolved.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not UTF-8 JSON") from exc
    value = _strict_json_value(text, label=label)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one JSON object")
    return value


def _strict_read_jsonl(path: Path, *, label: str) -> list[dict[str, Any]]:
    resolved = _require_absolute_regular_file(path, label=label)
    try:
        lines = resolved.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not UTF-8 JSONL") from exc
    if not lines:
        raise ValueError(f"{label} must not be empty")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"{label}:{line_number} is blank")
        value = _strict_json_value(
            line,
            label=f"{label}:{line_number}",
        )
        if not isinstance(value, dict):
            raise ValueError(f"{label}:{line_number} must be a JSON object")
        rows.append(value)
    return rows


def _require_keys(
    value: object,
    expected: set[str],
    *,
    label: str,
) -> Mapping[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        actual = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise ValueError(
            f"{label} schema differs: expected={sorted(expected)}, actual={actual}"
        )
    return value


def _require_sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _evidence_path(
    record: object,
    *,
    label: str,
    expected_path: Path | None = None,
) -> Path:
    evidence = _require_keys(record, {"path", "sha256"}, label=f"{label} evidence")
    if not isinstance(evidence["path"], str):
        raise ValueError(f"{label} evidence path must be text")
    path = _require_absolute_regular_file(
        Path(evidence["path"]),
        label=f"{label} evidence",
    )
    expected_digest = _require_sha256(
        evidence["sha256"],
        label=f"{label} evidence sha256",
    )
    if sha256_file(path) != expected_digest:
        raise ValueError(f"{label} evidence hash mismatch")
    if expected_path is not None:
        fixed = _require_absolute_regular_file(
            expected_path,
            label=f"{label} fixed evidence",
        )
        if path != fixed:
            raise ValueError(
                f"{label} evidence path is not the frozen prepared-tree path"
            )
    return path


def _require_nonnegative_int_or_none(value: object, *, label: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer or null")


def _validate_prediction_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    id_field: str,
    expected_condition: str,
    expected_seed: int | None,
    protocol: Mapping[str, Any],
    label: str,
    allow_test_backend: bool = False,
) -> None:
    expected_keys = set(_PREDICTION_KEYS) | {id_field}
    identifiers: set[str] = set()
    for index, row in enumerate(rows, 1):
        record = _require_keys(
            row,
            expected_keys,
            label=f"{label} row {index}",
        )
        identifier = record[id_field]
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"{label} row {index} has an invalid {id_field}")
        if identifier in identifiers:
            raise ValueError(f"duplicate {label} {id_field}: {identifier}")
        identifiers.add(identifier)
        if record["schema_version"] != "switchdoor-prediction-v1":
            raise ValueError(f"{label} row {index} schema_version changed")
        if record["condition"] != expected_condition:
            raise ValueError(f"{label} prediction condition differs")
        if record["seed"] != expected_seed:
            raise ValueError(f"{label} prediction seed differs")
        raw_text = record["raw_text"]
        if not isinstance(raw_text, str):
            raise ValueError(f"{label} raw_text must be text")
        request = _require_keys(
            record["request"],
            _REQUEST_KEYS,
            label=f"{label} request",
        )
        if (
            not isinstance(request["request_id"], str)
            or not request["request_id"]
            or not isinstance(request["messages"], list)
            or not request["messages"]
            or request["max_new_tokens"]
            != int(protocol["decoding"]["max_new_tokens"])
            or request["do_sample"] is not False
            or request["num_beams"] != 1
            or request["seed"] != expected_seed
        ):
            raise ValueError(f"{label} request contract differs")
        expected_request_id = (
            f"{expected_condition}."
            f"{expected_seed if expected_seed is not None else 'frozen'}."
            f"{identifier}"
        )
        if request["request_id"] != expected_request_id:
            raise ValueError(f"{label} request_id differs from its prediction identity")
        request_sha256 = _require_sha256(
            record["request_sha256"],
            label=f"{label} request_sha256",
        )
        actual_request_sha256 = __import__("hashlib").sha256(
            canonical_json_bytes(request)
        ).hexdigest()
        if request_sha256 != actual_request_sha256:
            raise ValueError(f"{label} request hash mismatch")
        completion_sha256 = _require_sha256(
            record["completion_sha256"],
            label=f"{label} completion_sha256",
        )
        actual_completion_sha256 = __import__("hashlib").sha256(
            raw_text.encode("utf-8")
        ).hexdigest()
        if completion_sha256 != actual_completion_sha256:
            raise ValueError(f"{label} completion hash mismatch")
        generation = _require_keys(
            record["generation"],
            _GENERATION_KEYS,
            label=f"{label} generation",
        )
        _require_nonnegative_int_or_none(
            generation["prompt_tokens"],
            label=f"{label} prompt_tokens",
        )
        _require_nonnegative_int_or_none(
            generation["completion_tokens"],
            label=f"{label} completion_tokens",
        )
        if not isinstance(generation["backend"], str) or not generation["backend"]:
            raise ValueError(f"{label} backend must be non-empty text")
        metadata = generation["metadata"]
        if not isinstance(metadata, dict):
            raise ValueError(f"{label} metadata must be an object")
        if allow_test_backend and metadata.get("test_only") is True:
            continue
        audit = metadata.get("parameter_audit")
        if (
            generation["backend"] != "huggingface"
            or metadata.get("backend") != "huggingface"
            or metadata.get("formal_model") is not True
            or metadata.get("model_id") != protocol["model"]["model_id"]
            or metadata.get("revision") != protocol["model"]["revision"]
            or metadata.get("adapter_path") is not None
            or not isinstance(audit, dict)
            or audit.get("trainable_parameter_numel") != 0
            or audit.get("adapter_or_lora_parameter_tensor_count") != 0
        ):
            raise ValueError(
                f"{label} generation lacks exact clean Hugging Face base evidence"
            )


def _validate_dataset_binding(
    *,
    attestation: Mapping[str, Any],
    protocol: Mapping[str, Any],
    prepared_root: Path,
) -> None:
    if attestation["schema_version"] != 1:
        raise ValueError("G0-G4 attestation schema_version changed")
    if attestation["protocol_id"] != protocol["protocol_id"]:
        raise ValueError("G0-G4 attestation protocol_id mismatch")
    protocol_sha256 = _require_sha256(
        attestation["protocol_sha256"],
        label="attestation protocol_sha256",
    )
    dataset_manifest_path = prepared_root / "manifests" / "dataset_manifest.json"
    artifact_manifest_path = prepared_root / "manifests" / "artifact_manifest.json"
    dataset_manifest = _strict_read_json(
        dataset_manifest_path,
        label="prepared dataset manifest",
    )
    if dataset_manifest.get("protocol_id") != protocol["protocol_id"]:
        raise ValueError("prepared dataset protocol_id mismatch")
    if dataset_manifest.get("protocol_sha256") != protocol_sha256:
        raise ValueError("attestation protocol hash differs from prepared dataset")
    dataset_id = dataset_manifest.get("dataset_id")
    semantic_sha256 = dataset_manifest.get("semantic_sha256")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("prepared dataset_id is invalid")
    _require_sha256(semantic_sha256, label="prepared semantic_sha256")
    expected_dataset = {
        "dataset_id": dataset_id,
        "semantic_sha256": semantic_sha256,
        "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
        "artifact_manifest_sha256": sha256_file(artifact_manifest_path),
    }
    dataset = _require_keys(
        attestation["dataset"],
        set(expected_dataset),
        label="attestation dataset",
    )
    if dict(dataset) != expected_dataset:
        raise ValueError("attestation dataset binding differs from prepared data")
    model_locks = _require_keys(
        attestation["model_locks"],
        {
            "lora_target_lock_sha256",
            "processor_interface_lock_sha256",
            "model_asset_manifest_sha256",
        },
        label="attestation model_locks",
    )
    for key, digest in model_locks.items():
        _require_sha256(digest, label=f"attestation model_locks.{key}")


def _validate_prepared_tree_evidence(
    path: Path,
    *,
    recomputed: Mapping[str, Any],
) -> None:
    """Validate the historical G2 report without trusting it for the result.

    ``prepare_dataset`` records this report immediately before the final
    artifact-manifest refresh, so its historical ``artifact_count`` can be one
    lower than a fresh audit.  The live audit is authoritative; all other
    stable fields must agree.
    """

    recorded = _strict_read_json(path, label="G2 prepared-tree report")
    expected_keys = {
        "status",
        "public_episode_counts",
        "artifact_count",
        "public_private_boundary",
        "probe_novelty",
    }
    _require_keys(recorded, expected_keys, label="G2 prepared-tree report")
    if (
        recorded["status"] != "PASS"
        or recorded["public_episode_counts"] != recomputed["public_episode_counts"]
        or recorded["public_private_boundary"] != "PASS"
        or recorded["probe_novelty"] != recomputed["probe_novelty"]
        or isinstance(recorded["artifact_count"], bool)
        or not isinstance(recorded["artifact_count"], int)
        or recorded["artifact_count"] <= 0
    ):
        raise ValueError("G2 prepared-tree evidence content is inconsistent")


def _recompute_environment_and_tree(
    *,
    protocol: Mapping[str, Any],
    prepared: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    groups = build_formal_groups(protocol)
    generation_audit = audit_scenario_groups(
        groups,
        protocol,
        require_formal_counts=True,
    )
    generation_path = prepared / "audits" / "generation_report.json"
    recorded_generation = _strict_read_json(
        generation_path,
        label="G0/G1 generation report",
    )
    if recorded_generation != generation_audit:
        raise ValueError("G0/G1 generation evidence differs from live regeneration")
    expected_episodes = int(generation_audit["episodes"])
    expected_g1 = {
        "status": "PASS",
        "denominator": expected_episodes,
        "uniquely_identifiable": expected_episodes,
        "fraction": float(protocol["gates"]["G1"]["required_fraction"]),
    }
    prepared_tree_audit = audit_prepared_tree(
        prepared,
        protocol,
        require_formal_counts=True,
    )
    _validate_prepared_tree_evidence(
        prepared / "audits" / "prepared_tree_report.json",
        recomputed=prepared_tree_audit,
    )
    return generation_audit, expected_g1, prepared_tree_audit


def _recompute_g3(
    *,
    protocol: Mapping[str, Any],
    prepared: Path,
    predictions_path: Path,
    allow_test_backend: bool = False,
) -> dict[str, Any]:
    prediction_rows = _strict_read_jsonl(
        predictions_path,
        label="G3 predictions",
    )
    _validate_prediction_rows(
        prediction_rows,
        id_field="fixture_id",
        expected_condition="perception_calibration",
        expected_seed=None,
        protocol=protocol,
        label="G3",
        allow_test_backend=allow_test_backend,
    )
    label_rows = _strict_read_jsonl(
        prepared / "scorer_only" / "labels" / "perception.jsonl",
        label="G3 perception labels",
    )
    score = score_perception_predictions(
        prediction_rows=prediction_rows,
        label_rows=label_rows,
    )
    threshold = int(protocol["gates"]["G3"]["minimum_correct_per_field"])
    passed = (
        score.total == int(protocol["gates"]["G3"]["fixtures"])
        and set(score.field_correct) == _PERCEPTION_FIELDS
        and all(count >= threshold for count in score.field_correct.values())
    )
    report = score.to_dict()
    report["status"] = "PASS" if passed else "FAIL"
    if not passed:
        raise ValueError("G3 did not pass its frozen threshold")
    return report


def _recompute_g4_split(
    *,
    protocol: Mapping[str, Any],
    prepared: Path,
    split: str,
    total_key: str,
    minimum_key: str,
    predictions_path: Path,
    probe_evaluator: ProbeEvaluator | None,
    allow_test_backend: bool = False,
) -> dict[str, Any]:
    predictions = _strict_read_jsonl(
        predictions_path,
        label=f"G4 {split} predictions",
    )
    _validate_prediction_rows(
        predictions,
        id_field="episode_id",
        expected_condition="oracle_symbolic",
        expected_seed=None,
        protocol=protocol,
        label=f"G4 {split}",
        allow_test_backend=allow_test_backend,
    )
    labels = _strict_read_jsonl(
        prepared / "scorer_only" / "labels" / f"{split}.jsonl",
        label=f"G4 {split} labels",
    )
    scorer_rows = _strict_read_jsonl(
        prepared / "scorer_only" / "episodes" / f"{split}.jsonl",
        label=f"G4 {split} scorer rows",
    )
    score = score_rule_predictions(
        prediction_rows=predictions,
        label_rows=labels,
        scorer_rows=scorer_rows,
        expected_condition="oracle_symbolic",
        expected_seed=None,
        probe_evaluator=probe_evaluator,
    )
    passed = (
        score.total == int(protocol["gates"]["G4"][total_key])
        and score.exact_count >= int(protocol["gates"]["G4"][minimum_key])
    )
    report = score.to_dict(include_per_episode=False)
    report["status"] = "PASS" if passed else "FAIL"
    if not passed:
        raise ValueError(f"G4 {split} did not pass its frozen threshold")
    return report


def validate_and_recompute_gates(
    *,
    protocol: Mapping[str, Any],
    prepared_root: Path,
    attestation_path: Path,
    probe_evaluator: ProbeEvaluator | None = None,
    allow_test_backend: bool = False,
) -> GateValidationResult:
    """Validate a formal G0-G4 attestation by recomputing every gate.

    Args:
        protocol: The already release-lock-validated protocol mapping.
        prepared_root: Absolute path to the immutable formal prepared release.
        attestation_path: Absolute path to the producer's G0-G4 attestation.
        probe_evaluator: Optional private probe scorer passed through to the
            G4 rule scorer.  G4 itself does not depend on probe metrics, so
            callers should normally pass ``None``.

    Returns:
        Paths that must be included in release source records and an
        authoritative recomputed report.

    Raises:
        ValueError/FileNotFoundError whenever any schema, identity, count,
        status, hash, denominator, condition, seed, or gate threshold differs.
    """

    prepared = _require_prepared_root(prepared_root)
    attestation = _strict_read_json(
        attestation_path,
        label="G0-G4 attestation",
    )
    _require_keys(
        attestation,
        {
            "schema_version",
            "protocol_id",
            "protocol_sha256",
            "dataset",
            "model_locks",
            "gates",
        },
        label="G0-G4 attestation",
    )
    _validate_dataset_binding(
        attestation=attestation,
        protocol=protocol,
        prepared_root=prepared,
    )
    gates = _require_keys(
        attestation["gates"],
        {"G0", "G1", "G2", "G3", "G4"},
        label="G0-G4 gate set",
    )

    generation_path = prepared / "audits" / "generation_report.json"
    prepared_tree_path = prepared / "audits" / "prepared_tree_report.json"
    evidence: dict[str, Path] = {}

    g0 = _require_keys(
        gates["G0"],
        {"status", "evidence"},
        label="G0 attestation",
    )
    g1 = _require_keys(
        gates["G1"],
        {
            "status",
            "denominator",
            "uniquely_identifiable",
            "fraction",
            "evidence",
        },
        label="G1 attestation",
    )
    g2 = _require_keys(
        gates["G2"],
        {"status", "evidence"},
        label="G2 attestation",
    )
    evidence["g0"] = _evidence_path(
        g0["evidence"],
        label="G0",
        expected_path=generation_path,
    )
    evidence["g1"] = _evidence_path(
        g1["evidence"],
        label="G1",
        expected_path=generation_path,
    )
    evidence["g2"] = _evidence_path(
        g2["evidence"],
        label="G2",
        expected_path=prepared_tree_path,
    )

    generation_audit, expected_g1, prepared_tree_audit = (
        _recompute_environment_and_tree(
            protocol=protocol,
            prepared=prepared,
        )
    )
    if g0["status"] != "PASS":
        raise ValueError("G0 self-reported status differs from recomputation")
    if {key: g1[key] for key in expected_g1} != expected_g1:
        raise ValueError("G1 self-reported metrics differ from recomputation")
    if g2["status"] != "PASS":
        raise ValueError("G2 self-reported status differs from recomputation")

    g3 = _require_keys(
        gates["G3"],
        {"status", "denominator", "field_correct", "predictions"},
        label="G3 attestation",
    )
    g3_predictions_path = _evidence_path(
        g3["predictions"],
        label="G3 predictions",
    )
    evidence["g3_predictions"] = g3_predictions_path
    g3_report = _recompute_g3(
        protocol=protocol,
        prepared=prepared,
        predictions_path=g3_predictions_path,
        allow_test_backend=allow_test_backend,
    )
    declared_fields = _require_keys(
        g3["field_correct"],
        _PERCEPTION_FIELDS,
        label="G3 field_correct",
    )
    if (
        g3["status"] != g3_report["status"]
        or g3["denominator"] != g3_report["denominator"]
        or dict(declared_fields) != g3_report["field_correct"]
    ):
        raise ValueError("G3 self-reported metrics differ from recomputation")

    g4 = _require_keys(
        gates["G4"],
        {"status", "calibration", "dev"},
        label="G4 attestation",
    )
    g4_report: dict[str, Any] = {}
    for split, total_key, minimum_key in (
        ("calibration", "calibration_total", "calibration_min_exact"),
        ("dev", "dev_total", "dev_min_exact"),
    ):
        declared = _require_keys(
            g4[split],
            {"denominator", "exact_count", "predictions"},
            label=f"G4 {split}",
        )
        prediction_path = _evidence_path(
            declared["predictions"],
            label=f"G4 {split} predictions",
        )
        evidence[f"g4_{split}_predictions"] = prediction_path
        split_report = _recompute_g4_split(
            protocol=protocol,
            prepared=prepared,
            split=split,
            total_key=total_key,
            minimum_key=minimum_key,
            predictions_path=prediction_path,
            probe_evaluator=probe_evaluator,
            allow_test_backend=allow_test_backend,
        )
        if (
            declared["denominator"] != split_report["denominator"]
            or declared["exact_count"] != split_report["exact_count"]
        ):
            raise ValueError(
                f"G4 {split} self-reported metrics differ from recomputation"
            )
        g4_report[split] = split_report
    if g4["status"] != "PASS":
        raise ValueError("G4 self-reported status differs from recomputation")
    g4_report["status"] = "PASS"

    return GateValidationResult(
        evidence_paths=evidence,
        recomputed_report={
            "schema_version": 1,
            "status": "PASS",
            "G0": generation_audit,
            "G1": expected_g1,
            "G2": prepared_tree_audit,
            "G3": g3_report,
            "G4": g4_report,
        },
    )


def build_gate_attestation(
    *,
    protocol: Mapping[str, Any],
    prepared_root: Path,
    model_lock_dir: Path,
    g3_predictions_path: Path,
    g4_calibration_predictions_path: Path,
    g4_dev_predictions_path: Path,
    probe_evaluator: ProbeEvaluator | None = None,
    allow_test_backend: bool = False,
) -> dict[str, Any]:
    """Build the canonical freeze-compatible attestation from raw files.

    This API intentionally has no ``status``, ``count``, or ``fraction``
    arguments.  All such values are derived from live audits and frozen
    scorers.  The three model-lock hashes are likewise read from their actual
    files rather than accepted from a caller.
    """

    prepared = _require_prepared_root(prepared_root)
    if not model_lock_dir.is_absolute():
        raise ValueError("model_lock_dir must be absolute")
    if model_lock_dir.is_symlink() or not model_lock_dir.is_dir():
        raise ValueError("model_lock_dir must be an existing non-symlink directory")
    locks = model_lock_dir.resolve(strict=True)
    g3_path = _require_absolute_regular_file(
        g3_predictions_path,
        label="G3 predictions",
    )
    g4_calibration_path = _require_absolute_regular_file(
        g4_calibration_predictions_path,
        label="G4 calibration predictions",
    )
    g4_dev_path = _require_absolute_regular_file(
        g4_dev_predictions_path,
        label="G4 dev predictions",
    )

    generation_audit, g1_report, prepared_tree_audit = (
        _recompute_environment_and_tree(
            protocol=protocol,
            prepared=prepared,
        )
    )
    g3_report = _recompute_g3(
        protocol=protocol,
        prepared=prepared,
        predictions_path=g3_path,
        allow_test_backend=allow_test_backend,
    )
    g4_calibration_report = _recompute_g4_split(
        protocol=protocol,
        prepared=prepared,
        split="calibration",
        total_key="calibration_total",
        minimum_key="calibration_min_exact",
        predictions_path=g4_calibration_path,
        probe_evaluator=probe_evaluator,
        allow_test_backend=allow_test_backend,
    )
    g4_dev_report = _recompute_g4_split(
        protocol=protocol,
        prepared=prepared,
        split="dev",
        total_key="dev_total",
        minimum_key="dev_min_exact",
        predictions_path=g4_dev_path,
        probe_evaluator=probe_evaluator,
        allow_test_backend=allow_test_backend,
    )
    if (
        generation_audit["status"] != "PASS"
        or g1_report["status"] != "PASS"
        or prepared_tree_audit["status"] != "PASS"
    ):
        raise ValueError("deterministic G0-G2 recomputation did not pass")

    dataset_manifest_path = prepared / "manifests" / "dataset_manifest.json"
    artifact_manifest_path = prepared / "manifests" / "artifact_manifest.json"
    dataset_manifest = _strict_read_json(
        dataset_manifest_path,
        label="prepared dataset manifest",
    )
    dataset_id = dataset_manifest.get("dataset_id")
    semantic_sha256 = dataset_manifest.get("semantic_sha256")
    protocol_sha256 = dataset_manifest.get("protocol_sha256")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("prepared dataset_id is invalid")
    _require_sha256(semantic_sha256, label="prepared semantic_sha256")
    _require_sha256(protocol_sha256, label="prepared protocol_sha256")
    if dataset_manifest.get("protocol_id") != protocol["protocol_id"]:
        raise ValueError("prepared dataset protocol_id mismatch")

    model_locks: dict[str, str] = {}
    for key, filename in _MODEL_LOCK_FILES.items():
        path = _require_absolute_regular_file(
            locks / filename,
            label=f"model lock {filename}",
        )
        model_locks[key] = sha256_file(path)

    generation_path = _require_absolute_regular_file(
        prepared / "audits" / "generation_report.json",
        label="G0/G1 generation report",
    )
    prepared_tree_path = _require_absolute_regular_file(
        prepared / "audits" / "prepared_tree_report.json",
        label="G2 prepared-tree report",
    )

    def evidence(path: Path) -> dict[str, str]:
        return {"path": str(path), "sha256": sha256_file(path)}

    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "dataset": {
            "dataset_id": dataset_id,
            "semantic_sha256": semantic_sha256,
            "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
            "artifact_manifest_sha256": sha256_file(artifact_manifest_path),
        },
        "model_locks": model_locks,
        "gates": {
            "G0": {
                "status": "PASS",
                "evidence": evidence(generation_path),
            },
            "G1": {
                **g1_report,
                "evidence": evidence(generation_path),
            },
            "G2": {
                "status": "PASS",
                "evidence": evidence(prepared_tree_path),
            },
            "G3": {
                "status": "PASS",
                "denominator": g3_report["denominator"],
                "field_correct": g3_report["field_correct"],
                "predictions": evidence(g3_path),
            },
            "G4": {
                "status": "PASS",
                "calibration": {
                    "denominator": g4_calibration_report["denominator"],
                    "exact_count": g4_calibration_report["exact_count"],
                    "predictions": evidence(g4_calibration_path),
                },
                "dev": {
                    "denominator": g4_dev_report["denominator"],
                    "exact_count": g4_dev_report["exact_count"],
                    "predictions": evidence(g4_dev_path),
                },
            },
        },
    }


def write_gate_attestation(
    *,
    output_path: Path,
    protocol: Mapping[str, Any],
    prepared_root: Path,
    model_lock_dir: Path,
    g3_predictions_path: Path,
    g4_calibration_predictions_path: Path,
    g4_dev_predictions_path: Path,
    probe_evaluator: ProbeEvaluator | None = None,
    allow_test_backend: bool = False,
) -> GateValidationResult:
    """Atomically write a canonical attestation, then independently validate it."""

    if not output_path.is_absolute():
        raise ValueError("attestation output_path must be absolute")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite attestation: {output_path}")
    parent = output_path.parent
    if parent.is_symlink() or not parent.is_dir():
        raise ValueError("attestation output parent must be an existing directory")
    value = build_gate_attestation(
        protocol=protocol,
        prepared_root=prepared_root,
        model_lock_dir=model_lock_dir,
        g3_predictions_path=g3_predictions_path,
        g4_calibration_predictions_path=g4_calibration_predictions_path,
        g4_dev_predictions_path=g4_dev_predictions_path,
        probe_evaluator=probe_evaluator,
        allow_test_backend=allow_test_backend,
    )
    atomic_write_json(output_path, value)
    return validate_and_recompute_gates(
        protocol=protocol,
        prepared_root=prepared_root,
        attestation_path=output_path,
        probe_evaluator=probe_evaluator,
        allow_test_backend=allow_test_backend,
    )
