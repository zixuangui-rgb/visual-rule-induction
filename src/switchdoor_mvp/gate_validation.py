"""Independent, fail-closed recomputation of the deterministic G0-G4 gates.

The attestation is never treated as a source of truth.  It merely declares
which immutable prediction files were scored and what the producer believes
the result was.  This module:

* regenerates and audits the complete formal scenario panel for G0/G1;
* audits the prepared release on disk for G2;
* validates every raw prediction record and recomputes G3/G3T/G4 with the frozen
  scorers; and
* requires every declared count/status to equal the recomputed value.

Live model/cache identity remains outside this module because it requires the
server-specific checkpoint.  The formal validator does, however, require the
actual hash-bound ``processor_interface_lock.json`` and uses its live-tokenizer
completion-to-token-ID map to bind every successful score-driving answer.
``cli._validate_gate_attestation`` additionally recomputes all three model-lock
file hashes before calling this validator.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .artifacts import atomic_write_json
from .audits import audit_prepared_tree, audit_scenario_groups
from .contracts import (
    CANONICAL_RULE_COMPLETIONS,
    PERCEPTION_COMPLETIONS,
    PREDICTION_SCHEMA_VERSION,
    TEMPORAL_COMPLETIONS,
)
from .evaluation import (
    load_oracle_manifest,
    load_perception_manifest,
    load_temporal_manifest,
    requests_from_oracle_rows,
    requests_from_perception_rows,
    requests_from_temporal_rows,
)
from .generator import build_formal_groups
from .model_backend import GenerationRequest
from .protocol import canonical_json_bytes, sha256_file
from .scoring import (
    ProbeEvaluator,
    score_perception_predictions,
    score_rule_predictions,
    score_temporal_predictions,
)


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PREDICTION_KEYS = {
    "schema_version",
    "condition",
    "thinking_mode",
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
    "thinking_mode",
    "reasoning_max_new_tokens",
    "allowed_completions",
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
    "agent_on_switch",
    "red_door",
    "blue_door",
}
_TEMPORAL_FIELDS = {
    "agent_moved",
    "red_door_change",
    "blue_door_change",
}
_MODEL_LOCK_FILES = {
    "lora_target_lock_sha256": "lora_target_lock.json",
    "processor_interface_lock_sha256": "processor_interface_lock.json",
    "model_asset_manifest_sha256": "model_asset_manifest.json",
}
_MODEL_OUTPUT_FAILURE_REASONS = frozenset(
    {
        "reasoning_not_closed",
        "reasoning_budget_exhausted",
        "finite_answer_invalid",
    }
)
_MODEL_OUTPUT_FAILURE_CORE_KEYS = {
    "kind",
    "reason",
    "message",
    "raw_output_text",
    "raw_output_sha256",
    "scoreable_invalid",
    "retry_count",
    "thinking_mode",
    "request_runtime",
}
_REASONING_FAILURE_KEYS = {
    "reasoning_closed",
    "budget_exhausted",
    "reasoning_max_new_tokens",
    "reasoning_tokens_generated",
    "reasoning_text",
    "reasoning_token_ids",
    "reasoning_token_ids_sha256",
    "reasoning_sha256",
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


def _require_nonnegative_int(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _validate_reasoning_failure_fields(
    failure: Mapping[str, Any],
    *,
    expected_request: Mapping[str, Any],
    require_closed: bool,
    require_exhausted: bool,
    label: str,
) -> None:
    expected_budget = expected_request["reasoning_max_new_tokens"]
    if (
        isinstance(expected_budget, bool)
        or not isinstance(expected_budget, int)
        or expected_budget <= 0
        or failure["reasoning_max_new_tokens"] != expected_budget
        or failure["reasoning_closed"] is not require_closed
        or failure["budget_exhausted"] is not require_exhausted
    ):
        raise ValueError(f"{label} reasoning-state contract differs")
    generated = _require_nonnegative_int(
        failure["reasoning_tokens_generated"],
        label=f"{label} reasoning_tokens_generated",
    )
    if generated > expected_budget or (
        require_exhausted and generated != expected_budget
    ) or (
        not require_exhausted and not require_closed and generated >= expected_budget
    ) or (
        require_closed and generated <= 0
    ):
        raise ValueError(f"{label} reasoning token count differs")
    reasoning_text = failure["reasoning_text"]
    token_ids = failure["reasoning_token_ids"]
    if (
        not isinstance(reasoning_text, str)
        or not isinstance(token_ids, list)
        or len(token_ids) != generated
        or any(
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or token_id < 0
            for token_id in token_ids
        )
    ):
        raise ValueError(f"{label} reasoning evidence is malformed")
    reasoning_sha256 = _require_sha256(
        failure["reasoning_sha256"],
        label=f"{label} reasoning_sha256",
    )
    if reasoning_sha256 != hashlib.sha256(
        reasoning_text.encode("utf-8")
    ).hexdigest():
        raise ValueError(f"{label} reasoning hash mismatch")
    reasoning_token_ids_sha256 = _require_sha256(
        failure["reasoning_token_ids_sha256"],
        label=f"{label} reasoning_token_ids_sha256",
    )
    if reasoning_token_ids_sha256 != hashlib.sha256(
        canonical_json_bytes(token_ids)
    ).hexdigest():
        raise ValueError(f"{label} reasoning token-ID hash mismatch")


def _validate_scoreable_model_output_failure(
    failure_value: object,
    *,
    raw_text: str,
    prompt_tokens: object,
    completion_tokens: object,
    expected_request: Mapping[str, Any],
    expected_thinking_mode: str,
    protocol: Mapping[str, Any],
    label: str,
) -> None:
    """Accept only the narrow typed failure emitted by the formal backend.

    A model that uses its one frozen attempt but fails to close reasoning or
    produce a legal finite answer contributes one parse-invalid row to the
    fixed denominator.  Infrastructure/backend errors and forged diagnostics
    remain fatal evidence errors.
    """

    if protocol["decoding"]["retry_count"] != 0:
        raise ValueError(f"{label} scoreable failure requires zero retry")
    if not isinstance(failure_value, dict):
        raise ValueError(f"{label} model_output_failure must be an object")
    failure = failure_value
    reason = failure.get("reason")
    if reason not in _MODEL_OUTPUT_FAILURE_REASONS:
        raise ValueError(f"{label} model-output failure reason is not scoreable")

    expected_keys = set(_MODEL_OUTPUT_FAILURE_CORE_KEYS)
    if reason in {"reasoning_not_closed", "reasoning_budget_exhausted"}:
        expected_keys |= _REASONING_FAILURE_KEYS
    else:
        expected_keys.add("allowed_completion_count")
        if expected_thinking_mode == "on":
            expected_keys |= _REASONING_FAILURE_KEYS
        prefix_keys = {
            "finite_prefix_token_ids",
            "finite_prefix_tokens_generated",
        }
        present_prefix_keys = prefix_keys & set(failure)
        if present_prefix_keys and present_prefix_keys != prefix_keys:
            raise ValueError(f"{label} finite-prefix evidence is incomplete")
        expected_keys |= present_prefix_keys
    _require_keys(failure, expected_keys, label=f"{label} model_output_failure")

    if (
        failure["kind"] != "model_output_failure"
        or not isinstance(failure["message"], str)
        or not failure["message"]
        or failure["scoreable_invalid"] is not True
        or failure["retry_count"] != 0
        or failure["thinking_mode"] != expected_thinking_mode
        or raw_text != ""
    ):
        raise ValueError(f"{label} typed model-output failure contract differs")

    raw_output_text = failure["raw_output_text"]
    if not isinstance(raw_output_text, str):
        raise ValueError(f"{label} raw failed output must be text")
    raw_output_sha256 = _require_sha256(
        failure["raw_output_sha256"],
        label=f"{label} raw_output_sha256",
    )
    if raw_output_sha256 != hashlib.sha256(
        raw_output_text.encode("utf-8")
    ).hexdigest():
        raise ValueError(f"{label} raw failed-output hash mismatch")

    prompt_count = _require_nonnegative_int(
        prompt_tokens,
        label=f"{label} prompt_tokens",
    )
    completion_count = _require_nonnegative_int(
        completion_tokens,
        label=f"{label} completion_tokens",
    )
    if prompt_count <= 0:
        raise ValueError(f"{label} prompt_tokens must be positive")

    runtime = _require_keys(
        failure["request_runtime"],
        {
            "device",
            "latency_seconds",
            "peak_memory_allocated_bytes",
            "thinking_mode",
        },
        label=f"{label} failed request_runtime",
    )
    latency = runtime["latency_seconds"]
    if (
        not isinstance(runtime["device"], str)
        or not runtime["device"]
        or isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(float(latency))
        or latency < 0
        or runtime["thinking_mode"] != expected_thinking_mode
    ):
        raise ValueError(f"{label} failed request runtime is malformed")
    _require_nonnegative_int(
        runtime["peak_memory_allocated_bytes"],
        label=f"{label} failed peak_memory_allocated_bytes",
    )

    allowed = expected_request["allowed_completions"]
    if not isinstance(allowed, list) or not allowed:
        raise ValueError(f"{label} frozen finite output set is invalid")
    if reason in {"reasoning_not_closed", "reasoning_budget_exhausted"}:
        if (
            expected_thinking_mode != "on"
            or raw_output_text != ""
            or completion_count != 0
        ):
            raise ValueError(f"{label} reasoning failure output contract differs")
        _validate_reasoning_failure_fields(
            failure,
            expected_request=expected_request,
            require_closed=False,
            require_exhausted=(reason == "reasoning_budget_exhausted"),
            label=label,
        )
        return

    if raw_output_text in allowed:
        raise ValueError(f"{label} failed finite answer is actually canonical")
    if failure["allowed_completion_count"] != len(allowed):
        raise ValueError(f"{label} failed finite-output choice count differs")
    if expected_thinking_mode == "on":
        _validate_reasoning_failure_fields(
            failure,
            expected_request=expected_request,
            require_closed=True,
            require_exhausted=False,
            label=label,
        )
    if "finite_prefix_token_ids" in failure:
        prefix_ids = failure["finite_prefix_token_ids"]
        prefix_count = _require_nonnegative_int(
            failure["finite_prefix_tokens_generated"],
            label=f"{label} finite_prefix_tokens_generated",
        )
        if (
            not isinstance(prefix_ids, list)
            or len(prefix_ids) != prefix_count
            or prefix_count != completion_count
            or any(
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                for token_id in prefix_ids
            )
        ):
            raise ValueError(f"{label} finite-prefix token evidence differs")


def _load_formal_completion_token_locks(
    path: Path,
    *,
    protocol: Mapping[str, Any],
) -> dict[str, dict[str, tuple[int, ...]]]:
    """Read the actual Processor lock and validate every finite token mapping."""

    lock = _require_keys(
        _strict_read_json(path, label="processor interface lock"),
        {
            "schema_version",
            "protocol_id",
            "model_id",
            "revision",
            "interface",
            "interface_sha256",
        },
        label="processor interface lock",
    )
    if (
        lock["schema_version"] != 2
        or lock["protocol_id"] != protocol["protocol_id"]
        or lock["model_id"] != protocol["model"]["model_id"]
        or lock["revision"] != protocol["model"]["revision"]
    ):
        raise ValueError("processor interface lock identity differs")
    interface = lock["interface"]
    if not isinstance(interface, dict):
        raise ValueError("processor interface lock interface must be an object")
    interface_sha256 = _require_sha256(
        lock["interface_sha256"],
        label="processor interface lock interface_sha256",
    )
    if interface_sha256 != hashlib.sha256(
        canonical_json_bytes(interface)
    ).hexdigest():
        raise ValueError("processor interface lock interface hash mismatch")
    tokenizer = interface.get("tokenizer")
    eos_token_id = (
        tokenizer.get("eos_token_id") if isinstance(tokenizer, dict) else None
    )
    if (
        isinstance(eos_token_id, bool)
        or not isinstance(eos_token_id, int)
        or eos_token_id < 0
    ):
        raise ValueError("processor interface lock has no valid EOS token ID")
    finite = _require_keys(
        interface.get("finite_completions"),
        {"includes_eos", "tokenizer_source", "tasks"},
        label="processor finite completion lock",
    )
    if (
        finite["includes_eos"] is not True
        or finite["tokenizer_source"] != "live_processor_tokenizer"
    ):
        raise ValueError("processor finite completion token basis differs")
    task_records = _require_keys(
        finite["tasks"],
        {"rule_inference", "perception", "temporal"},
        label="processor finite completion tasks",
    )
    expected_by_task = {
        "rule_inference": CANONICAL_RULE_COMPLETIONS,
        "perception": PERCEPTION_COMPLETIONS,
        "temporal": TEMPORAL_COMPLETIONS,
    }
    normalized: dict[str, dict[str, tuple[int, ...]]] = {}
    for task, expected_completions in expected_by_task.items():
        record = _require_keys(
            task_records[task],
            {
                "choice_count",
                "completion_to_token_ids_including_eos",
                "completion_token_ids_sha256",
            },
            label=f"processor finite completion task {task}",
        )
        token_mapping = record["completion_to_token_ids_including_eos"]
        if (
            not isinstance(token_mapping, dict)
            or set(token_mapping) != set(expected_completions)
            or record["choice_count"] != len(expected_completions)
        ):
            raise ValueError(
                f"processor finite completion candidates differ for {task}"
            )
        token_mapping_sha256 = _require_sha256(
            record["completion_token_ids_sha256"],
            label=f"processor finite completion task {task} hash",
        )
        if token_mapping_sha256 != hashlib.sha256(
            canonical_json_bytes(token_mapping)
        ).hexdigest():
            raise ValueError(
                f"processor finite completion token hash differs for {task}"
            )
        task_mapping: dict[str, tuple[int, ...]] = {}
        for completion in expected_completions:
            token_ids = token_mapping[completion]
            if (
                not isinstance(token_ids, list)
                or not token_ids
                or any(
                    isinstance(token_id, bool)
                    or not isinstance(token_id, int)
                    or token_id < 0
                    for token_id in token_ids
                )
                or token_ids[-1] != eos_token_id
            ):
                raise ValueError(
                    f"processor finite completion token IDs are invalid for {task}"
                )
            task_mapping[completion] = tuple(token_ids)
        if len(set(task_mapping.values())) != len(task_mapping):
            raise ValueError(
                f"processor finite completion token IDs collide for {task}"
            )
        normalized[task] = task_mapping
    return normalized


def _validate_prediction_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    id_field: str,
    expected_condition: str,
    expected_seed: int | None,
    expected_thinking_mode: str,
    expected_requests: Mapping[str, GenerationRequest],
    protocol: Mapping[str, Any],
    label: str,
    allow_test_backend: bool = False,
    finite_completion_token_locks: (
        Mapping[str, Mapping[str, Sequence[int]]] | None
    ) = None,
) -> None:
    if not expected_requests:
        raise ValueError(f"{label} expected request panel is empty")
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
        if record["schema_version"] != PREDICTION_SCHEMA_VERSION:
            raise ValueError(f"{label} row {index} schema_version changed")
        if record["condition"] != expected_condition:
            raise ValueError(f"{label} prediction condition differs")
        if record["thinking_mode"] != expected_thinking_mode:
            raise ValueError(f"{label} prediction thinking mode differs")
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
        if identifier not in expected_requests:
            raise ValueError(f"{label} prediction identity is outside the frozen panel")
        expected_request = expected_requests[identifier].to_dict()
        if (
            not isinstance(request["request_id"], str)
            or not request["request_id"]
            or not isinstance(request["messages"], list)
            or not request["messages"]
            or request["do_sample"] is not False
            or request["num_beams"] != 1
            or request["seed"] != expected_seed
            or request["thinking_mode"] != expected_thinking_mode
        ):
            raise ValueError(f"{label} request contract differs")
        if canonical_json_bytes(request) != canonical_json_bytes(expected_request):
            raise ValueError(
                f"{label} request differs from the independently reconstructed "
                "frozen prompt/input/decoding contract"
            )
        allowed = expected_request["allowed_completions"]
        if not isinstance(allowed, list) or not allowed:
            raise ValueError(f"{label} frozen finite output set is invalid")
        request_sha256 = _require_sha256(
            record["request_sha256"],
            label=f"{label} request_sha256",
        )
        actual_request_sha256 = hashlib.sha256(
            canonical_json_bytes(request)
        ).hexdigest()
        if request_sha256 != actual_request_sha256:
            raise ValueError(f"{label} request hash mismatch")
        completion_sha256 = _require_sha256(
            record["completion_sha256"],
            label=f"{label} completion_sha256",
        )
        actual_completion_sha256 = hashlib.sha256(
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
            if raw_text not in allowed:
                raise ValueError(
                    f"{label} test completion is outside the finite output set"
                )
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

        failure = metadata.get("model_output_failure")
        if failure is not None:
            if "output_contract" in metadata:
                raise ValueError(
                    f"{label} row cannot contain both success and failure evidence"
                )
            _validate_scoreable_model_output_failure(
                failure,
                raw_text=raw_text,
                prompt_tokens=generation["prompt_tokens"],
                completion_tokens=generation["completion_tokens"],
                expected_request=expected_request,
                expected_thinking_mode=expected_thinking_mode,
                protocol=protocol,
                label=label,
            )
            continue

        prompt_count = _require_nonnegative_int(
            generation["prompt_tokens"],
            label=f"{label} successful prompt_tokens",
        )
        completion_count = _require_nonnegative_int(
            generation["completion_tokens"],
            label=f"{label} successful completion_tokens",
        )
        if prompt_count <= 0 or completion_count <= 0:
            raise ValueError(
                f"{label} successful generation token counts must be positive"
            )
        if raw_text not in allowed:
            raise ValueError(f"{label} completion is outside the finite output set")
        output_contract = metadata.get("output_contract")
        expected_output_mode = (
            "thinking_then_finite_choice"
            if expected_thinking_mode == "on"
            else "finite_choice"
        )
        if (
            not isinstance(output_contract, dict)
            or output_contract.get("mode") != expected_output_mode
            or output_contract.get("choice_count") != len(allowed)
            or output_contract.get("max_new_tokens")
            != expected_request["max_new_tokens"]
        ):
            raise ValueError(f"{label} generation lacks finite output evidence")
        if output_contract.get("thinking_mode") != expected_thinking_mode:
            raise ValueError(f"{label} output contract thinking mode differs")
        answer_ids = output_contract.get("answer_token_ids")
        if (
            not isinstance(answer_ids, list)
            or len(answer_ids) != completion_count
            or any(
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                for token_id in answer_ids
            )
        ):
            raise ValueError(f"{label} answer token evidence is malformed")
        if finite_completion_token_locks is None:
            raise ValueError(
                f"{label} formal success lacks the Processor finite-token lock"
            )
        matching_tasks = [
            task
            for task, token_mapping in finite_completion_token_locks.items()
            if set(token_mapping) == set(allowed)
        ]
        if len(matching_tasks) != 1:
            raise ValueError(
                f"{label} finite output set does not identify one Processor lock task"
            )
        expected_answer_ids = finite_completion_token_locks[
            matching_tasks[0]
        ].get(raw_text)
        if (
            not isinstance(expected_answer_ids, Sequence)
            or isinstance(expected_answer_ids, (str, bytes))
            or list(expected_answer_ids) != answer_ids
        ):
            raise ValueError(
                f"{label} raw_text does not match answer_token_ids in the "
                "Processor lock"
            )
        if expected_thinking_mode == "on":
            reasoning_tokens = output_contract.get(
                "reasoning_tokens_including_closure"
            )
            expected_reasoning_budget = expected_request[
                "reasoning_max_new_tokens"
            ]
            if (
                output_contract.get("reasoning_closed") is not True
                or output_contract.get("closing_marker") != "</think>"
                or output_contract.get("reasoning_max_new_tokens")
                != expected_reasoning_budget
                or isinstance(reasoning_tokens, bool)
                or not isinstance(reasoning_tokens, int)
                or reasoning_tokens <= 0
                or not isinstance(expected_reasoning_budget, int)
                or reasoning_tokens > expected_reasoning_budget
            ):
                raise ValueError(
                    f"{label} thinking completion lacks a closed bounded trace"
            )
            reasoning_text = output_contract.get("reasoning_text")
            reasoning_ids = output_contract.get("reasoning_token_ids")
            closing_marker_count = output_contract.get(
                "closing_marker_token_count"
            )
            reasoning_content_tokens = output_contract.get(
                "reasoning_content_tokens"
            )
            separator = output_contract.get("answer_separator")
            separator_ids = output_contract.get(
                "answer_separator_token_ids"
            )
            separator_count = output_contract.get(
                "answer_separator_token_count"
            )
            if (
                not isinstance(reasoning_text, str)
                or not isinstance(reasoning_ids, list)
                or len(reasoning_ids) != reasoning_tokens
                or not isinstance(answer_ids, list)
                or len(answer_ids) != completion_count
                or any(
                    isinstance(token_id, bool)
                    or not isinstance(token_id, int)
                    or token_id < 0
                    for token_id in (*reasoning_ids, *answer_ids)
                )
                or isinstance(closing_marker_count, bool)
                or not isinstance(closing_marker_count, int)
                or closing_marker_count <= 0
                or closing_marker_count > reasoning_tokens
                or reasoning_content_tokens
                != reasoning_tokens - closing_marker_count
                or separator != "\n\n"
                or not isinstance(separator_ids, list)
                or not separator_ids
                or any(
                    isinstance(token_id, bool)
                    or not isinstance(token_id, int)
                    or token_id < 0
                    for token_id in separator_ids
                )
                or separator_count != len(separator_ids)
            ):
                raise ValueError(
                    f"{label} thinking token evidence is malformed"
                )
            reasoning_sha256 = _require_sha256(
                output_contract.get("reasoning_sha256"),
                label=f"{label} reasoning_sha256",
            )
            if reasoning_sha256 != hashlib.sha256(
                reasoning_text.encode("utf-8")
            ).hexdigest():
                raise ValueError(f"{label} reasoning hash mismatch")
            separator_sha256 = _require_sha256(
                output_contract.get("answer_separator_token_sha256"),
                label=f"{label} answer_separator_token_sha256",
            )
            if separator_sha256 != hashlib.sha256(
                canonical_json_bytes(separator_ids)
            ).hexdigest():
                raise ValueError(f"{label} answer separator hash mismatch")

            full_generation_payload = {
                "reasoning_token_ids": reasoning_ids,
                "answer_token_ids": answer_ids,
            }
            full_continuation_payload = {
                "reasoning_token_ids": reasoning_ids,
                "answer_separator_token_ids": separator_ids,
                "answer_token_ids": answer_ids,
            }
            if (
                output_contract.get("full_generation_tokens")
                != reasoning_tokens + completion_count
                or output_contract.get("full_continuation_tokens")
                != reasoning_tokens + len(separator_ids) + completion_count
                or _require_sha256(
                    output_contract.get("full_generation_sha256"),
                    label=f"{label} full_generation_sha256",
                )
                != hashlib.sha256(
                    canonical_json_bytes(full_generation_payload)
                ).hexdigest()
                or _require_sha256(
                    output_contract.get("full_continuation_sha256"),
                    label=f"{label} full_continuation_sha256",
                )
                != hashlib.sha256(
                    canonical_json_bytes(full_continuation_payload)
                ).hexdigest()
            ):
                raise ValueError(
                    f"{label} full thinking continuation evidence differs"
                )
    if identifiers != set(expected_requests):
        raise ValueError(f"{label} prediction denominator differs from frozen requests")


def _validate_dataset_binding(
    *,
    attestation: Mapping[str, Any],
    protocol: Mapping[str, Any],
    prepared_root: Path,
) -> None:
    if attestation["schema_version"] != 2:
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
        "scientific_inputs",
        "probe_novelty",
        "semantic_binding",
    }
    _require_keys(recorded, expected_keys, label="G2 prepared-tree report")
    if (
        recorded["status"] != "PASS"
        or recorded["public_episode_counts"] != recomputed["public_episode_counts"]
        or recorded["public_private_boundary"] != "PASS"
        or recorded["scientific_inputs"] != recomputed["scientific_inputs"]
        or recorded["probe_novelty"] != recomputed["probe_novelty"]
        or recorded["semantic_binding"] != recomputed["semantic_binding"]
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
        "symbolically_unique": int(
            generation_audit["symbolically_unique_histories"]
        ),
        "visibly_unique": int(generation_audit["rendered_unique_histories"]),
        "mapping_witnesses": int(
            generation_audit["mapping_visual_witnesses"]
        ),
        "response_witnesses": int(
            generation_audit["response_visual_witnesses"]
        ),
        "cross_label_collisions": int(
            generation_audit["cross_label_public_input_collisions"]
        ),
        "fraction": (
            int(generation_audit["rendered_unique_histories"])
            / expected_episodes
        ),
    }
    if (
        expected_g1["symbolically_unique"] != expected_episodes
        or expected_g1["visibly_unique"] != expected_episodes
        or expected_g1["mapping_witnesses"] != expected_episodes
        or expected_g1["response_witnesses"] != expected_episodes
        or expected_g1["cross_label_collisions"] != 0
        or expected_g1["fraction"]
        != float(protocol["gates"]["G1"]["required_fraction"])
    ):
        raise ValueError("G1 live regeneration does not satisfy the visible gate")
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


def _locked_prompt_text(
    prepared: Path,
    protocol: Mapping[str, Any],
    key: str,
) -> str:
    relative = Path(str(protocol["prompts"][key]))
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != (
        "prompts",
    ):
        raise ValueError(f"protocol prompt path is unsafe: {key}")
    path = prepared / "locks" / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"prepared locked prompt is missing: {key}")
    return path.read_text(encoding="utf-8")


def _request_map(
    *,
    identifiers: Sequence[str],
    requests: Sequence[GenerationRequest],
    label: str,
) -> dict[str, GenerationRequest]:
    if len(identifiers) != len(requests) or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{label} expected request identities are invalid")
    return dict(zip(identifiers, requests, strict=True))


def _expected_perception_requests(
    *,
    prepared: Path,
    protocol: Mapping[str, Any],
) -> dict[str, GenerationRequest]:
    rows = load_perception_manifest(
        prepared / "public" / "manifests" / "perception.jsonl",
        public_root=prepared / "public",
    )
    requests = requests_from_perception_rows(
        rows,
        prompt_text=_locked_prompt_text(prepared, protocol, "perception"),
        protocol=protocol,
    )
    return _request_map(
        identifiers=[str(row["fixture_id"]) for row in rows],
        requests=requests,
        label="G3",
    )


def _expected_temporal_requests(
    *,
    prepared: Path,
    protocol: Mapping[str, Any],
) -> dict[str, GenerationRequest]:
    rows = load_temporal_manifest(
        prepared / "public" / "manifests" / "temporal.jsonl",
        public_root=prepared / "public",
    )
    requests = requests_from_temporal_rows(
        rows,
        prompt_text=_locked_prompt_text(prepared, protocol, "temporal"),
        protocol=protocol,
    )
    return _request_map(
        identifiers=[str(row["fixture_id"]) for row in rows],
        requests=requests,
        label="G3T",
    )


def _expected_oracle_requests(
    *,
    prepared: Path,
    protocol: Mapping[str, Any],
    split: str,
) -> dict[str, GenerationRequest]:
    rows = load_oracle_manifest(
        prepared / "controls" / "oracle" / f"{split}.jsonl"
    )
    requests = requests_from_oracle_rows(
        rows,
        prompt_text=_locked_prompt_text(prepared, protocol, "rule_oracle"),
        protocol=protocol,
        condition="oracle_symbolic",
        seed=None,
        thinking_mode=str(protocol["decoding"]["oracle_gate_mode"]),
    )
    return _request_map(
        identifiers=[str(row["episode_id"]) for row in rows],
        requests=requests,
        label=f"G4 {split}",
    )


def _recompute_g3(
    *,
    protocol: Mapping[str, Any],
    prepared: Path,
    predictions_path: Path,
    allow_test_backend: bool = False,
    finite_completion_token_locks: (
        Mapping[str, Mapping[str, Sequence[int]]] | None
    ) = None,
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
        expected_thinking_mode="off",
        expected_requests=_expected_perception_requests(
            prepared=prepared,
            protocol=protocol,
        ),
        protocol=protocol,
        label="G3",
        allow_test_backend=allow_test_backend,
        finite_completion_token_locks=finite_completion_token_locks,
    )
    label_rows = _strict_read_jsonl(
        prepared / "scorer_only" / "labels" / "perception.jsonl",
        label="G3 perception labels",
    )
    score = score_perception_predictions(
        prediction_rows=prediction_rows,
        label_rows=label_rows,
    )
    gate = protocol["gates"]["G3"]
    threshold = int(gate["minimum_correct_per_field"])
    passed = (
        score.total == int(gate["fixtures"])
        and score.parse_count >= int(gate["minimum_parse"])
        and set(score.field_correct) == _PERCEPTION_FIELDS
        and all(count >= threshold for count in score.field_correct.values())
        and score.exact_count >= int(gate["minimum_joint_exact"])
    )
    report = score.to_dict()
    report["status"] = "PASS" if passed else "FAIL"
    if not passed:
        raise ValueError("G3 did not pass its frozen threshold")
    return report


def _recompute_g3t(
    *,
    protocol: Mapping[str, Any],
    prepared: Path,
    predictions_path: Path,
    allow_test_backend: bool = False,
    finite_completion_token_locks: (
        Mapping[str, Mapping[str, Sequence[int]]] | None
    ) = None,
) -> dict[str, Any]:
    prediction_rows = _strict_read_jsonl(
        predictions_path,
        label="G3T predictions",
    )
    _validate_prediction_rows(
        prediction_rows,
        id_field="fixture_id",
        expected_condition="temporal_calibration",
        expected_seed=None,
        expected_thinking_mode="off",
        expected_requests=_expected_temporal_requests(
            prepared=prepared,
            protocol=protocol,
        ),
        protocol=protocol,
        label="G3T",
        allow_test_backend=allow_test_backend,
        finite_completion_token_locks=finite_completion_token_locks,
    )
    label_rows = _strict_read_jsonl(
        prepared / "scorer_only" / "labels" / "temporal.jsonl",
        label="G3T temporal labels",
    )
    score = score_temporal_predictions(
        prediction_rows=prediction_rows,
        label_rows=label_rows,
    )
    gate = protocol["gates"]["G3T"]
    threshold = int(gate["minimum_correct_per_field"])
    passed = (
        score.total == int(gate["fixtures"])
        and score.total * 2 == int(gate["transition_slots"])
        and score.parse_count >= int(gate["minimum_parse"])
        and set(score.field_correct) == _TEMPORAL_FIELDS
        and all(count >= threshold for count in score.field_correct.values())
        and score.exact_count >= int(gate["minimum_joint_exact"])
    )
    report = score.to_dict()
    report["status"] = "PASS" if passed else "FAIL"
    if not passed:
        raise ValueError("G3T did not pass its frozen threshold")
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
    finite_completion_token_locks: (
        Mapping[str, Mapping[str, Sequence[int]]] | None
    ) = None,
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
        expected_thinking_mode=str(protocol["decoding"]["oracle_gate_mode"]),
        expected_requests=_expected_oracle_requests(
            prepared=prepared,
            protocol=protocol,
            split=split,
        ),
        protocol=protocol,
        label=f"G4 {split}",
        allow_test_backend=allow_test_backend,
        finite_completion_token_locks=finite_completion_token_locks,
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
        expected_thinking_mode=str(protocol["decoding"]["oracle_gate_mode"]),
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
    model_lock_dir: Path | None = None,
    probe_evaluator: ProbeEvaluator | None = None,
    allow_test_backend: bool = False,
) -> GateValidationResult:
    """Validate a formal G0-G4 attestation by recomputing every gate.

    Args:
        protocol: The already release-lock-validated protocol mapping.
        prepared_root: Absolute path to the immutable formal prepared release.
        attestation_path: Absolute path to the producer's G0-G4 attestation.
        model_lock_dir: Actual immutable model-lock directory.  Formal
            validation reads its Processor lock rather than trusting prediction
            metadata to bind answer text to answer token IDs.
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
    finite_completion_token_locks = None
    if not allow_test_backend:
        if model_lock_dir is None or not model_lock_dir.is_absolute():
            raise ValueError(
                "formal gate validation requires an absolute model_lock_dir"
            )
        if model_lock_dir.is_symlink() or not model_lock_dir.is_dir():
            raise ValueError(
                "formal model_lock_dir must be an existing non-symlink directory"
            )
        processor_lock_path = _require_absolute_regular_file(
            model_lock_dir.resolve(strict=True)
            / _MODEL_LOCK_FILES["processor_interface_lock_sha256"],
            label="processor interface lock",
        )
        expected_processor_sha256 = attestation["model_locks"][
            "processor_interface_lock_sha256"
        ]
        if sha256_file(processor_lock_path) != expected_processor_sha256:
            raise ValueError(
                "attestation is bound to a different processor interface lock"
            )
        finite_completion_token_locks = _load_formal_completion_token_locks(
            processor_lock_path,
            protocol=protocol,
        )
    gates = _require_keys(
        attestation["gates"],
        {"G0", "G1", "G2", "G3", "G3T", "G4"},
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
            "symbolically_unique",
            "visibly_unique",
            "mapping_witnesses",
            "response_witnesses",
            "cross_label_collisions",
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
        {
            "status",
            "denominator",
            "parse_count",
            "field_correct",
            "exact_count",
            "predictions",
        },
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
        finite_completion_token_locks=finite_completion_token_locks,
    )
    declared_fields = _require_keys(
        g3["field_correct"],
        _PERCEPTION_FIELDS,
        label="G3 field_correct",
    )
    if (
        g3["status"] != g3_report["status"]
        or g3["denominator"] != g3_report["denominator"]
        or g3["parse_count"] != g3_report["parse_count"]
        or dict(declared_fields) != g3_report["field_correct"]
        or g3["exact_count"] != g3_report["exact_count"]
    ):
        raise ValueError("G3 self-reported metrics differ from recomputation")

    g3t = _require_keys(
        gates["G3T"],
        {
            "status",
            "denominator",
            "transition_slots",
            "parse_count",
            "field_correct",
            "exact_count",
            "predictions",
        },
        label="G3T attestation",
    )
    g3t_predictions_path = _evidence_path(
        g3t["predictions"],
        label="G3T predictions",
    )
    evidence["g3t_predictions"] = g3t_predictions_path
    g3t_report = _recompute_g3t(
        protocol=protocol,
        prepared=prepared,
        predictions_path=g3t_predictions_path,
        allow_test_backend=allow_test_backend,
        finite_completion_token_locks=finite_completion_token_locks,
    )
    declared_temporal_fields = _require_keys(
        g3t["field_correct"],
        _TEMPORAL_FIELDS,
        label="G3T field_correct",
    )
    if (
        g3t["status"] != g3t_report["status"]
        or g3t["denominator"] != g3t_report["denominator"]
        or g3t["transition_slots"] != g3t_report["transition_slots"]
        or g3t["parse_count"] != g3t_report["parse_count"]
        or dict(declared_temporal_fields) != g3t_report["field_correct"]
        or g3t["exact_count"] != g3t_report["exact_count"]
    ):
        raise ValueError("G3T self-reported metrics differ from recomputation")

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
            finite_completion_token_locks=finite_completion_token_locks,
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
            "schema_version": 2,
            "status": "PASS",
            "G0": generation_audit,
            "G1": expected_g1,
            "G2": prepared_tree_audit,
            "G3": g3_report,
            "G3T": g3t_report,
            "G4": g4_report,
        },
    )


def build_gate_attestation(
    *,
    protocol: Mapping[str, Any],
    prepared_root: Path,
    model_lock_dir: Path,
    g3_predictions_path: Path,
    g3t_predictions_path: Path,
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
    finite_completion_token_locks = (
        None
        if allow_test_backend
        else _load_formal_completion_token_locks(
            _require_absolute_regular_file(
                locks / _MODEL_LOCK_FILES["processor_interface_lock_sha256"],
                label="processor interface lock",
            ),
            protocol=protocol,
        )
    )
    g3_path = _require_absolute_regular_file(
        g3_predictions_path,
        label="G3 predictions",
    )
    g3t_path = _require_absolute_regular_file(
        g3t_predictions_path,
        label="G3T predictions",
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
        finite_completion_token_locks=finite_completion_token_locks,
    )
    g3t_report = _recompute_g3t(
        protocol=protocol,
        prepared=prepared,
        predictions_path=g3t_path,
        allow_test_backend=allow_test_backend,
        finite_completion_token_locks=finite_completion_token_locks,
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
        finite_completion_token_locks=finite_completion_token_locks,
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
        finite_completion_token_locks=finite_completion_token_locks,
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
        "schema_version": 2,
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
                "parse_count": g3_report["parse_count"],
                "field_correct": g3_report["field_correct"],
                "exact_count": g3_report["exact_count"],
                "predictions": evidence(g3_path),
            },
            "G3T": {
                "status": "PASS",
                "denominator": g3t_report["denominator"],
                "transition_slots": g3t_report["transition_slots"],
                "parse_count": g3t_report["parse_count"],
                "field_correct": g3t_report["field_correct"],
                "exact_count": g3t_report["exact_count"],
                "predictions": evidence(g3t_path),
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
    g3t_predictions_path: Path,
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
        g3t_predictions_path=g3t_predictions_path,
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
        model_lock_dir=model_lock_dir,
        probe_evaluator=probe_evaluator,
        allow_test_backend=allow_test_backend,
    )
