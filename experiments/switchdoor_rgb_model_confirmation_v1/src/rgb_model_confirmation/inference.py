"""Model-neutral reference runner; server orchestration may replace it."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .backend import (
    BACKEND_IDENTITY_FIELDS,
    load_backend,
    validate_backend_description,
)
from .common import (
    ContractError,
    load_json,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_jsonl,
)
from .config import composed_rule_prompt, load_config, rule_use_prompt
from .data import _input_sha
from .identity import reject_persisted_credentials, validate_runtime_binding


MODEL_IDENTITY_FIELDS = BACKEND_IDENTITY_FIELDS
CONDITION_ROLES = ("candidate_model", "reference_model")
RESPONSE_FIELDS = frozenset(
    {
        "schema_version",
        "request_id",
        "episode_id",
        "panel",
        "condition_role",
        "input_sha256",
        "observed_input_sha256",
        "raw_text",
        "answer_text",
        "expected_image_count",
        "observed_image_count",
        "max_output_tokens",
        *MODEL_IDENTITY_FIELDS,
        "prompt_components_sha256",
        "visual_condition_id",
        "backend_metadata",
        "mock",
        "evidence_eligible",
    }
)
RGB_REQUEST_FIELDS = frozenset(
    {"schema_version", "request_id", "episode_id", "panel", "input_sha256", "input"}
)
RGB_INPUT_FIELDS = frozenset({"frame_paths", "actions"})
RULE_USE_REQUEST_FIELDS = frozenset(
    {
        "schema_version",
        "request_id",
        "episode_id",
        "source_episode_id",
        "panel",
        "context",
        "probe_index",
        "input_sha256",
        "input",
    }
)
RULE_USE_INPUT_FIELDS = frozenset({"world_spec", "state", "action", "rule"})


def _validate_public_request_shape(row: Mapping[str, Any]) -> None:
    panel = row.get("panel")
    expected_fields = (
        RULE_USE_REQUEST_FIELDS if panel == "rule_use" else RGB_REQUEST_FIELDS
    )
    expected_input_fields = (
        RULE_USE_INPUT_FIELDS if panel == "rule_use" else RGB_INPUT_FIELDS
    )
    source = row.get("input")
    if set(row) != expected_fields or not isinstance(source, Mapping):
        raise ContractError("public request fields differ from the exact schema")
    if set(source) != expected_input_fields:
        raise ContractError("public request input fields differ from the exact schema")


def request_shard(request_id: str, *, num_shards: int, seed: int) -> int:
    """Assign requests stably without confounding row order with workers."""

    if not isinstance(request_id, str) or not request_id:
        raise ContractError("request_id must be non-empty for shard assignment")
    if num_shards <= 0:
        raise ContractError("num_shards must be positive")
    digest = hashlib.sha256(f"{seed}|{request_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % num_shards


def _rule_use_text(row: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    source = row.get("input")
    if not isinstance(source, Mapping):
        raise ContractError("rule-use request has no input object")
    supplied = source.get("rule")
    rule_text = (
        "No rule is supplied."
        if supplied is None
        else "Rule: " + json.dumps(supplied, sort_keys=True, separators=(",", ":"))
    )
    return "\n".join(
        [
            rule_use_prompt(config),
            rule_text,
            "World: "
            + json.dumps(source["world_spec"], sort_keys=True, separators=(",", ":")),
            "State: "
            + json.dumps(source["state"], sort_keys=True, separators=(",", ":")),
            f"Action: {source['action']}",
        ]
    )


def _response_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise ContractError(f"backend response {field} must be text")
    return value


def _json_compatible_metadata(value: Any) -> Any:
    """Validate optional backend metadata without prescribing its contents."""

    if value is None:
        return None
    reject_persisted_credentials(value, location="backend_metadata")
    try:
        sha256_value(value)
    except (TypeError, ValueError) as exc:
        raise ContractError("backend metadata must be finite JSON data") from exc
    return value


def _atomic_write_checkpoint(
    path: str | Path, rows_by_id: Mapping[str, Mapping[str, Any]]
) -> None:
    """Durably replace a shard checkpoint after each completed request."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.pid-{os.getpid()}.tmp"
    )
    write_jsonl(temporary, [rows_by_id[key] for key in sorted(rows_by_id)])
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def _validate_resumed_row(
    row: Mapping[str, Any],
    *,
    request: Mapping[str, Any],
    condition_role: str,
    input_sha256: str,
    expected_image_count: int,
    max_output_tokens: int,
    backend_identity: Mapping[str, Any],
    prompt_components_sha256: Mapping[str, str],
    visual_condition_id: str | None,
) -> None:
    """Refuse to skip a request unless its checkpoint matches this run."""

    if set(row) != RESPONSE_FIELDS:
        raise ContractError("existing response checkpoint fields differ from schema")

    expected = {
        "schema_version": "rgb-model-confirmation-response-v1",
        "request_id": request.get("request_id"),
        "episode_id": request.get("episode_id"),
        "panel": request.get("panel"),
        "condition_role": condition_role,
        "input_sha256": input_sha256,
        "observed_input_sha256": input_sha256,
        "expected_image_count": expected_image_count,
        "observed_image_count": expected_image_count,
        "max_output_tokens": max_output_tokens,
        "prompt_components_sha256": dict(prompt_components_sha256),
        "visual_condition_id": visual_condition_id,
        "mock": False,
        "evidence_eligible": True,
        **backend_identity,
    }
    for key, value in expected.items():
        observed = row.get(key)
        # bool is a subclass of int in Python.  Equality alone would therefore
        # accept True for 1 or 0 for False in a persisted checkpoint.
        if isinstance(value, bool):
            matches = type(observed) is bool and observed is value
        elif isinstance(value, int):
            matches = type(observed) is int and observed == value
        else:
            matches = observed == value
        if not matches:
            raise ContractError("existing response checkpoint differs from this run")
    if not isinstance(row.get("raw_text"), str) or not isinstance(
        row.get("answer_text"), str
    ):
        raise ContractError("existing response checkpoint lacks text outputs")
    _json_compatible_metadata(row.get("backend_metadata"))


def _prepare_request(
    request: Mapping[str, Any],
    *,
    dataset_root: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve and fingerprint one request without calling a backend."""

    request_id = request.get("request_id")
    episode_id = request.get("episode_id")
    panel = request.get("panel")
    if not all(
        isinstance(item, str) and item
        for item in (request_id, episode_id, panel)
    ):
        raise ContractError("request identity is malformed")
    source = request.get("input")
    if not isinstance(source, Mapping):
        raise ContractError("request input is malformed")

    resolved: list[Path] = []
    actions: list[str] = []
    if panel == "rule_use":
        input_sha256 = sha256_value({"panel": "rule_use", "input": source})
        prompt_text = _rule_use_text(request, config)
        task = "rule_use"
        max_output_tokens = int(
            config["inference_contract"]["max_output_tokens_rule_use"]
        )
        prompt_hashes = {"rule_use": config["prompts"]["sha256"]["rule_use"]}
        visual_condition_id = None
    else:
        frames = source.get("frame_paths")
        raw_actions = source.get("actions")
        if not isinstance(frames, list) or not isinstance(raw_actions, list):
            raise ContractError("RGB request frame/action lists are malformed")
        for relative in frames:
            image = (dataset_root / str(relative)).resolve()
            try:
                image.relative_to(dataset_root)
            except ValueError as exc:
                raise ContractError("request frame escapes dataset root") from exc
            if not image.is_file():
                raise ContractError(f"request frame is missing: {image}")
            resolved.append(image)
        if any(not isinstance(action, str) or not action for action in raw_actions):
            raise ContractError("RGB request contains an invalid action")
        actions = list(raw_actions)
        input_sha256 = _input_sha(
            str(panel), actions, [sha256_file(image) for image in resolved]
        )
        prompt_text = composed_rule_prompt(config)
        task = "rule_inference"
        max_output_tokens = int(
            config["inference_contract"]["max_output_tokens_rule"]
        )
        prompt_hashes = {
            "visual": config["prompts"]["sha256"]["visual"],
            "rule_inference": config["prompts"]["sha256"]["rule_inference"],
        }
        visual_condition_id = config["visual_interface"]["condition_id"]
    if input_sha256 != request.get("input_sha256"):
        label = "rule-use input" if panel == "rule_use" else "model-visible RGB input"
        raise ContractError(
            f"{label} differs from its registered fingerprint: {request_id}"
        )
    return {
        "request": request,
        "request_id": request_id,
        "episode_id": episode_id,
        "panel": panel,
        "source": source,
        "resolved": resolved,
        "actions": actions,
        "input_sha256": input_sha256,
        "prompt_text": prompt_text,
        "task": task,
        "max_output_tokens": max_output_tokens,
        "prompt_components_sha256": prompt_hashes,
        "visual_condition_id": visual_condition_id,
        "expected_image_count": len(resolved),
    }


def _current_input_sha256(prepared: Mapping[str, Any]) -> str:
    if prepared["panel"] == "rule_use":
        return sha256_value(
            {"panel": "rule_use", "input": prepared["source"]}
        )
    return _input_sha(
        str(prepared["panel"]),
        prepared["actions"],
        [sha256_file(path) for path in prepared["resolved"]],
    )


def run_inference(
    *,
    request_path: str | Path,
    dataset_root: str | Path,
    runtime_binding_path: str | Path,
    output_path: str | Path,
    condition_role: str,
    shard_index: int = 0,
    num_shards: int = 1,
) -> dict[str, Any]:
    """Run one condition/panel shard with a fresh request context per row."""

    if condition_role not in CONDITION_ROLES:
        raise ContractError("condition_role must be candidate_model or reference_model")
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ContractError("invalid shard_index/num_shards")
    config = load_config()
    binding = load_json(runtime_binding_path)
    if not isinstance(binding, Mapping):
        raise ContractError("runtime binding is malformed")
    validate_runtime_binding(binding)
    conditions = binding.get("conditions")
    if not isinstance(conditions, Mapping) or not isinstance(
        conditions.get(condition_role), Mapping
    ):
        raise ContractError("runtime binding lacks the requested condition")
    condition_binding = conditions[condition_role]
    generation_profile = binding.get("generation_profile")
    if not isinstance(generation_profile, Mapping):
        raise ContractError("runtime binding lacks generation_profile")

    requests = read_jsonl(request_path)
    allowed_panels = {
        "fresh_main",
        "visual_ood",
        "final_frame_only",
        "empty_visual_evidence",
        "rule_use",
    }
    for row in requests:
        _validate_public_request_shape(row)
    request_ids = [row.get("request_id") for row in requests]
    if (
        any(
            row.get("schema_version") != "rgb-model-confirmation-request-v1"
            or row.get("panel") not in allowed_panels
            for row in requests
        )
        or any(not isinstance(value, str) or not value for value in request_ids)
        or len(set(request_ids)) != len(request_ids)
    ):
        raise ContractError("request file has invalid schema, panel, or duplicate IDs")
    shard_seed = int(config["data"]["shard_assignment_seed"])
    selected = [
        row
        for row in requests
        if request_shard(
            row.get("request_id"), num_shards=num_shards, seed=shard_seed
        )
        == shard_index
    ]
    backend = load_backend(
        condition_role=condition_role,
        condition_binding=condition_binding,
        generation_profile=generation_profile,
    )
    backend_identity = validate_backend_description(
        backend.describe(),
        condition_binding=condition_binding,
        generation_profile_sha256=str(binding["generation_profile_sha256"]),
    )
    root = Path(dataset_root).expanduser().resolve()
    destination = Path(output_path)
    existing_rows = read_jsonl(destination) if destination.is_file() else []
    persisted: dict[str, dict[str, Any]] = {}
    for row in existing_rows:
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise ContractError("existing response checkpoint has an invalid request ID")
        if request_id in persisted:
            raise ContractError("existing response checkpoint has duplicate request IDs")
        persisted[request_id] = row
    selected_ids = {str(row["request_id"]) for row in selected}
    if set(persisted) - selected_ids:
        raise ContractError("existing response checkpoint contains another shard/run")

    # Phase 1 is deliberately read-only.  Resolve and fingerprint every request,
    # then validate every persisted row before allowing the backend to generate
    # anything.  This prevents a corrupt later checkpoint row from being
    # discovered only after an earlier missing row has already been regenerated.
    prepared_requests = [
        _prepare_request(request, dataset_root=root, config=config)
        for request in selected
    ]
    resumed_count = 0
    for prepared in prepared_requests:
        existing = persisted.get(prepared["request_id"])
        if existing is not None:
            _validate_resumed_row(
                existing,
                request=prepared["request"],
                condition_role=condition_role,
                input_sha256=prepared["input_sha256"],
                expected_image_count=prepared["expected_image_count"],
                max_output_tokens=prepared["max_output_tokens"],
                backend_identity=backend_identity,
                prompt_components_sha256=prepared[
                    "prompt_components_sha256"
                ],
                visual_condition_id=prepared["visual_condition_id"],
            )
            resumed_count += 1

    # Phase 2 may mutate only the output checkpoint.  Existing rows have all
    # passed the preflight above, so missing requests can now be generated.
    generated_count = 0
    for prepared in prepared_requests:
        request_id = prepared["request_id"]
        if request_id in persisted:
            continue

        observed_input_sha256 = _current_input_sha256(prepared)
        if observed_input_sha256 != prepared["input_sha256"]:
            raise ContractError(
                "model-visible input changed after preflight: " f"{request_id}"
            )
        backend_request = {
            "request_id": request_id,
            "task": prepared["task"],
            "prompt_text": prepared["prompt_text"],
            "frame_paths": [str(path) for path in prepared["resolved"]],
            "actions": prepared["actions"],
            "structured_input": (
                dict(prepared["source"])
                if prepared["panel"] == "rule_use"
                else None
            ),
            "max_output_tokens": prepared["max_output_tokens"],
        }

        generated = backend.generate(backend_request)
        if not isinstance(generated, Mapping):
            raise ContractError("backend generate(request) must return an object")
        raw_text = _response_text(generated.get("raw_text"), field="raw_text")
        answer_text = _response_text(
            generated.get("answer_text"), field="answer_text"
        )
        observed_image_count = generated.get("observed_image_count")
        expected_image_count = prepared["request"].get("expected_image_count")
        # expected_image_count is scorer-only in the generated datasets, so the
        # public runner derives it directly from the canonical request.
        derived_expected_images = prepared["expected_image_count"]
        if (
            isinstance(observed_image_count, bool)
            or not isinstance(observed_image_count, int)
            or observed_image_count != derived_expected_images
        ):
            raise ContractError("backend did not observe every registered image")
        if (
            expected_image_count is not None
            and expected_image_count != derived_expected_images
        ):
            raise ContractError("public request has a conflicting expected image count")

        post_call_sha256 = _current_input_sha256(prepared)
        if post_call_sha256 != observed_input_sha256:
            raise ContractError(
                f"model-visible input changed while inference was running: {request_id}"
            )

        response_row = {
            "schema_version": "rgb-model-confirmation-response-v1",
            "request_id": request_id,
            "episode_id": prepared["episode_id"],
            "panel": prepared["panel"],
            "condition_role": condition_role,
            "input_sha256": observed_input_sha256,
            "observed_input_sha256": observed_input_sha256,
            "raw_text": raw_text,
            "answer_text": answer_text,
            "expected_image_count": derived_expected_images,
            "observed_image_count": observed_image_count,
            "max_output_tokens": prepared["max_output_tokens"],
            **backend_identity,
            "prompt_components_sha256": prepared[
                "prompt_components_sha256"
            ],
            "visual_condition_id": prepared["visual_condition_id"],
            "backend_metadata": _json_compatible_metadata(
                generated.get("metadata")
            ),
            "mock": False,
            "evidence_eligible": True,
        }
        persisted[request_id] = response_row
        _atomic_write_checkpoint(destination, persisted)
        generated_count += 1
    if not destination.is_file():
        _atomic_write_checkpoint(destination, persisted)
    return {
        "request_count": len(requests),
        "shard_count": len(selected),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "condition_role": condition_role,
        "backend_identity": backend_identity,
        "generated_count": generated_count,
        "resumed_count": resumed_count,
    }


def merge_response_shards(
    shard_paths: Sequence[str | Path], output_path: str | Path
) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    identity: dict[str, Any] | None = None
    condition_role: str | None = None
    for path in shard_paths:
        for row in read_jsonl(path):
            request_id = row.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                raise ContractError("response has invalid request_id")
            if request_id in rows:
                raise ContractError(f"duplicate response request_id: {request_id}")
            current = {field: row.get(field) for field in MODEL_IDENTITY_FIELDS}
            current_condition = row.get("condition_role")
            if identity is None:
                identity = current
                condition_role = current_condition
            elif current != identity or current_condition != condition_role:
                raise ContractError("response shards mix condition or model identity")
            rows[request_id] = row
    ordered = [rows[key] for key in sorted(rows)]
    write_jsonl(output_path, ordered)
    return {
        "responses": len(ordered),
        "condition_role": condition_role,
        "model_identity": identity,
        "content_sha256": sha256_value(ordered),
    }
