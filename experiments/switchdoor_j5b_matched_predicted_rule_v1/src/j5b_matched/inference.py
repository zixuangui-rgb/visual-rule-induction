from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .common import (
    ContractError,
    canonical_json,
    read_json,
    read_jsonl,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config
from .panel import PANEL_MANIFEST, PUBLIC_REQUESTS, audit_sealed_panel


RESPONSES = Path("responses.jsonl")
RUN_META = Path("run_meta.json")
SENSITIVE_FRAGMENTS = (
    "api_key",
    "password",
    "secret",
    "access_token",
    "auth_token",
    "bearer_token",
    "authorization",
    "private_key",
    "cookie",
)


def _redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): (
                "<redacted>"
                if any(fragment in str(key).lower() for fragment in SENSITIVE_FRAGMENTS)
                else _redact(child)
            )
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact(child) for child in value]
    return value


def _load_adapter(reference: str) -> Callable[..., Any]:
    if not isinstance(reference, str) or reference.count(":") != 1:
        raise ContractError("runtime adapter must use module:callable syntax")
    module_name, callable_name = reference.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ContractError(f"cannot import runtime adapter module: {module_name}") from exc
    adapter = getattr(module, callable_name, None)
    if not callable(adapter):
        raise ContractError("runtime adapter target is not callable")
    return adapter


def validate_runtime(runtime: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    expected = {
        "schema_version",
        "backend_id",
        "adapter",
        "adapter_mode",
        "adapter_kwargs",
        "model_binding",
        "generation_profile",
        "request_seed_applied",
    }
    if set(runtime) != expected:
        raise ContractError("runtime fields differ from the portable adapter contract")
    if runtime.get("schema_version") != 1:
        raise ContractError("runtime schema_version differs")
    if not isinstance(runtime.get("backend_id"), str) or not runtime["backend_id"]:
        raise ContractError("runtime backend_id is required")
    if runtime.get("adapter_mode") not in {"per_request", "batch"}:
        raise ContractError("runtime adapter_mode must be per_request or batch")
    if not isinstance(runtime.get("adapter_kwargs"), Mapping):
        raise ContractError("runtime adapter_kwargs must be an object")
    if runtime.get("request_seed_applied") is not True:
        raise ContractError("formal runtime must apply the registered request seed")
    if canonical_json(runtime.get("model_binding")) != canonical_json(
        config["model_run"]["model_binding"]
    ):
        raise ContractError("runtime model binding differs from the J5B freeze")
    if canonical_json(runtime.get("generation_profile")) != canonical_json(
        config["model_run"]["generation_profile"]
    ):
        raise ContractError("runtime generation profile differs from the J5B freeze")


def _normalize_result(
    value: Any,
    *,
    request: Mapping[str, Any],
    allow_runtime_error: bool,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("adapter result must be an object")
    request_id = request["request_id"]
    input_sha = request["input_sha256"]
    if value.get("request_id") != request_id or value.get("input_sha256") != input_sha:
        raise ContractError(f"adapter result identity differs: {request_id}")
    runtime_error = value.get("runtime_error")
    if runtime_error not in {None, ""}:
        if not allow_runtime_error or not isinstance(runtime_error, str):
            raise ContractError(f"invalid adapter runtime_error: {request_id}")
        return {
            "schema_version": 1,
            "request_id": request_id,
            "input_sha256": input_sha,
            "request_seed": request["request_seed"],
            "raw_text": "",
            "answer_text": "",
            "truncated": False,
            "output_tokens": None,
            "request_seed_applied": bool(value.get("request_seed_applied")),
            "runtime_error": runtime_error,
            "usage": _redact(value.get("usage", {})),
            "backend_metadata": _redact(value.get("backend_metadata", {})),
        }
    if (
        not isinstance(value.get("raw_text"), str)
        or not isinstance(value.get("answer_text"), str)
        or not isinstance(value.get("truncated"), bool)
        or value.get("request_seed") != request.get("request_seed")
        or isinstance(value.get("output_tokens"), bool)
        or not isinstance(value.get("output_tokens"), int)
        or value["output_tokens"] < 0
        or value.get("request_seed_applied") is not True
        or not isinstance(value.get("usage", {}), Mapping)
        or not isinstance(value.get("backend_metadata", {}), Mapping)
    ):
        raise ContractError(f"adapter result content fields differ: {request_id}")
    return {
        "schema_version": 1,
        "request_id": request_id,
        "input_sha256": input_sha,
        "request_seed": request["request_seed"],
        "raw_text": value["raw_text"],
        "answer_text": value["answer_text"],
        "truncated": value["truncated"],
        "output_tokens": value["output_tokens"],
        "request_seed_applied": True,
        "runtime_error": None,
        "usage": _redact(value.get("usage", {})),
        "backend_metadata": _redact(value.get("backend_metadata", {})),
    }


def audit_responses(
    panel_dir: str | Path,
    responses_path: str | Path,
    *,
    require_complete: bool,
) -> dict[str, Any]:
    panel = Path(panel_dir)
    requests = unique_by(
        read_jsonl(panel / PUBLIC_REQUESTS), "request_id", label="public requests"
    )
    responses = unique_by(
        read_jsonl(responses_path), "request_id", label="model responses"
    )
    if set(requests) != set(responses):
        raise ContractError("request and response identity sets differ")
    errors = 0
    truncated = 0
    expected_fields = {
        "schema_version",
        "request_id",
        "input_sha256",
        "request_seed",
        "raw_text",
        "answer_text",
        "truncated",
        "output_tokens",
        "request_seed_applied",
        "runtime_error",
        "usage",
        "backend_metadata",
    }
    manifest = read_json(panel / PANEL_MANIFEST)
    profile = manifest.get("generation_profile") if isinstance(manifest, Mapping) else None
    max_new_tokens = (
        profile.get("max_new_tokens") if isinstance(profile, Mapping) else None
    )
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens <= 0
        or profile.get("truncation_rule")
        != "output_tokens_greater_than_or_equal_to_max_new_tokens"
    ):
        raise ContractError("panel generation/truncation profile differs")
    for request_id, request in requests.items():
        if (
            set(responses[request_id]) != expected_fields
            or responses[request_id].get("schema_version") != 1
        ):
            raise ContractError(f"response row fields differ: {request_id}")
        normalized = _normalize_result(
            responses[request_id], request=request, allow_runtime_error=True
        )
        if normalized["runtime_error"]:
            errors += 1
        else:
            output_tokens = int(normalized["output_tokens"])
            if (
                output_tokens > max_new_tokens
                or normalized["truncated"] is not (output_tokens >= max_new_tokens)
            ):
                raise ContractError(
                    f"response output-token/truncation metadata differs: {request_id}"
                )
        if normalized["truncated"]:
            truncated += 1
    if require_complete and errors:
        raise ContractError(
            f"{errors} infrastructure responses require completion before formal scoring"
        )
    return {
        "responses": len(responses),
        "runtime_errors": errors,
        "truncated": truncated,
        "complete_for_scoring": errors == 0,
    }


def run_adapter(
    panel_dir: str | Path,
    runtime_path: str | Path,
    output_dir: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(base) if base is not None else Path(__file__).resolve().parents[2]
    config = load_config(root)
    panel = Path(panel_dir)
    panel_receipt = audit_sealed_panel(panel, base=root)
    runtime = read_json(runtime_path)
    if not isinstance(runtime, Mapping):
        raise ContractError("runtime config must be an object")
    validate_runtime(runtime, config)
    adapter = _load_adapter(str(runtime["adapter"]))
    requests = read_jsonl(panel / PUBLIC_REQUESTS)
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise ContractError("refusing to overwrite non-empty run output directory")
    destination.mkdir(parents=True, exist_ok=True)
    start = time.time()
    raw_results: Sequence[Any]
    if runtime["adapter_mode"] == "batch":
        runtime_context = {**dict(runtime), "panel_dir": str(panel.resolve())}
        returned = adapter(requests, runtime_context)
        if not isinstance(returned, Sequence) or isinstance(returned, (str, bytes)):
            raise ContractError("batch adapter must return a sequence")
        raw_results = returned
    else:
        collected: list[Any] = []
        runtime_context = {**dict(runtime), "panel_dir": str(panel.resolve())}
        for request in requests:
            try:
                collected.append(adapter(request, runtime_context))
            except Exception as exc:  # the receipt retains, but does not hide, infrastructure failure
                collected.append(
                    {
                        "request_id": request["request_id"],
                        "input_sha256": request["input_sha256"],
                        "runtime_error": f"{type(exc).__name__}: {exc}",
                        "request_seed_applied": False,
                    }
                )
        raw_results = collected
    raw_by_id: dict[str, Any] = {}
    for value in raw_results:
        if not isinstance(value, Mapping) or not isinstance(value.get("request_id"), str):
            raise ContractError("adapter result lacks request_id")
        if value["request_id"] in raw_by_id:
            raise ContractError("adapter returned duplicate request_id")
        raw_by_id[str(value["request_id"])] = value
    request_by_id = unique_by(requests, "request_id", label="public requests")
    if set(raw_by_id) != set(request_by_id):
        raise ContractError("adapter result request set differs")
    responses = [
        _normalize_result(
            raw_by_id[str(request["request_id"])],
            request=request,
            allow_runtime_error=True,
        )
        for request in requests
    ]
    write_jsonl(destination / RESPONSES, responses)
    errors = sum(bool(row["runtime_error"]) for row in responses)
    metadata = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "data_split": panel_receipt["data_split"],
        "formal_confirmation": panel_receipt["formal_confirmation"],
        "backend_id": runtime["backend_id"],
        "adapter_mode": runtime["adapter_mode"],
        "model_binding": runtime["model_binding"],
        "generation_profile": runtime["generation_profile"],
        "request_seed_applied": runtime["request_seed_applied"],
        "mock": False,
        "rows": len(responses),
        "runtime_errors": errors,
        "elapsed_seconds": time.time() - start,
        "config_sha256": sha256_file(root / "config/experiment.json"),
        "panel_manifest_sha256": sha256_file(panel / PANEL_MANIFEST),
        "requests_sha256": sha256_file(panel / PUBLIC_REQUESTS),
        "responses_sha256": sha256_file(destination / RESPONSES),
        "runtime_redacted": _redact(runtime),
        "performance_gate": None,
    }
    write_json(destination / RUN_META, metadata)
    return audit_responses(
        panel, destination / RESPONSES, require_complete=False
    )
