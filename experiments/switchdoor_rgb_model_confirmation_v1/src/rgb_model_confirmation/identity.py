"""Dataset and runtime-selected model identity helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from .common import (
    ContractError,
    load_json,
    read_jsonl,
    sha256_file,
    sha256_value,
    write_json,
)
from .config import config_sha256, load_config


CONDITION_ROLES = ("candidate_model", "reference_model")
_CREDENTIAL_KEYS = frozenset(
    {
        "token",
        "access_token",
        "auth_token",
        "refresh_token",
        "id_token",
        "bearer_token",
        "session_token",
        "oauth_token",
        "password",
        "secret",
        "client_secret",
        "private_key",
        "access_key",
        "secret_access_key",
        "api_key",
        "credential",
        "credentials",
        "authorization",
        "cookie",
    }
)
_CREDENTIAL_KEYS_COMPACT = frozenset(
    key.replace("_", "") for key in _CREDENTIAL_KEYS
)
_CREDENTIAL_SUFFIXES_COMPACT = _CREDENTIAL_KEYS_COMPACT - {"token"}
_MODEL_SPECIAL_TOKEN_KEYS = frozenset(
    {
        "eos_token",
        "pad_token",
        "bos_token",
        "image_token",
        "video_token",
        "audio_token",
        "stop_token",
        "mask_token",
        "unk_token",
        "cls_token",
        "sep_token",
        "system_token",
        "user_token",
        "assistant_token",
        "decoder_start_token",
        "fim_prefix_token",
        "fim_middle_token",
        "fim_suffix_token",
    }
)
_PLACEHOLDER_PREFIXES = (
    "record-",
    "replace-",
    "placeholder",
    "server-selected-",
    "todo",
    "tbd",
)


def _is_placeholder_text(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized.startswith(_PLACEHOLDER_PREFIXES) or normalized.startswith(
        ("explain ", "describe ", "fill ")
    )


def _position(value: Mapping[str, Any]) -> tuple[int, int]:
    return int(value["row"]), int(value["col"])


def _transform(position: tuple[int, int], transform_id: int) -> tuple[int, int]:
    row, col = position
    for _ in range(transform_id % 4):
        row, col = col, 6 - row
    if transform_id >= 4:
        col = 6 - col
    return row, col


def geometry_orbit_sha256(world_spec: Mapping[str, Any]) -> str:
    """Canonicalize a layout over D4 symmetries and a global red/blue swap."""

    representations: list[str] = []
    walls = [_position(item) for item in world_spec["walls"]]
    switches = {
        color: _position(world_spec["switches"][color])
        for color in ("red", "blue")
    }
    doors = {
        color: _position(world_spec["doors"][color])
        for color in ("red", "blue")
    }
    goal = _position(world_spec["goal"])
    agent = _position(world_spec["agent_start"])
    for transform_id in range(8):
        for swap in (False, True):
            color = {"red": "blue", "blue": "red"} if swap else {
                "red": "red",
                "blue": "blue",
            }
            value = {
                "walls": sorted(_transform(item, transform_id) for item in walls),
                "switches": {
                    color[name]: _transform(position, transform_id)
                    for name, position in switches.items()
                },
                "doors": {
                    color[name]: _transform(position, transform_id)
                    for name, position in doors.items()
                },
                "goal": _transform(goal, transform_id),
                "agent_start": _transform(agent, transform_id),
            }
            representations.append(sha256_value(value))
    return min(representations)


def layout_sha256(world_spec: Mapping[str, Any]) -> str:
    return sha256_value(world_spec)


def public_history_sha256(actions: Iterable[str], png_hashes: Iterable[str]) -> str:
    return sha256_value({"actions": list(actions), "png_sha256": list(png_hashes)})


def _discover_dataset_manifests(root: Path) -> tuple[list[Path], list[Path]]:
    public = sorted(root.glob("public/*.jsonl"))
    private = sorted(root.glob("scorer_only/*.jsonl"))
    if not public or not private:
        raise ContractError(
            f"source dataset must expose public/*.jsonl and scorer_only/*.jsonl: {root}"
        )
    direct = set(public) | set(private)
    nested = sorted(
        path
        for directory in (root / "public", root / "scorer_only")
        if directory.is_dir()
        for path in directory.rglob("*.jsonl")
        if path not in direct
    )
    if nested:
        relative = [str(path.relative_to(root)) for path in nested[:8]]
        raise ContractError(
            "source root contains nested JSONL manifests that would otherwise be "
            f"silently omitted: {relative}. Register canonical source roots or adapt "
            "the indexer while preserving complete source-data coverage."
        )
    return public, private


def _normalized_key(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def reject_persisted_credentials(value: Any, *, location: str) -> None:
    """Reject credential-bearing keys anywhere in a persisted runtime object.

    Only keys are inspected.  Ordinary model/checkpoint paths remain valid even
    when their string values happen to contain words such as ``token``.
    """

    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"{location} contains a non-text JSON key")
            child = f"{location}.{key}"
            normalized = _normalized_key(key)
            compact = normalized.replace("_", "")
            parts = tuple(part for part in normalized.split("_") if part)
            adjacent_pairs = set(zip(parts, parts[1:]))
            if (
                normalized in _CREDENTIAL_KEYS
                or compact in _CREDENTIAL_KEYS_COMPACT
                or any(
                    compact.endswith(item)
                    for item in _CREDENTIAL_SUFFIXES_COMPACT
                )
                or (
                    normalized.endswith("_token")
                    and normalized not in _MODEL_SPECIAL_TOKEN_KEYS
                )
                or any(
                    part
                    in {
                        "password",
                        "secret",
                        "credential",
                        "credentials",
                        "authorization",
                        "cookie",
                    }
                    for part in parts
                )
                or bool(
                    adjacent_pairs
                    & {("api", "key"), ("private", "key"), ("access", "key")}
                )
            ):
                raise ContractError(
                    "credentials must come from the server environment, not "
                    f"persisted artifacts: {child}"
                )
            reject_persisted_credentials(item, location=child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            reject_persisted_credentials(item, location=f"{location}[{index}]")


def _json_object(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{label} must be a JSON object")
    result = dict(value)
    if any(not isinstance(key, str) for key in result):
        raise ContractError(f"{label} contains a non-text JSON key")
    try:
        sha256_value(result)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{label} must contain only finite JSON values") from exc
    return result


def _require_text_fields(
    value: Mapping[str, Any], *, fields: Iterable[str], label: str
) -> None:
    for field in fields:
        observed = value.get(field)
        if not isinstance(observed, str) or not observed.strip():
            raise ContractError(f"{label}.{field} must be non-empty text")
        if _is_placeholder_text(observed):
            raise ContractError(
                f"{label}.{field} is still a template placeholder; record the "
                "actual server-observed value before binding"
            )


def _validate_identity(value: Any, *, label: str) -> dict[str, Any]:
    identity = _json_object(value, label=label)
    _require_text_fields(
        identity,
        fields=(
            "display_name",
            "provider_or_family",
            "checkpoint_or_revision",
            "training_form",
        ),
        label=label,
    )
    return identity


def _validate_inference_interface(value: Any, *, label: str) -> dict[str, Any]:
    interface = _json_object(value, label=label)
    _require_text_fields(
        interface,
        fields=(
            "visual_preprocessing",
            "prompt_integration",
            "answer_extraction",
            "output_budget_semantics",
            "request_context_management",
        ),
        label=label,
    )
    return interface


def _validate_generation_profile(value: Any, *, label: str) -> dict[str, Any]:
    profile = _json_object(value, label=label)
    _require_text_fields(
        profile, fields=("reasoning_mode", "decoding"), label=label
    )
    if "sampling_seed" not in profile:
        raise ContractError(f"{label}.sampling_seed must be recorded, including null")
    sampling_seed = profile["sampling_seed"]
    if sampling_seed is not None and (
        isinstance(sampling_seed, bool) or not isinstance(sampling_seed, int)
    ):
        raise ContractError(f"{label}.sampling_seed must be an integer or null")
    if (
        type(profile.get("completion_count")) is not int
        or profile.get("completion_count") != 1
        or profile.get("response_repair") != "none"
        or profile.get("request_context") != "fresh_per_request"
    ):
        raise ContractError(
            f"{label} must use one unrepaired completion in a fresh request context"
        )
    return profile


def _validated_backend(value: Any, *, label: str) -> dict[str, Any]:
    backend = _json_object(value, label=label)
    backend_id = backend.get("id")
    if not isinstance(backend_id, str) or not backend_id.strip():
        raise ContractError(f"{label}.id must be non-empty text")
    if backend_id != backend_id.strip():
        raise ContractError(f"{label}.id may not have surrounding whitespace")
    if _is_placeholder_text(backend_id):
        raise ContractError(
            f"{label}.id is still a template placeholder; record the actual "
            "backend identity before binding"
        )
    entrypoint = backend.get("entrypoint")
    if not isinstance(entrypoint, str) or not entrypoint.strip():
        raise ContractError(f"{label}.entrypoint must be a non-empty module:function")
    module_name, separator, function_name = entrypoint.partition(":")
    if (
        separator != ":"
        or not module_name.strip()
        or not function_name.strip()
        or ":" in function_name
        or module_name != module_name.strip()
        or function_name != function_name.strip()
        or any(character.isspace() for character in entrypoint)
    ):
        raise ContractError(f"{label}.entrypoint must use module:function syntax")
    backend["config"] = _json_object(
        backend.get("config"), label=f"{label}.config"
    )
    return backend


def _optional_receipt(value: Any, *, label: str) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} must be a non-empty file path or null")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ContractError(f"declared {label} is missing: {path}")
    return str(path), sha256_file(path)


def _bind_condition(value: Any, *, role: str) -> dict[str, Any]:
    condition = _json_object(value, label=f"conditions.{role}")
    allowed = {
        "identity",
        "inference_interface",
        "backend",
        "identity_receipt_path",
    }
    unexpected = sorted(set(condition) - allowed)
    if unexpected:
        raise ContractError(
            f"conditions.{role} contains unbound fields: {unexpected}; put backend "
            "settings under backend.config"
        )
    identity = _validate_identity(
        condition.get("identity"), label=f"conditions.{role}.identity"
    )
    inference_interface = _validate_inference_interface(
        condition.get("inference_interface"),
        label=f"conditions.{role}.inference_interface",
    )
    backend = _validated_backend(
        condition.get("backend"), label=f"conditions.{role}.backend"
    )
    receipt_path, receipt_hash = _optional_receipt(
        condition.get("identity_receipt_path"),
        label=f"conditions.{role}.identity_receipt_path",
    )
    return {
        "identity": identity,
        "identity_sha256": sha256_value(identity),
        "inference_interface": inference_interface,
        "inference_interface_sha256": sha256_value(inference_interface),
        "backend": backend,
        "backend_sha256": sha256_value(backend),
        "identity_receipt_path": receipt_path,
        "identity_receipt_sha256": receipt_hash,
    }


def _source_index_value(dataset_roots: Iterable[str | Path]) -> dict[str, Any]:
    """Build a deterministic live index without trusting a persisted index."""

    records: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    roots = sorted(
        (Path(item).expanduser().resolve() for item in dataset_roots),
        key=str,
    )
    if not roots:
        raise ContractError("at least one source dataset root is required")
    if len(set(roots)) != len(roots):
        raise ContractError("source dataset roots contain duplicates")
    for root in roots:
        if not root.is_dir():
            raise ContractError(f"source dataset root is not a directory: {root}")
        public_paths, private_paths = _discover_dataset_manifests(root)
        for role, paths in (("public", public_paths), ("scorer_only", private_paths)):
            for path in paths:
                manifests.append(
                    {
                        "dataset_root": str(root),
                        "role": role,
                        "relative_path": str(path.relative_to(root)),
                        "sha256": sha256_file(path),
                        "row_count": len(read_jsonl(path)),
                    }
                )
        public_by_id: dict[str, Mapping[str, Any]] = {}
        for path in public_paths:
            for row in read_jsonl(path):
                episode_id = row.get("episode_id")
                if not isinstance(episode_id, str) or episode_id in public_by_id:
                    raise ContractError(f"invalid/duplicate source episode: {episode_id}")
                public_by_id[episode_id] = row
        private_by_id: dict[str, Mapping[str, Any]] = {}
        for path in private_paths:
            for row in read_jsonl(path):
                episode_id = row.get("episode_id")
                if not isinstance(episode_id, str) or episode_id in private_by_id:
                    raise ContractError(f"invalid/duplicate private episode: {episode_id}")
                private_by_id[episode_id] = row
        if set(public_by_id) != set(private_by_id):
            raise ContractError(f"public/private source denominators differ: {root}")
        for episode_id in sorted(public_by_id):
            public = public_by_id[episode_id]
            private = private_by_id[episode_id]
            source_input = public.get("input")
            world_spec = private.get("world_spec")
            if not isinstance(source_input, Mapping) or not isinstance(
                world_spec, Mapping
            ):
                raise ContractError(f"source row lacks RGB input/world_spec: {episode_id}")
            actions = source_input.get("actions")
            frame_paths = source_input.get("frame_paths")
            if not isinstance(actions, list) or not isinstance(frame_paths, list):
                raise ContractError(f"source history is malformed: {episode_id}")
            if len(frame_paths) != len(actions) + 1:
                raise ContractError(f"source history is misaligned: {episode_id}")
            private_actions = private.get("actions")
            if private_actions is not None and private_actions != actions:
                raise ContractError(
                    f"source public/private actions differ: {episode_id}"
                )
            png_hashes: list[str] = []
            for relative in frame_paths:
                if not isinstance(relative, str):
                    raise ContractError("source frame path is not text")
                image = (root / relative).resolve()
                try:
                    image.relative_to(root)
                except ValueError as exc:
                    raise ContractError("source frame path escapes dataset root") from exc
                if not image.is_file():
                    raise ContractError(f"source frame is missing: {image}")
                png_hashes.append(sha256_file(image))
            records.append(
                {
                    "dataset_root": str(root),
                    "episode_id": episode_id,
                    "layout_sha256": layout_sha256(world_spec),
                    "geometry_orbit_sha256": geometry_orbit_sha256(world_spec),
                    "public_history_sha256": public_history_sha256(actions, png_hashes),
                    "png_sha256": sorted(set(png_hashes)),
                }
            )
    index = {
        "schema_version": 1,
        "kind": "switchdoor_source_overlap_index",
        "dataset_roots": [str(path) for path in roots],
        "manifests": manifests,
        "episode_count": len(records),
        "records": records,
    }
    index["content_sha256"] = sha256_value(index)
    return index


def index_source_datasets(
    dataset_roots: Iterable[str | Path], output_path: str | Path
) -> dict[str, Any]:
    """Index model-visible and geometric overlap keys from prior datasets."""

    index = _source_index_value(dataset_roots)
    write_json(output_path, index)
    return index


def bind_runtime(
    *,
    runtime_config_path: str | Path,
    source_index_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Bind a server-selected candidate/reference pair before data generation."""

    config = load_config()
    runtime = load_json(runtime_config_path)
    if not isinstance(runtime, dict):
        raise ContractError("runtime config must be an object")
    reject_persisted_credentials(runtime, location="runtime")
    allowed_runtime_keys = {
        "required_selection_before_data",
        "conditions",
        "generation_profile",
        "source_training_receipt",
        "source_dataset_roots",
        "source_data_complete_attested",
        "source_data_attestation",
        "implementation_notes",
    }
    unexpected_runtime_keys = sorted(set(runtime) - allowed_runtime_keys)
    if unexpected_runtime_keys:
        raise ContractError(
            "runtime contains unbound top-level fields: "
            f"{unexpected_runtime_keys}; record model-specific settings inside the "
            "condition or generation profile"
        )
    if runtime.get("required_selection_before_data") is not True:
        raise ContractError(
            "required_selection_before_data must be true before confirmation data "
            "are generated"
        )
    runtime_conditions = runtime.get("conditions")
    if not isinstance(runtime_conditions, Mapping) or set(runtime_conditions) != set(
        CONDITION_ROLES
    ):
        raise ContractError(
            "runtime conditions must contain exactly candidate_model and "
            "reference_model"
        )
    conditions = {
        role: _bind_condition(runtime_conditions[role], role=role)
        for role in CONDITION_ROLES
    }
    if (
        conditions["candidate_model"]["identity_sha256"]
        == conditions["reference_model"]["identity_sha256"]
    ):
        raise ContractError("candidate_model and reference_model identities must differ")
    generation_profile = _validate_generation_profile(
        runtime.get("generation_profile"), label="generation_profile"
    )

    source_index = Path(source_index_path).expanduser().resolve()
    if not source_index.is_file():
        raise ContractError("source overlap index is missing")
    source_value = load_json(source_index)
    if (
        not isinstance(source_value, Mapping)
        or source_value.get("kind") != "switchdoor_source_overlap_index"
        or not source_value.get("records")
    ):
        raise ContractError("source overlap index is empty or incompatible")
    runtime_roots = runtime.get("source_dataset_roots")
    indexed_roots = source_value.get("dataset_roots")
    if (
        not isinstance(runtime_roots, list)
        or not runtime_roots
        or any(not isinstance(item, str) for item in runtime_roots)
        or not isinstance(indexed_roots, list)
        or any(not isinstance(item, str) for item in indexed_roots)
    ):
        raise ContractError("runtime/source index dataset roots are malformed")
    resolved_runtime_roots = sorted(
        str(Path(item).expanduser().resolve()) for item in runtime_roots
    )
    resolved_index_roots = sorted(
        str(Path(item).expanduser().resolve()) for item in indexed_roots
    )
    if len(set(resolved_runtime_roots)) != len(resolved_runtime_roots):
        raise ContractError("runtime source_dataset_roots contains duplicates")
    if resolved_runtime_roots != resolved_index_roots:
        raise ContractError(
            "runtime source_dataset_roots differ from source-index origins"
        )
    live_source_value = _source_index_value(runtime_roots)
    if dict(source_value) != live_source_value:
        raise ContractError(
            "persisted source index differs from a live rebuild of the declared roots"
        )
    receipt_path, receipt_hash = _optional_receipt(
        runtime.get("source_training_receipt"), label="source_training_receipt"
    )
    completeness_attested = runtime.get("source_data_complete_attested")
    if completeness_attested is not True:
        raise ContractError(
            "explicitly attest that source_dataset_roots is complete"
        )
    attestation = runtime.get("source_data_attestation")
    if (
        not isinstance(attestation, str)
        or not attestation.strip()
        or _is_placeholder_text(attestation)
    ):
        raise ContractError(
            "source_data_attestation must record an actual explanation of source "
            "coverage before binding"
        )
    binding = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "experiment_config_sha256": config_sha256(config),
        "required_selection_before_data": True,
        "conditions": conditions,
        "generation_profile": generation_profile,
        "generation_profile_sha256": sha256_value(generation_profile),
        "source_dataset_roots": resolved_runtime_roots,
        "source_index_path": str(source_index),
        "source_index_sha256": sha256_file(source_index),
        "source_index_content_sha256": source_value["content_sha256"],
        "source_training_receipt_path": receipt_path,
        "source_training_receipt_sha256": receipt_hash,
        "source_data_attestation": attestation,
        "source_data_complete_attested": completeness_attested,
        "prompt_sha256": config["prompts"]["sha256"],
        "visual_condition_id": config["visual_interface"]["condition_id"],
    }
    binding["binding_sha256"] = sha256_value(binding)
    write_json(output_path, binding)
    return binding


def validate_runtime_binding(
    binding: Mapping[str, Any], *, check_artifacts: bool = True
) -> None:
    """Validate the frozen runtime identity before spending model compute."""

    config = load_config()
    if not isinstance(binding, Mapping):
        raise ContractError("runtime binding must be an object")
    reject_persisted_credentials(binding, location="binding")
    payload = {key: value for key, value in binding.items() if key != "binding_sha256"}
    if binding.get("binding_sha256") != sha256_value(payload):
        raise ContractError("runtime binding self-hash differs")
    if (
        binding.get("protocol_id") != config["protocol_id"]
        or binding.get("experiment_config_sha256") != config_sha256(config)
        or binding.get("prompt_sha256") != config["prompts"]["sha256"]
        or binding.get("visual_condition_id")
        != config["visual_interface"]["condition_id"]
    ):
        raise ContractError("runtime binding differs from the frozen scientific config")
    if binding.get("required_selection_before_data") is not True:
        raise ContractError("runtime binding does not attest pre-data model selection")

    conditions = binding.get("conditions")
    if not isinstance(conditions, Mapping) or set(conditions) != set(CONDITION_ROLES):
        raise ContractError(
            "runtime binding conditions must contain exactly candidate_model and "
            "reference_model"
        )
    bound_receipts: list[tuple[str, str]] = []
    expected_condition_keys = {
        "identity",
        "identity_sha256",
        "inference_interface",
        "inference_interface_sha256",
        "backend",
        "backend_sha256",
        "identity_receipt_path",
        "identity_receipt_sha256",
    }
    for role in CONDITION_ROLES:
        condition = _json_object(conditions[role], label=f"conditions.{role}")
        if set(condition) != expected_condition_keys:
            raise ContractError(
                f"bound conditions.{role} fields differ from the identity schema"
            )
        identity = _validate_identity(
            condition.get("identity"), label=f"conditions.{role}.identity"
        )
        interface = _validate_inference_interface(
            condition.get("inference_interface"),
            label=f"conditions.{role}.inference_interface",
        )
        backend = _validated_backend(
            condition.get("backend"), label=f"conditions.{role}.backend"
        )
        if (
            condition.get("identity_sha256") != sha256_value(identity)
            or condition.get("inference_interface_sha256")
            != sha256_value(interface)
            or condition.get("backend_sha256") != sha256_value(backend)
        ):
            raise ContractError(f"bound conditions.{role} object hash differs")
        identity_receipt_path = condition.get("identity_receipt_path")
        identity_receipt_hash = condition.get("identity_receipt_sha256")
        if identity_receipt_path is None and identity_receipt_hash is None:
            pass
        elif (
            isinstance(identity_receipt_path, str)
            and identity_receipt_path
            and isinstance(identity_receipt_hash, str)
            and identity_receipt_hash
        ):
            bound_receipts.append((identity_receipt_path, identity_receipt_hash))
        else:
            raise ContractError(
                f"conditions.{role} identity receipt path/hash are inconsistent"
            )

    if (
        conditions["candidate_model"].get("identity_sha256")
        == conditions["reference_model"].get("identity_sha256")
    ):
        raise ContractError("bound candidate and reference identities must differ")

    generation_profile = _validate_generation_profile(
        binding.get("generation_profile"), label="generation_profile"
    )
    if binding.get("generation_profile_sha256") != sha256_value(generation_profile):
        raise ContractError("generation_profile hash differs")

    source_roots = binding.get("source_dataset_roots")
    if (
        not isinstance(source_roots, list)
        or not source_roots
        or any(not isinstance(item, str) or not item for item in source_roots)
        or len(set(source_roots)) != len(source_roots)
        or source_roots != sorted(source_roots)
    ):
        raise ContractError("bound source_dataset_roots are malformed")
    if binding.get("source_data_complete_attested") is not True:
        raise ContractError("bound source-data completeness attestation is absent")
    source_attestation = binding.get("source_data_attestation")
    if source_attestation is not None and not isinstance(source_attestation, str):
        raise ContractError("bound source_data_attestation must be text or null")
    source_receipt_path = binding.get("source_training_receipt_path")
    source_receipt_hash = binding.get("source_training_receipt_sha256")
    if source_receipt_path is None and source_receipt_hash is None:
        pass
    elif (
        isinstance(source_receipt_path, str)
        and source_receipt_path
        and isinstance(source_receipt_hash, str)
        and source_receipt_hash
    ):
        bound_receipts.append((source_receipt_path, source_receipt_hash))
    else:
        raise ContractError("source training receipt path/hash are inconsistent")

    if not check_artifacts:
        return
    for receipt_path, expected_hash in bound_receipts:
        path = Path(receipt_path).expanduser().resolve()
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ContractError(f"current receipt differs from runtime binding: {path}")

    source_path = Path(
        str(binding.get("source_index_path", ""))
    ).expanduser().resolve()
    if not source_path.is_file() or sha256_file(source_path) != binding.get(
        "source_index_sha256"
    ):
        raise ContractError("current source index differs from runtime binding")
    source = load_json(source_path)
    if (
        not isinstance(source, Mapping)
        or source.get("content_sha256")
        != binding.get("source_index_content_sha256")
    ):
        raise ContractError("source-index content differs from runtime binding")
    indexed_roots = source.get("dataset_roots")
    if not isinstance(indexed_roots, list) or sorted(indexed_roots) != source_roots:
        raise ContractError("source-index origins differ from runtime binding")
    live_source = _source_index_value(source_roots)
    if dict(source) != live_source:
        raise ContractError(
            "persisted source index differs from a live rebuild of the bound roots"
        )
