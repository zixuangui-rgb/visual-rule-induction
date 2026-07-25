"""Strict protocol and environment-configuration loading."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping


PROTOCOL_ID = "qwen35-2b-switchdoor-rgb-lora-v1"
LOCK_FILENAME = "protocol.lock.json"
PROVENANCE_RECORD = "docs/PROVENANCE_AND_DECISIONS.zh.md"
IMPLEMENTATION_SCOPE = (
    "Native RGB history to a fixed two-field hidden rule, frozen baseline "
    "followed by language-side LoRA."
)


def experiment_root() -> Path:
    return Path(__file__).resolve().parents[2]


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scientific_contract_sha256(protocol: Mapping[str, Any]) -> str:
    """Hash scientific fields while excluding status and provenance packaging."""

    projection = {
        key: value
        for key, value in protocol.items()
        if key not in {"status", "provenance"}
    }
    return sha256_bytes(canonical_json_bytes(projection))


def validate_provenance(
    protocol: Mapping[str, Any],
    *,
    project_root: Path | None = None,
) -> dict[str, str]:
    """Validate the one self-contained decision record bound by the protocol."""

    provenance = _require_mapping(protocol.get("provenance"), "provenance")
    expected_keys = {
        "decision_record",
        "decision_record_sha256",
        "raw_sources_required_at_runtime",
        "implementation_scope",
    }
    if set(provenance) != expected_keys:
        raise ValueError(
            "provenance keys differ: "
            f"missing={sorted(expected_keys - set(provenance))}, "
            f"extra={sorted(set(provenance) - expected_keys)}"
        )
    if provenance.get("raw_sources_required_at_runtime") is not False:
        raise ValueError("raw meeting/plan sources must not be runtime dependencies")
    if provenance.get("implementation_scope") != IMPLEMENTATION_SCOPE:
        raise ValueError("provenance implementation_scope changed")

    relative = Path(str(provenance.get("decision_record", "")))
    if (
        relative.as_posix() != PROVENANCE_RECORD
        or relative.is_absolute()
        or ".." in relative.parts
    ):
        raise ValueError("provenance decision_record must be the in-repository record")
    expected_hash = provenance.get("decision_record_sha256")
    if not isinstance(expected_hash, str) or not re.fullmatch(
        r"[0-9a-f]{64}",
        expected_hash,
    ):
        raise ValueError("provenance decision_record_sha256 must be SHA-256")

    root = (project_root or experiment_root()).resolve(strict=True)
    unresolved_source = root / relative
    cursor = root
    for component in relative.parts:
        cursor = cursor / component
        if cursor.is_symlink():
            raise ValueError("provenance decision_record must not use symlinks")
    try:
        source = unresolved_source.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError("provenance decision_record is missing") from exc
    try:
        source.relative_to(root)
    except ValueError as exc:
        raise ValueError("provenance decision_record escapes project root") from exc
    if not source.is_file():
        raise ValueError("provenance decision_record must be a regular file")
    actual_hash = sha256_file(source)
    if actual_hash != expected_hash:
        raise ValueError(
            "provenance decision record hash mismatch: "
            f"expected {expected_hash}, got {actual_hash}"
        )
    return {relative.as_posix(): actual_hash}


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    return value


def _load_protocol_lock() -> Mapping[str, Any]:
    path = experiment_root() / "config" / LOCK_FILENAME
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "protocol_id",
        "canonical_json_sha256",
        "source_file_sha256",
        "scientific_contract_sha256",
        "state",
        "note",
    }:
        raise ValueError("protocol release lock schema changed")
    if value["schema_version"] != 1 or value["protocol_id"] != PROTOCOL_ID:
        raise ValueError("protocol release lock identity changed")
    for key in (
        "canonical_json_sha256",
        "source_file_sha256",
        "scientific_contract_sha256",
    ):
        digest = value[key]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid digest in protocol release lock: {key}")
    return value


def validate_protocol(
    protocol: Mapping[str, Any],
    *,
    enforce_release_lock: bool = True,
) -> None:
    required_top_level = {
        "protocol_id",
        "protocol_version",
        "status",
        "provenance",
        "claim_boundary",
        "model",
        "task",
        "data",
        "renderer",
        "prompts",
        "decoding",
        "gates",
        "lora",
        "controls",
        "probes",
        "metrics",
        "statistics",
        "execution",
    }
    if set(protocol) != required_top_level:
        raise ValueError(
            "protocol top-level keys differ: "
            f"missing={sorted(required_top_level - set(protocol))}, "
            f"extra={sorted(set(protocol) - required_top_level)}"
        )
    if protocol["protocol_id"] != PROTOCOL_ID:
        raise ValueError("unexpected protocol_id")
    if protocol["protocol_version"] != 1:
        raise ValueError("unexpected protocol_version")

    provenance = _require_mapping(protocol["provenance"], "provenance")
    expected_provenance_keys = {
        "decision_record",
        "decision_record_sha256",
        "raw_sources_required_at_runtime",
        "implementation_scope",
    }
    if set(provenance) != expected_provenance_keys:
        raise ValueError("protocol provenance schema changed")
    if (
        provenance.get("decision_record")
        != PROVENANCE_RECORD
        or not isinstance(provenance.get("decision_record_sha256"), str)
        or not re.fullmatch(
            r"[0-9a-f]{64}",
            str(provenance["decision_record_sha256"]),
        )
        or provenance.get("raw_sources_required_at_runtime") is not False
        or provenance.get("implementation_scope") != IMPLEMENTATION_SCOPE
    ):
        raise ValueError("self-contained provenance contract changed")

    model = _require_mapping(protocol["model"], "model")
    if not isinstance(model.get("model_id"), str) or "/" not in model["model_id"]:
        raise ValueError("formal model ID must be a repository identifier")
    if not isinstance(model.get("revision"), str) or not re.fullmatch(
        r"[0-9a-f]{40}", model["revision"]
    ):
        raise ValueError("formal model revision must be an exact Git commit")
    if model.get("fallback_model_allowed") is not False:
        raise ValueError("fallback model must remain disabled")
    if model.get("precision") != "bfloat16":
        raise ValueError("formal precision must remain bfloat16")
    if any(
        model.get(key) is not False
        for key in (
            "vision_encoder_trainable",
            "vision_connector_trainable",
            "embedding_trainable",
            "output_head_trainable",
        )
    ):
        raise ValueError("only a locked language-side LoRA may be trainable")
    processor = _require_mapping(
        model.get("processor_contract"),
        "model.processor_contract",
    )
    if (
        processor.get("fail_on_input_or_target_truncation") is not True
        or processor.get("packing") is not False
        or processor.get("preprocessor_config_and_chat_template_must_be_hashed")
        is not True
    ):
        raise ValueError("processor lock, no-truncation, and no-packing are required")

    task = _require_mapping(protocol["task"], "task")
    if (
        isinstance(task.get("grid_size"), bool)
        or not isinstance(task.get("grid_size"), int)
        or task["grid_size"] < 3
    ):
        raise ValueError("grid_size must be an integer of at least three")
    configs = _require_mapping(task.get("rule_configs"), "task.rule_configs")
    actual_configs = {
        (
            _require_mapping(value, f"rule_configs.{key}").get("switch_mapping"),
            _require_mapping(value, f"rule_configs.{key}").get("door_response"),
        )
        for key, value in configs.items()
    }
    expected_cross_product = {
        (mapping, response)
        for mapping in task["rule_fields"]["switch_mapping"]
        for response in task["rule_fields"]["door_response"]
    }
    if set(configs) != {"C0", "C1", "C2", "C3"}:
        raise ValueError("rule IDs must be C0-C3")
    if actual_configs != expected_cross_product or len(configs) != 4:
        raise ValueError("rule configs must be the full two-by-two cross product")
    history = _require_mapping(
        task.get("history_constraints"),
        "task.history_constraints",
    )
    for required_true in (
        "require_unique_compatible_rule",
        "require_terminal_public_state_equal_across_rules",
        "require_terminal_png_equal_across_rules",
        "diagnostic_path_must_avoid_doors_and_goal",
    ):
        if history.get(required_true) is not True:
            raise ValueError(f"history constraint must stay enabled: {required_true}")

    data = _require_mapping(protocol["data"], "data")
    if data.get("scenario_group_is_independent_unit") is not True:
        raise ValueError("scenario_group must remain the independent unit")
    if data.get("episodes_per_group") != len(configs):
        raise ValueError("every group must contain all four rule configurations")
    if (
        data.get("split_unit") != "scenario_group"
        or data.get("reject_whole_group_on_any_episode_failure") is not True
        or data.get("each_scenario_group_contains_all_rule_configs") is not True
    ):
        raise ValueError("group-level split and whole-group rejection are required")
    splits = _require_mapping(data.get("splits"), "data.splits")
    if set(splits) != {"calibration", "train", "dev", "final"}:
        raise ValueError("formal split names changed")
    for name, raw_split in splits.items():
        split = _require_mapping(raw_split, f"data.splits.{name}")
        groups = split.get("groups")
        episodes = split.get("episodes")
        if (
            isinstance(groups, bool)
            or not isinstance(groups, int)
            or groups < 0
            or episodes != groups * data["episodes_per_group"]
        ):
            raise ValueError(f"split episodes must equal groups*4: {name}")

    renderer = _require_mapping(protocol["renderer"], "renderer")
    if (
        renderer.get("metadata_allowed") is not False
        or renderer.get("text_overlay_allowed") is not False
        or renderer.get("width") != renderer.get("height")
    ):
        raise ValueError("renderer must be square, metadata-free, and text-free")

    decoding = _require_mapping(protocol["decoding"], "decoding")
    if decoding.get("retry_count") != 0 or decoding.get("do_sample") is not False:
        raise ValueError("formal generation must be deterministic with zero retry")
    if decoding.get("fresh_context_per_episode") is not True:
        raise ValueError("each episode must use a fresh context")

    lora = _require_mapping(protocol["lora"], "lora")
    if (
        lora.get("precision") != model.get("precision")
        or lora.get("rank") != 16
        or lora.get("effective_batch_size") != 16
        or lora.get("world_size_per_seed") != 1
        or lora.get("loss_scope") != "assistant_target_json_tokens_only"
    ):
        raise ValueError("formal LoRA scale, batch, precision, or loss changed")
    if (
        lora.get("optimizer") != "adamw_torch"
        or lora.get("optimizer_betas") != [0.9, 0.999]
        or lora.get("optimizer_epsilon") != 1e-08
        or lora.get("lr_scheduler") != "linear"
    ):
        raise ValueError("formal optimizer contract changed")
    target_policy = _require_mapping(
        lora.get("target_policy"),
        "lora.target_policy",
    )
    if target_policy.get("actual_module_names_must_be_locked") is not True:
        raise ValueError("exact LoRA target names must be locked before Stage A")

    controls = _require_mapping(protocol["controls"], "controls")
    strong_controls = controls.get("causal_negative_controls_for_signal_gate")
    if (
        controls.get("derive_from_same_final_episodes") is not True
        or strong_controls != ["blank_image", "final_frame_only", "cross_episode"]
        or "action_shuffle" not in controls.get("diagnostic_only_controls", [])
        or controls.get("cross_episode_group_derangement") is not True
        or controls.get("cross_episode_donor_rule_must_differ") is not True
    ):
        raise ValueError("formal negative-control contract changed")

    probes = _require_mapping(protocol["probes"], "probes")
    novelty = _require_mapping(
        probes.get("history_disjoint_transition_input_signature"),
        "probes.history_disjoint_transition_input_signature",
    )
    if (
        probes.get("private_probes_per_episode") != 20
        or probes.get("private_probes_are_not_independent_samples") is not True
        or probes.get("require_pairwise_rule_distinguishability") is not True
        or novelty
        != {
            "version": "switchdoor-transition-input-v1",
            "require_private_probes": True,
            "require_rule_use": True,
        }
    ):
        raise ValueError("private probe contract changed")

    metrics = _require_mapping(protocol["metrics"], "metrics")
    if metrics.get("fixed_final_denominator") != splits["final"]["episodes"]:
        raise ValueError("final metric denominator must match final episode count")
    statistics = _require_mapping(protocol["statistics"], "statistics")
    if (
        statistics.get("independent_unit") != "scenario_group"
        or statistics.get("bootstrap_resampling_unit") != "scenario_group"
    ):
        raise ValueError("statistics must resample scenario groups")

    execution = _require_mapping(protocol["execution"], "execution")
    if execution.get("stage_a_must_precede_any_optimizer_step") is not True:
        raise ValueError("Stage A must precede any optimizer step")
    if execution.get("overwrite_completed_stage_allowed") is not False:
        raise ValueError("completed formal stages cannot be overwritten")
    if (
        execution.get("formal_prediction_retry_allowed") is not False
        or execution.get("continue_to_g5_regardless_of_stage_a_accuracy") is not True
    ):
        raise ValueError("formal order or retry contract changed")

    if enforce_release_lock:
        release_lock = _load_protocol_lock()
        expected_scientific = release_lock["scientific_contract_sha256"]
        actual_scientific = scientific_contract_sha256(protocol)
        if actual_scientific != expected_scientific:
            raise ValueError(
                "scientific protocol contract differs from "
                "config/protocol.lock.json"
            )
        expected = release_lock["canonical_json_sha256"]
        actual = sha256_bytes(canonical_json_bytes(dict(protocol)))
        if actual != expected:
            raise ValueError(
                "protocol differs from config/protocol.lock.json; "
                "update the plan, protocol, docs, tests, and lock together"
            )


def load_protocol(path: Path | None = None) -> dict[str, Any]:
    protocol_path = path or experiment_root() / "config" / "protocol.json"
    release_lock = _load_protocol_lock()
    actual_source_hash = sha256_file(protocol_path)
    if actual_source_hash != release_lock["source_file_sha256"]:
        raise ValueError(
            "protocol source bytes differ from config/protocol.lock.json; "
            f"expected {release_lock['source_file_sha256']}, got {actual_source_hash}"
        )
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("protocol must be a JSON object")
    validate_protocol(value)
    validate_provenance(value, project_root=experiment_root())
    return value


ALLOWED_SERVER_TOP_LEVEL = {
    "schema_version",
    "python_executable",
    "repository_root",
    "model_cache_dir",
    "prepared_root",
    "runs_root",
    "network",
    "runtime",
    "scheduler",
    "change_control",
}

ALLOWED_SERVER_NESTED = {
    "network": {
        "allow_download_during_preparation",
        "offline_during_formal_run",
    },
    "runtime": {
        "visible_gpu_ids",
        "evaluation_gpu_id",
        "max_parallel_lora_jobs",
        "dataloader_workers",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "world_size_per_lora_job",
        "attention_implementation",
        "device_map_strategy",
        "gradient_checkpointing",
        "require_bfloat16",
        "expected_gpu_name_contains",
    },
    "scheduler": {"kind", "wall_clock_hours"},
    "change_control": {"approved_environment_deviations"},
}


def validate_server_config(value: Mapping[str, Any], protocol: Mapping[str, Any]) -> None:
    if set(value) != ALLOWED_SERVER_TOP_LEVEL:
        raise ValueError(
            "server config keys differ: "
            f"missing={sorted(ALLOWED_SERVER_TOP_LEVEL - set(value))}, "
            f"extra={sorted(set(value) - ALLOWED_SERVER_TOP_LEVEL)}"
        )
    if value.get("schema_version") != 1:
        raise ValueError("unsupported server config version")
    for section, allowed in ALLOWED_SERVER_NESTED.items():
        actual = _require_mapping(value[section], f"server.{section}")
        if set(actual) != allowed:
            raise ValueError(
                f"server.{section} keys differ: "
                f"missing={sorted(allowed - set(actual))}, "
                f"extra={sorted(set(actual) - allowed)}"
            )
    banned_scientific_keys = {
        "model",
        "model_id",
        "revision",
        "prompt",
        "learning_rate",
        "rank",
        "alpha",
        "seed",
        "splits",
        "threshold",
    }

    def walk(node: object, path: tuple[str, ...] = ()) -> None:
        if isinstance(node, dict):
            for key, child in node.items():
                if key in banned_scientific_keys:
                    raise ValueError(
                        "server config cannot override scientific field: "
                        + ".".join((*path, key))
                    )
                walk(child, (*path, key))
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, (*path, str(index)))

    walk(value)
    network = _require_mapping(value["network"], "server.network")
    if network.get("offline_during_formal_run") is not True:
        raise ValueError("formal execution must remain offline")
    runtime = _require_mapping(value["runtime"], "server.runtime")
    micro = runtime.get("micro_batch_size")
    accumulation = runtime.get("gradient_accumulation_steps")
    if not isinstance(micro, int) or isinstance(micro, bool) or micro <= 0:
        raise ValueError("micro_batch_size must be a positive integer")
    if (
        not isinstance(accumulation, int)
        or isinstance(accumulation, bool)
        or accumulation <= 0
    ):
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    world_size = runtime.get("world_size_per_lora_job")
    if world_size != protocol["lora"]["world_size_per_seed"]:
        raise ValueError("each LoRA seed must use the frozen single-GPU world size")
    effective = _require_mapping(protocol["lora"], "lora")["effective_batch_size"]
    if micro * accumulation * world_size != effective:
        raise ValueError(
            "server micro batch, accumulation, and world size must preserve "
            "effective batch size"
        )
    if runtime.get("max_parallel_lora_jobs") not in (1, 2, 3):
        raise ValueError("max_parallel_lora_jobs must be 1, 2, or 3")
    visible = runtime.get("visible_gpu_ids")
    evaluation_gpu = runtime.get("evaluation_gpu_id")
    if (
        not isinstance(visible, list)
        or not visible
        or len(set(visible)) != len(visible)
        or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in visible)
        or evaluation_gpu not in visible
    ):
        raise ValueError("visible_gpu_ids must be unique and contain evaluation_gpu_id")
    if runtime.get("attention_implementation") not in {
        "auto",
        "eager",
        "sdpa",
        "flash_attention_2",
    }:
        raise ValueError("unsupported attention implementation")
    if runtime.get("device_map_strategy") not in {"single_gpu", "explicit"}:
        raise ValueError("unsupported device map strategy")
    if runtime.get("require_bfloat16") is not True:
        raise ValueError("formal server must require bfloat16 capability")
    change_control = _require_mapping(
        value["change_control"],
        "server.change_control",
    )
    deviations = change_control.get("approved_environment_deviations")
    if (
        not isinstance(deviations, list)
        or len(deviations) != len(set(deviations))
        or any(
            not isinstance(item, str) or not item.strip()
            for item in deviations
        )
    ):
        raise ValueError(
            "approved_environment_deviations must be unique non-empty IDs"
        )


def load_server_config(
    path: Path,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("server config must be a JSON object")
    active_protocol = protocol or load_protocol()
    validate_server_config(value, active_protocol)
    return value
