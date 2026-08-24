"""Checkpoint-freeze and confirmation-opening contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import PROTOCOL_ID
from .config import (
    ContractError,
    config_sha256,
    experiment_root,
    load_config,
    read_json,
    read_jsonl,
    registered_checkpoint_keys,
    sha256_file,
    sha256_value,
)
from .identity import implementation_identity_sha256
from .training import trainable_state_schema, validate_formal_training_summary

REFERENCE_IDENTITY_FILES = (
    "config/experiment.json",
    "EXPERIMENT_PROTOCOL.zh.md",
)


def _shared_scientific_dependency_paths() -> tuple[Path, ...]:
    """Resolve the physical transition and renderer sources actually imported at runtime."""

    from visual_rule_baseline import core, renderer

    paths: list[Path] = []
    for module in (core, renderer):
        raw = getattr(module, "__file__", None)
        if not isinstance(raw, str) or not raw:
            raise ContractError("shared scientific dependency lacks a source path")
        paths.append(Path(raw))
    return tuple(paths)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def build_implementation_identity(
    prompt_path: str | Path,
    *,
    implementation_paths: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Bind the actual prompt and inference/scoring files before confirmation."""

    prompt = Path(prompt_path).resolve()
    if not prompt.is_file():
        raise ContractError("frozen prompt file is missing")
    root = experiment_root()
    selected = (
        tuple((root / "src").rglob("*.py"))
        + tuple(root / path for path in REFERENCE_IDENTITY_FILES)
        + _shared_scientific_dependency_paths()
        + tuple(Path(path) for path in (implementation_paths or ()))
    )
    resolved = sorted({path.resolve() for path in selected}, key=str)
    if not resolved or any(not path.is_file() for path in resolved):
        raise ContractError("inference/scoring implementation file set is empty or missing")
    files = [{"path": str(path), "sha256": sha256_file(path)} for path in resolved]
    payload = {
        "prompt": {"path": str(prompt), "sha256": sha256_file(prompt)},
        "implementation_files": files,
    }
    payload["aggregate_sha256"] = implementation_identity_sha256(
        payload["prompt"]["sha256"],
        (row["sha256"] for row in files),
    )
    return payload


def _validate_implementation_identity(identity: Any) -> dict[str, Any]:
    if not isinstance(identity, Mapping):
        raise ContractError("checkpoint registry lacks implementation identity")
    prompt = identity.get("prompt")
    files = identity.get("implementation_files")
    if not isinstance(prompt, Mapping) or not isinstance(files, list) or not files:
        raise ContractError("implementation identity prompt/file set is malformed")
    prompt_path = prompt.get("path")
    prompt_digest = prompt.get("sha256")
    if (
        not isinstance(prompt_path, str)
        or not _is_sha256(prompt_digest)
        or sha256_file(prompt_path) != prompt_digest
    ):
        raise ContractError("frozen prompt identity differs")
    normalized_files: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in files:
        if not isinstance(row, Mapping):
            raise ContractError("implementation identity file row is malformed")
        path = row.get("path")
        digest = row.get("sha256")
        if (
            not isinstance(path, str)
            or path in seen
            or not _is_sha256(digest)
            or sha256_file(path) != digest
        ):
            raise ContractError("frozen inference/scoring file identity differs")
        seen.add(path)
        normalized_files.append({"path": path, "sha256": str(digest)})
    payload = {
        "prompt": {"path": prompt_path, "sha256": str(prompt_digest)},
        "implementation_files": normalized_files,
    }
    if identity.get("aggregate_sha256") != implementation_identity_sha256(
        str(prompt_digest),
        (row["sha256"] for row in normalized_files),
    ):
        raise ContractError("implementation aggregate digest differs")
    return {**payload, "aggregate_sha256": identity["aggregate_sha256"]}


def _load_checkpoint_payload(path: Path) -> Mapping[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("checkpoint freeze requires PyTorch") from exc
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # pragma: no cover - compatible older server PyTorch
        state = torch.load(path, map_location="cpu")
    except Exception as exc:
        raise ContractError(f"checkpoint payload cannot be loaded: {path}") from exc
    if not isinstance(state, Mapping):
        raise ContractError("checkpoint payload must be one mapping")
    return state


def _validate_model_identity(
    identity: Any,
    *,
    family: str,
    seed: int,
    config: Mapping[str, Any],
) -> Mapping[str, Any]:
    if not isinstance(identity, Mapping) or not identity:
        raise ContractError("checkpoint lacks model identity")
    if identity.get("initialization_seed") != int(seed):
        raise ContractError("checkpoint model initialization seed differs")
    if family == "compact":
        if identity.get("family") != "compact" or not isinstance(identity.get("device"), str):
            raise ContractError("compact checkpoint model identity differs")
        return identity
    scope = identity.get("trainable_scope")
    projector_contract = identity.get("projector_contract")
    expected_projector_contract = {
        field: config["projector"][field]
        for field in (
            "latent_dim",
            "patch_count",
            "soft_tokens_per_frame",
            "attention_heads",
            "mlp_width",
            "dropout",
        )
    }
    hidden_size = identity.get("llm_hidden_size")
    layer_count = identity.get("num_hidden_layers")
    target_names = identity.get("lora_targets")
    allowed_target_suffixes = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    valid_target_coverage = False
    if isinstance(target_names, list):
        from .models import validate_language_lora_target_coverage

        try:
            validate_language_lora_target_coverage(
                target_names,
                num_hidden_layers=int(config["language_model"]["num_hidden_layers"]),
                full_attention_layers=config["language_model"]["full_attention_layers"],
            )
        except (ContractError, TypeError, ValueError):
            pass
        else:
            valid_target_coverage = True
    if (
        identity.get("registered_model_id") != config["language_model"]["model_id"]
        or identity.get("registered_revision") != config["language_model"]["revision"]
        or identity.get("scientific_state")
        != "frozen_base_embedding_lm_head_plus_projector_rank16_language_lora"
        or identity.get("runtime_source_mode")
        not in {"registered_remote", "verified_local_snapshot"}
        or (
            identity.get("runtime_source_mode") == "verified_local_snapshot"
            and identity.get("resolved_local_snapshot_revision")
            != config["language_model"]["revision"]
        )
        or identity.get("dtype") not in {"bfloat16", "float32"}
        or hidden_size != int(config["language_model"]["text_hidden_size"])
        or layer_count != int(config["language_model"]["num_hidden_layers"])
        or projector_contract != expected_projector_contract
        or not isinstance(target_names, list)
        or not target_names
        or not valid_target_coverage
        or len(set(target_names)) != len(target_names)
        or any(
            not isinstance(name, str)
            or not name
            or name.split(".")[-1] not in allowed_target_suffixes
            or any(
                marker in name.lower()
                for marker in ("vision", "visual", "merger", "connector", "projector", "lm_head")
            )
            for name in target_names
        )
        or not isinstance(scope, Mapping)
        or scope.get("lora_rank") != int(config["training"]["lora"]["rank"])
        or not isinstance(scope.get("projector_parameter_count"), int)
        or scope["projector_parameter_count"] <= 0
        or not isinstance(scope.get("lora_parameter_count"), int)
        or scope["lora_parameter_count"] <= 0
        or not isinstance(scope.get("projector_parameter_names"), list)
        or not scope["projector_parameter_names"]
        or not isinstance(scope.get("lora_parameter_names"), list)
        or not scope["lora_parameter_names"]
        or not isinstance(scope.get("trainable_parameter_names"), list)
        or not scope["trainable_parameter_names"]
    ):
        raise ContractError("Qwen checkpoint model/revision/trainable-scope identity differs")
    return identity


@lru_cache(maxsize=8)
def _expected_projector_state_contract(
    llm_hidden_size: int,
    latent_dim: int,
    patch_count: int,
    soft_tokens_per_frame: int,
    attention_heads: int,
    mlp_width: int,
    dropout: float,
) -> dict[str, Any]:
    """Build the registered projector once and retain only its independent schema."""

    from .projector import LatentResamplerProjector

    projector = LatentResamplerProjector(
        llm_hidden_size=llm_hidden_size,
        latent_dim=latent_dim,
        patch_count=patch_count,
        soft_tokens_per_frame=soft_tokens_per_frame,
        attention_heads=attention_heads,
        mlp_width=mlp_width,
        dropout=dropout,
    )
    state = projector.state_dict()
    return {
        "shapes": {name: list(tensor.shape) for name, tensor in sorted(state.items())},
        "parameter_names": sorted(f"projector.{name}" for name, _ in projector.named_parameters()),
        "parameter_count": sum(parameter.numel() for parameter in projector.parameters()),
    }


def _validate_qwen_checkpoint_state(
    *,
    projector_state: Mapping[str, Any],
    lora_state: Mapping[str, Any],
    identity: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    """Close checkpoint tensor names, ranks and counts against the loaded-model identity."""

    projector_config = config["projector"]
    expected_projector = _expected_projector_state_contract(
        int(identity["llm_hidden_size"]),
        int(projector_config["latent_dim"]),
        int(projector_config["patch_count"]),
        int(projector_config["soft_tokens_per_frame"]),
        int(projector_config["attention_heads"]),
        int(projector_config["mlp_width"]),
        float(projector_config["dropout"]),
    )
    observed_projector_shapes = {
        str(name): list(tensor.shape) for name, tensor in sorted(projector_state.items())
    }
    if observed_projector_shapes != expected_projector["shapes"]:
        raise ContractError("Qwen projector checkpoint does not match the registered builder")

    scope = identity["trainable_scope"]
    actual_projector_names = sorted(f"projector.{name}" for name in projector_state)
    actual_lora_names = sorted(f"base_model.{name}" for name in lora_state)
    actual_trainable_names = sorted(actual_projector_names + actual_lora_names)
    if (
        scope.get("projector_parameter_names") != actual_projector_names
        or scope.get("lora_parameter_names") != actual_lora_names
        or scope.get("trainable_parameter_names") != actual_trainable_names
        or scope.get("projector_parameter_count") != expected_projector["parameter_count"]
        or scope.get("projector_parameter_names") != expected_projector["parameter_names"]
        or scope.get("lora_parameter_count")
        != sum(int(tensor.numel()) for tensor in lora_state.values())
    ):
        raise ContractError("Qwen checkpoint state does not close against trainable scope")

    rank = int(config["training"]["lora"]["rank"])
    target_names = tuple(str(name) for name in identity["lora_targets"])
    target_kinds: dict[str, set[str]] = {name: set() for name in target_names}
    for name, tensor in lora_state.items():
        lowered = str(name).lower()
        if ".lora_a." in lowered:
            kind = "A"
            rank_matches = tensor.ndim == 2 and int(tensor.shape[0]) == rank
        elif ".lora_b." in lowered:
            kind = "B"
            rank_matches = tensor.ndim == 2 and int(tensor.shape[1]) == rank
        else:
            raise ContractError("Qwen checkpoint contains a non-LoRA trainable name")
        matches = [target for target in target_names if f"{target}.lora_" in str(name)]
        if not rank_matches or len(matches) != 1 or kind in target_kinds[matches[0]]:
            raise ContractError("Qwen LoRA tensor rank, target or adapter pairing differs")
        target_kinds[matches[0]].add(kind)
    if any(kinds != {"A", "B"} for kinds in target_kinds.values()):
        raise ContractError("Qwen checkpoint lacks one A/B LoRA pair per registered target")


def _validate_compact_checkpoint_state(
    state: Mapping[str, Any],
    *,
    seed: int,
    config: Mapping[str, Any],
) -> None:
    """Strict-load compact state into the actual registered diagnostic builder."""

    from .models import build_compact_policy_from_config

    model = build_compact_policy_from_config(config, initialization_seed=seed)
    try:
        loaded = model.load_state_dict(dict(state), strict=True)
    except RuntimeError as exc:
        raise ContractError("compact checkpoint does not match the registered builder") from exc
    if loaded.missing_keys or loaded.unexpected_keys:
        raise ContractError("compact checkpoint did not strict-load into the registered builder")


def _inspect_checkpoint_artifact(
    checkpoint_dir: str | Path,
    *,
    recipe: str,
    seed: int,
    config: Mapping[str, Any],
    prompt_sha256: str,
) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    checkpoint = root / "checkpoint.pt"
    receipt_path = root / "training_receipt.json"
    if not checkpoint.is_file() or not receipt_path.is_file():
        raise ContractError(f"checkpoint or receipt is missing: {recipe}/{seed}")
    receipt = read_json(receipt_path)
    if not isinstance(receipt, Mapping):
        raise ContractError(f"training receipt is malformed: {recipe}/{seed}")
    family = str(config["recipes"][recipe]["family"])
    expected_header = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "recipe": recipe,
        "seed": int(seed),
        "final_epoch": int(config["training"]["epochs"]),
        "config_sha256": sha256_value(config),
        "model_family": family,
    }
    if any(receipt.get(key) != value for key, value in expected_header.items()):
        raise ContractError(f"training receipt header differs: {recipe}/{seed}")
    checkpoint_digest = sha256_file(checkpoint)
    if (
        receipt.get("checkpoint_file") != checkpoint.name
        or receipt.get("checkpoint_sha256") != checkpoint_digest
    ):
        raise ContractError(f"training receipt checkpoint binding differs: {recipe}/{seed}")
    summary = receipt.get("training_summary")
    if not isinstance(summary, Mapping):
        raise ContractError(f"training summary is missing: {recipe}/{seed}")
    validate_formal_training_summary(
        summary,
        recipe_name=recipe,
        seed=seed,
        config=config,
    )
    if summary.get("prompt_sha256") != prompt_sha256:
        raise ContractError(f"checkpoint used a different prompt: {recipe}/{seed}")
    records_path = summary.get("training_records_path")
    if not isinstance(records_path, str) or sha256_file(records_path) != summary.get(
        "training_records_sha256"
    ):
        raise ContractError(f"training data bytes differ: {recipe}/{seed}")
    model_identity = _validate_model_identity(
        receipt.get("model_identity"),
        family=family,
        seed=seed,
        config=config,
    )
    state = _load_checkpoint_payload(checkpoint)
    if any(state.get(key) != value for key, value in expected_header.items()):
        raise ContractError(f"checkpoint internal header differs: {recipe}/{seed}")
    state_key = "compact_state" if family == "compact" else None
    expected_state_keys = {*expected_header}
    if state_key is not None:
        expected_state_keys.add(state_key)
        payloads = (state.get(state_key),)
    else:
        expected_state_keys.update(("projector_state", "lora_state"))
        payloads = (state.get("projector_state"), state.get("lora_state"))
    if set(state) != expected_state_keys or any(
        not isinstance(payload, Mapping) or not payload for payload in payloads
    ):
        raise ContractError(f"checkpoint trainable state sections differ: {recipe}/{seed}")
    sections = (
        {"compact_state": state["compact_state"]}
        if family == "compact"
        else {
            "projector_state": state["projector_state"],
            "lora_state": state["lora_state"],
        }
    )
    if receipt.get("trainable_state_schema") != trainable_state_schema(sections):
        raise ContractError(f"checkpoint trainable-state schema differs: {recipe}/{seed}")
    if family == "compact":
        _validate_compact_checkpoint_state(state["compact_state"], seed=seed, config=config)
    else:
        _validate_qwen_checkpoint_state(
            projector_state=state["projector_state"],
            lora_state=state["lora_state"],
            identity=model_identity,
            config=config,
        )
    initial = summary.get("initial_trainable_state_sha256")
    if not _is_sha256(initial):
        raise ContractError(f"checkpoint lacks initialization digest: {recipe}/{seed}")
    return {
        "recipe": recipe,
        "seed": int(seed),
        "family": family,
        "final_epoch": int(receipt["final_epoch"]),
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_digest,
        "training_receipt_path": str(receipt_path.resolve()),
        "training_receipt_sha256": sha256_file(receipt_path),
        "initial_trainable_state_sha256": initial,
        "training_records_sha256": summary["training_records_sha256"],
        "training_latent_manifest_sha256": summary["training_latent_manifest_sha256"],
        "training_implementation_identity_sha256": summary[
            "training_implementation_identity_sha256"
        ],
    }


def _jsonl_files(paths: Sequence[str | Path]) -> tuple[Path, ...]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        selected = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        if not selected or any(not candidate.is_file() for candidate in selected):
            raise ContractError(f"dev result path has no JSONL files: {path}")
        files.extend(candidate.resolve() for candidate in selected)
    if len(set(files)) != len(files):
        raise ContractError("dev result file list contains duplicates")
    return tuple(files)


_CHECKPOINT_SCIENTIFIC_FIELDS = (
    "recipe",
    "seed",
    "family",
    "final_epoch",
    "checkpoint_sha256",
    "training_receipt_sha256",
    "initial_trainable_state_sha256",
    "training_records_sha256",
    "training_latent_manifest_sha256",
    "training_implementation_identity_sha256",
)


def checkpoint_grid_scientific_sha256(checkpoints: Mapping[str, Any]) -> str:
    """Digest the complete registered cell identities without binding server paths."""

    payload: dict[str, dict[str, dict[str, Any]]] = {}
    for recipe in sorted(checkpoints):
        seed_grid = checkpoints[recipe]
        if not isinstance(seed_grid, Mapping):
            raise ContractError("checkpoint grid contains a malformed recipe")
        payload[str(recipe)] = {}
        for seed in sorted(seed_grid, key=str):
            entry = seed_grid[seed]
            if not isinstance(entry, Mapping):
                raise ContractError("scientific checkpoint grid must be complete")
            payload[str(recipe)][str(seed)] = {
                field: entry.get(field) for field in _CHECKPOINT_SCIENTIFIC_FIELDS
            }
    return sha256_value(payload)


def registry_scientific_sha256(registry: Mapping[str, Any]) -> str:
    """Stable pre-exposure registry identity, excluding mutable open-state fields."""

    implementation = registry.get("implementation_identity")
    dev = registry.get("dev_completion")
    checkpoints = registry.get("checkpoints")
    if (
        not isinstance(implementation, Mapping)
        or not isinstance(dev, Mapping)
        or not isinstance(checkpoints, Mapping)
    ):
        raise ContractError("registry scientific identity inputs are malformed")
    prompt = implementation.get("prompt")
    files = implementation.get("implementation_files")
    if not isinstance(prompt, Mapping) or not isinstance(files, list):
        raise ContractError("registry implementation identity is malformed")
    implementation_file_digests = []
    for row in files:
        if not isinstance(row, Mapping) or not _is_sha256(row.get("sha256")):
            raise ContractError("registry implementation file identity is malformed")
        implementation_file_digests.append(str(row["sha256"]))

    def file_digests(field: str) -> list[str]:
        rows = dev.get(field)
        if not isinstance(rows, list):
            raise ContractError(f"dev completion lacks {field}")
        digests: list[str] = []
        for row in rows:
            if not isinstance(row, Mapping) or not _is_sha256(row.get("sha256")):
                raise ContractError(f"dev completion {field} identity is malformed")
            digests.append(str(row["sha256"]))
        return sorted(digests)

    def label_digest(field: str) -> str:
        row = dev.get(field)
        if not isinstance(row, Mapping) or not _is_sha256(row.get("sha256")):
            raise ContractError(f"dev completion lacks {field} identity")
        return str(row["sha256"])

    grid_digest = checkpoint_grid_scientific_sha256(checkpoints)
    payload = {
        "schema_version": 1,
        "protocol_id": registry.get("protocol_id"),
        "config_sha256": registry.get("config_sha256"),
        "source_commit": registry.get("source_commit"),
        "frozen_at_utc": registry.get("frozen_at_utc"),
        "implementation": {
            "prompt_sha256": prompt.get("sha256"),
            "implementation_file_sha256": sorted(implementation_file_digests),
        },
        "dev_completion": {
            "status": dev.get("status"),
            "decision_rows": dev.get("decision_rows"),
            "episode_rows": dev.get("episode_rows"),
            "decision_label_sha256": label_digest("decision_labels"),
            "episode_label_sha256": label_digest("episode_labels"),
            "decision_result_sha256": file_digests("decision_files"),
            "episode_result_sha256": file_digests("episode_files"),
            "decision_latent_manifest_sha256": dev.get("decision_latent_manifest_sha256"),
            "episode_online_encoder_identity_sha256": dev.get(
                "episode_online_encoder_identity_sha256"
            ),
        },
        "checkpoint_grid_sha256": grid_digest,
    }
    return sha256_value(payload)


def _validate_dev_decision_output(row: Mapping[str, Any]) -> None:
    """Reject an empty-shell OK row while preserving registered model failures."""

    from .scoring import _valid_prediction

    status = row.get("status")
    if status == "OK":
        if _valid_prediction(row)[0] is None:
            raise ContractError("dev decision OK row has an invalid candidate-score payload")
        return
    if (
        status != "MODEL_FAILURE"
        or not isinstance(row.get("failure_type"), str)
        or not row["failure_type"].strip()
        or row.get("candidate_log_scores") is not None
        or row.get("predicted_action") is not None
    ):
        raise ContractError("dev decision model-failure row is malformed")


def _validate_dev_episode_output(
    row: Mapping[str, Any],
    *,
    scenario: Any,
    condition: str,
    action_cap: int,
) -> None:
    """Validate the produced episode interface without turning dev into model selection."""

    from visual_rule_baseline.core import Action, RuleConfig

    from .planning import response_flip
    from .scoring import _valid_prediction

    status = row.get("status")
    failure_type = row.get("failure_type")
    if status == "OK":
        if failure_type is not None:
            raise ContractError("dev episode OK row reports a failure type")
    elif status != "MODEL_FAILURE" or not isinstance(failure_type, str) or not failure_type.strip():
        raise ContractError("dev episode model-failure row is malformed")
    raw_actions = row.get("actions")
    if status == "OK" and isinstance(raw_actions, list) and not raw_actions:
        raise ContractError("dev episode OK row must contain at least one action")
    try:
        if not isinstance(raw_actions, list) or len(raw_actions) > action_cap:
            raise ValueError
        actions = tuple(Action(action) for action in raw_actions)
        score_trace = row.get("candidate_score_trace")
        if not isinstance(score_trace, list) or len(score_trace) != len(actions):
            raise ValueError
        for step_index, (trace_row, action) in enumerate(zip(score_trace, actions, strict=True)):
            if not isinstance(trace_row, Mapping) or trace_row.get("step") != step_index:
                raise ValueError
            predicted, _ = _valid_prediction(
                {
                    "status": "OK",
                    "candidate_log_scores": trace_row.get("candidate_log_scores"),
                    "predicted_action": trace_row.get("predicted_action"),
                }
            )
            if predicted != action.value:
                raise ValueError
        statuses = row.get("factual_statuses")
        states = row.get("trace_world_states")
        frame_digests = row.get("observed_frame_png_sha256")
        if (
            not isinstance(statuses, list)
            or len(statuses) != len(actions)
            or any(item not in {"active", "terminated"} for item in statuses)
            or not isinstance(states, list)
            or len(states) != len(actions) + 1
            or any(not isinstance(state, Mapping) for state in states)
            or not isinstance(frame_digests, list)
            or len(frame_digests) != len(actions) + 1
            or any(not _is_sha256(digest) for digest in frame_digests)
            or not isinstance(row.get("observed_success"), bool)
        ):
            raise ValueError
        supplied = RuleConfig.from_public_mapping(row["supplied_transition_rule"])
        environment = RuleConfig.from_public_mapping(row["environment_transition_rule"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("dev episode output schema is malformed") from exc
    expected = scenario.rule if condition == "correct_rule" else response_flip(scenario.rule)
    if (
        supplied != expected
        or environment != scenario.rule
        or row.get("environment_uses_gold_rule") is not True
    ):
        raise ContractError("dev episode supplied/environment rule contract differs")


def _build_dev_completion(
    decision_paths: Sequence[str | Path],
    episode_paths: Sequence[str | Path],
    *,
    decision_labels_path: str | Path,
    episode_labels_path: str | Path,
    config: Mapping[str, Any],
    grid: Mapping[str, Mapping[str, Mapping[str, Any]]],
    implementation: Mapping[str, Any],
) -> dict[str, Any]:
    from .data import load_decision_records, load_episode_scenarios

    decision_files = _jsonl_files(decision_paths)
    episode_files = _jsonl_files(episode_paths)
    decision_rows = [row for path in decision_files for row in read_jsonl(path)]
    episode_rows = [row for path in episode_files for row in read_jsonl(path)]
    decision_label_path = Path(decision_labels_path).resolve()
    episode_label_path = Path(episode_labels_path).resolve()
    decision_labels = load_decision_records(
        decision_label_path,
        max_actions=int(config["public_input"]["maximum_actions"]),
    )
    episode_labels = load_episode_scenarios(
        episode_label_path,
        max_actions=int(config["design"]["episode_panel"]["action_cap"]),
    )
    seeds = tuple(int(seed) for seed in config["training"]["seeds"])
    expected_roots = int(config["design"]["splits"]["dev"]["roots"])
    expected_decisions_per_cell = int(config["design"]["splits"]["dev"]["roots"]) * int(
        config["design"]["decisions_per_root"]
    )
    expected_episodes_per_cell = (
        int(config["design"]["splits"]["dev"]["roots"])
        * int(config["design"]["episode_panel"]["scenarios_per_root"])
        * len(config["design"]["episode_panel"]["conditions"])
    )
    decision_label_by_id = {record.sample_id: record for record in decision_labels}
    episode_label_by_id = {scenario.episode_id: scenario for scenario in episode_labels}
    decision_label_ids = set(decision_label_by_id)
    episode_label_ids = set(episode_label_by_id)
    decision_label_roots = {record.root_id for record in decision_labels}
    episode_label_roots = {scenario.root_id for scenario in episode_labels}
    if (
        len(decision_labels) != expected_decisions_per_cell
        or len(episode_labels)
        != expected_roots * int(config["design"]["episode_panel"]["scenarios_per_root"])
        or len(decision_label_roots) != expected_roots
        or decision_label_roots != episode_label_roots
        or any(record.split != "dev" for record in decision_labels)
        or any(scenario.split != "dev" for scenario in episode_labels)
    ):
        raise ContractError("dev private labels have the wrong split, roots or denominator")
    prompt_digest = str(implementation["prompt"]["sha256"])
    implementation_digest = str(implementation["aggregate_sha256"])
    decision_counts: dict[tuple[str, int], int] = {}
    decision_samples: dict[tuple[str, int], set[str]] = {}
    decision_ids: set[tuple[str, int, str]] = set()
    latent_digests: set[str] = set()
    for row in decision_rows:
        try:
            recipe = str(row["recipe"])
            seed = int(row["seed"])
            sample_id = str(row["sample_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("dev decision row identity is malformed") from exc
        key = (recipe, seed, sample_id)
        if key in decision_ids:
            raise ContractError("dev decision rows contain a duplicate")
        decision_ids.add(key)
        label = decision_label_by_id.get(sample_id)
        if (
            row.get("protocol_id") != PROTOCOL_ID
            or row.get("split") != "dev"
            or label is None
            or row.get("root_id") != label.root_id
            or row.get("panel") != label.panel
            or row.get("pair_id") != label.pair_id
            or recipe not in grid
            or str(seed) not in grid[recipe]
            or row.get("checkpoint_sha256") != grid[recipe][str(seed)]["checkpoint_sha256"]
            or row.get("prompt_sha256") != prompt_digest
            or row.get("implementation_identity_sha256") != implementation_digest
            or row.get("status") not in {"OK", "MODEL_FAILURE"}
            or not _is_sha256(row.get("latent_manifest_sha256"))
        ):
            raise ContractError("dev decision row differs from its frozen cell identity")
        _validate_dev_decision_output(row)
        decision_counts[(recipe, seed)] = decision_counts.get((recipe, seed), 0) + 1
        decision_samples.setdefault((recipe, seed), set()).add(sample_id)
        latent_digests.add(str(row["latent_manifest_sha256"]))
    expected_cells = {(recipe, seed) for recipe in config["recipes"] for seed in seeds}
    if set(decision_counts) != expected_cells or any(
        count != expected_decisions_per_cell for count in decision_counts.values()
    ):
        raise ContractError("dev decision completion grid or denominator differs")
    if any(samples != decision_label_ids for samples in decision_samples.values()):
        raise ContractError("a dev decision cell does not exactly cover the private labels")
    training_latents = {
        str(entry["training_latent_manifest_sha256"])
        for recipe_grid in grid.values()
        for entry in recipe_grid.values()
    }
    if len(latent_digests) != 1 or latent_digests != training_latents:
        raise ContractError("dev decisions did not use the matched frozen latent cache")

    episode_counts: dict[int, int] = {}
    episode_samples: dict[int, set[tuple[str, str]]] = {}
    episode_ids: set[tuple[int, str, str]] = set()
    encoder_digests: set[str] = set()
    for row in episode_rows:
        try:
            seed = int(row["seed"])
            episode_id = str(row["episode_id"])
            condition = str(row["condition"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("dev episode row identity is malformed") from exc
        key = (seed, episode_id, condition)
        if key in episode_ids:
            raise ContractError("dev episode rows contain a duplicate")
        episode_ids.add(key)
        scenario = episode_label_by_id.get(episode_id)
        entry = grid.get("qwen_full", {}).get(str(seed))
        if (
            row.get("protocol_id") != PROTOCOL_ID
            or row.get("split") != "dev"
            or scenario is None
            or row.get("root_id") != scenario.root_id
            or row.get("recipe") != "qwen_full"
            or entry is None
            or row.get("checkpoint_sha256") != entry["checkpoint_sha256"]
            or row.get("prompt_sha256") != prompt_digest
            or row.get("implementation_identity_sha256") != implementation_digest
            or row.get("status") not in {"OK", "MODEL_FAILURE"}
            or condition not in config["design"]["episode_panel"]["conditions"]
            or not _is_sha256(row.get("online_encoder_identity_sha256"))
        ):
            raise ContractError("dev episode row differs from its frozen cell identity")
        _validate_dev_episode_output(
            row,
            scenario=scenario,
            condition=condition,
            action_cap=int(config["design"]["episode_panel"]["action_cap"]),
        )
        episode_counts[seed] = episode_counts.get(seed, 0) + 1
        episode_samples.setdefault(seed, set()).add((episode_id, condition))
        encoder_digests.add(str(row["online_encoder_identity_sha256"]))
    if set(episode_counts) != set(seeds) or any(
        count != expected_episodes_per_cell for count in episode_counts.values()
    ):
        raise ContractError("dev episode completion grid or denominator differs")
    expected_episode_samples = {
        (episode_id, str(condition))
        for episode_id in episode_label_ids
        for condition in config["design"]["episode_panel"]["conditions"]
    }
    if any(samples != expected_episode_samples for samples in episode_samples.values()):
        raise ContractError("a dev episode seed does not exactly cover labels x conditions")
    if len(encoder_digests) != 1:
        raise ContractError("dev episodes used unmatched online encoder identities")
    return {
        "status": "PASS",
        "decision_rows": len(decision_rows),
        "episode_rows": len(episode_rows),
        "prompt_sha256": prompt_digest,
        "implementation_identity_sha256": implementation_digest,
        "decision_latent_manifest_sha256": next(iter(latent_digests)),
        "episode_online_encoder_identity_sha256": next(iter(encoder_digests)),
        "decision_labels": {
            "path": str(decision_label_path),
            "sha256": sha256_file(decision_label_path),
            "rows": len(decision_labels),
            "roots": len(decision_label_roots),
        },
        "episode_labels": {
            "path": str(episode_label_path),
            "sha256": sha256_file(episode_label_path),
            "rows": len(episode_labels),
            "roots": len(episode_label_roots),
        },
        "decision_files": [
            {"path": str(path), "sha256": sha256_file(path)} for path in decision_files
        ],
        "episode_files": [
            {"path": str(path), "sha256": sha256_file(path)} for path in episode_files
        ],
    }


def _validate_dev_completion_receipt(
    raw: Any,
    *,
    config: Mapping[str, Any],
    implementation: Mapping[str, Any],
    verify_files: bool,
) -> None:
    if not isinstance(raw, Mapping) or raw.get("status") != "PASS":
        raise ContractError("checkpoint registry lacks a passing dev completion receipt")
    expected_decisions = (
        int(config["design"]["splits"]["dev"]["roots"])
        * int(config["design"]["decisions_per_root"])
        * int(config["training"]["checkpoint_count"])
    )
    expected_episodes = (
        int(config["design"]["splits"]["dev"]["roots"])
        * int(config["design"]["episode_panel"]["scenarios_per_root"])
        * len(config["design"]["episode_panel"]["conditions"])
        * len(config["training"]["seeds"])
    )
    if (
        raw.get("decision_rows") != expected_decisions
        or raw.get("episode_rows") != expected_episodes
        or raw.get("prompt_sha256") != implementation["prompt"]["sha256"]
        or raw.get("implementation_identity_sha256") != implementation["aggregate_sha256"]
        or not _is_sha256(raw.get("decision_latent_manifest_sha256"))
        or not _is_sha256(raw.get("episode_online_encoder_identity_sha256"))
    ):
        raise ContractError("dev completion receipt identity or denominator differs")
    expected_label_rows = {
        "decision_labels": int(config["design"]["splits"]["dev"]["roots"])
        * int(config["design"]["decisions_per_root"]),
        "episode_labels": int(config["design"]["splits"]["dev"]["roots"])
        * int(config["design"]["episode_panel"]["scenarios_per_root"]),
    }
    expected_roots = int(config["design"]["splits"]["dev"]["roots"])
    for field, expected_rows in expected_label_rows.items():
        label = raw.get(field)
        if (
            not isinstance(label, Mapping)
            or not isinstance(label.get("path"), str)
            or not _is_sha256(label.get("sha256"))
            or label.get("rows") != expected_rows
            or label.get("roots") != expected_roots
        ):
            raise ContractError(f"dev completion lacks a valid {field} receipt")
        if verify_files and sha256_file(label["path"]) != label["sha256"]:
            raise ContractError(f"dev completion label bytes differ in {field}")
    for field in ("decision_files", "episode_files"):
        files = raw.get(field)
        if not isinstance(files, list) or not files:
            raise ContractError(f"dev completion lacks {field}")
        if verify_files:
            for row in files:
                if (
                    not isinstance(row, Mapping)
                    or not isinstance(row.get("path"), str)
                    or not _is_sha256(row.get("sha256"))
                    or sha256_file(row["path"]) != row["sha256"]
                ):
                    raise ContractError(f"dev completion file receipt differs in {field}")


def validate_checkpoint_registry(
    raw: Mapping[str, Any],
    *,
    config_path: str | None = None,
    require_complete: bool = True,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Validate all 21 registered checkpoint cells and the global freeze receipt."""

    config = load_config(config_path)
    if raw.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("checkpoint registry protocol differs")
    if raw.get("config_sha256") != config_sha256(config_path):
        raise ContractError("checkpoint registry is not bound to the config")
    if not isinstance(raw.get("source_commit"), str) or not raw["source_commit"].strip():
        raise ContractError("checkpoint registry lacks source commit identity")
    implementation = _validate_implementation_identity(raw.get("implementation_identity"))
    checkpoints = raw.get("checkpoints")
    if not isinstance(checkpoints, Mapping) or set(checkpoints) != set(config["recipes"]):
        raise ContractError("checkpoint registry recipe grid differs")
    seeds = {str(seed) for seed in config["training"]["seeds"]}
    complete = 0
    qwen_initializations: dict[int, set[str]] = {}
    qwen_counts: dict[int, int] = {}
    training_data_digests: set[str] = set()
    training_latent_digests: set[str] = set()
    training_implementation_digests: set[str] = set()
    for recipe in sorted(checkpoints):
        seed_grid = checkpoints[recipe]
        if not isinstance(seed_grid, Mapping) or set(seed_grid) != seeds:
            raise ContractError(f"checkpoint seed grid differs for {recipe}")
        for seed, entry in seed_grid.items():
            if entry is None:
                if require_complete:
                    raise ContractError(f"missing checkpoint: {recipe}/{seed}")
                continue
            if not isinstance(entry, Mapping):
                raise ContractError(f"malformed checkpoint receipt: {recipe}/{seed}")
            expected = {
                "recipe": recipe,
                "seed": int(seed),
                "final_epoch": int(config["training"]["epochs"]),
            }
            if any(entry.get(field) != value for field, value in expected.items()):
                raise ContractError(f"checkpoint receipt identity differs: {recipe}/{seed}")
            path = entry.get("checkpoint_path")
            digest = entry.get("checkpoint_sha256")
            if not isinstance(path, str) or not _is_sha256(digest):
                raise ContractError(f"checkpoint path/digest missing: {recipe}/{seed}")
            receipt_path = entry.get("training_receipt_path")
            receipt_digest = entry.get("training_receipt_sha256")
            initial_digest = entry.get("initial_trainable_state_sha256")
            training_data_digest = entry.get("training_records_sha256")
            training_latent_digest = entry.get("training_latent_manifest_sha256")
            training_implementation_digest = entry.get("training_implementation_identity_sha256")
            family = config["recipes"][recipe]["family"]
            if (
                entry.get("family") != family
                or not isinstance(receipt_path, str)
                or not _is_sha256(receipt_digest)
                or not _is_sha256(initial_digest)
                or not _is_sha256(training_data_digest)
                or not _is_sha256(training_latent_digest)
                or not _is_sha256(training_implementation_digest)
            ):
                raise ContractError(f"checkpoint training identity missing: {recipe}/{seed}")
            if verify_files and sha256_file(path) != digest:
                raise ContractError(f"checkpoint bytes differ: {recipe}/{seed}")
            if verify_files:
                if sha256_file(receipt_path) != receipt_digest:
                    raise ContractError(f"training receipt bytes differ: {recipe}/{seed}")
                receipt = read_json(receipt_path)
                if not isinstance(receipt, Mapping):
                    raise ContractError("training receipt is malformed")
                summary = receipt.get("training_summary")
                if (
                    receipt.get("recipe") != recipe
                    or receipt.get("seed") != int(seed)
                    or receipt.get("checkpoint_sha256") != digest
                    or receipt.get("config_sha256") != config_sha256(config_path)
                    or not isinstance(summary, Mapping)
                    or summary.get("initial_trainable_state_sha256") != initial_digest
                ):
                    raise ContractError(f"training receipt content differs: {recipe}/{seed}")
                inspected = _inspect_checkpoint_artifact(
                    Path(path).parent,
                    recipe=recipe,
                    seed=int(seed),
                    config=config,
                    prompt_sha256=str(implementation["prompt"]["sha256"]),
                )
                if any(inspected.get(key) != entry.get(key) for key in inspected):
                    raise ContractError(f"registry entry differs from checkpoint: {recipe}/{seed}")
            if family == "qwen":
                qwen_initializations.setdefault(int(seed), set()).add(str(initial_digest))
                qwen_counts[int(seed)] = qwen_counts.get(int(seed), 0) + 1
            training_data_digests.add(str(training_data_digest))
            training_latent_digests.add(str(training_latent_digest))
            training_implementation_digests.add(str(training_implementation_digest))
            complete += 1
    if complete != int(config["training"]["checkpoint_count"]) and require_complete:
        raise ContractError("checkpoint registry is incomplete")
    if require_complete and (
        set(qwen_initializations) != {int(seed) for seed in seeds}
        or any(len(values) != 1 for values in qwen_initializations.values())
        or any(count != 6 for count in qwen_counts.values())
    ):
        raise ContractError("Qwen recipes do not share one initialization per seed")
    if require_complete and (
        len(training_data_digests) != 1
        or len(training_latent_digests) != 1
        or training_implementation_digests != {str(implementation["aggregate_sha256"])}
    ):
        raise ContractError(
            "registered arms did not use one matched train data/latent/code identity"
        )
    if require_complete:
        _validate_dev_completion_receipt(
            raw.get("dev_completion"),
            config=config,
            implementation=implementation,
            verify_files=verify_files,
        )
    frozen = raw.get("frozen_at_utc")
    opened = raw.get("confirmation_opened_at_utc")
    data_digest = raw.get("confirmation_data_sha256")
    if require_complete and not isinstance(frozen, str):
        raise ContractError("complete checkpoint registry lacks frozen_at_utc")
    if opened is not None and (
        not isinstance(frozen, str) or not isinstance(opened, str) or not _is_sha256(data_digest)
    ):
        raise ContractError("confirmation was opened without a frozen registry/data receipt")
    grid_digest = checkpoint_grid_scientific_sha256(checkpoints)
    if raw.get("checkpoint_grid_sha256") != grid_digest:
        raise ContractError("checkpoint registry grid digest differs")
    scientific_digest = registry_scientific_sha256(raw)
    if raw.get("registry_scientific_sha256") != scientific_digest:
        raise ContractError("checkpoint registry scientific digest differs")
    return {
        "status": "PASS",
        "registered": int(config["training"]["checkpoint_count"]),
        "complete": complete,
        "frozen": isinstance(frozen, str),
        "confirmation_open": isinstance(opened, str),
        "paired_qwen_initialization": "PASS" if require_complete else "NOT_CHECKED",
    }


def load_checkpoint_registry(
    path: str,
    *,
    config_path: str | None = None,
    require_complete: bool = True,
    verify_files: bool = True,
) -> dict[str, Any]:
    raw = read_json(path)
    if not isinstance(raw, dict):
        raise ContractError("checkpoint registry must be a JSON object")
    validate_checkpoint_registry(
        raw,
        config_path=config_path,
        require_complete=require_complete,
        verify_files=verify_files,
    )
    return raw


def build_frozen_registry(
    checkpoint_dirs: Mapping[str, str],
    *,
    output_path: str | Path,
    config_path: str | Path | None = None,
    prompt_path: str | Path | None = None,
    implementation_paths: Sequence[str | Path] | None = None,
    source_commit: str,
    dev_decision_labels: str | Path,
    dev_episode_labels: str | Path,
    dev_decision_results: Sequence[str | Path],
    dev_episode_results: Sequence[str | Path],
) -> dict[str, Any]:
    """Build the 21-cell registry from server-selected checkpoint directories."""

    if Path(output_path).exists():
        raise ContractError("checkpoint registry freeze is write-once")
    config = load_config(config_path)
    keys = set(registered_checkpoint_keys(config))
    if set(checkpoint_dirs) != keys:
        raise ContractError("checkpoint directory map differs from the registered grid")
    if not isinstance(source_commit, str) or not source_commit.strip():
        raise ContractError("freeze requires a non-empty source commit")
    implementation = build_implementation_identity(
        prompt_path or experiment_root() / "prompts" / "action_policy.txt",
        implementation_paths=implementation_paths,
    )
    grid: dict[str, dict[str, Any]] = {recipe: {} for recipe in sorted(config["recipes"])}
    for key, raw_dir in sorted(checkpoint_dirs.items()):
        recipe, raw_seed = key.rsplit("__seed_", 1)
        seed = int(raw_seed)
        grid[recipe][str(seed)] = _inspect_checkpoint_artifact(
            raw_dir,
            recipe=recipe,
            seed=seed,
            config=config,
            prompt_sha256=str(implementation["prompt"]["sha256"]),
        )
    dev_completion = _build_dev_completion(
        dev_decision_results,
        dev_episode_results,
        decision_labels_path=dev_decision_labels,
        episode_labels_path=dev_episode_labels,
        config=config,
        grid=grid,
        implementation=implementation,
    )
    registry = {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": config_sha256(config_path),
        "source_commit": source_commit.strip(),
        "implementation_identity": implementation,
        "dev_completion": dev_completion,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "confirmation_opened_at_utc": None,
        "confirmation_data_sha256": None,
        "checkpoints": grid,
    }
    registry["checkpoint_grid_sha256"] = checkpoint_grid_scientific_sha256(grid)
    registry["registry_scientific_sha256"] = registry_scientific_sha256(registry)
    validate_checkpoint_registry(
        registry,
        config_path=str(config_path) if config_path is not None else None,
        require_complete=True,
        verify_files=True,
    )
    from .config import write_json_once

    write_json_once(output_path, registry)
    return registry


__all__ = [
    "REFERENCE_IDENTITY_FILES",
    "build_frozen_registry",
    "build_implementation_identity",
    "checkpoint_grid_scientific_sha256",
    "load_checkpoint_registry",
    "registry_scientific_sha256",
    "validate_checkpoint_registry",
]
