"""Small command-line surface for the scientific reference implementation."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .config import (
    DEFAULT_CONFIG_PATH,
    canonical_json,
    load_config,
    load_json,
    selected_visual_profile,
)
from .controls import materialize_controls, materialize_rule_use_requests
from .dataset import (
    SPLIT_ORDER,
    audit_materialized_dataset,
    materialize_dataset,
    public_input_sha256,
    read_jsonl,
    registered_manifest_paths,
    tuning_group_ids,
)
from .evaluation import private_executor_evaluator, score_rule_use
from .modeling import (
    GenerationSettings,
    adapter_artifact_sha256,
    count_image_blocks,
    episode_sampling_seed,
    final_answer_text,
    generate_one,
    load_qwen35,
    settings_from_protocol,
)
from .prompts import (
    oracle_messages,
    prompt_bundle_sha256,
    rule_history_messages,
    rule_prompt_text,
    rule_use_messages,
    state_readout_messages,
)
from .reporting import (
    panel_markdown,
    primary_result,
    select_lora_recipe,
    write_json,
)
from .retention import materialize_static_retention, score_static_retention
from .scoring import score_cross_episode_panel, score_rule_panel
from .training import (
    TrainingRecipe,
    make_training_example,
    make_trl_vlm_dataset,
    prepare_sft_training,
    train_and_save,
    write_training_setup,
)


def _json_object(path: str | None) -> dict[str, Any]:
    if path is None:
        return {}
    value = load_json(Path(path))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return value


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _rows_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(canonical_json(row).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_audited_formal_dataset(
    dataset_dir: str | Path,
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Require the exact full dataset that passed the model-free audit."""

    root = Path(dataset_dir)
    summary = load_json(root / "dataset_summary.json")
    report = load_json(root / "audit_report.json")
    if not isinstance(summary, Mapping) or not isinstance(report, Mapping):
        raise ValueError("dataset summary and audit report must be JSON objects")
    config_sha256 = hashlib.sha256(
        canonical_json(config).encode("utf-8")
    ).hexdigest()
    summary_sha256 = hashlib.sha256(
        canonical_json(summary).encode("utf-8")
    ).hexdigest()
    expected_profile = selected_visual_profile(config)
    if (
        summary.get("formal") is not True
        or summary.get("protocol_id") != config["protocol_id"]
        or summary.get("resolved_config_sha256") != config_sha256
        or summary.get("selected_visual_profile") != expected_profile
        or report.get("status") != "PASS"
        or report.get("formal") is not True
        or report.get("protocol_id") != config["protocol_id"]
        or report.get("resolved_config_sha256") != config_sha256
        or report.get("selected_visual_profile") != expected_profile
        or report.get("dataset_summary_sha256") != summary_sha256
    ):
        raise ValueError(
            "formal scoring/training requires this resolved config's audited "
            "full dataset"
        )
    expected_paths = set(registered_manifest_paths())
    registered = report.get("registered_manifest_sha256")
    if not isinstance(registered, Mapping) or set(registered) != expected_paths:
        raise ValueError("dataset audit has no complete scientific-manifest registry")
    for relative in sorted(expected_paths):
        path = root / relative
        expected = registered.get(relative)
        if not _is_sha256(expected) or _file_sha256(path) != expected:
            raise ValueError(
                f"scientific manifest changed after the formal audit: {relative}"
            )
    return {
        "dataset_summary_sha256": summary_sha256,
        "audit_report_sha256": hashlib.sha256(
            canonical_json(report).encode("utf-8")
        ).hexdigest(),
        "resolved_config_sha256": config_sha256,
    }


def _require_canonical_labels(
    labels: Sequence[Mapping[str, Any]],
    *,
    canonical_path: Path,
    label: str,
) -> None:
    canonical_rows = read_jsonl(canonical_path)
    if _rows_sha256(labels) != _rows_sha256(canonical_rows):
        raise ValueError(
            f"{label} does not exactly match the registered canonical manifest"
        )


def _validate_artifact_id(value: str, *, label: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value) is None:
        raise ValueError(f"{label} must be one safe opaque artifact id")
    return value


def _write_derived_receipt(
    receipt_path: Path,
    *,
    root: Path,
    relative_paths: Sequence[str],
    config: Mapping[str, Any],
    dataset_audit_identity: Mapping[str, Any],
    source_artifact_sha256: Mapping[str, str] | None = None,
) -> None:
    sources = dict(source_artifact_sha256 or {})
    if any(not _is_sha256(value) for value in sources.values()):
        raise ValueError("derived receipt source has an invalid SHA-256")
    write_json(
        receipt_path,
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "resolved_config_sha256": hashlib.sha256(
                canonical_json(config).encode("utf-8")
            ).hexdigest(),
            "dataset_audit_identity": dict(dataset_audit_identity),
            "artifact_sha256": {
                relative: _file_sha256(root / relative)
                for relative in sorted(relative_paths)
            },
            "source_artifact_sha256": {
                key: sources[key] for key in sorted(sources)
            },
        },
    )


def _require_derived_receipt(
    receipt_path: Path,
    *,
    root: Path,
    relative_paths: Sequence[str],
    config: Mapping[str, Any],
    dataset_audit_identity: Mapping[str, Any],
    source_artifact_sha256: Mapping[str, str] | None = None,
) -> str:
    receipt = load_json(receipt_path)
    expected_paths = set(relative_paths)
    expected_sources = dict(source_artifact_sha256 or {})
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("resolved_config_sha256")
        != hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()
        or receipt.get("dataset_audit_identity") != dataset_audit_identity
        or not isinstance(receipt.get("artifact_sha256"), Mapping)
        or set(receipt["artifact_sha256"]) != expected_paths
        or receipt.get("source_artifact_sha256") != {
            key: expected_sources[key] for key in sorted(expected_sources)
        }
    ):
        raise ValueError("derived artifact receipt differs from the protocol")
    for relative in sorted(expected_paths):
        expected = receipt["artifact_sha256"].get(relative)
        if not _is_sha256(expected) or _file_sha256(root / relative) != expected:
            raise ValueError(f"derived artifact changed after creation: {relative}")
    return hashlib.sha256(canonical_json(receipt).encode("utf-8")).hexdigest()


def _canonical_rule_label_path(
    labels: Sequence[Mapping[str, Any]],
    *,
    dataset_dir: str | Path,
    config: Mapping[str, Any],
) -> Path:
    splits = {row.get("split") for row in labels}
    conditions = {row.get("condition") for row in labels}
    root = Path(dataset_dir)
    if len(splits) == 1 and next(iter(splits)) in config["data"]["splits"]:
        return root / "scorer_only" / f"{next(iter(splits))}.jsonl"
    if (
        splits == {None}
        and len(conditions) == 1
        and next(iter(conditions)) in config["diagnostics"]["control_conditions"]
    ):
        return (
            root
            / "controls"
            / "scorer_only"
            / f"{next(iter(conditions))}.jsonl"
        )
    raise ValueError("labels do not identify one registered rule panel")


def _require_complete_attempt_rows(
    prediction_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
    *,
    identity_key: str = "episode_id",
    label: str,
) -> None:
    """Distinguish a model's invalid answer from an unattempted request."""

    prediction_ids = [row.get(identity_key) for row in prediction_rows]
    label_ids = [row.get(identity_key) for row in label_rows]
    if any(not isinstance(value, str) or not value for value in prediction_ids):
        raise ValueError(f"{label} contains an invalid request identity")
    if len(set(prediction_ids)) != len(prediction_ids):
        raise ValueError(f"{label} contains duplicate request identities")
    if any(not isinstance(value, str) or not value for value in label_ids):
        raise ValueError(f"{label} labels contain an invalid request identity")
    if len(set(label_ids)) != len(label_ids):
        raise ValueError(f"{label} labels contain duplicate request identities")
    if set(prediction_ids) != set(label_ids):
        missing = len(set(label_ids) - set(prediction_ids))
        extra = len(set(prediction_ids) - set(label_ids))
        raise ValueError(
            f"{label} is an incomplete execution artifact "
            f"(missing={missing}, extra={extra}); an empty/invalid answer must "
            "still have one prediction row"
        )


def _require_prediction_dataset_identity(
    rows: Sequence[Mapping[str, Any]],
    *,
    dataset_audit_identity: Mapping[str, Any],
    label: str,
) -> None:
    if not rows or any(
        row.get("dataset_audit_identity") != dataset_audit_identity
        for row in rows
    ):
        raise ValueError(f"{label} is not bound to the audited formal dataset")


def _validate_registered_rule_labels(
    labels: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    cross_episode: bool,
) -> None:
    """Prove a formal rule panel is one complete registered denominator."""

    if not labels:
        raise ValueError("formal rule label panel is empty")
    splits = {row.get("split") for row in labels}
    conditions = {row.get("condition") for row in labels}
    if len(splits) == 1 and next(iter(splits)) in config["data"]["splits"]:
        split = str(next(iter(splits)))
        expected_groups = int(config["data"]["splits"][split]["groups"])
        expected_rows = int(config["data"]["splits"][split]["episodes"])
        if cross_episode:
            raise ValueError("cross-episode scoring requires cross_episode labels")
    elif (
        splits == {None}
        and len(conditions) == 1
        and next(iter(conditions)) in config["diagnostics"]["control_conditions"]
    ):
        condition = str(next(iter(conditions)))
        expected_groups = int(config["diagnostics"]["control_groups"])
        expected_rows = expected_groups * 4
        if cross_episode != (condition == "cross_episode"):
            raise ValueError(
                "--cross-episode must be set exactly for the cross_episode panel"
            )
    else:
        raise ValueError(
            "formal rule labels must be exactly one registered split or control"
        )
    if len(labels) != expected_rows:
        raise ValueError(
            "formal rule label denominator differs from the registered panel"
        )
    expected_targets = {
        canonical_json(value)
        for value in config["task"]["rule_configs"].values()
    }
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for row in labels:
        group_id = row.get("scenario_group_id")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("formal rule label has no scenario_group_id")
        input_sha = row.get("input_sha256")
        if not _is_sha256(input_sha):
            raise ValueError("formal rule label has no input fingerprint")
        by_group.setdefault(group_id, []).append(row)
    if len(by_group) != expected_groups:
        raise ValueError("formal rule label group denominator differs")
    for group_rows in by_group.values():
        if (
            len(group_rows) != 4
            or {canonical_json(row.get("target")) for row in group_rows}
            != expected_targets
        ):
            raise ValueError(
                "formal rule label group is not one balanced C0-C3 quartet"
            )


def _validate_registered_rule_use_labels(
    labels: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
) -> None:
    spec = config["diagnostics"]["rule_use"]
    groups = int(spec["groups"])
    probes = int(spec["probes_per_episode"])
    contexts = tuple(str(value) for value in spec["contexts"])
    expected_episodes = groups * 4
    expected_rows = expected_episodes * probes * len(contexts)
    if len(labels) != expected_rows:
        raise ValueError("rule-use label denominator differs from the protocol")
    group_counts = Counter(row.get("scenario_group_id") for row in labels)
    episode_counts = Counter(row.get("episode_id") for row in labels)
    context_counts = Counter(row.get("context") for row in labels)
    if (
        len(group_counts) != groups
        or set(group_counts.values()) != {4 * probes * len(contexts)}
        or len(episode_counts) != expected_episodes
        or set(episode_counts.values()) != {probes * len(contexts)}
        or set(context_counts) != set(contexts)
        or set(context_counts.values()) != {expected_episodes * probes}
    ):
        raise ValueError("rule-use labels are not the balanced registered panel")
    expected_identities = {
        canonical_json(row.get("expected_model_identity")) for row in labels
    }
    source_hashes = {
        row.get("source_prediction_rows_sha256") for row in labels
    }
    if any(
        not _is_sha256(row.get("input_sha256"))
        for row in labels
    ):
        raise ValueError("rule-use label has no input fingerprint")
    if len(expected_identities) != 1:
        raise ValueError("rule-use labels mix source model identities")
    if len(source_hashes) != 1 or not _is_sha256(next(iter(source_hashes))):
        raise ValueError("rule-use labels have no unique source prediction hash")


def _validate_registered_retention_labels(
    labels: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
) -> None:
    expected = int(config["data"]["static_retention"]["scenes"])
    if len(labels) != expected:
        raise ValueError("static-retention denominator differs from the protocol")
    if any(
        not _is_sha256(row.get("input_sha256"))
        for row in labels
    ):
        raise ValueError("static-retention label has no input fingerprint")
    targets = Counter(canonical_json(row.get("target")) for row in labels)
    if len(targets) != 12 or set(targets.values()) != {
        int(config["data"]["static_retention"]["layouts"])
    }:
        raise ValueError(
            "static-retention labels are not the balanced 12-state panel"
        )


def _verified_frame_hashes(
    record: Mapping[str, Any],
    dataset_root: str | Path,
) -> list[str]:
    """Verify every visible PNG against its content-addressed manifest path."""

    input_type = str(record.get("input_type", "rgb_history"))
    if input_type == "rgb_history":
        frame_paths = list(record["input"]["frame_paths"])
    elif input_type == "static_state":
        frame_paths = [record["frame_path"]]
    else:
        return []
    root = Path(dataset_root).resolve()
    verified: list[str] = []
    for relative_value in frame_paths:
        relative = Path(str(relative_value))
        if relative.is_absolute():
            raise ValueError("public image path must be relative to the dataset")
        absolute = (root / relative).resolve()
        if not absolute.is_relative_to(root):
            raise ValueError("public image path escapes the dataset root")
        if not absolute.is_file():
            raise ValueError(f"public image is missing: {relative}")
        digest = hashlib.sha256(absolute.read_bytes()).hexdigest()
        if absolute.suffix.lower() != ".png" or absolute.stem != digest:
            raise ValueError(
                f"public image content differs from its content address: {relative}"
            )
        verified.append(digest)
    return verified


def _adapter_training_identity(adapter_path: str | Path) -> dict[str, Any]:
    """Bind an adapter/checkpoint to the training recipe that produced it."""

    adapter = Path(adapter_path).expanduser().resolve()
    direct_setup = adapter / "training_setup.json"
    parent_setup = adapter.parent / "training_setup.json"
    state_path = adapter / "trainer_state.json"
    if parent_setup.is_file() and state_path.is_file():
        setup_path = parent_setup
        state = load_json(state_path)
        epoch_value = state.get("epoch") if isinstance(state, Mapping) else None
        if not isinstance(epoch_value, (int, float)) or isinstance(
            epoch_value, bool
        ):
            raise ValueError("trainer_state.json has no numeric epoch")
        rounded = int(round(float(epoch_value)))
        if abs(float(epoch_value) - rounded) > 1e-6:
            raise ValueError("adapter checkpoint is not saved at an epoch boundary")
        checkpoint_epoch = rounded
    elif direct_setup.is_file():
        setup_path = direct_setup
        checkpoint_epoch = None
    elif parent_setup.is_file():
        raise ValueError(
            "adapter checkpoint has no trainer_state.json for epoch identity"
        )
    else:
        raise ValueError(
            "adapter has no training_setup.json in itself or its parent"
        )
    setup = load_json(setup_path)
    if not isinstance(setup, Mapping) or not isinstance(
        setup.get("recipe"), Mapping
    ):
        raise ValueError("training_setup.json has no recipe")
    recipe = setup["recipe"]
    actual_epoch = (
        int(recipe["num_train_epochs"])
        if checkpoint_epoch is None
        else checkpoint_epoch
    )
    return {
        "training_setup_sha256": hashlib.sha256(
            canonical_json(setup).encode("utf-8")
        ).hexdigest(),
        "training_mode": setup.get("experiment_training_mode"),
        "training_seed": int(recipe["seed"]),
        "rank": int(recipe["rank"]),
        "alpha": int(recipe["alpha"]),
        "dropout": float(recipe["dropout"]),
        "learning_rate": float(recipe["learning_rate"]),
        "epoch": actual_epoch,
        "protocol_id": setup.get("protocol_id"),
        "model_id": setup.get("model_id"),
        "revision": setup.get("revision"),
        "visual_condition_id": setup.get("visual_condition_id"),
        "resolved_config_sha256": setup.get("resolved_config_sha256"),
        "selection_record_sha256": setup.get("selection_record_sha256"),
        "schedule_horizon_epochs": int(recipe["num_train_epochs"]),
        "selected_checkpoint_epoch": setup.get("selected_checkpoint_epoch"),
        "prompt_bundle_sha256": setup.get("prompt_bundle_sha256"),
        "processor_interface_sha256": setup.get(
            "processor_interface_sha256"
        ),
        "model_config_sha256": setup.get("model_config_sha256"),
        "dataset_audit_identity": setup.get("dataset_audit_identity"),
    }


def _attest_adapter_checkpoint(
    adapter_path: str | Path,
    *,
    training_identity: Mapping[str, Any],
) -> str:
    """Verify adapter bytes against the saved epoch and final-selection records."""

    checkpoint = Path(adapter_path).expanduser().resolve()
    run_dir = checkpoint.parent
    if not (run_dir / "training_setup.json").is_file() or not (
        checkpoint / "trainer_state.json"
    ).is_file():
        raise ValueError(
            "formal adapter inference must load a recorded epoch checkpoint, "
            "not the mutable run root"
        )
    manifest_path = run_dir / "epoch_checkpoints.json"
    manifest = load_json(manifest_path)
    epoch = str(int(training_identity["epoch"]))
    if (
        not isinstance(manifest, Mapping)
        or not isinstance(manifest.get("checkpoints"), Mapping)
        or epoch not in manifest["checkpoints"]
    ):
        raise ValueError("adapter checkpoint is absent from epoch_checkpoints.json")
    record = manifest["checkpoints"][epoch]
    expected_record = {
        "relative_path": checkpoint.relative_to(run_dir).as_posix(),
        "adapter_sha256": adapter_artifact_sha256(checkpoint),
        "training_identity": dict(training_identity),
    }
    if record != expected_record:
        raise ValueError(
            "adapter weights or training identity differ from the checkpoint record"
        )
    selected_record: Mapping[str, Any] | None = None
    if training_identity.get("training_mode") == "final":
        selected = load_json(run_dir / "selected_checkpoint.json")
        if not isinstance(selected, Mapping):
            raise ValueError("selected checkpoint record must be one JSON object")
        expected_selected = {
            "selection_record_sha256": training_identity.get(
                "selection_record_sha256"
            ),
            "selected_checkpoint_epoch": int(training_identity["epoch"]),
            **expected_record,
        }
        if selected != expected_selected:
            raise ValueError(
                "final adapter differs from the frozen selected checkpoint"
            )
        selected_record = selected
    payload = {
        "epoch_checkpoints_sha256": _file_sha256(manifest_path),
        "checkpoint_record": expected_record,
        "selected_checkpoint": selected_record,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _cmd_validate(args: argparse.Namespace) -> None:
    config = load_config(
        args.config,
        require_resolved_profile=args.require_resolved_profile,
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "protocol_id": config["protocol_id"],
                "visual_profile_resolved": (
                    config["visual_profile_selection"]["selected_condition_id"]
                    is not None
                ),
                "performance_gate": False,
            },
            indent=2,
        )
    )


def _cmd_build_data(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    limits = (
        {name: args.smoke_groups for name in SPLIT_ORDER}
        if args.smoke_groups is not None
        else None
    )
    summary = materialize_dataset(
        config,
        args.output_dir,
        group_limits=limits,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _cmd_audit_data(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    result = audit_materialized_dataset(
        config,
        args.dataset_dir,
        expect_formal=args.expect_formal,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _cmd_controls(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    audit_identity = _require_audited_formal_dataset(
        args.dataset_dir,
        config=config,
    )
    result = materialize_controls(config, args.dataset_dir)
    relative_paths = [
        f"controls/{kind}/{condition}.jsonl"
        for kind in ("public", "scorer_only")
        for condition in config["diagnostics"]["control_conditions"]
    ]
    _write_derived_receipt(
        Path(args.dataset_dir) / "controls" / "receipt.json",
        root=Path(args.dataset_dir),
        relative_paths=relative_paths,
        config=config,
        dataset_audit_identity=audit_identity,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _cmd_retention(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    audit_identity = _require_audited_formal_dataset(
        args.dataset_dir,
        config=config,
    )
    result = materialize_static_retention(config, args.dataset_dir)
    _write_derived_receipt(
        Path(args.dataset_dir) / "static_retention" / "receipt.json",
        root=Path(args.dataset_dir),
        relative_paths=(
            "static_retention/public.jsonl",
            "static_retention/scorer_only.jsonl",
        ),
        config=config,
        dataset_audit_identity=audit_identity,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _mock_predictions(
    labels: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    condition: str,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    constant = {
        "switch_mapping": "same_color",
        "door_response": "open_only",
    }
    for label in labels:
        if mode == "gold":
            raw = json.dumps(label["target"], separators=(",", ":"))
        elif mode == "constant_c0":
            raw = json.dumps(constant, separators=(",", ":"))
        elif mode == "invalid":
            raw = "not-json"
        else:
            raise ValueError(f"unknown mock mode: {mode}")
        row = {
            "episode_id": label["episode_id"],
            "condition": condition,
            "seed": seed,
            "raw_text": raw,
            "answer_text": raw,
        }
        if "input_sha256" in label:
            row["input_sha256"] = label["input_sha256"]
        rows.append(row)
    return rows


def _cmd_mock(args: argparse.Namespace) -> None:
    labels = read_jsonl(args.labels)
    rows = _mock_predictions(
        labels,
        mode=args.mode,
        condition=args.condition,
        seed=args.seed,
    )
    _write_jsonl(Path(args.output), rows)
    print(json.dumps({"predictions": len(rows), "output": args.output}))


def _settings_for_run(
    config: Mapping[str, Any],
    *,
    mode: str,
    seed: int | None,
    run_id: str,
) -> GenerationSettings:
    if mode == "bare-on":
        settings = settings_from_protocol(
            config,
            condition="native_thinking_reference",
            seed=seed,
        )
    else:
        settings = settings_from_protocol(
            config,
            condition="matched_primary",
        )
        if seed is not None and seed != settings.seed:
            settings = replace(settings, seed=seed)
    settings = replace(settings, condition_id=run_id)
    return settings


def _validate_inference_mode(
    config: Mapping[str, Any],
    *,
    mode: str,
    adapter_path: str | None,
    seed: int | None,
) -> None:
    final_seeds = {int(value) for value in config["lora"]["final_training_seeds"]}
    tuning_seed = int(config["lora"]["tuning_seed"])
    bare_seed = int(config["bare_evaluation"]["matched_primary"]["seed"])
    if mode in {"bare-off", "bare-on"} and adapter_path is not None:
        raise ValueError(f"{mode} must load the frozen base without an adapter")
    if mode == "bare-off" and seed not in {None, bare_seed}:
        raise ValueError("bare-off seed differs from the registered baseline")
    if mode == "bare-on":
        registered_thinking_seeds = {
            int(value)
            for value in config["bare_evaluation"]["native_thinking_reference"][
                "seeds"
            ]
        }
        if seed not in registered_thinking_seeds:
            raise ValueError("bare-on requires one of the registered thinking seeds")
    if mode == "lora-off":
        if adapter_path is None:
            raise ValueError("lora-off requires --adapter-path")
        if seed not in final_seeds:
            raise ValueError("lora-off requires its registered final training seed")
    if mode == "diagnostic-off" and adapter_path is not None:
        if seed not in final_seeds | {tuning_seed}:
            raise ValueError(
                "adapter diagnostics require the tuning seed or a final seed"
            )
    if mode == "diagnostic-off" and adapter_path is None:
        if seed not in {None, bare_seed}:
            raise ValueError("base diagnostics use the registered bare seed")


def _validate_answer_binding(
    row: Mapping[str, Any],
    *,
    label: str,
) -> None:
    """Prove that the scored answer is the frozen extraction of raw output."""

    raw_text = row.get("raw_text")
    answer_text = row.get("answer_text")
    thinking = row.get("thinking")
    if not isinstance(raw_text, str) or not isinstance(answer_text, str):
        raise ValueError(f"{label} must preserve raw_text and answer_text")
    if not isinstance(thinking, bool):
        raise ValueError(f"{label} has no valid thinking flag")
    expected = final_answer_text(raw_text, thinking=thinking)
    if answer_text != expected:
        raise ValueError(
            f"{label} answer_text is not the frozen extraction of raw_text"
        )


def _validate_generation_accounting(
    row: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    label: str,
) -> None:
    """Validate image, token, and per-request sampling records."""

    frame_hashes = row.get("frame_content_sha256")
    if not isinstance(frame_hashes, list):
        raise ValueError(f"{label} has no frame-content list")
    expected_images = row.get("expected_image_count")
    processor_images = row.get("processor_image_count")
    if (
        isinstance(expected_images, bool)
        or not isinstance(expected_images, int)
        or isinstance(processor_images, bool)
        or not isinstance(processor_images, int)
        or expected_images < 0
        or expected_images != processor_images
        or expected_images != len(frame_hashes)
    ):
        raise ValueError(f"{label} image accounting differs from the input")

    prompt_tokens = row.get("prompt_token_count")
    generated_tokens = row.get("generated_token_count")
    thinking = row.get("thinking")
    if (
        isinstance(prompt_tokens, bool)
        or not isinstance(prompt_tokens, int)
        or prompt_tokens <= 0
        or isinstance(generated_tokens, bool)
        or not isinstance(generated_tokens, int)
        or generated_tokens < 0
    ):
        raise ValueError(f"{label} has invalid token accounting")
    max_generated = (
        int(
            config["bare_evaluation"]["native_thinking_reference"][
                "reasoning_token_budget"
            ]
        )
        + int(
            config["bare_evaluation"]["native_thinking_reference"][
                "answer_token_budget"
            ]
        )
        if thinking is True
        else int(
            config["bare_evaluation"]["matched_primary"]["max_new_tokens"]
        )
    )
    if generated_tokens > max_generated:
        raise ValueError(f"{label} exceeded the registered generation budget")

    effective_seed = row.get("effective_sampling_seed")
    if thinking is False:
        if effective_seed is not None:
            raise ValueError(f"{label} greedy output has a sampling seed")
        return
    if thinking is not True:
        raise ValueError(f"{label} has no valid thinking flag")
    request_id = row.get(
        "request_id",
        row.get("scene_id", row.get("episode_id")),
    )
    if not isinstance(request_id, str) or not request_id:
        raise ValueError(f"{label} has no request identity for sampling")
    seed = row.get("seed")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or effective_seed != episode_sampling_seed(seed, request_id)
    ):
        raise ValueError(f"{label} effective sampling seed differs")


def _validate_formal_prediction_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    expected_seed: int,
    adapter_required: bool,
    expected_inference_mode: str,
    expected_training_identity: Mapping[str, Any] | None,
    label: str,
) -> None:
    observed_training_setups: set[str] = set()
    observed_loader_environments: set[str] = set()
    expected_prompt_sha = prompt_bundle_sha256()
    for row in rows:
        frame_hashes = row.get("frame_content_sha256")
        if (
            row.get("input_condition") != "normal_rgb"
            or not isinstance(frame_hashes, list)
            or not frame_hashes
            or any(
                not isinstance(value, str) or len(value) != 64
                for value in frame_hashes
            )
        ):
            raise ValueError(
                f"{label} is not bound to a verified normal RGB history"
            )
        if row.get("model_id") != config["model"]["model_id"]:
            raise ValueError(f"{label} model_id differs from the pinned model")
        if row.get("revision") != config["model"]["revision"]:
            raise ValueError(f"{label} revision differs from the pinned revision")
        if row.get("thinking") is not False:
            raise ValueError(f"{label} must be thinking-off")
        _validate_answer_binding(row, label=label)
        _validate_generation_accounting(row, config=config, label=label)
        if int(row.get("seed", -1)) != expected_seed:
            raise ValueError(f"{label} seed metadata differs from the protocol")
        if row.get("inference_mode") != expected_inference_mode:
            raise ValueError(f"{label} inference mode differs from the protocol")
        has_adapter = isinstance(row.get("adapter_path"), str) and bool(
            row.get("adapter_path")
        )
        if has_adapter is not adapter_required:
            expected = "with" if adapter_required else "without"
            raise ValueError(f"{label} must be generated {expected} an adapter")
        adapter_sha = row.get("adapter_sha256")
        if adapter_required:
            if not isinstance(adapter_sha, str) or len(adapter_sha) != 64:
                raise ValueError(f"{label} has no valid adapter fingerprint")
            identity = row.get("adapter_training_identity")
            if not isinstance(identity, Mapping):
                raise ValueError(f"{label} has no adapter training identity")
            for key, expected in (expected_training_identity or {}).items():
                if identity.get(key) != expected:
                    raise ValueError(
                        f"{label} adapter training identity differs at {key}"
                    )
            setup_sha = identity.get("training_setup_sha256")
            if not _is_sha256(setup_sha):
                raise ValueError(f"{label} has no training-setup fingerprint")
            if not _is_sha256(identity.get("checkpoint_record_sha256")):
                raise ValueError(f"{label} has no checkpoint-record fingerprint")
            observed_training_setups.add(setup_sha)
        elif adapter_sha is not None:
            raise ValueError(f"{label} base prediction has an adapter fingerprint")
        elif row.get("adapter_training_identity") is not None:
            raise ValueError(f"{label} base prediction has adapter training metadata")
        if row.get("protocol_id") != config["protocol_id"]:
            raise ValueError(f"{label} protocol_id differs")
        if row.get("visual_condition_id") != config[
            "visual_profile_selection"
        ]["selected_condition_id"]:
            raise ValueError(f"{label} visual condition differs")
        if row.get("config_sha256") != hashlib.sha256(
            canonical_json(config).encode("utf-8")
        ).hexdigest():
            raise ValueError(f"{label} resolved config fingerprint differs")
        if row.get("prompt_bundle_sha256") != expected_prompt_sha:
            raise ValueError(f"{label} prompt bundle fingerprint differs")
        processor_sha = row.get("processor_interface_sha256")
        if not _is_sha256(processor_sha):
            raise ValueError(f"{label} has no processor interface identity")
        if not _is_sha256(row.get("model_config_sha256")):
            raise ValueError(f"{label} has no model-config identity")
        if not _is_sha256(row.get("loader_environment_sha256")):
            raise ValueError(f"{label} has no loader-environment record")
        observed_loader_environments.add(str(row["loader_environment_sha256"]))
        if adapter_required and row["adapter_training_identity"].get(
            "processor_interface_sha256"
        ) != processor_sha:
            raise ValueError(
                f"{label} adapter and inference processor interfaces differ"
            )
        if adapter_required and row["adapter_training_identity"].get(
            "model_config_sha256"
        ) != row.get("model_config_sha256"):
            raise ValueError(
                f"{label} adapter and inference model configs differ"
            )
        if adapter_required and row["adapter_training_identity"].get(
            "dataset_audit_identity"
        ) != row.get("dataset_audit_identity"):
            raise ValueError(
                f"{label} adapter and inference datasets differ"
            )
    if adapter_required and len(observed_training_setups) > 1:
        raise ValueError(f"{label} contains multiple training setups")
    if len(observed_loader_environments) != 1:
        raise ValueError(f"{label} mixes loader environments within one run")


def _validate_registered_run_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    selection: Mapping[str, Any] | None,
    label: str,
) -> None:
    """Validate one complete bare, LoRA, or diagnostic inference artifact."""

    if not rows:
        raise ValueError(f"{label} is empty")
    expected_config_sha = hashlib.sha256(
        canonical_json(config).encode("utf-8")
    ).hexdigest()
    expected_prompt_sha = prompt_bundle_sha256()
    modes = {row.get("inference_mode") for row in rows}
    seeds = {row.get("seed") for row in rows}
    thinking_values = {row.get("thinking") for row in rows}
    adapter_hashes = {
        canonical_json(row.get("adapter_sha256")) for row in rows
    }
    training_identities = {
        canonical_json(row.get("adapter_training_identity")) for row in rows
    }
    processor_hashes = {row.get("processor_interface_sha256") for row in rows}
    model_config_hashes = {row.get("model_config_sha256") for row in rows}
    loader_hashes = {row.get("loader_environment_sha256") for row in rows}
    if (
        len(modes) != 1
        or len(seeds) != 1
        or len(thinking_values) != 1
        or len(adapter_hashes) != 1
        or len(training_identities) != 1
        or len(processor_hashes) != 1
        or len(model_config_hashes) != 1
        or len(loader_hashes) != 1
    ):
        raise ValueError(f"{label} mixes inference or adapter identities")
    mode = next(iter(modes))
    seed_value = next(iter(seeds))
    processor_sha = next(iter(processor_hashes))
    if isinstance(seed_value, bool) or not isinstance(seed_value, int):
        raise ValueError(f"{label} has an invalid seed")
    if not _is_sha256(processor_sha):
        raise ValueError(f"{label} has no processor interface identity")
    if not all(_is_sha256(value) for value in model_config_hashes):
        raise ValueError(f"{label} has no model-config identity")
    if not loader_hashes or not all(_is_sha256(value) for value in loader_hashes):
        raise ValueError(f"{label} has no loader-environment record")
    for row in rows:
        _validate_answer_binding(row, label=label)
        _validate_generation_accounting(row, config=config, label=label)
        if (
            row.get("model_id") != config["model"]["model_id"]
            or row.get("revision") != config["model"]["revision"]
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("visual_condition_id")
            != config["visual_profile_selection"]["selected_condition_id"]
            or row.get("config_sha256") != expected_config_sha
            or row.get("prompt_bundle_sha256") != expected_prompt_sha
        ):
            raise ValueError(f"{label} differs from the resolved protocol")
        frame_hashes = row.get("frame_content_sha256")
        if (
            not isinstance(frame_hashes, list)
            or any(
                not isinstance(value, str) or len(value) != 64
                for value in frame_hashes
            )
        ):
            raise ValueError(f"{label} has no verified frame-content record")
        if row.get("input_condition") in {
            "normal_rgb",
            "blank_image",
            "final_frame_only",
            "action_shuffle",
            "cross_episode",
            "static_state",
        } and not frame_hashes:
            raise ValueError(f"{label} has an empty visual frame-content record")
    adapter_sha = rows[0].get("adapter_sha256")
    training_identity = rows[0].get("adapter_training_identity")
    bare_seed = int(config["bare_evaluation"]["matched_primary"]["seed"])
    thinking_seeds = {
        int(value)
        for value in config["bare_evaluation"]["native_thinking_reference"][
            "seeds"
        ]
    }
    final_seeds = {
        int(value) for value in config["lora"]["final_training_seeds"]
    }
    if mode == "bare-off":
        if (
            seed_value != bare_seed
            or rows[0].get("thinking") is not False
            or adapter_sha is not None
            or training_identity is not None
        ):
            raise ValueError(f"{label} has an invalid matched bare identity")
    elif mode == "bare-on":
        if (
            seed_value not in thinking_seeds
            or rows[0].get("thinking") is not True
            or adapter_sha is not None
            or training_identity is not None
        ):
            raise ValueError(f"{label} has an invalid thinking reference identity")
    elif mode in {"lora-off", "diagnostic-off"}:
        if not isinstance(adapter_sha, str) or len(adapter_sha) != 64:
            if mode == "diagnostic-off" and adapter_sha is None:
                if (
                    seed_value != bare_seed
                    or rows[0].get("thinking") is not False
                    or training_identity is not None
                ):
                    raise ValueError(f"{label} has an invalid base diagnostic")
                return
            raise ValueError(f"{label} has no valid adapter fingerprint")
        if not isinstance(training_identity, Mapping):
            raise ValueError(f"{label} has no adapter training identity")
        if (
            rows[0].get("thinking") is not False
            or training_identity.get("training_seed") != seed_value
            or training_identity.get("protocol_id") != config["protocol_id"]
            or training_identity.get("model_id") != config["model"]["model_id"]
            or training_identity.get("revision") != config["model"]["revision"]
            or training_identity.get("resolved_config_sha256")
            != expected_config_sha
            or training_identity.get("processor_interface_sha256")
            != processor_sha
            or training_identity.get("model_config_sha256")
            != next(iter(model_config_hashes))
            or training_identity.get("dataset_audit_identity")
            != rows[0].get("dataset_audit_identity")
            or not _is_sha256(
                training_identity.get("checkpoint_record_sha256")
            )
        ):
            raise ValueError(f"{label} adapter identity differs from the run")
        if mode == "lora-off" and (
            seed_value not in final_seeds
            or training_identity.get("training_mode") != "final"
        ):
            raise ValueError(f"{label} is not a registered final LoRA run")
        if mode == "diagnostic-off":
            if (
                seed_value not in final_seeds
                or training_identity.get("training_mode")
                != "final"
            ):
                raise ValueError(
                    f"{label} must use a final, not tuning, diagnostic adapter"
                )
        if selection is None or not isinstance(selection.get("selected"), Mapping):
            raise ValueError(
                f"{label} final adapter requires the frozen selection record"
            )
        config_sha = hashlib.sha256(
            canonical_json(config).encode("utf-8")
        ).hexdigest()
        if (
            selection.get("selection_split") != "dev"
            or selection.get("selection_used_final") is not False
            or selection.get("protocol_id") != config["protocol_id"]
            or selection.get("resolved_config_sha256") != config_sha
            or selection.get("prompt_bundle_sha256") != expected_prompt_sha
        ):
            raise ValueError(f"{label} selection record differs from the protocol")
        selected = selection["selected"]
        expected_training = {
            "rank": int(selected["rank"]),
            "alpha": (
                int(selected["rank"])
                * int(config["lora"]["candidate_grid"]["alpha_multiplier"])
            ),
            "dropout": float(config["lora"]["candidate_grid"]["dropout"]),
            "learning_rate": float(selected["learning_rate"]),
            "epoch": int(selected["epoch"]),
            "schedule_horizon_epochs": int(
                config["lora"]["schedule_horizon_epochs"]
            ),
            "selected_checkpoint_epoch": int(selected["epoch"]),
            "prompt_bundle_sha256": expected_prompt_sha,
            "processor_interface_sha256": selection.get(
                "processor_interface_sha256"
            ),
            "model_config_sha256": selection.get("model_config_sha256"),
            "selection_record_sha256": hashlib.sha256(
                canonical_json(selection).encode("utf-8")
            ).hexdigest(),
        }
        if any(
            training_identity.get(key) != value
            for key, value in expected_training.items()
        ):
            raise ValueError(
                f"{label} adapter differs from the dev-selected recipe"
            )
    else:
        raise ValueError(f"{label} has an unregistered inference mode")


def _messages_for_record(
    record: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    dataset_root: Path,
) -> tuple[str, list[dict[str, Any]]]:
    input_type = record.get("input_type", "rgb_history")
    if input_type == "rgb_history":
        source = record["input"]
        frame_paths = [dataset_root / item for item in source["frame_paths"]]
        return str(record["episode_id"]), rule_history_messages(
            record,
            config,
            image_paths=frame_paths,
        )
    if input_type == "oracle_symbolic":
        return str(record["episode_id"]), oracle_messages(record)
    if input_type == "static_state":
        return str(record["scene_id"]), state_readout_messages(
            image_path=dataset_root / record["frame_path"],
            config=config,
        )
    if input_type == "rule_use":
        return str(record["request_id"]), rule_use_messages(
            world_spec=record["world_spec"],
            state=record["state"],
            action=record["action"],
            rule=record["rule"],
        )
    if "request_id" in record and "world_spec" in record and "state" in record:
        return str(record["request_id"]), rule_use_messages(
            world_spec=record["world_spec"],
            state=record["state"],
            action=record["action"],
            rule=record["rule"],
        )
    raise ValueError(f"unsupported input_type: {input_type!r}")


def _cmd_infer(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    dataset_audit_identity = _require_audited_formal_dataset(
        args.dataset_root,
        config=config,
    )
    _validate_inference_mode(
        config,
        mode=args.mode,
        adapter_path=args.adapter_path,
        seed=args.seed,
    )
    settings = _settings_for_run(
        config,
        mode=args.mode,
        seed=args.seed,
        run_id=args.run_id,
    )
    adapter_training_identity = (
        _adapter_training_identity(args.adapter_path)
        if args.adapter_path is not None
        else None
    )
    if adapter_training_identity is not None:
        adapter_training_identity = dict(adapter_training_identity)
        adapter_training_identity["checkpoint_record_sha256"] = (
            _attest_adapter_checkpoint(
                args.adapter_path,
                training_identity=adapter_training_identity,
            )
        )
        if adapter_training_identity["training_seed"] != int(args.seed):
            raise ValueError("adapter training seed differs from inference seed")
        if adapter_training_identity["protocol_id"] != config["protocol_id"]:
            raise ValueError("adapter was produced under a different protocol")
        if (
            adapter_training_identity["model_id"] != config["model"]["model_id"]
            or adapter_training_identity["revision"]
            != config["model"]["revision"]
        ):
            raise ValueError("adapter was trained from a different base checkpoint")
        if adapter_training_identity["visual_condition_id"] != config[
            "visual_profile_selection"
        ]["selected_condition_id"]:
            raise ValueError("adapter used a different visual condition")
        if adapter_training_identity["resolved_config_sha256"] != hashlib.sha256(
            canonical_json(config).encode("utf-8")
        ).hexdigest():
            raise ValueError("adapter was trained under a different resolved config")
        if (
            adapter_training_identity["dataset_audit_identity"]
            != dataset_audit_identity
        ):
            raise ValueError("adapter was trained from a different audited dataset")
        if (
            adapter_training_identity["prompt_bundle_sha256"]
            != prompt_bundle_sha256()
        ):
            raise ValueError("adapter was trained with a different prompt bundle")
        if (
            args.mode == "lora-off"
            and adapter_training_identity["training_mode"] != "final"
        ):
            raise ValueError("lora-off requires a final-training adapter")
        if args.mode == "lora-off" and (
            adapter_training_identity["selected_checkpoint_epoch"]
            != adapter_training_identity["epoch"]
        ):
            raise ValueError(
                "lora-off must load the dev-selected epoch checkpoint"
            )
        if args.mode == "diagnostic-off":
            expected_training_mode = (
                "tuning"
                if int(args.seed) == int(config["lora"]["tuning_seed"])
                else "final"
            )
            if (
                adapter_training_identity["training_mode"]
                != expected_training_mode
            ):
                raise ValueError(
                    "diagnostic adapter training mode differs from its seed role"
                )
    load_kwargs = _json_object(args.load_kwargs)
    processor_kwargs = _json_object(args.processor_kwargs)
    loaded = load_qwen35(
        model_id=config["model"]["model_id"],
        revision=config["model"]["revision"],
        adapter_path=args.adapter_path,
        load_kwargs=load_kwargs,
        processor_kwargs=processor_kwargs,
    )
    if (
        adapter_training_identity is not None
        and adapter_training_identity["processor_interface_sha256"]
        != loaded.processor_interface_sha256
    ):
        raise ValueError(
            "adapter training and inference use different processor interfaces"
        )
    if (
        adapter_training_identity is not None
        and adapter_training_identity["model_config_sha256"]
        != loaded.model_config_sha256
    ):
        raise ValueError(
            "adapter training and inference use different model configs"
        )
    records = read_jsonl(args.manifest)
    destination = Path(args.output)
    existing: set[str] = set()
    existing_rows: dict[str, Mapping[str, Any]] = {}
    config_sha256 = hashlib.sha256(
        canonical_json(config).encode("utf-8")
    ).hexdigest()
    if destination.exists():
        for row in read_jsonl(destination):
            identity = row.get("request_id", row.get("scene_id", row.get("episode_id")))
            if not isinstance(identity, str) or identity in existing:
                raise ValueError("existing output has invalid/duplicate identities")
            expected_metadata = {
                "condition_id": settings.condition_id,
                "seed": settings.seed,
                "thinking": settings.thinking,
                "model_id": loaded.model_id,
                "revision": loaded.revision,
                "adapter_path": loaded.adapter_path,
                "adapter_sha256": loaded.adapter_sha256,
                "protocol_id": config["protocol_id"],
                "visual_condition_id": config["visual_profile_selection"][
                    "selected_condition_id"
                ],
                "config_sha256": config_sha256,
                "prompt_bundle_sha256": prompt_bundle_sha256(),
                "processor_interface_sha256": loaded.processor_interface_sha256,
                "model_config_sha256": loaded.model_config_sha256,
                "loader_environment_sha256": loaded.loader_environment_sha256,
                "dataset_audit_identity": dataset_audit_identity,
                "adapter_training_identity": adapter_training_identity,
                "inference_mode": args.mode,
            }
            if any(row.get(key) != value for key, value in expected_metadata.items()):
                raise ValueError(
                    "existing output metadata differs from the requested run"
                )
            existing.add(identity)
            existing_rows[identity] = row
    written = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        for record in records:
            identity, messages = _messages_for_record(
                record,
                config=config,
                dataset_root=Path(args.dataset_root),
            )
            frame_content_sha256 = _verified_frame_hashes(
                record,
                args.dataset_root,
            )
            input_sha256 = public_input_sha256(record)
            input_condition = str(
                record.get(
                    "condition",
                    (
                        "normal_rgb"
                        if record.get("input_type", "rgb_history")
                        == "rgb_history"
                        else record.get("input_type")
                    ),
                )
            )
            if identity in existing:
                prior = existing_rows[identity]
                if (
                    prior.get("input_sha256") != input_sha256
                    or prior.get("input_condition") != input_condition
                    or prior.get("frame_content_sha256")
                    != frame_content_sha256
                ):
                    raise ValueError(
                        "existing output was produced from a different input"
                    )
                continue
            result = generate_one(
                loaded=loaded,
                episode_id=identity,
                messages=messages,
                settings=settings,
                require_images=count_image_blocks(messages) > 0,
            ).to_json_dict()
            result.update(
                {
                    "input_sha256": input_sha256,
                    "frame_content_sha256": frame_content_sha256,
                    "input_condition": input_condition,
                    "protocol_id": config["protocol_id"],
                    "visual_condition_id": config[
                        "visual_profile_selection"
                    ]["selected_condition_id"],
                    "config_sha256": config_sha256,
                    "prompt_bundle_sha256": prompt_bundle_sha256(),
                    "processor_interface_sha256": (
                        loaded.processor_interface_sha256
                    ),
                    "model_config_sha256": loaded.model_config_sha256,
                    "loader_environment_sha256": (
                        loaded.loader_environment_sha256
                    ),
                    "dataset_audit_identity": dataset_audit_identity,
                    "adapter_training_identity": adapter_training_identity,
                    "inference_mode": args.mode,
                }
            )
            if "scene_id" in record:
                result["scene_id"] = record["scene_id"]
            if "request_id" in record:
                result["request_id"] = record["request_id"]
                result["episode_id"] = record.get("episode_id", identity)
            handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            handle.flush()
            existing.add(identity)
            written += 1
    print(
        json.dumps(
            {
                "manifest_rows": len(records),
                "new_outputs": written,
                "total_outputs": len(existing),
                "output": str(destination),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _cmd_score_panel(args: argparse.Namespace) -> None:
    predictions = read_jsonl(args.predictions)
    labels = read_jsonl(args.labels)
    _require_complete_attempt_rows(
        predictions,
        labels,
        label="rule panel predictions",
    )
    if not args.allow_unregistered_mock:
        config = load_config(args.config, require_resolved_profile=True)
        if args.dataset_dir is None:
            raise ValueError("formal panel scoring requires --dataset-dir")
        audit_identity = _require_audited_formal_dataset(
            args.dataset_dir,
            config=config,
        )
        _validate_registered_rule_labels(
            labels,
            config=config,
            cross_episode=bool(args.cross_episode),
        )
        canonical_label_path = _canonical_rule_label_path(
            labels,
            dataset_dir=args.dataset_dir,
            config=config,
        )
        _require_canonical_labels(
            labels,
            canonical_path=canonical_label_path,
            label="rule panel labels",
        )
        if "controls" in canonical_label_path.parts:
            condition_paths = [
                f"controls/{kind}/{condition}.jsonl"
                for kind in ("public", "scorer_only")
                for condition in config["diagnostics"]["control_conditions"]
            ]
            _require_derived_receipt(
                Path(args.dataset_dir) / "controls" / "receipt.json",
                root=Path(args.dataset_dir),
                relative_paths=condition_paths,
                config=config,
                dataset_audit_identity=audit_identity,
            )
        selection = (
            load_json(Path(args.selection_record))
            if args.selection_record is not None
            else None
        )
        _validate_registered_run_rows(
            predictions,
            config=config,
            selection=selection,
            label="rule panel predictions",
        )
        _require_prediction_dataset_identity(
            predictions,
            dataset_audit_identity=audit_identity,
            label="rule panel predictions",
        )
    if args.cross_episode:
        score = score_cross_episode_panel(
            prediction_rows=predictions,
            recipient_label_rows=labels,
            donor_label_rows=labels,
        )
    else:
        score = score_rule_panel(
            prediction_rows=predictions,
            label_rows=labels,
            private_rows=labels if args.private_executor else None,
            private_evaluator=(
                private_executor_evaluator if args.private_executor else None
            ),
        )
    payload = score.to_dict()
    if not args.allow_unregistered_mock:
        payload["dataset_audit_identity"] = audit_identity
    write_json(args.output_json, payload)
    if args.output_markdown:
        Path(args.output_markdown).write_text(
            panel_markdown(args.title, score),
            encoding="utf-8",
        )
    print(args.output_json)


def _seed_paths(values: Sequence[str]) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {}
    for value in values:
        seed_text, separator, path = value.partition("=")
        if not separator:
            raise ValueError("--lora must use SEED=PATH")
        seed = int(seed_text)
        if seed in result:
            raise ValueError("duplicate LoRA seed")
        result[seed] = read_jsonl(path)
    return result


def _require_fresh_training_output(path: Path) -> None:
    """Prevent an old adapter from being relabeled by a new setup record."""

    if path.exists() and any(path.iterdir()):
        raise ValueError(
            "training output directory is not empty; use a fresh run directory "
            "instead of overwriting or implicitly resuming an adapter"
        )


def _checkpoint_records(
    output_dir: Path,
    *,
    expected_epochs: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """Bind every required epoch checkpoint to weights and training identity."""

    expected = {int(value) for value in expected_epochs}
    records: dict[int, dict[str, Any]] = {}
    for checkpoint in sorted(output_dir.glob("checkpoint-*")):
        if not checkpoint.is_dir():
            continue
        identity = _adapter_training_identity(checkpoint)
        epoch = int(identity["epoch"])
        if epoch not in expected:
            raise ValueError(f"unexpected epoch checkpoint: {checkpoint}")
        if epoch in records:
            raise ValueError(f"multiple checkpoints represent epoch {epoch}")
        records[epoch] = {
            "relative_path": checkpoint.relative_to(output_dir).as_posix(),
            "adapter_sha256": adapter_artifact_sha256(checkpoint),
            "training_identity": identity,
        }
    if set(records) != expected:
        raise ValueError(
            "training did not save exactly one selectable checkpoint for every "
            f"registered epoch; expected={sorted(expected)}, "
            f"observed={sorted(records)}"
        )
    return {str(epoch): records[epoch] for epoch in sorted(records)}


def _cmd_score_primary(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    audit_identity = _require_audited_formal_dataset(
        args.dataset_dir,
        config=config,
    )
    selection = load_json(Path(args.selection_record))
    if not isinstance(selection, Mapping) or not isinstance(
        selection.get("selected"), Mapping
    ):
        raise ValueError("primary scoring requires a valid frozen selection record")
    config_sha256 = hashlib.sha256(
        canonical_json(config).encode("utf-8")
    ).hexdigest()
    if (
        selection.get("selection_split") != "dev"
        or selection.get("selection_used_final") is not False
        or selection.get("protocol_id") != config["protocol_id"]
        or selection.get("resolved_config_sha256") != config_sha256
        or selection.get("prompt_bundle_sha256") != prompt_bundle_sha256()
        or selection.get("dataset_audit_identity") != audit_identity
    ):
        raise ValueError("selection record is not bound to this resolved protocol")
    selection_processor_sha = selection.get("processor_interface_sha256")
    if (
        not isinstance(selection_processor_sha, str)
        or len(selection_processor_sha) != 64
    ):
        raise ValueError("selection record has no processor interface identity")
    selection_model_config_sha = selection.get("model_config_sha256")
    if not _is_sha256(selection_model_config_sha):
        raise ValueError("selection record has no model-config identity")
    selected = selection["selected"]
    selected_identity = {
        "training_mode": "final",
        "rank": int(selected["rank"]),
        "alpha": (
            int(selected["rank"])
            * int(config["lora"]["candidate_grid"]["alpha_multiplier"])
        ),
        "dropout": float(config["lora"]["candidate_grid"]["dropout"]),
        "learning_rate": float(selected["learning_rate"]),
        "epoch": int(selected["epoch"]),
        "schedule_horizon_epochs": int(
            config["lora"]["schedule_horizon_epochs"]
        ),
        "selected_checkpoint_epoch": int(selected["epoch"]),
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "processor_interface_sha256": selection_processor_sha,
        "model_config_sha256": selection_model_config_sha,
        "protocol_id": config["protocol_id"],
        "model_id": config["model"]["model_id"],
        "revision": config["model"]["revision"],
        "visual_condition_id": config["visual_profile_selection"][
            "selected_condition_id"
        ],
        "resolved_config_sha256": config_sha256,
        "selection_record_sha256": hashlib.sha256(
            canonical_json(selection).encode("utf-8")
        ).hexdigest(),
    }
    labels = read_jsonl(args.labels)
    _validate_registered_rule_labels(
        labels,
        config=config,
        cross_episode=False,
    )
    _require_canonical_labels(
        labels,
        canonical_path=(
            Path(args.dataset_dir)
            / "scorer_only"
            / "final_combined_ood.jsonl"
        ),
        label="primary labels",
    )
    bare_rows = read_jsonl(args.bare)
    lora_rows_by_seed = _seed_paths(args.lora)
    expected_lora_seeds = {
        int(value) for value in config["lora"]["final_training_seeds"]
    }
    if set(lora_rows_by_seed) != expected_lora_seeds:
        raise ValueError("primary score inputs differ from registered LoRA seeds")
    _validate_formal_prediction_rows(
        bare_rows,
        config=config,
        expected_seed=int(config["bare_evaluation"]["matched_primary"]["seed"]),
        adapter_required=False,
        expected_inference_mode="bare-off",
        expected_training_identity=None,
        label="bare primary predictions",
    )
    _require_prediction_dataset_identity(
        bare_rows,
        dataset_audit_identity=audit_identity,
        label="bare primary predictions",
    )
    for seed, rows in lora_rows_by_seed.items():
        expected_identity = dict(selected_identity)
        expected_identity["training_seed"] = seed
        _validate_formal_prediction_rows(
            rows,
            config=config,
            expected_seed=seed,
            adapter_required=True,
            expected_inference_mode="lora-off",
            expected_training_identity=expected_identity,
            label=f"LoRA seed {seed} predictions",
        )
        _require_prediction_dataset_identity(
            rows,
            dataset_audit_identity=audit_identity,
            label=f"LoRA seed {seed} predictions",
        )
    adapter_hashes = {
        str(row["adapter_sha256"])
        for rows in lora_rows_by_seed.values()
        for row in rows
    }
    if any(
        len(
            {
                str(row["adapter_sha256"])
                for row in rows
            }
        )
        > 1
        for rows in lora_rows_by_seed.values()
    ):
        raise ValueError("one LoRA seed prediction set contains multiple adapters")
    if len(adapter_hashes) != len(lora_rows_by_seed):
        raise ValueError("the three final seeds must use three distinct adapters")
    expected_primary_rows = int(
        config["data"]["splits"]["final_combined_ood"]["episodes"]
    )
    if len(labels) != expected_primary_rows or any(
        row.get("split") != "final_combined_ood" for row in labels
    ):
        raise ValueError("primary labels are not the frozen final_combined_ood panel")
    _require_complete_attempt_rows(
        bare_rows,
        labels,
        label="bare primary predictions",
    )
    for seed, rows in lora_rows_by_seed.items():
        _require_complete_attempt_rows(
            rows,
            labels,
            label=f"LoRA seed {seed} primary predictions",
        )
    preprocessing_hashes = {
        row.get("processor_interface_sha256") for row in bare_rows
    }
    model_config_hashes = {row.get("model_config_sha256") for row in bare_rows}
    for rows in lora_rows_by_seed.values():
        preprocessing_hashes.update(
            row.get("processor_interface_sha256") for row in rows
        )
        model_config_hashes.update(
            row.get("model_config_sha256") for row in rows
        )
    if len(preprocessing_hashes) != 1:
        raise ValueError(
            "primary bare and LoRA runs use different processor interfaces"
        )
    if len(model_config_hashes) != 1:
        raise ValueError(
            "primary bare and LoRA runs use different model configs"
        )
    payload = primary_result(
        config=config,
        bare_rows=bare_rows,
        lora_rows_by_seed=lora_rows_by_seed,
        label_rows=labels,
        private_rows=labels,
        private_evaluator=private_executor_evaluator,
    )
    payload["dataset_audit_identity"] = audit_identity
    write_json(args.output, payload)
    print(args.output)


def _cmd_select_recipe(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    audit_identity = _require_audited_formal_dataset(
        args.dataset_dir,
        config=config,
    )
    specification = load_json(Path(args.candidates))
    if not isinstance(specification, list):
        raise ValueError("candidate file must contain a JSON array")
    candidates: list[dict[str, Any]] = []
    for row in specification:
        if not isinstance(row, dict):
            raise ValueError("candidate row must be an object")
        candidate = dict(row)
        candidate["prediction_rows"] = read_jsonl(candidate.pop("predictions"))
        _validate_formal_prediction_rows(
            candidate["prediction_rows"],
            config=config,
            expected_seed=int(config["lora"]["tuning_seed"]),
            adapter_required=True,
            expected_inference_mode="diagnostic-off",
            expected_training_identity={
                "training_mode": "tuning",
                "training_seed": int(config["lora"]["tuning_seed"]),
                "rank": int(candidate["rank"]),
                "alpha": (
                    int(candidate["rank"])
                    * int(config["lora"]["candidate_grid"]["alpha_multiplier"])
                ),
                "dropout": float(config["lora"]["candidate_grid"]["dropout"]),
                "learning_rate": float(candidate["learning_rate"]),
                "epoch": int(candidate["epoch"]),
                "schedule_horizon_epochs": int(
                    config["lora"]["schedule_horizon_epochs"]
                ),
                "selected_checkpoint_epoch": None,
                "prompt_bundle_sha256": prompt_bundle_sha256(),
                "protocol_id": config["protocol_id"],
                "model_id": config["model"]["model_id"],
                "revision": config["model"]["revision"],
                "visual_condition_id": config["visual_profile_selection"][
                    "selected_condition_id"
                ],
                "resolved_config_sha256": hashlib.sha256(
                    canonical_json(config).encode("utf-8")
                ).hexdigest(),
            },
            label=f"dev candidate {candidate.get('run_id', '<missing>')}",
        )
        _require_prediction_dataset_identity(
            candidate["prediction_rows"],
            dataset_audit_identity=audit_identity,
            label=f"dev candidate {candidate.get('run_id', '<missing>')}",
        )
        candidates.append(candidate)
    grid = config["lora"]["candidate_grid"]
    expected_identities = {
        (int(rank), float(learning_rate), int(epoch))
        for rank in grid["rank"]
        for learning_rate in grid["learning_rate"]
        for epoch in grid["candidate_epochs"]
    }
    observed_identities = {
        (
            int(candidate["rank"]),
            float(candidate["learning_rate"]),
            int(candidate["epoch"]),
        )
        for candidate in candidates
    }
    if observed_identities != expected_identities or len(candidates) != len(
        expected_identities
    ):
        raise ValueError("dev candidate file must contain the complete 12-snapshot grid")
    labels = read_jsonl(args.labels)
    _validate_registered_rule_labels(
        labels,
        config=config,
        cross_episode=False,
    )
    _require_canonical_labels(
        labels,
        canonical_path=Path(args.dataset_dir) / "scorer_only" / "dev.jsonl",
        label="recipe-selection labels",
    )
    expected_dev_rows = int(config["data"]["splits"]["dev"]["episodes"])
    if len(labels) != expected_dev_rows or any(
        row.get("split") != "dev" for row in labels
    ):
        raise ValueError("recipe selection labels are not the frozen dev panel")
    for candidate in candidates:
        _require_complete_attempt_rows(
            candidate["prediction_rows"],
            labels,
            label=f"dev candidate {candidate.get('run_id', '<missing>')}",
        )
    candidate_hashes: dict[tuple[int, float, int], str] = {}
    candidate_checkpoint_hashes: dict[tuple[int, float, int], str] = {}
    for candidate in candidates:
        hashes = {
            str(row["adapter_sha256"])
            for row in candidate["prediction_rows"]
        }
        if len(hashes) != 1:
            raise ValueError("one dev candidate contains multiple adapters")
        identity = (
            int(candidate["rank"]),
            float(candidate["learning_rate"]),
            int(candidate["epoch"]),
        )
        candidate_hashes[identity] = next(iter(hashes))
        checkpoint_hashes = {
            str(
                row["adapter_training_identity"]["checkpoint_record_sha256"]
            )
            for row in candidate["prediction_rows"]
        }
        if len(checkpoint_hashes) != 1:
            raise ValueError(
                "one dev candidate contains multiple checkpoint records"
            )
        candidate_checkpoint_hashes[identity] = next(
            iter(checkpoint_hashes)
        )
    if len(set(candidate_hashes.values())) != len(candidate_hashes):
        raise ValueError("distinct dev snapshots reuse an identical adapter")
    preprocessing_hashes = {
        row.get("processor_interface_sha256")
        for candidate in candidates
        for row in candidate["prediction_rows"]
    }
    model_config_hashes = {
        row.get("model_config_sha256")
        for candidate in candidates
        for row in candidate["prediction_rows"]
    }
    if len(preprocessing_hashes) != 1:
        raise ValueError("dev candidates use different processor interfaces")
    if len(model_config_hashes) != 1:
        raise ValueError("dev candidates use different model configs")
    result = select_lora_recipe(
        candidates=candidates,
        label_rows=labels,
    )
    result["dev_label_sha256"] = _rows_sha256(labels)
    result["protocol_id"] = config["protocol_id"]
    result["resolved_config_sha256"] = hashlib.sha256(
        canonical_json(config).encode("utf-8")
    ).hexdigest()
    result["prompt_bundle_sha256"] = prompt_bundle_sha256()
    result["processor_interface_sha256"] = next(iter(preprocessing_hashes))
    result["model_config_sha256"] = next(iter(model_config_hashes))
    result["dataset_audit_identity"] = audit_identity
    result["candidate_adapter_sha256"] = {
        f"r{rank}__lr{learning_rate:.8g}__e{epoch}": adapter_sha
        for (rank, learning_rate, epoch), adapter_sha in sorted(
            candidate_hashes.items()
        )
    }
    result["candidate_checkpoint_record_sha256"] = {
        f"r{rank}__lr{learning_rate:.8g}__e{epoch}": checkpoint_sha
        for (rank, learning_rate, epoch), checkpoint_sha in sorted(
            candidate_checkpoint_hashes.items()
        )
    }
    write_json(args.output, result)
    print(args.output)


def _validated_rule_use_source_hash(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    dataset_dir: str | Path,
    dataset_audit_identity: Mapping[str, Any],
    model_run_id: str,
    selection: Mapping[str, Any] | None,
) -> str:
    """Validate and fingerprint the complete final run used to make probes."""

    labels = read_jsonl(
        Path(dataset_dir) / "scorer_only" / "final_combined_ood.jsonl"
    )
    _validate_registered_rule_labels(
        labels,
        config=config,
        cross_episode=False,
    )
    _require_canonical_labels(
        labels,
        canonical_path=(
            Path(dataset_dir)
            / "scorer_only"
            / "final_combined_ood.jsonl"
        ),
        label="rule-use source labels",
    )
    _require_complete_attempt_rows(
        rows,
        labels,
        label="rule-use source predictions",
    )
    labels_by_id = {str(row["episode_id"]): row for row in labels}
    for row in rows:
        episode_id = str(row["episode_id"])
        if (
            row.get("input_sha256")
            != labels_by_id[episode_id].get("input_sha256")
            or row.get("input_condition") != "normal_rgb"
        ):
            raise ValueError(
                "rule-use source prediction differs from its canonical input"
            )
    _validate_registered_run_rows(
        rows,
        config=config,
        selection=selection,
        label="rule-use source predictions",
    )
    _require_prediction_dataset_identity(
        rows,
        dataset_audit_identity=dataset_audit_identity,
        label="rule-use source predictions",
    )
    if any(row.get("condition_id") != model_run_id for row in rows):
        raise ValueError(
            "rule-use source predictions differ from the named normal RGB run"
        )
    return _rows_sha256(rows)


def _cmd_rule_use_requests(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    model_run_id = _validate_artifact_id(
        args.model_run_id,
        label="model_run_id",
    )
    audit_identity = _require_audited_formal_dataset(
        args.dataset_dir,
        config=config,
    )
    main_prediction_rows = read_jsonl(args.main_predictions)
    selection = (
        load_json(Path(args.selection_record))
        if args.selection_record is not None
        else None
    )
    source_prediction_rows_sha256 = _validated_rule_use_source_hash(
        main_prediction_rows,
        config=config,
        dataset_dir=args.dataset_dir,
        dataset_audit_identity=audit_identity,
        model_run_id=model_run_id,
        selection=selection,
    )
    result = materialize_rule_use_requests(
        config,
        args.dataset_dir,
        main_prediction_rows=main_prediction_rows,
        model_run_id=model_run_id,
        source_prediction_rows_sha256=source_prediction_rows_sha256,
    )
    prefix = f"rule_use/{model_run_id}"
    _write_derived_receipt(
        Path(args.dataset_dir) / prefix / "receipt.json",
        root=Path(args.dataset_dir),
        relative_paths=(
            f"{prefix}/public.jsonl",
            f"{prefix}/scorer_only.jsonl",
        ),
        config=config,
        dataset_audit_identity=audit_identity,
        source_artifact_sha256={
            "main_prediction_rows": source_prediction_rows_sha256
        },
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _cmd_score_rule_use(args: argparse.Namespace) -> None:
    predictions = read_jsonl(args.predictions)
    labels = read_jsonl(args.labels)
    _require_complete_attempt_rows(
        predictions,
        labels,
        identity_key="request_id",
        label="rule-use predictions",
    )
    if not args.allow_unregistered_mock:
        config = load_config(args.config, require_resolved_profile=True)
        if args.dataset_dir is None or args.model_run_id is None:
            raise ValueError(
                "formal rule-use scoring requires --dataset-dir and --model-run-id"
            )
        audit_identity = _require_audited_formal_dataset(
            args.dataset_dir,
            config=config,
        )
        model_run_id = _validate_artifact_id(
            args.model_run_id,
            label="model_run_id",
        )
        if args.main_predictions is None:
            raise ValueError(
                "formal rule-use scoring requires --main-predictions"
            )
        selection = (
            load_json(Path(args.selection_record))
            if args.selection_record is not None
            else None
        )
        main_prediction_rows = read_jsonl(args.main_predictions)
        source_prediction_rows_sha256 = _validated_rule_use_source_hash(
            main_prediction_rows,
            config=config,
            dataset_dir=args.dataset_dir,
            dataset_audit_identity=audit_identity,
            model_run_id=model_run_id,
            selection=selection,
        )
        prefix = f"rule_use/{model_run_id}"
        _require_derived_receipt(
            Path(args.dataset_dir) / prefix / "receipt.json",
            root=Path(args.dataset_dir),
            relative_paths=(
                f"{prefix}/public.jsonl",
                f"{prefix}/scorer_only.jsonl",
            ),
            config=config,
            dataset_audit_identity=audit_identity,
            source_artifact_sha256={
                "main_prediction_rows": source_prediction_rows_sha256
            },
        )
        _validate_registered_rule_use_labels(labels, config=config)
        _require_canonical_labels(
            labels,
            canonical_path=(
                Path(args.dataset_dir)
                / "rule_use"
                / model_run_id
                / "scorer_only.jsonl"
            ),
            label="rule-use labels",
        )
        _validate_registered_run_rows(
            predictions,
            config=config,
            selection=selection,
            label="rule-use predictions",
        )
        _require_prediction_dataset_identity(
            predictions,
            dataset_audit_identity=audit_identity,
            label="rule-use predictions",
        )
    result = score_rule_use(predictions, labels)
    if not args.allow_unregistered_mock:
        result["dataset_audit_identity"] = audit_identity
    write_json(args.output, result)
    print(args.output)


def _cmd_score_retention(args: argparse.Namespace) -> None:
    predictions = read_jsonl(args.predictions)
    labels = read_jsonl(args.labels)
    _require_complete_attempt_rows(
        predictions,
        labels,
        identity_key="scene_id",
        label="static-retention predictions",
    )
    if not args.allow_unregistered_mock:
        config = load_config(args.config, require_resolved_profile=True)
        if args.dataset_dir is None:
            raise ValueError("formal retention scoring requires --dataset-dir")
        audit_identity = _require_audited_formal_dataset(
            args.dataset_dir,
            config=config,
        )
        _require_derived_receipt(
            Path(args.dataset_dir) / "static_retention" / "receipt.json",
            root=Path(args.dataset_dir),
            relative_paths=(
                "static_retention/public.jsonl",
                "static_retention/scorer_only.jsonl",
            ),
            config=config,
            dataset_audit_identity=audit_identity,
        )
        _validate_registered_retention_labels(labels, config=config)
        _require_canonical_labels(
            labels,
            canonical_path=(
                Path(args.dataset_dir)
                / "static_retention"
                / "scorer_only.jsonl"
            ),
            label="static-retention labels",
        )
        selection = (
            load_json(Path(args.selection_record))
            if args.selection_record is not None
            else None
        )
        _validate_registered_run_rows(
            predictions,
            config=config,
            selection=selection,
            label="static-retention predictions",
        )
        _require_prediction_dataset_identity(
            predictions,
            dataset_audit_identity=audit_identity,
            label="static-retention predictions",
        )
    result = score_static_retention(predictions, labels)
    if not args.allow_unregistered_mock:
        result["dataset_audit_identity"] = audit_identity
    write_json(args.output, result)
    print(args.output)


def _validate_reference_training_load_kwargs(
    load_kwargs: Mapping[str, Any],
) -> None:
    unsupported_parallel = {"tp_plan", "device_mesh"}.intersection(load_kwargs)
    if unsupported_parallel:
        raise ValueError(
            "the reference trainer cannot infer the true data-parallel group "
            f"when using {sorted(unsupported_parallel)}; adapt the runtime batch "
            "audit to the server's actual DP group before enabling tensor parallelism"
        )


def _cmd_train(args: argparse.Namespace) -> None:
    config = load_config(args.config, require_resolved_profile=True)
    root = Path(args.dataset_dir)
    dataset_audit_identity = _require_audited_formal_dataset(
        root,
        config=config,
    )
    load_kwargs = _json_object(args.load_kwargs)
    _validate_reference_training_load_kwargs(load_kwargs)
    output_dir = Path(args.output_dir)
    candidate_grid = config["lora"]["candidate_grid"]
    rank = int(args.rank)
    learning_rate = float(args.learning_rate)
    seed = int(args.seed)
    schedule_horizon_epochs = int(config["lora"]["schedule_horizon_epochs"])
    candidate_epochs = [
        int(value) for value in candidate_grid["candidate_epochs"]
    ]
    if schedule_horizon_epochs != max(candidate_epochs):
        raise ValueError("schedule horizon differs from the candidate snapshots")
    if rank not in candidate_grid["rank"]:
        raise ValueError("rank is not preregistered")
    if learning_rate not in candidate_grid["learning_rate"]:
        raise ValueError("learning rate is not preregistered")
    selected_checkpoint_epoch: int | None = None
    selection_record_sha256: str | None = None
    selection: Mapping[str, Any] | None = None
    if args.mode == "tuning":
        if seed != int(config["lora"]["tuning_seed"]):
            raise ValueError("tuning seed differs from config")
    elif seed not in config["lora"]["final_training_seeds"]:
        raise ValueError("final training seed is not preregistered")
    if args.mode == "final":
        if args.selection_record is None:
            raise ValueError("final training requires the frozen dev selection record")
        selection = load_json(Path(args.selection_record))
        if not isinstance(selection, Mapping) or not isinstance(
            selection.get("selected"), Mapping
        ):
            raise ValueError("selection record has no selected recipe")
        selected = selection["selected"]
        selected_identity = (
            int(selected["rank"]),
            float(selected["learning_rate"]),
        )
        if (rank, learning_rate) != selected_identity:
            raise ValueError("final recipe differs from the frozen dev selection")
        selected_checkpoint_epoch = int(selected["epoch"])
        if selected_checkpoint_epoch not in candidate_epochs:
            raise ValueError("selected epoch is not a registered snapshot")
        if selection.get("selection_split") != "dev" or selection.get(
            "selection_used_final"
        ) is not False:
            raise ValueError("selection record does not prove dev-only selection")
        if (
            selection.get("protocol_id") != config["protocol_id"]
            or selection.get("resolved_config_sha256")
            != hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()
            or selection.get("prompt_bundle_sha256")
            != prompt_bundle_sha256()
            or selection.get("dataset_audit_identity")
            != dataset_audit_identity
        ):
            raise ValueError(
                "selection record belongs to a different resolved protocol"
            )
        dev_labels = read_jsonl(root / "scorer_only" / "dev.jsonl")
        if selection.get("dev_label_sha256") != _rows_sha256(dev_labels):
            raise ValueError(
                "selection record is not bound to this dataset's dev labels"
            )
        selection_record_sha256 = hashlib.sha256(
            canonical_json(selection).encode("utf-8")
        ).hexdigest()
    elif args.selection_record is not None:
        raise ValueError("--selection-record is only valid for final training")
    _require_fresh_training_output(output_dir)

    public = read_jsonl(root / "public" / "train.jsonl")
    labels = read_jsonl(root / "trainer_only" / "train_targets.jsonl")
    scorer = read_jsonl(root / "scorer_only" / "train.jsonl")
    groups = read_jsonl(root / "scorer_only" / "groups" / "train.jsonl")
    public_by_id = {row["episode_id"]: row for row in public}
    label_by_id = {row["episode_id"]: row["target"] for row in labels}
    scorer_by_id = {row["episode_id"]: row for row in scorer}
    if set(public_by_id) != set(label_by_id) or set(public_by_id) != set(
        scorer_by_id
    ):
        raise ValueError("train public/target/scorer denominators differ")
    for episode_id, public_row in public_by_id.items():
        _verified_frame_hashes(public_row, root)
        scorer_row = scorer_by_id[episode_id]
        config_id = scorer_row.get("rule_config_id")
        expected_target = config["task"]["rule_configs"].get(config_id)
        if expected_target is None:
            raise ValueError("train scorer has an unknown rule_config_id")
        if (
            scorer_row.get("target") != expected_target
            or label_by_id[episode_id] != expected_target
        ):
            raise ValueError("train target disagrees with scorer/executor rule")
        if scorer_row.get("input_sha256") != public_input_sha256(public_row):
            raise ValueError("train public input fingerprint differs from scorer")
    selected_groups = (
        set(tuning_group_ids(config, groups))
        if args.mode == "tuning"
        else {str(row["scenario_group_id"]) for row in groups}
    )
    examples = []
    prompt_text = rule_prompt_text(config)
    for episode_id in sorted(public_by_id):
        private = scorer_by_id[episode_id]
        if private["scenario_group_id"] not in selected_groups:
            continue
        source = public_by_id[episode_id]["input"]
        examples.append(
            make_training_example(
                episode_id=episode_id,
                prompt_text=prompt_text,
                frame_paths=[
                    root / relative for relative in source["frame_paths"]
                ],
                actions=source["actions"],
                target=label_by_id[episode_id],
            )
        )
    expected_groups = (
        int(config["lora"]["tuning_train_groups"])
        if args.mode == "tuning"
        else int(config["lora"]["final_training_groups"])
    )
    if len(examples) != expected_groups * 4:
        raise ValueError("selected training episode count differs from protocol")
    train_dataset = make_trl_vlm_dataset(examples)
    loaded = load_qwen35(
        model_id=config["model"]["model_id"],
        revision=config["model"]["revision"],
        load_kwargs=load_kwargs,
        processor_kwargs=_json_object(args.processor_kwargs),
    )
    if args.mode == "final" and (
        selection is None
        or selection.get("processor_interface_sha256")
        != loaded.processor_interface_sha256
        or selection.get("model_config_sha256") != loaded.model_config_sha256
    ):
        raise ValueError(
            "final training model/processor interface differs from dev selection"
        )
    lora = config["lora"]
    recipe = TrainingRecipe(
        output_dir=args.output_dir,
        rank=rank,
        alpha=rank * int(candidate_grid["alpha_multiplier"]),
        dropout=float(candidate_grid["dropout"]),
        learning_rate=learning_rate,
        num_train_epochs=schedule_horizon_epochs,
        per_device_train_batch_size=int(args.per_device_batch),
        gradient_accumulation_steps=int(args.gradient_accumulation),
        data_parallel_replicas=int(args.data_parallel_replicas),
        expected_effective_batch_episodes=int(lora["effective_batch_episodes"]),
        seed=seed,
        data_seed=seed,
        optimizer=str(lora["optimizer"]),
        weight_decay=float(lora["weight_decay"]),
        adam_beta1=float(lora["betas"][0]),
        adam_beta2=float(lora["betas"][1]),
        adam_epsilon=float(lora["epsilon"]),
        scheduler=str(lora["scheduler"]),
        warmup_ratio=float(lora["warmup_ratio"]),
        max_grad_norm=float(lora["max_grad_norm"]),
        gradient_checkpointing=bool(args.gradient_checkpointing),
        logging_steps=int(args.logging_steps),
    )
    prepared = prepare_sft_training(
        base_model=loaded.model,
        processor=loaded.processor,
        train_dataset=train_dataset,
        eval_dataset=None,
        recipe=recipe,
        target_audit_path=output_dir / "target_modules.json",
        environment_sft_kwargs=_json_object(args.environment_sft_kwargs),
    )
    write_training_setup(
        output_dir / "training_setup.json",
        prepared,
    )
    setup_path = output_dir / "training_setup.json"
    setup = load_json(setup_path)
    if not isinstance(setup, dict):
        raise ValueError("generated training setup is not a JSON object")
    setup.update(
        {
            "protocol_id": config["protocol_id"],
            "model_id": config["model"]["model_id"],
            "revision": config["model"]["revision"],
            "visual_condition_id": config["visual_profile_selection"][
                "selected_condition_id"
            ],
            "resolved_config_sha256": hashlib.sha256(
                canonical_json(config).encode("utf-8")
            ).hexdigest(),
            "experiment_training_mode": args.mode,
            "selection_record_sha256": selection_record_sha256,
            "selected_checkpoint_epoch": selected_checkpoint_epoch,
            "prompt_bundle_sha256": prompt_bundle_sha256(),
            "processor_interface_sha256": loaded.processor_interface_sha256,
            "model_config_sha256": loaded.model_config_sha256,
            "loader_environment_sha256": loaded.loader_environment_sha256,
            "dataset_audit_identity": dataset_audit_identity,
        }
    )
    write_json(setup_path, setup)
    metrics = train_and_save(prepared)
    write_json(output_dir / "train_metrics.json", dict(metrics))
    checkpoints = _checkpoint_records(
        output_dir,
        expected_epochs=candidate_epochs,
    )
    write_json(
        output_dir / "epoch_checkpoints.json",
        {
            "schedule_horizon_epochs": schedule_horizon_epochs,
            "checkpoints": checkpoints,
        },
    )
    if selected_checkpoint_epoch is not None:
        write_json(
            output_dir / "selected_checkpoint.json",
            {
                "selection_record_sha256": selection_record_sha256,
                "selected_checkpoint_epoch": selected_checkpoint_epoch,
                **checkpoints[str(selected_checkpoint_epoch)],
            },
        )
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="visual-rule-baseline")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="frozen experiment config JSON",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-config")
    validate.add_argument("--require-resolved-profile", action="store_true")
    validate.set_defaults(func=_cmd_validate)

    build = sub.add_parser("build-data")
    build.add_argument("--output-dir", required=True)
    build.add_argument(
        "--smoke-groups",
        type=int,
        help="non-formal: build this many groups in every split",
    )
    build.set_defaults(func=_cmd_build_data)

    audit = sub.add_parser("audit-data")
    audit.add_argument("--dataset-dir", required=True)
    expectation = audit.add_mutually_exclusive_group()
    expectation.add_argument(
        "--expect-formal",
        action="store_const",
        const=True,
        default=None,
        dest="expect_formal",
    )
    expectation.add_argument(
        "--expect-smoke",
        action="store_const",
        const=False,
        dest="expect_formal",
    )
    audit.set_defaults(func=_cmd_audit_data)

    controls = sub.add_parser("build-controls")
    controls.add_argument("--dataset-dir", required=True)
    controls.set_defaults(func=_cmd_controls)

    retention = sub.add_parser("build-retention")
    retention.add_argument("--dataset-dir", required=True)
    retention.set_defaults(func=_cmd_retention)

    mock = sub.add_parser("mock-predict")
    mock.add_argument("--labels", required=True)
    mock.add_argument("--output", required=True)
    mock.add_argument("--mode", choices=["gold", "constant_c0", "invalid"], required=True)
    mock.add_argument("--condition", default="mock")
    mock.add_argument("--seed", type=int, default=0)
    mock.set_defaults(func=_cmd_mock)

    infer = sub.add_parser("infer")
    infer.add_argument("--manifest", required=True)
    infer.add_argument("--dataset-root", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--run-id", required=True)
    infer.add_argument(
        "--mode",
        choices=["bare-off", "bare-on", "lora-off", "diagnostic-off"],
        required=True,
    )
    infer.add_argument("--seed", type=int)
    infer.add_argument("--adapter-path")
    infer.add_argument("--load-kwargs")
    infer.add_argument("--processor-kwargs")
    infer.set_defaults(func=_cmd_infer)

    panel = sub.add_parser("score-panel")
    panel.add_argument("--predictions", required=True)
    panel.add_argument("--labels", required=True)
    panel.add_argument("--output-json", required=True)
    panel.add_argument("--output-markdown")
    panel.add_argument("--title", default="Rule inference panel")
    panel.add_argument("--private-executor", action="store_true")
    panel.add_argument("--cross-episode", action="store_true")
    panel.add_argument(
        "--allow-unregistered-mock",
        action="store_true",
        help="model-free test only; never use for a formal result",
    )
    panel.add_argument("--selection-record")
    panel.add_argument(
        "--dataset-dir",
        help="required for formal scoring; omitted only with unregistered mock",
    )
    panel.set_defaults(func=_cmd_score_panel)

    primary = sub.add_parser("score-primary")
    primary.add_argument("--bare", required=True)
    primary.add_argument(
        "--lora",
        action="append",
        required=True,
        help="repeat exactly three times as SEED=PATH",
    )
    primary.add_argument("--labels", required=True)
    primary.add_argument("--dataset-dir", required=True)
    primary.add_argument("--selection-record", required=True)
    primary.add_argument("--output", required=True)
    primary.set_defaults(func=_cmd_score_primary)

    selection = sub.add_parser("select-recipe")
    selection.add_argument("--candidates", required=True)
    selection.add_argument("--labels", required=True)
    selection.add_argument("--dataset-dir", required=True)
    selection.add_argument("--output", required=True)
    selection.set_defaults(func=_cmd_select_recipe)

    rule_use = sub.add_parser("build-rule-use")
    rule_use.add_argument("--dataset-dir", required=True)
    rule_use.add_argument("--main-predictions", required=True)
    rule_use.add_argument("--model-run-id", required=True)
    rule_use.add_argument(
        "--selection-record",
        help="required when the source is a final LoRA run",
    )
    rule_use.set_defaults(func=_cmd_rule_use_requests)

    rule_score = sub.add_parser("score-rule-use")
    rule_score.add_argument("--predictions", required=True)
    rule_score.add_argument("--labels", required=True)
    rule_score.add_argument("--output", required=True)
    rule_score.add_argument("--allow-unregistered-mock", action="store_true")
    rule_score.add_argument(
        "--selection-record",
        help="required for formal LoRA source and LoRA diagnostic runs",
    )
    rule_score.add_argument("--dataset-dir")
    rule_score.add_argument("--model-run-id")
    rule_score.add_argument(
        "--main-predictions",
        help="required formally; must match the source used by build-rule-use",
    )
    rule_score.set_defaults(func=_cmd_score_rule_use)

    retention_score = sub.add_parser("score-retention")
    retention_score.add_argument("--predictions", required=True)
    retention_score.add_argument("--labels", required=True)
    retention_score.add_argument("--output", required=True)
    retention_score.add_argument("--allow-unregistered-mock", action="store_true")
    retention_score.add_argument("--selection-record")
    retention_score.add_argument("--dataset-dir")
    retention_score.set_defaults(func=_cmd_score_retention)

    train = sub.add_parser("train-lora")
    train.add_argument("--dataset-dir", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--mode", choices=["tuning", "final"], required=True)
    train.add_argument("--rank", type=int, required=True)
    train.add_argument("--learning-rate", type=float, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--selection-record")
    train.add_argument("--per-device-batch", type=int, required=True)
    train.add_argument("--gradient-accumulation", type=int, required=True)
    train.add_argument("--data-parallel-replicas", type=int, required=True)
    train.add_argument("--gradient-checkpointing", action="store_true")
    train.add_argument("--logging-steps", type=int, default=10)
    train.add_argument("--load-kwargs")
    train.add_argument("--processor-kwargs")
    train.add_argument("--environment-sft-kwargs")
    train.set_defaults(func=_cmd_train)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
