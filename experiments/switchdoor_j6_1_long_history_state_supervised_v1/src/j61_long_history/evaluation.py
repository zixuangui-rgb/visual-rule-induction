from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .config import RULE_IDS
from .scoring import (
    aggregate_seed_rule_reports,
    score_rule_predictions,
    score_state_predictions,
    select_rule_candidate,
)


def _checkpoint_context(
    checkpoint_dir: str | Path,
    *,
    config: Mapping[str, Any],
    arm: str,
    stage: str,
    split: str,
    current_input_identity: str,
    selection_path: str | Path | None,
) -> tuple[Path, dict[str, Any], Mapping[str, Any] | None]:
    checkpoint = Path(checkpoint_dir)
    metadata = read_json(checkpoint / "training_meta.json")
    from .training import verify_checkpoint_artifacts

    verify_checkpoint_artifacts(checkpoint, metadata)
    expected_splits = ["train"] if split == "dev" else ["train", "dev"]
    if (
        metadata.get("protocol_id") != config["protocol_id"]
        or metadata.get("stage") != stage
        or metadata.get("arm") != arm
        or metadata.get("splits") != expected_splits
        or metadata.get("input_artifact_identity") != current_input_identity
        or metadata.get("performance_gate") is not None
    ):
        raise ContractError("evaluation checkpoint metadata differs from the protocol")
    arm_config = config["training"]["development_arms"].get(arm)
    legacy_state_contract = (
        isinstance(arm_config, Mapping)
        and arm_config.get("state_contract") == "legacy_three_visible_fields"
    )
    if stage in {"a2", "b"} and not legacy_state_contract:
        expected_state_head = metadata.get("frozen_state_head_sha256")
        state_head_path = checkpoint / "state_head.pt"
        if (
            not isinstance(expected_state_head, str)
            or len(expected_state_head) != 64
            or not state_head_path.is_file()
            or sha256_file(state_head_path) != expected_state_head
        ):
            raise ContractError("evaluation checkpoint changed the frozen state head")
    selection: Mapping[str, Any] | None = None
    if split == "dev":
        if metadata.get("seed") != config["training"]["selection_seed"]:
            raise ContractError("dev checkpoint seed differs")
    elif split == "confirmation":
        from .selection import validate_frozen_selection

        if selection_path is None:
            raise ContractError("confirmation evaluation requires frozen selection")
        selection = read_json(selection_path)
        validate_frozen_selection(selection, config)
        if selection.get("input_artifact_identity") != current_input_identity:
            raise ContractError("selection and current input artifacts differ")
        selected = selection["selected"]
        if arm != selected["arm"]:
            raise ContractError("confirmation arm differs from frozen selection")
        if metadata.get("seed") not in config["training"]["final_training"][
            "training_seeds"
        ]:
            raise ContractError("confirmation checkpoint seed is not registered")
        if stage == "b" and metadata.get("epochs") != selected["epoch"]:
            raise ContractError("confirmation B epoch differs from frozen selection")
    else:
        raise ContractError("evaluation split must be dev or confirmation")
    return checkpoint, metadata, selection


def evaluate_rule_reference(
    *,
    data_dir: str | Path,
    latent_dir: str | Path,
    runtime_path: str | Path,
    checkpoint_dir: str | Path,
    arm: str,
    split: str,
    condition: str,
    output_dir: str | Path,
    selection_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load one frozen B checkpoint and run the registered candidate scorer."""

    from .config import load_config
    from .datasets import load_rule_examples
    from .latent import input_artifact_identity
    from .training import build_soft_model

    config = load_config() if config_path is None else load_config(config_path)
    if arm not in config["training"]["development_arms"]:
        raise ContractError("evaluation arm is not registered")
    arm_config = config["training"]["development_arms"][arm]
    if split == "confirmation" and arm_config.get("selection_eligible") is not True:
        raise ContractError("development-only ablation cannot enter confirmation")
    current_identity = input_artifact_identity(data_dir, latent_dir, config)
    if not isinstance(current_identity, str) or len(current_identity) != 64:
        raise ContractError("input_artifact_identity must be a SHA-256 string")
    checkpoint, metadata, _ = _checkpoint_context(
        checkpoint_dir,
        config=config,
        arm=arm,
        stage="b",
        split=split,
        current_input_identity=current_identity,
        selection_path=selection_path,
    )
    runtime = read_json(runtime_path)
    lora_path = checkpoint / "lora"
    model, model_meta = build_soft_model(
        runtime,
        config,
        arm=arm,
        stage="b",
        trainable=False,
        checkpoint_dir=checkpoint,
        lora_checkpoint=(lora_path if lora_path.is_dir() else None),
    )
    control = condition
    if arm_config["history"] == "registered_three_frame_witness":
        if condition != "full_history":
            raise ContractError("short-history arms only use their registered normal input")
        control = "short_history"
    examples = load_rule_examples(
        data_dir, latent_dir, splits=[split], control=control
    )
    report = evaluate_rule_examples(
        model=model,
        examples=examples,
        config=config,
        split=split,
        arm=arm,
        training_metadata=metadata,
        input_artifact_identity=current_identity,
        output_dir=output_dir,
        condition=condition,
    )
    report["model"] = model_meta
    report["checkpoint_artifact_identity"] = metadata["checkpoint_artifacts"][
        "artifact_identity"
    ]
    if split == "confirmation":
        expected = config["data"]["confirmation_strata"]
        if set(report["by_stratum"]) != set(expected):
            raise ContractError("confirmation report strata differ")
        for name, item in expected.items():
            if report["by_stratum"][name]["roots"] != int(item["roots"]):
                raise ContractError(f"confirmation stratum denominator differs: {name}")
    write_json(Path(output_dir) / f"report_{condition}.json", report)
    return report


def evaluate_state_reference(
    *,
    data_dir: str | Path,
    latent_dir: str | Path,
    runtime_path: str | Path,
    checkpoint_dir: str | Path,
    arm: str,
    stage: str,
    split: str,
    output_dir: str | Path,
    selection_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    from .config import load_config
    from .datasets import load_state_examples
    from .latent import input_artifact_identity
    from .training import build_soft_model

    config = load_config() if config_path is None else load_config(config_path)
    arm_config = config["training"]["development_arms"].get(arm)
    if not isinstance(arm_config, Mapping) or arm_config.get("state_contract") == "legacy_three_visible_fields":
        raise ContractError("seven-field state evaluation requires a nonlegacy arm")
    current_identity = input_artifact_identity(data_dir, latent_dir, config)
    if not isinstance(current_identity, str) or len(current_identity) != 64:
        raise ContractError("input_artifact_identity must be a SHA-256 string")
    checkpoint, metadata, _ = _checkpoint_context(
        checkpoint_dir,
        config=config,
        arm=arm,
        stage=stage,
        split=split,
        current_input_identity=current_identity,
        selection_path=selection_path,
    )
    runtime = read_json(runtime_path)
    lora_path = checkpoint / "lora"
    model, model_meta = build_soft_model(
        runtime,
        config,
        arm=arm,
        stage=stage,
        trainable=False,
        checkpoint_dir=checkpoint,
        lora_checkpoint=(lora_path if lora_path.is_dir() else None),
    )
    examples = load_state_examples(data_dir, latent_dir, splits=[split])
    report = evaluate_state_examples(
        model=model,
        examples=examples,
        config=config,
        split=split,
        stage=stage,
        training_metadata=metadata,
        input_artifact_identity=current_identity,
        output_dir=output_dir,
    )
    report["arm"] = arm
    report["model"] = model_meta
    report["checkpoint_artifact_identity"] = metadata["checkpoint_artifacts"][
        "artifact_identity"
    ]
    write_json(Path(output_dir) / f"state_report_{stage}.json", report)
    return report


def _value(item: Any, name: str, *, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _prefix_sample(example: Any) -> Any:
    method = getattr(example, "prefix_sample", None)
    if not callable(method):
        raise ContractError("evaluation example does not provide prefix_sample()")
    return method()


def _expected_rule_samples(config: Mapping[str, Any], split: str) -> int:
    counts = config["data"]["rule_episode_counts"]
    if split not in counts:
        raise ContractError(f"unregistered evaluation split: {split}")
    return int(counts[split])


def evaluate_rule_examples(
    *,
    model: Any,
    examples: Sequence[Any],
    config: Mapping[str, Any],
    split: str,
    arm: str,
    training_metadata: Mapping[str, Any],
    input_artifact_identity: str,
    output_dir: str | Path | None = None,
    condition: str = "normal",
) -> dict[str, Any]:
    """Run four-candidate likelihood evaluation over a complete frozen panel."""

    expected = _expected_rule_samples(config, split)
    if len(examples) != expected:
        raise ContractError(
            f"rule denominator differs for {split}: {len(examples)} != {expected}"
        )
    arms = config["training"]["development_arms"]
    if arm not in arms:
        raise ContractError(f"unregistered arm: {arm}")
    if not isinstance(input_artifact_identity, str) or len(input_artifact_identity) != 64:
        raise ContractError("input_artifact_identity is required")
    candidates = list(config["output_contract"]["canonical_candidates"])
    if len(candidates) != 4 or len(RULE_IDS) != 4:
        raise ContractError("the four-candidate output contract changed")

    rows: list[dict[str, Any]] = []
    for example in examples:
        scores = model.score_candidates(_prefix_sample(example), candidates)
        predicted, normalized = select_rule_candidate(scores)
        sample_id = _value(example, "sample_id")
        root_id = _value(example, "root_id")
        gold_rule_id = _value(example, "gold_rule_id")
        stratum = _value(example, "stratum", default="iid" if split != "confirmation" else None)
        if any(not isinstance(value, str) or not value for value in (sample_id, root_id, gold_rule_id)):
            raise ContractError("rule example lacks a public/private evaluation identity")
        if split == "confirmation" and (
            not isinstance(stratum, str)
            or stratum not in config["data"]["confirmation_strata"]
        ):
            raise ContractError("confirmation example has an invalid stratum")
        rows.append(
            {
                "schema_version": 1,
                "sample_id": sample_id,
                "root_id": root_id,
                "split": split,
                "stratum": stratum,
                "condition": condition,
                "arm": arm,
                "gold_rule_id": gold_rule_id,
                "predicted_rule_id": predicted,
                "candidate_mean_log_likelihood": normalized,
            }
        )
    report = score_rule_predictions(rows)
    predecessor = training_metadata.get("initialized_from_checkpoint_artifact")
    if not isinstance(predecessor, Mapping):
        raise ContractError("rule checkpoint lacks its A2 predecessor identity")
    report.update(
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "split": split,
            "condition": condition,
            "arm": arm,
            "recipe": arms[arm]["recipe"],
            "training_seed": training_metadata.get("seed"),
            "training_epoch": training_metadata.get("epochs"),
            "trajectory_run_id": training_metadata.get("trajectory_run_id"),
            "predecessor_projector_sha256": predecessor.get("projector_sha256"),
            "predecessor_state_head_sha256": predecessor.get("state_head_sha256"),
            "trainable_parameter_count": training_metadata.get(
                "trainable_parameter_count"
            ),
            "input_artifact_identity": input_artifact_identity,
            "performance_gate": None,
        }
    )
    for name in ("training_seed", "training_epoch", "trainable_parameter_count"):
        value = report[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ContractError(f"training metadata lacks integer {name}")
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        write_jsonl(destination / f"predictions_{condition}.jsonl", rows)
        write_json(destination / f"report_{condition}.json", report)
    return report


def evaluate_state_examples(
    *,
    model: Any,
    examples: Sequence[Any],
    config: Mapping[str, Any],
    split: str,
    stage: str,
    training_metadata: Mapping[str, Any],
    input_artifact_identity: str,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate the frozen direct state head on held-out frame examples."""

    if stage not in {"a1", "a2", "b"}:
        raise ContractError("state evaluation stage must be a1, a2, or b")
    if not examples:
        raise ContractError("state evaluation examples are empty")
    head = getattr(model, "state_head", None)
    if head is None or not callable(getattr(head, "decode", None)):
        raise ContractError("state evaluation requires the direct state head")
    rows: list[dict[str, Any]] = []
    seen_frames: set[tuple[str, str]] = set()
    for example in examples:
        sample = _prefix_sample(example)
        logits, targets = model.state_logits([sample])
        decoded = head.decode(logits)
        if len(decoded) != len(targets):
            raise ContractError("state decoder output count differs from targets")
        frame_ids = _value(example, "frame_ids")
        if frame_ids is None:
            single = _value(example, "frame_id")
            frame_ids = (single,) if single is not None else ()
        frame_ids = tuple(frame_ids)
        if len(frame_ids) != len(targets):
            raise ContractError("state frame IDs do not align with state targets")
        root_ids = _value(example, "root_ids")
        if root_ids is None:
            single_root = _value(example, "root_id")
            root_ids = (single_root,) if single_root is not None else ()
        root_ids = tuple(root_ids)
        if not root_ids or any(
            not isinstance(root_id, str) or not root_id for root_id in root_ids
        ):
            raise ContractError("state example lacks valid root_ids")
        for frame_id, gold, predicted in zip(
            frame_ids, targets, decoded, strict=True
        ):
            if not isinstance(frame_id, str) or not frame_id:
                raise ContractError("state frame identity is invalid")
            for root_id in root_ids:
                identity = (frame_id, root_id)
                if identity in seen_frames:
                    raise ContractError("state frame/root identity is duplicated")
                seen_frames.add(identity)
                rows.append(
                    {
                        "schema_version": 1,
                        "frame_id": frame_id,
                        "root_id": root_id,
                        "split": split,
                        "stage": stage,
                        "gold_state": dict(gold),
                        "predicted_state": dict(predicted),
                    }
                )
    report = score_state_predictions(rows)
    report.update(
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "split": split,
            "stage": stage,
            "training_seed": training_metadata.get("seed"),
            "training_epoch": training_metadata.get("epochs"),
            "input_artifact_identity": input_artifact_identity,
            "performance_gate": None,
        }
    )
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        write_jsonl(destination / f"state_predictions_{stage}.jsonl", rows)
        write_json(destination / f"state_report_{stage}.json", report)
    return report


def score_rule_prediction_file(
    predictions_path: str | Path,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    report = score_rule_predictions(read_jsonl(predictions_path))
    report["performance_gate"] = None
    if output_path is not None:
        write_json(output_path, report)
    return report


def score_state_prediction_file(
    predictions_path: str | Path,
    *,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    report = score_state_predictions(read_jsonl(predictions_path))
    report["performance_gate"] = None
    if output_path is not None:
        write_json(output_path, report)
    return report


def aggregate_seed_report_files(
    report_paths: Sequence[str | Path],
    *,
    config: Mapping[str, Any] | None = None,
    selection_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    reports = [read_json(path) for path in report_paths]
    if config is None:
        report = aggregate_seed_rule_reports(reports)
    else:
        from .selection import validate_frozen_selection

        if selection_path is None:
            raise ContractError("formal final aggregation requires frozen selection")
        selection = read_json(selection_path)
        validate_frozen_selection(selection, config)
        selected = selection["selected"]
        expected_roots = int(config["data"]["root_counts"]["confirmation"])
        expected_samples = int(config["data"]["rule_episode_counts"]["confirmation"])
        checkpoint_identities: set[str] = set()
        for item in reports:
            checkpoint_identity = item.get("checkpoint_artifact_identity")
            if (
                item.get("protocol_id") != config["protocol_id"]
                or item.get("split") != "confirmation"
                or item.get("condition") != "full_history"
                or item.get("arm") != selected["arm"]
                or item.get("recipe") != selected["recipe"]
                or item.get("training_epoch") != selected["epoch"]
                or item.get("input_artifact_identity")
                != selection["input_artifact_identity"]
                or item.get("performance_gate") is not None
                or item.get("roots") != expected_roots
                or item.get("samples") != expected_samples
                or not isinstance(checkpoint_identity, str)
                or len(checkpoint_identity) != 64
            ):
                raise ContractError(
                    "a final report differs from the frozen confirmation contract"
                )
            checkpoint_identities.add(checkpoint_identity)
        if len(checkpoint_identities) != len(reports):
            raise ContractError("final training seeds do not use distinct checkpoints")
        report = aggregate_seed_rule_reports(
            reports,
            bootstrap_resamples=int(
                config["evaluation"]["paired_root_bootstrap_resamples"]
            ),
            bootstrap_seed=int(config["evaluation"]["paired_root_bootstrap_seed"]),
        )
        expected_seeds = sorted(config["training"]["final_training"]["training_seeds"])
        if report["training_seeds"] != expected_seeds:
            raise ContractError("final aggregation does not contain all registered seeds")
        if report["roots"] != expected_roots:
            raise ContractError("final aggregation confirmation root count differs")
        expected_strata = config["data"]["confirmation_strata"]
        if set(report["by_stratum"]) != set(expected_strata):
            raise ContractError("final aggregation confirmation strata differ")
        for name, item in expected_strata.items():
            if report["by_stratum"][name]["roots"] != int(item["roots"]):
                raise ContractError(f"confirmation stratum root count differs: {name}")
    report["performance_gate"] = None
    if output_path is not None:
        write_json(output_path, report)
    return report
