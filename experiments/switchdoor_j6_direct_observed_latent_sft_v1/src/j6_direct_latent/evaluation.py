from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from .common import (
    ContractError,
    checkpoint_artifact_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .config import load_config
from .datasets import load_rule_examples, load_state_examples
from .domain import RULE_ORDER, STATE_CANDIDATES
from .latent import input_artifact_identity
from .scoring import score_rule_predictions
from .selection import validate_frozen_selection
from .training import build_soft_model


def _checkpoint_metadata(
    checkpoint: Path,
    *,
    config: Mapping[str, Any],
    stage: str,
    recipe: str,
    split: str,
    input_artifact_identity: str,
    selection_path: str | Path | None = None,
) -> dict[str, Any]:
    metadata = read_json(checkpoint / "training_meta.json")
    expected_splits = ["train"] if split == "dev" else ["train", "dev"]
    expected_seed = (
        config["training"]["selection_seed"]
        if split == "dev"
        else None
    )
    if (
        metadata.get("protocol_id") != config["protocol_id"]
        or metadata.get("stage") != stage
        or metadata.get("recipe") != recipe
        or metadata.get("splits") != expected_splits
        or (expected_seed is not None and metadata.get("seed") != expected_seed)
        or not isinstance(metadata.get("trajectory_run_id"), str)
    ):
        raise ContractError("evaluation checkpoint metadata differs")
    if split == "confirmation" and metadata.get("seed") not in config["training"][
        "final_training"
    ]["training_seeds"]:
        raise ContractError("confirmation checkpoint seed is not registered")
    selection: Mapping[str, Any] | None = None
    if split == "confirmation":
        if selection_path is None:
            raise ContractError("confirmation evaluation requires frozen selection.json")
        selection_value = read_json(selection_path)
        validate_frozen_selection(selection_value, config)
        if selection_value.get("input_artifact_identity") != input_artifact_identity:
            raise ContractError("confirmation data/latent differs from development")
        selection = selection_value
    if stage == "stage_a":
        if (
            metadata.get("epochs")
            != config["training"]["stage_a_alignment"]["epochs"]
            or metadata.get("trajectory_horizon_epochs")
            != config["training"]["stage_a_alignment"]["epochs"]
        ):
            raise ContractError("Stage A checkpoint epoch differs")
    else:
        if metadata.get("epochs") not in config["training"]["stage_b_rule_sft"][
            "candidate_epochs"
        ] or metadata.get("trajectory_horizon_epochs") != config["training"][
            "stage_b_rule_sft"
        ]["trajectory_horizon_epochs"] or not isinstance(
            metadata.get("initialized_from_projector_sha256"), str
        ):
            raise ContractError("Stage B checkpoint provenance differs")
        if split == "confirmation":
            assert selection is not None
            selected = selection["selected"]
            if (
                selected.get("recipe") != recipe
                or selected.get("epoch") != metadata.get("epochs")
            ):
                raise ContractError("final checkpoint differs from frozen dev selection")
    return metadata


def _expected_rule_roots(
    data_dir: str | Path, split: str, config: Mapping[str, Any]
) -> set[str]:
    count = int(config["data"]["rule_sft_root_counts"][split])
    roots = {
        str(row["source_root_id"])
        for row in read_jsonl(Path(data_dir) / "private" / "roots.jsonl")
        if row.get("j6_split") == split and int(row.get("generation_index", -1)) < count
    }
    if len(roots) != count:
        raise ContractError("registered rule-root denominator differs")
    return roots


def evaluate_rule_reference(
    *,
    data_dir: str | Path,
    latent_dir: str | Path,
    runtime_path: str | Path,
    checkpoint_dir: str | Path,
    recipe: str,
    split: str,
    condition: str,
    output_dir: str | Path,
    selection_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    runtime = read_json(runtime_path)
    input_identity = input_artifact_identity(data_dir, latent_dir, config)
    checkpoint = Path(checkpoint_dir).resolve()
    checkpoint_meta = _checkpoint_metadata(
        checkpoint,
        config=config,
        stage="stage_b",
        recipe=recipe,
        split=split,
        input_artifact_identity=input_identity,
        selection_path=selection_path,
    )
    if checkpoint_meta.get("input_artifact_identity") != input_identity:
        raise ContractError("evaluation data/latent identity differs from training")
    lora_path = checkpoint / "lora" if recipe == "projector_plus_lora" else None
    if recipe == "projector_plus_lora" and not lora_path.is_dir():
        raise ContractError("registered LoRA checkpoint directory is missing")
    if recipe == "projector_only" and (checkpoint / "lora").exists():
        raise ContractError("projector-only checkpoint unexpectedly contains LoRA")
    model, model_meta = build_soft_model(
        runtime,
        config,
        recipe=recipe,
        trainable=False,
        projector_checkpoint=checkpoint / "projector.pt",
        lora_checkpoint=lora_path,
    )
    trained_model_meta = checkpoint_meta.get("model")
    if (
        not isinstance(trained_model_meta, Mapping)
        or trained_model_meta.get("model_id") != model_meta.get("model_id")
        or trained_model_meta.get("model_revision")
        != model_meta.get("model_revision")
        or trained_model_meta.get("source_identity")
        != model_meta.get("source_identity")
        or trained_model_meta.get("hidden_size") != model_meta.get("hidden_size")
    ):
        raise ContractError("evaluation base model identity differs from training")
    candidates = list(config["output_contract"]["canonical_candidates"])
    if len(candidates) != len(RULE_ORDER):
        raise ContractError("candidate/rule order differs")
    examples = load_rule_examples(
        data_dir, latent_dir, splits=[split], control=condition
    )
    expected_roots = _expected_rule_roots(data_dir, split, config)
    actual_roots = {example.root_id for example in examples}
    expected_samples = int(config["data"]["rule_sft_episode_counts"][split])
    if actual_roots != expected_roots or len(examples) != expected_samples:
        raise ContractError("rule evaluation denominator differs from the registry")
    rows: list[dict[str, Any]] = []
    for example in examples:
        sample = example.prefix_sample()
        sample = type(sample)(
            sample_id=sample.sample_id,
            system_prompt=sample.system_prompt,
            user_content=sample.user_content,
            frames=sample.frames,
            target_text=None,
        )
        scores = model.score_candidates(sample, candidates)
        if len(scores) != 4:
            raise ContractError("candidate score count differs")
        best = max(range(4), key=lambda index: (scores[index], -index))
        rows.append(
            {
                "schema_version": 1,
                "sample_id": example.sample_id,
                "root_id": example.root_id,
                "split": split,
                "condition": condition,
                "gold_rule_id": example.gold_rule_id,
                "predicted_rule_id": RULE_ORDER[best],
                "candidate_mean_log_likelihood": {
                    RULE_ORDER[index]: scores[index] for index in range(4)
                },
            }
        )
    report = score_rule_predictions(rows)
    report.update(
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "split": split,
            "condition": condition,
            "recipe": recipe,
            "checkpoint_dir": str(checkpoint),
            "checkpoint_projector_sha256": sha256_file(checkpoint / "projector.pt"),
            "checkpoint_artifact_sha256": checkpoint_artifact_sha256(checkpoint),
            "training_seed": checkpoint_meta["seed"],
            "training_epoch": checkpoint_meta["epochs"],
            "training_splits": checkpoint_meta["splits"],
            "model": model_meta,
            "input_artifact_identity": input_identity,
            "performance_gate": None,
        }
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / f"predictions_{condition}.jsonl", rows)
    write_json(output / f"report_{condition}.json", report)
    return report


def evaluate_state_reference(
    *,
    data_dir: str | Path,
    latent_dir: str | Path,
    runtime_path: str | Path,
    checkpoint_dir: str | Path,
    split: str,
    output_dir: str | Path,
    selection_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    runtime = read_json(runtime_path)
    input_identity = input_artifact_identity(data_dir, latent_dir, config)
    checkpoint = Path(checkpoint_dir).resolve()
    checkpoint_meta = _checkpoint_metadata(
        checkpoint,
        config=config,
        stage="stage_a",
        recipe="projector_only",
        split=split,
        input_artifact_identity=input_identity,
        selection_path=selection_path,
    )
    if checkpoint_meta.get("input_artifact_identity") != input_identity:
        raise ContractError("evaluation data/latent identity differs from training")
    model, model_meta = build_soft_model(
        runtime,
        config,
        recipe="projector_only",
        trainable=False,
        projector_checkpoint=checkpoint / "projector.pt",
    )
    trained_model_meta = checkpoint_meta.get("model")
    if (
        not isinstance(trained_model_meta, Mapping)
        or trained_model_meta.get("model_id") != model_meta.get("model_id")
        or trained_model_meta.get("model_revision")
        != model_meta.get("model_revision")
        or trained_model_meta.get("source_identity")
        != model_meta.get("source_identity")
        or trained_model_meta.get("hidden_size") != model_meta.get("hidden_size")
    ):
        raise ContractError("evaluation base model identity differs from training")
    examples = load_state_examples(data_dir, latent_dir, splits=[split])
    expected_frames = int(config["data"]["alignment_unique_frame_counts"][split])
    expected_roots = int(config["data"]["source_root_counts"][split])
    if len(examples) != expected_frames:
        raise ContractError("state evaluation frame denominator differs")
    rows: list[dict[str, Any]] = []
    for example in examples:
        sample = example.prefix_sample()
        sample = type(sample)(
            sample_id=sample.sample_id,
            system_prompt=sample.system_prompt,
            user_content=sample.user_content,
            frames=sample.frames,
            target_text=None,
        )
        scores = model.score_candidates(sample, STATE_CANDIDATES)
        best = max(range(len(scores)), key=lambda index: (scores[index], -index))
        rows.append(
            {
                "frame_id": example.frame_id,
                "root_ids": list(example.root_ids),
                "split": split,
                "gold_target": example.target_text,
                "predicted_target": STATE_CANDIDATES[best],
                "candidate_mean_log_likelihood": {
                    candidate: scores[index]
                    for index, candidate in enumerate(STATE_CANDIDATES)
                },
                "exact": STATE_CANDIDATES[best] == example.target_text,
            }
        )
    root_values: dict[str, list[float]] = {}
    for row in rows:
        for root_id in row["root_ids"]:
            root_values.setdefault(str(root_id), []).append(float(bool(row["exact"])))
    if len(root_values) != expected_roots:
        raise ContractError("state evaluation root denominator differs")
    root_exact = {
        root_id: sum(values) / len(values)
        for root_id, values in sorted(root_values.items())
    }
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "split": split,
        "frames": len(rows),
        "roots": len(root_exact),
        "frame_macro_all_required_state_fields_exact": sum(
            bool(row["exact"]) for row in rows
        )
        / len(rows),
        "root_macro_all_required_state_fields_exact": sum(root_exact.values())
        / len(root_exact),
        "root_values": root_exact,
        "checkpoint_dir": str(checkpoint),
        "checkpoint_projector_sha256": sha256_file(checkpoint / "projector.pt"),
        "checkpoint_artifact_sha256": checkpoint_artifact_sha256(checkpoint),
        "training_seed": checkpoint_meta["seed"],
        "training_epoch": checkpoint_meta["epochs"],
        "training_splits": checkpoint_meta["splits"],
        "model": model_meta,
        "input_artifact_identity": input_identity,
        "performance_gate": None,
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "state_predictions.jsonl", rows)
    write_json(output / "state_report.json", report)
    return report
