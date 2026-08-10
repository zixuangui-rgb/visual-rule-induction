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
from .config import RULE_IDS, STATE_TARGET_FIELDS
from .scoring import (
    aggregate_seed_rule_reports,
    canonical_state_candidates,
    score_rule_predictions,
    score_state_predictions,
    select_rule_candidate,
    select_state_candidate,
)

RULE_CONDITIONS = ("normal", "history_masked", "cross_root_swap")
DATASET_CONTROL_BY_CONDITION = {
    "normal": "full_history",
    "history_masked": "history_masked",
    "cross_root_swap": "cross_root_history_swap",
}


def _checkpoint_context(
    checkpoint_dir: str | Path,
    *,
    config: Mapping[str, Any],
    arm: str,
    stage: str,
    split: str,
    current_input_identity: str,
    selection_path: str | Path | None,
    final_bundle_path: str | Path | None,
) -> tuple[Path, dict[str, Any], Mapping[str, Any] | None, str | None]:
    if split == "dev" and final_bundle_path is not None:
        raise ContractError("dev evaluation must not use a final checkpoint bundle")
    if split == "confirmation" and final_bundle_path is None:
        raise ContractError("confirmation evaluation requires a final checkpoint bundle")
    checkpoint = Path(checkpoint_dir)
    arm_config = config["training"]["development_arms"].get(arm)
    if not isinstance(arm_config, Mapping):
        raise ContractError("evaluation arm is not registered")
    from .training import validate_checkpoint_contract

    selection: Mapping[str, Any] | None = None
    final_bundle_sha256: str | None = None
    if split == "dev":
        if selection_path is not None:
            raise ContractError("dev evaluation must not depend on frozen selection")
        metadata = validate_checkpoint_contract(
            checkpoint,
            config=config,
            expected_stage=stage,
            expected_arm=arm,
            expected_splits=["train"],
            expected_seed=int(config["training"]["selection_seed"]),
            expected_input_identity=current_input_identity,
        )
    elif split == "confirmation":
        from .selection import validate_frozen_selection

        if stage != "b":
            raise ContractError("confirmation is reserved for the final Stage B model")
        if selection_path is None:
            raise ContractError("confirmation evaluation requires frozen selection")
        selection = read_json(selection_path)
        validate_frozen_selection(selection, config)
        if selection.get("input_artifact_identity") != current_input_identity:
            raise ContractError("selection and current input artifacts differ")
        selected = selection["selected"]
        if arm != selected["arm"]:
            raise ContractError("confirmation arm differs from frozen selection")
        metadata = validate_checkpoint_contract(
            checkpoint,
            config=config,
            expected_stage=stage,
            expected_arm=arm,
            expected_splits=["train", "dev"],
            expected_input_identity=current_input_identity,
            expected_epoch=int(selected["epoch"]),
        )
        from .training import validate_checkpoint_against_final_bundle

        final_bundle_sha256 = validate_checkpoint_against_final_bundle(
            checkpoint,
            final_bundle_path=final_bundle_path,
            selection_path=selection_path,
            config=config,
        )
    else:
        raise ContractError("evaluation split must be dev or confirmation")
    return checkpoint, metadata, selection, final_bundle_sha256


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
    final_bundle_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate one frozen Stage B checkpoint by four-candidate likelihood."""

    from .config import load_config
    from .datasets import load_rule_examples
    from .latent import input_artifact_identity
    from .training import build_soft_model

    config = load_config() if config_path is None else load_config(config_path)
    arms = config["training"]["development_arms"]
    if arm not in arms:
        raise ContractError("evaluation arm is not registered")
    if condition not in RULE_CONDITIONS:
        raise ContractError(f"unregistered evaluation condition: {condition}")
    if split == "confirmation" and condition != "normal":
        raise ContractError("confirmation may be opened only for the normal condition")
    current_identity = input_artifact_identity(data_dir, latent_dir, config)
    if not isinstance(current_identity, str) or len(current_identity) != 64:
        raise ContractError("input_artifact_identity must be a SHA-256 string")
    checkpoint, metadata, _, final_bundle_sha256 = _checkpoint_context(
        checkpoint_dir,
        config=config,
        arm=arm,
        stage="b",
        split=split,
        current_input_identity=current_identity,
        selection_path=selection_path,
        final_bundle_path=final_bundle_path,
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
    examples = load_rule_examples(
        data_dir,
        latent_dir,
        splits=[split],
        control=DATASET_CONTROL_BY_CONDITION[condition],
        config=config,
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
    report["final_bundle_sha256"] = final_bundle_sha256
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
    split: str,
    output_dir: str | Path,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the diagnostic 12-way state readout after Stage A prealignment."""

    from .config import load_config
    from .datasets import load_state_examples
    from .latent import input_artifact_identity
    from .training import build_soft_model

    config = load_config() if config_path is None else load_config(config_path)
    arm_config = config["training"]["development_arms"].get(arm)
    if not isinstance(arm_config, Mapping) or arm_config.get("state_prealignment") is not True:
        raise ContractError("state evaluation requires a state-prealigned arm")
    if split != "dev":
        raise ContractError("state readout is a dev-only diagnostic after Stage A")
    current_identity = input_artifact_identity(data_dir, latent_dir, config)
    if not isinstance(current_identity, str) or len(current_identity) != 64:
        raise ContractError("input_artifact_identity must be a SHA-256 string")
    checkpoint, metadata, _, _ = _checkpoint_context(
        checkpoint_dir,
        config=config,
        arm=arm,
        stage="a",
        split="dev",
        current_input_identity=current_identity,
        selection_path=None,
        final_bundle_path=None,
    )
    model, model_meta = build_soft_model(
        read_json(runtime_path),
        config,
        arm=arm,
        stage="a",
        trainable=False,
        checkpoint_dir=checkpoint,
        lora_checkpoint=None,
    )
    report = evaluate_state_examples(
        model=model,
        examples=load_state_examples(
            data_dir,
            latent_dir,
            splits=["dev"],
            config=config,
        ),
        config=config,
        split="dev",
        arm=arm,
        training_metadata=metadata,
        input_artifact_identity=current_identity,
        output_dir=output_dir,
    )
    report["model"] = model_meta
    report["checkpoint_artifact_identity"] = metadata["checkpoint_artifacts"][
        "artifact_identity"
    ]
    write_json(Path(output_dir) / "state_report_a.json", report)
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


def _initial_projector_sha256(training_metadata: Mapping[str, Any]) -> str:
    predecessor = training_metadata.get("initialized_from_checkpoint_artifact")
    value: Any = None
    if isinstance(predecessor, Mapping):
        value = predecessor.get("projector_sha256")
    if value is None:
        value = training_metadata.get("initial_projector_sha256")
    if not isinstance(value, str) or len(value) != 64:
        raise ContractError("Stage B metadata lacks its initial projector identity")
    return value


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
    """Score the complete registered rule panel with no dropped examples."""

    expected = _expected_rule_samples(config, split)
    if len(examples) != expected:
        raise ContractError(
            f"rule denominator differs for {split}: {len(examples)} != {expected}"
        )
    arms = config["training"]["development_arms"]
    if arm not in arms or condition not in RULE_CONDITIONS:
        raise ContractError("unregistered arm or rule-evaluation condition")
    if not isinstance(input_artifact_identity, str) or len(input_artifact_identity) != 64:
        raise ContractError("input_artifact_identity is required")
    candidates = list(config["output_contract"]["canonical_candidates"])
    if len(candidates) != 4 or len(RULE_IDS) != 4:
        raise ContractError("the four-candidate output contract changed")

    rows: list[dict[str, Any]] = []
    field_weights = config["training"]["stage_b_rule_sft"]["loss"][
        "factor_weights"
    ]
    for example in examples:
        scores = model.score_candidates(
            _prefix_sample(example),
            candidates,
            field_weights=field_weights,
        )
        predicted, normalized = select_rule_candidate(scores)
        sample_id = _value(example, "sample_id")
        root_id = _value(example, "root_id")
        gold_rule_id = _value(example, "gold_rule_id")
        stratum = _value(
            example,
            "stratum",
            default="iid" if split != "confirmation" else None,
        )
        if any(
            not isinstance(value, str) or not value
            for value in (sample_id, root_id, gold_rule_id)
        ):
            raise ContractError("rule example lacks an evaluation identity")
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
                "candidate_factor_balanced_score": normalized,
            }
        )
    report = score_rule_predictions(rows)
    report.update(
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "split": split,
            "condition": condition,
            "arm": arm,
            "recipe": arms[arm]["recipe"],
            "state_prealignment": arms[arm]["state_prealignment"],
            "training_seed": training_metadata.get("seed"),
            "training_epoch": training_metadata.get("epochs"),
            "trajectory_run_id": training_metadata.get("trajectory_run_id"),
            "predecessor_projector_sha256": _initial_projector_sha256(
                training_metadata
            ),
            "raw_projector_initialization_sha256": training_metadata.get(
                "raw_projector_initialization_sha256"
            ),
            "stage_b_data_order_sha256": training_metadata.get(
                "stage_b_data_order_sha256"
            ),
            "checkpoint_contract_sha256": training_metadata.get(
                "checkpoint_contract_sha256"
            ),
            "stage_a_predecessor_receipt": training_metadata.get(
                "stage_a_predecessor_receipt"
            ),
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
    trajectory = report["trajectory_run_id"]
    if not isinstance(trajectory, str) or not trajectory:
        raise ContractError("training metadata lacks trajectory_run_id")
    for name in (
        "raw_projector_initialization_sha256",
        "stage_b_data_order_sha256",
        "checkpoint_contract_sha256",
    ):
        value = report[name]
        if not isinstance(value, str) or len(value) != 64:
            raise ContractError(f"training metadata lacks {name}")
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
    arm: str,
    training_metadata: Mapping[str, Any],
    input_artifact_identity: str,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate Stage A through the same frozen LLM candidate-scoring path."""

    if split != "dev" or not examples:
        raise ContractError("Stage A state evaluation requires the nonempty dev panel")
    arm_config = config["training"]["development_arms"].get(arm)
    if not isinstance(arm_config, Mapping) or arm_config.get("state_prealignment") is not True:
        raise ContractError("state evaluation arm is not state prealigned")
    candidates = [text for text, _ in canonical_state_candidates()]
    field_weights = config["training"]["stage_a_state_prealignment"]["loss"][
        "field_weights"
    ]
    rows: list[dict[str, Any]] = []
    seen_frame_roots: set[tuple[str, str]] = set()
    for example in examples:
        predicted, normalized = select_state_candidate(
            model.score_candidates(
                _prefix_sample(example),
                candidates,
                field_weights=field_weights,
            )
        )
        frame_id = _value(example, "frame_id")
        root_id = _value(example, "root_id")
        gold = _value(example, "state_target")
        if (
            not isinstance(frame_id, str)
            or not frame_id
            or not isinstance(root_id, str)
            or not root_id
            or not isinstance(gold, Mapping)
            or set(gold) != set(STATE_TARGET_FIELDS)
        ):
            raise ContractError("state example identity or target is invalid")
        identity = (frame_id, root_id)
        if identity in seen_frame_roots:
            raise ContractError("state frame/root identity is duplicated")
        seen_frame_roots.add(identity)
        rows.append(
            {
                "schema_version": 1,
                "frame_id": frame_id,
                "root_id": root_id,
                "split": split,
                "stage": "a",
                "arm": arm,
                "gold_state": dict(gold),
                "predicted_state": predicted,
                "candidate_field_balanced_score": normalized,
            }
        )
    report = score_state_predictions(rows)
    report.update(
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "split": split,
            "stage": "a",
            "arm": arm,
            "training_seed": training_metadata.get("seed"),
            "training_epoch": training_metadata.get("epochs"),
            "input_artifact_identity": input_artifact_identity,
            "selection_use": "diagnostic_only",
            "performance_gate": None,
        }
    )
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        write_jsonl(destination / "state_predictions_a.jsonl", rows)
        write_json(destination / "state_report_a.json", report)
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
    final_bundle_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    reports = [read_json(path) for path in report_paths]
    if config is None:
        report = aggregate_seed_rule_reports(reports)
    else:
        from .selection import validate_frozen_selection

        if selection_path is None:
            raise ContractError("formal final aggregation requires frozen selection")
        if final_bundle_path is None:
            raise ContractError("formal final aggregation requires final checkpoint bundle")
        selection = read_json(selection_path)
        validate_frozen_selection(selection, config)
        from .training import validate_final_bundle

        bundle = read_json(final_bundle_path)
        validate_final_bundle(
            bundle,
            selection=selection,
            selection_sha256=sha256_file(selection_path),
            config=config,
        )
        actual_bundle_identity = sha256_file(final_bundle_path)
        bundle_by_seed = {
            int(item["seed"]): item for item in bundle["checkpoints"]
        }
        selected = selection["selected"]
        expected_seeds = sorted(config["training"]["final_training"]["training_seeds"])
        if len(reports) != len(expected_seeds):
            raise ContractError("formal final aggregation requires exactly three reports")
        expected_roots = int(config["data"]["root_counts"]["confirmation"])
        expected_samples = int(config["data"]["rule_episode_counts"]["confirmation"])
        checkpoint_identities: set[str] = set()
        final_bundle_identities: set[str] = set()
        for item in reports:
            checkpoint_identity = item.get("checkpoint_artifact_identity")
            final_bundle_identity = item.get("final_bundle_sha256")
            training_seed = item.get("training_seed")
            bundle_checkpoint = (
                bundle_by_seed.get(training_seed)
                if isinstance(training_seed, int) and not isinstance(training_seed, bool)
                else None
            )
            if (
                item.get("protocol_id") != config["protocol_id"]
                or item.get("split") != "confirmation"
                or item.get("condition") != "normal"
                or item.get("arm") != selected["arm"]
                or item.get("recipe") != selected["recipe"]
                or item.get("state_prealignment")
                is not selected["state_prealignment"]
                or item.get("training_epoch") != selected["epoch"]
                or item.get("input_artifact_identity")
                != selection["input_artifact_identity"]
                or item.get("performance_gate") is not None
                or item.get("roots") != expected_roots
                or item.get("samples") != expected_samples
                or not isinstance(checkpoint_identity, str)
                or len(checkpoint_identity) != 64
                or not isinstance(final_bundle_identity, str)
                or len(final_bundle_identity) != 64
                or final_bundle_identity != actual_bundle_identity
                or not isinstance(bundle_checkpoint, Mapping)
                or checkpoint_identity
                != bundle_checkpoint.get("weight_artifact_identity")
                or item.get("checkpoint_contract_sha256")
                != bundle_checkpoint.get("checkpoint_contract_sha256")
            ):
                raise ContractError(
                    "a final report differs from the frozen confirmation contract"
                )
            checkpoint_identities.add(checkpoint_identity)
            final_bundle_identities.add(final_bundle_identity)
        if len(checkpoint_identities) != len(reports):
            raise ContractError("final training seeds do not use distinct checkpoints")
        if len(final_bundle_identities) != 1:
            raise ContractError("final reports do not share one frozen checkpoint bundle")
        report = aggregate_seed_rule_reports(
            reports,
            bootstrap_resamples=int(
                config["evaluation"]["paired_root_bootstrap_resamples"]
            ),
            bootstrap_seed=int(config["evaluation"]["paired_root_bootstrap_seed"]),
        )
        if report["training_seeds"] != expected_seeds:
            raise ContractError("final aggregation does not contain registered seeds")
        if report["roots"] != expected_roots:
            raise ContractError("final aggregation confirmation root count differs")
        expected_strata = config["data"]["confirmation_strata"]
        if set(report["by_stratum"]) != set(expected_strata):
            raise ContractError("final aggregation confirmation strata differ")
        for name, item in expected_strata.items():
            if report["by_stratum"][name]["roots"] != int(item["roots"]):
                raise ContractError(f"confirmation stratum root count differs: {name}")
        report.update(
            {
                "schema_version": 1,
                "protocol_id": config["protocol_id"],
                "condition": "normal",
                "selected": dict(selected),
                "input_artifact_identity": selection["input_artifact_identity"],
                "final_bundle_sha256": next(iter(final_bundle_identities)),
            }
        )
    report["performance_gate"] = None
    if output_path is not None:
        write_json(output_path, report)
    return report
