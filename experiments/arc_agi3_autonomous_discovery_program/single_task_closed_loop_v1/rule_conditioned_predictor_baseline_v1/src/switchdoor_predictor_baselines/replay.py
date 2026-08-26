from __future__ import annotations

import math
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping, Sequence

from .contracts import (
    J2B_PROTOCOL_ID,
    J2B_SEEDS,
    J2H_LINEAGES,
    J2H_PROTOCOL_ID,
    PROTOCOL_ID,
    ContractError,
    canonical_json_sha256,
    file_sha256,
    is_number,
    mapping,
    read_json,
    require_rates,
    require_sha256,
    require_unique_paths,
    validate_config,
)


def replay_baselines(
    j2b_config_path: str | Path,
    j2h_config_path: str | Path,
    j2b_summary_path: str | Path,
    j2h_summary_path: str | Path,
    j2b_result_paths: Sequence[str | Path],
    j2h_result_paths: Sequence[str | Path],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    validate_config(config)
    j2b_config_file = Path(j2b_config_path).resolve()
    j2h_config_file = Path(j2h_config_path).resolve()
    j2b_summary_file = Path(j2b_summary_path).resolve()
    j2h_summary_file = Path(j2h_summary_path).resolve()
    fixed_sources = [
        j2b_config_file,
        j2h_config_file,
        j2b_summary_file,
        j2h_summary_file,
    ]
    if any(not path.is_file() for path in fixed_sources):
        raise ContractError("both source configs and both frozen summaries must exist")
    if len(set(fixed_sources)) != len(fixed_sources):
        raise ContractError("source configs and frozen summaries must be distinct files")

    j2b_spec = mapping(config["baselines"]["single_step"], "single_step spec")
    j2h_spec = mapping(config["baselines"]["two_step"], "two_step spec")
    _validate_j2b_source_config(read_json(j2b_config_file), j2b_spec)
    _validate_j2h_source_config(read_json(j2h_config_file), j2h_spec)

    j2b_files = require_unique_paths(j2b_result_paths, 3, "J2b results")
    j2h_files = require_unique_paths(j2h_result_paths, 3, "J2h results")
    all_sources = [*fixed_sources, *j2b_files, *j2h_files]
    if len(set(all_sources)) != len(all_sources):
        raise ContractError("source config and result paths must all be distinct")

    j2b_records = [_validate_j2b_result(path, j2b_spec, config) for path in j2b_files]
    by_seed = {record["identity"]: record for record in j2b_records}
    if set(by_seed) != set(J2B_SEEDS) or len(by_seed) != len(j2b_records):
        raise ContractError("J2b results do not contain the three fixed unique seeds")
    if len({record["source"]["checkpoint_sha256"] for record in j2b_records}) != 3:
        raise ContractError("J2b results do not bind three distinct checkpoints")

    j2h_records = [_validate_j2h_result(path, j2h_spec, config) for path in j2h_files]
    by_lineage = {record["identity"]: record for record in j2h_records}
    if set(by_lineage) != set(J2H_LINEAGES) or len(by_lineage) != len(j2h_records):
        raise ContractError("J2h results do not contain the three fixed unique lineages")
    if len({record["source"]["checkpoint_sha256"] for record in j2h_records}) != 3:
        raise ContractError("J2h results do not bind three distinct RR checkpoints")
    reference_order = by_lineage[J2H_LINEAGES[0]]["root_order"]
    for lineage in J2H_LINEAGES[1:]:
        if by_lineage[lineage]["root_order"] != reference_order:
            raise ContractError("J2h root order differs across lineages")

    _validate_j2b_summary(
        j2b_summary_file,
        read_json(j2b_summary_file),
        j2b_spec,
        by_seed,
    )
    _validate_j2h_summary(
        j2h_summary_file,
        read_json(j2h_summary_file),
        j2h_spec,
        by_lineage,
    )

    single_root_by_seed = [by_seed[seed]["root_values"] for seed in J2B_SEEDS]
    single_point = fmean(
        fmean(seed_values[root_index] for seed_values in single_root_by_seed)
        for root_index in range(int(j2b_spec["root_count_per_seed"]))
    )

    two_root_by_lineage = [by_lineage[lineage]["root_values"] for lineage in J2H_LINEAGES]
    two_point = fmean(
        fmean(lineage_values[root_index] for lineage_values in two_root_by_lineage)
        for root_index in range(int(j2h_spec["root_count_per_lineage"]))
    )

    return {
        "schema_version": 2,
        "protocol_id": PROTOCOL_ID,
        "status": "VALID",
        "single_step_baseline_accuracy": single_point,
        "two_step_baseline_accuracy": two_point,
        "source_configs": {
            "j2b": _source_identity(j2b_config_file),
            "j2h": _source_identity(j2h_config_file),
        },
        "source_summaries": {
            "j2b": _source_identity(j2b_summary_file),
            "j2h": _source_identity(j2h_summary_file),
        },
        "source_results": {
            "j2b": [by_seed[seed]["source"] for seed in J2B_SEEDS],
            "j2h": [by_lineage[lineage]["source"] for lineage in J2H_LINEAGES],
        },
        "config_sha256": canonical_json_sha256(config),
    }


def _validate_j2b_source_config(
    source: Mapping[str, Any], spec: Mapping[str, Any]
) -> None:
    _expect(source, "schema_version", spec["source_schema_version"], "J2b config")
    _expect(source, "protocol_id", J2B_PROTOCOL_ID, "J2b config")
    data = mapping(source.get("data"), "J2b config data")
    evaluation = mapping(source.get("evaluation"), "J2b config evaluation")
    _expect(data, "split", "confirmation", "J2b data")
    _expect(data, "root_count", spec["root_count_per_seed"], "J2b data")
    _expect(data, "moves_per_root", 4, "J2b data")
    _expect(evaluation, "primary_condition", "query_only", "J2b evaluation")
    _expect(evaluation, "strict_nearest_target_ties_are_invalid", True, "J2b evaluation")
    _expect(evaluation, "missing_rows_remain_in_denominator", True, "J2b evaluation")
    conditions = source.get("conditions")
    if not isinstance(conditions, list) or len(conditions) != 2 or set(conditions) != {
        "query_only",
        "history",
    }:
        raise ContractError("J2b source conditions changed")


def _validate_j2h_source_config(
    source: Mapping[str, Any], spec: Mapping[str, Any]
) -> None:
    _expect(source, "schema_version", spec["source_schema_version"], "J2h config")
    _expect(source, "protocol_id", J2H_PROTOCOL_ID, "J2h config")
    data = mapping(source.get("data"), "J2h config data")
    evaluation = mapping(source.get("evaluation"), "J2h config evaluation")
    if data.get("splits") != ["confirmation"]:
        raise ContractError("J2h source split changed")
    root_counts = mapping(data.get("root_counts"), "J2h root counts")
    _expect(root_counts, "confirmation", spec["root_count_per_lineage"], "J2h data")
    _expect(data, "trajectories_per_root", 8, "J2h data")
    _expect(data, "contrast_pairs_per_root", 4, "J2h data")
    _expect(evaluation, "primary_unified_pipeline", "RR", "J2h evaluation")
    _expect(evaluation, "missing_rows_remain_in_denominator", True, "J2h evaluation")
    if "strict_pass_block_assignment_rate" not in evaluation.get("secondary_metrics", []):
        raise ContractError("J2h strict assignment metric is absent")
    if "history_masked_at_step1" not in evaluation.get("controls", []):
        raise ContractError("J2h history-masked control is absent")


def _validate_j2b_summary(
    path: Path,
    summary: Mapping[str, Any],
    spec: Mapping[str, Any],
    by_seed: Mapping[int, Mapping[str, Any]],
) -> None:
    if file_sha256(path) != spec["summary_sha256"]:
        raise ContractError("J2b frozen confirmation summary SHA-256 changed")
    _expect(summary, "schema_version", spec["source_schema_version"], "J2b summary")
    _expect(summary, "protocol_id", J2B_PROTOCOL_ID, "J2b summary")
    _expect(summary, "split", "confirmation", "J2b summary")
    _expect(summary, "root_count", spec["root_count_per_seed"], "J2b summary")
    _expect(
        summary,
        "action_quartet_count",
        spec["action_quartets_per_seed"],
        "J2b summary",
    )
    _expect(summary, "primary_condition", "query_only", "J2b summary")
    _expect(summary, "six_frozen_j2a_checkpoints_scored", True, "J2b summary")
    _expect(summary, "no_j2b_training", True, "J2b summary")
    _expect(summary, "j2b_parameter_updates", 0, "J2b summary")
    _expect(summary, "checkpoint_or_seed_selection", False, "J2b summary")
    _expect(summary, "performance_gate", None, "J2b summary")

    records = mapping(summary.get("records"), "J2b summary records")
    expected_keys = {
        f"{condition}__{seed}"
        for condition in ("history", "query_only")
        for seed in J2B_SEEDS
    }
    if set(records) != expected_keys:
        raise ContractError("J2b frozen summary does not contain the fixed six records")
    for seed in J2B_SEEDS:
        key = f"query_only__{seed}"
        embedded = mapping(records[key], f"J2b summary record {key}")
        raw_record = mapping(by_seed[seed]["raw_record"], f"J2b raw record {key}")
        if canonical_json_sha256(embedded) != canonical_json_sha256(raw_record):
            raise ContractError(f"J2b raw result does not match frozen summary record {key}")


def _validate_j2h_summary(
    path: Path,
    summary: Mapping[str, Any],
    spec: Mapping[str, Any],
    by_lineage: Mapping[int, Mapping[str, Any]],
) -> None:
    if file_sha256(path) != spec["summary_sha256"]:
        raise ContractError("J2h frozen confirmation summary SHA-256 changed")
    _expect(summary, "schema_version", spec["source_schema_version"], "J2h summary")
    _expect(summary, "protocol_id", J2H_PROTOCOL_ID, "J2h summary")
    _expect(summary, "split", "confirmation", "J2h summary")
    _expect(summary, "root_count", spec["root_count_per_lineage"], "J2h summary")
    _expect(summary, "record_count", 12, "J2h summary")
    _expect(summary, "pipeline_codes", ["RR", "RP", "PR", "PP"], "J2h summary")
    _expect(summary, "all_step1_history_true", True, "J2h summary")
    _expect(summary, "all_step2_history_false", True, "J2h summary")
    _expect(summary, "actual_predicted_q1_fed_to_step2", True, "J2h summary")
    _expect(
        summary,
        "teacher_forced_prediction_exact_within_shared_step2_checkpoint",
        True,
        "J2h summary",
    )
    _expect(summary, "performance_gate", None, "J2h summary")
    selection = mapping(summary.get("selection"), "J2h summary selection")
    if dict(selection) != {
        "best_pipeline_selected": False,
        "best_seed_selected": False,
        "confirmation_adaptation": False,
    }:
        raise ContractError("J2h frozen summary selection policy changed")

    summary_root_order = summary.get("root_order")
    if summary_root_order != by_lineage[J2H_LINEAGES[0]]["root_order"]:
        raise ContractError("J2h raw root order does not match frozen summary")

    raw_hashes = mapping(summary.get("raw_record_sha256"), "J2h summary raw hashes")
    expected_relative_paths = {
        f"results/evaluation/confirmation/{_j2h_record_key(lineage, pipeline, spec)}.json"
        for lineage in J2H_LINEAGES
        for pipeline in ("RR", "RP", "PR", "PP")
    }
    if set(raw_hashes) != expected_relative_paths:
        raise ContractError("J2h frozen summary does not bind the fixed twelve records")
    for relative_path, digest in raw_hashes.items():
        require_sha256(digest, f"J2h summary raw hash {relative_path}")
    for lineage in J2H_LINEAGES:
        record_key = _j2h_record_key(lineage, "RR", spec)
        relative_path = f"results/evaluation/confirmation/{record_key}.json"
        if raw_hashes[relative_path] != by_lineage[lineage]["source"]["sha256"]:
            raise ContractError(f"J2h RR raw result does not match frozen summary lineage {lineage}")


def _validate_j2b_result(
    path: Path, spec: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    value = read_json(path)
    _expect(value, "schema_version", spec["source_schema_version"], "J2b result")
    _expect(value, "protocol_id", J2B_PROTOCOL_ID, "J2b result")
    _expect(value, "split", "confirmation", "J2b result")
    _expect(value, "condition", "query_only", "J2b result")
    _expect(value, "condition_role", "primary", "J2b result")
    _expect(value, "history", False, "J2b result")
    _expect(value, "no_j2b_training", True, "J2b result")
    _expect(value, "all_outputs_finite", True, "J2b result")
    _expect(value, "root_count", spec["root_count_per_seed"], "J2b result")
    _expect(
        value,
        "action_quartet_count",
        spec["action_quartets_per_seed"],
        "J2b result",
    )
    seed = value.get("seed")
    if type(seed) is not int or seed not in J2B_SEEDS:
        raise ContractError("J2b result has an unregistered seed")
    checkpoint_sha = require_sha256(value.get("checkpoint_sha256"), "J2b checkpoint")

    control = mapping(value.get("controls"), "J2b controls").get("collapsed")
    control = mapping(control, "J2b collapsed control")
    _expect(control, "root_count", spec["root_count_per_seed"], "J2b control")
    _expect(
        control,
        "action_quartet_count",
        spec["action_quartets_per_seed"],
        "J2b control",
    )
    centered_r2 = control.get("root_macro_centered_four_move_r2")
    if not _finite_number(centered_r2) or abs(float(centered_r2)) > float(
        spec["collapsed_centered_r2_abs_tolerance"]
    ):
        raise ContractError("J2b collapsed control is not action-ignored")
    ties = control.get("strict_nearest_target_tie_invalid_count")
    if type(ties) is not int or ties < 0:
        raise ContractError("J2b tie count is invalid")
    root_values = require_rates(
        control.get(spec["root_values_field"]),
        int(spec["root_count_per_seed"]),
        "J2b collapsed root values",
    )
    source_scalar = _source_rate(control.get(spec["source_scalar_field"]), "J2b scalar")
    pooled_scalar = _source_rate(control.get("strict_nearest_target_accuracy"), "J2b pooled")
    _same_rate(fmean(root_values), source_scalar, config, "J2b root-macro")
    _same_rate(fmean(root_values), pooled_scalar, config, "J2b pooled accuracy")
    return {
        "identity": seed,
        "root_values": root_values,
        "raw_record": value,
        "source": {
            **_source_identity(path),
            "seed": seed,
            "checkpoint_sha256": checkpoint_sha,
            "source_scalar": source_scalar,
        },
    }


def _validate_j2h_result(
    path: Path, spec: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    value = read_json(path)
    _expect(value, "schema_version", spec["source_schema_version"], "J2h result")
    _expect(value, "protocol_id", J2H_PROTOCOL_ID, "J2h result")
    _expect(value, "split", "confirmation", "J2h result")
    _expect(value, "pipeline_code", "RR", "J2h result")
    _expect(value, "unified_same_checkpoint", True, "J2h result")
    _expect(value, "full_controls_run", True, "J2h result")
    _expect(value, "primary_unified_repair_pipeline", True, "J2h result")
    _expect(value, "root_count", spec["root_count_per_lineage"], "J2h result")
    _expect(value, "trajectory_count", spec["trajectories_per_lineage"], "J2h result")
    _expect(value, "contrast_pair_count", spec["contrast_pairs_per_lineage"], "J2h result")
    lineage = value.get("lineage_index")
    if type(lineage) is not int or lineage not in J2H_LINEAGES:
        raise ContractError("J2h result has an unregistered lineage")
    record_key = _j2h_record_key(lineage, "RR", spec)
    _expect(value, "record_key", record_key, "J2h result")

    real_open_loop = mapping(value.get("real_open_loop"), "J2h real open-loop")
    _expect(real_open_loop, "step1_action", "interact", "J2h real open-loop")
    _expect(real_open_loop, "step2_action", "assigned_move", "J2h real open-loop")
    _expect(
        real_open_loop,
        "step2_current_input",
        "actual_step1_predicted_q1_tensor",
        "J2h real open-loop",
    )
    _expect(real_open_loop, "step2_history", False, "J2h real open-loop")
    _expect(
        real_open_loop,
        "ground_truth_q1_enters_open_loop_step2",
        False,
        "J2h real open-loop",
    )
    step1 = mapping(value.get("step1_checkpoint"), "J2h step1 checkpoint")
    step2 = mapping(value.get("step2_checkpoint"), "J2h step2 checkpoint")
    _expect(value, "step1_role", "j2f_repair_history", "J2h result")
    _expect(
        value,
        "step2_role",
        "j2f_repair_checkpoint_history_masked",
        "J2h result",
    )
    expected_repair_seed = spec["repair_seed_by_lineage"][str(lineage)]
    expected_parent_seed = spec["parent_seed_by_lineage"][str(lineage)]
    _expect(step1, "seed", expected_repair_seed, "J2h step1 checkpoint")
    _expect(step2, "seed", expected_repair_seed, "J2h step2 checkpoint")
    _expect(step1, "parent_j2a_seed", expected_parent_seed, "J2h step1 checkpoint")
    _expect(step2, "parent_j2a_seed", expected_parent_seed, "J2h step2 checkpoint")
    step1_sha = require_sha256(step1.get("sha256"), "J2h step1 checkpoint")
    step2_sha = require_sha256(step2.get("sha256"), "J2h step2 checkpoint")
    if step1_sha != step2_sha:
        raise ContractError("J2h RR step1 and step2 do not use the same checkpoint")

    controls = mapping(value.get("controls"), "J2h controls")
    control = mapping(controls.get("history_masked_open_loop"), "J2h masked control")
    _expect(control, "metric", spec["control_metric"], "J2h masked control")
    _expect(control, "root_count", spec["root_count_per_lineage"], "J2h masked control")
    _expect(
        control,
        "pair_count",
        spec["contrast_pairs_per_lineage"],
        "J2h masked control",
    )
    root_order = control.get(spec["root_order_field"])
    if (
        not isinstance(root_order, list)
        or len(root_order) != int(spec["root_count_per_lineage"])
        or any(not isinstance(root, str) or not root for root in root_order)
        or len(set(root_order)) != len(root_order)
    ):
        raise ContractError("J2h masked control has an invalid root order")
    root_values = require_rates(
        control.get(spec["root_values_field"]),
        int(spec["root_count_per_lineage"]),
        "J2h masked root values",
    )
    source_scalar = _source_rate(control.get(spec["source_scalar_field"]), "J2h scalar")
    _same_rate(fmean(root_values), source_scalar, config, "J2h root-macro")
    return {
        "identity": lineage,
        "record_key": record_key,
        "root_order": root_order,
        "root_values": root_values,
        "source": {
            **_source_identity(path),
            "lineage": lineage,
            "checkpoint_sha256": step1_sha,
            "source_scalar": source_scalar,
        },
    }


def _j2h_record_key(
    lineage: int, pipeline: str, spec: Mapping[str, Any]
) -> str:
    repair_seed = spec["repair_seed_by_lineage"][str(lineage)]
    parent_seed = spec["parent_seed_by_lineage"][str(lineage)]
    return (
        f"lineage_{lineage}__repair_{repair_seed}__parent_{parent_seed}__{pipeline}"
    )


def _source_identity(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": file_sha256(path)}


def _source_rate(value: Any, field: str) -> float:
    if not _finite_number(value) or not 0.0 <= float(value) <= 1.0:
        raise ContractError(f"{field} is not a finite rate")
    return float(value)


def _same_rate(
    observed: float,
    recorded: float,
    config: Mapping[str, Any],
    field: str,
) -> None:
    tolerance = float(config["scoring"]["source_scalar_absolute_tolerance"])
    if not math.isclose(observed, recorded, rel_tol=0.0, abs_tol=tolerance):
        raise ContractError(f"{field} does not match its per-root values")


def _finite_number(value: Any) -> bool:
    return is_number(value) and math.isfinite(float(value))


def _expect(source: Mapping[str, Any], key: str, expected: Any, scope: str) -> None:
    if source.get(key) != expected:
        raise ContractError(f"{scope} field {key} changed")
