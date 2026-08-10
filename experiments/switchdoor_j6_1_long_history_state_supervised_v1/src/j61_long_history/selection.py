from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import ContractError, read_json, sha256_file, write_json
from .scoring import paired_root_bootstrap_difference


def _development_arms(config: Mapping[str, Any]) -> Mapping[str, Any]:
    training = config.get("training")
    if not isinstance(training, Mapping):
        raise ContractError("config lacks training section")
    arms = training.get("development_arms")
    if not isinstance(arms, Mapping) or not arms:
        raise ContractError("config lacks development arms")
    return arms


def _report_identity(report: Mapping[str, Any]) -> tuple[str, int]:
    arm = report.get("arm")
    epoch = report.get("training_epoch")
    if not isinstance(arm, str) or not arm:
        raise ContractError("dev report arm is missing")
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise ContractError("dev report training_epoch must be an integer")
    return arm, epoch


def _validate_dev_report(
    report: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
) -> None:
    arm, epoch = _report_identity(report)
    arms = _development_arms(config)
    if arm not in arms:
        raise ContractError(f"unregistered development arm: {arm}")
    arm_config = arms[arm]
    if report.get("protocol_id") != config.get("protocol_id"):
        raise ContractError("dev report protocol_id differs")
    if report.get("split") != "dev":
        raise ContractError("selection only accepts dev reports")
    if report.get("condition") != "full_history":
        raise ContractError("selection only accepts the normal full-history condition")
    if report.get("training_seed") != config["training"]["selection_seed"]:
        raise ContractError("dev report does not use the registered selection seed")
    if report.get("recipe") != arm_config.get("recipe"):
        raise ContractError("dev report recipe differs from its arm contract")
    if report.get("performance_gate") is not None:
        raise ContractError("J6.1 must not add a performance gate")
    candidates = config["training"]["stage_b_rule_sft"]["candidate_epochs"]
    if epoch not in candidates:
        raise ContractError("dev report epoch is not a registered candidate")
    for metric in (
        "root_macro_single_factor_edge_exact",
        "root_macro_full_rule_exact",
    ):
        value = report.get(metric)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ContractError(f"dev report lacks finite bounded {metric}")
    trainable = report.get("trainable_parameter_count")
    if isinstance(trainable, bool) or not isinstance(trainable, int) or trainable < 0:
        raise ContractError("dev report lacks nonnegative trainable_parameter_count")
    identity = report.get("input_artifact_identity")
    if not isinstance(identity, str) or len(identity) != 64:
        raise ContractError("dev report lacks input_artifact_identity")
    expected_roots = int(config["data"]["root_counts"]["dev"])
    expected_samples = int(config["data"]["rule_episode_counts"]["dev"])
    root_values = report.get("root_values")
    if (
        report.get("roots") != expected_roots
        or report.get("samples") != expected_samples
        or not isinstance(root_values, Mapping)
        or len(root_values) != expected_roots
    ):
        raise ContractError("dev report denominator differs from the registered panel")
    edge_values: list[float] = []
    full_values: list[float] = []
    for root_id, values in root_values.items():
        if not isinstance(root_id, str) or not root_id or not isinstance(values, Mapping):
            raise ContractError("dev root_values contain an invalid root entry")
        edge = float(values.get("edge_exact", math.nan))
        full = float(values.get("full_rule_exact", math.nan))
        if (
            not math.isfinite(edge)
            or not math.isfinite(full)
            or not 0.0 <= edge <= 1.0
            or not 0.0 <= full <= 1.0
        ):
            raise ContractError("dev root_values contain a non-finite metric")
        edge_values.append(edge)
        full_values.append(full)
    if (
        not math.isclose(
            sum(edge_values) / len(edge_values),
            float(report["root_macro_single_factor_edge_exact"]),
            abs_tol=1e-12,
        )
        or not math.isclose(
            sum(full_values) / len(full_values),
            float(report["root_macro_full_rule_exact"]),
            abs_tol=1e-12,
        )
    ):
        raise ContractError("dev headline metrics disagree with root_values")


def select_development(
    reports: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Select only between the two FULL recipes; ablations cannot win."""

    if not reports:
        raise ContractError("no development reports were provided")
    arms = _development_arms(config)
    eligible = {
        arm for arm, value in arms.items() if value.get("selection_eligible") is True
    }
    if eligible != {"full_projector_only", "full_projector_plus_lora"}:
        raise ContractError("exactly the two registered FULL arms must be eligible")
    candidates = tuple(config["training"]["stage_b_rule_sft"]["candidate_epochs"])
    by_identity: dict[tuple[str, int], Mapping[str, Any]] = {}
    artifact_identity_keys: set[str] = set()
    artifact_identity_value: Any | None = None
    eligible_root_set: set[str] | None = None
    eligible_trajectories: dict[str, set[str]] = {arm: set() for arm in eligible}
    eligible_predecessors: set[tuple[str, str]] = set()
    for report in reports:
        _validate_dev_report(report, config=config)
        identity = _report_identity(report)
        if identity in by_identity:
            raise ContractError("a development arm/epoch report is duplicated")
        by_identity[identity] = report
        current_identity = report["input_artifact_identity"]
        artifact_identity_keys.add(str(current_identity))
        artifact_identity_value = current_identity
        if report["arm"] in eligible:
            current_roots = {str(root) for root in report["root_values"]}
            if eligible_root_set is None:
                eligible_root_set = current_roots
            elif current_roots != eligible_root_set:
                raise ContractError("eligible FULL reports do not use the same dev roots")
            trajectory = report.get("trajectory_run_id")
            predecessor_projector = report.get("predecessor_projector_sha256")
            predecessor_state = report.get("predecessor_state_head_sha256")
            if (
                not isinstance(trajectory, str)
                or not trajectory
                or not isinstance(predecessor_projector, str)
                or len(predecessor_projector) != 64
                or not isinstance(predecessor_state, str)
                or len(predecessor_state) != 64
            ):
                raise ContractError("eligible FULL report lacks trajectory/predecessor identity")
            eligible_trajectories[str(report["arm"])].add(trajectory)
            eligible_predecessors.add((predecessor_projector, predecessor_state))
    if len(artifact_identity_keys) != 1:
        raise ContractError("development reports use different input artifacts")
    if any(len(values) != 1 for values in eligible_trajectories.values()):
        raise ContractError("one FULL arm's epoch reports span multiple trajectories")
    if len(eligible_predecessors) != 1:
        raise ContractError("the two FULL arms do not share the same A2 checkpoint")

    expected = {(arm, epoch) for arm in eligible for epoch in candidates}
    missing = expected - set(by_identity)
    if missing:
        raise ContractError(f"eligible FULL arm reports are incomplete: {sorted(missing)}")
    unexpected = set(by_identity) - expected
    if unexpected:
        raise ContractError("select-dev accepts only the eight eligible FULL reports")
    eligible_reports = [by_identity[key] for key in sorted(expected)]
    selected = min(
        eligible_reports,
        key=lambda report: (
            -float(report["root_macro_single_factor_edge_exact"]),
            -float(report["root_macro_full_rule_exact"]),
            int(report["trainable_parameter_count"]),
            int(report["training_epoch"]),
            str(report["arm"]),
        ),
    )
    selected_arm = str(selected["arm"])
    candidate_summary = [
        {
            "arm": str(report["arm"]),
            "recipe": str(report["recipe"]),
            "epoch": int(report["training_epoch"]),
            "root_macro_single_factor_edge_exact": float(
                report["root_macro_single_factor_edge_exact"]
            ),
            "root_macro_full_rule_exact": float(
                report["root_macro_full_rule_exact"]
            ),
            "trainable_parameter_count": int(report["trainable_parameter_count"]),
        }
        for report in eligible_reports
    ]
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "selection_seed": config["training"]["selection_seed"],
        "input_artifact_identity": artifact_identity_value,
        "selection_rule": list(config["training"]["selection_rule"]),
        "eligible_arms": sorted(eligible),
        "eligible_candidates": candidate_summary,
        "selected": {
            "arm": selected_arm,
            "recipe": arms[selected_arm]["recipe"],
            "epoch": int(selected["training_epoch"]),
            "root_macro_single_factor_edge_exact": float(
                selected["root_macro_single_factor_edge_exact"]
            ),
            "root_macro_full_rule_exact": float(
                selected["root_macro_full_rule_exact"]
            ),
            "trainable_parameter_count": int(
                selected["trainable_parameter_count"]
            ),
        },
        "diagnostic_epoch": int(selected["training_epoch"]),
        "noneligible_arms_ignored_for_selection": sorted(set(arms) - eligible),
        "performance_gate": None,
    }


def validate_frozen_selection(
    selection: Mapping[str, Any], config: Mapping[str, Any]
) -> None:
    if selection.get("schema_version") != 1:
        raise ContractError("unsupported selection schema")
    if selection.get("protocol_id") != config.get("protocol_id"):
        raise ContractError("selection protocol_id differs")
    if selection.get("selection_seed") != config["training"]["selection_seed"]:
        raise ContractError("selection seed differs")
    if selection.get("selection_rule") != config["training"]["selection_rule"]:
        raise ContractError("selection rule differs")
    if selection.get("performance_gate") is not None:
        raise ContractError("selection unexpectedly contains a performance gate")
    selected = selection.get("selected")
    if not isinstance(selected, Mapping):
        raise ContractError("selection lacks selected FULL arm")
    arm = selected.get("arm")
    arms = _development_arms(config)
    eligible = sorted(
        name for name, value in arms.items() if value.get("selection_eligible") is True
    )
    if selection.get("eligible_arms") != eligible:
        raise ContractError("selection eligible-arm list differs")
    if arm not in arms or arms[arm].get("selection_eligible") is not True:
        raise ContractError("selection chose a noneligible ablation")
    if selected.get("recipe") != arms[arm].get("recipe"):
        raise ContractError("selection recipe differs from selected arm")
    epoch = selected.get("epoch")
    if epoch not in config["training"]["stage_b_rule_sft"]["candidate_epochs"]:
        raise ContractError("selected epoch is not registered")
    if selection.get("diagnostic_epoch") != epoch:
        raise ContractError("diagnostic epoch must equal selected FULL epoch")
    identity = selection.get("input_artifact_identity")
    if not isinstance(identity, str) or len(identity) != 64:
        raise ContractError("selection lacks input_artifact_identity")
    candidates = selection.get("eligible_candidates")
    expected_grid = {
        (name, candidate_epoch)
        for name in eligible
        for candidate_epoch in config["training"]["stage_b_rule_sft"][
            "candidate_epochs"
        ]
    }
    if not isinstance(candidates, list) or len(candidates) != len(expected_grid):
        raise ContractError("selection lacks the complete eligible candidate summary")
    candidate_grid: dict[tuple[str, int], Mapping[str, Any]] = {}
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ContractError("selection candidate summary is invalid")
        key = (str(candidate.get("arm")), int(candidate.get("epoch", -1)))
        if key in candidate_grid or key not in expected_grid:
            raise ContractError("selection candidate grid differs")
        expected_recipe = arms[key[0]]["recipe"]
        if candidate.get("recipe") != expected_recipe:
            raise ContractError("selection candidate recipe differs")
        for metric in (
            "root_macro_single_factor_edge_exact",
            "root_macro_full_rule_exact",
        ):
            value = candidate.get(metric)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ContractError("selection candidate metric is invalid")
        trainable = candidate.get("trainable_parameter_count")
        if isinstance(trainable, bool) or not isinstance(trainable, int) or trainable < 0:
            raise ContractError("selection candidate trainable count is invalid")
        candidate_grid[key] = candidate
    if set(candidate_grid) != expected_grid:
        raise ContractError("selection candidate grid is incomplete")
    winner = min(
        candidate_grid.values(),
        key=lambda candidate: (
            -float(candidate["root_macro_single_factor_edge_exact"]),
            -float(candidate["root_macro_full_rule_exact"]),
            int(candidate["trainable_parameter_count"]),
            int(candidate["epoch"]),
            str(candidate["arm"]),
        ),
    )
    for key in (
        "arm",
        "recipe",
        "epoch",
        "root_macro_single_factor_edge_exact",
        "root_macro_full_rule_exact",
        "trainable_parameter_count",
    ):
        if selected.get(key) != winner.get(key):
            raise ContractError("selected result disagrees with the candidate ranking")
    receipts = selection.get("report_receipts")
    if not isinstance(receipts, list) or len(receipts) != len(expected_grid):
        raise ContractError("selection lacks the eight source-report receipts")
    for receipt in receipts:
        if (
            not isinstance(receipt, Mapping)
            or not isinstance(receipt.get("path"), str)
            or not receipt["path"]
            or not isinstance(receipt.get("sha256"), str)
            or len(receipt["sha256"]) != 64
        ):
            raise ContractError("selection report receipt is invalid")


def select_development_files(
    report_paths: Sequence[str | Path],
    *,
    config: Mapping[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    receipts: list[dict[str, str]] = []
    for value in report_paths:
        path = Path(value)
        reports.append(read_json(path))
        receipts.append({"path": str(path), "sha256": sha256_file(path)})
    selection = select_development(reports, config=config)
    selection["report_receipts"] = receipts
    write_json(output_path, selection)
    return selection


def summarize_registered_dev_contrasts(
    reports_by_arm: Mapping[str, Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute the four predeclared local contrasts at the frozen dev epoch."""

    required = {
        "full_projector_only",
        "matched_j6_reference",
        "four_token_projector_only",
        "short_history_projector_only",
        "no_state_anchor_projector_only",
    }
    if set(reports_by_arm) != required:
        raise ContractError("development contrast reports differ from registered arms")
    validate_frozen_selection(selection, config)
    diagnostic_epoch = int(selection["diagnostic_epoch"])
    for arm, report in reports_by_arm.items():
        _validate_dev_report(report, config=config)
        if (
            report.get("arm") != arm
            or report.get("training_epoch") != diagnostic_epoch
            or report.get("input_artifact_identity")
            != selection["input_artifact_identity"]
        ):
            raise ContractError("development contrast report differs from frozen selection")
    full = reports_by_arm["full_projector_only"]
    resamples = int(config["evaluation"]["paired_root_bootstrap_resamples"])
    seed = int(config["evaluation"]["paired_root_bootstrap_seed"])
    result: dict[str, Any] = {}
    for offset, right_arm in enumerate(sorted(required - {"full_projector_only"})):
        result[f"full_projector_only_minus_{right_arm}"] = (
            paired_root_bootstrap_difference(
                full,
                reports_by_arm[right_arm],
                metric="edge_exact",
                resamples=resamples,
                seed=seed + offset,
            )
        )
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "metric": "root_macro_single_factor_edge_exact",
        "contrasts": result,
        "selection_use": "diagnostic_only",
        "performance_gate": None,
    }
