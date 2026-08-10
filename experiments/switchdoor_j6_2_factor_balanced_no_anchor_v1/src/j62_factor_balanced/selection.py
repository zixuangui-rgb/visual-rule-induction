from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    read_json,
    sha256_file,
    sha256_json,
    validate_stage_a_lineage_receipt,
    write_json,
)
from .config import EXPECTED_ARMS
from .scoring import paired_root_bootstrap_linear_contrast


def _development_arms(config: Mapping[str, Any]) -> Mapping[str, Any]:
    training = config.get("training")
    if not isinstance(training, Mapping):
        raise ContractError("config lacks training section")
    arms = training.get("development_arms")
    if not isinstance(arms, Mapping) or set(arms) != set(EXPECTED_ARMS):
        raise ContractError("config lacks the registered four-arm 2x2 design")
    return arms


def _arm_order(config: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(_development_arms(config))


def _candidate_epochs(config: Mapping[str, Any]) -> tuple[int, ...]:
    values = config["training"]["stage_b_rule_sft"]["candidate_epochs"]
    return tuple(int(value) for value in values)


def _report_identity(report: Mapping[str, Any]) -> tuple[str, int]:
    arm = report.get("arm")
    epoch = report.get("training_epoch")
    if not isinstance(arm, str) or not arm:
        raise ContractError("dev report arm is missing")
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise ContractError("dev report training_epoch must be an integer")
    return arm, epoch


def _bounded_metric(report: Mapping[str, Any], key: str) -> float:
    value = report.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ContractError(f"dev report lacks finite bounded {key}")
    return float(value)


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
    if report.get("condition") != "normal":
        raise ContractError("selection only accepts the registered normal condition")
    if report.get("training_seed") != config["training"]["selection_seed"]:
        raise ContractError("dev report does not use the registered selection seed")
    if report.get("recipe") != arm_config.get("recipe"):
        raise ContractError("dev report recipe differs from its arm contract")
    if report.get("state_prealignment") is not arm_config.get("state_prealignment"):
        raise ContractError("dev report state-prealignment factor differs")
    if report.get("performance_gate") is not None:
        raise ContractError("J6.2 must not add a performance gate")
    if epoch not in _candidate_epochs(config):
        raise ContractError("dev report epoch is not a registered candidate")
    edge = _bounded_metric(report, "root_macro_single_factor_edge_exact")
    full = _bounded_metric(report, "root_macro_full_rule_exact")
    trainable = report.get("trainable_parameter_count")
    if isinstance(trainable, bool) or not isinstance(trainable, int) or trainable < 0:
        raise ContractError("dev report lacks nonnegative trainable_parameter_count")
    identity = report.get("input_artifact_identity")
    if not isinstance(identity, str) or len(identity) != 64:
        raise ContractError("dev report lacks input_artifact_identity")
    trajectory = report.get("trajectory_run_id")
    predecessor = report.get("predecessor_projector_sha256")
    raw_initialization = report.get("raw_projector_initialization_sha256")
    data_order = report.get("stage_b_data_order_sha256")
    checkpoint_contract = report.get("checkpoint_contract_sha256")
    if (
        not isinstance(trajectory, str)
        or not trajectory
        or not isinstance(predecessor, str)
        or len(predecessor) != 64
        or not isinstance(raw_initialization, str)
        or len(raw_initialization) != 64
        or not isinstance(data_order, str)
        or len(data_order) != 64
        or not isinstance(checkpoint_contract, str)
        or len(checkpoint_contract) != 64
    ):
        raise ContractError(
            "dev report lacks trajectory/projector/data-order identity"
        )
    lineage = report.get("stage_a_predecessor_receipt")
    if arm_config.get("state_prealignment") is True:
        validate_stage_a_lineage_receipt(
            lineage,
            config=config,
            expected_seed=int(config["training"]["selection_seed"]),
            expected_splits=["train"],
            expected_input_identity=str(identity),
            expected_raw_initialization=str(raw_initialization),
            expected_projector=str(predecessor),
        )
    elif lineage is not None or predecessor != raw_initialization:
        raise ContractError("direct arm did not start from the shared raw projector")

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
        root_edge = float(values.get("edge_exact", math.nan))
        root_full = float(values.get("full_rule_exact", math.nan))
        if (
            not math.isfinite(root_edge)
            or not math.isfinite(root_full)
            or not 0.0 <= root_edge <= 1.0
            or not 0.0 <= root_full <= 1.0
        ):
            raise ContractError("dev root_values contain a non-finite metric")
        edge_values.append(root_edge)
        full_values.append(root_full)
    if (
        not math.isclose(sum(edge_values) / len(edge_values), edge, abs_tol=1e-12)
        or not math.isclose(sum(full_values) / len(full_values), full, abs_tol=1e-12)
    ):
        raise ContractError("dev headline metrics disagree with root_values")


def _ranking_key(
    report: Mapping[str, Any], arm_rank: Mapping[str, int]
) -> tuple[float, float, int, int, int]:
    epoch = report.get("training_epoch", report.get("epoch"))
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise ContractError("ranking candidate lacks an integer epoch")
    return (
        -float(report["root_macro_single_factor_edge_exact"]),
        -float(report["root_macro_full_rule_exact"]),
        int(report["trainable_parameter_count"]),
        epoch,
        arm_rank[str(report["arm"])],
    )


def select_development(
    reports: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Freeze one arm and epoch from the complete four-arm development grid."""

    if not reports:
        raise ContractError("no development reports were provided")
    arms = _development_arms(config)
    arm_order = _arm_order(config)
    if any(arms[name].get("selection_eligible") is not True for name in arm_order):
        raise ContractError("all four registered factorial arms must be eligible")
    epochs = _candidate_epochs(config)
    expected = {(arm, epoch) for arm in arm_order for epoch in epochs}

    by_identity: dict[tuple[str, int], Mapping[str, Any]] = {}
    input_identities: set[str] = set()
    raw_initializations: set[str] = set()
    data_orders: set[str] = set()
    root_set: set[str] | None = None
    trajectories: dict[str, set[str]] = {arm: set() for arm in arm_order}
    predecessors: dict[str, set[str]] = {arm: set() for arm in arm_order}
    stage_a_receipts: dict[str, dict[str, Mapping[str, Any]]] = {
        arm: {} for arm in arm_order
    }
    for report in reports:
        _validate_dev_report(report, config=config)
        identity = _report_identity(report)
        if identity in by_identity:
            raise ContractError("a development arm/epoch report is duplicated")
        by_identity[identity] = report
        input_identities.add(str(report["input_artifact_identity"]))
        raw_initializations.add(
            str(report["raw_projector_initialization_sha256"])
        )
        data_orders.add(str(report["stage_b_data_order_sha256"]))
        current_roots = {str(root) for root in report["root_values"]}
        if root_set is None:
            root_set = current_roots
        elif current_roots != root_set:
            raise ContractError("development reports do not use the same dev roots")
        arm = str(report["arm"])
        trajectories[arm].add(str(report["trajectory_run_id"]))
        predecessors[arm].add(str(report["predecessor_projector_sha256"]))
        lineage = report.get("stage_a_predecessor_receipt")
        if isinstance(lineage, Mapping):
            stage_a_receipts[arm][sha256_json(lineage)] = lineage

    if set(by_identity) != expected:
        missing = sorted(expected - set(by_identity))
        extra = sorted(set(by_identity) - expected)
        raise ContractError(
            f"development candidate grid differs; missing={missing}, extra={extra}"
        )
    if len(input_identities) != 1:
        raise ContractError("development reports use different input artifacts")
    if len(raw_initializations) != 1:
        raise ContractError("development arms do not share one raw projector ancestor")
    if len(data_orders) != 1:
        raise ContractError("development arms do not share one Stage B data order")
    if any(len(values) != 1 for values in trajectories.values()):
        raise ContractError("one arm's epoch reports span multiple trajectories")
    if any(len(values) != 1 for values in predecessors.values()):
        raise ContractError("one arm's epoch reports name multiple initial projectors")

    raw_initialization = next(iter(raw_initializations))
    for arm in ("direct_projector_only", "direct_projector_plus_lora"):
        if predecessors[arm] != {raw_initialization} or stage_a_receipts[arm]:
            raise ContractError("direct arm did not start from the shared raw projector")

    paired = (
        ("direct_projector_only", "direct_projector_plus_lora"),
        (
            "state_prealigned_projector_only",
            "state_prealigned_projector_plus_lora",
        ),
    )
    for left, right in paired:
        if predecessors[left] != predecessors[right]:
            raise ContractError(
                "projector-only/LoRA pair did not share its registered initialization"
            )
    prealigned = (
        "state_prealigned_projector_only",
        "state_prealigned_projector_plus_lora",
    )
    if any(len(stage_a_receipts[arm]) != 1 for arm in prealigned):
        raise ContractError("prealigned arm lacks one stable Stage-A receipt")
    shared_stage_a_receipts = {
        next(iter(stage_a_receipts[arm])) for arm in prealigned
    }
    if len(shared_stage_a_receipts) != 1:
        raise ContractError("prealigned arms did not share one Stage-A receipt")
    shared_stage_a_receipt = dict(
        next(iter(stage_a_receipts[prealigned[0]].values()))
    )

    arm_rank = {arm: index for index, arm in enumerate(arm_order)}
    ordered_reports = [
        by_identity[(arm, epoch)] for arm in arm_order for epoch in epochs
    ]
    selected = min(ordered_reports, key=lambda item: _ranking_key(item, arm_rank))
    selected_arm = str(selected["arm"])
    candidate_summary = [
        {
            "arm": str(report["arm"]),
            "recipe": str(report["recipe"]),
            "state_prealignment": bool(report["state_prealignment"]),
            "epoch": int(report["training_epoch"]),
            "root_macro_single_factor_edge_exact": float(
                report["root_macro_single_factor_edge_exact"]
            ),
            "root_macro_full_rule_exact": float(
                report["root_macro_full_rule_exact"]
            ),
            "trainable_parameter_count": int(report["trainable_parameter_count"]),
        }
        for report in ordered_reports
    ]
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "selection_seed": config["training"]["selection_seed"],
        "input_artifact_identity": next(iter(input_identities)),
        "raw_projector_initialization_sha256": raw_initialization,
        "stage_b_data_order_sha256": next(iter(data_orders)),
        "predecessor_projector_sha256_by_arm": {
            name: next(iter(predecessors[name])) for name in arm_order
        },
        "stage_a_predecessor_receipt": shared_stage_a_receipt,
        "selection_rule": list(config["training"]["selection_rule"]),
        "eligible_arms": list(arm_order),
        "eligible_candidates": candidate_summary,
        "selected": {
            "arm": selected_arm,
            "recipe": arms[selected_arm]["recipe"],
            "state_prealignment": arms[selected_arm]["state_prealignment"],
            "epoch": int(selected["training_epoch"]),
            "root_macro_single_factor_edge_exact": float(
                selected["root_macro_single_factor_edge_exact"]
            ),
            "root_macro_full_rule_exact": float(
                selected["root_macro_full_rule_exact"]
            ),
            "trainable_parameter_count": int(selected["trainable_parameter_count"]),
        },
        "diagnostic_epoch": int(selected["training_epoch"]),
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

    arms = _development_arms(config)
    arm_order = _arm_order(config)
    if selection.get("eligible_arms") != list(arm_order):
        raise ContractError("selection eligible-arm order differs")
    selected = selection.get("selected")
    if not isinstance(selected, Mapping):
        raise ContractError("selection lacks the selected arm")
    arm = selected.get("arm")
    if arm not in arms or arms[arm].get("selection_eligible") is not True:
        raise ContractError("selection chose an unregistered arm")
    if (
        selected.get("recipe") != arms[arm].get("recipe")
        or selected.get("state_prealignment")
        is not arms[arm].get("state_prealignment")
    ):
        raise ContractError("selection factor labels differ from the selected arm")
    epoch = selected.get("epoch")
    if epoch not in _candidate_epochs(config):
        raise ContractError("selected epoch is not registered")
    if selection.get("diagnostic_epoch") != epoch:
        raise ContractError("diagnostic epoch must equal the selected epoch")
    identity = selection.get("input_artifact_identity")
    if not isinstance(identity, str) or len(identity) != 64:
        raise ContractError("selection lacks input_artifact_identity")
    for key in (
        "raw_projector_initialization_sha256",
        "stage_b_data_order_sha256",
    ):
        value = selection.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ContractError(f"selection lacks {key}")
    raw_initialization = str(selection["raw_projector_initialization_sha256"])
    predecessors = selection.get("predecessor_projector_sha256_by_arm")
    if not isinstance(predecessors, Mapping) or set(predecessors) != set(arm_order):
        raise ContractError("selection lacks the four arm predecessor identities")
    if any(
        not isinstance(value, str) or len(value) != 64
        for value in predecessors.values()
    ):
        raise ContractError("selection predecessor identity is invalid")
    direct = ("direct_projector_only", "direct_projector_plus_lora")
    if any(predecessors[arm] != raw_initialization for arm in direct):
        raise ContractError("selection direct arms do not start from raw initialization")
    prealigned = (
        "state_prealigned_projector_only",
        "state_prealigned_projector_plus_lora",
    )
    if predecessors[prealigned[0]] != predecessors[prealigned[1]]:
        raise ContractError("selection prealigned arms do not share Stage A")
    validate_stage_a_lineage_receipt(
        selection.get("stage_a_predecessor_receipt"),
        config=config,
        expected_seed=int(config["training"]["selection_seed"]),
        expected_splits=["train"],
        expected_input_identity=str(identity),
        expected_raw_initialization=raw_initialization,
        expected_projector=str(predecessors[prealigned[0]]),
    )

    expected_grid = {
        (name, candidate_epoch)
        for name in arm_order
        for candidate_epoch in _candidate_epochs(config)
    }
    candidates = selection.get("eligible_candidates")
    if not isinstance(candidates, list) or len(candidates) != len(expected_grid):
        raise ContractError("selection lacks the complete four-arm candidate grid")
    candidate_grid: dict[tuple[str, int], Mapping[str, Any]] = {}
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ContractError("selection candidate summary is invalid")
        candidate_arm = candidate.get("arm")
        candidate_epoch = candidate.get("epoch")
        if (
            not isinstance(candidate_arm, str)
            or isinstance(candidate_epoch, bool)
            or not isinstance(candidate_epoch, int)
        ):
            raise ContractError("selection candidate identity is invalid")
        key = (candidate_arm, candidate_epoch)
        if key in candidate_grid or key not in expected_grid:
            raise ContractError("selection candidate grid differs")
        arm_config = arms[candidate_arm]
        if (
            candidate.get("recipe") != arm_config["recipe"]
            or candidate.get("state_prealignment")
            is not arm_config["state_prealignment"]
        ):
            raise ContractError("selection candidate factor labels differ")
        _bounded_metric(candidate, "root_macro_single_factor_edge_exact")
        _bounded_metric(candidate, "root_macro_full_rule_exact")
        trainable = candidate.get("trainable_parameter_count")
        if isinstance(trainable, bool) or not isinstance(trainable, int) or trainable < 0:
            raise ContractError("selection candidate trainable count is invalid")
        candidate_grid[key] = candidate
    if set(candidate_grid) != expected_grid:
        raise ContractError("selection candidate grid is incomplete")

    arm_rank = {name: index for index, name in enumerate(arm_order)}
    winner = min(candidate_grid.values(), key=lambda item: _ranking_key(item, arm_rank))
    for key in (
        "arm",
        "recipe",
        "state_prealignment",
        "epoch",
        "root_macro_single_factor_edge_exact",
        "root_macro_full_rule_exact",
        "trainable_parameter_count",
    ):
        if selected.get(key) != winner.get(key):
            raise ContractError("selected result disagrees with the candidate ranking")

    receipts = selection.get("report_receipts")
    if not isinstance(receipts, list) or len(receipts) != len(expected_grid):
        raise ContractError("selection lacks all source-report receipts")
    receipt_paths: set[str] = set()
    receipt_hashes: set[str] = set()
    receipt_grid: set[tuple[str, int]] = set()
    for receipt in receipts:
        if (
            not isinstance(receipt, Mapping)
            or not isinstance(receipt.get("path"), str)
            or not receipt["path"]
            or not isinstance(receipt.get("sha256"), str)
            or len(receipt["sha256"]) != 64
            or not isinstance(receipt.get("arm"), str)
            or isinstance(receipt.get("epoch"), bool)
            or not isinstance(receipt.get("epoch"), int)
        ):
            raise ContractError("selection report receipt is invalid")
        receipt_paths.add(str(receipt["path"]))
        receipt_hashes.add(str(receipt["sha256"]))
        receipt_grid.add((str(receipt["arm"]), int(receipt["epoch"])))
    if (
        len(receipt_paths) != len(expected_grid)
        or len(receipt_hashes) != len(expected_grid)
        or receipt_grid != expected_grid
    ):
        raise ContractError("selection report receipts are not one-to-one")


def select_development_files(
    report_paths: Sequence[str | Path],
    *,
    config: Mapping[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    for value in report_paths:
        path = Path(value)
        reports.append(read_json(path))
        receipts.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "arm": str(reports[-1]["arm"]),
                "epoch": int(reports[-1]["training_epoch"]),
            }
        )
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
    """Compute the registered paired-root 2x2 contrasts at the frozen epoch."""

    arms = _development_arms(config)
    if set(reports_by_arm) != set(arms):
        raise ContractError("development contrast reports must contain all four arms")
    validate_frozen_selection(selection, config)
    epoch = int(selection["diagnostic_epoch"])
    shared_roots: set[str] | None = None
    for arm, report in reports_by_arm.items():
        _validate_dev_report(report, config=config)
        roots = {str(root) for root in report["root_values"]}
        if (
            report.get("arm") != arm
            or report.get("training_epoch") != epoch
            or report.get("input_artifact_identity")
            != selection["input_artifact_identity"]
            or report.get("raw_projector_initialization_sha256")
            != selection["raw_projector_initialization_sha256"]
            or report.get("stage_b_data_order_sha256")
            != selection["stage_b_data_order_sha256"]
        ):
            raise ContractError("development contrast report differs from selection")
        if shared_roots is None:
            shared_roots = roots
        elif roots != shared_roots:
            raise ContractError("development contrast root panels differ")

    dpo = "direct_projector_only"
    dlora = "direct_projector_plus_lora"
    spo = "state_prealigned_projector_only"
    slora = "state_prealigned_projector_plus_lora"
    coefficients = {
        "state_prealignment_process_main_effect_averaged_over_recipe": {
            dpo: -0.5,
            dlora: -0.5,
            spo: 0.5,
            slora: 0.5,
        },
        "lora_main_effect_averaged_over_prealignment": {
            dpo: -0.5,
            dlora: 0.5,
            spo: -0.5,
            slora: 0.5,
        },
        "state_prealignment_by_lora_interaction": {
            dpo: 1.0,
            dlora: -1.0,
            spo: -1.0,
            slora: 1.0,
        },
        "state_prealigned_projector_only_minus_direct_projector_only": {
            dpo: -1.0,
            spo: 1.0,
        },
        "state_prealigned_projector_plus_lora_minus_direct_projector_plus_lora": {
            dlora: -1.0,
            slora: 1.0,
        },
    }
    if list(coefficients) != config["evaluation"]["registered_factorial_contrasts"]:
        raise ContractError("implemented factorial contrasts differ from config")
    resamples = int(config["evaluation"]["paired_root_bootstrap_resamples"])
    seed = int(config["evaluation"]["paired_root_bootstrap_seed"])
    contrasts: dict[str, Any] = {}
    for offset, (name, weights) in enumerate(coefficients.items()):
        selected_reports = {arm: reports_by_arm[arm] for arm in weights}
        contrasts[name] = paired_root_bootstrap_linear_contrast(
            selected_reports,
            weights,
            metric="edge_exact",
            resamples=resamples,
            seed=seed + offset,
        )
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "training_epoch": epoch,
        "metric": "root_macro_single_factor_edge_exact",
        "contrasts": contrasts,
        "selection_use": "diagnostic_only",
        "performance_gate": None,
    }
