"""Root/seed-first confirmation analysis and finite server-egress capsule."""

from __future__ import annotations

import hashlib
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from switchdoor_stage4.contracts import ContractError as UpstreamContractError
from switchdoor_stage4.data import read_jsonl

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, canonical_json_bytes, file_sha256, read_json
from .freeze import validate_confirmation_freeze
from .population import artifact_paths, require_confirmation_dataset

RECORD_TYPES = (
    "true_next_readout",
    "predictor_support",
    "privileged_decision",
    "pipeline_action",
)
ACTION_METRICS = (
    "accuracy",
    "gold_move_accuracy",
    "false_interact_rate_when_gold_move",
    "gold_minus_best_other_margin",
    "gold_minus_interact_margin",
)
SUPPORT_METRICS = (
    "informative_absolute_nrmse",
    "informative_rule_delta_nrmse",
    "decoder_free_rule_assignment",
    "neutral_absolute_nrmse",
    "neutral_false_rule_contrast",
    "five_action_successor_assignment",
    "state_donor_assignment",
)


def crossed_bootstrap(
    matrix: np.ndarray,
    *,
    draws: int,
    seed: int,
    confidence_level: float,
) -> dict[str, float | int]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) <= 0 or not np.isfinite(values).all():
        raise ContractError("crossed bootstrap requires a finite root-by-seed matrix")
    if draws <= 0 or not 0 < confidence_level < 1:
        raise ContractError("crossed bootstrap configuration is invalid")
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        roots = rng.integers(0, values.shape[0], size=values.shape[0])
        seeds = rng.integers(0, values.shape[1], size=values.shape[1])
        estimates[index] = values[np.ix_(roots, seeds)].mean()
    alpha = 1.0 - confidence_level
    return {
        "estimate": float(values.mean()),
        "ci95_lower": float(np.quantile(estimates, alpha / 2)),
        "ci95_upper": float(np.quantile(estimates, 1 - alpha / 2)),
        "root_count": int(values.shape[0]),
        "initialization_seed_count": int(values.shape[1]),
        "draws": int(draws),
    }


def _metric(row: dict[str, Any], name: str) -> float:
    try:
        value = float(row["metrics"][name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"confirmation record is missing metric: {name}") from exc
    if not np.isfinite(value):
        raise ContractError(f"confirmation metric is non-finite: {name}")
    return value


def _record_key(row: dict[str, Any]) -> tuple[Any, ...]:
    kind = str(row.get("record_type"))
    if kind == "true_next_readout":
        return (
            kind,
            row.get("root_id"),
            row.get("readout_role"),
            row.get("readout_id"),
            row.get("readout_seed"),
        )
    if kind in {"predictor_support", "privileged_decision"}:
        return (
            kind,
            row.get("root_id"),
            row.get("predictor_role"),
            row.get("candidate_id"),
            row.get("arm_id"),
            row.get("initialization_seed"),
            row.get("order_seed"),
        )
    if kind == "pipeline_action":
        return (
            kind,
            row.get("root_id"),
            row.get("predictor_role"),
            row.get("candidate_id"),
            row.get("arm_id"),
            row.get("initialization_seed"),
            row.get("order_seed"),
            row.get("readout_role"),
            row.get("readout_id"),
            row.get("readout_seed"),
        )
    return (kind, id(row))


def _raw_record_reasons(
    rows: list[dict[str, Any]],
    *,
    freeze: dict[str, Any],
    root_ids: tuple[str, ...],
) -> list[str]:
    reasons: set[str] = set()
    roots = set(root_ids)
    predictor_registry = {
        (
            row["role"],
            row["candidate_id"],
            row["arm_id"],
            row["initialization_seed"],
            row["order_seed"],
        )
        for row in freeze["checkpoint_registry"]
        if row["kind"] == "predictor"
    }
    readout_registry = {
        (row["role"], row["readout_id"], row["model_seed"])
        for row in freeze["checkpoint_registry"]
        if row["kind"] == "readout"
    }
    if len(predictor_registry) != 64 or len(readout_registry) != 12:
        reasons.add("frozen predictor or readout registry is incomplete")
    selected_optimizer = freeze["selection_lock"]["selected_pipeline"]["optimizer_recipe"]
    for row in rows:
        kind = row.get("record_type")
        if row.get("root_id") not in roots:
            reasons.add("raw confirmation contains an unregistered root")
        failures = row.get("model_output_failures")
        if isinstance(failures, bool) or not isinstance(failures, int) or failures < 0:
            reasons.add("raw confirmation has an invalid model-output failure count")
        if not isinstance(row.get("valid"), bool) or row.get("valid") != (failures == 0):
            reasons.add("raw confirmation validity flag disagrees with its failure count")
        predictor_key = (
            row.get("predictor_role"),
            row.get("candidate_id"),
            row.get("arm_id"),
            row.get("initialization_seed"),
            row.get("order_seed"),
        )
        readout_key = (
            row.get("readout_role"),
            row.get("readout_id"),
            row.get("readout_seed"),
        )
        if kind in {"predictor_support", "privileged_decision", "pipeline_action"}:
            if predictor_key not in predictor_registry:
                reasons.add("raw confirmation contains an unregistered predictor key")
            if kind != "privileged_decision":
                expected_optimizer = (
                    "registered" if row.get("predictor_role") == "reference" else selected_optimizer
                )
                if row.get("optimizer_recipe") != expected_optimizer:
                    reasons.add("raw confirmation predictor recipe label changed")
        if kind in {"true_next_readout", "pipeline_action"} and readout_key not in readout_registry:
            reasons.add("raw confirmation contains an unregistered readout key")
        try:
            if kind in {"true_next_readout", "pipeline_action"}:
                values = {metric: _metric(row, metric) for metric in ACTION_METRICS}
                if any(not 0.0 <= values[metric] <= 1.0 for metric in ACTION_METRICS[:3]):
                    raise ContractError("action rate is outside [0,1]")
            elif kind == "predictor_support":
                values = {metric: _metric(row, metric) for metric in SUPPORT_METRICS}
                if any(
                    values[metric] < 0.0
                    for metric in SUPPORT_METRICS[:2] + (SUPPORT_METRICS[3], SUPPORT_METRICS[4])
                ):
                    raise ContractError("predictor error metric is negative")
                if any(
                    not 0.0 <= values[metric] <= 1.0
                    for metric in (
                        "decoder_free_rule_assignment",
                        "five_action_successor_assignment",
                        "state_donor_assignment",
                    )
                ):
                    raise ContractError("predictor assignment rate is outside [0,1]")
            elif kind == "privileged_decision":
                value = _metric(row, "accuracy")
                if not 0.0 <= value <= 1.0 or row.get("privileged") is not True:
                    raise ContractError("privileged diagnostic is malformed")
        except ContractError:
            reasons.add("raw confirmation contains malformed or non-finite metrics")
    return sorted(reasons)


def _root_seed_matrix(
    rows: list[dict[str, Any]],
    *,
    root_ids: tuple[str, ...],
    init_seeds: tuple[int, ...],
    include: Callable[[dict[str, Any]], bool],
    metric: str,
    expected_repeats: int,
) -> np.ndarray:
    values: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if include(row):
            values[(str(row["root_id"]), int(row["initialization_seed"]))].append(
                _metric(row, metric)
            )
    expected_keys = {(root, seed) for root in root_ids for seed in init_seeds}
    if set(values) != expected_keys or any(
        len(items) != expected_repeats for items in values.values()
    ):
        raise ContractError("confirmation root-seed repeated-measures block is incomplete")
    return np.asarray(
        [[statistics.fmean(values[(root, seed)]) for seed in init_seeds] for root in root_ids],
        dtype=np.float64,
    )


def _true_next_matrix(
    rows: list[dict[str, Any]],
    *,
    root_ids: tuple[str, ...],
    readout_seeds: tuple[int, ...],
    role: str,
    metric: str = "accuracy",
) -> np.ndarray:
    lookup = {
        (str(row["root_id"]), int(row["readout_seed"])): _metric(row, metric)
        for row in rows
        if row["record_type"] == "true_next_readout" and row["readout_role"] == role
    }
    expected = {(root, seed) for root in root_ids for seed in readout_seeds}
    if set(lookup) != expected:
        raise ContractError("true-next readout root-seed block is incomplete")
    return np.asarray(
        [[lookup[(root, seed)] for seed in readout_seeds] for root in root_ids],
        dtype=np.float64,
    )


def _finite_summary(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ContractError("cannot summarize an empty or non-finite array")
    return {
        "min": float(array.min()),
        "median": float(np.median(array)),
        "max": float(array.max()),
    }


def _write_invalid(
    destination: Path,
    *,
    reasons: list[str],
    deviations: list[str],
) -> dict[str, Any]:
    capsule = {
        "schema": "switchdoor-stage4b-confirmation-capsule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "execution_contract_valid": False,
        "invalid_reasons": reasons,
        "scientific_deviation_count": len(deviations),
        "scientific_deviation_description_sha256": [
            hashlib.sha256(value.encode("utf-8")).hexdigest() for value in deviations
        ],
        "result_state": "INVALID_EXECUTION_CONTRACT",
        "raw_artifacts_remain_server_internal": True,
        "claim_boundary": load_config()["claim_boundary"],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(capsule) + b"\n")
    return capsule


def _classify_result(booleans: dict[str, bool], *, primary_mean_positive: bool) -> str:
    mechanism_positive = bool(booleans["predictor_mechanism_positive"])
    if not booleans["readout_ok"]:
        return "INDETERMINATE_READOUT_BOTTLENECK"
    if booleans["primary_upgrade_confirmed"] and not mechanism_positive:
        return "ACTION_GAIN_WITHOUT_PREDICTOR_MECHANISM"
    if (
        primary_mean_positive
        and mechanism_positive
        and (not booleans["primary_upgrade_confirmed"] or not booleans["stable"])
    ):
        return "UNSTABLE_UPGRADE"
    if mechanism_positive and not booleans["rule_action_positive"]:
        return "PREDICTOR_POSITIVE_BRIDGE_NOT_FIXED"
    if mechanism_positive and (
        not booleans["primary_upgrade_confirmed"] or not booleans["bridge_efficient"]
    ):
        return "PREDICTOR_POSITIVE_BRIDGE_NOT_FIXED"
    if all(
        booleans[key]
        for key in (
            "primary_upgrade_confirmed",
            "stable",
            "predictor_mechanism_positive",
            "rule_action_positive",
            "bridge_efficient",
            "model_outputs_complete",
        )
    ):
        return "QUALIFIED_STABLE_RULE_JEPA_PIPELINE"
    return "VALID_NO_STABLE_UPGRADE"


def score_confirmation(
    raw_path: str | Path,
    output_path: str | Path,
    *,
    artifact_root: str | Path,
    freeze_receipt: str | Path,
    deviations: list[str] | None = None,
) -> dict[str, Any]:
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("refusing to overwrite confirmation capsule")
    if destination.name != "stage4b_confirmation_capsule.json":
        raise ContractError("formal confirmation capsule has the wrong logical filename")
    deviations = [] if deviations is None else list(deviations)
    reasons = []
    try:
        require_confirmation_dataset(artifact_root)
        freeze = validate_confirmation_freeze(freeze_receipt, artifact_root=artifact_root)
        rows = read_jsonl(raw_path)
        execution = read_json(
            artifact_paths(artifact_root)["audits"] / "confirmation_execution.json"
        )
    except (ContractError, UpstreamContractError, KeyError, TypeError, ValueError):
        return _write_invalid(
            destination,
            reasons=["confirmation data, freeze, raw file or execution receipt is invalid"],
            deviations=deviations,
        )
    expected_counts = {
        "true_next_readout": 12 * 256,
        "predictor_support": 64 * 256,
        "privileged_decision": 64 * 256,
        "pipeline_action": 64 * 12 * 256,
    }
    observed = Counter(str(row.get("record_type")) for row in rows)
    if dict(observed) != expected_counts:
        reasons.append("raw confirmation fixed record counts changed")
    if len({_record_key(row) for row in rows}) != len(rows):
        reasons.append("raw confirmation contains duplicate registered keys")
    if set(observed) != set(RECORD_TYPES):
        reasons.append("raw confirmation contains an unknown record type")
    if (
        execution.get("schema") != "switchdoor-stage4b-confirmation-execution-v1"
        or execution.get("protocol_id") != load_config()["protocol_id"]
        or execution.get("scientific_config_sha256") != scientific_config_sha256()
        or execution.get("raw_sha256") != file_sha256(raw_path)
        or execution.get("freeze_receipt_sha256") != file_sha256(freeze_receipt)
        or execution.get("record_counts") != expected_counts
        or execution.get("fresh_roots") != 256
        or execution.get("decision_cells_per_root") != 8
    ):
        reasons.append("raw confirmation is not bound to its execution receipt")
    root_ids = tuple(
        sorted(
            str(row["root_id"])
            for row in read_jsonl(artifact_paths(artifact_root)["roots"] / "confirmation.jsonl")
        )
    )
    observed_roots = {str(row.get("root_id")) for row in rows}
    if len(root_ids) != 256 or observed_roots != set(root_ids):
        reasons.append("raw confirmation root roster changed")
    reasons.extend(_raw_record_reasons(rows, freeze=freeze, root_ids=root_ids))
    if deviations:
        reasons.append("one or more scientific protocol deviations were recorded")
    if reasons:
        return _write_invalid(destination, reasons=reasons, deviations=deviations)

    training = load_config()["training"]
    init_seeds = tuple(int(value) for value in training["confirmation_initialization_seeds"])
    readout_seeds = tuple(int(value) for value in training["confirmation_readout_seeds"])
    bootstrap = load_config()["confirmation"]["bootstrap"]
    bootstrap_kwargs = {
        "draws": int(bootstrap["draws"]),
        "confidence_level": float(bootstrap["confidence_level"]),
    }
    pipeline = [row for row in rows if row["record_type"] == "pipeline_action"]

    def pipeline_matrix(
        predictor_role: str,
        readout_role: str,
        arm_id: str,
        *,
        order_seed: int | None = None,
        readout_seed: int | None = None,
        metric: str = "accuracy",
    ) -> np.ndarray:
        return _root_seed_matrix(
            pipeline,
            root_ids=root_ids,
            init_seeds=init_seeds,
            include=lambda row: (
                row["predictor_role"] == predictor_role
                and row["readout_role"] == readout_role
                and row["arm_id"] == arm_id
                and (order_seed is None or int(row["order_seed"]) == order_seed)
                and (readout_seed is None or int(row["readout_seed"]) == readout_seed)
            ),
            metric=metric,
            expected_repeats=(2 if order_seed is None else 1) * (6 if readout_seed is None else 1),
        )

    selected_oracle = pipeline_matrix("selected", "selected", "oracle_rule_jepa")
    selected_blind = pipeline_matrix("selected", "selected", "rule_blind_jepa")
    reference_oracle = pipeline_matrix("reference", "reference", "oracle_rule_jepa")
    reference_blind = pipeline_matrix("reference", "reference", "rule_blind_jepa")
    selected_rule_effect = selected_oracle - selected_blind
    reference_rule_effect = reference_oracle - reference_blind
    primary_matrix = selected_rule_effect - reference_rule_effect
    primary = crossed_bootstrap(
        primary_matrix,
        seed=int(bootstrap["seed"]),
        **bootstrap_kwargs,
    )
    selected_rule = crossed_bootstrap(
        selected_rule_effect,
        seed=int(bootstrap["seed"]) + 11,
        **bootstrap_kwargs,
    )
    per_init_primary = primary_matrix.mean(axis=0)
    positive_seed_count = int((per_init_primary > 0).sum())
    order_seeds = tuple(int(value) for value in training["confirmation_order_seeds"])
    per_order_primary = np.asarray(
        [
            (
                pipeline_matrix("selected", "selected", "oracle_rule_jepa", order_seed=seed)
                - pipeline_matrix("selected", "selected", "rule_blind_jepa", order_seed=seed)
                - pipeline_matrix("reference", "reference", "oracle_rule_jepa", order_seed=seed)
                + pipeline_matrix("reference", "reference", "rule_blind_jepa", order_seed=seed)
            ).mean()
            for seed in order_seeds
        ],
        dtype=np.float64,
    )
    per_readout_primary = np.asarray(
        [
            (
                pipeline_matrix("selected", "selected", "oracle_rule_jepa", readout_seed=seed)
                - pipeline_matrix("selected", "selected", "rule_blind_jepa", readout_seed=seed)
                - pipeline_matrix("reference", "reference", "oracle_rule_jepa", readout_seed=seed)
                + pipeline_matrix("reference", "reference", "rule_blind_jepa", readout_seed=seed)
            ).mean()
            for seed in readout_seeds
        ],
        dtype=np.float64,
    )
    positive_order_count = int((per_order_primary > 0).sum())
    positive_readout_count = int((per_readout_primary > 0).sum())

    true_rows = [row for row in rows if row["record_type"] == "true_next_readout"]
    selected_ceiling = _true_next_matrix(
        true_rows,
        root_ids=root_ids,
        readout_seeds=readout_seeds,
        role="selected",
    )
    reference_ceiling = _true_next_matrix(
        true_rows,
        root_ids=root_ids,
        readout_seeds=readout_seeds,
        role="reference",
    )
    ceiling_per_seed = selected_ceiling.mean(axis=0)
    thresholds = load_config()["confirmation"]["qualification_rules_not_execution_gates"]
    passing_ceiling_seeds = int(
        (ceiling_per_seed >= float(thresholds["readout_seed_accuracy_gte"])).sum()
    )
    ceiling_mean = float(selected_ceiling.mean())
    selected_oracle_mean = float(selected_oracle.mean())
    selected_blind_mean = float(selected_blind.mean())
    bridge_fraction = selected_oracle_mean / ceiling_mean if ceiling_mean > 0 else 0.0

    support = [row for row in rows if row["record_type"] == "predictor_support"]

    def support_matrix(arm_id: str, metric: str) -> np.ndarray:
        return _root_seed_matrix(
            support,
            root_ids=root_ids,
            init_seeds=init_seeds,
            include=lambda row: row["predictor_role"] == "selected" and row["arm_id"] == arm_id,
            metric=metric,
            expected_repeats=2,
        )

    oracle_absolute = support_matrix("oracle_rule_jepa", "informative_absolute_nrmse")
    blind_absolute = support_matrix("rule_blind_jepa", "informative_absolute_nrmse")
    nrmse_gain = crossed_bootstrap(
        blind_absolute - oracle_absolute,
        seed=int(bootstrap["seed"]) + 23,
        **bootstrap_kwargs,
    )
    oracle_delta = support_matrix("oracle_rule_jepa", "informative_rule_delta_nrmse")
    blind_delta = support_matrix("rule_blind_jepa", "informative_rule_delta_nrmse")
    delta_nrmse_gain = crossed_bootstrap(
        blind_delta - oracle_delta,
        seed=int(bootstrap["seed"]) + 29,
        **bootstrap_kwargs,
    )
    oracle_assignment = support_matrix("oracle_rule_jepa", "decoder_free_rule_assignment")
    blind_assignment = support_matrix("rule_blind_jepa", "decoder_free_rule_assignment")
    assignment_gain = crossed_bootstrap(
        oracle_assignment - blind_assignment,
        seed=int(bootstrap["seed"]) + 37,
        **bootstrap_kwargs,
    )
    oracle_neutral = support_matrix("oracle_rule_jepa", "neutral_absolute_nrmse")
    blind_neutral = support_matrix("rule_blind_jepa", "neutral_absolute_nrmse")
    neutral_ratio = float(oracle_neutral.mean() / max(blind_neutral.mean(), 1e-12))
    state_assignment = float(support_matrix("oracle_rule_jepa", "state_donor_assignment").mean())
    action_assignment = float(
        support_matrix("oracle_rule_jepa", "five_action_successor_assignment").mean()
    )

    privileged = [row for row in rows if row["record_type"] == "privileged_decision"]
    privileged_selected_oracle = _root_seed_matrix(
        privileged,
        root_ids=root_ids,
        init_seeds=init_seeds,
        include=lambda row: (
            row["predictor_role"] == "selected" and row["arm_id"] == "oracle_rule_jepa"
        ),
        metric="accuracy",
        expected_repeats=2,
    )

    # Registered decomposition of readout and interface effects.
    selected_predictor_v0 = pipeline_matrix("selected", "reference", "oracle_rule_jepa")
    selected_blind_v0 = pipeline_matrix("selected", "reference", "rule_blind_jepa")
    reference_predictor_vstar = pipeline_matrix("reference", "selected", "oracle_rule_jepa")
    reference_blind_vstar = pipeline_matrix("reference", "selected", "rule_blind_jepa")
    readout_effect_true = float(selected_ceiling.mean() - reference_ceiling.mean())
    readout_effect_bridge = float(selected_oracle.mean() - selected_predictor_v0.mean())
    predictor_effect_vstar = float(selected_oracle.mean() - reference_predictor_vstar.mean())
    interface_gap = float(ceiling_mean - selected_oracle_mean)

    model_failures = {
        kind: int(
            sum(
                int(row.get("model_output_failures", 0))
                for row in rows
                if row["record_type"] == kind
            )
        )
        for kind in RECORD_TYPES
    }
    model_outputs_complete = sum(model_failures.values()) == 0

    booleans = {
        "readout_ok": passing_ceiling_seeds >= int(thresholds["minimum_passing_readout_seeds"]),
        "primary_upgrade_confirmed": primary["ci95_lower"]
        > float(thresholds["primary_difference_in_differences_ci95_lower_gt"]),
        "stable_across_initializations": positive_seed_count
        >= int(thresholds["minimum_positive_initialization_seeds"]),
        "stable_across_order_seeds": positive_order_count
        >= int(thresholds["minimum_positive_order_seeds"]),
        "stable_across_readout_seeds": positive_readout_count
        >= int(thresholds["minimum_positive_pipeline_readout_seeds"]),
        "rule_action_positive": selected_rule["ci95_lower"]
        > float(thresholds["selected_oracle_minus_blind_ci95_lower_gt"]),
        "nrmse_positive": nrmse_gain["ci95_lower"]
        > float(thresholds["informative_nrmse_improvement_vs_blind_ci95_lower_gt"]),
        "rule_delta_nrmse_positive": delta_nrmse_gain["ci95_lower"]
        > float(thresholds["informative_rule_delta_nrmse_improvement_vs_blind_ci95_lower_gt"]),
        "assignment_positive": assignment_gain["ci95_lower"]
        > float(thresholds["decoder_free_assignment_delta_ci95_lower_gt"]),
        "neutral_noninferior": neutral_ratio
        <= float(thresholds["neutral_nrmse_relative_noninferiority_max"]),
        "state_noncollapsed": state_assignment > float(thresholds["state_donor_assignment_gt"]),
        "action_noncollapsed": action_assignment
        > float(thresholds["five_action_successor_assignment_gt"]),
        "bridge_efficient": bridge_fraction
        >= float(thresholds["selected_oracle_fraction_of_real_next_ceiling_gte"]),
        "model_outputs_complete": model_outputs_complete,
    }
    booleans["stable"] = all(
        booleans[key]
        for key in (
            "stable_across_initializations",
            "stable_across_order_seeds",
            "stable_across_readout_seeds",
        )
    )
    mechanism_positive = all(
        booleans[key]
        for key in (
            "nrmse_positive",
            "rule_delta_nrmse_positive",
            "assignment_positive",
            "neutral_noninferior",
            "state_noncollapsed",
            "action_noncollapsed",
        )
    )
    booleans["predictor_mechanism_positive"] = mechanism_positive
    result_state = _classify_result(booleans, primary_mean_positive=float(primary["estimate"]) > 0)

    selected_source = freeze["selection_lock"]["selected_pipeline"]
    selected = {
        key: selected_source[key]
        for key in (
            "candidate_id",
            "optimizer_recipe",
            "checkpoint_epoch",
            "weight_mode",
            "predictor_development_eligible",
            "readout_id",
            "readout_checkpoint_epoch",
            "readout_weight_mode",
        )
    }

    def true_action_summary(role: str) -> dict[str, float]:
        return {
            metric: float(
                _true_next_matrix(
                    true_rows,
                    root_ids=root_ids,
                    readout_seeds=readout_seeds,
                    role=role,
                    metric=metric,
                ).mean()
            )
            for metric in ACTION_METRICS
        }

    def predicted_action_summary(readout_role: str, arm_id: str) -> dict[str, float]:
        return {
            metric: float(pipeline_matrix("selected", readout_role, arm_id, metric=metric).mean())
            for metric in ACTION_METRICS
        }

    action_error_breakdown = {
        "T_true_next__V0_reference": true_action_summary("reference"),
        "T_true_next__Vstar_selected": true_action_summary("selected"),
        "O_oracle_predictor__V0_reference": predicted_action_summary(
            "reference", "oracle_rule_jepa"
        ),
        "O_oracle_predictor__Vstar_selected": predicted_action_summary(
            "selected", "oracle_rule_jepa"
        ),
        "B_blind_predictor__V0_reference": predicted_action_summary("reference", "rule_blind_jepa"),
        "B_blind_predictor__Vstar_selected": predicted_action_summary(
            "selected", "rule_blind_jepa"
        ),
    }
    capsule = {
        "schema": "switchdoor-stage4b-confirmation-capsule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "execution_contract_valid": True,
        "identity": {
            "selection_lock_sha256": freeze["selection_lock_sha256"],
            "confirmation_freeze_sha256": file_sha256(freeze_receipt),
            "confirmation_execution_sha256": file_sha256(
                artifact_paths(artifact_root)["audits"] / "confirmation_execution.json"
            ),
        },
        "selected_pipeline": selected,
        "execution": {
            "fresh_l3_roots_expected_observed": [256, len(root_ids)],
            "initialization_seeds_expected_observed": [8, len(init_seeds)],
            "readout_seeds_expected_observed": [6, len(readout_seeds)],
            "record_counts_expected_observed": {
                key: [value, int(observed[key])] for key, value in expected_counts.items()
            },
            "model_output_failures": model_failures,
            "scientific_deviation_count": 0,
        },
        "primary": {
            "estimand": load_config()["confirmation"]["primary_estimand"],
            "selected_oracle_mean_accuracy": selected_oracle_mean,
            "selected_blind_mean_accuracy": selected_blind_mean,
            "reference_oracle_mean_accuracy": float(reference_oracle.mean()),
            "reference_blind_mean_accuracy": float(reference_blind.mean()),
            "difference_in_differences": primary,
            "positive_initialization_seed_count": positive_seed_count,
            "initialization_seed_delta_summary": _finite_summary(per_init_primary),
            "positive_order_seed_count": positive_order_count,
            "order_seed_delta_summary": _finite_summary(per_order_primary),
            "positive_readout_seed_count": positive_readout_count,
            "readout_seed_delta_summary": _finite_summary(per_readout_primary),
        },
        "supports": {
            "selected_oracle_minus_blind": selected_rule,
            "selected_real_next_ceiling_mean_accuracy": ceiling_mean,
            "passing_readout_seed_count": passing_ceiling_seeds,
            "selected_oracle_fraction_of_ceiling": bridge_fraction,
            "informative_nrmse_gain_vs_blind": nrmse_gain,
            "informative_rule_delta_nrmse_gain_vs_blind": delta_nrmse_gain,
            "decoder_free_assignment_gain_vs_blind": assignment_gain,
            "neutral_nrmse_ratio_vs_blind": neutral_ratio,
            "state_donor_assignment": state_assignment,
            "five_action_successor_assignment": action_assignment,
            "nearest_true_successor_privileged_accuracy": float(privileged_selected_oracle.mean()),
            "decomposition": {
                "true_next_selected_minus_v0_readout": readout_effect_true,
                "selected_predictor_selected_minus_v0_readout": readout_effect_bridge,
                "selected_blind_selected_minus_v0_readout": float(
                    selected_blind.mean() - selected_blind_v0.mean()
                ),
                "selected_minus_reference_predictor_under_selected_readout": predictor_effect_vstar,
                "selected_blind_minus_reference_blind_under_selected_readout": float(
                    selected_blind.mean() - reference_blind_vstar.mean()
                ),
                "true_next_minus_selected_oracle_interface_gap": interface_gap,
                "true_next_minus_selected_blind_interface_gap": float(
                    ceiling_mean - selected_blind_mean
                ),
            },
        },
        "action_error_breakdown": action_error_breakdown,
        "qualification": {
            "rules": booleans,
            "rules_are_not_execution_gates": True,
            "all_pass": result_state == "QUALIFIED_STABLE_RULE_JEPA_PIPELINE",
        },
        "result_state": result_state,
        "raw_artifacts_remain_server_internal": True,
        "receiving_side_independent_raw_replay": False,
        "claim_boundary": load_config()["claim_boundary"],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(capsule) + b"\n")
    return capsule


__all__ = ["crossed_bootstrap", "score_confirmation"]
