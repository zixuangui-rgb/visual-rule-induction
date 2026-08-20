"""Fixed-panel scorers and the preregistered R1D result state machine.

The functions in this module are deliberately tensor-free.  Evaluation first
emits complete per-direction and per-neutral-unit evidence; this module then
checks the fixed denominator and applies the exact final-checkpoint gates.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .config import (
    ADAPTER_SEEDS,
    LINEAGE_SEEDS,
    MINIMUM_ROBUST_SEEDS_PER_LINEAGE,
    PANEL_SIZES,
    RANK_TIE_EPSILON,
    RESULT_STATES,
)
from .contracts import DiagnosticContractError
from .training import ALGORITHMIC_FAILURE, COMPLETE, DiagnosticRun

FACTORS = ("mapping", "response")
DIRECTIONS = ("forward", "reverse")
ALLOWED_PREDICTION_FAILURES = frozenset({"model_failure", "nonfinite", "illegal_output", "timeout"})


def _finite_number(value: Any, *, label: str, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiagnosticContractError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        qualifier = "finite non-negative" if nonnegative else "finite"
        raise DiagnosticContractError(f"{label} must be {qualifier}")
    return result


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DiagnosticContractError(f"{label} must be a non-negative integer")
    return value


def directional_rank_pass(
    distance_target: Any,
    distance_counterfactual: Any,
    *,
    rank_tie_epsilon: float = RANK_TIE_EPSILON,
) -> bool:
    """Apply the parent R1 strict latent-rank rule to one direction."""

    epsilon = _finite_number(
        rank_tie_epsilon,
        label="rank_tie_epsilon",
        nonnegative=True,
    )
    target = _finite_number(distance_target, label="distance_target", nonnegative=True)
    counterfactual = _finite_number(
        distance_counterfactual,
        label="distance_counterfactual",
        nonnegative=True,
    )
    return target + epsilon < counterfactual


def _prediction_status_pass(row: Mapping[str, Any], *, label: str) -> bool:
    status = row.get("status")
    if status == "ok":
        return True
    if status not in ALLOWED_PREDICTION_FAILURES:
        raise DiagnosticContractError(f"{label} has unsupported status: {status}")
    return False


def _strict_profile(
    rows: Sequence[Mapping[str, Any]],
    *,
    rank_tie_epsilon: float,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if not rows:
        raise DiagnosticContractError("complete run lacks strict directional evidence")
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    enriched: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for source in rows:
        factor = source.get("factor")
        pair_id = source.get("pair_id")
        direction = source.get("direction")
        if factor not in FACTORS:
            raise DiagnosticContractError(f"unexpected strict factor: {factor}")
        if not isinstance(pair_id, str) or not pair_id:
            raise DiagnosticContractError("strict row lacks pair_id")
        if direction not in DIRECTIONS:
            raise DiagnosticContractError(f"unexpected strict direction: {direction}")
        identity = (str(factor), pair_id, str(direction))
        if identity in seen:
            raise DiagnosticContractError(f"duplicate strict direction: {identity}")
        seen.add(identity)
        status_ok = _prediction_status_pass(source, label=f"strict {identity}")
        if status_ok:
            passed = directional_rank_pass(
                source.get("distance_target"),
                source.get("distance_counterfactual"),
                rank_tie_epsilon=rank_tie_epsilon,
            )
        else:
            if (
                source.get("distance_target") is not None
                or source.get("distance_counterfactual") is not None
            ):
                raise DiagnosticContractError(
                    "failed strict direction must not expose latent distances"
                )
            passed = False
        row = dict(source)
        row["direction_pass"] = passed
        enriched.append(row)
        grouped[(str(factor), pair_id)][str(direction)] = row

    pair_rows: list[dict[str, Any]] = []
    by_factor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (factor, pair_id), directional in sorted(grouped.items()):
        if set(directional) != set(DIRECTIONS):
            raise DiagnosticContractError(
                f"strict pair lacks both registered directions: {(factor, pair_id)}"
            )
        identity_fields = ("root_id", "stratum_id", "context_id")
        identity = {
            field: {str(row.get(field)) for row in directional.values()}
            for field in identity_fields
        }
        if any(len(values) != 1 or values == {"None"} for values in identity.values()):
            raise DiagnosticContractError("strict pair directions disagree on root/context")
        directions = [bool(directional[name]["direction_pass"]) for name in DIRECTIONS]
        pair = {
            **{field: next(iter(identity[field])) for field in identity_fields},
            "factor": factor,
            "pair_id": pair_id,
            "direction_pass_count": sum(directions),
            "S_pair": sum(directions) / 2.0,
            "J_pair": all(directions),
        }
        pair_rows.append(pair)
        by_factor[factor].append(pair)
    if set(by_factor) != set(FACTORS) or any(not by_factor[factor] for factor in FACTORS):
        raise DiagnosticContractError("strict evidence lacks both registered factors")

    profile: dict[str, dict[str, Any]] = {}
    for factor in FACTORS:
        pairs = by_factor[factor]
        directional_passes = sum(int(row["direction_pass_count"]) for row in pairs)
        passed_pairs = sum(bool(row["J_pair"]) for row in pairs)
        profile[factor] = {
            "pair_count": len(pairs),
            "direction_count": 2 * len(pairs),
            "direction_pass_count": directional_passes,
            "pair_pass_count": passed_pairs,
            "mean_S": directional_passes / (2.0 * len(pairs)),
            "mean_J": passed_pairs / len(pairs),
            "factor_fit": passed_pairs == len(pairs),
        }
    return profile, pair_rows


def _neutral_profile(
    pair_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]],
    *,
    tau: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    tolerance = _finite_number(tau, label="parent neutral tau", nonnegative=True)
    if not pair_rows or not base_rows:
        raise DiagnosticContractError("complete run lacks neutral pair/base evidence")

    seen_pairs: set[tuple[str, str]] = set()
    enriched_pairs: list[dict[str, Any]] = []
    for source in pair_rows:
        factor = source.get("factor")
        pair_id = source.get("pair_id")
        if factor not in FACTORS or not isinstance(pair_id, str) or not pair_id:
            raise DiagnosticContractError("neutral pair identity is invalid")
        identity = (str(factor), pair_id)
        if identity in seen_pairs:
            raise DiagnosticContractError(f"duplicate neutral pair: {identity}")
        seen_pairs.add(identity)
        status_ok = _prediction_status_pass(source, label=f"neutral pair {identity}")
        if status_ok:
            distance = _finite_number(
                source.get("raw_float32_mse"),
                label="neutral pair raw_float32_mse",
                nonnegative=True,
            )
            passed = distance <= tolerance
        else:
            if source.get("raw_float32_mse") is not None:
                raise DiagnosticContractError("failed neutral pair must not expose a distance")
            passed = False
        row = dict(source)
        row["pair_fit"] = passed
        enriched_pairs.append(row)
    if {factor for factor, _pair_id in seen_pairs} != set(FACTORS):
        raise DiagnosticContractError("neutral pair evidence lacks both rule factors")

    seen_base: set[str] = set()
    enriched_base: list[dict[str, Any]] = []
    for source in base_rows:
        row_id = source.get("row_id")
        if not isinstance(row_id, str) or not row_id or row_id in seen_base:
            raise DiagnosticContractError("neutral base row identity is missing or repeated")
        seen_base.add(row_id)
        status_ok = _prediction_status_pass(source, label=f"neutral base {row_id}")
        if status_ok:
            rule_error = _finite_number(
                source.get("rule_error"),
                label="neutral rule_error",
                nonnegative=True,
            )
            null_error = _finite_number(
                source.get("null_error"),
                label="neutral null_error",
                nonnegative=True,
            )
            passed = rule_error <= null_error + tolerance
        else:
            if source.get("rule_error") is not None or source.get("null_error") is not None:
                raise DiagnosticContractError("failed neutral base row must not expose distances")
            passed = False
        row = dict(source)
        row["base_fit"] = passed
        enriched_base.append(row)

    pair_passes = sum(bool(row["pair_fit"]) for row in enriched_pairs)
    base_passes = sum(bool(row["base_fit"]) for row in enriched_base)
    profile = {
        "tau": tolerance,
        "pair_count": len(enriched_pairs),
        "pair_pass_count": pair_passes,
        "pair_fit": pair_passes == len(enriched_pairs),
        "base_row_count": len(enriched_base),
        "base_pass_count": base_passes,
        "base_fit": base_passes == len(enriched_base),
    }
    return profile, enriched_pairs, enriched_base


def score_fixed_checkpoint(
    *,
    run: DiagnosticRun | Mapping[str, Any],
    training_status: str,
    strict_direction_rows: Sequence[Mapping[str, Any]] = (),
    neutral_pair_rows: Sequence[Mapping[str, Any]] = (),
    neutral_base_rows: Sequence[Mapping[str, Any]] = (),
    parent_tau: float,
    rank_tie_epsilon: float = RANK_TIE_EPSILON,
    effect_readout: Mapping[str, Any] | None = None,
    update: int = 2048,
    decision_checkpoint: bool = True,
) -> dict[str, Any]:
    """Score one fixed checkpoint without allowing effect decoding into the gate."""

    if isinstance(run, DiagnosticRun):
        run_payload = {
            "panel_size": run.panel_size,
            "lineage_seed": run.lineage_seed,
            "adapter_seed": run.adapter_seed,
        }
        run_id = run.run_id
    elif isinstance(run, Mapping):
        try:
            normalized = DiagnosticRun(
                int(run["panel_size"]),
                int(run["lineage_seed"]),
                int(run["adapter_seed"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DiagnosticContractError("run identity is invalid") from exc
        run_payload = {
            "panel_size": normalized.panel_size,
            "lineage_seed": normalized.lineage_seed,
            "adapter_seed": normalized.adapter_seed,
        }
        run_id = normalized.run_id
    else:
        raise DiagnosticContractError("run identity is invalid")
    if update not in {0, 128, 512, 1024, 2048}:
        raise DiagnosticContractError("checkpoint update is not a registered milestone")
    if decision_checkpoint != (update == 2048):
        raise DiagnosticContractError("decision_checkpoint flag/update disagree")
    decoder = (
        {"status": "unavailable", "enters_run_pass": False}
        if effect_readout is None
        else {**dict(effect_readout), "enters_run_pass": False}
    )

    if training_status == ALGORITHMIC_FAILURE:
        if strict_direction_rows or neutral_pair_rows or neutral_base_rows:
            raise DiagnosticContractError(
                "algorithmic training failure must not expose a partially scored Adapter"
            )
        return {
            "schema_version": 1,
            "run": run_payload,
            "run_id": run_id,
            "update": update,
            "decision_checkpoint": decision_checkpoint,
            "training_status": training_status,
            "evaluation_status": "not_scored_algorithmic_training_failure",
            "valid": True,
            "factor_profile": {
                factor: {
                    "pair_count": 0,
                    "direction_count": 0,
                    "direction_pass_count": 0,
                    "pair_pass_count": 0,
                    "mean_S": 0.0,
                    "mean_J": 0.0,
                    "factor_fit": False,
                }
                for factor in FACTORS
            },
            "neutral_profile": {
                "tau": _finite_number(
                    parent_tau,
                    label="parent neutral tau",
                    nonnegative=True,
                ),
                "pair_count": 0,
                "pair_pass_count": 0,
                "pair_fit": False,
                "base_row_count": 0,
                "base_pass_count": 0,
                "base_fit": False,
            },
            "strict_pair_rows": [],
            "neutral_pair_rows": [],
            "neutral_base_rows": [],
            "effect_readout": decoder,
            "run_pass": False,
        }
    if training_status != COMPLETE:
        raise DiagnosticContractError(f"unsupported training status: {training_status}")

    factor_profile, strict_pairs = _strict_profile(
        strict_direction_rows,
        rank_tie_epsilon=rank_tie_epsilon,
    )
    neutral_profile, neutral_pairs, neutral_bases = _neutral_profile(
        neutral_pair_rows,
        neutral_base_rows,
        tau=parent_tau,
    )
    run_pass = (
        factor_profile["mapping"]["factor_fit"]
        and factor_profile["response"]["factor_fit"]
        and neutral_profile["pair_fit"]
        and neutral_profile["base_fit"]
    )
    return {
        "schema_version": 1,
        "run": run_payload,
        "run_id": run_id,
        "update": update,
        "decision_checkpoint": decision_checkpoint,
        "training_status": training_status,
        "evaluation_status": "complete",
        "valid": True,
        "factor_profile": factor_profile,
        "neutral_profile": neutral_profile,
        "strict_pair_rows": strict_pairs,
        "neutral_pair_rows": neutral_pairs,
        "neutral_base_rows": neutral_bases,
        "effect_readout": decoder,
        "run_pass": bool(run_pass),
    }


def _run_identity(summary: Mapping[str, Any]) -> DiagnosticRun:
    run = summary.get("run")
    if not isinstance(run, Mapping):
        raise DiagnosticContractError("run summary lacks its run identity")
    try:
        result = DiagnosticRun(
            int(run["panel_size"]),
            int(run["lineage_seed"]),
            int(run["adapter_seed"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DiagnosticContractError("run summary identity is invalid") from exc
    if summary.get("run_id") != result.run_id:
        raise DiagnosticContractError("run summary ID differs")
    return result


def select_result_state(
    *,
    valid: bool,
    contradictory_collision_count: int,
    algorithmic_failure_count: int,
    robust_16: bool,
    robust_32: bool,
    any_run_pass: bool,
    any_factor_fit: bool,
) -> str:
    """Apply the exact config priority order, independent of report layout."""

    contradictions = _nonnegative_int(
        contradictory_collision_count,
        label="contradictory_collision_count",
    )
    failures = _nonnegative_int(
        algorithmic_failure_count,
        label="algorithmic_failure_count",
    )
    if not valid:
        state = "invalid"
    elif contradictions > 0:
        state = "exact_public_input_target_collision"
    elif failures > 0:
        state = "diagnostic_algorithmic_training_failure"
    elif robust_16 and robust_32:
        state = "robust_32_root_memorization"
    elif robust_16 and not robust_32:
        state = "capacity_or_optimization_scaling_limit"
    elif robust_32 and not robust_16:
        state = "nonmonotonic_training_instability"
    elif any_run_pass or any_factor_fit:
        state = "partial_seed_lineage_or_factor_fit"
    else:
        state = "no_16_root_task_fit"
    if state not in RESULT_STATES:
        raise DiagnosticContractError("state machine emitted an unregistered state")
    return state


def _tier_profile(
    summaries: Sequence[tuple[DiagnosticRun, Mapping[str, Any]]],
    *,
    panel_size: int,
) -> dict[str, Any]:
    selected = [(run, summary) for run, summary in summaries if run.panel_size == panel_size]
    by_lineage: dict[str, dict[str, Any]] = {}
    for lineage in LINEAGE_SEEDS:
        rows = [summary for run, summary in selected if run.lineage_seed == lineage]
        if len(rows) != len(ADAPTER_SEEDS):
            raise DiagnosticContractError("tier/lineage seed denominator differs")
        run_pass_count = sum(summary.get("run_pass") is True for summary in rows)
        factor_counts = {
            factor: sum(
                isinstance(summary.get("factor_profile"), Mapping)
                and isinstance(summary["factor_profile"].get(factor), Mapping)
                and summary["factor_profile"][factor].get("factor_fit") is True
                for summary in rows
            )
            for factor in FACTORS
        }
        by_lineage[str(lineage)] = {
            "registered_seed_count": len(ADAPTER_SEEDS),
            "run_pass_seed_count": run_pass_count,
            "run_robust": run_pass_count >= MINIMUM_ROBUST_SEEDS_PER_LINEAGE,
            "factor_fit_seed_count": factor_counts,
            "factor_robust": {
                factor: count >= MINIMUM_ROBUST_SEEDS_PER_LINEAGE
                for factor, count in factor_counts.items()
            },
        }
    robust = all(row["run_robust"] for row in by_lineage.values())
    factor_robust = {
        factor: all(row["factor_robust"][factor] for row in by_lineage.values())
        for factor in FACTORS
    }
    return {
        "panel_size": panel_size,
        "registered_run_count": len(selected),
        "lineages": by_lineage,
        "robust_fit": robust,
        "factor_robust_fit": factor_robust,
        "any_run_pass": any(summary.get("run_pass") is True for _run, summary in selected),
        "any_factor_fit": any(
            isinstance(summary.get("factor_profile"), Mapping)
            and any(
                isinstance(summary["factor_profile"].get(factor), Mapping)
                and summary["factor_profile"][factor].get("factor_fit") is True
                for factor in FACTORS
            )
            for _run, summary in selected
        ),
    }


def aggregate_diagnostic_runs(
    run_summaries: Sequence[Mapping[str, Any]],
    *,
    exact_collision_report: Mapping[str, Any],
    additional_validity: bool = True,
) -> dict[str, Any]:
    """Aggregate the complete 30-job denominator without resampling repeats."""

    expected = {
        DiagnosticRun(panel_size, lineage, seed).run_id
        for panel_size in PANEL_SIZES
        for lineage in LINEAGE_SEEDS
        for seed in ADAPTER_SEEDS
    }
    reasons: list[str] = []
    indexed: dict[str, tuple[DiagnosticRun, Mapping[str, Any]]] = {}
    for summary in run_summaries:
        try:
            run = _run_identity(summary)
        except DiagnosticContractError as exc:
            reasons.append(str(exc))
            continue
        if run.run_id in indexed:
            reasons.append(f"duplicate run summary: {run.run_id}")
            continue
        indexed[run.run_id] = (run, summary)
    missing = sorted(expected - set(indexed))
    extra = sorted(set(indexed) - expected)
    if missing:
        reasons.append(f"missing registered run summaries: {missing}")
    if extra:
        reasons.append(f"unexpected run summaries: {extra}")
    for run_id, (_run, summary) in indexed.items():
        if summary.get("update") != 2048 or summary.get("decision_checkpoint") is not True:
            reasons.append(f"run is not its registered fixed-final checkpoint: {run_id}")
        if summary.get("valid") is not True:
            reasons.append(f"run evaluation is invalid: {run_id}")

    contradictions = exact_collision_report.get("contradictory_collision_groups")
    collision_valid = (
        exact_collision_report.get("audit")
        == "complete_train_real_tensor_exact_public_input_collision"
        and exact_collision_report.get("source_split") == "train"
        and exact_collision_report.get("root_count") == 4096
        and exact_collision_report.get("rows_per_root") == 32
        and exact_collision_report.get("observations") == 4096 * 32 * len(LINEAGE_SEEDS)
        and isinstance(contradictions, int)
        and not isinstance(contradictions, bool)
        and contradictions >= 0
        and isinstance(exact_collision_report.get("hard_gate"), Mapping)
        and exact_collision_report["hard_gate"].get("pass") is (contradictions == 0)
    )
    if not collision_valid:
        reasons.append("exact collision report denominator or hard gate is invalid")
        contradictions = 0
    if not additional_validity:
        reasons.append("an additional registered validity check failed")

    complete_grid = [indexed[run_id] for run_id in sorted(expected) if run_id in indexed]
    tier_profiles: dict[str, Any] = {}
    if len(complete_grid) == len(expected):
        try:
            tier_profiles = {
                str(panel_size): _tier_profile(complete_grid, panel_size=panel_size)
                for panel_size in PANEL_SIZES
            }
        except DiagnosticContractError as exc:
            reasons.append(str(exc))

    failures = sorted(
        run_id
        for run_id, (_run, summary) in indexed.items()
        if summary.get("training_status") == ALGORITHMIC_FAILURE
    )
    unsupported_status = sorted(
        run_id
        for run_id, (_run, summary) in indexed.items()
        if summary.get("training_status") not in {COMPLETE, ALGORITHMIC_FAILURE}
    )
    if unsupported_status:
        reasons.append(f"unsupported training outcomes: {unsupported_status}")

    valid = not reasons and len(tier_profiles) == len(PANEL_SIZES)
    robust_16 = valid and bool(tier_profiles["16"]["robust_fit"])
    robust_32 = valid and bool(tier_profiles["32"]["robust_fit"])
    any_run_pass = valid and any(
        bool(tier_profiles[str(size)]["any_run_pass"]) for size in PANEL_SIZES
    )
    any_factor_fit = valid and any(
        bool(tier_profiles[str(size)]["any_factor_fit"]) for size in PANEL_SIZES
    )
    state = select_result_state(
        valid=valid,
        contradictory_collision_count=int(contradictions),
        algorithmic_failure_count=len(failures),
        robust_16=robust_16,
        robust_32=robust_32,
        any_run_pass=any_run_pass,
        any_factor_fit=any_factor_fit,
    )
    return {
        "schema_version": 1,
        "registered_run_count": len(expected),
        "observed_unique_run_count": len(indexed),
        "valid": valid,
        "validity_failures": reasons,
        "missing_run_ids": missing,
        "unexpected_run_ids": extra,
        "algorithmic_failure_count": len(failures),
        "algorithmic_failure_run_ids": failures,
        "exact_contradictory_collision_count": int(contradictions),
        "tier_profiles": tier_profiles,
        "bootstrap_or_confidence_interval": "none",
        "technical_repeats_increase_root_sample_size": False,
        "result_state": state,
    }


def aggregate_diagnostic(
    evaluation_report: Mapping[str, Any],
    *,
    exact_collision_report: Mapping[str, Any],
    additional_validity: bool = True,
) -> dict[str, Any]:
    """Build the two-axis final report consumed by the server CLI."""

    summaries = evaluation_report.get("run_summaries")
    evaluation_valid = (
        evaluation_report.get("status") == "complete"
        and evaluation_report.get("registered_run_count") == 30
        and evaluation_report.get("evaluated_run_count") == 30
        and isinstance(summaries, list)
        and len(summaries) == 30
        and evaluation_report.get("effect_readout_enters_latent_pass") is False
    )
    if not isinstance(summaries, list):
        summaries = []
    aggregation = aggregate_diagnostic_runs(
        summaries,
        exact_collision_report=exact_collision_report,
        additional_validity=additional_validity and evaluation_valid,
    )
    return {
        "schema_version": 1,
        "status": "complete" if aggregation["valid"] else "invalid",
        "result_state": aggregation["result_state"],
        "collision_axis": {
            "audit": exact_collision_report.get("audit"),
            "root_count": exact_collision_report.get("root_count"),
            "observations": exact_collision_report.get("observations"),
            "contradictory_collision_groups": exact_collision_report.get(
                "contradictory_collision_groups"
            ),
            "same_target_repeat_groups": exact_collision_report.get("same_target_repeat_groups"),
            "hard_gate": exact_collision_report.get("hard_gate"),
        },
        "overfit_axis": aggregation,
        "claim_boundary": {
            "train_only_failure_localization": True,
            "requalifies_parent_r1": False,
            "fresh_root_generalization_measured": False,
            "public_state_sufficiency_proved": False,
            "history_uniquely_selected": False,
            "decoder_or_reader_qualified": False,
        },
    }


def attach_milestone_trajectory(
    final_summary: Mapping[str, Any],
    milestone_summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Attach fixed milestone pass states and flag transient final failures."""

    if final_summary.get("update") != 2048 or final_summary.get("decision_checkpoint") is not True:
        raise DiagnosticContractError("final summary is not the fixed decision checkpoint")
    final_run_id = final_summary.get("run_id")
    by_update: dict[int, Mapping[str, Any]] = {}
    for summary in milestone_summaries:
        update = summary.get("update")
        if summary.get("run_id") != final_run_id:
            raise DiagnosticContractError("milestone summaries cross run identities")
        if update not in {0, 128, 512, 1024, 2048} or update in by_update:
            raise DiagnosticContractError("milestone summary grid is invalid")
        by_update[int(update)] = summary
    expected = {0, 128, 512, 1024, 2048}
    if set(by_update) != expected:
        raise DiagnosticContractError("milestone summary grid is incomplete")
    if by_update[2048].get("run_pass") != final_summary.get("run_pass"):
        raise DiagnosticContractError("final and milestone-2048 decisions differ")
    transient = final_summary.get("run_pass") is False and any(
        by_update[update].get("run_pass") is True for update in (0, 128, 512, 1024)
    )
    result = dict(final_summary)
    result["milestone_pass_states"] = [
        {
            "update": update,
            "run_pass": bool(by_update[update].get("run_pass")),
            "mapping_factor_fit": bool(
                by_update[update].get("factor_profile", {}).get("mapping", {}).get("factor_fit")
            ),
            "response_factor_fit": bool(
                by_update[update].get("factor_profile", {}).get("response", {}).get("factor_fit")
            ),
            "neutral_pair_fit": bool(by_update[update].get("neutral_profile", {}).get("pair_fit")),
            "neutral_base_fit": bool(by_update[update].get("neutral_profile", {}).get("base_fit")),
        }
        for update in sorted(by_update)
    ]
    result["transient_fit"] = transient
    return result
