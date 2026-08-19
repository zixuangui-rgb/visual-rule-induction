from __future__ import annotations

import copy
import math

import pytest
import torch

from switchdoor_r1.bootstrap import stratified_paired_bootstrap
from switchdoor_r1.contracts import ContractError
from switchdoor_r1.evaluation import _neutral_raw_rows
from switchdoor_r1.projection import (
    FUNCTIONAL_CONDITIONS,
    qualify_functional,
    reduce_functional_rows,
    score_functional_table,
)
from switchdoor_r1.scoring import (
    CONTROL_ARMS,
    FACTORS,
    FORMAL_ARMS,
    merge_root_tables,
    qualify_dynamics,
    qualify_effect_readout,
    reduce_neutral_rows,
    reduce_strict_rows,
)

ROOTS = {"r0": "s0", "r1": "s1"}
LINEAGES = ["l0"]
SEEDS = [11]
PAIRS = {"mapping": ["m0"], "response": ["p0"]}
ROOT_PAIRS = {root_id: PAIRS for root_id in ROOTS}
MAPPING_FLIPS = {"C0": "C2", "C1": "C3", "C2": "C0", "C3": "C1"}
RESPONSE_FLIPS = {"C0": "C1", "C1": "C0", "C2": "C3", "C3": "C2"}


def _neutral_pair_id(root_id: str, context_id: str, factor: str, rule_id: str) -> str:
    flips = MAPPING_FLIPS if factor == "mapping" else RESPONSE_FLIPS
    endpoints = sorted((rule_id, flips[rule_id]))
    return f"{root_id}|{context_id}|{factor}|{endpoints[0]}-{endpoints[1]}"


def _strict_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for root_index, (root_id, stratum) in enumerate(ROOTS.items()):
        for factor in FACTORS:
            for arm in FORMAL_ARMS:
                for direction_index, direction in enumerate(("forward", "reverse")):
                    correct = arm == "correct" or (root_index + direction_index) % 2 == 0
                    rows.append(
                        {
                            "root_id": root_id,
                            "stratum_id": stratum,
                            "factor": factor,
                            "arm": arm,
                            "lineage": "l0",
                            "adapter_seed": 11,
                            "pair_id": PAIRS[factor][0],
                            "direction": direction,
                            "status": "ok",
                            "distance_target": 0.0 if correct else 1.0,
                            "distance_counterfactual": 1.0 if correct else 0.0,
                            "effect_status": "ok",
                            "decoded_effect": "right" if correct else "wrong",
                            "target_effect": "right",
                        }
                    )
    return rows


def _neutral_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for root_id, stratum in ROOTS.items():
        for context in ("n0", "n1"):
            for rule in ("C0", "C1", "C2", "C3"):
                rows.append(
                    {
                        "root_id": root_id,
                        "stratum_id": stratum,
                        "lineage": "l0",
                        "adapter_seed": 11,
                        "context_id": context,
                        "rule_id": rule,
                        "status": "ok",
                        "rule_error": 0.0,
                        "null_error": 0.0,
                        "mapping_flip_rule_id": MAPPING_FLIPS[rule],
                        "response_flip_rule_id": RESPONSE_FLIPS[rule],
                        "mapping_pair_id": _neutral_pair_id(root_id, context, "mapping", rule),
                        "response_pair_id": _neutral_pair_id(root_id, context, "response", rule),
                        "mapping_pair_distance": 0.0,
                        "response_pair_distance": 0.0,
                        "effect_status": "ok",
                        "null_effect_status": "ok",
                        "real_next_effect_status": "ok",
                        "decoded_effect": "unchanged",
                        "null_effect": "unchanged",
                        "real_next_effect": "unchanged",
                        "target_effect": "unchanged",
                    }
                )
    return rows


def test_strict_and_neutral_reduction_use_fixed_root_grid() -> None:
    strict = reduce_strict_rows(
        _strict_rows(),
        expected_root_strata=ROOTS,
        lineages=LINEAGES,
        adapter_seeds=SEEDS,
        pair_ids_by_root_factor=ROOT_PAIRS,
    )
    assert strict[0]["S_mapping_correct"] == 1.0
    assert strict[0]["J_response_correct"] == 1.0
    assert strict[0]["S_mapping_rule_blind_capacity"] == 0.5

    neutral = reduce_neutral_rows(
        _neutral_rows(),
        expected_root_strata=ROOTS,
        lineages=LINEAGES,
        adapter_seeds=SEEDS,
        context_ids=["n0", "n1"],
        rule_ids=["C0", "C1", "C2", "C3"],
        tau=0.1,
    )
    assert neutral[0]["neutral_base_preservation"] == 1.0
    assert neutral[0]["neutral_effect_preservation"] == 1.0
    assert neutral[0]["neutral_real_next_effect_preservation"] == 1.0

    one_rule_fails = _neutral_rows()
    one_rule_fails[0]["decoded_effect"] = "wrong"
    joint = reduce_neutral_rows(
        one_rule_fails,
        expected_root_strata=ROOTS,
        lineages=LINEAGES,
        adapter_seeds=SEEDS,
        context_ids=["n0", "n1"],
        rule_ids=["C0", "C1", "C2", "C3"],
        tau=0.1,
    )
    assert joint[0]["neutral_effect_preservation"] == 0.5

    wrong_null = _neutral_rows()
    wrong_null[0]["null_effect"] = "wrong"
    null_is_descriptive = reduce_neutral_rows(
        wrong_null,
        expected_root_strata=ROOTS,
        lineages=LINEAGES,
        adapter_seeds=SEEDS,
        context_ids=["n0", "n1"],
        rule_ids=["C0", "C1", "C2", "C3"],
        tau=0.1,
    )
    assert null_is_descriptive[0]["neutral_effect_preservation"] == 1.0

    broken_real_next = _neutral_rows()
    broken_real_next[0]["real_next_effect"] = "wrong"
    real_next_joint = reduce_neutral_rows(
        broken_real_next,
        expected_root_strata=ROOTS,
        lineages=LINEAGES,
        adapter_seeds=SEEDS,
        context_ids=["n0", "n1"],
        rule_ids=["C0", "C1", "C2", "C3"],
        tau=0.1,
    )
    assert real_next_joint[0]["neutral_real_next_effect_preservation"] == 0.5

    forged_pair = _neutral_rows()
    forged_pair[0]["mapping_pair_id"] = "forged"
    with pytest.raises(ContractError, match="pair ID differs"):
        reduce_neutral_rows(
            forged_pair,
            expected_root_strata=ROOTS,
            lineages=LINEAGES,
            adapter_seeds=SEEDS,
            context_ids=["n0", "n1"],
            rule_ids=["C0", "C1", "C2", "C3"],
            tau=0.1,
        )

    combined = merge_root_tables(strict, neutral)
    assert [row["root_id"] for row in combined] == ["r0", "r1"]

    missing = _strict_rows()[:-1]
    with pytest.raises(ContractError, match="grid differs"):
        reduce_strict_rows(
            missing,
            expected_root_strata=ROOTS,
            lineages=LINEAGES,
            adapter_seeds=SEEDS,
            pair_ids_by_root_factor=ROOT_PAIRS,
        )


def test_neutral_pair_gate_never_averages_mapping_and_response_errors() -> None:
    tau = 0.1
    context_id = "neutral_free_move"
    symbolic = []
    for rule_id in ("C0", "C1", "C2", "C3"):
        symbolic.append(
            {
                "root_id": "r0",
                "stratum_id": "s0",
                "context_id": context_id,
                "rule_id": rule_id,
                "mapping_flip_rule_id": MAPPING_FLIPS[rule_id],
                "response_flip_rule_id": RESPONSE_FLIPS[rule_id],
                "mapping_pair_id": _neutral_pair_id("r0", context_id, "mapping", rule_id),
                "response_pair_id": _neutral_pair_id("r0", context_id, "response", rule_id),
                "true_effect": {},
            }
        )
    level = math.sqrt(1.5 * tau)
    prediction = torch.tensor([[0.0], [0.0], [level], [level]], dtype=torch.float32)
    decoded = [{"status": "ok", "effect": "{}"} for _ in symbolic]
    raw = _neutral_raw_rows(
        rows=symbolic,
        lineage="l0",
        adapter_seed=11,
        correct={"status": "ok", "normalized_delta": prediction},
        null={"status": "ok", "normalized_delta": torch.zeros_like(prediction)},
        decoded_correct=decoded,
        decoded_null=decoded,
        decoded_real_next=decoded,
        target_delta=torch.zeros_like(prediction),
    )

    first = raw[0]
    assert first["mapping_pair_distance"] == pytest.approx(1.5 * tau)
    assert first["response_pair_distance"] == 0.0
    assert (
        0.5 * (float(first["mapping_pair_distance"]) + float(first["response_pair_distance"]))
        <= tau
    )  # the former cross-factor average would incorrectly pass

    reduced = reduce_neutral_rows(
        raw,
        expected_root_strata={"r0": "s0"},
        lineages=["l0"],
        adapter_seeds=[11],
        context_ids=[context_id],
        rule_ids=["C0", "C1", "C2", "C3"],
        tau=tau,
    )
    assert reduced[0]["neutral_pair_invariance"] == 0.5


def test_ties_and_model_failures_remain_zero_rows() -> None:
    rows = _strict_rows()
    rows[0]["distance_target"] = 1.0
    rows[0]["distance_counterfactual"] = 1.0
    rows[1]["status"] = "model_failure"
    rows[1]["distance_target"] = None
    rows[1]["distance_counterfactual"] = None
    reduced = reduce_strict_rows(
        rows,
        expected_root_strata=ROOTS,
        lineages=LINEAGES,
        adapter_seeds=SEEDS,
        pair_ids_by_root_factor=ROOT_PAIRS,
    )
    assert reduced[0]["S_mapping_correct"] == 0.0
    assert reduced[0]["J_mapping_correct"] == 0.0


def test_effect_readout_cannot_qualify_when_core_is_invalid() -> None:
    result = qualify_effect_readout(
        {"metrics": {}},
        core_validity={"source_bound": False},
        real_next_lower=0.9,
        correct_lower=0.8,
        neutral_lower=0.9,
    )
    assert result == {
        "status": "invalid_core",
        "qualified": False,
        "failed_gates": ["source_bound"],
    }


def test_bootstrap_preserves_paired_differences_and_strata() -> None:
    roots = [
        {"root_id": "a", "stratum_id": "x", "correct": 1.0, "control": 0.0},
        {"root_id": "b", "stratum_id": "y", "correct": 0.8, "control": 0.2},
    ]
    report = stratified_paired_bootstrap(
        roots,
        metric_names=["correct", "control"],
        derived_specs={"gain": {"kind": "difference", "lhs": "correct", "rhs": "control"}},
        stratum_weights={"x": 0.5, "y": 0.5},
        draws=100,
        seed=7,
    )
    assert report["metrics"]["gain"]["estimate"] == pytest.approx(0.8)
    assert report["metrics"]["gain"]["ci95"] == pytest.approx([0.8, 0.8])


def _functional_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for root_id, stratum in ROOTS.items():
        for factor in FACTORS:
            for condition in FUNCTIONAL_CONDITIONS:
                for direction in ("forward", "reverse"):
                    scores = [0.0] * 5
                    if condition != "null":
                        scores[2] = 1.0
                    rows.append(
                        {
                            "root_id": root_id,
                            "stratum_id": stratum,
                            "factor": factor,
                            "condition": condition,
                            "lineage": "l0",
                            "adapter_seed": 11,
                            "pair_id": PAIRS[factor][0],
                            "direction": direction,
                            "status": "ok",
                            "action_scores": scores,
                            "selected_action": 2 if condition != "null" else None,
                            "gold_action": 2,
                        }
                    )
    # Null uses a registered hash tie; fill the exact selected action by asking
    # the validator through a deliberate first failure, then use a unique loser.
    for row in rows:
        if row["condition"] == "null":
            row["action_scores"] = [1.0, 0.0, 0.0, 0.0, 0.0]
            row["selected_action"] = 0
    return rows


def test_functional_headroom_and_recovery_are_factor_specific() -> None:
    roots = reduce_functional_rows(
        _functional_rows(),
        expected_root_strata=ROOTS,
        lineages=LINEAGES,
        adapter_seeds=SEEDS,
        pair_ids_by_root_factor=ROOT_PAIRS,
        tie_tolerance=1e-8,
        tie_seed=99,
    )
    score = score_functional_table(
        roots,
        draws=100,
        seed=3,
        quantiles=(0.025, 0.975),
        stratum_weights={"s0": 0.5, "s1": 0.5},
    )
    assert score["metrics"]["headroom_mapping"]["estimate"] == 1.0
    assert score["metrics"]["recovery_response"]["estimate"] == 1.0
    result = qualify_functional(
        score,
        planner_bound=True,
        headroom_point_minimum=0.1,
        recovery_lower=0.5,
        action_joint_lower=0.5,
    )
    assert result["status"] == "pass"


def test_dynamics_state_machine_separates_controls_and_signal() -> None:
    metric_names = [
        *(f"S_{factor}_{arm}" for factor in FACTORS for arm in FORMAL_ARMS),
        *(f"J_{factor}_correct" for factor in FACTORS),
        "neutral_base_preservation",
        "neutral_pair_invariance",
        *(
            f"delta_S_{factor}_correct_minus_{control}"
            for factor in FACTORS
            for control in CONTROL_ARMS
        ),
    ]
    metrics = {}
    for name in metric_names:
        if any(control in name and name.startswith("S_") for control in CONTROL_ARMS):
            value = 0.5
        elif name.startswith("delta_"):
            value = 0.4
        else:
            value = 1.0
        metrics[name] = {"estimate": value, "ci95": [value, value]}
    result = qualify_dynamics(
        {"metrics": metrics},
        core_validity={"data": True, "freeze": True},
        equivalence_interval=(0.45, 0.55),
        correct_lower=0.8,
        gain_lower=0.0,
        neutral_lower=0.9,
        lineage_positive={"l0": {"mapping": True, "response": True}},
        seed_positive={str(seed): {"mapping": True, "response": True} for seed in range(5)},
        minimum_positive_seeds=4,
    )
    assert result["status"] == "dynamics_adapter_qualified"

    leaked = copy.deepcopy(metrics)
    leaked["S_mapping_rule_blind_capacity"]["ci95"] = [0.6, 0.7]
    result = qualify_dynamics(
        {"metrics": leaked},
        core_validity={"data": True},
        equivalence_interval=(0.45, 0.55),
        correct_lower=0.8,
        gain_lower=0.0,
        neutral_lower=0.9,
        lineage_positive={"l0": {"mapping": True, "response": True}},
        seed_positive={str(seed): {"mapping": True, "response": True} for seed in range(5)},
        minimum_positive_seeds=4,
    )
    assert result["status"] == "negative_control_non_equivalence"

    weak_joint = copy.deepcopy(metrics)
    weak_joint["J_response_correct"]["ci95"] = [0.4, 0.6]
    result = qualify_dynamics(
        {"metrics": weak_joint},
        core_validity={"data": True},
        equivalence_interval=(0.45, 0.55),
        correct_lower=0.8,
        gain_lower=0.0,
        neutral_lower=0.9,
        lineage_positive={"l0": {"mapping": True, "response": True}},
        seed_positive={str(seed): {"mapping": True, "response": True} for seed in range(5)},
        minimum_positive_seeds=4,
    )
    assert result["status"] == "no_reliable_rule_signal"
