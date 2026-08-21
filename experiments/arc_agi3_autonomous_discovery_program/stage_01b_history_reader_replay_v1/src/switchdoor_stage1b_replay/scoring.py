from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .config import (
    PANELS,
    PROTOCOL_ID,
    TARGETS,
    ContractError,
    panel_priors,
    probability_pair,
    replay_arms,
    split_root_count,
    stable_domain_seed,
)


_REQUIRED_VALIDITY_CHECKS = frozenset(
    {
        "orbit_exclusion",
        "denominator_exact_once",
        "prefix_pairing",
        "forbidden_field_exposure",
        "no_reader_writeback",
        "frozen_components",
        "exact_replay_match",
        "freeze_freshness",
        "finite_root_first",
        "protocol_deviation_free",
    }
)


def _finite(value: object, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ContractError(f"{name} must be finite")
    return result


def _weighted_mean(values: Sequence[tuple[float, float]], *, name: str) -> float:
    if not values:
        raise ContractError(f"cannot aggregate empty {name}")
    numerator = sum(
        _finite(value, name=name) * _finite(weight, name=f"{name}.weight")
        for value, weight in values
    )
    denominator = sum(_finite(weight, name=f"{name}.weight") for _, weight in values)
    if denominator <= 0.0:
        raise ContractError(f"{name} weights must have positive total")
    return numerator / denominator


def _history_key(row: Mapping[str, Any]) -> tuple[str, str, float, str]:
    return (
        str(row["panel"]),
        str(row["root_id"]),
        float(row["p_green"]),
        str(row["target"]),
    )


def _row_key(row: Mapping[str, Any]) -> tuple[str, str, float, str, str]:
    return (*_history_key(row), str(row["arm"]))


def validate_row_grid(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    split: str = "confirmation",
) -> dict[str, Any]:
    expected_histories: dict[tuple[str, str, float, str], Mapping[str, Any]] = {}
    histories_by_root: dict[tuple[str, str], set[tuple[float, str]]] = defaultdict(set)
    for history in histories:
        if history.get("split") != split:
            continue
        key = _history_key(history)
        panel, root_id, p_green, target = key
        if panel not in PANELS:
            raise ContractError(f"history uses an unregistered panel: {panel}")
        if p_green not in panel_priors(config, panel) or target not in TARGETS:
            raise ContractError("history uses an unregistered prior or target twin")
        if key in expected_histories:
            raise ContractError(f"duplicate history identity: {key}")
        expected_histories[key] = history
        histories_by_root[(panel, root_id)].add((p_green, target))
    if not expected_histories:
        raise ContractError(f"no histories for split {split}")
    for (panel, root_id), observed in histories_by_root.items():
        registered = {
            (p_green, target)
            for p_green in panel_priors(config, panel)
            for target in TARGETS
        }
        if observed != registered:
            raise ContractError(
                f"history prior/target grid is incomplete for {panel}/{root_id}"
            )
    expected = {(*key, arm) for key in expected_histories for arm in replay_arms(config)}
    observed: dict[tuple[str, str, float, str, str], Mapping[str, Any]] = {}
    row_ids: set[str] = set()
    reader_called_arms = {
        "reader_adapted_main",
        "reader_zero_shot",
        "reader_scratch",
        "last_factual_win_t7",
        "key_event_direction_masked",
        "postfeedback_tail_masked",
        "opposite_twin_history",
        "same_target_donor",
        "history_shuffle",
        "reader_computed_but_blocked",
    }
    for row in rows:
        if row.get("protocol_id") != PROTOCOL_ID or row.get("split") != split:
            raise ContractError("replay row protocol or split mismatch")
        key = _row_key(row)
        if key in observed:
            raise ContractError(f"duplicate registered replay row: {key}")
        observed[key] = row
        row_id = str(row.get("row_id", ""))
        if not row_id or row_id in row_ids:
            raise ContractError("missing or duplicate row_id")
        row_ids.add(row_id)
        history = expected_histories.get(key[:-1])
        if history is None:
            raise ContractError(f"row has no registered history: {key}")
        if str(row.get("history_id")) != str(history.get("history_id")):
            raise ContractError("row/history binding mismatch")
        if row.get("factor_cell") != history.get("factor_cell"):
            raise ContractError("row factor cell differs from frozen history")
        if str(row.get("dyad_id")) != str(row.get("root_id")):
            raise ContractError("root_id and dyad_id must be identical")
        if str(row.get("arm")) not in replay_arms(config):
            raise ContractError("unregistered replay arm")
        for field in ("l2_efficiency", "l2_capped_cost", "shared_l2_action_cap"):
            _finite(row.get(field), name=field)
        cap = int(row["shared_l2_action_cap"])
        cost = int(row["l2_capped_cost"])
        if cap <= 0 or not 0 <= cost <= cap:
            raise ContractError("invalid L2 cap/cost")
        expected_efficiency = 1.0 - cost / cap
        if not math.isclose(
            float(row["l2_efficiency"]), expected_efficiency, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ContractError("L2 efficiency was not recomputed from capped cost")
        belief = tuple(float(value) for value in row.get("initial_belief", ()))
        if len(belief) != 2 or any(not math.isfinite(value) or value < 0.0 for value in belief):
            raise ContractError("row initial belief is invalid")
        if not math.isclose(sum(belief), 1.0, rel_tol=0.0, abs_tol=1e-7):
            raise ContractError("row initial belief does not sum to one")
        expected_calls = int(str(row["arm"]) in reader_called_arms)
        if int(row.get("reader_calls", -1)) != expected_calls:
            raise ContractError("reader call count differs from the registered arm")
        if int(row.get("branch_events_written_to_reader_history", -1)) != 0:
            raise ContractError("a replay branch wrote back into reader history")
        trace = row.get("trace")
        if not isinstance(trace, Sequence) or isinstance(trace, (str, bytes)):
            raise ContractError("replay row trace is malformed")
        if int(row.get("l2_actions", -1)) != len(trace):
            raise ContractError("replay row action count differs from its real trace")
        if any(
            not isinstance(step, Mapping)
            or step.get("real") is not True
            or step.get("reader_called") is not False
            or step.get("reader_history_writeback") is not False
            for step in trace
        ):
            raise ContractError("replay trace violates real-step/read-once semantics")
        success = bool(row.get("l2_success"))
        if success != bool(trace and trace[-1]["state_after"]["terminated"]):
            raise ContractError("replay success summary differs from its trace")
        if (success and cost != len(trace)) or (not success and cost != cap):
            raise ContractError("replay capped cost violates success/failure scoring")
    missing = expected - set(observed)
    extras = set(observed) - expected
    if missing or extras:
        raise ContractError(
            f"replay row grid differs: missing={len(missing)}, extras={len(extras)}"
        )
    by_panel = Counter(key[0] for key in observed)
    return {
        "status": "PASS",
        "split": split,
        "histories": len(expected_histories),
        "expected_rows": len(expected),
        "observed_rows": len(observed),
        "missing_rows": 0,
        "duplicate_rows": 0,
        "invalid_rows": 0,
        "rows_by_panel": dict(sorted(by_panel.items())),
    }


def _target_prior_weight(row: Mapping[str, Any], config: Mapping[str, Any]) -> float:
    p_green = float(row["p_green"])
    target_weight = p_green if row["target"] == "green" else 1.0 - p_green
    prior_weight = 1.0 / len(panel_priors(config, str(row["panel"])))
    stored_target = _finite(
        row.get("target_weight_within_prior", target_weight),
        name="target_weight",
    )
    stored_prior = _finite(row.get("prior_variant_weight", prior_weight), name="prior_weight")
    if not math.isclose(stored_target, target_weight, abs_tol=1e-12, rel_tol=0.0):
        raise ContractError("target weight differs from the registered prior")
    if not math.isclose(stored_prior, prior_weight, abs_tol=1e-12, rel_tol=0.0):
        raise ContractError("prior variant weight differs")
    return target_weight * prior_weight


def _root_arm_values(
    config: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> tuple[
    dict[tuple[str, str, str], dict[str, float]],
    dict[tuple[str, str], tuple[str, str, str]],
]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    cells: dict[tuple[str, str], tuple[str, str, str]] = {}
    for row in rows:
        panel, root, arm = str(row["panel"]), str(row["root_id"]), str(row["arm"])
        grouped[(panel, root, arm)].append(row)
        factor = row["factor_cell"]
        cell = (
            str(factor["topology"]),
            str(factor["probe_cost_direction"]),
            str(factor["button_position"]),
        )
        old = cells.setdefault((panel, root), cell)
        if old != cell:
            raise ContractError("one root was assigned to multiple factor cells")
    result: dict[tuple[str, str, str], dict[str, float]] = {}
    for key, group in grouped.items():
        fields: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for row in group:
            weight = _target_prior_weight(row, config)
            fields["efficiency"].append((float(row["l2_efficiency"]), weight))
            fields["success"].append((float(bool(row.get("l2_success"))), weight))
            fields["cost"].append((float(row["l2_capped_cost"]), weight))
        result[key] = {
            name: _weighted_mean(values, name=f"{key}.{name}") for name, values in fields.items()
        }
    return result, cells


def _root_pair_metric(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    left_arm: str,
    right_arm: str,
    value: str = "l2_efficiency",
) -> dict[tuple[str, str], float]:
    index = {_row_key(row): row for row in rows}
    histories = sorted({_history_key(row) for row in rows})
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for history_key in histories:
        left = index[(*history_key, left_arm)]
        right = index[(*history_key, right_arm)]
        weight = _target_prior_weight(left, config)
        grouped[(history_key[0], history_key[1])].append(
            (float(left[value]) - float(right[value]), weight)
        )
    return {
        key: _weighted_mean(values, name=f"{left_arm}-{right_arm}")
        for key, values in grouped.items()
    }


def _root_indicator(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    left_arm: str,
    right_arm: str,
    field: str = "first_intent",
    relation: str = "equal",
) -> dict[tuple[str, str], float]:
    index = {_row_key(row): row for row in rows}
    histories = sorted({_history_key(row) for row in rows})
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for history_key in histories:
        left = index[(*history_key, left_arm)]
        right = index[(*history_key, right_arm)]
        same = left.get(field) == right.get(field)
        value = float(same if relation == "equal" else not same)
        grouped[(history_key[0], history_key[1])].append(
            (value, _target_prior_weight(left, config))
        )
    return {
        key: _weighted_mean(values, name=f"{field}.{relation}")
        for key, values in grouped.items()
    }


def _root_diagnostic_indicator(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    diagnostic_field: str,
    compare_field: str,
    relation: str = "equal",
) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row["arm"] != arm:
            continue
        diagnostic = row.get("diagnostics", {}).get(diagnostic_field)
        observed = row.get(compare_field)
        same = diagnostic == observed
        grouped[(str(row["panel"]), str(row["root_id"]))].append(
            (float(same if relation == "equal" else not same), _target_prior_weight(row, config))
        )
    if not grouped:
        raise ContractError(f"missing diagnostic field: {diagnostic_field}")
    return {
        key: _weighted_mean(values, name=diagnostic_field) for key, values in grouped.items()
    }


def _root_two_diagnostics_equal(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    left_field: str,
    right_field: str,
) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row["arm"] != arm:
            continue
        diagnostics = row.get("diagnostics", {})
        if left_field not in diagnostics or right_field not in diagnostics:
            raise ContractError(f"missing diagnostic comparison: {left_field}/{right_field}")
        grouped[(str(row["panel"]), str(row["root_id"]))].append(
            (
                float(diagnostics[left_field] == diagnostics[right_field]),
                _target_prior_weight(row, config),
            )
        )
    return {
        key: _weighted_mean(values, name=f"{left_field}={right_field}")
        for key, values in grouped.items()
    }


def _root_diagnostic_boolean(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    field: str,
) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row["arm"] != arm:
            continue
        value = row.get("diagnostics", {}).get(field)
        if not isinstance(value, bool):
            raise ContractError(f"missing boolean diagnostic: {field}")
        grouped[(str(row["panel"]), str(row["root_id"]))].append(
            (float(value), _target_prior_weight(row, config))
        )
    return {
        key: _weighted_mean(values, name=field) for key, values in grouped.items()
    }


def _root_belief_match(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    left_arm: str,
    right_arm: str,
) -> dict[tuple[str, str], float]:
    index = {_row_key(row): row for row in rows}
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for history_key in sorted({_history_key(row) for row in rows}):
        left, right = index[(*history_key, left_arm)], index[(*history_key, right_arm)]
        left_belief = probability_pair(left["initial_belief"])
        right_belief = probability_pair(right["initial_belief"])
        same = all(
            math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
            for a, b in zip(left_belief, right_belief, strict=True)
        )
        grouped[(history_key[0], history_key[1])].append(
            (float(same), _target_prior_weight(left, config))
        )
    return {key: _weighted_mean(values, name="belief_match") for key, values in grouped.items()}


def _root_target_accuracy(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
) -> dict[tuple[str, str], float]:
    grouped: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row["arm"] != arm:
            continue
        belief = probability_pair(row["initial_belief"])
        predicted = "green" if belief[0] >= belief[1] else "blue"
        grouped[(str(row["panel"]), str(row["root_id"]))].append(
            (float(predicted == row["target"]), _target_prior_weight(row, config))
        )
    return {key: _weighted_mean(values, name=f"{arm}.accuracy") for key, values in grouped.items()}


def _bootstrap_metrics(
    metrics: Mapping[str, Mapping[tuple[str, str], float]],
    cells: Mapping[tuple[str, str], tuple[str, str, str]],
    *,
    panel: str,
    config: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    names = tuple(metrics)
    roots = sorted(key for key in cells if key[0] == panel)
    if not roots:
        raise ContractError(f"no roots for panel {panel}")
    strata: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
    for key in roots:
        strata[cells[key]].append(key)
    if len(strata) != 36 or len({len(values) for values in strata.values()}) != 1:
        raise ContractError(f"{panel} is not exactly balanced over 36 cells")
    matrix = np.asarray(
        [[_finite(metrics[name][root], name=f"{name}.{root}") for name in names] for root in roots],
        dtype=np.float64,
    )
    points = np.zeros(len(names), dtype=np.float64)
    root_lookup = {root: index for index, root in enumerate(roots)}
    bootstrap = config["statistics"]["bootstrap"]
    replicates = int(bootstrap["replicates"])
    seed = stable_domain_seed(int(bootstrap["seed"]), "score", panel)
    rng = np.random.default_rng(seed)
    sampled = np.zeros((replicates, len(names)), dtype=np.float64)
    for cell in sorted(strata):
        indices = np.asarray([root_lookup[root] for root in sorted(strata[cell])], dtype=np.int64)
        values = matrix[indices]
        points += values.mean(axis=0) / len(strata)
        counts = rng.multinomial(len(indices), [1.0 / len(indices)] * len(indices), size=replicates)
        sampled += (counts @ values / len(indices)) / len(strata)
    alpha = (1.0 - float(bootstrap["confidence_level"])) / 2.0
    lower = np.quantile(sampled, alpha, axis=0)
    upper = np.quantile(sampled, 1.0 - alpha, axis=0)
    result: dict[str, dict[str, float]] = {}
    for index, name in enumerate(names):
        result[name] = {
            "estimate": float(points[index]),
            "ci_lower": float(lower[index]),
            "ci_upper": float(upper[index]),
            "root_sd": float(matrix[:, index].std(ddof=1)),
            "independent_root_dyads": len(roots),
            "bootstrap_replicates": replicates,
        }
    return result


def _belief_metrics(
    config: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *, panel: str, arm: str
) -> dict[str, float]:
    selected = [row for row in rows if row["panel"] == panel and row["arm"] == arm]
    if not selected:
        raise ContractError(f"missing belief rows for {panel}/{arm}")
    values = []
    for row in selected:
        p_green, p_blue = (float(value) for value in row["initial_belief"])
        correct = p_green if row["target"] == "green" else p_blue
        label = 0 if row["target"] == "green" else 1
        prediction = 0 if p_green >= p_blue else 1
        weight = _target_prior_weight(row, config)
        values.append(
            {
                "correct": max(correct, 1e-12),
                "brier": (p_green - float(label == 0)) ** 2 + (p_blue - float(label == 1)) ** 2,
                "accuracy": float(prediction == label),
                "confidence": max(p_green, p_blue),
                "weight": weight,
            }
        )
    total = sum(value["weight"] for value in values)
    nll = sum(-math.log(value["correct"]) * value["weight"] for value in values) / total
    brier = sum(value["brier"] * value["weight"] for value in values) / total
    accuracy = sum(value["accuracy"] * value["weight"] for value in values) / total
    overconfident_wrong = sum(
        float(value["accuracy"] == 0.0 and value["confidence"] >= 0.9) * value["weight"]
        for value in values
    ) / total
    ece = 0.0
    for lower in np.linspace(0.5, 0.95, 10):
        upper = lower + 0.05
        bin_rows = [
            value
            for value in values
            if value["confidence"] >= lower
            and (value["confidence"] < upper or math.isclose(upper, 1.0))
        ]
        bin_weight = sum(value["weight"] for value in bin_rows)
        if bin_weight:
            bin_acc = sum(value["accuracy"] * value["weight"] for value in bin_rows) / bin_weight
            bin_conf = sum(value["confidence"] * value["weight"] for value in bin_rows) / bin_weight
            ece += (bin_weight / total) * abs(bin_acc - bin_conf)
    return {
        "NLL": nll,
        "Brier": brier,
        "accuracy": accuracy,
        "ECE": ece,
        "overconfident_wrong_fraction": overconfident_wrong,
        "rows": len(selected),
    }


def _arm_summary(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    panel: str,
    bootstrapped: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    summaries: dict[str, Any] = {}
    for arm in replay_arms(config):
        selected = [row for row in rows if row["panel"] == panel and row["arm"] == arm]
        weights = [_target_prior_weight(row, config) for row in selected]
        total = sum(weights)
        belief = _belief_metrics(config, rows, panel=panel, arm=arm)
        efficiency = bootstrapped[f"arm_efficiency__{arm}"]
        agreement = bootstrapped[f"arm_exact_agreement__{arm}"]
        summaries[arm] = {
            "independent_roots": efficiency["independent_root_dyads"],
            "rows": len(selected),
            "registered_rows": len(selected),
            "scored_rows": len(selected),
            "mean_l2_efficiency": efficiency["estimate"],
            "l2_efficiency_ci": [efficiency["ci_lower"], efficiency["ci_upper"]],
            "mean_l2_capped_cost": sum(
                float(row["l2_capped_cost"]) * weight
                for row, weight in zip(selected, weights, strict=True)
            )
            / total,
            "completion": sum(
                float(bool(row.get("l2_success"))) * weight
                for row, weight in zip(selected, weights, strict=True)
            )
            / total,
            "first_intent_agreement": agreement["estimate"],
            "first_intent_agreement_ci": [
                agreement["ci_lower"],
                agreement["ci_upper"],
            ],
            "belief_nll": belief["NLL"],
            "belief_brier": belief["Brier"],
            "belief_accuracy": belief["accuracy"],
            "belief_ece": belief["ECE"],
            "overconfident_wrong_fraction": belief["overconfident_wrong_fraction"],
            "success_rows": sum(bool(row.get("l2_success")) for row in selected),
            "timeout_rows": sum(not bool(row.get("l2_success")) for row in selected),
            "numeric_failure_rows": 0,
            "infrastructure_invalid_rows": 0,
            "invalid_rows": 0,
            "missing_rows": 0,
            "duplicate_rows": 0,
            "fixed_denominator_included": True,
            "status": "COMPLETE",
        }
    return summaries


def _factor_cell_heterogeneity(
    values: Mapping[tuple[str, str], float],
    cells: Mapping[tuple[str, str], tuple[str, str, str]],
    *,
    panel: str,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for key, value in values.items():
        if key[0] == panel:
            grouped[cells[key]].append(_finite(value, name=f"factor_cell.{key}"))
    if len(grouped) != 36 or len({len(items) for items in grouped.values()}) != 1:
        raise ContractError(f"{panel} factor-cell heterogeneity grid is incomplete")
    return [
        {
            "cell_or_factor": "/".join(cell),
            "factor_cell": {
                "topology": cell[0],
                "probe_cost_direction": cell[1],
                "button_position": cell[2],
            },
            "estimate": sum(items) / len(items),
            "confidence_interval": None,
            "independent_roots": len(items),
            "status": "DESCRIPTIVE_ONLY",
        }
        for cell, items in sorted(grouped.items())
    ]


def _loso_root_effects(
    config: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> dict[str, dict[tuple[str, str], float]]:
    exact = {_history_key(row): row for row in rows if row["arm"] == "exact_belief_replay"}
    grouped: dict[str, dict[tuple[str, str], list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        if row["arm"] != "reader_adapted_main":
            continue
        diagnostics = row.get("diagnostics", {}).get("loso")
        if not isinstance(diagnostics, Mapping):
            raise ContractError("adapted main row is missing LOSO diagnostics")
        reference = exact[_history_key(row)]
        for dropped, value in diagnostics.items():
            if not isinstance(value, Mapping) or "l2_efficiency" not in value:
                raise ContractError("malformed LOSO diagnostic")
            grouped[str(dropped)][(str(row["panel"]), str(row["root_id"]))].append(
                (
                    float(value["l2_efficiency"]) - float(reference["l2_efficiency"]),
                    _target_prior_weight(row, config),
                )
            )
    return {
        dropped: {
            key: _weighted_mean(values, name=f"loso.{dropped}")
            for key, values in roots.items()
        }
        for dropped, roots in grouped.items()
    }


def _select_final_state(
    *,
    validity_ok: bool,
    assay_t7_fail: bool,
    assay_headroom_fail: bool,
    shortcut: Mapping[str, bool],
    panel_inconclusive: Mapping[str, bool],
    panel_pass: Mapping[str, bool],
) -> str:
    if not validity_ok:
        return "CONTRACT_INVALID"
    if assay_t7_fail:
        return "ASSAY_INDETERMINATE_UPSTREAM_T7"
    if assay_headroom_fail:
        return "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM"
    if any(shortcut.values()):
        return "VALID_TEACHER_POLICY_SHORTCUT"
    if any(panel_inconclusive.values()):
        return "VALID_INCONCLUSIVE"
    if panel_pass["core_uniform"] and not panel_pass["prior_conditioned_goal_ordering"]:
        return "VALID_CORE_ONLY_ORDERING_TRANSFER_FAILURE"
    if all(panel_pass.values()):
        return "QUALIFIED_STAGE1B_REPLAY"
    return "VALID_NEGATIVE_READER"


def score_rows(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    validity: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(validity, Mapping):
        raise ContractError("formal scoring requires an explicit validity ledger")
    checks = validity.get("checks")
    if not isinstance(checks, Sequence) or isinstance(checks, (str, bytes)):
        raise ContractError("formal scoring validity checks are missing")
    check_ids = [
        str(check.get("check_id"))
        for check in checks
        if isinstance(check, Mapping)
    ]
    if len(check_ids) != len(checks) or set(check_ids) != _REQUIRED_VALIDITY_CHECKS:
        raise ContractError("formal scoring validity ledger is incomplete")
    expected_validity_status = (
        "PASS"
        if all(check.get("status") == "PASS" for check in checks)
        else "FAIL"
    )
    if validity.get("status") != expected_validity_status:
        raise ContractError("formal scoring validity summary contradicts its checks")

    roots_by_panel: dict[str, set[str]] = defaultdict(set)
    for history in histories:
        if history.get("split") == "confirmation":
            roots_by_panel[str(history.get("panel"))].add(str(history.get("root_id")))
    if set(roots_by_panel) != set(PANELS):
        raise ContractError("formal scoring requires both registered panels")
    expected_root_count = split_root_count(config, "confirmation")
    if any(len(roots_by_panel[panel]) != expected_root_count for panel in PANELS):
        raise ContractError("formal scoring confirmation root denominator changed")

    denominator = validate_row_grid(config, histories, rows, split="confirmation")
    root_values, cells = _root_arm_values(config, rows)
    metrics: dict[str, Mapping[tuple[str, str], float]] = {
        "reader_minus_exact": _root_pair_metric(
            config,
            rows,
            left_arm="reader_adapted_main",
            right_arm="exact_belief_replay",
        ),
        "reader_minus_level_reset": _root_pair_metric(
            config,
            rows,
            left_arm="reader_adapted_main",
            right_arm="level_reset_prior_only",
        ),
        "exact_minus_level_reset": _root_pair_metric(
            config,
            rows,
            left_arm="exact_belief_replay",
            right_arm="level_reset_prior_only",
        ),
        "reader_exact_first_intent_agreement": _root_indicator(
            config,
            rows,
            left_arm="reader_adapted_main",
            right_arm="exact_belief_replay",
        ),
        "tail_exact_first_intent_agreement": _root_indicator(
            config,
            rows,
            left_arm="postfeedback_tail_masked",
            right_arm="exact_belief_replay",
        ),
        "opposite_history_route_flip": _root_indicator(
            config,
            rows,
            left_arm="reader_adapted_main",
            right_arm="opposite_twin_history",
            relation="different",
        ),
        "exact_flipped_first_intent_disagreement": _root_diagnostic_indicator(
            config,
            rows,
            arm="exact_belief_replay",
            diagnostic_field="flipped_exact_first_intent",
            compare_field="first_intent",
            relation="different",
        ),
        "exact_replay_match": _root_diagnostic_boolean(
            config,
            rows,
            arm="exact_belief_replay",
            field="stage1a_exact_replay_match",
        ),
        "structured_oracle_exact_match": _root_belief_match(
            config,
            rows,
            left_arm="structured_history_oracle",
            right_arm="exact_belief_replay",
        ),
        "fresh_win_t7_accuracy": _root_target_accuracy(
            config,
            rows,
            arm="last_factual_win_t7",
        ),
    }
    metrics["p2_exact_first_intent_agreement"] = _root_two_diagnostics_equal(
        config,
        rows,
        arm="reader_adapted_main",
        left_field="p2_first_intent",
        right_field="exact_first_intent",
    )
    loso = _loso_root_effects(config, rows)
    metrics.update({f"loso_drop_{seed}": values for seed, values in loso.items()})
    for arm in replay_arms(config):
        metrics[f"arm_efficiency__{arm}"] = {
            (panel, root): values["efficiency"]
            for (panel, root, candidate), values in root_values.items()
            if candidate == arm
        }
        metrics[f"arm_exact_agreement__{arm}"] = _root_indicator(
            config,
            rows,
            left_arm=arm,
            right_arm="exact_belief_replay",
        )
    panel_payloads: dict[str, Any] = {}
    assay = config["decision"]["assay"]
    reader_gate = config["decision"]["reader"]
    panel_pass: dict[str, bool] = {}
    panel_inconclusive: dict[str, bool] = {}
    shortcut: dict[str, bool] = {}
    assay_t7_fail = False
    assay_headroom_fail = False
    for panel in PANELS:
        summaries = _bootstrap_metrics(metrics, cells, panel=panel, config=config)
        fresh_t7 = _belief_metrics(config, rows, panel=panel, arm="last_factual_win_t7")
        main_belief = _belief_metrics(config, rows, panel=panel, arm="reader_adapted_main")
        fresh_t7["ci_lower"] = summaries["fresh_win_t7_accuracy"]["ci_lower"]
        fresh_t7["ci_upper"] = summaries["fresh_win_t7_accuracy"]["ci_upper"]
        fresh_t7["independent_root_dyads"] = summaries["fresh_win_t7_accuracy"][
            "independent_root_dyads"
        ]
        t7_ok = (
            summaries["fresh_win_t7_accuracy"]["estimate"]
            >= float(assay["fresh_win_t7_accuracy_min"])
            and fresh_t7["ci_lower"] >= float(assay["fresh_win_t7_ci_lower_min"])
        )
        structured_ok = summaries["structured_oracle_exact_match"]["estimate"] >= float(
            assay["structured_oracle_exact_match_min"]
        )
        exact_replay_ok = summaries["exact_replay_match"]["estimate"] >= float(
            assay["exact_replay_match_min"]
        )
        headroom_ok = (
            summaries["exact_minus_level_reset"]["estimate"]
            >= float(assay["minimum_exact_minus_level_reset_l2_efficiency"])
            and summaries["exact_minus_level_reset"]["ci_lower"]
            > float(assay["exact_level_reset_ci_lower_must_exceed"])
            and summaries["exact_flipped_first_intent_disagreement"]["estimate"]
            >= float(assay["minimum_exact_flipped_first_intent_disagreement"])
        )
        primary_ok = (
            summaries["reader_minus_exact"]["estimate"]
            >= float(reader_gate["primary_point_min"])
            and summaries["reader_minus_exact"]["ci_lower"]
            >= float(reader_gate["primary_ci_lower_min"])
        )
        agreement_ok = (
            summaries["reader_exact_first_intent_agreement"]["estimate"]
            >= float(reader_gate["first_intent_agreement_point_min"])
            and summaries["reader_exact_first_intent_agreement"]["ci_lower"]
            >= float(reader_gate["first_intent_agreement_ci_lower_min"])
        )
        carry_ok = (
            summaries["reader_minus_level_reset"]["estimate"]
            >= float(reader_gate["reader_minus_level_reset_point_min"])
            and summaries["reader_minus_level_reset"]["ci_lower"]
            > float(reader_gate["reader_minus_level_reset_ci_lower_must_exceed"])
        )
        p2_ok = (
            summaries["p2_exact_first_intent_agreement"]["estimate"]
            >= float(reader_gate["p2_first_intent_agreement_point_min"])
            and summaries["p2_exact_first_intent_agreement"]["ci_lower"]
            >= float(reader_gate["p2_first_intent_agreement_ci_lower_min"])
        )
        tail_ok = (
            summaries["tail_exact_first_intent_agreement"]["estimate"]
            >= float(reader_gate["tail_masked_first_intent_agreement_point_min"])
            and summaries["tail_exact_first_intent_agreement"]["ci_lower"]
            >= float(reader_gate["tail_masked_first_intent_agreement_ci_lower_min"])
        )
        opposite_ok = (
            summaries["opposite_history_route_flip"]["estimate"]
            >= float(reader_gate["opposite_history_route_flip_point_min"])
            and summaries["opposite_history_route_flip"]["ci_lower"]
            >= float(reader_gate["opposite_history_route_flip_ci_lower_min"])
        )
        loso_ok = all(
            summaries[name]["estimate"]
            >= float(reader_gate["all_five_loso_primary_points_must_meet"])
            for name in summaries
            if name.startswith("loso_drop_")
        ) and sum(name.startswith("loso_drop_") for name in summaries) == 5
        shortcut[panel] = primary_ok and not (p2_ok and tail_ok)
        panel_pass[panel] = all(
            (
                t7_ok,
                structured_ok,
                exact_replay_ok,
                headroom_ok,
                primary_ok,
                agreement_ok,
                carry_ok,
                p2_ok,
                tail_ok,
                opposite_ok,
                loso_ok,
            )
        )
        panel_inconclusive[panel] = (
            summaries["reader_minus_exact"]["ci_lower"]
            < float(reader_gate["primary_ci_lower_min"])
            and summaries["reader_minus_exact"]["ci_upper"]
            >= float(reader_gate["primary_ci_lower_min"])
        )
        assay_t7_fail = assay_t7_fail or not (t7_ok and structured_ok and exact_replay_ok)
        assay_headroom_fail = assay_headroom_fail or not headroom_ok
        gates = {
            "fresh_win_t7": t7_ok,
            "structured_history_oracle": structured_ok,
            "exact_replay": exact_replay_ok,
            "belief_headroom": headroom_ok,
            "primary_noninferiority": primary_ok,
            "first_intent_agreement": agreement_ok,
            "reader_carry_over_reset": carry_ok,
            "p2_causal_cut": p2_ok,
            "postfeedback_tail_mask": tail_ok,
            "opposite_history_route_flip": opposite_ok,
            "five_loso": loso_ok,
        }
        panel_payloads[panel] = {
            "status": "PASS" if panel_pass[panel] else "FAIL",
            "primary": summaries["reader_minus_exact"],
            "metrics": summaries,
            "belief_metrics": {
                "reader_adapted_main": main_belief,
                "last_factual_win_t7": fresh_t7,
            },
            "arms": _arm_summary(
                config,
                rows,
                panel=panel,
                bootstrapped=summaries,
            ),
            "factor_cell_heterogeneity": _factor_cell_heterogeneity(
                metrics["reader_minus_exact"],
                cells,
                panel=panel,
            ),
            "gates": gates,
            "gate_pass_count": sum(gates.values()),
            "gate_total": len(gates),
        }
    validity_value = dict(validity)
    validity_ok = validity_value.get("status") == "PASS"
    state = _select_final_state(
        validity_ok=validity_ok,
        assay_t7_fail=assay_t7_fail,
        assay_headroom_fail=assay_headroom_fail,
        shortcut=shortcut,
        panel_inconclusive=panel_inconclusive,
        panel_pass=panel_pass,
    )
    supported = []
    if state == "QUALIFIED_STAGE1B_REPLAY":
        supported.append(str(config["scope"]["highest_claim"]))
    return {
        "protocol_id": PROTOCOL_ID,
        "final_run_state": state,
        "overall_status": "QUALIFIED" if state == "QUALIFIED_STAGE1B_REPLAY" else state,
        "validity": validity_value,
        "denominator": denominator,
        "panels": panel_payloads,
        "supported_claims": supported,
        "unsupported_claims": list(config["scope"]["excluded"]),
        "next_step": (
            config["handoff"]["next_stage_only_if_qualified"]
            if state == "QUALIFIED_STAGE1B_REPLAY"
            else "diagnose the registered failure stage; do not start Stage 1B-live"
        ),
    }
