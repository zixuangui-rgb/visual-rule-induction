"""Exact environment replay, F1 top-2 selection, and aggregate F2 report."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from switchdoor_stage7p.model_manifest import validate_model_manifest
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb
from switchdoor_three_level.solver import shortest_plan

from .config import PROTOCOL_ID, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .design import method_config, validate_roster, validate_roster_shape
from .screening import validate_family_lock

TOP2_SCHEMA = "switchdoor-stage7f-f1-top2-lock-v1"
REPORT_SCHEMA = "switchdoor-stage7f-development-result-v1"
TRACE_FIELDS = {
    "schema",
    "protocol_id",
    "phase",
    "row_id",
    "root_id",
    "mapping",
    "base_family_id",
    "method_id",
    "method_config_sha256",
    "execution_stack_sha256",
    "model_manifest_sha256",
    "roster_sha256",
    "wall_time_seconds",
    "levels",
}
LEVEL_FIELDS = {
    "level_id",
    "oracle_shortest_length",
    "action_cap",
    "completed",
    "decisions",
}
DECISION_FIELDS = {
    "schema",
    "decision_index",
    "before_rgb_sha256",
    "native_selected_action",
    "executed_action",
    "after_rgb_sha256",
    "terminated",
    "logical_node_count",
    "physical_predictor_edge_count",
    "query_trace_sha256",
    "model_output_failure",
    "failure_reason",
    "guard",
    "feedback_updated",
    "feedback_readout_count",
    "feedback_output_failure",
    "feedback_failure_reason",
}
SUMMARY_FIELDS = {
    "root_count",
    "root_first_full_completion",
    "root_first_penalized_cost",
    "root_first_cap_rate",
    "root_first_predictor_nodes",
    "root_first_model_failure_count",
    "root_first_feedback_failure_count",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _finite_nonnegative(value: Any, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
    ):
        _fail(f"{label} must be finite and non-negative")
    return float(value)


def _root_records(root_plan: Mapping[str, Any], *, phase: str) -> dict[str, Mapping[str, Any]]:
    key = "development_roots" if phase == "f1" else "confirmation_roots"
    roots = root_plan.get(key)
    if not isinstance(roots, list):
        _fail(f"{phase} root split is malformed")
    result = {}
    for root in roots:
        if not isinstance(root, Mapping) or not isinstance(root.get("root_id"), str):
            _fail(f"{phase} root record is malformed")
        if root["root_id"] in result:
            _fail(f"{phase} root identity is duplicated")
        result[root["root_id"]] = root
    return result


def _validate_decision_shape(
    decision: Mapping[str, Any], *, index: int, max_nodes: int, method_id: str
) -> None:
    require_exact_fields(decision, DECISION_FIELDS, label="light decision")
    native = decision.get("native_selected_action")
    executed = decision.get("executed_action")
    logical = decision.get("logical_node_count")
    physical = decision.get("physical_predictor_edge_count")
    if (
        decision.get("schema") != "switchdoor-stage7f-light-decision-v1"
        or decision.get("decision_index") != index
        or not isinstance(native, int)
        or isinstance(native, bool)
        or not 0 <= native < 5
        or not isinstance(executed, int)
        or isinstance(executed, bool)
        or not 0 <= executed < 5
        or not isinstance(logical, int)
        or isinstance(logical, bool)
        or not 0 <= logical <= max_nodes
        or not isinstance(physical, int)
        or isinstance(physical, bool)
        or not 0 <= physical <= logical + 1
        or not isinstance(decision.get("terminated"), bool)
        or not isinstance(decision.get("model_output_failure"), bool)
        or not isinstance(decision.get("feedback_updated"), bool)
        or not isinstance(decision.get("feedback_output_failure"), bool)
        or decision.get("feedback_readout_count") not in {0, 1}
    ):
        _fail("light decision contains an invalid action, budget, or state field")
    if decision["model_output_failure"]:
        if executed != 0 or not isinstance(decision.get("failure_reason"), str):
            _fail("model-output failure did not execute registered fallback action zero")
    elif decision.get("failure_reason") is not None:
        _fail("successful decision carries a failure reason")
    if decision["feedback_output_failure"]:
        if decision["feedback_updated"] or not isinstance(
            decision.get("feedback_failure_reason"), str
        ):
            _fail("feedback-output failure lacks a reason or claims a successful update")
    elif decision.get("feedback_failure_reason") is not None:
        _fail("successful/unused feedback carries a failure reason")
    if method_id not in {"online_error_gate_h1_h3", "aspiration_history_h3"} and (
        decision["feedback_updated"]
        or decision["feedback_output_failure"]
        or decision["feedback_readout_count"]
    ):
        _fail("static planner claims an online feedback event")
    if method_id == "online_error_gate_h1_h3" and decision["feedback_readout_count"] != 0:
        _fail("online error gate claims an aspiration feedback readout")
    require_sha256(decision.get("before_rgb_sha256"), label="before RGB")
    require_sha256(decision.get("after_rgb_sha256"), label="after RGB")
    require_sha256(decision.get("query_trace_sha256"), label="query trace")


def _replay_trace(
    trace: Mapping[str, Any], *, design_row: Mapping[str, Any], root: Mapping[str, Any]
) -> dict[str, Any]:
    require_exact_fields(trace, TRACE_FIELDS, label="light episode trace")
    if (
        trace.get("schema") != "switchdoor-stage7f-light-episode-trace-v1"
        or trace.get("protocol_id") != PROTOCOL_ID
        or any(
            trace.get(field) != design_row[field]
            for field in (
                "row_id",
                "root_id",
                "mapping",
                "base_family_id",
                "method_id",
                "method_config_sha256",
                "execution_stack_sha256",
            )
        )
        or trace.get("phase") != design_row["phase"]
        or trace.get("roster_sha256") is None
    ):
        _fail("light trace identity differs from its registered row")
    wall = _finite_nonnegative(trace.get("wall_time_seconds"), label="trace wall time")
    mapping = SwitchMapping(trace["mapping"])
    rule = Rule(mapping)
    levels = trace.get("levels")
    if not isinstance(levels, list) or len(levels) != 2:
        _fail("episode trace must contain L2 and L3")
    completed_levels = 0
    penalized_cost = 0
    cap_count = 0
    logical_nodes = 0
    physical_edges = 0
    failure_count = 0
    feedback_readouts = 0
    feedback_failures = 0
    render_config = load_environment_config()["render"]
    for level, expected_level in zip(levels, ("L2", "L3"), strict=True):
        if not isinstance(level, Mapping):
            _fail("episode level is malformed")
        require_exact_fields(level, LEVEL_FIELDS, label="episode level")
        spec = WorldSpec.from_grid(root[f"{expected_level.lower()}_materialized_rows"])
        oracle = shortest_plan(spec, rule)
        if oracle is None or not oracle:
            _fail("bound root is not solvable")
        cap = 3 * len(oracle)
        decisions = level.get("decisions")
        if (
            level.get("level_id") != expected_level
            or level.get("oracle_shortest_length") != len(oracle)
            or level.get("action_cap") != cap
            or not isinstance(level.get("completed"), bool)
            or not isinstance(decisions, list)
            or len(decisions) > cap
        ):
            _fail("episode level metadata or action cap is invalid")
        state = initial_state(spec)
        for index, decision in enumerate(decisions):
            if not isinstance(decision, Mapping):
                _fail("episode decision is malformed")
            _validate_decision_shape(
                decision,
                index=index,
                max_nodes=int(method_config(trace["method_id"])["max_nodes"]),
                method_id=trace["method_id"],
            )
            before_rgb = render_rgb(spec, state, render_config)
            if hashlib_sha256(before_rgb) != decision["before_rgb_sha256"]:
                _fail("decision before-RGB identity fails exact environment replay")
            state = step(spec, state, ACTIONS[decision["executed_action"]], rule)
            after_rgb = render_rgb(spec, state, render_config)
            if (
                hashlib_sha256(after_rgb) != decision["after_rgb_sha256"]
                or decision["terminated"] is not state.terminated
            ):
                _fail("decision action or next state fails exact environment replay")
            if state.terminated and index != len(decisions) - 1:
                _fail("episode contains actions after termination")
            logical_nodes += decision["logical_node_count"]
            physical_edges += decision["physical_predictor_edge_count"]
            failure_count += int(decision["model_output_failure"])
            feedback_readouts += decision["feedback_readout_count"]
            feedback_failures += int(decision["feedback_output_failure"])
        if level["completed"] is not state.terminated:
            _fail("claimed level completion differs from exact replay")
        if state.terminated:
            completed_levels += 1
            penalized_cost += len(decisions)
        else:
            if len(decisions) != cap:
                _fail("incomplete level does not retain its complete fixed denominator")
            cap_count += 1
            penalized_cost += cap
    return {
        "row_id": trace["row_id"],
        "root_id": trace["root_id"],
        "mapping": trace["mapping"],
        "method_id": trace["method_id"],
        "full_two_level_completion": completed_levels == 2,
        "completed_levels": completed_levels,
        "episode_penalized_primitive_action_cost": penalized_cost,
        "cap_rate": cap_count / 2,
        "predictor_node_count": logical_nodes,
        "physical_predictor_edge_count": physical_edges,
        "model_output_failure_count": failure_count,
        "feedback_readout_count": feedback_readouts,
        "feedback_output_failure_count": feedback_failures,
        "wall_time_seconds": wall,
    }


def hashlib_sha256(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


def replay_trace_set(
    traces: Sequence[Mapping[str, Any]],
    *,
    roster: Mapping[str, Any],
    root_plan: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    phase: str,
) -> list[dict[str, Any]]:
    design = validate_roster_shape(roster, phase=phase)
    model = validate_model_manifest(model_manifest)
    if design["model_manifest_sha256"] != model["model_manifest_sha256"]:
        _fail("trace roster and frozen model manifest do not cross-bind")
    expected = {row["row_id"]: row for row in design["rows"]}
    roots = _root_records(root_plan, phase=phase)
    if len(traces) != len(expected):
        _fail(f"{phase} trace fixed denominator is incomplete")
    observed = {}
    for trace in traces:
        row_id = trace.get("row_id")
        if row_id not in expected or row_id in observed:
            _fail(f"{phase} trace is missing, duplicate, or extra")
        if trace.get("model_manifest_sha256") != model["model_manifest_sha256"]:
            _fail("trace model identity changed")
        if trace.get("roster_sha256") != design["roster_sha256"]:
            _fail("trace roster identity changed")
        root_id = expected[str(row_id)]["root_id"]
        if root_id not in roots:
            _fail("trace root is outside the precommitted split")
        observed[str(row_id)] = _replay_trace(
            trace, design_row=expected[str(row_id)], root=roots[root_id]
        )
    return [observed[row_id] for row_id in sorted(observed)]


def _root_first_summaries(
    outcomes: Sequence[Mapping[str, Any]], *, expected_roots: int
) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], dict[str, float]]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in outcomes:
        grouped[(str(row["root_id"]), str(row["method_id"]))].append(row)
    root_rows: dict[tuple[str, str], dict[str, float]] = {}
    for key, values in grouped.items():
        if len(values) != 2 or {row["mapping"] for row in values} != {
            "same_color",
            "cross_color",
        }:
            _fail("root-method aggregate must contain exactly both mappings")
        root_rows[key] = {
            "completion": statistics.fmean(
                float(row["full_two_level_completion"]) for row in values
            ),
            "cost": statistics.fmean(
                float(row["episode_penalized_primitive_action_cost"]) for row in values
            ),
            "cap_rate": statistics.fmean(float(row["cap_rate"]) for row in values),
            "nodes": statistics.fmean(float(row["predictor_node_count"]) for row in values),
            "failures": statistics.fmean(
                float(row["model_output_failure_count"]) for row in values
            ),
            "feedback_failures": statistics.fmean(
                float(row["feedback_output_failure_count"]) for row in values
            ),
        }
    by_method: dict[str, list[Mapping[str, float]]] = defaultdict(list)
    for (_root_id, method_id), row in root_rows.items():
        by_method[method_id].append(row)
    summaries = {}
    for method_id, rows in by_method.items():
        if len(rows) != expected_roots:
            _fail("method summary has the wrong independent-root denominator")
        summaries[method_id] = {
            "root_count": expected_roots,
            "root_first_full_completion": statistics.fmean(row["completion"] for row in rows),
            "root_first_penalized_cost": statistics.fmean(row["cost"] for row in rows),
            "root_first_cap_rate": statistics.fmean(row["cap_rate"] for row in rows),
            "root_first_predictor_nodes": statistics.fmean(row["nodes"] for row in rows),
            "root_first_model_failure_count": statistics.fmean(row["failures"] for row in rows),
            "root_first_feedback_failure_count": statistics.fmean(
                row["feedback_failures"] for row in rows
            ),
        }
    return summaries, root_rows


def _rank(method_ids: Sequence[str], summaries: Mapping[str, Mapping[str, Any]]) -> list[str]:
    return sorted(
        method_ids,
        key=lambda method_id: (
            -float(summaries[method_id]["root_first_full_completion"]),
            float(summaries[method_id]["root_first_penalized_cost"]),
            float(summaries[method_id]["root_first_cap_rate"]),
            float(summaries[method_id]["root_first_predictor_nodes"]),
            method_id,
        ),
    )


def build_top2_lock(
    *,
    traces: Sequence[Mapping[str, Any]],
    roster: Mapping[str, Any],
    root_plan: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    family_lock: Mapping[str, Any],
) -> dict[str, Any]:
    family = validate_family_lock(family_lock)
    design = validate_roster(
        roster,
        phase="f1",
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family,
    )
    if design["family_lock_sha256"] != family["family_lock_sha256"] or design[
        "population_commitment_sha256"
    ] != population_commitment.get("population_commitment_sha256"):
        _fail("F1 sources do not cross-bind the F0/population lineage")
    outcomes = replay_trace_set(
        traces,
        roster=design,
        root_plan=root_plan,
        model_manifest=model_manifest,
        phase="f1",
    )
    summaries, _root_rows = _root_first_summaries(outcomes, expected_roots=8)
    roles = {row["method_id"]: row["role"] for row in design["rows"]}
    challengers = sorted(method_id for method_id, role in roles.items() if role == "challenger")
    if len(challengers) != 5:
        _fail("F1 must rank exactly five challengers")
    ranking = _rank(challengers, summaries)
    result = {
        "schema": TOP2_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "population_commitment_sha256": population_commitment["population_commitment_sha256"],
        "family_lock_sha256": family["family_lock_sha256"],
        "f1_roster_sha256": design["roster_sha256"],
        "f1_trace_set_sha256": canonical_sha256(sorted(traces, key=lambda row: row["row_id"])),
        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
        "episode_row_count": 112,
        "independent_root_count": 8,
        "candidate_summaries": summaries,
        "challenger_ranking": ranking,
        "top2_challenger_ids": ranking[:2],
    }
    result["top2_lock_sha256"] = canonical_sha256(result)
    return result


def _validate_summaries(value: Any, *, root_count: int, method_count: int) -> dict[str, Any]:
    if not isinstance(value, Mapping) or len(value) != method_count:
        _fail("candidate summaries have the wrong method count")
    result = {}
    for method_id, summary in value.items():
        if not isinstance(method_id, str) or not isinstance(summary, Mapping):
            _fail("candidate summary is malformed")
        require_exact_fields(summary, SUMMARY_FIELDS, label=f"summary {method_id}")
        if summary.get("root_count") != root_count:
            _fail("candidate summary has the wrong root count")
        for field in SUMMARY_FIELDS - {"root_count"}:
            number = _finite_nonnegative(summary.get(field), label=f"{method_id}.{field}")
            if field in {"root_first_full_completion", "root_first_cap_rate"} and number > 1:
                _fail(f"{method_id}.{field} must be a proportion in [0, 1]")
        result[method_id] = dict(summary)
    return result


def validate_top2_lock(
    value: Mapping[str, Any], *, family_lock: Mapping[str, Any]
) -> dict[str, Any]:
    family = validate_family_lock(family_lock)
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "population_commitment_sha256",
        "family_lock_sha256",
        "f1_roster_sha256",
        "f1_trace_set_sha256",
        "model_manifest_sha256",
        "episode_row_count",
        "independent_root_count",
        "candidate_summaries",
        "challenger_ranking",
        "top2_challenger_ids",
        "top2_lock_sha256",
    }
    require_exact_fields(value, fields, label="F1 top-2 lock")
    if (
        value.get("schema") != TOP2_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("episode_row_count") != 112
        or value.get("independent_root_count") != 8
        or value.get("population_commitment_sha256") != family["population_commitment_sha256"]
        or value.get("family_lock_sha256") != family["family_lock_sha256"]
        or value.get("model_manifest_sha256") != family["model_manifest_sha256"]
    ):
        _fail("F1 top-2 lock metadata is invalid")
    for field in (
        "population_commitment_sha256",
        "family_lock_sha256",
        "f1_roster_sha256",
        "f1_trace_set_sha256",
        "model_manifest_sha256",
    ):
        require_sha256(value.get(field), label=f"F1 lock {field}")
    summaries = _validate_summaries(value.get("candidate_summaries"), root_count=8, method_count=7)
    ranking = value.get("challenger_ranking")
    registered_challengers = {
        *family["selected_by_family"].values(),
        "online_error_gate_h1_h3",
        "aspiration_history_h3",
    }
    registered_methods = {
        "legacy_d2_mean4",
        "exhaustive_h3_mean4",
        *registered_challengers,
    }
    if (
        set(summaries) != registered_methods
        or not isinstance(ranking, list)
        or len(ranking) != 5
        or len(set(ranking)) != 5
        or set(ranking) != registered_challengers
        or ranking != _rank(ranking, summaries)
        or value.get("top2_challenger_ids") != ranking[:2]
    ):
        _fail("F1 challenger ranking/top-2 does not derive from the registered order")
    digest = require_sha256(value.get("top2_lock_sha256"), label="F1 top-2 lock")
    unsigned = dict(value)
    unsigned.pop("top2_lock_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("F1 top-2 lock digest does not match its content")
    return dict(value)


def validate_top2_lock_from_sources(
    value: Mapping[str, Any],
    *,
    traces: Sequence[Mapping[str, Any]],
    roster: Mapping[str, Any],
    root_plan: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    family_lock: Mapping[str, Any],
) -> dict[str, Any]:
    expected = build_top2_lock(
        traces=traces,
        roster=roster,
        root_plan=root_plan,
        model_manifest=model_manifest,
        population_commitment=population_commitment,
        family_lock=family_lock,
    )
    if validate_top2_lock(value, family_lock=family_lock) != expected:
        _fail("F1 top-2 lock is not the exact decision rebuilt from its sources")
    return dict(value)


def _mapping_summaries(
    outcomes: Sequence[Mapping[str, Any]], methods: Sequence[str]
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, list[str]]]:
    result: dict[str, dict[str, dict[str, float]]] = {}
    rankings: dict[str, list[str]] = {}
    for mapping in ("same_color", "cross_color"):
        method_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in outcomes:
            if row["mapping"] == mapping:
                method_rows[row["method_id"]].append(row)
        summaries: dict[str, dict[str, float]] = {}
        for method_id in methods:
            rows = method_rows[method_id]
            if len(rows) != 16:
                _fail("F2 mapping-method aggregate must contain exactly 16 roots")
            summaries[method_id] = {
                "full_completion": statistics.fmean(
                    float(row["full_two_level_completion"]) for row in rows
                ),
                "penalized_cost": statistics.fmean(
                    float(row["episode_penalized_primitive_action_cost"]) for row in rows
                ),
                "cap_rate": statistics.fmean(float(row["cap_rate"]) for row in rows),
                "predictor_nodes": statistics.fmean(
                    float(row["predictor_node_count"]) for row in rows
                ),
                "feedback_output_failures": statistics.fmean(
                    float(row["feedback_output_failure_count"]) for row in rows
                ),
            }
        result[mapping] = summaries
        rankings[mapping] = sorted(
            methods,
            key=lambda method_id: (
                -summaries[method_id]["full_completion"],
                summaries[method_id]["penalized_cost"],
                summaries[method_id]["cap_rate"],
                summaries[method_id]["predictor_nodes"],
                method_id,
            ),
        )
    return result, rankings


def _paired_bootstrap(
    *,
    root_rows: Mapping[tuple[str, str], Mapping[str, float]],
    challenger: str,
    anchor: str,
) -> dict[str, float]:
    roots = sorted(root_id for root_id, method_id in root_rows if method_id == anchor)
    if len(roots) != 16:
        _fail("F2 paired bootstrap requires exactly 16 roots")
    differences = [
        root_rows[(root_id, challenger)]["completion"] - root_rows[(root_id, anchor)]["completion"]
        for root_id in roots
    ]
    config = load_config()["statistics"]["bootstrap"]
    rng = random.Random(int(config["seed"]) ^ int(canonical_sha256(challenger)[:16], 16))
    draws = []
    for _ in range(int(config["draws"])):
        sample = [differences[rng.randrange(len(differences))] for _root in roots]
        draws.append(statistics.fmean(sample))
    draws.sort()
    lower_index = int((1.0 - float(config["confidence_level"])) / 2 * len(draws))
    upper_index = min(len(draws) - 1, len(draws) - 1 - lower_index)
    return {
        "estimate": statistics.fmean(differences),
        "ci_lower": draws[lower_index],
        "ci_upper": draws[upper_index],
    }


def _compute_ledger(outcomes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "episode_rows": len(outcomes),
        "wall_time_seconds_sum": sum(float(row["wall_time_seconds"]) for row in outcomes),
        "logical_predictor_nodes": sum(int(row["predictor_node_count"]) for row in outcomes),
        "physical_predictor_edges": sum(
            int(row["physical_predictor_edge_count"]) for row in outcomes
        ),
        "feedback_readouts": sum(int(row["feedback_readout_count"]) for row in outcomes),
        "model_output_failures": sum(int(row["model_output_failure_count"]) for row in outcomes),
        "feedback_output_failures": sum(
            int(row["feedback_output_failure_count"]) for row in outcomes
        ),
    }


def build_development_report(
    *,
    f2_traces: Sequence[Mapping[str, Any]],
    f2_roster: Mapping[str, Any],
    root_plan: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    family_lock: Mapping[str, Any],
    top2_lock: Mapping[str, Any],
) -> dict[str, Any]:
    family = validate_family_lock(family_lock)
    top2 = validate_top2_lock(top2_lock, family_lock=family)
    design = validate_roster(
        f2_roster,
        phase="f2",
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family,
        top2_lock=top2,
    )
    if (
        design["top2_lock_sha256"] != top2["top2_lock_sha256"]
        or design["family_lock_sha256"] != family["family_lock_sha256"]
        or design["population_commitment_sha256"]
        != population_commitment.get("population_commitment_sha256")
    ):
        _fail("F2 report sources do not cross-bind the F0/F1 lineage")
    outcomes = replay_trace_set(
        f2_traces,
        roster=design,
        root_plan=root_plan,
        model_manifest=model_manifest,
        phase="f2",
    )
    summaries, root_rows = _root_first_summaries(outcomes, expected_roots=16)
    methods = ["exhaustive_h3_mean4", *top2["top2_challenger_ids"]]
    if set(summaries) != set(methods):
        _fail("F2 trace set substituted a locked method")
    ranking = _rank(methods, summaries)
    winner = ranking[0]
    mapping_summaries, mapping_rankings = _mapping_summaries(outcomes, methods)
    intervals = {
        challenger: _paired_bootstrap(
            root_rows=root_rows,
            challenger=challenger,
            anchor="exhaustive_h3_mean4",
        )
        for challenger in top2["top2_challenger_ids"]
    }
    mapping_winner_agreement = (
        mapping_rankings["same_color"][0] == winner == mapping_rankings["cross_color"][0]
    )
    if winner == "exhaustive_h3_mean4":
        state = "H3_RETAINS_DEVELOPMENT_DEFAULT"
    elif (
        mapping_winner_agreement
        and intervals[winner]["ci_lower"] > 0
        and summaries[winner]["root_first_feedback_failure_count"] == 0
    ):
        state = "CHALLENGER_SELECTED_CONSISTENTLY"
    else:
        state = "CHALLENGER_SELECTED_WITH_HIGH_UNCERTAINTY"
    result = {
        "schema": REPORT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "formal_model_result": False,
        "population_commitment_sha256": population_commitment["population_commitment_sha256"],
        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
        "family_lock_sha256": family["family_lock_sha256"],
        "top2_lock_sha256": top2["top2_lock_sha256"],
        "f2_roster_sha256": design["roster_sha256"],
        "f2_trace_set_sha256": canonical_sha256(sorted(f2_traces, key=lambda row: row["row_id"])),
        "fixed_denominators": {
            "f0_screen_rows": 1152,
            "f1_episode_rows": 112,
            "f2_episode_rows": 96,
        },
        "f0_family_winners": family["selected_by_family"],
        "f1_top2": top2["top2_challenger_ids"],
        "f2_root_first_aggregates": summaries,
        "mapping_stratified_aggregates": mapping_summaries,
        "mapping_rankings": mapping_rankings,
        "mapping_winner_agreement": mapping_winner_agreement,
        "paired_completion_intervals_vs_h3": intervals,
        "development_ranking": ranking,
        "development_winner": winner,
        "result_state": state,
        "compute_ledger": {
            "scope": "f2_only",
            "f2": _compute_ledger(outcomes),
        },
        "incident_counts": {
            "f2_model_output_failures": sum(
                int(row["model_output_failure_count"]) for row in outcomes
            ),
            "f2_feedback_output_failures": sum(
                int(row["feedback_output_failure_count"]) for row in outcomes
            ),
        },
        "claim_boundary": load_config()["claim_boundary"],
    }
    result["report_sha256"] = canonical_sha256(result)
    return result


__all__ = [
    "build_development_report",
    "build_top2_lock",
    "replay_trace_set",
    "validate_top2_lock",
    "validate_top2_lock_from_sources",
]
