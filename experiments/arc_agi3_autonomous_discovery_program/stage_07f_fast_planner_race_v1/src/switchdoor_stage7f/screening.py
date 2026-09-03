"""One-seed, root-first F0 family screening without per-node receipts."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from switchdoor_stage7p.config import method_specs as upstream_method_specs
from switchdoor_stage7p.model_manifest import mean4_stack_sha256, validate_model_manifest
from switchdoor_stage7p.planner import NodeProvider, SharedNodeCache, plan_action

from .config import (
    PROTOCOL_ID,
    family_candidates,
    scientific_config_sha256,
    static_method_ids,
)
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256

ROW_SCHEMA = "switchdoor-stage7f-f0-screen-row-v1"
LOCK_SCHEMA = "switchdoor-stage7f-f0-family-lock-v1"
ROW_FIELDS = {
    "schema",
    "protocol_id",
    "row_id",
    "root_id",
    "snapshot_id",
    "mapping",
    "level_id",
    "snapshot_rank",
    "method_id",
    "planner_seed",
    "model_manifest_sha256",
    "execution_stack_sha256",
    "selected_action",
    "exact_action_regret",
    "exact_optimal_action",
    "logical_node_count",
    "model_output_failure",
    "query_trace_sha256",
}
SUMMARY_FIELDS = {
    "root_count",
    "root_first_mean_exact_action_regret",
    "root_first_optimal_action_rate",
    "root_first_logical_nodes",
    "root_first_model_failure_rate",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def deterministic_seed(*parts: str | int) -> int:
    digest = canonical_sha256({"protocol_id": PROTOCOL_ID, "rng_domain": list(parts)})
    return int(digest[:16], 16)


def run_snapshot_methods(
    *,
    snapshot_identity: Mapping[str, Any],
    exact_action_costs: Sequence[int],
    provider: NodeProvider,
    model_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Run nine planners; private exact costs are used only after action selection."""

    public_fields = {"snapshot_id", "root_id", "mapping", "level_id", "rank"}
    require_exact_fields(snapshot_identity, public_fields, label="planner-visible F0 identity")
    if len(exact_action_costs) != 5 or any(
        not isinstance(cost, int) or isinstance(cost, bool) or cost <= 0
        for cost in exact_action_costs
    ):
        _fail("F0 scorer-private exact action costs are malformed")
    model = validate_model_manifest(model_manifest)
    stack_sha = mean4_stack_sha256(model, "c0")
    shared = SharedNodeCache(provider)
    rows: list[dict[str, Any]] = []
    for method_id in static_method_ids():
        seed = deterministic_seed(
            "f0",
            str(snapshot_identity["root_id"]),
            str(snapshot_identity["snapshot_id"]),
            method_id,
        )
        plan = plan_action(method_id, shared.get, seed=seed)
        selected = plan.selected_action
        identity = {"snapshot_id": snapshot_identity["snapshot_id"], "method_id": method_id}
        regret = exact_action_costs[selected] - min(exact_action_costs)
        rows.append(
            {
                "schema": ROW_SCHEMA,
                "protocol_id": PROTOCOL_ID,
                "row_id": f"s7f_f0_{canonical_sha256(identity)[:24]}",
                "root_id": snapshot_identity["root_id"],
                "snapshot_id": snapshot_identity["snapshot_id"],
                "mapping": snapshot_identity["mapping"],
                "level_id": snapshot_identity["level_id"],
                "snapshot_rank": snapshot_identity["rank"],
                "method_id": method_id,
                "planner_seed": seed,
                "model_manifest_sha256": model["model_manifest_sha256"],
                "execution_stack_sha256": stack_sha,
                "selected_action": selected,
                "exact_action_regret": regret,
                "exact_optimal_action": regret == 0,
                "logical_node_count": plan.logical_node_count,
                "model_output_failure": plan.model_output_failure,
                "query_trace_sha256": plan.query_trace_sha256,
            }
        )
    return rows


def _expected_rows(
    snapshot_manifest: Mapping[str, Any],
) -> dict[str, tuple[Mapping[str, Any], str]]:
    expected: dict[str, tuple[Mapping[str, Any], str]] = {}
    for snapshot in snapshot_manifest["snapshots"]:
        for method_id in static_method_ids():
            identity = {"snapshot_id": snapshot["snapshot_id"], "method_id": method_id}
            row_id = f"s7f_f0_{canonical_sha256(identity)[:24]}"
            expected[row_id] = (snapshot, method_id)
    return expected


def validate_screen_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    snapshot_manifest: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    model = validate_model_manifest(model_manifest)
    snapshot_digest = require_sha256(
        snapshot_manifest.get("snapshot_manifest_sha256"), label="F0 snapshot manifest"
    )
    unsigned_snapshot = dict(snapshot_manifest)
    unsigned_snapshot.pop("snapshot_manifest_sha256", None)
    commitment_digest = require_sha256(
        population_commitment.get("population_commitment_sha256"),
        label="population commitment",
    )
    unsigned_commitment = dict(population_commitment)
    unsigned_commitment.pop("population_commitment_sha256", None)
    if (
        snapshot_manifest.get("schema") != "switchdoor-stage7f-private-snapshot-manifest-v1"
        or snapshot_manifest.get("protocol_id") != PROTOCOL_ID
        or not isinstance(snapshot_manifest.get("snapshots"), list)
        or len(snapshot_manifest["snapshots"]) != 128
        or canonical_sha256(unsigned_snapshot) != snapshot_digest
        or population_commitment.get("schema") != "switchdoor-stage7f-population-commitment-v1"
        or population_commitment.get("protocol_id") != PROTOCOL_ID
        or canonical_sha256(unsigned_commitment) != commitment_digest
        or snapshot_manifest.get("snapshot_manifest_sha256")
        != population_commitment.get("snapshot_manifest_sha256")
        or model["model_manifest_sha256"] != population_commitment.get("model_manifest_sha256")
    ):
        _fail("F0 sources do not match the pre-model population commitment")
    expected = _expected_rows(snapshot_manifest)
    if len(expected) != 1_152 or len(rows) != len(expected):
        _fail("F0 fixed denominator is incomplete")
    stack_sha = mean4_stack_sha256(model, "c0")
    observed: dict[str, dict[str, Any]] = {}
    for row in rows:
        require_exact_fields(row, ROW_FIELDS, label="F0 screen row")
        row_id = row.get("row_id")
        if (
            row.get("schema") != ROW_SCHEMA
            or row.get("protocol_id") != PROTOCOL_ID
            or row_id not in expected
            or row_id in observed
        ):
            _fail("F0 row is missing, duplicate, extra, or has wrong metadata")
        snapshot, method_id = expected[str(row_id)]
        selected = row.get("selected_action")
        nodes = row.get("logical_node_count")
        if (
            row.get("root_id") != snapshot["root_id"]
            or row.get("snapshot_id") != snapshot["snapshot_id"]
            or row.get("mapping") != snapshot["mapping"]
            or row.get("level_id") != snapshot["level_id"]
            or row.get("snapshot_rank") != snapshot["rank"]
            or row.get("method_id") != method_id
            or not isinstance(selected, int)
            or isinstance(selected, bool)
            or not 0 <= selected < 5
            or not isinstance(nodes, int)
            or isinstance(nodes, bool)
            or not 0 <= nodes <= int(upstream_method_specs()[method_id]["max_nodes"])
            or not isinstance(row.get("model_output_failure"), bool)
            or row.get("model_manifest_sha256") != model["model_manifest_sha256"]
            or row.get("execution_stack_sha256") != stack_sha
        ):
            _fail("F0 row identity, model, action, or budget field is invalid")
        expected_seed = deterministic_seed(
            "f0", snapshot["root_id"], snapshot["snapshot_id"], method_id
        )
        if row.get("planner_seed") != expected_seed:
            _fail("F0 planner seed changed")
        if row["model_output_failure"] and selected != 0:
            _fail("F0 model-output failure did not use registered action zero")
        costs = snapshot["exact_action_costs"]
        regret = costs[selected] - min(costs)
        if row.get("exact_action_regret") != regret or row.get("exact_optimal_action") is not (
            regret == 0
        ):
            _fail("F0 private score does not rebuild from the selected action")
        require_sha256(row.get("query_trace_sha256"), label="F0 query trace")
        observed[str(row_id)] = dict(row)
    return [observed[row_id] for row_id in sorted(observed)]


def _root_first_summaries(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["root_id"]), str(row["method_id"]))].append(row)
    root_rows: list[dict[str, Any]] = []
    for (root_id, method_id), values in grouped.items():
        if len(values) != 16:
            _fail("each F0 root-method cell must contain 16 nested snapshots")
        root_rows.append(
            {
                "root_id": root_id,
                "method_id": method_id,
                "regret": statistics.fmean(float(row["exact_action_regret"]) for row in values),
                "optimal": statistics.fmean(float(row["exact_optimal_action"]) for row in values),
                "nodes": statistics.fmean(float(row["logical_node_count"]) for row in values),
                "failures": statistics.fmean(float(row["model_output_failure"]) for row in values),
            }
        )
    by_method: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in root_rows:
        by_method[str(row["method_id"])].append(row)
    if set(by_method) != set(static_method_ids()):
        _fail("F0 method roster is incomplete")
    summaries = {}
    for method_id, values in by_method.items():
        if len(values) != 8:
            _fail("every F0 method must contain exactly eight independent roots")
        summaries[method_id] = {
            "root_count": 8,
            "root_first_mean_exact_action_regret": statistics.fmean(
                float(row["regret"]) for row in values
            ),
            "root_first_optimal_action_rate": statistics.fmean(
                float(row["optimal"]) for row in values
            ),
            "root_first_logical_nodes": statistics.fmean(float(row["nodes"]) for row in values),
            "root_first_model_failure_rate": statistics.fmean(
                float(row["failures"]) for row in values
            ),
        }
    return summaries


def _family_ranking(family: str, summaries: Mapping[str, Mapping[str, Any]]) -> list[str]:
    candidates = family_candidates()[family]
    return sorted(
        candidates,
        key=lambda method_id: (
            float(summaries[method_id]["root_first_mean_exact_action_regret"]),
            -float(summaries[method_id]["root_first_optimal_action_rate"]),
            float(summaries[method_id]["root_first_logical_nodes"]),
            method_id,
        ),
    )


def build_family_lock(
    *,
    screen_rows: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    rows = validate_screen_rows(
        screen_rows,
        snapshot_manifest=snapshot_manifest,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
    )
    summaries = _root_first_summaries(rows)
    rankings = {family: _family_ranking(family, summaries) for family in family_candidates()}
    result = {
        "schema": LOCK_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "population_commitment_sha256": population_commitment["population_commitment_sha256"],
        "snapshot_manifest_sha256": snapshot_manifest["snapshot_manifest_sha256"],
        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
        "screen_row_set_sha256": canonical_sha256(rows),
        "screen_row_count": len(rows),
        "independent_root_count": 8,
        "method_summaries": summaries,
        "family_rankings": rankings,
        "selected_by_family": {family: ranking[0] for family, ranking in rankings.items()},
    }
    result["family_lock_sha256"] = canonical_sha256(result)
    return result


def validate_family_lock(value: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "population_commitment_sha256",
        "snapshot_manifest_sha256",
        "model_manifest_sha256",
        "screen_row_set_sha256",
        "screen_row_count",
        "independent_root_count",
        "method_summaries",
        "family_rankings",
        "selected_by_family",
        "family_lock_sha256",
    }
    require_exact_fields(value, fields, label="F0 family lock")
    if (
        value.get("schema") != LOCK_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("screen_row_count") != 1_152
        or value.get("independent_root_count") != 8
    ):
        _fail("F0 family-lock metadata is invalid")
    for field in (
        "population_commitment_sha256",
        "snapshot_manifest_sha256",
        "model_manifest_sha256",
        "screen_row_set_sha256",
    ):
        require_sha256(value.get(field), label=f"F0 lock {field}")
    summaries = value.get("method_summaries")
    if not isinstance(summaries, Mapping) or set(summaries) != set(static_method_ids()):
        _fail("F0 family lock lacks all nine method summaries")
    for method_id, summary in summaries.items():
        if not isinstance(summary, Mapping):
            _fail("F0 method summary is malformed")
        require_exact_fields(summary, SUMMARY_FIELDS, label=f"F0 summary {method_id}")
        if summary.get("root_count") != 8:
            _fail("F0 method summary has the wrong independent-root count")
        for field in SUMMARY_FIELDS - {"root_count"}:
            number = summary.get(field)
            if (
                isinstance(number, bool)
                or not isinstance(number, (int, float))
                or not math.isfinite(float(number))
                or float(number) < 0
                or (
                    field
                    in {
                        "root_first_optimal_action_rate",
                        "root_first_model_failure_rate",
                    }
                    and float(number) > 1
                )
            ):
                _fail("F0 method summary contains an invalid statistic")
    expected_rankings = {
        family: _family_ranking(family, summaries) for family in family_candidates()
    }
    if value.get("family_rankings") != expected_rankings or value.get("selected_by_family") != {
        family: ranking[0] for family, ranking in expected_rankings.items()
    }:
        _fail("F0 family winners do not derive from the registered root-first order")
    digest = require_sha256(value.get("family_lock_sha256"), label="F0 family lock")
    unsigned = dict(value)
    unsigned.pop("family_lock_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("F0 family-lock digest does not match its content")
    return dict(value)


def validate_family_lock_from_sources(
    value: Mapping[str, Any],
    *,
    screen_rows: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    expected = build_family_lock(
        screen_rows=screen_rows,
        snapshot_manifest=snapshot_manifest,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
    )
    if validate_family_lock(value) != expected:
        _fail("F0 family lock is not the exact decision rebuilt from its sources")
    return dict(value)


__all__ = [
    "build_family_lock",
    "deterministic_seed",
    "run_snapshot_methods",
    "validate_family_lock",
    "validate_family_lock_from_sources",
    "validate_screen_rows",
]
