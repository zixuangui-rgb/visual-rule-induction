"""One root-first paired confirmation analysis and aggregate-only result capsule."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .config import PROTOCOL_ID, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .design import method_config, validate_roster
from .population import validate_selection_exclusion_union_from_sources
from .replay import replay_all, trace_set_sha256
from .screening import validate_shortlist_lock_from_sources
from .selection import (
    validate_outcomes,
    validate_selection_lock,
    validate_selection_lock_from_sources,
)

SCORE_SCHEMA = "switchdoor-stage7p-confirmation-score-v1"
CAPSULE_SCHEMA = "switchdoor-stage7p-aggregate-result-capsule-v1"
RESULT_STATES = {
    "INVALID_EXECUTION_CONTRACT",
    "VALID_NO_CONFIRMED_PLANNER_GAIN",
    "VALID_COST_POINT_ESTIMATE_ONLY",
    "VALID_COMPLETION_GAIN_COST_UNCONFIRMED",
    "CONFIRMED_SELECTED_PLANNER_COMPLETION_GAIN",
}
ANCHOR_METHODS = {"legacy_d2_mean4", "exhaustive_h3_mean4"}
INFERENCE_SCOPE = "averaged_over_registered_two_mappings_and_three_fixed_base_families"
DENOMINATOR = {
    "independent_roots": 96,
    "mappings_per_root": 2,
    "base_families_per_root": 3,
    "methods_per_block": 3,
    "episode_rows_expected_observed": [1728, 1728],
}
CELL_FIELDS = {
    "method_id",
    "mapping",
    "base_family_id",
    "completion",
    "cost",
    "cap_rate",
    "predictor_nodes",
    "model_output_failures",
}
CONTRAST_FIELDS = {
    "estimate",
    "ci",
    "independent_root_count",
    "draws",
    "confidence_level",
}
CONTRAST_KEYS = {
    "primary_selected_challenger_minus_h3_completion",
    "secondary_selected_challenger_minus_legacy_completion",
    "descriptive_h3_minus_legacy_completion",
    "secondary_h3_minus_selected_challenger_cost",
}
PRIVATE_ROOT_CONTRAST_FIELDS = {"root_id", *CONTRAST_KEYS}
COMPLETION_CONTRAST_KEYS = CONTRAST_KEYS - {"secondary_h3_minus_selected_challenger_cost"}
REQUIRED_INCIDENT_FIELDS = {
    "scientific_deviation_count",
    "unresolved_validity_threat_count",
    "unresolved_infrastructure_interruption_count",
}
PROVENANCE_FIELDS = {
    "model_manifest_sha256",
    "confirmation_root_manifest_sha256",
    "confirmation_roster_sha256",
    "selection_lock_sha256",
    "raw_trace_set_sha256",
    "score_sha256",
}
COMPUTE_LEDGER_FIELDS = {
    "hardware_summary",
    "software_summary",
    "wall_time_seconds_by_phase",
    "gpu_hours_total",
    "infrastructure_retry_count",
    "runtime_adaptations",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values or not 0 <= probability <= 1:
        _fail("bootstrap quantile input is invalid")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _paired_bootstrap(values: Sequence[float]) -> dict[str, Any]:
    config = load_config()["statistics"]["bootstrap"]
    rng = random.Random(config["seed"])
    count = len(values)
    draws = [
        statistics.fmean(values[rng.randrange(count)] for _ in range(count))
        for _ in range(config["draws"])
    ]
    alpha = 1.0 - float(config["confidence_level"])
    return {
        "estimate": statistics.fmean(values),
        "ci": [_quantile(draws, alpha / 2), _quantile(draws, 1 - alpha / 2)],
        "independent_root_count": count,
        "draws": config["draws"],
        "confidence_level": config["confidence_level"],
    }


def _finite_number(value: Any, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        _fail(f"{label} must be finite")
    return float(value)


def _nonnegative_number(value: Any, *, label: str) -> float:
    result = _finite_number(value, label=label)
    if result < 0:
        _fail(f"{label} must be non-negative")
    return result


def _rate(value: Any, *, label: str) -> float:
    result = _nonnegative_number(value, label=label)
    if result > 1.0:
        _fail(f"{label} must lie in [0, 1]")
    return result


def _validate_denominator(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        _fail("confirmation denominator must be an object")
    require_exact_fields(value, set(DENOMINATOR), label="confirmation denominator")
    integer_fields = (
        "independent_roots",
        "mappings_per_root",
        "base_families_per_root",
        "methods_per_block",
    )
    rows = value.get("episode_rows_expected_observed")
    if (
        any(type(value.get(field)) is not int for field in integer_fields)
        or not isinstance(rows, list)
        or any(type(count) is not int for count in rows)
        or dict(value) != DENOMINATOR
    ):
        _fail("confirmation score fixed denominator is invalid")
    return dict(value)


def _validate_incidents(value: Any) -> dict[str, int]:
    if not isinstance(value, Mapping) or set(value) != REQUIRED_INCIDENT_FIELDS:
        _fail("confirmation incident ledger must contain exactly the registered counters")
    result: dict[str, int] = {}
    for key, count in value.items():
        if (
            not isinstance(key, str)
            or not key
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 0
        ):
            _fail("incident counts must use non-empty names and non-negative integers")
        result[key] = count
    if any(result[field] != 0 for field in REQUIRED_INCIDENT_FIELDS):
        _fail("formal confirmation has an unresolved execution or validity incident")
    return result


def _validate_contrasts(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping) or set(value) != CONTRAST_KEYS:
        _fail("confirmation score must contain exactly four registered contrasts")
    result: dict[str, dict[str, Any]] = {}
    for key in sorted(CONTRAST_KEYS):
        row = value[key]
        if not isinstance(row, Mapping):
            _fail(f"{key} contrast is malformed")
        require_exact_fields(row, CONTRAST_FIELDS, label=f"{key} contrast")
        estimate = _finite_number(row.get("estimate"), label=f"{key} estimate")
        ci = row.get("ci")
        if not isinstance(ci, list) or len(ci) != 2:
            _fail(f"{key} confidence interval is malformed")
        lower = _finite_number(ci[0], label=f"{key} CI lower")
        upper = _finite_number(ci[1], label=f"{key} CI upper")
        if lower > upper:
            _fail(f"{key} confidence interval is reversed")
        if key in COMPLETION_CONTRAST_KEYS and any(
            number < -1.0 or number > 1.0 for number in (estimate, lower, upper)
        ):
            _fail(f"{key} completion contrast lies outside [-1, 1]")
        if (
            type(row.get("independent_root_count")) is not int
            or row.get("independent_root_count") != 96
            or type(row.get("draws")) is not int
            or row.get("draws") != 10_000
            or isinstance(row.get("confidence_level"), bool)
            or not isinstance(row.get("confidence_level"), (int, float))
            or float(row["confidence_level"]) != 0.95
        ):
            _fail(f"{key} bootstrap contract changed")
        result[key] = {
            "estimate": estimate,
            "ci": [lower, upper],
            "independent_root_count": 96,
            "draws": 10_000,
            "confidence_level": 0.95,
        }
    return result


def _validate_private_root_contrasts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) != DENOMINATOR["independent_roots"]:
        _fail("server-private paired contrast input must contain exactly 96 roots")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in value:
        if not isinstance(row, Mapping):
            _fail("server-private paired contrast row is malformed")
        require_exact_fields(
            row, PRIVATE_ROOT_CONTRAST_FIELDS, label="server-private paired contrast row"
        )
        root_id = row.get("root_id")
        if not isinstance(root_id, str) or not root_id or root_id in seen:
            _fail("server-private paired contrast roots are malformed or duplicated")
        seen.add(root_id)
        normalized = {"root_id": root_id}
        for key in sorted(CONTRAST_KEYS):
            number = _finite_number(row.get(key), label=f"{key} private root contrast")
            if key in COMPLETION_CONTRAST_KEYS and not -1.0 <= number <= 1.0:
                _fail(f"{key} private root contrast lies outside [-1, 1]")
            normalized[key] = number
        rows.append(normalized)
    if [row["root_id"] for row in rows] != sorted(seen):
        _fail("server-private paired contrast rows must use canonical root order")
    return rows


def _validate_bootstrap_against_private_roots(
    contrasts: Mapping[str, Mapping[str, Any]], private_rows: Sequence[Mapping[str, Any]]
) -> None:
    for key in sorted(CONTRAST_KEYS):
        expected = _paired_bootstrap([float(row[key]) for row in private_rows])
        if dict(contrasts[key]) != expected:
            _fail(f"{key} bootstrap is not reproducible from its private paired-root input")


def _validate_cells(value: Any, *, selected_challenger_id: str) -> list[dict[str, Any]]:
    method_config(selected_challenger_id)
    if selected_challenger_id in ANCHOR_METHODS:
        _fail("selected challenger cannot be an anchor")
    if not isinstance(value, list) or len(value) != 18:
        _fail("confirmation score must contain exactly 18 method/mapping/base cells")
    methods = ANCHOR_METHODS | {selected_challenger_id}
    mappings = set(load_config()["population"]["confirmation"]["mappings"])
    bases = set(load_config()["confirmation"]["base_families"])
    expected = {
        (method, mapping, base) for method in methods for mapping in mappings for base in bases
    }
    observed: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in value:
        if not isinstance(row, Mapping):
            _fail("confirmation method cell is malformed")
        require_exact_fields(row, CELL_FIELDS, label="confirmation method cell")
        if any(
            not isinstance(row.get(field), str)
            for field in ("method_id", "mapping", "base_family_id")
        ):
            _fail("confirmation cell identity is malformed")
        key = (row.get("method_id"), row.get("mapping"), row.get("base_family_id"))
        if key not in expected or key in observed:
            _fail("confirmation cells are missing, duplicated, or unregistered")
        normalized = {
            "method_id": key[0],
            "mapping": key[1],
            "base_family_id": key[2],
            "completion": _rate(row.get("completion"), label="cell completion"),
            "cost": _nonnegative_number(row.get("cost"), label="cell cost"),
            "cap_rate": _rate(row.get("cap_rate"), label="cell cap rate"),
            "predictor_nodes": _nonnegative_number(
                row.get("predictor_nodes"), label="cell predictor nodes"
            ),
            "model_output_failures": _nonnegative_number(
                row.get("model_output_failures"), label="cell model-output failures"
            ),
        }
        observed[key] = normalized
    if set(observed) != expected:
        _fail("confirmation score does not cover the complete 3 x 2 x 3 cell roster")
    return [observed[key] for key in sorted(observed)]


def _expected_contrast_estimates(
    cells: Sequence[Mapping[str, Any]], *, selected_challenger_id: str
) -> dict[str, float]:
    by_method: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in cells:
        by_method[str(row["method_id"])].append(row)

    def mean(method_id: str, field: str) -> float:
        rows = by_method[method_id]
        if len(rows) != 6:
            _fail("confirmation method does not have six registered cells")
        return statistics.fmean(float(row[field]) for row in rows)

    challenger_completion = mean(selected_challenger_id, "completion")
    anchor_completion = mean("exhaustive_h3_mean4", "completion")
    legacy_completion = mean("legacy_d2_mean4", "completion")
    return {
        "primary_selected_challenger_minus_h3_completion": (
            challenger_completion - anchor_completion
        ),
        "secondary_selected_challenger_minus_legacy_completion": (
            challenger_completion - legacy_completion
        ),
        "descriptive_h3_minus_legacy_completion": anchor_completion - legacy_completion,
        "secondary_h3_minus_selected_challenger_cost": (
            mean("exhaustive_h3_mean4", "cost") - mean(selected_challenger_id, "cost")
        ),
    }


def _validate_contrast_estimates_against_cells(
    contrasts: Mapping[str, Mapping[str, Any]],
    cells: Sequence[Mapping[str, Any]],
    *,
    selected_challenger_id: str,
) -> None:
    expected = _expected_contrast_estimates(cells, selected_challenger_id=selected_challenger_id)
    for key, estimate in expected.items():
        if not math.isclose(
            float(contrasts[key]["estimate"]), estimate, rel_tol=0.0, abs_tol=1e-12
        ):
            _fail(f"{key} estimate is not derivable from the 18 cell aggregates")


def _result_state(contrasts: Mapping[str, Mapping[str, Any]]) -> str:
    primary = contrasts["primary_selected_challenger_minus_h3_completion"]
    cost = contrasts["secondary_h3_minus_selected_challenger_cost"]
    completion_gain = float(primary["estimate"]) > 0 and float(primary["ci"][0]) > 0
    if completion_gain and float(cost["estimate"]) >= 0:
        return "CONFIRMED_SELECTED_PLANNER_COMPLETION_GAIN"
    if completion_gain:
        return "VALID_COMPLETION_GAIN_COST_UNCONFIRMED"
    if float(cost["estimate"]) > 0:
        return "VALID_COST_POINT_ESTIMATE_ONLY"
    return "VALID_NO_CONFIRMED_PLANNER_GAIN"


def _scan_private_payload(item: Any) -> None:
    if isinstance(item, Mapping):
        forbidden = {
            "raw_roots",
            "rgb",
            "latents",
            "trajectories",
            "checkpoints",
            "per_root_rows",
            "server_private_paired_root_contrasts",
        }
        if forbidden & set(item):
            _fail("aggregate result capsule contains a server-private field")
        for nested in item.values():
            _scan_private_payload(nested)
    elif isinstance(item, (list, tuple)):
        for nested in item:
            _scan_private_payload(nested)


def _validate_compute_ledger(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        _fail("compute ledger must be an object")
    require_exact_fields(value, COMPUTE_LEDGER_FIELDS, label="aggregate compute ledger")
    for field in ("hardware_summary", "software_summary"):
        text = value.get(field)
        if not isinstance(text, str) or not text.strip() or len(text) > 256:
            _fail(f"compute ledger {field} must be one bounded summary")
    wall = value.get("wall_time_seconds_by_phase")
    if not isinstance(wall, Mapping) or set(wall) != {
        "offline_screen",
        "live_selection",
        "confirmation",
    }:
        _fail("compute ledger wall times must cover the three registered phases")
    for phase, seconds in wall.items():
        _nonnegative_number(seconds, label=f"compute ledger {phase} wall time")
    _nonnegative_number(value.get("gpu_hours_total"), label="compute ledger GPU hours")
    retries = value.get("infrastructure_retry_count")
    if not isinstance(retries, int) or isinstance(retries, bool) or retries < 0:
        _fail("compute ledger infrastructure retry count is invalid")
    adaptations = value.get("runtime_adaptations")
    if (
        not isinstance(adaptations, list)
        or len(adaptations) > 32
        or any(
            not isinstance(item, str) or not item.strip() or len(item) > 256 for item in adaptations
        )
    ):
        _fail("compute ledger runtime adaptations must be bounded text summaries")
    result = dict(value)
    _scan_private_payload(result)
    return result


def _score_exact_replay_outcomes(
    *,
    outcomes: Sequence[Mapping[str, Any]],
    roster: Mapping[str, Any],
    selection_lock: Mapping[str, Any],
    raw_trace_set_sha256: str,
    incident_counts: Mapping[str, int],
    shortlist_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    lock = validate_selection_lock(selection_lock)
    design = validate_roster(
        roster,
        phase="confirmation",
        shortlist_lock=shortlist_lock,
        selection_lock=lock if shortlist_lock is not None else None,
    )
    if design["selection_lock_sha256"] != lock["selection_lock_sha256"]:
        _fail("confirmation roster does not bind the selected challenger")
    rows = validate_outcomes(outcomes, roster=design, phase="confirmation")
    require_sha256(raw_trace_set_sha256, label="raw trace set")
    roster_by_id = {row["row_id"]: row for row in design["rows"]}
    nested: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    cell: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    roles = {}
    for outcome in rows:
        design_row = roster_by_id[outcome["row_id"]]
        method_id = design_row["method_id"]
        roles[design_row["role"]] = method_id
        nested[(design_row["root_id"], method_id)].append(outcome)
        cell[(method_id, design_row["mapping"], design_row["base_family_id"])].append(outcome)
    if set(roles) != {"legacy_anchor", "same_ceiling_anchor", "selected_challenger"}:
        _fail("confirmation roster lacks the three registered roles")
    metrics = {
        "completion": "full_two_level_completion",
        "cost": "episode_penalized_primitive_action_cost",
        "cap_rate": "cap_rate",
        "predictor_nodes": "predictor_node_count",
        "model_output_failures": "model_output_failure_count",
    }
    root_method: dict[tuple[str, str], dict[str, float]] = {}
    for key, values in nested.items():
        if len(values) != 6:
            _fail("confirmation root-method aggregate must contain 2 mappings x 3 bases")
        root_method[key] = {
            metric: statistics.fmean(float(row[field]) for row in values)
            for metric, field in metrics.items()
        }
    roots = sorted({key[0] for key in root_method})
    if len(roots) != 96:
        _fail("confirmation independent root denominator changed")
    challenger = roles["selected_challenger"]
    anchor = roles["same_ceiling_anchor"]
    legacy = roles["legacy_anchor"]
    primary = [
        root_method[(root, challenger)]["completion"] - root_method[(root, anchor)]["completion"]
        for root in roots
    ]
    secondary = [
        root_method[(root, challenger)]["completion"] - root_method[(root, legacy)]["completion"]
        for root in roots
    ]
    anchor_gain = [
        root_method[(root, anchor)]["completion"] - root_method[(root, legacy)]["completion"]
        for root in roots
    ]
    cost_saving = [
        root_method[(root, anchor)]["cost"] - root_method[(root, challenger)]["cost"]
        for root in roots
    ]
    contrasts = {
        "primary_selected_challenger_minus_h3_completion": _paired_bootstrap(primary),
        "secondary_selected_challenger_minus_legacy_completion": _paired_bootstrap(secondary),
        "descriptive_h3_minus_legacy_completion": _paired_bootstrap(anchor_gain),
        "secondary_h3_minus_selected_challenger_cost": _paired_bootstrap(cost_saving),
    }
    private_root_contrasts = [
        {
            "root_id": root,
            "primary_selected_challenger_minus_h3_completion": primary[index],
            "secondary_selected_challenger_minus_legacy_completion": secondary[index],
            "descriptive_h3_minus_legacy_completion": anchor_gain[index],
            "secondary_h3_minus_selected_challenger_cost": cost_saving[index],
        }
        for index, root in enumerate(roots)
    ]
    cells = []
    for (method_id, mapping, base), values in sorted(cell.items()):
        if len(values) != 96:
            _fail("confirmation mapping/base cell lacks 96 paired roots")
        cells.append(
            {
                "method_id": method_id,
                "mapping": mapping,
                "base_family_id": base,
                **{
                    metric: statistics.fmean(float(row[field]) for row in values)
                    for metric, field in metrics.items()
                },
            }
        )
    state = _result_state(contrasts)
    incidents = _validate_incidents(incident_counts)
    result = {
        "schema": SCORE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "formal_model_result": True,
        "scientific_config_sha256": scientific_config_sha256(),
        "model_manifest_sha256": design["model_manifest_sha256"],
        "confirmation_root_manifest_sha256": design["root_manifest_sha256"],
        "confirmation_roster_sha256": design["roster_sha256"],
        "selection_lock_sha256": lock["selection_lock_sha256"],
        "raw_trace_set_sha256": raw_trace_set_sha256,
        "fixed_denominator": dict(DENOMINATOR),
        "method_cell_aggregates": cells,
        "contrasts": contrasts,
        "server_private_paired_root_contrasts": private_root_contrasts,
        "selected_challenger_id": challenger,
        "inference_scope": INFERENCE_SCOPE,
        "incident_counts": incidents,
        "result_state": state,
    }
    result["score_sha256"] = canonical_sha256(result)
    return result


def score_confirmation(
    *,
    raw_traces: Sequence[Mapping[str, Any]],
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    shortlist_lock: Mapping[str, Any],
    selection_lock: Mapping[str, Any],
    selection_exclusion_union: Mapping[str, Any],
    selection_root_manifest: Mapping[str, Any],
    selection_raw_traces: Sequence[Mapping[str, Any]],
    selection_roster: Mapping[str, Any],
    screen_rows: Sequence[Mapping[str, Any]],
    screen_receipts: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
    stage7b_exclusion_union: Mapping[str, Any],
    stage7b_root_manifest: Mapping[str, Any],
    stage7b_model_roster_lock: Mapping[str, Any],
    incident_counts: Mapping[str, int],
) -> dict[str, Any]:
    """The only formal path: exact replay raw actions before any aggregate is trusted."""

    selection_union = validate_selection_exclusion_union_from_sources(
        selection_exclusion_union,
        stage7b_exclusion_union=stage7b_exclusion_union,
        stage7b_root_manifest=stage7b_root_manifest,
        stage7b_model_roster_lock=stage7b_model_roster_lock,
        model_manifest=model_manifest,
    )
    shortlist = validate_shortlist_lock_from_sources(
        shortlist_lock,
        screen_rows=screen_rows,
        screen_receipts=screen_receipts,
        snapshot_manifest=snapshot_manifest,
        root_manifest=selection_root_manifest,
        model_manifest=model_manifest,
    )
    lock = validate_selection_lock_from_sources(
        selection_lock,
        raw_traces=selection_raw_traces,
        roster=selection_roster,
        root_manifest=selection_root_manifest,
        exclusion_union=selection_union,
        model_manifest=model_manifest,
        shortlist_lock=shortlist,
        screen_rows=screen_rows,
        screen_receipts=screen_receipts,
        snapshot_manifest=snapshot_manifest,
    )
    outcomes = replay_all(
        raw_traces,
        roster=roster,
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_manifest=model_manifest,
        phase="confirmation",
        shortlist_lock=shortlist,
        selection_lock=lock,
        selection_exclusion_union=selection_union,
        selection_root_manifest=selection_root_manifest,
    )
    return _score_exact_replay_outcomes(
        outcomes=outcomes,
        roster=roster,
        selection_lock=lock,
        raw_trace_set_sha256=trace_set_sha256(raw_traces),
        incident_counts=incident_counts,
        shortlist_lock=shortlist,
    )


def build_result_capsule(
    score: Mapping[str, Any], *, compute_ledger: Mapping[str, Any]
) -> dict[str, Any]:
    validated = validate_score(score)
    ledger = _validate_compute_ledger(compute_ledger)
    result = {
        "schema": CAPSULE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "provenance": {
            key: validated[key]
            for key in (
                "model_manifest_sha256",
                "confirmation_root_manifest_sha256",
                "confirmation_roster_sha256",
                "selection_lock_sha256",
                "raw_trace_set_sha256",
                "score_sha256",
            )
        },
        "fixed_denominator": validated["fixed_denominator"],
        "selected_challenger_id": validated["selected_challenger_id"],
        "method_cell_aggregates": validated["method_cell_aggregates"],
        "contrasts": validated["contrasts"],
        "inference_scope": validated["inference_scope"],
        "incident_counts": validated["incident_counts"],
        "compute_ledger": ledger,
        "result_state": validated["result_state"],
    }
    result["capsule_sha256"] = canonical_sha256(result)
    return result


def validate_score(value: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "schema",
        "protocol_id",
        "formal_model_result",
        "scientific_config_sha256",
        "model_manifest_sha256",
        "confirmation_root_manifest_sha256",
        "confirmation_roster_sha256",
        "selection_lock_sha256",
        "raw_trace_set_sha256",
        "fixed_denominator",
        "method_cell_aggregates",
        "contrasts",
        "server_private_paired_root_contrasts",
        "selected_challenger_id",
        "inference_scope",
        "incident_counts",
        "result_state",
        "score_sha256",
    }
    require_exact_fields(value, required, label="confirmation score")
    if (
        value.get("schema") != SCORE_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("formal_model_result") is not True
        or value.get("scientific_config_sha256") != scientific_config_sha256()
    ):
        _fail("confirmation score metadata is invalid")
    for field in (
        "model_manifest_sha256",
        "confirmation_root_manifest_sha256",
        "confirmation_roster_sha256",
        "selection_lock_sha256",
        "raw_trace_set_sha256",
    ):
        require_sha256(value.get(field), label=f"score {field}")
    _validate_denominator(value.get("fixed_denominator"))
    selected = value.get("selected_challenger_id")
    if not isinstance(selected, str):
        _fail("confirmation selected challenger id is malformed")
    cells = _validate_cells(value.get("method_cell_aggregates"), selected_challenger_id=selected)
    contrasts = _validate_contrasts(value.get("contrasts"))
    private_rows = _validate_private_root_contrasts(
        value.get("server_private_paired_root_contrasts")
    )
    _validate_bootstrap_against_private_roots(contrasts, private_rows)
    _validate_contrast_estimates_against_cells(contrasts, cells, selected_challenger_id=selected)
    if value.get("inference_scope") != INFERENCE_SCOPE:
        _fail("confirmation inference scope changed")
    _validate_incidents(value.get("incident_counts"))
    expected_state = _result_state(contrasts)
    if value.get("result_state") != expected_state:
        _fail("confirmation result state is not derivable from primary and cost contrasts")
    digest = require_sha256(value.get("score_sha256"), label="confirmation score")
    unsigned = dict(value)
    unsigned.pop("score_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("confirmation score digest does not match its content")
    return dict(value)


def validate_result_capsule(
    value: Mapping[str, Any], *, score: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    required = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "provenance",
        "fixed_denominator",
        "selected_challenger_id",
        "method_cell_aggregates",
        "contrasts",
        "inference_scope",
        "incident_counts",
        "compute_ledger",
        "result_state",
        "capsule_sha256",
    }
    require_exact_fields(value, required, label="aggregate result capsule")
    if (
        value.get("schema") != CAPSULE_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
    ):
        _fail("aggregate result capsule metadata is invalid")
    provenance = value.get("provenance")
    if not isinstance(provenance, Mapping):
        _fail("aggregate result capsule provenance is malformed")
    require_exact_fields(provenance, PROVENANCE_FIELDS, label="result capsule provenance")
    for field in PROVENANCE_FIELDS:
        require_sha256(provenance.get(field), label=f"capsule provenance {field}")
    _validate_denominator(value.get("fixed_denominator"))
    selected = value.get("selected_challenger_id")
    if not isinstance(selected, str):
        _fail("capsule selected challenger id is malformed")
    cells = _validate_cells(value.get("method_cell_aggregates"), selected_challenger_id=selected)
    contrasts = _validate_contrasts(value.get("contrasts"))
    _validate_contrast_estimates_against_cells(contrasts, cells, selected_challenger_id=selected)
    if value.get("inference_scope") != INFERENCE_SCOPE:
        _fail("aggregate result capsule inference scope changed")
    _validate_incidents(value.get("incident_counts"))
    if value.get("result_state") != _result_state(contrasts):
        _fail("aggregate result capsule state is not derivable from its contrasts")
    _validate_compute_ledger(value.get("compute_ledger"))
    _scan_private_payload(value)
    digest = require_sha256(value.get("capsule_sha256"), label="result capsule")
    unsigned = dict(value)
    unsigned.pop("capsule_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("result capsule digest does not match its content")
    if score is not None:
        expected = build_result_capsule(
            validate_score(score), compute_ledger=value["compute_ledger"]
        )
        if dict(value) != expected:
            _fail("aggregate result capsule is not an exact projection of the supplied score")
    return dict(value)
