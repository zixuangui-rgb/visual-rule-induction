"""Root-first live-development selection of exactly one challenger."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .config import PROTOCOL_ID, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .design import method_config, validate_roster
from .screening import validate_shortlist_lock, validate_shortlist_lock_from_sources

OUTCOME_FIELDS = {
    "row_id",
    "full_two_level_completion",
    "completed_levels",
    "episode_penalized_primitive_action_cost",
    "cap_rate",
    "predictor_node_count",
    "model_output_failure_count",
}
LOCK_SCHEMA = "switchdoor-stage7p-selection-lock-v1"
ANCHOR_METHODS = {"legacy_d2_mean4", "exhaustive_h3_mean4"}
SUMMARY_FIELDS = {
    "root_count",
    "root_first_full_completion",
    "root_first_penalized_cost",
    "root_first_cap_rate",
    "root_first_predictor_nodes",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _selection_sampling_commitment(value: Mapping[str, Any]) -> str:
    fields = (
        "shortlist_lock_sha256",
        "selection_root_manifest_sha256",
        "selection_roster_sha256",
        "selection_outcome_set_sha256",
        "independent_root_count",
        "candidate_summaries",
        "challenger_ranking",
        "selected_challenger_id",
        "selected_even_if_negative",
    )
    return canonical_sha256({field: value[field] for field in fields})


def _finite_nonnegative(value: Any, *, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value < 0
    ):
        _fail(f"{label} must be finite and non-negative")
    return float(value)


def _bounded_rate(value: Any, *, label: str) -> float:
    result = _finite_nonnegative(value, label=label)
    if result > 1.0:
        _fail(f"{label} must lie in [0, 1]")
    return result


def _validated_candidate_summaries(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping) or len(value) != 7:
        _fail("selection lock must summarize two anchors and five challengers")
    summaries: dict[str, dict[str, Any]] = {}
    for method_id, summary in value.items():
        if not isinstance(method_id, str) or not isinstance(summary, Mapping):
            _fail("selection candidate summary is malformed")
        # Registration is a semantic property, not something the lock may assert itself.
        method_config(method_id)
        require_exact_fields(summary, SUMMARY_FIELDS, label=f"{method_id} selection summary")
        root_count = summary.get("root_count")
        if not isinstance(root_count, int) or isinstance(root_count, bool) or root_count != 64:
            _fail("every selection method summary must contain exactly 64 roots")
        summaries[method_id] = {
            "root_count": root_count,
            "root_first_full_completion": _bounded_rate(
                summary.get("root_first_full_completion"),
                label=f"{method_id} root-first completion",
            ),
            "root_first_penalized_cost": _finite_nonnegative(
                summary.get("root_first_penalized_cost"),
                label=f"{method_id} root-first penalized cost",
            ),
            "root_first_cap_rate": _bounded_rate(
                summary.get("root_first_cap_rate"),
                label=f"{method_id} root-first cap rate",
            ),
            "root_first_predictor_nodes": _finite_nonnegative(
                summary.get("root_first_predictor_nodes"),
                label=f"{method_id} root-first predictor nodes",
            ),
        }
    if not ANCHOR_METHODS.issubset(summaries):
        _fail("selection summaries lack the two registered anchors")
    return summaries


def _validated_challengers(summaries: Mapping[str, Mapping[str, Any]], ranking: Any) -> list[str]:
    if (
        not isinstance(ranking, list)
        or len(ranking) != 5
        or any(not isinstance(method_id, str) for method_id in ranking)
        or len(set(ranking)) != 5
    ):
        _fail("selected challenger ranking must contain five unique method ids")
    challengers = set(ranking)
    if set(summaries) != ANCHOR_METHODS | challengers:
        _fail("selection summaries and challenger ranking name different methods")

    config = load_config()
    online = set(config["online_methods"])
    if not online.issubset(challengers):
        _fail("selection ranking lacks the two registered online challengers")
    family_candidates = config["offline_screen"]["shortlist"]["families"]
    for family, candidates in family_candidates.items():
        if len(challengers & set(candidates)) != 1:
            _fail(f"selection ranking must contain one shortlisted {family} method")
    allowed = online | {
        method_id for candidates in family_candidates.values() for method_id in candidates
    }
    if not challengers.issubset(allowed):
        _fail("selection ranking contains a method outside the registered challenger roster")

    expected = sorted(
        challengers,
        key=lambda method_id: (
            -float(summaries[method_id]["root_first_full_completion"]),
            float(summaries[method_id]["root_first_penalized_cost"]),
            float(summaries[method_id]["root_first_cap_rate"]),
            float(summaries[method_id]["root_first_predictor_nodes"]),
            method_id,
        ),
    )
    if ranking != expected:
        _fail("selected challenger ranking is not derivable from candidate summaries")
    return expected


def validate_outcomes(
    outcomes: Sequence[Mapping[str, Any]], *, roster: Mapping[str, Any], phase: str
) -> list[dict[str, Any]]:
    design = validate_roster(roster, phase=phase)
    expected = {row["row_id"]: row for row in design["rows"]}
    if len(outcomes) != len(expected):
        _fail(f"{phase} outcome fixed denominator is incomplete")
    observed = {}
    for outcome in outcomes:
        require_exact_fields(outcome, OUTCOME_FIELDS, label=f"{phase} outcome")
        row_id = outcome.get("row_id")
        if row_id not in expected or row_id in observed:
            _fail(f"{phase} outcome is missing, duplicate, or extra")
        completion = outcome.get("full_two_level_completion")
        completed = outcome.get("completed_levels")
        cap_rate = outcome.get("cap_rate")
        if (
            not isinstance(completion, bool)
            or not isinstance(completed, int)
            or isinstance(completed, bool)
            or not 0 <= completed <= 2
            or completion != (completed == 2)
            or isinstance(cap_rate, bool)
            or not isinstance(cap_rate, (int, float))
            or float(cap_rate) not in {0.0, 0.5, 1.0}
        ):
            _fail(f"{phase} outcome completion or cap fields are inconsistent")
        _finite_nonnegative(
            outcome.get("episode_penalized_primitive_action_cost"), label="episode cost"
        )
        for field in ("predictor_node_count", "model_output_failure_count"):
            if (
                not isinstance(outcome.get(field), int)
                or isinstance(outcome.get(field), bool)
                or outcome[field] < 0
            ):
                _fail(f"{phase} outcome {field} is invalid")
        observed[str(row_id)] = dict(outcome)
    return [observed[row_id] for row_id in sorted(observed)]


def _build_selection_lock_from_exact_replay(
    *,
    outcomes: Sequence[Mapping[str, Any]],
    roster: Mapping[str, Any],
    shortlist_lock: Mapping[str, Any],
    raw_trace_set_sha256: str,
) -> dict[str, Any]:
    shortlist = validate_shortlist_lock(shortlist_lock)
    design = validate_roster(roster, phase="selection", shortlist_lock=shortlist)
    if design["shortlist_lock_sha256"] != shortlist["shortlist_lock_sha256"]:
        _fail("selection roster does not bind the supplied shortlist")
    values = validate_outcomes(outcomes, roster=design, phase="selection")
    require_sha256(raw_trace_set_sha256, label="selection raw trace set")
    roster_rows = {row["row_id"]: row for row in design["rows"]}
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    roles = {}
    for outcome in values:
        design_row = roster_rows[outcome["row_id"]]
        method_id = design_row["method_id"]
        roles[method_id] = design_row["role"]
        grouped[(design_row["root_id"], method_id)].append(outcome)
    root_rows = []
    for (root_id, method_id), rows in sorted(grouped.items()):
        if len(rows) != 2:
            _fail("selection root-method aggregate must contain both mappings")
        root_rows.append(
            {
                "root_id": root_id,
                "method_id": method_id,
                "completion": statistics.fmean(
                    float(row["full_two_level_completion"]) for row in rows
                ),
                "cost": statistics.fmean(
                    float(row["episode_penalized_primitive_action_cost"]) for row in rows
                ),
                "cap_rate": statistics.fmean(float(row["cap_rate"]) for row in rows),
                "predictor_nodes": statistics.fmean(
                    float(row["predictor_node_count"]) for row in rows
                ),
            }
        )
    by_method: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in root_rows:
        by_method[row["method_id"]].append(row)
    summaries = {
        method_id: {
            "root_count": len(rows),
            "root_first_full_completion": statistics.fmean(row["completion"] for row in rows),
            "root_first_penalized_cost": statistics.fmean(row["cost"] for row in rows),
            "root_first_cap_rate": statistics.fmean(row["cap_rate"] for row in rows),
            "root_first_predictor_nodes": statistics.fmean(row["predictor_nodes"] for row in rows),
        }
        for method_id, rows in by_method.items()
    }
    challengers = sorted(method_id for method_id, role in roles.items() if role == "challenger")
    if len(challengers) != 5 or any(summaries[item]["root_count"] != 64 for item in summaries):
        _fail("selection challenger/root roster is incomplete")
    ranking = sorted(
        challengers,
        key=lambda method_id: (
            -summaries[method_id]["root_first_full_completion"],
            summaries[method_id]["root_first_penalized_cost"],
            summaries[method_id]["root_first_cap_rate"],
            summaries[method_id]["root_first_predictor_nodes"],
            method_id,
        ),
    )
    result = {
        "schema": LOCK_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "shortlist_lock_sha256": shortlist["shortlist_lock_sha256"],
        "selection_root_manifest_sha256": design["root_manifest_sha256"],
        "selection_roster_sha256": design["roster_sha256"],
        "selection_outcome_set_sha256": canonical_sha256(values),
        "selection_raw_trace_set_sha256": raw_trace_set_sha256,
        "independent_root_count": 64,
        "candidate_summaries": summaries,
        "challenger_ranking": ranking,
        "selected_challenger_id": ranking[0],
        "selected_even_if_negative": True,
    }
    result["selection_sampling_commitment_sha256"] = _selection_sampling_commitment(result)
    result["selection_lock_sha256"] = canonical_sha256(result)
    return result


def build_selection_lock(
    *,
    raw_traces: Sequence[Mapping[str, Any]],
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    shortlist_lock: Mapping[str, Any],
    screen_rows: Sequence[Mapping[str, Any]],
    screen_receipts: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """The only formal selection path derives outcomes by exact raw-action replay."""

    from .replay import replay_all, trace_set_sha256

    shortlist = validate_shortlist_lock_from_sources(
        shortlist_lock,
        screen_rows=screen_rows,
        screen_receipts=screen_receipts,
        snapshot_manifest=snapshot_manifest,
        root_manifest=root_manifest,
        model_manifest=model_manifest,
    )
    outcomes = replay_all(
        raw_traces,
        roster=roster,
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_manifest=model_manifest,
        phase="selection",
        shortlist_lock=shortlist,
    )
    return _build_selection_lock_from_exact_replay(
        outcomes=outcomes,
        roster=roster,
        shortlist_lock=shortlist,
        raw_trace_set_sha256=trace_set_sha256(raw_traces),
    )


def validate_selection_lock(value: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "shortlist_lock_sha256",
        "selection_root_manifest_sha256",
        "selection_roster_sha256",
        "selection_outcome_set_sha256",
        "selection_raw_trace_set_sha256",
        "independent_root_count",
        "candidate_summaries",
        "challenger_ranking",
        "selected_challenger_id",
        "selected_even_if_negative",
        "selection_sampling_commitment_sha256",
        "selection_lock_sha256",
    }
    require_exact_fields(value, fields, label="selected challenger lock")
    if (
        value.get("schema") != LOCK_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("independent_root_count") != 64
        or value.get("selected_even_if_negative") is not True
    ):
        _fail("selected challenger lock metadata is invalid")
    for field in (
        "shortlist_lock_sha256",
        "selection_root_manifest_sha256",
        "selection_roster_sha256",
        "selection_outcome_set_sha256",
        "selection_raw_trace_set_sha256",
    ):
        require_sha256(value.get(field), label=f"selection lock {field}")
    summaries = _validated_candidate_summaries(value.get("candidate_summaries"))
    ranking = _validated_challengers(summaries, value.get("challenger_ranking"))
    if value.get("selected_challenger_id") != ranking[0]:
        _fail("selected challenger identity does not match the recomputed ranking")
    commitment = require_sha256(
        value.get("selection_sampling_commitment_sha256"),
        label="selection sampling commitment",
    )
    if commitment != _selection_sampling_commitment(value):
        _fail("selection sampling commitment is not derived from stable scientific outcomes")
    digest = require_sha256(value.get("selection_lock_sha256"), label="selection lock")
    unsigned = dict(value)
    unsigned.pop("selection_lock_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("selection lock digest does not match its content")
    return dict(value)


def validate_selection_lock_from_sources(
    value: Mapping[str, Any],
    *,
    raw_traces: Sequence[Mapping[str, Any]],
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    shortlist_lock: Mapping[str, Any],
    screen_rows: Sequence[Mapping[str, Any]],
    screen_receipts: Sequence[Mapping[str, Any]],
    snapshot_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Exact-replay S1 and compare every locked byte with the supplied lock."""

    validated = validate_selection_lock(value)
    expected = build_selection_lock(
        raw_traces=raw_traces,
        roster=roster,
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
        screen_rows=screen_rows,
        screen_receipts=screen_receipts,
        snapshot_manifest=snapshot_manifest,
    )
    if validated != expected:
        _fail("selection lock is not the exact decision rebuilt from supplied S1 sources")
    return validated
