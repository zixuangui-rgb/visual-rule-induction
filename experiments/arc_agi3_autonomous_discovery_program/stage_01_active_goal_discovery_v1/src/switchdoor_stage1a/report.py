"""Render the single Stage 1A server-return Markdown document.

The renderer is intentionally pure: the Markdown is a deterministic function of
the scoring payload, artifact receipts, and runtime metadata supplied by the
caller.  It does not inspect server files or invent missing values.  Every
missing value is represented as ``null`` with a reason in both the human and
machine-readable views.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "stage01-server-return-v1"
DEFAULT_OUTPUT_NAME = "STAGE_01_SERVER_RETURN.zh.md"

REGISTERED_ARMS = (
    "oracle_target",
    "scripted_v33",
    "random_legal_cycle_safe",
    "nearest_first",
    "progress_only",
    "novelty_only",
    "active_goal_main",
)

PANEL_NAMES = ("core_uniform", "prior_conditioned_goal_ordering")

PANEL_ARMS = {
    "core_uniform": (
        *REGISTERED_ARMS,
        "bayes_goal_teacher",
        "no_feedback_update",
        "level_reset",
    ),
    "prior_conditioned_goal_ordering": (
        *REGISTERED_ARMS,
        "bayes_goal_teacher",
        "no_feedback_update",
        "level_reset",
        "prior_blind",
    ),
}

_MISSING = object()


def _unknown(reason: str) -> dict[str, Any]:
    return {"value": None, "reason": reason}


def _is_unknown(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("value", _MISSING) is None
        and isinstance(value.get("reason"), str)
    )


def _json_safe(value: Any) -> Any:
    if _is_unknown(value):
        return {
            "value": None,
            "reason": str(value["reason"]),
        }
    if value is None:
        return None
    if isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return _unknown(f"non-finite numeric value: {value!r}")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_json_safe(item) for item in value]
    return str(value)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return list(value)
    return []


def _pick(
    source: Mapping[str, Any],
    *keys: str,
    reason: str | None = None,
) -> Any:
    for key in keys:
        if key in source and source[key] is not None:
            return _json_safe(source[key])
    label = "/".join(keys) if keys else "value"
    return _unknown(reason or f"{label} was not supplied")


def _pick_sources(
    sources: Sequence[Mapping[str, Any]],
    *keys: str,
    reason: str | None = None,
) -> Any:
    for source in sources:
        value = _pick(source, *keys)
        if not _is_unknown(value):
            return value
    label = "/".join(keys) if keys else "value"
    return _unknown(reason or f"{label} was not supplied")


def _cell(value: Any) -> str:
    if _is_unknown(value):
        text = f"null (reason: {value['reason']})"
    elif value is None:
        text = "null (reason: supplied value is null)"
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, float):
        text = format(value, ".10g")
    elif isinstance(value, Mapping | list | tuple):
        text = json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True)
    else:
        text = str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("|", "\\|")
        .replace("\r\n", "<br>")
        .replace("\n", "<br>")
        .replace("\r", "<br>")
    )


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    rendered = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    rendered.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return "\n".join(rendered)


def _records(value: Any, *, id_key: str) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        rows: list[dict[str, Any]] = []
        for key, item in value.items():
            if isinstance(item, Mapping):
                row = {str(field): _json_safe(field_value) for field, field_value in item.items()}
                row.setdefault(id_key, str(key))
            else:
                row = {id_key: str(key), "value": _json_safe(item)}
            rows.append(row)
        return rows
    rows = []
    for index, item in enumerate(_sequence(value)):
        if isinstance(item, Mapping):
            row = {str(field): _json_safe(field_value) for field, field_value in item.items()}
            row.setdefault(id_key, str(index))
        else:
            row = {id_key: str(index), "value": _json_safe(item)}
        rows.append(row)
    return rows


def _normalise_identity(payload: Mapping[str, Any], runtime: Mapping[str, Any]) -> dict[str, Any]:
    sources = (
        _mapping(payload.get("identity")),
        _mapping(payload.get("run_identity")),
        payload,
        _mapping(runtime.get("run_identity")),
        runtime,
    )
    return {
        "experiment_id": _pick_sources(sources, "experiment_id", "experiment"),
        "protocol_version": _pick_sources(sources, "protocol_version", "protocol_id"),
        "source_status": _pick_sources(sources, "source_status"),
        "final_run_state": _pick_sources(sources, "final_run_state", "final_state", "status"),
        "git_commit": _pick_sources(sources, "git_commit", "commit", "commit_sha"),
        "config_sha256": _pick_sources(sources, "config_sha256", "scientific_config_sha256"),
        "protocol_sha256": _pick_sources(sources, "protocol_sha256"),
        "scientific_implementation_sha256": _pick_sources(
            sources, "scientific_implementation_sha256", "implementation_sha256"
        ),
        "run_id": _pick_sources(sources, "run_id"),
        "generated_at_utc": _pick_sources(
            sources, "generated_at_utc", "completed_at_utc", "timestamp_utc"
        ),
        "new_model_calls": _pick_sources(sources, "new_model_calls", "model_calls"),
        "new_training_runs": _pick_sources(sources, "new_training_runs", "training_runs"),
        "python": _pick_sources(sources, "python", "python_version"),
        "platform": _pick_sources(sources, "platform"),
        "numpy": _pick_sources(sources, "numpy", "numpy_version"),
        "pytorch": _pick_sources(sources, "pytorch", "torch_version"),
        "cuda": _pick_sources(sources, "cuda", "cuda_version"),
        "device": _pick_sources(sources, "device", "devices"),
    }


def _panel_source(payload: Mapping[str, Any], panel_name: str) -> Mapping[str, Any]:
    panels = _mapping(payload.get("panels"))
    for key in (panel_name, f"{panel_name}_panel"):
        if isinstance(panels.get(key), Mapping):
            return _mapping(panels[key])
        if isinstance(payload.get(key), Mapping):
            return _mapping(payload[key])
    return {}


def _arm_source(panel: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("arms", "arm_metrics", "condition_metrics", "conditions"):
        value = panel.get(key)
        if isinstance(value, Mapping):
            return _mapping(value)
    return {}


_ARM_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("independent_roots", ("independent_roots", "roots", "root_count", "n_roots")),
    ("episodes", ("episodes", "episode_count", "n_episodes")),
    ("l1_completion", ("l1_completion", "l1_completion_rate")),
    ("l2_completion", ("l2_completion", "l2_completion_rate")),
    ("joint_completion", ("joint_completion", "joint_completion_rate", "completion")),
    (
        "primary_efficiency",
        (
            "primary_efficiency",
            "efficiency",
            "completion_weighted_efficiency",
            "completion_weighted_oracle_normalized_efficiency",
        ),
    ),
    ("primary_efficiency_ci", ("primary_efficiency_ci", "efficiency_ci", "ci")),
    ("mean_real_actions", ("mean_real_actions", "total_actions", "real_actions")),
    ("capped_action_cost", ("capped_action_cost", "fixed_denominator_action_cost")),
    ("excess_actions", ("excess_actions", "oracle_excess_actions")),
    (
        "actions_to_decisive_feedback",
        ("actions_to_decisive_feedback", "decisive_feedback_actions"),
    ),
    (
        "l1_capped_action_cost",
        ("l1_capped_action_cost", "goal_ordering_primary_cost", "l1_action_cost"),
    ),
    ("l1_cost_efficiency", ("l1_cost_efficiency",)),
    ("l2_cost_efficiency", ("l2_cost_efficiency",)),
    (
        "directional_correctness",
        ("directional_correctness", "twin_directional_correctness", "directional_flip"),
    ),
    (
        "teacher_intent_agreement",
        ("teacher_intent_agreement", "active_teacher_optimal_intent_agreement"),
    ),
    (
        "prior_flip_teacher_agreement",
        ("prior_flip_teacher_agreement", "prior_flip_agreement"),
    ),
    ("repeat_state", ("repeat_state", "repeated_states")),
    ("noop", ("noop", "no_op", "noops")),
    ("invalid", ("invalid", "invalid_actions", "invalid_count")),
    ("reset", ("reset", "resets", "reset_count")),
)


def _normalise_panels(payload: Mapping[str, Any]) -> dict[str, Any]:
    normalised: dict[str, Any] = {}
    for panel_name in PANEL_NAMES:
        panel = _panel_source(payload, panel_name)
        arms = _arm_source(panel)
        expected_arms = PANEL_ARMS[panel_name]
        extra_arms = [str(name) for name in arms if str(name) not in expected_arms]
        arm_names = (*expected_arms, *sorted(extra_arms))
        arm_rows: list[dict[str, Any]] = []
        for arm_name in arm_names:
            raw = _mapping(arms.get(arm_name))
            row: dict[str, Any] = {"arm": arm_name}
            for output_key, aliases in _ARM_FIELDS:
                row[output_key] = _pick(
                    raw,
                    *aliases,
                    reason=f"{panel_name}.{arm_name}.{output_key} was not supplied",
                )
            arm_rows.append(row)
        normalised[panel_name] = {
            "status": _pick(
                panel,
                "status",
                "panel_status",
                reason=f"{panel_name} panel status was not supplied",
            ),
            "arms": arm_rows,
        }
    return normalised


def _denominator_record(
    payload: Mapping[str, Any], panel_name: str, arm_name: str
) -> Mapping[str, Any]:
    raw = payload.get("denominator_closure", payload.get("denominators"))
    if isinstance(raw, Mapping):
        panel = raw.get(panel_name, raw.get(f"{panel_name}_panel"))
        if isinstance(panel, Mapping):
            candidate = panel.get(arm_name)
            if isinstance(candidate, Mapping):
                return _mapping(candidate)
        direct = raw.get(arm_name)
        if isinstance(direct, Mapping):
            return _mapping(direct)
    for row in _records(raw, id_key="arm"):
        if row.get("panel") == panel_name and row.get("arm") == arm_name:
            return row
    return {}


_DENOMINATOR_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("expected_roots", ("expected_roots",)),
    ("observed_roots", ("observed_roots", "roots")),
    ("expected_episodes", ("expected_episodes",)),
    ("scored", ("scored", "scored_episodes")),
    ("success", ("success", "successful")),
    ("timeout", ("timeout", "timeouts")),
    ("numeric_failure", ("numeric_failure", "model_numeric_failure")),
    (
        "infrastructure_invalid",
        ("infrastructure_invalid", "runtime_invalid", "infrastructure_failure"),
    ),
    ("missing", ("missing", "missing_count")),
    ("duplicate", ("duplicate", "duplicates")),
    (
        "fixed_denominator_included",
        ("fixed_denominator_included", "included", "denominator_count"),
    ),
)


def _normalise_denominators(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for panel_name in PANEL_NAMES:
        for arm_name in PANEL_ARMS[panel_name]:
            raw = _denominator_record(payload, panel_name, arm_name)
            row: dict[str, Any] = {"panel": panel_name, "arm": arm_name}
            for output_key, aliases in _DENOMINATOR_FIELDS:
                row[output_key] = _pick(
                    raw,
                    *aliases,
                    reason=f"{panel_name}.{arm_name}.{output_key} was not supplied",
                )
            rows.append(row)
    return rows


def _normalise_validity(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = payload.get("validity_checks", payload.get("validity"))
    rows = _records(raw, id_key="check_id")
    if not rows:
        return [
            {
                "check_id": "null",
                "expected": _unknown("validity checks were not supplied"),
                "observed": _unknown("validity checks were not supplied"),
                "status": "UNKNOWN",
                "evidence": _unknown("validity checks were not supplied"),
                "consequence": "No validity conclusion is permitted.",
            }
        ]
    normalised = []
    for row in rows:
        normalised.append(
            {
                "check_id": _pick(row, "check_id", "id", "name"),
                "expected": _pick(row, "expected", "requirement"),
                "observed": _pick(row, "observed", "value"),
                "status": _pick(row, "status", "result"),
                "evidence": _pick(row, "evidence", "receipt", "path"),
                "consequence": _pick(row, "consequence", "implication"),
            }
        )
    return normalised


def _normalise_selection(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = _mapping(payload.get("selection_and_freeze"))
    rows: list[dict[str, Any]] = []
    for panel_name in PANEL_NAMES:
        value = _mapping(raw.get(panel_name))
        rows.append(
            {
                "panel": panel_name,
                "independent_root_dyads": _pick(
                    value,
                    "independent_root_dyads",
                    reason=f"{panel_name} selection root count was not supplied",
                ),
                "metric": _pick(
                    value,
                    "metric",
                    reason=f"{panel_name} selection metric was not supplied",
                ),
                "winner": _pick(
                    value,
                    "winner",
                    reason=f"{panel_name} selection winner was not supplied",
                ),
                "candidate_scores": _pick(
                    value,
                    "candidate_scores",
                    reason=f"{panel_name} candidate scores were not supplied",
                ),
                "tie_order": _pick(
                    value,
                    "tie_order",
                    reason=f"{panel_name} tie order was not supplied",
                ),
                "selected_at_utc": _pick(
                    value,
                    "selected_at_utc",
                    reason=f"{panel_name} selection timestamp was not supplied",
                ),
                "package_git_commit": _pick(
                    value,
                    "package_git_commit",
                    reason=f"{panel_name} selection commit was not supplied",
                ),
                "confirmation_git_commit": _pick(
                    value,
                    "confirmation_git_commit",
                    reason=f"{panel_name} confirmation commit was not supplied",
                ),
                "git_commit_status": _pick(
                    value,
                    "git_commit_status",
                    reason=f"{panel_name} commit comparison was not supplied",
                ),
                "scientific_implementation_sha256": _pick(
                    value,
                    "scientific_implementation_sha256",
                    reason=f"{panel_name} selection implementation digest was not supplied",
                ),
                "selection_row_files": _pick(
                    value,
                    "selection_row_files",
                    reason=f"{panel_name} selection row receipts were not supplied",
                ),
                "confirmation_generated_at_utc": _pick(
                    value,
                    "confirmation_generated_at_utc",
                    reason=f"{panel_name} confirmation timestamp was not supplied",
                ),
                "freshness_status": _pick(
                    value,
                    "freshness_status",
                    reason=f"{panel_name} selection/confirmation freshness was not supplied",
                ),
            }
        )
    return rows


def _normalise_primary(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    collection = _mapping(payload.get("primary_contrasts"))
    singular = _mapping(payload.get("primary_contrast"))
    rows = []
    for panel_name in PANEL_NAMES:
        panel = _panel_source(payload, panel_name)
        raw = _mapping(collection.get(panel_name))
        if not raw and isinstance(singular.get(panel_name), Mapping):
            raw = _mapping(singular.get(panel_name))
        if not raw and isinstance(panel.get("primary_contrast"), Mapping):
            raw = _mapping(panel.get("primary_contrast"))
        if not raw and singular.get("panel") == panel_name:
            raw = singular
        rows.append(
            {
                "panel": panel_name,
                "contrast_id": _pick(
                    raw,
                    "contrast_id",
                    "id",
                    "name",
                    reason=f"{panel_name} primary contrast id was not supplied",
                ),
                "estimand": _pick(
                    raw,
                    "estimand",
                    reason=f"{panel_name} primary estimand was not supplied",
                ),
                "estimate": _pick(
                    raw,
                    "estimate",
                    "point_estimate",
                    reason=f"{panel_name} primary estimate was not supplied",
                ),
                "ci": _pick(
                    raw,
                    "ci",
                    "confidence_interval",
                    reason=f"{panel_name} primary confidence interval was not supplied",
                ),
                "root_level_sd": _pick(
                    raw,
                    "root_level_sd",
                    "paired_root_sd",
                    reason=f"{panel_name} root-level paired SD was not supplied",
                ),
                "threshold_or_margin": _pick(
                    raw,
                    "threshold_or_margin",
                    "threshold",
                    "margin",
                    reason=f"{panel_name} primary threshold or margin was not supplied",
                ),
                "multiplicity": _pick(raw, "multiplicity", "adjustment"),
                "decision": _pick(
                    raw,
                    "decision",
                    "status",
                    reason=f"{panel_name} primary decision was not supplied",
                ),
                "claim": _pick(raw, "claim", "interpretation"),
            }
        )
    return rows


def _normalise_qualification(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = _mapping(payload.get("qualification"))
    gates_raw = raw.get("gates", payload.get("qualification_gates"))
    gates = _records(gates_raw, id_key="gate_id")
    normalised_gates = []
    for gate in gates:
        normalised_gates.append(
            {
                "gate_id": _pick(gate, "gate_id", "id", "name"),
                "threshold": _pick(gate, "threshold", "criterion"),
                "estimate": _pick(gate, "estimate", "value"),
                "ci_or_bound": _pick(gate, "ci_or_bound", "ci", "bound"),
                "status": _pick(gate, "status", "decision"),
                "implication": _pick(gate, "implication", "claim"),
            }
        )
    if not normalised_gates:
        normalised_gates.append(
            {
                "gate_id": "null",
                "threshold": _unknown("qualification gates were not supplied"),
                "estimate": _unknown("qualification gates were not supplied"),
                "ci_or_bound": _unknown("qualification gates were not supplied"),
                "status": "UNKNOWN",
                "implication": "No qualification claim is permitted.",
            }
        )
    panel_statuses: dict[str, Any] = {}
    raw_panel_statuses = _mapping(raw.get("panels"))
    for panel_name in PANEL_NAMES:
        panel = _panel_source(payload, panel_name)
        panel_qualification = _mapping(panel.get("qualification"))
        panel_statuses[panel_name] = _pick_sources(
            (
                _mapping(raw_panel_statuses.get(panel_name)),
                panel_qualification,
                panel,
            ),
            "overall_status",
            "qualification_status",
            "status",
            reason=f"{panel_name} qualification status was not supplied",
        )
    return {
        "overall_status": _pick(
            raw,
            "overall_status",
            "status",
            reason="overall qualification status was not supplied",
        ),
        "panel_statuses": panel_statuses,
        "gates": normalised_gates,
    }


def _normalise_controls(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    global_controls = payload.get("controls")
    if isinstance(global_controls, Mapping) and any(
        isinstance(global_controls.get(panel_name), Mapping | list) for panel_name in PANEL_NAMES
    ):
        for panel_name in PANEL_NAMES:
            for row in _records(global_controls.get(panel_name), id_key="control"):
                row.setdefault("panel", panel_name)
                rows.append(row)
    else:
        rows.extend(_records(global_controls, id_key="control"))
    for panel_name in PANEL_NAMES:
        panel_controls = _panel_source(payload, panel_name).get("controls")
        for row in _records(panel_controls, id_key="control"):
            row.setdefault("panel", panel_name)
            if row not in rows:
                rows.append(row)
    if not rows:
        return [
            {
                "panel": _unknown("controls were not supplied"),
                "control": "null",
                "expected_signature": _unknown("controls were not supplied"),
                "observed": _unknown("controls were not supplied"),
                "status": "UNKNOWN",
                "interpretation_limit": "No mechanism conclusion is permitted.",
            }
        ]
    return [
        {
            "panel": _pick(row, "panel"),
            "control": _pick(row, "control", "id", "name"),
            "expected_signature": _pick(row, "expected_signature", "expected"),
            "observed": _pick(row, "observed", "value"),
            "status": _pick(row, "status", "result"),
            "interpretation_limit": _pick(row, "interpretation_limit", "limitation", "implication"),
        }
        for row in rows
    ]


def _normalise_headroom(payload: Mapping[str, Any]) -> dict[str, Any]:
    collection = _mapping(payload.get("headroom"))
    result: dict[str, Any] = {}
    for panel_name in PANEL_NAMES:
        panel = _panel_source(payload, panel_name)
        raw = _mapping(collection.get(panel_name))
        if not raw:
            raw = _mapping(panel.get("headroom"))
        if not raw and panel_name == "prior_conditioned_goal_ordering":
            raw = collection
        result[panel_name] = {
            "teacher_minus_nearest": _pick(
                raw,
                "teacher_minus_nearest",
                reason=f"{panel_name} teacher-minus-nearest headroom was not supplied",
            ),
            "teacher_minus_progress": _pick(
                raw,
                "teacher_minus_progress",
                reason=f"{panel_name} teacher-minus-progress headroom was not supplied",
            ),
            "decision_disagreement_fraction": _pick(
                raw,
                "decision_disagreement_fraction",
                "disagreement_fraction",
                reason=f"{panel_name} decision-disagreement fraction was not supplied",
            ),
            "task_classification": _pick(
                raw,
                "task_classification",
                "status",
                reason=f"{panel_name} task classification was not supplied",
            ),
            "gap_quantiles": _pick(
                raw,
                "gap_quantiles",
                reason=f"{panel_name} headroom gap quantiles were not supplied",
            ),
            "evidence": _pick(
                raw,
                "evidence",
                "receipt",
                reason=f"{panel_name} headroom evidence was not supplied",
            ),
        }
    return result


def _normalise_change_rows(
    value: Any,
    *,
    id_key: str,
    missing_reason: str,
) -> list[dict[str, Any]]:
    rows = _records(value, id_key=id_key)
    if rows:
        return rows
    return [{id_key: "null", "value": _unknown(missing_reason)}]


def _normalise_receipts(payload: Mapping[str, Any], receipts: Any) -> list[dict[str, Any]]:
    supplied = receipts if receipts is not None else payload.get("artifact_receipts")
    rows = _records(supplied, id_key="logical_role")
    if not rows:
        return [
            {
                "logical_role": "null",
                "present": False,
                "source_status": _unknown("artifact receipts were not supplied"),
                "server_relative_path": _unknown("artifact receipts were not supplied"),
                "byte_size": _unknown("artifact receipts were not supplied"),
                "sha256": _unknown("artifact receipts were not supplied"),
                "producer": _unknown("artifact receipts were not supplied"),
                "note": "No artifact-backed verification is possible.",
            }
        ]
    normalised = []
    for row in rows:
        normalised.append(
            {
                "logical_role": _pick(row, "logical_role", "role", "id", "name"),
                "present": _pick(row, "present"),
                "source_status": _pick(row, "source_status", "status"),
                "server_relative_path": _pick(row, "server_relative_path", "relative_path", "path"),
                "byte_size": _pick(row, "byte_size", "size"),
                "sha256": _pick(row, "sha256", "hash"),
                "producer": _pick(row, "producer", "producer_command_or_stage"),
                "note": _pick(row, "note", "reason"),
            }
        )
    return normalised


def _normalise_claim_boundary(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = _mapping(payload.get("claim_boundary"))
    supported = raw.get("supported", payload.get("supported_claims"))
    not_supported = raw.get("not_supported", payload.get("unsupported_claims"))
    evidence_boundary = raw.get("evidence_boundary", payload.get("evidence_boundary"))
    return {
        "supported": _json_safe(supported)
        if supported is not None
        else [_unknown("supported claims were not supplied")],
        "not_supported": _json_safe(not_supported)
        if not_supported is not None
        else [_unknown("unsupported claims were not supplied")],
        "evidence_boundary": _json_safe(evidence_boundary)
        if evidence_boundary is not None
        else _unknown("evidence boundary was not supplied"),
    }


def _runtime_has_real_protocol_deviation(runtime: Mapping[str, Any]) -> bool:
    rows = _records(runtime.get("protocol_deviations"), id_key="deviation_id")
    return any(str(row.get("deviation_id", "")).strip().upper() != "NONE" for row in rows)


def _invalidate_canonical_for_protocol_deviation(report: dict[str, Any]) -> None:
    """Keep direct renderer use from preserving a positive claim after a deviation."""

    report["identity"]["final_run_state"] = "CONTRACT_INVALID"
    report["identity"]["source_status"] = "protocol_deviation"
    report["one_sentence_conclusion"] = (
        "服务器报告了科学协议偏差；结果可保留描述，但不支持性能或资格结论。"
    )
    for panel in report["panels"].values():
        panel["status"] = "CONTRACT_INVALID"
    for primary in report["primary_contrast"]:
        primary["decision"] = "CONTRACT_INVALID"
        primary["claim"] = "No performance or mechanism claim: a protocol deviation occurred."
    qualification = report["qualification"]
    qualification["overall_status"] = "CONTRACT_INVALID"
    qualification["panel_statuses"] = {panel: "CONTRACT_INVALID" for panel in PANEL_NAMES}
    for gate in qualification["gates"]:
        gate["status"] = "CONTRACT_INVALID"
        gate["implication"] = "protocol deviation blocks qualification interpretation"
    for control in report["controls"]:
        control["status"] = "CONTRACT_INVALID"
    report["claim_boundary"]["supported"] = [
        "Only descriptive artifact retention; protocol deviation blocks scientific performance claims."
    ]
    report["claim_boundary"]["not_supported"] = [
        "Any registered qualification or mechanism conclusion from this deviated run.",
        *_sequence(report["claim_boundary"]["not_supported"]),
    ]
    report["next_step"] = (
        "Register the deviation as a new protocol or restore this protocol and rerun."
    )


def normalise_server_return(
    scoring_payload: Mapping[str, Any],
    receipts: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the canonical machine-readable report object.

    Missing fields remain explicit unknown objects.  The function accepts either
    mappings keyed by record id or sequences of record mappings for checks,
    controls, gates, changes, incidents, and receipts.
    """

    if not isinstance(scoring_payload, Mapping):
        raise TypeError("scoring_payload must be a mapping")
    if runtime_metadata is not None and not isinstance(runtime_metadata, Mapping):
        raise TypeError("runtime_metadata must be a mapping or None")
    if (
        receipts is not None
        and not isinstance(receipts, Mapping)
        and not (
            isinstance(receipts, Sequence) and not isinstance(receipts, str | bytes | bytearray)
        )
    ):
        raise TypeError("receipts must be a mapping, a sequence of mappings, or None")

    payload = _mapping(_json_safe(scoring_payload))
    runtime = _mapping(_json_safe(runtime_metadata or {}))
    runtime_changes = _mapping(runtime.get("changes"))

    conclusion = _pick(
        payload,
        "one_sentence_conclusion",
        "conclusion",
        reason="one-sentence conclusion was not supplied; the renderer will not infer one",
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "identity": _normalise_identity(payload, runtime),
        "one_sentence_conclusion": conclusion,
        "selection_and_freeze": _normalise_selection(payload),
        "validity_checks": _normalise_validity(payload),
        "denominator_closure": _normalise_denominators(payload),
        "panels": _normalise_panels(payload),
        "primary_contrast": _normalise_primary(payload),
        "qualification": _normalise_qualification(payload),
        "controls": _normalise_controls(payload),
        "headroom": _normalise_headroom(payload),
        "engineering_adaptations": _normalise_change_rows(
            runtime.get(
                "engineering_adaptations",
                runtime_changes.get(
                    "engineering_adaptations", payload.get("engineering_adaptations")
                ),
            ),
            id_key="adaptation_id",
            missing_reason=(
                "engineering adaptations were not supplied; use an explicit NONE record "
                "when none occurred"
            ),
        ),
        "protocol_deviations": _normalise_change_rows(
            runtime.get(
                "protocol_deviations",
                runtime_changes.get("protocol_deviations", payload.get("protocol_deviations")),
            ),
            id_key="deviation_id",
            missing_reason=(
                "protocol deviations were not supplied; use an explicit NONE record when "
                "none occurred"
            ),
        ),
        "incidents": _normalise_change_rows(
            runtime.get(
                "incidents",
                runtime.get("incident_ledger", payload.get("incidents")),
            ),
            id_key="incident_id",
            missing_reason=(
                "incident/retry ledger was not supplied; use an explicit NONE record when "
                "none occurred"
            ),
        ),
        "artifact_receipts": _normalise_receipts(payload, receipts),
        "claim_boundary": _normalise_claim_boundary(payload),
        "next_step": _pick(
            payload,
            "next_step",
            "authorized_next_step",
            reason="next step was not supplied",
        ),
    }
    if _runtime_has_real_protocol_deviation(runtime):
        _invalidate_canonical_for_protocol_deviation(report)
    return report


def _render_identity(report: Mapping[str, Any]) -> str:
    identity = _mapping(report["identity"])
    fields = (
        ("experiment_id", "experiment_id"),
        ("protocol_version", "protocol_version"),
        ("source_status", "source_status"),
        ("final_run_state", "final_run_state"),
        ("git_commit", "git_commit"),
        ("config_sha256", "config_sha256"),
        ("protocol_sha256", "protocol_sha256"),
        ("scientific_implementation_sha256", "scientific_implementation_sha256"),
        ("run_id", "run_id"),
        ("generated_at_utc", "generated_at_utc"),
        ("new_model_calls", "new_model_calls"),
        ("new_training_runs", "new_training_runs"),
        ("python", "python"),
        ("platform", "platform"),
        ("numpy", "numpy"),
        ("pytorch", "pytorch"),
        ("cuda", "cuda"),
        ("device", "device"),
    )
    return _table(
        ("字段", "值"),
        [
            (label, identity.get(key, _unknown(f"{key} was not normalised")))
            for key, label in fields
        ],
    )


def _render_validity(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = ("check_id", "expected", "observed", "status", "evidence", "consequence")
    return _table(headers, [[row.get(key) for key in headers] for row in rows])


def _render_selection(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = (
        "panel",
        "independent_root_dyads",
        "metric",
        "winner",
        "candidate_scores",
        "tie_order",
        "selected_at_utc",
        "package_git_commit",
        "confirmation_git_commit",
        "git_commit_status",
        "scientific_implementation_sha256",
        "selection_row_files",
        "confirmation_generated_at_utc",
        "freshness_status",
    )
    return _table(headers, [[row.get(key) for key in headers] for row in rows])


def _render_denominators(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = (
        "panel",
        "arm",
        "expected_roots",
        "observed_roots",
        "expected_episodes",
        "scored",
        "success",
        "timeout",
        "numeric_failure",
        "infrastructure_invalid",
        "missing",
        "duplicate",
        "fixed_denominator_included",
    )
    return _table(headers, [[row.get(key) for key in headers] for row in rows])


def _render_arm_panel(panel_name: str, panel: Mapping[str, Any]) -> str:
    headers = (
        "arm",
        "independent_roots",
        "episodes",
        "l1_completion",
        "l2_completion",
        "joint_completion",
        "primary_efficiency",
        "primary_efficiency_ci",
        "mean_real_actions",
        "capped_action_cost",
        "excess_actions",
        "actions_to_decisive_feedback",
        "l1_capped_action_cost",
        "l1_cost_efficiency",
        "l2_cost_efficiency",
        "directional_correctness",
        "teacher_intent_agreement",
        "prior_flip_teacher_agreement",
        "repeat_state",
        "noop",
        "invalid",
        "reset",
    )
    arms = _sequence(panel.get("arms"))
    table = _table(headers, [[_mapping(row).get(key) for key in headers] for row in arms])
    return f"### {panel_name}\n\n- panel status: `{_cell(panel.get('status'))}`\n\n{table}"


def _render_primary(primary: Sequence[Mapping[str, Any]]) -> str:
    headers = (
        "panel",
        "contrast_id",
        "estimand",
        "estimate",
        "ci",
        "root_level_sd",
        "threshold_or_margin",
        "multiplicity",
        "decision",
        "claim",
    )
    return _table(headers, [[row.get(key) for key in headers] for row in primary])


def _render_qualification(qualification: Mapping[str, Any]) -> str:
    summary = _table(
        ("资格字段", "值"),
        [
            ("overall_status", qualification.get("overall_status")),
            *[
                (panel_name, _mapping(qualification.get("panel_statuses")).get(panel_name))
                for panel_name in PANEL_NAMES
            ],
        ],
    )
    headers = ("gate_id", "threshold", "estimate", "ci_or_bound", "status", "implication")
    gates = _sequence(qualification.get("gates"))
    gate_table = _table(headers, [[_mapping(row).get(key) for key in headers] for row in gates])
    return f"{summary}\n\n{gate_table}"


def _render_controls(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = (
        "panel",
        "control",
        "expected_signature",
        "observed",
        "status",
        "interpretation_limit",
    )
    return _table(headers, [[row.get(key) for key in headers] for row in rows])


def _render_headroom(headroom: Mapping[str, Any]) -> str:
    headers = (
        "panel",
        "teacher_minus_nearest",
        "teacher_minus_progress",
        "decision_disagreement_fraction",
        "task_classification",
        "gap_quantiles",
        "evidence",
    )
    return _table(
        headers,
        [
            [panel_name, *[_mapping(headroom.get(panel_name)).get(key) for key in headers[1:]]]
            for panel_name in PANEL_NAMES
        ],
    )


def _render_dynamic_records(rows: Sequence[Mapping[str, Any]], id_key: str) -> str:
    keys: list[str] = [id_key]
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    return _table(
        keys,
        [[row.get(key, _unknown(f"{key} not supplied")) for key in keys] for row in rows],
    )


def _render_receipts(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = (
        "logical_role",
        "present",
        "source_status",
        "server_relative_path",
        "byte_size",
        "sha256",
        "producer",
        "note",
    )
    return _table(headers, [[row.get(key) for key in headers] for row in rows])


def _bullets(value: Any) -> str:
    values = _sequence(value)
    if not values:
        values = [value]
    return "\n".join(f"- {_cell(item)}" for item in values)


def _json_block(value: Mapping[str, Any]) -> str:
    body = json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    longest = 0
    current = 0
    for character in body:
        if character == "`":
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    fence = "`" * max(3, longest + 1)
    return f"{fence}json\n{body}\n{fence}"


def render_server_return(
    scoring_payload: Mapping[str, Any],
    receipts: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Render ``STAGE_01_SERVER_RETURN.zh.md`` as a Unicode string."""

    report = normalise_server_return(scoring_payload, receipts, runtime_metadata)
    panels = _mapping(report["panels"])
    claim_boundary = _mapping(report["claim_boundary"])

    sections = [
        "# Stage 1A 服务器唯一结果回传",
        (
            "> 本文档是本次服务器运行的唯一手工回传文件。"
            "它足以支持当前阶段的"
            "资格与下一步决策，但不能替代服务器原始工件的独立重评分。"
        ),
        "## 1. 身份与一句话结论",
        _render_identity(report),
        f"**一句话结论：** {_cell(report['one_sentence_conclusion'])}",
        "## 2. Selection 与实现冻结",
        _render_selection(_sequence(report["selection_and_freeze"])),
        "## 3. 有效性检查",
        _render_validity(_sequence(report["validity_checks"])),
        "## 4. 分母闭合",
        _render_denominators(_sequence(report["denominator_closure"])),
        "## 5. 两个面板的完整 arm 结果",
        _render_arm_panel("core_uniform", _mapping(panels.get("core_uniform"))),
        _render_arm_panel(
            "prior_conditioned_goal_ordering",
            _mapping(panels.get("prior_conditioned_goal_ordering")),
        ),
        "## 6. 主对比与资格",
        "### 主对比",
        _render_primary([_mapping(row) for row in _sequence(report["primary_contrast"])]),
        "### 资格矩阵",
        _render_qualification(_mapping(report["qualification"])),
        "## 7. Controls 与 headroom",
        "### Controls",
        _render_controls(_sequence(report["controls"])),
        "### Headroom",
        _render_headroom(_mapping(report["headroom"])),
        "## 8. 工程适配、协议偏差与 incident/retry",
        "### Engineering adaptations",
        _render_dynamic_records(
            [_mapping(row) for row in _sequence(report["engineering_adaptations"])],
            "adaptation_id",
        ),
        "### Protocol deviations",
        _render_dynamic_records(
            [_mapping(row) for row in _sequence(report["protocol_deviations"])],
            "deviation_id",
        ),
        "### Incident/retry ledger",
        _render_dynamic_records(
            [_mapping(row) for row in _sequence(report["incidents"])],
            "incident_id",
        ),
        "## 9. Artifact receipts",
        _render_receipts(_sequence(report["artifact_receipts"])),
        "## 10. Claim boundary 与 next step",
        "### 本实验支持",
        _bullets(claim_boundary.get("supported")),
        "### 本实验不支持",
        _bullets(claim_boundary.get("not_supported")),
        "### 证据边界",
        _cell(claim_boundary.get("evidence_boundary")),
        "### 下一步",
        _cell(report["next_step"]),
        "## 11. 机器可读 JSON",
        _json_block(report),
    ]
    return "\n\n".join(sections).rstrip() + "\n"


def render_markdown(
    scoring_payload: Mapping[str, Any],
    receipts: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Compatibility alias for :func:`render_server_return`."""

    return render_server_return(scoring_payload, receipts, runtime_metadata)


def write_server_return(
    scoring_payload: Mapping[str, Any],
    receipts: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
    output_path: str | Path = DEFAULT_OUTPUT_NAME,
) -> Path:
    """Write the sole server-return document and return its path."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_server_return(scoring_payload, receipts, runtime_metadata),
        encoding="utf-8",
    )
    return path


__all__ = [
    "DEFAULT_OUTPUT_NAME",
    "PANEL_ARMS",
    "REGISTERED_ARMS",
    "SCHEMA_VERSION",
    "normalise_server_return",
    "render_markdown",
    "render_server_return",
    "write_server_return",
]
