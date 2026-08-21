"""Render the sole Stage 1B-replay server-return Markdown document.

The renderer is deliberately pure and standard-library only.  It turns a score
payload, artifact receipts, and runtime metadata into one canonical object, then
renders both the human-readable tables and the JSON appendix from that same
object.  It never reads server artifacts or infers a scientific result from a
metric.  Missing values remain explicit ``{"value": null, "reason": ...}``
objects.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "stage01b-replay-server-return-v1"
DEFAULT_OUTPUT_NAME = "STAGE_01B_REPLAY_SERVER_RETURN.zh.md"
PROTOCOL_ID = "arc-agi3-stage01b-history-reader-replay-v1"

PANEL_NAMES = ("core_uniform", "prior_conditioned_goal_ordering")
REGISTERED_ARMS = (
    "exact_belief_replay",
    "structured_history_oracle",
    "reader_adapted_main",
    "reader_zero_shot",
    "reader_scratch",
    "level_reset_prior_only",
    "last_factual_win_t7",
    "key_event_direction_masked",
    "postfeedback_tail_masked",
    "opposite_twin_history",
    "same_target_donor",
    "history_shuffle",
    "reader_computed_but_blocked",
)
READER_SEEDS = (2026081431, 2026081432, 2026081433, 2026081434, 2026081435)
REGISTERED_STATES = (
    "CONTRACT_INVALID",
    "ASSAY_INDETERMINATE_UPSTREAM_T7",
    "ASSAY_INDETERMINATE_NO_BELIEF_HEADROOM",
    "VALID_TEACHER_POLICY_SHORTCUT",
    "VALID_NEGATIVE_READER",
    "VALID_INCONCLUSIVE",
    "VALID_CORE_ONLY_ORDERING_TRANSFER_FAILURE",
    "QUALIFIED_STAGE1B_REPLAY",
)

_EXPECTED_ROWS = {
    "core_uniform": 2304 * 2,
    "prior_conditioned_goal_ordering": 2304 * 2 * 2,
}

_VALIDITY_CONTRACT = (
    (
        "orbit_exclusion",
        "Stage 1A/Stage 1B train-selection-confirmation D4 orbits have zero overlap",
    ),
    ("denominator_exact_once", "every registered confirmation row is included exactly once"),
    (
        "prefix_pairing",
        "model-visible prefixes are byte-identical across paired arms before intervention",
    ),
    ("forbidden_field_exposure", "zero forbidden or future field exposure"),
    ("no_reader_writeback", "reader branch events never write back into reader history"),
    ("frozen_components", "T7 and the registered Stage 1A downstream remain frozen"),
    ("exact_replay_match", "exact replay reproduces the frozen Stage 1A L2 branch exactly"),
    ("freeze_freshness", "confirmation histories were generated after the global reader freeze"),
    ("finite_root_first", "all outputs are finite and scoring aggregates roots first"),
    ("protocol_deviation_free", "runtime ledger contains an explicit NONE deviation record"),
)

_CONTROL_CONTRACT = (
    (
        "t7_headroom",
        "fresh_win_t7_accuracy",
        "accuracy >= 0.95 and 95% CI lower bound >= 0.90",
    ),
    (
        "t7_headroom",
        "structured_history_oracle_exact_match",
        "exact match >= 1.00",
    ),
    ("t7_headroom", "exact_replay_match", "exact replay match >= 1.00"),
    (
        "t7_headroom",
        "exact_minus_level_reset_l2_efficiency",
        "point >= 0.02 and 95% CI lower bound > 0",
    ),
    (
        "t7_headroom",
        "exact_flipped_first_intent_disagreement",
        "disagreement >= 0.95",
    ),
    (
        "reader",
        "reader_first_intent_agreement",
        "point >= 0.95 and 95% CI lower bound >= 0.90",
    ),
    (
        "reader",
        "reader_minus_level_reset_l2_efficiency",
        "point >= 0.02 and 95% CI lower bound > 0",
    ),
    (
        "causal_support",
        "p2_first_intent_agreement",
        "point >= 0.95 and 95% CI lower bound >= 0.90",
    ),
    (
        "causal_support",
        "tail_masked_first_intent_agreement",
        "point >= 0.95 and 95% CI lower bound >= 0.90",
    ),
    (
        "causal_support",
        "opposite_history_route_flip",
        "point >= 0.95 and 95% CI lower bound >= 0.90",
    ),
)

_EXPECTED_RECEIPTS = (
    "roots",
    "prefix_banks",
    "frames",
    "t7_logits_sqlite",
    "training_logs",
    "reader_checkpoints",
    "reader_freeze_receipt",
    "branch_traces",
    "complete_confirmation_rows",
    "root_aggregates",
    "bootstrap_payload",
    "runtime_metadata",
    "canonical_score_payload",
    "artifact_receipts",
)

_UNSUPPORTED_CLAIMS = (
    "reader can handle live, reader-controlled histories or online distribution shift",
    "reader updates continuously within a query or replaces the pre-feedback prior",
    "the model learned physical dynamics, open rules, or open goals",
    "HistoryGRU is necessarily better than the last factual WIN frame",
    "JEPA is necessary for the observed result",
    "this is an ARC-AGI-3 benchmark or general world-model capability result",
)

_MISSING = object()


def _unknown(reason: str) -> dict[str, Any]:
    return {"value": None, "reason": str(reason)}


def _is_unknown(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("value", _MISSING) is None
        and isinstance(value.get("reason"), str)
    )


def _json_safe(value: Any) -> Any:
    if _is_unknown(value):
        return {"value": None, "reason": str(value["reason"])}
    if value is None:
        return _unknown("supplied value is null")
    if isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return _unknown(f"non-finite numeric value: {value!r}")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_json_safe(item) for item in value]
    return str(value)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return list(value)
    return []


def _pick(source: Mapping[str, Any], *keys: str, reason: str | None = None) -> Any:
    for key in keys:
        if key in source and source[key] is not None:
            return _json_safe(source[key])
    label = "/".join(keys) if keys else "value"
    return _unknown(reason or f"{label} was not supplied")


def _pick_sources(
    sources: Sequence[Mapping[str, Any]], *keys: str, reason: str | None = None
) -> Any:
    for source in sources:
        value = _pick(source, *keys)
        if not _is_unknown(value):
            return value
    label = "/".join(keys) if keys else "value"
    return _unknown(reason or f"{label} was not supplied")


def _pick_or(source: Mapping[str, Any], aliases: Sequence[str], default: Any) -> Any:
    """Return a supplied value or a registered, non-inferred contract value."""

    value = _pick(source, *aliases)
    return default if _is_unknown(value) else value


def _slug(value: Any) -> str:
    if _is_unknown(value):
        return ""
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _records(value: Any, *, id_key: str) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        if id_key in value:
            return [{str(key): _json_safe(item) for key, item in value.items()}]
        rows: list[dict[str, Any]] = []
        for key in sorted(value, key=lambda item: str(item)):
            item = value[key]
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


def _merge_mapping(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = {str(key): value for key, value in base.items()}
    for key, value in override.items():
        key = str(key)
        if isinstance(result.get(key), Mapping) and isinstance(value, Mapping):
            result[key] = _merge_mapping(_mapping(result[key]), value)
        else:
            result[key] = value
    return result


def _additional_fields(raw: Mapping[str, Any], used: Sequence[str]) -> dict[str, Any]:
    excluded = set(used)
    return {
        str(key): _json_safe(raw[key])
        for key in sorted(raw, key=lambda item: str(item))
        if key not in excluded
    }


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


def _panel_source(payload: Mapping[str, Any], panel_name: str) -> Mapping[str, Any]:
    panels = _mapping(payload.get("panels"))
    candidate = panels.get(panel_name)
    if isinstance(candidate, Mapping):
        return candidate
    candidate = payload.get(panel_name)
    return _mapping(candidate)


def _normalise_identity(payload: Mapping[str, Any], runtime: Mapping[str, Any]) -> dict[str, Any]:
    identity = _mapping(payload.get("identity"))
    runtime_identity = _mapping(runtime.get("identity", runtime.get("run_identity")))
    sources = (identity, payload, runtime_identity, runtime)
    return {
        "renderer_schema_version": SCHEMA_VERSION,
        "registered_protocol_id": PROTOCOL_ID,
        "experiment_id": _pick_sources(sources, "experiment_id", "experiment"),
        "protocol_id": _pick_sources(sources, "protocol_id", "protocol_version"),
        "source_schema_version": _pick_sources(sources, "schema_version"),
        "source_status": _pick_sources(sources, "source_status"),
        "final_run_state": _pick_sources(
            sources, "final_run_state", "final_state", reason="final run state was not supplied"
        ),
        "overall_status": _pick_sources(
            sources, "overall_status", reason="overall qualification status was not supplied"
        ),
        "run_id": _pick_sources(sources, "run_id"),
        "git_commit": _pick_sources(sources, "git_commit", "commit", "commit_sha"),
        "config_sha256": _pick_sources(
            sources, "config_sha256", "scientific_config_sha256"
        ),
        "protocol_sha256": _pick_sources(sources, "protocol_sha256"),
        "scientific_implementation_sha256": _pick_sources(
            sources, "scientific_implementation_sha256", "implementation_sha256"
        ),
        "freeze_receipt_sha256": _pick_sources(sources, "freeze_receipt_sha256"),
        "generated_at_utc": _pick_sources(
            sources, "generated_at_utc", "completed_at_utc", "timestamp_utc"
        ),
    }


_UPSTREAM_EXPECTED = {
    "stage1a_confirmation_source": (
        "Stage 1A protocol arc-agi3-stage01-active-goal-discovery-v1, arm active_goal_main"
    ),
    "v3_3_reader_bundle": (
        "switchdoor-action-jepa-v3-3-noisy-history bundle with five identity-mapped seeds"
    ),
    "vjepa2_encoder": (
        "facebookresearch/vjepa2_1_vit_base_384 EMA encoder at the registered commit/checkpoint"
    ),
}


def _normalise_upstream(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = payload.get("upstream_bindings", payload.get("upstream"))
    rows = _records(raw, id_key="binding")
    indexed: dict[str, Mapping[str, Any]] = {}
    extras: list[Mapping[str, Any]] = []
    aliases = {
        "stage1a": "stage1a_confirmation_source",
        "stage1a_source": "stage1a_confirmation_source",
        "stage1a_confirmation": "stage1a_confirmation_source",
        "v3_3": "v3_3_reader_bundle",
        "v33": "v3_3_reader_bundle",
        "reader_bundle": "v3_3_reader_bundle",
        "encoder": "vjepa2_encoder",
        "vjepa2": "vjepa2_encoder",
    }
    for row in rows:
        key = aliases.get(_slug(row.get("binding", row.get("role"))), _slug(row.get("binding")))
        if key in _UPSTREAM_EXPECTED:
            indexed[key] = _merge_mapping(indexed.get(key, {}), row)
        else:
            extras.append(row)
    result = []
    for binding, expected in _UPSTREAM_EXPECTED.items():
        row = _mapping(indexed.get(binding))
        result.append(
            {
                "binding": binding,
                "expected": _pick_or(row, ("expected", "required"), expected),
                "observed": _pick(
                    row,
                    "observed",
                    "identity",
                    "value",
                    "checkpoint",
                    reason=f"observed identity for {binding} was not supplied",
                ),
                "status": _pick(row, "status", "result"),
                "evidence": _pick(row, "evidence", "receipt", "path", "sha256"),
                "note": _pick(row, "note", "reason"),
                "additional_fields": _additional_fields(
                    row,
                    (
                        "binding",
                        "role",
                        "expected",
                        "required",
                        "observed",
                        "identity",
                        "value",
                        "checkpoint",
                        "status",
                        "result",
                        "evidence",
                        "receipt",
                        "path",
                        "sha256",
                        "note",
                        "reason",
                    ),
                ),
            }
        )
    for row in sorted(extras, key=lambda item: _slug(item.get("binding"))):
        result.append(
            {
                "binding": _pick(row, "binding", "role", "id", "name"),
                "expected": _pick(row, "expected", "required"),
                "observed": _pick(row, "observed", "identity", "value", "checkpoint"),
                "status": _pick(row, "status", "result"),
                "evidence": _pick(row, "evidence", "receipt", "path", "sha256"),
                "note": _pick(row, "note", "reason"),
                "additional_fields": _json_safe(row),
            }
        )
    return result


def _normalise_freeze(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = _mapping(
        payload.get(
            "freeze_and_freshness",
            payload.get("reader_freeze", payload.get("selection_and_freeze")),
        )
    )
    fields: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("freeze_receipt_id", ("freeze_receipt_id", "receipt_id")),
        ("freeze_receipt_sha256", ("freeze_receipt_sha256", "receipt_sha256")),
        ("frozen_at_utc", ("frozen_at_utc", "freeze_at_utc", "selected_at_utc")),
        (
            "confirmation_generated_at_utc",
            ("confirmation_generated_at_utc", "confirmation_created_at_utc"),
        ),
        (
            "confirmation_opened_at_utc",
            ("confirmation_opened_at_utc", "confirmation_scored_at_utc"),
        ),
        ("freshness_status", ("freshness_status", "freshness", "status")),
        ("selection_data_sha256", ("selection_data_sha256", "selection_sha256")),
        (
            "confirmation_manifest_sha256",
            ("confirmation_manifest_sha256", "confirmation_sha256"),
        ),
        (
            "scientific_implementation_sha256",
            ("scientific_implementation_sha256", "implementation_sha256"),
        ),
        ("reader_bundle_sha256", ("reader_bundle_sha256", "bundle_sha256")),
        ("mutations_after_freeze", ("mutations_after_freeze", "post_freeze_mutations")),
        ("status", ("status", "freeze_status")),
        ("evidence", ("evidence", "receipt", "path")),
    )
    summary: dict[str, Any] = {}
    used: list[str] = []
    for output, aliases in fields:
        summary[output] = _pick(raw, *aliases, reason=f"{output} was not supplied")
        used.extend(aliases)
    summary["additional_fields"] = _additional_fields(
        raw, (*used, "seed_records", "readers", "reader_seeds", "checkpoints")
    )

    seed_raw = raw.get("seed_records", raw.get("readers", raw.get("reader_seeds")))
    seed_rows = _records(seed_raw, id_key="seed")
    indexed = {_slug(row.get("seed")): row for row in seed_rows}
    normalised_seeds = []
    for seed in READER_SEEDS:
        row = _mapping(indexed.get(str(seed)))
        normalised_seeds.append(
            {
                "seed": seed,
                "upstream_checkpoint": _pick(
                    row, "upstream_checkpoint", "source_checkpoint", "v33_checkpoint"
                ),
                "adapted_checkpoint": _pick(row, "adapted_checkpoint", "checkpoint"),
                "scratch_checkpoint": _pick(row, "scratch_checkpoint"),
                "final_epoch": _pick(row, "final_epoch", "epoch"),
                "status": _pick(row, "status", "result"),
                "evidence": _pick(row, "evidence", "receipt", "sha256", "path"),
                "additional_fields": _json_safe(row),
            }
        )
    return {"summary": summary, "seed_records": normalised_seeds}


_VALIDITY_ALIASES = {
    "zero_orbit_overlap": "orbit_exclusion",
    "d4_orbit_exclusion": "orbit_exclusion",
    "all_rows_once": "denominator_exact_once",
    "denominator_closure": "denominator_exact_once",
    "paired_prefix_identity": "prefix_pairing",
    "prefix_byte_identity": "prefix_pairing",
    "no_forbidden_fields": "forbidden_field_exposure",
    "forbidden_fields": "forbidden_field_exposure",
    "no_writeback": "no_reader_writeback",
    "frozen_t7_downstream": "frozen_components",
    "exact_replay": "exact_replay_match",
    "confirmation_freshness": "freeze_freshness",
    "finite_outputs": "finite_root_first",
    "root_first_scoring": "finite_root_first",
    "no_protocol_deviation": "protocol_deviation_free",
}


def _normalise_validity(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = payload.get("validity", payload.get("validity_checks"))
    if isinstance(raw, Mapping) and "checks" in raw:
        raw = raw["checks"]
    rows = _records(raw, id_key="check_id")
    indexed: dict[str, Mapping[str, Any]] = {}
    extras: list[Mapping[str, Any]] = []
    expected_ids = {item[0] for item in _VALIDITY_CONTRACT}
    for row in rows:
        source_id = _slug(row.get("check_id", row.get("id", row.get("name"))))
        check_id = _VALIDITY_ALIASES.get(source_id, source_id)
        if check_id in expected_ids:
            indexed[check_id] = _merge_mapping(indexed.get(check_id, {}), row)
        else:
            extras.append(row)
    result = []
    for check_id, expected in _VALIDITY_CONTRACT:
        row = _mapping(indexed.get(check_id))
        result.append(
            {
                "check_id": check_id,
                "expected": _pick_or(row, ("expected", "requirement"), expected),
                "observed": _pick(row, "observed", "value"),
                "status": _pick(row, "status", "result", "decision"),
                "evidence": _pick(row, "evidence", "receipt", "path"),
                "consequence": _pick(row, "consequence", "implication", "reason"),
                "additional_fields": _json_safe(row),
            }
        )
    for row in sorted(extras, key=lambda item: _slug(item.get("check_id"))):
        result.append(
            {
                "check_id": _pick(row, "check_id", "id", "name"),
                "expected": _pick(row, "expected", "requirement"),
                "observed": _pick(row, "observed", "value"),
                "status": _pick(row, "status", "result", "decision"),
                "evidence": _pick(row, "evidence", "receipt", "path"),
                "consequence": _pick(row, "consequence", "implication", "reason"),
                "additional_fields": _json_safe(row),
            }
        )
    return result


def _normalise_validity_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = _mapping(payload.get("validity", payload.get("validity_checks")))
    return {
        "status": _pick(raw, "status", "overall_status", "result"),
        "check_count": _pick(raw, "check_count", "checks_evaluated"),
        "failed_check_count": _pick(raw, "failed_check_count", "failures"),
        "evidence": _pick(raw, "evidence", "receipt", "path"),
        "additional_fields": _additional_fields(
            raw,
            (
                "status",
                "overall_status",
                "result",
                "check_count",
                "checks_evaluated",
                "failed_check_count",
                "failures",
                "evidence",
                "receipt",
                "path",
                "checks",
            ),
        ),
    }


def _denominator_rows(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Mapping):
        return _records(value, id_key="arm")
    rows: list[dict[str, Any]] = []
    if "panel" in value and "arm" in value:
        return [{str(key): _json_safe(item) for key, item in value.items()}]
    if not any(panel in value for panel in PANEL_NAMES) and any(
        key in value
        for key in (
            "status",
            "split",
            "histories",
            "expected_rows",
            "observed_rows",
            "rows_by_panel",
        )
    ):
        return []
    for panel_name in PANEL_NAMES:
        panel = value.get(panel_name)
        if not isinstance(panel, Mapping):
            continue
        arm_map = panel.get("arms", panel)
        if isinstance(arm_map, Mapping):
            for arm in sorted(arm_map, key=lambda item: str(item)):
                item = arm_map[arm]
                row = dict(_mapping(item)) if isinstance(item, Mapping) else {"value": item}
                row.setdefault("panel", panel_name)
                row.setdefault("arm", str(arm))
                rows.append({str(key): _json_safe(val) for key, val in row.items()})
    if rows:
        return rows
    return _records(value, id_key="arm")


_DENOM_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("observed_independent_roots", ("observed_independent_roots", "independent_roots", "roots")),
    ("observed_rows", ("observed_rows", "rows", "row_count")),
    ("scored_rows", ("scored_rows", "scored", "denominator_count", "rows")),
    ("success_rows", ("success_rows", "success", "successful")),
    ("timeout_rows", ("timeout_rows", "timeout", "timeouts")),
    ("numeric_failure_rows", ("numeric_failure_rows", "numeric_failure")),
    (
        "infrastructure_invalid_rows",
        ("infrastructure_invalid_rows", "infrastructure_invalid", "runtime_invalid"),
    ),
    ("missing_rows", ("missing_rows", "missing", "missing_count")),
    ("duplicate_rows", ("duplicate_rows", "duplicate", "duplicates")),
    (
        "fixed_denominator_included",
        ("fixed_denominator_included", "included", "all_registered_rows_included"),
    ),
    ("status", ("status", "result")),
    ("evidence", ("evidence", "receipt", "path")),
)


def _normalise_denominator(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = _denominator_rows(
        payload.get("denominator", payload.get("denominator_closure", payload.get("denominators")))
    )
    for panel_name in PANEL_NAMES:
        panel = _panel_source(payload, panel_name)
        for row in _denominator_rows(panel.get("denominator")):
            row.setdefault("panel", panel_name)
            rows.append(row)
    indexed: dict[tuple[str, str], Mapping[str, Any]] = {}
    extras: list[Mapping[str, Any]] = []
    for row in rows:
        panel = str(row.get("panel", ""))
        arm = str(row.get("arm", row.get("condition", "")))
        if panel in PANEL_NAMES and arm in REGISTERED_ARMS:
            indexed[(panel, arm)] = _merge_mapping(indexed.get((panel, arm), {}), row)
        else:
            extras.append(row)
    global_raw = _mapping(
        payload.get("denominator", payload.get("denominator_closure", payload.get("denominators")))
    )
    global_status = _pick(global_raw, "status", "result")
    for panel_name in PANEL_NAMES:
        panel_source = _panel_source(payload, panel_name)
        panel_primary = _mapping(panel_source.get("primary"))
        panel_roots = _pick(
            panel_primary,
            "independent_root_dyads",
            "independent_roots",
            "roots",
            "n_roots",
        )
        for arm_row in _arm_records(_panel_source(payload, panel_name)):
            arm = str(arm_row.get("arm", arm_row.get("condition", "")))
            if arm not in REGISTERED_ARMS:
                continue
            fallback: dict[str, Any] = dict(arm_row)
            if not _is_unknown(panel_roots):
                fallback.setdefault("observed_independent_roots", panel_roots)
            if not _is_unknown(global_status):
                fallback.setdefault("status", global_status)
            if global_raw.get("missing_rows") == 0:
                fallback.setdefault("missing_rows", 0)
            if global_raw.get("duplicate_rows") == 0:
                fallback.setdefault("duplicate_rows", 0)
            if global_raw.get("invalid_rows") == 0:
                fallback.setdefault("infrastructure_invalid_rows", 0)
            if global_status == "PASS":
                fallback.setdefault("fixed_denominator_included", True)
            indexed[(panel_name, arm)] = _merge_mapping(
                fallback, indexed.get((panel_name, arm), {})
            )
    result = []
    for panel_name in PANEL_NAMES:
        for arm in REGISTERED_ARMS:
            raw = _mapping(indexed.get((panel_name, arm)))
            row: dict[str, Any] = {
                "panel": panel_name,
                "arm": arm,
                "expected_independent_roots": 2304,
                "expected_rows": _EXPECTED_ROWS[panel_name],
            }
            used = ["panel", "arm", "condition", "expected_independent_roots", "expected_rows"]
            for output, aliases in _DENOM_FIELDS:
                row[output] = _pick(
                    raw,
                    *aliases,
                    reason=f"{panel_name}.{arm}.{output} was not supplied",
                )
                used.extend(aliases)
            row["additional_fields"] = _additional_fields(raw, used)
            result.append(row)
    for raw in sorted(
        extras, key=lambda item: (str(item.get("panel", "")), str(item.get("arm", "")))
    ):
        result.append(
            {
                "panel": _pick(raw, "panel"),
                "arm": _pick(raw, "arm", "condition"),
                "expected_independent_roots": _pick(raw, "expected_independent_roots"),
                "expected_rows": _pick(raw, "expected_rows"),
                **{
                    output: _pick(raw, *aliases)
                    for output, aliases in _DENOM_FIELDS
                },
                "additional_fields": _json_safe(raw),
            }
        )
    return result


def _normalise_denominator_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = _mapping(
        payload.get("denominator", payload.get("denominator_closure", payload.get("denominators")))
    )
    return {
        "status": _pick(raw, "status", "result"),
        "split": _pick(raw, "split"),
        "histories": _pick(raw, "histories", "history_count"),
        "expected_rows": _pick(raw, "expected_rows"),
        "observed_rows": _pick(raw, "observed_rows"),
        "missing_rows": _pick(raw, "missing_rows", "missing"),
        "duplicate_rows": _pick(raw, "duplicate_rows", "duplicates"),
        "invalid_rows": _pick(raw, "invalid_rows", "invalid"),
        "rows_by_panel": _pick(raw, "rows_by_panel", "panel_rows"),
        "evidence": _pick(raw, "evidence", "receipt", "path"),
        "additional_fields": _additional_fields(
            raw,
            (
                "status",
                "result",
                "split",
                "histories",
                "history_count",
                "expected_rows",
                "observed_rows",
                "missing_rows",
                "missing",
                "duplicate_rows",
                "duplicates",
                "invalid_rows",
                "invalid",
                "rows_by_panel",
                "panel_rows",
                "evidence",
                "receipt",
                "path",
            ),
        ),
    }


_ARM_FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("independent_roots", ("independent_roots", "roots", "n_roots")),
    ("registered_rows", ("registered_rows", "rows", "n_rows")),
    ("scored_rows", ("scored_rows", "scored")),
    ("l2_completion", ("l2_completion", "l2_completion_rate", "completion")),
    (
        "l2_efficiency",
        (
            "l2_efficiency",
            "l2_cost_efficiency",
            "cap_normalized_cost_efficiency",
            "efficiency",
            "mean_l2_efficiency",
        ),
    ),
    ("l2_efficiency_ci", ("l2_efficiency_ci", "efficiency_ci", "ci")),
    ("first_intent_agreement", ("first_intent_agreement", "intent_agreement")),
    (
        "first_intent_agreement_ci",
        ("first_intent_agreement_ci", "intent_agreement_ci"),
    ),
    ("belief_nll", ("belief_nll", "nll", "NLL")),
    ("belief_brier", ("belief_brier", "brier", "Brier")),
    ("belief_accuracy", ("belief_accuracy", "accuracy")),
    ("belief_ece", ("belief_ece", "ece", "ECE")),
    (
        "overconfident_wrong_fraction",
        ("overconfident_wrong_fraction", "overconfident_wrong", "overconfident_error"),
    ),
    (
        "mean_capped_cost",
        ("mean_capped_cost", "capped_cost", "mean_action_cost", "mean_l2_capped_cost"),
    ),
    ("timeout_rows", ("timeout_rows", "timeouts", "timeout")),
    ("numeric_failure_rows", ("numeric_failure_rows", "numeric_failure")),
    ("invalid_rows", ("invalid_rows", "invalid")),
    ("status", ("status", "result")),
)


def _arm_records(panel: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = panel.get("arms", panel.get("arm_metrics", panel.get("conditions")))
    return _records(raw, id_key="arm")


def _normalise_arm_table(panel_name: str, panel: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = _arm_records(panel)
    indexed: dict[str, Mapping[str, Any]] = {}
    extras: list[Mapping[str, Any]] = []
    for row in rows:
        arm = str(row.get("arm", row.get("condition", "")))
        if arm in REGISTERED_ARMS:
            indexed[arm] = _merge_mapping(indexed.get(arm, {}), row)
        else:
            extras.append(row)
    result = []
    for arm in REGISTERED_ARMS:
        raw = _mapping(indexed.get(arm))
        metric_source = _merge_mapping(_mapping(raw.get("metrics")), raw)
        row: dict[str, Any] = {"arm": arm}
        used = ["arm", "condition", "metrics"]
        for output, aliases in _ARM_FIELDS:
            row[output] = _pick(
                metric_source,
                *aliases,
                reason=f"{panel_name}.{arm}.{output} was not supplied",
            )
            used.extend(aliases)
        row["additional_metrics"] = _additional_fields(metric_source, used)
        result.append(row)
    for raw in sorted(extras, key=lambda item: str(item.get("arm", ""))):
        metric_source = _merge_mapping(_mapping(raw.get("metrics")), raw)
        result.append(
            {
                "arm": _pick(raw, "arm", "condition", "id", "name"),
                **{output: _pick(metric_source, *aliases) for output, aliases in _ARM_FIELDS},
                "additional_metrics": _json_safe(metric_source),
            }
        )
    return result


_BELIEF_ARMS = (
    "reader_adapted_main",
    "reader_zero_shot",
    "reader_scratch",
    "last_factual_win_t7",
)


def _normalise_belief_metrics(panel_name: str, panel: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = panel.get("belief_metrics")
    if isinstance(raw, Mapping) and any(
        key in raw
        for key in ("nll", "NLL", "brier", "Brier", "accuracy", "ece", "ECE")
    ):
        rows = [{"arm": "reader_adapted_main", **raw}]
    else:
        rows = _records(raw, id_key="arm")
    indexed = {str(row.get("arm", "")): row for row in rows}
    result = []
    for arm in _BELIEF_ARMS:
        row = _mapping(indexed.get(arm))
        result.append(
            {
                "arm": arm,
                "independent_roots": _pick(row, "independent_roots", "roots", "n_roots"),
                "rows": _pick(row, "rows", "n_rows"),
                "nll": _pick(row, "nll", "NLL", "belief_nll"),
                "brier": _pick(row, "brier", "Brier", "belief_brier"),
                "accuracy": _pick(row, "accuracy", "belief_accuracy"),
                "ece": _pick(row, "ece", "ECE", "belief_ece"),
                "overconfident_wrong_fraction": _pick(
                    row,
                    "overconfident_wrong_fraction",
                    "overconfident_wrong",
                    "overconfident_error",
                ),
                "first_intent_agreement": _pick(
                    row, "first_intent_agreement", "intent_agreement"
                ),
                "first_intent_agreement_ci": _pick(
                    row, "first_intent_agreement_ci", "intent_agreement_ci"
                ),
                "status": _pick(row, "status", "result"),
                "additional_fields": _json_safe(row),
            }
        )
    return result


_CONTROL_ALIASES = {
    "fresh_t7": "fresh_win_t7_accuracy",
    "fresh_win_t7": "fresh_win_t7_accuracy",
    "t7_accuracy": "fresh_win_t7_accuracy",
    "structured_oracle": "structured_history_oracle_exact_match",
    "structured_oracle_match": "structured_history_oracle_exact_match",
    "structured_oracle_exact_match": "structured_history_oracle_exact_match",
    "exact_replay": "exact_replay_match",
    "exact_minus_reset": "exact_minus_level_reset_l2_efficiency",
    "exact_level_reset": "exact_minus_level_reset_l2_efficiency",
    "exact_minus_level_reset": "exact_minus_level_reset_l2_efficiency",
    "flipped_belief_headroom": "exact_flipped_first_intent_disagreement",
    "exact_flipped": "exact_flipped_first_intent_disagreement",
    "main_first_intent_agreement": "reader_first_intent_agreement",
    "reader_exact_first_intent_agreement": "reader_first_intent_agreement",
    "reader_reset": "reader_minus_level_reset_l2_efficiency",
    "reader_minus_reset": "reader_minus_level_reset_l2_efficiency",
    "reader_minus_level_reset": "reader_minus_level_reset_l2_efficiency",
    "p2": "p2_first_intent_agreement",
    "p2_agreement": "p2_first_intent_agreement",
    "p2_exact_first_intent_agreement": "p2_first_intent_agreement",
    "tail_mask": "tail_masked_first_intent_agreement",
    "postfeedback_tail_mask": "tail_masked_first_intent_agreement",
    "tail_exact_first_intent_agreement": "tail_masked_first_intent_agreement",
    "opposite": "opposite_history_route_flip",
    "opposite_twin_history": "opposite_history_route_flip",
}


def _control_records(value: Any, *, category: str | None = None) -> list[dict[str, Any]]:
    if not isinstance(value, Mapping):
        rows = _records(value, id_key="control_id")
        if category is not None:
            for row in rows:
                row.setdefault("category", category)
        return rows
    if any(key in value for key in ("control_id", "id", "estimate", "observed", "status")):
        row = {str(key): _json_safe(item) for key, item in value.items()}
        if category is not None:
            row.setdefault("category", category)
        return [row]
    rows: list[dict[str, Any]] = []
    for key in sorted(value, key=lambda item: str(item)):
        item = value[key]
        key_slug = _slug(key)
        if key_slug in {"t7_headroom", "reader", "causal_support", "controls", "headroom"}:
            rows.extend(_control_records(item, category=key_slug))
            continue
        row = dict(_mapping(item)) if isinstance(item, Mapping) else {"value": item}
        row.setdefault("control_id", str(key))
        if category is not None:
            row.setdefault("category", category)
        rows.append({str(field): _json_safe(val) for field, val in row.items()})
    return rows


def _normalise_controls(
    payload: Mapping[str, Any], panel_name: str, panel: Mapping[str, Any]
) -> list[dict[str, Any]]:
    rows = _control_records(panel.get("controls"))
    global_controls = payload.get("controls")
    if isinstance(global_controls, Mapping) and panel_name in global_controls:
        rows.extend(_control_records(global_controls[panel_name]))
    metrics = _mapping(panel.get("metrics"))
    panel_gates = _mapping(panel.get("gates"))
    control_gate = {
        "fresh_win_t7_accuracy": "fresh_win_t7",
        "structured_history_oracle_exact_match": "structured_history_oracle",
        "exact_replay_match": "exact_replay",
        "exact_minus_level_reset_l2_efficiency": "belief_headroom",
        "exact_flipped_first_intent_disagreement": "belief_headroom",
        "reader_first_intent_agreement": "first_intent_agreement",
        "reader_minus_level_reset_l2_efficiency": "reader_carry_over_reset",
        "p2_first_intent_agreement": "p2_causal_cut",
        "tail_masked_first_intent_agreement": "postfeedback_tail_mask",
        "opposite_history_route_flip": "opposite_history_route_flip",
    }
    expected_ids = {item[1] for item in _CONTROL_CONTRACT}
    for metric_id in sorted(metrics):
        canonical_id = _CONTROL_ALIASES.get(_slug(metric_id), _slug(metric_id))
        if canonical_id not in expected_ids:
            continue
        metric = metrics[metric_id]
        row = dict(_mapping(metric)) if isinstance(metric, Mapping) else {"estimate": metric}
        row.setdefault("control_id", str(metric_id))
        gate_value = panel_gates.get(control_gate[canonical_id])
        if isinstance(gate_value, bool):
            row.setdefault("status", "PASS" if gate_value else "FAIL")
        rows.append({str(key): _json_safe(value) for key, value in row.items()})
    indexed: dict[str, Mapping[str, Any]] = {}
    extras: list[Mapping[str, Any]] = []
    for row in rows:
        source_id = _slug(row.get("control_id", row.get("control", row.get("id"))))
        control_id = _CONTROL_ALIASES.get(source_id, source_id)
        if control_id in expected_ids:
            indexed[control_id] = _merge_mapping(indexed.get(control_id, {}), row)
        else:
            extras.append(row)
    result = []
    for category, control_id, threshold in _CONTROL_CONTRACT:
        raw = _mapping(indexed.get(control_id))
        ci = _pick(raw, "confidence_interval", "ci", "interval")
        if _is_unknown(ci):
            lower = _pick(raw, "ci_lower", "lower", "lower_bound")
            upper = _pick(raw, "ci_upper", "upper", "upper_bound")
            if not _is_unknown(lower) or not _is_unknown(upper):
                ci = {"lower": lower, "upper": upper}
        result.append(
            {
                "category": category,
                "control_id": control_id,
                "expected_signal": _pick_or(raw, ("expected_signal", "expected"), threshold),
                "estimate": _pick(raw, "estimate", "observed", "value", "point_estimate"),
                "confidence_interval": ci,
                "threshold": _pick_or(raw, ("threshold", "criterion"), threshold),
                "status": _pick(raw, "status", "result", "decision"),
                "evidence": _pick(raw, "evidence", "receipt", "path"),
                "interpretation": _pick(raw, "interpretation", "implication", "claim"),
                "additional_fields": _json_safe(raw),
            }
        )
    for raw in sorted(extras, key=lambda item: _slug(item.get("control_id"))):
        result.append(
            {
                "category": _pick(raw, "category", reason="unregistered/additional control"),
                "control_id": _pick(raw, "control_id", "control", "id", "name"),
                "expected_signal": _pick(raw, "expected_signal", "expected"),
                "estimate": _pick(raw, "estimate", "observed", "value", "point_estimate"),
                "confidence_interval": _pick(raw, "confidence_interval", "ci", "interval"),
                "threshold": _pick(raw, "threshold", "criterion"),
                "status": _pick(raw, "status", "result", "decision"),
                "evidence": _pick(raw, "evidence", "receipt", "path"),
                "interpretation": _pick(raw, "interpretation", "implication", "claim"),
                "additional_fields": _json_safe(raw),
            }
        )
    return result


def _primary_source(
    payload: Mapping[str, Any],
    panel_name: str,
    panel: Mapping[str, Any],
) -> Mapping[str, Any]:
    if isinstance(panel.get("primary"), Mapping):
        return _mapping(panel["primary"])
    collection = _mapping(payload.get("primary", payload.get("primary_contrasts")))
    if isinstance(collection.get(panel_name), Mapping):
        return _mapping(collection[panel_name])
    singular = _mapping(payload.get("primary_contrast"))
    if singular.get("panel") == panel_name:
        return singular
    return {}


def _ci_parts(raw: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    ci = _pick(raw, "confidence_interval", "ci", "interval")
    lower = _pick(raw, "ci_lower", "lower", "lower_bound")
    upper = _pick(raw, "ci_upper", "upper", "upper_bound")
    if not _is_unknown(ci):
        if isinstance(ci, Mapping):
            if _is_unknown(lower):
                lower = _pick(ci, "lower", "low", "ci_lower")
            if _is_unknown(upper):
                upper = _pick(ci, "upper", "high", "ci_upper")
        elif isinstance(ci, list) and len(ci) == 2:
            if _is_unknown(lower):
                lower = ci[0]
            if _is_unknown(upper):
                upper = ci[1]
    if _is_unknown(ci) and (not _is_unknown(lower) or not _is_unknown(upper)):
        ci = {"lower": lower, "upper": upper}
    return ci, lower, upper


def _normalise_primary(
    payload: Mapping[str, Any], panel_name: str, panel: Mapping[str, Any]
) -> dict[str, Any]:
    raw = _primary_source(payload, panel_name, panel)
    ci, lower, upper = _ci_parts(raw)
    gate_value = _mapping(panel.get("gates")).get("primary_noninferiority")
    if gate_value is True:
        combined_gate: Any = "PASS"
    elif gate_value is False:
        combined_gate = "FAIL"
    else:
        combined_gate = _unknown(f"{panel_name} primary gate was not supplied")
    return {
        "panel": panel_name,
        "contrast_id": _pick_or(
            raw,
            ("contrast_id", "id", "name"),
            "reader_adapted_main_minus_exact_belief_replay",
        ),
        "estimand": _pick_or(
            raw,
            ("estimand",),
            (
                "root mean of reader_adapted_main minus exact_belief_replay L2 "
                "cap-normalized cost efficiency"
            ),
        ),
        "estimate": _pick(raw, "estimate", "point_estimate", "effect"),
        "confidence_interval": ci,
        "ci_lower": lower,
        "ci_upper": upper,
        "root_level_sd": _pick(raw, "root_level_sd", "paired_root_sd", "root_sd", "sd"),
        "independent_roots": _pick(
            raw, "independent_roots", "independent_root_dyads", "roots", "n_roots"
        ),
        "bootstrap_unit": _pick_or(raw, ("bootstrap_unit",), "complete root dyad"),
        "bootstrap_replicates": _pick_or(
            raw, ("bootstrap_replicates", "replicates"), 20000
        ),
        "bootstrap_seed": _pick_or(raw, ("bootstrap_seed",), 2026082191),
        "point_threshold": _pick_or(raw, ("point_threshold",), ">= -0.01"),
        "ci_lower_threshold": _pick_or(raw, ("ci_lower_threshold",), ">= -0.02"),
        "point_gate": _pick_or(raw, ("point_gate", "point_status"), combined_gate),
        "ci_gate": _pick_or(raw, ("ci_gate", "ci_status"), combined_gate),
        "decision": _pick_or(raw, ("decision", "status", "result"), combined_gate),
        "interpretation": _pick(raw, "interpretation", "claim", "implication"),
        "additional_fields": _json_safe(raw),
    }


def _normalise_loso(panel_name: str, panel: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = panel.get("loso", panel.get("leave_one_seed_out"))
    rows = _records(raw, id_key="left_out_seed")
    if not rows:
        for metric_id, metric in sorted(_mapping(panel.get("metrics")).items()):
            if not str(metric_id).startswith("loso_drop_"):
                continue
            row = dict(_mapping(metric)) if isinstance(metric, Mapping) else {"estimate": metric}
            row["left_out_seed"] = str(metric_id).removeprefix("loso_drop_")
            rows.append({str(key): _json_safe(value) for key, value in row.items()})
    indexed = {_slug(row.get("left_out_seed", row.get("seed"))): row for row in rows}
    all_loso_gate = _mapping(panel.get("gates")).get("five_loso")
    result = []
    for seed in READER_SEEDS:
        row = _mapping(indexed.get(str(seed)))
        ci, lower, upper = _ci_parts(row)
        result.append(
            {
                "panel": panel_name,
                "left_out_seed": seed,
                "included_seeds": _pick(row, "included_seeds", "ensemble_seeds"),
                "independent_roots": _pick(row, "independent_roots", "roots", "n_roots"),
                "estimate": _pick(row, "estimate", "point_estimate", "effect"),
                "confidence_interval": ci,
                "ci_lower": lower,
                "ci_upper": upper,
                "point_threshold": _pick_or(
                    row, ("point_threshold", "threshold"), ">= -0.02"
                ),
                "status": _pick_or(
                    row,
                    ("status", "decision", "result"),
                    "PASS"
                    if all_loso_gate is True
                    else _unknown("individual LOSO status was not supplied"),
                ),
                "evidence": _pick(row, "evidence", "receipt", "path"),
                "additional_fields": _json_safe(row),
            }
        )
    return result


def _normalise_factor_heterogeneity(
    panel_name: str,
    panel: Mapping[str, Any],
) -> list[dict[str, Any]]:
    raw = panel.get(
        "factor_cell_heterogeneity",
        panel.get("factor_heterogeneity", panel.get("factor_cells")),
    )
    rows = _records(raw, id_key="cell_or_factor")
    if not rows:
        return [
            {
                "panel": panel_name,
                "cell_or_factor": _unknown("factor-cell heterogeneity was not supplied"),
                "estimate": _unknown("factor-cell heterogeneity was not supplied"),
                "confidence_interval": _unknown("factor-cell heterogeneity was not supplied"),
                "independent_roots": _unknown("factor-cell heterogeneity was not supplied"),
                "status": _unknown("factor-cell heterogeneity was not supplied"),
                "additional_fields": {},
            }
        ]
    return [
        {
            "panel": panel_name,
            "cell_or_factor": _pick(row, "cell_or_factor", "cell_id", "factor", "id", "name"),
            "estimate": _pick(row, "estimate", "value", "effect"),
            "confidence_interval": _pick(row, "confidence_interval", "ci", "interval"),
            "independent_roots": _pick(row, "independent_roots", "roots", "n_roots"),
            "status": _pick(row, "status", "result"),
            "additional_fields": _json_safe(row),
        }
        for row in rows
    ]


def _normalise_panels(payload: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for panel_name in PANEL_NAMES:
        panel = _panel_source(payload, panel_name)
        result[panel_name] = {
            "status": _pick(panel, "status", "panel_status"),
            "primary": _normalise_primary(payload, panel_name, panel),
            "belief_metrics": _normalise_belief_metrics(panel_name, panel),
            "arms": _normalise_arm_table(panel_name, panel),
            "controls": _normalise_controls(payload, panel_name, panel),
            "loso": _normalise_loso(panel_name, panel),
            "factor_cell_heterogeneity": _normalise_factor_heterogeneity(panel_name, panel),
        }
    return result


def _family_seed_records(value: Any, *, id_key: str) -> list[dict[str, Any]]:
    if not isinstance(value, Mapping):
        return _records(value, id_key=id_key)
    rows: list[dict[str, Any]] = []
    for family in ("adapted", "scratch", "zero_shot"):
        family_value = value.get(family)
        if family_value is None:
            continue
        if isinstance(family_value, Mapping):
            for seed in sorted(family_value, key=lambda item: str(item)):
                item = family_value[seed]
                row = dict(_mapping(item)) if isinstance(item, Mapping) else {"value": item}
                row.setdefault("family", family)
                row.setdefault("seed", str(seed))
                rows.append({str(key): _json_safe(val) for key, val in row.items()})
        else:
            rows.extend(_records(family_value, id_key=id_key))
    if rows:
        return rows
    return _records(value, id_key=id_key)


def _normalise_training(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = _mapping(payload.get("training", payload.get("training_and_calibration")))
    summary_raw = _mapping(raw.get("summary", raw))
    registered_recipe = {
        "train_root_dyads_per_panel": 2304,
        "selection_root_dyads_per_panel": 576,
        "families": ["adapted", "scratch", "zero_shot"],
        "optimizer": "AdamW",
        "epochs": 20,
        "batch_size": 128,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "gradient_clip": 1.0,
        "early_stopping": False,
        "checkpoint_rule": "fixed final registered epoch for every seed",
        "calibration_grid": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0],
        "calibration_objective": "root-weighted selection NLL",
        "ensemble": "arithmetic mean of five seed-matched calibrated probability pairs",
    }
    observed_summary = {
        "status": _pick(summary_raw, "status", "result"),
        "train_root_dyads_per_panel": _pick(
            summary_raw, "train_root_dyads_per_panel", "train_roots_per_panel"
        ),
        "selection_root_dyads_per_panel": _pick(
            summary_raw, "selection_root_dyads_per_panel", "selection_roots_per_panel"
        ),
        "families": _pick(summary_raw, "families", "trained_families"),
        "epochs": _pick(summary_raw, "epochs", "final_epoch"),
        "early_stopping": _pick(summary_raw, "early_stopping"),
        "best_checkpoint_selection": _pick(
            summary_raw, "best_checkpoint_selection", "choose_best_seed_epoch_or_checkpoint"
        ),
        "loss": _pick(summary_raw, "loss", "objective"),
        "evidence": _pick(summary_raw, "evidence", "receipt", "path"),
        "additional_fields": _additional_fields(
            summary_raw,
            (
                "status",
                "result",
                "train_root_dyads_per_panel",
                "train_roots_per_panel",
                "selection_root_dyads_per_panel",
                "selection_roots_per_panel",
                "families",
                "trained_families",
                "epochs",
                "final_epoch",
                "early_stopping",
                "best_checkpoint_selection",
                "choose_best_seed_epoch_or_checkpoint",
                "loss",
                "objective",
                "evidence",
                "receipt",
                "path",
                "seed_runs",
                "runs",
                "reader_runs",
                "calibration",
                "calibration_records",
            ),
        ),
    }

    run_raw = raw.get("seed_runs", raw.get("runs", raw.get("reader_runs")))
    run_rows = _family_seed_records(run_raw, id_key="seed")
    run_index = {
        (str(row.get("family", "")), _slug(row.get("seed"))): row for row in run_rows
    }
    seed_runs = []
    for family in ("adapted", "scratch"):
        for seed in READER_SEEDS:
            row = _mapping(run_index.get((family, str(seed))))
            seed_runs.append(
                {
                    "family": family,
                    "seed": seed,
                    "initialization": _pick(row, "initialization", "init", "source_checkpoint"),
                    "train_roots": _pick(row, "train_roots", "roots", "n_roots"),
                    "final_epoch": _pick(row, "final_epoch", "epoch"),
                    "final_loss": _pick(row, "final_loss", "loss"),
                    "checkpoint": _pick(row, "checkpoint", "checkpoint_path"),
                    "checkpoint_sha256": _pick(row, "checkpoint_sha256", "sha256"),
                    "status": _pick(row, "status", "result"),
                    "evidence": _pick(row, "evidence", "receipt", "path"),
                    "additional_fields": _json_safe(row),
                }
            )

    calibration_raw = raw.get("calibration_records", raw.get("calibration"))
    calibration_rows = _family_seed_records(calibration_raw, id_key="seed")
    calibration_index = {
        (str(row.get("family", "")), _slug(row.get("seed"))): row
        for row in calibration_rows
    }
    calibration = []
    for family in ("adapted", "scratch", "zero_shot"):
        for seed in READER_SEEDS:
            row = _mapping(calibration_index.get((family, str(seed))))
            calibration.append(
                {
                    "family": family,
                    "seed": seed,
                    "selection_roots": _pick(row, "selection_roots", "roots", "n_roots"),
                    "selected_temperature": _pick(
                        row, "selected_temperature", "temperature"
                    ),
                    "selection_nll": _pick(row, "selection_nll", "nll", "NLL"),
                    "grid_status": _pick(row, "grid_status", "grid_match"),
                    "frozen_at_utc": _pick(row, "frozen_at_utc", "selected_at_utc"),
                    "status": _pick(row, "status", "result"),
                    "evidence": _pick(row, "evidence", "receipt", "path"),
                    "additional_fields": _json_safe(row),
                }
            )
    return {
        "registered_recipe": registered_recipe,
        "observed_summary": observed_summary,
        "seed_runs": seed_runs,
        "calibration": calibration,
    }


def _normalise_gate_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    qualification = _mapping(payload.get("qualification"))
    states = _mapping(payload.get("states"))
    raw = qualification.get(
        "gates",
        payload.get("qualification_gates", states.get("gates")),
    )
    rows = _records(raw, id_key="gate_id")
    for panel_name in PANEL_NAMES:
        panel_gates = _mapping(_panel_source(payload, panel_name).get("gates"))
        for gate_id in sorted(panel_gates):
            value = panel_gates[gate_id]
            if isinstance(value, Mapping):
                row = dict(value)
            else:
                row = {"estimate": value}
                if isinstance(value, bool):
                    row["status"] = "PASS" if value else "FAIL"
            row.setdefault("gate_id", str(gate_id))
            row.setdefault("panel", panel_name)
            rows.append({str(key): _json_safe(item) for key, item in row.items()})
    if not rows:
        return [
            {
                "gate_id": _unknown("qualification gate matrix was not supplied"),
                "panel": _unknown("qualification gate matrix was not supplied"),
                "threshold": _unknown("qualification gate matrix was not supplied"),
                "estimate": _unknown("qualification gate matrix was not supplied"),
                "confidence_interval_or_bound": _unknown(
                    "qualification gate matrix was not supplied"
                ),
                "status": _unknown("qualification gate matrix was not supplied"),
                "implication": (
                    "No qualification inference is permitted from a missing gate matrix."
                ),
                "additional_fields": {},
            }
        ]
    return [
        {
            "gate_id": _pick(row, "gate_id", "id", "name"),
            "panel": _pick(row, "panel"),
            "threshold": _pick(row, "threshold", "criterion"),
            "estimate": _pick(row, "estimate", "observed", "value"),
            "confidence_interval_or_bound": _pick(
                row, "confidence_interval_or_bound", "confidence_interval", "ci", "bound"
            ),
            "status": _pick(row, "status", "decision", "result"),
            "implication": _pick(row, "implication", "claim", "interpretation"),
            "additional_fields": _json_safe(row),
        }
        for row in rows
    ]


def _normalise_states(payload: Mapping[str, Any], panels: Mapping[str, Any]) -> dict[str, Any]:
    identity = _mapping(payload.get("identity"))
    qualification = _mapping(payload.get("qualification"))
    states = _mapping(payload.get("states"))
    panel_status_source = _mapping(qualification.get("panels", qualification.get("panel_statuses")))
    panel_statuses: dict[str, Any] = {}
    for panel_name in PANEL_NAMES:
        source = panel_status_source.get(panel_name)
        if isinstance(source, Mapping):
            source_value = _pick(source, "status", "overall_status", "qualification_status")
        elif source is not None:
            source_value = _json_safe(source)
        else:
            source_value = _mapping(panels.get(panel_name)).get(
                "status", _unknown(f"{panel_name} status was not supplied")
            )
        panel_statuses[panel_name] = source_value
    return {
        "registered_priority": list(REGISTERED_STATES),
        "final_run_state": _pick_sources(
            (states, payload, identity),
            "final_run_state",
            "final_state",
            reason="final run state was not supplied",
        ),
        "overall_status": _pick_sources(
            (states, payload, qualification, identity),
            "overall_status",
            "status",
            reason="overall status was not supplied",
        ),
        "panel_statuses": panel_statuses,
        "rationale": _pick_sources(
            (states, qualification, payload),
            "rationale",
            "state_rationale",
            "decision_rationale",
        ),
        "decision_trace": _pick_sources(
            (states, qualification, payload), "decision_trace", "state_trace"
        ),
        "qualification_gates": _normalise_gate_rows(payload),
    }


def _normalise_ledger(value: Any, *, id_key: str, label: str) -> list[dict[str, Any]]:
    rows = _records(value, id_key=id_key)
    if not rows:
        return [
            {
                id_key: _unknown(
                    f"{label} ledger was not supplied; use an explicit NONE record when empty"
                ),
                "status": _unknown(f"{label} ledger was not supplied"),
                "description": _unknown(f"{label} ledger was not supplied"),
                "impact": _unknown(f"{label} ledger was not supplied"),
                "resolution": _unknown(f"{label} ledger was not supplied"),
                "evidence": _unknown(f"{label} ledger was not supplied"),
                "additional_fields": {},
            }
        ]
    return [
        {
            id_key: _pick(row, id_key, "id", "name"),
            "status": _pick(row, "status", "result"),
            "description": _pick(row, "description", "note", "reason"),
            "impact": _pick(row, "impact", "scientific_impact"),
            "resolution": _pick(row, "resolution", "action"),
            "evidence": _pick(row, "evidence", "receipt", "path"),
            "additional_fields": _json_safe(row),
        }
        for row in rows
    ]


def _normalise_runtime(
    payload: Mapping[str, Any], runtime_metadata: Mapping[str, Any]
) -> dict[str, Any]:
    runtime = _merge_mapping(_mapping(payload.get("runtime")), runtime_metadata)
    changes = _mapping(runtime.get("changes"))
    environment_fields = (
        ("run_id", ("run_id",)),
        ("host", ("host", "hostname")),
        ("started_at_utc", ("started_at_utc", "start_time_utc")),
        ("completed_at_utc", ("completed_at_utc", "end_time_utc")),
        ("wall_time_seconds", ("wall_time_seconds", "duration_seconds")),
        ("command", ("command", "invocation")),
        ("python", ("python", "python_version")),
        ("platform", ("platform",)),
        ("numpy", ("numpy", "numpy_version")),
        ("pytorch", ("pytorch", "torch", "torch_version")),
        ("cuda", ("cuda", "cuda_version")),
        ("device", ("device", "devices")),
        ("gpu", ("gpu", "gpu_model")),
        ("workers", ("workers", "worker_count")),
        ("notes", ("notes", "environment_note")),
    )
    environment = {
        output: _pick(runtime, *aliases, reason=f"runtime {output} was not supplied")
        for output, aliases in environment_fields
    }
    environment["additional_fields"] = _additional_fields(
        runtime,
        tuple(alias for _, aliases in environment_fields for alias in aliases)
        + (
            "identity",
            "run_identity",
            "changes",
            "engineering_adaptations",
            "protocol_deviations",
            "incidents",
            "incident_ledger",
        ),
    )
    adaptations_value = runtime.get(
        "engineering_adaptations", changes.get("engineering_adaptations")
    )
    deviations_value = runtime.get("protocol_deviations", changes.get("protocol_deviations"))
    incidents_value = runtime.get(
        "incidents", runtime.get("incident_ledger", changes.get("incidents"))
    )
    return {
        "environment": environment,
        "engineering_adaptations": _normalise_ledger(
            adaptations_value, id_key="adaptation_id", label="engineering adaptation"
        ),
        "protocol_deviations": _normalise_ledger(
            deviations_value, id_key="deviation_id", label="protocol deviation"
        ),
        "incidents": _normalise_ledger(
            incidents_value, id_key="incident_id", label="incident/retry"
        ),
        "flags": {
            "has_protocol_deviation": _pick(
                runtime,
                "has_protocol_deviation",
                "protocol_deviation_present",
                reason="runtime deviation flag was not supplied",
            )
        },
    }


_RECEIPT_ALIASES = {
    "history_prefixes": "prefix_banks",
    "prefixes": "prefix_banks",
    "t7_cache": "t7_logits_sqlite",
    "t7_logits": "t7_logits_sqlite",
    "checkpoints": "reader_checkpoints",
    "freeze_receipt": "reader_freeze_receipt",
    "rows": "complete_confirmation_rows",
    "confirmation_rows": "complete_confirmation_rows",
    "traces": "branch_traces",
    "root_payload": "root_aggregates",
    "bootstrap": "bootstrap_payload",
    "score_payload": "canonical_score_payload",
}


def _normalise_receipts(payload: Mapping[str, Any], receipts: Any) -> list[dict[str, Any]]:
    supplied = receipts if receipts is not None else payload.get("artifact_receipts")
    rows = _records(supplied, id_key="logical_role")
    indexed: dict[str, Mapping[str, Any]] = {}
    extras: list[Mapping[str, Any]] = []
    for row in rows:
        source_role = _slug(row.get("logical_role", row.get("role", row.get("id"))))
        role = _RECEIPT_ALIASES.get(source_role, source_role)
        if role in _EXPECTED_RECEIPTS:
            indexed[role] = _merge_mapping(indexed.get(role, {}), row)
        else:
            extras.append(row)
    result = []
    for role in _EXPECTED_RECEIPTS:
        row = _mapping(indexed.get(role))
        result.append(
            {
                "logical_role": role,
                "present": _pick(row, "present"),
                "source_status": _pick(row, "source_status", "status"),
                "server_relative_path": _pick(
                    row, "server_relative_path", "relative_path", "path"
                ),
                "byte_size": _pick(row, "byte_size", "size"),
                "sha256": _pick(row, "sha256", "hash"),
                "producer": _pick(row, "producer", "producer_command_or_stage"),
                "verification_status": _pick(
                    row, "verification_status", "verified", "verification"
                ),
                "note": _pick(row, "note", "reason"),
                "additional_fields": _json_safe(row),
            }
        )
    for row in sorted(extras, key=lambda item: _slug(item.get("logical_role"))):
        result.append(
            {
                "logical_role": _pick(row, "logical_role", "role", "id", "name"),
                "present": _pick(row, "present"),
                "source_status": _pick(row, "source_status", "status"),
                "server_relative_path": _pick(
                    row, "server_relative_path", "relative_path", "path"
                ),
                "byte_size": _pick(row, "byte_size", "size"),
                "sha256": _pick(row, "sha256", "hash"),
                "producer": _pick(row, "producer", "producer_command_or_stage"),
                "verification_status": _pick(
                    row, "verification_status", "verified", "verification"
                ),
                "note": _pick(row, "note", "reason"),
                "additional_fields": _json_safe(row),
            }
        )
    return result


def _normalise_claim_boundary(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = _mapping(payload.get("claim_boundary"))
    supported = raw.get("supported", payload.get("supported_claims"))
    unsupported = raw.get("not_supported", payload.get("unsupported_claims"))
    return {
        "highest_authorized_claim": _pick(
            raw,
            "highest_authorized_claim",
            reason=(
                "On the registered frozen Stage 1A history distributions and known symbolic "
                "dynamics, the read-once adapted reader may be qualified only for bounded-loss "
                "fresh-L2 belief initialization relative to paired exact-belief replay."
            ),
        )
        if raw
        else (
            "On the registered frozen Stage 1A history distributions and known symbolic "
            "dynamics, the read-once adapted reader may be qualified only for bounded-loss "
            "fresh-L2 belief initialization relative to paired exact-belief replay."
        ),
        "supported": _json_safe(supported)
        if supported is not None
        else [_unknown("supported claims were not supplied; the renderer will not infer them")],
        "not_supported": _json_safe(unsupported)
        if unsupported is not None
        else list(_UNSUPPORTED_CLAIMS),
        "evidence_boundary": _pick(
            raw,
            "evidence_boundary",
            reason=(
                "This Markdown is sufficient for the registered stage decision but does not "
                "transfer raw artifacts or permit independent rescoring."
            ),
        )
        if raw
        else (
            "This Markdown is sufficient for the registered stage decision but does not "
            "transfer raw artifacts or permit independent rescoring."
        ),
    }


def _ledger_id_is_real(value: Any) -> bool:
    if _is_unknown(value):
        return False
    token = _slug(value)
    return token not in {
        "",
        "none",
        "no_deviation",
        "no_protocol_deviation",
        "not_applicable",
        "n_a",
        "null",
        "unknown",
    }


def _has_real_protocol_deviation(runtime: Mapping[str, Any]) -> bool:
    flags = _mapping(runtime.get("flags"))
    flag = flags.get("has_protocol_deviation")
    if flag is True or _slug(flag) in {"true", "yes", "present", "1"}:
        return True
    for item in _sequence(runtime.get("protocol_deviations")):
        row = _mapping(item)
        deviation_id = row.get("deviation_id")
        if _ledger_id_is_real(deviation_id):
            return True
        if _is_unknown(deviation_id):
            # A supplied, non-empty deviation record without an explicit id is
            # malformed but must not be allowed to preserve a positive claim.
            informative = (
                row.get("description"),
                row.get("impact"),
                row.get("resolution"),
                row.get("evidence"),
            )
            if any(value is not None and not _is_unknown(value) for value in informative):
                return True
            if _mapping(row.get("additional_fields")):
                return True
    return False


def _is_contract_invalid(report: Mapping[str, Any]) -> bool:
    identity = _mapping(report.get("identity"))
    states = _mapping(report.get("states"))
    values = (
        identity.get("final_run_state"),
        identity.get("overall_status"),
        states.get("final_run_state"),
        states.get("overall_status"),
    )
    return any(_slug(value) == "contract_invalid" for value in values)


def _invalidate_claims(report: dict[str, Any], *, real_deviation: bool) -> None:
    reason = (
        "服务器 runtime ledger 含非 NONE 的真实协议偏差"
        if real_deviation
        else "score payload 的最终状态为 CONTRACT_INVALID"
    )
    report["identity"]["final_run_state"] = "CONTRACT_INVALID"
    report["identity"]["overall_status"] = "CONTRACT_INVALID"
    report["headline"] = (
        f"{reason}；保留描述性数值，但本次运行不支持资格或机制正向结论。"
    )
    for panel in report["panels"].values():
        panel["status"] = "CONTRACT_INVALID"
        panel["primary"]["decision"] = "CONTRACT_INVALID"
        panel["primary"]["point_gate"] = "CONTRACT_INVALID"
        panel["primary"]["ci_gate"] = "CONTRACT_INVALID"
        panel["primary"]["interpretation"] = (
            "observed estimate retained descriptively; scientific claim invalidated"
        )
        for control in panel["controls"]:
            control["status"] = "UNINTERPRETABLE_CONTRACT_INVALID"
            control["interpretation"] = "contract invalidity blocks gate/causal interpretation"
        for row in panel["loso"]:
            row["status"] = "UNINTERPRETABLE_CONTRACT_INVALID"
    states = report["states"]
    states["final_run_state"] = "CONTRACT_INVALID"
    states["overall_status"] = "CONTRACT_INVALID"
    states["panel_statuses"] = {panel: "CONTRACT_INVALID" for panel in PANEL_NAMES}
    states["rationale"] = reason
    for gate in states["qualification_gates"]:
        gate["status"] = "CONTRACT_INVALID"
        gate["implication"] = "contract invalidity blocks qualification interpretation"
    for check in report["validity"]:
        if check["check_id"] == "protocol_deviation_free" and real_deviation:
            check["observed"] = report["runtime"]["protocol_deviations"]
            check["status"] = "FAIL"
            check["consequence"] = "CONTRACT_INVALID"
    report["claim_boundary"]["supported"] = []
    existing = _sequence(report["claim_boundary"].get("not_supported"))
    invalid_claim = "Any performance, qualification, transfer, or mechanism claim from this run"
    report["claim_boundary"]["not_supported"] = list(
        dict.fromkeys([invalid_claim, *[str(value) for value in existing]])
    )
    report["claim_boundary"]["claim_invalidation_reason"] = reason
    report["next_step"] = (
        "Restore the registered contract and rerun, or preregister the deviation as a new "
        "protocol; do not advance to Stage 1B-live from this run."
    )


def _default_next_step(states: Mapping[str, Any]) -> Any:
    final_state = states.get("final_run_state")
    if _is_unknown(final_state):
        return _unknown("next step was not supplied and final run state is unknown")
    if str(final_state) == "QUALIFIED_STAGE1B_REPLAY":
        return "Create and freeze stage_01b_history_reader_live_v1; do not tune on confirmation."
    if str(final_state) in REGISTERED_STATES:
        return (
            "Do not advance to Stage 1B-live; retain all registered evidence and adjudicate or "
            "preregister a new experiment according to the reported state."
        )
    return _unknown("next step was not supplied and final run state is unregistered")


def normalise_server_return(
    scoring_payload: Mapping[str, Any],
    receipts: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the canonical machine-readable report object."""

    if not isinstance(scoring_payload, Mapping):
        raise TypeError("scoring_payload must be a mapping")
    if runtime_metadata is not None and not isinstance(runtime_metadata, Mapping):
        raise TypeError("runtime_metadata must be a mapping or None")
    if receipts is not None and not isinstance(receipts, Mapping) and not (
        isinstance(receipts, Sequence) and not isinstance(receipts, str | bytes | bytearray)
    ):
        raise TypeError("receipts must be a mapping, a sequence of mappings, or None")

    payload = _mapping(_json_safe(scoring_payload))
    runtime_input = _mapping(_json_safe(runtime_metadata or {}))
    panels = _normalise_panels(payload)
    runtime = _normalise_runtime(payload, runtime_input)
    states = _normalise_states(payload, panels)
    headline = _pick(
        payload,
        "headline",
        "one_sentence_conclusion",
        "conclusion",
        reason="headline was not supplied; the renderer will not infer a result",
    )
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "identity": _normalise_identity(
            payload,
            _merge_mapping(_mapping(payload.get("runtime")), runtime_input),
        ),
        "headline": headline,
        "upstream_bindings": _normalise_upstream(payload),
        "freeze_and_freshness": _normalise_freeze(payload),
        "validity_summary": _normalise_validity_summary(payload),
        "validity": _normalise_validity(payload),
        "denominator_summary": _normalise_denominator_summary(payload),
        "denominator": _normalise_denominator(payload),
        "panels": panels,
        "training_and_calibration": _normalise_training(payload),
        "states": states,
        "runtime": runtime,
        "artifact_receipts": _normalise_receipts(payload, receipts),
        "claim_boundary": _normalise_claim_boundary(payload),
        "next_step": _pick(payload, "next_step", "authorized_next_step"),
    }
    if _is_unknown(report["next_step"]):
        report["next_step"] = _default_next_step(states)

    real_deviation = _has_real_protocol_deviation(runtime)
    if real_deviation or _is_contract_invalid(report):
        _invalidate_claims(report, real_deviation=real_deviation)
    return _json_safe(report)


def canonicalize_report_payload(
    scoring_payload: Mapping[str, Any],
    receipts: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    runtime_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """American-English alias for the canonicalizer."""

    return normalise_server_return(scoring_payload, receipts, runtime_metadata)


canonicalise_report_payload = canonicalize_report_payload
normalize_server_return = normalise_server_return


def _render_key_values(value: Mapping[str, Any], *, skip: Sequence[str] = ()) -> str:
    return _table(
        ("字段", "值"),
        [(key, value[key]) for key in value if key not in set(skip)],
    )


def _render_records(rows: Sequence[Mapping[str, Any]], headers: Sequence[str]) -> str:
    return _table(
        headers,
        [
            [row.get(key, _unknown(f"{key} was not normalised")) for key in headers]
            for row in rows
        ],
    )


def _render_dynamic_records(rows: Sequence[Mapping[str, Any]], id_key: str) -> str:
    keys = [id_key]
    for row in rows:
        for key in row:
            if key not in keys and key != "additional_fields":
                keys.append(key)
    keys.append("additional_fields")
    return _render_records(rows, keys)


def _render_panel(panel_name: str, panel: Mapping[str, Any]) -> str:
    arm_headers = (
        "arm",
        "independent_roots",
        "registered_rows",
        "scored_rows",
        "l2_completion",
        "l2_efficiency",
        "l2_efficiency_ci",
        "first_intent_agreement",
        "first_intent_agreement_ci",
        "belief_nll",
        "belief_brier",
        "belief_accuracy",
        "belief_ece",
        "overconfident_wrong_fraction",
        "mean_capped_cost",
        "timeout_rows",
        "numeric_failure_rows",
        "invalid_rows",
        "status",
        "additional_metrics",
    )
    belief_headers = (
        "arm",
        "independent_roots",
        "rows",
        "nll",
        "brier",
        "accuracy",
        "ece",
        "overconfident_wrong_fraction",
        "first_intent_agreement",
        "first_intent_agreement_ci",
        "status",
    )
    factor_headers = (
        "panel",
        "cell_or_factor",
        "estimate",
        "confidence_interval",
        "independent_roots",
        "status",
        "additional_fields",
    )
    return "\n\n".join(
        (
            f"### {panel_name}",
            f"- panel status: `{_cell(panel.get('status'))}`",
            _render_records(
                [_mapping(row) for row in _sequence(panel.get("arms"))], arm_headers
            ),
            "#### Belief / calibration metrics",
            _render_records(
                [_mapping(row) for row in _sequence(panel.get("belief_metrics"))],
                belief_headers,
            ),
            "#### Factor-cell heterogeneity",
            _render_records(
                [_mapping(row) for row in _sequence(panel.get("factor_cell_heterogeneity"))],
                factor_headers,
            ),
        )
    )


def _controls_for(report: Mapping[str, Any], category: str) -> list[dict[str, Any]]:
    rows = []
    for panel_name in PANEL_NAMES:
        panel = _mapping(_mapping(report.get("panels")).get(panel_name))
        for control in _sequence(panel.get("controls")):
            row = dict(_mapping(control))
            if row.get("category") == category:
                row = {"panel": panel_name, **row}
                rows.append(row)
    return rows


def _render_controls(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = (
        "panel",
        "control_id",
        "expected_signal",
        "estimate",
        "confidence_interval",
        "threshold",
        "status",
        "evidence",
        "interpretation",
        "additional_fields",
    )
    return _render_records(rows, headers)


def _render_primary_and_loso(report: Mapping[str, Any]) -> str:
    primary_headers = (
        "panel",
        "contrast_id",
        "estimand",
        "estimate",
        "confidence_interval",
        "ci_lower",
        "ci_upper",
        "root_level_sd",
        "independent_roots",
        "bootstrap_unit",
        "bootstrap_replicates",
        "bootstrap_seed",
        "point_threshold",
        "ci_lower_threshold",
        "point_gate",
        "ci_gate",
        "decision",
        "interpretation",
        "additional_fields",
    )
    loso_headers = (
        "panel",
        "left_out_seed",
        "included_seeds",
        "independent_roots",
        "estimate",
        "confidence_interval",
        "ci_lower",
        "ci_upper",
        "point_threshold",
        "status",
        "evidence",
        "additional_fields",
    )
    primaries = []
    loso = []
    for panel_name in PANEL_NAMES:
        panel = _mapping(_mapping(report.get("panels")).get(panel_name))
        primaries.append(_mapping(panel.get("primary")))
        loso.extend(_mapping(row) for row in _sequence(panel.get("loso")))
    return "\n\n".join(
        (
            "### 主对比与 95% CI",
            _render_records(primaries, primary_headers),
            "### 五个 LOSO 结果",
            _render_records(loso, loso_headers),
        )
    )


def _bullets(value: Any, *, empty_text: str = "（无）") -> str:
    values = _sequence(value)
    if not values:
        if value is not None and not isinstance(value, list):
            values = [value]
        else:
            return f"- {empty_text}"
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
    """Render ``STAGE_01B_REPLAY_SERVER_RETURN.zh.md`` as Unicode text."""

    report = normalise_server_return(scoring_payload, receipts, runtime_metadata)
    panels = _mapping(report["panels"])
    freeze = _mapping(report["freeze_and_freshness"])
    training = _mapping(report["training_and_calibration"])
    states = _mapping(report["states"])
    runtime = _mapping(report["runtime"])
    claim_boundary = _mapping(report["claim_boundary"])

    identity_table = _render_key_values(_mapping(report["identity"]))
    upstream_table = _render_records(
        [_mapping(row) for row in _sequence(report["upstream_bindings"])],
        ("binding", "expected", "observed", "status", "evidence", "note", "additional_fields"),
    )
    freeze_table = _render_key_values(_mapping(freeze.get("summary")))
    freeze_seed_table = _render_records(
        [_mapping(row) for row in _sequence(freeze.get("seed_records"))],
        (
            "seed",
            "upstream_checkpoint",
            "adapted_checkpoint",
            "scratch_checkpoint",
            "final_epoch",
            "status",
            "evidence",
            "additional_fields",
        ),
    )
    validity_table = _render_records(
        [_mapping(row) for row in _sequence(report["validity"])],
        (
            "check_id",
            "expected",
            "observed",
            "status",
            "evidence",
            "consequence",
            "additional_fields",
        ),
    )
    denominator_table = _render_records(
        [_mapping(row) for row in _sequence(report["denominator"])],
        (
            "panel",
            "arm",
            "expected_independent_roots",
            "observed_independent_roots",
            "expected_rows",
            "observed_rows",
            "scored_rows",
            "success_rows",
            "timeout_rows",
            "numeric_failure_rows",
            "infrastructure_invalid_rows",
            "missing_rows",
            "duplicate_rows",
            "fixed_denominator_included",
            "status",
            "evidence",
            "additional_fields",
        ),
    )
    training_summary = _render_key_values(_mapping(training.get("observed_summary")))
    recipe = _render_key_values(_mapping(training.get("registered_recipe")))
    training_runs = _render_records(
        [_mapping(row) for row in _sequence(training.get("seed_runs"))],
        (
            "family",
            "seed",
            "initialization",
            "train_roots",
            "final_epoch",
            "final_loss",
            "checkpoint",
            "checkpoint_sha256",
            "status",
            "evidence",
            "additional_fields",
        ),
    )
    calibration = _render_records(
        [_mapping(row) for row in _sequence(training.get("calibration"))],
        (
            "family",
            "seed",
            "selection_roots",
            "selected_temperature",
            "selection_nll",
            "grid_status",
            "frozen_at_utc",
            "status",
            "evidence",
            "additional_fields",
        ),
    )
    state_summary = _table(
        ("状态字段", "值"),
        [
            ("final_run_state", states.get("final_run_state")),
            ("overall_status", states.get("overall_status")),
            ("core_uniform", _mapping(states.get("panel_statuses")).get("core_uniform")),
            (
                "prior_conditioned_goal_ordering",
                _mapping(states.get("panel_statuses")).get(
                    "prior_conditioned_goal_ordering"
                ),
            ),
            ("rationale", states.get("rationale")),
            ("decision_trace", states.get("decision_trace")),
            ("registered_priority", states.get("registered_priority")),
        ],
    )
    gate_table = _render_records(
        [_mapping(row) for row in _sequence(states.get("qualification_gates"))],
        (
            "gate_id",
            "panel",
            "threshold",
            "estimate",
            "confidence_interval_or_bound",
            "status",
            "implication",
            "additional_fields",
        ),
    )
    receipt_table = _render_records(
        [_mapping(row) for row in _sequence(report["artifact_receipts"])],
        (
            "logical_role",
            "present",
            "source_status",
            "server_relative_path",
            "byte_size",
            "sha256",
            "producer",
            "verification_status",
            "note",
            "additional_fields",
        ),
    )

    sections = [
        "# Stage 1B-replay 服务器唯一结果回传",
        (
            "> 本 Markdown 由本包 renderer 从 canonical score payload、runtime metadata 与 "
            "artifact receipts 确定性生成。它足以做本阶段决策，但不替代"
            "服务器原始工件"
            "或独立重评分。"
        ),
        "## 1. 身份与一句话结论",
        identity_table,
        f"**一句话结论：** {_cell(report['headline'])}",
        "## 2. 上游绑定",
        upstream_table,
        "## 3. Reader freeze 与 confirmation freshness",
        "### Freeze summary",
        freeze_table,
        "### 五个 seed 的 checkpoint 绑定",
        freeze_seed_table,
        "## 4. 有效性检查",
        "### Validity summary",
        _render_key_values(_mapping(report["validity_summary"])),
        "### Registered checks",
        validity_table,
        "## 5. 固定分母闭合",
        "### Denominator summary",
        _render_key_values(_mapping(report["denominator_summary"])),
        "### 两个 panel × 全 arms",
        denominator_table,
        "## 6. 两个 panel 的完整 arms",
        _render_panel("core_uniform", _mapping(panels.get("core_uniform"))),
        _render_panel(
            "prior_conditioned_goal_ordering",
            _mapping(panels.get("prior_conditioned_goal_ordering")),
        ),
        "## 7. Training 与 calibration",
        "### 注册 recipe（用于对照 observed ledger）",
        recipe,
        "### Observed training summary",
        training_summary,
        "### Seed/family training runs",
        training_runs,
        "### Selection calibration 与全局冻结",
        calibration,
        "## 8. T7 正控、exact replay 与 belief headroom",
        _render_controls(
            [*_controls_for(report, "t7_headroom"), *_controls_for(report, "reader")]
        ),
        "## 9. P2、post-feedback tail 与 opposite-history 因果支撑",
        _render_controls(_controls_for(report, "causal_support")),
        "## 10. 主对比、95% CI 与 LOSO",
        _render_primary_and_loso(report),
        "## 11. 资格门与最终状态",
        state_summary,
        "### Gate matrix",
        gate_table,
        "## 12. Runtime 与三类 ledger",
        "### Runtime environment",
        _render_key_values(_mapping(runtime.get("environment"))),
        "### Engineering adaptations",
        _render_dynamic_records(
            [_mapping(row) for row in _sequence(runtime.get("engineering_adaptations"))],
            "adaptation_id",
        ),
        "### Protocol deviations",
        _render_dynamic_records(
            [_mapping(row) for row in _sequence(runtime.get("protocol_deviations"))],
            "deviation_id",
        ),
        "### Incident/retry ledger",
        _render_dynamic_records(
            [_mapping(row) for row in _sequence(runtime.get("incidents"))],
            "incident_id",
        ),
        "## 13. Artifact receipts",
        receipt_table,
        "## 14. Claim boundary 与 next step",
        "### 最高允许 claim",
        _cell(claim_boundary.get("highest_authorized_claim")),
        "### 本次运行实际支持",
        _bullets(claim_boundary.get("supported"), empty_text="无正向 claim"),
        "### 本实验不支持",
        _bullets(claim_boundary.get("not_supported")),
        "### 证据边界",
        _cell(claim_boundary.get("evidence_boundary")),
        "### 下一步",
        _cell(report["next_step"]),
        "## 15. 同源机器可读 JSON",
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
        render_server_return(scoring_payload, receipts, runtime_metadata), encoding="utf-8"
    )
    return path


__all__ = [
    "DEFAULT_OUTPUT_NAME",
    "PANEL_NAMES",
    "PROTOCOL_ID",
    "READER_SEEDS",
    "REGISTERED_ARMS",
    "REGISTERED_STATES",
    "SCHEMA_VERSION",
    "canonicalise_report_payload",
    "canonicalize_report_payload",
    "normalise_server_return",
    "normalize_server_return",
    "render_markdown",
    "render_server_return",
    "write_server_return",
]
