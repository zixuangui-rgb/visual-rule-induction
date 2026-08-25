"""Deterministic one-Markdown server return renderer."""

from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .config import PROTOCOL_ID, has_real_protocol_deviation

REPORT_SCHEMA = "arc-agi3-stage01b-prior-override-server-return-v2"


def _records(value: object, *, none_id: str) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return [{none_id: "NONE"}]
    rows = [dict(item) for item in value if isinstance(item, Mapping)]
    return rows or [{none_id: "NONE"}]


def _missing(reason: str) -> dict[str, Any]:
    return {"value": None, "reason": reason}


def _artifact_contract(
    receipts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    roles = [str(item.get("logical_role", "")) for item in receipts]
    duplicate_roles = sorted(role for role, count in Counter(roles).items() if count > 1)
    required_identity_fields = (
        "logical_role",
        "server_path",
        "byte_size",
        "sha256",
        "producer",
        "verification_status",
    )
    malformed = sum(
        any(item.get(key) is None or item.get(key) == "" for key in required_identity_fields)
        or item.get("verification_status") != "PASS"
        for item in receipts
    )
    return {
        "receipt_index_embedded_in_this_report": True,
        "registered_receipt_count": len(receipts),
        "logical_roles": roles,
        "duplicate_logical_roles": duplicate_roles,
        "malformed_or_unverified_receipts": malformed,
        "required_identity_fields": list(required_identity_fields),
        "all_registered_receipts_are_verified": malformed == 0,
        "derived_root_aggregates_bootstrap_and_canonical_score": (
            "EMBEDDED_IN_CANONICAL_JSON_NOT_DUPLICATED_AS_SERVER_FILES"
        ),
    }


def _dry_run_record(
    score_payload: Mapping[str, Any],
    runtime: Mapping[str, Any],
    receipts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    matching_completions = [
        item for item in receipts if item.get("logical_role") == "dry_run_completion"
    ]
    completion = next(
        (item for item in receipts if item.get("logical_role") == "dry_run_completion"),
        None,
    )
    completion_verified = completion is not None and completion.get("verification_status") == "PASS"
    state = score_payload.get("state")
    final_state = state.get("final_run_state") if isinstance(state, Mapping) else None
    preflight = score_payload.get("preflight")
    preflight_certificate = (
        preflight.get("preflight_certificate") if isinstance(preflight, Mapping) else None
    )
    preflight_failed = (
        isinstance(preflight_certificate, Mapping) and preflight_certificate.get("status") == "FAIL"
    )
    if completion_verified:
        status = "COMPLETE_VERIFIED_RECEIPT_REGISTERED"
        reason: object = None
    elif completion is not None:
        status = "COMPLETION_RECEIPT_UNVERIFIED"
        reason = "the dry-run completion receipt was supplied without PASS verification"
    elif final_state == "PREFLIGHT_ASSAY_NOT_FALSIFIABLE" or preflight_failed:
        status = "NOT_RUN_BECAUSE_PREFLIGHT_FAILED"
        reason = "the registered preflight stopped before dry-run"
    else:
        status = "COMPLETION_RECEIPT_NOT_REGISTERED"
        reason = "renderer did not receive a verified dry-run completion receipt"
    measurements = runtime.get("dry_run_measurements")
    if not isinstance(measurements, Mapping):
        measurements = _missing(
            "runtime ledger did not provide dry-run-specific throughput or resource measurements"
        )
    return {
        "status": status,
        "non_evidentiary": True,
        "reason": reason,
        "matching_completion_receipt_count": len(matching_completions),
        "completion_receipt": (
            copy.deepcopy(dict(completion)) if completion is not None else _missing(str(reason))
        ),
        "measurements": copy.deepcopy(dict(measurements)),
        "execution_context": copy.deepcopy(
            runtime.get("execution")
            if isinstance(runtime.get("execution"), Mapping)
            else _missing("runtime ledger did not provide execution context")
        ),
        "environment_context": copy.deepcopy(
            runtime.get("environment")
            if isinstance(runtime.get("environment"), Mapping)
            else _missing("runtime ledger did not provide environment context")
        ),
    }


def canonical_report(
    score_payload: Mapping[str, Any],
    *,
    runtime_metadata: Mapping[str, Any],
    artifact_receipts: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build the sole canonical object used by both prose and JSON appendix."""

    if score_payload.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("score payload protocol identity differs")
    runtime = dict(runtime_metadata)
    adaptations = _records(runtime.get("engineering_adaptations"), none_id="adaptation_id")
    deviations = _records(runtime.get("protocol_deviations"), none_id="deviation_id")
    incidents = _records(runtime.get("incidents"), none_id="incident_id")
    receipts = [copy.deepcopy(dict(item)) for item in artifact_receipts]
    report = {
        "report_schema": REPORT_SCHEMA,
        "identity": copy.deepcopy(score_payload.get("identity", {})),
        "headline": score_payload.get("headline"),
        "lineage": copy.deepcopy(score_payload.get("lineage", {})),
        "preflight": copy.deepcopy(score_payload.get("preflight", {})),
        "dry_run": _dry_run_record(score_payload, runtime, receipts),
        "validity": copy.deepcopy(score_payload.get("validity", {})),
        "denominator": copy.deepcopy(score_payload.get("denominator", {})),
        "analysis_views": copy.deepcopy(score_payload.get("analysis_views", {})),
        "arms": copy.deepcopy(score_payload.get("arms", {})),
        "belief_metrics": copy.deepcopy(score_payload.get("belief_metrics", {})),
        "gates": copy.deepcopy(score_payload.get("gates", [])),
        "state": copy.deepcopy(score_payload.get("state", {})),
        "limitation_flags": copy.deepcopy(score_payload.get("limitation_flags", [])),
        "claim_boundary": copy.deepcopy(score_payload.get("claim_boundary", {})),
        "next_step": score_payload.get("next_step"),
        "runtime": {
            **{
                key: value
                for key, value in runtime.items()
                if key not in {"engineering_adaptations", "protocol_deviations", "incidents"}
            },
            "engineering_adaptations": adaptations,
            "protocol_deviations": deviations,
            "incidents": incidents,
        },
        "artifact_receipt_contract": _artifact_contract(receipts),
        "artifact_receipts": receipts,
    }
    identity = report["identity"]
    if not isinstance(identity, dict):
        raise TypeError("score identity must be an object")
    identity.setdefault("protocol_id", PROTOCOL_ID)
    identity["report_schema"] = REPORT_SCHEMA

    if has_real_protocol_deviation(deviations):
        state = report["state"]
        if not isinstance(state, dict):
            state = {}
            report["state"] = state
        state["final_run_state"] = "CONTRACT_INVALID"
        reasons = list(state.get("reasons", [])) if isinstance(state.get("reasons"), list) else []
        reasons.append("runtime metadata records at least one protocol deviation")
        state["reasons"] = reasons
        claims = report["claim_boundary"]
        if not isinstance(claims, dict):
            claims = {}
            report["claim_boundary"] = claims
        claims["supported"] = []
        validity = report.get("validity")
        if not isinstance(validity, dict):
            validity = {}
            report["validity"] = validity
        validity["status"] = "FAIL"
        validity["runtime_protocol_deviation_free"] = False
        report["next_step"] = "Do not authorize Stage 1B-live; adjudicate the deviation."
        report["headline"] = "协议偏差使本轮结果不能支持能力或资格结论。"
    return report


def _json_cell(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6f}"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return str(value).replace("|", "\\|").replace("\n", " ")


def _mapping_table(value: Mapping[str, Any], *, first: str = "字段") -> str:
    rows = [f"| {first} | 值 |", "|---|---|"]
    rows.extend(f"| {_json_cell(key)} | {_json_cell(item)} |" for key, item in value.items())
    return "\n".join(rows)


def _gate_table(value: object) -> str:
    rows = [
        "| gate | family | view | estimate | 95% CI | threshold | status | evidence | implication |",
        "|---|---|---|---:|---|---|---|---|---|",
    ]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for raw in value:
            if not isinstance(raw, Mapping):
                continue
            interval = [raw.get("ci_lower"), raw.get("ci_upper")]
            rows.append(
                "| "
                + " | ".join(
                    _json_cell(item)
                    for item in (
                        raw.get("gate_id"),
                        raw.get("gate_family"),
                        raw.get("view"),
                        raw.get("estimate"),
                        interval,
                        raw.get("threshold"),
                        raw.get("status"),
                        raw.get("evidence"),
                        raw.get("implication"),
                    )
                )
                + " |"
            )
    return "\n".join(rows)


def render_report(
    score_payload: Mapping[str, Any],
    *,
    runtime_metadata: Mapping[str, Any],
    artifact_receipts: Sequence[Mapping[str, Any]] = (),
) -> str:
    report = canonical_report(
        score_payload,
        runtime_metadata=runtime_metadata,
        artifact_receipts=artifact_receipts,
    )
    state = report.get("state") if isinstance(report.get("state"), Mapping) else {}
    lineage = report.get("lineage") if isinstance(report.get("lineage"), Mapping) else {}
    validity = report.get("validity") if isinstance(report.get("validity"), Mapping) else {}
    denominator = (
        report.get("denominator") if isinstance(report.get("denominator"), Mapping) else {}
    )
    views = (
        report.get("analysis_views") if isinstance(report.get("analysis_views"), Mapping) else {}
    )
    claims = (
        report.get("claim_boundary") if isinstance(report.get("claim_boundary"), Mapping) else {}
    )
    runtime = report["runtime"]
    dry_run = report.get("dry_run") if isinstance(report.get("dry_run"), Mapping) else {}
    sections = [
        "# Stage 1B-replay v2 服务器结果",
        "",
        f"**最终状态：`{_json_cell(state.get('final_run_state'))}`**",
        "",
        str(report.get("headline") or "未提供一句话结论。"),
        "",
        "## 1. 身份与 v1 继承",
        "",
        _mapping_table(report["identity"]),
        "",
        _mapping_table(lineage),
        "",
        "## 2. Model-free assay 与 dry-run",
        "",
        _mapping_table(report.get("preflight", {})),
        "",
        "### Dry-run（NON_EVIDENTIARY）",
        "",
        _mapping_table(dry_run),
        "",
        "## 3. 有效性与固定分母",
        "",
        _mapping_table(validity),
        "",
        _mapping_table(denominator),
        "",
        "## 4. 三个共享-root analysis views",
        "",
    ]
    for name in ("conflict_equal", "consistent_equal", "natural_prior_weighted"):
        sections.extend([f"### {name}", "", _mapping_table(views.get(name, {})), ""])
    sections.extend(
        [
            "## 5. 九个 replay arms",
            "",
            _mapping_table(report.get("arms", {})),
            "",
            "## 6. Belief 与 shortcut 诊断",
            "",
            _mapping_table(report.get("belief_metrics", {})),
            "",
            f"limitation flags: `{_json_cell(report.get('limitation_flags'))}`",
            "",
            "## 7. 资格门与状态判定",
            "",
            _gate_table(report.get("gates")),
            "",
            _mapping_table(state),
            "",
            "## 8. Runtime ledger",
            "",
            _mapping_table(runtime),
            "",
            "## 9. Artifact receipts",
            "",
            _mapping_table(report.get("artifact_receipt_contract", {})),
            "",
            _mapping_table({"artifacts": report.get("artifact_receipts", [])}),
            "",
            "## 10. Claim boundary 与下一步",
            "",
            _mapping_table(claims),
            "",
            f"下一步：{_json_cell(report.get('next_step'))}",
            "",
            "## 11. 同源机器可读 JSON",
            "",
            "```json",
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
            "```",
            "",
        ]
    )
    return "\n".join(sections)


__all__ = ["REPORT_SCHEMA", "canonical_report", "render_report"]
