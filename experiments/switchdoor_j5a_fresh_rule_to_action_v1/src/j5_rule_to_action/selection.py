from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from .common import ContractError, canonical_json, read_json, write_json
from .config import (
    ALLOWED_STRUCTURED_PATHS,
    EXPECTED_J4C_GENERATION_PROFILE,
    EXPECTED_J4C_MODEL_BINDING,
    INTERMEDIATE_SELECTION_STATUS,
    OBSERVED_FRONTEND_BINDING_PREFIX,
    PROTOCOL_ID,
    observed_frontend_spec_sha256,
    reported_candidate_estimates,
    validate_config,
)


EXPECTED_J4C_PATHS = {
    "direct_rgb_public_input",
    "structured_observed_support",
    "structured_predicted_query",
    "privileged_oracle_query_reference",
}
EXPECTED_J4C_EXPERIMENT_ROLE = "paired_post_result_diagnostic_reused_from_j4a"
EXPECTED_J4C_PRIMARY_CONTRAST = (
    "structured_predicted_query_minus_direct_rgb_public_input"
)
EXPECTED_J4C_CANDIDATE_CONTRAST = (
    "structured_predicted_query_minus_structured_observed_support"
)
EXPECTED_J4C_LABELS_SHA256 = (
    "abc9d72ea107541f788da35608e7374e7cda279a14442b1eb96000c98fd4aa0b"
)
EXPECTED_CONFUSION_PREDICTIONS = {"C0", "C1", "C2", "C3", "invalid"}


def _read_json_bytes(path: str | Path, *, label: str) -> tuple[Any, str]:
    source = Path(path)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"{label} must be valid UTF-8 JSON") from exc
    return value, digest


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{label} must be a non-negative integer")
    return value


def _validate_contrast_interval(value: Any, *, label: str) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "estimate",
        "ci95_low",
        "ci95_high",
    }:
        raise ContractError(f"{label} fields differ")
    parsed: dict[str, float] = {}
    for key in ("estimate", "ci95_low", "ci95_high"):
        raw = value.get(key)
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
            or not -1 <= float(raw) <= 1
        ):
            raise ContractError(f"{label}.{key} is invalid")
        parsed[key] = float(raw)
    if not parsed["ci95_low"] <= parsed["estimate"] <= parsed["ci95_high"]:
        raise ContractError(f"{label} interval does not contain its estimate")


def _report_candidate_count(
    path_id: str,
    path_report: Mapping[str, Any],
    *,
    expected_total: int,
) -> int:
    responses = _nonnegative_int(
        path_report.get("responses"), label=f"{path_id}.responses"
    )
    roots = _nonnegative_int(path_report.get("roots"), label=f"{path_id}.roots")
    if responses != expected_total or roots != 64:
        raise ContractError(f"J4C denominator differs for {path_id}")

    sample_rate = path_report.get("sample_full_rule_exact")
    root_interval = path_report.get("root_macro_full_rule_exact")
    if not isinstance(root_interval, Mapping):
        raise ContractError(f"J4C root-macro result is missing for {path_id}")
    root_rate = root_interval.get("estimate")
    for value, label in (
        (sample_rate, "sample exact"),
        (root_rate, "root-macro exact"),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0 <= float(value) <= 1
        ):
            raise ContractError(f"J4C {label} is invalid for {path_id}")

    raw_count = float(sample_rate) * responses
    exact_count = round(raw_count)
    if not math.isclose(raw_count, exact_count, rel_tol=0.0, abs_tol=1e-9):
        raise ContractError(f"J4C sample exact does not imply an integer count for {path_id}")
    if not math.isclose(
        float(root_rate), float(sample_rate), rel_tol=0.0, abs_tol=1e-12
    ):
        raise ContractError(
            f"J4C root-macro and sample exact differ unexpectedly for {path_id}"
        )

    confusion = path_report.get("confusion_by_gold_rule")
    if not isinstance(confusion, Mapping) or set(confusion) != {"C0", "C1", "C2", "C3"}:
        raise ContractError(f"J4C confusion matrix differs for {path_id}")
    confusion_total = 0
    diagonal = 0
    for gold_id in ("C0", "C1", "C2", "C3"):
        row = confusion[gold_id]
        if not isinstance(row, Mapping):
            raise ContractError(f"J4C confusion row differs for {path_id}/{gold_id}")
        if not set(row).issubset(EXPECTED_CONFUSION_PREDICTIONS):
            raise ContractError(
                f"J4C confusion prediction label differs for {path_id}/{gold_id}"
            )
        row_total = 0
        for predicted_id, count in row.items():
            if not isinstance(predicted_id, str):
                raise ContractError(f"J4C confusion label differs for {path_id}")
            parsed_count = _nonnegative_int(
                count, label=f"{path_id}.confusion.{gold_id}.{predicted_id}"
            )
            row_total += parsed_count
            confusion_total += parsed_count
            if predicted_id == gold_id:
                diagonal += parsed_count
        if row_total != 64:
            raise ContractError(
                f"J4C confusion gold row must contain 64 samples: "
                f"{path_id}/{gold_id}"
            )
    if confusion_total != responses or diagonal != exact_count:
        raise ContractError(f"J4C confusion counts disagree with exact for {path_id}")
    return exact_count


def validate_j4c_report(
    report: Mapping[str, Any],
    *,
    report_sha256: str,
    source_protocol_id: str,
    expected_counts: Mapping[str, Mapping[str, int]],
    selection_metric: str,
    selection_rule: str,
) -> dict[str, Any]:
    """Validate one scorer-produced J4C report and build the J5 receipt."""

    if (
        report.get("schema_version") != 1
        or report.get("protocol_id") != source_protocol_id
        or report.get("experiment_role") != EXPECTED_J4C_EXPERIMENT_ROLE
        or report.get("diagnostic_not_confirmation") is not True
        or report.get("primary_metric") != selection_metric
        or report.get("primary_contrast") != EXPECTED_J4C_PRIMARY_CONTRAST
        or report.get("labels_sha256") != EXPECTED_J4C_LABELS_SHA256
        or report.get("performance_gate") is not None
    ):
        raise ContractError("J4C report identity differs")
    if canonical_json(report.get("model_binding")) != canonical_json(
        EXPECTED_J4C_MODEL_BINDING
    ):
        raise ContractError("J4C report model binding differs")
    if canonical_json(report.get("generation_profile")) != canonical_json(
        EXPECTED_J4C_GENERATION_PROFILE
    ):
        raise ContractError("J4C report generation profile differs")

    score = report.get("score")
    if (
        not isinstance(score, Mapping)
        or score.get("independent_unit") != "root_id"
        or score.get("samples") != 256
        or score.get("performance_gate") is not None
    ):
        raise ContractError("J4C report score identity or denominator differs")
    paths = score.get("paths")
    if not isinstance(paths, Mapping) or set(paths) != EXPECTED_J4C_PATHS:
        raise ContractError("J4C report path set differs")
    paired = score.get("paired_root_differences")
    primary_result = report.get("primary_result")
    secondary = report.get("secondary_contrasts")
    if (
        not isinstance(paired, Mapping)
        or EXPECTED_J4C_PRIMARY_CONTRAST not in paired
        or not isinstance(primary_result, Mapping)
        or canonical_json(primary_result)
        != canonical_json(paired[EXPECTED_J4C_PRIMARY_CONTRAST])
    ):
        raise ContractError("J4C primary contrast result differs")
    _validate_contrast_interval(primary_result, label="J4C primary result")
    if (
        not isinstance(secondary, Mapping)
        or EXPECTED_J4C_CANDIDATE_CONTRAST not in secondary
        or EXPECTED_J4C_CANDIDATE_CONTRAST not in paired
        or canonical_json(secondary[EXPECTED_J4C_CANDIDATE_CONTRAST])
        != canonical_json(paired[EXPECTED_J4C_CANDIDATE_CONTRAST])
    ):
        raise ContractError("J4C structured-candidate contrast result differs")
    candidate_contrast = secondary[EXPECTED_J4C_CANDIDATE_CONTRAST]
    _validate_contrast_interval(
        candidate_contrast,
        label="J4C structured-candidate contrast",
    )

    point_estimates: dict[str, float] = {}
    for path_id in sorted(ALLOWED_STRUCTURED_PATHS):
        expected = expected_counts.get(path_id)
        if not isinstance(expected, Mapping):
            raise ContractError(f"expected candidate count is missing for {path_id}")
        expected_exact = _nonnegative_int(
            expected.get("exact"), label=f"expected {path_id}.exact"
        )
        expected_total = _nonnegative_int(
            expected.get("total"), label=f"expected {path_id}.total"
        )
        if expected_total <= 0 or expected_exact > expected_total:
            raise ContractError(f"expected candidate count is invalid for {path_id}")
        path_report = paths[path_id]
        if not isinstance(path_report, Mapping):
            raise ContractError(f"J4C path report is invalid for {path_id}")
        actual_exact = _report_candidate_count(
            path_id, path_report, expected_total=expected_total
        )
        if actual_exact != expected_exact:
            raise ContractError(f"J4C exact count differs for {path_id}")
        point_estimates[path_id] = actual_exact / expected_total

    observed = point_estimates["structured_observed_support"]
    predicted = point_estimates["structured_predicted_query"]
    if (
        not math.isclose(
            float(candidate_contrast["estimate"]),
            predicted - observed,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        or float(candidate_contrast["ci95_low"]) > 0
        or float(candidate_contrast["ci95_high"]) < 0
    ):
        raise ContractError(
            "J4C structured-candidate contrast disagrees with the reviewed result"
        )
    selected = (
        "structured_observed_support"
        if observed > predicted
        else "structured_predicted_query"
    )
    return {
        "schema_version": 1,
        "protocol_id": source_protocol_id,
        "report_sha256": report_sha256,
        "selection_metric": selection_metric,
        "candidate_point_estimates": point_estimates,
        "selection_rule": selection_rule,
        "selected_structured_path": selected,
    }


def _bind_observed_frontend(
    selection: Mapping[str, Any], *, report_sha256: str, selected_path: str
) -> dict[str, Any]:
    if selected_path != "structured_observed_support":
        raise ContractError("this J5A freeze expects the observed-support path")
    digest = observed_frontend_spec_sha256(selection)
    if digest is None:
        raise ContractError("observed front-end scientific spec is absent")
    return {
        "schema_version": 1,
        "path_id": selected_path,
        "binding_id": OBSERVED_FRONTEND_BINDING_PREFIX + digest,
        "spec_sha256": digest,
        "source_j4c_report_sha256": report_sha256,
    }


def freeze_j4c_selection(
    *,
    config_path: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    """Verify J4C evidence and atomically freeze the J5 machine config.

    No report hash is accepted from the caller: it is computed from the exact
    bytes parsed and verified here.  All validation finishes before the atomic
    config replacement.
    """

    destination = Path(config_path)
    config = read_json(destination)
    if not isinstance(config, Mapping):
        raise ContractError("J5 config must be one JSON object")
    validate_config(config)
    if config.get("status") != INTERMEDIATE_SELECTION_STATUS:
        raise ContractError("J5 config is not in the reviewed intermediate selection state")

    selection = config["j4c_selection"]
    expected_estimates = reported_candidate_estimates(selection)
    expected_counts = selection.get("reported_candidate_counts")
    if expected_estimates is None or not isinstance(expected_counts, Mapping):
        raise ContractError("reviewed J4C candidate counts are absent")

    report_value, report_sha256 = _read_json_bytes(report_path, label="J4C report")
    if not isinstance(report_value, Mapping):
        raise ContractError("J4C report must be one JSON object")
    receipt = validate_j4c_report(
        report_value,
        report_sha256=report_sha256,
        source_protocol_id=str(selection["source_protocol_id"]),
        expected_counts=expected_counts,
        selection_metric=str(selection["selection_metric"]),
        selection_rule=str(selection["selection_rule"]),
    )
    if any(
        not math.isclose(
            float(receipt["candidate_point_estimates"][path_id]),
            expected_estimates[path_id],
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for path_id in ALLOWED_STRUCTURED_PATHS
    ):
        raise ContractError("verified J4C estimates differ from reviewed counts")
    if receipt["selected_structured_path"] != selection["selected_structured_path"]:
        raise ContractError("verified J4C selection differs from reviewed selection")

    frontend = _bind_observed_frontend(
        selection,
        report_sha256=report_sha256,
        selected_path=str(receipt["selected_structured_path"]),
    )

    frozen = copy.deepcopy(dict(config))
    frozen["status"] = "frozen_for_formal_run"
    frozen_selection = frozen["j4c_selection"]
    frozen_selection["source_result_receipt"] = receipt
    frozen_selection["selected_structured_path"] = receipt["selected_structured_path"]
    frozen_selection["structured_frontend_binding"] = frontend
    frozen["model_run"]["activation_status"] = "frozen_for_formal_run"
    validate_config(frozen, require_frozen=True)
    write_json(destination, frozen)
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "config_path": str(destination.resolve()),
        "status": frozen["status"],
        "selected_structured_path": receipt["selected_structured_path"],
        "candidate_point_estimates": receipt["candidate_point_estimates"],
        "report_sha256": report_sha256,
        "formal_run_ready": True,
        "performance_gate": None,
    }
