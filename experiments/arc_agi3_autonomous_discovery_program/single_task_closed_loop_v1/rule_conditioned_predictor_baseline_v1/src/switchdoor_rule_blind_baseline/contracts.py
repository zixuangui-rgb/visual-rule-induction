from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


class ContractError(ValueError):
    """The scientific input or result contract is invalid."""


PROTOCOL_ID = "switchdoor-rule-blind-latent-predictor-baseline-v1"
ARM_ID = "rule_blind_action_conditioned"
METRIC_ID = "root_macro_rule_blind_counterfactual_endpoint_assignment_accuracy"
ENDPOINTS = ("same_color", "cross_color")
STATUSES = ("OK", "MODEL_FAILURE")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_config(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read config: {source}") from exc
    if not isinstance(value, dict):
        raise ContractError("config must be a JSON object")
    validate_config(value)
    return value


def load_source_receipt(
    path: str | Path,
    config: Mapping[str, Any],
    raw_npz_sha256: str,
) -> tuple[dict[str, Any], dict[str, Path]]:
    receipt_path = Path(path)
    try:
        value = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read source receipt: {path}") from exc
    if not isinstance(value, dict):
        raise ContractError("source receipt must be a JSON object")
    _require(value.get("schema_version") == 1, "receipt schema_version must be 1")
    _require(value.get("adopted_protocol_id") == PROTOCOL_ID, "receipt protocol changed")
    _require(
        isinstance(value.get("source_protocol_id"), str) and bool(value["source_protocol_id"]),
        "receipt source_protocol_id is missing",
    )
    _require(value.get("arm_id") == ARM_ID, "receipt arm changed")
    _require(
        value.get("environment_protocol") == config["data"]["environment_protocol"],
        "receipt environment changed",
    )
    _require(value.get("split") == "confirmation", "receipt split changed")
    _require(value.get("raw_npz_sha256") == raw_npz_sha256, "receipt does not bind the NPZ")
    artifacts = value.get("artifacts")
    _require(isinstance(artifacts, Mapping), "receipt artifacts must be an object")
    expected_artifacts = {
        "data_manifest",
        "encoder_checkpoint",
        "preprocess_contract",
        "predictor_architecture_contract",
        "training_recipe",
    }
    _require(set(artifacts) == expected_artifacts, "receipt artifact set changed")
    resolved = {
        name: _verify_artifact(receipt_path.parent, artifacts[name], name)
        for name in sorted(expected_artifacts)
    }
    checkpoints = value.get("checkpoints_by_seed")
    _require(isinstance(checkpoints, Mapping), "receipt checkpoints must be an object")
    _require(set(checkpoints) == {"0", "1", "2"}, "receipt checkpoint seeds changed")
    for seed in ("0", "1", "2"):
        resolved[f"checkpoint_{seed}"] = _verify_artifact(
            receipt_path.parent, checkpoints[seed], f"checkpoint_{seed}"
        )
    _require(
        tuple(value.get("model_visible_inputs", ()))
        == tuple(config["arm"]["allowed_inputs"]),
        "receipt model-visible inputs changed",
    )
    _require(value.get("typed_rule_channel") == "constant_zero", "receipt rule channel changed")
    _require(
        value.get("pair_inference_policy")
        == "one_blind_inference_copied_to_both_endpoints",
        "receipt pair inference policy changed",
    )
    _require(value.get("forbidden_inputs_absent") is True, "receipt input audit failed")
    _require(
        value.get("confirmation_used_for_fit_or_selection") is False,
        "confirmation was used for fit or selection",
    )
    return value, resolved


def validate_config(config: Mapping[str, Any]) -> None:
    _require(config.get("schema_version") == 1, "schema_version must be 1")
    _require(config.get("protocol_id") == PROTOCOL_ID, "protocol_id changed")
    arm = config.get("arm")
    _require(isinstance(arm, Mapping), "arm must be an object")
    _require(arm.get("arm_id") == ARM_ID, "the unique arm changed")
    allowed = tuple(arm.get("allowed_inputs", ()))
    _require(
        allowed
        == (
            "frozen_public_visual_latent",
            "candidate_action",
            "constant_zero_typed_rule_channel",
        ),
        "allowed inputs changed",
    )
    forbidden = set(arm.get("forbidden_inputs", ()))
    _require("typed_rule_value" in forbidden, "typed_rule_value must be forbidden")
    _require("target_latent" in forbidden, "target_latent must be forbidden")
    _require("private_state" in forbidden, "private_state must be forbidden")

    data = config.get("data")
    _require(isinstance(data, Mapping), "data must be an object")
    _require(
        data.get("environment_protocol") == "switchdoor-three-level-canonical-topology-v2",
        "environment_protocol changed",
    )
    _require(tuple(data.get("mechanism_values", ())) == ENDPOINTS, "endpoints changed")
    _require(data.get("door_response") == "open_only", "door_response changed")
    _require(data.get("split") == "confirmation", "split changed")
    _require(data.get("independent_unit") == "canonical_root", "independent_unit changed")
    _require(data.get("confirmation_root_count") == 128, "confirmation_root_count changed")
    _require(data.get("rule_sensitive_pairs_per_root") == 6, "pairs_per_root changed")
    _require(data.get("endpoints_per_pair") == 2, "endpoints_per_pair must be 2")
    seeds = tuple(data.get("model_seeds", ()))
    _require(seeds == (0, 1, 2), "model_seeds changed")
    frozen_numeric = {
        "pair_current_max_abs_tolerance": 1e-6,
        "pair_prediction_max_abs_tolerance": 1e-6,
        "target_cross_match_max_abs_tolerance": 1e-6,
        "target_minimum_mse_separation": 1e-10,
    }
    for field, expected in frozen_numeric.items():
        _positive_finite(data, field)
        _require(float(data[field]) == expected, f"{field} changed")

    metric = config.get("metric")
    _require(isinstance(metric, Mapping), "metric must be an object")
    _require(metric.get("metric_id") == METRIC_ID, "the unique metric changed")
    _require(
        metric.get("distance")
        == "mean_squared_error_in_the_registered_frozen_public_latent_space",
        "distance changed",
    )
    _require(
        metric.get("correct_rule")
        == "distance_to_own_target_strictly_less_than_distance_to_counterfactual_target",
        "correctness rule changed",
    )
    _require(metric.get("tie_policy") == "incorrect", "tie policy changed")
    _require(
        metric.get("model_failure_policy")
        == "incorrect_and_retained_in_fixed_denominator",
        "model failure policy changed",
    )
    _require(metric.get("bootstrap_resamples") == 10000, "bootstrap_resamples changed")
    _require(metric.get("bootstrap_seed") == 2026082606, "bootstrap_seed changed")
    _require(
        tuple(metric.get("aggregation_order", ()))
        == (
            "endpoint",
            "mean_over_pair_endpoint_and_model_seed_within_root",
            "mean_over_canonical_roots",
        ),
        "aggregation order changed",
    )

    returned = config.get("return")
    _require(isinstance(returned, Mapping), "return must be an object")
    _require(
        returned.get("filename") == "RULE_BLIND_PREDICTOR_BASELINE.md",
        "return filename changed",
    )
    _require(returned.get("field") == "baseline_accuracy", "return field changed")
    _require(
        returned.get("format") == "percentage_with_four_decimal_places",
        "return format changed",
    )
    _require(returned.get("additional_returned_information") is False, "return is not scalar-only")


def _positive_finite(mapping: Mapping[str, Any], field: str) -> None:
    value = mapping.get(field)
    _require(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0,
        f"{field} must be positive and finite",
    )


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _verify_artifact(base: Path, value: Any, label: str) -> Path:
    _require(isinstance(value, Mapping), f"receipt {label} must be an object")
    _require(set(value) == {"path", "sha256"}, f"receipt {label} fields changed")
    raw_path = value.get("path")
    expected_sha256 = value.get("sha256")
    _require(isinstance(raw_path, str) and bool(raw_path), f"receipt {label} path is missing")
    _require(_valid_sha256(expected_sha256), f"receipt {label} hash is invalid")
    artifact = Path(raw_path)
    if not artifact.is_absolute():
        artifact = base / artifact
    _require(artifact.is_file(), f"receipt {label} file is missing")
    digest = hashlib.sha256()
    try:
        with artifact.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"cannot read receipt artifact: {label}") from exc
    _require(digest.hexdigest() == expected_sha256, f"receipt {label} hash mismatch")
    return artifact
