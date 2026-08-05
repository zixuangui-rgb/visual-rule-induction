from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from j5_rule_to_action.common import ContractError, read_json, write_json
from j5_rule_to_action.config import (
    EXPECTED_J4C_GENERATION_PROFILE,
    EXPECTED_J4C_MODEL_BINDING,
    validate_config,
)
from j5_rule_to_action.selection import freeze_j4c_selection


PACKAGE = Path(__file__).resolve().parents[1]
COUNTS = {
    "structured_observed_support": {"exact": 227, "total": 256},
    "structured_predicted_query": {"exact": 211, "total": 256},
}


def _frontend_spec() -> dict:
    return {
        "schema_version": 1,
        "path_id": "structured_observed_support",
        "encoder": {
            "model_id": "facebookresearch/vjepa2_1_vit_base_384",
            "architecture": "ViT-B/16",
            "source_commit": "204698b45b3712590f06245fbfba32d3be539812",
            "checkpoint_sha256": "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d",
            "checkpoint_key": "ema_encoder",
            "model_input_size": 384,
            "native_patch_grid": [24, 24],
            "feature_dim": 768,
            "frozen": True,
        },
        "preprocessing": {
            "input_format": "PNG",
            "input_color_mode": "RGB",
            "input_resolution": [896, 896],
            "resize_short_edge": 384,
            "resize_interpolation": "bilinear",
            "center_crop": [384, 384],
            "to_tensor": True,
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
            "pooling_device": "cpu",
            "pooling_operation": "adaptive_avg_pool2d",
            "pool_grid": [7, 7],
            "cache_dtype": "float16",
            "probe_input_dtype": "float32",
            "door_decode": "joint_position_x_binary_state_argmax",
            "tie_break": "first_flattened_index",
        },
        "probes": [
            {
                "seed": 2026072901,
                "sha256": "e89f36f97c726838909ec093d8ccd26e6826058a99d8115a497d4579e9f860df",
            },
            {
                "seed": 2026072902,
                "sha256": "dba8a3776ff262d3d321096033474034357dfe8bc96a332a5d835d5ecc05afad",
            },
            {
                "seed": 2026072903,
                "sha256": "27bee18d81050672b4bbc939d771c4c9ab004e200123aca30176abbc6bd788b2",
            },
        ],
        "producer": {
            "contract_id": "j4c_structured_observed_support_v1",
            "support_frames": ["H0", "H1", "H2"],
            "observer_count": 3,
            "one_complete_record_per_probe": True,
            "q0_hash_role": "answer_neutral_record_order_only_not_observed_input",
            "payload_schema": "anonymous_low_level_readings_v1",
            "parity_contract": "exact_model_visible_payload_against_j4c_observed_support_reference",
        },
    }


def _intermediate_config(path: Path) -> None:
    config = copy.deepcopy(read_json(PACKAGE / "config/experiment.json"))
    config["status"] = "selected_observed_awaiting_j4c_report_binding"
    selection = config["j4c_selection"]
    selection["reported_candidate_counts"] = copy.deepcopy(COUNTS)
    selection["structured_frontend_spec"] = _frontend_spec()
    selection["selected_structured_path"] = "structured_observed_support"
    selection["source_result_receipt"] = None
    selection["structured_frontend_binding"] = None
    config["model_run"]["activation_status"] = (
        "pending_j4c_report_and_frontend_binding"
    )
    write_json(path, config)
    validate_config(config)


def _confusion(exact: int) -> dict[str, dict[str, int]]:
    base, remainder = divmod(exact, 4)
    diagonal = [base + (1 if index < remainder else 0) for index in range(4)]
    rows: dict[str, dict[str, int]] = {}
    for index, gold_id in enumerate(("C0", "C1", "C2", "C3")):
        rows[gold_id] = {gold_id: diagonal[index]}
        invalid = 64 - diagonal[index]
        if invalid:
            rows[gold_id]["invalid"] = invalid
    return rows


def _report() -> dict:
    paths = {}
    for path_id, exact in (
        ("direct_rgb_public_input", 98),
        ("structured_observed_support", 227),
        ("structured_predicted_query", 211),
        ("privileged_oracle_query_reference", 235),
    ):
        estimate = exact / 256
        paths[path_id] = {
            "responses": 256,
            "roots": 64,
            "root_macro_full_rule_exact": {
                "estimate": estimate,
                "ci95_low": max(0.0, estimate - 0.1),
                "ci95_high": min(1.0, estimate + 0.1),
            },
            "sample_full_rule_exact": estimate,
            "confusion_by_gold_rule": _confusion(exact),
        }
    primary_result = {
        "estimate": (211 - 98) / 256,
        "ci95_low": 0.36,
        "ci95_high": 0.53,
    }
    candidate_result = {
        "estimate": (211 - 227) / 256,
        "ci95_low": -0.1328,
        "ci95_high": 0.0040,
    }
    return {
        "schema_version": 1,
        "protocol_id": "switchdoor-j4c-evidence-path-comparison-v1",
        "experiment_role": "paired_post_result_diagnostic_reused_from_j4a",
        "diagnostic_not_confirmation": True,
        "primary_metric": "root_macro_full_rule_exact",
        "primary_contrast": (
            "structured_predicted_query_minus_direct_rgb_public_input"
        ),
        "primary_result": copy.deepcopy(primary_result),
        "secondary_contrasts": {
            "structured_predicted_query_minus_structured_observed_support": (
                copy.deepcopy(candidate_result)
            )
        },
        "labels_sha256": (
            "abc9d72ea107541f788da35608e7374e7cda279a14442b1eb96000c98fd4aa0b"
        ),
        "score": {
            "independent_unit": "root_id",
            "samples": 256,
            "paths": paths,
            "paired_root_differences": {
                "structured_predicted_query_minus_direct_rgb_public_input": (
                    copy.deepcopy(primary_result)
                ),
                "structured_predicted_query_minus_structured_observed_support": (
                    copy.deepcopy(candidate_result)
                ),
            },
            "performance_gate": None,
        },
        "model_binding": copy.deepcopy(EXPECTED_J4C_MODEL_BINDING),
        "generation_profile": copy.deepcopy(EXPECTED_J4C_GENERATION_PROFILE),
        "performance_gate": None,
    }


def test_intermediate_selection_is_explicit_but_not_formal_ready(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.json"
    _intermediate_config(config_path)
    config = read_json(config_path)
    validate_config(config)
    with pytest.raises(ContractError, match="not fully frozen"):
        validate_config(config, require_frozen=True)


def test_freeze_verifies_real_report_and_atomically_writes_config(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.json"
    report_path = tmp_path / "report.json"
    _intermediate_config(config_path)
    write_json(report_path, _report())

    result = freeze_j4c_selection(
        config_path=config_path,
        report_path=report_path,
    )
    frozen = read_json(config_path)
    validate_config(frozen, require_frozen=True)
    expected_hash = hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert result["formal_run_ready"] is True
    assert result["report_sha256"] == expected_hash
    assert frozen["status"] == "frozen_for_formal_run"
    assert frozen["j4c_selection"]["selected_structured_path"] == (
        "structured_observed_support"
    )
    assert frozen["j4c_selection"]["source_result_receipt"][
        "candidate_point_estimates"
    ] == {
        "structured_observed_support": 227 / 256,
        "structured_predicted_query": 211 / 256,
    }
    assert frozen["j4c_selection"]["structured_frontend_binding"][
        "source_j4c_report_sha256"
    ] == expected_hash


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("count", "exact count differs"),
        ("protocol", "report identity differs"),
        ("provenance", "report identity differs"),
        ("primary_result", "primary contrast result differs"),
        ("candidate_contrast", "structured-candidate contrast disagrees"),
        ("confusion_rows", "gold row must contain 64"),
        ("confusion_label", "prediction label differs"),
        ("model", "model binding differs"),
        ("generation", "generation profile differs"),
    ),
)
def test_freeze_rejects_mismatched_report_without_touching_config(
    tmp_path: Path, mutation: str, message: str
) -> None:
    config_path = tmp_path / "experiment.json"
    report_path = tmp_path / "report.json"
    _intermediate_config(config_path)
    report = _report()
    if mutation == "count":
        path = report["score"]["paths"]["structured_observed_support"]
        path["sample_full_rule_exact"] = 226 / 256
        path["root_macro_full_rule_exact"]["estimate"] = 226 / 256
        path["confusion_by_gold_rule"] = _confusion(226)
    elif mutation == "protocol":
        report["protocol_id"] = "other-protocol"
    elif mutation == "provenance":
        report["labels_sha256"] = "0" * 64
    elif mutation == "primary_result":
        report["primary_result"]["estimate"] = 0.0
    elif mutation == "candidate_contrast":
        contrast = report["secondary_contrasts"][
            "structured_predicted_query_minus_structured_observed_support"
        ]
        contrast["ci95_high"] = -0.01
        report["score"]["paired_root_differences"][
            "structured_predicted_query_minus_structured_observed_support"
        ] = copy.deepcopy(contrast)
    elif mutation == "confusion_rows":
        confusion = report["score"]["paths"]["structured_observed_support"][
            "confusion_by_gold_rule"
        ]
        confusion["C0"]["invalid"] -= 1
        confusion["C1"]["invalid"] += 1
    elif mutation == "confusion_label":
        confusion = report["score"]["paths"]["structured_observed_support"][
            "confusion_by_gold_rule"
        ]
        confusion["C0"]["mystery"] = confusion["C0"].pop("invalid")
    elif mutation == "model":
        report["model_binding"]["revision"] = "other-revision"
    else:
        report["generation_profile"]["temperature"] = 0.2
    write_json(report_path, report)
    before = config_path.read_bytes()
    with pytest.raises(ContractError, match=message):
        freeze_j4c_selection(
            config_path=config_path,
            report_path=report_path,
        )
    assert config_path.read_bytes() == before


def test_freeze_binds_report_hash_without_accepting_one_from_caller(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.json"
    report_path = tmp_path / "report.json"
    _intermediate_config(config_path)
    write_json(report_path, _report())
    result = freeze_j4c_selection(
        config_path=config_path,
        report_path=report_path,
    )
    expected = hashlib.sha256(report_path.read_bytes()).hexdigest()
    assert result["report_sha256"] == expected
    assert read_json(config_path)["j4c_selection"]["structured_frontend_binding"][
        "source_j4c_report_sha256"
    ] == expected
