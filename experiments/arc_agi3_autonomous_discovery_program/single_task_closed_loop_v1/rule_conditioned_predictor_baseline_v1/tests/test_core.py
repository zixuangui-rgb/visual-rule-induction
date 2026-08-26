import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from switchdoor_rule_blind_baseline.canonicalize import canonicalize_npz, read_rows
from switchdoor_rule_blind_baseline.contracts import (
    ContractError,
    load_config,
    validate_config,
)
from switchdoor_rule_blind_baseline.report import render_scalar_report
from switchdoor_rule_blind_baseline.scoring import score_rows


@pytest.fixture()
def config() -> dict:
    return load_config(PACKAGE_ROOT / "config" / "experiment.json")


def _bundle(
    path: Path,
    config: dict,
    *,
    different_predictions: bool = False,
    different_seed_data: bool = False,
) -> None:
    roots: list[str] = []
    pairs: list[str] = []
    seeds: list[int] = []
    endpoints: list[str] = []
    actions: list[str] = []
    statuses: list[str] = []
    current: list[np.ndarray] = []
    prediction: list[np.ndarray] = []
    own: list[np.ndarray] = []
    counter: list[np.ndarray] = []
    for root_index in range(config["data"]["confirmation_root_count"]):
        for pair_index in range(config["data"]["rule_sensitive_pairs_per_root"]):
            base = float(root_index + pair_index + 1)
            same_target = np.asarray([base + 1.0, base], dtype=np.float32)
            cross_target = np.asarray([base, base + 1.0], dtype=np.float32)
            blind_prediction = np.asarray([base + 0.8, base + 0.2], dtype=np.float32)
            for seed in config["data"]["model_seeds"]:
                for endpoint in ("same_color", "cross_color"):
                    roots.append(f"root-{root_index}")
                    pairs.append(f"pair-{pair_index}")
                    seeds.append(seed)
                    endpoints.append(endpoint)
                    actions.append("INTERACT")
                    statuses.append("OK")
                    active_current = np.asarray([base, base], dtype=np.float32)
                    if (
                        different_seed_data
                        and root_index == pair_index == 0
                        and seed == 1
                    ):
                        active_current = active_current + 1e-3
                    current.append(active_current)
                    active_prediction = blind_prediction.copy()
                    if (
                        different_predictions
                        and root_index == pair_index == seed == 0
                        and endpoint == "cross_color"
                    ):
                        active_prediction = cross_target.copy()
                    prediction.append(active_prediction)
                    if endpoint == "same_color":
                        own.append(same_target)
                        counter.append(cross_target)
                    else:
                        own.append(cross_target)
                        counter.append(same_target)
    np.savez(
        path,
        root_id=np.asarray(roots),
        pair_id=np.asarray(pairs),
        model_seed=np.asarray(seeds, dtype=np.int64),
        endpoint=np.asarray(endpoints),
        action=np.asarray(actions),
        status=np.asarray(statuses),
        current=np.stack(current),
        prediction=np.stack(prediction),
        own_target=np.stack(own),
        counterfactual_target=np.stack(counter),
    )


def _receipt(path: Path, source: Path, config: dict) -> None:
    raw_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "environment_protocol": "switchdoor-three-level-canonical-topology-v2",
        "split": "confirmation",
        "roots": [
            {
                "root_id": f"root-{root_index}",
                "orbit_id": f"orbit-{root_index}",
                "canonical_topology_sha256": hashlib.sha256(
                    f"topology-{root_index}".encode("utf-8")
                ).hexdigest(),
                "pair_ids": [
                    f"pair-{pair_index}"
                    for pair_index in range(config["data"]["rule_sensitive_pairs_per_root"])
                ],
            }
            for root_index in range(config["data"]["confirmation_root_count"])
        ],
    }
    manifest_path = path.parent / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    artifact_paths = {
        "data_manifest": manifest_path,
        "encoder_checkpoint": path.parent / "encoder.bin",
        "preprocess_contract": path.parent / "preprocess.json",
        "predictor_architecture_contract": path.parent / "architecture.json",
        "training_recipe": path.parent / "training_recipe.json",
    }
    for name, artifact_path in artifact_paths.items():
        if name != "data_manifest":
            artifact_path.write_bytes(f"fixture-{name}".encode("utf-8"))
    checkpoint_paths = {
        str(seed): path.parent / f"checkpoint-{seed}.bin"
        for seed in config["data"]["model_seeds"]
    }
    for seed, checkpoint_path in checkpoint_paths.items():
        checkpoint_path.write_bytes(f"fixture-checkpoint-{seed}".encode("utf-8"))

    def artifact(path_value: Path) -> dict[str, str]:
        return {
            "path": path_value.name,
            "sha256": hashlib.sha256(path_value.read_bytes()).hexdigest(),
        }

    value = {
        "schema_version": 1,
        "adopted_protocol_id": "switchdoor-rule-blind-latent-predictor-baseline-v1",
        "source_protocol_id": "server-source-protocol",
        "environment_protocol": "switchdoor-three-level-canonical-topology-v2",
        "split": "confirmation",
        "arm_id": "rule_blind_action_conditioned",
        "raw_npz_sha256": raw_sha256,
        "artifacts": {name: artifact(value) for name, value in artifact_paths.items()},
        "checkpoints_by_seed": {
            seed: artifact(checkpoint_path)
            for seed, checkpoint_path in checkpoint_paths.items()
        },
        "model_visible_inputs": [
            "frozen_public_visual_latent",
            "candidate_action",
            "constant_zero_typed_rule_channel",
        ],
        "typed_rule_channel": "constant_zero",
        "pair_inference_policy": "one_blind_inference_copied_to_both_endpoints",
        "forbidden_inputs_absent": True,
        "confirmation_used_for_fit_or_selection": False,
    }
    path.write_text(json.dumps(value), encoding="utf-8")


def test_config_has_exactly_one_blind_arm_metric_and_scalar_return() -> None:
    config = load_config(PACKAGE_ROOT / "config" / "experiment.json")
    assert config["arm"]["arm_id"] == "rule_blind_action_conditioned"
    assert (
        config["metric"]["metric_id"]
        == "root_macro_rule_blind_counterfactual_endpoint_assignment_accuracy"
    )
    assert config["return"]["additional_returned_information"] is False
    broken = deepcopy(config)
    broken["arm"]["allowed_inputs"].append("typed_rule_value")
    with pytest.raises(ContractError, match="allowed inputs"):
        validate_config(broken)
    changed_denominator = deepcopy(config)
    changed_denominator["data"]["confirmation_root_count"] = 1
    with pytest.raises(ContractError, match="confirmation_root_count"):
        validate_config(changed_denominator)


def test_canonicalize_validates_blind_pairs_and_scores_root_first(
    tmp_path: Path, config: dict
) -> None:
    source = tmp_path / "raw.npz"
    rows_path = tmp_path / "rows.jsonl"
    _bundle(source, config)
    receipt = tmp_path / "receipt.json"
    _receipt(receipt, source, config)
    rows = canonicalize_npz(source, receipt, rows_path, config)
    assert rows == read_rows(rows_path)
    score = score_rows(rows, config)
    assert score["point_estimate"] == pytest.approx(0.5)
    assert score["root_count"] == 128
    assert score["row_count"] == 4608
    assert score["model_failure_count"] == 0


def test_canonicalize_rejects_endpoint_specific_prediction_leakage(
    tmp_path: Path, config: dict
) -> None:
    source = tmp_path / "leaked.npz"
    _bundle(source, config, different_predictions=True)
    receipt = tmp_path / "receipt.json"
    _receipt(receipt, source, config)
    with pytest.raises(ContractError, match="blind paired predictions differ"):
        canonicalize_npz(source, receipt, tmp_path / "rows.jsonl", config)


def test_canonicalize_rejects_unbound_source_receipt(tmp_path: Path, config: dict) -> None:
    source = tmp_path / "raw.npz"
    receipt = tmp_path / "receipt.json"
    _bundle(source, config)
    _receipt(receipt, source, config)
    value = json.loads(receipt.read_text(encoding="utf-8"))
    value["raw_npz_sha256"] = "b" * 64
    receipt.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ContractError, match="does not bind"):
        canonicalize_npz(source, receipt, tmp_path / "rows.jsonl", config)


def test_model_failure_and_tie_stay_in_fixed_denominator(config: dict) -> None:
    rows = _canonical_rows(config)
    for row in rows:
        if row["root_id"] == "root-0":
            row["status"] = "MODEL_FAILURE"
            row["prediction_sha256"] = None
            row["distance_to_own_target"] = None
            row["distance_to_counterfactual_target"] = None
        else:
            row["distance_to_own_target"] = 1.0
            row["distance_to_counterfactual_target"] = 1.0
    score = score_rows(rows, config)
    assert score["point_estimate"] == 0.0
    assert score["model_failure_count"] == 36
    assert score["tie_count"] == 127 * 36


def test_asymmetric_pair_failure_and_cross_seed_data_change_fail_closed(
    tmp_path: Path, config: dict
) -> None:
    rows = _canonical_rows(config)
    rows[0]["status"] = "MODEL_FAILURE"
    rows[0]["prediction_sha256"] = None
    rows[0]["distance_to_own_target"] = None
    rows[0]["distance_to_counterfactual_target"] = None
    with pytest.raises(ContractError, match="paired statuses differ"):
        score_rows(rows, config)

    source = tmp_path / "seed-changed.npz"
    receipt = tmp_path / "receipt.json"
    _bundle(source, config, different_seed_data=True)
    _receipt(receipt, source, config)
    with pytest.raises(ContractError, match="differs across model seeds"):
        canonicalize_npz(source, receipt, tmp_path / "rows.jsonl", config)


def test_missing_or_duplicate_rows_fail_closed(config: dict) -> None:
    rows = _canonical_rows(config)
    with pytest.raises(ContractError, match="fixed denominator"):
        score_rows(rows[:-1], config)
    duplicate_grid = [dict(row) for row in rows]
    duplicate_grid[-1] = dict(duplicate_grid[0])
    with pytest.raises(ContractError, match="duplicate"):
        score_rows(duplicate_grid, config)


def test_report_contains_exactly_one_raw_replayed_scalar_line(
    tmp_path: Path, config: dict
) -> None:
    source = tmp_path / "raw.npz"
    receipt = tmp_path / "receipt.json"
    _bundle(source, config)
    _receipt(receipt, source, config)
    rows = canonicalize_npz(source, receipt, tmp_path / "rows.jsonl", config)
    score = score_rows(rows, config)
    report = render_scalar_report(score, source, receipt, config)
    assert report == "baseline_accuracy: 50.0000%\n"
    assert len(report.splitlines()) == 1
    assert json.loads(json.dumps(score, allow_nan=False)) == score
    changed = dict(score)
    changed["point_estimate"] = 0.75
    with pytest.raises(ContractError, match="row replay"):
        render_scalar_report(changed, source, receipt, config)
    tampered_rows = [dict(row) for row in rows]
    tampered_rows[0]["distance_to_own_target"] = 2.0
    tampered_rows[0]["distance_to_counterfactual_target"] = 1.0
    tampered_score = score_rows(tampered_rows, config)
    with pytest.raises(ContractError, match="row replay"):
        render_scalar_report(tampered_score, source, receipt, config)


def _canonical_rows(config: dict) -> list[dict]:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        source = base / "raw.npz"
        _bundle(source, config)
        receipt = base / "receipt.json"
        _receipt(receipt, source, config)
        return canonicalize_npz(source, receipt, base / "rows.jsonl", config)
