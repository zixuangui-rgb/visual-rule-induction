from __future__ import annotations

import copy
from pathlib import Path

import pytest

from j7_predicted_latent.common import (
    ContractError,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from j7_predicted_latent.config import (
    CONDITIONS,
    RULE_ORDER,
    load_config,
    validate_config,
)
from j7_predicted_latent.data import audit_panel
from j7_predicted_latent.predictor import rollout_from_context
from j7_predicted_latent.scoring import (
    paired_root_bootstrap,
    score_rule_predictions,
    summarize_evaluations,
)


def _panel_rows() -> list[dict[str, object]]:
    rows = []
    for root_index in range(128):
        root_id = f"root_{root_index:03d}"
        q0 = f"q0_{root_id}"
        for rule in RULE_ORDER:
            rows.append(
                {
                    "schema_version": 1,
                    "sample_id": f"sample_{root_id}_{rule}",
                    "root_id": root_id,
                    "split": "confirmation",
                    "gold_rule_id": rule,
                    "target_text": f"target_{rule}",
                    "support_frame_ids": [
                        f"h0_{root_id}_{rule}",
                        f"h1_{root_id}_{rule}",
                        f"h2_{root_id}_{rule}",
                    ],
                    "query_frame_ids": [
                        q0,
                        f"q1_{root_id}_{rule}",
                        f"q2_{root_id}_{rule}",
                    ],
                    "actions": ["INTERACT", "INTERACT"],
                }
            )
    return rows


def _prediction_rows(prediction: str = "gold") -> list[dict[str, object]]:
    rows = []
    for root_index in range(128):
        for rule in RULE_ORDER:
            predicted = rule if prediction == "gold" else "C0"
            rows.append(
                {
                    "sample_id": f"sample_root_{root_index:03d}_{rule}",
                    "root_id": f"root_{root_index:03d}",
                    "gold_rule_id": rule,
                    "predicted_rule_id": predicted,
                }
            )
    return rows


def test_config_is_frozen_no_training_no_performance_gate() -> None:
    config = load_config()
    assert set(config["conditions"]) == set(CONDITIONS)
    assert config["frozen_models"]["new_training_or_selection"] is False
    assert config["evaluation"]["performance_gate"] is None
    assert config["evaluation"]["bootstrap_unit"] == "root_id"
    assert config["evaluation"]["projector_predictor_crossing"].startswith("all_3")
    broken = copy.deepcopy(config)
    broken["evaluation"]["performance_gate"] = 0.5
    with pytest.raises(ContractError):
        validate_config(broken)


def test_panel_requires_128_complete_quartets_and_shared_q0(tmp_path: Path) -> None:
    path = tmp_path / "panel.jsonl"
    rows = _panel_rows()
    write_jsonl(path, rows)
    assert audit_panel(path) == {
        "roots": 128,
        "samples": 512,
        "rule_counts": {rule: 128 for rule in RULE_ORDER},
        "q0_shared_within_every_root": True,
    }
    tampered = copy.deepcopy(rows)
    tampered[1]["query_frame_ids"][0] = "leaked_rule_specific_q0"  # type: ignore[index]
    write_jsonl(path, tampered)
    with pytest.raises(ContractError, match="Q0"):
        audit_panel(path)


def test_open_loop_and_teacher_forcing_use_the_registered_currents() -> None:
    currents: list[int] = []

    def predict(_context: object, current: int, _action: object, _scale: float) -> int:
        currents.append(current)
        return current + 1

    q1_open, q2_open, q2_teacher = rollout_from_context(
        predict, object(), 0, 10, object(), 1.0
    )
    assert (q1_open, q2_open, q2_teacher) == (1, 2, 11)
    assert currents == [0, 1, 10]


def test_rule_scoring_uses_complete_root_edges() -> None:
    perfect = score_rule_predictions(_prediction_rows("gold"))
    constant = score_rule_predictions(_prediction_rows("constant"))
    assert perfect["root_macro_single_factor_edge_exact"] == 1.0
    assert perfect["root_macro_full_rule_exact"] == 1.0
    assert constant["root_macro_single_factor_edge_exact"] == 0.0
    assert constant["root_macro_full_rule_exact"] == 0.25
    assert constant["prediction_distribution"] == {"C0": 512}


def test_paired_bootstrap_resamples_roots_not_samples_or_seeds() -> None:
    left = {f"r{i}": 1.0 for i in range(128)}
    right = {f"r{i}": 0.5 for i in range(128)}
    result = paired_root_bootstrap(left, right, resamples=5000, seed=7)
    assert result == {
        "difference": 0.5,
        "ci95_low": 0.5,
        "ci95_high": 0.5,
        "roots": 128,
    }


def _write_report(
    root: Path,
    condition: str,
    j6_seed: int,
    predictor_seed: int | None,
    prediction: str,
) -> Path:
    cell = root / condition / f"j6_{j6_seed}_j2_{predictor_seed}"
    cell.mkdir(parents=True)
    predictions = _prediction_rows(prediction)
    for row in predictions:
        predicted_rule = str(row["predicted_rule_id"])
        row.update(
            {
                "schema_version": 1,
                "condition": condition,
                "j6_seed": j6_seed,
                "predictor_seed": predictor_seed,
                "candidate_mean_log_likelihood": {
                    rule: (1.0 if rule == predicted_rule else 0.0)
                    for rule in RULE_ORDER
                },
            }
        )
    predictions_path = cell / "predictions.jsonl"
    write_jsonl(predictions_path, predictions)
    report = {
        "schema_version": 1,
        "protocol_id": load_config()["protocol_id"],
        "condition": condition,
        "j6_seed": j6_seed,
        "predictor_seed": predictor_seed,
        "j6_checkpoint": {
            "seed": j6_seed,
            "recipe": "projector_only",
            "training_epoch": 3,
            "artifact_sha256": f"{j6_seed:064d}"[-64:],
            "model": {
                "model_id": "Qwen/Qwen3.5-9B",
                "model_revision": "revision",
                "source_identity": {"mode": "test"},
            },
        },
        "predictor": (
            None
            if predictor_seed is None
            else {
                "seed": predictor_seed,
                "checkpoint_sha256": {
                    int(item["seed"]): str(item["checkpoint_sha256"])
                    for item in load_config()["upstream"]["j2f_predictors"]
                }[predictor_seed],
                "bundle_sha256": f"{predictor_seed + 1:064d}"[-64:],
            }
        ),
        "panel_sha256": "a" * 64,
        "panel_receipt_sha256": "c" * 64,
        "observed_input_artifact_identity": "b" * 64,
        "prompt_sha256": load_config()["language_interface"]["prompt_sha256"],
        "predictions_file": predictions_path.name,
        "predictions_sha256": sha256_file(predictions_path),
        **score_rule_predictions(predictions),
        "performance_gate": None,
    }
    report_path = cell / "report.json"
    write_json(report_path, report)
    return report_path


def test_summary_requires_full_3x3_grid_and_does_not_inflate_n(tmp_path: Path) -> None:
    reports: list[Path] = []
    j6_seeds = [2026080811, 2026080812, 2026080813]
    j2_seeds = [2026073101, 2026073102, 2026073103]
    for j6_seed in j6_seeds:
        reports.append(
            _write_report(tmp_path, "observed_support", j6_seed, None, "gold")
        )
        reports.append(_write_report(tmp_path, "observed_query", j6_seed, None, "gold"))
        for j2_seed in j2_seeds:
            reports.append(
                _write_report(
                    tmp_path, "teacher_forced_query", j6_seed, j2_seed, "gold"
                )
            )
            reports.append(
                _write_report(
                    tmp_path,
                    "open_loop_predicted_query",
                    j6_seed,
                    j2_seed,
                    "constant",
                )
            )
    diagnostics: list[Path] = []
    for j2_seed in j2_seeds:
        diagnostic_path = tmp_path / f"latent_{j2_seed}.json"
        diagnostic_rows_path = tmp_path / f"latent_{j2_seed}_rows.jsonl"
        diagnostic_rows = []
        for condition in (
            "open_loop_predicted_query",
            "teacher_forced_query",
        ):
            for row in _prediction_rows("gold"):
                gold = str(row["gold_rule_id"])
                diagnostic_rows.append(
                    {
                        "schema_version": 1,
                        "sample_id": row["sample_id"],
                        "root_id": row["root_id"],
                        "gold_rule_id": gold,
                        "condition": condition,
                        "predictor_seed": j2_seed,
                        "q1_mse": 0.125,
                        "q2_mse": 0.25,
                        "trajectory_squared_error_sum": 0.375,
                        "copy_squared_error_sum": 0.75,
                        "candidate_trajectory_mse": {
                            rule: (0.0 if rule == gold else 1.0) for rule in RULE_ORDER
                        },
                        "predicted_rule_id": gold,
                    }
                )
        write_jsonl(diagnostic_rows_path, diagnostic_rows)
        retrieval = score_rule_predictions(_prediction_rows("gold"))
        write_json(
            diagnostic_path,
            {
                "schema_version": 1,
                "protocol_id": load_config()["protocol_id"],
                "predictor_seed": j2_seed,
                "predictor_checkpoint_sha256": {
                    int(item["seed"]): str(item["checkpoint_sha256"])
                    for item in load_config()["upstream"]["j2f_predictors"]
                }[j2_seed],
                "prediction_bundle_sha256": f"{j2_seed + 1:064d}"[-64:],
                "panel_sha256": "a" * 64,
                "panel_receipt_sha256": "c" * 64,
                "observed_input_artifact_identity": "b" * 64,
                "rows_file": diagnostic_rows_path.name,
                "rows_sha256": sha256_file(diagnostic_rows_path),
                "conditions": {
                    condition: {
                        "q1_mse": 0.125,
                        "q2_mse": 0.25,
                        "trajectory_copy_normalized_r2": 0.5,
                        "nearest_trajectory_retrieval": retrieval,
                    }
                    for condition in (
                        "open_loop_predicted_query",
                        "teacher_forced_query",
                    )
                },
                "performance_gate": None,
            },
        )
        diagnostics.append(diagnostic_path)
    output = tmp_path / "summary.json"
    summary = summarize_evaluations(reports, diagnostics, output)
    assert summary["independent_units"] == 128
    assert summary["technical_cells_are_not_independent_units"] is True
    assert summary["conditions"]["observed_query"]["technical_report_count"] == 3
    assert (
        summary["conditions"]["open_loop_predicted_query"]["technical_report_count"]
        == 9
    )
    primary = summary["contrasts"]["primary_open_loop_minus_observed_query_edge"]
    assert primary["difference"] == -1.0
    with pytest.raises(ContractError, match="3x3"):
        summarize_evaluations(reports[:-1], diagnostics, tmp_path / "incomplete.json")

    # Diagnostic headline values are never trusted without recomputing their
    # bound per-sample rows.
    diagnostic_report = read_json(diagnostics[0])
    original_diagnostic_report = copy.deepcopy(diagnostic_report)
    diagnostic_report["conditions"]["open_loop_predicted_query"]["q1_mse"] = 999.0
    write_json(diagnostics[0], diagnostic_report)
    with pytest.raises(ContractError, match="does not match raw rows"):
        summarize_evaluations(reports, diagnostics, tmp_path / "wrong_diagnostic.json")
    write_json(diagnostics[0], original_diagnostic_report)

    # A summary must reject a raw cell whose condition/seed metadata disagrees
    # with its report, even if an attacker updates the file digest.
    tampered_report_path = reports[0]
    tampered_report = read_json(tampered_report_path)
    tampered_predictions_path = tampered_report_path.parent / str(
        tampered_report["predictions_file"]
    )
    original_rows = read_jsonl(tampered_predictions_path)
    wrong_cell_rows = copy.deepcopy(original_rows)
    wrong_cell_rows[0]["condition"] = "observed_query"
    write_jsonl(tampered_predictions_path, wrong_cell_rows)
    tampered_report["predictions_sha256"] = sha256_file(tampered_predictions_path)
    write_json(tampered_report_path, tampered_report)
    with pytest.raises(ContractError, match="raw prediction cell"):
        summarize_evaluations(reports, diagnostics, tmp_path / "wrong_cell.json")

    # Restore the cell metadata, then make one report use a different sample
    # panel. Root-only matching is insufficient for a paired conclusion.
    alien_rows = copy.deepcopy(original_rows)
    for row in alien_rows:
        row["sample_id"] = f"alien_{row['sample_id']}"
    write_jsonl(tampered_predictions_path, alien_rows)
    tampered_report["predictions_sha256"] = sha256_file(tampered_predictions_path)
    write_json(tampered_report_path, tampered_report)
    with pytest.raises(ContractError, match="sample panel|sample/root/gold"):
        summarize_evaluations(reports, diagnostics, tmp_path / "wrong_panel.json")


def test_prompt_is_byte_identical_to_j6_prompt() -> None:
    package = Path(__file__).resolve().parents[1]
    j6 = package.parent / "switchdoor_j6_direct_observed_latent_sft_v1"
    assert (package / "prompts" / "rule_inference.txt").read_bytes() == (
        j6 / "prompts" / "rule_inference.txt"
    ).read_bytes()


def test_package_does_not_define_training_or_performance_gate() -> None:
    package = Path(__file__).resolve().parents[1]
    assert len(read_jsonl(package / "examples" / "panel_excerpt.jsonl")) == 4
    python_files = list((package / "src").rglob("*.py"))
    assert not any(path.name == "training.py" for path in python_files)
    config = read_json(package / "config" / "experiment.json")
    assert config["evaluation"]["performance_gate"] is None
