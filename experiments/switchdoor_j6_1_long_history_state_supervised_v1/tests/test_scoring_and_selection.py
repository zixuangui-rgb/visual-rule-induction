from __future__ import annotations

import json
from pathlib import Path

import pytest

from j61_long_history.common import ContractError
from j61_long_history.config import load_config
from j61_long_history.evaluation import aggregate_seed_report_files
from j61_long_history.scoring import (
    aggregate_seed_rule_reports,
    score_rule_predictions,
    score_state_predictions,
    select_rule_candidate,
)
from j61_long_history.selection import select_development

ROOT = Path(__file__).resolve().parents[1]
RULES = ("C0", "C1", "C2", "C3")


def _rule_rows(root: str, predictions: tuple[str, ...], *, stratum: str = "iid"):
    return [
        {
            "sample_id": f"{root}_{gold}",
            "root_id": root,
            "stratum": stratum,
            "gold_rule_id": gold,
            "predicted_rule_id": predicted,
        }
        for gold, predicted in zip(RULES, predictions, strict=True)
    ]


def test_candidate_tie_break_and_root_edge_scoring() -> None:
    predicted, normalized = select_rule_candidate([0.0, 0.0, 0.0, 0.0])
    assert predicted == "C0"
    assert set(normalized) == set(RULES)
    rows = _rule_rows("r0", RULES) + _rule_rows(
        "r1", ("C0", "C1", "C2", "C2")
    )
    report = score_rule_predictions(rows)
    assert report["roots"] == 2
    assert report["root_macro_full_rule_exact"] == pytest.approx(0.875)
    assert report["root_macro_single_factor_edge_exact"] == pytest.approx(0.75)
    assert report["root_strata"] == {"r0": "iid", "r1": "iid"}
    with pytest.raises(ContractError):
        score_rule_predictions(rows[:-1])


def test_state_scoring_accepts_sorted_nested_json_and_shared_frame_across_roots() -> None:
    state = {
        "agent_position": 1,
        "red_switch_position": 2,
        "blue_switch_position": 3,
        "red_door_position": 4,
        "red_door_state": 0,
        "blue_door_position": 5,
        "blue_door_state": 1,
    }
    sorted_state = json.loads(json.dumps(state, sort_keys=True))
    rows = [
        {
            "frame_id": "same-content",
            "root_id": root,
            "gold_state": sorted_state,
            "predicted_state": sorted_state,
        }
        for root in ("r0", "r1")
    ]
    report = score_state_predictions(rows)
    assert report["roots"] == 2
    assert report["root_macro_full_seven_field_state_exact"] == 1.0


def _dev_report(arm: str, epoch: int, edge: float, full: float) -> dict:
    recipe = (
        "projector_plus_lora"
        if arm == "full_projector_plus_lora"
        else "projector_only"
    )
    return {
        "protocol_id": "switchdoor-j6-1-long-history-state-supervised-v1",
        "split": "dev",
        "condition": "full_history",
        "arm": arm,
        "recipe": recipe,
        "training_seed": 2026081021,
        "training_epoch": epoch,
        "trajectory_run_id": f"trajectory-{arm}",
        "predecessor_projector_sha256": "b" * 64,
        "predecessor_state_head_sha256": "c" * 64,
        "trainable_parameter_count": 20 if recipe.endswith("lora") else 10,
        "root_macro_single_factor_edge_exact": edge,
        "root_macro_full_rule_exact": full,
        "input_artifact_identity": "a" * 64,
        "roots": 128,
        "samples": 512,
        "root_values": {
            f"root_{index:03d}": {
                "edge_exact": edge,
                "mapping_edge_exact": edge,
                "response_edge_exact": edge,
                "full_rule_exact": full,
            }
            for index in range(128)
        },
        "performance_gate": None,
    }


def test_selection_prefers_fewer_parameters_on_tie() -> None:
    config = load_config(ROOT / "config" / "experiment.json")
    reports = []
    for epoch in (1, 2, 3, 4):
        reports.append(_dev_report("full_projector_only", epoch, 0.8, 0.8))
        reports.append(_dev_report("full_projector_plus_lora", epoch, 0.8, 0.8))
    selection = select_development(reports, config=config)
    assert selection["selected"]["arm"] == "full_projector_only"
    assert selection["selected"]["epoch"] == 1
    assert "four_token_projector_only" in selection[
        "noneligible_arms_ignored_for_selection"
    ]
    assert selection["performance_gate"] is None


def test_selection_rejects_diagnostic_condition_and_unpaired_roots() -> None:
    config = load_config(ROOT / "config" / "experiment.json")
    reports = [
        _dev_report(arm, epoch, 0.8, 0.8)
        for epoch in (1, 2, 3, 4)
        for arm in ("full_projector_only", "full_projector_plus_lora")
    ]
    reports[0]["condition"] = "history_masked"
    with pytest.raises(ContractError):
        select_development(reports, config=config)
    reports[0]["condition"] = "full_history"
    values = reports[-1]["root_values"]
    values["different_root"] = values.pop("root_127")
    with pytest.raises(ContractError):
        select_development(reports, config=config)
    values["root_127"] = values.pop("different_root")
    reports[-1]["root_macro_single_factor_edge_exact"] = float("nan")
    with pytest.raises(ContractError):
        select_development(reports, config=config)


def test_seed_aggregation_is_inside_root_and_keeps_strata() -> None:
    base_rows = []
    for stratum in ("iid", "layout_ood", "action_ood", "combined_ood"):
        base_rows.extend(_rule_rows(f"root_{stratum}", RULES, stratum=stratum))
    reports = []
    for seed in (1, 2, 3):
        report = score_rule_predictions(base_rows)
        report["training_seed"] = seed
        reports.append(report)
    aggregate = aggregate_seed_rule_reports(
        reports, bootstrap_resamples=20, bootstrap_seed=7
    )
    assert aggregate["roots"] == 4
    assert set(aggregate["by_stratum"]) == {
        "iid",
        "layout_ood",
        "action_ood",
        "combined_ood",
    }
    assert aggregate["root_macro_single_factor_edge_exact"] == 1.0
    assert aggregate["edge_bootstrap_ci95"]["estimate"] == 1.0


def test_formal_seed_aggregation_is_bound_to_selection(tmp_path: Path) -> None:
    config = load_config(ROOT / "config" / "experiment.json")
    rows = []
    strata = tuple(config["data"]["confirmation_strata"])
    for index in range(256):
        rows.extend(
            _rule_rows(
                f"root_{index:03d}",
                RULES,
                stratum=strata[index // 64],
            )
        )
    report_paths = []
    for seed in config["training"]["final_training"]["training_seeds"]:
        report = score_rule_predictions(rows)
        report.update(
            {
                "protocol_id": config["protocol_id"],
                "split": "confirmation",
                "condition": "full_history",
                "arm": "full_projector_only",
                "recipe": "projector_only",
                "training_seed": seed,
                "training_epoch": 1,
                "input_artifact_identity": "a" * 64,
                "checkpoint_artifact_identity": f"{seed:064x}",
                "performance_gate": None,
            }
        )
        path = tmp_path / f"report_{seed}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        report_paths.append(path)
    selection = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "selection_seed": config["training"]["selection_seed"],
        "selection_rule": config["training"]["selection_rule"],
        "eligible_arms": ["full_projector_only", "full_projector_plus_lora"],
        "eligible_candidates": [
            {
                "arm": arm,
                "recipe": (
                    "projector_plus_lora"
                    if arm == "full_projector_plus_lora"
                    else "projector_only"
                ),
                "epoch": epoch,
                "root_macro_single_factor_edge_exact": 1.0,
                "root_macro_full_rule_exact": 1.0,
                "trainable_parameter_count": (
                    20 if arm == "full_projector_plus_lora" else 10
                ),
            }
            for arm in ("full_projector_only", "full_projector_plus_lora")
            for epoch in (1, 2, 3, 4)
        ],
        "input_artifact_identity": "a" * 64,
        "diagnostic_epoch": 1,
        "selected": {
            "arm": "full_projector_only",
            "recipe": "projector_only",
            "epoch": 1,
            "root_macro_single_factor_edge_exact": 1.0,
            "root_macro_full_rule_exact": 1.0,
            "trainable_parameter_count": 10,
        },
        "report_receipts": [
            {"path": f"report_{index}.json", "sha256": f"{index + 1:064x}"}
            for index in range(8)
        ],
        "performance_gate": None,
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    result = aggregate_seed_report_files(
        report_paths,
        config=config,
        selection_path=selection_path,
    )
    assert result["roots"] == 256
    tampered = json.loads(report_paths[0].read_text(encoding="utf-8"))
    tampered["condition"] = "history_masked"
    report_paths[0].write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ContractError):
        aggregate_seed_report_files(
            report_paths,
            config=config,
            selection_path=selection_path,
        )
