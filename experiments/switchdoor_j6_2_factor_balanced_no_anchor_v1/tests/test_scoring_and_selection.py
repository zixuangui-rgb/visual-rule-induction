from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from j62_factor_balanced.common import (
    ContractError,
    projector_contract_identity,
    sha256_file,
    sha256_json,
    write_json,
)
from j62_factor_balanced.config import load_config
from j62_factor_balanced.evaluation import (
    aggregate_seed_report_files,
    evaluate_state_examples,
)
from j62_factor_balanced.scoring import (
    aggregate_seed_rule_reports,
    canonical_state_candidates,
    score_rule_predictions,
    score_state_predictions,
    select_rule_candidate,
    select_state_candidate,
)
from j62_factor_balanced.selection import (
    select_development,
    summarize_registered_dev_contrasts,
    validate_frozen_selection,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "experiment.json"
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


def test_candidate_ties_and_root_edge_scoring() -> None:
    predicted, normalized = select_rule_candidate([0.0, 0.0, 0.0, 0.0])
    assert predicted == "C0"
    assert set(normalized) == set(RULES)
    report = score_rule_predictions(
        _rule_rows("r0", RULES) + _rule_rows("r1", ("C0", "C1", "C2", "C2"))
    )
    assert report["roots"] == 2
    assert report["root_macro_full_rule_exact"] == pytest.approx(0.875)
    assert report["root_macro_single_factor_edge_exact"] == pytest.approx(0.75)
    with pytest.raises(ContractError):
        score_rule_predictions(_rule_rows("r0", RULES)[:-1])


def test_state_candidates_and_three_field_root_scoring() -> None:
    candidates = canonical_state_candidates()
    assert len(candidates) == 12
    predicted, normalized = select_state_candidate([0.0] * 12)
    assert predicted == {
        "agent_on_switch": "none",
        "red_door": "closed",
        "blue_door": "closed",
    }
    assert len(normalized) == 12
    rows = [
        {
            "frame_id": "same-frame",
            "root_id": root,
            "gold_state": predicted,
            "predicted_state": predicted,
        }
        for root in ("r0", "r1")
    ]
    report = score_state_predictions(rows)
    assert report["roots"] == 2
    assert report["root_macro_full_three_field_state_exact"] == 1.0


def test_state_evaluation_uses_expanded_root_frame_unit_and_registered_weights() -> None:
    config = load_config(CONFIG)
    expected = {
        "agent_on_switch": "none",
        "red_door": "closed",
        "blue_door": "closed",
    }

    class Example:
        frame_id = "frame0"
        root_id = "root0"
        state_target = expected

        @staticmethod
        def prefix_sample() -> object:
            return object()

    class Model:
        weights = None

        def score_candidates(self, _sample, candidates, *, field_weights):
            self.weights = dict(field_weights)
            return [0.0] * len(candidates)

    model = Model()
    report = evaluate_state_examples(
        model=model,
        examples=[Example()],
        config=config,
        split="dev",
        arm="state_prealigned_projector_only",
        training_metadata={"seed": 1, "epochs": 3},
        input_artifact_identity="a" * 64,
    )
    assert report["roots"] == 1
    assert report["root_macro_full_three_field_state_exact"] == 1.0
    assert model.weights == config["training"]["stage_a_state_prealignment"][
        "loss"
    ]["field_weights"]


def _dev_report(arm: str, epoch: int, edge: float, full: float) -> dict:
    config = load_config(CONFIG)
    arm_config = config["training"]["development_arms"][arm]
    prealigned = bool(arm_config["state_prealignment"])
    stage_a_receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "stage": "a",
        "arm": "state_prealigned_projector_only",
        "recipe": "projector_only",
        "state_prealignment": True,
        "seed": config["training"]["selection_seed"],
        "epochs": config["training"]["stage_a_state_prealignment"]["epochs"],
        "splits": ["train"],
        "input_artifact_identity": "a" * 64,
        "projector_contract_identity": projector_contract_identity(config),
        "raw_projector_initialization_sha256": "d" * 64,
        "checkpoint_projector_sha256": "c" * 64,
        "weight_artifact_identity": "1" * 64,
        "full_checkpoint_identity": "2" * 64,
        "checkpoint_contract_sha256": "3" * 64,
    }
    return {
        "protocol_id": config["protocol_id"],
        "split": "dev",
        "condition": "normal",
        "arm": arm,
        "recipe": arm_config["recipe"],
        "state_prealignment": prealigned,
        "training_seed": config["training"]["selection_seed"],
        "training_epoch": epoch,
        "trajectory_run_id": f"trajectory-{arm}",
        "predecessor_projector_sha256": ("c" if prealigned else "d") * 64,
        "raw_projector_initialization_sha256": "d" * 64,
        "stage_b_data_order_sha256": "e" * 64,
        "checkpoint_contract_sha256": "f" * 64,
        "stage_a_predecessor_receipt": stage_a_receipt if prealigned else None,
        "trainable_parameter_count": (
            20 if arm_config["recipe"] == "projector_plus_lora" else 10
        ),
        "root_macro_single_factor_edge_exact": edge,
        "root_macro_full_rule_exact": full,
        "input_artifact_identity": "a" * 64,
        "roots": 256,
        "samples": 1024,
        "root_values": {
            f"root_{index:03d}": {
                "edge_exact": edge,
                "mapping_edge_exact": edge,
                "response_edge_exact": edge,
                "full_rule_exact": full,
            }
            for index in range(256)
        },
        "performance_gate": None,
    }


def _development_grid(edge_by_arm: dict[str, float] | None = None) -> list[dict]:
    config = load_config(CONFIG)
    edges = edge_by_arm or {arm: 0.8 for arm in config["training"]["development_arms"]}
    return [
        _dev_report(arm, epoch, edges[arm], edges[arm])
        for arm in config["training"]["development_arms"]
        for epoch in (1, 3, 5)
    ]


def _selection_with_receipts(config: dict) -> dict:
    reports = _development_grid()
    selection = select_development(reports, config=config)
    selection["report_receipts"] = [
        {
            "path": f"dev_{index}.json",
            "sha256": f"{index + 1:064x}",
            "arm": report["arm"],
            "epoch": report["training_epoch"],
        }
        for index, report in enumerate(reports)
    ]
    return selection


def test_selection_uses_complete_four_by_three_grid_and_registered_ties() -> None:
    config = load_config(CONFIG)
    selection = select_development(_development_grid(), config=config)
    assert len(selection["eligible_candidates"]) == 12
    assert selection["selected"]["arm"] == "direct_projector_only"
    assert selection["selected"]["epoch"] == 1
    assert selection["performance_gate"] is None


def test_selection_rejects_controls_unpaired_roots_and_pair_mismatch() -> None:
    config = load_config(CONFIG)
    reports = _development_grid()
    reports[0]["condition"] = "history_masked"
    with pytest.raises(ContractError):
        select_development(reports, config=config)
    reports[0]["condition"] = "normal"
    values = reports[-1]["root_values"]
    values["different_root"] = values.pop("root_255")
    with pytest.raises(ContractError):
        select_development(reports, config=config)
    values["root_255"] = values.pop("different_root")
    reports[-1]["predecessor_projector_sha256"] = "d" * 64
    with pytest.raises(ContractError):
        select_development(reports, config=config)
    reports = _development_grid()
    reports[-1]["raw_projector_initialization_sha256"] = "f" * 64
    with pytest.raises(ContractError):
        select_development(reports, config=config)
    reports = _development_grid()
    reports[-1]["stage_b_data_order_sha256"] = "f" * 64
    with pytest.raises(ContractError):
        select_development(reports, config=config)


def test_selection_rejects_raw_and_stage_a_lineage_attacks() -> None:
    config = load_config(CONFIG)
    reports = _development_grid()
    reports[0]["predecessor_projector_sha256"] = "b" * 64
    with pytest.raises(ContractError, match="direct arm"):
        select_development(reports, config=config)

    reports = _development_grid()
    reports[-1]["stage_a_predecessor_receipt"] = dict(
        reports[-1]["stage_a_predecessor_receipt"]
    )
    reports[-1]["stage_a_predecessor_receipt"]["full_checkpoint_identity"] = (
        "4" * 64
    )
    with pytest.raises(ContractError, match="Stage-A receipt"):
        select_development(reports, config=config)

    selection = _selection_with_receipts(config)
    selection["report_receipts"][0]["epoch"] = 5
    with pytest.raises(ContractError, match="one-to-one"):
        validate_frozen_selection(selection, config)


def test_factorial_contrasts_are_paired_inside_root() -> None:
    config = deepcopy(load_config(CONFIG))
    config["evaluation"]["paired_root_bootstrap_resamples"] = 20
    reports = _development_grid(
        {
            "direct_projector_only": 0.4,
            "direct_projector_plus_lora": 0.5,
            "state_prealigned_projector_only": 0.6,
            "state_prealigned_projector_plus_lora": 0.8,
        }
    )
    selection = select_development(reports, config=config)
    selection["report_receipts"] = [
        {
            "path": f"dev_{index}.json",
            "sha256": f"{index + 1:064x}",
            "arm": report["arm"],
            "epoch": report["training_epoch"],
        }
        for index, report in enumerate(reports)
    ]
    epoch = selection["diagnostic_epoch"]
    by_arm = {
        report["arm"]: report
        for report in reports
        if report["training_epoch"] == epoch
    }
    contrasts = summarize_registered_dev_contrasts(
        by_arm, config=config, selection=selection
    )["contrasts"]
    assert contrasts[
        "state_prealignment_process_main_effect_averaged_over_recipe"
    ]["estimate"] == pytest.approx(0.25)
    assert contrasts[
        "lora_main_effect_averaged_over_prealignment"
    ]["estimate"] == pytest.approx(0.15)
    assert contrasts["state_prealignment_by_lora_interaction"][
        "estimate"
    ] == pytest.approx(0.1)


def test_seed_aggregation_is_inside_root_and_keeps_strata() -> None:
    rows = []
    for stratum in ("iid", "layout_ood", "action_ood", "combined_ood"):
        rows.extend(_rule_rows(f"root_{stratum}", RULES, stratum=stratum))
    reports = []
    for seed in (1, 2, 3):
        report = score_rule_predictions(rows)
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


def test_formal_seed_aggregation_is_bound_to_selection(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    config = deepcopy(load_config(CONFIG))
    config["evaluation"]["paired_root_bootstrap_resamples"] = 20
    strata = tuple(config["data"]["confirmation_strata"])
    rows = []
    for index in range(512):
        rows.extend(
            _rule_rows(
                f"root_{index:03d}",
                RULES,
                stratum=strata[index // 128],
            )
        )
    selection = _selection_with_receipts(config)
    selection_path = tmp_path / "selection.json"
    write_json(selection_path, selection)
    seeds = config["training"]["final_training"]["training_seeds"]
    bundle = {
        "schema_version": 1,
        "bundle_type": "j62_final_checkpoint_bundle_v1",
        "protocol_id": config["protocol_id"],
        "config_sha256": sha256_json(config),
        "selection_sha256": sha256_file(selection_path),
        "input_artifact_identity": selection["input_artifact_identity"],
        "selected": selection["selected"],
        "registered_seeds": sorted(seeds),
        "checkpoints": [
            {
                "seed": seed,
                "weight_artifact_identity": f"{seed:064x}",
                "full_checkpoint_identity": f"{seed + 100:064x}",
                "checkpoint_contract_sha256": f"{seed + 200:064x}",
            }
            for seed in sorted(seeds)
        ],
        "performance_gate": None,
    }
    bundle_path = tmp_path / "final_bundle.json"
    write_json(bundle_path, bundle)
    bundle_sha256 = sha256_file(bundle_path)
    report_paths = []
    for seed in seeds:
        report = score_rule_predictions(rows)
        report.update(
            {
                "protocol_id": config["protocol_id"],
                "split": "confirmation",
                "condition": "normal",
                "arm": selection["selected"]["arm"],
                "recipe": selection["selected"]["recipe"],
                "state_prealignment": selection["selected"]["state_prealignment"],
                "training_seed": seed,
                "training_epoch": selection["selected"]["epoch"],
                "input_artifact_identity": "a" * 64,
                "checkpoint_artifact_identity": f"{seed:064x}",
                "checkpoint_contract_sha256": f"{seed + 200:064x}",
                "final_bundle_sha256": bundle_sha256,
                "performance_gate": None,
            }
        )
        path = tmp_path / f"report_{seed}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        report_paths.append(path)
    result = aggregate_seed_report_files(
        report_paths,
        config=config,
        selection_path=selection_path,
        final_bundle_path=bundle_path,
    )
    assert result["roots"] == 512
    assert result["final_bundle_sha256"] == bundle_sha256
    mismatched_bundle = json.loads(report_paths[0].read_text(encoding="utf-8"))
    mismatched_bundle["final_bundle_sha256"] = "e" * 64
    report_paths[0].write_text(json.dumps(mismatched_bundle), encoding="utf-8")
    with pytest.raises(ContractError):
        aggregate_seed_report_files(
            report_paths,
            config=config,
            selection_path=selection_path,
            final_bundle_path=bundle_path,
        )
    mismatched_bundle["final_bundle_sha256"] = bundle_sha256
    report_paths[0].write_text(json.dumps(mismatched_bundle), encoding="utf-8")
    wrong_checkpoint = json.loads(report_paths[0].read_text(encoding="utf-8"))
    wrong_checkpoint["checkpoint_artifact_identity"] = "9" * 64
    report_paths[0].write_text(json.dumps(wrong_checkpoint), encoding="utf-8")
    with pytest.raises(ContractError):
        aggregate_seed_report_files(
            report_paths,
            config=config,
            selection_path=selection_path,
            final_bundle_path=bundle_path,
        )
    wrong_checkpoint["checkpoint_artifact_identity"] = f"{seeds[0]:064x}"
    report_paths[0].write_text(json.dumps(wrong_checkpoint), encoding="utf-8")
    tampered = json.loads(report_paths[0].read_text(encoding="utf-8"))
    tampered["condition"] = "history_masked"
    report_paths[0].write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ContractError):
        aggregate_seed_report_files(
            report_paths,
            config=config,
            selection_path=selection_path,
            final_bundle_path=bundle_path,
        )
