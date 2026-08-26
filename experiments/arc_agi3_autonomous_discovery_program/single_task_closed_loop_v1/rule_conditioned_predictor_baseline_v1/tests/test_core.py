from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import fmean

import pytest

import switchdoor_predictor_baselines.contracts as contracts
from switchdoor_predictor_baselines import ContractError, load_config, replay_baselines
from switchdoor_predictor_baselines.contracts import (
    OUTPUT_FIELDS,
    file_sha256,
    validate_config,
)
from switchdoor_predictor_baselines.cli import main
from switchdoor_predictor_baselines.report import render_markdown


J2B_SEEDS = (2026072971, 2026072972, 2026072973)
J2H_REPAIR_SEEDS = (2026073101, 2026073102, 2026073103)
ROOTS = [f"root-{index:03d}" for index in range(128)]


def _sha(value: object) -> str:
    return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()


def _write(path: Path, value: dict[str, object]) -> Path:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _j2b_config() -> dict[str, object]:
    return {
        "schema_version": 1,
        "protocol_id": "switchdoor-j2b-four-move-counterfactual-v1",
        "conditions": ["query_only", "history"],
        "data": {"split": "confirmation", "root_count": 128, "moves_per_root": 4},
        "evaluation": {
            "primary_condition": "query_only",
            "strict_nearest_target_ties_are_invalid": True,
            "missing_rows_remain_in_denominator": True,
        },
    }


def _j2h_config() -> dict[str, object]:
    return {
        "schema_version": 1,
        "protocol_id": "switchdoor-j2h-unified-mediated-composition-v1",
        "data": {
            "splits": ["confirmation"],
            "root_counts": {"confirmation": 128},
            "trajectories_per_root": 8,
            "contrast_pairs_per_root": 4,
        },
        "evaluation": {
            "primary_unified_pipeline": "RR",
            "missing_rows_remain_in_denominator": True,
            "secondary_metrics": ["strict_pass_block_assignment_rate"],
            "controls": ["history_masked_at_step1"],
        },
    }


def _j2b_result(seed: int, root_values: list[float]) -> dict[str, object]:
    point = fmean(root_values)
    return {
        "schema_version": 1,
        "protocol_id": "switchdoor-j2b-four-move-counterfactual-v1",
        "split": "confirmation",
        "condition": "query_only",
        "condition_role": "primary",
        "history": False,
        "seed": seed,
        "root_count": 128,
        "action_quartet_count": 128,
        "no_j2b_training": True,
        "all_outputs_finite": True,
        "checkpoint_sha256": _sha(("j2b", seed)),
        "controls": {
            "collapsed": {
                "root_count": 128,
                "action_quartet_count": 128,
                "root_macro_centered_four_move_r2": 0.0,
                "strict_nearest_target_tie_invalid_count": 0,
                "strict_nearest_target_root_values": root_values,
                "strict_nearest_target_root_macro": point,
                "strict_nearest_target_accuracy": point,
            }
        },
    }


def _j2h_result(lineage: int, root_values: list[float]) -> dict[str, object]:
    repair_seed = J2H_REPAIR_SEEDS[lineage - 1]
    parent_seed = J2B_SEEDS[lineage - 1]
    record_key = (
        f"lineage_{lineage}__repair_{repair_seed}__parent_{parent_seed}__RR"
    )
    checkpoint = {
        "seed": repair_seed,
        "parent_j2a_seed": parent_seed,
        "sha256": _sha(("j2h", lineage)),
    }
    return {
        "schema_version": 1,
        "protocol_id": "switchdoor-j2h-unified-mediated-composition-v1",
        "split": "confirmation",
        "pipeline_code": "RR",
        "record_key": record_key,
        "lineage_index": lineage,
        "root_count": 128,
        "trajectory_count": 1024,
        "contrast_pair_count": 512,
        "unified_same_checkpoint": True,
        "full_controls_run": True,
        "primary_unified_repair_pipeline": True,
        "real_open_loop": {
            "step1_action": "interact",
            "step2_action": "assigned_move",
            "step2_current_input": "actual_step1_predicted_q1_tensor",
            "step2_history": False,
            "ground_truth_q1_enters_open_loop_step2": False,
        },
        "step1_role": "j2f_repair_history",
        "step2_role": "j2f_repair_checkpoint_history_masked",
        "step1_checkpoint": checkpoint,
        "step2_checkpoint": dict(checkpoint),
        "controls": {
            "history_masked_open_loop": {
                "metric": "second_step_increment_pass_block_contrast",
                "root_count": 128,
                "pair_count": 512,
                "root_order": ROOTS,
                "root_assignment_values": root_values,
                "strict_pass_block_assignment_rate": fmean(root_values),
            }
        },
    }


def _j2b_summary(records: list[dict[str, object]]) -> dict[str, object]:
    embedded: dict[str, object] = {}
    for seed, record in zip(J2B_SEEDS, records, strict=True):
        embedded[f"query_only__{seed}"] = record
        history = json.loads(json.dumps(record))
        history["condition"] = "history"
        history["condition_role"] = "secondary"
        history["history"] = True
        embedded[f"history__{seed}"] = history
    return {
        "schema_version": 1,
        "protocol_id": "switchdoor-j2b-four-move-counterfactual-v1",
        "split": "confirmation",
        "root_count": 128,
        "action_quartet_count": 128,
        "primary_condition": "query_only",
        "six_frozen_j2a_checkpoints_scored": True,
        "no_j2b_training": True,
        "j2b_parameter_updates": 0,
        "checkpoint_or_seed_selection": False,
        "performance_gate": None,
        "records": embedded,
    }


def _j2h_record_key(lineage: int, pipeline: str) -> str:
    return (
        f"lineage_{lineage}__repair_{J2H_REPAIR_SEEDS[lineage - 1]}"
        f"__parent_{J2B_SEEDS[lineage - 1]}__{pipeline}"
    )


def _j2h_summary(j2h_files: list[Path]) -> dict[str, object]:
    hashes: dict[str, str] = {}
    for lineage, rr_file in zip((1, 2, 3), j2h_files, strict=True):
        for pipeline in ("RR", "RP", "PR", "PP"):
            relative = (
                "results/evaluation/confirmation/"
                f"{_j2h_record_key(lineage, pipeline)}.json"
            )
            hashes[relative] = (
                file_sha256(rr_file) if pipeline == "RR" else _sha((lineage, pipeline))
            )
    return {
        "schema_version": 1,
        "protocol_id": "switchdoor-j2h-unified-mediated-composition-v1",
        "split": "confirmation",
        "root_count": 128,
        "record_count": 12,
        "pipeline_codes": ["RR", "RP", "PR", "PP"],
        "selection": {
            "best_pipeline_selected": False,
            "best_seed_selected": False,
            "confirmation_adaptation": False,
        },
        "root_order": ROOTS,
        "raw_record_sha256": hashes,
        "all_step1_history_true": True,
        "all_step2_history_false": True,
        "actual_predicted_q1_fed_to_step2": True,
        "teacher_forced_prediction_exact_within_shared_step2_checkpoint": True,
        "performance_gate": None,
    }


def _sources(
    tmp_path: Path,
    j2b_values: list[list[float]] | None = None,
    j2h_values: list[list[float]] | None = None,
) -> tuple[Path, Path, Path, Path, list[Path], list[Path]]:
    j2b_values = j2b_values or [[0.125] * 128 for _ in range(3)]
    j2h_values = j2h_values or [[0.375] * 128 for _ in range(3)]
    j2b_config = _write(tmp_path / "j2b_config.json", _j2b_config())
    j2h_config = _write(tmp_path / "j2h_config.json", _j2h_config())
    j2b_records = [
        _j2b_result(seed, values)
        for seed, values in zip(J2B_SEEDS, j2b_values, strict=True)
    ]
    j2b_files = [
        _write(tmp_path / f"j2b_{seed}.json", record)
        for seed, record in zip(J2B_SEEDS, j2b_records, strict=True)
    ]
    j2h_files = [
        _write(tmp_path / f"j2h_{lineage}.json", _j2h_result(lineage, values))
        for lineage, values in zip((1, 2, 3), j2h_values, strict=True)
    ]
    j2b_summary = _write(tmp_path / "j2b_summary.json", _j2b_summary(j2b_records))
    j2h_summary = _write(tmp_path / "j2h_summary.json", _j2h_summary(j2h_files))
    return (
        j2b_config,
        j2h_config,
        j2b_summary,
        j2h_summary,
        j2b_files,
        j2h_files,
    )


def _test_config(
    j2b_summary: Path,
    j2h_summary: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, object]:
    config = load_config()
    j2b_digest = file_sha256(j2b_summary)
    j2h_digest = file_sha256(j2h_summary)
    monkeypatch.setattr(contracts, "J2B_SUMMARY_SHA256", j2b_digest)
    monkeypatch.setattr(contracts, "J2H_SUMMARY_SHA256", j2h_digest)
    config["baselines"]["single_step"]["summary_sha256"] = j2b_digest
    config["baselines"]["two_step"]["summary_sha256"] = j2h_digest
    return config


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    **kwargs: object,
) -> dict[str, object]:
    (
        j2b_config,
        j2h_config,
        j2b_summary,
        j2h_summary,
        j2b_files,
        j2h_files,
    ) = _sources(tmp_path, **kwargs)
    config = _test_config(j2b_summary, j2h_summary, monkeypatch)
    return replay_baselines(
        j2b_config,
        j2h_config,
        j2b_summary,
        j2h_summary,
        j2b_files,
        j2h_files,
        config,
    )


def test_config_registers_exactly_two_results_and_no_old_field() -> None:
    config = load_config()
    validate_config(config)
    assert tuple(config["return"]["fields_in_order"]) == OUTPUT_FIELDS
    payload = json.dumps(config)
    assert '"baseline_accuracy"' not in payload
    assert "same_color" not in payload


def test_replay_uses_root_values_instead_of_hardcoded_expected_numbers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    single = [[0.25] * 128, [0.25] * 64 + [0.0] * 64, [0.0] * 128]
    two = [[0.25] * 128, [0.625] * 128, [1.0] * 128]
    result = _run(tmp_path, monkeypatch, j2b_values=single, j2h_values=two)
    assert result["single_step_baseline_accuracy"] == pytest.approx(0.125)
    assert result["two_step_baseline_accuracy"] == pytest.approx(0.625)
    assert render_markdown(result) == (
        "single_step_baseline_accuracy: 12.5000%\n"
        "two_step_baseline_accuracy: 62.5000%\n"
    )
    assert all(
        not line.startswith("baseline_accuracy:")
        for line in render_markdown(result).splitlines()
    )


def test_source_scalar_must_match_per_root_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    j2b_config, j2h_config, j2b_summary, j2h_summary, j2b_files, j2h_files = (
        _sources(tmp_path)
    )
    config = _test_config(j2b_summary, j2h_summary, monkeypatch)
    value = json.loads(j2b_files[0].read_text(encoding="utf-8"))
    value["controls"]["collapsed"]["strict_nearest_target_root_macro"] = 0.5
    _write(j2b_files[0], value)
    with pytest.raises(ContractError, match="does not match"):
        replay_baselines(
            j2b_config,
            j2h_config,
            j2b_summary,
            j2h_summary,
            j2b_files,
            j2h_files,
            config,
        )


def test_self_consistent_j2b_raw_edit_cannot_bypass_frozen_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    j2b_config, j2h_config, j2b_summary, j2h_summary, j2b_files, j2h_files = (
        _sources(tmp_path)
    )
    config = _test_config(j2b_summary, j2h_summary, monkeypatch)
    value = json.loads(j2b_files[0].read_text(encoding="utf-8"))
    control = value["controls"]["collapsed"]
    control["strict_nearest_target_root_values"] = [1.0] * 128
    control["strict_nearest_target_root_macro"] = 1.0
    control["strict_nearest_target_accuracy"] = 1.0
    _write(j2b_files[0], value)
    with pytest.raises(ContractError, match="frozen summary record"):
        replay_baselines(
            j2b_config,
            j2h_config,
            j2b_summary,
            j2h_summary,
            j2b_files,
            j2h_files,
            config,
        )


def test_self_consistent_j2h_raw_edit_cannot_bypass_frozen_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    j2b_config, j2h_config, j2b_summary, j2h_summary, j2b_files, j2h_files = (
        _sources(tmp_path)
    )
    config = _test_config(j2b_summary, j2h_summary, monkeypatch)
    value = json.loads(j2h_files[0].read_text(encoding="utf-8"))
    control = value["controls"]["history_masked_open_loop"]
    control["root_assignment_values"] = [1.0] * 128
    control["strict_pass_block_assignment_rate"] = 1.0
    _write(j2h_files[0], value)
    with pytest.raises(ContractError, match="does not match frozen summary lineage"):
        replay_baselines(
            j2b_config,
            j2h_config,
            j2b_summary,
            j2h_summary,
            j2b_files,
            j2h_files,
            config,
        )


def test_missing_or_duplicate_seed_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    j2b_config, j2h_config, j2b_summary, j2h_summary, j2b_files, j2h_files = (
        _sources(tmp_path)
    )
    config = _test_config(j2b_summary, j2h_summary, monkeypatch)
    with pytest.raises(ContractError, match="duplicate"):
        replay_baselines(
            j2b_config,
            j2h_config,
            j2b_summary,
            j2h_summary,
            [j2b_files[0], j2b_files[0], j2b_files[2]],
            j2h_files,
            config,
        )


def test_wrong_pipeline_cannot_enter_two_step_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    j2b_config, j2h_config, j2b_summary, j2h_summary, j2b_files, j2h_files = (
        _sources(tmp_path)
    )
    config = _test_config(j2b_summary, j2h_summary, monkeypatch)
    value = json.loads(j2h_files[0].read_text(encoding="utf-8"))
    value["pipeline_code"] = "PP"
    _write(j2h_files[0], value)
    with pytest.raises(ContractError, match="pipeline_code"):
        replay_baselines(
            j2b_config,
            j2h_config,
            j2b_summary,
            j2h_summary,
            j2b_files,
            j2h_files,
            config,
        )


def test_j2h_root_order_must_match_across_lineages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    j2b_config, j2h_config, j2b_summary, j2h_summary, j2b_files, j2h_files = (
        _sources(tmp_path)
    )
    config = _test_config(j2b_summary, j2h_summary, monkeypatch)
    value = json.loads(j2h_files[1].read_text(encoding="utf-8"))
    value["controls"]["history_masked_open_loop"]["root_order"] = list(reversed(ROOTS))
    _write(j2h_files[1], value)
    with pytest.raises(ContractError, match="root order differs"):
        replay_baselines(
            j2b_config,
            j2h_config,
            j2b_summary,
            j2h_summary,
            j2b_files,
            j2h_files,
            config,
        )


def test_source_configs_are_part_of_the_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    j2b_config, j2h_config, j2b_summary, j2h_summary, j2b_files, j2h_files = (
        _sources(tmp_path)
    )
    config = _test_config(j2b_summary, j2h_summary, monkeypatch)
    value = json.loads(j2b_config.read_text(encoding="utf-8"))
    value["evaluation"]["strict_nearest_target_ties_are_invalid"] = False
    _write(j2b_config, value)
    with pytest.raises(ContractError, match="ties_are_invalid"):
        replay_baselines(
            j2b_config,
            j2h_config,
            j2b_summary,
            j2h_summary,
            j2b_files,
            j2h_files,
            config,
        )


def test_report_has_exactly_two_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run(tmp_path, monkeypatch)
    assert render_markdown(result) == (
        "single_step_baseline_accuracy: 12.5000%\n"
        "two_step_baseline_accuracy: 37.5000%\n"
    )
    assert len(render_markdown(result).splitlines()) == 2


def test_failed_cli_run_removes_explicit_stale_outputs(tmp_path: Path) -> None:
    result_json = tmp_path / "stale.json"
    output = tmp_path / "stale.md"
    result_json.write_text("old receipt\n", encoding="utf-8")
    output.write_text("old result\n", encoding="utf-8")
    missing = tmp_path / "missing.json"
    argv = [
        "replay",
        "--j2b-config", str(missing),
        "--j2h-config", str(missing),
        "--j2b-summary", str(missing),
        "--j2h-summary", str(missing),
        "--j2b-result", str(missing),
        "--j2h-result", str(missing),
        "--result-json", str(result_json),
        "--output", str(output),
    ]
    with pytest.raises(SystemExit, match="CONTRACT_INVALID"):
        main(argv)
    assert not result_json.exists()
    assert not output.exists()


def test_cli_refuses_output_that_overlaps_source(tmp_path: Path) -> None:
    source = _write(tmp_path / "source.json", {"preserve": True})
    argv = [
        "replay",
        "--j2b-config", str(source),
        "--j2h-config", str(tmp_path / "j2h.json"),
        "--j2b-summary", str(tmp_path / "j2b-summary.json"),
        "--j2h-summary", str(tmp_path / "j2h-summary.json"),
        "--j2b-result", str(tmp_path / "j2b-result.json"),
        "--j2h-result", str(tmp_path / "j2h-result.json"),
        "--result-json", str(tmp_path / "receipt.json"),
        "--output", str(source),
    ]
    with pytest.raises(SystemExit, match="overlaps a source input"):
        main(argv)
    assert json.loads(source.read_text(encoding="utf-8")) == {"preserve": True}
