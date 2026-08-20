from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from switchdoor_r1_diag.config import MILESTONES
from switchdoor_r1_diag.contracts import DiagnosticContractError, sha256_file, write_json
from switchdoor_r1_diag.evaluation import (
    _canonical_panel_symbolic_grid,
    _write_run_evidence,
    validate_evaluation_artifacts,
)
from switchdoor_r1_diag.scoring import (
    aggregate_diagnostic_runs,
    attach_milestone_trajectory,
    score_fixed_checkpoint,
    select_result_state,
)
from switchdoor_r1_diag.training import COMPLETE, DiagnosticRun

RUN = DiagnosticRun(16, 2026073101, 2026082031)


def _strict(*, response_pass: bool = True) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for factor in ("mapping", "response"):
        for direction in ("forward", "reverse"):
            passed = factor == "mapping" or response_pass
            rows.append(
                {
                    "root_id": "root-0",
                    "stratum_id": "stratum-0",
                    "context_id": f"{factor}-context",
                    "factor": factor,
                    "pair_id": f"root-0|{factor}|C0-C1",
                    "direction": direction,
                    "status": "ok",
                    "distance_target": 0.0 if passed else 2.0,
                    "distance_counterfactual": 2.0 if passed else 0.0,
                }
            )
    return rows


def _neutral_pairs() -> list[dict[str, object]]:
    return [
        {
            "root_id": "root-0",
            "context_id": "neutral-0",
            "factor": factor,
            "pair_id": f"root-0|neutral-0|{factor}|C0-C1",
            "status": "ok",
            "raw_float32_mse": 0.0,
        }
        for factor in ("mapping", "response")
    ]


def _neutral_base() -> list[dict[str, object]]:
    return [
        {
            "root_id": "root-0",
            "context_id": "neutral-0",
            "row_id": "root-0|neutral-0|C0",
            "rule_id": "C0",
            "status": "ok",
            "rule_error": 0.0,
            "null_error": 0.0,
        }
    ]


def _score(*, response_pass: bool = True, effect: dict[str, object] | None = None):
    return score_fixed_checkpoint(
        run=RUN,
        training_status=COMPLETE,
        strict_direction_rows=_strict(response_pass=response_pass),
        neutral_pair_rows=_neutral_pairs(),
        neutral_base_rows=_neutral_base(),
        parent_tau=0.1,
        effect_readout=effect,
    )


def _collision_report(contradictions: int = 0) -> dict[str, object]:
    return {
        "audit": "complete_train_real_tensor_exact_public_input_collision",
        "source_split": "train",
        "root_count": 4096,
        "rows_per_root": 32,
        "observations": 4096 * 32 * 3,
        "contradictory_collision_groups": contradictions,
        "hard_gate": {"pass": contradictions == 0},
    }


def test_mapping_fit_cannot_hide_response_failure() -> None:
    result = _score(response_pass=False)

    assert result["factor_profile"]["mapping"]["factor_fit"] is True
    assert result["factor_profile"]["response"]["factor_fit"] is False
    assert result["run_pass"] is False


def test_decoder_failure_does_not_enter_latent_pass() -> None:
    unavailable = _score(effect={"status": "unavailable"})
    all_wrong = _score(
        effect={
            "status": "complete",
            "registered_direction_count": 4,
            "decoded_ok_count": 4,
            "decoded_correct_count": 0,
            "accuracy_over_all_registered_directions": 0.0,
        }
    )

    assert unavailable["run_pass"] is True
    assert all_wrong["run_pass"] is True
    assert all_wrong["effect_readout"]["enters_run_pass"] is False


def test_missing_registered_run_is_invalid() -> None:
    result = aggregate_diagnostic_runs(
        [_score()],
        exact_collision_report=_collision_report(),
    )

    assert result["valid"] is False
    assert result["result_state"] == "invalid"
    assert len(result["missing_run_ids"]) == 29


def test_state_priority_places_collision_before_training_failure() -> None:
    assert (
        select_result_state(
            valid=True,
            contradictory_collision_count=1,
            algorithmic_failure_count=30,
            robust_16=True,
            robust_32=True,
            any_run_pass=True,
            any_factor_fit=True,
        )
        == "exact_public_input_target_collision"
    )


def test_state_priority_places_invalid_before_collision() -> None:
    assert (
        select_result_state(
            valid=False,
            contradictory_collision_count=1,
            algorithmic_failure_count=1,
            robust_16=True,
            robust_32=True,
            any_run_pass=True,
            any_factor_fit=True,
        )
        == "invalid"
    )


def _trajectory(run: DiagnosticRun) -> dict[str, object]:
    strict: list[dict[str, object]] = []
    neutral_pairs: list[dict[str, object]] = []
    neutral_bases: list[dict[str, object]] = []
    for root_index in range(run.panel_size):
        root_id = f"root-{root_index}"
        stratum_id = f"stratum-{root_index}"
        for factor in ("mapping", "response"):
            for pair_index in range(4):
                context_id = f"{factor}-context-{pair_index // 2}"
                left_rule_id = f"C{2 * (pair_index % 2)}"
                right_rule_id = f"C{2 * (pair_index % 2) + 1}"
                for direction, rule_id, counterfactual_rule_id in (
                    ("forward", left_rule_id, right_rule_id),
                    ("reverse", right_rule_id, left_rule_id),
                ):
                    strict.append(
                        {
                            "root_id": root_id,
                            "stratum_id": stratum_id,
                            "context_id": context_id,
                            "row_id": f"{root_id}|{context_id}|{rule_id}",
                            "factor": factor,
                            "pair_id": f"{root_id}|{factor}|pair-{pair_index}",
                            "direction": direction,
                            "rule_id": rule_id,
                            "counterfactual_rule_id": counterfactual_rule_id,
                            "status": "ok",
                            "distance_target": 0.0,
                            "distance_counterfactual": 2.0,
                        }
                    )
        for context_index in range(4):
            for factor in ("mapping", "response"):
                for pair_index in range(2):
                    neutral_pairs.append(
                        {
                            "root_id": root_id,
                            "stratum_id": stratum_id,
                            "context_id": f"neutral-{context_index}",
                            "factor": factor,
                            "pair_id": (
                                f"{root_id}|neutral-{context_index}|{factor}|pair-{pair_index}"
                            ),
                            "left_rule_id": f"C{2 * pair_index}",
                            "right_rule_id": f"C{2 * pair_index + 1}",
                            "status": "ok",
                            "raw_float32_mse": 0.0,
                        }
                    )
            for rule_index in range(4):
                neutral_bases.append(
                    {
                        "root_id": root_id,
                        "stratum_id": stratum_id,
                        "context_id": f"neutral-{context_index}",
                        "row_id": f"{root_id}|neutral-{context_index}|C{rule_index}",
                        "rule_id": f"C{rule_index}",
                        "status": "ok",
                        "rule_error": 0.0,
                        "null_error": 0.0,
                    }
                )
    milestones: list[dict[str, object]] = []
    for update in MILESTONES:
        score = score_fixed_checkpoint(
            run=run,
            training_status=COMPLETE,
            strict_direction_rows=strict,
            neutral_pair_rows=neutral_pairs,
            neutral_base_rows=neutral_bases,
            parent_tau=0.1,
            update=update,
            decision_checkpoint=update == 2048,
        )
        score["strict_direction_rows"] = strict
        milestones.append(score)
    result = attach_milestone_trajectory(milestones[-1], milestones)
    result["milestone_summaries"] = milestones
    result["milestone_evaluation_status"] = "complete"
    checkpoint_sha256 = hashlib.sha256(run.run_id.encode("utf-8")).hexdigest()
    result["checkpoint_sha256"] = checkpoint_sha256
    result["training_receipt"] = {
        "status": COMPLETE,
        "completed_updates": 2048,
        "failure_reason": None,
        "failure_update": None,
        "initial_adapter_state_sha256": "e" * 64,
        "final_adapter_state_sha256": "f" * 64,
        "milestone_adapter_state_sha256": {str(update): "f" * 64 for update in MILESTONES},
        "gradient_trace": [],
        "milestone_objectives": [],
    }
    return result


def _artifact_report(tmp_path) -> dict[str, object]:
    summaries: list[dict[str, object]] = []
    artifacts: dict[str, object] = {}
    for size in (16, 32):
        for lineage in (2026073101, 2026073102, 2026073103):
            for seed in (2026082031, 2026082032, 2026082033, 2026082034, 2026082035):
                run = DiagnosticRun(size, lineage, seed)
                compact, run_artifacts = _write_run_evidence(
                    tmp_path,
                    _trajectory(run),
                    overwrite=False,
                )
                summaries.append(compact)
                artifacts[run.run_id] = run_artifacts
    symbolic_grid_sha256, _units = _canonical_panel_symbolic_grid(
        _artifact_symbolic_rows(),
        expected_root_strata=_artifact_root_strata(),
    )
    return {
        "status": "complete",
        "scientific_config_sha256": "a" * 64,
        "panel_manifest_sha256": "b" * 64,
        "checkpoint_registry_sha256": "c" * 64,
        "parent_train_feature_receipt_sha256": "d" * 64,
        "selected_32_train_symbolic_grid_sha256": symbolic_grid_sha256,
        "registered_run_count": 30,
        "evaluated_run_count": 30,
        "effect_readout_enters_latent_pass": False,
        "parent_tau": 0.1,
        "rank_tie_epsilon": 1.0e-12,
        "fixed_milestones": list(MILESTONES),
        "run_summaries": summaries,
        "run_artifacts": artifacts,
    }


def _artifact_registry(report: dict[str, object]) -> dict[str, object]:
    entries: dict[str, object] = {}
    for summary in report["run_summaries"]:
        training = summary["training_receipt"]
        entries[summary["run_id"]] = {
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "status": training["status"],
            "completed_updates": training["completed_updates"],
            "failure_reason": training["failure_reason"],
            "failure_update": training["failure_update"],
            "initial_adapter_state_sha256": training["initial_adapter_state_sha256"],
            "final_adapter_state_sha256": training["final_adapter_state_sha256"],
        }
    return {
        "scientific_config_sha256": report["scientific_config_sha256"],
        "panel_manifest_sha256": report["panel_manifest_sha256"],
        "registry_sha256": report["checkpoint_registry_sha256"],
        "parent": {
            "train_feature_cache_receipt": {
                "receipt_sha256": report["parent_train_feature_receipt_sha256"]
            }
        },
        "panel_root_ids": {
            "16": [f"root-{index}" for index in range(16)],
            "32": [f"root-{index}" for index in range(32)],
        },
        "entries": entries,
    }


def _artifact_root_strata() -> dict[str, str]:
    return {f"root-{index}": f"stratum-{index}" for index in range(32)}


def _artifact_symbolic_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for root_index in range(32):
        root_id = f"root-{root_index}"
        stratum_id = f"stratum-{root_index}"
        for factor in ("mapping", "response"):
            for context_index in range(2):
                context_id = f"{factor}-context-{context_index}"
                for rule_index in range(4):
                    pair_index = 2 * context_index + rule_index // 2
                    flip_rule_id = f"C{rule_index ^ 1}"
                    rows.append(
                        {
                            "split": "train",
                            "root_id": root_id,
                            "stratum_id": stratum_id,
                            "context_id": context_id,
                            "row_id": f"{root_id}|{context_id}|C{rule_index}",
                            "factor": factor,
                            "rule_id": f"C{rule_index}",
                            "mapping_pair_id": (
                                f"{root_id}|mapping|pair-{pair_index}"
                                if factor == "mapping"
                                else f"{root_id}|{context_id}|mapping|pair-{rule_index // 2}"
                            ),
                            "response_pair_id": (
                                f"{root_id}|response|pair-{pair_index}"
                                if factor == "response"
                                else f"{root_id}|{context_id}|response|pair-{rule_index // 2}"
                            ),
                            "mapping_strict": factor == "mapping",
                            "response_strict": factor == "response",
                            "mapping_flip_rule_id": flip_rule_id,
                            "response_flip_rule_id": flip_rule_id,
                        }
                    )
        for context_index in range(4):
            context_id = f"neutral-{context_index}"
            for rule_index in range(4):
                flip_rule_id = f"C{rule_index ^ 1}"
                rows.append(
                    {
                        "split": "train",
                        "root_id": root_id,
                        "stratum_id": stratum_id,
                        "context_id": context_id,
                        "row_id": f"{root_id}|{context_id}|C{rule_index}",
                        "factor": "neutral",
                        "rule_id": f"C{rule_index}",
                        "mapping_pair_id": (
                            f"{root_id}|{context_id}|mapping|pair-{rule_index // 2}"
                        ),
                        "response_pair_id": (
                            f"{root_id}|{context_id}|response|pair-{rule_index // 2}"
                        ),
                        "mapping_strict": False,
                        "response_strict": False,
                        "mapping_flip_rule_id": flip_rule_id,
                        "response_flip_rule_id": flip_rule_id,
                    }
                )
    return rows


def test_evaluation_artifact_validator_replays_all_fixed_finals(tmp_path) -> None:
    report = _artifact_report(tmp_path)
    receipt = validate_evaluation_artifacts(
        report,
        registry=_artifact_registry(report),
        expected_parent_tau=0.1,
        expected_root_strata=_artifact_root_strata(),
        expected_symbolic_rows=_artifact_symbolic_rows(),
    )

    assert receipt["status"] == "verified"
    assert receipt["verified_run_count"] == 30
    assert receipt["all_fixed_final_gates_replayed"] is True


def test_evaluation_artifact_validator_rejects_coordinated_metric_change(tmp_path) -> None:
    report = _artifact_report(tmp_path)
    summary = report["run_summaries"][0]
    artifacts = summary["raw_artifacts"]
    strict_path = Path(artifacts["strict_directions"]["path"])
    lines = strict_path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    final = next(row for row in rows if row["update"] == 2048 and row["factor"] == "response")
    final["distance_target"] = 3.0
    strict_path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    artifacts["strict_directions"]["sha256"] = sha256_file(strict_path)

    summary_path = Path(artifacts["summary"]["path"])
    expected_summary = dict(summary)
    expected_artifacts = dict(artifacts)
    expected_artifacts.pop("summary")
    expected_summary["raw_artifacts"] = expected_artifacts
    write_json(summary_path, expected_summary, overwrite=True)
    artifacts["summary"]["sha256"] = sha256_file(summary_path)

    with pytest.raises(DiagnosticContractError, match="replay"):
        validate_evaluation_artifacts(
            report,
            registry=_artifact_registry(report),
            expected_parent_tau=0.1,
            expected_root_strata=_artifact_root_strata(),
            expected_symbolic_rows=_artifact_symbolic_rows(),
        )


def test_evaluation_artifact_validator_rejects_alien_root_substitution(tmp_path) -> None:
    report = _artifact_report(tmp_path)
    summary = report["run_summaries"][0]
    artifacts = summary["raw_artifacts"]
    strict_path = Path(artifacts["strict_directions"]["path"])
    rows = [json.loads(line) for line in strict_path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["root_id"] == "root-0":
            row["root_id"] = "alien-root"
            row["stratum_id"] = "alien-stratum"
    strict_path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    artifacts["strict_directions"]["sha256"] = sha256_file(strict_path)
    summary_path = Path(artifacts["summary"]["path"])
    expected_summary = dict(summary)
    expected_artifacts = dict(artifacts)
    expected_artifacts.pop("summary")
    expected_summary["raw_artifacts"] = expected_artifacts
    write_json(summary_path, expected_summary, overwrite=True)
    artifacts["summary"]["sha256"] = sha256_file(summary_path)

    with pytest.raises(DiagnosticContractError, match="symbolic unit identity"):
        validate_evaluation_artifacts(
            report,
            registry=_artifact_registry(report),
            expected_parent_tau=0.1,
            expected_root_strata=_artifact_root_strata(),
            expected_symbolic_rows=_artifact_symbolic_rows(),
        )


def _rewrite_identity_artifact(
    summary: dict[str, object],
    *,
    artifact_name: str,
    field: str,
    old: str,
    new: str,
) -> None:
    artifacts = summary["raw_artifacts"]
    artifact = artifacts[artifact_name]
    path = Path(artifact["path"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    changed = 0
    for row in rows:
        if row.get(field) == old:
            row[field] = new
            changed += 1
    assert changed > 0
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    artifact["sha256"] = sha256_file(path)


def _refresh_compact_summary_artifact(summary: dict[str, object]) -> None:
    artifacts = summary["raw_artifacts"]
    summary_path = Path(artifacts["summary"]["path"])
    expected_summary = dict(summary)
    expected_artifacts = dict(artifacts)
    expected_artifacts.pop("summary")
    expected_summary["raw_artifacts"] = expected_artifacts
    write_json(summary_path, expected_summary, overwrite=True)
    artifacts["summary"]["sha256"] = sha256_file(summary_path)


@pytest.mark.parametrize(
    "mutations",
    (
        (
            ("strict_directions", "context_id", "mapping-context-0", "tampered-context"),
            ("strict_pairs", "context_id", "mapping-context-0", "tampered-context"),
        ),
        (
            (
                "strict_directions",
                "pair_id",
                "root-0|mapping|pair-0",
                "root-0|mapping|tampered-pair",
            ),
            (
                "strict_pairs",
                "pair_id",
                "root-0|mapping|pair-0",
                "root-0|mapping|tampered-pair",
            ),
        ),
        (
            (
                "strict_directions",
                "row_id",
                "root-0|mapping-context-0|C0",
                "root-0|mapping-context-0|tampered-row",
            ),
        ),
    ),
    ids=("context_id", "pair_id", "row_id"),
)
def test_evaluation_artifact_validator_rejects_coordinated_identity_changes(
    tmp_path,
    mutations: Sequence[tuple[str, str, str, str]],
) -> None:
    report = _artifact_report(tmp_path)
    summary = report["run_summaries"][0]
    for artifact_name, field, old, new in mutations:
        _rewrite_identity_artifact(
            summary,
            artifact_name=artifact_name,
            field=field,
            old=old,
            new=new,
        )
    _refresh_compact_summary_artifact(summary)

    with pytest.raises(DiagnosticContractError, match="symbolic unit identity"):
        validate_evaluation_artifacts(
            report,
            registry=_artifact_registry(report),
            expected_parent_tau=0.1,
            expected_root_strata=_artifact_root_strata(),
            expected_symbolic_rows=_artifact_symbolic_rows(),
        )
