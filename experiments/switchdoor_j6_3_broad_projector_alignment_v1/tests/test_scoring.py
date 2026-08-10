from __future__ import annotations

from pathlib import Path

import pytest

from j63_broad_alignment.common import sha256_file, write_json, write_jsonl
from j63_broad_alignment.config import (
    ARMS,
    CONFIRMATION_STRATA,
    RULE_IDS,
    load_config,
    scientific_config_sha256,
)
from j63_broad_alignment.scoring import summarize_rule_reports


def _report(tmp_path: Path, arm: str, seed: int) -> Path:
    folder = tmp_path / f"{arm}_{seed}"
    rows = []
    for root_index in range(512):
        stratum = CONFIRMATION_STRATA[root_index // 128]
        for rule_id in RULE_IDS:
            predicted = rule_id if arm == "broad_alignment" else "C0"
            scores = {candidate: 0.0 for candidate in RULE_IDS}
            scores[predicted] = 1.0
            rows.append(
                {
                    "protocol_id": "switchdoor-j6-3-broad-projector-alignment-v1",
                    "stage": "rule_eval",
                    "arm": arm,
                    "seed": seed,
                    "split": "confirmation",
                    "sample_id": f"s{root_index}_{rule_id}",
                    "root_id": f"r{root_index}",
                    "stratum": stratum,
                    "gold_rule_id": rule_id,
                    "candidate_scores": scores,
                    "predicted_rule_id": predicted,
                    "full_rule_exact": predicted == rule_id,
                    "switch_mapping_exact": (predicted in {"C0", "C1"})
                    == (rule_id in {"C0", "C1"}),
                    "door_response_exact": (predicted in {"C0", "C2"})
                    == (rule_id in {"C0", "C2"}),
                }
            )
    records = folder / "records.jsonl"
    write_jsonl(records, rows)
    config = load_config()
    report = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "stage": "rule_eval",
        "arm": arm,
        "seed": seed,
        "split": "confirmation",
        "scientific_config_sha256": scientific_config_sha256(config),
        "data_receipt_sha256": "data",
        "projector_artifact_sha256": f"projector-{arm}-{seed}",
        "rule_checkpoint_meta_sha256": f"rule-{arm}-{seed}",
        "initial_projector_sha256": f"initial-{seed}",
        "alignment_schedule_sha256": f"align-schedule-{seed}",
        "rule_schedule_sha256": f"rule-schedule-{seed}",
        "alignment_examples": 73_728,
        "alignment_optimizer_steps": 2_304,
        "alignment_target_token_presentations": (
            1_000_000 if arm == "narrow_continue" else 2_000_000
        ),
        "rule_examples": 8_192,
        "rule_optimizer_steps": 768,
        "rule_target_token_presentations": 100_000,
        "alignment_prompt_sha256": "alignment-prompt",
        "rule_prompt_sha256": "rule-prompt",
        "latent_identity": "latent",
        "roots": 512,
        "records": len(rows),
        "records_sha256": sha256_file(records),
        "prediction_distribution": {},
        "full_rule_exact": sum(row["full_rule_exact"] for row in rows) / len(rows),
        "switch_mapping_exact": sum(row["switch_mapping_exact"] for row in rows)
        / len(rows),
        "door_response_exact": sum(row["door_response_exact"] for row in rows)
        / len(rows),
        "performance_gate": None,
    }
    path = folder / "report.json"
    write_json(path, report)
    return path


def test_summary_uses_complete_grid_and_root_bootstrap(tmp_path: Path) -> None:
    config = load_config()
    reports = [
        _report(tmp_path, arm, seed)
        for arm in ARMS
        for seed in config["alignment_training"]["paired_training_seeds"]
    ]
    result = summarize_rule_reports(
        reports,
        config_path=config_path(),
        output_path=tmp_path / "summary.json",
    )
    assert result["roots"] == 512
    assert result["primary"]["broad_minus_narrow"] == 1.0
    assert result["arm_metrics"]["broad_alignment"]["full_rule_exact"] == 1.0
    assert set(result["stratum_metrics"]) == set(CONFIRMATION_STRATA)
    assert all(
        result["stratum_metrics"][name]["roots"] == 128 for name in CONFIRMATION_STRATA
    )
    assert len(result["per_seed_metrics"]) == 3
    assert len(result["alignment_target_token_presentations"]) == 6


def test_summary_rejects_an_incomplete_arm_seed_grid(tmp_path: Path) -> None:
    config = load_config()
    reports = [
        _report(tmp_path, arm, seed)
        for arm in ARMS
        for seed in config["alignment_training"]["paired_training_seeds"]
    ]
    with pytest.raises(ValueError, match="complete two-arm"):
        summarize_rule_reports(
            reports[:-1],
            config_path=config_path(),
            output_path=tmp_path / "summary.json",
        )


def config_path():
    from j63_broad_alignment.config import default_config_path

    return default_config_path()
