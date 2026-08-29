from __future__ import annotations

import json
from collections import Counter

from switchdoor_stage5.contracts import ContractError as Stage5ContractError

import switchdoor_stage6.cli as cli_module
from switchdoor_stage6.cli import main
from switchdoor_stage6.exact_challenge import audit_exact_challenge, exact_headroom_rows


def test_exact_challenge_closes_64_root_headroom_assay() -> None:
    rows = exact_headroom_rows()
    assert len(rows) == 64
    assert len({row["root_id"] for row in rows}) == 64
    assert Counter(row["prior_stratum"] for row in rows) == Counter({"uniform": 32, "skew": 32})
    assert all(
        row["paired_difference"] == row["exact_reactive_cost"] - row["exact_online_cost"]
        for row in rows
    )
    assert all(row["paired_difference"] > 0 for row in rows)
    audit = audit_exact_challenge()
    assert audit["status"] == "STAGE6_EXACT_CHALLENGE_VALID"
    assert audit["independent_roots"] == 64
    assert audit["all_root_differences_positive"] is True
    assert audit["ci_lower_gt_zero"] is True
    assert audit["formal_arm"] is False
    assert audit["model_result"] is False


def test_invalid_score_and_capsule_cli_are_minimal_and_refuse_alias(tmp_path) -> None:
    score_path = tmp_path / "invalid-score.json"
    assert (
        main(
            [
                "invalid-score",
                "--reason",
                "formal_roster_contract_failed",
                "--output",
                str(score_path),
            ]
        )
        == 0
    )
    score = json.loads(score_path.read_text())
    assert score["result_state"] == "INVALID_EXECUTION_CONTRACT"
    assert "formal_metrics" not in score

    freeze_path = tmp_path / "freeze.json"
    receipt_path = tmp_path / "execution-receipt.json"
    state_root = tmp_path / "state"
    freeze_path.write_text(
        json.dumps({"runtime": {"state_root": str(state_root)}}), encoding="utf-8"
    )
    receipt_path.write_text("execution-byte-source\n", encoding="utf-8")
    capsule_path = tmp_path / "capsule.json"
    assert (
        main(
            [
                "capsule",
                "--score",
                str(score_path),
                "--scientific-freeze",
                str(freeze_path),
                "--execution-receipt",
                str(receipt_path),
                "--output",
                str(capsule_path),
            ]
        )
        == 0
    )
    capsule = json.loads(capsule_path.read_text())
    assert capsule["result_state"] == "INVALID_EXECUTION_CONTRACT"
    assert capsule["formal_metrics"] is None
    assert set(capsule["source_receipts"]) == {
        "scientific_freeze",
        "execution_receipt",
    }

    reserved_capsule = state_root / "invalid-result-capsule.json"
    assert (
        main(
            [
                "capsule",
                "--score",
                str(score_path),
                "--scientific-freeze",
                str(freeze_path),
                "--execution-receipt",
                str(receipt_path),
                "--output",
                str(reserved_capsule),
            ]
        )
        == 2
    )
    assert not reserved_capsule.exists()

    rejected_capsule = tmp_path / "invalid-with-valid-source.json"
    assert (
        main(
            [
                "capsule",
                "--score",
                str(score_path),
                "--scientific-freeze",
                str(freeze_path),
                "--execution-receipt",
                str(receipt_path),
                "--exact-headroom",
                str(tmp_path / "must-not-be-accepted.jsonl"),
                "--output",
                str(rejected_capsule),
            ]
        )
        == 2
    )
    assert not rejected_capsule.exists()

    original = score_path.read_bytes()
    assert (
        main(
            [
                "invalid-score",
                "--reason",
                "formal_roster_contract_failed",
                "--output",
                str(score_path),
            ]
        )
        == 2
    )
    assert score_path.read_bytes() == original


def test_cli_normalizes_upstream_contract_errors(monkeypatch, tmp_path, capsys) -> None:
    def fail(_args) -> None:
        raise Stage5ContractError("upstream contract failed")

    monkeypatch.setattr(cli_module, "_invalid_score_command", fail)
    assert (
        main(
            [
                "invalid-score",
                "--reason",
                "formal_roster_contract_failed",
                "--output",
                str(tmp_path / "not-written.json"),
            ]
        )
        == 2
    )
    assert "ERROR: upstream contract failed" in capsys.readouterr().err
