from __future__ import annotations

import json
from pathlib import Path

import pytest

from switchdoor_ab.cli import build_parser, main
from switchdoor_ab.config import load_config, scientific_config_sha256
from switchdoor_ab.contracts import ContractError
from switchdoor_ab.reader import load_reader_jsonl


def test_scientific_config_is_valid_and_has_stable_canonical_identity() -> None:
    config = load_config()
    assert config["protocol_family_id"] == "switchdoor-single-task-closed-loop-v1"
    assert len(scientific_config_sha256()) == 64
    assert scientific_config_sha256() == scientific_config_sha256()


def test_config_loader_rejects_duplicate_keys_and_scientific_drift(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version":1,"schema_version":1}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate JSON key"):
        load_config(duplicate)

    changed = load_config()
    changed["shared_scientific_contract"]["model_seeds"] = [0, 1, 99]
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ContractError, match="model seeds"):
        load_config(path)

    changed = load_config()
    changed["protocols"]["B"]["rule_sensitive_paired_cells"] = 7
    path = tmp_path / "changed_b.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ContractError, match="informative-pair denominator"):
        load_config(path)


def test_cli_audit_prepare_and_scripted_smoke_are_runnable(tmp_path: Path, capsys) -> None:
    assert main(["audit-config"]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["status"] == "SCIENTIFIC_CONFIG_VALID"

    data = tmp_path / "development.jsonl"
    assert main(["prepare-a-data", "--split", "development", "--output", str(data)]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["status"] == "READER_DATA_PREPARED"
    examples = load_reader_jsonl(data, expected_split="development")
    assert len(examples) == 32 * 4

    smoke = tmp_path / "smoke.jsonl"
    assert main(["smoke-a", "--roots", "1", "--output", str(smoke)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == {
        "completed_cells": 6,
        "formal_model_result": False,
        "registered_cells": 6,
        "roots": 1,
        "rows": str(smoke),
        "rows_sha256": summary["rows_sha256"],
        "status": "SCRIPTED_READINESS_SMOKE_COMPLETE",
    }
    assert len(summary["rows_sha256"]) == 64
    assert len(smoke.read_text(encoding="utf-8").splitlines()) == 6


def test_cli_rejects_confirmation_target_generation(capsys, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "prepare-a-data",
                "--split",
                "confirmation",
                "--output",
                str(tmp_path / "forbidden.jsonl"),
            ]
        )
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("roots", ("0", "33"))
def test_cli_rejects_empty_or_oversized_scripted_smoke(roots: str, capsys) -> None:
    assert main(["smoke-a", "--roots", roots]) == 2
    assert "smoke-a roots must be between 1 and 32" in capsys.readouterr().err


def test_cli_exposes_freeze_and_provenance_arguments() -> None:
    parser = build_parser()
    freeze = parser.parse_args(
        [
            "freeze-a",
            "--adapter-root",
            "adapters",
            "--train-jsonl",
            "train.jsonl",
            "--output",
            "freeze.json",
            "--base-model-identity",
            "Qwen/Qwen3.5-9B@immutable",
        ]
    )
    assert freeze.function.__name__ == "command_freeze_a"
    confirmation = parser.parse_args(
        [
            "run-a",
            "--split",
            "confirmation",
            "--adapter-root",
            "adapters",
            "--output",
            "rows.jsonl",
            "--freeze-manifest",
            "freeze.json",
            "--base-model-identity",
            "Qwen/Qwen3.5-9B@immutable",
        ]
    )
    assert confirmation.freeze_manifest == "freeze.json"
