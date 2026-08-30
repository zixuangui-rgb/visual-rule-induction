from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import switchdoor_stage7.cli as cli


def _json(path: Path, value: dict[str, Any]) -> str:
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def test_formal_score_cli_requires_freeze_and_incident_receipts() -> None:
    parser = cli._parser()
    common = [
        "score",
        "--rows",
        "rows.jsonl",
        "--selection-lock",
        "lock.json",
        "--confirmation-schedule",
        "schedule.json",
        "--execution-audit",
        "audit.json",
        "--output",
        "score.json",
    ]
    with pytest.raises(SystemExit):
        parser.parse_args(common)
    parsed = parser.parse_args(
        [
            *common,
            "--scientific-freeze",
            "freeze.json",
            "--execution-source-receipt",
            "execution-source.json",
            "--incident-counts",
            "incidents.json",
        ]
    )
    assert parsed.scientific_freeze == "freeze.json"
    assert parsed.incident_counts == "incidents.json"


def test_development_capsule_cli_requires_incident_counts() -> None:
    parser = cli._parser()
    common = [
        "development-capsule",
        "--selection-lock",
        "lock.json",
        "--stage6-bounded-diagnostic",
        "diagnostic.json",
        "--development-execution-audit",
        "audit.json",
        "--development-execution-source-receipt",
        "execution-source.json",
        "--source-receipts",
        "receipts.json",
        "--output",
        "capsule.json",
    ]
    with pytest.raises(SystemExit):
        parser.parse_args(common)
    parsed = parser.parse_args([*common, "--incident-counts", "incidents.json"])
    assert parsed.incident_counts == "incidents.json"


def test_selection_cli_requires_the_replayed_freeze_chain() -> None:
    parsed = cli._parser().parse_args(
        [
            "select",
            "--rows",
            "rows.jsonl",
            "--scientific-freeze",
            "freeze.json",
            "--development-execution-audit",
            "audit.json",
            "--development-execution-source-receipt",
            "execution-source.json",
            "--output",
            "lock.json",
        ]
    )
    assert parsed.scientific_freeze == "freeze.json"
    assert not hasattr(parsed, "source_revision")
    assert not hasattr(parsed, "training_receipt")


def test_exact_replay_cli_requires_raw_traces_freeze_receipts_and_source_output() -> None:
    parser = cli._parser()
    development = parser.parse_args(
        [
            "development-execution-audit",
            "--rows",
            "rows.jsonl",
            "--episode-traces",
            "episodes.jsonl",
            "--scientific-freeze",
            "freeze.json",
            "--training-receipt",
            "pcont.json",
            "--training-receipt",
            "vcost.json",
            "--development-schedule",
            "schedule.json",
            "--execution-source-receipt",
            "execution-source.json",
            "--output",
            "audit.json",
        ]
    )
    assert development.training_receipt == ["pcont.json", "vcost.json"]
    assert development.execution_source_receipt == "execution-source.json"

    confirmation = parser.parse_args(
        [
            "execution-audit",
            "--rows",
            "rows.jsonl",
            "--episode-traces",
            "episodes.jsonl",
            "--scientific-freeze",
            "freeze.json",
            "--training-receipt",
            "receipt.json",
            "--selection-lock",
            "lock.json",
            "--confirmation-schedule",
            "schedule.json",
            "--execution-source-receipt",
            "execution-source.json",
            "--output",
            "audit.json",
        ]
    )
    assert confirmation.episode_traces == "episodes.jsonl"
    assert confirmation.selection_lock == "lock.json"

    zero_job_confirmation = parser.parse_args(
        [
            "execution-audit",
            "--rows",
            "rows.jsonl",
            "--episode-traces",
            "episodes.jsonl",
            "--scientific-freeze",
            "freeze.json",
            "--selection-lock",
            "lock.json",
            "--confirmation-schedule",
            "schedule.json",
            "--execution-source-receipt",
            "execution-source.json",
            "--output",
            "audit.json",
        ]
    )
    assert zero_job_confirmation.training_receipt == []


def test_score_command_forwards_bound_freeze_and_explicit_incidents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = tmp_path / "rows.jsonl"
    rows.write_text("", encoding="utf-8")
    lock = _json(tmp_path / "lock.json", {})
    freeze = _json(tmp_path / "freeze.json", {"scientific_freeze_sha256": "a" * 64})
    schedule = _json(tmp_path / "schedule.json", {"schedule_sha256": "b" * 64})
    audit = _json(tmp_path / "audit.json", {})
    execution_source = _json(tmp_path / "execution-source.json", {"source": True})
    incidents_value = {
        "scientific_deviation_count": 0,
        "resolved_infrastructure_incident_count": 1,
        "unresolved_infrastructure_incident_count": 0,
        "infrastructure_missing_key_count": 0,
    }
    incidents = _json(tmp_path / "incidents.json", incidents_value)
    captured: dict[str, Any] = {}

    def fake_score(rows_value: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        captured["rows"] = rows_value
        captured.update(kwargs)
        return {"result_state": "VALID_NO_CONTROLLER_REPAIR"}

    monkeypatch.setattr(cli, "score_confirmation", fake_score)
    output = tmp_path / "score.json"
    assert (
        cli.main(
            [
                "score",
                "--rows",
                str(rows),
                "--selection-lock",
                lock,
                "--scientific-freeze",
                freeze,
                "--confirmation-schedule",
                schedule,
                "--execution-audit",
                audit,
                "--execution-source-receipt",
                execution_source,
                "--incident-counts",
                incidents,
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert captured["rows"] == []
    assert captured["scientific_freeze"] == {"scientific_freeze_sha256": "a" * 64}
    assert captured["confirmation_schedule_sha256"] == "b" * 64
    assert captured["execution_source_receipt"] == {"source": True}
    assert captured["execution_incident_counts"] == incidents_value
    assert output.exists()


def test_development_replay_command_writes_audit_and_source_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = tmp_path / "rows.jsonl"
    traces = tmp_path / "traces.jsonl"
    rows.write_text("", encoding="utf-8")
    traces.write_text("", encoding="utf-8")
    freeze = _json(tmp_path / "freeze.json", {"freeze": True})
    receipt = _json(tmp_path / "training.json", {"receipt": True})
    schedule = _json(tmp_path / "schedule.json", {"schedule": True})
    captured: dict[str, Any] = {}

    def fake_replay(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        captured.update(kwargs)
        return {"audit": True}, {"source_receipt": True}

    monkeypatch.setattr(cli, "build_development_execution_audit", fake_replay)
    audit_output = tmp_path / "audit.json"
    source_output = tmp_path / "execution-source.json"
    assert (
        cli.main(
            [
                "development-execution-audit",
                "--rows",
                str(rows),
                "--episode-traces",
                str(traces),
                "--scientific-freeze",
                freeze,
                "--training-receipt",
                receipt,
                "--development-schedule",
                schedule,
                "--execution-source-receipt",
                str(source_output),
                "--output",
                str(audit_output),
            ]
        )
        == 0
    )
    assert captured["rows"] == []
    assert captured["episode_traces"] == []
    assert captured["stage7_training_receipts"] == [{"receipt": True}]
    assert json.loads(audit_output.read_text()) == {"audit": True}
    assert json.loads(source_output.read_text()) == {"source_receipt": True}
