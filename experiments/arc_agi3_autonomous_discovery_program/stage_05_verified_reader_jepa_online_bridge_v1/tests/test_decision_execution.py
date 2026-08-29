from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest

import switchdoor_stage5.cli as cli_module
from switchdoor_stage5.config import load_config, scientific_config_sha256
from switchdoor_stage5.contracts import (
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    write_new_json,
    write_new_jsonl,
)
from switchdoor_stage5.decision_execution import (
    DecisionJournal,
    build_decision_execution_receipt,
    decision_claim_from_row,
    validate_decision_execution_receipt,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _row(index: int, *, status: str = "ok") -> dict:
    return {
        "schema": "switchdoor-stage5-decision-row-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "decision_id": f"s5d_{index:024x}",
        "acquisition_id": f"s5a_{index:024x}",
        "root_id": f"root-{index // 12}",
        "mapping": ("same_color", "cross_color")[index % 2],
        "reader_seed": index % 3,
        "stack_id": f"reader_e40_raw_order_{index % 2}",
        "arm_id": (
            "oracle_rule_from_start_jepa",
            "exact_online_event_jepa",
            "qwen_online_verified_jepa",
            "reader_output_blocked_blind_jepa",
        )[index % 4],
        "execution_index": index % 4,
        "typed_rule": ("same_color", "cross_color", "UNKNOWN")[index % 3],
        "rule_input_source": "unit-test",
        "predictor_route": "rule_blind_jepa" if index % 3 == 2 else "oracle_rule_jepa",
        "checkpoint_binding_sha256": _sha(f"checkpoint-{index % 6}"),
        "current_frame_sha256": _sha(f"frame-{index // 12}"),
        "model_output_status": status,
    }


def _run_registered(journal: DecisionJournal, row: dict, calls: list[str]) -> dict:
    claim = decision_claim_from_row("bridge", row)

    def compute(before_model_call: object) -> dict:
        assert callable(before_model_call)
        before_model_call()
        calls.append(row["decision_id"])
        return copy.deepcopy(row)

    return journal.run(claim, compute)


def test_decision_journal_reuses_first_outcome_and_receipt_binds_bytes(
    tmp_path: Path,
) -> None:
    journal_root = tmp_path / "decision-journal"
    rows = [
        _row(index, status="invalid_model_output" if index == 7 else "ok") for index in range(24)
    ]
    first_calls: list[str] = []
    first = DecisionJournal(panel="bridge", root=journal_root)
    first_rows = [_run_registered(first, row, first_calls) for row in rows]
    assert len(first_calls) == 24

    second_calls: list[str] = []
    second = DecisionJournal(panel="bridge", root=journal_root)
    second_rows = [_run_registered(second, row, second_calls) for row in reversed(rows)]
    assert second_calls == []
    assert second_rows == list(reversed(first_rows))
    assert second_rows[-8]["model_output_status"] == "invalid_model_output"

    receipt = build_decision_execution_receipt(panel="bridge", rows=second_rows, journal=second)
    decisions_path = tmp_path / "bridge-decisions.jsonl"
    receipt_path = tmp_path / "bridge-decision-execution.json"
    write_new_jsonl(decisions_path, second_rows)
    write_new_json(receipt_path, receipt)
    assert (
        len(
            validate_decision_execution_receipt(
                receipt_path,
                panel="bridge",
                decisions_path=decisions_path,
                journal_root=journal_root,
            )
        )
        == 64
    )

    with pytest.raises(InfrastructureError, match="cannot read JSON artifact"):
        validate_decision_execution_receipt(
            receipt_path,
            panel="bridge",
            decisions_path=decisions_path,
            journal_root=tmp_path / "missing-journal",
        )

    mutated = copy.deepcopy(second_rows)
    mutated[0]["model_output_status"] = "tampered"
    decisions_path.write_bytes(b"".join(canonical_json_bytes(row) + b"\n" for row in mutated))
    with pytest.raises(ContractError, match="does not bind"):
        validate_decision_execution_receipt(
            receipt_path,
            panel="bridge",
            decisions_path=decisions_path,
            journal_root=journal_root,
        )


def test_decision_journal_never_resamples_unresolved_claim(tmp_path: Path) -> None:
    row = _row(0)
    claim = decision_claim_from_row("bridge", row)
    journal = DecisionJournal(panel="bridge", root=tmp_path / "decision-journal")
    attempted = 0

    def interrupted(before_model_call: object) -> dict:
        nonlocal attempted
        assert callable(before_model_call)
        before_model_call()
        attempted += 1
        raise InfrastructureError("simulated interruption")

    with pytest.raises(InfrastructureError, match="simulated"):
        journal.run(claim, interrupted)
    with pytest.raises(InfrastructureError, match="resampling is forbidden"):
        journal.run(claim, interrupted)
    assert attempted == 1


def test_decision_runner_cannot_ignore_pre_model_claim_callback(tmp_path: Path) -> None:
    row = _row(0)
    claim = decision_claim_from_row("bridge", row)
    journal = DecisionJournal(panel="bridge", root=tmp_path / "decision-journal")
    attempted = 0

    def ignored(_before_model_call: object) -> dict:
        nonlocal attempted
        attempted += 1
        return copy.deepcopy(row)

    with pytest.raises(ContractError, match="pre-model claim"):
        journal.run(claim, ignored)
    with pytest.raises(InfrastructureError, match="resampling is forbidden"):
        journal.run(claim, ignored)
    assert attempted == 1


def test_score_rejects_decision_receipt_before_loading_jepa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli_module,
        "load_runtime",
        lambda _path: {"execution_state_root": str(tmp_path.resolve())},
    )
    monkeypatch.setattr(cli_module, "validate_reader_source", lambda _runtime: {})
    monkeypatch.setattr(cli_module, "build_token_counter", lambda _runtime: lambda _events: 1)
    incident_counts = {
        "scientific_deviation_count": 0,
        "resolved_infrastructure_incident_count": 0,
        "unresolved_infrastructure_incident_count": 0,
        "infrastructure_missing_key_count": 0,
    }
    monkeypatch.setattr(
        cli_module,
        "validate_execution_audit",
        lambda _path: (incident_counts, _sha("execution-audit")),
    )
    monkeypatch.setattr(cli_module, "execution_is_scientifically_valid", lambda _counts: True)
    monkeypatch.setattr(
        cli_module,
        "validate_reader_execution_receipt",
        lambda *_args, **_kwargs: _sha("reader-execution"),
    )
    monkeypatch.setattr(cli_module, "read_jsonl", lambda _path: [])
    monkeypatch.setattr(cli_module, "validate_bridge_acquisitions", lambda _rows, _counter: None)

    def reject_decision_receipt(*_args: object, **_kwargs: object) -> str:
        raise ContractError("tampered decision execution receipt")

    monkeypatch.setattr(
        cli_module,
        "validate_decision_execution_receipt",
        reject_decision_receipt,
    )
    model_loaded = False

    def forbidden_model_load(_runtime: dict) -> tuple[dict, dict]:
        nonlocal model_loaded
        model_loaded = True
        raise AssertionError("JEPA must not load before decision receipt validation")

    monkeypatch.setattr(cli_module, "build_bridges", forbidden_model_load)
    argv = [
        "score",
        "--runtime",
        str(tmp_path / "runtime.json"),
        "--execution-audit",
        "audit.json",
        "--bridge-acquisitions",
        "bridge-acquisitions.jsonl",
        "--bridge-reader-execution",
        "bridge-reader-execution.json",
        "--bridge-decisions",
        "bridge-decisions.jsonl",
        "--bridge-decision-execution",
        "tampered.json",
        "--bridge-score-output",
        str(tmp_path / "bridge-score.json"),
        "--acquisitions",
        "formal-acquisitions.jsonl",
        "--reader-execution",
        "formal-reader-execution.json",
        "--decisions",
        "formal-decisions.jsonl",
        "--decision-execution",
        "formal-decision-execution.json",
        "--score-output",
        str(tmp_path / "score.json"),
        "--capsule-output",
        str(tmp_path / "capsule.json"),
    ]
    assert cli_module.main(argv) == 0
    assert model_loaded is False


def test_cli_rejects_output_path_aliases_before_writing(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    with pytest.raises(ContractError, match="must be distinct"):
        cli_module._require_distinct_destinations(str(output), str(output.resolve()))


def test_score_rejects_decision_semantics_before_loading_jepa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli_module,
        "load_runtime",
        lambda _path: {"execution_state_root": str(tmp_path.resolve())},
    )
    monkeypatch.setattr(cli_module, "validate_reader_source", lambda _runtime: {})
    monkeypatch.setattr(cli_module, "build_token_counter", lambda _runtime: lambda _events: 1)
    incidents = {
        "scientific_deviation_count": 0,
        "resolved_infrastructure_incident_count": 0,
        "unresolved_infrastructure_incident_count": 0,
        "infrastructure_missing_key_count": 0,
    }
    monkeypatch.setattr(
        cli_module,
        "validate_execution_audit",
        lambda _path: (incidents, _sha("execution-audit")),
    )
    monkeypatch.setattr(cli_module, "execution_is_scientifically_valid", lambda _counts: True)
    monkeypatch.setattr(
        cli_module,
        "validate_reader_execution_receipt",
        lambda *_args, **_kwargs: _sha("reader-execution"),
    )
    monkeypatch.setattr(
        cli_module,
        "validate_decision_execution_receipt",
        lambda *_args, **_kwargs: _sha("decision-execution"),
    )
    monkeypatch.setattr(cli_module, "read_jsonl", lambda _path: [])
    monkeypatch.setattr(cli_module, "validate_bridge_acquisitions", lambda _rows, _counter: None)
    monkeypatch.setattr(
        cli_module,
        "validate_formal_acquisitions",
        lambda _rows, _assignments, _counter: None,
    )
    monkeypatch.setattr(
        cli_module,
        "validated_checkpoint_binding_identities",
        lambda _runtime: {"stack": _sha("stack")},
    )

    def reject_semantics(*_args: object, **_kwargs: object) -> None:
        raise ContractError("tampered scientific decision field")

    monkeypatch.setattr(cli_module, "validate_bridge_decisions", reject_semantics)
    model_loaded = False

    def forbidden_model_load(_runtime: dict) -> tuple[dict, dict]:
        nonlocal model_loaded
        model_loaded = True
        raise AssertionError("JEPA must not load before decision semantic validation")

    monkeypatch.setattr(cli_module, "build_bridges", forbidden_model_load)
    argv = [
        "score",
        "--runtime",
        str(tmp_path / "runtime.json"),
        "--execution-audit",
        "audit.json",
        "--bridge-acquisitions",
        "bridge-acquisitions.jsonl",
        "--bridge-reader-execution",
        "bridge-reader-execution.json",
        "--bridge-decisions",
        "bridge-decisions.jsonl",
        "--bridge-decision-execution",
        "bridge-decision-execution.json",
        "--bridge-score-output",
        str(tmp_path / "bridge-score.json"),
        "--acquisitions",
        "formal-acquisitions.jsonl",
        "--reader-execution",
        "formal-reader-execution.json",
        "--decisions",
        "formal-decisions.jsonl",
        "--decision-execution",
        "formal-decision-execution.json",
        "--score-output",
        str(tmp_path / "score.json"),
        "--capsule-output",
        str(tmp_path / "capsule.json"),
    ]
    assert cli_module.main(argv) == 0
    assert model_loaded is False
