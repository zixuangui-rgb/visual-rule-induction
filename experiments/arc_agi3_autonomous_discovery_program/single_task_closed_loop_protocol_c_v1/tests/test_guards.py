from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from switchdoor_ab.contracts import ContractError

from switchdoor_c.binding import parse_base_model_identity
from switchdoor_c.cli import (
    _acquisition_intent_payload,
    _claim_phase_intent,
    _confirmation_lease,
    _consumption,
    _external_phase_path,
    _incident_details,
    _incident_evidence,
    _intent_path,
    _preflight_stage_state,
    _reuse_exact_completed_receipt,
    _staging_path,
    _validate_external_governance_paths,
    _validate_incident_ledger_for_resume,
    _validate_phase_claim_pair,
    _validate_phase_journal_file_set,
)
from switchdoor_c.experiment import InfrastructureError
from switchdoor_c.reader_process import HardTimeoutQwenReader
from switchdoor_c.topology import build_run_schedule

C_BINDING_ID = "c" * 64
CONFIRMATION_RUN_ID = "confirmation-test-run"
ADAPTER_SHA256 = "a" * 64
PREDICTOR_SHA256 = "b" * 64


def _reader() -> HardTimeoutQwenReader:
    repository = "Qwen/Qwen3.5-9B"
    return HardTimeoutQwenReader(
        model_name=repository,
        base_model_identity=f"{repository}@{'d' * 40}",
        adapter_dir="unused-test-adapter",
        expected_adapter_tree_sha256=ADAPTER_SHA256,
        expected_reader_prompt_sha256="e" * 64,
        device=None,
        max_new_tokens=1,
        timeout_seconds=1,
    )


def test_parse_base_model_identity_accepts_exact_hf_commit() -> None:
    repository = "Qwen/Qwen3.5-9B"
    revision = "1" * 40

    assert parse_base_model_identity(f"{repository}@{revision}", repository) == {
        "mode": "huggingface_commit",
        "source": repository,
        "revision": revision,
    }


def test_parse_base_model_identity_accepts_local_tree_binding(tmp_path: Path) -> None:
    model_dir = tmp_path / "base-model"
    model_dir.mkdir()
    digest = "2" * 64

    assert parse_base_model_identity(f"sha256:{digest}", str(model_dir)) == {
        "mode": "local_tree_sha256",
        "source": str(model_dir),
        "tree_sha256": digest,
    }


def test_parse_base_model_identity_rejects_source_mismatch() -> None:
    with pytest.raises(ContractError, match="must equal base_model_path"):
        parse_base_model_identity(
            f"Qwen/Qwen3.5-9B@{'3' * 40}",
            "another-owner/another-model",
        )


def test_persistent_lease_without_local_consumption_blocks_resume(tmp_path: Path) -> None:
    output = tmp_path / "run"
    output.mkdir()
    freeze_path = output / "protocol_c_freeze.json"
    freeze_path.write_text("{}\n", encoding="utf-8")
    freeze = {
        "c_binding_id": C_BINDING_ID,
        "runtime": {
            "confirmation_lease_path": str(tmp_path / "lease.json"),
            "phase_journal_dir": str(tmp_path / "lease.phases"),
        },
    }

    _lease, first_created = _confirmation_lease(
        output,
        freeze_path,
        freeze,
        create=True,
    )
    _same_lease, resumed_created = _confirmation_lease(
        output,
        freeze_path,
        freeze,
        create=True,
    )

    assert first_created is True
    assert resumed_created is False
    with pytest.raises(ContractError, match="local consumption evidence is missing"):
        _consumption(
            output,
            freeze_path,
            freeze,
            allow_create=resumed_created,
        )


def test_external_governance_paths_fail_cleanly_when_missing_or_symlinked(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(ContractError, match="lacks runtime governance paths"):
        _validate_external_governance_paths(
            output,
            {"runtime": {"confirmation_lease_path": str(tmp_path / "lease.json")}},
        )

    phase_target = output / "copied-phase-journal"
    phase_target.mkdir()
    phase_link = tmp_path / "external-looking.phases"
    phase_link.symlink_to(phase_target, target_is_directory=True)
    with pytest.raises(ContractError, match="must remain outside run output"):
        _validate_external_governance_paths(
            output,
            {
                "runtime": {
                    "confirmation_lease_path": str(tmp_path / "lease.json"),
                    "phase_journal_dir": str(phase_link),
                }
            },
        )


def test_new_lease_is_not_consumed_when_output_is_inside_phase_journal(
    tmp_path: Path,
) -> None:
    lease = tmp_path / "nested-lease.json"
    phase_journal = lease.with_suffix(".phases")
    output = phase_journal / "run"
    output.mkdir(parents=True)
    freeze_path = output / "protocol_c_freeze.json"
    freeze_path.write_text("{}\n", encoding="utf-8")
    freeze = {
        "c_binding_id": C_BINDING_ID,
        "runtime": {
            "confirmation_lease_path": str(lease),
            "phase_journal_dir": str(phase_journal),
        },
    }

    with pytest.raises(ContractError, match="must remain outside run output"):
        _confirmation_lease(output, freeze_path, freeze, create=True)
    assert not lease.exists()


def test_new_lease_is_not_consumed_when_phase_journal_is_stale(tmp_path: Path) -> None:
    lease = tmp_path / "stale-lease.json"
    phase_journal = lease.with_suffix(".phases")
    phase_journal.mkdir()
    (phase_journal / "stale.json").write_text("{}\n", encoding="utf-8")
    output = tmp_path / "run"
    output.mkdir()
    freeze_path = output / "protocol_c_freeze.json"
    freeze_path.write_text("{}\n", encoding="utf-8")
    freeze = {
        "c_binding_id": C_BINDING_ID,
        "runtime": {
            "confirmation_lease_path": str(lease),
            "phase_journal_dir": str(phase_journal),
        },
    }

    with pytest.raises(ContractError, match="requires an empty phase journal"):
        _confirmation_lease(output, freeze_path, freeze, create=True)
    assert not lease.exists()


def test_phase_claim_writes_and_validates_paired_local_and_external_files(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    phase_journal = tmp_path / "phase-journal"
    block = build_run_schedule()[0]
    stage = _staging_path(output, block.block_id, "acquisition.json")
    local = _intent_path(stage)
    external = _external_phase_path(phase_journal, block, stage)
    expected = _acquisition_intent_payload(
        block,
        c_binding_id=C_BINDING_ID,
        confirmation_run_id=CONFIRMATION_RUN_ID,
        adapter_sha256=ADAPTER_SHA256,
    )

    local_value, external_value = _claim_phase_intent(
        local,
        external,
        expected,
        output,
    )

    assert local.is_file()
    assert external.is_file()
    assert local_value["claimed_at_utc"] == external_value["claimed_at_utc"]
    assert _validate_phase_claim_pair(local, external, expected, output) == (
        local_value,
        external_value,
    )


def test_external_phase_leaf_symlink_into_output_fails_closed(tmp_path: Path) -> None:
    output = tmp_path / "run"
    phase_journal = tmp_path / "phase-journal"
    block = build_run_schedule()[0]
    stage = _staging_path(output, block.block_id, "acquisition.json")
    local = _intent_path(stage)
    external = _external_phase_path(phase_journal, block, stage)
    expected = _acquisition_intent_payload(
        block,
        c_binding_id=C_BINDING_ID,
        confirmation_run_id=CONFIRMATION_RUN_ID,
        adapter_sha256=ADAPTER_SHA256,
    )
    _local_value, external_value = _claim_phase_intent(
        local,
        external,
        expected,
        output,
    )
    copied_claim = output / "copyable-persistent-claim.json"
    copied_claim.parent.mkdir(parents=True, exist_ok=True)
    copied_claim.write_text(json.dumps(external_value) + "\n", encoding="utf-8")
    external.unlink()
    external.symlink_to(copied_claim)

    with pytest.raises(ContractError, match="symbolic link"):
        _validate_phase_journal_file_set(
            output,
            phase_journal,
            build_run_schedule(),
            newly_claimed_lease=False,
        )
    with pytest.raises(ContractError, match="symbolic link"):
        _validate_phase_claim_pair(local, external, expected, output)


def test_external_claim_blocks_rerun_after_local_stage_and_intent_are_deleted(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    phase_journal = tmp_path / "phase-journal"
    block = build_run_schedule()[0]
    stage = _staging_path(output, block.block_id, "acquisition.json")
    local = _intent_path(stage)
    external = _external_phase_path(phase_journal, block, stage)
    expected = _acquisition_intent_payload(
        block,
        c_binding_id=C_BINDING_ID,
        confirmation_run_id=CONFIRMATION_RUN_ID,
        adapter_sha256=ADAPTER_SHA256,
    )
    _claim_phase_intent(local, external, expected, output)
    stage.write_text("{}\n", encoding="utf-8")
    stage.unlink()
    local.unlink()

    with pytest.raises(InfrastructureError, match="persistent model-phase claim"):
        _preflight_stage_state(
            output,
            phase_journal,
            block,
            completed_block=False,
            c_binding_id=C_BINDING_ID,
            confirmation_run_id=CONFIRMATION_RUN_ID,
            adapter_sha256=ADAPTER_SHA256,
            predictor_sha256=PREDICTOR_SHA256,
        )


def test_phase_journal_preflight_rejects_unregistered_file(tmp_path: Path) -> None:
    output = tmp_path / "run"
    phase_journal = tmp_path / "phase-journal"
    phase_journal.mkdir()
    (phase_journal / "unregistered.json").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ContractError, match="unregistered entry"):
        _validate_phase_journal_file_set(
            output,
            phase_journal,
            build_run_schedule(),
            newly_claimed_lease=False,
        )


def test_incident_ledger_content_is_bound_by_tree_hash(tmp_path: Path) -> None:
    incident = tmp_path / "run" / "incidents" / "incident_0001.json"
    incident.parent.mkdir(parents=True)
    incident.write_text('{"status":"first"}\n', encoding="utf-8")

    count, first_hash = _incident_evidence(tmp_path / "run")
    incident.write_text('{"status":"changed"}\n', encoding="utf-8")
    changed_count, changed_hash = _incident_evidence(tmp_path / "run")

    assert count == changed_count == 1
    assert first_hash != changed_hash


def test_incident_handoff_details_validate_binding_and_block(tmp_path: Path) -> None:
    block = build_run_schedule()[0]
    incident = tmp_path / "run" / "incidents" / "incident_0001.json"
    incident.parent.mkdir(parents=True)
    incident.write_text(
        "{\n"
        f'  "block_id": "{block.block_id}",\n'
        f'  "c_binding_id": "{C_BINDING_ID}",\n'
        '  "classification": "INFRASTRUCTURE_INCOMPLETE",\n'
        '  "error": "worker stopped",\n'
        '  "error_type": "InfrastructureError",\n'
        '  "placeholder_model_row_created": false,\n'
        '  "recorded_at_utc": "2026-08-27T00:00:00+00:00",\n'
        '  "schema": "switchdoor-c-incident-v1"\n'
        "}\n",
        encoding="utf-8",
    )

    details = _incident_details(tmp_path / "run", c_binding_id=C_BINDING_ID)

    assert details[0]["block_id"] == block.block_id
    assert details[0]["classification"] == "INFRASTRUCTURE_INCOMPLETE"
    assert details[0]["closure"]["status"] == "CLOSED_BY_COMPLETE_REGISTERED_REPLAY"
    assert len(details[0]["sha256"]) == 64


def test_contract_invalid_incident_forbids_confirmation(tmp_path: Path) -> None:
    block = build_run_schedule()[0]
    incident = tmp_path / "run" / "incidents" / "incident_0001.json"
    incident.parent.mkdir(parents=True)
    incident.write_text(
        "{\n"
        f'  "block_id": "{block.block_id}",\n'
        f'  "c_binding_id": "{C_BINDING_ID}",\n'
        '  "classification": "CONTRACT_INVALID",\n'
        '  "error": "prediction entered factual state",\n'
        '  "error_type": "ContractError",\n'
        '  "placeholder_model_row_created": false,\n'
        '  "recorded_at_utc": "2026-08-27T00:00:00+00:00",\n'
        '  "schema": "switchdoor-c-incident-v1"\n'
        "}\n",
        encoding="utf-8",
    )

    with pytest.raises(ContractError, match="forbids Protocol C confirmation"):
        _validate_incident_ledger_for_resume(tmp_path / "run", c_binding_id=C_BINDING_ID)


def test_completed_receipt_rejects_extra_fields_and_accepts_original_timestamp() -> None:
    expected = {
        "schema": "receipt-v1",
        "status": "COMPLETE",
        "completed_at_utc": "2026-08-27T01:00:00+00:00",
    }
    existing = {
        **expected,
        "completed_at_utc": "2026-08-27T00:00:00+00:00",
    }
    assert _reuse_exact_completed_receipt(existing, expected, label="test") == existing

    with pytest.raises(ContractError, match="schema changed"):
        _reuse_exact_completed_receipt(
            {**existing, "unresolved_invocation_intents": 1},
            expected,
            label="test",
        )


class _ImmortalProcess:
    def __init__(self) -> None:
        self.terminated = 0
        self.killed = 0
        self.joined = 0

    def is_alive(self) -> bool:
        return True

    def terminate(self) -> None:
        self.terminated += 1

    def kill(self) -> None:
        self.killed += 1

    def join(self, *, timeout: float) -> None:
        assert timeout == 5
        self.joined += 1


class _ClosableConnection:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_reader_stop_fails_closed_and_retains_still_alive_process() -> None:
    reader = _reader()
    process = _ImmortalProcess()
    connection = _ClosableConnection()
    reader._process = process
    reader._connection = connection

    with pytest.raises(InfrastructureError, match="remained alive"):
        reader._stop()

    assert reader._process is process
    assert reader._connection is None
    assert connection.closed
    assert process.terminated == 1
    assert process.killed == 1
    assert process.joined == 2


class _LiveProcess:
    def is_alive(self) -> bool:
        return True


class _SuccessfulConnection:
    def __init__(self, order: list[str]) -> None:
        self.order = order
        self.sent: list[Any] = []

    def send(self, message: Any) -> None:
        self.order.append("send")
        self.sent.append(message)

    def poll(self, _timeout: float) -> bool:
        return True

    def recv(self) -> tuple[str, str]:
        return ("ok", "reader-output")


def test_generate_with_claim_invokes_hook_once_before_ipc_send() -> None:
    reader = _reader()
    order: list[str] = []
    connection = _SuccessfulConnection(order)
    reader._process = _LiveProcess()  # type: ignore[assignment]
    reader._connection = connection

    def claim() -> None:
        order.append("claim")

    result = reader.generate_with_claim((), claim)

    assert result == "reader-output"
    assert order == ["claim", "send"]
    assert len(connection.sent) == 1
