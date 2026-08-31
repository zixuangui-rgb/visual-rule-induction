from __future__ import annotations

import copy
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest

import switchdoor_stage7b.cli as cli_module
import switchdoor_stage7b.ledger as ledger_module
from switchdoor_stage7b.claims import build_finalization_receipt, build_first_final_claim_set
from switchdoor_stage7b.cli import main
from switchdoor_stage7b.config import PROTOCOL_ID
from switchdoor_stage7b.contracts import ContractError, canonical_sha256
from switchdoor_stage7b.design import build_confirmation_roster
from switchdoor_stage7b.ledger import (
    LEASE_SCHEMA,
    build_claim_ledger_snapshot,
    initialize_claim_ledger,
    run_claimed_trace,
    validate_claim_ledger_snapshot,
)


@pytest.fixture(scope="module")
def formal_roster(
    root_manifest: dict[str, Any],
    exclusion_union: dict[str, Any],
    model_lock: dict[str, Any],
) -> dict[str, Any]:
    return build_confirmation_roster(
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )


@pytest.fixture(scope="module")
def first_final_claims(formal_roster: dict[str, Any]) -> dict[str, Any]:
    return build_first_final_claim_set(roster=formal_roster)


@pytest.fixture(scope="module")
def initialized_ledger(
    tmp_path_factory: pytest.TempPathFactory,
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
) -> Path:
    path = tmp_path_factory.mktemp("claim-ledger") / "initial.sqlite3"
    initialize_claim_ledger(
        path,
        roster=formal_roster,
        first_final_claims=first_final_claims,
    )
    return path


@pytest.fixture
def ledger_path(tmp_path: Path, initialized_ledger: Path) -> Path:
    path = tmp_path / "ledger.sqlite3"
    shutil.copyfile(initialized_ledger, path)
    return path


def _first_block(formal_roster: dict[str, Any]) -> list[dict[str, Any]]:
    block_id = formal_roster["rows"][0]["block_id"]
    return sorted(
        [row for row in formal_roster["rows"] if row["block_id"] == block_id],
        key=lambda row: row["order_within_block"],
    )


def _trace(row_id: str, payload: str = "first") -> dict[str, Any]:
    return {"row_id": row_id, "opaque_first_final_payload": payload}


def _ledger_row(path: Path, row_id: str) -> sqlite3.Row:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute("SELECT * FROM claims WHERE row_id = ?", (row_id,)).fetchone()
        assert row is not None
        return row
    finally:
        connection.close()


def test_claim_ledger_is_create_once(
    tmp_path: Path,
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
) -> None:
    path = tmp_path / "create-once.sqlite3"
    initialize_claim_ledger(
        path,
        roster=formal_roster,
        first_final_claims=first_final_claims,
    )
    with pytest.raises(ContractError, match="refusing to replace"):
        initialize_claim_ledger(
            path,
            roster=formal_roster,
            first_final_claims=first_final_claims,
        )


def test_runner_persists_acquisition_before_compute_and_cannot_selectively_rerun(
    ledger_path: Path,
    formal_roster: dict[str, Any],
) -> None:
    row_id = _first_block(formal_roster)[0]["row_id"]
    calls = 0

    def compute(acquired_row_id: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        row = _ledger_row(ledger_path, acquired_row_id)
        assert row["status"] == "CLAIMED"
        assert row["lease_token"] is not None
        assert row["acquired_sequence"] == 8_449
        return _trace(acquired_row_id)

    receipt = run_claimed_trace(ledger_path, row_id=row_id, compute=compute)
    assert receipt["row_id"] == row_id
    assert _ledger_row(ledger_path, row_id)["status"] == "FINALIZED"
    with pytest.raises(ContractError, match="already acquired or finalized"):
        run_claimed_trace(ledger_path, row_id=row_id, compute=compute)
    assert calls == 1


def test_runner_crash_leaves_unresolved_claim_and_forbids_recovery(
    ledger_path: Path,
    formal_roster: dict[str, Any],
) -> None:
    row_id = _first_block(formal_roster)[0]["row_id"]

    def crash(acquired_row_id: str) -> dict[str, Any]:
        assert _ledger_row(ledger_path, acquired_row_id)["lease_token"] is not None
        raise RuntimeError("simulated worker loss")

    with pytest.raises(RuntimeError, match="worker loss"):
        run_claimed_trace(ledger_path, row_id=row_id, compute=crash)
    with pytest.raises(ContractError, match="already acquired or finalized"):
        run_claimed_trace(
            ledger_path,
            row_id=row_id,
            compute=lambda selected: _trace(selected, "replacement"),
        )
    snapshot, traces, receipts = build_claim_ledger_snapshot(ledger_path)
    assert snapshot["state_counts"] == {"CLAIMED": 8_448, "FINALIZED": 0}
    assert snapshot["journal_event_count"] == 8_449
    assert traces == []
    assert receipts == []


def test_runner_rejects_out_of_order_row_within_frozen_block(
    ledger_path: Path,
    formal_roster: dict[str, Any],
) -> None:
    first, second = _first_block(formal_roster)[:2]
    with pytest.raises(ContractError, match="within-block acquisition order"):
        run_claimed_trace(
            ledger_path,
            row_id=second["row_id"],
            compute=lambda selected: _trace(selected),
        )
    run_claimed_trace(
        ledger_path,
        row_id=first["row_id"],
        compute=lambda selected: _trace(selected),
    )
    run_claimed_trace(
        ledger_path,
        row_id=second["row_id"],
        compute=lambda selected: _trace(selected),
    )


def test_low_level_finalization_rejects_unclaimed_and_duplicate_or_replacement(
    ledger_path: Path,
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
) -> None:
    row_id = _first_block(formal_roster)[0]["row_id"]
    claim = next(row for row in first_final_claims["claims"] if row["row_id"] == row_id)
    snapshot, _, _ = build_claim_ledger_snapshot(ledger_path)
    forged_lease = {
        "schema": LEASE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "ledger_id": snapshot["ledger_id"],
        "row_id": row_id,
        "claim_id": claim["claim_id"],
        "claim_sha256": claim["claim_sha256"],
        "lease_token": "1" * 64,
        "acquired_event_sequence": 8_449,
    }
    forged_lease["lease_receipt_sha256"] = canonical_sha256(forged_lease)
    with pytest.raises(ContractError, match="unique issued lease"):
        ledger_module._finalize_claim(
            ledger_path,
            lease=forged_lease,
            raw_trace=_trace(row_id),
        )

    lease = ledger_module._acquire_claim(ledger_path, row_id=row_id)
    ledger_module._finalize_claim(ledger_path, lease=lease, raw_trace=_trace(row_id))
    for payload in ("first", "replacement"):
        with pytest.raises(ContractError, match="already finalized"):
            ledger_module._finalize_claim(
                ledger_path,
                lease=lease,
                raw_trace=_trace(row_id, payload),
            )


def test_complete_snapshot_replays_full_temporal_and_block_order_contract(
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
    claim_ledger_snapshot_factory: Any,
) -> None:
    traces = [_trace(claim["row_id"]) for claim in first_final_claims["claims"]]
    receipts = [
        build_finalization_receipt(claim=claim, raw_trace=trace)
        for claim, trace in zip(first_final_claims["claims"], traces, strict=True)
    ]
    snapshot = claim_ledger_snapshot_factory(first_final_claims, formal_roster, receipts, traces)
    assert (
        validate_claim_ledger_snapshot(
            snapshot,
            first_final_claims=first_final_claims,
            roster=formal_roster,
            finalization_receipts=receipts,
            raw_traces=traces,
        )
        == snapshot
    )

    altered = copy.deepcopy(snapshot)
    first_chain = altered["journal_entries"][8_448:8_450]
    second_chain = altered["journal_entries"][8_450:8_452]
    altered["journal_entries"][8_448:8_452] = second_chain + first_chain
    for sequence, event in enumerate(altered["journal_entries"], start=1):
        if event["sequence"] != sequence:
            event["sequence"] = sequence
            event.pop("event_sha256")
            event["event_sha256"] = canonical_sha256(event)
    altered.pop("ledger_snapshot_sha256")
    altered["ledger_snapshot_sha256"] = canonical_sha256(altered)
    with pytest.raises(ContractError, match="within-block acquisition order"):
        validate_claim_ledger_snapshot(
            altered,
            first_final_claims=first_final_claims,
            roster=formal_roster,
            finalization_receipts=receipts,
            raw_traces=traces,
        )


def test_cli_runner_uses_ledger_and_export_refuses_incomplete_census(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    initialized_ledger: Path,
    formal_roster: dict[str, Any],
    first_final_claims: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "cli-ledger.sqlite3"
    shutil.copyfile(initialized_ledger, path)
    row_id = _first_block(formal_roster)[0]["row_id"]
    config = tmp_path / "runner.json"
    config.write_text("{}", encoding="utf-8")

    def runner(selected: str) -> dict[str, Any]:
        assert _ledger_row(path, selected)["lease_token"] is not None
        return _trace(selected)

    monkeypatch.setattr(cli_module, "_claimed_trace_runner", lambda *_args: runner)
    assert (
        main(
            [
                "run-claimed-trace",
                "--ledger",
                str(path),
                "--row-id",
                row_id,
                "--runner-adapter",
                "server.module:factory",
                "--runner-config",
                str(config),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["row_id"] == row_id

    roster_path = tmp_path / "roster.json"
    claims_path = tmp_path / "claims.json"
    roster_path.write_text(json.dumps(formal_roster), encoding="utf-8")
    claims_path.write_text(json.dumps(first_final_claims), encoding="utf-8")
    raw_output = tmp_path / "raw.jsonl"
    receipt_output = tmp_path / "receipts.jsonl"
    snapshot_output = tmp_path / "snapshot.json"
    assert (
        main(
            [
                "export-claim-ledger",
                "--ledger",
                str(path),
                "--roster",
                str(roster_path),
                "--first-final-claims",
                str(claims_path),
                "--raw-traces-output",
                str(raw_output),
                "--finalization-receipts-output",
                str(receipt_output),
                "--snapshot-output",
                str(snapshot_output),
            ]
        )
        == 2
    )
    assert "complete 8448-row" in capsys.readouterr().err
    assert not raw_output.exists()
    assert not receipt_output.exists()
    assert not snapshot_output.exists()
