"""Transactional create-once claim ledger for first-final Stage 7B execution.

The SQLite file is server-private operational state.  Scientific audit consumes
only its canonical snapshot, sealed traces, and finalization receipts.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import PROTOCOL_ID
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    require_exact_fields,
    require_sha256,
)

LEDGER_SCHEMA = "switchdoor-stage7b-first-final-ledger-v1"
LEASE_SCHEMA = "switchdoor-stage7b-first-final-lease-v1"
EVENT_SCHEMA = "switchdoor-stage7b-first-final-ledger-event-v1"
SNAPSHOT_SCHEMA = "switchdoor-stage7b-first-final-ledger-snapshot-v1"

LEASE_FIELDS = {
    "schema",
    "protocol_id",
    "ledger_id",
    "row_id",
    "claim_id",
    "claim_sha256",
    "lease_token",
    "acquired_event_sequence",
    "lease_receipt_sha256",
}
EVENT_FIELDS = {
    "schema",
    "protocol_id",
    "ledger_id",
    "sequence",
    "event_type",
    "row_id",
    "claim_id",
    "claim_sha256",
    "lease_token_sha256",
    "raw_trace_sha256",
    "finalization_receipt_sha256",
    "event_sha256",
}
SNAPSHOT_FIELDS = {
    "schema",
    "protocol_id",
    "ledger_id",
    "first_final_claim_set_sha256",
    "confirmation_roster_sha256",
    "claim_count",
    "state_counts",
    "journal_event_count",
    "journal_entries",
    "finalization_receipt_set_sha256",
    "sealed_raw_trace_set_sha256",
    "ledger_snapshot_sha256",
}

_TABLE_COLUMNS = {
    "meta": ("key", "value"),
    "claims": (
        "claim_order",
        "row_id",
        "claim_id",
        "claim_sha256",
        "claim_json",
        "block_id",
        "order_within_block",
        "status",
        "lease_token",
        "lease_token_sha256",
        "acquired_sequence",
        "raw_trace_json",
        "raw_trace_sha256",
        "receipt_json",
        "receipt_sha256",
        "finalized_sequence",
    ),
    "journal": ("sequence", "event_json", "event_sha256"),
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _ledger_path(value: str | Path) -> Path:
    path = Path(value).resolve()
    if not path.parent.is_dir():
        _fail("claim-ledger parent directory must already exist")
    return path


def _connect(path: str | Path) -> sqlite3.Connection:
    resolved = _ledger_path(path)
    if not resolved.is_file():
        _fail("first-final claim ledger does not exist")
    connection = sqlite3.connect(str(resolved), timeout=60.0, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 60000")
    _validate_database_schema(connection)
    return connection


def _validate_database_schema(connection: sqlite3.Connection) -> None:
    tables = {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    if tables != set(_TABLE_COLUMNS):
        _fail("claim ledger has missing or extra tables")
    for table, expected in _TABLE_COLUMNS.items():
        observed = tuple(str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})"))
        if observed != expected:
            _fail(f"claim ledger table {table} has a changed schema")


def _meta(connection: sqlite3.Connection) -> dict[str, str]:
    result = {
        str(row["key"]): str(row["value"]) for row in connection.execute("SELECT * FROM meta")
    }
    expected = {
        "schema",
        "protocol_id",
        "ledger_id",
        "ledger_nonce_sha256",
        "first_final_claim_set_sha256",
        "confirmation_roster_sha256",
        "claim_count",
    }
    if set(result) != expected:
        _fail("claim ledger metadata is missing or contains extras")
    if (
        result["schema"] != LEDGER_SCHEMA
        or result["protocol_id"] != PROTOCOL_ID
        or result["claim_count"] != "8448"
    ):
        _fail("claim ledger metadata is invalid")
    for key in (
        "ledger_id",
        "ledger_nonce_sha256",
        "first_final_claim_set_sha256",
        "confirmation_roster_sha256",
    ):
        require_sha256(result[key], label=f"claim ledger {key}")
    return result


def _event(
    *,
    ledger_id: str,
    sequence: int,
    event_type: str,
    claim: Mapping[str, Any],
    lease_token_sha256: str | None = None,
    raw_trace_sha256: str | None = None,
    finalization_receipt_sha256: str | None = None,
) -> dict[str, Any]:
    if event_type not in {"CLAIMED", "ACQUIRED", "FINALIZED"}:
        _fail("claim ledger event type is invalid")
    result = {
        "schema": EVENT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "ledger_id": ledger_id,
        "sequence": sequence,
        "event_type": event_type,
        "row_id": claim["row_id"],
        "claim_id": claim["claim_id"],
        "claim_sha256": claim["claim_sha256"],
        "lease_token_sha256": lease_token_sha256,
        "raw_trace_sha256": raw_trace_sha256,
        "finalization_receipt_sha256": finalization_receipt_sha256,
    }
    result["event_sha256"] = canonical_sha256(result)
    return result


def _validate_event(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, EVENT_FIELDS, label="claim ledger event")
    if (
        value.get("schema") != EVENT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("event_type") not in {"CLAIMED", "ACQUIRED", "FINALIZED"}
        or not isinstance(value.get("row_id"), str)
        or not value["row_id"]
        or not isinstance(value.get("claim_id"), str)
        or not value["claim_id"]
        or not isinstance(value.get("sequence"), int)
        or isinstance(value.get("sequence"), bool)
        or value["sequence"] <= 0
    ):
        _fail("claim ledger event identity is invalid")
    for key in ("ledger_id", "claim_sha256", "event_sha256"):
        require_sha256(value.get(key), label=f"claim ledger event {key}")
    branch = value["event_type"]
    optional = {
        "lease_token_sha256": value.get("lease_token_sha256"),
        "raw_trace_sha256": value.get("raw_trace_sha256"),
        "finalization_receipt_sha256": value.get("finalization_receipt_sha256"),
    }
    expected_present = {
        "CLAIMED": set(),
        "ACQUIRED": {"lease_token_sha256"},
        "FINALIZED": {
            "lease_token_sha256",
            "raw_trace_sha256",
            "finalization_receipt_sha256",
        },
    }[branch]
    for key, item in optional.items():
        if key in expected_present:
            require_sha256(item, label=f"{branch} event {key}")
        elif item is not None:
            _fail(f"{branch} event carries an out-of-phase {key}")
    unsigned = dict(value)
    digest = unsigned.pop("event_sha256")
    if canonical_sha256(unsigned) != digest:
        _fail("claim ledger event digest does not match its content")
    return dict(value)


def _insert_event(connection: sqlite3.Connection, value: Mapping[str, Any]) -> None:
    event = _validate_event(value)
    connection.execute(
        "INSERT INTO journal(sequence, event_json, event_sha256) VALUES (?, ?, ?)",
        (
            event["sequence"],
            canonical_json_bytes(event).decode("ascii"),
            event["event_sha256"],
        ),
    )


def _next_sequence(connection: sqlite3.Connection) -> int:
    row = connection.execute("SELECT COALESCE(MAX(sequence), 0) + 1 FROM journal").fetchone()
    assert row is not None
    return int(row[0])


def initialize_claim_ledger(
    path: str | Path,
    *,
    roster: Mapping[str, Any],
    first_final_claims: Mapping[str, Any],
) -> dict[str, Any]:
    """Create one immutable claim census and its initial CLAIMED journal atomically."""

    from .claims import validate_first_final_claim_set

    claims = validate_first_final_claim_set(first_final_claims, roster=roster)
    roster_by_row = {str(row["row_id"]): row for row in roster["rows"]}
    resolved = _ledger_path(path)
    try:
        descriptor = os.open(resolved, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise ContractError("refusing to replace an existing first-final claim ledger") from exc
    os.close(descriptor)
    nonce = secrets.token_bytes(32)
    nonce_sha = canonical_sha256({"nonce_hex": nonce.hex()})
    ledger_id = canonical_sha256(
        {
            "schema": LEDGER_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "first_final_claim_set_sha256": claims["first_final_claim_set_sha256"],
            "confirmation_roster_sha256": claims["confirmation_roster_sha256"],
            "ledger_nonce_sha256": nonce_sha,
        }
    )
    connection = sqlite3.connect(str(resolved), timeout=60.0, isolation_level=None)
    try:
        connection.executescript(
            """
            PRAGMA foreign_keys = ON;
            PRAGMA synchronous = FULL;
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE claims (
                claim_order INTEGER NOT NULL UNIQUE,
                row_id TEXT PRIMARY KEY,
                claim_id TEXT NOT NULL UNIQUE,
                claim_sha256 TEXT NOT NULL UNIQUE,
                claim_json TEXT NOT NULL,
                block_id TEXT NOT NULL,
                order_within_block INTEGER NOT NULL CHECK(
                    order_within_block >= 0 AND order_within_block < 11
                ),
                status TEXT NOT NULL CHECK(status IN ('CLAIMED', 'FINALIZED')),
                lease_token TEXT,
                lease_token_sha256 TEXT UNIQUE,
                acquired_sequence INTEGER UNIQUE,
                raw_trace_json BLOB,
                raw_trace_sha256 TEXT UNIQUE,
                receipt_json TEXT,
                receipt_sha256 TEXT UNIQUE,
                finalized_sequence INTEGER UNIQUE
            );
            CREATE TABLE journal (
                sequence INTEGER PRIMARY KEY,
                event_json TEXT NOT NULL,
                event_sha256 TEXT NOT NULL UNIQUE
            );
            """
        )
        connection.execute("BEGIN IMMEDIATE")
        metadata = {
            "schema": LEDGER_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "ledger_id": ledger_id,
            "ledger_nonce_sha256": nonce_sha,
            "first_final_claim_set_sha256": claims["first_final_claim_set_sha256"],
            "confirmation_roster_sha256": claims["confirmation_roster_sha256"],
            "claim_count": "8448",
        }
        connection.executemany("INSERT INTO meta(key, value) VALUES (?, ?)", metadata.items())
        for index, claim in enumerate(claims["claims"]):
            connection.execute(
                """INSERT INTO claims(
                       claim_order, row_id, claim_id, claim_sha256, claim_json,
                       block_id, order_within_block, status
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, 'CLAIMED')""",
                (
                    index,
                    claim["row_id"],
                    claim["claim_id"],
                    claim["claim_sha256"],
                    canonical_json_bytes(claim).decode("ascii"),
                    roster_by_row[str(claim["row_id"])]["block_id"],
                    roster_by_row[str(claim["row_id"])]["order_within_block"],
                ),
            )
            _insert_event(
                connection,
                _event(
                    ledger_id=ledger_id,
                    sequence=index + 1,
                    event_type="CLAIMED",
                    claim=claim,
                ),
            )
        connection.execute("COMMIT")
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()
    return {
        "ledger_id": ledger_id,
        "first_final_claim_set_sha256": claims["first_final_claim_set_sha256"],
        "confirmation_roster_sha256": claims["confirmation_roster_sha256"],
        "claim_count": 8_448,
        "status": "CLAIM_LEDGER_INITIALIZED",
    }


def _lease_from_row(meta: Mapping[str, str], row: sqlite3.Row) -> dict[str, Any]:
    token = row["lease_token"]
    if not isinstance(token, str) or not token:
        _fail("claim ledger row does not carry an active lease")
    result = {
        "schema": LEASE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "ledger_id": meta["ledger_id"],
        "row_id": str(row["row_id"]),
        "claim_id": str(row["claim_id"]),
        "claim_sha256": str(row["claim_sha256"]),
        "lease_token": token,
        "acquired_event_sequence": int(row["acquired_sequence"]),
    }
    result["lease_receipt_sha256"] = canonical_sha256(result)
    return result


def validate_claim_lease(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, LEASE_FIELDS, label="first-final claim lease")
    token = value.get("lease_token")
    sequence = value.get("acquired_event_sequence")
    if (
        value.get("schema") != LEASE_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or not isinstance(value.get("row_id"), str)
        or not value["row_id"]
        or not isinstance(value.get("claim_id"), str)
        or not value["claim_id"]
        or not isinstance(token, str)
        or len(token) != 64
        or any(character not in "0123456789abcdef" for character in token)
        or not isinstance(sequence, int)
        or isinstance(sequence, bool)
        or sequence <= 8_448
    ):
        _fail("first-final claim lease identity is invalid")
    for key in ("ledger_id", "claim_sha256", "lease_receipt_sha256"):
        require_sha256(value.get(key), label=f"first-final claim lease {key}")
    unsigned = dict(value)
    digest = unsigned.pop("lease_receipt_sha256")
    if canonical_sha256(unsigned) != digest:
        _fail("first-final claim lease digest does not match its content")
    return dict(value)


def _acquire_claim(path: str | Path, *, row_id: str | None = None) -> dict[str, Any]:
    """Persist the only run lease for one eligible still-CLAIMED formal row."""

    connection = _connect(path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        meta = _meta(connection)
        if row_id is None:
            row = connection.execute(
                """SELECT candidate.* FROM claims AS candidate
                   WHERE candidate.status = 'CLAIMED'
                     AND candidate.lease_token IS NULL
                     AND NOT EXISTS (
                         SELECT 1 FROM claims AS predecessor
                         WHERE predecessor.block_id = candidate.block_id
                           AND predecessor.order_within_block
                               < candidate.order_within_block
                           AND predecessor.lease_token IS NULL
                     )
                   ORDER BY candidate.claim_order LIMIT 1"""
            ).fetchone()
        else:
            if not isinstance(row_id, str) or not row_id:
                _fail("claim acquisition row_id must be a non-empty string")
            row = connection.execute("SELECT * FROM claims WHERE row_id = ?", (row_id,)).fetchone()
        if row is None:
            _fail("no unacquired first-final claim is available")
        if row["status"] != "CLAIMED" or row["lease_token"] is not None:
            _fail("first-final claim was already acquired or finalized")
        missing_predecessors = connection.execute(
            """SELECT COUNT(*) FROM claims
               WHERE block_id = ? AND order_within_block < ? AND lease_token IS NULL""",
            (row["block_id"], row["order_within_block"]),
        ).fetchone()
        assert missing_predecessors is not None
        if int(missing_predecessors[0]) != 0:
            _fail("first-final claim violates the frozen within-block acquisition order")
        claim = json.loads(str(row["claim_json"]))
        token = secrets.token_hex(32)
        token_sha = canonical_sha256({"lease_token": token})
        sequence = _next_sequence(connection)
        _insert_event(
            connection,
            _event(
                ledger_id=meta["ledger_id"],
                sequence=sequence,
                event_type="ACQUIRED",
                claim=claim,
                lease_token_sha256=token_sha,
            ),
        )
        cursor = connection.execute(
            """UPDATE claims
               SET lease_token = ?, lease_token_sha256 = ?, acquired_sequence = ?
               WHERE row_id = ? AND status = 'CLAIMED' AND lease_token IS NULL""",
            (token, token_sha, sequence, row["row_id"]),
        )
        if cursor.rowcount != 1:
            _fail("claim acquisition lost its single-writer transaction")
        updated = connection.execute(
            "SELECT * FROM claims WHERE row_id = ?", (row["row_id"],)
        ).fetchone()
        assert updated is not None
        lease = _lease_from_row(meta, updated)
        connection.execute("COMMIT")
        return lease
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _finalize_claim(
    path: str | Path,
    *,
    lease: Mapping[str, Any],
    raw_trace: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically seal the first trace, receipt, journal event, and FINALIZED state."""

    from .claims import build_finalization_receipt, validate_first_final_claim

    frozen_lease = validate_claim_lease(lease)
    if not isinstance(raw_trace, Mapping):
        _fail("first-final raw trace must be an object")
    connection = _connect(path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        meta = _meta(connection)
        if frozen_lease["ledger_id"] != meta["ledger_id"]:
            _fail("claim lease belongs to a different create-once ledger")
        row = connection.execute(
            "SELECT * FROM claims WHERE row_id = ?", (frozen_lease["row_id"],)
        ).fetchone()
        if row is None:
            _fail("cannot finalize a row that was never claimed")
        if row["status"] != "CLAIMED" or row["raw_trace_sha256"] is not None:
            _fail("first-final claim is already finalized and cannot be replaced")
        if (
            row["lease_token"] != frozen_lease["lease_token"]
            or row["claim_id"] != frozen_lease["claim_id"]
            or row["claim_sha256"] != frozen_lease["claim_sha256"]
            or row["acquired_sequence"] != frozen_lease["acquired_event_sequence"]
        ):
            _fail("first-final finalization does not use the unique issued lease")
        if raw_trace.get("row_id") != row["row_id"]:
            _fail("first-final raw trace belongs to a different claimed row")
        claim = validate_first_final_claim(json.loads(str(row["claim_json"])))
        trace = dict(raw_trace)
        trace_bytes = canonical_json_bytes(trace)
        trace_sha = canonical_sha256(trace)
        receipt = build_finalization_receipt(claim=claim, raw_trace=trace)
        sequence = _next_sequence(connection)
        event = _event(
            ledger_id=meta["ledger_id"],
            sequence=sequence,
            event_type="FINALIZED",
            claim=claim,
            lease_token_sha256=str(row["lease_token_sha256"]),
            raw_trace_sha256=trace_sha,
            finalization_receipt_sha256=receipt["finalization_receipt_sha256"],
        )
        _insert_event(connection, event)
        cursor = connection.execute(
            """UPDATE claims
               SET status = 'FINALIZED', raw_trace_json = ?, raw_trace_sha256 = ?,
                   receipt_json = ?, receipt_sha256 = ?, finalized_sequence = ?
               WHERE row_id = ? AND status = 'CLAIMED' AND raw_trace_sha256 IS NULL""",
            (
                trace_bytes,
                trace_sha,
                canonical_json_bytes(receipt).decode("ascii"),
                receipt["finalization_receipt_sha256"],
                sequence,
                row["row_id"],
            ),
        )
        if cursor.rowcount != 1:
            _fail("first-final trace lost its atomic CLAIMED-to-FINALIZED transition")
        connection.execute("COMMIT")
        return receipt
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def run_claimed_trace(
    path: str | Path,
    *,
    compute: Callable[[str], Mapping[str, Any]],
    row_id: str | None = None,
) -> dict[str, Any]:
    """Acquire durably, call the runner once, then atomically seal its first trace.

    An exception after acquisition deliberately leaves an unresolved lease.  There is
    no recovery or second-compute API: without a step-level durable trace journal, a
    retry could selectively replace an unfavorable first model result.
    """

    if not callable(compute):
        _fail("first-final trace compute must be callable")
    lease = _acquire_claim(path, row_id=row_id)
    result = compute(str(lease["row_id"]))
    if not isinstance(result, Mapping):
        _fail("first-final trace computation returned a non-object result")
    return _finalize_claim(path, lease=lease, raw_trace=result)


def build_claim_ledger_snapshot(
    path: str | Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Export a canonical audit snapshot plus the atomically sealed private artifacts."""

    connection = _connect(path)
    try:
        connection.execute("BEGIN")
        meta = _meta(connection)
        claim_rows = list(connection.execute("SELECT * FROM claims ORDER BY row_id"))
        if len(claim_rows) != 8_448:
            _fail("claim ledger no longer contains the complete frozen claim census")
        events = [
            _validate_event(json.loads(str(row["event_json"])))
            for row in connection.execute("SELECT * FROM journal ORDER BY sequence")
        ]
        from .claims import validate_finalization_receipt

        traces: list[dict[str, Any]] = []
        receipts: list[dict[str, Any]] = []
        for row in claim_rows:
            if row["status"] != "FINALIZED":
                continue
            if any(
                row[field] is None
                for field in (
                    "raw_trace_json",
                    "raw_trace_sha256",
                    "receipt_json",
                    "receipt_sha256",
                    "finalized_sequence",
                )
            ):
                _fail("finalized claim ledger row is missing a sealed artifact")
            trace = json.loads(bytes(row["raw_trace_json"]))
            receipt = validate_finalization_receipt(json.loads(str(row["receipt_json"])))
            if canonical_sha256(trace) != row["raw_trace_sha256"]:
                _fail("sealed first-final trace bytes differ from their ledger digest")
            if receipt["finalization_receipt_sha256"] != row["receipt_sha256"]:
                _fail("sealed finalization receipt differs from its ledger digest")
            traces.append(trace)
            receipts.append(receipt)
        counts = Counter(str(row["status"]) for row in claim_rows)
        result = {
            "schema": SNAPSHOT_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "ledger_id": meta["ledger_id"],
            "first_final_claim_set_sha256": meta["first_final_claim_set_sha256"],
            "confirmation_roster_sha256": meta["confirmation_roster_sha256"],
            "claim_count": 8_448,
            "state_counts": {
                "CLAIMED": counts["CLAIMED"],
                "FINALIZED": counts["FINALIZED"],
            },
            "journal_event_count": len(events),
            "journal_entries": events,
            "finalization_receipt_set_sha256": canonical_sha256(receipts),
            "sealed_raw_trace_set_sha256": canonical_sha256(traces),
        }
        result["ledger_snapshot_sha256"] = canonical_sha256(result)
        connection.execute("COMMIT")
        return result, traces, receipts
    except Exception:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def validate_claim_ledger_snapshot(
    value: Mapping[str, Any],
    *,
    first_final_claims: Mapping[str, Any],
    roster: Mapping[str, Any],
    finalization_receipts: Sequence[Mapping[str, Any]],
    raw_traces: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay every CLAIMED -> ACQUIRED -> FINALIZED transition from the journal."""

    from .claims import (
        build_finalization_receipt,
        validate_finalization_receipt,
        validate_first_final_claim_set,
    )

    require_exact_fields(value, SNAPSHOT_FIELDS, label="first-final claim ledger snapshot")
    digest = require_sha256(value.get("ledger_snapshot_sha256"), label="claim ledger snapshot")
    unsigned = dict(value)
    unsigned.pop("ledger_snapshot_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("claim ledger snapshot digest does not match its content")
    claim_set = validate_first_final_claim_set(first_final_claims, roster=roster)
    if (
        value.get("schema") != SNAPSHOT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("first_final_claim_set_sha256") != claim_set["first_final_claim_set_sha256"]
        or value.get("confirmation_roster_sha256") != claim_set["confirmation_roster_sha256"]
        or value.get("claim_count") != 8_448
        or value.get("state_counts") != {"CLAIMED": 0, "FINALIZED": 8_448}
        or value.get("journal_event_count") != 25_344
    ):
        _fail("claim ledger snapshot is not one complete 8448-row transition census")
    require_sha256(value.get("ledger_id"), label="claim ledger identity")
    require_sha256(
        value.get("finalization_receipt_set_sha256"),
        label="claim ledger finalization receipt set",
    )
    require_sha256(
        value.get("sealed_raw_trace_set_sha256"),
        label="claim ledger sealed raw trace set",
    )
    events = value.get("journal_entries")
    if not isinstance(events, list) or len(events) != 25_344:
        _fail("claim ledger snapshot lacks its complete journal")
    validated_events = []
    for expected_sequence, event in enumerate(events, start=1):
        if not isinstance(event, Mapping):
            _fail("claim ledger journal contains a non-object event")
        frozen = _validate_event(event)
        if frozen["sequence"] != expected_sequence or frozen["ledger_id"] != value["ledger_id"]:
            _fail("claim ledger journal sequence or ledger identity changed")
        validated_events.append(frozen)
    if len({event["event_sha256"] for event in validated_events}) != 25_344:
        _fail("claim ledger journal contains duplicate event identities")

    claims_by_row = {str(claim["row_id"]): claim for claim in claim_set["claims"]}
    for expected_sequence, (claim, event) in enumerate(
        zip(claim_set["claims"], validated_events[:8_448], strict=True),
        start=1,
    ):
        if (
            event["sequence"] != expected_sequence
            or event["event_type"] != "CLAIMED"
            or event["row_id"] != claim["row_id"]
            or event["claim_id"] != claim["claim_id"]
            or event["claim_sha256"] != claim["claim_sha256"]
        ):
            _fail("claim ledger initial CLAIMED census differs from the frozen roster order")
    if any(event["event_type"] == "CLAIMED" for event in validated_events[8_448:]):
        _fail("claim ledger contains a late or duplicate CLAIMED event")

    receipts_by_row: dict[str, dict[str, Any]] = {}
    traces_by_row: dict[str, dict[str, Any]] = {}
    for receipt in finalization_receipts:
        if not isinstance(receipt, Mapping):
            _fail("claim ledger receipt census contains a non-object row")
        frozen = validate_finalization_receipt(receipt)
        row_id = str(frozen["row_id"])
        if row_id in receipts_by_row:
            _fail("claim ledger receipt census contains a duplicate row")
        receipts_by_row[row_id] = frozen
    for trace in raw_traces:
        if not isinstance(trace, Mapping):
            _fail("claim ledger trace census contains a non-object row")
        row_id = trace.get("row_id")
        if not isinstance(row_id, str) or row_id in traces_by_row:
            _fail("claim ledger trace census contains a malformed or duplicate row")
        traces_by_row[row_id] = dict(trace)
    if set(receipts_by_row) != set(claims_by_row) or set(traces_by_row) != set(claims_by_row):
        _fail("claim ledger snapshot, receipts, and traces have different formal censuses")

    by_row: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in validated_events:
        by_row[str(event["row_id"])].append(event)
    if set(by_row) != set(claims_by_row):
        _fail("claim ledger journal does not cover the frozen claim census")
    for row_id, claim in claims_by_row.items():
        chain = by_row[row_id]
        if [event["event_type"] for event in chain] != ["CLAIMED", "ACQUIRED", "FINALIZED"]:
            _fail("claim ledger row does not have exactly CLAIMED, ACQUIRED, FINALIZED")
        if not chain[0]["sequence"] < chain[1]["sequence"] < chain[2]["sequence"]:
            _fail("claim ledger row state transitions are out of temporal order")
        if any(
            event["claim_id"] != claim["claim_id"] or event["claim_sha256"] != claim["claim_sha256"]
            for event in chain
        ):
            _fail("claim ledger event chain binds a different frozen claim")
        if chain[1]["lease_token_sha256"] != chain[2]["lease_token_sha256"]:
            _fail("claim ledger finalization did not consume its unique acquisition lease")
        receipt = receipts_by_row[row_id]
        trace = traces_by_row[row_id]
        expected_receipt = build_finalization_receipt(claim=claim, raw_trace=trace)
        if (
            receipt != expected_receipt
            or chain[2]["lease_token_sha256"] is None
            or chain[2]["raw_trace_sha256"] != canonical_sha256(trace)
            or chain[2]["finalization_receipt_sha256"] != receipt["finalization_receipt_sha256"]
        ):
            _fail("claim ledger FINALIZED event does not bind its sealed trace and receipt")

    acquisition_events = [event for event in validated_events if event["event_type"] == "ACQUIRED"]
    lease_digests = [str(event["lease_token_sha256"]) for event in acquisition_events]
    if len(set(lease_digests)) != 8_448:
        _fail("claim ledger reused an acquisition lease across formal rows")
    roster_by_block: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in roster["rows"]:
        roster_by_block[str(row["block_id"])].append(row)
    if len(roster_by_block) != 768:
        _fail("claim ledger audit did not receive 768 complete roster blocks")
    acquired_sequence_by_row = {
        row_id: next(event["sequence"] for event in chain if event["event_type"] == "ACQUIRED")
        for row_id, chain in by_row.items()
    }
    for block in roster_by_block.values():
        frozen_order = sorted(block, key=lambda row: int(row["order_within_block"]))
        if [row["order_within_block"] for row in frozen_order] != list(range(11)):
            _fail("claim ledger roster block does not contain order 0 through 10")
        acquisition_order = [acquired_sequence_by_row[str(row["row_id"])] for row in frozen_order]
        if acquisition_order != sorted(acquisition_order):
            _fail("claim ledger violated the frozen within-block acquisition order")

    ordered_rows = sorted(claims_by_row)
    ordered_receipts = [receipts_by_row[row_id] for row_id in ordered_rows]
    ordered_traces = [traces_by_row[row_id] for row_id in ordered_rows]
    if value.get("finalization_receipt_set_sha256") != canonical_sha256(
        ordered_receipts
    ) or value.get("sealed_raw_trace_set_sha256") != canonical_sha256(ordered_traces):
        _fail("claim ledger snapshot set digests do not match the sealed artifacts")
    return dict(value)


__all__ = [
    "EVENT_FIELDS",
    "EVENT_SCHEMA",
    "LEASE_FIELDS",
    "LEASE_SCHEMA",
    "SNAPSHOT_FIELDS",
    "SNAPSHOT_SCHEMA",
    "build_claim_ledger_snapshot",
    "initialize_claim_ledger",
    "run_claimed_trace",
    "validate_claim_ledger_snapshot",
]
