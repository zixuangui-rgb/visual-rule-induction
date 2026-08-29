"""Bind acquisition bytes to the frozen Reader loads and every model call."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from switchdoor_ab.reader import ReaderTimeoutError, reader_prompt

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    read_json,
    read_jsonl,
    require_exact_fields,
    require_sha256,
)

PANELS = {
    "bridge": {"rows": 6, "calls_by_seed": {"0": 2, "1": 2, "2": 2}},
    "formal": {"rows": 384, "calls_by_seed": {"0": 256, "1": 256, "2": 256}},
}

CALL_FIELDS = {
    "schema",
    "reader_seed",
    "call_ordinal",
    "query_id",
    "query_point",
    "event_ledger_sha256",
    "prompt_sha256",
    "raw_output_sha256",
    "generation_status",
    "worker_load_receipt_sha256",
    "worker_load_count_after_query",
    "query_claim_sha256",
    "query_final_sha256",
    "reader_call_receipt_sha256",
    "max_new_tokens",
    "hard_timeout_seconds",
    "temperature",
    "do_sample",
    "semantic_retries",
}


def jsonl_rows_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    return hashlib.sha256(
        b"".join(canonical_json_bytes(dict(row)) + b"\n" for row in rows)
    ).hexdigest()


def _unique_receipts(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_digest = {canonical_sha256(dict(value)): dict(value) for value in values}
    return [by_digest[digest] for digest in sorted(by_digest)]


def _durable_write_new(path: Path, value: Mapping[str, Any]) -> None:
    """Create one append-only journal leaf and fsync it before returning."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(dict(value)) + b"\n"
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise ContractError(f"Reader query journal leaf already exists: {path.name}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except OSError as exc:
        raise InfrastructureError("cannot durably write the Reader query journal") from exc


def _ensure_journal_marker(root: Path) -> None:
    marker_path = root / "journal-marker.json"
    expected = {
        "schema": "switchdoor-stage5-reader-query-journal-marker-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
    }
    if not marker_path.exists():
        try:
            _durable_write_new(marker_path, expected)
        except ContractError:
            if not marker_path.is_file():
                raise
    if read_json(marker_path) != expected:
        raise ContractError("Reader query journal marker belongs to another protocol")


def _validate_journal_marker(root: Path) -> None:
    marker = read_json(root / "journal-marker.json")
    expected = {
        "schema": "switchdoor-stage5-reader-query-journal-marker-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
    }
    if marker != expected:
        raise ContractError("Reader query journal marker belongs to another protocol")


def _claim_value(
    *,
    panel: str,
    reader_seed: int,
    query_id: str,
    query_point: str,
    event_ledger_sha256: str,
    prompt_sha256: str,
) -> dict[str, Any]:
    return {
        "schema": "switchdoor-stage5-reader-query-claim-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "panel": panel,
        "reader_seed": reader_seed,
        "query_id": query_id,
        "query_point": query_point,
        "event_ledger_sha256": event_ledger_sha256,
        "prompt_sha256": prompt_sha256,
    }


def registered_reader_query_id(
    *, panel: str, root_id: str, mapping: str, reader_seed: int, query_point: str
) -> str:
    if panel not in PANELS or reader_seed not in {0, 1, 2}:
        raise ContractError("Reader query identity is outside the registered panel")
    return canonical_sha256(
        {
            "panel": panel,
            "root_id": root_id,
            "mapping": mapping,
            "reader_seed": reader_seed,
            "query_point": query_point,
        }
    )


def _final_value(
    *,
    claim_sha256: str,
    generation_status: str,
    raw_output: str | None,
    raw_output_sha256: str | None,
    worker_load_receipt: Mapping[str, Any],
    worker_load_count_after_query: int,
) -> dict[str, Any]:
    return {
        "schema": "switchdoor-stage5-reader-query-final-v1",
        "claim_sha256": claim_sha256,
        "generation_status": generation_status,
        "raw_output": raw_output,
        "raw_output_sha256": raw_output_sha256,
        "worker_load_receipt": dict(worker_load_receipt),
        "worker_load_count_after_query": worker_load_count_after_query,
    }


class AttestedReader:
    """Official runner with durable pre-send claims and exact result reuse."""

    def __init__(
        self,
        reader: Any,
        *,
        reader_seed: int,
        panel: str,
        query_journal: str | Path,
    ) -> None:
        if reader_seed not in {0, 1, 2} or panel not in PANELS:
            raise ContractError("Reader attestation identity is outside the registered roster")
        reader_config = load_config()["reader"]
        expected_generation_contract = {
            "max_new_tokens": int(reader_config["max_new_tokens"]),
            "hard_timeout_seconds": float(reader_config["wall_clock_timeout_seconds"]),
            "temperature": 0,
            "do_sample": False,
            "semantic_retries": 0,
        }
        actual_generation_contract = getattr(reader, "generation_contract", None)
        if (
            not isinstance(actual_generation_contract, Mapping)
            or dict(actual_generation_contract) != expected_generation_contract
        ):
            raise ContractError("Reader backend generation contract differs from Stage 5")
        self._reader = reader
        self.reader_seed = reader_seed
        self.panel = panel
        self.query_journal = Path(query_journal)
        _ensure_journal_marker(self.query_journal)
        self.call_attestations: list[dict[str, Any]] = []
        self._journal_load_receipts: dict[str, dict[str, Any]] = {}
        self._prior_worker_load_count = 0
        self.generation_contract = expected_generation_contract

    @property
    def load_receipts(self) -> list[dict[str, Any]]:
        live = getattr(self._reader, "load_receipts", None)
        if not isinstance(live, list) or any(not isinstance(item, Mapping) for item in live):
            raise ContractError("Reader proxy lacks worker load receipts")
        combined = dict(self._journal_load_receipts)
        combined.update({canonical_sha256(dict(item)): dict(item) for item in live})
        return [combined[digest] for digest in sorted(combined)]

    @property
    def worker_load_count(self) -> int:
        live = getattr(self._reader, "load_receipts", None)
        if not isinstance(live, list):
            raise ContractError("Reader proxy lacks worker load receipts")
        return self._prior_worker_load_count + len(live)

    def _paths(self, query_id: str) -> tuple[Path, Path]:
        seed_root = self.query_journal / self.panel / f"seed-{self.reader_seed}"
        return seed_root / f"{query_id}.claim.json", seed_root / f"{query_id}.final.json"

    def _latest_live_load(self) -> dict[str, Any]:
        receipts = getattr(self._reader, "load_receipts", None)
        if not isinstance(receipts, list) or not receipts or not isinstance(receipts[-1], Mapping):
            raise ContractError("Reader query lacks its worker load receipt")
        return dict(receipts[-1])

    def _record(
        self,
        events: Sequence[Any],
        *,
        query_id: str,
        query_point: str,
        generation_status: str,
        raw_output_sha256: str | None,
        load_receipt: Mapping[str, Any],
        load_count: int,
        claim_sha256: str,
        final_sha256: str,
    ) -> None:
        self.call_attestations.append(
            {
                "schema": "switchdoor-stage5-reader-call-attestation-v1",
                "reader_seed": self.reader_seed,
                "call_ordinal": len(self.call_attestations),
                "query_id": query_id,
                "query_point": query_point,
                "event_ledger_sha256": canonical_sha256(
                    [event.to_model_dict() for event in events]
                ),
                "prompt_sha256": hashlib.sha256(reader_prompt(events).encode("utf-8")).hexdigest(),
                "raw_output_sha256": raw_output_sha256,
                "generation_status": generation_status,
                "worker_load_receipt_sha256": canonical_sha256(dict(load_receipt)),
                "worker_load_count_after_query": load_count,
                "query_claim_sha256": claim_sha256,
                "query_final_sha256": final_sha256,
                **self.generation_contract,
            }
        )

    def _reuse_final(
        self,
        *,
        events: Sequence[Any],
        query_id: str,
        query_point: str,
        claim: Mapping[str, Any],
        claim_path: Path,
        final_path: Path,
    ) -> str:
        stored_claim = read_json(claim_path)
        final = read_json(final_path)
        if stored_claim != dict(claim):
            raise ContractError("Reader query journal claim differs from the registered query")
        require_exact_fields(
            final,
            {
                "schema",
                "claim_sha256",
                "generation_status",
                "raw_output",
                "raw_output_sha256",
                "worker_load_receipt",
                "worker_load_count_after_query",
            },
            label="Reader query journal final",
        )
        raw = final.get("raw_output")
        raw_sha256 = final.get("raw_output_sha256")
        load_receipt = final.get("worker_load_receipt")
        load_count = final.get("worker_load_count_after_query")
        status = final.get("generation_status")
        if (
            final.get("schema") != "switchdoor-stage5-reader-query-final-v1"
            or final.get("claim_sha256") != canonical_sha256(dict(claim))
            or status not in {"ok", "timeout"}
            or not isinstance(load_receipt, Mapping)
            or not isinstance(load_count, int)
            or isinstance(load_count, bool)
            or load_count < 1
            or (status == "timeout") != (raw is None and raw_sha256 is None)
            or (
                status == "ok"
                and (
                    not isinstance(raw, str)
                    or hashlib.sha256(raw.encode("utf-8")).hexdigest()
                    != require_sha256(raw_sha256, label="journal raw output")
                )
            )
        ):
            raise ContractError("Reader query journal final is malformed")
        load_digest = canonical_sha256(dict(load_receipt))
        self._journal_load_receipts[load_digest] = dict(load_receipt)
        self._prior_worker_load_count = max(self._prior_worker_load_count, load_count)
        self._record(
            events,
            query_id=query_id,
            query_point=query_point,
            generation_status=str(status),
            raw_output_sha256=raw_sha256,
            load_receipt=load_receipt,
            load_count=load_count,
            claim_sha256=canonical_sha256(dict(claim)),
            final_sha256=canonical_sha256(final),
        )
        if status == "timeout":
            raise ReaderTimeoutError("reused registered hard-timeout outcome")
        assert isinstance(raw, str)
        return raw

    def generate_attested(self, events: Sequence[Any], *, query_point: str, query_id: str) -> str:
        require_sha256(query_id, label="Reader registered query identity")
        event_sha256 = canonical_sha256([event.to_model_dict() for event in events])
        prompt_sha256 = hashlib.sha256(reader_prompt(events).encode("utf-8")).hexdigest()
        claim = _claim_value(
            panel=self.panel,
            reader_seed=self.reader_seed,
            query_id=query_id,
            query_point=query_point,
            event_ledger_sha256=event_sha256,
            prompt_sha256=prompt_sha256,
        )
        claim_path, final_path = self._paths(query_id)
        if final_path.exists():
            if not claim_path.is_file():
                raise ContractError("Reader query final exists without its durable claim")
            return self._reuse_final(
                events=events,
                query_id=query_id,
                query_point=query_point,
                claim=claim,
                claim_path=claim_path,
                final_path=final_path,
            )
        if claim_path.exists():
            raise InfrastructureError(
                "Reader query has a durable unresolved claim; resampling is forbidden"
            )
        claimed_generate = getattr(self._reader, "generate_with_claim", None)
        if not callable(claimed_generate):
            raise ContractError("official Reader lacks atomic pre-send claim support")
        claim_sha256 = canonical_sha256(claim)
        callback_count = 0

        def before_send() -> None:
            nonlocal callback_count
            callback_count += 1
            if callback_count != 1:
                raise ContractError("Reader pre-send claim callback repeated")
            _durable_write_new(claim_path, claim)

        def require_atomic_claim() -> None:
            if callback_count != 1 or not claim_path.is_file() or read_json(claim_path) != claim:
                if callback_count == 0 and not claim_path.exists():
                    _durable_write_new(claim_path, claim)
                raise ContractError("Reader backend did not persist exactly one pre-send claim")

        try:
            raw = claimed_generate(events, before_send)
        except ReaderTimeoutError:
            require_atomic_claim()
            load_receipt = self._latest_live_load()
            final = _final_value(
                claim_sha256=claim_sha256,
                generation_status="timeout",
                raw_output=None,
                raw_output_sha256=None,
                worker_load_receipt=load_receipt,
                worker_load_count_after_query=self.worker_load_count,
            )
            _durable_write_new(final_path, final)
            self._record(
                events,
                query_id=query_id,
                query_point=query_point,
                generation_status="timeout",
                raw_output_sha256=None,
                load_receipt=load_receipt,
                load_count=self.worker_load_count,
                claim_sha256=claim_sha256,
                final_sha256=canonical_sha256(final),
            )
            raise
        require_atomic_claim()
        if not isinstance(raw, str):
            raise ContractError("Reader returned a non-string model output")
        raw_sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        load_receipt = self._latest_live_load()
        final = _final_value(
            claim_sha256=claim_sha256,
            generation_status="ok",
            raw_output=raw,
            raw_output_sha256=raw_sha256,
            worker_load_receipt=load_receipt,
            worker_load_count_after_query=self.worker_load_count,
        )
        _durable_write_new(final_path, final)
        self._record(
            events,
            query_id=query_id,
            query_point=query_point,
            generation_status="ok",
            raw_output_sha256=raw_sha256,
            load_receipt=load_receipt,
            load_count=self.worker_load_count,
            claim_sha256=claim_sha256,
            final_sha256=canonical_sha256(final),
        )
        return raw

    def generate(self, _events: Sequence[Any]) -> str:
        raise ContractError("official Stage 5 Reader calls require a registered query point")

    def close(self) -> None:
        self._reader.close()


def _seed(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value not in {0, 1, 2}:
        raise ContractError("acquisition Reader seed is malformed")
    return value


def _expected_call(
    *, query_id: str, seed: int, query_point: str, events: Any, receipt: Any
) -> dict[str, Any]:
    if not isinstance(events, list) or not isinstance(receipt, Mapping):
        raise ContractError("acquisition Reader call or event ledger is malformed")
    prompt_sha256 = require_sha256(receipt.get("prompt_sha256"), label="acquisition Reader prompt")
    raw_sha256 = receipt.get("raw_output_sha256")
    raw = receipt.get("raw_output")
    outcome = receipt.get("outcome")
    if not isinstance(outcome, str):
        raise ContractError("acquisition Reader outcome is malformed")
    generation_status = "timeout" if outcome == "timeout" else "ok"
    if generation_status == "timeout":
        if raw_sha256 is not None or raw is not None:
            raise ContractError("timeout acquisition unexpectedly contains model bytes")
    else:
        raw_sha256 = require_sha256(raw_sha256, label="acquisition Reader raw output")
        if (
            not isinstance(raw, str)
            or hashlib.sha256(raw.encode("utf-8")).hexdigest() != raw_sha256
        ):
            raise ContractError("acquisition Reader raw output hash is inconsistent")
    return {
        "reader_seed": seed,
        "query_id": query_id,
        "query_point": query_point,
        "event_ledger_sha256": canonical_sha256(events),
        "prompt_sha256": prompt_sha256,
        "raw_output_sha256": raw_sha256,
        "generation_status": generation_status,
        "reader_call_receipt_sha256": canonical_sha256(dict(receipt)),
        "_raw_output": raw,
    }


def _expected_calls_by_seed(
    panel: str, rows: Sequence[Mapping[str, Any]]
) -> dict[int, list[dict[str, Any]]]:
    registered = PANELS[panel]
    if len(rows) != registered["rows"]:
        raise ContractError("Reader execution receipt row denominator changed")
    result: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for row in rows:
        seed = _seed(row.get("reader_seed"))
        root_id = row.get("root_id")
        mapping = row.get("mapping")
        if not isinstance(root_id, str) or not isinstance(mapping, str):
            raise ContractError("acquisition Reader query identity is malformed")
        if panel == "formal":
            pairs = (
                ("pre_evidence", row.get("pre_events"), row.get("pre_reader_call")),
                (
                    "post_informative_interact",
                    row.get("post_events"),
                    row.get("post_reader_call"),
                ),
            )
        else:
            pairs = (("bridge_post", row.get("post_events"), row.get("reader_call")),)
        for query_point, events, receipt in pairs:
            result[seed].append(
                _expected_call(
                    query_id=registered_reader_query_id(
                        panel=panel,
                        root_id=root_id,
                        mapping=mapping,
                        reader_seed=seed,
                        query_point=query_point,
                    ),
                    seed=seed,
                    query_point=query_point,
                    events=events,
                    receipt=receipt,
                )
            )
    if {str(seed): len(calls) for seed, calls in result.items()} != registered["calls_by_seed"]:
        raise ContractError("Reader calls do not close the registered seed denominator")
    return result


def _validate_call_static(value: Mapping[str, Any], *, seed: int, call_cap: int) -> None:
    require_exact_fields(value, CALL_FIELDS, label="Reader call attestation")
    reader_config = load_config()["reader"]
    raw_sha256 = value.get("raw_output_sha256")
    load_count = value.get("worker_load_count_after_query")
    call_ordinal = value.get("call_ordinal")
    max_new_tokens = value.get("max_new_tokens")
    hard_timeout_seconds = value.get("hard_timeout_seconds")
    temperature = value.get("temperature")
    semantic_retries = value.get("semantic_retries")
    if raw_sha256 is not None:
        require_sha256(raw_sha256, label="Reader attested raw output")
    if (
        value.get("schema") != "switchdoor-stage5-reader-call-attestation-v1"
        or not isinstance(value.get("reader_seed"), int)
        or isinstance(value.get("reader_seed"), bool)
        or value.get("reader_seed") != seed
        or not isinstance(call_ordinal, int)
        or isinstance(call_ordinal, bool)
        or not 0 <= call_ordinal < call_cap
        or value.get("query_point")
        not in {"pre_evidence", "post_informative_interact", "bridge_post"}
        or value.get("generation_status") not in {"ok", "timeout"}
        or (value.get("generation_status") == "timeout") != (raw_sha256 is None)
        or not isinstance(load_count, int)
        or isinstance(load_count, bool)
        or not 1 <= load_count <= call_cap
        or not isinstance(max_new_tokens, int)
        or isinstance(max_new_tokens, bool)
        or max_new_tokens != reader_config["max_new_tokens"]
        or not isinstance(hard_timeout_seconds, float)
        or hard_timeout_seconds != float(reader_config["wall_clock_timeout_seconds"])
        or not isinstance(temperature, int)
        or isinstance(temperature, bool)
        or temperature != 0
        or value.get("do_sample") is not False
        or not isinstance(semantic_retries, int)
        or isinstance(semantic_retries, bool)
        or semantic_retries != 0
    ):
        raise ContractError("Reader call attestation changed the generation contract")
    for field in (
        "event_ledger_sha256",
        "prompt_sha256",
        "query_id",
        "worker_load_receipt_sha256",
        "reader_call_receipt_sha256",
        "query_claim_sha256",
        "query_final_sha256",
    ):
        require_sha256(value.get(field), label=f"Reader call attestation {field}")


def _validate_call_roster(
    *,
    panel: str,
    rows: Sequence[Mapping[str, Any]],
    attestations: Mapping[str, Any],
    load_receipts: Mapping[int, Mapping[str, Mapping[str, Any]]],
    journal_root: Path,
) -> dict[str, int]:
    expected = _expected_calls_by_seed(panel, rows)
    _validate_journal_marker(journal_root)
    if set(attestations) != {"0", "1", "2"}:
        raise ContractError("Reader call attestation seed roster changed")
    counts: dict[str, int] = {}
    for seed in range(3):
        actual = attestations.get(str(seed))
        if not isinstance(actual, list) or len(actual) != len(expected[seed]):
            raise ContractError("Reader call attestation denominator changed")
        counts[str(seed)] = len(actual)
        expected_by_id = {str(item["query_id"]): item for item in expected[seed]}
        if len(expected_by_id) != len(expected[seed]):
            raise ContractError("registered Reader query identities are not unique")
        seed_root = journal_root / panel / f"seed-{seed}"
        expected_claim_files = {f"{query_id}.claim.json" for query_id in expected_by_id}
        expected_final_files = {f"{query_id}.final.json" for query_id in expected_by_id}
        if {path.name for path in seed_root.glob("*.claim.json")} != expected_claim_files or {
            path.name for path in seed_root.glob("*.final.json")
        } != expected_final_files:
            raise ContractError(
                "Reader query journal leaf roster is incomplete or contains extra keys"
            )
        observed_ids: set[str] = set()
        observed_ordinals: set[int] = set()
        for observed in actual:
            if not isinstance(observed, Mapping):
                raise ContractError("Reader call attestation is malformed")
            _validate_call_static(observed, seed=seed, call_cap=len(expected[seed]))
            call_ordinal = int(observed["call_ordinal"])
            if call_ordinal in observed_ordinals:
                raise ContractError("Reader call attestation ordinals are not unique")
            observed_ordinals.add(call_ordinal)
            query_id = str(observed["query_id"])
            if query_id in observed_ids or query_id not in expected_by_id:
                raise ContractError("Reader call attestation query roster changed")
            observed_ids.add(query_id)
            registered = expected_by_id[query_id]
            public_registered = {
                key: item for key, item in registered.items() if not key.startswith("_")
            }
            if any(observed.get(key) != item for key, item in public_registered.items()):
                raise ContractError("Reader call attestation does not match acquisition bytes")
            load_digest = observed.get("worker_load_receipt_sha256")
            if load_digest not in load_receipts[seed]:
                raise ContractError("Reader call is not bound to a validated worker load")
            load_count = int(observed["worker_load_count_after_query"])
            claim = _claim_value(
                panel=panel,
                reader_seed=seed,
                query_id=query_id,
                query_point=str(registered["query_point"]),
                event_ledger_sha256=str(registered["event_ledger_sha256"]),
                prompt_sha256=str(registered["prompt_sha256"]),
            )
            claim_sha256 = canonical_sha256(claim)
            if observed.get("query_claim_sha256") != claim_sha256:
                raise ContractError("Reader call is not bound to its durable pre-send claim")
            final = _final_value(
                claim_sha256=claim_sha256,
                generation_status=str(registered["generation_status"]),
                raw_output=registered["_raw_output"],
                raw_output_sha256=registered["raw_output_sha256"],
                worker_load_receipt=load_receipts[seed][str(load_digest)],
                worker_load_count_after_query=load_count,
            )
            if observed.get("query_final_sha256") != canonical_sha256(final):
                raise ContractError("Reader call differs from its durable finalized result")
            stored_claim = read_json(seed_root / f"{query_id}.claim.json")
            stored_final = read_json(seed_root / f"{query_id}.final.json")
            if stored_claim != claim or stored_final != final:
                raise ContractError("Reader query journal differs from its acquisition bytes")
        if observed_ids != set(expected_by_id):
            raise ContractError("Reader call attestation query roster is incomplete")
        if observed_ordinals != set(range(len(expected[seed]))):
            raise ContractError("Reader call attestation ordinal roster is incomplete")
    return counts


def build_reader_execution_receipt(
    *,
    panel: str,
    rows: Sequence[Mapping[str, Any]],
    readers: Mapping[int, Any],
) -> dict[str, Any]:
    registered = PANELS.get(panel)
    if registered is None:
        raise ContractError("Reader execution receipt names an unknown panel")
    if set(readers) != {0, 1, 2}:
        raise ContractError("Reader execution receipt requires all three Reader seeds")
    load_counts: dict[str, int] = {}
    unique: dict[str, list[dict[str, Any]]] = {}
    call_attestations: dict[str, list[dict[str, Any]]] = {}
    load_receipts_by_digest: dict[int, dict[str, Mapping[str, Any]]] = {}
    journal_roots: set[Path] = set()
    for seed in range(3):
        raw_loads = getattr(readers[seed], "load_receipts", None)
        raw_calls = getattr(readers[seed], "call_attestations", None)
        if (
            not isinstance(raw_loads, list)
            or not raw_loads
            or any(not isinstance(item, Mapping) for item in raw_loads)
            or not isinstance(raw_calls, list)
        ):
            raise ContractError("Reader execution lacks load or call attestations")
        load_count = getattr(readers[seed], "worker_load_count", len(raw_loads))
        if not isinstance(load_count, int) or isinstance(load_count, bool):
            raise ContractError("Reader worker-load count is malformed")
        load_counts[str(seed)] = load_count
        unique[str(seed)] = _unique_receipts(raw_loads)
        load_receipts_by_digest[seed] = {canonical_sha256(item): item for item in unique[str(seed)]}
        call_attestations[str(seed)] = [dict(item) for item in raw_calls]
        raw_journal_root = getattr(readers[seed], "query_journal", None)
        if raw_journal_root is None:
            raise ContractError("Reader execution lacks its durable query journal")
        journal_roots.add(Path(raw_journal_root).resolve())
    if len(journal_roots) != 1:
        raise ContractError("Reader seeds used different query journals")
    journal_root = next(iter(journal_roots))
    expected = _expected_calls_by_seed(panel, rows)
    for seed in range(3):
        if len(call_attestations[str(seed)]) != len(expected[seed]):
            raise ContractError("Reader execution did not attest every registered call")
        expected_by_id = {str(item["query_id"]): item for item in expected[seed]}
        for observed in call_attestations[str(seed)]:
            registered_call = expected_by_id.get(str(observed.get("query_id")))
            if registered_call is None:
                raise ContractError("Reader execution attested an unregistered query")
            observed["reader_call_receipt_sha256"] = registered_call["reader_call_receipt_sha256"]
    call_counts = _validate_call_roster(
        panel=panel,
        rows=rows,
        attestations=call_attestations,
        load_receipts=load_receipts_by_digest,
        journal_root=journal_root,
    )
    if call_counts != registered["calls_by_seed"] or any(
        max(item["worker_load_count_after_query"] for item in call_attestations[str(seed)])
        != load_counts[str(seed)]
        for seed in range(3)
    ):
        raise ContractError("Reader execution call denominator changed")
    return {
        "schema": "switchdoor-stage5-reader-execution-receipt-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "panel": panel,
        "acquisition_file_sha256": jsonl_rows_sha256(rows),
        "acquisition_rows": len(rows),
        "reader_call_count_by_seed": call_counts,
        "worker_load_count_by_seed": load_counts,
        "unique_worker_load_receipts_by_seed": unique,
        "call_attestations_by_seed": call_attestations,
        "optimizer_updates": 0,
    }


def _validate_load_receipt(
    value: Mapping[str, Any], *, seed: int, reader_source: Mapping[str, Any]
) -> None:
    adapters = reader_source.get("adapters")
    if not isinstance(adapters, Mapping) or not isinstance(adapters.get(seed), Mapping):
        raise ContractError("validated Reader source lacks a seed adapter")
    expected_adapter = adapters[seed].get("tree_sha256")
    expected_identity = reader_source.get("base_model_identity")
    expected_prompt = reader_source.get("reader_prompt_sha256")
    if (
        value.get("base_model_identity") != expected_identity
        or value.get("base_model_verified_identity") != expected_identity
        or value.get("reader_adapter_tree_sha256") != expected_adapter
        or value.get("reader_prompt_sha256") != expected_prompt
        or value.get("training_mode") is not False
        or not isinstance(value.get("requires_grad_parameter_count"), int)
        or isinstance(value.get("requires_grad_parameter_count"), bool)
        or value.get("requires_grad_parameter_count") != 0
        or not isinstance(value.get("optimizer_steps"), int)
        or isinstance(value.get("optimizer_steps"), bool)
        or value.get("optimizer_steps") != 0
        or not isinstance(value.get("device"), str)
        or not value.get("device")
        or not isinstance(value.get("parameter_dtypes"), list)
        or not value.get("parameter_dtypes")
        or any(not isinstance(item, str) or not item for item in value["parameter_dtypes"])
    ):
        raise ContractError("Reader worker load receipt is not the frozen seed model")


def validate_reader_execution_receipt(
    receipt_path: str | Path,
    *,
    panel: str,
    acquisitions_path: str | Path,
    reader_source: Mapping[str, Any],
    journal_root: str | Path,
) -> str:
    registered = PANELS.get(panel)
    if registered is None:
        raise ContractError("Reader execution receipt names an unknown panel")
    value = read_json(receipt_path)
    require_exact_fields(
        value,
        {
            "schema",
            "protocol_id",
            "scientific_config_sha256",
            "panel",
            "acquisition_file_sha256",
            "acquisition_rows",
            "reader_call_count_by_seed",
            "worker_load_count_by_seed",
            "unique_worker_load_receipts_by_seed",
            "call_attestations_by_seed",
            "optimizer_updates",
        },
        label="Reader execution receipt",
    )
    acquisition_sha256 = require_sha256(
        value.get("acquisition_file_sha256"), label="Reader acquisition file"
    )
    if (
        value.get("schema") != "switchdoor-stage5-reader-execution-receipt-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("panel") != panel
        or acquisition_sha256 != file_sha256(acquisitions_path)
        or value.get("acquisition_rows") != registered["rows"]
        or not isinstance(value.get("optimizer_updates"), int)
        or isinstance(value.get("optimizer_updates"), bool)
        or value.get("optimizer_updates") != 0
    ):
        raise ContractError("Reader execution receipt does not bind this acquisition panel")
    rows = read_jsonl(acquisitions_path)
    counts = value.get("worker_load_count_by_seed")
    unique = value.get("unique_worker_load_receipts_by_seed")
    attestations = value.get("call_attestations_by_seed")
    if (
        not isinstance(counts, Mapping)
        or not isinstance(unique, Mapping)
        or not isinstance(attestations, Mapping)
    ):
        raise ContractError("Reader execution roster is malformed")
    if set(counts) != {"0", "1", "2"} or set(unique) != {"0", "1", "2"}:
        raise ContractError("Reader execution seed roster changed")
    load_receipts_by_digest: dict[int, dict[str, Mapping[str, Any]]] = {}
    for seed in range(3):
        count = counts.get(str(seed))
        receipts = unique.get(str(seed))
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
            or count > registered["calls_by_seed"][str(seed)]
            or not isinstance(receipts, list)
            or not receipts
            or len(receipts) > count
            or any(not isinstance(item, Mapping) for item in receipts)
        ):
            raise ContractError("Reader worker load count or receipt roster is invalid")
        load_receipts_by_digest[seed] = {}
        for receipt in receipts:
            _validate_load_receipt(receipt, seed=seed, reader_source=reader_source)
            load_receipts_by_digest[seed][canonical_sha256(dict(receipt))] = receipt
    derived_counts = _validate_call_roster(
        panel=panel,
        rows=rows,
        attestations=attestations,
        load_receipts=load_receipts_by_digest,
        journal_root=Path(journal_root).resolve(),
    )
    if (
        value.get("reader_call_count_by_seed") != derived_counts
        or derived_counts != registered["calls_by_seed"]
        or any(
            max(item["worker_load_count_after_query"] for item in attestations[str(seed)])
            != counts[str(seed)]
            for seed in range(3)
        )
    ):
        raise ContractError("Reader call count was not derived from attestations")
    return file_sha256(receipt_path)


__all__ = [
    "AttestedReader",
    "build_reader_execution_receipt",
    "jsonl_rows_sha256",
    "registered_reader_query_id",
    "validate_reader_execution_receipt",
]
