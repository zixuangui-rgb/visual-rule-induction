"""Durable first-outcome journal and receipt for official JEPA decision runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    file_sha256,
    read_json,
    read_jsonl,
    require_exact_fields,
    require_sha256,
)
from .reader_execution import _durable_write_new, jsonl_rows_sha256

PANELS = {"bridge": 24, "formal": 3072}
CLAIM_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "panel",
    "decision_id",
    "acquisition_id",
    "root_id",
    "mapping",
    "reader_seed",
    "stack_id",
    "arm_id",
    "execution_index",
    "typed_rule",
    "rule_input_source",
    "predictor_route",
    "checkpoint_binding_sha256",
    "current_frame_sha256",
}
ATTESTATION_FIELDS = {
    "decision_id",
    "claim_sha256",
    "final_sha256",
    "decision_row_sha256",
}


def decision_claim(
    *,
    panel: str,
    decision_id: str,
    acquisition_id: str,
    root_id: str,
    mapping: str,
    reader_seed: int,
    stack_id: str,
    arm_id: str,
    execution_index: int,
    typed_rule: str,
    rule_input_source: str,
    predictor_route: str,
    checkpoint_binding_sha256: str,
    current_frame_sha256: str,
) -> dict[str, Any]:
    if panel not in PANELS:
        raise ContractError("decision journal panel is unregistered")
    require_sha256(checkpoint_binding_sha256, label="decision claim checkpoint binding")
    require_sha256(current_frame_sha256, label="decision claim current frame")
    if (
        not decision_id.startswith("s5d_")
        or len(decision_id) != 28
        or any(character not in "0123456789abcdef" for character in decision_id[4:])
    ):
        raise ContractError("decision claim identity is malformed")
    return {
        "schema": "switchdoor-stage5-decision-query-claim-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "panel": panel,
        "decision_id": decision_id,
        "acquisition_id": acquisition_id,
        "root_id": root_id,
        "mapping": mapping,
        "reader_seed": reader_seed,
        "stack_id": stack_id,
        "arm_id": arm_id,
        "execution_index": execution_index,
        "typed_rule": typed_rule,
        "rule_input_source": rule_input_source,
        "predictor_route": predictor_route,
        "checkpoint_binding_sha256": checkpoint_binding_sha256,
        "current_frame_sha256": current_frame_sha256,
    }


def decision_claim_from_row(panel: str, row: Mapping[str, Any]) -> dict[str, Any]:
    try:
        return decision_claim(
            panel=panel,
            decision_id=row["decision_id"],
            acquisition_id=row["acquisition_id"],
            root_id=row["root_id"],
            mapping=row["mapping"],
            reader_seed=row["reader_seed"],
            stack_id=row["stack_id"],
            arm_id=row["arm_id"],
            execution_index=row["execution_index"],
            typed_rule=row["typed_rule"],
            rule_input_source=row["rule_input_source"],
            predictor_route=row["predictor_route"],
            checkpoint_binding_sha256=row["checkpoint_binding_sha256"],
            current_frame_sha256=row["current_frame_sha256"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("decision row cannot reconstruct its pre-send claim") from exc


def _final_value(claim_sha256: str, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "switchdoor-stage5-decision-query-final-v1",
        "claim_sha256": claim_sha256,
        "decision_row": dict(row),
        "decision_row_sha256": canonical_sha256(dict(row)),
    }


def _ensure_marker(root: Path) -> None:
    marker_path = root / "journal-marker.json"
    expected = {
        "schema": "switchdoor-stage5-decision-query-journal-marker-v1",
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
        raise ContractError("decision journal marker belongs to another protocol")


def _validate_marker(root: Path) -> None:
    marker = read_json(root / "journal-marker.json")
    expected = {
        "schema": "switchdoor-stage5-decision-query-journal-marker-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
    }
    if marker != expected:
        raise ContractError("decision journal marker belongs to another protocol")


class DecisionJournal:
    """Persist claims immediately before JEPA inference and never resample them."""

    def __init__(self, *, panel: str, root: str | Path) -> None:
        if panel not in PANELS:
            raise ContractError("decision journal panel is unregistered")
        self.panel = panel
        self.root = Path(root)
        _ensure_marker(self.root)
        self.attestations: list[dict[str, str]] = []

    def _paths(self, decision_id: str) -> tuple[Path, Path]:
        panel_root = self.root / self.panel
        return (
            panel_root / f"{decision_id}.claim.json",
            panel_root / f"{decision_id}.final.json",
        )

    def run(
        self,
        claim: Mapping[str, Any],
        compute: Callable[[Callable[[], None]], Mapping[str, Any]],
    ) -> dict[str, Any]:
        require_exact_fields(claim, CLAIM_FIELDS, label="decision query claim")
        if claim.get("panel") != self.panel:
            raise ContractError("decision claim belongs to another panel")
        decision_id = claim.get("decision_id")
        if not isinstance(decision_id, str):
            raise ContractError("decision claim lacks its identity")
        claim_path, final_path = self._paths(decision_id)
        claim_sha256 = canonical_sha256(dict(claim))
        if final_path.exists():
            if not claim_path.is_file() or read_json(claim_path) != dict(claim):
                raise ContractError("decision final is detached from its registered claim")
            final = read_json(final_path)
            require_exact_fields(
                final,
                {"schema", "claim_sha256", "decision_row", "decision_row_sha256"},
                label="decision query final",
            )
            row = final.get("decision_row")
            if (
                final.get("schema") != "switchdoor-stage5-decision-query-final-v1"
                or final.get("claim_sha256") != claim_sha256
                or not isinstance(row, Mapping)
                or final.get("decision_row_sha256") != canonical_sha256(dict(row))
                or decision_claim_from_row(self.panel, row) != dict(claim)
            ):
                raise ContractError("decision query final is malformed")
            result = dict(row)
        else:
            if claim_path.exists():
                raise InfrastructureError(
                    "JEPA decision has a durable unresolved claim; resampling is forbidden"
                )
            callback_count = 0

            def before_model_call() -> None:
                nonlocal callback_count
                callback_count += 1
                if callback_count != 1:
                    raise ContractError("decision model-call claim callback repeated")
                _durable_write_new(claim_path, claim)

            result = dict(compute(before_model_call))
            if callback_count != 1:
                if callback_count == 0 and not claim_path.exists():
                    _durable_write_new(claim_path, claim)
                raise ContractError("decision runner did not persist exactly one pre-model claim")
            if decision_claim_from_row(self.panel, result) != dict(claim):
                raise ContractError("decision result differs from its pre-send claim")
            final = _final_value(claim_sha256, result)
            _durable_write_new(final_path, final)
        final_sha256 = canonical_sha256(_final_value(claim_sha256, result))
        self.attestations.append(
            {
                "decision_id": decision_id,
                "claim_sha256": claim_sha256,
                "final_sha256": final_sha256,
                "decision_row_sha256": canonical_sha256(result),
            }
        )
        return result


def build_decision_execution_receipt(
    *, panel: str, rows: Sequence[Mapping[str, Any]], journal: DecisionJournal
) -> dict[str, Any]:
    expected_rows = PANELS.get(panel)
    if expected_rows is None or journal.panel != panel or len(rows) != expected_rows:
        raise ContractError("decision execution denominator changed")
    by_id = {str(row.get("decision_id")): dict(row) for row in rows}
    attestations = _journal_attestations(panel=panel, rows=rows, root=journal.root)
    in_process_attestations = {item["decision_id"]: dict(item) for item in journal.attestations}
    if (
        len(by_id) != expected_rows
        or set(attestations) != set(by_id)
        or in_process_attestations != attestations
    ):
        raise ContractError("decision execution receipt lacks the complete unique roster")
    return {
        "schema": "switchdoor-stage5-decision-execution-receipt-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "panel": panel,
        "decision_file_sha256": jsonl_rows_sha256(rows),
        "decision_rows": len(rows),
        "attestations": [attestations[key] for key in sorted(attestations)],
        "optimizer_updates": 0,
    }


def _journal_attestations(
    *, panel: str, rows: Sequence[Mapping[str, Any]], root: Path
) -> dict[str, dict[str, str]]:
    expected_rows = PANELS.get(panel)
    if expected_rows is None or len(rows) != expected_rows:
        raise ContractError("decision journal denominator changed")
    _validate_marker(root)
    by_id = {str(row.get("decision_id")): dict(row) for row in rows}
    if len(by_id) != expected_rows:
        raise ContractError("decision journal row identities are not unique")
    panel_root = root / panel
    expected_claim_files = {f"{decision_id}.claim.json" for decision_id in by_id}
    expected_final_files = {f"{decision_id}.final.json" for decision_id in by_id}
    actual_claim_files = {path.name for path in panel_root.glob("*.claim.json")}
    actual_final_files = {path.name for path in panel_root.glob("*.final.json")}
    if actual_claim_files != expected_claim_files or actual_final_files != expected_final_files:
        raise ContractError("decision journal leaf roster is incomplete or contains extra keys")
    result: dict[str, dict[str, str]] = {}
    for decision_id, row in by_id.items():
        claim = read_json(panel_root / f"{decision_id}.claim.json")
        final = read_json(panel_root / f"{decision_id}.final.json")
        expected_claim = decision_claim_from_row(panel, row)
        expected_claim_sha256 = canonical_sha256(expected_claim)
        expected_final = _final_value(expected_claim_sha256, row)
        if claim != expected_claim or final != expected_final:
            raise ContractError("decision journal leaf differs from its raw decision row")
        result[decision_id] = {
            "decision_id": decision_id,
            "claim_sha256": canonical_sha256(claim),
            "final_sha256": canonical_sha256(final),
            "decision_row_sha256": canonical_sha256(row),
        }
    return result


def validate_decision_execution_receipt(
    receipt_path: str | Path,
    *,
    panel: str,
    decisions_path: str | Path,
    journal_root: str | Path,
) -> str:
    expected_rows = PANELS.get(panel)
    if expected_rows is None:
        raise ContractError("decision execution receipt panel is unregistered")
    value = read_json(receipt_path)
    require_exact_fields(
        value,
        {
            "schema",
            "protocol_id",
            "scientific_config_sha256",
            "panel",
            "decision_file_sha256",
            "decision_rows",
            "attestations",
            "optimizer_updates",
        },
        label="decision execution receipt",
    )
    if (
        value.get("schema") != "switchdoor-stage5-decision-execution-receipt-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("panel") != panel
        or value.get("decision_file_sha256") != file_sha256(decisions_path)
        or value.get("decision_rows") != expected_rows
        or not isinstance(value.get("optimizer_updates"), int)
        or isinstance(value.get("optimizer_updates"), bool)
        or value.get("optimizer_updates") != 0
    ):
        raise ContractError("decision execution receipt does not bind this raw panel")
    rows = read_jsonl(decisions_path)
    by_id = {str(row.get("decision_id")): row for row in rows}
    journal_attestations = _journal_attestations(
        panel=panel,
        rows=rows,
        root=Path(journal_root),
    )
    raw_attestations = value.get("attestations")
    if (
        len(rows) != expected_rows
        or len(by_id) != expected_rows
        or not isinstance(raw_attestations, list)
        or len(raw_attestations) != expected_rows
    ):
        raise ContractError("decision execution receipt denominator is incomplete")
    observed: set[str] = set()
    for item in raw_attestations:
        if not isinstance(item, Mapping):
            raise ContractError("decision execution attestation is malformed")
        require_exact_fields(item, ATTESTATION_FIELDS, label="decision execution attestation")
        decision_id = item.get("decision_id")
        if not isinstance(decision_id, str) or decision_id in observed or decision_id not in by_id:
            raise ContractError("decision execution attestation roster changed")
        observed.add(decision_id)
        if dict(item) != journal_attestations[decision_id]:
            raise ContractError("decision execution attestation differs from its raw row")
        for field in ("claim_sha256", "final_sha256", "decision_row_sha256"):
            require_sha256(item.get(field), label=f"decision execution {field}")
    if observed != set(by_id):
        raise ContractError("decision execution attestation roster is incomplete")
    return file_sha256(receipt_path)


__all__ = [
    "DecisionJournal",
    "build_decision_execution_receipt",
    "decision_claim",
    "decision_claim_from_row",
    "validate_decision_execution_receipt",
]
