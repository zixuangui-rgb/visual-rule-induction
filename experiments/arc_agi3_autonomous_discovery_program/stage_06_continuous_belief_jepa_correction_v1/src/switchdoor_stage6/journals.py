"""Crash-safe first-outcome journals for stochastic Reader and JEPA decisions."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from switchdoor_ab.contracts import Event
from switchdoor_ab.reader import reader_prompt

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    read_json,
    require_exact_fields,
    write_json_new,
)

_DECISION_FIELDS = {
    "action",
    "decision_source",
    "decision_reason",
    "decision_receipt",
    "blind_decision_receipt",
    "conditioned_vs_blind_action_changed",
}
_SOURCE_REASONS = {
    "PUBLIC_GEOMETRY": {"VISIBLE_GOAL_ROUTE", "CATALOG_SHARED_ROUTE_PREFIX"},
    "JEPA_ACTIVE_PROBE": {"PREDICTED_INTERACT_FUTURES_DIFFER"},
    "JEPA_PROBE_DECLINED": {"PREDICTED_INTERACT_FUTURES_DID_NOT_DIFFER"},
    "JEPA_CHOICE_STATE": {"BELIEF_WEIGHTED_SCALAR_V2_ARGMAX"},
    "PUBLIC_FALLBACK": {"INVALID_JEPA_OUTPUT", "NO_VALID_CATALOG_ROUTE"},
}


def _validated_decision(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("decision journal leaf is malformed")
    require_exact_fields(value, _DECISION_FIELDS, label="decision journal decision")
    source = value.get("decision_source")
    reason = value.get("decision_reason")
    conditioned = value.get("decision_receipt")
    blind = value.get("blind_decision_receipt")
    if (
        value.get("action") not in load_config()["jepa"]["action_order"]
        or not isinstance(source, str)
        or source not in _SOURCE_REASONS
        or not isinstance(reason, str)
        or reason not in _SOURCE_REASONS[source]
        or not isinstance(value.get("conditioned_vs_blind_action_changed"), bool)
        or (conditioned is None) != (blind is None)
        or (conditioned is not None and not isinstance(conditioned, Mapping))
        or (blind is not None and not isinstance(blind, Mapping))
    ):
        raise ContractError("decision journal decision violates the registered interface")
    if source in {"JEPA_ACTIVE_PROBE", "JEPA_PROBE_DECLINED", "JEPA_CHOICE_STATE"} and (
        conditioned is None
    ):
        raise ContractError("JEPA decision journal entry lacks its paired receipts")
    if source == "PUBLIC_GEOMETRY" and conditioned is not None:
        raise ContractError("public geometry journal entry contains a model receipt")
    return dict(value)


def event_ledger_sha256(events: Sequence[Event]) -> str:
    return canonical_sha256([event.to_model_dict() for event in events])


def registered_query_id(
    *,
    root_id: str,
    mapping: str,
    lineage_id: str,
    prompt_group: str,
    level_index: int,
    step_index: int,
    events: Sequence[Event],
) -> str:
    if prompt_group not in {"online_blocked", "reactive"}:
        raise ContractError("unregistered Reader prompt group")
    return canonical_sha256(
        {
            "protocol_id": load_config()["protocol_id"],
            "root_id": root_id,
            "mapping": mapping,
            "lineage_id": lineage_id,
            "prompt_group": prompt_group,
            "level_index": level_index,
            "step_index": step_index,
            "event_ledger_sha256": event_ledger_sha256(events),
            "prompt_sha256": hashlib.sha256(reader_prompt(events).encode()).hexdigest(),
        }
    )


class DecisionJournal:
    """Persist a selected action before it reaches the real environment."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def lookup(self, key: Mapping[str, Any]) -> dict[str, Any] | None:
        identity = canonical_sha256(dict(key))
        path = self.root / f"{identity}.json"
        if not path.exists():
            return None
        existing = read_json(path)
        require_exact_fields(
            existing,
            {"schema", "protocol_id", "scientific_config_sha256", "key", "decision"},
            label="decision journal leaf",
        )
        if (
            existing.get("schema") != "switchdoor-stage6-decision-leaf-v1"
            or existing.get("protocol_id") != load_config()["protocol_id"]
            or existing.get("scientific_config_sha256") != scientific_config_sha256()
            or existing.get("key") != dict(key)
        ):
            raise ContractError("decision journal identity collision")
        return _validated_decision(existing.get("decision"))

    def resolve(self, key: Mapping[str, Any], proposed: Mapping[str, Any]) -> dict[str, Any]:
        decision = _validated_decision(proposed)
        identity = canonical_sha256(dict(key))
        path = self.root / f"{identity}.json"
        leaf = {
            "schema": "switchdoor-stage6-decision-leaf-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "key": dict(key),
            "decision": decision,
        }
        if path.exists():
            existing = self.lookup(key)
            if existing is None:
                raise InfrastructureError("decision journal leaf disappeared during resolution")
            return existing
        write_json_new(path, leaf)
        return decision


__all__ = [
    "DecisionJournal",
    "event_ledger_sha256",
    "registered_query_id",
]
