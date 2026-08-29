"""Environment-adaptable factories around the frozen Stage 5 components."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from switchdoor_ab.contracts import DoorEffect, Event
from switchdoor_stage5.binding import (
    FrozenStackBinding,
    instantiate_frozen_stack,
    validate_stage4b_binding_metadata,
)
from switchdoor_stage5.bridge import FrozenJepaDecisionBridge
from switchdoor_stage5.reader_execution import AttestedReader
from switchdoor_stage5.runtime import (
    FrozenPngEncoder,
    build_token_counter,
    load_runtime,
)
from switchdoor_stage5.runtime import (
    build_readers as build_stage5_readers,
)

from .config import load_config
from .contracts import ContractError, canonical_sha256


def audit_reader_evidence_window_token_budget(
    token_counter: Callable[[Sequence[Event]], int],
) -> dict[str, int]:
    """Exercise all three frozen tokenizers on representative three-event windows."""

    event_ids = {
        "0" * 64,
        "f" * 64,
        "0123456789abcdef" * 4,
        "fedcba9876543210" * 4,
        *(
            hashlib.sha256(f"stage6-reader-envelope-{index}".encode()).hexdigest()
            for index in range(32)
        ),
    }
    counts: list[int] = []
    for event_id in sorted(event_ids):
        for switch in ("red", "blue"):
            for effect in (DoorEffect.OPEN_RED, DoorEffect.OPEN_BLUE):
                for status in ("CONTINUE", "WIN"):
                    prefix = (
                        Event(
                            hashlib.sha256(f"prefix-1-{event_id}".encode()).hexdigest(),
                            "MOVE_RIGHT",
                            None,
                            DoorEffect.NO_CHANGE,
                            "CONTINUE",
                            True,
                        ),
                        Event(
                            hashlib.sha256(f"prefix-2-{event_id}".encode()).hexdigest(),
                            "MOVE_RIGHT",
                            None,
                            DoorEffect.NO_CHANGE,
                            "CONTINUE",
                            True,
                        ),
                    )
                    event = Event(event_id, "INTERACT", switch, effect, status, False)
                    count = token_counter((*prefix, event))
                    if (
                        not isinstance(count, int)
                        or isinstance(count, bool)
                        or not 1 <= count <= 1024
                    ):
                        raise ContractError("bounded Reader prompt violates the token budget")
                    counts.append(count)
    return {"cases": len(counts), "minimum": min(counts), "maximum": max(counts)}


def _device(runtime: Mapping[str, Any]) -> str:
    value = runtime.get("device")
    if value is None or value == "auto":
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        return "mps" if mps is not None and mps.is_available() else "cpu"
    if not isinstance(value, str) or not value:
        raise ContractError("runtime.device must be a non-empty string, auto, or null")
    return value


def _binding_identity(binding: FrozenStackBinding) -> str:
    return canonical_sha256(
        {
            "stack_id": binding.stack.stack_id,
            "oracle": binding.oracle_predictor.checkpoint_sha256,
            "blind": binding.blind_predictor.checkpoint_sha256,
            "readout": binding.readout.checkpoint_sha256,
        }
    )


def build_primary_bridges(
    runtime: Mapping[str, Any],
) -> tuple[dict[str, FrozenJepaDecisionBridge], dict[str, str]]:
    selected = tuple(str(row["lineage_id"]) for row in load_config()["population"]["lineages"])
    bindings = {
        binding.stack.stack_id: binding
        for binding in validate_stage4b_binding_metadata(runtime)
        if binding.stack.stack_id in selected
    }
    if set(bindings) != set(selected):
        raise ContractError("Stage 5 runtime lacks a Stage 6 primary lineage")
    bridges: dict[str, FrozenJepaDecisionBridge] = {}
    identities: dict[str, str] = {}
    for lineage in selected:
        binding = bindings[lineage]
        oracle, oracle_scale, blind, blind_scale, readout = instantiate_frozen_stack(
            binding, device=_device(runtime)
        )
        bridges[lineage] = FrozenJepaDecisionBridge(
            stack_id=lineage,
            oracle_predictor=oracle,
            oracle_residual_scale=oracle_scale,
            blind_predictor=blind,
            blind_residual_scale=blind_scale,
            readout=readout,
        )
        identities[lineage] = _binding_identity(binding)
    return bridges, identities


def build_primary_readers(
    runtime: Mapping[str, Any], *, state_root: str | Path
) -> dict[int, AttestedReader]:
    # Stage 5's journal already supplies atomic pre-send claims, first-result
    # reuse, worker-load receipts and strict generation settings.  Stage 6 query
    # IDs bind the dynamic episode/history, so no scientific constant is copied.
    return build_stage5_readers(
        runtime,
        panel="formal",
        query_journal=Path(state_root) / "reader-query-journal",
    )


__all__ = [
    "FrozenPngEncoder",
    "audit_reader_evidence_window_token_budget",
    "build_primary_bridges",
    "build_primary_readers",
    "build_token_counter",
    "load_runtime",
]
