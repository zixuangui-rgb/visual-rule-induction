"""Deterministic paired schedule; roots are blocks and model seeds are repeats."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .config import ARMS, MAPPINGS, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256


@dataclass(frozen=True, slots=True)
class JepaStack:
    stack_id: str
    reader_seed: int
    initialization_seed: int
    order_seed: int
    readout_seed: int


@dataclass(frozen=True, slots=True)
class FormalBlock:
    block_id: str
    root_id: str
    mapping: str
    reader_seed: int
    stack_id: str
    initialization_seed: int
    order_seed: int
    readout_seed: int
    template_id: str
    transform: str
    context_id: str
    arm_order: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["arm_order"] = list(self.arm_order)
        return value


def registered_stacks() -> tuple[JepaStack, ...]:
    rows = load_config()["jepa"]["stacks"]
    stacks = tuple(JepaStack(**row) for row in rows)
    if len(stacks) != 6:
        raise ContractError("registered stack denominator changed")
    return stacks


def _assignment_value(assignment: Any, name: str) -> str:
    if isinstance(assignment, Mapping):
        value = assignment.get(name)
    else:
        value = getattr(assignment, name, None)
    if name == "root_id" and value is None and hasattr(assignment, "root"):
        value = getattr(assignment.root, "root_id", None)
    if not isinstance(value, str) or not value:
        raise ContractError(f"formal assignment lacks {name}")
    return value


def build_formal_schedule(assignments: Sequence[Any]) -> tuple[FormalBlock, ...]:
    config = load_config()
    expected_roots = int(config["population"]["formal"]["root_count"])
    if len(assignments) != expected_roots:
        raise ContractError("formal schedule requires exactly 64 root assignments")
    roots = [_assignment_value(item, "root_id") for item in assignments]
    if len(set(roots)) != len(roots):
        raise ContractError("formal schedule repeats a root")
    stacks = registered_stacks()
    arm_order_seed = int(config["randomization"]["arm_order_seed"])
    arm_offset = random.Random(arm_order_seed).randrange(len(ARMS))
    blocks: list[FormalBlock] = []
    for root_index, assignment in enumerate(assignments):
        root_id = roots[root_index]
        template_id = _assignment_value(assignment, "template_id")
        transform = _assignment_value(assignment, "transform")
        context_id = _assignment_value(assignment, "context_id")
        for mapping_index, mapping in enumerate(MAPPINGS):
            for stack_index, stack in enumerate(stacks):
                rotation = (root_index + mapping_index + stack_index + arm_offset) % len(ARMS)
                arm_order = ARMS[rotation:] + ARMS[:rotation]
                block_identity = {
                    "root_id": root_id,
                    "mapping": mapping,
                    "stack_id": stack.stack_id,
                    "template_id": template_id,
                }
                blocks.append(
                    FormalBlock(
                        block_id=f"s5b_{canonical_sha256(block_identity)[:24]}",
                        root_id=root_id,
                        mapping=mapping,
                        reader_seed=stack.reader_seed,
                        stack_id=stack.stack_id,
                        initialization_seed=stack.initialization_seed,
                        order_seed=stack.order_seed,
                        readout_seed=stack.readout_seed,
                        template_id=template_id,
                        transform=transform,
                        context_id=context_id,
                        arm_order=arm_order,
                    )
                )
    if len(blocks) != expected_roots * len(MAPPINGS) * len(stacks):
        raise ContractError("formal block denominator changed")
    rng = random.Random(int(config["randomization"]["block_order_seed"]))
    rng.shuffle(blocks)
    if len({block.block_id for block in blocks}) != len(blocks):
        raise ContractError("formal schedule contains duplicate block identities")
    for stack in stacks:
        positions: Counter[tuple[str, int]] = Counter()
        for block in blocks:
            if block.stack_id != stack.stack_id:
                continue
            for index, arm in enumerate(block.arm_order):
                positions[(arm, index)] += 1
        # Latin rotations, not stochastic luck, determine order balance.
        expected_per_cell = expected_roots * len(MAPPINGS) // len(ARMS)
        if any(
            positions[(arm, index)] != expected_per_cell
            for arm in ARMS
            for index in range(len(ARMS))
        ):
            raise ContractError("arm positions are not exactly balanced within stack")
    return tuple(blocks)


def schedule_manifest(assignments: Sequence[Any]) -> dict[str, Any]:
    blocks = build_formal_schedule(assignments)
    rows = [block.to_dict() for block in blocks]
    return {
        "schema": "switchdoor-stage5-formal-schedule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "independent_unit": "canonical_l3_topology_orbit",
        "blocks": rows,
        "block_count": len(rows),
        "decision_row_count": len(rows) * len(ARMS),
        "schedule_sha256": canonical_sha256(rows),
        "seeds_are_repeated_measurements_not_independent_n": True,
    }


def expected_acquisition_keys(assignments: Sequence[Any]) -> frozenset[tuple[str, str, int]]:
    roots = [_assignment_value(item, "root_id") for item in assignments]
    return frozenset(
        (root, mapping, seed) for root in roots for mapping in MAPPINGS for seed in range(3)
    )


def expected_decision_keys(
    assignments: Sequence[Any],
) -> frozenset[tuple[str, str, str, str]]:
    return frozenset(
        (block.root_id, block.mapping, block.stack_id, arm)
        for block in build_formal_schedule(assignments)
        for arm in ARMS
    )


__all__ = [
    "FormalBlock",
    "JepaStack",
    "build_formal_schedule",
    "expected_acquisition_keys",
    "expected_decision_keys",
    "registered_stacks",
    "schedule_manifest",
]
