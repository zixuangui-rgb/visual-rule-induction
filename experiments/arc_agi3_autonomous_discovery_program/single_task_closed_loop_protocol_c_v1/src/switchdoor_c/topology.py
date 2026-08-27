"""Frozen fresh-root roster and run schedule for SwitchDoor Protocol C.

The module reconstructs the public canonical-topology-v2 combination stream
from the already registered A/B roots.  It does not copy environment physics or
depend on the private topology generator.  Before exposing the Protocol C
slice, it proves that the reconstructed prefix is exactly the original 288-root
registry, then selects frozen candidate positions ``[288, 352)``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Any

from switchdoor_ab.contracts import DoorEffect, Event, TypedRule
from switchdoor_ab.planning import choose_action
from switchdoor_ab.topology import (
    LEVEL_IDS,
    SPLIT_ASSIGNMENT_SEED,
    TOPOLOGY_GENERATION_SEED,
    CanonicalLevelTopology,
    CanonicalTopologyRoot,
    MaterializedTopologyRoot,
    TopologyError,
    audit_level,
    canonical_root_id,
    materialize_root,
    materialize_twins,
)
from switchdoor_ab.topology import (
    PROTOCOL_ID as SOURCE_PROTOCOL_ID,
)
from switchdoor_ab.topology import (
    registry as source_registry,
)
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import TRANSFORMS
from switchdoor_three_level.model import (
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb
from switchdoor_three_level.solver import shortest_plan

from .config import load_config

ARMS = ("full_carry", "level_reset")


class ProtocolCTopologyError(TopologyError):
    """Raised when the frozen Protocol C population or schedule drifts."""


@dataclass(frozen=True, slots=True)
class ProtocolCRunBlock:
    """One paired acquisition block; both arms consume the same L1 receipt."""

    block_index: int
    candidate_position: int
    root_id: str
    mapping: SwitchMapping
    model_seed: int
    arm_order: tuple[str, str]

    @property
    def block_id(self) -> str:
        return f"c_pos{self.candidate_position:05d}_{self.mapping.value}_seed{self.model_seed}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "block_id": self.block_id,
            "candidate_position": self.candidate_position,
            "root_id": self.root_id,
            "mapping": self.mapping.value,
            "model_seed": self.model_seed,
            "arm_order": list(self.arm_order),
        }


def _frozen_sections() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = load_config()
    population = config["population"]
    design = config["design"]
    randomization = config["randomization"]
    if randomization["source_topology_generation_seed"] != TOPOLOGY_GENERATION_SEED:
        raise ProtocolCTopologyError("source topology-generation seed differs from A/B")
    if randomization["source_split_assignment_seed"] != SPLIT_ASSIGNMENT_SEED:
        raise ProtocolCTopologyError("source split-assignment seed differs from A/B")
    return population, design, randomization


def _seeded_rng(domain: str, seed: int, *parts: object) -> random.Random:
    payload = "|".join((domain, str(seed), *(str(part) for part in parts))).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:16], "big"))


def _rank_combination(indices: tuple[int, int, int]) -> bytes:
    """Reproduce the public canonical-topology-v2 stream ordering exactly."""

    payload = f"{SOURCE_PROTOCOL_ID}|{SPLIT_ASSIGNMENT_SEED}|{indices[0]}|{indices[1]}|{indices[2]}"
    return hashlib.sha256(payload.encode("ascii")).digest()


@lru_cache(maxsize=1)
def _source_pools_and_stream() -> tuple[
    tuple[tuple[tuple[str, ...], ...], ...], tuple[tuple[int, int, int], ...]
]:
    """Recover level pools from public roots and verify the original stream prefix."""

    population, _design, _randomization = _frozen_sections()
    roots = source_registry()
    expected_source = int(population["source_registry_roots"])
    if len(roots) != expected_source:
        raise ProtocolCTopologyError(
            f"source registry changed: expected {expected_source}, got {len(roots)}"
        )
    if any(tuple(level.level_id for level in root.levels) != LEVEL_IDS for root in roots):
        raise ProtocolCTopologyError("source registry level order changed")

    pools = tuple(
        tuple(sorted({root.levels[level_index].rows for root in roots}))
        for level_index in range(len(LEVEL_IDS))
    )
    if any(not pool for pool in pools):
        raise ProtocolCTopologyError("source registry does not expose every level pool")

    combinations = list(product(*(range(len(pool)) for pool in pools)))
    combinations.sort(key=_rank_combination)
    stop = int(population["candidate_stream_stop_position_exclusive"])
    if len(combinations) < stop:
        raise ProtocolCTopologyError("source combination stream is shorter than the frozen slice")

    reconstructed_prefix = tuple(
        canonical_root_id(
            tuple(
                pools[level_index][variant_index] for level_index, variant_index in enumerate(row)
            )
        )
        for row in combinations[:expected_source]
    )
    registered_prefix = tuple(root.root_id for root in roots)
    if reconstructed_prefix != registered_prefix:
        raise ProtocolCTopologyError(
            "reconstructed canonical stream does not match the original 288-root prefix"
        )
    return pools, tuple(combinations)


@lru_cache(maxsize=1)
def build_protocol_c_registry() -> tuple[CanonicalTopologyRoot, ...]:
    """Return the frozen 64 roots at canonical stream positions 288 through 351."""

    population, _design, _randomization = _frozen_sections()
    start = int(population["candidate_stream_start_position_inclusive"])
    stop = int(population["candidate_stream_stop_position_exclusive"])
    expected = int(population["confirmation_canonical_roots"])
    split = str(population["split_label"])
    pools, stream = _source_pools_and_stream()

    roots: list[CanonicalTopologyRoot] = []
    for indices in stream[start:stop]:
        rows_by_level = tuple(
            pools[level_index][variant_index] for level_index, variant_index in enumerate(indices)
        )
        levels = tuple(
            CanonicalLevelTopology(
                level_id=level_id,
                rows=rows,
                spec=WorldSpec.from_grid(list(rows)),
            )
            for level_id, rows in zip(LEVEL_IDS, rows_by_level, strict=True)
        )
        roots.append(
            CanonicalTopologyRoot(
                root_id=canonical_root_id(rows_by_level),
                split=split,
                levels=levels,
            )
        )

    root_ids = [root.root_id for root in roots]
    source_ids = {root.root_id for root in source_registry()}
    if len(roots) != expected or stop - start != expected:
        raise ProtocolCTopologyError(
            f"Protocol C root denominator changed: expected {expected}, got {len(roots)}"
        )
    if len(root_ids) != len(set(root_ids)):
        raise ProtocolCTopologyError("Protocol C candidate slice contains duplicate roots")
    if source_ids & set(root_ids):
        raise ProtocolCTopologyError("Protocol C root/D4 orbit overlaps the original 288 roots")
    return tuple(roots)


def protocol_c_registry() -> tuple[CanonicalTopologyRoot, ...]:
    """Public read-only access to the fixed Protocol C root roster."""

    return build_protocol_c_registry()


def get_protocol_c_root(root_id: str) -> CanonicalTopologyRoot:
    if not isinstance(root_id, str) or not root_id:
        raise ProtocolCTopologyError("Protocol C root_id must be a non-empty string")
    for root in build_protocol_c_registry():
        if root.root_id == root_id:
            return root
    raise ProtocolCTopologyError(f"unknown Protocol C root_id: {root_id}")


def candidate_position(root: CanonicalTopologyRoot | str) -> int:
    canonical = get_protocol_c_root(root) if isinstance(root, str) else root
    if not isinstance(canonical, CanonicalTopologyRoot):
        raise ProtocolCTopologyError("root must be a Protocol C canonical root or root_id")
    population, _design, _randomization = _frozen_sections()
    start = int(population["candidate_stream_start_position_inclusive"])
    try:
        offset = next(
            index
            for index, candidate in enumerate(build_protocol_c_registry())
            if candidate.root_id == canonical.root_id
        )
    except StopIteration as error:
        raise ProtocolCTopologyError("root is absent from the Protocol C roster") from error
    return start + offset


@lru_cache(maxsize=1)
def _d4_assignment_by_root() -> dict[str, tuple[str, str, str]]:
    population, _design, randomization = _frozen_sections()
    roots = build_protocol_c_registry()
    transform_count = int(population["d4_transforms_per_level"])
    if transform_count != len(TRANSFORMS) or len(roots) % transform_count:
        raise ProtocolCTopologyError("Protocol C roots cannot be exactly balanced across D4")
    repeats = len(roots) // transform_count
    assignments: dict[str, list[str]] = {root.root_id: [] for root in roots}
    seed = int(randomization["protocol_c_d4_seed"])
    for level_id in LEVEL_IDS:
        level_assignments = list(TRANSFORMS) * repeats
        _seeded_rng("protocol-c-d4", seed, level_id).shuffle(level_assignments)
        for root, transform in zip(roots, level_assignments, strict=True):
            assignments[root.root_id].append(transform)
    return {
        root_id: tuple(values)  # type: ignore[return-value]
        for root_id, values in assignments.items()
    }


def protocol_c_transforms(
    root: CanonicalTopologyRoot | str,
) -> tuple[str, str, str]:
    canonical = get_protocol_c_root(root) if isinstance(root, str) else root
    if not isinstance(canonical, CanonicalTopologyRoot):
        raise ProtocolCTopologyError("root must be a Protocol C canonical root or root_id")
    try:
        return _d4_assignment_by_root()[canonical.root_id]
    except KeyError as error:
        raise ProtocolCTopologyError("root is absent from the frozen D4 assignment") from error


def materialize_protocol_c_root(
    root: CanonicalTopologyRoot | str,
) -> MaterializedTopologyRoot:
    canonical = get_protocol_c_root(root) if isinstance(root, str) else root
    return materialize_root(canonical, transforms=protocol_c_transforms(canonical))


@lru_cache(maxsize=1)
def build_run_schedule() -> tuple[ProtocolCRunBlock, ...]:
    """Build the frozen root/mapping/seed blocks and within-block arm order."""

    population, design, randomization = _frozen_sections()
    if design["run_block"] != "canonical_root_by_mapping_twin_by_paired_model_seed":
        raise ProtocolCTopologyError("Protocol C run-block definition changed")
    if design["block_order"] != (
        "fixed_model_seed_batches_0_1_2_with_seeded_random_order_inside_each_seed_batch"
    ):
        raise ProtocolCTopologyError("Protocol C block-order definition changed")
    if design["arm_order"] != ("seeded_exactly_balanced_first_arm_within_each_model_seed_batch"):
        raise ProtocolCTopologyError("Protocol C arm-order definition changed")
    mappings = tuple(SwitchMapping(value) for value in population["mapping_twins"])
    seeds = tuple(int(seed) for seed in population["model_seeds"])
    identities: list[tuple[int, str, SwitchMapping, int]] = []
    for seed in seeds:
        seed_batch = [
            (candidate_position(root), root.root_id, mapping, seed)
            for root in build_protocol_c_registry()
            for mapping in mappings
        ]
        _seeded_rng(
            "protocol-c-block-order",
            int(randomization["protocol_c_block_order_seed"]),
            seed,
        ).shuffle(seed_batch)
        identities.extend(seed_batch)

    arm_seed = int(randomization["protocol_c_arm_order_seed"])
    arm_order_by_identity: dict[tuple[int, str, SwitchMapping, int], tuple[str, str]] = {}
    for seed in seeds:
        seed_identities = [identity for identity in identities if identity[3] == seed]
        if len(seed_identities) % 2:
            raise ProtocolCTopologyError("model-seed batch cannot balance first-arm order")
        first_arms = [ARMS[0]] * (len(seed_identities) // 2) + [ARMS[1]] * (
            len(seed_identities) // 2
        )
        _seeded_rng("protocol-c-arm-order", arm_seed, seed).shuffle(first_arms)
        for identity, first_arm in zip(seed_identities, first_arms, strict=True):
            second_arm = ARMS[1] if first_arm == ARMS[0] else ARMS[0]
            arm_order_by_identity[identity] = (first_arm, second_arm)

    blocks: list[ProtocolCRunBlock] = []
    for block_index, (position, root_id, mapping, model_seed) in enumerate(identities, start=1):
        identity = (position, root_id, mapping, model_seed)
        blocks.append(
            ProtocolCRunBlock(
                block_index=block_index,
                candidate_position=position,
                root_id=root_id,
                mapping=mapping,
                model_seed=model_seed,
                arm_order=arm_order_by_identity[identity],
            )
        )

    expected = len(build_protocol_c_registry()) * len(mappings) * len(seeds)
    identities_seen = {(block.root_id, block.mapping, block.model_seed) for block in blocks}
    if len(blocks) != expected or len(identities_seen) != expected:
        raise ProtocolCTopologyError("Protocol C run-block denominator did not close")
    if any(set(block.arm_order) != set(ARMS) for block in blocks):
        raise ProtocolCTopologyError("a Protocol C run block does not contain both arms")
    return tuple(blocks)


def run_schedule_sha256(blocks: Sequence[ProtocolCRunBlock] | None = None) -> str:
    selected = build_run_schedule() if blocks is None else tuple(blocks)
    payload = json.dumps(
        [block.to_dict() for block in selected],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _transition_event(
    event_index: int,
    spec: WorldSpec,
    before: WorldState,
    after: WorldState,
    action: Any,
) -> Event:
    changes: list[DoorEffect] = []
    if not before.red_door_open and after.red_door_open:
        changes.append(DoorEffect.OPEN_RED)
    if not before.blue_door_open and after.blue_door_open:
        changes.append(DoorEffect.OPEN_BLUE)
    if len(changes) > 1:
        raise ProtocolCTopologyError("one model-free interaction opened multiple doors")
    switch = spec.switch_at(before.agent)
    return Event(
        event_id=f"audit_{event_index:03d}",
        action=action.value,
        agent_on_switch=None if switch is None else switch.value,
        observed_door_change=changes[0] if changes else DoorEffect.NO_CHANGE,
        status="WIN" if after.terminated else "CONTINUE",
        movement_changed=before.agent != after.agent,
    )


def _unknown_fallback_action_count(spec: WorldSpec, mapping: SwitchMapping) -> int:
    """Replay the actual no-Reader UNKNOWN controller used after a level reset."""

    rule = Rule(mapping)
    oracle = shortest_plan(spec, rule)
    if oracle is None or not oracle:
        raise ProtocolCTopologyError("model-free audit received an unsolvable level")
    cap = 3 * len(oracle)
    state = initial_state(spec)
    events: list[Event] = []
    for action_index in range(1, cap + 1):
        action = choose_action(spec, state, TypedRule.UNKNOWN, events)
        candidate = step(spec, state, action, rule)
        events.append(_transition_event(action_index, spec, state, candidate, action))
        state = candidate
        if state.terminated:
            return action_index
    raise ProtocolCTopologyError("UNKNOWN fallback exceeded the registered action cap")


def audit_protocol_c_topology() -> dict[str, Any]:
    """Fail closed on roots, D4, twins, headroom, and the frozen run schedule."""

    config = load_config()
    population = config["population"]
    denominator = config["fixed_denominator"]
    roots = build_protocol_c_registry()
    source_ids = {root.root_id for root in source_registry()}
    root_ids = {root.root_id for root in roots}
    if source_ids & root_ids:
        raise ProtocolCTopologyError("Protocol C overlaps the original A/B registry")

    d4_balance = {
        level_id: Counter(protocol_c_transforms(root)[level_index] for root in roots)
        for level_index, level_id in enumerate(LEVEL_IDS)
    }
    expected_per_transform = len(roots) // len(TRANSFORMS)
    expected_balance = Counter({transform: expected_per_transform for transform in TRANSFORMS})
    if any(counts != expected_balance for counts in d4_balance.values()):
        raise ProtocolCTopologyError("Protocol C D4 assignment is not exactly balanced")

    render_config = load_environment_config()["render"]
    audited_levels = 0
    twin_initial_rgb_cells = 0
    root_headrooms: list[float] = []
    for root in roots:
        materialized = materialize_protocol_c_root(root)
        same, cross = materialize_twins(root, transforms=materialized.transforms)
        if same.root is not cross.root:
            raise ProtocolCTopologyError("mapping twins do not share one materialized root")

        for same_level, cross_level in zip(same.root.levels, cross.root.levels, strict=True):
            audit_level(same_level.level_id, same_level.rows)
            same_rgb = render_rgb(
                same_level.spec,
                initial_state(same_level.spec),
                render_config,
            )
            cross_rgb = render_rgb(
                cross_level.spec,
                initial_state(cross_level.spec),
                render_config,
            )
            if same_level.spec != cross_level.spec or same_rgb != cross_rgb:
                raise ProtocolCTopologyError("mapping twins differ before rule feedback")
            audited_levels += 1
            twin_initial_rgb_cells += 1

        headroom_cells: list[float] = []
        for level in materialized.levels[1:]:
            for mapping in SwitchMapping:
                oracle = shortest_plan(level.spec, Rule(mapping))
                if oracle is None or not oracle:
                    raise ProtocolCTopologyError("headroom audit found an unsolvable level")
                reset_actions = _unknown_fallback_action_count(level.spec, mapping)
                headroom_cells.append((reset_actions - len(oracle)) / len(oracle))
        root_headroom = sum(headroom_cells) / len(headroom_cells)
        if root_headroom <= 0:
            raise ProtocolCTopologyError(
                f"Protocol C root lacks positive paired headroom: {root.root_id}"
            )
        root_headrooms.append(root_headroom)

    blocks = build_run_schedule()
    trajectory_rows = sum(len(block.arm_order) for block in blocks)
    if len(blocks) != denominator["registered_acquisition_receipts"]:
        raise ProtocolCTopologyError("registered acquisition block count changed")
    if trajectory_rows != denominator["registered_trajectory_rows"]:
        raise ProtocolCTopologyError("registered trajectory count changed")

    first_arm_counts = Counter(block.arm_order[0] for block in blocks)
    return {
        "protocol_id": config["protocol_id"],
        "status": "PROTOCOL_C_TOPOLOGY_VALID",
        "source_registry_roots": len(source_ids),
        "candidate_positions": [
            int(population["candidate_stream_start_position_inclusive"]),
            int(population["candidate_stream_stop_position_exclusive"]),
        ],
        "confirmation_roots": len(roots),
        "unique_canonical_roots": len(root_ids),
        "overlap_with_source_roots": 0,
        "d4_per_transform_per_level": {
            level_id: dict(sorted(counts.items())) for level_id, counts in d4_balance.items()
        },
        "audited_materialized_levels": audited_levels,
        "twin_initial_rgb_cells": twin_initial_rgb_cells,
        "paired_headroom_roots": len(root_headrooms),
        "minimum_model_free_normalized_headroom": min(root_headrooms),
        "run_blocks": len(blocks),
        "trajectory_rows": trajectory_rows,
        "first_arm_counts": dict(sorted(first_arm_counts.items())),
        "run_schedule_sha256": run_schedule_sha256(blocks),
    }


__all__ = [
    "ARMS",
    "ProtocolCRunBlock",
    "ProtocolCTopologyError",
    "audit_protocol_c_topology",
    "build_protocol_c_registry",
    "build_run_schedule",
    "candidate_position",
    "get_protocol_c_root",
    "materialize_protocol_c_root",
    "protocol_c_registry",
    "protocol_c_transforms",
    "run_schedule_sha256",
]
