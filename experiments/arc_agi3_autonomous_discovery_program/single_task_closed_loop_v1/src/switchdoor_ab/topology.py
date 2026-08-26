"""Canonical topology-v2 roots for the minimal SwitchDoor A/B experiments.

This module changes only public topology.  State transitions, exact planning,
rule semantics, D4 transforms, and rendering remain owned by the sibling
``switchdoor_three_level`` environment package.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import TRANSFORMS, MaterializedLevel, transform_rows
from switchdoor_three_level.model import (
    Action,
    Color,
    Rule,
    SwitchMapping,
    WorldSpec,
    initial_state,
    step,
)
from switchdoor_three_level.solver import (
    first_effective_switch,
    first_opened_door,
    replay,
    shortest_plan,
)

from .config import load_config as load_experiment_config
from .contracts import DoorEffect, Event, TypedRule

_EXPERIMENT_CONFIG = load_experiment_config()
_SHARED_CONFIG = _EXPERIMENT_CONFIG["shared_scientific_contract"]
_RANDOMIZATION = _SHARED_CONFIG["randomization"]
PROTOCOL_ID = str(_SHARED_CONFIG["environment_protocol_id"])
TOPOLOGY_GENERATION_SEED = int(_RANDOMIZATION["topology_generation_seed"])
SPLIT_ASSIGNMENT_SEED = int(_RANDOMIZATION["split_assignment_seed"])
CONFIRMATION_D4_SEED = int(_RANDOMIZATION["confirmation_d4_seed"])
LEVEL_IDS = ("L1", "L2", "L3")
LEVEL_SIZES = (7, 7, 11)
SPLIT_SIZES = tuple((split, int(size)) for split, size in _SHARED_CONFIG["split_roots"].items())
TOTAL_ROOTS = sum(size for _split, size in SPLIT_SIZES)

_VARIANT_COUNTS = {"L1": 24, "L2": 16, "L3": 32}
_LEVEL_PURPOSES = {
    "L1": "discover_switch_mapping",
    "L2": "apply_mapping_to_required_red_door",
    "L3": "apply_mapping_on_larger_layout",
}
_ORACLE_POLICIES = {
    "L1": "probe_red_then_reach_goal",
    "L2": "shortest_goal_plan",
    "L3": "shortest_goal_plan",
}
Rows = tuple[str, ...]


class TopologyError(ValueError):
    """Raised when a topology or registry would violate the scientific contract."""


@dataclass(frozen=True, slots=True)
class CanonicalLevelTopology:
    level_id: str
    rows: Rows
    spec: WorldSpec


@dataclass(frozen=True, slots=True)
class CanonicalTopologyRoot:
    root_id: str
    split: str
    levels: tuple[CanonicalLevelTopology, ...]


@dataclass(frozen=True, slots=True)
class MaterializedTopologyRoot:
    root_id: str
    split: str
    transforms: tuple[str, str, str]
    levels: tuple[MaterializedLevel, ...]


@dataclass(frozen=True, slots=True)
class RuleTwin:
    mapping: SwitchMapping
    root: MaterializedTopologyRoot


def _normalise_rows(rows: Sequence[str], *, label: str) -> Rows:
    value = tuple(rows)
    try:
        WorldSpec.from_grid(list(value))
    except (TypeError, ValueError) as exc:
        raise TopologyError(f"{label} is not a valid WorldSpec grid: {exc}") from exc
    return value


def canonicalize_level_rows(rows: Sequence[str]) -> Rows:
    """Return the unique lexical representative of one complete D4 orbit."""

    value = _normalise_rows(rows, label="level rows")
    return min(tuple(transform_rows(value, transform)) for transform in TRANSFORMS)


def canonical_root_id(level_rows: Sequence[Sequence[str]]) -> str:
    """Identify a three-level root independently of each level's D4 orientation."""

    values = tuple(level_rows)
    if len(values) != len(LEVEL_IDS):
        raise TopologyError("a topology root must contain exactly L1, L2, and L3")
    canonical = tuple(canonicalize_level_rows(rows) for rows in values)
    if tuple(len(rows) for rows in canonical) != LEVEL_SIZES:
        raise TopologyError("topology root level sizes must be 7, 7, and 11")
    payload = json.dumps(
        {
            "protocol_id": PROTOCOL_ID,
            "levels": [
                {"level_id": level_id, "rows": list(rows)}
                for level_id, rows in zip(LEVEL_IDS, canonical, strict=True)
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"topology_v2_{hashlib.sha256(payload).hexdigest()[:20]}"


def _audit_level_rows(level_id: str, rows: Sequence[str]) -> dict[str, object]:
    if level_id not in LEVEL_IDS:
        raise TopologyError(f"unknown level_id: {level_id!r}")
    value = _normalise_rows(rows, label=level_id)
    expected_size = LEVEL_SIZES[LEVEL_IDS.index(level_id)]
    if len(value) != expected_size:
        raise TopologyError(f"{level_id} must be a {expected_size}x{expected_size} grid")
    spec = WorldSpec.from_grid(list(value))
    plans: dict[SwitchMapping, tuple[Action, ...]] = {}
    first_switches: dict[SwitchMapping, Color | None] = {}
    opened_doors: dict[SwitchMapping, Color | None] = {}

    for mapping in SwitchMapping:
        rule = Rule(mapping)
        plan = shortest_plan(
            spec,
            rule,
            required_first_switch=Color.RED if level_id == "L1" else None,
        )
        if plan is None:
            raise TopologyError(f"{level_id} is unsolvable under {mapping.value}")
        if not replay(spec, rule, plan)[-1].terminated:
            raise TopologyError(
                f"{level_id} oracle replay does not terminate under {mapping.value}"
            )
        plans[mapping] = plan
        first_switches[mapping] = first_effective_switch(spec, rule, plan)
        opened_doors[mapping] = first_opened_door(spec, rule, plan)

    same = SwitchMapping.SAME_COLOR
    cross = SwitchMapping.CROSS_COLOR
    if len(plans[same]) != len(plans[cross]):
        raise TopologyError(
            f"{level_id} confounds mapping with oracle length: "
            f"same={len(plans[same])}, cross={len(plans[cross])}"
        )

    if level_id == "L1":
        for mapping in SwitchMapping:
            if first_switches[mapping] is not Color.RED:
                raise TopologyError(f"L1 must first probe the red switch under {mapping.value}")
            if plans[mapping].count(Action.INTERACT) != 1:
                raise TopologyError(f"L1 must contain one effective probe under {mapping.value}")
            policy_actions, policy_first_switch = _registered_policy_rollout(
                spec,
                mapping,
                required_first_switch=Color.RED,
            )
            if policy_first_switch is not Color.RED:
                raise TopologyError(
                    f"L1 registered planner did not first probe red under {mapping.value}"
                )
            if policy_actions != len(plans[mapping]):
                raise TopologyError(
                    "L1 registered planner differs from its constrained oracle: "
                    f"mapping={mapping.value}, planner={policy_actions}, "
                    f"oracle={len(plans[mapping])}"
                )
        if opened_doors[same] is not Color.RED or opened_doors[cross] is not Color.BLUE:
            raise TopologyError(
                "L1 red probe must reveal same/cross through different opened doors"
            )
    else:
        if first_switches[same] is not Color.RED:
            raise TopologyError(f"{level_id} same_color must first use the red switch")
        if first_switches[cross] is not Color.BLUE:
            raise TopologyError(f"{level_id} cross_color must first use the blue switch")
        if opened_doors[same] is not Color.RED or opened_doors[cross] is not Color.RED:
            raise TopologyError(f"{level_id} must first open the target red door under both rules")

    return {
        "level_id": level_id,
        "oracle_actions": {mapping.value: len(plans[mapping]) for mapping in SwitchMapping},
        "first_effective_switch": {
            mapping.value: first_switches[mapping].value for mapping in SwitchMapping
        },
        "first_opened_door": {
            mapping.value: opened_doors[mapping].value for mapping in SwitchMapping
        },
    }


def audit_level(level_id: str, rows: Sequence[str]) -> dict[str, object]:
    """Public fail-closed audit for one candidate canonical topology."""

    return _audit_level_rows(level_id, rows)


def _symmetric_mutation_orbits(
    base_rows: Rows, level_id: str
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Return vertical-reflection wall orbits that preserve rule-route fairness."""

    size = len(base_rows)
    allowed_rows = range(1, size - 1) if level_id == "L1" else range(3, size - 1)
    used: set[tuple[int, int]] = set()
    orbits: list[tuple[tuple[int, int], ...]] = []
    for row in allowed_rows:
        for col in range(1, size - 1):
            position = (row, col)
            if position in used:
                continue
            orbit = tuple(sorted({position, (row, size - 1 - col)}))
            used.update(orbit)
            tokens = {base_rows[orbit_row][orbit_col] for orbit_row, orbit_col in orbit}
            if tokens <= {".", "#"} and len(tokens) == 1:
                orbits.append(orbit)
    if not orbits:
        raise TopologyError(f"{level_id} has no eligible symmetric topology mutations")
    return tuple(orbits)


def _mutate_rows(base_rows: Rows, orbits: Sequence[Sequence[tuple[int, int]]], mask: int) -> Rows:
    grid = [list(row) for row in base_rows]
    for index, orbit in enumerate(orbits):
        if not mask & (1 << index):
            continue
        for row, col in orbit:
            grid[row][col] = "#" if grid[row][col] == "." else "."
    return tuple("".join(row) for row in grid)


def _candidate_masks(bit_count: int, *, seed: int) -> Iterator[int]:
    if bit_count <= 16:
        yield from range(1, 1 << bit_count)
        return

    rng = random.Random(seed)
    seen: set[int] = set()
    for _attempt in range(20_000):
        mutation_count = 1 + rng.randrange(min(bit_count, 12))
        mask = sum(1 << index for index in rng.sample(range(bit_count), mutation_count))
        if mask not in seen:
            seen.add(mask)
            yield mask


def _variant_pool(
    level_config: dict[str, object], *, target_count: int, seed: int
) -> tuple[Rows, ...]:
    level_id = str(level_config["level_id"])
    template = level_config["template"]
    if not isinstance(template, list) or any(not isinstance(row, str) for row in template):
        raise TopologyError(f"{level_id} sibling template has an invalid type")
    base_rows = tuple(template)
    base_canonical = canonicalize_level_rows(base_rows)
    orbits = _symmetric_mutation_orbits(base_rows, level_id)
    variants: dict[Rows, None] = {}

    for mask in _candidate_masks(len(orbits), seed=seed):
        candidate = canonicalize_level_rows(_mutate_rows(base_rows, orbits, mask))
        if candidate == base_canonical or candidate in variants:
            continue
        try:
            _audit_level_rows(level_id, candidate)
        except TopologyError:
            continue
        variants[candidate] = None
        if len(variants) == target_count:
            break

    if len(variants) != target_count:
        raise TopologyError(
            f"could not build {target_count} valid canonical {level_id} variants; "
            f"found {len(variants)}"
        )
    return tuple(sorted(variants))


def _rank_combination(indices: tuple[int, int, int]) -> bytes:
    payload = f"{PROTOCOL_ID}|{SPLIT_ASSIGNMENT_SEED}|{indices[0]}|{indices[1]}|{indices[2]}"
    return hashlib.sha256(payload.encode("ascii")).digest()


def _split_for_position(position: int) -> str:
    cursor = 0
    for split, size in SPLIT_SIZES:
        cursor += size
        if position < cursor:
            return split
    raise TopologyError(f"registry position is out of range: {position}")


@lru_cache(maxsize=1)
def build_registry() -> tuple[CanonicalTopologyRoot, ...]:
    """Build the fixed 128/32/128 registry without materializing D4 replicas."""

    config = load_environment_config()
    level_configs = config["levels"]
    pools = tuple(
        _variant_pool(
            level_config,
            target_count=_VARIANT_COUNTS[str(level_config["level_id"])],
            seed=TOPOLOGY_GENERATION_SEED + index * 10_003,
        )
        for index, level_config in enumerate(level_configs)
    )
    combinations = list(product(range(len(pools[0])), range(len(pools[1])), range(len(pools[2]))))
    combinations.sort(key=_rank_combination)

    roots: list[CanonicalTopologyRoot] = []
    seen_root_ids: set[str] = set()
    for position, indices in enumerate(combinations[:TOTAL_ROOTS]):
        rows_by_level = tuple(
            pools[level_index][variant_index] for level_index, variant_index in enumerate(indices)
        )
        root_id = canonical_root_id(rows_by_level)
        if root_id in seen_root_ids:
            raise TopologyError(f"duplicate canonical D4 orbit in registry: {root_id}")
        seen_root_ids.add(root_id)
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
                root_id=root_id,
                split=_split_for_position(position),
                levels=levels,
            )
        )

    if len(roots) != TOTAL_ROOTS:
        raise TopologyError(
            f"registry denominator changed: expected {TOTAL_ROOTS}, got {len(roots)}"
        )
    return tuple(roots)


def registry(split: str | None = None) -> tuple[CanonicalTopologyRoot, ...]:
    roots = build_registry()
    if split is None:
        return roots
    valid_splits = {name for name, _size in SPLIT_SIZES}
    if split not in valid_splits:
        raise TopologyError(f"unknown split {split!r}; expected one of {sorted(valid_splits)}")
    return tuple(root for root in roots if root.split == split)


def get_root(root_id: str) -> CanonicalTopologyRoot:
    if not isinstance(root_id, str) or not root_id:
        raise TopologyError("root_id must be a non-empty string")
    for root in build_registry():
        if root.root_id == root_id:
            return root
    raise TopologyError(f"unknown canonical root_id: {root_id}")


def _resolve_transforms(
    root_id: str,
    *,
    transforms: Sequence[str] | None,
    d4_seed: int | None,
) -> tuple[str, str, str]:
    if transforms is not None and d4_seed is not None:
        raise TopologyError("provide transforms or d4_seed, not both")
    if d4_seed is not None:
        if isinstance(d4_seed, bool) or not isinstance(d4_seed, int):
            raise TopologyError("d4_seed must be an integer")
        digest = hashlib.sha256(f"{root_id}|{d4_seed}".encode("ascii")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        return tuple(rng.choice(TRANSFORMS) for _level in LEVEL_IDS)  # type: ignore[return-value]
    selected = ("identity", "identity", "identity") if transforms is None else tuple(transforms)
    if len(selected) != len(LEVEL_IDS) or any(item not in TRANSFORMS for item in selected):
        raise TopologyError("transforms must contain three registered D4 transform names")
    return selected  # type: ignore[return-value]


def materialize_root(
    root: CanonicalTopologyRoot | str,
    *,
    transforms: Sequence[str] | None = None,
    d4_seed: int | None = None,
) -> MaterializedTopologyRoot:
    canonical = get_root(root) if isinstance(root, str) else root
    if not isinstance(canonical, CanonicalTopologyRoot):
        raise TopologyError("root must be a CanonicalTopologyRoot or registered root_id")
    selected = _resolve_transforms(
        canonical.root_id,
        transforms=transforms,
        d4_seed=d4_seed,
    )
    levels = tuple(
        MaterializedLevel(
            level_id=level.level_id,
            purpose=_LEVEL_PURPOSES[level.level_id],
            oracle_policy=_ORACLE_POLICIES[level.level_id],
            transform=transform,
            rows=tuple(transform_rows(level.rows, transform)),
            spec=WorldSpec.from_grid(list(transform_rows(level.rows, transform))),
        )
        for level, transform in zip(canonical.levels, selected, strict=True)
    )
    actual_root_id = canonical_root_id(tuple(level.rows for level in levels))
    if actual_root_id != canonical.root_id:
        raise TopologyError(
            f"D4 materialization escaped its canonical orbit: "
            f"expected {canonical.root_id}, got {actual_root_id}"
        )
    return MaterializedTopologyRoot(
        root_id=canonical.root_id,
        split=canonical.split,
        transforms=selected,
        levels=levels,
    )


def materialize_twins(
    root: CanonicalTopologyRoot | str,
    *,
    transforms: Sequence[str] | None = None,
    d4_seed: int | None = None,
) -> tuple[RuleTwin, RuleTwin]:
    """Return mapping twins that share the exact same materialized public root."""

    materialized = materialize_root(root, transforms=transforms, d4_seed=d4_seed)
    return (
        RuleTwin(mapping=SwitchMapping.SAME_COLOR, root=materialized),
        RuleTwin(mapping=SwitchMapping.CROSS_COLOR, root=materialized),
    )


def confirmation_transforms(
    root: CanonicalTopologyRoot | str,
    *,
    seed: int = CONFIRMATION_D4_SEED,
) -> tuple[str, str, str]:
    """Return the frozen, exactly balanced confirmation D4 triple.

    Across 128 confirmation roots, every transform occurs exactly 16 times at
    each level.  Assignment is independent of model output and is frozen by the
    machine-config seed.
    """

    canonical = get_root(root) if isinstance(root, str) else root
    if not isinstance(canonical, CanonicalTopologyRoot) or canonical.split != "confirmation":
        raise TopologyError("balanced confirmation transforms require a confirmation root")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TopologyError("confirmation D4 seed must be an integer")
    roots = registry("confirmation")
    if len(roots) % len(TRANSFORMS):
        raise TopologyError("confirmation root count cannot be balanced across D4")
    try:
        index = next(
            i for i, candidate in enumerate(roots) if candidate.root_id == canonical.root_id
        )
    except StopIteration as error:
        raise TopologyError("confirmation root is absent from the frozen registry") from error
    selected: list[str] = []
    repeats = len(roots) // len(TRANSFORMS)
    for level_id in LEVEL_IDS:
        assignments = list(TRANSFORMS) * repeats
        random.Random(f"{seed}:{level_id}").shuffle(assignments)
        selected.append(assignments[index])
    return tuple(selected)  # type: ignore[return-value]


def materialize_confirmation_root(
    root: CanonicalTopologyRoot | str,
) -> MaterializedTopologyRoot:
    canonical = get_root(root) if isinstance(root, str) else root
    return materialize_root(canonical, transforms=confirmation_transforms(canonical))


def _reachable_with_closed_doors(spec: WorldSpec) -> frozenset[tuple[int, int]]:
    """Public navigation component used to reject cosmetic-only variation claims."""

    blocked = set(spec.walls) | {spec.red_door, spec.blue_door}
    seen = {spec.agent_start}
    queue = deque([spec.agent_start])
    while queue:
        row, col = queue.popleft()
        for candidate in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if candidate in seen or candidate in blocked or not spec.in_bounds(candidate):
                continue
            seen.add(candidate)
            queue.append(candidate)
    return frozenset(seen)


def _registered_policy_rollout(
    spec: WorldSpec,
    mapping: SwitchMapping,
    *,
    required_first_switch: Color | None = None,
) -> tuple[int, Color | None]:
    """Replay the real deterministic planner for topology-level pre-run audits."""

    from .planning import choose_action

    rule = Rule(mapping)
    oracle = shortest_plan(spec, rule, required_first_switch=required_first_switch)
    if oracle is None:
        raise TopologyError("registered-policy audit received an unsolvable level")
    cap = 3 * len(oracle)
    state = initial_state(spec)
    belief = TypedRule.UNKNOWN
    events: list[Event] = []
    first_switch: Color | None = None
    for action_index in range(1, cap + 1):
        action = choose_action(
            spec,
            state,
            belief,
            events,
            required_first_switch=required_first_switch,
        )
        candidate = step(spec, state, action, rule)
        changes: list[DoorEffect] = []
        if not state.red_door_open and candidate.red_door_open:
            changes.append(DoorEffect.OPEN_RED)
        if not state.blue_door_open and candidate.blue_door_open:
            changes.append(DoorEffect.OPEN_BLUE)
        if len(changes) > 1:
            raise TopologyError("headroom audit opened multiple doors in one action")
        switch = spec.switch_at(state.agent)
        event = Event(
            event_id=f"audit_{action_index:03d}",
            action=action.value,
            agent_on_switch=None if switch is None else switch.value,
            observed_door_change=changes[0] if changes else DoorEffect.NO_CHANGE,
            status="WIN" if candidate.terminated else "CONTINUE",
            movement_changed=candidate.agent != state.agent,
        )
        events.append(event)
        if first_switch is None and event.informative:
            if event.agent_on_switch is None:
                raise TopologyError("informative planner event lacks a switch color")
            first_switch = Color(event.agent_on_switch)
        implied = event.implied_rule()
        if implied is not None:
            belief = implied
        state = candidate
        if state.terminated:
            return action_index, first_switch
    raise TopologyError("registered planner exceeded the action cap during topology audit")


def _unknown_reset_action_count(spec: WorldSpec, mapping: SwitchMapping) -> int:
    """Model-free registered UNKNOWN policy used only for pre-run headroom."""

    actions, _first_switch = _registered_policy_rollout(spec, mapping)
    return actions


def audit_registry(*, exhaustive_d4: bool = False) -> dict[str, object]:
    """Audit denominator, topology validity, twin identity, and split orbit isolation."""

    roots = build_registry()
    counts = Counter(root.split for root in roots)
    expected_counts = dict(SPLIT_SIZES)
    if dict(counts) != expected_counts:
        raise TopologyError(f"registry split denominator changed: {dict(counts)}")

    root_ids = [root.root_id for root in roots]
    if len(root_ids) != len(set(root_ids)):
        raise TopologyError("a canonical D4 orbit appears in more than one registry row")
    by_split = {
        split: {root.root_id for root in roots if root.split == split}
        for split, _size in SPLIT_SIZES
    }
    for left_index, (left, _left_size) in enumerate(SPLIT_SIZES):
        for right, _right_size in SPLIT_SIZES[left_index + 1 :]:
            overlap = by_split[left] & by_split[right]
            if overlap:
                raise TopologyError(f"canonical D4 orbit leakage between {left} and {right}")

    unique_levels: dict[str, set[Rows]] = {level_id: set() for level_id in LEVEL_IDS}
    audited_levels: set[tuple[str, Rows]] = set()
    reachable_topologies: dict[str, set[frozenset[tuple[int, int]]]] = {
        level_id: set() for level_id in LEVEL_IDS
    }
    orbit_members_audited = 0
    l1_registered_policy_cells = 0
    root_headrooms: list[float] = []
    for root in roots:
        rows_by_level = tuple(level.rows for level in root.levels)
        if canonical_root_id(rows_by_level) != root.root_id:
            raise TopologyError(f"root_id does not bind its canonical rows: {root.root_id}")
        same_twin, cross_twin = materialize_twins(root)
        if same_twin.root is not cross_twin.root:
            raise TopologyError(f"mapping twins do not share one public root: {root.root_id}")
        l1 = root.levels[0]
        for mapping in SwitchMapping:
            planner_actions, first_switch = _registered_policy_rollout(
                l1.spec,
                mapping,
                required_first_switch=Color.RED,
            )
            oracle = shortest_plan(
                l1.spec,
                Rule(mapping),
                required_first_switch=Color.RED,
            )
            if oracle is None or planner_actions != len(oracle) or first_switch is not Color.RED:
                raise TopologyError(
                    f"root violates the registered L1 discovery policy: {root.root_id}"
                )
            l1_registered_policy_cells += 1
        headroom_cells: list[float] = []
        for level in root.levels[1:]:
            for mapping in SwitchMapping:
                oracle = shortest_plan(level.spec, Rule(mapping))
                if oracle is None:
                    raise TopologyError("headroom audit found an unsolvable registered level")
                reset_actions = _unknown_reset_action_count(level.spec, mapping)
                headroom_cells.append((reset_actions - len(oracle)) / len(oracle))
        root_headroom = sum(headroom_cells) / len(headroom_cells)
        if root_headroom <= 0:
            raise TopologyError(f"root lacks paired Full-vs-Reset headroom: {root.root_id}")
        root_headrooms.append(root_headroom)
        for level in root.levels:
            unique_levels[level.level_id].add(level.rows)
            reachable_topologies[level.level_id].add(_reachable_with_closed_doors(level.spec))
            key = (level.level_id, level.rows)
            if key not in audited_levels:
                _audit_level_rows(level.level_id, level.rows)
                audited_levels.add(key)
            if exhaustive_d4:
                for transform in TRANSFORMS:
                    transformed = tuple(transform_rows(level.rows, transform))
                    if canonicalize_level_rows(transformed) != level.rows:
                        raise TopologyError(
                            f"{root.root_id}/{level.level_id} has an unstable D4 canonical form"
                        )
                    _audit_level_rows(level.level_id, transformed)
                    orbit_members_audited += 1

    if any(len(reachable_topologies[level_id]) < 12 for level_id in LEVEL_IDS):
        raise TopologyError("registry lacks sufficient reachable navigation-topology variation")
    d4_balance = {
        level_id: Counter(
            confirmation_transforms(root)[level_index] for root in registry("confirmation")
        )
        for level_index, level_id in enumerate(LEVEL_IDS)
    }
    expected_per_transform = len(registry("confirmation")) // len(TRANSFORMS)
    if any(
        counts != Counter({transform: expected_per_transform for transform in TRANSFORMS})
        for counts in d4_balance.values()
    ):
        raise TopologyError("confirmation D4 assignment is not exactly balanced")

    return {
        "protocol_id": PROTOCOL_ID,
        "status": "TOPOLOGY_REGISTRY_VALID",
        "total_roots": len(roots),
        "split_counts": expected_counts,
        "unique_canonical_roots": len(set(root_ids)),
        "unique_level_topologies": {
            level_id: len(unique_levels[level_id]) for level_id in LEVEL_IDS
        },
        "unique_reachable_topologies": {
            level_id: len(reachable_topologies[level_id]) for level_id in LEVEL_IDS
        },
        "confirmation_d4_per_transform_per_level": expected_per_transform,
        "paired_headroom_roots": len(root_headrooms),
        "minimum_model_free_normalized_headroom": min(root_headrooms),
        "l1_registered_policy_cells": l1_registered_policy_cells,
        "orbit_members_audited": orbit_members_audited,
        "mapping_twins_per_root": 2,
    }


__all__ = [
    "CONFIRMATION_D4_SEED",
    "LEVEL_IDS",
    "LEVEL_SIZES",
    "PROTOCOL_ID",
    "SPLIT_ASSIGNMENT_SEED",
    "SPLIT_SIZES",
    "TOPOLOGY_GENERATION_SEED",
    "TOTAL_ROOTS",
    "CanonicalLevelTopology",
    "CanonicalTopologyRoot",
    "MaterializedTopologyRoot",
    "RuleTwin",
    "TopologyError",
    "audit_level",
    "audit_registry",
    "build_registry",
    "canonical_root_id",
    "canonicalize_level_rows",
    "confirmation_transforms",
    "get_root",
    "materialize_confirmation_root",
    "materialize_root",
    "materialize_twins",
    "registry",
]
