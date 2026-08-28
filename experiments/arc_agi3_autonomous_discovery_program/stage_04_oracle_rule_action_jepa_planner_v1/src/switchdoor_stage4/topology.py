"""Fresh, split-isolated topology roots and exact planning helpers."""

from __future__ import annotations

import hashlib
import json
import random
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import TRANSFORMS, transform_position, transform_rows
from switchdoor_three_level.model import (
    ACTIONS,
    MOVE_DELTAS,
    Action,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)

from .config import SPLITS, load_config
from .contracts import ContractError, TypedRule, canonical_sha256

Rows = tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LevelRoot:
    root_id: str
    split: str
    level_id: str
    canonical_rows: Rows
    visual_transforms: tuple[str, str]
    fork_switches: tuple[str, ...]

    @property
    def canonical_spec(self) -> WorldSpec:
        return WorldSpec.from_grid(list(self.canonical_rows))


def canonicalize_rows(rows: Sequence[str]) -> Rows:
    value = tuple(rows)
    try:
        WorldSpec.from_grid(list(value))
    except (TypeError, ValueError) as exc:
        raise ContractError(f"invalid SwitchDoor rows: {exc}") from exc
    return min(transform_rows(value, name) for name in TRANSFORMS)


def root_id(level_id: str, rows: Sequence[str], protocol_id: str) -> str:
    canonical = canonicalize_rows(rows)
    payload = json.dumps(
        {"protocol_id": protocol_id, "level_id": level_id, "rows": list(canonical)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"stage4_{level_id.lower()}_{hashlib.sha256(payload).hexdigest()[:20]}"


def shortest_distance(spec: WorldSpec, state: WorldState, rule: Rule) -> int | None:
    """Exact distance from an arbitrary valid public state; scorer/data use only."""

    if state.terminated:
        return 0
    queue: deque[tuple[WorldState, int]] = deque([(state, 0)])
    seen = {state}
    while queue:
        current, distance = queue.popleft()
        for action in ACTIONS:
            candidate = step(spec, current, action, rule)
            if candidate == current or candidate in seen:
                continue
            if candidate.terminated:
                return distance + 1
            seen.add(candidate)
            queue.append((candidate, distance + 1))
    return None


def optimal_first_actions(
    spec: WorldSpec,
    state: WorldState,
    rule: Rule | TypedRule,
) -> frozenset[Action]:
    compiled = rule.compile_environment_rule() if isinstance(rule, TypedRule) else rule
    distance = shortest_distance(spec, state, compiled)
    if distance is None or distance == 0:
        return frozenset()
    result: set[Action] = set()
    for action in ACTIONS:
        candidate = step(spec, state, action, compiled)
        if candidate == state:
            continue
        tail = shortest_distance(spec, candidate, compiled)
        if tail is not None and 1 + tail == distance:
            result.add(action)
    return frozenset(result)


def find_unique_rule_forks(spec: WorldSpec) -> dict[str, dict[SwitchMapping, Action]]:
    """Return every switch state with different unique SAME/CROSS first actions."""

    result: dict[str, dict[SwitchMapping, Action]] = {}
    for label, position in (("red", spec.red_switch), ("blue", spec.blue_switch)):
        state = WorldState(agent=position)
        actions = {
            mapping: optimal_first_actions(spec, state, Rule(mapping))
            for mapping in SwitchMapping
        }
        if all(len(value) == 1 for value in actions.values()):
            selected = {mapping: next(iter(value)) for mapping, value in actions.items()}
            if len(set(selected.values())) == 2:
                result[label] = selected
    return result


def robust_remaining_distance(spec: WorldSpec, state: WorldState) -> int | None:
    """Worst registered-rule distance, a unique target for one visible state."""

    distances = [shortest_distance(spec, state, Rule(mapping)) for mapping in SwitchMapping]
    if any(distance is None for distance in distances):
        return None
    return max(int(distance) for distance in distances if distance is not None)


def qualified_off_switch_position(spec: WorldSpec) -> tuple[int, int]:
    forbidden = {
        spec.red_switch,
        spec.blue_switch,
        spec.red_door,
        spec.blue_door,
        spec.goal,
    }
    preferred = [spec.agent_start] + [
        (row, col) for row in range(spec.grid_size) for col in range(spec.grid_size)
    ]
    for position in preferred:
        if position in spec.walls or position in forbidden:
            continue
        state = WorldState(agent=position)
        if robust_remaining_distance(spec, state) is not None:
            return position
    raise ContractError("root has no rule-robust off-switch neutral position")


def qualified_red_door_approach(spec: WorldSpec) -> tuple[WorldState, Action]:
    """Choose a legal red-door pass/block donor whose two states remain solvable."""

    door = spec.red_door
    forbidden_sources = {spec.red_door, spec.blue_door, spec.goal}
    for action in ACTIONS:
        if action not in MOVE_DELTAS:
            continue
        delta = MOVE_DELTAS[action]
        source = (door[0] - delta[0], door[1] - delta[1])
        if not spec.in_bounds(source) or source in spec.walls or source in forbidden_sources:
            continue
        closed = WorldState(agent=source)
        opened = WorldState(agent=source, red_door_open=True)
        if robust_remaining_distance(spec, closed) is None or robust_remaining_distance(spec, opened) is None:
            continue
        if any(
            robust_remaining_distance(spec, step(spec, opened, action, Rule(mapping))) is None
            for mapping in SwitchMapping
        ):
            continue
        if step(spec, opened, action, Rule(SwitchMapping.SAME_COLOR)) == opened:
            continue
        return closed, action
    raise ContractError("root has no rule-robust red-door pass/block donor")


def _audit_contexts(spec: WorldSpec, *, require_fork: bool) -> None:
    forks = find_unique_rule_forks(spec)
    if require_fork and set(forks) != {"red", "blue"}:
        raise ContractError("root lacks the two registered counterbalanced switch forks")
    for position in (spec.red_switch, spec.blue_switch):
        if robust_remaining_distance(spec, WorldState(agent=position)) is None:
            raise ContractError("a closed-switch causal context is not rule-robust solvable")
        both_open = WorldState(agent=position, red_door_open=True, blue_door_open=True)
        if robust_remaining_distance(spec, both_open) is None:
            raise ContractError("an already-open neutral context is not solvable")
    qualified_off_switch_position(spec)
    qualified_red_door_approach(spec)


def _audit_candidate(level_id: str, rows: Rows, *, require_fork: bool) -> None:
    spec = WorldSpec.from_grid(list(rows))
    expected = {"L1": 7, "L2": 7, "L3": 11}.get(level_id)
    if expected is None or spec.grid_size != expected:
        raise ContractError(f"{level_id} has the wrong grid size")
    lengths = []
    for mapping in SwitchMapping:
        distance = shortest_distance(spec, initial_state(spec), Rule(mapping))
        if distance is None:
            raise ContractError(f"{level_id} is unsolvable under {mapping.value}")
        lengths.append(distance)
    if len(set(lengths)) != 1:
        raise ContractError(f"{level_id} confounds mapping with initial oracle distance")
    _audit_contexts(spec, require_fork=require_fork)


def _symmetric_mutation_orbits(base_rows: Rows, level_id: str) -> tuple[tuple[tuple[int, int], ...], ...]:
    size = len(base_rows)
    allowed_rows = range(1, size - 1) if level_id == "L1" else range(3, size - 1)
    used: set[tuple[int, int]] = set()
    result: list[tuple[tuple[int, int], ...]] = []
    for row in allowed_rows:
        for col in range(1, size - 1):
            position = (row, col)
            if position in used:
                continue
            orbit = tuple(sorted({position, (row, size - 1 - col)}))
            used.update(orbit)
            tokens = {base_rows[r][c] for r, c in orbit}
            if tokens <= {".", "#"} and len(tokens) == 1:
                result.append(orbit)
    if not result:
        raise ContractError(f"{level_id} has no registered topology mutation cells")
    return tuple(result)


def _mutate_rows(base_rows: Rows, orbits: Sequence[Sequence[tuple[int, int]]], mask: int) -> Rows:
    grid = [list(row) for row in base_rows]
    for index, orbit in enumerate(orbits):
        if not mask & (1 << index):
            continue
        for row, col in orbit:
            grid[row][col] = "#" if grid[row][col] == "." else "."
    return tuple("".join(row) for row in grid)


def _candidate_masks(bit_count: int, *, seed: int, legacy_order: bool) -> Iterator[int]:
    if bit_count <= 16:
        masks = list(range(1, 1 << bit_count))
        if not legacy_order:
            masks.sort(
                key=lambda mask: hashlib.sha256(f"{seed}|{mask}".encode("ascii")).digest()
            )
        yield from masks
        return
    rng = random.Random(seed)
    seen: set[int] = set()
    for _ in range(100_000):
        count = 1 + rng.randrange(min(bit_count, 12))
        mask = sum(1 << index for index in rng.sample(range(bit_count), count))
        if mask not in seen:
            seen.add(mask)
            yield mask


def _accepted_variants(
    level_config: dict[str, object],
    *,
    seed: int,
    target_count: int,
    exclude: frozenset[Rows] = frozenset(),
    require_fork: bool = False,
    legacy_mask_order: bool = False,
) -> tuple[Rows, ...]:
    level_id = str(level_config["level_id"])
    raw_template = level_config["template"]
    if not isinstance(raw_template, list) or any(not isinstance(row, str) for row in raw_template):
        raise ContractError(f"{level_id} template is invalid")
    template = tuple(raw_template)
    base = canonicalize_rows(template)
    orbits = _symmetric_mutation_orbits(template, level_id)
    accepted: dict[Rows, None] = {}
    for mask in _candidate_masks(len(orbits), seed=seed, legacy_order=legacy_mask_order):
        candidate = canonicalize_rows(_mutate_rows(template, orbits, mask))
        if candidate == base or candidate in accepted or candidate in exclude:
            continue
        try:
            _audit_candidate(level_id, candidate, require_fork=require_fork)
        except ContractError:
            continue
        accepted[candidate] = None
        if len(accepted) == target_count:
            return tuple(accepted)
    raise ContractError(
        f"could not generate {target_count} fresh {level_id} topology orbits; "
        f"found {len(accepted)}"
    )


def _rank_rows(level_id: str, rows: Rows, seed: int) -> bytes:
    payload = f"{seed}|{level_id}|" + "|".join(rows)
    return hashlib.sha256(payload.encode("ascii")).digest()


def _visual_transforms(identity: str, seed: int) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}|{identity}".encode("ascii")).digest()
    first = digest[0] % len(TRANSFORMS)
    offset = 1 + digest[1] % (len(TRANSFORMS) - 1)
    second = (first + offset) % len(TRANSFORMS)
    return TRANSFORMS[first], TRANSFORMS[second]


@lru_cache(maxsize=1)
def build_registry() -> tuple[LevelRoot, ...]:
    config = load_config()
    environment = load_environment_config()
    if canonical_sha256(environment) != config["environment"]["config_sha256"]:
        raise ContractError("SwitchDoor environment config differs from the registered identity")
    population = config["population"]
    level_counts = population["level_counts"]
    prior = population["prior_orbit_exclusion"]
    protocol_id = str(config["protocol_id"])
    source_seed = int(prior["source_generation_seed"])
    generation_seed = int(population["root_generation_seed"])
    split_seed = int(population["split_assignment_seed"])
    visual_seed = int(population["visual_transform_seed"])
    roots: list[LevelRoot] = []

    for level_index, raw_level in enumerate(environment["levels"]):
        level_config = dict(raw_level)
        level_id = str(level_config["level_id"])
        prior_count = int(prior["first_accepted_orbits_by_level"][level_id])
        excluded = frozenset(
            _accepted_variants(
                level_config,
                seed=source_seed + level_index * 10_003,
                target_count=prior_count,
                legacy_mask_order=True,
            )
        )
        needed = sum(int(level_counts[split][level_id]) for split in SPLITS)
        variants = list(
            _accepted_variants(
                level_config,
                seed=generation_seed + level_index * 10_003,
                target_count=needed,
                exclude=excluded,
                require_fork=level_id in {"L2", "L3"},
            )
        )
        variants.sort(key=lambda rows: _rank_rows(level_id, rows, split_seed))
        cursor = 0
        for split in SPLITS:
            count = int(level_counts[split][level_id])
            for rows in variants[cursor : cursor + count]:
                identity = root_id(level_id, rows, protocol_id)
                forks = find_unique_rule_forks(WorldSpec.from_grid(list(rows)))
                roots.append(
                    LevelRoot(
                        root_id=identity,
                        split=split,
                        level_id=level_id,
                        canonical_rows=rows,
                        visual_transforms=_visual_transforms(identity, visual_seed),
                        fork_switches=tuple(label for label in ("red", "blue") if label in forks),
                    )
                )
            cursor += count
        if cursor != len(variants):
            raise ContractError(f"{level_id} split allocation did not consume its pool")

    expected = population["root_counts"]
    for split in SPLITS:
        observed = sum(root.split == split for root in roots)
        if observed != int(expected[split]):
            raise ContractError(f"{split} root denominator changed: {observed}")
    identities = [root.root_id for root in roots]
    orbits = [(root.level_id, root.canonical_rows) for root in roots]
    if len(identities) != len(set(identities)) or len(orbits) != len(set(orbits)):
        raise ContractError("a canonical topology orbit was reused")
    if any(
        root.split == "confirmation" and root.fork_switches != ("red", "blue")
        for root in roots
    ):
        raise ContractError("confirmation contains a root without both action forks")
    return tuple(sorted(roots, key=lambda root: (SPLITS.index(root.split), root.root_id)))


def registry(split: str | None = None) -> tuple[LevelRoot, ...]:
    roots = build_registry()
    if split is None:
        return roots
    if split not in SPLITS:
        raise ContractError(f"unknown split: {split!r}")
    return tuple(root for root in roots if root.split == split)


def materialize_spec(root: LevelRoot, visual_twin: int) -> tuple[str, WorldSpec]:
    if visual_twin not in (0, 1):
        raise ContractError("visual_twin must be 0 or 1")
    transform = root.visual_transforms[visual_twin]
    return transform, WorldSpec.from_grid(list(transform_rows(root.canonical_rows, transform)))


def transform_state(state: WorldState, size: int, transform: str) -> WorldState:
    return WorldState(
        agent=transform_position(state.agent, size, transform),
        red_door_open=state.red_door_open,
        blue_door_open=state.blue_door_open,
        terminated=state.terminated,
    )


def transform_action(action: Action, size: int, transform: str) -> Action:
    if action is Action.INTERACT:
        return action
    center = (size // 2, size // 2)
    delta = MOVE_DELTAS[action]
    destination = (center[0] + delta[0], center[1] + delta[1])
    transformed_center = transform_position(center, size, transform)
    transformed_destination = transform_position(destination, size, transform)
    transformed_delta = (
        transformed_destination[0] - transformed_center[0],
        transformed_destination[1] - transformed_center[1],
    )
    for candidate, candidate_delta in MOVE_DELTAS.items():
        if candidate_delta == transformed_delta:
            return candidate
    raise ContractError("D4 transform produced an unknown movement delta")


__all__ = [
    "LevelRoot",
    "build_registry",
    "canonicalize_rows",
    "find_unique_rule_forks",
    "materialize_spec",
    "optimal_first_actions",
    "qualified_off_switch_position",
    "qualified_red_door_approach",
    "registry",
    "robust_remaining_distance",
    "root_id",
    "shortest_distance",
    "transform_action",
    "transform_state",
]
