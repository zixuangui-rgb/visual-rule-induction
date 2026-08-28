"""Frozen Stage 3 challenge roster, structural assay and paired schedule."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Any

from switchdoor_ab.contracts import DoorEffect, Event, TypedRule
from switchdoor_ab.environment import PublicObservation, SpecEpisodeEnv
from switchdoor_ab.planning import choose_action, movement_plan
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
)
from switchdoor_ab.topology import PROTOCOL_ID as SOURCE_PROTOCOL_ID
from switchdoor_ab.topology import (
    registry as source_registry,
)
from switchdoor_three_level.layouts import TRANSFORMS
from switchdoor_three_level.model import (
    Action,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)
from switchdoor_three_level.solver import shortest_plan

from .config import canonical_sha256, load_config

ARMS = ("active_multi_belief", "reactive_single_commit")


class Stage3TopologyError(TopologyError):
    """A frozen roster, challenge or paired schedule drifted."""


@dataclass(frozen=True, slots=True)
class Stage3Root:
    candidate_position: int
    source_root_id: str
    execution_pair_id: str
    canonical: CanonicalTopologyRoot

    @property
    def root_id(self) -> str:
        return self.canonical.root_id


@dataclass(frozen=True, slots=True)
class Stage3RunBlock:
    block_index: int
    root_id: str
    candidate_position: int
    mapping: SwitchMapping
    model_seed: int
    initial_commit: TypedRule
    arm_order: tuple[str, str]

    @property
    def block_id(self) -> str:
        return f"s3_pos{self.candidate_position:05d}_{self.mapping.value}_seed{self.model_seed}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_index": self.block_index,
            "block_id": self.block_id,
            "root_id": self.root_id,
            "candidate_position": self.candidate_position,
            "mapping": self.mapping.value,
            "model_seed": self.model_seed,
            "initial_commit": self.initial_commit.value,
            "arm_order": list(self.arm_order),
        }


def _seeded_rng(domain: str, seed: int, *parts: object) -> random.Random:
    payload = "|".join((domain, str(seed), *(str(part) for part in parts))).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:16], "big"))


def _rank_combination(indices: tuple[int, int, int]) -> bytes:
    payload = f"{SOURCE_PROTOCOL_ID}|{SPLIT_ASSIGNMENT_SEED}|{indices[0]}|{indices[1]}|{indices[2]}"
    return hashlib.sha256(payload.encode("ascii")).digest()


@lru_cache(maxsize=1)
def _source_pools_and_stream() -> tuple[
    tuple[tuple[tuple[str, ...], ...], ...], tuple[tuple[int, int, int], ...]
]:
    config = load_config()
    randomization = config["randomization"]
    if (
        randomization["source_topology_generation_seed"] != TOPOLOGY_GENERATION_SEED
        or randomization["source_split_assignment_seed"] != SPLIT_ASSIGNMENT_SEED
    ):
        raise Stage3TopologyError("source topology identities differ from A/B")
    roots = source_registry()
    expected = int(config["population"]["source_registry_roots"])
    if len(roots) != expected:
        raise Stage3TopologyError("source registry denominator changed")
    pools = tuple(
        tuple(sorted({root.levels[index].rows for root in roots}))
        for index in range(len(LEVEL_IDS))
    )
    stream = list(product(*(range(len(pool)) for pool in pools)))
    stream.sort(key=_rank_combination)
    reconstructed = tuple(
        canonical_root_id(tuple(pools[index][row[index]] for index in range(3)))
        for row in stream[:expected]
    )
    if reconstructed != tuple(root.root_id for root in roots):
        raise Stage3TopologyError("public source stream no longer reconstructs A/B exactly")
    return pools, tuple(stream)


def _rows_for(indices: tuple[int, int, int]) -> tuple[tuple[str, ...], ...]:
    pools, _stream = _source_pools_and_stream()
    return tuple(pools[index][indices[index]] for index in range(3))


def _execution_pair_id(rows: tuple[tuple[str, ...], ...]) -> str:
    return canonical_sha256({"L2": list(rows[1]), "L3": list(rows[2])})


def _selected_positions() -> tuple[int, ...]:
    config = load_config()
    population = config["population"]
    prior_stop = int(population["prior_consumed_stream_stop_position_exclusive"])
    expected = int(population["confirmation_canonical_roots"])
    _pools, stream = _source_pools_and_stream()
    seen = {_execution_pair_id(_rows_for(row)) for row in stream[:prior_stop]}
    selected: list[int] = []
    for position, row in enumerate(stream[prior_stop:], start=prior_stop):
        pair_id = _execution_pair_id(_rows_for(row))
        if pair_id in seen:
            continue
        seen.add(pair_id)
        selected.append(position)
        if len(selected) == expected:
            break
    registered = tuple(int(item) for item in population["selected_source_candidate_positions"])
    if tuple(selected) != registered:
        raise Stage3TopologyError("registered novel execution-pair selector drifted")
    return registered


@lru_cache(maxsize=1)
def build_stage3_registry() -> tuple[Stage3Root, ...]:
    config = load_config()
    diagnostic_rows = tuple(config["population"]["diagnostic_canonical_rows"])
    _pools, stream = _source_pools_and_stream()
    prior_stop = int(config["population"]["prior_consumed_stream_stop_position_exclusive"])
    historical_ids = {canonical_root_id(_rows_for(row)) for row in stream[:prior_stop]}
    historical_pairs = {_execution_pair_id(_rows_for(row)) for row in stream[:prior_stop]}
    roots: list[Stage3Root] = []
    source_ids: set[str] = set()
    pair_ids: set[str] = set()
    stage3_ids: set[str] = set()
    for position in _selected_positions():
        source_rows = _rows_for(stream[position])
        source_id = canonical_root_id(source_rows)
        pair_id = _execution_pair_id(source_rows)
        stage3_rows = (diagnostic_rows, source_rows[1], source_rows[2])
        stage3_id = canonical_root_id(stage3_rows)
        levels = tuple(
            CanonicalLevelTopology(
                level_id=level_id,
                rows=rows,
                spec=WorldSpec.from_grid(list(rows)),
            )
            for level_id, rows in zip(LEVEL_IDS, stage3_rows, strict=True)
        )
        if source_id in historical_ids or pair_id in historical_pairs:
            raise Stage3TopologyError("Stage 3 source or execution pair overlaps prior use")
        if source_id in source_ids or pair_id in pair_ids or stage3_id in stage3_ids:
            raise Stage3TopologyError("Stage 3 root roster contains a duplicate")
        if stage3_id in historical_ids:
            raise Stage3TopologyError("Stage 3 composite root overlaps a historical root orbit")
        source_ids.add(source_id)
        pair_ids.add(pair_id)
        stage3_ids.add(stage3_id)
        roots.append(
            Stage3Root(
                candidate_position=position,
                source_root_id=source_id,
                execution_pair_id=pair_id,
                canonical=CanonicalTopologyRoot(
                    root_id=stage3_id,
                    split="stage3_confirmation",
                    levels=levels,
                ),
            )
        )
    if len(roots) != int(config["population"]["confirmation_canonical_roots"]):
        raise Stage3TopologyError("Stage 3 root denominator changed")
    return tuple(roots)


def get_stage3_root(root_id: str) -> Stage3Root:
    for root in build_stage3_registry():
        if root.root_id == root_id:
            return root
    raise Stage3TopologyError(f"unknown Stage 3 root: {root_id!r}")


@lru_cache(maxsize=1)
def _d4_by_root() -> dict[str, tuple[str, str, str]]:
    config = load_config()
    roots = build_stage3_registry()
    seed = int(config["randomization"]["stage3_d4_seed"])
    if len(roots) % len(TRANSFORMS):
        raise Stage3TopologyError("root count cannot balance all D4 transforms")
    repeats = len(roots) // len(TRANSFORMS)
    assignments: dict[str, list[str]] = {root.root_id: [] for root in roots}
    for level_id in LEVEL_IDS:
        values = list(TRANSFORMS) * repeats
        _seeded_rng("stage3-d4", seed, level_id).shuffle(values)
        for root, transform in zip(roots, values, strict=True):
            assignments[root.root_id].append(transform)
    return {root_id: tuple(values) for root_id, values in assignments.items()}  # type: ignore[return-value]


def stage3_transforms(root: Stage3Root | str) -> tuple[str, str, str]:
    selected = get_stage3_root(root) if isinstance(root, str) else root
    try:
        return _d4_by_root()[selected.root_id]
    except KeyError as error:
        raise Stage3TopologyError("root is absent from the D4 assignment") from error


def materialize_stage3_root(root: Stage3Root | str) -> MaterializedTopologyRoot:
    selected = get_stage3_root(root) if isinstance(root, str) else root
    return materialize_root(selected.canonical, transforms=stage3_transforms(selected))


@lru_cache(maxsize=1)
def build_run_schedule() -> tuple[Stage3RunBlock, ...]:
    config = load_config()
    roots = build_stage3_registry()
    seeds = tuple(int(seed) for seed in config["population"]["model_seeds"])
    mappings = tuple(SwitchMapping(item) for item in config["population"]["mapping_twins"])
    randomization = config["randomization"]

    commits: dict[tuple[str, int], TypedRule] = {}
    for seed in seeds:
        values = [TypedRule.SAME_COLOR] * (len(roots) // 2) + [TypedRule.CROSS_COLOR] * (
            len(roots) // 2
        )
        _seeded_rng("stage3-commit", int(randomization["stage3_commit_seed"]), seed).shuffle(values)
        for root, value in zip(roots, values, strict=True):
            commits[(root.root_id, seed)] = value

    identities: list[tuple[Stage3Root, SwitchMapping, int]] = []
    for seed in seeds:
        batch = [(root, mapping, seed) for root in roots for mapping in mappings]
        _seeded_rng(
            "stage3-block-order", int(randomization["stage3_block_order_seed"]), seed
        ).shuffle(batch)
        identities.extend(batch)

    arm_orders: dict[tuple[str, SwitchMapping, int], tuple[str, str]] = {}
    for seed in seeds:
        batch = [identity for identity in identities if identity[2] == seed]
        first = [ARMS[0]] * (len(batch) // 2) + [ARMS[1]] * (len(batch) // 2)
        _seeded_rng("stage3-arm-order", int(randomization["stage3_arm_order_seed"]), seed).shuffle(
            first
        )
        for (root, mapping, _seed), first_arm in zip(batch, first, strict=True):
            second = ARMS[1] if first_arm == ARMS[0] else ARMS[0]
            arm_orders[(root.root_id, mapping, seed)] = (first_arm, second)

    blocks = tuple(
        Stage3RunBlock(
            block_index=index,
            root_id=root.root_id,
            candidate_position=root.candidate_position,
            mapping=mapping,
            model_seed=seed,
            initial_commit=commits[(root.root_id, seed)],
            arm_order=arm_orders[(root.root_id, mapping, seed)],
        )
        for index, (root, mapping, seed) in enumerate(identities, start=1)
    )
    expected = int(config["fixed_denominator"]["registered_run_blocks"])
    if (
        len(blocks) != expected
        or len({(row.root_id, row.mapping, row.model_seed) for row in blocks}) != expected
    ):
        raise Stage3TopologyError("run-block denominator changed")
    return blocks


def run_schedule_sha256() -> str:
    return canonical_sha256([block.to_dict() for block in build_run_schedule()])


def _event(
    index: int,
    spec: WorldSpec,
    before: WorldState,
    after: WorldState,
    action: Action,
) -> Event:
    changes: list[DoorEffect] = []
    if not before.red_door_open and after.red_door_open:
        changes.append(DoorEffect.OPEN_RED)
    if not before.blue_door_open and after.blue_door_open:
        changes.append(DoorEffect.OPEN_BLUE)
    switch = spec.switch_at(before.agent)
    return Event(
        event_id=f"audit-{index}",
        action=action.value,
        agent_on_switch=None if switch is None else switch.value,
        observed_door_change=changes[0] if changes else DoorEffect.NO_CHANGE,
        status="WIN" if after.terminated else "CONTINUE",
        movement_changed=before.agent != after.agent,
    )


def _reactive_execution_actions(
    specs: tuple[WorldSpec, WorldSpec], mapping: SwitchMapping, commitment: TypedRule
) -> int:
    belief = commitment
    total = 0
    for spec in specs:
        oracle = shortest_plan(spec, Rule(mapping))
        if oracle is None or not oracle:
            raise Stage3TopologyError("execution challenge is unsolvable")
        state = initial_state(spec)
        events: list[Event] = []
        for index in range(1, 3 * len(oracle) + 1):
            action = choose_action(spec, state, belief, events)
            after = step(spec, state, action, Rule(mapping))
            factual = _event(index, spec, state, after, action)
            events.append(factual)
            belief = factual.implied_rule() or belief
            total += 1
            state = after
            if state.terminated:
                break
        else:
            raise Stage3TopologyError("exact reactive reference exceeded the action cap")
    return total


def _audit_diagnostic(spec: WorldSpec) -> dict[str, int]:
    state = initial_state(spec)
    direct = movement_plan(spec, state, spec.goal)
    to_probe = movement_plan(spec, state, spec.red_switch)
    if direct is None or to_probe is None or not direct or not to_probe:
        raise Stage3TopologyError("diagnostic direct/probe route is missing")
    probed = step(spec, state, to_probe[0], Rule(SwitchMapping.SAME_COLOR))
    for action in to_probe[1:]:
        probed = step(spec, probed, action, Rule(SwitchMapping.SAME_COLOR))
    if probed.agent != spec.red_switch:
        raise Stage3TopologyError("diagnostic route does not arrive at the red probe")
    after_same = step(spec, probed, Action.INTERACT, Rule(SwitchMapping.SAME_COLOR))
    after_cross = step(spec, probed, Action.INTERACT, Rule(SwitchMapping.CROSS_COLOR))
    if (after_same.red_door_open, after_same.blue_door_open) == (
        after_cross.red_door_open,
        after_cross.blue_door_open,
    ):
        raise Stage3TopologyError("diagnostic probe does not distinguish the two rules")
    after_probe = movement_plan(spec, after_same, spec.goal)
    if after_probe is None or len(to_probe) + 1 + len(after_probe) != len(direct) + 1:
        raise Stage3TopologyError("diagnostic probe must cost exactly one primitive action")
    return {"direct_actions": len(direct), "probe_actions": len(direct) + 1}


def _initial_public_observations(
    specs: tuple[WorldSpec, WorldSpec, WorldSpec], mapping: SwitchMapping
) -> tuple[PublicObservation, PublicObservation, PublicObservation]:
    """Obtain every level's reset observation through the real public environment API."""

    environment = SpecEpisodeEnv(specs)
    observations = [environment.reset(mapping)]
    for spec in specs[:-1]:
        plan = shortest_plan(spec, Rule(mapping))
        if plan is None or not plan:
            raise Stage3TopologyError("mapping-twin audit level is not solvable")
        result = None
        for action in plan:
            result = environment.step(action)
        if result is None or not result.level_done:
            raise Stage3TopologyError("mapping-twin audit plan did not finish the level")
        observations.append(environment.advance_level())
    if len(observations) != 3:
        raise Stage3TopologyError("mapping-twin audit level count changed")
    return observations[0], observations[1], observations[2]


def audit_stage3_topology() -> dict[str, Any]:
    config = load_config()
    roots = build_stage3_registry()
    d4_counts = {
        level_id: Counter(stage3_transforms(root)[index] for root in roots)
        for index, level_id in enumerate(LEVEL_IDS)
    }
    expected_d4 = Counter({name: len(roots) // len(TRANSFORMS) for name in TRANSFORMS})
    if any(value != expected_d4 for value in d4_counts.values()):
        raise Stage3TopologyError("D4 assignment is not exactly balanced")

    exact_differences: list[float] = []
    for root in roots:
        materialized = materialize_stage3_root(root)
        diagnostic, execution_1, execution_2 = materialized.levels
        diagnostic_audit = _audit_diagnostic(diagnostic.spec)
        audit_level("L2", execution_1.rows)
        audit_level("L3", execution_2.rows)
        specs = tuple(level.spec for level in materialized.levels)
        same_observations = _initial_public_observations(specs, SwitchMapping.SAME_COLOR)
        cross_observations = _initial_public_observations(specs, SwitchMapping.CROSS_COLOR)
        if same_observations != cross_observations:
            raise Stage3TopologyError("mapping twins differ before real rule feedback")

        execution_specs = (execution_1.spec, execution_2.spec)
        for commitment in (TypedRule.SAME_COLOR, TypedRule.CROSS_COLOR):
            active: list[int] = []
            reactive: list[int] = []
            for mapping in SwitchMapping:
                oracle_execution = sum(
                    len(plan)
                    for spec in execution_specs
                    if (plan := shortest_plan(spec, Rule(mapping))) is not None
                )
                if oracle_execution <= 0:
                    raise Stage3TopologyError("execution oracle denominator is invalid")
                active.append(diagnostic_audit["probe_actions"] + oracle_execution)
                reactive.append(
                    diagnostic_audit["direct_actions"]
                    + _reactive_execution_actions(execution_specs, mapping, commitment)
                )
            exact_differences.append(sum(reactive) / 2 - sum(active) / 2)

    registered_difference = float(
        config["model_free_manipulation_audit"][
            "exact_control_expected_reactive_minus_active_raw_actions_per_root_mapping_pair_mean"
        ]
    )
    if any(abs(value - registered_difference) > 1e-12 for value in exact_differences):
        raise Stage3TopologyError("model-free manipulation audit changed")

    schedule = build_run_schedule()
    commit_counts = {
        seed: Counter(
            block.initial_commit.value
            for block in schedule
            if block.model_seed == seed and block.mapping is SwitchMapping.SAME_COLOR
        )
        for seed in config["population"]["model_seeds"]
    }
    if any(
        counts != Counter({"SAME_COLOR": 16, "CROSS_COLOR": 16})
        for counts in commit_counts.values()
    ):
        raise Stage3TopologyError("reactive commitment assignment is not exactly balanced")
    first_arm_counts = Counter((row.model_seed, row.arm_order[0]) for row in schedule)
    if any(first_arm_counts[(seed, arm)] != 32 for seed in (0, 1, 2) for arm in ARMS):
        raise Stage3TopologyError("first-arm assignment is not exactly balanced")

    return {
        "protocol_id": config["protocol_id"],
        "status": "STAGE3_TOPOLOGY_VALID",
        "canonical_roots": len(roots),
        "candidate_positions": list(_selected_positions()),
        "unique_source_roots": len({root.source_root_id for root in roots}),
        "unique_execution_pairs": len({root.execution_pair_id for root in roots}),
        "unique_stage3_roots": len({root.root_id for root in roots}),
        "historical_overlap": 0,
        "d4_per_transform_per_level": {
            level_id: dict(sorted(counts.items())) for level_id, counts in d4_counts.items()
        },
        "model_free_exact_contrast": registered_difference,
        "model_free_cells": len(exact_differences),
        "run_blocks": len(schedule),
        "trajectory_rows": len(schedule) * len(ARMS),
        "commit_counts_by_seed": {
            str(seed): dict(sorted(counts.items())) for seed, counts in commit_counts.items()
        },
        "first_arm_counts": {
            f"seed{seed}:{arm}": first_arm_counts[(seed, arm)] for seed in (0, 1, 2) for arm in ARMS
        },
        "run_schedule_sha256": run_schedule_sha256(),
    }


def root_manifest_rows() -> list[dict[str, Any]]:
    return [
        {
            "root_id": root.root_id,
            "source_candidate_position": root.candidate_position,
            "source_root_id": root.source_root_id,
            "execution_pair_id": root.execution_pair_id,
            "transforms": list(stage3_transforms(root)),
        }
        for root in build_stage3_registry()
    ]


__all__ = [
    "ARMS",
    "Stage3Root",
    "Stage3RunBlock",
    "Stage3TopologyError",
    "audit_stage3_topology",
    "build_run_schedule",
    "build_stage3_registry",
    "get_stage3_root",
    "materialize_stage3_root",
    "root_manifest_rows",
    "run_schedule_sha256",
    "stage3_transforms",
]
