"""Fresh L3 roots and preregistered Stage 5 evaluation-cell assignments."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from switchdoor_ab.topology import registry as reader_registry
from switchdoor_stage4.data import CausalTransition, build_causal_cube
from switchdoor_stage4.topology import (
    LevelRoot,
    _accepted_variants,
    find_unique_rule_forks,
)
from switchdoor_stage4b.population import confirmation_registry, prior_orbit_union
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import TRANSFORMS
from switchdoor_three_level.model import ACTIONS, WorldSpec

from .config import load_config
from .contracts import ContractError, canonical_sha256
from .history import DELAYED_TEMPLATES


@dataclass(frozen=True, slots=True)
class FormalRootAssignment:
    """One independent root plus nested, non-independent repeated measures."""

    assignment_index: int
    root: LevelRoot
    history_template_id: str
    evaluation_transform: str
    evaluation_context_id: str
    evaluation_visual_twin: int = 0

    @property
    def root_id(self) -> str:
        return self.root.root_id

    @property
    def canonical_rows(self) -> tuple[str, ...]:
        return self.root.canonical_rows

    # Narrow aliases keep the schedule module independent of the concrete
    # population dataclass while retaining explicit names in this module.
    @property
    def template_id(self) -> str:
        return self.history_template_id

    @property
    def transform(self) -> str:
        return self.evaluation_transform

    @property
    def context_id(self) -> str:
        return self.evaluation_context_id


@dataclass(frozen=True, slots=True)
class BridgeAssignment:
    root: LevelRoot
    evaluation_context_id: str
    evaluation_visual_twin: int = 0

    @property
    def root_id(self) -> str:
        return self.root.root_id

    @property
    def transform(self) -> str:
        return self.root.visual_transforms[0]

    @property
    def context_id(self) -> str:
        return self.evaluation_context_id


def _formal_config() -> dict[str, Any]:
    value = load_config()["population"]["formal"]
    if not isinstance(value, dict):
        raise ContractError("formal population config must be an object")
    return value


def _l3_environment_config() -> tuple[int, dict[str, Any]]:
    for index, raw_level in enumerate(load_environment_config()["levels"]):
        if raw_level["level_id"] == "L3":
            return index, dict(raw_level)
    raise ContractError("source environment does not contain L3")


def _root_id(rows: tuple[str, ...]) -> str:
    identity = canonical_sha256(
        {
            "protocol_id": load_config()["protocol_id"],
            "level_id": "L3",
            "canonical_rows": list(rows),
        }
    )
    return f"stage5_l3_{identity[:20]}"


@lru_cache(maxsize=1)
def excluded_l3_orbits() -> frozenset[tuple[str, ...]]:
    """All historical L3 orbits plus Stage 4B's held-out confirmation."""

    prior = {rows for level_id, rows in prior_orbit_union() if level_id == "L3"}
    # Stage 3 execution L3s are drawn from the original A/B L3 pool.  Bind that
    # relationship through A/B's public registry instead of importing Stage 3
    # implementation details into the new scientific package.
    legacy_ab = {root.levels[2].rows for root in reader_registry()}
    if not legacy_ab <= prior:
        raise ContractError("Stage 4B prior union no longer covers the legacy A/B L3 pool")
    stage4b = {root.canonical_rows for root in confirmation_registry()}
    if prior & stage4b:
        raise ContractError("Stage 4B confirmation unexpectedly overlaps its prior union")
    return frozenset(prior | stage4b)


def _rank_root(root_id: str, seed: int) -> bytes:
    return hashlib.sha256(f"stage5-root-order|{seed}|{root_id}".encode("ascii")).digest()


def _seeded_rng(domain: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{domain}|{seed}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def _balanced_cell_slots(seed: int) -> list[tuple[str, str]]:
    slots = [
        (transform, context)
        for transform in TRANSFORMS
        for context in ("red_switch_closed", "blue_switch_closed")
        for _repeat in range(4)
    ]
    _seeded_rng("stage5-cell-assignment", seed).shuffle(slots)
    return slots


def _balanced_history_slots(seed: int) -> list[str]:
    slots = [template.template_id for template in DELAYED_TEMPLATES for _repeat in range(4)]
    _seeded_rng("stage5-history-assignment", seed).shuffle(slots)
    return slots


@lru_cache(maxsize=1)
def formal_registry() -> tuple[FormalRootAssignment, ...]:
    """Generate 64 roots using structural criteria only, then freeze assignments."""

    formal = _formal_config()
    if (
        formal["level_id"] != "L3"
        or formal["split"] != "stage5_formal"
        or formal["learned_score_based_root_selection"] is not False
    ):
        raise ContractError("formal population selection contract changed")
    expected = int(formal["root_count"])
    if expected != 64 or len(DELAYED_TEMPLATES) != int(formal["history_template_count"]):
        raise ContractError("formal root or history-template denominator changed")
    _level_index, level_config = _l3_environment_config()
    excluded = excluded_l3_orbits()
    variants = _accepted_variants(
        level_config,
        seed=int(formal["root_generation_seed"]),
        target_count=expected,
        exclude=excluded,
        require_fork=True,
    )
    root_ids = [_root_id(rows) for rows in variants]
    if len(root_ids) != len(set(root_ids)):
        raise ContractError("fresh root identities are not unique")
    ordered = sorted(
        zip(root_ids, variants, strict=True),
        key=lambda pair: _rank_root(pair[0], int(formal["template_assignment_seed"])),
    )
    cell_slots = _balanced_cell_slots(int(formal["visual_transform_seed"]))
    history_slots = _balanced_history_slots(int(formal["template_assignment_seed"]))
    assignments: list[FormalRootAssignment] = []
    for index, ((identity, rows), (transform, context), template_id) in enumerate(
        zip(ordered, cell_slots, history_slots, strict=True)
    ):
        transform_index = TRANSFORMS.index(transform)
        other_transform = TRANSFORMS[(transform_index + 1) % len(TRANSFORMS)]
        # The first visual twin is the one preregistered for formal scoring.  A
        # distinct second twin is retained solely so the frozen causal-cube
        # constructor can independently re-audit all eight qualified cells.
        root = LevelRoot(
            root_id=identity,
            split=str(formal["split"]),
            level_id="L3",
            canonical_rows=rows,
            visual_transforms=(transform, other_transform),
            fork_switches=tuple(
                label
                for label in ("red", "blue")
                if label in find_unique_rule_forks(WorldSpec.from_grid(list(rows)))
            ),
        )
        assignments.append(
            FormalRootAssignment(
                assignment_index=index,
                root=root,
                history_template_id=template_id,
                evaluation_transform=transform,
                evaluation_context_id=context,
            )
        )

    if len(assignments) != expected:
        raise ContractError("formal root denominator changed")
    orbits = {assignment.canonical_rows for assignment in assignments}
    if len(orbits) != expected or orbits & excluded:
        raise ContractError("formal population reuses an excluded canonical L3 orbit")
    if any(assignment.root.fork_switches != ("red", "blue") for assignment in assignments):
        raise ContractError("formal root lacks both unique rule-sensitive action forks")
    _audit_assignment_balance(assignments)
    return tuple(assignments)


@lru_cache(maxsize=1)
def bridge_assignment() -> BridgeAssignment:
    """One disjoint development-only state for the six-cell interface census."""

    bridge = load_config()["population"]["bridge"]
    _level_index, level_config = _l3_environment_config()
    formal_orbits = {item.canonical_rows for item in formal_registry()}
    excluded = excluded_l3_orbits() | formal_orbits
    variants = _accepted_variants(
        level_config,
        seed=int(bridge["root_generation_seed"]),
        target_count=1,
        exclude=excluded,
        require_fork=True,
    )
    rows = variants[0]
    transform = str(bridge["visual_transform"])
    if transform not in TRANSFORMS:
        raise ContractError("bridge visual transform is not registered")
    transform_index = TRANSFORMS.index(transform)
    root = LevelRoot(
        root_id=f"stage5_bridge_l3_{canonical_sha256({'protocol_id': load_config()['protocol_id'], 'canonical_rows': list(rows)})[:20]}",
        split="stage5_bridge_interface",
        level_id="L3",
        canonical_rows=rows,
        visual_transforms=(transform, TRANSFORMS[(transform_index + 1) % len(TRANSFORMS)]),
        fork_switches=("red", "blue"),
    )
    if rows in excluded or set(find_unique_rule_forks(root.canonical_spec)) != {"red", "blue"}:
        raise ContractError("bridge root is not fresh and structurally qualified")
    result = BridgeAssignment(root, str(bridge["switch_context"]))
    if len(bridge_cell_transitions(result)) != 10:
        raise ContractError("bridge interface cell denominator changed")
    return result


def bridge_cell_transitions(
    assignment: BridgeAssignment | None = None,
) -> tuple[CausalTransition, ...]:
    selected = assignment
    if selected is None:
        # Avoid recursive cache entry while bridge_assignment validates itself.
        selected = bridge_assignment()
    transitions = tuple(
        CausalTransition(deepcopy(transition.record), transition.current_png, transition.next_png)
        for transition in _causal_cube(selected.root)
        if transition.record["decision"]
        and int(transition.record["visual_twin"]) == selected.evaluation_visual_twin
        and transition.record["context_id"] == selected.evaluation_context_id
    )
    if len(transitions) != 10:
        raise ContractError("bridge interface cell must contain paired five-action twins")
    return transitions


def _audit_assignment_balance(assignments: list[FormalRootAssignment]) -> None:
    formal = _formal_config()
    transform_counts = Counter(item.evaluation_transform for item in assignments)
    expected_per_transform = int(formal["roots_per_d4_transform"])
    if transform_counts != Counter({name: expected_per_transform for name in TRANSFORMS}):
        raise ContractError("D4 evaluation assignments are not exactly balanced")
    cells = Counter((item.evaluation_transform, item.evaluation_context_id) for item in assignments)
    expected_per_context = int(formal["roots_per_d4_switch_context"])
    if cells != Counter(
        {
            (transform, context): expected_per_context
            for transform in TRANSFORMS
            for context in ("red_switch_closed", "blue_switch_closed")
        }
    ):
        raise ContractError("D4-by-switch decision cells are not exactly balanced")
    history_counts = Counter(item.history_template_id for item in assignments)
    expected_per_template = int(formal["roots_per_history_template"])
    if history_counts != Counter(
        {template.template_id: expected_per_template for template in DELAYED_TEMPLATES}
    ):
        raise ContractError("history templates are not exactly balanced across roots")


def evaluation_cell_assignment(root: str | int) -> FormalRootAssignment:
    """Resolve a frozen assignment by root ID or zero-based registry index."""

    registry = formal_registry()
    if isinstance(root, int) and not isinstance(root, bool):
        try:
            return registry[root]
        except IndexError as error:
            raise ContractError("formal root index is out of range") from error
    if isinstance(root, str):
        for assignment in registry:
            if assignment.root_id == root:
                return assignment
    raise ContractError(f"unknown formal root assignment: {root!r}")


@lru_cache(maxsize=64)
def _causal_cube(root: LevelRoot) -> tuple[Any, ...]:
    return build_causal_cube(root)


def decision_cell_count(root: LevelRoot) -> int:
    """Count the eight Stage 4B-qualified cells in one full causal cube."""

    keys = {
        (
            int(transition.record["visual_twin"]),
            str(transition.record["mapping"]),
            str(transition.record["context_id"]),
        )
        for transition in _causal_cube(root)
        if transition.record["decision"]
    }
    return len(keys)


def evaluation_cell_records(
    assignment: FormalRootAssignment | str | int,
) -> tuple[dict[str, Any], ...]:
    """Return both mapping twins and all five actions for the one formal cell."""

    selected = (
        evaluation_cell_assignment(assignment) if isinstance(assignment, (str, int)) else assignment
    )
    rows = tuple(
        transition.record
        for transition in _causal_cube(selected.root)
        if transition.record["decision"]
        and int(transition.record["visual_twin"]) == selected.evaluation_visual_twin
        and transition.record["context_id"] == selected.evaluation_context_id
    )
    expected_actions = {action.value for action in ACTIONS}
    if (
        len(rows) != 2 * len(ACTIONS)
        or {str(row["mapping"]) for row in rows} != {"same_color", "cross_color"}
        or any(
            {str(row["action"]) for row in rows if row["mapping"] == mapping} != expected_actions
            for mapping in ("same_color", "cross_color")
        )
        or any(row["transform"] != selected.evaluation_transform for row in rows)
    ):
        raise ContractError("formal evaluation cell does not contain paired five-action twins")
    return tuple(deepcopy(row) for row in rows)


def evaluation_cell_transitions(
    assignment: FormalRootAssignment | str | int,
) -> tuple[CausalTransition, ...]:
    """Return immutable PNG-backed transitions for the registered real-action replay."""

    selected = (
        evaluation_cell_assignment(assignment) if isinstance(assignment, (str, int)) else assignment
    )
    transitions = tuple(
        CausalTransition(deepcopy(transition.record), transition.current_png, transition.next_png)
        for transition in _causal_cube(selected.root)
        if transition.record["decision"]
        and int(transition.record["visual_twin"]) == selected.evaluation_visual_twin
        and transition.record["context_id"] == selected.evaluation_context_id
    )
    if len(transitions) != 10:
        raise ContractError("formal PNG-backed evaluation cell denominator changed")
    return transitions


def population_semantic_sha256() -> str:
    rows = [
        {
            "assignment_index": item.assignment_index,
            "root_id": item.root_id,
            "canonical_rows": list(item.canonical_rows),
            "history_template_id": item.history_template_id,
            "evaluation_transform": item.evaluation_transform,
            "evaluation_context_id": item.evaluation_context_id,
        }
        for item in formal_registry()
    ]
    return canonical_sha256(rows)


def audit_population(*, replay_all_causal_cubes: bool = True) -> dict[str, Any]:
    assignments = list(formal_registry())
    bridge = bridge_assignment()
    bridge_rows = bridge_cell_transitions(bridge)
    bridge_overlap = int(
        bridge.root.canonical_rows in excluded_l3_orbits()
        or bridge.root.canonical_rows in {item.canonical_rows for item in assignments}
    )
    if bridge_overlap or len(bridge_rows) != 10:
        raise ContractError("bridge population is not disjoint and complete")
    if replay_all_causal_cubes:
        cell_counts = [decision_cell_count(item.root) for item in assignments]
        if cell_counts != [8] * len(assignments):
            raise ContractError("a fresh L3 root no longer has eight qualified decision cells")
        selected_rows = sum(len(evaluation_cell_records(item)) for item in assignments)
    else:
        cell_counts = []
        selected_rows = 0
    return {
        "status": "STAGE5_FORMAL_POPULATION_VALID",
        "protocol_id": load_config()["protocol_id"],
        "formal_roots": len(assignments),
        "independent_unit": "canonical_l3_topology_orbit",
        "excluded_l3_orbits": len(excluded_l3_orbits()),
        "canonical_overlap": 0,
        "learned_score_used_for_selection": False,
        "d4_counts": dict(sorted(Counter(x.evaluation_transform for x in assignments).items())),
        "d4_context_counts": {
            f"{transform}:{context}": count
            for (transform, context), count in sorted(
                Counter(
                    (x.evaluation_transform, x.evaluation_context_id) for x in assignments
                ).items()
            )
        },
        "history_template_counts": dict(
            sorted(Counter(x.history_template_id for x in assignments).items())
        ),
        "full_causal_cube_decision_cells_per_root": None if not cell_counts else 8,
        "formal_selected_action_rows": None if not cell_counts else selected_rows,
        "population_semantic_sha256": population_semantic_sha256(),
        "bridge": {
            "fresh_l3_roots": 1,
            "canonical_overlap_with_prior_or_formal": bridge_overlap,
            "mapping_action_rows": len(bridge_rows),
            "mapping_specific_physical_cells": 2,
            "reader_seed_crossed_census_cells": 6,
            "learned_score_used_for_selection": False,
            "promotion_eligible": False,
        },
    }


__all__ = [
    "BridgeAssignment",
    "FormalRootAssignment",
    "audit_population",
    "bridge_assignment",
    "bridge_cell_transitions",
    "decision_cell_count",
    "evaluation_cell_assignment",
    "evaluation_cell_records",
    "evaluation_cell_transitions",
    "excluded_l3_orbits",
    "formal_registry",
    "population_semantic_sha256",
]
