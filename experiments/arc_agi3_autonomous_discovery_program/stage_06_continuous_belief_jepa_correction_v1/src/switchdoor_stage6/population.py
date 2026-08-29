"""Fresh three-level roots and preregistered Stage 6 belief assignments."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Any

from switchdoor_ab.environment import SpecEpisodeEnv
from switchdoor_ab.planning import movement_plan
from switchdoor_ab.topology import (
    LEVEL_IDS,
    SPLIT_ASSIGNMENT_SEED,
    CanonicalLevelTopology,
    CanonicalTopologyRoot,
    MaterializedTopologyRoot,
    canonical_root_id,
    materialize_root,
)
from switchdoor_ab.topology import PROTOCOL_ID as SOURCE_PROTOCOL_ID
from switchdoor_ab.topology import registry as source_registry
from switchdoor_stage3.config import load_config as load_stage3_config
from switchdoor_three_level.layouts import TRANSFORMS
from switchdoor_three_level.model import (
    Action,
    Rule,
    SwitchMapping,
    WorldSpec,
    initial_state,
    step,
)
from switchdoor_three_level.solver import shortest_plan

from .config import load_config
from .contracts import ContractError, canonical_sha256

RULES = ("SAME_COLOR", "CROSS_COLOR")
PRIOR_STRATA = ("uniform", "skew")


@dataclass(frozen=True, slots=True)
class Stage6Root:
    """One independent composite root with fresh L2/L3 topology pair."""

    candidate_position: int
    source_root_id: str
    execution_pair_id: str
    prior_stratum: str
    canonical: CanonicalTopologyRoot

    @property
    def root_id(self) -> str:
        return self.canonical.root_id


@dataclass(frozen=True, slots=True)
class PriorAssignment:
    """Initial closed-catalog belief for one root and frozen model lineage."""

    root_id: str
    lineage_id: str
    reader_seed: int
    prior_stratum: str
    top_rule: str
    weights: tuple[tuple[str, str], tuple[str, str]]

    @property
    def map_rule(self) -> str:
        """Return the registered reactive MAP choice.

        For a uniform belief, ``top_rule`` is the preregistered balanced
        tie-break.  For a skew belief it is the actual weight maximum.
        """

        return self.top_rule

    def weights_dict(self) -> dict[str, str]:
        return dict(self.weights)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "lineage_id": self.lineage_id,
            "reader_seed": self.reader_seed,
            "prior_stratum": self.prior_stratum,
            "top_rule": self.top_rule,
            "map_rule": self.map_rule,
            "weights": self.weights_dict(),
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
    """Reconstruct the locked A/B Cartesian stream without importing Stage 3 privates."""

    roots = source_registry()
    expected = int(load_config()["population"]["source_registry_roots"])
    if len(roots) != expected:
        raise ContractError("source registry denominator changed")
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
        raise ContractError("source stream no longer reconstructs A/B exactly")
    return pools, tuple(stream)


def _rows_for(indices: tuple[int, int, int]) -> tuple[tuple[str, ...], ...]:
    pools, _stream = _source_pools_and_stream()
    return tuple(pools[index][indices[index]] for index in range(3))


def _execution_pair_id(rows: tuple[tuple[str, ...], ...]) -> str:
    return canonical_sha256({"L2": list(rows[1]), "L3": list(rows[2])})


@lru_cache(maxsize=1)
def selected_source_positions() -> tuple[int, ...]:
    """Recompute the frozen first-64 selector and reject a stale literal list."""

    population = load_config()["population"]
    prior_stop = int(population["prior_consumed_stream_stop_position_exclusive"])
    expected = int(population["canonical_roots"])
    _pools, stream = _source_pools_and_stream()
    if prior_stop != 418 or population["selector"] != (
        "first_64_post_417_candidates_with_a_previously_unseen_canonical_L2_L3_pair"
    ):
        raise ContractError("Stage 6 source selector changed")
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
    registered = tuple(int(value) for value in population["selected_source_candidate_positions"])
    if tuple(selected) != registered:
        raise ContractError("registered Stage 6 source positions differ from the frozen selector")
    return registered


def _strata_for_root_ids(root_ids: tuple[str, ...]) -> dict[str, str]:
    belief = load_config()["belief"]
    counts = belief["strata"]
    labels = [str(stratum) for stratum in PRIOR_STRATA for _ in range(int(counts[stratum]))]
    if len(labels) != len(root_ids):
        raise ContractError("belief stratum denominator changed")
    _seeded_rng("stage6-prior-stratum", int(belief["stratum_assignment_seed"])).shuffle(labels)
    return dict(zip(root_ids, labels, strict=True))


@lru_cache(maxsize=1)
def build_stage6_registry() -> tuple[Stage6Root, ...]:
    """Build 64 composite roots whose complete L2/L3 pair is fresh since position 418."""

    config = load_config()
    population = config["population"]
    diagnostic_rows = tuple(str(row) for row in population["diagnostic_canonical_rows"])
    stage3_diagnostic = tuple(
        str(row) for row in load_stage3_config()["population"]["diagnostic_canonical_rows"]
    )
    if diagnostic_rows != stage3_diagnostic:
        raise ContractError("Stage 6 diagnostic prelude differs from Stage 3")
    _pools, stream = _source_pools_and_stream()
    prior_stop = int(population["prior_consumed_stream_stop_position_exclusive"])
    historical_root_ids = {
        canonical_root_id(_rows_for(candidate)) for candidate in stream[:prior_stop]
    }
    historical_pair_ids = {
        _execution_pair_id(_rows_for(candidate)) for candidate in stream[:prior_stop]
    }

    preliminary: list[tuple[int, str, str, CanonicalTopologyRoot]] = []
    source_ids: set[str] = set()
    pair_ids: set[str] = set()
    composite_ids: set[str] = set()
    for position in selected_source_positions():
        source_rows = _rows_for(stream[position])
        source_id = canonical_root_id(source_rows)
        pair_id = _execution_pair_id(source_rows)
        composite_rows = (diagnostic_rows, source_rows[1], source_rows[2])
        composite_id = canonical_root_id(composite_rows)
        if source_id in historical_root_ids or pair_id in historical_pair_ids:
            raise ContractError("Stage 6 source root or L2/L3 pair overlaps prior use")
        if source_id in source_ids or pair_id in pair_ids or composite_id in composite_ids:
            raise ContractError("Stage 6 root registry contains a duplicate")
        if composite_id in historical_root_ids:
            raise ContractError("Stage 6 composite root overlaps the prior source stream")
        levels = tuple(
            CanonicalLevelTopology(
                level_id=level_id,
                rows=rows,
                spec=WorldSpec.from_grid(list(rows)),
            )
            for level_id, rows in zip(LEVEL_IDS, composite_rows, strict=True)
        )
        source_ids.add(source_id)
        pair_ids.add(pair_id)
        composite_ids.add(composite_id)
        preliminary.append(
            (
                position,
                source_id,
                pair_id,
                CanonicalTopologyRoot(
                    root_id=composite_id,
                    split="stage6_formal",
                    levels=levels,
                ),
            )
        )
    strata = _strata_for_root_ids(tuple(item[3].root_id for item in preliminary))
    result = tuple(
        Stage6Root(position, source_id, pair_id, strata[canonical.root_id], canonical)
        for position, source_id, pair_id, canonical in preliminary
    )
    expected = int(population["canonical_roots"])
    if len(result) != expected:
        raise ContractError("Stage 6 root denominator changed")
    expected_strata = Counter(
        {name: int(count) for name, count in config["belief"]["strata"].items()}
    )
    if Counter(root.prior_stratum for root in result) != expected_strata:
        raise ContractError("Stage 6 prior strata are not exactly balanced")
    return result


def get_stage6_root(root_id: str) -> Stage6Root:
    matches = [root for root in build_stage6_registry() if root.root_id == root_id]
    if len(matches) != 1:
        raise ContractError(f"unknown Stage 6 root: {root_id!r}")
    return matches[0]


@lru_cache(maxsize=1)
def _d4_by_root() -> dict[str, tuple[str, str, str]]:
    """Assign each D4 transform eight times per level using domain-separated ranks."""

    roots = build_stage6_registry()
    if len(roots) % len(TRANSFORMS):
        raise ContractError("Stage 6 roots cannot balance D4 transforms")
    assignments: dict[str, list[str]] = {root.root_id: [] for root in roots}
    protocol_id = str(load_config()["protocol_id"])
    for level_id in LEVEL_IDS:
        ordered = sorted(
            roots,
            key=lambda root: hashlib.sha256(
                f"{protocol_id}|d4|{level_id}|{root.root_id}".encode("ascii")
            ).digest(),
        )
        values = list(TRANSFORMS) * (len(roots) // len(TRANSFORMS))
        for root, transform in zip(ordered, values, strict=True):
            assignments[root.root_id].append(transform)
    result = {root_id: tuple(values) for root_id, values in assignments.items()}
    expected = Counter({transform: len(roots) // len(TRANSFORMS) for transform in TRANSFORMS})
    if any(
        Counter(values[index] for values in result.values()) != expected
        for index in range(len(LEVEL_IDS))
    ):
        raise ContractError("Stage 6 D4 assignment is not exactly balanced")
    return result  # type: ignore[return-value]


def stage6_transforms(root: Stage6Root | str) -> tuple[str, str, str]:
    selected = get_stage6_root(root) if isinstance(root, str) else root
    try:
        return _d4_by_root()[selected.root_id]
    except KeyError as exc:
        raise ContractError("root is absent from the Stage 6 D4 assignment") from exc


def materialize_stage6_root(root: Stage6Root | str) -> MaterializedTopologyRoot:
    selected = get_stage6_root(root) if isinstance(root, str) else root
    return materialize_root(selected.canonical, transforms=stage6_transforms(selected))


def _registered_lineages() -> tuple[tuple[str, int], ...]:
    rows = load_config()["population"]["lineages"]
    result: list[tuple[str, int]] = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"lineage_id", "reader_seed"}:
            raise ContractError("Stage 6 lineage config fields changed")
        lineage_id = row["lineage_id"]
        reader_seed = row["reader_seed"]
        if (
            not isinstance(lineage_id, str)
            or not lineage_id
            or not isinstance(reader_seed, int)
            or isinstance(reader_seed, bool)
        ):
            raise ContractError("Stage 6 lineage identity is malformed")
        result.append((lineage_id, reader_seed))
    if len(result) != 3 or len(set(result)) != 3:
        raise ContractError("Stage 6 requires three unique lineages")
    return tuple(result)


@lru_cache(maxsize=1)
def _top_by_lineage() -> dict[tuple[str, str], str]:
    """Balance provisional MAP/tie-break assignments over all 64 roots per lineage."""

    roots = list(build_stage6_registry())
    if len(roots) != 64:
        raise ContractError("Stage 6 prior-top root denominator changed")
    belief = load_config()["belief"]
    if belief.get("provisional_top_balance") != (
        "exactly_balanced_within_lineage_across_all_64_roots_and_shared_by_mapping_twins"
    ):
        raise ContractError("Stage 6 provisional-top balance contract changed")
    seed = int(belief["provisional_top_assignment_seed"])
    result: dict[tuple[str, str], str] = {}
    for lineage_id, _reader_seed in _registered_lineages():
        values = [RULES[0]] * (len(roots) // 2) + [RULES[1]] * (len(roots) // 2)
        _seeded_rng("stage6-provisional-top", seed, lineage_id).shuffle(values)
        for root, value in zip(roots, values, strict=True):
            result[(root.root_id, lineage_id)] = value
    return result


def prior_assignment(root: Stage6Root | str, lineage_id: str) -> PriorAssignment:
    selected = get_stage6_root(root) if isinstance(root, str) else root
    lineage_map = dict(_registered_lineages())
    if lineage_id not in lineage_map:
        raise ContractError("prior assignment names an unregistered lineage")
    belief = load_config()["belief"]
    top_rule = _top_by_lineage()[(selected.root_id, lineage_id)]
    if selected.prior_stratum == "uniform":
        weights = tuple((rule, str(belief["uniform_weights"][rule])) for rule in RULES)
    elif selected.prior_stratum == "skew":
        other = RULES[1] if top_rule == RULES[0] else RULES[0]
        skew = belief["skew_weights"]
        weights = ((top_rule, str(skew["top"])), (other, str(skew["other"])))
    else:  # pragma: no cover - registry construction closes this branch
        raise ContractError("root has an unregistered prior stratum")
    return PriorAssignment(
        root_id=selected.root_id,
        lineage_id=lineage_id,
        reader_seed=lineage_map[lineage_id],
        prior_stratum=selected.prior_stratum,
        top_rule=top_rule,
        weights=weights,  # type: ignore[arg-type]
    )


def root_manifest_rows() -> list[dict[str, Any]]:
    """Return the exact registered manifest fields and no extensible payload."""

    return [
        {
            "root_id": root.root_id,
            "source_candidate_position": root.candidate_position,
            "source_root_id": root.source_root_id,
            "execution_pair_id": root.execution_pair_id,
            "prior_stratum": root.prior_stratum,
            "transforms": list(stage6_transforms(root)),
        }
        for root in build_stage6_registry()
    ]


def population_semantic_sha256() -> str:
    return canonical_sha256(root_manifest_rows())


def _audit_task_semantics(roots: tuple[Stage6Root, ...]) -> dict[str, int | bool]:
    mappings = (SwitchMapping.SAME_COLOR, SwitchMapping.CROSS_COLOR)
    public_twin_checks = 0
    solvable_execution_cells = 0
    diagnostic_checks = 0
    for root in roots:
        materialized = materialize_stage6_root(root)
        specs = tuple(level.spec for level in materialized.levels)
        initial_observations: dict[SwitchMapping, list[Any]] = {}
        for mapping in mappings:
            environment = SpecEpisodeEnv(specs)
            observation = environment.reset(mapping)
            level_initials = [observation]
            for level_index, spec in enumerate(specs[:-1]):
                plan = shortest_plan(spec, Rule(mapping))
                if plan is None or not plan:
                    raise ContractError("a registered Stage 6 mapping/level cell is unsolvable")
                for action in plan:
                    result = environment.step(action)
                if not result.level_done:
                    raise ContractError("exact solver failed to complete a registered level")
                level_initials.append(environment.advance_level())
            initial_observations[mapping] = level_initials
        for level_index, spec in enumerate(specs):
            same, crossed = (
                initial_observations[SwitchMapping.SAME_COLOR][level_index],
                initial_observations[SwitchMapping.CROSS_COLOR][level_index],
            )
            if (
                crossed.rgb_frame != same.rgb_frame
                or crossed.available_actions != same.available_actions
                or crossed.status != same.status
            ):
                raise ContractError("mapping twins leak truth in their initial public observation")
            public_twin_checks += 1
            for mapping in mappings:
                plan = shortest_plan(spec, Rule(mapping))
                if plan is None or not plan:
                    raise ContractError("a registered Stage 6 mapping/level cell is unsolvable")
                if level_index > 0:
                    solvable_execution_cells += 1

        diagnostic = specs[0]
        initial = initial_state(diagnostic)
        direct = movement_plan(diagnostic, initial, diagnostic.goal)
        to_red = movement_plan(diagnostic, initial, diagnostic.red_switch)
        if not direct or to_red is None or any(action is Action.INTERACT for action in direct):
            raise ContractError("diagnostic level lacks its public no-probe bypass")
        for mapping in mappings:
            bypass_state = initial
            for action in direct:
                bypass_state = step(diagnostic, bypass_state, action, Rule(mapping))
            if not bypass_state.terminated:
                raise ContractError("diagnostic public bypass does not reach the visible goal")

        at_red = initial
        for action in to_red:
            at_red = step(diagnostic, at_red, action, Rule(SwitchMapping.SAME_COLOR))
        if at_red.agent != diagnostic.red_switch:
            raise ContractError("diagnostic public route does not reach the registered probe")
        successors = {
            mapping: step(diagnostic, at_red, Action.INTERACT, Rule(mapping))
            for mapping in mappings
        }
        effects = {
            mapping: (state.red_door_open, state.blue_door_open)
            for mapping, state in successors.items()
        }
        if len(set(effects.values())) != 2:
            raise ContractError("diagnostic real probe does not distinguish the mapping twins")
        for mapping, state in successors.items():
            if effects[mapping] == (False, False):
                raise ContractError("diagnostic probe did not create a real informative transition")
            after_probe = movement_plan(diagnostic, state, diagnostic.goal)
            if after_probe is None or len(to_red) + 1 + len(after_probe) <= len(direct):
                raise ContractError("diagnostic probe lacks a registered positive action cost")
            for action in after_probe:
                state = step(diagnostic, state, action, Rule(mapping))
            if not state.terminated:
                raise ContractError("diagnostic remains unsolved after the real probe")
        diagnostic_checks += 1
    return {
        "mapping_twin_initial_public_observation_checks": public_twin_checks,
        "solvable_execution_mapping_cells": solvable_execution_cells,
        "diagnostic_bypass_probe_checks": diagnostic_checks,
        "mapping_twin_initial_public_observation_equal": True,
        "all_execution_mapping_cells_solvable": True,
        "diagnostic_bypass_and_probe_valid": True,
    }


def audit_population() -> dict[str, Any]:
    roots = build_stage6_registry()
    rows = root_manifest_rows()
    d4 = {
        level_id: Counter(stage6_transforms(root)[index] for root in roots)
        for index, level_id in enumerate(LEVEL_IDS)
    }
    expected_d4 = Counter({transform: len(roots) // len(TRANSFORMS) for transform in TRANSFORMS})
    if any(counts != expected_d4 for counts in d4.values()):
        raise ContractError("Stage 6 D4 audit failed")
    top_counts = {
        lineage_id: Counter(prior_assignment(root, lineage_id).top_rule for root in roots)
        for lineage_id, _reader_seed in _registered_lineages()
    }
    if any(counts != Counter({RULES[0]: 32, RULES[1]: 32}) for counts in top_counts.values()):
        raise ContractError("prior top rules are not exactly balanced within lineage")
    task_semantics = _audit_task_semantics(roots)
    return {
        "schema": "switchdoor-stage6-population-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "status": "STAGE6_POPULATION_VALID",
        "canonical_roots": len(roots),
        "unique_source_roots": len({root.source_root_id for root in roots}),
        "unique_execution_pairs": len({root.execution_pair_id for root in roots}),
        "historical_execution_pair_overlap": 0,
        "candidate_positions": list(selected_source_positions()),
        "prior_strata": dict(sorted(Counter(root.prior_stratum for root in roots).items())),
        "d4_counts_by_level": {
            level_id: dict(sorted(counts.items())) for level_id, counts in d4.items()
        },
        "top_counts_by_lineage": {
            lineage_id: dict(sorted(counts.items())) for lineage_id, counts in top_counts.items()
        },
        "root_manifest_rows": len(rows),
        "population_semantic_sha256": population_semantic_sha256(),
        "learned_score_used_for_selection": False,
        "task_semantics": task_semantics,
    }


__all__ = [
    "PRIOR_STRATA",
    "RULES",
    "PriorAssignment",
    "Stage6Root",
    "audit_population",
    "build_stage6_registry",
    "get_stage6_root",
    "materialize_stage6_root",
    "population_semantic_sha256",
    "prior_assignment",
    "root_manifest_rows",
    "selected_source_positions",
    "stage6_transforms",
]
