"""Deterministic train, exposed-development, and locked-confirmation populations."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Any, Literal

from switchdoor_ab.topology import (
    LEVEL_IDS as SOURCE_LEVEL_IDS,
)
from switchdoor_ab.topology import PROTOCOL_ID as SOURCE_PROTOCOL_ID
from switchdoor_ab.topology import (
    SPLIT_ASSIGNMENT_SEED,
    CanonicalLevelTopology,
    TopologyError,
    audit_level,
    canonical_root_id,
    canonicalize_level_rows,
)
from switchdoor_ab.topology import registry as source_registry
from switchdoor_stage4b.population import (
    confirmation_registry as stage4b_confirmation_registry,
)
from switchdoor_stage4b.population import prior_orbit_union as stage4b_prior_orbit_union
from switchdoor_stage5.population import bridge_assignment as stage5_bridge_assignment
from switchdoor_stage5.population import formal_registry as stage5_formal_registry
from switchdoor_stage6.population import build_stage6_registry, stage6_transforms
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import TRANSFORMS, MaterializedLevel, transform_rows
from switchdoor_three_level.model import Rule, SwitchMapping, WorldSpec
from switchdoor_three_level.solver import shortest_plan

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_sha256

Split = Literal["training", "development", "confirmation"]
PAIR_LEVEL_IDS = ("L2", "L3")
MAPPINGS = ("same_color", "cross_color")
_TRAINING_STOP_EXCLUSIVE = 418


@dataclass(frozen=True, slots=True)
class PairRoot:
    """One independent canonical L2/L3 pair."""

    root_id: str
    split: Split
    candidate_position: int
    source_root_id: str
    execution_pair_id: str
    levels: tuple[CanonicalLevelTopology, CanonicalLevelTopology]
    stage6_root_id: str | None = None


@dataclass(frozen=True, slots=True)
class MaterializedPairRoot:
    root_id: str
    split: Split
    transforms: tuple[str, str]
    levels: tuple[MaterializedLevel, MaterializedLevel]


def _pair_id(rows_by_level: tuple[tuple[str, ...], ...]) -> str:
    return canonical_sha256({"L2": list(rows_by_level[1]), "L3": list(rows_by_level[2])})


def _rank_combination(indices: tuple[int, int, int]) -> bytes:
    payload = f"{SOURCE_PROTOCOL_ID}|{SPLIT_ASSIGNMENT_SEED}|{indices[0]}|{indices[1]}|{indices[2]}"
    return hashlib.sha256(payload.encode("ascii")).digest()


@lru_cache(maxsize=1)
def _source_pools_and_stream() -> tuple[
    tuple[tuple[tuple[str, ...], ...], ...], tuple[tuple[int, int, int], ...]
]:
    """Reconstruct the public locked Cartesian stream used by Stages 3 and 6."""

    roots = source_registry()
    expected_roots = 288
    if len(roots) != expected_roots:
        raise ContractError("source registry denominator changed")
    pools = tuple(
        tuple(sorted({root.levels[index].rows for root in roots}))
        for index in range(len(SOURCE_LEVEL_IDS))
    )
    stream = list(product(*(range(len(pool)) for pool in pools)))
    stream.sort(key=_rank_combination)
    reconstructed = tuple(
        canonical_root_id(tuple(pools[index][row[index]] for index in range(3)))
        for row in stream[:expected_roots]
    )
    if reconstructed != tuple(root.root_id for root in roots):
        raise ContractError("source stream no longer reconstructs its registered prefix")
    return pools, tuple(stream)


def historical_exclusion_union() -> dict[str, Any]:
    """Rebuild every named L2/L3 canonical orbit exposed before Stage 7."""

    def rows(orbits: set[tuple[str, tuple[str, ...]]]) -> list[dict[str, Any]]:
        return [
            {"level_id": level_id, "canonical_rows": list(canonical_rows)}
            for level_id, canonical_rows in sorted(orbits)
        ]

    def counts(orbits: set[tuple[str, tuple[str, ...]]]) -> dict[str, int]:
        return {
            level_id: sum(observed_level == level_id for observed_level, _rows in orbits)
            for level_id in PAIR_LEVEL_IDS
        }

    prior = {
        (level_id, canonical_rows)
        for level_id, canonical_rows in stage4b_prior_orbit_union()
        if level_id in PAIR_LEVEL_IDS
    }
    stage4b_confirmation = {
        (root.level_id, root.canonical_rows) for root in stage4b_confirmation_registry()
    }
    stage5_formal = {("L3", assignment.canonical_rows) for assignment in stage5_formal_registry()}
    stage5_bridge = {("L3", stage5_bridge_assignment().root.canonical_rows)}
    stage6_formal = {
        (level.level_id, level.rows)
        for root in build_stage6_registry()
        for level in root.canonical.levels
        if level.level_id in PAIR_LEVEL_IDS
    }
    extensions = (stage4b_confirmation, stage5_formal, stage5_bridge)
    cumulative = set(prior)
    for extension in extensions:
        if cumulative & extension:
            raise ContractError("a named fresh historical population overlaps its prior union")
        cumulative.update(extension)
    if not stage6_formal <= prior:
        raise ContractError("Stage 6 L2/L3 population escapes its declared historical source union")
    sources = {
        "stage4b_prior_union_including_legacy_and_stage4": prior,
        "stage4b_fresh_confirmation": stage4b_confirmation,
        "stage5_formal": stage5_formal,
        "stage5_bridge": stage5_bridge,
        "stage6_formal_subset": stage6_formal,
    }
    expected_counts = {"L2": 25, "L3": 676}
    if counts(cumulative) != expected_counts:
        raise ContractError("named historical L2/L3 orbit denominator changed")
    value = {
        "schema": "switchdoor-stage7-historical-exclusion-union-v1",
        "protocol_id": load_config()["protocol_id"],
        "history_scope": "all_named_L2_L3_orbits_exposed_by_stages_1_through_6",
        "canonical_orbits_by_level": {
            level_id: [
                list(canonical_rows)
                for observed_level, canonical_rows in sorted(cumulative)
                if observed_level == level_id
            ]
            for level_id in PAIR_LEVEL_IDS
        },
        "canonical_orbit_counts_by_level": expected_counts,
        "named_source_orbit_counts_by_level": {
            name: counts(orbits) for name, orbits in sources.items()
        },
        "named_source_orbit_sha256": {
            name: canonical_sha256(rows(orbits)) for name, orbits in sources.items()
        },
        "stage6_formal_is_subset_of_stage4b_prior_union": True,
        "fresh_source_extensions_are_pairwise_prior_disjoint": True,
        "d4_canonicalized": True,
        "complete_union_required": True,
    }
    value["historical_exclusion_union_sha256"] = canonical_sha256(value)
    return value


def validate_historical_exclusion_union(value: Any) -> dict[str, Any]:
    """Require the runtime artifact to equal the full registered historical union."""

    expected = historical_exclusion_union()
    if not isinstance(value, Mapping) or dict(value) != expected:
        raise ContractError(
            "historical exclusion union differs from the complete named historical union"
        )
    return dict(value)


def _historical_orbits_by_level() -> dict[str, set[tuple[str, ...]]]:
    union = historical_exclusion_union()["canonical_orbits_by_level"]
    return {level_id: {tuple(rows) for rows in union[level_id]} for level_id in PAIR_LEVEL_IDS}


def _rows_for(indices: tuple[int, int, int]) -> tuple[tuple[str, ...], ...]:
    pools, _stream = _source_pools_and_stream()
    return tuple(pools[index][indices[index]] for index in range(3))


def _selected_unique_positions(*, stop: int, count: int) -> tuple[int, ...]:
    _pools, stream = _source_pools_and_stream()
    seen: set[str] = set()
    selected: list[int] = []
    for position, indices in enumerate(stream[:stop]):
        pair_id = _pair_id(_rows_for(indices))
        if pair_id in seen:
            continue
        seen.add(pair_id)
        selected.append(position)
        if len(selected) == count:
            return tuple(selected)
    raise ContractError("source stream lacks the registered number of unique training pairs")


@lru_cache(maxsize=1)
def selected_training_positions() -> tuple[int, ...]:
    population = load_config()["population"]
    registered = tuple(
        int(value) for value in population["training"]["selected_source_candidate_positions"]
    )
    recomputed = _selected_unique_positions(stop=_TRAINING_STOP_EXCLUSIVE, count=128)
    if registered != recomputed:
        raise ContractError("registered training positions differ from the public selector")
    return registered


def _make_root(
    *,
    split: Split,
    candidate_position: int,
    rows_by_level: tuple[tuple[str, ...], ...],
    stage6_root_id: str | None = None,
) -> PairRoot:
    pair_id = _pair_id(rows_by_level)
    levels = tuple(
        CanonicalLevelTopology(
            level_id=level_id,
            rows=rows_by_level[source_index],
            spec=WorldSpec.from_grid(list(rows_by_level[source_index])),
        )
        for level_id, source_index in (("L2", 1), ("L3", 2))
    )
    return PairRoot(
        root_id=f"stage7_pair_{pair_id}",
        split=split,
        candidate_position=candidate_position,
        source_root_id=canonical_root_id(rows_by_level),
        execution_pair_id=pair_id,
        levels=levels,  # type: ignore[arg-type]
        stage6_root_id=stage6_root_id,
    )


@lru_cache(maxsize=1)
def training_registry() -> tuple[PairRoot, ...]:
    _pools, stream = _source_pools_and_stream()
    roots = tuple(
        _make_root(
            split="training",
            candidate_position=position,
            rows_by_level=_rows_for(stream[position]),
        )
        for position in selected_training_positions()
    )
    if len(roots) != 128 or len({root.execution_pair_id for root in roots}) != 128:
        raise ContractError("training registry denominator or uniqueness changed")
    return roots


@lru_cache(maxsize=1)
def development_registry() -> tuple[PairRoot, ...]:
    """Bind the exposed development panel to the exact public Stage 6 registry."""

    roots: list[PairRoot] = []
    for upstream in build_stage6_registry():
        rows_by_level = tuple(level.rows for level in upstream.canonical.levels)
        root = _make_root(
            split="development",
            candidate_position=upstream.candidate_position,
            rows_by_level=rows_by_level,
            stage6_root_id=upstream.root_id,
        )
        if root.execution_pair_id != upstream.execution_pair_id:
            raise ContractError("Stage 6 development pair identity changed")
        roots.append(root)
    result = tuple(roots)
    registered_positions = tuple(
        int(value)
        for value in load_config()["population"]["development"]["source_candidate_positions"]
    )
    if (
        len(result) != 64
        or len({root.execution_pair_id for root in result}) != 64
        or tuple(root.candidate_position for root in result) != registered_positions
    ):
        raise ContractError("development registry denominator or uniqueness changed")
    return result


def _mutable_wall_cells(rows: tuple[str, ...], level_id: str) -> tuple[tuple[int, int], ...]:
    size = len(rows)
    result: list[tuple[int, int]] = []
    for row in range(1, size - 1):
        for column in range(1, size - 1):
            if rows[row][column] in {".", "#"}:
                result.append((row, column))
    if not result:
        raise ContractError(f"{level_id} holdout generator has no mutable wall cell")
    return tuple(result)


def _mutation_masks(bit_count: int, *, seed: int) -> Iterator[int]:
    if bit_count <= 16:
        yield from range(1, 1 << bit_count)
        return
    rng = random.Random(seed)
    seen: set[int] = set()
    for _attempt in range(50_000):
        changed = 1 + rng.randrange(min(bit_count, 12))
        mask = sum(1 << index for index in rng.sample(range(bit_count), changed))
        if mask not in seen:
            seen.add(mask)
            yield mask


def _mutate_rows(
    rows: tuple[str, ...], cells: Sequence[tuple[int, int]], mask: int
) -> tuple[str, ...]:
    grid = [list(row) for row in rows]
    for index, (row, column) in enumerate(cells):
        if not mask & (1 << index):
            continue
        grid[row][column] = "#" if grid[row][column] == "." else "."
    return tuple("".join(row) for row in grid)


def _holdout_level_pool(
    *, level_id: str, historical: set[tuple[str, ...]], target: int, seed: int
) -> tuple[tuple[str, ...], ...]:
    environment_levels = {str(row["level_id"]): row for row in load_environment_config()["levels"]}
    level = environment_levels.get(level_id)
    template = None if level is None else level.get("template")
    if not isinstance(template, list) or any(not isinstance(row, str) for row in template):
        raise ContractError(f"{level_id} holdout template is malformed")
    base = tuple(template)
    base_canonical = canonicalize_level_rows(base)
    cells = _mutable_wall_cells(base, level_id)
    candidates: set[tuple[str, ...]] = set()
    for mask in _mutation_masks(len(cells), seed=seed):
        candidate = canonicalize_level_rows(_mutate_rows(base, cells, mask))
        if candidate == base_canonical or candidate in historical or candidate in candidates:
            continue
        try:
            audit_level(level_id, candidate)
        except TopologyError:
            continue
        candidates.add(candidate)
        if len(candidates) >= max(target * 4, target + 1):
            break
    if len(candidates) < target:
        raise ContractError(f"holdout generator found too few unseen {level_id} topology orbits")
    ordered = sorted(
        candidates,
        key=lambda rows: hashlib.sha256(
            canonical_sha256({"level_id": level_id, "rows": list(rows), "seed": seed}).encode(
                "ascii"
            )
        ).digest(),
    )
    return tuple(ordered[:target])


def _post_lock_seed(*, base_seed: int, selection_lock_sha256: str, level_id: str) -> int:
    digest = require_sha256(selection_lock_sha256, label="selection_lock_sha256")
    payload = (
        f"{load_config()['protocol_id']}|confirmation-topology|{base_seed}|{digest}|{level_id}"
    )
    return int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:8], "big")


@lru_cache(maxsize=8)
def _confirmation_level_pools(
    selection_lock_sha256: str,
) -> tuple[tuple[tuple[str, ...], ...], ...]:
    historical = _historical_orbits_by_level()
    confirmation = load_config()["population"]["confirmation"]
    base_seed = int(confirmation["topology_generation_seed"])
    l2 = _holdout_level_pool(
        level_id="L2",
        historical=historical["L2"],
        target=int(confirmation["generated_L2_canonical_orbits"]),
        seed=_post_lock_seed(
            base_seed=base_seed,
            selection_lock_sha256=selection_lock_sha256,
            level_id="L2",
        ),
    )
    l3 = _holdout_level_pool(
        level_id="L3",
        historical=historical["L3"],
        target=int(confirmation["generated_L3_canonical_orbits"]),
        seed=_post_lock_seed(
            base_seed=base_seed,
            selection_lock_sha256=selection_lock_sha256,
            level_id="L3",
        ),
    )
    return l2, l3


def _validated_lock_sha256(selection_lock: Mapping[str, Any]) -> str:
    from .selection import validate_selection_lock

    lock = validate_selection_lock(selection_lock)
    return require_sha256(lock["selection_lock_sha256"], label="selection_lock_sha256")


@lru_cache(maxsize=8)
def _confirmation_registry_by_digest(selection_lock_sha256: str) -> tuple[PairRoot, ...]:
    require_sha256(selection_lock_sha256, label="selection_lock_sha256")
    l2_pool, l3_pool = _confirmation_level_pools(selection_lock_sha256)
    roots: list[PairRoot] = []
    for pair_index, (l2_rows, l3_rows) in enumerate(zip(l2_pool, l3_pool, strict=True)):
        pair_id = canonical_sha256({"L2": list(l2_rows), "L3": list(l3_rows)})
        levels = (
            CanonicalLevelTopology(
                level_id="L2", rows=l2_rows, spec=WorldSpec.from_grid(list(l2_rows))
            ),
            CanonicalLevelTopology(
                level_id="L3", rows=l3_rows, spec=WorldSpec.from_grid(list(l3_rows))
            ),
        )
        roots.append(
            PairRoot(
                root_id=f"stage7_holdout_pair_{pair_id}",
                split="confirmation",
                candidate_position=pair_index,
                source_root_id=f"stage7_generated_{pair_id}",
                execution_pair_id=pair_id,
                levels=levels,
            )
        )
    result = tuple(roots)
    if (
        len(result) != 64
        or len({root.execution_pair_id for root in result}) != 64
        or len({root.levels[0].rows for root in result}) != 64
        or len({root.levels[1].rows for root in result}) != 64
    ):
        raise ContractError("confirmation holdout pairing denominator or balance changed")
    # The registered seed is domain-separated by the validated lock digest, so
    # exact confirmation identities cannot be materialized before the lock.
    return result


def confirmation_registry(selection_lock: Mapping[str, Any]) -> tuple[PairRoot, ...]:
    """Materialize unseen topology identities only after validating the complete lock."""

    return _confirmation_registry_by_digest(_validated_lock_sha256(selection_lock))


def get_root(
    root_id: str, *, split: Split, selection_lock: Mapping[str, Any] | None = None
) -> PairRoot:
    if split == "training":
        roots = training_registry()
    elif split == "development":
        roots = development_registry()
    else:
        if selection_lock is None:
            raise ContractError("confirmation lookup requires a complete selection lock")
        roots = confirmation_registry(selection_lock)
    matches = [root for root in roots if root.root_id == root_id]
    if len(matches) != 1:
        raise ContractError(f"unknown {split} root: {root_id!r}")
    return matches[0]


def training_transform_pairs() -> tuple[tuple[str, str], ...]:
    """Apply each D4 transform jointly to L2 and L3 as registered augmentation."""

    return tuple((transform, transform) for transform in TRANSFORMS)


@lru_cache(maxsize=1)
def _development_transforms() -> dict[str, tuple[str, str]]:
    return {
        root.root_id: tuple(stage6_transforms(str(root.stage6_root_id))[1:])
        for root in development_registry()
    }  # type: ignore[return-value]


@lru_cache(maxsize=8)
def _confirmation_transforms(selection_lock_sha256: str) -> dict[str, tuple[str, str]]:
    digest = require_sha256(selection_lock_sha256, label="selection_lock_sha256")
    roots = _confirmation_registry_by_digest(digest)
    seed = int(load_config()["population"]["confirmation"]["visual_transform_seed"])
    assignments: dict[str, list[str]] = {root.root_id: [] for root in roots}
    for level_id in PAIR_LEVEL_IDS:
        ordered = sorted(
            roots,
            key=lambda root: hashlib.sha256(
                (
                    f"{load_config()['protocol_id']}|d4|{seed}|{digest}|{level_id}|{root.root_id}"
                ).encode("ascii")
            ).digest(),
        )
        values = list(TRANSFORMS) * (len(roots) // len(TRANSFORMS))
        for root, transform in zip(ordered, values, strict=True):
            assignments[root.root_id].append(transform)
    return {root_id: tuple(values) for root_id, values in assignments.items()}  # type: ignore[return-value]


def evaluation_transforms(
    root: PairRoot | str,
    *,
    split: Literal["development", "confirmation"],
    selection_lock: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    if split == "confirmation" and selection_lock is None:
        raise ContractError("confirmation transforms require a complete selection lock")
    selection_digest = None if selection_lock is None else _validated_lock_sha256(selection_lock)
    selected = (
        get_root(root, split=split, selection_lock=selection_lock)
        if isinstance(root, str)
        else root
    )
    if selected.split != split:
        raise ContractError("root split differs from the requested transform assignment")
    assignments = (
        _development_transforms()
        if split == "development"
        else _confirmation_transforms(str(selection_digest))
    )
    try:
        return assignments[selected.root_id]
    except KeyError as exc:
        raise ContractError("root is absent from the registered D4 assignment") from exc


def materialize_pair_root(root: PairRoot, transforms: tuple[str, str]) -> MaterializedPairRoot:
    if len(transforms) != 2 or any(transform not in TRANSFORMS for transform in transforms):
        raise ContractError("pair materialization requires two registered D4 transforms")
    levels = tuple(
        MaterializedLevel(
            level_id=level.level_id,
            purpose="apply_mapping_to_required_red_door"
            if level.level_id == "L2"
            else "apply_mapping_on_larger_layout",
            oracle_policy="shortest_goal_plan",
            transform=transform,
            rows=tuple(transform_rows(level.rows, transform)),
            spec=WorldSpec.from_grid(list(transform_rows(level.rows, transform))),
        )
        for level, transform in zip(root.levels, transforms, strict=True)
    )
    return MaterializedPairRoot(
        root_id=root.root_id,
        split=root.split,
        transforms=transforms,
        levels=levels,  # type: ignore[arg-type]
    )


def _root_manifest_row(root: PairRoot, transforms: Any) -> dict[str, Any]:
    value = {
        "root_id": root.root_id,
        "source_root_id": root.source_root_id,
        "execution_pair_id": root.execution_pair_id,
        "stage6_root_id": root.stage6_root_id,
        "transforms": transforms,
    }
    value[
        "confirmation_generation_index"
        if root.split == "confirmation"
        else "source_candidate_position"
    ] = root.candidate_position
    return value


def population_manifest(
    split: Split, *, selection_lock: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    if split == "training":
        roots = training_registry()
        rows = [
            _root_manifest_row(root, [list(pair) for pair in training_transform_pairs()])
            for root in roots
        ]
        transform_policy = "all_eight_joint_D4_augmentations"
    elif split == "development":
        roots = development_registry()
        rows = [
            _root_manifest_row(root, list(evaluation_transforms(root, split="development")))
            for root in roots
        ]
        transform_policy = "inherit_exact_stage6_execution_transform_pair"
    else:
        if selection_lock is None:
            raise ContractError("confirmation manifest requires a complete selection lock")
        digest = _validated_lock_sha256(selection_lock)
        roots = confirmation_registry(selection_lock)
        rows = [
            _root_manifest_row(
                root,
                list(
                    evaluation_transforms(root, split="confirmation", selection_lock=selection_lock)
                ),
            )
            for root in roots
        ]
        transform_policy = "selection_lock_bound_exactly_balanced_D4_pair"
    value = {
        "schema": f"switchdoor-stage7-{split}-population-manifest-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "split": split,
        "independent_unit": load_config()["population"]["independent_unit"],
        "root_count": len(roots),
        "rows": rows,
        "rows_sha256": canonical_sha256(rows),
        "transform_policy": transform_policy,
        "candidate_topologies_filtered_or_ranked_by_model_score": False,
    }
    if split == "confirmation":
        value["selection_lock_sha256"] = digest
        value["selection_lock_digest_used_only_as_preregistered_rng_domain"] = True
        value["materialized_after_selection_lock"] = True
    return value


def _audit_solvability(
    roots: tuple[PairRoot, ...], *, selection_lock_sha256: str | None = None
) -> int:
    cells = 0
    for root in roots:
        transform_roster = (
            training_transform_pairs()
            if root.split == "training"
            else (
                (_development_transforms()[root.root_id],)
                if root.split == "development"
                else (
                    _confirmation_transforms(
                        require_sha256(selection_lock_sha256, label="selection_lock_sha256")
                    )[root.root_id],
                )
            )
        )
        for transforms in transform_roster:
            materialized = materialize_pair_root(root, transforms)
            for level in materialized.levels:
                for mapping in (SwitchMapping.SAME_COLOR, SwitchMapping.CROSS_COLOR):
                    plan = shortest_plan(level.spec, Rule(mapping))
                    if plan is None or not plan:
                        raise ContractError("registered Stage 7 mapping/level cell is unsolvable")
                    cells += 1
    return cells


def audit_population() -> dict[str, Any]:
    """Audit training/development only; do not inspect a fresh confirmation topology."""

    training = training_registry()
    development = development_registry()
    pair_sets = {
        "training": {root.execution_pair_id for root in training},
        "development": {root.execution_pair_id for root in development},
    }
    if pair_sets["training"] & pair_sets["development"]:
        raise ContractError("Stage 7 training and development pairs overlap")
    assignments = _development_transforms()
    counts = {
        level_id: Counter(assignments[root.root_id][index] for root in development)
        for index, level_id in enumerate(PAIR_LEVEL_IDS)
    }
    expected = Counter({transform: len(development) // len(TRANSFORMS) for transform in TRANSFORMS})
    if any(values != expected for values in counts.values()):
        raise ContractError("development D4 transforms are not exactly balanced")
    solvable = {
        split: _audit_solvability(roots)
        for split, roots in (
            ("training", training),
            ("development", development),
        )
    }
    return {
        "schema": "switchdoor-stage7-population-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "status": "STAGE7_PRESELECTION_POPULATION_VALID",
        "root_counts": {"training": 128, "development": 64},
        "unique_pair_counts": {name: len(values) for name, values in pair_sets.items()},
        "training_development_pair_overlap": 0,
        "training_candidate_positions": list(selected_training_positions()),
        "training_D4_augmentations_per_root": len(training_transform_pairs()),
        "development_d4_counts_by_level": {
            level_id: dict(sorted(values.items())) for level_id, values in counts.items()
        },
        "solvable_mapping_level_cells": solvable,
        "development_bound_to_stage6_public_registry": True,
        "confirmation_root_count_registered_but_not_materialized": int(
            load_config()["population"]["confirmation"]["roots"]
        ),
        "confirmation_generator_registered_but_not_run": True,
        "confirmation_topology_inspected": False,
        "candidate_topologies_filtered_or_ranked_by_model_score": False,
        "population_semantic_sha256": canonical_sha256(
            {
                "training": [root.execution_pair_id for root in training],
                "development": [root.execution_pair_id for root in development],
            }
        ),
    }


def audit_confirmation_population(selection_lock: Mapping[str, Any]) -> dict[str, Any]:
    """Audit unseen topology orbits only after the complete selection lock is valid."""

    digest = _validated_lock_sha256(selection_lock)
    training = training_registry()
    development = development_registry()
    confirmation = confirmation_registry(selection_lock)
    prior_pairs = {root.execution_pair_id for root in (*training, *development)}
    confirmation_pairs = {root.execution_pair_id for root in confirmation}
    prior_level_orbits = {
        level_id: {root.levels[index].rows for root in (*training, *development)}
        for index, level_id in enumerate(PAIR_LEVEL_IDS)
    }
    historical_level_orbits = _historical_orbits_by_level()
    confirmation_level_orbits = {
        level_id: {root.levels[index].rows for root in confirmation}
        for index, level_id in enumerate(PAIR_LEVEL_IDS)
    }
    level_overlaps = {
        level_id: len(historical_level_orbits[level_id] & confirmation_level_orbits[level_id])
        for level_id in PAIR_LEVEL_IDS
    }
    if confirmation_pairs & prior_pairs or any(level_overlaps.values()):
        raise ContractError("confirmation contains a historical L2/L3 pair or level topology")
    assignments = _confirmation_transforms(digest)
    counts = {
        level_id: Counter(assignments[root.root_id][index] for root in confirmation)
        for index, level_id in enumerate(PAIR_LEVEL_IDS)
    }
    expected = Counter(
        {transform: len(confirmation) // len(TRANSFORMS) for transform in TRANSFORMS}
    )
    if any(values != expected for values in counts.values()):
        raise ContractError("confirmation D4 transforms are not exactly balanced")
    manifest = population_manifest("confirmation", selection_lock=selection_lock)
    return {
        "schema": "switchdoor-stage7-confirmation-population-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "status": "STAGE7_CONFIRMATION_POPULATION_VALID",
        "selection_lock_sha256": digest,
        "confirmation_roots": len(confirmation),
        "unique_confirmation_pairs": len(confirmation_pairs),
        "prior_registered_role_pair_overlap": 0,
        "all_historical_level_topology_orbit_overlap": level_overlaps,
        "historical_level_topology_orbit_counts": {
            key: len(value) for key, value in historical_level_orbits.items()
        },
        "historical_exclusion_union_sha256": historical_exclusion_union()[
            "historical_exclusion_union_sha256"
        ],
        "historical_exclusion_union_rebuilt_from_all_named_prior_populations": True,
        "training_development_level_topology_orbit_counts": {
            key: len(value) for key, value in prior_level_orbits.items()
        },
        "confirmation_level_topology_orbit_counts": {
            key: len(value) for key, value in confirmation_level_orbits.items()
        },
        "generation_indices": [root.candidate_position for root in confirmation],
        "d4_counts_by_level": {
            level_id: dict(sorted(values.items())) for level_id, values in counts.items()
        },
        "solvable_mapping_level_cells": _audit_solvability(
            confirmation, selection_lock_sha256=digest
        ),
        "population_manifest_sha256": canonical_sha256(manifest),
        "candidate_topologies_filtered_or_ranked_by_model_score": False,
        "selection_lock_digest_used_only_as_preregistered_rng_domain": True,
        "materialized_after_selection_lock": True,
        "unseen_level_topology_holdout": True,
    }


__all__ = [
    "MAPPINGS",
    "PAIR_LEVEL_IDS",
    "MaterializedPairRoot",
    "PairRoot",
    "audit_confirmation_population",
    "audit_population",
    "confirmation_registry",
    "development_registry",
    "evaluation_transforms",
    "get_root",
    "historical_exclusion_union",
    "materialize_pair_root",
    "population_manifest",
    "selected_training_positions",
    "training_registry",
    "training_transform_pairs",
    "validate_historical_exclusion_union",
]
