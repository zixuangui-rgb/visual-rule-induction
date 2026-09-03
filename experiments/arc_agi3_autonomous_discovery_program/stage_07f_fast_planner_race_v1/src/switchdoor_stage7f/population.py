"""Fresh precommitted development/confirmation roots and F0 snapshots."""

from __future__ import annotations

import hashlib
import random
from collections import Counter, deque
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from typing import Any

from switchdoor_ab.topology import TopologyError, audit_level, canonicalize_level_rows
from switchdoor_stage4.topology import shortest_distance
from switchdoor_stage7p.model_manifest import validate_model_manifest
from switchdoor_stage7p.population import validate_exclusion_union as validate_stage7p_exclusion
from switchdoor_stage7p.population import validate_root_manifest as validate_stage7p_roots
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import TRANSFORMS, transform_rows
from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)

from .config import PROTOCOL_ID, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256

EXCLUSION_SCHEMA = "switchdoor-stage7f-exclusion-union-v1"
ROOT_PLAN_SCHEMA = "switchdoor-stage7f-root-plan-v1"
SNAPSHOT_SCHEMA = "switchdoor-stage7f-private-snapshot-manifest-v1"
COMMITMENT_SCHEMA = "switchdoor-stage7f-population-commitment-v1"
ROOT_FIELDS = {
    "root_id",
    "l2_canonical_orbit_id",
    "l3_canonical_orbit_id",
    "l2_d4_index",
    "l3_d4_index",
    "l2_canonical_rows",
    "l3_canonical_rows",
    "l2_materialized_rows",
    "l3_materialized_rows",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def orbit_id(level_id: str, rows: Sequence[str]) -> str:
    return canonical_sha256(
        {"level_id": level_id, "canonical_rows": list(canonicalize_level_rows(tuple(rows)))}
    )


def _sorted_sha_list(value: Any, *, label: str, allow_empty: bool = True) -> list[str]:
    if (
        not isinstance(value, list)
        or (not allow_empty and not value)
        or value != sorted(value)
        or len(value) != len(set(value))
    ):
        _fail(f"{label} must be a sorted unique list")
    return [require_sha256(item, label=label) for item in value]


def _prior_stage7p_orbits(
    manifest: Mapping[str, Any], *, expected_model_sha256: str
) -> tuple[set[str], set[str]]:
    from switchdoor_stage7p.config import load_config as load_stage7p_config
    from switchdoor_stage7p.config import scientific_config_sha256 as stage7p_config_sha256

    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "phase",
        "model_manifest_sha256",
        "exclusion_union_sha256",
        "selection_lock_sha256",
        "root_generation_seed",
        "roots",
        "root_manifest_sha256",
    }
    require_exact_fields(manifest, fields, label="prior Stage 7P root manifest")
    phase = manifest.get("phase")
    if phase not in {"selection", "confirmation"}:
        _fail("prior exposed-root artifact has an invalid Stage 7P phase")
    config = load_stage7p_config()["population"][phase]
    roots = manifest.get("roots")
    if (
        manifest.get("schema") != "switchdoor-stage7p-root-manifest-v1"
        or manifest.get("protocol_id") != "switchdoor-stage7p-parallel-planner-screen-v1"
        or manifest.get("scientific_config_sha256") != stage7p_config_sha256()
        or manifest.get("model_manifest_sha256") != expected_model_sha256
        or manifest.get("root_generation_seed") != config["root_generation_seed"]
        or not isinstance(roots, list)
        or len(roots) != config["roots"]
    ):
        _fail("prior exposed-root artifact is not a Stage 7P root manifest")
    require_sha256(manifest.get("exclusion_union_sha256"), label="prior Stage 7P exclusion")
    selection_bind = require_sha256(
        manifest.get("selection_lock_sha256"), label="prior Stage 7P selection binding"
    )
    if (phase == "selection" and selection_bind != "0" * 64) or (
        phase == "confirmation" and selection_bind == "0" * 64
    ):
        _fail("prior Stage 7P root manifest has the wrong selection binding")
    digest = require_sha256(manifest.get("root_manifest_sha256"), label="Stage 7P root manifest")
    unsigned = dict(manifest)
    unsigned.pop("root_manifest_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("Stage 7P root manifest digest does not match its content")
    l2: set[str] = set()
    l3: set[str] = set()
    root_ids: set[str] = set()
    d4 = {"l2": Counter(), "l3": Counter()}
    for root in roots:
        if not isinstance(root, Mapping):
            _fail("Stage 7P root record is malformed")
        require_exact_fields(root, ROOT_FIELDS, label="prior Stage 7P root record")
        root_id = root.get("root_id")
        if not isinstance(root_id, str) or root_id in root_ids:
            _fail("Stage 7P root identities are malformed or duplicated")
        root_ids.add(root_id)
        for level, target in (("l2", l2), ("l3", l3)):
            rows = root.get(f"{level}_canonical_rows")
            materialized = root.get(f"{level}_materialized_rows")
            index = root.get(f"{level}_d4_index")
            claimed = require_sha256(root.get(f"{level}_canonical_orbit_id"), label="prior orbit")
            if (
                not isinstance(rows, list)
                or not isinstance(materialized, list)
                or not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < 8
                or tuple(rows) != canonicalize_level_rows(tuple(rows))
                or claimed != orbit_id(level.upper(), rows)
                or tuple(materialized) != transform_rows(tuple(rows), TRANSFORMS[index])
            ):
                _fail("Stage 7P exposed root board, orbit, or D4 materialization is invalid")
            try:
                audit_level(level.upper(), tuple(rows))
            except TopologyError as exc:
                raise ContractError("Stage 7P exposed root is not a valid level") from exc
            if claimed in target:
                _fail("Stage 7P root manifest repeats a canonical orbit")
            target.add(claimed)
            d4[level][index] += 1
        root_identity = {
            "L2": root["l2_canonical_rows"],
            "L3": root["l3_canonical_rows"],
        }
        expected_root_id = f"s7p_{phase}_{canonical_sha256(root_identity)[:24]}"
        if root_id != expected_root_id:
            _fail("Stage 7P exposed root identity does not derive from its boards")
    per_transform = len(roots) // 8
    expected_d4 = Counter({index: per_transform for index in range(8)})
    if d4["l2"] != expected_d4 or d4["l3"] != expected_d4:
        _fail("Stage 7P exposed roots are not exactly D4 balanced")
    return l2, l3


def build_exclusion_union(
    *,
    stage7p_selection_exclusion_union: Mapping[str, Any],
    stage7p_root_manifests: Sequence[Mapping[str, Any]],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Union Stage 7B history with every root already exposed by stopped Stage 7P."""

    model = validate_model_manifest(model_manifest)
    base = validate_stage7p_exclusion(stage7p_selection_exclusion_union, phase="selection")
    if base["model_manifest_sha256"] != model["model_manifest_sha256"]:
        _fail("Stage 7P exclusion union and frozen model manifest do not cross-bind")
    if not stage7p_root_manifests:
        _fail("the stopped Stage 7P selection root manifest is required for exclusion")
    manifests_by_phase: dict[str, Mapping[str, Any]] = {}
    for manifest in stage7p_root_manifests:
        phase = manifest.get("phase")
        if phase not in {"selection", "confirmation"} or phase in manifests_by_phase:
            _fail("supply exactly one Stage 7P root manifest per exposed phase")
        manifests_by_phase[str(phase)] = manifest
    if "selection" not in manifests_by_phase:
        _fail("Stage 7P selection roots must be included in the exclusion union")
    validate_stage7p_roots(
        manifests_by_phase["selection"],
        exclusion_union=base,
        phase="selection",
    )

    phases: list[str] = []
    manifest_digests: list[str] = []
    l2 = set(base["l2_canonical_orbit_ids"])
    l3 = set(base["l3_canonical_orbit_ids"])
    for phase in sorted(manifests_by_phase):
        manifest = manifests_by_phase[phase]
        prior_l2, prior_l3 = _prior_stage7p_orbits(
            manifest, expected_model_sha256=model["model_manifest_sha256"]
        )
        l2.update(prior_l2)
        l3.update(prior_l3)
        phases.append(str(manifest["phase"]))
        manifest_digests.append(str(manifest["root_manifest_sha256"]))
    result = {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "model_manifest_sha256": model["model_manifest_sha256"],
        "source_stage7p_selection_exclusion_union_sha256": base["exclusion_union_sha256"],
        "source_stage7p_root_manifest_sha256s": sorted(manifest_digests),
        "source_stage7p_phases": sorted(set(phases)),
        "l2_canonical_orbit_ids": sorted(l2),
        "l3_canonical_orbit_ids": sorted(l3),
    }
    result["exclusion_union_sha256"] = canonical_sha256(result)
    return result


def validate_exclusion_union(value: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "model_manifest_sha256",
        "source_stage7p_selection_exclusion_union_sha256",
        "source_stage7p_root_manifest_sha256s",
        "source_stage7p_phases",
        "l2_canonical_orbit_ids",
        "l3_canonical_orbit_ids",
        "exclusion_union_sha256",
    }
    require_exact_fields(value, fields, label="Stage 7F exclusion union")
    if (
        value.get("schema") != EXCLUSION_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
    ):
        _fail("Stage 7F exclusion-union metadata is invalid")
    require_sha256(value.get("model_manifest_sha256"), label="exclusion model")
    require_sha256(
        value.get("source_stage7p_selection_exclusion_union_sha256"), label="source exclusion"
    )
    _sorted_sha_list(
        value.get("source_stage7p_root_manifest_sha256s"),
        label="prior root manifests",
        allow_empty=False,
    )
    phases = value.get("source_stage7p_phases")
    if (
        not isinstance(phases, list)
        or phases != sorted(phases)
        or "selection" not in phases
        or any(phase not in {"selection", "confirmation"} for phase in phases)
    ):
        _fail("exclusion union does not identify the stopped Stage 7P selection roots")
    _sorted_sha_list(value.get("l2_canonical_orbit_ids"), label="excluded L2 orbit")
    _sorted_sha_list(value.get("l3_canonical_orbit_ids"), label="excluded L3 orbit")
    digest = require_sha256(value.get("exclusion_union_sha256"), label="exclusion union")
    unsigned = dict(value)
    unsigned.pop("exclusion_union_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("Stage 7F exclusion-union digest does not match its content")
    return dict(value)


def _mutable_cells(rows: Sequence[str]) -> tuple[tuple[int, int], ...]:
    size = len(rows)
    return tuple(
        (row, column)
        for row in range(1, size - 1)
        for column in range(1, size - 1)
        if rows[row][column] in {".", "#"}
    )


def _mutation_masks(bit_count: int, *, seed: int) -> Iterator[int]:
    if bit_count <= 16:
        yield from range(1, 1 << bit_count)
        return
    rng = random.Random(seed)
    seen: set[int] = set()
    for _attempt in range(100_000):
        changed = 1 + rng.randrange(min(bit_count, 12))
        mask = sum(1 << index for index in rng.sample(range(bit_count), changed))
        if mask not in seen:
            seen.add(mask)
            yield mask


def _mutate(rows: Sequence[str], cells: Sequence[tuple[int, int]], mask: int) -> tuple[str, ...]:
    grid = [list(row) for row in rows]
    for index, (row, column) in enumerate(cells):
        if mask & (1 << index):
            grid[row][column] = "#" if grid[row][column] == "." else "."
    return tuple("".join(row) for row in grid)


def _stream_seed(*, split: str, level_id: str, exclusion_sampling_sha: str, model_sha: str) -> int:
    registered = load_config()["population"][split]["root_generation_seed"]
    payload = f"{PROTOCOL_ID}|{split}|{registered}|{level_id}|{exclusion_sampling_sha}|{model_sha}"
    return int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:8], "big")


@lru_cache(maxsize=16)
def _fresh_pool(
    level_id: str, excluded: tuple[str, ...], target: int, seed: int
) -> tuple[tuple[str, ...], ...]:
    levels = {row["level_id"]: row for row in load_environment_config()["levels"]}
    base = tuple(levels[level_id]["template"])
    cells = _mutable_cells(base)
    excluded_ids = set(excluded)
    candidates: dict[str, tuple[str, ...]] = {}
    for mask in _mutation_masks(len(cells), seed=seed):
        rows = canonicalize_level_rows(_mutate(base, cells, mask))
        identity = orbit_id(level_id, rows)
        if identity in excluded_ids or identity in candidates:
            continue
        try:
            audit_level(level_id, rows)
        except TopologyError:
            continue
        candidates[identity] = rows
        if len(candidates) >= target * 4:
            break
    if len(candidates) < target:
        _fail(f"fresh-root generator found too few valid unseen {level_id} roots")
    ordered = sorted(
        candidates.values(),
        key=lambda rows: canonical_sha256(
            {"protocol_id": PROTOCOL_ID, "seed": seed, "level": level_id, "rows": list(rows)}
        ),
    )
    return tuple(ordered[:target])


def _d4_assignment(root_ids: Sequence[str], *, split: str, level_id: str) -> dict[str, int]:
    if len(root_ids) % 8:
        _fail("root count must divide evenly over eight D4 transforms")
    seed = load_config()["population"][split]["root_generation_seed"]
    ordered = sorted(
        root_ids,
        key=lambda root_id: hashlib.sha256(
            f"{PROTOCOL_ID}|{split}|{seed}|d4|{level_id}|{root_id}".encode("ascii")
        ).digest(),
    )
    return dict(zip(ordered, list(range(8)) * (len(ordered) // 8), strict=True))


def _sampling_sha(*, model_sha: str, excluded_l2: Sequence[str], excluded_l3: Sequence[str]) -> str:
    return canonical_sha256(
        {
            "model_manifest_sha256": model_sha,
            "l2_canonical_orbit_ids": sorted(excluded_l2),
            "l3_canonical_orbit_ids": sorted(excluded_l3),
        }
    )


def _build_split_roots(
    *, split: str, model_sha: str, excluded_l2: Sequence[str], excluded_l3: Sequence[str]
) -> list[dict[str, Any]]:
    count = load_config()["population"][split]["roots"]
    sampling_sha = _sampling_sha(
        model_sha=model_sha, excluded_l2=excluded_l2, excluded_l3=excluded_l3
    )
    l2_pool = _fresh_pool(
        "L2",
        tuple(sorted(excluded_l2)),
        count,
        _stream_seed(
            split=split,
            level_id="L2",
            exclusion_sampling_sha=sampling_sha,
            model_sha=model_sha,
        ),
    )
    l3_pool = _fresh_pool(
        "L3",
        tuple(sorted(excluded_l3)),
        count,
        _stream_seed(
            split=split,
            level_id="L3",
            exclusion_sampling_sha=sampling_sha,
            model_sha=model_sha,
        ),
    )
    prefix = "dev" if split == "development" else "confirm"
    pairs = [
        {
            "root_id": f"s7f_{prefix}_{canonical_sha256({'L2': list(l2), 'L3': list(l3)})[:24]}",
            "l2_canonical_rows": list(l2),
            "l3_canonical_rows": list(l3),
        }
        for l2, l3 in zip(l2_pool, l3_pool, strict=True)
    ]
    l2_d4 = _d4_assignment([row["root_id"] for row in pairs], split=split, level_id="L2")
    l3_d4 = _d4_assignment([row["root_id"] for row in pairs], split=split, level_id="L3")
    result = []
    for pair in pairs:
        root_id = pair["root_id"]
        l2_rows = tuple(pair["l2_canonical_rows"])
        l3_rows = tuple(pair["l3_canonical_rows"])
        result.append(
            {
                "root_id": root_id,
                "l2_canonical_orbit_id": orbit_id("L2", l2_rows),
                "l3_canonical_orbit_id": orbit_id("L3", l3_rows),
                "l2_d4_index": l2_d4[root_id],
                "l3_d4_index": l3_d4[root_id],
                "l2_canonical_rows": list(l2_rows),
                "l3_canonical_rows": list(l3_rows),
                "l2_materialized_rows": list(transform_rows(l2_rows, TRANSFORMS[l2_d4[root_id]])),
                "l3_materialized_rows": list(transform_rows(l3_rows, TRANSFORMS[l3_d4[root_id]])),
            }
        )
    return result


def build_root_plan(
    *, exclusion_union: Mapping[str, Any], model_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    union = validate_exclusion_union(exclusion_union)
    model = validate_model_manifest(model_manifest)
    if union["model_manifest_sha256"] != model["model_manifest_sha256"]:
        _fail("root exclusion and frozen model manifest do not cross-bind")
    development = _build_split_roots(
        split="development",
        model_sha=model["model_manifest_sha256"],
        excluded_l2=union["l2_canonical_orbit_ids"],
        excluded_l3=union["l3_canonical_orbit_ids"],
    )
    confirm_excluded_l2 = [
        *union["l2_canonical_orbit_ids"],
        *(root["l2_canonical_orbit_id"] for root in development),
    ]
    confirm_excluded_l3 = [
        *union["l3_canonical_orbit_ids"],
        *(root["l3_canonical_orbit_id"] for root in development),
    ]
    confirmation = _build_split_roots(
        split="confirmation",
        model_sha=model["model_manifest_sha256"],
        excluded_l2=confirm_excluded_l2,
        excluded_l3=confirm_excluded_l3,
    )
    result = {
        "schema": ROOT_PLAN_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "model_manifest_sha256": model["model_manifest_sha256"],
        "exclusion_union_sha256": union["exclusion_union_sha256"],
        "generated_before_any_model_call": True,
        "development_root_generation_seed": load_config()["population"]["development"][
            "root_generation_seed"
        ],
        "confirmation_root_generation_seed": load_config()["population"]["confirmation"][
            "root_generation_seed"
        ],
        "development_roots": development,
        "confirmation_roots": confirmation,
    }
    result["root_plan_sha256"] = canonical_sha256(result)
    return result


def _validate_roots(
    roots: Any, *, split: str, excluded_l2: set[str], excluded_l3: set[str]
) -> tuple[set[str], set[str]]:
    count = load_config()["population"][split]["roots"]
    if not isinstance(roots, list) or len(roots) != count:
        _fail(f"{split} root fixed denominator changed")
    seen_root: set[str] = set()
    seen_l2: set[str] = set()
    seen_l3: set[str] = set()
    d4 = {"l2": Counter(), "l3": Counter()}
    prefix = "dev" if split == "development" else "confirm"
    for root in roots:
        if not isinstance(root, Mapping):
            _fail(f"{split} root record is malformed")
        require_exact_fields(root, ROOT_FIELDS, label=f"{split} root record")
        root_id = root.get("root_id")
        if not isinstance(root_id, str) or root_id in seen_root:
            _fail(f"{split} root identities are missing or duplicated")
        seen_root.add(root_id)
        for level, excluded, seen in (
            ("l2", excluded_l2, seen_l2),
            ("l3", excluded_l3, seen_l3),
        ):
            rows = root[f"{level}_canonical_rows"]
            materialized = root[f"{level}_materialized_rows"]
            index = root[f"{level}_d4_index"]
            identity = require_sha256(root[f"{level}_canonical_orbit_id"], label="root orbit")
            if (
                not isinstance(rows, list)
                or not isinstance(materialized, list)
                or not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < 8
                or tuple(rows) != canonicalize_level_rows(tuple(rows))
                or identity != orbit_id(level.upper(), rows)
                or tuple(materialized) != transform_rows(tuple(rows), TRANSFORMS[index])
                or identity in excluded
                or identity in seen
            ):
                _fail(f"{split} root board, orbit, freshness, or D4 transform is invalid")
            try:
                audit_level(level.upper(), tuple(rows))
            except TopologyError as exc:
                raise ContractError(f"{split} root is not a valid SwitchDoor level") from exc
            seen.add(identity)
            d4[level][index] += 1
        identity = {
            "L2": root["l2_canonical_rows"],
            "L3": root["l3_canonical_rows"],
        }
        expected_id = f"s7f_{prefix}_{canonical_sha256(identity)[:24]}"
        if root_id != expected_id:
            _fail(f"{split} root identity does not derive from its canonical boards")
    per_transform = count // 8
    expected_d4 = Counter({index: per_transform for index in range(8)})
    if d4["l2"] != expected_d4 or d4["l3"] != expected_d4:
        _fail(f"{split} roots are not exactly D4 balanced")
    return seen_l2, seen_l3


def validate_root_plan(
    value: Mapping[str, Any], *, exclusion_union: Mapping[str, Any]
) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "model_manifest_sha256",
        "exclusion_union_sha256",
        "generated_before_any_model_call",
        "development_root_generation_seed",
        "confirmation_root_generation_seed",
        "development_roots",
        "confirmation_roots",
        "root_plan_sha256",
    }
    require_exact_fields(value, fields, label="Stage 7F root plan")
    union = validate_exclusion_union(exclusion_union)
    config = load_config()["population"]
    if (
        value.get("schema") != ROOT_PLAN_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("model_manifest_sha256") != union["model_manifest_sha256"]
        or value.get("exclusion_union_sha256") != union["exclusion_union_sha256"]
        or value.get("generated_before_any_model_call") is not True
        or value.get("development_root_generation_seed")
        != config["development"]["root_generation_seed"]
        or value.get("confirmation_root_generation_seed")
        != config["confirmation"]["root_generation_seed"]
    ):
        _fail("Stage 7F root-plan metadata is invalid")
    base_l2 = set(union["l2_canonical_orbit_ids"])
    base_l3 = set(union["l3_canonical_orbit_ids"])
    dev_l2, dev_l3 = _validate_roots(
        value.get("development_roots"),
        split="development",
        excluded_l2=base_l2,
        excluded_l3=base_l3,
    )
    _validate_roots(
        value.get("confirmation_roots"),
        split="confirmation",
        excluded_l2=base_l2 | dev_l2,
        excluded_l3=base_l3 | dev_l3,
    )
    expected_dev = _build_split_roots(
        split="development",
        model_sha=union["model_manifest_sha256"],
        excluded_l2=union["l2_canonical_orbit_ids"],
        excluded_l3=union["l3_canonical_orbit_ids"],
    )
    expected_confirm = _build_split_roots(
        split="confirmation",
        model_sha=union["model_manifest_sha256"],
        excluded_l2=[*union["l2_canonical_orbit_ids"], *dev_l2],
        excluded_l3=[*union["l3_canonical_orbit_ids"], *dev_l3],
    )
    if (
        value["development_roots"] != expected_dev
        or value["confirmation_roots"] != expected_confirm
    ):
        _fail("Stage 7F roots do not match the deterministic registered generator")
    digest = require_sha256(value.get("root_plan_sha256"), label="root plan")
    unsigned = dict(value)
    unsigned.pop("root_plan_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("Stage 7F root-plan digest does not match its content")
    return dict(value)


def _state_key(state: WorldState) -> tuple[Any, ...]:
    return (state.agent, state.red_door_open, state.blue_door_open, state.terminated)


def _exact_action_costs(spec: WorldSpec, state: WorldState, rule: Rule) -> list[int]:
    costs = []
    for action in ACTIONS:
        successor = step(spec, state, action, rule)
        tail = shortest_distance(spec, successor, rule)
        if tail is None:
            _fail("registered snapshot has an action without a solvable continuation")
        costs.append(1 + tail)
    return costs


def _build_snapshot_rows(roots: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    per_context = load_config()["f0_offline_family_screen"]["snapshots_per_root_mapping_level"]
    snapshots = []
    for root in roots:
        for mapping in (SwitchMapping.SAME_COLOR, SwitchMapping.CROSS_COLOR):
            rule = Rule(mapping)
            for level_id in ("L2", "L3"):
                spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
                start = initial_state(spec)
                queue = deque([start])
                seen = {start}
                candidates: list[WorldState] = []
                while queue:
                    state = queue.popleft()
                    if not state.terminated and shortest_distance(spec, state, rule) is not None:
                        candidates.append(state)
                    for action in ACTIONS:
                        successor = step(spec, state, action, rule)
                        if successor not in seen:
                            seen.add(successor)
                            queue.append(successor)
                ordered = sorted(
                    candidates,
                    key=lambda state: canonical_sha256(
                        {
                            "protocol_id": PROTOCOL_ID,
                            "root_id": root["root_id"],
                            "mapping": mapping.value,
                            "level_id": level_id,
                            "state": _state_key(state),
                        }
                    ),
                )
                if len(ordered) < per_context:
                    _fail("development root lacks four reachable nonterminal solvable states")
                for rank, state in enumerate(ordered[:per_context]):
                    identity = {
                        "root_id": root["root_id"],
                        "mapping": mapping.value,
                        "level_id": level_id,
                        "rank": rank,
                    }
                    snapshots.append(
                        {
                            "snapshot_id": f"s7f_snap_{canonical_sha256(identity)[:24]}",
                            **identity,
                            "world_state": state.to_dict(),
                            "exact_action_costs": _exact_action_costs(spec, state, rule),
                        }
                    )
    return snapshots


def build_snapshot_manifest(
    *, root_plan: Mapping[str, Any], exclusion_union: Mapping[str, Any]
) -> dict[str, Any]:
    roots = validate_root_plan(root_plan, exclusion_union=exclusion_union)["development_roots"]
    snapshots = _build_snapshot_rows(roots)
    if len(snapshots) != load_config()["f0_offline_family_screen"]["snapshot_count"]:
        _fail("F0 snapshot fixed denominator changed")
    result = {
        "schema": SNAPSHOT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "root_plan_sha256": root_plan["root_plan_sha256"],
        "scorer_private": True,
        "planner_visible_fields": ["snapshot_id", "root_id", "mapping", "level_id"],
        "snapshots": snapshots,
    }
    result["snapshot_manifest_sha256"] = canonical_sha256(result)
    return result


def validate_snapshot_manifest(
    value: Mapping[str, Any], *, root_plan: Mapping[str, Any], exclusion_union: Mapping[str, Any]
) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "root_plan_sha256",
        "scorer_private",
        "planner_visible_fields",
        "snapshots",
        "snapshot_manifest_sha256",
    }
    require_exact_fields(value, fields, label="F0 snapshot manifest")
    plan = validate_root_plan(root_plan, exclusion_union=exclusion_union)
    snapshots = value.get("snapshots")
    expected = load_config()["f0_offline_family_screen"]["snapshot_count"]
    if (
        value.get("schema") != SNAPSHOT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("root_plan_sha256") != plan["root_plan_sha256"]
        or value.get("scorer_private") is not True
        or value.get("planner_visible_fields") != ["snapshot_id", "root_id", "mapping", "level_id"]
        or not isinstance(snapshots, list)
        or len(snapshots) != expected
        or snapshots != _build_snapshot_rows(plan["development_roots"])
    ):
        _fail("F0 snapshot manifest or deterministic contents are invalid")
    digest = require_sha256(value.get("snapshot_manifest_sha256"), label="snapshot manifest")
    unsigned = dict(value)
    unsigned.pop("snapshot_manifest_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("F0 snapshot-manifest digest does not match its content")
    return dict(value)


def build_population_commitment(
    *,
    root_plan: Mapping[str, Any],
    snapshot_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    plan = validate_root_plan(root_plan, exclusion_union=exclusion_union)
    snapshots = validate_snapshot_manifest(
        snapshot_manifest, root_plan=plan, exclusion_union=exclusion_union
    )
    model = validate_model_manifest(model_manifest)
    if plan["model_manifest_sha256"] != model["model_manifest_sha256"]:
        _fail("population artifacts and frozen model manifest do not cross-bind")
    result = {
        "schema": COMMITMENT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "model_manifest_sha256": model["model_manifest_sha256"],
        "exclusion_union_sha256": exclusion_union["exclusion_union_sha256"],
        "root_plan_sha256": plan["root_plan_sha256"],
        "snapshot_manifest_sha256": snapshots["snapshot_manifest_sha256"],
        "development_root_count": 8,
        "confirmation_root_count": 16,
        "snapshot_count": 128,
        "fixed_before_any_model_call": True,
    }
    result["population_commitment_sha256"] = canonical_sha256(result)
    return result


def validate_population_commitment(
    value: Mapping[str, Any],
    *,
    root_plan: Mapping[str, Any],
    snapshot_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    expected = build_population_commitment(
        root_plan=root_plan,
        snapshot_manifest=snapshot_manifest,
        exclusion_union=exclusion_union,
        model_manifest=model_manifest,
    )
    if dict(value) != expected:
        _fail("population commitment does not exactly bind the pre-model root/snapshot plan")
    return dict(value)


__all__ = [
    "build_exclusion_union",
    "build_population_commitment",
    "build_root_plan",
    "build_snapshot_manifest",
    "orbit_id",
    "validate_exclusion_union",
    "validate_population_commitment",
    "validate_root_plan",
    "validate_snapshot_manifest",
]
