"""Fresh split-isolated roots and scorer-private reachable-state snapshots."""

from __future__ import annotations

import hashlib
import random
from collections import Counter, deque
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from typing import Any

from switchdoor_ab.topology import TopologyError, audit_level, canonicalize_level_rows
from switchdoor_stage4.topology import shortest_distance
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
from .model_manifest import validate_model_manifest

EXCLUSION_SCHEMA = "switchdoor-stage7p-exclusion-union-v1"
ROOT_SCHEMA = "switchdoor-stage7p-root-manifest-v1"
SNAPSHOT_SCHEMA = "switchdoor-stage7p-private-snapshot-manifest-v1"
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
EXPECTED_EXCLUSION_COUNTS = {
    "selection": {"l2": 217, "l3": 868},
    "confirmation": {"l2": 281, "l3": 932},
}


def _fail(message: str) -> None:
    raise ContractError(message)


def orbit_id(level_id: str, rows: Sequence[str]) -> str:
    return canonical_sha256(
        {"level_id": level_id, "canonical_rows": list(canonicalize_level_rows(tuple(rows)))}
    )


def _sha_list(value: Any, *, label: str) -> list[str]:
    if not isinstance(value, list) or value != sorted(value) or len(value) != len(set(value)):
        _fail(f"{label} must be a sorted unique list")
    return [require_sha256(item, label=label) for item in value]


def _stage7b_source_orbits(
    stage7b_exclusion_union: Mapping[str, Any], stage7b_root_manifest: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    if (
        stage7b_exclusion_union.get("schema") != "switchdoor-stage7b-historical-exclusion-union-v1"
        or stage7b_exclusion_union.get("protocol_id")
        != "switchdoor-stage7b-jepa-completion-robustness-v1"
        or set(stage7b_exclusion_union.get("source_digests", {}))
        != {"stage7_historical_exclusion_union", "stage7_confirmation_root_manifest"}
    ):
        _fail("upstream exclusion artifact is not Stage 7B")
    l2 = set(
        _sha_list(stage7b_exclusion_union.get("l2_canonical_orbit_ids"), label="upstream L2 orbit")
    )
    l3 = set(
        _sha_list(stage7b_exclusion_union.get("l3_canonical_orbit_ids"), label="upstream L3 orbit")
    )
    if len(l2) != 89 or len(l3) != 740:
        _fail("upstream Stage 7B historical exclusion census changed")
    roots = stage7b_root_manifest.get("roots")
    if (
        stage7b_root_manifest.get("schema") != "switchdoor-stage7b-confirmation-root-manifest-v1"
        or stage7b_root_manifest.get("protocol_id")
        != "switchdoor-stage7b-jepa-completion-robustness-v1"
        or not isinstance(roots, list)
        or len(roots) != 128
    ):
        _fail("upstream Stage 7B root manifest is malformed")
    for row in roots:
        if not isinstance(row, Mapping):
            _fail("upstream Stage 7B root record is malformed")
        for level, target in (("l2", l2), ("l3", l3)):
            rows = row.get(f"{level}_canonical_rows")
            claimed = require_sha256(row.get(f"{level}_canonical_orbit_id"), label="upstream orbit")
            if not isinstance(rows, list) or claimed != orbit_id(level.upper(), rows):
                _fail("upstream Stage 7B root orbit does not derive from its board")
            if claimed in target:
                _fail("Stage 7B confirmation roots overlap their own exclusion union")
            target.add(claimed)
    return sorted(l2), sorted(l3)


def build_selection_exclusion_union(
    *,
    stage7b_exclusion_union: Mapping[str, Any],
    stage7b_root_manifest: Mapping[str, Any],
    stage7b_model_roster_lock: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    from switchdoor_stage7b.design import validate_root_manifest as validate_stage7b_roots
    from switchdoor_stage7b.locking import validate_model_roster_lock

    from .model_manifest import build_model_manifest

    stage7b_lock = validate_model_roster_lock(stage7b_model_roster_lock)
    validate_stage7b_roots(
        stage7b_root_manifest,
        exclusion_union=stage7b_exclusion_union,
        model_roster_lock=stage7b_lock,
    )
    model = validate_model_manifest(model_manifest)
    if model != build_model_manifest(stage7b_lock):
        _fail("frozen model manifest is not the exact Stage 7B lock projection")
    if stage7b_root_manifest.get("model_roster_lock_sha256") != model[
        "source_stage7b_model_roster_lock_sha256"
    ] or stage7b_root_manifest.get("exclusion_union_sha256") != canonical_sha256(
        stage7b_exclusion_union
    ):
        _fail("Stage 7B roots, exclusions, and frozen model roster do not cross-bind")
    l2, l3 = _stage7b_source_orbits(stage7b_exclusion_union, stage7b_root_manifest)
    result = {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": "selection",
        "model_manifest_sha256": model["model_manifest_sha256"],
        "source_digests": {
            "stage7b_exclusion_union": canonical_sha256(stage7b_exclusion_union),
            "stage7b_root_manifest": canonical_sha256(stage7b_root_manifest),
        },
        "l2_canonical_orbit_ids": l2,
        "l3_canonical_orbit_ids": l3,
    }
    result["exclusion_union_sha256"] = canonical_sha256(result)
    return result


def validate_selection_exclusion_union_from_sources(
    value: Mapping[str, Any],
    *,
    stage7b_exclusion_union: Mapping[str, Any],
    stage7b_root_manifest: Mapping[str, Any],
    stage7b_model_roster_lock: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Rebuild the allowed Stage 7P development population from Stage 7B sources."""

    validated = validate_exclusion_union(value, phase="selection")
    expected = build_selection_exclusion_union(
        stage7b_exclusion_union=stage7b_exclusion_union,
        stage7b_root_manifest=stage7b_root_manifest,
        stage7b_model_roster_lock=stage7b_model_roster_lock,
        model_manifest=model_manifest,
    )
    if validated != expected:
        _fail("selection exclusion is not the exact union rebuilt from Stage 7B sources")
    return validated


def build_confirmation_exclusion_union(
    *,
    selection_exclusion_union: Mapping[str, Any],
    selection_root_manifest: Mapping[str, Any],
    shortlist_lock: Mapping[str, Any],
    selection_lock: Mapping[str, Any],
) -> dict[str, Any]:
    from .screening import validate_shortlist_lock
    from .selection import validate_selection_lock

    union = validate_exclusion_union(selection_exclusion_union, phase="selection")
    roots = validate_root_manifest(
        selection_root_manifest, exclusion_union=union, phase="selection"
    )["roots"]
    shortlist = validate_shortlist_lock(shortlist_lock)
    lock = validate_selection_lock(selection_lock)
    if (
        shortlist["selection_root_manifest_sha256"]
        != selection_root_manifest["root_manifest_sha256"]
        or lock["selection_root_manifest_sha256"] != selection_root_manifest["root_manifest_sha256"]
        or lock["shortlist_lock_sha256"] != shortlist["shortlist_lock_sha256"]
    ):
        _fail("confirmation exclusion does not cross-bind the S0/S1 development lineage")
    l2 = set(union["l2_canonical_orbit_ids"])
    l3 = set(union["l3_canonical_orbit_ids"])
    l2.update(row["l2_canonical_orbit_id"] for row in roots)
    l3.update(row["l3_canonical_orbit_id"] for row in roots)
    result = {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": "confirmation",
        "model_manifest_sha256": union["model_manifest_sha256"],
        "source_digests": {
            "selection_exclusion_union": union["exclusion_union_sha256"],
            "selection_root_manifest": selection_root_manifest["root_manifest_sha256"],
            "shortlist_lock": shortlist["shortlist_lock_sha256"],
            "selection_lock": lock["selection_lock_sha256"],
        },
        "l2_canonical_orbit_ids": sorted(l2),
        "l3_canonical_orbit_ids": sorted(l3),
    }
    result["exclusion_union_sha256"] = canonical_sha256(result)
    return result


def validate_exclusion_union(
    value: Mapping[str, Any],
    *,
    phase: str,
    selection_exclusion_union: Mapping[str, Any] | None = None,
    selection_root_manifest: Mapping[str, Any] | None = None,
    shortlist_lock: Mapping[str, Any] | None = None,
    selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "phase",
        "model_manifest_sha256",
        "source_digests",
        "l2_canonical_orbit_ids",
        "l3_canonical_orbit_ids",
        "exclusion_union_sha256",
    }
    require_exact_fields(value, fields, label=f"{phase} exclusion union")
    if (
        phase not in {"selection", "confirmation"}
        or value.get("schema") != EXCLUSION_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("phase") != phase
    ):
        _fail("Stage 7P exclusion metadata is invalid")
    require_sha256(value.get("model_manifest_sha256"), label="exclusion model manifest")
    sources = value.get("source_digests")
    expected_sources = (
        {"stage7b_exclusion_union", "stage7b_root_manifest"}
        if phase == "selection"
        else {
            "selection_exclusion_union",
            "selection_root_manifest",
            "shortlist_lock",
            "selection_lock",
        }
    )
    if not isinstance(sources, Mapping) or set(sources) != expected_sources:
        _fail("Stage 7P exclusion sources are invalid")
    for key, digest in sources.items():
        require_sha256(digest, label=f"exclusion source {key}")
    l2 = _sha_list(value.get("l2_canonical_orbit_ids"), label="L2 exclusion orbit")
    l3 = _sha_list(value.get("l3_canonical_orbit_ids"), label="L3 exclusion orbit")
    expected_counts = EXPECTED_EXCLUSION_COUNTS[phase]
    if len(l2) != expected_counts["l2"] or len(l3) != expected_counts["l3"]:
        _fail(f"{phase} exclusion census changed")
    digest = require_sha256(value.get("exclusion_union_sha256"), label="exclusion union")
    unsigned = dict(value)
    unsigned.pop("exclusion_union_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("Stage 7P exclusion digest does not match its content")
    if phase == "confirmation":
        if any(
            item is None
            for item in (
                selection_exclusion_union,
                selection_root_manifest,
                shortlist_lock,
                selection_lock,
            )
        ):
            _fail("confirmation exclusion validation requires its complete S0/S1 lineage")
        expected = build_confirmation_exclusion_union(
            selection_exclusion_union=selection_exclusion_union,  # type: ignore[arg-type]
            selection_root_manifest=selection_root_manifest,  # type: ignore[arg-type]
            shortlist_lock=shortlist_lock,  # type: ignore[arg-type]
            selection_lock=selection_lock,  # type: ignore[arg-type]
        )
        if dict(value) != expected:
            _fail(
                "confirmation exclusion is not derived from the supplied selection union and roots"
            )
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


def _stream_seed(
    phase: str,
    level_id: str,
    exclusion_sampling_sha: str,
    model_sha: str,
    selection_lock_sha: str,
) -> int:
    registered_seed = load_config()["population"][phase]["root_generation_seed"]
    payload = (
        f"{PROTOCOL_ID}|{phase}|{registered_seed}|{level_id}|{exclusion_sampling_sha}|"
        f"{model_sha}|"
        f"{selection_lock_sha}"
    )
    return int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:8], "big")


@lru_cache(maxsize=16)
def _fresh_pool(
    level_id: str, excluded: tuple[str, ...], target: int, seed: int
) -> tuple[tuple[str, ...], ...]:
    levels = {row["level_id"]: row for row in load_environment_config()["levels"]}
    template = levels[level_id]["template"]
    base = tuple(template)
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
            {"phase": "stage7p", "seed": seed, "level": level_id, "rows": list(rows)}
        ),
    )
    return tuple(ordered[:target])


def _balanced_d4(root_ids: Sequence[str], *, phase: str, level_id: str) -> dict[str, int]:
    if len(root_ids) % 8:
        _fail("fresh-root count must divide evenly over eight D4 transforms")
    ordered = sorted(
        root_ids,
        key=lambda root_id: hashlib.sha256(
            (
                f"{PROTOCOL_ID}|{phase}|"
                f"{load_config()['population'][phase]['root_generation_seed']}|"
                f"d4|{level_id}|{root_id}"
            ).encode("ascii")
        ).digest(),
    )
    values = list(range(8)) * (len(ordered) // 8)
    return dict(zip(ordered, values, strict=True))


def _root_bind_sha(phase: str, selection_lock: Mapping[str, Any] | None) -> str:
    if phase == "selection":
        if selection_lock is not None:
            _fail("selection roots cannot depend on a selected challenger lock")
        return "0" * 64
    if not isinstance(selection_lock, Mapping):
        _fail("confirmation roots require the locked selected challenger")
    from .selection import validate_selection_lock

    return validate_selection_lock(selection_lock)["selection_lock_sha256"]


def _root_sampling_commitment(phase: str, selection_lock: Mapping[str, Any] | None) -> str:
    if phase == "selection":
        return "0" * 64
    if not isinstance(selection_lock, Mapping):
        _fail("confirmation roots require the locked selected challenger")
    from .selection import validate_selection_lock

    return validate_selection_lock(selection_lock)["selection_sampling_commitment_sha256"]


def _exclusion_sampling_sha(union: Mapping[str, Any]) -> str:
    """Exclude operational/provenance-only lock hashes from the root RNG domain."""

    return canonical_sha256(
        {
            "phase": union["phase"],
            "model_manifest_sha256": union["model_manifest_sha256"],
            "l2_canonical_orbit_ids": union["l2_canonical_orbit_ids"],
            "l3_canonical_orbit_ids": union["l3_canonical_orbit_ids"],
        }
    )


def _build_root_records(
    *, union: Mapping[str, Any], phase: str, selection_lock_sha256: str
) -> list[dict[str, Any]]:
    config = load_config()["population"][phase]
    count = config["roots"]
    l2_pool = _fresh_pool(
        "L2",
        tuple(union["l2_canonical_orbit_ids"]),
        count,
        _stream_seed(
            phase,
            "L2",
            _exclusion_sampling_sha(union),
            union["model_manifest_sha256"],
            selection_lock_sha256,
        ),
    )
    l3_pool = _fresh_pool(
        "L3",
        tuple(union["l3_canonical_orbit_ids"]),
        count,
        _stream_seed(
            phase,
            "L3",
            _exclusion_sampling_sha(union),
            union["model_manifest_sha256"],
            selection_lock_sha256,
        ),
    )
    pairs = [
        {
            "root_id": (f"s7p_{phase}_{canonical_sha256({'L2': list(l2), 'L3': list(l3)})[:24]}"),
            "l2_canonical_rows": list(l2),
            "l3_canonical_rows": list(l3),
        }
        for l2, l3 in zip(l2_pool, l3_pool, strict=True)
    ]
    l2_d4 = _balanced_d4([row["root_id"] for row in pairs], phase=phase, level_id="L2")
    l3_d4 = _balanced_d4([row["root_id"] for row in pairs], phase=phase, level_id="L3")
    roots = []
    for pair in pairs:
        root_id = pair["root_id"]
        l2_rows = tuple(pair["l2_canonical_rows"])
        l3_rows = tuple(pair["l3_canonical_rows"])
        l2_index = l2_d4[root_id]
        l3_index = l3_d4[root_id]
        roots.append(
            {
                "root_id": root_id,
                "l2_canonical_orbit_id": orbit_id("L2", l2_rows),
                "l3_canonical_orbit_id": orbit_id("L3", l3_rows),
                "l2_d4_index": l2_index,
                "l3_d4_index": l3_index,
                "l2_canonical_rows": list(l2_rows),
                "l3_canonical_rows": list(l3_rows),
                "l2_materialized_rows": list(transform_rows(l2_rows, TRANSFORMS[l2_index])),
                "l3_materialized_rows": list(transform_rows(l3_rows, TRANSFORMS[l3_index])),
            }
        )
    return roots


def build_root_manifest(
    *,
    exclusion_union: Mapping[str, Any],
    phase: str,
    selection_lock: Mapping[str, Any] | None = None,
    selection_exclusion_union: Mapping[str, Any] | None = None,
    selection_root_manifest: Mapping[str, Any] | None = None,
    shortlist_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    union = validate_exclusion_union(
        exclusion_union,
        phase=phase,
        selection_exclusion_union=selection_exclusion_union,
        selection_root_manifest=selection_root_manifest,
        shortlist_lock=shortlist_lock,
        selection_lock=selection_lock,
    )
    bind = _root_bind_sha(phase, selection_lock)
    sampling_commitment = _root_sampling_commitment(phase, selection_lock)
    config = load_config()["population"][phase]
    roots = _build_root_records(
        union=union,
        phase=phase,
        selection_lock_sha256=sampling_commitment,
    )
    result = {
        "schema": ROOT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": phase,
        "model_manifest_sha256": union["model_manifest_sha256"],
        "exclusion_union_sha256": union["exclusion_union_sha256"],
        "selection_lock_sha256": bind,
        "root_generation_seed": config["root_generation_seed"],
        "roots": roots,
    }
    result["root_manifest_sha256"] = canonical_sha256(result)
    return result


def validate_root_manifest(
    value: Mapping[str, Any],
    *,
    exclusion_union: Mapping[str, Any],
    phase: str,
    selection_lock: Mapping[str, Any] | None = None,
    selection_exclusion_union: Mapping[str, Any] | None = None,
    selection_root_manifest: Mapping[str, Any] | None = None,
    shortlist_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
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
    require_exact_fields(value, fields, label=f"{phase} root manifest")
    if phase not in {"selection", "confirmation"}:
        _fail("root phase must be selection or confirmation")
    union = validate_exclusion_union(
        exclusion_union,
        phase=phase,
        selection_exclusion_union=selection_exclusion_union,
        selection_root_manifest=selection_root_manifest,
        shortlist_lock=shortlist_lock,
        selection_lock=selection_lock,
    )
    config = load_config()["population"][phase]
    if (
        value.get("schema") != ROOT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("phase") != phase
        or value.get("model_manifest_sha256") != union["model_manifest_sha256"]
        or value.get("exclusion_union_sha256") != union["exclusion_union_sha256"]
        or value.get("root_generation_seed") != config["root_generation_seed"]
    ):
        _fail("Stage 7P root manifest metadata is invalid")
    bind = require_sha256(value.get("selection_lock_sha256"), label="root selection binding")
    if phase == "selection":
        if bind != _root_bind_sha(phase, selection_lock):
            _fail("selection roots unexpectedly depend on a selected challenger")
    elif selection_lock is not None:
        if bind != _root_bind_sha(phase, selection_lock):
            _fail("confirmation roots do not bind the supplied selected challenger")
    elif bind == "0" * 64:
        _fail("confirmation roots lack a selected challenger binding")
    roots = value.get("roots")
    if not isinstance(roots, list) or len(roots) != config["roots"]:
        _fail(f"{phase} root manifest has the wrong fixed denominator")
    excluded = {
        "l2": set(union["l2_canonical_orbit_ids"]),
        "l3": set(union["l3_canonical_orbit_ids"]),
    }
    seen = {"root": set(), "l2": set(), "l3": set()}
    d4 = {"l2": Counter(), "l3": Counter()}
    for row in roots:
        if not isinstance(row, Mapping):
            _fail("root record must be an object")
        require_exact_fields(row, ROOT_FIELDS, label="root record")
        root_id = row["root_id"]
        if not isinstance(root_id, str) or root_id in seen["root"]:
            _fail("root identities must be unique strings")
        seen["root"].add(root_id)
        for level in ("l2", "l3"):
            rows = row[f"{level}_canonical_rows"]
            materialized = row[f"{level}_materialized_rows"]
            identity = require_sha256(row[f"{level}_canonical_orbit_id"], label="root orbit")
            index = row[f"{level}_d4_index"]
            if (
                not isinstance(rows, list)
                or not isinstance(materialized, list)
                or not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < 8
                or identity != orbit_id(level.upper(), rows)
                or tuple(rows) != canonicalize_level_rows(tuple(rows))
                or tuple(materialized) != transform_rows(tuple(rows), TRANSFORMS[index])
            ):
                _fail("root board, orbit, or D4 materialization is inconsistent")
            if identity in excluded[level] or identity in seen[level]:
                _fail("fresh roots overlap exclusions or reuse a level orbit")
            try:
                audit_level(level.upper(), tuple(rows))
            except TopologyError as exc:
                raise ContractError("fresh root is not a valid SwitchDoor level") from exc
            seen[level].add(identity)
            d4[level][index] += 1
        root_identity = {
            "L2": row["l2_canonical_rows"],
            "L3": row["l3_canonical_rows"],
        }
        expected_root_id = f"s7p_{phase}_{canonical_sha256(root_identity)[:24]}"
        if root_id != expected_root_id:
            _fail("root identity does not derive from its paired canonical boards")
    per_transform = config["roots"] // 8
    if any(d4[level] != Counter({index: per_transform for index in range(8)}) for level in d4):
        _fail("fresh-root D4 assignment is not exactly balanced")
    sampling_commitment = _root_sampling_commitment(phase, selection_lock)
    if roots != _build_root_records(
        union=union,
        phase=phase,
        selection_lock_sha256=sampling_commitment,
    ):
        _fail("fresh roots do not match the deterministic registered generator")
    digest = require_sha256(value.get("root_manifest_sha256"), label="root manifest")
    unsigned = dict(value)
    unsigned.pop("root_manifest_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("root manifest digest does not match its content")
    return dict(value)


def _state_key(state: WorldState) -> tuple[Any, ...]:
    return (state.agent, state.red_door_open, state.blue_door_open, state.terminated)


def _exact_action_costs(spec: WorldSpec, state: WorldState, rule: Rule) -> list[int]:
    values = []
    for action in ACTIONS:
        successor = step(spec, state, action, rule)
        tail = shortest_distance(spec, successor, rule)
        if tail is None:
            _fail("registered snapshot has an action with no solvable continuation")
        values.append(1 + tail)
    return values


def _snapshot_source_roots(root_manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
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
    require_exact_fields(root_manifest, fields, label="selection snapshot root manifest")
    roots = root_manifest.get("roots")
    if (
        root_manifest.get("schema") != ROOT_SCHEMA
        or root_manifest.get("protocol_id") != PROTOCOL_ID
        or root_manifest.get("scientific_config_sha256") != scientific_config_sha256()
        or root_manifest.get("phase") != "selection"
        or root_manifest.get("root_generation_seed")
        != load_config()["population"]["selection"]["root_generation_seed"]
        or not isinstance(roots, list)
        or len(roots) != load_config()["population"]["selection"]["roots"]
    ):
        _fail("private snapshots require the exact selection root artifact")
    for field in (
        "model_manifest_sha256",
        "exclusion_union_sha256",
        "selection_lock_sha256",
    ):
        require_sha256(root_manifest.get(field), label=f"snapshot root {field}")
    digest = require_sha256(root_manifest.get("root_manifest_sha256"), label="snapshot roots")
    unsigned = dict(root_manifest)
    unsigned.pop("root_manifest_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("private snapshot root digest does not match its content")
    root_ids = set()
    for row in roots:
        if not isinstance(row, Mapping):
            _fail("private snapshot root record is not an object")
        require_exact_fields(row, ROOT_FIELDS, label="private snapshot root record")
        root_id = row.get("root_id")
        if not isinstance(root_id, str) or root_id in root_ids:
            _fail("private snapshot root identities are missing or duplicated")
        root_ids.add(root_id)
    return list(roots)


def _build_snapshot_rows(roots: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    per_context = load_config()["population"]["selection"]["snapshots_per_root_mapping_level"]
    snapshots = []
    for root in roots:
        for mapping in (SwitchMapping.SAME_COLOR, SwitchMapping.CROSS_COLOR):
            rule = Rule(mapping)
            for level_id in ("L2", "L3"):
                spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
                queue = deque([initial_state(spec)])
                seen = {initial_state(spec)}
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
                            "state": state.to_dict(),
                        }
                    ),
                )
                if len(ordered) < per_context:
                    _fail("selection root lacks eight reachable non-terminal states")
                for rank, state in enumerate(ordered[:per_context]):
                    identity = {
                        "root_id": root["root_id"],
                        "mapping": mapping.value,
                        "level_id": level_id,
                        "rank": rank,
                    }
                    snapshots.append(
                        {
                            "snapshot_id": f"s7p_snap_{canonical_sha256(identity)[:24]}",
                            **identity,
                            "world_state": state.to_dict(),
                            "exact_action_costs": _exact_action_costs(spec, state, rule),
                        }
                    )
    return snapshots


def build_snapshot_manifest(
    *, root_manifest: Mapping[str, Any], selection_exclusion_union: Mapping[str, Any]
) -> dict[str, Any]:
    roots = validate_root_manifest(
        root_manifest, exclusion_union=selection_exclusion_union, phase="selection"
    )["roots"]
    snapshots = _build_snapshot_rows(roots)
    expected = load_config()["population"]["selection"]["snapshot_count"]
    if len(snapshots) != expected:
        _fail("private snapshot fixed denominator changed")
    result = {
        "schema": SNAPSHOT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "root_manifest_sha256": root_manifest["root_manifest_sha256"],
        "scorer_private": True,
        "planner_visible_fields": ["snapshot_id", "root_id", "mapping", "level_id"],
        "snapshots": snapshots,
    }
    result["snapshot_manifest_sha256"] = canonical_sha256(result)
    return result


def validate_snapshot_manifest(
    value: Mapping[str, Any], *, root_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "root_manifest_sha256",
        "scorer_private",
        "planner_visible_fields",
        "snapshots",
        "snapshot_manifest_sha256",
    }
    require_exact_fields(value, fields, label="private snapshot manifest")
    roots = _snapshot_source_roots(root_manifest)
    expected = load_config()["population"]["selection"]["snapshot_count"]
    per_context = load_config()["population"]["selection"]["snapshots_per_root_mapping_level"]
    rows = value.get("snapshots")
    if (
        value.get("schema") != SNAPSHOT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("root_manifest_sha256") != root_manifest.get("root_manifest_sha256")
        or value.get("scorer_private") is not True
        or value.get("planner_visible_fields") != ["snapshot_id", "root_id", "mapping", "level_id"]
        or not isinstance(rows, list)
        or len(rows) != expected
    ):
        _fail("private snapshot manifest metadata or denominator is invalid")
    root_ids = {row["root_id"] for row in roots}
    mapping_ids = {SwitchMapping.SAME_COLOR.value, SwitchMapping.CROSS_COLOR.value}
    level_ids = {"L2", "L3"}
    expected_cells = {
        (root_id, mapping, level_id, rank)
        for root_id in root_ids
        for mapping in mapping_ids
        for level_id in level_ids
        for rank in range(per_context)
    }
    observed_cells = set()
    snapshot_ids = set()
    for row in rows:
        row_fields = {
            "snapshot_id",
            "root_id",
            "mapping",
            "level_id",
            "rank",
            "world_state",
            "exact_action_costs",
        }
        if not isinstance(row, Mapping):
            _fail("private snapshot row is malformed")
        require_exact_fields(row, row_fields, label="private snapshot row")
        root_id = row.get("root_id")
        mapping = row.get("mapping")
        level_id = row.get("level_id")
        rank = row.get("rank")
        if (
            not isinstance(root_id, str)
            or root_id not in root_ids
            or not isinstance(mapping, str)
            or mapping not in mapping_ids
            or not isinstance(level_id, str)
            or level_id not in level_ids
            or not isinstance(rank, int)
            or isinstance(rank, bool)
            or not 0 <= rank < per_context
        ):
            _fail("private snapshot cell is outside the registered root-mapping-level-rank grid")
        identity = {
            "root_id": root_id,
            "mapping": mapping,
            "level_id": level_id,
            "rank": rank,
        }
        expected_snapshot_id = f"s7p_snap_{canonical_sha256(identity)[:24]}"
        cell = (root_id, mapping, level_id, rank)
        if (
            row.get("snapshot_id") != expected_snapshot_id
            or row["snapshot_id"] in snapshot_ids
            or cell in observed_cells
        ):
            _fail("private snapshot identity is inconsistent or duplicated")
        snapshot_ids.add(row["snapshot_id"])
        observed_cells.add(cell)
        costs = row["exact_action_costs"]
        if (
            not isinstance(costs, list)
            or len(costs) != 5
            or any(
                not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in costs
            )
        ):
            _fail("private exact-action labels are malformed")
    if observed_cells != expected_cells:
        _fail("private snapshot root-mapping-level-rank grid is incomplete")
    if rows != _build_snapshot_rows(roots):
        _fail("private snapshots do not match exact reachable states and action costs")
    digest = require_sha256(value.get("snapshot_manifest_sha256"), label="snapshot manifest")
    unsigned = dict(value)
    unsigned.pop("snapshot_manifest_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("snapshot manifest digest does not match its content")
    return dict(value)
