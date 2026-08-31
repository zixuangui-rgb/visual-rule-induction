"""Fresh-root audit and the asymmetric 128 x 2 x 3 x 11 formal schedule."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from typing import Any

from switchdoor_ab.topology import TopologyError, audit_level, canonicalize_level_rows
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import TRANSFORMS, transform_rows

from .config import (
    ARM_ROWS,
    BASE_FAMILIES,
    HEAD_SLOTS,
    MAPPINGS,
    PROTOCOL_ID,
    load_config,
    scientific_config_sha256,
)
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .locking import expected_model_stack_sha256, validate_model_roster_lock

EXCLUSION_SCHEMA = "switchdoor-stage7b-historical-exclusion-union-v1"
ROOT_MANIFEST_SCHEMA = "switchdoor-stage7b-confirmation-root-manifest-v1"
ROOT_GENERATION_RECEIPT_SCHEMA = "switchdoor-stage7b-root-generation-receipt-v1"
ROSTER_SCHEMA = "switchdoor-stage7b-confirmation-roster-v1"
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
ROOT_GENERATION_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "model_roster_lock_sha256",
    "exclusion_union_sha256",
    "root_generation_seed",
    "generator_contract_sha256",
    "root_count",
    "canonical_root_set_sha256",
    "materialized_root_set_sha256",
    "materialized_after_model_roster_lock",
    "first_final_generation",
}
ROOT_MANIFEST_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "model_roster_lock_sha256",
    "exclusion_union_sha256",
    "root_generation_seed",
    "generator_contract_sha256",
    "generation_receipt",
    "generation_receipt_sha256",
    "first_final_generation",
    "materialized_after_model_roster_lock",
    "roots",
}
ROSTER_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "model_roster_lock_sha256",
    "root_manifest_sha256",
    "root_count",
    "block_count",
    "episode_row_count",
    "rows",
    "confirmation_roster_sha256",
}
ROSTER_ROW_FIELDS = {
    "row_id",
    "root_id",
    "mapping",
    "base_family_id",
    "arm_id",
    "head_or_ensemble_id",
    "readout_aggregation",
    "planning_horizon",
    "typed_rule_condition",
    "ensemble_head_slots",
    "execution_stack_sha256",
    "block_id",
    "order_within_block",
}
EXCLUSION_SOURCE_KEYS = {
    "stage7_historical_exclusion_union",
    "stage7_confirmation_root_manifest",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def generator_contract_sha256() -> str:
    """Identity of the fixed post-lock, first-final root-generation contract."""

    confirmation = load_config()["population"]["confirmation"]
    return canonical_sha256(
        {
            "schema": "switchdoor-stage7b-root-generator-contract-v1",
            "protocol_id": PROTOCOL_ID,
            "root_record_fields": sorted(ROOT_FIELDS),
            "generation_receipt_schema": ROOT_GENERATION_RECEIPT_SCHEMA,
            "root_generation_seed": confirmation["root_generation_seed"],
            "root_count": confirmation["roots"],
            "environment_config_sha256": canonical_sha256(load_environment_config()),
            "canonicalizer": "switchdoor_ab.topology.canonicalize_level_rows",
            "candidate_generator": "interior_dot_wall_toggle_stream_v1",
            "candidate_validity": "switchdoor_ab.topology.audit_level",
            "candidate_oversample_factor": 4,
            "pairing": "independently_ranked_L2_L3_pools_zipped_by_index",
            "post_lock_domain_separation": [
                "model_roster_lock_sha256",
                "exclusion_union_sha256",
            ],
            "d4_assignment": confirmation["d4_assignment"],
            "d4_transforms": list(TRANSFORMS),
            "different_composite_roots_share_l2_or_l3_orbit": confirmation[
                "different_composite_roots_share_l2_or_l3_orbit"
            ],
            "materialize_only_after_model_roster_lock": confirmation[
                "materialize_only_after_model_roster_lock"
            ],
            "first_final_generation": True,
        }
    )


def _mutable_wall_cells(rows: Sequence[str], level_id: str) -> tuple[tuple[int, int], ...]:
    size = len(rows)
    cells = tuple(
        (row, column)
        for row in range(1, size - 1)
        for column in range(1, size - 1)
        if rows[row][column] in {".", "#"}
    )
    if not cells:
        _fail(f"{level_id} fresh-root generator has no mutable wall cell")
    return cells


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
    rows: Sequence[str], cells: Sequence[tuple[int, int]], mask: int
) -> tuple[str, ...]:
    grid = [list(row) for row in rows]
    for index, (row, column) in enumerate(cells):
        if mask & (1 << index):
            grid[row][column] = "#" if grid[row][column] == "." else "."
    return tuple("".join(row) for row in grid)


def _level_generation_seed(
    *, level_id: str, model_roster_lock_sha256: str, exclusion_union_sha256: str
) -> int:
    payload = {
        "protocol_id": PROTOCOL_ID,
        "root_generation_seed": load_config()["population"]["confirmation"]["root_generation_seed"],
        "model_roster_lock_sha256": model_roster_lock_sha256,
        "exclusion_union_sha256": exclusion_union_sha256,
        "level_id": level_id,
    }
    digest = hashlib.sha256(canonical_sha256(payload).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big")


@lru_cache(maxsize=16)
def _fresh_level_pool(
    level_id: str,
    excluded_orbit_ids: tuple[str, ...],
    target: int,
    stream_seed: int,
) -> tuple[tuple[str, ...], ...]:
    levels = {str(row["level_id"]): row for row in load_environment_config()["levels"]}
    level = levels.get(level_id)
    template = None if level is None else level.get("template")
    if not isinstance(template, list) or any(not isinstance(row, str) for row in template):
        _fail(f"{level_id} fresh-root template is malformed")
    base = tuple(template)
    base_canonical = canonicalize_level_rows(base)
    cells = _mutable_wall_cells(base, level_id)
    excluded = set(excluded_orbit_ids)
    candidates: dict[str, tuple[str, ...]] = {}
    for mask in _mutation_masks(len(cells), seed=stream_seed):
        candidate = canonicalize_level_rows(_mutate_rows(base, cells, mask))
        orbit_id = _orbit_id(level_id, candidate)
        if candidate == base_canonical or orbit_id in excluded or orbit_id in candidates:
            continue
        try:
            audit_level(level_id, candidate)
        except TopologyError:
            continue
        candidates[orbit_id] = candidate
        if len(candidates) >= max(target * 4, target + 1):
            break
    if len(candidates) < target:
        _fail(f"fresh-root generator found too few unseen {level_id} canonical orbits")
    ordered = sorted(
        candidates.values(),
        key=lambda rows: canonical_sha256(
            {
                "protocol_id": PROTOCOL_ID,
                "generator_contract_sha256": generator_contract_sha256(),
                "stream_seed": stream_seed,
                "level_id": level_id,
                "canonical_rows": list(rows),
            }
        ),
    )
    return tuple(ordered[:target])


def _balanced_d4_indices(root_ids: Sequence[str], *, level_id: str) -> dict[str, int]:
    seed = load_config()["population"]["confirmation"]["root_generation_seed"]
    ordered = sorted(
        root_ids,
        key=lambda root_id: hashlib.sha256(
            f"{PROTOCOL_ID}|d4|{seed}|{level_id}|{root_id}".encode("ascii")
        ).digest(),
    )
    if len(ordered) != 128:
        _fail("D4 assignment requires exactly 128 fresh roots")
    values = list(range(len(TRANSFORMS))) * (len(ordered) // len(TRANSFORMS))
    return {root_id: index for root_id, index in zip(ordered, values, strict=True)}


def build_root_manifest(
    *, exclusion_union: Mapping[str, Any], model_roster_lock: Mapping[str, Any]
) -> dict[str, Any]:
    """Deterministically materialize the server-private post-lock confirmation roots."""

    union = validate_exclusion_union(exclusion_union)
    lock = validate_model_roster_lock(model_roster_lock)
    exclusion_sha = canonical_sha256(union)
    model_lock_sha = lock["model_roster_lock_sha256"]
    count = load_config()["population"]["confirmation"]["roots"]
    l2_pool = _fresh_level_pool(
        "L2",
        tuple(union["l2_canonical_orbit_ids"]),
        count,
        _level_generation_seed(
            level_id="L2",
            model_roster_lock_sha256=model_lock_sha,
            exclusion_union_sha256=exclusion_sha,
        ),
    )
    l3_pool = _fresh_level_pool(
        "L3",
        tuple(union["l3_canonical_orbit_ids"]),
        count,
        _level_generation_seed(
            level_id="L3",
            model_roster_lock_sha256=model_lock_sha,
            exclusion_union_sha256=exclusion_sha,
        ),
    )
    canonical_pairs = [
        {
            "root_id": f"stage7b_pair_{canonical_sha256({'L2': list(l2), 'L3': list(l3)})}",
            "l2_canonical_rows": list(l2),
            "l3_canonical_rows": list(l3),
        }
        for l2, l3 in zip(l2_pool, l3_pool, strict=True)
    ]
    l2_d4 = _balanced_d4_indices([row["root_id"] for row in canonical_pairs], level_id="L2")
    l3_d4 = _balanced_d4_indices([row["root_id"] for row in canonical_pairs], level_id="L3")
    roots: list[dict[str, Any]] = []
    for pair in canonical_pairs:
        root_id = pair["root_id"]
        l2_index = l2_d4[root_id]
        l3_index = l3_d4[root_id]
        l2_rows = tuple(pair["l2_canonical_rows"])
        l3_rows = tuple(pair["l3_canonical_rows"])
        roots.append(
            {
                "root_id": root_id,
                "l2_canonical_orbit_id": _orbit_id("L2", l2_rows),
                "l3_canonical_orbit_id": _orbit_id("L3", l3_rows),
                "l2_d4_index": l2_index,
                "l3_d4_index": l3_index,
                "l2_canonical_rows": list(l2_rows),
                "l3_canonical_rows": list(l3_rows),
                "l2_materialized_rows": list(transform_rows(l2_rows, TRANSFORMS[l2_index])),
                "l3_materialized_rows": list(transform_rows(l3_rows, TRANSFORMS[l3_index])),
            }
        )
    canonical_projection = [
        {
            "root_id": row["root_id"],
            "l2_canonical_rows": row["l2_canonical_rows"],
            "l3_canonical_rows": row["l3_canonical_rows"],
        }
        for row in roots
    ]
    materialized_projection = [
        {
            "root_id": row["root_id"],
            "l2_materialized_rows": row["l2_materialized_rows"],
            "l3_materialized_rows": row["l3_materialized_rows"],
        }
        for row in roots
    ]
    receipt = {
        "schema": ROOT_GENERATION_RECEIPT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "model_roster_lock_sha256": model_lock_sha,
        "exclusion_union_sha256": exclusion_sha,
        "root_generation_seed": load_config()["population"]["confirmation"]["root_generation_seed"],
        "generator_contract_sha256": generator_contract_sha256(),
        "root_count": count,
        "canonical_root_set_sha256": canonical_sha256(canonical_projection),
        "materialized_root_set_sha256": canonical_sha256(materialized_projection),
        "materialized_after_model_roster_lock": True,
        "first_final_generation": True,
    }
    result = {
        "schema": ROOT_MANIFEST_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "model_roster_lock_sha256": model_lock_sha,
        "exclusion_union_sha256": exclusion_sha,
        "root_generation_seed": receipt["root_generation_seed"],
        "generator_contract_sha256": receipt["generator_contract_sha256"],
        "generation_receipt": receipt,
        "generation_receipt_sha256": canonical_sha256(receipt),
        "first_final_generation": True,
        "materialized_after_model_roster_lock": True,
        "roots": roots,
    }
    return result


def _orbit_id(level_id: str, canonical_rows: list[str] | tuple[str, ...]) -> str:
    return canonical_sha256({"level_id": level_id, "canonical_rows": list(canonical_rows)})


def _stage7_source_orbits(
    stage7_historical_union: Mapping[str, Any],
    stage7_confirmation_manifest: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
) -> tuple[dict[str, list[str]], dict[str, str]]:
    from switchdoor_stage7.population import (
        confirmation_registry,
        population_manifest,
        validate_historical_exclusion_union,
    )
    from switchdoor_stage7.selection import validate_selection_lock

    historical = validate_historical_exclusion_union(stage7_historical_union)
    selection = validate_selection_lock(stage7_selection_lock)
    confirmation = population_manifest("confirmation", selection_lock=selection)
    if dict(stage7_confirmation_manifest) != confirmation:
        _fail("Stage 7 confirmation manifest does not rebuild from the frozen selection lock")
    roots = confirmation_registry(selection)
    historical_ids = {
        level.lower(): sorted(
            _orbit_id(level, rows) for rows in historical["canonical_orbits_by_level"][level]
        )
        for level in ("L2", "L3")
    }
    confirmation_ids = {
        level.lower(): sorted(_orbit_id(level, root.levels[index].rows) for root in roots)
        for index, level in enumerate(("L2", "L3"))
    }
    if len(historical_ids["l2"]) != 25 or len(historical_ids["l3"]) != 676:
        _fail("Stage 7 historical source orbit counts changed")
    if len(confirmation_ids["l2"]) != 64 or len(confirmation_ids["l3"]) != 64:
        _fail("Stage 7 confirmation source orbit counts changed")
    if any(set(historical_ids[level]) & set(confirmation_ids[level]) for level in ("l2", "l3")):
        _fail("Stage 7 confirmation overlaps its historical exclusion source")
    source_digests = {
        "stage7_historical_exclusion_union": canonical_sha256(historical),
        "stage7_confirmation_root_manifest": canonical_sha256(confirmation),
    }
    combined = {
        level: sorted(set(historical_ids[level]) | set(confirmation_ids[level]))
        for level in ("l2", "l3")
    }
    return combined, source_digests


def build_exclusion_union(
    *,
    stage7_historical_union: Mapping[str, Any],
    stage7_confirmation_manifest: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
) -> dict[str, Any]:
    combined, source_digests = _stage7_source_orbits(
        stage7_historical_union,
        stage7_confirmation_manifest,
        stage7_selection_lock,
    )
    result = {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "source_digests": source_digests,
        "l2_canonical_orbit_ids": combined["l2"],
        "l3_canonical_orbit_ids": combined["l3"],
    }
    return validate_exclusion_union(result)


def validate_exclusion_union(
    value: Mapping[str, Any],
    *,
    stage7_historical_union: Mapping[str, Any] | None = None,
    stage7_confirmation_manifest: Mapping[str, Any] | None = None,
    stage7_selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    required = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "source_digests",
        "l2_canonical_orbit_ids",
        "l3_canonical_orbit_ids",
    }
    require_exact_fields(value, required, label="historical exclusion union")
    if (
        value.get("schema") != EXCLUSION_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
    ):
        _fail("historical exclusion union metadata is invalid")
    source_digests = value.get("source_digests")
    if not isinstance(source_digests, Mapping) or set(source_digests) != EXCLUSION_SOURCE_KEYS:
        _fail("exclusion union must bind Stage 7 history and fresh confirmation")
    for key, digest in source_digests.items():
        require_sha256(digest, label=f"exclusion source {key}")
    config = load_config()["population"]["exclusion_union"]
    result: dict[str, list[str]] = {}
    for level, expected_count in (
        ("l2", config["expected_l2_canonical_orbits"]),
        ("l3", config["expected_l3_canonical_orbits"]),
    ):
        rows = value.get(f"{level}_canonical_orbit_ids")
        if (
            not isinstance(rows, list)
            or len(rows) != expected_count
            or len(set(rows)) != expected_count
            or any(
                not isinstance(item, str)
                or len(item) != 64
                or any(character not in "0123456789abcdef" for character in item)
                for item in rows
            )
            or rows != sorted(rows)
        ):
            _fail(f"exclusion union {level.upper()} roster is malformed")
        result[level] = rows
    replay_sources = (
        stage7_historical_union,
        stage7_confirmation_manifest,
        stage7_selection_lock,
    )
    if any(source is None for source in replay_sources) and any(
        source is not None for source in replay_sources
    ):
        _fail("exclusion replay requires all three Stage 7 source artifacts")
    if all(source is not None for source in replay_sources):
        expected = build_exclusion_union(
            stage7_historical_union=stage7_historical_union,  # type: ignore[arg-type]
            stage7_confirmation_manifest=stage7_confirmation_manifest,  # type: ignore[arg-type]
            stage7_selection_lock=stage7_selection_lock,  # type: ignore[arg-type]
        )
        if dict(value) != expected:
            _fail("exclusion union does not rebuild from the three Stage 7 sources")
    return dict(value)


def validate_root_manifest(
    value: Mapping[str, Any],
    *,
    exclusion_union: Mapping[str, Any],
    model_roster_lock: Mapping[str, Any],
) -> dict[str, Any]:
    require_exact_fields(value, ROOT_MANIFEST_FIELDS, label="confirmation root manifest")
    union = validate_exclusion_union(exclusion_union)
    lock = validate_model_roster_lock(model_roster_lock)
    if (
        value.get("schema") != ROOT_MANIFEST_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("model_roster_lock_sha256") != lock["model_roster_lock_sha256"]
        or value.get("exclusion_union_sha256") != canonical_sha256(union)
        or value.get("root_generation_seed")
        != load_config()["population"]["confirmation"]["root_generation_seed"]
        or value.get("generator_contract_sha256") != generator_contract_sha256()
        or value.get("first_final_generation") is not True
        or value.get("materialized_after_model_roster_lock") is not True
    ):
        _fail("confirmation roots were not bound after the registered model lock")
    require_sha256(
        value.get("generation_receipt_sha256"), label="confirmation root generation receipt"
    )
    receipt = value.get("generation_receipt")
    if not isinstance(receipt, Mapping):
        _fail("confirmation root generation receipt is missing")
    require_exact_fields(
        receipt, ROOT_GENERATION_RECEIPT_FIELDS, label="confirmation root generation receipt"
    )
    if (
        receipt.get("schema") != ROOT_GENERATION_RECEIPT_SCHEMA
        or receipt.get("protocol_id") != PROTOCOL_ID
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("model_roster_lock_sha256") != lock["model_roster_lock_sha256"]
        or receipt.get("exclusion_union_sha256") != canonical_sha256(union)
        or receipt.get("root_generation_seed") != value["root_generation_seed"]
        or receipt.get("generator_contract_sha256") != value["generator_contract_sha256"]
        or receipt.get("root_count") != 128
        or receipt.get("materialized_after_model_roster_lock") is not True
        or receipt.get("first_final_generation") is not True
        or canonical_sha256(receipt) != value["generation_receipt_sha256"]
    ):
        _fail("confirmation root generation receipt does not bind the frozen generator")
    require_sha256(receipt.get("canonical_root_set_sha256"), label="canonical fresh-root set")
    require_sha256(receipt.get("materialized_root_set_sha256"), label="materialized fresh-root set")
    roots = value.get("roots")
    if not isinstance(roots, list) or len(roots) != 128:
        _fail("confirmation root manifest must contain exactly 128 roots")
    excluded_l2 = set(union["l2_canonical_orbit_ids"])
    excluded_l3 = set(union["l3_canonical_orbit_ids"])
    root_ids: set[str] = set()
    l2_ids: set[str] = set()
    l3_ids: set[str] = set()
    d4_counts = {"l2": Counter(), "l3": Counter()}
    for row in roots:
        if not isinstance(row, Mapping):
            _fail("root record must be an object")
        require_exact_fields(row, ROOT_FIELDS, label="root record")
        root_id = row.get("root_id")
        l2_id = row.get("l2_canonical_orbit_id")
        l3_id = row.get("l3_canonical_orbit_id")
        if not all(isinstance(item, str) and item for item in (root_id, l2_id, l3_id)):
            _fail("root and orbit identities must be non-empty strings")
        require_sha256(l2_id, label="fresh L2 canonical orbit")
        require_sha256(l3_id, label="fresh L3 canonical orbit")
        if root_id in root_ids or l2_id in l2_ids or l3_id in l3_ids:
            _fail("different confirmation roots may not share root or level orbit identities")
        if l2_id in excluded_l2 or l3_id in excluded_l3:
            _fail("confirmation root overlaps the complete historical exclusion union")
        root_ids.add(str(root_id))
        l2_ids.add(str(l2_id))
        l3_ids.add(str(l3_id))
        for level in ("l2", "l3"):
            index = row.get(f"{level}_d4_index")
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < 8:
                _fail("D4 transform index must be an integer in [0,7]")
            canonical_rows = row.get(f"{level}_canonical_rows")
            materialized_rows = row.get(f"{level}_materialized_rows")
            if (
                not isinstance(canonical_rows, list)
                or not canonical_rows
                or any(not isinstance(item, str) or not item for item in canonical_rows)
                or not isinstance(materialized_rows, list)
                or any(not isinstance(item, str) or not item for item in materialized_rows)
            ):
                _fail("fresh-root canonical/materialized boards are malformed")
            canonical_tuple = tuple(canonical_rows)
            if canonicalize_level_rows(canonical_tuple) != canonical_tuple:
                _fail("fresh-root board is not in canonical D4 form")
            if row[f"{level}_canonical_orbit_id"] != _orbit_id(level.upper(), canonical_tuple):
                _fail("fresh-root orbit identity does not derive from its canonical board")
            if tuple(materialized_rows) != transform_rows(canonical_tuple, TRANSFORMS[index]):
                _fail("fresh-root materialized board does not derive from its registered D4 index")
            try:
                audit_level(level.upper(), canonical_tuple)
            except TopologyError as exc:
                raise ContractError(
                    "fresh-root canonical board is not a valid SwitchDoor level"
                ) from exc
            d4_counts[level][index] += 1
    for level in ("l2", "l3"):
        if d4_counts[level] != Counter({index: 16 for index in range(8)}):
            _fail(f"{level.upper()} D4 assignment must have exactly 16 roots per transform")
    canonical_projection = [
        {
            "root_id": row["root_id"],
            "l2_canonical_rows": row["l2_canonical_rows"],
            "l3_canonical_rows": row["l3_canonical_rows"],
        }
        for row in roots
    ]
    materialized_projection = [
        {
            "root_id": row["root_id"],
            "l2_materialized_rows": row["l2_materialized_rows"],
            "l3_materialized_rows": row["l3_materialized_rows"],
        }
        for row in roots
    ]
    if receipt["canonical_root_set_sha256"] != canonical_sha256(canonical_projection) or receipt[
        "materialized_root_set_sha256"
    ] != canonical_sha256(materialized_projection):
        _fail("fresh-root generation receipt does not bind the actual private boards")
    expected = build_root_manifest(exclusion_union=union, model_roster_lock=lock)
    if dict(value) != expected:
        _fail("confirmation root manifest does not rebuild from the frozen post-lock generator")
    return dict(value)


def _row(
    *,
    root_id: str,
    mapping: str,
    base: str,
    arm_id: str,
    aggregation: str,
    horizon: str,
    typed_rule_condition: str,
    head_slot: str,
    ensemble_slots: list[str],
    execution_stack_sha256: str,
) -> dict[str, Any]:
    identity = {
        "root_id": root_id,
        "mapping": mapping,
        "base_family_id": base,
        "arm_id": arm_id,
        "head_or_ensemble_id": head_slot,
    }
    return {
        "row_id": f"s7b_{canonical_sha256(identity)[:24]}",
        **identity,
        "readout_aggregation": aggregation,
        "planning_horizon": horizon,
        "typed_rule_condition": typed_rule_condition,
        "ensemble_head_slots": ensemble_slots,
        "execution_stack_sha256": execution_stack_sha256,
    }


def _block_rows(
    root_id: str,
    mapping: str,
    base: str,
    *,
    model_roster_lock: Mapping[str, Any] | None = None,
    execution_stacks: Mapping[tuple[str, str, str], str] | None = None,
) -> list[dict[str, Any]]:
    def stack(head_or_ensemble_id: str, aggregation: str) -> str:
        if model_roster_lock is not None:
            return expected_model_stack_sha256(
                model_roster_lock, base, head_or_ensemble_id, aggregation
            )
        if execution_stacks is None:
            _fail("confirmation row construction lacks a model-stack binding")
        value = execution_stacks.get((base, head_or_ensemble_id, aggregation))
        require_sha256(value, label="confirmation execution stack")
        return str(value)

    rows: list[dict[str, Any]] = []
    for slot in HEAD_SLOTS:
        rows.append(
            _row(
                root_id=root_id,
                mapping=mapping,
                base=base,
                arm_id="single_h1_true",
                aggregation="single",
                horizon="h1",
                typed_rule_condition="true",
                head_slot=slot,
                ensemble_slots=[slot],
                execution_stack_sha256=stack(slot, "single"),
            )
        )
    rows.append(
        _row(
            root_id=root_id,
            mapping=mapping,
            base=base,
            arm_id="mean4_h1_true",
            aggregation="mean4",
            horizon="h1",
            typed_rule_condition="true",
            head_slot="mean4",
            ensemble_slots=list(HEAD_SLOTS),
            execution_stack_sha256=stack("mean4", "mean4"),
        )
    )
    for slot in HEAD_SLOTS:
        rows.append(
            _row(
                root_id=root_id,
                mapping=mapping,
                base=base,
                arm_id="single_d2_true",
                aggregation="single",
                horizon="depth_le_2",
                typed_rule_condition="true",
                head_slot=slot,
                ensemble_slots=[slot],
                execution_stack_sha256=stack(slot, "single"),
            )
        )
    for arm_id, typed_rule_condition in (
        ("mean4_d2_true", "true"),
        ("mean4_d2_wrong", "deterministic_complement"),
    ):
        rows.append(
            _row(
                root_id=root_id,
                mapping=mapping,
                base=base,
                arm_id=arm_id,
                aggregation="mean4",
                horizon="depth_le_2",
                typed_rule_condition=typed_rule_condition,
                head_slot="mean4",
                ensemble_slots=list(HEAD_SLOTS),
                execution_stack_sha256=stack("mean4", "mean4"),
            )
        )
    if len(rows) != 11:
        _fail("internal error: each root-mapping-base block must contain eleven rows")
    return rows


def _execution_stacks_from_lock(
    model_roster_lock: Mapping[str, Any],
) -> dict[tuple[str, str, str], str]:
    result: dict[tuple[str, str, str], str] = {}
    for base in BASE_FAMILIES:
        for slot in HEAD_SLOTS:
            result[(base, slot, "single")] = expected_model_stack_sha256(
                model_roster_lock, base, slot, "single"
            )
        result[(base, "mean4", "mean4")] = expected_model_stack_sha256(
            model_roster_lock, base, "mean4", "mean4"
        )
    return result


def _block_seed(root_id: str, mapping: str, base: str, seed: int) -> int:
    payload = f"{seed}|{root_id}|{mapping}|{base}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def build_confirmation_roster(
    *,
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_roster_lock: Mapping[str, Any],
) -> dict[str, Any]:
    roots = validate_root_manifest(
        root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_roster_lock,
    )["roots"]
    config = load_config()
    lock = validate_model_roster_lock(model_roster_lock)
    execution_stacks = _execution_stacks_from_lock(lock)
    run_seed = config["population"]["confirmation"]["run_order_seed"]
    rows: list[dict[str, Any]] = []
    for root in roots:
        for mapping in MAPPINGS:
            for base in BASE_FAMILIES:
                block = _block_rows(
                    root["root_id"], mapping, base, execution_stacks=execution_stacks
                )
                random.Random(_block_seed(root["root_id"], mapping, base, run_seed)).shuffle(block)
                block_id = f"s7bblock_{canonical_sha256([root['root_id'], mapping, base])[:20]}"
                for order, row in enumerate(block):
                    row["block_id"] = block_id
                    row["order_within_block"] = order
                    rows.append(row)
    if len(rows) != 8_448 or len({row["row_id"] for row in rows}) != 8_448:
        _fail("confirmation roster does not contain 8448 unique formal rows")
    arm_counts = Counter(row["arm_id"] for row in rows)
    if dict(arm_counts) != ARM_ROWS:
        _fail("confirmation roster arm denominators changed")
    result = {
        "schema": ROSTER_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "model_roster_lock_sha256": lock["model_roster_lock_sha256"],
        "root_manifest_sha256": canonical_sha256(root_manifest),
        "root_count": 128,
        "block_count": 768,
        "episode_row_count": 8_448,
        "rows": rows,
    }
    result["confirmation_roster_sha256"] = canonical_sha256(result)
    return result


def validate_confirmation_roster(
    value: Mapping[str, Any],
    *,
    root_manifest: Mapping[str, Any] | None = None,
    model_roster_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    require_exact_fields(value, ROSTER_FIELDS, label="confirmation roster")
    require_sha256(value.get("confirmation_roster_sha256"), label="confirmation roster")
    unsigned = dict(value)
    unsigned.pop("confirmation_roster_sha256", None)
    if canonical_sha256(unsigned) != value["confirmation_roster_sha256"]:
        _fail("confirmation roster digest does not match its content")
    if (
        value.get("schema") != ROSTER_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("root_count") != 128
        or value.get("block_count") != 768
        or value.get("episode_row_count") != 8_448
    ):
        _fail("confirmation roster metadata is invalid")
    require_sha256(value.get("model_roster_lock_sha256"), label="confirmation model lock")
    require_sha256(value.get("root_manifest_sha256"), label="confirmation root manifest")
    lock: dict[str, Any] | None = None
    if model_roster_lock is not None:
        lock = validate_model_roster_lock(model_roster_lock)
        if value["model_roster_lock_sha256"] != lock["model_roster_lock_sha256"]:
            _fail("confirmation roster binds a different model lock")
    rows = value.get("rows")
    if not isinstance(rows, list) or len(rows) != 8_448:
        _fail("confirmation roster rows are missing")
    for row in rows:
        if not isinstance(row, Mapping):
            _fail("confirmation roster row must be one object")
        require_exact_fields(row, ROSTER_ROW_FIELDS, label="confirmation roster row")
        require_sha256(row.get("execution_stack_sha256"), label="row execution stack")
        if (
            not isinstance(row.get("row_id"), str)
            or not row["row_id"]
            or not isinstance(row.get("root_id"), str)
            or not row["root_id"]
            or row.get("mapping") not in MAPPINGS
            or row.get("base_family_id") not in BASE_FAMILIES
            or not isinstance(row.get("block_id"), str)
            or not row["block_id"]
            or not isinstance(row.get("order_within_block"), int)
            or isinstance(row.get("order_within_block"), bool)
            or not 0 <= row["order_within_block"] < 11
        ):
            _fail("confirmation roster row identity or block order is invalid")
    if len({row["row_id"] for row in rows}) != 8_448:
        _fail("confirmation roster contains duplicate formal keys")
    counts = Counter(row["arm_id"] for row in rows)
    if dict(counts) != ARM_ROWS:
        _fail("confirmation roster arm counts changed")
    blocks = Counter(row["block_id"] for row in rows)
    if len(blocks) != 768 or set(blocks.values()) != {11}:
        _fail("confirmation roster must contain 768 complete eleven-row blocks")
    observed_roots = {str(row["root_id"]) for row in rows}
    if len(observed_roots) != 128 or any(not root for root in observed_roots):
        _fail("confirmation roster must contain exactly 128 non-empty root identities")
    if root_manifest is not None:
        require_exact_fields(
            root_manifest, ROOT_MANIFEST_FIELDS, label="bound confirmation root manifest"
        )
        if canonical_sha256(root_manifest) != value["root_manifest_sha256"]:
            _fail("confirmation roster binds a different root manifest")
        for field in (
            "model_roster_lock_sha256",
            "exclusion_union_sha256",
            "generator_contract_sha256",
            "generation_receipt_sha256",
        ):
            require_sha256(
                root_manifest.get(field), label=f"bound confirmation root manifest {field}"
            )
        if (
            root_manifest.get("schema") != ROOT_MANIFEST_SCHEMA
            or root_manifest.get("protocol_id") != PROTOCOL_ID
            or root_manifest.get("scientific_config_sha256") != scientific_config_sha256()
            or root_manifest.get("model_roster_lock_sha256") != value["model_roster_lock_sha256"]
            or root_manifest.get("root_generation_seed")
            != load_config()["population"]["confirmation"]["root_generation_seed"]
            or root_manifest.get("generator_contract_sha256") != generator_contract_sha256()
            or root_manifest.get("first_final_generation") is not True
            or root_manifest.get("materialized_after_model_roster_lock") is not True
        ):
            _fail("bound confirmation root manifest metadata changed")
        require_sha256(
            root_manifest.get("generation_receipt_sha256"),
            label="bound confirmation root generation receipt",
        )
        manifest_rows = root_manifest.get("roots")
        if not isinstance(manifest_rows, list) or len(manifest_rows) != 128:
            _fail("bound confirmation root manifest lacks 128 roots")
        for row in manifest_rows:
            if not isinstance(row, Mapping):
                _fail("bound confirmation root record must be one object")
            require_exact_fields(row, ROOT_FIELDS, label="bound confirmation root record")
            if not isinstance(row.get("root_id"), str) or not row["root_id"]:
                _fail("bound confirmation root identity is invalid")
        manifest_roots = {str(row["root_id"]) for row in manifest_rows}
        if manifest_roots != observed_roots or len(manifest_roots) != 128:
            _fail("confirmation roster roots differ from the bound root manifest")

    stack_values: dict[tuple[str, str, str], set[str]] = {}
    for row in rows:
        key = (
            str(row["base_family_id"]),
            str(row["head_or_ensemble_id"]),
            str(row["readout_aggregation"]),
        )
        stack_values.setdefault(key, set()).add(str(row["execution_stack_sha256"]))
    if any(len(values) != 1 for values in stack_values.values()):
        _fail("one registered model stack has inconsistent execution identities")
    execution_stacks = {key: next(iter(values)) for key, values in stack_values.items()}
    expected_stack_keys = {
        *((base, slot, "single") for base in BASE_FAMILIES for slot in HEAD_SLOTS),
        *((base, "mean4", "mean4") for base in BASE_FAMILIES),
    }
    if set(execution_stacks) != expected_stack_keys:
        _fail("confirmation roster model-stack roster changed")
    if lock is not None and execution_stacks != _execution_stacks_from_lock(lock):
        _fail("confirmation roster execution stacks differ from the bound model lock")

    observed_by_block: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["root_id"]), str(row["mapping"]), str(row["base_family_id"]))
        observed_by_block.setdefault(key, []).append(row)
    expected_block_keys = {
        (root, mapping, base)
        for root in observed_roots
        for mapping in MAPPINGS
        for base in BASE_FAMILIES
    }
    if set(observed_by_block) != expected_block_keys:
        _fail("confirmation roster root-mapping-base block roster changed")
    run_seed = load_config()["population"]["confirmation"]["run_order_seed"]
    for root, mapping, base in sorted(expected_block_keys):
        expected_rows = _block_rows(
            root,
            mapping,
            base,
            execution_stacks=execution_stacks,
        )
        random.Random(_block_seed(root, mapping, base, run_seed)).shuffle(expected_rows)
        block_id = f"s7bblock_{canonical_sha256([root, mapping, base])[:20]}"
        for order, row in enumerate(expected_rows):
            row["block_id"] = block_id
            row["order_within_block"] = order
        observed_rows = sorted(
            observed_by_block[(root, mapping, base)],
            key=lambda row: row["order_within_block"],
        )
        if [dict(row) for row in observed_rows] != expected_rows:
            _fail("confirmation roster row differs from the deterministic eleven-row block")
    return dict(value)


__all__ = [
    "EXCLUSION_SCHEMA",
    "ROOT_FIELDS",
    "ROOT_GENERATION_RECEIPT_SCHEMA",
    "ROOT_MANIFEST_SCHEMA",
    "ROSTER_SCHEMA",
    "build_exclusion_union",
    "build_confirmation_roster",
    "build_root_manifest",
    "generator_contract_sha256",
    "validate_confirmation_roster",
    "validate_exclusion_union",
    "validate_root_manifest",
]
