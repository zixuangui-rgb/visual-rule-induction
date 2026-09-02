from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

from conftest import digest

from switchdoor_stage7p.config import PROTOCOL_ID, scientific_config_sha256
from switchdoor_stage7p.contracts import canonical_sha256
from switchdoor_stage7p.design import build_selection_roster
from switchdoor_stage7p.population import (
    EXCLUSION_SCHEMA,
    build_confirmation_exclusion_union,
    build_root_manifest,
    validate_root_manifest,
)
from switchdoor_stage7p.selection import (
    _build_selection_lock_from_exact_replay,
    _selection_sampling_commitment,
    validate_selection_lock,
)


def _rebind_shortlist(value: dict[str, Any], roots: dict[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["selection_root_manifest_sha256"] = roots["root_manifest_sha256"]
    result.pop("shortlist_lock_sha256", None)
    result["shortlist_lock_sha256"] = canonical_sha256(result)
    return result


def _selection_lock(
    *, roots: dict[str, Any], model_manifest: dict[str, Any], shortlist: dict[str, Any]
) -> dict[str, Any]:
    roster = build_selection_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist,
    )
    outcomes = [
        {
            "row_id": row["row_id"],
            "full_two_level_completion": False,
            "completed_levels": 0,
            "episode_penalized_primitive_action_cost": float(len(row["method_id"])),
            "cap_rate": 1.0,
            "predictor_node_count": 1,
            "model_output_failure_count": 0,
        }
        for row in roster["rows"]
    ]
    return _build_selection_lock_from_exact_replay(
        outcomes=outcomes,
        roster=roster,
        shortlist_lock=shortlist,
        raw_trace_set_sha256=digest("selection-traces"),
    )


def empty_selection_union(model_manifest_sha256: str) -> dict[str, Any]:
    result = {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": "selection",
        "model_manifest_sha256": model_manifest_sha256,
        "source_digests": {
            "stage7b_exclusion_union": digest("upstream-exclusion"),
            "stage7b_root_manifest": digest("upstream-roots"),
        },
        "l2_canonical_orbit_ids": sorted(digest(f"selection-l2-{i}") for i in range(217)),
        "l3_canonical_orbit_ids": sorted(digest(f"selection-l3-{i}") for i in range(868)),
    }
    result["exclusion_union_sha256"] = canonical_sha256(result)
    return result


def test_fresh_root_generation_balances_d4_and_isolates_confirmation(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    selection_union = empty_selection_union(model_manifest["model_manifest_sha256"])
    selection_roots = build_root_manifest(exclusion_union=selection_union, phase="selection")
    shortlist_lock = _rebind_shortlist(shortlist_lock, selection_roots)
    selection_lock = _selection_lock(
        roots=selection_roots,
        model_manifest=model_manifest,
        shortlist=shortlist_lock,
    )
    assert (
        validate_root_manifest(selection_roots, exclusion_union=selection_union, phase="selection")
        == selection_roots
    )
    assert len(selection_roots["roots"]) == 64
    for level in ("l2", "l3"):
        assert Counter(row[f"{level}_d4_index"] for row in selection_roots["roots"]) == Counter(
            {index: 8 for index in range(8)}
        )
    confirmation_union = build_confirmation_exclusion_union(
        selection_exclusion_union=selection_union,
        selection_root_manifest=selection_roots,
        shortlist_lock=shortlist_lock,
        selection_lock=selection_lock,
    )
    assert set(row["l2_canonical_orbit_id"] for row in selection_roots["roots"]) <= set(
        confirmation_union["l2_canonical_orbit_ids"]
    )
    assert set(row["l3_canonical_orbit_id"] for row in selection_roots["roots"]) <= set(
        confirmation_union["l3_canonical_orbit_ids"]
    )
    confirmation_roots = build_root_manifest(
        exclusion_union=confirmation_union,
        phase="confirmation",
        selection_lock=selection_lock,
        selection_exclusion_union=selection_union,
        selection_root_manifest=selection_roots,
        shortlist_lock=shortlist_lock,
    )
    assert len(confirmation_roots["roots"]) == 96

    operationally_rehashed = deepcopy(selection_lock)
    operationally_rehashed["selection_raw_trace_set_sha256"] = digest("same-outcome-new-runtime")
    operationally_rehashed["selection_lock_sha256"] = canonical_sha256(
        {
            key: value
            for key, value in operationally_rehashed.items()
            if key != "selection_lock_sha256"
        }
    )
    validate_selection_lock(operationally_rehashed)
    operational_union = build_confirmation_exclusion_union(
        selection_exclusion_union=selection_union,
        selection_root_manifest=selection_roots,
        shortlist_lock=shortlist_lock,
        selection_lock=operationally_rehashed,
    )
    operational_roots = build_root_manifest(
        exclusion_union=operational_union,
        phase="confirmation",
        selection_lock=operationally_rehashed,
        selection_exclusion_union=selection_union,
        selection_root_manifest=selection_roots,
        shortlist_lock=shortlist_lock,
    )
    assert operational_roots["roots"] == confirmation_roots["roots"]

    scientifically_changed = deepcopy(selection_lock)
    scientifically_changed["selection_outcome_set_sha256"] = digest("different-outcomes")
    scientifically_changed["selection_sampling_commitment_sha256"] = _selection_sampling_commitment(
        scientifically_changed
    )
    scientifically_changed["selection_lock_sha256"] = canonical_sha256(
        {
            key: value
            for key, value in scientifically_changed.items()
            if key != "selection_lock_sha256"
        }
    )
    validate_selection_lock(scientifically_changed)
    changed_union = build_confirmation_exclusion_union(
        selection_exclusion_union=selection_union,
        selection_root_manifest=selection_roots,
        shortlist_lock=shortlist_lock,
        selection_lock=scientifically_changed,
    )
    changed_roots = build_root_manifest(
        exclusion_union=changed_union,
        phase="confirmation",
        selection_lock=scientifically_changed,
        selection_exclusion_union=selection_union,
        selection_root_manifest=selection_roots,
        shortlist_lock=shortlist_lock,
    )
    assert changed_roots["roots"] != confirmation_roots["roots"]
