from __future__ import annotations

import random
from copy import deepcopy
from typing import Any

import pytest
from conftest import digest, make_root_manifest

from switchdoor_stage7p.contracts import ContractError, canonical_sha256
from switchdoor_stage7p.design import (
    _registered_phase_methods,
    build_confirmation_roster,
    build_selection_roster,
    method_config,
    validate_roster,
)
from switchdoor_stage7p.planner import deterministic_seed
from switchdoor_stage7p.selection import _build_selection_lock_from_exact_replay


def _rehash(roster: dict[str, Any]) -> None:
    roster["roster_sha256"] = canonical_sha256(
        {key: value for key, value in roster.items() if key != "roster_sha256"}
    )


def _replace_method(roster: dict[str, Any], *, old: str, new: str) -> None:
    phase = roster["phase"]
    for row in roster["rows"]:
        if row["method_id"] != old:
            continue
        row["method_id"] = new
        identity = {
            "root_id": row["root_id"],
            "mapping": row["mapping"],
            "base_family_id": row["base_family_id"],
            "method_id": new,
        }
        row["row_id"] = f"s7p_{phase}_{canonical_sha256(identity)[:24]}"
        row["method_config_sha256"] = canonical_sha256(method_config(new))
        row["planner_seed"] = deterministic_seed(
            phase,
            row["root_id"],
            row["mapping"],
            row["base_family_id"],
            new,
        )
    observed = {row["method_id"] for row in roster["rows"]}
    methods = _registered_phase_methods(phase=phase, observed_method_ids=observed)
    for block_id in {row["block_id"] for row in roster["rows"]}:
        randomized = [method_id for method_id, _role in methods]
        random.Random(deterministic_seed(phase, "block_order", block_id)).shuffle(randomized)
        expected_order = {method_id: index for index, method_id in enumerate(randomized)}
        for row in roster["rows"]:
            if row["block_id"] == block_id:
                row["order_within_block"] = expected_order[row["method_id"]]
    _rehash(roster)


def _selection_roster(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> dict[str, Any]:
    roots = make_root_manifest("selection", model_manifest["model_manifest_sha256"])
    return build_selection_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
    )


@pytest.mark.parametrize("mutation", ["mapping", "role", "seed", "order", "stack"])
def test_selection_roster_rejects_semantic_rehash(
    mutation: str, model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    roster = deepcopy(_selection_roster(model_manifest, shortlist_lock))
    first = roster["rows"][0]
    if mutation == "mapping":
        first["mapping"] = "evil_mapping"
    elif mutation == "role":
        first["role"] = "evil_role"
    elif mutation == "seed":
        first["planner_seed"] += 1
    elif mutation == "stack":
        first["execution_stack_sha256"] = digest("different-method-stack")
    else:
        same_block = [row for row in roster["rows"] if row["block_id"] == first["block_id"]]
        same_block[0]["order_within_block"], same_block[1]["order_within_block"] = (
            same_block[1]["order_within_block"],
            same_block[0]["order_within_block"],
        )
    _rehash(roster)
    with pytest.raises(ContractError):
        validate_roster(roster, phase="selection")


def _selection_lock(*, roster: dict[str, Any], shortlist_lock: dict[str, Any]) -> dict[str, Any]:
    outcomes = []
    for row in roster["rows"]:
        selected = row["method_id"] == "risk_h3"
        outcomes.append(
            {
                "row_id": row["row_id"],
                "full_two_level_completion": selected,
                "completed_levels": 2 if selected else 0,
                "episode_penalized_primitive_action_cost": 10.0 if selected else 20.0,
                "cap_rate": 0.0 if selected else 1.0,
                "predictor_node_count": 100,
                "model_output_failure_count": 0,
            }
        )
    return _build_selection_lock_from_exact_replay(
        outcomes=outcomes,
        roster=roster,
        shortlist_lock=shortlist_lock,
        raw_trace_set_sha256=digest("semantic-rehash-selection-traces"),
    )


def test_formal_selection_validation_binds_exact_shortlist_winners(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    roster = deepcopy(_selection_roster(model_manifest, shortlist_lock))
    _replace_method(roster, old="risk_h3", new="cross_eval_h3")

    assert validate_roster(roster, phase="selection") == roster
    with pytest.raises(ContractError):
        validate_roster(roster, phase="selection", shortlist_lock=shortlist_lock)


def test_confirmation_roster_rejects_challenger_substitution_in_one_block(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    selection_roster = _selection_roster(model_manifest, shortlist_lock)
    lock = _selection_lock(roster=selection_roster, shortlist_lock=shortlist_lock)
    roots = make_root_manifest(
        "confirmation",
        model_manifest["model_manifest_sha256"],
        selection_lock_sha256=lock["selection_lock_sha256"],
    )
    roster = build_confirmation_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
        selection_lock=lock,
    )
    tampered = deepcopy(roster)
    row = next(item for item in tampered["rows"] if item["role"] == "selected_challenger")
    row["method_id"] = "beam_h6_b160"
    identity = {
        "root_id": row["root_id"],
        "mapping": row["mapping"],
        "base_family_id": row["base_family_id"],
        "method_id": row["method_id"],
    }
    row["row_id"] = f"s7p_confirmation_{canonical_sha256(identity)[:24]}"
    row["method_config_sha256"] = canonical_sha256(method_config(row["method_id"]))
    row["planner_seed"] = deterministic_seed(
        "confirmation",
        row["root_id"],
        row["mapping"],
        row["base_family_id"],
        row["method_id"],
    )
    _rehash(tampered)

    with pytest.raises(ContractError):
        validate_roster(tampered, phase="confirmation")


def test_formal_confirmation_validation_binds_both_locks_and_selected_method(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    selection_roster = _selection_roster(model_manifest, shortlist_lock)
    lock = _selection_lock(roster=selection_roster, shortlist_lock=shortlist_lock)
    roots = make_root_manifest(
        "confirmation",
        model_manifest["model_manifest_sha256"],
        selection_lock_sha256=lock["selection_lock_sha256"],
    )
    roster = build_confirmation_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
        selection_lock=lock,
    )
    assert (
        validate_roster(
            roster,
            phase="confirmation",
            shortlist_lock=shortlist_lock,
            selection_lock=lock,
        )
        == roster
    )

    substituted = deepcopy(roster)
    _replace_method(substituted, old=lock["selected_challenger_id"], new="beam_h6_b160")
    assert validate_roster(substituted, phase="confirmation") == substituted
    with pytest.raises(ContractError):
        validate_roster(
            substituted,
            phase="confirmation",
            shortlist_lock=shortlist_lock,
            selection_lock=lock,
        )


def test_confirmation_builder_rejects_shortlist_model_substitution(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    selection_roster = _selection_roster(model_manifest, shortlist_lock)
    lock = _selection_lock(roster=selection_roster, shortlist_lock=shortlist_lock)
    substituted_shortlist = deepcopy(shortlist_lock)
    substituted_shortlist["model_manifest_sha256"] = digest("substituted-model")
    substituted_shortlist["shortlist_lock_sha256"] = canonical_sha256(
        {
            key: value
            for key, value in substituted_shortlist.items()
            if key != "shortlist_lock_sha256"
        }
    )
    substituted_lock = deepcopy(lock)
    substituted_lock["shortlist_lock_sha256"] = substituted_shortlist["shortlist_lock_sha256"]
    substituted_lock["selection_lock_sha256"] = canonical_sha256(
        {key: value for key, value in substituted_lock.items() if key != "selection_lock_sha256"}
    )
    roots = make_root_manifest(
        "confirmation",
        model_manifest["model_manifest_sha256"],
        selection_lock_sha256=substituted_lock["selection_lock_sha256"],
    )
    with pytest.raises(ContractError):
        build_confirmation_roster(
            root_manifest=roots,
            model_manifest=model_manifest,
            shortlist_lock=substituted_shortlist,
            selection_lock=substituted_lock,
        )
