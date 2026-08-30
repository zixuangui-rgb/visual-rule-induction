from __future__ import annotations

import copy
from collections import Counter
from typing import Any

import pytest
from switchdoor_three_level.layouts import TRANSFORMS

from switchdoor_stage7.config import load_config, validate_config
from switchdoor_stage7.contracts import ContractError, canonical_sha256
from switchdoor_stage7.design import (
    audit_design,
    confirmation_schedule_manifest,
    training_job_manifest,
)
from switchdoor_stage7.population import (
    audit_confirmation_population,
    audit_population,
    confirmation_registry,
    evaluation_transforms,
    historical_exclusion_union,
    population_manifest,
    validate_historical_exclusion_union,
)


def test_preselection_audit_does_not_materialize_confirmation() -> None:
    population = audit_population()
    design = audit_design()
    assert population["status"] == "STAGE7_PRESELECTION_POPULATION_VALID"
    assert population["root_counts"] == {"training": 128, "development": 64}
    assert population["confirmation_generator_registered_but_not_run"] is True
    assert population["confirmation_topology_inspected"] is False
    assert population["candidate_topologies_filtered_or_ranked_by_model_score"] is False
    assert design["development_training_jobs"] == 12
    assert design["development_episode_rows"] == 6_144
    assert design["confirmation_expected_episode_rows_after_selection_lock"] == 1_152


def test_config_fails_closed_on_the_new_scientific_boundaries() -> None:
    config = load_config()

    tampered = copy.deepcopy(config)
    tampered["population"]["confirmation"]["generated_L2_canonical_orbits"] = 63
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["population"]["confirmation"][
        "candidate_topologies_filtered_or_ranked_by_model_score"
    ] = True
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["population"]["confirmation"][
        "selection_lock_digest_used_only_as_preregistered_rng_domain"
    ] = False
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["readouts"]["v_cost"]["input_allowlist"] = [
        "one_real_or_one_step_predicted_successor_vjepa_latent"
    ]
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["readouts"]["v_cost"]["sampler"]["cell_factor_values"][
        "successor_latent_source"
    ].remove("pcont_predicted")
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["training"]["job_rng_contract"] = "order_seed_controls_only_row_order"
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["episode_contract"]["action_cap"][
        "all_levels_attempted_even_if_an_earlier_level_hits_cap"
    ] = False
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["execution_integrity"]["aggregate_episode_rows_recomputed_not_trusted"] = False
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["development"]["selection_lock_binds"].remove("development_execution_audit_sha256")
    with pytest.raises(ContractError):
        validate_config(tampered)

    tampered = copy.deepcopy(config)
    tampered["stage6_bounded_diagnostic"]["count_definitions"]["short_cycle_count"] = (
        "after_RGB_is_in_the_two_most_recent_real_states"
    )
    with pytest.raises(ContractError):
        validate_config(tampered)


def test_confirmation_rejects_digest_shaped_but_incomplete_lock() -> None:
    with pytest.raises(ContractError):
        confirmation_registry({"selection_lock_sha256": "0" * 64})


def test_historical_exclusion_union_is_closed_and_complete() -> None:
    union = historical_exclusion_union()
    assert validate_historical_exclusion_union(union) == union
    assert union["canonical_orbit_counts_by_level"] == {"L2": 25, "L3": 676}
    assert union["named_source_orbit_counts_by_level"] == {
        "stage4b_prior_union_including_legacy_and_stage4": {"L2": 25, "L3": 355},
        "stage4b_fresh_confirmation": {"L2": 0, "L3": 256},
        "stage5_formal": {"L2": 0, "L3": 64},
        "stage5_bridge": {"L2": 0, "L3": 1},
        "stage6_formal_subset": {"L2": 16, "L3": 26},
    }
    tampered = copy.deepcopy(union)
    tampered["canonical_orbits_by_level"]["L2"].pop()
    with pytest.raises(ContractError, match="complete named historical union"):
        validate_historical_exclusion_union(tampered)


def test_confirmation_is_a_true_unseen_component_holdout(
    vcost_selection_lock: dict[str, Any],
) -> None:
    roots = confirmation_registry(vcost_selection_lock)
    assert len(roots) == 64
    assert [root.candidate_position for root in roots] == list(range(64))
    assert len({root.execution_pair_id for root in roots}) == 64
    assert len({root.levels[0].rows for root in roots}) == 64
    assert len({root.levels[1].rows for root in roots}) == 64

    union = historical_exclusion_union()["canonical_orbits_by_level"]
    historical_by_level = {
        level_id: {tuple(rows) for rows in union[level_id]} for level_id in ("L2", "L3")
    }
    for level_index, level_id in enumerate(("L2", "L3")):
        assert not (
            {root.levels[level_index].rows for root in roots} & historical_by_level[level_id]
        )

    transform_counts = {
        level_id: Counter(
            evaluation_transforms(
                root,
                split="confirmation",
                selection_lock=vcost_selection_lock,
            )[level_index]
            for root in roots
        )
        for level_index, level_id in enumerate(("L2", "L3"))
    }
    expected = Counter({transform: 8 for transform in TRANSFORMS})
    assert transform_counts == {"L2": expected, "L3": expected}

    audit = audit_confirmation_population(vcost_selection_lock)
    assert audit["all_historical_level_topology_orbit_overlap"] == {"L2": 0, "L3": 0}
    assert audit["confirmation_level_topology_orbit_counts"] == {"L2": 64, "L3": 64}
    assert audit["candidate_topologies_filtered_or_ranked_by_model_score"] is False
    assert audit["selection_lock_digest_used_only_as_preregistered_rng_domain"] is True
    assert audit["unseen_level_topology_holdout"] is True


def test_confirmation_identities_are_derived_only_after_the_exact_lock(
    vcost_selection_lock: dict[str, Any],
) -> None:
    alternate = copy.deepcopy(vcost_selection_lock)
    alternate["source_revision"] = "alternate-valid-lock-domain"
    alternate.pop("selection_lock_sha256")
    alternate["selection_lock_sha256"] = canonical_sha256(alternate)

    original = confirmation_registry(vcost_selection_lock)
    changed = confirmation_registry(alternate)
    assert [root.execution_pair_id for root in original] != [
        root.execution_pair_id for root in changed
    ]


def test_lock_bound_manifests_are_deterministic_and_dependency_complete(
    vcost_selection_lock: dict[str, Any],
) -> None:
    assert vcost_selection_lock["selected_arm_id"] == "p0__vcost__stateless"
    jobs = training_job_manifest(selection_lock=vcost_selection_lock)
    assert jobs["job_count"] == 6
    assert sum(job["component"] == "p_cont" for job in jobs["jobs"]) == 3
    assert sum(job["component"] == "v_cost" for job in jobs["jobs"]) == 3
    positions = {job["job_id"]: index for index, job in enumerate(jobs["jobs"])}
    for index, job in enumerate(jobs["jobs"]):
        assert all(positions[dependency] < index for dependency in job["depends_on_job_ids"])

    schedule = confirmation_schedule_manifest(vcost_selection_lock)
    assert schedule["block_count"] == 384
    assert schedule["episode_row_count"] == 1_152
    assert schedule == confirmation_schedule_manifest(vcost_selection_lock)
    manifest = population_manifest("confirmation", selection_lock=vcost_selection_lock)
    assert manifest["root_count"] == 64
    assert manifest["candidate_topologies_filtered_or_ranked_by_model_score"] is False
    assert manifest["selection_lock_digest_used_only_as_preregistered_rng_domain"] is True
    assert manifest["materialized_after_selection_lock"] is True
    assert manifest == population_manifest("confirmation", selection_lock=vcost_selection_lock)
    full_audit = audit_design(vcost_selection_lock)
    assert full_audit["confirmation_blocks"] == 384
    assert full_audit["confirmation_episode_rows"] == 1_152
