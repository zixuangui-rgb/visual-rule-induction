from __future__ import annotations

import copy
import hashlib
from collections import Counter

import pytest

from switchdoor_stage7b.config import ARM_ROWS, load_config, scientific_config_sha256
from switchdoor_stage7b.contracts import ContractError, canonical_json_bytes, canonical_sha256
from switchdoor_stage7b.design import (
    build_confirmation_roster,
    validate_confirmation_roster,
    validate_root_manifest,
)
from switchdoor_stage7b.locking import (
    build_model_roster_lock,
    build_stage7_checkpoint_registry,
    build_training_roster,
    build_upstream_binding,
    expected_model_stack_sha256,
    validate_model_roster_lock,
    validate_new_training_receipts,
    validate_stage7_checkpoint_registry,
)


def _rehash(value: dict, field: str) -> None:
    value.pop(field, None)
    value[field] = canonical_sha256(value)


def _stage7_receipt_sha256(value: dict) -> str:
    return hashlib.sha256(canonical_json_bytes(value) + b"\n").hexdigest()


def test_config_and_training_roster_are_frozen() -> None:
    config = load_config()
    roster = build_training_roster()
    assert len(scientific_config_sha256()) == 64
    assert config["population"]["confirmation"]["episode_rows"] == 8_448
    assert roster["job_count"] == 9
    assert len({row["order_seed"] for row in roster["jobs"]}) == 9
    assert {row["head_slot"] for row in roster["jobs"]} == {"s1", "s2", "s3"}


def test_upstream_binding_rebuilds_from_all_actual_stage7_sources(
    upstream_binding: dict,
    stage7_checkpoint_sources: dict,
) -> None:
    rebuilt = build_upstream_binding(**stage7_checkpoint_sources["result_sources"])
    assert rebuilt == upstream_binding
    assert rebuilt["stage7_artifact_digests"]["stage7_execution_source_receipt"] == (
        canonical_sha256(
            stage7_checkpoint_sources["result_sources"]["stage7_execution_source_receipt"]
        )
    )


@pytest.mark.parametrize(
    "target",
    ["config", "score", "result_state", "capsule", "execution_receipt"],
)
def test_upstream_binding_rejects_actual_stage7_result_evidence_mutation(
    target: str,
    stage7_checkpoint_sources: dict,
) -> None:
    sources = copy.deepcopy(stage7_checkpoint_sources["result_sources"])
    if target == "config":
        sources["stage7_scientific_config"]["fixture"] = "mutated"
    elif target == "score":
        sources["stage7_formal_score"]["fixture"] = "mutated"
    elif target == "result_state":
        sources["stage7_formal_score"]["result_state"] = "QUALIFIED_CONTINUOUS_JEPA_CONTROLLER"
    elif target == "capsule":
        sources["stage7_result_capsule"]["fixture"] = "mutated"
    else:
        sources["stage7_execution_source_receipt"]["fixture"] = "mutated"
    with pytest.raises(ContractError):
        build_upstream_binding(**sources)


def test_new_heads_must_share_base_auxiliary_producer(
    upstream_binding: dict,
    training_receipts: list[dict],
    stage7_checkpoint_sources: dict,
) -> None:
    altered = copy.deepcopy(training_receipts)
    altered[0]["aux_pcont_checkpoint_sha256"] = "f" * 64
    with pytest.raises(ContractError, match="auxiliary P-cont"):
        validate_new_training_receipts(
            altered,
            upstream_binding,
            stage7_checkpoint_registry=stage7_checkpoint_sources["registry"],
            stage7_scientific_freeze=stage7_checkpoint_sources["freeze"],
            stage7_selection_lock=stage7_checkpoint_sources["selection"],
        )


def test_new_head_full_stage7_receipt_binds_frozen_training_contract(
    upstream_binding: dict,
    training_receipts: list[dict],
    stage7_checkpoint_sources: dict,
) -> None:
    cases: list[tuple[dict, str]] = []

    changed_order = copy.deepcopy(training_receipts)
    changed_order[0]["stage7_training_receipt"]["job"]["order_seed"] += 1
    cases.append((changed_order, "order-seed job"))

    changed_optimizer = copy.deepcopy(training_receipts)
    changed_optimizer[0]["stage7_training_receipt"]["optimizer_contract_sha256"] = "f" * 64
    cases.append((changed_optimizer, "training contract"))

    changed_budget = copy.deepcopy(training_receipts)
    changed_budget[0]["stage7_training_receipt"]["optimizer_updates_expected_observed"] = [
        99,
        99,
    ]
    cases.append((changed_budget, "training contract"))

    changed_content = copy.deepcopy(training_receipts)
    changed_content[0]["stage7_training_receipt"]["training_materialization_receipt"][
        "row_content_manifest_sha256"
    ] = "f" * 64
    cases.append((changed_content, "materialized training content"))

    changed_warm_start = copy.deepcopy(training_receipts)
    changed_warm_start[0]["stage7_training_receipt"]["initial_model_state_receipt"][
        "warm_start_contract"
    ] = "different-warm-start"
    cases.append((changed_warm_start, "strict warm start"))

    changed_architecture = copy.deepcopy(training_receipts)
    changed_architecture[0]["stage7_training_receipt"]["final_checkpoint_binding_receipt"][
        "model_state_schema_sha256"
    ] = "f" * 64
    cases.append((changed_architecture, "model architecture"))

    changed_dependency = copy.deepcopy(training_receipts)
    dependency_map = changed_dependency[0]["stage7_training_receipt"][
        "dependency_training_receipt_sha256_by_job_id"
    ]
    dependency_map[next(iter(dependency_map))] = "f" * 64
    cases.append((changed_dependency, "auxiliary P-cont receipt"))

    for altered, message in cases:
        with pytest.raises(ContractError, match=message):
            validate_new_training_receipts(
                altered,
                upstream_binding,
                stage7_checkpoint_registry=stage7_checkpoint_sources["registry"],
                stage7_scientific_freeze=stage7_checkpoint_sources["freeze"],
                stage7_selection_lock=stage7_checkpoint_sources["selection"],
            )


def test_model_lock_rejects_seed_selection(
    upstream_binding: dict,
    training_receipts: list[dict],
    stage7_checkpoint_sources: dict,
) -> None:
    with pytest.raises(ContractError, match="exactly nine"):
        build_model_roster_lock(
            upstream=upstream_binding,
            new_training_receipts=training_receipts[:-1],
            **stage7_checkpoint_sources["result_sources"],
        )


def test_model_lock_rejects_user_supplied_source_revision(
    upstream_binding: dict,
    training_receipts: list[dict],
    stage7_checkpoint_sources: dict,
) -> None:
    with pytest.raises(ContractError, match="derived from the current core source manifest"):
        build_model_roster_lock(
            upstream=upstream_binding,
            new_training_receipts=training_receipts,
            source_revision="deadbeef",
            **stage7_checkpoint_sources["result_sources"],
        )


def test_stage7_checkpoint_registry_builder_round_trips_validated_sources(
    stage7_checkpoint_sources: dict,
) -> None:
    registry = build_stage7_checkpoint_registry(
        stage7_scientific_freeze=stage7_checkpoint_sources["freeze"],
        stage7_selection_lock=stage7_checkpoint_sources["selection"],
        confirmation_training_receipts=stage7_checkpoint_sources["registry"][
            "confirmation_training_receipts"
        ],
    )
    assert registry == stage7_checkpoint_sources["registry"]
    assert (
        validate_stage7_checkpoint_registry(
            registry,
            stage7_scientific_freeze=stage7_checkpoint_sources["freeze"],
            stage7_selection_lock=stage7_checkpoint_sources["selection"],
        )
        == registry
    )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("s0_vcost_checkpoint_sha256", "f" * 64),
        ("predictor_residual_scale", 1.75),
    ],
)
def test_model_lock_rejects_upstream_base_projection_mutation(
    field: str,
    replacement: object,
    upstream_binding: dict,
    training_receipts: list[dict],
    stage7_checkpoint_sources: dict,
) -> None:
    altered = copy.deepcopy(upstream_binding)
    altered["base_families"][0][field] = replacement
    with pytest.raises(ContractError, match="actual Stage 7 result artifacts"):
        build_model_roster_lock(
            upstream=altered,
            new_training_receipts=training_receipts,
            **stage7_checkpoint_sources["result_sources"],
        )


def test_stage7_checkpoint_registry_rejects_checkpoint_mutation(
    stage7_checkpoint_sources: dict,
) -> None:
    altered = copy.deepcopy(stage7_checkpoint_sources["registry"])
    selected = next(
        row
        for row in altered["confirmation_checkpoint_stack_manifest"]["rows"]
        if row["arm_id"] == "selected_true_rule"
    )
    selected["stack"]["readout"]["checkpoint_sha256"] = "f" * 64
    with pytest.raises(ContractError, match="does not derive"):
        validate_stage7_checkpoint_registry(
            altered,
            stage7_scientific_freeze=stage7_checkpoint_sources["freeze"],
            stage7_selection_lock=stage7_checkpoint_sources["selection"],
        )


def test_model_lock_rejects_registry_digest_substitution(
    upstream_binding: dict,
    training_receipts: list[dict],
    stage7_checkpoint_sources: dict,
) -> None:
    altered = copy.deepcopy(upstream_binding)
    altered["stage7_artifact_digests"]["stage7_checkpoint_registry"] = "f" * 64
    with pytest.raises(ContractError, match="actual Stage 7 result artifacts"):
        build_model_roster_lock(
            upstream=altered,
            new_training_receipts=training_receipts,
            **stage7_checkpoint_sources["result_sources"],
        )


def test_asymmetric_roster_closes_exactly(
    root_manifest: dict, exclusion_union: dict, model_lock: dict
) -> None:
    roster = build_confirmation_roster(
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )
    validate_confirmation_roster(roster, root_manifest=root_manifest, model_roster_lock=model_lock)
    assert roster["root_count"] == 128
    assert roster["block_count"] == 768
    assert roster["episode_row_count"] == 8_448
    assert Counter(row["arm_id"] for row in roster["rows"]) == Counter(ARM_ROWS)
    assert Counter(Counter(row["block_id"] for row in roster["rows"]).values()) == {11: 768}
    assert Counter(Counter(row["root_id"] for row in roster["rows"]).values()) == {66: 128}


def test_stage7_confirmation_orbit_must_be_excluded(
    root_manifest: dict, exclusion_union: dict, model_lock: dict
) -> None:
    altered = copy.deepcopy(root_manifest)
    altered["roots"][0]["l2_canonical_orbit_id"] = exclusion_union["l2_canonical_orbit_ids"][-1]
    with pytest.raises(ContractError, match="historical exclusion"):
        validate_root_manifest(
            altered, exclusion_union=exclusion_union, model_roster_lock=model_lock
        )


def test_roots_cannot_exist_before_model_lock(
    root_manifest: dict, exclusion_union: dict, model_lock: dict
) -> None:
    altered = copy.deepcopy(root_manifest)
    altered["materialized_after_model_roster_lock"] = False
    with pytest.raises(ContractError, match="after the registered model lock"):
        validate_root_manifest(
            altered, exclusion_union=exclusion_union, model_roster_lock=model_lock
        )


@pytest.mark.parametrize(
    "field",
    ["checkpoint_sha256", "model_state_sha256", "stage7_training_execution_receipt_sha256"],
)
def test_nine_new_training_outputs_must_be_distinct(
    field: str,
    upstream_binding: dict,
    training_receipts: list[dict],
    stage7_checkpoint_sources: dict,
) -> None:
    altered = copy.deepcopy(training_receipts)
    altered[-1][field] = altered[0][field]
    nested = altered[-1]["stage7_training_receipt"]
    if field == "checkpoint_sha256":
        nested["final_checkpoint_sha256"] = altered[0][field]
    elif field == "model_state_sha256":
        nested["final_model_state_sha256"] = altered[0][field]
    else:
        nested["training_execution_receipt"]["receipt_sha256"] = altered[0][field]
    altered[-1]["stage7_training_receipt_sha256"] = _stage7_receipt_sha256(nested)
    with pytest.raises(ContractError, match="distinct"):
        validate_new_training_receipts(
            altered,
            upstream_binding,
            stage7_checkpoint_registry=stage7_checkpoint_sources["registry"],
            stage7_scientific_freeze=stage7_checkpoint_sources["freeze"],
            stage7_selection_lock=stage7_checkpoint_sources["selection"],
        )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("p0_checkpoint_sha256", "not-a-sha"),
        ("stage7_lineage_id", "wrong-lineage"),
        ("predictor_residual_scale", 0.0),
    ],
)
def test_rehashed_model_lock_rejects_invalid_base_identity(
    field: str, replacement: object, model_lock: dict
) -> None:
    altered = copy.deepcopy(model_lock)
    altered["base_families"][0][field] = replacement
    _rehash(altered, "model_roster_lock_sha256")
    with pytest.raises(ContractError):
        validate_model_roster_lock(altered)


def test_model_lock_rejects_rehashed_source_or_duplicate_four_head_output(
    model_lock: dict,
) -> None:
    altered = copy.deepcopy(model_lock)
    altered["base_families"][0]["vcost_source_by_slot"]["s1"] = "selected_after_eval"
    _rehash(altered, "model_roster_lock_sha256")
    with pytest.raises(ContractError, match="source roster"):
        validate_model_roster_lock(altered)

    duplicated = copy.deepcopy(model_lock)
    states = duplicated["base_families"][0]["vcost_model_state_sha256_by_slot"]
    states["s3"] = states["s0"]
    _rehash(duplicated, "model_roster_lock_sha256")
    with pytest.raises(ContractError, match="distinct"):
        validate_model_roster_lock(duplicated)


def test_model_lock_and_upstream_require_exact_shared_encoder_schema(
    upstream_binding: dict,
    training_receipts: list[dict],
    model_lock: dict,
    stage7_checkpoint_sources: dict,
) -> None:
    changed_encoder = copy.deepcopy(upstream_binding)
    changed_encoder["base_families"][1]["vjepa_encoder_checkpoint_sha256"] = "e" * 64
    with pytest.raises(ContractError, match="same frozen V-JEPA"):
        build_model_roster_lock(
            upstream=changed_encoder,
            new_training_receipts=training_receipts,
            **stage7_checkpoint_sources["result_sources"],
        )

    top_extra = copy.deepcopy(model_lock)
    top_extra["unregistered"] = True
    _rehash(top_extra, "model_roster_lock_sha256")
    with pytest.raises(ContractError, match="fields"):
        validate_model_roster_lock(top_extra)

    family_extra = copy.deepcopy(model_lock)
    family_extra["base_families"][0]["unregistered"] = True
    _rehash(family_extra, "model_roster_lock_sha256")
    with pytest.raises(ContractError, match="fields"):
        validate_model_roster_lock(family_extra)


def test_expected_model_stack_binds_encoder_p0_residual_and_ordered_heads(
    model_lock: dict,
) -> None:
    single = expected_model_stack_sha256(model_lock, "c0", "s0", "single")
    mean4 = expected_model_stack_sha256(model_lock, "c0", "mean4", "mean4")
    assert single != mean4

    altered = copy.deepcopy(model_lock)
    family = altered["base_families"][0]
    family["predictor_residual_scale"] = 1.25
    (
        family["vcost_checkpoint_sha256_by_slot"]["s0"],
        family["vcost_checkpoint_sha256_by_slot"]["s1"],
    ) = (
        family["vcost_checkpoint_sha256_by_slot"]["s1"],
        family["vcost_checkpoint_sha256_by_slot"]["s0"],
    )
    _rehash(altered, "model_roster_lock_sha256")
    assert expected_model_stack_sha256(altered, "c0", "mean4", "mean4") != mean4
    with pytest.raises(ContractError, match="inconsistent"):
        expected_model_stack_sha256(model_lock, "c0", "s0", "mean4")


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("root_generation_seed", 2026090302),
        ("generator_contract_sha256", "f" * 64),
        ("generation_receipt_sha256", "not-a-sha"),
        ("first_final_generation", False),
    ],
)
def test_root_manifest_rejects_generation_contract_drift(
    field: str,
    replacement: object,
    root_manifest: dict,
    exclusion_union: dict,
    model_lock: dict,
) -> None:
    altered = copy.deepcopy(root_manifest)
    altered[field] = replacement
    with pytest.raises(ContractError):
        validate_root_manifest(
            altered, exclusion_union=exclusion_union, model_roster_lock=model_lock
        )


def test_rehashed_roster_rejects_rule_and_deterministic_order_drift(
    root_manifest: dict, exclusion_union: dict, model_lock: dict
) -> None:
    roster = build_confirmation_roster(
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )
    altered = copy.deepcopy(roster)
    wrong = next(row for row in altered["rows"] if row["arm_id"] == "mean4_d2_wrong")
    wrong["typed_rule_condition"] = "true"
    _rehash(altered, "confirmation_roster_sha256")
    with pytest.raises(ContractError, match="deterministic eleven-row block"):
        validate_confirmation_roster(altered)

    reordered = copy.deepcopy(roster)
    block = reordered["rows"][:11]
    block[0]["order_within_block"], block[1]["order_within_block"] = (
        block[1]["order_within_block"],
        block[0]["order_within_block"],
    )
    _rehash(reordered, "confirmation_roster_sha256")
    with pytest.raises(ContractError, match="deterministic eleven-row block"):
        validate_confirmation_roster(reordered)


def test_rehashed_roster_and_root_manifest_require_exact_schemas(
    root_manifest: dict, exclusion_union: dict, model_lock: dict
) -> None:
    roster = build_confirmation_roster(
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )
    altered = copy.deepcopy(roster)
    altered["rows"][0]["unregistered"] = True
    _rehash(altered, "confirmation_roster_sha256")
    with pytest.raises(ContractError, match="fields"):
        validate_confirmation_roster(altered)

    altered_manifest = copy.deepcopy(root_manifest)
    altered_manifest["unregistered"] = True
    with pytest.raises(ContractError, match="fields"):
        validate_root_manifest(
            altered_manifest,
            exclusion_union=exclusion_union,
            model_roster_lock=model_lock,
        )


def test_roster_stack_and_root_bindings_reject_rehashed_substitution(
    root_manifest: dict, exclusion_union: dict, model_lock: dict
) -> None:
    roster = build_confirmation_roster(
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )
    stack_substitution = copy.deepcopy(roster)
    for row in stack_substitution["rows"]:
        if (
            row["base_family_id"] == "c0"
            and row["head_or_ensemble_id"] == "s0"
            and row["readout_aggregation"] == "single"
        ):
            row["execution_stack_sha256"] = "f" * 64
    _rehash(stack_substitution, "confirmation_roster_sha256")
    with pytest.raises(ContractError, match="bound model lock"):
        validate_confirmation_roster(stack_substitution, model_roster_lock=model_lock)

    changed_manifest = copy.deepcopy(root_manifest)
    changed_manifest["roots"][0]["root_id"] = "substituted_root"
    root_substitution = copy.deepcopy(roster)
    root_substitution["root_manifest_sha256"] = canonical_sha256(changed_manifest)
    _rehash(root_substitution, "confirmation_roster_sha256")
    with pytest.raises(ContractError, match="roots differ"):
        validate_confirmation_roster(
            root_substitution,
            root_manifest=changed_manifest,
            model_roster_lock=model_lock,
        )


def test_roster_tampering_is_detected(
    root_manifest: dict, exclusion_union: dict, model_lock: dict
) -> None:
    roster = build_confirmation_roster(
        root_manifest=root_manifest,
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )
    altered = copy.deepcopy(roster)
    altered["rows"].pop()
    with pytest.raises(ContractError, match="digest"):
        validate_confirmation_roster(altered)


def _replace_nested(value: dict, path: tuple[str | int, ...], replacement: object) -> None:
    cursor: object = value
    for key in path[:-1]:
        cursor = cursor[key]  # type: ignore[index]
    cursor[path[-1]] = replacement  # type: ignore[index]


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        (("research_question",), "a different question"),
        (("upstream", "runtime_bound_artifacts"), []),
        (("fixed_components", "vjepa_encoder_updates"), 1),
        (("training", "vcost_contract"), "different training"),
        (("training", "base_families", 0, "head_slots", 1, "order_seed"), 999),
        (("population", "confirmation", "root_generation_seed"), 999),
        (("population", "arms", 4, "typed_rule"), "true"),
        (("factors", "readout_aggregation", "best_seed_selection"), True),
        (("factors", "planning_horizon", "beam_pruning"), True),
        (("episode_contract", "model_output_failures_remain_in_denominator"), False),
        (("diagnostics", "used_for_control"), True),
        (("statistics", "primary_contrast"), "post_hoc_contrast"),
        (
            ("qualification", "distributed_success_min_distinct_roots_per_base_mapping"),
            1,
        ),
        (("result_states", "precedence"), []),
        (("result_states", "factor_attribution_null_when_primary_not_confirmed"), False),
        (
            (
                "server_capsule",
                "raw_roots_rgb_actions_latents_checkpoints_or_trajectories_allowed",
            ),
            True,
        ),
    ],
)
def test_conclusion_bearing_config_fields_are_exact(
    path: tuple[str | int, ...], replacement: object
) -> None:
    from switchdoor_stage7b.config import validate_config

    altered = copy.deepcopy(load_config())
    _replace_nested(altered, path, replacement)
    with pytest.raises(ContractError):
        validate_config(altered)


@pytest.mark.parametrize(
    "replacement",
    [
        {},
        {**load_config()["execution_integrity"], "unregistered_check": True},
        {**load_config()["execution_integrity"], "all_8448_rows_required": False},
    ],
)
def test_execution_integrity_requires_exact_enabled_roster(replacement: dict) -> None:
    from switchdoor_stage7b.config import validate_config

    altered = copy.deepcopy(load_config())
    altered["execution_integrity"] = replacement
    with pytest.raises(ContractError, match="execution integrity"):
        validate_config(altered)


def test_top_level_config_schema_is_exact() -> None:
    from switchdoor_stage7b.config import validate_config

    altered = copy.deepcopy(load_config())
    altered["unregistered_section"] = {}
    with pytest.raises(ContractError, match="top-level"):
        validate_config(altered)
