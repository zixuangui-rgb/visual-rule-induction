from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
import torch

from switchdoor_r1.adapter import (
    AdapterContractError,
    build_adapter,
    condition_history_context,
)
from switchdoor_r1.config import (
    ADAPTER_SEEDS,
    CONTEXT_IDS,
    PREDICTOR_LINEAGES,
    SPLITS,
    load_config,
    scientific_config_sha256,
    validate_config,
)
from switchdoor_r1.contracts import ContractError, sha256_file
from switchdoor_r1.data import (
    development_reserved_root_manifests,
    generate_context_bundle,
    generate_development_root_manifests,
    generate_root_manifest,
    training_structure_from_bundles,
    validate_confirmation_unlock_receipt,
    verify_context_bundle,
    verify_root_manifest,
)
from switchdoor_r1.evaluation import (
    FLIP_CONDITIONS,
    EvaluationContractError,
    _apply_algorithmic_failure_state,
    _effect_string,
    _flip_panel_raw_rows,
    _prediction_for_training_outcome,
    _reduce_flip_panel_rows,
    _technical_point_summary,
    _validate_saved_jsonl_denominator,
    decision_handoff,
    freeze_analysis,
    load_analysis_freeze,
    validate_confirmation_generation_binding,
)
from switchdoor_r1.features import FeatureContractError, cache_split_features
from switchdoor_r1.losses import compute_r1_loss
from switchdoor_r1.rule_api import (
    RULE_IDS,
    canonical_round_trip,
    encode_optional_rule,
    encode_rule,
    flip_rule,
)
from switchdoor_r1.schedules import (
    ScheduleContractError,
    build_shuffled_rule_schedule,
    rule_codes_for_arm,
    validate_shuffled_rule_schedule,
)
from switchdoor_r1.splits import load_prior_orbit_commitments
from switchdoor_r1.training import ALGORITHMIC_TRAINING_FAILURE

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("data", "splits", "train", "root_count"), 4095, "registered train split"),
        (
            ("data", "development_smoke", "base_seed"),
            2026082992,
            "development smoke reservation",
        ),
        (("data", "strata", "palette_slot_values"), ["amber", "cyan"], "red/blue"),
        (("adapter", "parameter_count"), 4385, "context-native adapter"),
        (("evaluation", "null_exactness"), "tolerance", "null exactness"),
        (("evaluation", "neutral_tau", "fraction"), 0.1, "neutral tau"),
        (
            ("training", "algorithmic_failure", "fixed_denominator_score"),
            1.0,
            "algorithmic training failure",
        ),
    ],
)
def test_registered_config_mutations_fail_closed(
    path: tuple[str, ...], value: object, message: str
) -> None:
    config = copy.deepcopy(load_config())
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ContractError, match=message):
        validate_config(config)


def test_symbolic_small_root_panel_preserves_registered_red_blue_semantics() -> None:
    config = load_config()
    roots = generate_root_manifest(config, split="validation", limit=32)
    verified = verify_root_manifest(roots, config=config, split="validation", formal_count=False)
    assert verified["roots"] == 32
    assert {tuple(root["world"]["palette_by_slot"]) for root in roots} == {
        ("red", "blue"),
        ("blue", "red"),
    }

    for root in roots:
        bundle = generate_context_bundle(root)
        audit = verify_context_bundle(bundle, root=root)
        assert audit["rows"] == 32
        assert audit["strict_pair_counts"] == {"mapping": 4, "response": 4}
        assert all(row["rule_code"] == list(encode_rule(row["rule_id"])) for row in bundle)

    structure = training_structure_from_bundles(
        [row for root in roots[:2] for row in generate_context_bundle(root)]
    )
    assert len(structure["rows"]) == 64
    assert len(structure["counterfactual_pairs"]) == 16
    assert len(structure["neutral_pairs"]) == 32
    assert sum(structure["neutral_mask"]) == 32


def test_development_smoke_is_deterministic_complete_and_disjoint_from_formal() -> None:
    config = load_config()
    reserved = development_reserved_root_manifests(config)
    formal_used_orbits: set[str] = set()
    formal = {
        split: generate_root_manifest(
            config,
            split=split,
            used_orbits=formal_used_orbits,
        )
        for split in SPLITS
    }

    first = generate_development_root_manifests(
        config,
        roots_per_split=2,
        formal_manifests=formal,
    )
    second = generate_development_root_manifests(
        config,
        roots_per_split=2,
        formal_manifests=formal,
    )
    assert first == second

    for split in SPLITS:
        assert len(first[split]) == 2
        for root in first[split]:
            rows = generate_context_bundle(root)
            assert len(rows) == 8 * 4
            assert {(row["context_id"], row["rule_id"]) for row in rows} == {
                (context_id, rule_id) for context_id in CONTEXT_IDS for rule_id in RULE_IDS
            }

    for identity in ("root_id", "world_id", "orbit_id"):
        formal_identities = {str(row[identity]) for rows in formal.values() for row in rows}
        development_identities = {str(row[identity]) for rows in first.values() for row in rows}
        assert formal_identities.isdisjoint(development_identities)
        reserved_identities = {str(row[identity]) for rows in reserved.values() for row in rows}
        assert formal_identities.isdisjoint(reserved_identities)

    # A runtime predecessor rejection can move the formal acceptance sequence.
    # The complete reserved bank must remain excluded after that shift.
    rejected_first_orbit = str(formal["train"][0]["orbit_id"])
    shifted = generate_root_manifest(
        config,
        split="train",
        prior_orbits={rejected_first_orbit},
        limit=32,
    )
    assert shifted[0]["orbit_id"] != rejected_first_orbit
    reserved_orbits = {str(row["orbit_id"]) for rows in reserved.values() for row in rows}
    assert reserved_orbits.isdisjoint(str(row["orbit_id"]) for row in shifted)
    assert all(
        row["generation_receipt"]["freshness_rejection_keys"]
        == ["current_r1_orbit", "explicit_prior_orbit", "reserved_development_orbit"]
        for row in shifted
    )

    forged_formal = copy.deepcopy(reserved["train"][:1])
    forged_formal[0]["generation_receipt"] = {
        "generation_namespace": "formal",
        "generation_seed": config["data"]["splits"]["train"]["generation_seed"],
        "attempts_for_root": 1,
        "selection_uses_model_score": False,
        "freshness_rejection_keys": [
            "current_r1_orbit",
            "explicit_prior_orbit",
            "reserved_development_orbit",
        ],
    }
    with pytest.raises(ContractError, match="reserved development orbit bank"):
        verify_root_manifest(
            forged_formal,
            config=config,
            split="train",
            formal_count=False,
        )
    with pytest.raises(TypeError, match="unexpected keyword"):
        generate_root_manifest(  # type: ignore[call-arg]
            config,
            split="train",
            limit=1,
            _exclude_reserved_development=False,
        )
    with pytest.raises(TypeError, match="unexpected keyword"):
        verify_root_manifest(  # type: ignore[call-arg]
            forged_formal,
            config=config,
            split="train",
            formal_count=False,
            require_reserved_development_exclusion=False,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("true_effect", {"forged": "gold"}),
        ("target_state", {"agent": [0, 0], "doors_open": [False, False]}),
        ("mapping_flip_rule_id", "C0"),
        ("mapping_pair_id", "forged-pair"),
        ("actual_history_events", []),
    ],
)
def test_context_gold_is_recomputed_from_the_registered_root(field: str, value: object) -> None:
    config = load_config()
    root = generate_root_manifest(config, split="validation", limit=1)[0]
    rows = generate_context_bundle(root)
    rows[0][field] = value
    with pytest.raises(ContractError, match="root-derived gold"):
        verify_context_bundle(rows, root=root)


def test_confirmation_features_must_match_the_token_that_exposed_them() -> None:
    validate_confirmation_generation_binding(
        {"confirmation_unlock_receipt_sha256": "a" * 64},
        {"receipt_sha256": "a" * 64},
    )
    with pytest.raises(EvaluationContractError, match="another unlock"):
        validate_confirmation_generation_binding(
            {"confirmation_unlock_receipt_sha256": "0" * 64},
            {"receipt_sha256": "1" * 64},
        )


def test_confirmation_unlock_cannot_be_forged_with_bare_hex_digests() -> None:
    config = load_config()
    forged = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "all_registered_training_outcomes_frozen": True,
        "analysis_code_frozen": True,
        "confirmation_unlocked": True,
        "checkpoint_registry_sha256": "0" * 64,
        "neutral_tau_receipt_sha256": "1" * 64,
        "analysis_freeze_sha256": "2" * 64,
        "validation_report_sha256": "3" * 64,
    }
    with pytest.raises(ContractError, match="artifact path registry"):
        validate_confirmation_unlock_receipt(forged, config=config)


def test_prior_orbit_commitments_require_sha256_semantic_identities(tmp_path: Path) -> None:
    manifest = tmp_path / "prior.json"
    manifest.write_text('["ordinary-layout-id"]', encoding="utf-8")
    with pytest.raises(ContractError, match="64-character SHA-256"):
        load_prior_orbit_commitments(
            {
                "prior_overlap_declaration": "manifests_complete",
                "prior_orbit_manifests": [str(manifest)],
            }
        )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("generation_seed", 999999),
        ("attempts_for_root", 0),
        ("selection_uses_model_score", True),
    ),
)
def test_root_generation_receipt_mutations_fail_closed(field: str, value: object) -> None:
    config = load_config()
    roots = generate_root_manifest(config, split="validation", limit=1)
    mutated = copy.deepcopy(roots)
    mutated[0]["generation_receipt"][field] = value
    with pytest.raises(ContractError, match="model-score selection"):
        verify_root_manifest(
            mutated,
            config=config,
            split="validation",
            formal_count=False,
        )


def test_root_identity_mutation_fails_closed() -> None:
    config = load_config()
    roots = generate_root_manifest(config, split="validation", limit=1)
    mutated = copy.deepcopy(roots)
    mutated[0]["root_id"] = "hand-picked-root"
    with pytest.raises(ContractError, match="model-score selection"):
        verify_root_manifest(
            mutated,
            config=config,
            split="validation",
            formal_count=False,
        )


def test_registered_flip_panel_has_a_fixed_explicit_forward_grid() -> None:
    config = load_config()
    root = generate_root_manifest(config, split="validation", limit=1)[0]
    rows = generate_context_bundle(root)
    target = torch.zeros((32, 49, 768), dtype=torch.float32)
    prediction = {"status": "ok", "next_latent": target, "normalized_delta": target}
    by_key = {(str(row["context_id"]), str(row["rule_id"])): row for row in rows}
    raw: list[dict[str, object]] = []
    for lineage in PREDICTOR_LINEAGES:
        for seed in ADAPTER_SEEDS:
            for condition, field in FLIP_CONDITIONS.items():
                decoded = [
                    {
                        "status": "ok",
                        "effect": _effect_string(
                            by_key[(str(row["context_id"]), str(row[field]))]["true_effect"]
                        ),
                    }
                    for row in rows
                ]
                raw.extend(
                    _flip_panel_raw_rows(
                        rows=rows,
                        lineage=str(lineage),
                        adapter_seed=seed,
                        condition=condition,
                        prediction=prediction,
                        decoded=decoded,
                        target=target,
                    )
                )
    reduced = _reduce_flip_panel_rows(
        raw,
        root_id=str(root["root_id"]),
        stratum_id=str(root["stratum_id"]),
        symbolic_row_ids=[str(row["row_id"]) for row in rows],
    )
    assert reduced["flip_both_flip_model_success"] == 1.0
    with pytest.raises(EvaluationContractError, match="fixed denominator"):
        _reduce_flip_panel_rows(
            raw[:-1],
            root_id=str(root["root_id"]),
            stratum_id=str(root["stratum_id"]),
            symbolic_row_ids=[str(row["row_id"]) for row in rows],
        )


def test_this_revision_can_never_use_external_rows_to_permit_reader_integration() -> None:
    config = load_config()
    decision = decision_handoff(
        {"qualified": True, "status": "dynamics_adapter_qualified"},
        {"qualified": True, "status": "pass"},
        {"qualified": True, "status": "forged_pass"},
        next_step_mapping=config["next_step_mapping"],
    )
    assert decision["functional_projection_qualified"] is False
    assert decision["reader_integration_permitted"] is False


@pytest.mark.parametrize(
    "status",
    [
        "invalid",
        "algorithmic_training_failure",
        "negative_control_non_equivalence",
        "no_reliable_rule_signal",
        "rule_signal_present_but_not_qualified",
    ],
)
def test_decision_handoff_uses_the_registered_failure_specific_action(status: str) -> None:
    config = load_config()
    decision = decision_handoff(
        {"qualified": False, "status": status},
        {"qualified": False, "status": "not_reached"},
        {"qualified": False, "status": "indeterminate_no_registered_narrow_planner"},
        next_step_mapping=config["next_step_mapping"],
    )
    assert decision["next_action"] == config["next_step_mapping"][status]


def test_technical_repeat_summary_reports_points_without_inflating_n() -> None:
    rows = []
    for index in range(32):
        row = {
            "root_id": f"root-{index:02d}",
            "stratum_id": f"stratum-{index:02d}",
        }
        for factor in ("mapping", "response"):
            row[f"S_{factor}_correct"] = 0.9
            row[f"S_{factor}_rule_blind_capacity"] = 0.5
            row[f"S_{factor}_shuffled_rule_train"] = 0.5
            row[f"S_{factor}_null_rule"] = 0.4
            row[f"S_{factor}_actual_history_context"] = 1.0
        rows.append(row)
    summary = _technical_point_summary(rows)
    assert summary["root_count"] == 32
    points = summary["point_estimates"]
    assert points["delta_S_mapping_correct_minus_rule_blind_capacity"] == pytest.approx(0.4)
    assert points["history_headroom_response"] == pytest.approx(0.6)


def test_failed_training_outcome_never_calls_partial_adapter() -> None:
    prediction = _prediction_for_training_outcome(
        checkpoint=type(
            "FailedCheckpoint",
            (),
            {"receipt": {"status": ALGORITHMIC_TRAINING_FAILURE}},
        )(),
        predictor=None,
        h_null=torch.zeros(1, 128),
        current=torch.zeros(1, 49, 768),
        action=torch.zeros(1, dtype=torch.long),
        rule_code=torch.zeros(1, 4),
        residual_scale=1.0,
        allow_blind_code=False,
    )
    assert prediction == {
        "status": "model_failure",
        "normalized_delta": None,
        "next_latent": None,
    }


def test_algorithmic_failure_has_priority_but_preserves_score_diagnostics() -> None:
    dynamics, effect = _apply_algorithmic_failure_state(
        {"status": "negative_control_non_equivalence", "qualified": False},
        {"status": "pass", "qualified": True},
        failure_run_ids=("run-b", "run-a"),
    )
    assert dynamics["status"] == "algorithmic_training_failure"
    assert dynamics["score_based_status"] == "negative_control_non_equivalence"
    assert dynamics["algorithmic_failure_run_ids"] == ["run-a", "run-b"]
    assert effect["status"] == "indeterminate_algorithmic_training_failure"
    assert effect["score_based_status"] == "pass"
    assert effect["qualified"] is False


def test_confirmation_feature_cache_cannot_be_overwritten(tmp_path: Path) -> None:
    with pytest.raises(FeatureContractError, match="cannot be overwritten"):
        cache_split_features(
            split="confirmation",
            runtime_sources=None,
            renderer=None,
            encoder=None,
            renderer_identity={},
            encoder_identity={},
            base=tmp_path,
            overwrite=True,
        )


def test_validation_unlock_counts_saved_jsonl_instead_of_trusting_receipt(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "rows.jsonl"
    artifact.write_text('{"root_id":"r0"}\n', encoding="utf-8")
    receipt = {
        "path": str(artifact),
        "rows": 2,
        "sha256": sha256_file(artifact),
    }
    with pytest.raises(EvaluationContractError, match="fixed denominator"):
        _validate_saved_jsonl_denominator(
            receipt,
            expected_root_ids={"r0", "r1"},
            expected_rows_per_root=1,
            label="strict",
        )


def test_rule_api_and_frozen_shuffled_control_have_no_semantic_escape_hatch() -> None:
    for rule_id in RULE_IDS:
        assert canonical_round_trip(rule_id)
        assert sum(encode_rule(rule_id)[:2]) == sum(encode_rule(rule_id)[2:]) == 1.0
        assert flip_rule(flip_rule(rule_id, "mapping"), "mapping").rule_id == rule_id
    assert encode_optional_rule(None) == ((0.0, 0.0, 0.0, 0.0), False)

    root_ids = tuple(f"root-{index:04d}" for index in range(4096))
    root_to_stratum = {
        root_id: f"stratum-{index % 32:02d}" for index, root_id in enumerate(root_ids)
    }
    schedule = build_shuffled_rule_schedule(root_ids, root_to_stratum=root_to_stratum)
    validate_shuffled_rule_schedule(
        schedule,
        root_ids=root_ids,
        root_to_stratum=root_to_stratum,
    )
    assert all(value == 0.0 for value in schedule.conditional_mutual_information_nats.values())

    gold = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    selected_roots = root_ids[:4]
    correct = rule_codes_for_arm(gold, selected_roots, arm="correct")
    blind = rule_codes_for_arm(gold, selected_roots, arm="rule_blind_capacity")
    shuffled = rule_codes_for_arm(
        gold,
        selected_roots,
        arm="shuffled_rule_train",
        shuffled=schedule,
    )
    assert torch.equal(correct, torch.tensor([encode_rule(rule) for rule in RULE_IDS]))
    assert torch.all(blind == torch.tensor([0.5, -0.5, 0.5, -0.5]))
    assert shuffled.shape == correct.shape

    with pytest.raises(ScheduleContractError, match="registered seed"):
        build_shuffled_rule_schedule(
            root_ids,
            root_to_stratum=root_to_stratum,
            seed=2026082092,
        )

    tampered = copy.deepcopy(schedule)
    object.__setattr__(tampered, "root_to_shift", {**schedule.root_to_shift, root_ids[0]: 9})
    with pytest.raises(ScheduleContractError, match="shift is invalid"):
        validate_shuffled_rule_schedule(
            tampered,
            root_ids=root_ids,
            root_to_stratum=root_to_stratum,
        )


def test_adapter_bypasses_null_and_move_and_loss_is_root_factor_equal() -> None:
    adapter = build_adapter(11)
    with torch.no_grad():
        adapter.output.bias.fill_(1.0)
    h_null = torch.zeros((3, 128), dtype=torch.float32)
    code = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.5, -0.5, 0.5, -0.5], [1.0, 0.0, 1.0, 0.0]])
    action = torch.tensor([4, 4, 0], dtype=torch.long)
    enabled = torch.tensor([True, False, True])
    result = condition_history_context(adapter, h_null, code, action, enabled)
    assert not torch.equal(result[0], h_null[0])
    assert torch.equal(result[1], h_null[1])
    assert torch.equal(result[2], h_null[2])
    with pytest.raises(AdapterContractError, match="factorized"):
        condition_history_context(
            adapter,
            h_null[:1],
            code[1:2],
            action[:1],
            torch.tensor([True]),
        )
    allowed_blind = condition_history_context(
        adapter,
        h_null[:1],
        code[1:2],
        action[:1],
        torch.tensor([True]),
        allow_blind_code=True,
    )
    assert not torch.equal(allowed_blind, h_null[:1])

    target = torch.ones((8, 1), dtype=torch.float32)
    errors = torch.tensor([1.0, 1.0, 3.0, 3.0, 5.0, 5.0, 5.0, 5.0])
    predicted = target + errors.sqrt().reshape(-1, 1)
    terms = compute_r1_loss(
        predicted,
        target,
        torch.zeros_like(target),
        root_index=torch.zeros(8, dtype=torch.long),
        row_factor=torch.tensor([0, 0, 1, 1, 2, 2, 2, 2], dtype=torch.long),
        counterfactual_pairs=torch.tensor([[0, 1], [2, 3]], dtype=torch.long),
        counterfactual_pair_factor=torch.tensor([0, 1], dtype=torch.long),
        neutral_pairs=torch.tensor([[4, 5], [6, 7]], dtype=torch.long),
        neutral_mask=torch.tensor([False, False, False, False, True, True, True, True]),
    )
    assert terms.absolute.item() == pytest.approx(3.0)
    assert terms.total.item() == pytest.approx(
        terms.absolute.item()
        + terms.counterfactual.item()
        + 0.25 * (0.5 * terms.neutral_pair.item() + 0.5 * terms.neutral_base.item())
    )


def test_analysis_freeze_detects_any_scoring_source_mutation(tmp_path: Path) -> None:
    replica = tmp_path / "package"
    shutil.copytree(
        PACKAGE_ROOT,
        replica,
        ignore=shutil.ignore_patterns(".pytest_cache", ".ruff_cache", "__pycache__"),
    )
    receipt_path = tmp_path / "analysis_freeze.json"
    freeze_analysis(base=replica, output_path=receipt_path)
    assert load_analysis_freeze(receipt_path, base=replica)["status"] == "analysis_frozen"

    scoring = replica / "src" / "switchdoor_r1" / "scoring.py"
    scoring.write_text(scoring.read_text(encoding="utf-8") + "\n# mutation\n", encoding="utf-8")
    with pytest.raises(EvaluationContractError, match="analysis freeze differs"):
        load_analysis_freeze(receipt_path, base=replica)
