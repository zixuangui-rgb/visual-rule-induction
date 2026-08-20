"""Core scientific-contract tests for the Stage 1A symbolic reference package."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

import switchdoor_stage1a.cli as cli
import switchdoor_stage1a.policies as policies
from switchdoor_stage1a.cli import (
    _confirmation_freshness,
    _git_commit,
    _runtime_metadata,
    _validate_selection_receipt,
)
from switchdoor_stage1a.config import (
    ContractError,
    factor_cells,
    load_config,
    scientific_config_sha256,
    scientific_implementation_sha256,
)
from switchdoor_stage1a.data import (
    generate_data,
    load_roots,
    roots_path,
    verify_data,
    verify_manifest,
    verify_partition,
)
from switchdoor_stage1a.env import (
    initial_state,
    layout_from_dict,
    layout_orbit_key,
    plan_to_intent,
    transform_layout,
    update_public_posterior,
)
from switchdoor_stage1a.report import (
    normalise_server_return,
    render_server_return,
    write_server_return,
)
from switchdoor_stage1a.runner import (
    expected_rows_per_root,
    iter_registered_rows,
    replay_row,
    run_dyad_row,
)
from switchdoor_stage1a.scoring import (
    aggregate_root_metrics,
    assemble_report_payload,
    denominator_closure,
    invalidate_report_payload,
    validate_rows,
)


@pytest.fixture(scope="module")
def config() -> dict[str, Any]:
    """Load the single registered scientific contract once."""

    return load_config()


@pytest.fixture(scope="module")
def small_banks(
    tmp_path_factory: pytest.TempPathFactory,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Generate one independent dyad per factor cell for both panels."""

    base = tmp_path_factory.mktemp("stage01-small-banks")
    panels = ("core_uniform", "prior_conditioned_goal_ordering")
    generate_data(
        config,
        base=base,
        panels=panels,
        splits=("development",),
        roots_per_cell_override=1,
    )
    audit = verify_data(
        config,
        base=base,
        panels=panels,
        splits=("development",),
        expect_formal=False,
    )
    return {
        "base": base,
        "audit": audit,
        "core": load_roots("core_uniform", "development", base=base),
        "ordering": load_roots(
            "prior_conditioned_goal_ordering",
            "development",
            base=base,
        ),
    }


def _set_path(value: dict[str, Any], path: tuple[str, ...], replacement: Any) -> None:
    current: dict[str, Any] = value
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = replacement


@pytest.mark.parametrize(
    ("path", "replacement", "match"),
    (
        (("task", "levels_per_root"), 3, "L1 and L2"),
        (("design", "target_twins"), ["blue", "green"], "target twins"),
        (
            ("design", "splits", "selection", "independent_root_dyad_count_per_panel"),
            577,
            "balance 36 cells",
        ),
        (("policies", "required_stage1_arms"), ["oracle_target"], "seven-arm"),
        (("decision", "poor_performance_stops_registered_arms"), True, "cannot stop"),
    ),
)
def test_config_scientific_mutations_fail_closed(
    tmp_path: Path,
    config: Mapping[str, Any],
    path: tuple[str, ...],
    replacement: Any,
    match: str,
) -> None:
    """Registered units, arms, denominators, and continuation rules are immutable."""

    changed = copy.deepcopy(config)
    _set_path(changed, path, replacement)
    destination = tmp_path / "experiment.json"
    destination.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ContractError, match=match):
        load_config(destination)


def test_formal_scale_bootstrap_and_thresholds_are_exactly_frozen(
    tmp_path: Path,
    config: Mapping[str, Any],
) -> None:
    """A smaller internally balanced smoke design cannot masquerade as formal."""

    changed = copy.deepcopy(config)
    changed["design"]["splits"]["development"]["independent_root_dyad_count_per_panel"] = 36
    changed["design"]["independent_root_dyads_per_factor_cell"]["development"] = 1
    destination = tmp_path / "small-formal.json"
    destination.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ContractError, match="registered development size"):
        load_config(destination)

    changed = copy.deepcopy(config)
    changed["statistics"]["bootstrap"]["replicates"] = 200
    destination.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ContractError, match="bootstrap repetitions changed"):
        load_config(destination)

    changed = copy.deepcopy(config)
    changed["design"]["panels"]["core_uniform"]["claim_boundary"] = "general intelligence"
    destination.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ContractError, match="canonical registered config changed"):
        load_config(destination)


def test_selection_receipt_binds_scores_winner_and_freeze_time(
    tmp_path: Path,
    config: Mapping[str, Any],
) -> None:
    """A hand-edited selection winner cannot pass the confirmation adapter."""

    candidates = list(config["statistics"]["selection_baseline_candidates"])
    scores = {arm: 0.1 + 0.01 * index for index, arm in enumerate(candidates)}
    tie_order = list(config["statistics"]["selection_tie_order"])
    winner = max(candidates, key=lambda arm: (scores[arm], -tie_order.index(arm)))
    commit = _git_commit()
    receipt = {
        "protocol_id": config["protocol_id"],
        "config_sha256": scientific_config_sha256(config),
        "panel": "core_uniform",
        "split": "selection",
        "independent_root_dyads": config["design"]["splits"]["selection"][
            "independent_root_dyad_count_per_panel"
        ],
        "metric": config["statistics"]["primary_metric"],
        "candidate_scores": scores,
        "tie_order": tie_order,
        "winner": winner,
        "validity_checks": [{"check_id": "all", "status": "PASS"}],
        "selected_at_utc": "2026-08-20T00:00:00+00:00",
        "package_git_commit": commit,
        "scientific_implementation_sha256": scientific_implementation_sha256(config),
        "selection_row_files": [{"path": "selection.jsonl.gz", "sha256": "a" * 64}],
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert _validate_selection_receipt(config, "core_uniform", path)["winner"] == winner

    receipt["winner"] = next(arm for arm in candidates if arm != winner)
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ContractError, match="does not follow scores"):
        _validate_selection_receipt(config, "core_uniform", path)

    receipt["winner"] = winner
    receipt["scientific_implementation_sha256"] = "0" * 64
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ContractError, match="implementation changed"):
        _validate_selection_receipt(config, "core_uniform", path)


def test_selection_receipt_replays_registered_row_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: Mapping[str, Any],
) -> None:
    """Confirmation rechecks the exact selection bytes and pooled result."""

    row_path = tmp_path / "selection.rows.jsonl.gz"
    row_path.write_bytes(b"registered-selection-row-bytes")
    candidates = list(config["statistics"]["selection_baseline_candidates"])
    scores = {arm: 0.2 + index * 0.01 for index, arm in enumerate(candidates)}
    tie_order = list(config["statistics"]["selection_tie_order"])
    winner = max(candidates, key=lambda arm: (scores[arm], -tie_order.index(arm)))
    replayed = {
        "protocol_id": config["protocol_id"],
        "config_sha256": scientific_config_sha256(config),
        "panel": "core_uniform",
        "split": "selection",
        "independent_root_dyads": 576,
        "metric": config["statistics"]["primary_metric"],
        "candidate_scores": scores,
        "tie_order": tie_order,
        "winner": winner,
        "validity_checks": [{"check_id": "rows", "status": "PASS"}],
    }
    receipt = {
        **replayed,
        "selected_at_utc": "2026-08-20T00:00:00+00:00",
        "package_git_commit": _git_commit(),
        "scientific_implementation_sha256": scientific_implementation_sha256(config),
        "selection_row_files": [
            {
                "path": row_path.name,
                "sha256": hashlib.sha256(row_path.read_bytes()).hexdigest(),
            }
        ],
    }
    receipt_path = tmp_path / "selection.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(cli, "read_rows", lambda _paths: [{"synthetic": True}])
    monkeypatch.setattr(cli, "select_baseline", lambda *_args, **_kwargs: replayed)
    assert (
        _validate_selection_receipt(
            config,
            "core_uniform",
            receipt_path,
            selection_rows=[row_path],
        )["winner"]
        == winner
    )

    row_path.write_bytes(b"mutated-selection-row-bytes")
    with pytest.raises(ContractError, match="digest mismatch"):
        _validate_selection_receipt(
            config,
            "core_uniform",
            receipt_path,
            selection_rows=[row_path],
        )


def test_formal_runtime_ledgers_are_explicit_and_global_freeze_is_fresh(
    tmp_path: Path,
) -> None:
    """Empty metadata and confirmation before either selection freeze fail closed."""

    metadata_path = tmp_path / "runtime.json"
    metadata_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ContractError, match="explicitly provide"):
        _runtime_metadata(metadata_path, require_explicit_ledgers=True)

    metadata_path.write_text(
        json.dumps(
            {
                "engineering_adaptations": [{"adaptation_id": "NONE", "note": "none"}],
                "protocol_deviations": [{"deviation_id": "NONE", "note": "none"}],
                "incidents": [{"incident_id": "NONE", "note": "none"}],
            }
        ),
        encoding="utf-8",
    )
    assert (
        _runtime_metadata(metadata_path, require_explicit_ledgers=True)["protocol_deviations"][0][
            "deviation_id"
        ]
        == "NONE"
    )

    receipts = {
        "core_uniform": {"selected_at_utc": "2026-08-20T01:00:00+00:00"},
        "prior_conditioned_goal_ordering": {"selected_at_utc": "2026-08-20T02:00:00+00:00"},
    }
    stale_manifest = {
        "partitions": [
            {
                "panel": "core_uniform",
                "split": "confirmation",
                "generated_at_utc": "2026-08-20T01:30:00+00:00",
            },
            {
                "panel": "prior_conditioned_goal_ordering",
                "split": "confirmation",
                "generated_at_utc": "2026-08-20T03:00:00+00:00",
            },
        ]
    }
    with pytest.raises(ContractError, match="global selection freeze"):
        _confirmation_freshness(stale_manifest, receipts)

    stale_manifest["partitions"][0]["generated_at_utc"] = "2026-08-20T03:00:00+00:00"
    assert _confirmation_freshness(stale_manifest, receipts) == {
        "core_uniform": "2026-08-20T03:00:00+00:00",
        "prior_conditioned_goal_ordering": "2026-08-20T03:00:00+00:00",
    }


def test_small_generator_covers_36_cells_and_isolates_d4_orbits(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """Both small panel banks cover the factor grid without D4 leakage."""

    expected_cells = set(factor_cells(config))
    all_orbit_sets: list[set[str]] = []
    for panel_key in ("core", "ordering"):
        roots = small_banks[panel_key]
        observed_cells = {
            (
                root["factor_cell"]["topology"],
                root["factor_cell"]["probe_cost_direction"],
                root["factor_cell"]["button_position"],
            )
            for root in roots
        }
        orbits = {str(level["layout_orbit_id"]) for root in roots for level in root["levels"]}
        assert len(roots) == len(expected_cells) == 36
        assert observed_cells == expected_cells
        assert len(orbits) == 2 * len(roots)
        assert all(root["root_id"] == root["dyad_id"] for root in roots)
        assert all(len(root["levels"]) == 2 for root in roots)
        assert all(
            level["eligibility_audit"]["eligible"]
            and level["eligibility_audit"]["prior_reversal"]
            and all(
                entry["unique_at_registered_gap"]
                for entry in level["eligibility_audit"]["per_prior"]
            )
            for root in roots
            for level in root["levels"]
        )
        all_orbit_sets.append(orbits)
    assert all_orbit_sets[0].isdisjoint(all_orbit_sets[1])
    assert small_banks["audit"]["cross_partition_d4_overlap"] == 0


def test_d4_orbit_and_exact_goal_costs_are_invariant(
    small_banks: Mapping[str, Any],
) -> None:
    """All eight orientations remain one unit and preserve exact action costs."""

    layout = layout_from_dict(small_banks["core"][0]["levels"][0]["layout"])
    base_costs = tuple(
        len(plan_to_intent(layout, initial_state(layout), color)) for color in ("green", "blue")
    )
    for transform_id in range(8):
        transformed = transform_layout(layout, transform_id)
        assert layout_orbit_key(transformed) == layout_orbit_key(layout)
        assert (
            tuple(
                len(plan_to_intent(transformed, initial_state(transformed), color))
                for color in ("green", "blue")
            )
            == base_costs
        )


def test_manifest_hash_and_derived_decision_audit_fail_closed(
    tmp_path: Path,
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """Neither a stale root bank nor a forged headroom audit can reach scoring."""

    copied = tmp_path / "copied"
    shutil.copytree(small_banks["base"], copied)
    manifest_path = copied / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["partitions"][0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ContractError, match="hash mismatch"):
        verify_manifest(
            config,
            base=copied,
            panels=("core_uniform",),
            splits=("development",),
            expect_formal=False,
        )

    copied = tmp_path / "decision-audit"
    shutil.copytree(small_banks["base"], copied)
    path = roots_path("core_uniform", "development", base=copied)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["levels"][0]["decision_audit"][0]["exact_expected_cost_headroom"] += 999.0
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="decision audit changed"):
        verify_partition(
            config,
            "core_uniform",
            "development",
            base=copied,
            expect_formal=False,
        )


def test_belief_changes_only_from_factual_goal_entry(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """Moves and button events preserve belief; real goal status resolves it."""

    prior = (0.1, 0.9)
    assert update_public_posterior(prior, reached=None, status="CONTINUE") == prior
    assert update_public_posterior(prior, reached="green", status="WIN") == (1.0, 0.0)
    assert update_public_posterior(prior, reached="green", status="CONTINUE") == (0.0, 1.0)
    with pytest.raises(ValueError, match="WIN without"):
        update_public_posterior(prior, reached=None, status="WIN")

    root = small_banks["ordering"][0]
    row = run_dyad_row(
        config,
        root,
        arm="active_goal_main",
        target="blue",
        p_green=0.1,
    )
    saw_unresolved_feedback = False
    for event in row["levels"][0]["trace"]:
        if event["reached_goal"] is None:
            assert event["belief_after"] == event["belief_before"]
        else:
            expected = (
                [1.0, 0.0]
                if (event["reached_goal"] == "green") == (event["status"] == "WIN")
                else [0.0, 1.0]
            )
            assert event["belief_after"] == expected
            saw_unresolved_feedback |= event["belief_before"] not in ([1.0, 0.0], [0.0, 1.0])
    assert saw_unresolved_feedback


def _ordering_disagreement_case(
    roots: list[dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    for root in roots:
        for decision in root["levels"][0]["decision_audit"]:
            if decision["active_progress_decision_disagreement"]:
                return root, float(decision["p_green"])
    raise AssertionError("small ordering bank contains no registered active/progress disagreement")


def test_active_and_progress_share_candidates_but_can_choose_differently(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """The mechanistic contrast changes the objective, not candidate identity."""

    root, p_green = _ordering_disagreement_case(small_banks["ordering"])
    active = run_dyad_row(
        config,
        root,
        arm="active_goal_main",
        target="green",
        p_green=p_green,
    )
    progress = run_dyad_row(
        config,
        root,
        arm="progress_only",
        target="green",
        p_green=p_green,
    )
    active_first = active["levels"][0]["trace"][0]
    progress_first = progress["levels"][0]["trace"][0]
    assert active_first["planner_request"]["candidate_intents"] == ["green", "blue"]
    assert active_first["candidate_evaluations"] == progress_first["candidate_evaluations"]
    assert active_first["chosen_intent"] != progress_first["chosen_intent"]


def test_independent_teacher_detects_an_active_utility_fault(
    monkeypatch: pytest.MonkeyPatch,
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """The exact teacher must not inherit a corrupted active intent-cost helper."""

    root = next(
        candidate
        for candidate in small_banks["ordering"]
        if any(
            entry["p_green"] == 0.9
            and entry["active_selected_with_registered_tie_break"] == "green"
            for entry in candidate["levels"][0]["decision_audit"]
        )
    )
    original = policies.intent_cost

    def corrupted_active_cost(
        layout: Any,
        state: Any,
        first: Any,
        true_target: Any,
    ) -> int:
        value = original(layout, state, first, true_target)
        first_name = first.value if hasattr(first, "value") else str(first)
        return value + (1000 if first_name == "green" else 0)

    monkeypatch.setattr(policies, "intent_cost", corrupted_active_cost)
    active = run_dyad_row(
        config,
        root,
        arm="active_goal_main",
        target="green",
        p_green=0.9,
    )
    teacher = run_dyad_row(
        config,
        root,
        arm="bayes_goal_teacher",
        target="green",
        p_green=0.9,
    )
    assert teacher["levels"][0]["first_intent"] == "green"
    assert active["levels"][0]["first_intent"] != teacher["levels"][0]["first_intent"]


def test_active_path_never_calls_the_independent_teacher(
    monkeypatch: pytest.MonkeyPatch,
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """Teacher computation is a separate control path, not an active dependency."""

    def forbidden_teacher_call(*_args: Any, **_kwargs: Any) -> float:
        raise AssertionError("active/progress path called the independent teacher")

    monkeypatch.setattr(policies, "teacher_single_intent_cost", forbidden_teacher_call)
    root, p_green = _ordering_disagreement_case(small_banks["ordering"])
    for arm in ("active_goal_main", "progress_only"):
        row = run_dyad_row(
            config,
            root,
            arm=arm,
            target="green",
            p_green=p_green,
        )
        assert (
            row["levels"][0]["trace"][0]["candidate_evaluations"]["green"][
                "teacher_contingent_cost"
            ]
            is None
        )


def test_teacher_path_never_calls_the_active_cost_helper(
    monkeypatch: pytest.MonkeyPatch,
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """The independent teacher remains executable if the active helper is broken."""

    def forbidden_active_call(*_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("teacher path called the active intent-cost helper")

    monkeypatch.setattr(policies, "intent_cost", forbidden_active_call)
    root = small_banks["ordering"][0]
    row = run_dyad_row(
        config,
        root,
        arm="bayes_goal_teacher",
        target="green",
        p_green=0.9,
    )
    assert (
        row["levels"][0]["trace"][0]["candidate_evaluations"]["green"]["active_contingent_cost"]
        is None
    )


def _public_prefeedback_trace(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    for event in row["levels"][0]["trace"]:
        result.append(
            {
                key: event[key]
                for key in (
                    "planner_request",
                    "candidate_evaluations",
                    "selected_by",
                    "chosen_intent",
                    "action",
                    "state_before",
                    "belief_before",
                )
            }
        )
        if event["reached_goal"] is not None:
            break
    return result


def test_target_twins_are_invariant_before_factual_feedback(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """A public arm cannot branch on the private target before goal feedback."""

    root, p_green = _ordering_disagreement_case(small_banks["ordering"])
    green = run_dyad_row(
        config,
        root,
        arm="active_goal_main",
        target="green",
        p_green=p_green,
    )
    blue = run_dyad_row(
        config,
        root,
        arm="active_goal_main",
        target="blue",
        p_green=p_green,
    )
    assert _public_prefeedback_trace(green) == _public_prefeedback_trace(blue)
    assert green["levels"][0]["trace"][0]["planner_request"].get("target") is None


def test_private_root_field_mutation_cannot_change_public_policy(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """An accidental private sidecar on a root is ignored by the public adapter."""

    root, p_green = _ordering_disagreement_case(small_banks["ordering"])
    mutated = copy.deepcopy(root)
    mutated["private_target"] = "blue"
    original = run_dyad_row(
        config,
        root,
        arm="active_goal_main",
        target="green",
        p_green=p_green,
    )
    changed = run_dyad_row(
        config,
        mutated,
        arm="active_goal_main",
        target="green",
        p_green=p_green,
    )
    assert original == changed


def test_each_saved_event_is_one_real_action_then_replan(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """The trace contains one fresh planner request for every primitive action."""

    root = small_banks["core"][0]
    rows = list(iter_registered_rows(config, root))
    assert {row["shared_per_level_action_cap"] for row in rows} == {
        root["shared_per_level_action_cap"]
    }
    for row in rows:
        for level in row["levels"]:
            assert level["actions"] == len(level["trace"])
            for index, event in enumerate(level["trace"]):
                assert event["step_index"] == index
                assert event["real"] is True
                assert event["planner_request"]["public_state"] == event["state_before"]
                if index:
                    assert level["trace"][index - 1]["state_after"] == event["state_before"]


def test_belief_carries_to_l2_and_level_reset_is_the_only_reset(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """The main arm carries factual L1 belief while the reset control restores prior."""

    root = small_banks["core"][0]
    active = run_dyad_row(
        config,
        root,
        arm="active_goal_main",
        target="blue",
        p_green=0.5,
    )
    reset = run_dyad_row(
        config,
        root,
        arm="level_reset",
        target="blue",
        p_green=0.5,
    )
    assert active["levels"][0]["success"] and reset["levels"][0]["success"]
    assert active["levels"][1]["belief_initial"] == [0.0, 1.0]
    assert reset["levels"][1]["belief_initial"] == [0.5, 0.5]
    assert active["levels"][1]["first_intent"] == "blue"


def test_random_baseline_exploits_only_resolved_public_belief_in_l2(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """The legacy random arm is random only before factual belief resolution."""

    root = small_banks["core"][0]
    row = run_dyad_row(
        config,
        root,
        arm="random_legal_cycle_safe",
        target="blue",
        p_green=0.5,
        repetition=0,
    )
    assert row["levels"][1]["belief_initial"] == [0.0, 1.0]
    assert row["levels"][1]["first_intent"] == "blue"


def _checks_by_suffix(checks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(check["check_id"]).split(".", 1)[-1]: check for check in checks}


def test_row_grid_completeness_and_fixed_denominator(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """Every nested instance is present exactly once and remains in the denominator."""

    root = small_banks["core"][0]
    rows = list(iter_registered_rows(config, root))
    assert len(rows) == expected_rows_per_root(config, "core_uniform")
    checks = validate_rows(
        config,
        "core_uniform",
        "development",
        [root],
        rows,
        replay=True,
    )
    assert all(check["status"] == "PASS" for check in checks)

    missing = _checks_by_suffix(
        validate_rows(
            config,
            "core_uniform",
            "development",
            [root],
            rows[:-1],
            replay=False,
        )
    )
    duplicate = _checks_by_suffix(
        validate_rows(
            config,
            "core_uniform",
            "development",
            [root],
            [*rows, copy.deepcopy(rows[0])],
            replay=False,
        )
    )
    assert missing["row_grid_missing"]["status"] == "FAIL"
    assert duplicate["row_grid_duplicate"]["status"] == "FAIL"

    closure = denominator_closure(config, "core_uniform", [root], rows)
    assert all(record["missing"] == 0 and record["duplicate"] == 0 for record in closure.values())
    assert all(
        record["expected_episodes"] == record["fixed_denominator_included"]
        for record in closure.values()
    )


def test_aggregation_orders_repeats_then_twins_then_priors(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
) -> None:
    """Nested stochastic rows cannot inflate the independent-root estimand."""

    root = small_banks["ordering"][0]
    rows = [copy.deepcopy(row) for row in iter_registered_rows(config, root)]
    for row in rows:
        if row["arm"] != "random_legal_cycle_safe":
            continue
        row["efficiency"] = 0.0
        if row["p_green"] == 0.1 and row["target"] == "green" and row["repetition"] == 0:
            row["efficiency"] = 1.0
        if row["p_green"] == 0.9 and row["target"] == "blue":
            row["efficiency"] = 1.0

    aggregated = aggregate_root_metrics(config, "prior_conditioned_goal_ordering", rows)
    # p=.1: .1*(1/8)+.9*0=.0125; p=.9: .9*0+.1*1=.1; priors average.
    assert aggregated[root["root_id"]]["random_legal_cycle_safe"]["efficiency"] == pytest.approx(
        0.05625
    )


def _mutate_state_after(row: dict[str, Any]) -> None:
    row["levels"][0]["trace"][0]["state_after"]["agent"] = [0, 0]


def _mutate_summary(row: dict[str, Any]) -> None:
    row["efficiency"] = 0.123 if row["efficiency"] != 0.123 else 0.124


def _mutate_candidate(row: dict[str, Any]) -> None:
    row["levels"][0]["trace"][0]["candidate_evaluations"]["green"]["active_contingent_cost"] += 1.0


@pytest.mark.parametrize(
    "mutate",
    (_mutate_state_after, _mutate_summary, _mutate_candidate),
    ids=("state_transition", "derived_summary", "candidate_evaluation"),
)
def test_exact_replay_rejects_trace_or_derived_value_mutation(
    config: Mapping[str, Any],
    small_banks: Mapping[str, Any],
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    """Saved rows are evidence only if actions, decisions, and derived scores replay."""

    root = small_banks["core"][0]
    row = run_dyad_row(
        config,
        root,
        arm="active_goal_main",
        target="green",
        p_green=0.5,
    )
    changed = copy.deepcopy(row)
    mutate(changed)
    with pytest.raises(ContractError):
        replay_row(config, root, changed)


def test_single_markdown_renderer_embeds_identical_canonical_json(tmp_path: Path) -> None:
    """The sole Markdown return and its JSON appendix encode one canonical object."""

    payload = {
        "identity": {
            "experiment_id": "arc-agi3-stage01-active-goal-discovery-v1",
            "protocol_version": "1.0",
            "source_status": "formal_original",
            "final_run_state": "VALID_NEGATIVE",
            "git_commit": "abc123",
            "config_sha256": "a" * 64,
            "protocol_sha256": "b" * 64,
            "scientific_implementation_sha256": "f" * 64,
            "generated_at_utc": "2026-08-20T00:00:00Z",
            "new_model_calls": 0,
            "new_training_runs": 0,
        },
        "one_sentence_conclusion": "符号实验有效，但注册资格条件未通过。",
        "selection_and_freeze": {
            "core_uniform": {
                "independent_root_dyads": 576,
                "metric": "efficiency",
                "winner": "nearest_first",
                "candidate_scores": {"nearest_first": 0.9},
                "tie_order": ["nearest_first"],
                "selected_at_utc": "2026-08-20T00:00:00+00:00",
                "package_git_commit": "abc123",
                "confirmation_git_commit": "def456",
                "git_commit_status": "CHANGED_WITH_IDENTICAL_SCIENTIFIC_IMPLEMENTATION",
                "scientific_implementation_sha256": "f" * 64,
                "selection_row_files": [{"path": "core.jsonl", "sha256": "d" * 64}],
                "confirmation_generated_at_utc": "2026-08-20T01:00:00+00:00",
                "freshness_status": "PASS",
            },
            "prior_conditioned_goal_ordering": {
                "independent_root_dyads": 576,
                "metric": "efficiency",
                "winner": "progress_only",
                "candidate_scores": {"progress_only": 0.8},
                "tie_order": ["progress_only"],
                "selected_at_utc": "2026-08-20T00:00:00+00:00",
                "package_git_commit": "abc123",
                "confirmation_git_commit": "def456",
                "git_commit_status": "CHANGED_WITH_IDENTICAL_SCIENTIFIC_IMPLEMENTATION",
                "scientific_implementation_sha256": "f" * 64,
                "selection_row_files": [{"path": "ordering.jsonl", "sha256": "e" * 64}],
                "confirmation_generated_at_utc": "2026-08-20T01:00:00+00:00",
                "freshness_status": "PASS",
            },
        },
        "panels": {
            "core_uniform": {"status": "VALID_NEGATIVE", "arms": {}},
            "prior_conditioned_goal_ordering": {
                "status": "VALID_NEGATIVE",
                "arms": {},
            },
        },
        "qualification": {"overall_status": "VALID_NEGATIVE", "panels": {}, "gates": []},
        "claim_boundary": {
            "supported": ["registered symbolic distribution"],
            "not_supported": ["ARC-AGI-3 benchmark capability"],
            "evidence_boundary": "raw rows remain on the server",
        },
        "next_step": "close out the registered negative result",
    }
    receipts = [
        {
            "logical_role": "confirmation_rows",
            "present": True,
            "source_status": "generated",
            "server_relative_path": "artifacts/confirmation_rows.jsonl.gz",
            "byte_size": 123,
            "sha256": "c" * 64,
            "producer": "switchdoor-stage1a confirm",
            "note": "retained on server",
        }
    ]
    runtime = {
        "run_id": "test-run",
        "python_version": "3.11",
        "device": "cpu",
        "engineering_adaptations": [{"adaptation_id": "NONE", "value": "none"}],
        "protocol_deviations": [{"deviation_id": "NONE", "value": "none"}],
        "incidents": [{"incident_id": "NONE", "value": "none"}],
    }

    canonical = normalise_server_return(payload, receipts, runtime)
    assert canonical["selection_and_freeze"][0]["winner"] == "nearest_first"
    assert canonical["selection_and_freeze"][0]["freshness_status"] == "PASS"
    assert canonical["identity"]["scientific_implementation_sha256"] == "f" * 64
    deviated_runtime = copy.deepcopy(runtime)
    deviated_runtime["protocol_deviations"] = [
        {"deviation_id": "D-1", "note": "scientific contract changed"}
    ]
    deviated = normalise_server_return(payload, receipts, deviated_runtime)
    assert deviated["identity"]["final_run_state"] == "CONTRACT_INVALID"
    assert deviated["qualification"]["overall_status"] == "CONTRACT_INVALID"
    assert all(
        primary["decision"] == "CONTRACT_INVALID" for primary in deviated["primary_contrast"]
    )
    assert "protocol deviation" in deviated["claim_boundary"]["supported"][0]
    markdown = render_server_return(payload, receipts, runtime)
    match = re.search(r"```json\n(.*)\n```\s*$", markdown, flags=re.DOTALL)
    assert match is not None
    assert json.loads(match.group(1)) == canonical

    output = tmp_path / "STAGE_01_SERVER_RETURN.zh.md"
    written = write_server_return(payload, receipts, runtime, output)
    assert written == output
    assert output.read_text(encoding="utf-8") == markdown
    assert list(tmp_path.glob("*.md")) == [output]


def test_contract_invalid_payload_cannot_retain_qualified_subclaims(
    config: Mapping[str, Any],
) -> None:
    """Invalidity propagates to panels, gates, controls, and claim boundaries."""

    valid_score = {
        "status": "QUALIFIED_PRIOR_CONDITIONED_GOAL_ORDERING",
        "validity_checks": [],
        "denominator": {},
        "arms": {},
        "primary_contrast": {"estimate": 1.0, "decision": "PASS"},
        "headroom": {},
        "active_teacher_intent_agreement": 1.0,
    }
    invalid_score = {
        **copy.deepcopy(valid_score),
        "status": "CONTRACT_INVALID",
        "validity_checks": [{"status": "FAIL"}],
    }
    payload = assemble_report_payload(
        config,
        {
            "core_uniform": invalid_score,
            "prior_conditioned_goal_ordering": valid_score,
        },
        git_commit="abc",
        protocol_sha256="f" * 64,
        implementation_sha256="e" * 64,
        generated_at_utc="2026-08-20T00:00:00+00:00",
    )
    assert payload["identity"]["final_run_state"] == "CONTRACT_INVALID"
    assert all(panel["status"] == "CONTRACT_INVALID" for panel in payload["panels"].values())
    assert all(gate["status"] == "CONTRACT_INVALID" for gate in payload["qualification"]["gates"])
    assert all(
        control["status"] == "CONTRACT_INVALID"
        for controls in payload["controls"].values()
        for control in controls
    )
    assert "blocks scientific performance claims" in payload["claim_boundary"]["supported"][0]
    assert all(
        primary["claim"].startswith("No performance")
        for primary in payload["primary_contrasts"].values()
    )

    payload["primary_contrasts"]["core_uniform"]["claim"] = "positive claim"
    invalidate_report_payload(
        payload,
        conclusion="invalid",
        next_step="rerun",
    )
    assert payload["primary_contrasts"]["core_uniform"]["claim"].startswith("No performance")
