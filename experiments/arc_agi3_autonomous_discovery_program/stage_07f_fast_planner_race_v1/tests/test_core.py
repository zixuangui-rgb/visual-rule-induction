from __future__ import annotations

import copy
from collections import Counter

import numpy as np
import pytest
from conftest import make_screen_rows, make_traces
from switchdoor_stage7p.planner import ModelOutputError, plan_action
from switchdoor_stage7p.runner import LoadedStackIdentity

from switchdoor_stage7f.config import load_config
from switchdoor_stage7f.contracts import ContractError, canonical_sha256
from switchdoor_stage7f.design import (
    build_f1_roster,
    build_f2_roster,
    validate_roster,
    validate_roster_shape,
)
from switchdoor_stage7f.population import (
    build_exclusion_union,
    validate_population_commitment,
    validate_root_plan,
    validate_snapshot_manifest,
)
from switchdoor_stage7f.runner import (
    EpisodeRunner,
    FastLatent,
    FastScreenRunner,
    PrefixTrieProvider,
    reference_normalized_rms_error,
)
from switchdoor_stage7f.scoring import (
    build_development_report,
    build_top2_lock,
    replay_trace_set,
    validate_top2_lock,
)
from switchdoor_stage7f.screening import (
    build_family_lock,
    validate_family_lock,
    validate_screen_rows,
)


def test_scientific_config_has_exact_fast_denominators() -> None:
    config = load_config()
    assert config["f0_offline_family_screen"]["snapshot_count"] == 128
    assert config["f0_offline_family_screen"]["screen_row_count"] == 1_152
    assert config["f1_closed_loop_race"]["episode_row_count"] == 112
    assert config["f2_fresh_confirmation"]["episode_row_count"] == 96
    assert config["population"]["both_splits_fixed_before_any_model_call"] is True
    assert config["formal_model_result"] is False


def test_root_plan_is_fresh_d4_balanced_and_precommitted(
    root_plan, exclusion_union, snapshot_manifest, population_commitment, model_manifest
) -> None:
    validated = validate_root_plan(root_plan, exclusion_union=exclusion_union)
    assert len(validated["development_roots"]) == 8
    assert len(validated["confirmation_roots"]) == 16
    for split, per_transform in (("development_roots", 1), ("confirmation_roots", 2)):
        for level in ("l2", "l3"):
            assert Counter(row[f"{level}_d4_index"] for row in validated[split]) == Counter(
                {index: per_transform for index in range(8)}
            )
    dev_l2 = {row["l2_canonical_orbit_id"] for row in validated["development_roots"]}
    confirm_l2 = {row["l2_canonical_orbit_id"] for row in validated["confirmation_roots"]}
    assert dev_l2.isdisjoint(confirm_l2)
    validate_snapshot_manifest(
        snapshot_manifest, root_plan=root_plan, exclusion_union=exclusion_union
    )
    validate_population_commitment(
        population_commitment,
        root_plan=root_plan,
        snapshot_manifest=snapshot_manifest,
        exclusion_union=exclusion_union,
        model_manifest=model_manifest,
    )
    assert len(snapshot_manifest["snapshots"]) == 128
    cells = Counter(
        (row["root_id"], row["mapping"], row["level_id"]) for row in snapshot_manifest["snapshots"]
    )
    assert set(cells.values()) == {4}
    assert all("lock" not in key for key in root_plan)


def test_population_tampering_fails_closed(root_plan, exclusion_union) -> None:
    tampered = copy.deepcopy(root_plan)
    tampered["confirmation_roots"][0]["l2_d4_index"] = 7
    tampered["root_plan_sha256"] = canonical_sha256(
        {key: value for key, value in tampered.items() if key != "root_plan_sha256"}
    )
    with pytest.raises(ContractError):
        validate_root_plan(tampered, exclusion_union=exclusion_union)


def test_stage7p_exposed_roots_require_the_complete_registered_manifest(
    stage7p_selection_exclusion, stage7p_selection_roots, model_manifest
) -> None:
    union = build_exclusion_union(
        stage7p_selection_exclusion_union=stage7p_selection_exclusion,
        stage7p_root_manifests=[stage7p_selection_roots],
        model_manifest=model_manifest,
    )
    assert len(union["l2_canonical_orbit_ids"]) == 217 + 64
    assert len(union["l3_canonical_orbit_ids"]) == 868 + 64

    truncated = copy.deepcopy(stage7p_selection_roots)
    truncated["roots"] = truncated["roots"][:1]
    truncated["root_manifest_sha256"] = canonical_sha256(
        {key: value for key, value in truncated.items() if key != "root_manifest_sha256"}
    )
    with pytest.raises(ContractError):
        build_exclusion_union(
            stage7p_selection_exclusion_union=stage7p_selection_exclusion,
            stage7p_root_manifests=[truncated],
            model_manifest=model_manifest,
        )
    with pytest.raises(ContractError):
        build_exclusion_union(
            stage7p_selection_exclusion_union=stage7p_selection_exclusion,
            stage7p_root_manifests=[stage7p_selection_roots, stage7p_selection_roots],
            model_manifest=model_manifest,
        )


class _FastStack:
    def __init__(self) -> None:
        self.advance_calls = 0
        self.readout_calls = 0

    def advance(self, parent_latent: FastLatent, action: int, typed_rule: int) -> FastLatent:
        self.advance_calls += 1
        value = float(parent_latent.handle) + action + typed_rule + 1
        return FastLatent(value)

    def readout_members(
        self, latent: FastLatent, typed_rule: int
    ) -> tuple[float, float, float, float]:
        self.readout_calls += 1
        value = float(latent.handle) + typed_rule
        return (value, value, value, value)

    def normalized_rms_error(self, predicted: FastLatent, observed: FastLatent) -> float:
        return abs(float(predicted.handle) - float(observed.handle))


def test_prefix_trie_reuses_physical_nodes_without_changing_logical_budget() -> None:
    stack = _FastStack()
    current = FastLatent(0.0, np.asarray([0.0], dtype=np.float32))
    provider = PrefixTrieProvider(stack, current, typed_rule=0)
    h3 = plan_action("exhaustive_h3_mean4", provider)
    calls_after_h3 = stack.advance_calls
    risk = plan_action("risk_h3", provider)
    assert h3.logical_node_count == 155
    assert risk.logical_node_count == 155
    assert calls_after_h3 == 155
    assert stack.advance_calls == calls_after_h3
    assert provider.physical_edge_count == 155


class _FailingStack:
    def __init__(self, model_manifest) -> None:
        family = next(
            row for row in model_manifest["base_families"] if row["base_family_id"] == "c0"
        )
        self.identity = LoadedStackIdentity(
            source_revision=model_manifest["source_revision"],
            encoder_checkpoint_sha256=family["vjepa_encoder_checkpoint_sha256"],
            p0_model_state_sha256=family["p0_model_state_sha256"],
            predictor_residual_scale=family["predictor_residual_scale"],
            vcost_model_state_sha256_by_slot=family["vcost_model_state_sha256_by_slot"],
            eval_mode=True,
            gradients_disabled=True,
        )

    def encode_rgb(self, rgb: bytes) -> FastLatent:
        return FastLatent(len(rgb), np.asarray([len(rgb)], dtype=np.float32))

    def advance(self, parent_latent: FastLatent, action: int, typed_rule: int) -> FastLatent:
        raise ModelOutputError("registered test output failure")

    def readout_members(
        self, latent: FastLatent, typed_rule: int
    ) -> tuple[float, float, float, float]:
        return (1.0, 1.0, 1.0, 1.0)

    def normalized_rms_error(self, predicted: FastLatent, observed: FastLatent) -> float:
        return 0.0


class _FailingRuntime:
    def __init__(self, model_manifest) -> None:
        self.stack = _FailingStack(model_manifest)

    def load_frozen_mean4_stack(self, base_family_id: str) -> _FailingStack:
        assert base_family_id == "c0"
        return self.stack


class _FiniteStack(_FailingStack):
    def advance(self, parent_latent: FastLatent, action: int, typed_rule: int) -> FastLatent:
        return FastLatent(float(parent_latent.handle) + action + typed_rule + 1)

    def readout_members(
        self, latent: FastLatent, typed_rule: int
    ) -> tuple[float, float, float, float]:
        value = float(latent.handle) % 11 + typed_rule
        return (value, value + 0.1, value + 0.2, value + 0.3)

    def normalized_rms_error(self, predicted: FastLatent, observed: FastLatent) -> float:
        return abs(float(predicted.handle) - float(observed.handle)) / max(
            abs(float(observed.handle)), 1.0
        )


class _BrokenFeedbackStack(_FiniteStack):
    def readout_members(
        self, latent: FastLatent, typed_rule: int
    ) -> tuple[float, float, float, float]:
        if latent.real_audit_array is not None:
            return (float("nan"),) * 4
        return super().readout_members(latent, typed_rule)

    def normalized_rms_error(self, predicted: FastLatent, observed: FastLatent) -> float:
        return float("nan")


def test_online_error_formula_matches_the_frozen_stage7p_definition() -> None:
    predicted = np.asarray([[1.0, 4.0], [2.0, -1.0]], dtype=np.float32)
    observed = np.asarray([[2.0, 2.0], [0.0, -2.0]], dtype=np.float32)
    numerator = np.sqrt(np.mean(np.square(predicted.astype(np.float64) - observed)))
    denominator = max(np.sqrt(np.mean(np.square(observed.astype(np.float64)))), 1e-6)
    assert reference_normalized_rms_error(predicted, observed) == pytest.approx(
        numerator / denominator
    )


def test_core_runners_keep_model_output_failures_in_the_denominator(
    root_plan,
    exclusion_union,
    snapshot_manifest,
    population_commitment,
    model_manifest,
    family_lock,
) -> None:
    runtime = _FailingRuntime(model_manifest)
    screen = FastScreenRunner(
        snapshot_manifest=snapshot_manifest,
        root_plan=root_plan,
        exclusion_union=exclusion_union,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        runtime=runtime,
    )
    batch = screen.run_snapshot(snapshot_manifest["snapshots"][0]["snapshot_id"])
    assert len(batch.rows) == 9
    assert all(row["model_output_failure"] and row["selected_action"] == 0 for row in batch.rows)
    assert batch.compute["physical_predictor_edge_count"] == 1

    roster = build_f1_roster(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
    )
    episode = EpisodeRunner(
        phase="f1",
        roster=roster,
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
        runtime=runtime,
    )
    trace = episode.run_row(roster["rows"][0]["row_id"])
    decisions = [decision for level in trace["levels"] for decision in level["decisions"]]
    assert decisions
    assert all(
        decision["model_output_failure"]
        and decision["executed_action"] == 0
        and decision["logical_node_count"] == 0
        and decision["physical_predictor_edge_count"] == 1
        for decision in decisions
    )
    traces = make_traces(roster, root_plan)
    traces = [trace if row["row_id"] == trace["row_id"] else row for row in traces]
    outcomes = replay_trace_set(
        traces,
        roster=roster,
        root_plan=root_plan,
        model_manifest=model_manifest,
        phase="f1",
    )
    failed = next(row for row in outcomes if row["row_id"] == trace["row_id"])
    assert failed["model_output_failure_count"] == len(decisions)


def test_episode_runner_executes_both_registered_online_feedback_paths(
    root_plan, population_commitment, model_manifest, family_lock
) -> None:
    runtime = _FailingRuntime(model_manifest)
    runtime.stack = _FiniteStack(model_manifest)
    roster = build_f1_roster(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
    )
    runner = EpisodeRunner(
        phase="f1",
        roster=roster,
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
        runtime=runtime,
    )
    for method_id in ("online_error_gate_h1_h3", "aspiration_history_h3"):
        row = next(row for row in roster["rows"] if row["method_id"] == method_id)
        trace = runner.run_row(row["row_id"])
        decisions = [decision for level in trace["levels"] for decision in level["decisions"]]
        assert decisions and all(not decision["model_output_failure"] for decision in decisions)
        assert all(decision["feedback_updated"] for decision in decisions)
        expected_feedback_readouts = 1 if method_id == "aspiration_history_h3" else 0
        assert all(
            decision["feedback_readout_count"] == expected_feedback_readouts
            for decision in decisions
        )


def test_online_feedback_output_failures_are_visible_incidents(
    root_plan, population_commitment, model_manifest, family_lock
) -> None:
    runtime = _FailingRuntime(model_manifest)
    runtime.stack = _BrokenFeedbackStack(model_manifest)
    roster = build_f1_roster(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
    )
    runner = EpisodeRunner(
        phase="f1",
        roster=roster,
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
        runtime=runtime,
    )
    for method_id in ("online_error_gate_h1_h3", "aspiration_history_h3"):
        row = next(row for row in roster["rows"] if row["method_id"] == method_id)
        trace = runner.run_row(row["row_id"])
        decisions = [decision for level in trace["levels"] for decision in level["decisions"]]
        assert decisions and all(not decision["model_output_failure"] for decision in decisions)
        assert all(
            decision["feedback_output_failure"]
            and not decision["feedback_updated"]
            and isinstance(decision["feedback_failure_reason"], str)
            for decision in decisions
        )


def test_f0_fixed_denominator_and_family_lock(
    snapshot_manifest, population_commitment, model_manifest
) -> None:
    rows = make_screen_rows(snapshot_manifest, model_manifest)
    validated = validate_screen_rows(
        rows,
        snapshot_manifest=snapshot_manifest,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
    )
    assert len(validated) == 1_152
    lock = build_family_lock(
        screen_rows=rows,
        snapshot_manifest=snapshot_manifest,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
    )
    validate_family_lock(lock)
    assert set(lock["selected_by_family"]) == {
        "scoring",
        "deterministic_search",
        "stochastic_search",
    }
    assert all(summary["root_count"] == 8 for summary in lock["method_summaries"].values())
    invalid_rate = copy.deepcopy(lock)
    first_method = next(iter(invalid_rate["method_summaries"]))
    invalid_rate["method_summaries"][first_method]["root_first_optimal_action_rate"] = 2.0
    invalid_rate["family_lock_sha256"] = canonical_sha256(
        {key: value for key, value in invalid_rate.items() if key != "family_lock_sha256"}
    )
    with pytest.raises(ContractError):
        validate_family_lock(invalid_rate)
    with pytest.raises(ContractError):
        validate_screen_rows(
            rows[:-1],
            snapshot_manifest=snapshot_manifest,
            population_commitment=population_commitment,
            model_manifest=model_manifest,
        )
    malformed_failure = copy.deepcopy(rows)
    malformed_failure[0]["model_output_failure"] = True
    malformed_failure[0]["selected_action"] = (malformed_failure[0]["selected_action"] + 1) % 5
    selected = malformed_failure[0]["selected_action"]
    snapshot = next(
        row
        for row in snapshot_manifest["snapshots"]
        if row["snapshot_id"] == malformed_failure[0]["snapshot_id"]
    )
    regret = snapshot["exact_action_costs"][selected] - min(snapshot["exact_action_costs"])
    malformed_failure[0]["exact_action_regret"] = regret
    malformed_failure[0]["exact_optimal_action"] = regret == 0
    with pytest.raises(ContractError):
        validate_screen_rows(
            malformed_failure,
            snapshot_manifest=snapshot_manifest,
            population_commitment=population_commitment,
            model_manifest=model_manifest,
        )


@pytest.fixture
def family_lock(snapshot_manifest, population_commitment, model_manifest):
    return build_family_lock(
        screen_rows=make_screen_rows(snapshot_manifest, model_manifest),
        snapshot_manifest=snapshot_manifest,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
    )


def test_f1_roster_and_top2_exclude_anchors(
    root_plan, population_commitment, model_manifest, family_lock
) -> None:
    roster = build_f1_roster(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
    )
    validate_roster(
        roster,
        phase="f1",
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
    )
    assert len(roster["rows"]) == 112
    methods = {row["method_id"] for row in roster["rows"]}
    assert len(methods) == 7
    challengers = {row["method_id"] for row in roster["rows"] if row["role"] == "challenger"}
    nodes = {method_id: index + 1 for index, method_id in enumerate(sorted(methods))}
    traces = make_traces(roster, root_plan, logical_nodes_by_method=nodes)
    lock = build_top2_lock(
        traces=traces,
        roster=roster,
        root_plan=root_plan,
        model_manifest=model_manifest,
        population_commitment=population_commitment,
        family_lock=family_lock,
    )
    validate_top2_lock(lock, family_lock=family_lock)
    assert len(lock["top2_challenger_ids"]) == 2
    assert set(lock["top2_challenger_ids"]).issubset(challengers)
    assert not set(lock["top2_challenger_ids"]) & {
        "legacy_d2_mean4",
        "exhaustive_h3_mean4",
    }
    forged = copy.deepcopy(lock)
    selected_scoring = family_lock["selected_by_family"]["scoring"]
    scoring_candidates = load_config()["f0_offline_family_screen"]["families"]["scoring"]
    loser = next(method_id for method_id in scoring_candidates if method_id != selected_scoring)
    forged["candidate_summaries"][loser] = forged["candidate_summaries"].pop(selected_scoring)
    forged["challenger_ranking"] = [
        loser if method_id == selected_scoring else method_id
        for method_id in forged["challenger_ranking"]
    ]
    forged["top2_challenger_ids"] = forged["challenger_ranking"][:2]
    forged["top2_lock_sha256"] = canonical_sha256(
        {key: value for key, value in forged.items() if key != "top2_lock_sha256"}
    )
    with pytest.raises(ContractError):
        validate_top2_lock(forged, family_lock=family_lock)
    invalid_rate = copy.deepcopy(lock)
    first_method = next(iter(invalid_rate["candidate_summaries"]))
    invalid_rate["candidate_summaries"][first_method]["root_first_full_completion"] = 2.0
    invalid_rate["top2_lock_sha256"] = canonical_sha256(
        {key: value for key, value in invalid_rate.items() if key != "top2_lock_sha256"}
    )
    with pytest.raises(ContractError):
        validate_top2_lock(invalid_rate, family_lock=family_lock)


def test_f2_roster_and_report_allow_h3_to_win(
    root_plan, population_commitment, model_manifest, family_lock
) -> None:
    f1_roster = build_f1_roster(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
    )
    f1_methods = sorted({row["method_id"] for row in f1_roster["rows"]})
    f1_nodes = {method_id: index + 20 for index, method_id in enumerate(f1_methods)}
    f1_nodes["aspiration_history_h3"] = 1
    f1_nodes["online_error_gate_h1_h3"] = 2
    f1_traces = make_traces(
        f1_roster,
        root_plan,
        logical_nodes_by_method=f1_nodes,
    )
    top2 = build_top2_lock(
        traces=f1_traces,
        roster=f1_roster,
        root_plan=root_plan,
        model_manifest=model_manifest,
        population_commitment=population_commitment,
        family_lock=family_lock,
    )
    f2_roster = build_f2_roster(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
        top2_lock=top2,
    )
    validate_roster(
        f2_roster,
        phase="f2",
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
        top2_lock=top2,
    )
    assert len(f2_roster["rows"]) == 96
    assert {row["method_id"] for row in f2_roster["rows"]} == {
        "exhaustive_h3_mean4",
        *top2["top2_challenger_ids"],
    }
    node_cost = {
        "exhaustive_h3_mean4": 1,
        top2["top2_challenger_ids"][0]: 2,
        top2["top2_challenger_ids"][1]: 3,
    }
    f2_traces = make_traces(f2_roster, root_plan, logical_nodes_by_method=node_cost)
    replayed = replay_trace_set(
        f2_traces,
        roster=f2_roster,
        root_plan=root_plan,
        model_manifest=model_manifest,
        phase="f2",
    )
    assert len(replayed) == 96
    report = build_development_report(
        f2_traces=f2_traces,
        f2_roster=f2_roster,
        root_plan=root_plan,
        model_manifest=model_manifest,
        population_commitment=population_commitment,
        family_lock=family_lock,
        top2_lock=top2,
    )
    assert report["development_winner"] == "exhaustive_h3_mean4"
    assert report["result_state"] == "H3_RETAINS_DEVELOPMENT_DEFAULT"
    assert report["formal_model_result"] is False
    assert "development_roots" not in report
    assert report["fixed_denominators"] == {
        "f0_screen_rows": 1_152,
        "f1_episode_rows": 112,
        "f2_episode_rows": 96,
    }
    assert report["incident_counts"] == {
        "f2_model_output_failures": 0,
        "f2_feedback_output_failures": 0,
    }

    def artifact_keys(value):
        if isinstance(value, dict):
            return set(value) | set().union(*(artifact_keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(artifact_keys(item) for item in value))
        return set()

    assert artifact_keys(report).isdisjoint(
        {"roots", "rgb", "latents", "trajectories", "levels", "decisions", "root_id", "row_id"}
    )
    assert report["compute_ledger"]["scope"] == "f2_only"
    assert report["compute_ledger"]["f2"]["episode_rows"] == 96
    challenger_traces = make_traces(
        f2_roster,
        root_plan,
        failing_methods=("exhaustive_h3_mean4",),
        logical_nodes_by_method=node_cost,
    )
    challenger_report = build_development_report(
        f2_traces=challenger_traces,
        f2_roster=f2_roster,
        root_plan=root_plan,
        model_manifest=model_manifest,
        population_commitment=population_commitment,
        family_lock=family_lock,
        top2_lock=top2,
    )
    assert challenger_report["development_winner"] == top2["top2_challenger_ids"][0]
    assert challenger_report["result_state"] == "CHALLENGER_SELECTED_CONSISTENTLY"
    assert (
        challenger_report["paired_completion_intervals_vs_h3"][top2["top2_challenger_ids"][0]][
            "ci_lower"
        ]
        > 0
    )
    assert top2["top2_challenger_ids"][0] == "aspiration_history_h3"
    feedback_failure_traces = copy.deepcopy(challenger_traces)
    affected = next(
        trace for trace in feedback_failure_traces if trace["method_id"] == "aspiration_history_h3"
    )
    decision = affected["levels"][0]["decisions"][0]
    decision["feedback_output_failure"] = True
    decision["feedback_failure_reason"] = "ASPIRATION_OUTPUT_INVALID: registered test incident"
    decision["feedback_readout_count"] = 1
    uncertain_report = build_development_report(
        f2_traces=feedback_failure_traces,
        f2_roster=f2_roster,
        root_plan=root_plan,
        model_manifest=model_manifest,
        population_commitment=population_commitment,
        family_lock=family_lock,
        top2_lock=top2,
    )
    assert uncertain_report["development_winner"] == "aspiration_history_h3"
    assert uncertain_report["result_state"] == "CHALLENGER_SELECTED_WITH_HIGH_UNCERTAINTY"
    assert uncertain_report["incident_counts"]["f2_feedback_output_failures"] == 1


def test_trace_tampering_and_incomplete_denominator_fail_closed(
    root_plan, population_commitment, model_manifest, family_lock
) -> None:
    roster = build_f1_roster(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
    )
    traces = make_traces(roster, root_plan)
    with pytest.raises(ContractError):
        replay_trace_set(
            traces[:-1],
            roster=roster,
            root_plan=root_plan,
            model_manifest=model_manifest,
            phase="f1",
        )
    tampered = copy.deepcopy(traces)
    tampered[0]["levels"][0]["decisions"][0]["executed_action"] = 4
    with pytest.raises(ContractError):
        replay_trace_set(
            tampered,
            roster=roster,
            root_plan=root_plan,
            model_manifest=model_manifest,
            phase="f1",
        )


def test_roster_shape_rejects_method_substitution(
    root_plan, population_commitment, model_manifest, family_lock
) -> None:
    roster = build_f1_roster(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
        family_lock=family_lock,
    )
    broken = copy.deepcopy(roster)
    broken["rows"][0]["method_id"] = "not_registered"
    broken["roster_sha256"] = canonical_sha256(
        {key: value for key, value in broken.items() if key != "roster_sha256"}
    )
    with pytest.raises(ContractError):
        validate_roster_shape(broken, phase="f1")
