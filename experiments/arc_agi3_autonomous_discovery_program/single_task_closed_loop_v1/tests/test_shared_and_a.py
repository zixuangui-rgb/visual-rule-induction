from __future__ import annotations

import json

import pytest
from switchdoor_three_level.config import load_config
from switchdoor_three_level.layouts import TRANSFORMS, materialize_level, materialize_levels
from switchdoor_three_level.model import Action, Rule, SwitchMapping, initial_state, step
from switchdoor_three_level.render import render_rgb

from switchdoor_ab.contracts import (
    ContractError,
    DoorEffect,
    Event,
    ReaderProposal,
    RuleBelief,
    TypedRule,
    verify_proposal,
)
from switchdoor_ab.experiment_a import (
    ExperimentAArm,
    history_swap_assay,
    run_experiment_a_episode,
    typed_rule_flip_assay,
)
from switchdoor_ab.parser import PublicRGBParser
from switchdoor_ab.planning import choose_action
from switchdoor_ab.reader import (
    FunctionReader,
    GroundTruthScriptedReader,
    load_reader_jsonl,
    parse_reader_output,
    write_reader_jsonl,
)
from switchdoor_ab.reader_data import build_public_reader_examples, validate_reader_examples
from switchdoor_ab.stats import (
    deterministic_query_census,
    finite_function_census,
    full_vs_reset_root_differences,
    root_first_paired_bootstrap,
    wilson_interval,
)
from switchdoor_ab.topology import registry


def _specs(seed: int = 17):
    return tuple(level.spec for level in materialize_levels(load_config(), seed))


def test_public_rgb_parser_recovers_all_registered_transforms_and_door_changes() -> None:
    config = load_config()
    parser = PublicRGBParser.registered()
    for level_config in config["levels"]:
        for transform in TRANSFORMS:
            level = materialize_level(level_config, transform)
            state = initial_state(level.spec)
            initial_rgb = render_rgb(level.spec, state, config["render"])
            parsed = parser.parse_initial(initial_rgb)
            assert parsed.layout.spec == level.spec
            assert parsed.state == state

            route_rule = Rule(SwitchMapping.SAME_COLOR)
            # Move with exact BFS in the test only, then observe an opened door.
            from switchdoor_ab.planning import movement_plan

            route = movement_plan(level.spec, state, level.spec.red_switch)
            assert route is not None
            for action in route:
                state = step(level.spec, state, action, route_rule)
            state = step(level.spec, state, Action.INTERACT, route_rule)
            current_rgb = render_rgb(level.spec, state, config["render"])
            current = parser.parse(current_rgb, parsed.layout)
            assert current.state == state
            assert current.state.red_door_open


def test_reader_schema_grounding_and_belief_fail_closed() -> None:
    factual = Event("e1", "INTERACT", "red", DoorEffect.OPEN_BLUE, "CONTINUE", False)
    correct = ReaderProposal(TypedRule.CROSS_COLOR, ("e1",), ())
    assert verify_proposal(correct, (factual,)).accepted

    wrong = ReaderProposal(TypedRule.SAME_COLOR, ("e1",), ())
    verification = verify_proposal(wrong, (factual,))
    assert not verification.accepted
    belief = RuleBelief()
    belief.apply(wrong, (factual,))
    assert belief.mapping is TypedRule.UNKNOWN

    invented = ReaderProposal(TypedRule.CROSS_COLOR, ("not_real",), ())
    assert not verify_proposal(invented, (factual,)).accepted
    unknown_with_citation = ReaderProposal(TypedRule.UNKNOWN, (), ("e1",))
    assert not verify_proposal(unknown_with_citation, (factual,)).accepted
    with pytest.raises(ContractError, match="fields differ"):
        parse_reader_output(
            json.dumps(
                {
                    "mapping": "CROSS_COLOR",
                    "supporting_event_ids": ["e1"],
                    "contradicting_event_ids": [],
                    "confidence": 1.0,
                }
            )
        )


def test_reader_dataset_is_balanced_root_grouped_and_round_trips(tmp_path) -> None:
    examples = build_public_reader_examples(
        registry("development")[:2],
        "development",
        d4_seed=123,
    )
    assert len(examples) == 8
    assert {example.target.mapping for example in examples} == set(TypedRule)
    assert {example.view_id for example in examples} == {
        "pre_evidence_unknown",
        "noop_unknown",
        "same_color_informative",
        "cross_color_informative",
    }
    path = tmp_path / "reader.jsonl"
    digest = write_reader_jsonl(path, examples)
    assert len(digest) == 64
    loaded = load_reader_jsonl(path, expected_split="development")
    assert [example.to_json() for example in loaded] == [example.to_json() for example in examples]
    assert all(
        "root_id"
        not in __import__("switchdoor_ab.reader", fromlist=["reader_prompt"]).reader_prompt(
            example.events
        )
        for example in examples
    )
    for root_id in {example.root_id for example in examples}:
        views = {example.view_id: example for example in examples if example.root_id == root_id}
        same = views["same_color_informative"].events
        cross = views["cross_color_informative"].events
        assert same[:-1] == cross[:-1]
        assert len(views["noop_unknown"].events) == 1
        assert views["noop_unknown"].events[0].agent_on_switch is None
        assert views["noop_unknown"].events[0].action == Action.INTERACT.value
        assert not any(event.informative for event in same[:-1])
        assert same[-1].implied_rule() is TypedRule.SAME_COLOR
        assert cross[-1].implied_rule() is TypedRule.CROSS_COLOR

    with pytest.raises(ContractError, match="denominator mismatch"):
        validate_reader_examples(
            examples[:-1],
            expected_root_ids={root.root_id for root in registry("development")[:2]},
            expected_split="development",
        )


@pytest.mark.parametrize("mapping", ["same_color", "cross_color"])
def test_experiment_a_all_arms_close_three_level_denominator(mapping: str) -> None:
    reader = GroundTruthScriptedReader()
    results = {}
    for arm in ExperimentAArm:
        results[arm] = run_experiment_a_episode(
            root_id="smoke-root",
            specs=_specs(),
            mapping=mapping,
            model_seed=0,
            arm=arm,
            reader=None if arm is ExperimentAArm.ORACLE_RULE else reader,
        )
        assert len(results[arm].levels) == 3
        assert all(level.completed for level in results[arm].levels)
        assert all(level.actions <= level.action_cap for level in results[arm].levels)
        assert all(len(trace.before_rgb_sha256) == 64 for trace in results[arm].traces)
        assert results[arm].levels[0].first_effective_switch == "red"
        if arm is ExperimentAArm.ORACLE_RULE:
            assert not results[arm].reader_calls
        else:
            assert len(results[arm].reader_calls) == 2
            assert all(call.point.startswith("L1:") for call in results[arm].reader_calls)

    assert (
        results[ExperimentAArm.LEVEL_RESET].primary_cost_l2_l3
        >= results[ExperimentAArm.FULL_CARRY].primary_cost_l2_l3
    )
    assert (
        results[ExperimentAArm.ORACLE_RULE].primary_cost_l2_l3
        <= results[ExperimentAArm.FULL_CARRY].primary_cost_l2_l3
    )


def test_malformed_reader_output_is_retained_and_unknown_policy_remains_explicit() -> None:
    result = run_experiment_a_episode(
        root_id="malformed-root",
        specs=_specs(23),
        mapping="cross_color",
        model_seed=0,
        arm=ExperimentAArm.FULL_CARRY,
        reader=FunctionReader(lambda _events: "not-json"),
    )
    assert len(result.levels) == 3
    assert sum(level.reader_output_failures for level in result.levels) > 0
    assert len(result.reader_calls) == 2
    # Model failure is scored, never silently repaired to the true rule.
    assert all(
        trace.belief_after == "UNKNOWN" for trace in result.traces if trace.reader_call is not None
    )


def test_full_carry_old_level_probes_do_not_pollute_unknown_planner() -> None:
    results = {}
    for arm in (ExperimentAArm.FULL_CARRY, ExperimentAArm.LEVEL_RESET):
        results[arm] = run_experiment_a_episode(
            root_id="unknown-local-probes",
            specs=_specs(23),
            mapping="cross_color",
            model_seed=0,
            arm=arm,
            reader=FunctionReader(lambda _events: "not-json"),
        )
        assert all(level.completed for level in results[arm].levels)
    assert results[ExperimentAArm.FULL_CARRY].primary_cost_l2_l3 == pytest.approx(
        results[ExperimentAArm.LEVEL_RESET].primary_cost_l2_l3
    )


def test_registered_history_and_rule_interventions_flip_direction() -> None:
    examples = build_public_reader_examples(
        registry("development")[:1],
        "development",
        d4_seed=123,
    )
    views = {example.view_id: example for example in examples}
    history = history_swap_assay(
        GroundTruthScriptedReader(),
        same_history=views["same_color_informative"].events,
        cross_history=views["cross_color_informative"].events,
    )
    assert history["directional_flip"] is True
    flip = typed_rule_flip_assay(_specs()[1])
    assert flip["prediction_flip"] is True
    assert flip["action_branch_flip"] is True


def test_unknown_planner_does_not_compile_an_implicit_default_rule() -> None:
    spec = _specs()[1]
    state = initial_state(spec)
    action = choose_action(spec, state, TypedRule.UNKNOWN, ())
    assert action in set(Action)
    with pytest.raises(ContractError, match="UNKNOWN"):
        from switchdoor_ab.planning import shortest_plan_from_state

        shortest_plan_from_state(spec, state, TypedRule.UNKNOWN)


def test_root_first_statistics_require_matched_replicates() -> None:
    rows = []
    for root, full, reset in (("r1", 1.0, 1.5), ("r2", 1.2, 1.6)):
        for arm, cost in (("full_carry", full), ("level_reset", reset)):
            for mapping in ("same_color", "cross_color"):
                for seed in (0, 1, 2):
                    rows.append(
                        {
                            "root_id": root,
                            "arm": arm,
                            "mapping": mapping,
                            "model_seed": seed,
                            "primary_cost_l2_l3": cost,
                        }
                    )
    differences = full_vs_reset_root_differences(rows)
    assert differences == pytest.approx({"r1": 0.5, "r2": 0.4})
    interval = root_first_paired_bootstrap(differences, draws=1000, seed=1)
    assert interval["independent_roots_n"] == 2
    assert interval["mean_paired_difference"] == pytest.approx(0.45)
    lower, upper = wilson_interval(5, 10)
    assert 0 < lower < 0.5 < upper < 1

    rows.pop()
    with pytest.raises(ContractError, match="mismatched"):
        full_vs_reset_root_differences(rows)


def test_finite_census_deduplicates_signatures_and_retains_failed_repeats() -> None:
    census = finite_function_census(
        {
            "0": {"sig-a": [True, True], "sig-b": [True, False]},
            "1": {"sig-a": [True], "sig-b": [True]},
        }
    )
    assert census["unique_model_visible_signatures"] == 2
    assert census["sampling_interval"] is None
    assert census["per_model_seed"]["0"]["exact_signatures"] == 1
    assert census["per_model_seed"]["0"]["nonunanimous_signatures"] == ["sig-b"]
    assert census["per_model_seed"]["1"]["exact_signatures"] == 2

    deterministic = deterministic_query_census({"q1": True, "q2": False})
    assert deterministic == {
        "scope": "finite_registered_deterministic_query_census",
        "exact_queries": 1,
        "registered_queries": 2,
        "exact_rate": 0.5,
        "sampling_interval": None,
    }
