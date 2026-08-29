from __future__ import annotations

from collections import Counter
from dataclasses import replace

from switchdoor_three_level.layouts import TRANSFORMS
from switchdoor_three_level.model import Action

from switchdoor_stage5.design import build_formal_schedule
from switchdoor_stage5.history import (
    BRIDGE_TEMPLATE,
    DELAYED_TEMPLATES,
    audit_history_templates,
    build_history_twins,
    experiment_a_registered_semantic_signatures,
    reader_prompt_sha256,
    semantic_signature,
)
from switchdoor_stage5.population import (
    audit_population,
    decision_cell_count,
    evaluation_cell_assignment,
    evaluation_cell_records,
    excluded_l3_orbits,
    formal_registry,
    population_semantic_sha256,
)


def test_delayed_histories_are_real_paired_and_new_semantics() -> None:
    legacy = experiment_a_registered_semantic_signatures()
    assert len(legacy) == 10
    signatures: set[str] = set()
    for template in DELAYED_TEMPLATES:
        same, cross = build_history_twins(template)
        assert same.pre_events == cross.pre_events
        assert same.pre_rgb_sha256 == cross.pre_rgb_sha256
        assert same.actions == cross.actions
        assert not any(event.informative for event in same.pre_events)
        assert not any(event.informative for event in cross.pre_events)
        assert sum(event.informative for event in same.post_events) == 1
        assert sum(event.informative for event in cross.post_events) == 1
        assert same.post_events[-1].implied_rule().value == "SAME_COLOR"
        assert cross.post_events[-1].implied_rule().value == "CROSS_COLOR"
        assert same.actions[-3:] == (
            Action.MOVE_RIGHT,
            Action.MOVE_RIGHT,
            Action.INTERACT,
        )
        distractors = same.pre_events[: len(template.distractor_actions)]
        assert any(event.movement_changed for event in distractors)
        assert any(not event.movement_changed for event in distractors)
        signatures.update(
            (
                semantic_signature(same.pre_events),
                semantic_signature(same.post_events),
                semantic_signature(cross.post_events),
            )
        )
    assert len(signatures) == 48
    assert not signatures & legacy


def test_signature_normalizes_only_event_id_and_bridge_may_be_legacy() -> None:
    same, _cross = build_history_twins(DELAYED_TEMPLATES[0])
    renamed = tuple(
        replace(event, event_id=f"alternate:{index}")
        for index, event in enumerate(same.post_events)
    )
    assert semantic_signature(renamed) == semantic_signature(same.post_events)
    assert reader_prompt_sha256(renamed) != reader_prompt_sha256(same.post_events)
    changed_action = (
        replace(same.post_events[0], action=Action.INTERACT.value),
    ) + same.post_events[1:]
    assert semantic_signature(changed_action) != semantic_signature(same.post_events)

    bridge_same, bridge_cross = build_history_twins(BRIDGE_TEMPLATE)
    assert bridge_same.actions == (
        Action.MOVE_RIGHT,
        Action.MOVE_RIGHT,
        Action.INTERACT,
    )
    assert bridge_same.pre_events == bridge_cross.pre_events
    assert audit_history_templates()["delayed_experiment_a_overlap"] == 0


def test_formal_population_is_fresh_and_assignments_are_exactly_balanced() -> None:
    assignments = formal_registry()
    assert len(assignments) == 64
    assert len({item.root_id for item in assignments}) == 64
    assert len({item.canonical_rows for item in assignments}) == 64
    assert not {item.canonical_rows for item in assignments} & excluded_l3_orbits()
    assert all(item.root.fork_switches == ("red", "blue") for item in assignments)

    assert Counter(item.evaluation_transform for item in assignments) == Counter(
        {transform: 8 for transform in TRANSFORMS}
    )
    assert Counter(
        (item.evaluation_transform, item.evaluation_context_id) for item in assignments
    ) == Counter(
        {
            (transform, context): 4
            for transform in TRANSFORMS
            for context in ("red_switch_closed", "blue_switch_closed")
        }
    )
    assert Counter(item.history_template_id for item in assignments) == Counter(
        {template.template_id: 4 for template in DELAYED_TEMPLATES}
    )
    assert evaluation_cell_assignment(0) is assignments[0]
    assert evaluation_cell_assignment(assignments[-1].root_id) is assignments[-1]
    assert population_semantic_sha256() == population_semantic_sha256()


def test_every_root_replays_eight_qualified_cells_and_one_formal_pair() -> None:
    assignments = formal_registry()
    for assignment in assignments:
        assert decision_cell_count(assignment.root) == 8
        rows = evaluation_cell_records(assignment)
        assert len(rows) == 10
        assert {row["mapping"] for row in rows} == {"same_color", "cross_color"}
        assert {row["action"] for row in rows} == {action.value for action in Action}
        assert {row["transform"] for row in rows} == {assignment.evaluation_transform}
        assert {row["context_id"] for row in rows} == {assignment.evaluation_context_id}
        assert len({row["gold_action"] for row in rows if row["mapping"] == "same_color"}) == 1
        assert len({row["gold_action"] for row in rows if row["mapping"] == "cross_color"}) == 1

    report = audit_population(replay_all_causal_cubes=False)
    assert report["formal_roots"] == 64
    assert report["canonical_overlap"] == 0
    assert report["learned_score_used_for_selection"] is False
    assert len(build_formal_schedule(assignments)) == 64 * 2 * 6
