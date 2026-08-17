from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import switchdoor_action_jepa_v4.cli as cli_module
from switchdoor_action_jepa_v4.config import ContractError, load_config
from switchdoor_action_jepa_v4.data import (
    CONTEXT_PRIORS,
    _cell_schedule,
    _domain_seed,
    _motif_schedule,
    assert_pre_evidence_twin_invariance,
    context_prior,
    generate_root_records,
    level_start_event,
    model_facing_event,
    rollout_public_policy,
    same_target_donor_map,
    stable_seeded_choice,
    validate_root_layout_labels,
    validate_target_twin_weights,
)
from switchdoor_action_jepa_v4.encoder import (
    EVENT_FEATURE_DIM,
    FrameSpec,
    FrozenSourceBundle,
    LazyFeatureCache,
    cache_events,
    frame_specs_for_event,
    shared_encoder_identity,
)
from switchdoor_action_jepa_v4.env import (
    ButtonPosition,
    TargetColor,
    Topology,
    _button_matches,
    _transform,
    clairvoyant_plan,
    classify_button_position,
    initial_state,
    layout_from_dict,
    layout_orbit_key,
    legacy_layout_orbit_key,
    matching_topologies,
    optimal_intent_mask,
    reached_goal,
    render_png,
    state_to_dict,
    step,
    teacher_intent_costs,
    teacher_intent_q,
)
from switchdoor_action_jepa_v4.evaluate import (
    FrozenScoreCache,
    _ArtifactShardStore,
    _cached_artifact_records,
    _condition_root_means,
    _level_row,
    _load_dagger_shard,
    _neutralize_predictor_features,
    _registered_panel_descriptives,
    _root_metric,
    _row_trace,
    _validate_panel_keys,
    _validate_scored_rows,
    _write_dagger_shard,
    score_event_audit,
    select_baseline,
)
from switchdoor_action_jepa_v4.models import FrozenSourceGuard, state_dict_sha256
from switchdoor_action_jepa_v4.train import (
    BalancedRootBatchSampler,
    _validate_dagger_storage_receipt,
    validate_training_storage_receipt,
)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def roots(config):
    return generate_root_records(
        config,
        split="confirmation",
        used_orbits=set(),
        prior_legacy_orbits=set(),
        limit=4,
    )


def test_domain_separated_schedules_do_not_consume_layout_rng(config):
    seed = int(config["data"]["splits"]["confirmation"]["generation_seed"])
    schedule_a = _cell_schedule(
        config,
        "confirmation",
        random.Random(_domain_seed(seed, "composition-schedule")),
    )
    motifs_a = _motif_schedule(
        [triple for _, triple in schedule_a],
        random.Random(_domain_seed(seed, "motif-schedule")),
    )
    layout_rng = random.Random(_domain_seed(seed, "layout-proposals"))
    for _ in range(100_000):
        layout_rng.random()
    schedule_b = _cell_schedule(
        config,
        "confirmation",
        random.Random(_domain_seed(seed, "composition-schedule")),
    )
    motifs_b = _motif_schedule(
        [triple for _, triple in schedule_b],
        random.Random(_domain_seed(seed, "motif-schedule")),
    )
    assert schedule_a == schedule_b
    assert motifs_a == motifs_b


def test_motif_is_balanced_inside_every_exact_triple(config):
    schedule = _cell_schedule(config, "confirmation", random.Random(7))
    motifs = _motif_schedule([triple for _, triple in schedule], random.Random(8))
    counts = {}
    for (_cell, triple), motif in zip(schedule, motifs, strict=True):
        counts.setdefault(triple, {name: 0 for name in context_prior.__globals__["CONTEXT_PRIORS"]})
        counts[triple][motif] += 1
    assert all(max(value.values()) - min(value.values()) <= 1 for value in counts.values())


def test_registered_full_schedules_balance_motifs_per_triple_and_split(config):
    for split in ("train", "selection", "confirmation"):
        seed = int(config["data"]["splits"][split]["generation_seed"])
        schedule = _cell_schedule(
            config,
            split,
            random.Random(_domain_seed(seed, "composition-schedule")),
        )
        motifs = _motif_schedule(
            [triple for _cell, triple in schedule],
            random.Random(_domain_seed(seed, "motif-schedule")),
        )
        assert len(schedule) == int(config["data"]["splits"][split]["root_count"])
        global_counts = Counter(motifs)
        assert set(global_counts) == set(CONTEXT_PRIORS)
        assert max(global_counts.values()) - min(global_counts.values()) <= 1
        per_triple = {}
        formal = {}
        for (cell, triple), motif in zip(schedule, motifs, strict=True):
            per_triple.setdefault(triple, {name: 0 for name in CONTEXT_PRIORS})[motif] += 1
            if cell == "C-Compose":
                formal.setdefault(triple, {name: 0 for name in CONTEXT_PRIORS})[motif] += 1
        assert all(
            max(counts.values()) - min(counts.values()) <= 1 for counts in per_triple.values()
        )
        if split in {"selection", "confirmation"}:
            assert len(formal) == 18
            assert all(set(counts.values()) == {5} for counts in formal.values())


def test_layout_matches_unique_button_and_topology_factor(roots, config):
    maximum = int(config["data"]["maximum_extra_walls"])
    for root in roots:
        for level in root["levels"]:
            layout = layout_from_dict(level["layout"])
            assert (
                classify_button_position(layout).value == root["factor_triple"]["button_position"]
            )
            assert matching_topologies(layout, maximum_extra_walls=maximum) == (
                Topology(root["factor_triple"]["topology"]),
            )


def test_every_level_render_label_is_bound_to_its_complete_root(roots):
    root = roots[0]
    layout = layout_from_dict(root["levels"][0]["layout"])
    validate_root_layout_labels(root, layout)
    changed = replace(
        layout, context_motif="single_dot" if layout.context_motif != "single_dot" else "double_bar"
    )
    with pytest.raises(ContractError):
        validate_root_layout_labels(root, changed)


def test_button_factor_predicates_are_mutually_exclusive():
    for start in range(7):
        for door in range(7):
            matches = [
                factor
                for factor in ButtonPosition
                if _button_matches(factor, start_distance=start, door_distance=door)
            ]
            assert len(matches) <= 1


def _transform_layout(layout, transform_id):
    return replace(
        layout,
        walls=frozenset(_transform(position, transform_id) for position in layout.walls),
        start=_transform(layout.start, transform_id),
        button=_transform(layout.button, transform_id),
        door=_transform(layout.door, transform_id),
        green_goal=_transform(layout.green_goal, transform_id),
        blue_goal=_transform(layout.blue_goal, transform_id),
    )


def test_d4_orbit_includes_start_and_is_transform_invariant(roots):
    layout = layout_from_dict(roots[0]["levels"][0]["layout"])
    assert all(
        layout_orbit_key(_transform_layout(layout, transform)) == layout_orbit_key(layout)
        for transform in range(8)
    )
    alternatives = [
        position
        for position in sorted(layout.walls.symmetric_difference(set()))
        if position not in layout.walls
    ]
    _ = alternatives
    floor = [
        position
        for row in range(1, 6)
        for col in range(1, 6)
        if (position := type(layout.start)(row, col)) not in layout.walls
        and position not in {layout.button, layout.door, layout.green_goal, layout.blue_goal}
    ]
    changed = next(candidate for candidate in floor if candidate != layout.start)
    assert layout_orbit_key(replace(layout, start=changed)) != layout_orbit_key(layout)


def test_predecessor_orbit_key_exactly_matches_v33_recipe(roots):
    import sys

    sibling = (
        Path(__file__).resolve().parents[2] / "switchdoor_action_jepa_v3_3_noisy_history" / "src"
    )
    sys.path.insert(0, str(sibling))
    try:
        from switchdoor_action_jepa_v3_3.env import (
            Layout as OldLayout,
        )
        from switchdoor_action_jepa_v3_3.env import (
            Position as OldPosition,
        )
        from switchdoor_action_jepa_v3_3.env import (
            layout_orbit_key as old_key,
        )
    finally:
        sys.path.remove(str(sibling))
    layout = layout_from_dict(roots[0]["levels"][0]["layout"])

    def position(value):
        return OldPosition(value.row, value.col)

    old = OldLayout(
        frozenset(position(value) for value in layout.walls),
        position(layout.start),
        position(layout.button),
        position(layout.door),
        position(layout.green_goal),
        position(layout.blue_goal),
    )
    assert legacy_layout_orbit_key(layout) == old_key(old)


def test_teacher_q_is_negative_cost_and_target_private_bit_independent(roots):
    layout = layout_from_dict(roots[0]["levels"][0]["layout"])
    state = initial_state(layout)
    costs = teacher_intent_costs(layout, state, (0.75, 0.25))
    q = teacher_intent_q(layout, state, (0.75, 0.25))
    assert q == pytest.approx(tuple(-value for value in costs))
    assert optimal_intent_mask(q)[int(np.argmax(q))]


def test_resolved_teacher_uniquely_prefers_factual_target(roots):
    layout = layout_from_dict(roots[0]["levels"][0]["layout"])
    state = initial_state(layout)
    q_green = teacher_intent_q(layout, state, (1.0, 0.0))
    q_blue = teacher_intent_q(layout, state, (0.0, 1.0))
    assert q_green[0] > q_green[1]
    assert q_blue[1] > q_blue[0]
    assert optimal_intent_mask(q_green) == (True, False)
    assert optimal_intent_mask(q_blue) == (False, True)


def test_target_twins_are_byte_identical_and_teacher_identical_before_feedback(roots, config):
    root = roots[0]
    green = rollout_public_policy(root, TargetColor.GREEN, policy="random", config=config)
    blue = rollout_public_policy(root, TargetColor.BLUE, policy="random", config=config)
    assert assert_pre_evidence_twin_invariance(green, blue) > 0
    first_green, first_blue = green[0], blue[0]
    assert first_green["frame_id"] == first_blue["frame_id"]
    assert first_green["teacher_q"] == first_blue["teacher_q"]
    layout = layout_from_dict(root["levels"][0]["layout"])
    state = initial_state(layout)
    assert render_png(layout, state) == render_png(layout, state)


def test_target_twin_weights_must_match_motif_not_merely_sum_to_one(roots):
    validate_target_twin_weights(roots[0])
    mutated = copy.deepcopy(roots[0])
    mutated["target_twin_weights"] = {"green": 0.9, "blue": 0.1}
    with pytest.raises(ContractError):
        validate_target_twin_weights(mutated)


def test_pre_evidence_is_monotone_across_the_complete_root(roots, config):
    events = rollout_public_policy(roots[0], TargetColor.GREEN, policy="try_both", config=config)
    masks = [bool(event["pre_evidence_mask"]) for event in events]
    first_false = masks.index(False)
    assert all(masks[:first_false])
    assert not any(masks[first_false:])


def test_model_facing_event_is_strict_whitelist(roots):
    event = level_start_event(
        roots[0],
        level_index=1,
        posterior=context_prior(roots[0]["context_motif"]),
        target=TargetColor.GREEN,
    )
    assert model_facing_event(event) == {"action": 5, "status_index": 0, "level_boundary": 1}
    event["private_target_shortcut"] = 1
    assert "private_target_shortcut" not in model_facing_event(event)


def test_seeded_choices_are_twin_invariant_and_seed_sensitive():
    same = [stable_seeded_choice(11, "random", (f"root-{i}", 1, 0), (0, 1)) for i in range(32)]
    changed = [stable_seeded_choice(12, "random", (f"root-{i}", 1, 0), (0, 1)) for i in range(32)]
    assert same == [
        stable_seeded_choice(11, "random", (f"root-{i}", 1, 0), (0, 1)) for i in range(32)
    ]
    assert same != changed


def test_no_predictor_neutralizes_every_predictor_dependent_slot(config):
    indices = config["evaluation"]["no_predictor_neutralized_candidate_indices"]
    first = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]])
    changed = torch.tensor([[9.0, 8.0, 7.0, 6.0, 5.0, 6.0, 7.0, 8.0]])
    first_masked = _neutralize_predictor_features(first, indices)
    changed_masked = _neutralize_predictor_features(changed, indices)
    assert torch.equal(first_masked, changed_masked)
    assert torch.equal(first_masked[..., 5:], first[..., 5:])


def test_donor_mapping_is_nonoverlapping_bidirectional():
    rows = [{"root_id": f"r{i}", "composition_cell": "C-Compose"} for i in range(6)]
    mapping = same_target_donor_map(rows)
    assert all(mapping[mapping[root]] == root and mapping[root] != root for root in mapping)
    with pytest.raises(ContractError):
        same_target_donor_map(rows[:-1])


def _metric_row(target, value, repetition=0):
    return {
        "condition": "random",
        "root_id": "r",
        "training_seed": 1,
        "source_seed": 11,
        "target_index": target,
        "target_weight": 0.5,
        "level_index": 1,
        "repetition": repetition,
        "l1_discovery_auc": value,
    }


def test_root_estimand_weights_twins_before_repetitions():
    rows = [_metric_row(0, 1.0)] + [_metric_row(1, 0.0, index) for index in range(3)]
    assert _condition_root_means(rows, "l1_discovery_auc")["random"] == pytest.approx(0.5)
    assert _root_metric(
        rows,
        condition="random",
        metric="l1_discovery_auc",
        levels={1},
    )["r"] == pytest.approx(0.5)


def test_baseline_selection_uses_only_exact_numeric_ties():
    rows = []
    for condition, value in {
        "random": 0.5,
        "nearest": 0.5 + 1e-13,
        "count_novelty": 0.4,
        "try_both": 0.3,
    }.items():
        for target in range(2):
            rows.append(
                {
                    **_metric_row(target, value),
                    "condition": condition,
                    "split": "selection",
                    "composition_cell": "C-Compose",
                    "successor_mode": "predicted",
                    "view": "canonical",
                    "panel": "formal",
                }
            )
    assert (
        select_baseline(rows, ("random", "nearest", "count_novelty", "try_both"))["winner"]
        == "nearest"
    )


def test_panel_grid_comes_from_manifest_and_rejects_missing_or_duplicate():
    config = {
        "evaluation": {
            "conditions": ["nearest"],
            "condition_level_scope": {"default": [1, 2, 3, 4, 5]},
            "evaluation_repetitions": {"random": 8},
            "registered_panels": {
                "formal": {
                    "split": "confirmation",
                    "cell": "C-Compose",
                    "view": "canonical",
                    "successor_mode": "predicted",
                    "conditions": ["nearest"],
                }
            },
        },
        "training": {"seeds": [1]},
        "source_bindings": {"v3_3": {"v4_seed_to_source_seed": {"1": 11}}},
        "data": {"splits": {"confirmation": {"composition_cells": {"C-Compose": 1}}}},
    }
    roots = [{"root_id": "r", "split": "confirmation", "composition_cell": "C-Compose"}]
    rows = []
    for target in range(2):
        for level in range(1, 6):
            rows.append(
                {
                    "root_id": "r",
                    "split": "confirmation",
                    "composition_cell": "C-Compose",
                    "target_index": target,
                    "level_index": level,
                    "training_seed": 1,
                    "source_seed": 11,
                    "repetition": 0,
                    "condition": "nearest",
                    "successor_mode": "predicted",
                    "view": "canonical",
                    "panel": "formal",
                }
            )
    assert _validate_panel_keys(rows, roots=roots, config=config, selected_baseline="nearest") == {
        "formal": 10
    }
    with pytest.raises(ContractError):
        _validate_panel_keys(rows[:-1], roots=roots, config=config, selected_baseline="nearest")
    with pytest.raises(ContractError):
        _validate_panel_keys(
            rows + [copy.deepcopy(rows[0])], roots=roots, config=config, selected_baseline="nearest"
        )
    wrong_panel = copy.deepcopy(rows)
    wrong_panel[0]["panel"] = "renamed"
    with pytest.raises(ContractError):
        _validate_panel_keys(wrong_panel, roots=roots, config=config, selected_baseline="nearest")


def _clairvoyant_metric_row(root, target, level_index=1):
    layout = layout_from_dict(root["levels"][level_index - 1]["layout"])
    state = initial_state(layout)
    actions = clairvoyant_plan(layout, state, target)
    trace = []
    first_step = None
    first_color = None
    for step_index, action in enumerate(actions, 1):
        before = state
        state = step(layout, state, action, target)
        observed = reached_goal(layout, before, state)
        if observed is not None and first_step is None:
            first_step, first_color = step_index, observed.value
        trace.append(
            {
                "step": step_index,
                "before_state": state_to_dict(before),
                "after_state": state_to_dict(state),
                "action": int(action),
                "status": "WIN" if state.terminated else "CONTINUE",
                "reached_goal": None if observed is None else observed.value,
                "oracle_exact": True,
            }
        )
    return _level_row(
        root,
        target,
        training_seed=1,
        source_seed=11,
        condition="clairvoyant_oracle",
        successor_mode="predicted",
        view="canonical",
        level_index=level_index,
        success=True,
        steps=len(actions),
        cap=int(root["action_cap_per_level"]),
        oracle_steps=len(actions),
        first_feedback_step=len(actions) if first_step is None else first_step,
        first_reached_color=first_color,
        repetition=0,
        trace=trace,
    )


def test_scored_metrics_are_recomputed_from_trace_and_root(roots, config):
    row = _clairvoyant_metric_row(roots[0], TargetColor.GREEN)
    _validate_scored_rows([row], roots=[roots[0]], config=config)
    mutated = copy.deepcopy(row)
    mutated["level_efficiency"] += 0.01
    with pytest.raises(ContractError):
        _validate_scored_rows([mutated], roots=[roots[0]], config=config)
    wrong_weight = copy.deepcopy(row)
    wrong_weight["target_weight"] = 0.9
    with pytest.raises(ContractError):
        _validate_scored_rows([wrong_weight], roots=[roots[0]], config=config)


def test_oracle_controls_are_registered_as_independent_fixed_l2_probes():
    config = {
        "evaluation": {
            "conditions": ["oracle_intent", "oracle_opposite_intent"],
            "condition_level_scope": {
                "default": [1, 2, 3, 4, 5],
                "oracle_intent": [2],
                "oracle_opposite_intent": [2],
            },
            "evaluation_repetitions": {"random": 8},
            "registered_panels": {
                "formal": {
                    "split": "confirmation",
                    "cell": "C-Compose",
                    "view": "canonical",
                    "successor_mode": "predicted",
                    "conditions": ["oracle_intent", "oracle_opposite_intent"],
                }
            },
        },
        "training": {"seeds": [1]},
        "source_bindings": {"v3_3": {"v4_seed_to_source_seed": {"1": 11}}},
        "data": {"splits": {"confirmation": {"composition_cells": {"C-Compose": 1}}}},
    }
    roots = [{"root_id": "r", "split": "confirmation", "composition_cell": "C-Compose"}]
    rows = [
        {
            "root_id": "r",
            "split": "confirmation",
            "composition_cell": "C-Compose",
            "target_index": target,
            "level_index": 2,
            "training_seed": 1,
            "source_seed": 11,
            "repetition": 0,
            "condition": condition,
            "successor_mode": "predicted",
            "view": "canonical",
            "panel": "formal",
        }
        for condition in ("oracle_intent", "oracle_opposite_intent")
        for target in range(2)
    ]
    assert _validate_panel_keys(
        rows,
        roots=roots,
        config=config,
        selected_baseline="nearest",
    ) == {"formal": 4}
    forged_l1 = {**rows[0], "level_index": 1}
    with pytest.raises(ContractError):
        _validate_panel_keys(
            rows + [forged_l1],
            roots=roots,
            config=config,
            selected_baseline="nearest",
        )


def test_event_audit_accepts_stream_and_pairs_only_formal_carry_prefix():
    rows = []
    for target_index in range(2):
        rows.append(
            {
                "panel": "formal_confirmation",
                "split": "confirmation",
                "composition_cell": "C-Compose",
                "successor_mode": "predicted",
                "view": "canonical",
                "root_id": "r",
                "training_seed": 1,
                "source_seed": 11,
                "condition": "carry_all",
                "target_index": target_index,
                "target_weight": 0.5,
                "belief_probability": [0.5, 0.5, 0.0],
                "belief_logits": [0.0, 0.0, -10.0],
                "teacher_posterior": [0.5, 0.5, 0.0],
                "teacher_q": [-2.0, -2.0],
                "teacher_optimal_mask": [True, True],
                "pre_evidence_mask": True,
                "event_supervision_mask": False,
                "event_logits": [0.0] * 6,
                "event_target": -100,
                "level_index": 1,
                "primitive_step": 0,
                "action": 5,
                "status_index": 0,
                "level_boundary": 1,
                "real_event_feature_sha256": "a" * 64,
            }
        )
    result = score_event_audit(iter(rows), tolerance=1e-8)
    assert result["pre_evidence_invariance"] is True
    assert result["paired_pre_evidence_events"] == 1
    assert result["by_condition"]["carry_all"]["root_count"] == 1


def test_audit_shard_reference_is_absolute_panel_bound_and_content_checked(tmp_path):
    store = _ArtifactShardStore(tmp_path / "audit", prefix="trace", records_per_shard=1)
    trace = [{"action": 0, "step": 1}]
    reference = store.add("record", trace)
    reference["panel"] = "formal_confirmation"
    payload = json.dumps(trace, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    row = {
        "panel": "formal_confirmation",
        "trace_artifact": reference,
        "trace_length": 1,
        "trace_sha256": hashlib.sha256(payload).hexdigest(),
    }
    assert Path(reference["path"]).is_absolute()
    assert _row_trace(row) == trace
    wrong_panel = {**row, "panel": "real_next_localization"}
    with pytest.raises(ContractError):
        _row_trace(wrong_panel)
    path = Path(reference["path"])
    path.write_bytes(path.read_bytes() + b"mutation")
    _cached_artifact_records.cache_clear()
    with pytest.raises(ContractError):
        _row_trace(row)


class _FakeT7(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def encode_frame(self, tokens):
        return tokens.mean(dim=1)[:, :128] * self.scale


class _FakeModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.ones(()))


def _fake_source(encoder_tag):
    modules = {
        "predictor": _FakeModule(),
        "t7_reader": _FakeT7(),
        "dual_value": _FakeModule(),
        "history_belief_head": _FakeModule(),
    }
    guard = FrozenSourceGuard.capture(modules)
    return FrozenSourceBundle(
        seed=11,
        predictor=modules["predictor"],
        t7_reader=modules["t7_reader"],
        dual_value=modules["dual_value"],
        history_belief_head=modules["history_belief_head"],
        residual_scale=1.0,
        guard=guard,
        identity={
            "state_sha256": {
                name: state_dict_sha256(module.state_dict()) for name, module in modules.items()
            },
            "checkpoint_file_sha256": "a" * 64,
        },
        encoder_identity={"checkpoint_sha256": encoder_tag, "pool_grid": [7, 7]},
    )


def test_shared_encoder_identity_rejects_cross_seed_backend_mismatch():
    first = _fake_source("same")
    second = replace(first, seed=12)
    identity, digest = shared_encoder_identity({1: first, 2: second})
    assert identity == first.encoder_identity
    assert len(digest) == 64
    changed = replace(second, encoder_identity={"checkpoint_sha256": "different"})
    with pytest.raises(ContractError):
        shared_encoder_identity({1: first, 2: changed})


def test_balanced_sampler_keeps_twins_and_complete_root_passes():
    metadata = {
        "group_ids": [],
        "root_ids": [],
        "strata": [],
        "target_indices": [],
        "target_weights": [],
    }
    for root in range(4):
        for target in range(2):
            metadata["group_ids"].append((root, 1))
            metadata["root_ids"].append(root)
            metadata["strata"].append(root % 2)
            metadata["target_indices"].append(target)
            metadata["target_weights"].append(0.5)

    class Dataset:
        sampling_metadata = metadata

        def __len__(self):
            return 8

    sampler = BalancedRootBatchSampler(Dataset(), root_batch_size=2, updates=2, seed=7)
    batches = list(sampler)
    assert len(batches) == 2
    assert all(len(batch) == 4 for batch in batches)
    assert sorted(index for batch in batches for index in batch) == list(range(8))
    assert sampler.last_receipt["target_twins_kept_together"] is True
    broken = Dataset()
    broken.sampling_metadata = copy.deepcopy(metadata)
    broken.sampling_metadata["target_indices"][1] = 0
    with pytest.raises(ContractError):
        BalancedRootBatchSampler(broken, root_batch_size=2, updates=2, seed=7)


def test_storage_receipts_bind_symbolic_dagger_audits():
    artifacts = [
        {"kind": "trajectory", "path": "/tmp/shard.pt", "sha256": "a" * 64},
        {
            "kind": "frozen_scores",
            "path": "/tmp/scores.jsonl.gz",
            "sha256": "b" * 64,
        },
    ]
    index_rows = [(item["kind"], item["path"], item["sha256"]) for item in artifacts]
    receipt = {
        "backend": "content-digested torch symbolic shards",
        "shard_count": 1,
        "artifact_index_sha256": hashlib.sha256(
            json.dumps(index_rows, separators=(",", ":")).encode()
        ).hexdigest(),
        "rows": 4,
        "student_state_sha256": "c" * 64,
        "shard_size_roots": 2,
        "in_memory_event_roots_upper_bound": 2,
        "artifacts": artifacts,
        "audit_payload": [
            "raw_events_with_teacher_posterior_q_optimal",
            "student_event_and_belief_logits",
            "selector_q_and_selected_intent",
            "executed_action_trace_and_frozen_score_key",
        ],
        "frozen_score_artifact": {
            "path": artifacts[1]["path"],
            "sha256": artifacts[1]["sha256"],
        },
    }
    assert (
        _validate_dagger_storage_receipt(
            receipt,
            root_count=2,
            dataset_rows=4,
            student_state_sha256="c" * 64,
        )["shard_count"]
        == 1
    )
    broken = copy.deepcopy(receipt)
    broken["audit_payload"].pop()
    with pytest.raises(ContractError):
        _validate_dagger_storage_receipt(
            broken,
            root_count=2,
            dataset_rows=4,
            student_state_sha256="c" * 64,
        )

    final = {
        "backend": "bounded deterministic static replay plus content-digested DAgger shards",
        "training_seed": 1,
        "artifact_count": 16,
        "artifact_index_sha256": "d" * 64,
        "static_trajectory_count": 4096 * 5 * 2,
        "dagger_trajectory_count": 4096 * 2 * 8,
        "tensorized_trajectory_count": 0,
        "bounded_memory": True,
        "static_event_lru_limit": 4,
        "dagger_shard_lru_limit": 2,
    }
    validate_training_storage_receipt(final, training_seed=1)
    final["tensorized_trajectory_count"] = 1
    with pytest.raises(ContractError):
        validate_training_storage_receipt(final, training_seed=1)


def test_lazy_cache_is_float32_encoder_namespaced_and_level_start_is_256(roots, tmp_path):
    calls = []

    def encode(paths):
        calls.append(len(paths))
        return np.ones((len(paths), 49, 768), dtype=np.float32)

    event = level_start_event(
        roots[0],
        level_index=1,
        posterior=context_prior(roots[0]["context_motif"]),
        target=TargetColor.GREEN,
    )
    first = LazyFeatureCache(
        base=tmp_path,
        encoder=encode,
        source=_fake_source("first"),
        resolution=448,
        device="cpu",
    )
    feature = first.event_feature(event)
    assert feature.shape == (EVENT_FEATURE_DIM,)
    assert feature.dtype == torch.float32
    before, _after = frame_specs_for_event(event, metaexplorer_view=True)
    assert first._latent_path(before.render(resolution=448)[0]).parent.name == first.encoder_digest
    second = LazyFeatureCache(
        base=tmp_path,
        encoder=encode,
        source=_fake_source("second"),
        resolution=448,
        device="cpu",
    )
    second.event_feature(event)
    assert first.encoder_digest != second.encoder_digest
    assert sum(calls) == 2
    candidate_calls = []

    def candidate_values():
        candidate_calls.append(1)
        return torch.arange(10, dtype=torch.float32).reshape(5, 2)

    expected = first.candidate_target_values("candidate-frame", "predicted", candidate_values)
    reused = first.candidate_target_values("candidate-frame", "predicted", candidate_values)
    assert torch.equal(expected, reused)
    assert len(candidate_calls) == 1
    latent_path = first._latent_path(before.render(resolution=448)[0])
    with latent_path.open("wb") as handle:
        np.save(handle, np.zeros((49, 768), dtype=np.float32), allow_pickle=False)
    # A feature hit avoids the 150KB latent hot path, but the final scientific
    # receipt still force-verifies and catches the mutation.
    assert first.event_feature(event).shape == (EVENT_FEATURE_DIM,)
    with pytest.raises(ContractError):
        first.receipt()


def test_context_blind_changes_only_metaexplorer_frame_spec(roots):
    event = level_start_event(
        roots[0],
        level_index=1,
        posterior=(0.5, 0.5),
        target=TargetColor.GREEN,
        metaexplorer_context_blind=True,
    )
    meta_before, _ = frame_specs_for_event(event, metaexplorer_view=True)
    source_before, _ = frame_specs_for_event(event, metaexplorer_view=False)
    assert meta_before.context_motif_override == "single_dot"
    assert source_before.context_motif_override is None
    assert (
        FrameSpec(source_before.layout, source_before.state).render(resolution=448)[0]
        == source_before.render(resolution=448)[0]
    )


def test_per_trajectory_cache_events_never_builds_cumulative_receipt(roots):
    event = level_start_event(
        roots[0],
        level_index=1,
        posterior=context_prior(roots[0]["context_motif"]),
        target=TargetColor.GREEN,
    )

    class Cache:
        def __init__(self):
            self.ensure_calls = 0

        def ensure(self, specs, *, chunk_size):
            self.ensure_calls += 1
            assert tuple(specs)
            assert chunk_size == 2

        def receipt(self, **_kwargs):
            raise AssertionError("full receipt belongs only at the seed boundary")

    cache = Cache()
    assert cache_events([event], cache=cache, chunk_size=2) == {"real_event_rows": 1}
    assert cache.ensure_calls == 1


def test_frozen_score_cache_rejects_unknown_or_conflicting_score_identity():
    cache = FrozenScoreCache()
    source = _fake_source("first")
    key = cache.record(
        training_seed=1,
        source=source,
        successor_mode="predicted",
        frame_id="frame",
        intent=0,
        scores=torch.arange(5, dtype=torch.float32),
    )
    assert cache.lookup(key) == tuple(float(value) for value in range(5))
    with pytest.raises(ContractError):
        cache.record(
            training_seed=1,
            source=source,
            successor_mode="predicted",
            frame_id="frame",
            intent=0,
            scores=torch.ones(5),
        )
    with pytest.raises(ContractError):
        cache.lookup("forged")


def test_dagger_symbolic_shard_is_content_bound_and_lazy(tmp_path):
    path = tmp_path / "round" / "shard_0000.pt"
    payload = {
        "training_seed": 1,
        "round": 0,
        "student_state_sha256": "a" * 64,
        "trajectory_sha256": "b" * 64,
        "trajectories": {"r:0": [{"action": 5, "level_index": 1}]},
    }
    digest = _write_dagger_shard(path, payload)
    assert _load_dagger_shard(path)["trajectories"] == payload["trajectories"]
    assert len(digest) == 64
    path.write_bytes(path.read_bytes() + b"mutation")
    with pytest.raises(ContractError):
        _load_dagger_shard(path)


def test_cli_train_and_selection_verify_data_before_scientific_work(tmp_path, monkeypatch):
    assert cli_module.build_parser().parse_args(["generate-data"]).command == "generate-data"
    data_identity = {"data_manifest_sha256": "d" * 64}
    config = {
        "protocol_id": "switchdoor-v4-test",
        "training": {"seeds": [1]},
        "evaluation": {
            "baseline_selection": {"tie_order": ["random", "nearest", "count_novelty", "try_both"]}
        },
    }
    calls = {"verify": 0, "train_identity": None}

    def verify_data(*, base):
        calls["verify"] += 1
        return data_identity

    source = SimpleNamespace(modules={}, identity={})
    monkeypatch.setattr(cli_module, "load_config", lambda _path: config)
    monkeypatch.setattr(cli_module, "verify_data", verify_data)
    monkeypatch.setattr(cli_module, "_runtime", lambda *_args, **_kwargs: ({1: source}, {}))
    monkeypatch.setattr(cli_module, "load_roots", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        cli_module,
        "ReferenceTrainingDataProvider",
        lambda **_kwargs: SimpleNamespace(),
    )

    def train_all(**kwargs):
        calls["train_identity"] = kwargs["data_identity"]
        return {"seeds": {}}

    monkeypatch.setattr(cli_module, "train_all", train_all)
    monkeypatch.setattr(cli_module, "write_json", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli_module, "_print", lambda _value: None)
    cli_module.main(
        [
            "--base",
            str(tmp_path),
            "train",
            "--source-checkpoint-dir",
            "source",
            "--v33-qualification-report",
            "report",
            "--encoder-source-root",
            "encoder",
            "--encoder-checkpoint",
            "checkpoint",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path / "train"),
        ]
    )
    assert calls == {"verify": 1, "train_identity": data_identity}

    selection_config = {
        **config,
        "evaluation": {
            **config["evaluation"],
            "baseline_selection": {"tie_order": ["random", "nearest", "count_novelty", "try_both"]},
        },
    }
    monkeypatch.setattr(
        cli_module,
        "evaluate_registered_panels",
        lambda **_kwargs: {
            "rows": [{"selection": True}],
            "receipts": {
                "frozen_score_artifact": {},
                "expected_nonempty_trace_rows": 0,
            },
        },
    )
    monkeypatch.setattr(
        cli_module, "validate_panel_grid", lambda *_args, **_kwargs: {"selection_baseline": 1}
    )
    decision = {
        "winner": "nearest",
        "selection_metric": "root_mean_l1_discovery_auc",
        "root_means": {name: 0.0 for name in cli_module.BASELINES},
        "tie_order": list(cli_module.BASELINES),
        "confirmation_reselection": False,
    }
    monkeypatch.setattr(cli_module, "select_baseline", lambda *_args, **_kwargs: decision)
    monkeypatch.setattr(cli_module, "_offline_replay_saved_rows", lambda *_args, **_kwargs: 0)
    receipt = cli_module._selection_command(
        SimpleNamespace(output_dir=tmp_path / "selection"),
        base=tmp_path,
        config=selection_config,
    )
    assert calls["verify"] == 2
    assert receipt["data_verification"] == data_identity


def test_cli_confirmation_reloads_data_identity_and_emits_decision_handoff(tmp_path, monkeypatch):
    from switchdoor_action_jepa_v4.config import scientific_config_sha256

    config = {
        "protocol_id": "switchdoor-v4-test",
        "training": {"seeds": [1]},
        "evaluation": {
            "baseline_selection": {"tie_order": list(cli_module.BASELINES)},
            "registered_panels": {
                "selection_baseline": {},
                "formal_confirmation": {},
            },
        },
    }
    identity = {"data_manifest_sha256": "d" * 64}
    decision = {
        "winner": "nearest",
        "selection_metric": "root_mean_l1_discovery_auc",
        "root_means": {name: 0.0 for name in cli_module.BASELINES},
        "tie_order": list(cli_module.BASELINES),
        "confirmation_reselection": False,
    }
    selection_rows_path = tmp_path / "selection_rows.jsonl.gz"
    cli_module._write_jsonl_gz(selection_rows_path, [{"selection": True}])
    selection = {
        **decision,
        "scientific_config_sha256": scientific_config_sha256(config),
        "rows_path": str(selection_rows_path),
        "rows_sha256": cli_module._sha256(selection_rows_path),
        "data_verification": identity,
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    monkeypatch.setattr(cli_module, "validate_panel_grid", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(cli_module, "select_baseline", lambda *_args, **_kwargs: decision)
    monkeypatch.setattr(cli_module, "verify_data", lambda **_kwargs: identity)
    monkeypatch.setattr(
        cli_module,
        "load_roots",
        lambda split, **_kwargs: [{"root_id": split}],
    )
    guard = SimpleNamespace(
        state_sha256={"source": "a" * 64},
        assert_unchanged=lambda: {"source": "a" * 64},
    )
    source = SimpleNamespace(identity={"qualification_report": {"qualified": True}}, guard=guard)
    monkeypatch.setattr(cli_module, "_runtime", lambda *_args, **_kwargs: ({1: source}, {}))
    seen = {}

    def load_models(*_args, **kwargs):
        seen["data_identity"] = kwargs["data_identity"]
        return {}, {"1": {"checkpoint_file_sha256": "b" * 64}}

    monkeypatch.setattr(cli_module, "_load_models", load_models)
    receipts = {
        "frozen_score_artifact": {"entries": 1},
        "expected_nonempty_trace_rows": 1,
        "event_audit": {"pre_evidence_invariance": True},
        "event_audit_artifacts": {"records": 2},
        "frozen_score_cache": {"entries": 1},
        "predicted_candidates_never_write_history": True,
        "exact_action_replay_rows": 1,
        "persisted_score_action_replay_rows": 1,
        "context_blind_pairing": {"passed": True},
    }
    monkeypatch.setattr(
        cli_module,
        "evaluate_registered_panels",
        lambda **_kwargs: {"rows": [{"confirmation": True}], "receipts": receipts},
    )
    monkeypatch.setattr(cli_module, "_offline_replay_saved_rows", lambda *_args, **_kwargs: 1)
    score = {
        "status": "metaexploration_not_qualified",
        "qualified": False,
        "comparisons": {"l1_exploration": {"estimate": 0.0, "ci95": [-0.1, 0.1]}},
        "positive_control_passes": {"source": True},
        "positive_controls_passed": True,
        "gates": {"l1_exploration": False},
        "leave_one_seed_out": {"1": {"all_pass": False}},
        "descriptive": {
            "registered_panel_localization": {
                "contrasts": {
                    "real_minus_predicted": {},
                    "c_id_minus_c_compose": {},
                }
            }
        },
    }
    monkeypatch.setattr(cli_module, "score_rows", lambda *_args, **_kwargs: score)
    result = cli_module._confirmation_command(
        SimpleNamespace(
            selection_receipt=selection_path,
            output_dir=tmp_path / "confirmation",
            v4_checkpoint_dir=tmp_path / "checkpoints",
            device="cpu",
        ),
        base=tmp_path,
        config=config,
    )
    assert seen["data_identity"] == identity
    assert result["failed_gates"] == ["l1_exploration"]
    assert result["failed_leave_one_seed_out"] == ["1"]
    assert result["conclusion"]
    saved = json.loads((tmp_path / "confirmation" / "confirmation_report.json").read_text())
    assert saved["runtime_environment"]["python_version"]
    assert saved["runtime_environment"]["requested_device"] == "cpu"
    assert saved["engineering_adaptations"] == []
    assert saved["protocol_deviations"] == []


def test_execution_metadata_allows_adaptations_but_rejects_protocol_deviations(tmp_path):
    accepted = tmp_path / "accepted.json"
    accepted.write_text(
        json.dumps(
            {
                "engineering_adaptations": ["server-local CUDA launch adaptation"],
                "protocol_deviations": [],
            }
        ),
        encoding="utf-8",
    )
    value = cli_module._execution_environment(
        SimpleNamespace(execution_metadata=accepted, device="cpu")
    )
    assert value["engineering_adaptations"]
    assert value["protocol_deviations"] == []
    rejected = tmp_path / "rejected.json"
    rejected.write_text(
        json.dumps(
            {
                "engineering_adaptations": [],
                "protocol_deviations": ["changed formal denominator"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="register a new protocol"):
        cli_module._execution_environment(
            SimpleNamespace(execution_metadata=rejected, device="cpu")
        )


def test_localization_bootstrap_is_paired_for_real_and_unpaired_for_c_id():
    rows = []
    panels = {
        "formal_confirmation": (("r1", "r2"), 0.2, 0.1),
        "real_next_localization": (("r1", "r2"), 0.8, 0.1),
        "c_id_diagnostic": (("c1", "c2"), 0.7, 0.1),
    }
    for panel, (root_ids, carry_value, baseline_value) in panels.items():
        for root_id in root_ids:
            for target_index in range(2):
                for condition, value in (
                    ("carry_all", carry_value),
                    ("nearest", baseline_value),
                ):
                    rows.append(
                        {
                            "panel": panel,
                            "condition": condition,
                            "root_id": root_id,
                            "training_seed": 1,
                            "target_index": target_index,
                            "target_weight": 0.5,
                            "level_index": 1,
                            "l1_discovery_auc": value,
                            "level_efficiency": value,
                            "success": True,
                        }
                    )
    result = _registered_panel_descriptives(
        rows,
        config={"statistics": {"bootstrap_resamples": 200, "bootstrap_seed": 9}},
        selected_baseline="nearest",
    )["contrasts"]
    real = result["real_minus_predicted"]["l1_exploration"]
    composition = result["c_id_minus_c_compose"]["l1_exploration"]
    assert real["paired"] is True and real["ci95"][0] > 0.0
    assert composition["paired"] is False and composition["ci95"][0] > 0.0


def test_localization_uses_gate_difference_not_absolute_carry_uplift():
    rows = []
    for panel, carry, baseline in (
        ("formal_confirmation", 0.2, 0.1),
        ("real_next_localization", 0.8, 0.7),
    ):
        for root_id in ("r1", "r2"):
            for target_index in range(2):
                for condition, value in (("carry_all", carry), ("nearest", baseline)):
                    rows.append(
                        {
                            "panel": panel,
                            "condition": condition,
                            "root_id": root_id,
                            "training_seed": 1,
                            "target_index": target_index,
                            "target_weight": 0.5,
                            "level_index": 1,
                            "l1_discovery_auc": value,
                            "level_efficiency": value,
                            "success": True,
                        }
                    )
    localization = _registered_panel_descriptives(
        rows,
        config={"statistics": {"bootstrap_resamples": 200, "bootstrap_seed": 4}},
        selected_baseline="nearest",
    )["contrasts"]["real_minus_predicted"]["l1_exploration"]
    assert localization["estimate"] == pytest.approx(0.0)
    assert localization["ci95"][0] <= 0.0 <= localization["ci95"][1]


@pytest.mark.parametrize(
    ("real_ci", "composition_ci", "expected"),
    [
        ([0.1, 0.2], [-0.1, 0.1], "diagnose_predictor_interface"),
        ([-0.1, 0.1], [0.1, 0.2], "improve_composition_generalization"),
        ([0.1, 0.2], [0.1, 0.2], "multi_cause_predictor_and_composition"),
        ([-0.1, 0.1], [-0.1, 0.1], "exploration_failure_indeterminate"),
    ],
)
def test_decision_handoff_requires_metric_matched_ci(real_ci, composition_ci, expected):
    report = {
        "status": "metaexploration_not_qualified",
        "qualified": False,
        "comparisons": {},
        "positive_control_passes": {"source": True},
        "gates": {"l1_exploration": False},
        "leave_one_seed_out": {},
        "descriptive": {
            "registered_panel_localization": {
                "contrasts": {
                    "real_minus_predicted": {"l1_exploration": {"ci95": real_ci}},
                    "c_id_minus_c_compose": {"l1_exploration": {"ci95": composition_ci}},
                }
            }
        },
    }
    assert cli_module._decision_handoff(report)["diagnostic_branch"] == expected


def test_decision_handoff_mixed_failed_axes_is_not_forced_to_one_cause():
    report = {
        "status": "metaexploration_not_qualified",
        "qualified": False,
        "comparisons": {},
        "positive_control_passes": {"source": True},
        "gates": {"l1_exploration": False, "cross_level_carry": False},
        "leave_one_seed_out": {},
        "descriptive": {
            "registered_panel_localization": {
                "contrasts": {
                    "real_minus_predicted": {
                        "l1_exploration": {"ci95": [0.1, 0.2]},
                        "cross_level_carry": {"ci95": [-0.1, 0.1]},
                    },
                    "c_id_minus_c_compose": {},
                }
            }
        },
    }
    handoff = cli_module._decision_handoff(report)
    assert handoff["diagnostic_branch"] == "multi_axis_or_indeterminate"
    assert handoff["failed_estimands"] == ["cross_level_carry", "l1_exploration"]


def test_decision_handoff_includes_estimand_failed_only_under_loso():
    report = {
        "status": "metaexploration_not_qualified",
        "qualified": False,
        "comparisons": {},
        "positive_control_passes": {"source": True},
        "gates": {"context_prior": True},
        "leave_one_seed_out": {
            "1": {
                "all_pass": False,
                "passes": {"context_prior": False},
            }
        },
        "descriptive": {
            "registered_panel_localization": {
                "contrasts": {
                    "real_minus_predicted": {"context_prior": {"ci95": [0.1, 0.2]}},
                    "c_id_minus_c_compose": {"context_prior": {"ci95": [-0.1, 0.1]}},
                }
            }
        },
    }
    handoff = cli_module._decision_handoff(report)
    assert handoff["failed_estimands"] == ["context_prior"]
    assert handoff["diagnostic_branch"] == "diagnose_predictor_interface"
