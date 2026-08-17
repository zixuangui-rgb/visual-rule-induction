from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from switchdoor_action_jepa_v3_2_2 import cli
from switchdoor_action_jepa_v3_2_2.config import ContractError, load_config
from switchdoor_action_jepa_v3_2_2.data import donor_dyad_id
from switchdoor_action_jepa_v3_2_2.encoder import _source_confirmation_identity
from switchdoor_action_jepa_v3_2_2.env import (
    TargetColor,
    frame_id,
    initial_state,
    layout_to_dict,
    sample_layout,
    shortest_plan,
    step,
)
from switchdoor_action_jepa_v3_2_2.evaluate import (
    _failure_stage,
    _replay_episode,
    _routing_goal,
    _score_rows_core,
    _validate_reader_controller_binding,
    graph_routing_rows,
    run_episode,
    score_rows,
)
from switchdoor_action_jepa_v3_2_2.models import (
    ACTION_COUNT,
    ActionPredictor,
    CycleAwareController,
    DualTargetValue,
    GreedyController,
    T7BeliefReader,
    build_controller,
    candidate_successors,
    dual_target_action_values,
    state_dict_sha256,
)


def test_config_freezes_confirmation_grid_and_single_treatment() -> None:
    config = load_config()
    assert config["data"]["root_count"] == 128
    assert config["evaluation"]["expected_episode_rows"] == 30_720
    assert config["evaluation"]["controllers"] == ["greedy", "cycle_aware"]
    assert config["source_bindings"]["parameter_updates"] is False
    assert config["source_bindings"]["reader_v3_2_1"]["required_selection_winner"] == (
        "t7_repaired"
    )


@pytest.mark.parametrize(
    "field",
    (
        "expected_predecessor_union_d4_orbit_set_sha256",
        "current_d4_orbit_set_sha256",
    ),
)
def test_config_rejects_d4_identity_mutation(tmp_path: Path, field: str) -> None:
    config = copy.deepcopy(load_config())
    config["data"][field] = "0" * 64
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ContractError, match="D4 bank commitments"):
        load_config(path)


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("source_bindings", "reader_v3_2_1", "required_checkpoint_schema"), "wrong"),
        (("evaluation", "action_cap_oracle_factor"), 2.0),
        (("evaluation", "bootstrap_resamples"), 100),
        (("evaluation", "expected_episode_rows"), 1),
    ),
)
def test_config_rejects_source_or_denominator_mutation(
    tmp_path: Path,
    path: tuple[str, ...],
    value: object,
) -> None:
    config = copy.deepcopy(load_config())
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    source = tmp_path / "experiment.json"
    source.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ContractError):
        load_config(source)


def test_greedy_is_argmax_with_action_order_tie_break() -> None:
    controller = GreedyController()
    assert controller.select("state", [0.0, 3.0, 3.0, -1.0, 2.0]) == 1
    controller.record_executed("state", 1)
    assert controller.counts("state") == (0, 0, 0, 0, 0)


def test_cycle_aware_counts_only_executed_actions_and_never_pads() -> None:
    controller = CycleAwareController()
    scores = [0.0, 4.0, 3.0, 2.0, 1.0]
    assert controller.select("real-frame", scores) == 1
    assert controller.select("real-frame", scores) == 1  # Selection does not write memory.
    assert controller.counts("real-frame") == (0, 0, 0, 0, 0)
    controller.record_executed("real-frame", 1)
    assert controller.select("real-frame", scores) == 2
    assert controller.counts("predicted-candidate") == (0, 0, 0, 0, 0)
    chosen = []
    controller = CycleAwareController()
    for _ in range(ACTION_COUNT):
        action = controller.select("real-frame", scores)
        chosen.append(action)
        controller.record_executed("real-frame", action)
    assert set(chosen) == set(range(ACTION_COUNT))
    assert controller.select("real-frame", scores) == 1
    assert all(action in range(ACTION_COUNT) for action in chosen)


def _model_config() -> dict[str, object]:
    return {
        "hidden_dim": 8,
        "action_embedding_dim": 4,
        "transformer_layers": 1,
        "attention_heads": 2,
        "belief_attention_heads": 2,
        "feedforward_dim": 16,
        "dropout": 0.0,
    }


def test_frozen_modules_do_not_change_during_all_forward_paths() -> None:
    predictor = ActionPredictor(_model_config()).eval().requires_grad_(False)
    value = DualTargetValue(_model_config()).eval().requires_grad_(False)
    reader = T7BeliefReader(_model_config()).eval().requires_grad_(False)
    before = {
        "predictor": state_dict_sha256(predictor.state_dict()),
        "value": state_dict_sha256(value.state_dict()),
        "reader": state_dict_sha256(reader.state_dict()),
    }
    latent = torch.zeros(1, 49, 768)
    with torch.inference_mode():
        successors = candidate_successors(predictor, latent, residual_scale=1.0)
        values = dual_target_action_values(value, successors)
        logits = reader(latent)
    assert successors.shape == (1, 5, 49, 768)
    assert values.shape == (1, 5, 2)
    assert logits.shape == (1, 2)
    assert all(
        not parameter.requires_grad
        for module in (predictor, value, reader)
        for parameter in module.parameters()
    )
    assert before == {
        "predictor": state_dict_sha256(predictor.state_dict()),
        "value": state_dict_sha256(value.state_dict()),
        "reader": state_dict_sha256(reader.state_dict()),
    }


def test_reader_controller_source_identity_must_match_exactly() -> None:
    identity = {"file_sha256": "a", "state_sha256": {"predictor": "p"}}
    reader = {"external_v32_identity": copy.deepcopy(identity), "residual_scale": 1.0}
    source = {"identity": copy.deepcopy(identity), "residual_scale": 1.0}
    _validate_reader_controller_binding(reader, source)
    source["identity"]["file_sha256"] = "b"
    with pytest.raises(ContractError, match="another V3.2 controller"):
        _validate_reader_controller_binding(reader, source)


def _source_report(config: dict, checkpoint_grid: dict[str, str]) -> dict[str, object]:
    seeds = config["evaluation"]["seeds"]
    rows = [
        {
            "reader_id": "t7_repaired",
            "seed": seed,
            "root_id": f"root_{root}",
            "target_color": target,
            "correct": True,
        }
        for seed in seeds
        for root in range(128)
        for target in ("green", "blue")
    ]
    loso = {
        str(seed): {
            "estimates": {"twin_both_correct": 1.0},
            "passes": {"twin_both_correct": True},
        }
        for seed in seeds
    }
    return {
        "protocol_id": config["source_bindings"]["reader_v3_2_1"]["source_protocol_id"],
        "scientific_config_sha256": config["source_bindings"]["reader_v3_2_1"][
            "source_scientific_config_sha256"
        ],
        "winner_reader_id": "t7_repaired",
        "selection_receipt_sha256": "selection",
        "frozen_state_before": {"reader": "same"},
        "frozen_state_after": {"reader": "same"},
        "classification_rows": rows,
        "model_receipts": {
            str(seed): {
                "readers": {
                    "t7_repaired": {"file_sha256": checkpoint_grid[f"t7_repaired/seed_{seed}.pt"]}
                }
            }
            for seed in seeds
        },
        "score": {
            "qualification_metrics": {
                "twin_both_correct": {"estimate": 1.0, "ci95": [1.0, 1.0], "units": 128}
            },
            "leave_one_seed_out": loso,
        },
    }


@pytest.mark.parametrize("mutation", ("missing", "duplicate", "correct", "summary"))
def test_source_readout_gate_recomputes_raw_grid_and_summary(tmp_path: Path, mutation: str) -> None:
    config = load_config()
    checkpoint_grid = {
        f"t7_repaired/seed_{seed}.pt": f"digest-{seed}" for seed in config["evaluation"]["seeds"]
    }
    report = _source_report(config, checkpoint_grid)
    rows = report["classification_rows"]
    assert isinstance(rows, list)
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif mutation == "correct":
        rows[0]["correct"] = False
    else:
        report["score"]["qualification_metrics"]["twin_both_correct"]["estimate"] = 0.99
    path = tmp_path / "source-confirmation.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ContractError):
        _source_confirmation_identity(
            path,
            selection_sha256="selection",
            checkpoint_grid=checkpoint_grid,
            config=config,
        )


def _synthetic_rows(
    roots_count: int = 4,
) -> tuple[
    list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict, list[str]
]:
    config = copy.deepcopy(load_config())
    config["data"]["root_count"] = roots_count
    config["evaluation"]["expected_episode_rows"] = roots_count * 5 * 2 * 6 * 2 * 2
    config["evaluation"]["bootstrap_resamples"] = 300
    roots = [f"root_{index}" for index in range(roots_count)]
    classification: list[dict[str, object]] = []
    episodes: list[dict[str, object]] = []
    for seed in config["evaluation"]["seeds"]:
        for root in roots:
            for index, target in enumerate(("green", "blue")):
                classification.append(
                    {
                        "reader_id": "t7_repaired",
                        "seed": seed,
                        "root_id": root,
                        "target_color": target,
                        "target_index": index,
                        "logit_green": 5.0 if target == "green" else -5.0,
                        "logit_blue": 5.0 if target == "blue" else -5.0,
                        "prob_green": float(
                            1.0 / (1.0 + np.exp(-10.0))
                            if target == "green"
                            else 1.0 / (1.0 + np.exp(10.0))
                        ),
                        "prob_blue": float(
                            1.0 / (1.0 + np.exp(-10.0))
                            if target == "blue"
                            else 1.0 / (1.0 + np.exp(10.0))
                        ),
                        "prediction": index,
                        "correct": True,
                        "cross_entropy": float(np.logaddexp(5.0, -5.0) - 5.0),
                    }
                )
                opposite = "blue" if target == "green" else "green"
                for condition in config["evaluation"]["conditions"]:
                    if condition in ("learned", "same_color_donor", "oracle"):
                        first = target
                    elif condition in ("opposite", "oracle_opposite"):
                        first = opposite
                    else:
                        first = target
                    route = _routing_goal(condition, target)
                    cycle_steps = {
                        "learned": 10,
                        "uniform": 20,
                        "opposite": 0.0,
                        "same_color_donor": 10,
                        "oracle": 10,
                        "oracle_opposite": 30,
                    }[condition]
                    for mode in ("predicted", "real"):
                        for controller in ("greedy", "cycle_aware"):
                            success = condition not in ("opposite", "oracle_opposite")
                            actual_steps = int(cycle_steps)
                            if condition == "opposite":
                                actual_steps = 30
                            if controller == "greedy" and condition == "learned":
                                actual_steps = 20
                            efficiency = (10 / actual_steps) ** 2 if success else 0.0
                            episodes.append(
                                {
                                    "seed": seed,
                                    "root_id": root,
                                    "target_color": target,
                                    "condition": condition,
                                    "successor_mode": mode,
                                    "controller": controller,
                                    "efficiency": efficiency,
                                    "first_target": first,
                                    "routing_goal": route,
                                    "routing_goal_reached": route is not None and first == route,
                                    "oracle_steps": 10,
                                    "actual_steps": actual_steps,
                                    "action_cap": 30,
                                    "actions": [0] * actual_steps,
                                    "action_decisions": actual_steps,
                                    "any_repeated_real_frame": controller == "greedy",
                                    "short_loop_2_to_4": controller == "greedy",
                                    "failure_stage": (
                                        "routing_goal_first_reached"
                                        if route is not None and first == route
                                        else "never_reached_button"
                                    ),
                                    "success": success,
                                }
                            )
    graph = [
        {
            "root_id": root,
            "target_color": target,
            "condition": condition,
            "routing_goal_reached": True,
            "actual_steps": 8,
            "action_cap": 24,
            "actions": [0],
        }
        for root in roots
        for target in ("green", "blue")
        for condition in ("oracle", "oracle_opposite")
    ]
    return classification, episodes, graph, config, roots


def test_scoring_uses_root_units_donor_dyads_loso_and_all_gates() -> None:
    classification, episodes, graph, config, roots = _synthetic_rows()
    result = _score_rows_core(
        classification,
        episodes,
        graph,
        config=config,
        expected_root_ids=roots,
        source_readout_gate=True,
    )
    assert result["qualified"] is True
    assert result["status"] == "cycle_aware_controller_qualified_for_v3_3"
    assert result["root_units"] == 4
    assert result["donor_dyad_units"] == 2
    assert result["qualification_metrics"]["primary_cycle_aware_gain"]["estimate"] == pytest.approx(
        0.75
    )
    assert result["qualification_metrics"]["oracle_pair_routing_goal_reach"]["estimate"] == 1.0
    assert len(result["leave_one_seed_out"]) == 5


def test_opposite_gate_uses_first_routing_target_not_final_success() -> None:
    classification, episodes, graph, config, roots = _synthetic_rows()
    for row in episodes:
        if row["condition"] == "oracle_opposite" and row["controller"] == "cycle_aware":
            row["first_target"] = row["target_color"]
            row["routing_goal_reached"] = False
            row["success"] = True
            row["actual_steps"] = 10
            row["actions"] = [0] * 10
            row["action_decisions"] = 10
            row["efficiency"] = 1.0
    result = _score_rows_core(
        classification,
        episodes,
        graph,
        config=config,
        expected_root_ids=roots,
        source_readout_gate=True,
    )
    assert result["qualified"] is False
    assert result["full_data_passes"]["oracle_directional_flip_ceiling"] is False
    assert result["qualification_metrics"]["oracle_pair_routing_goal_reach"]["estimate"] == 0.5


@pytest.mark.parametrize("mutation", ("missing", "duplicate", "nan"))
def test_scoring_fails_closed_on_grid_or_numeric_corruption(mutation: str) -> None:
    classification, episodes, graph, config, roots = _synthetic_rows()
    if mutation == "missing":
        episodes.pop()
    elif mutation == "duplicate":
        episodes.append(copy.deepcopy(episodes[0]))
    else:
        episodes[0]["efficiency"] = float("nan")
    with pytest.raises(ContractError):
        _score_rows_core(
            classification,
            episodes,
            graph,
            config=config,
            expected_root_ids=roots,
            source_readout_gate=True,
        )


def _replayable_formal_rows() -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict,
    list[str],
    list[dict[str, object]],
    dict[tuple[str, str], dict[str, object]],
    dict[int, dict[tuple[str, str, tuple[float, float]], tuple[float, ...]]],
]:
    config = copy.deepcopy(load_config())
    config["evaluation"]["seeds"] = config["evaluation"]["seeds"][:2]
    config["data"]["root_count"] = 2
    config["task"]["render_resolution"] = 112
    config["evaluation"]["expected_episode_rows"] = 2 * 2 * 2 * 6 * 2 * 2
    config["evaluation"]["bootstrap_resamples"] = 100
    roots = ["root_a", "root_b"]
    layouts = [
        sample_layout(
            random.Random(seed),
            minimum_actions=8,
            maximum_actions=24,
            maximum_extra_walls=3,
        )
        for seed in (101, 102)
    ]
    root_records = [
        {
            "root_id": root,
            "levels": [
                {"layout": layout_to_dict(layout)},
                {"layout": layout_to_dict(layout)},
            ],
        }
        for root, layout in zip(roots, layouts, strict=True)
    ]
    belief_records: dict[tuple[str, str], dict[str, object]] = {}
    classification: list[dict[str, object]] = []
    probabilities: dict[tuple[int, str, str], np.ndarray] = {}
    for root, layout in zip(roots, layouts, strict=True):
        for target in ("green", "blue"):
            state = initial_state(layout)
            for action in shortest_plan(layout, TargetColor(target)):
                state = step(layout, state, action, TargetColor(target))
            belief_records[(root, target)] = {
                "frame_id": frame_id(layout, state, resolution=112)[0]
            }
    for seed in config["evaluation"]["seeds"]:
        for root in roots:
            for target_index, target in enumerate(("green", "blue")):
                logits = np.asarray([5.0, -5.0]) if target == "green" else np.asarray([-5.0, 5.0])
                probability = np.exp(logits - logits.max())
                probability /= probability.sum()
                probabilities[(seed, root, target)] = probability
                classification.append(
                    {
                        "reader_id": "t7_repaired",
                        "seed": seed,
                        "root_id": root,
                        "target_color": target,
                        "target_index": target_index,
                        "frame_id": belief_records[(root, target)]["frame_id"],
                        "logit_green": float(logits[0]),
                        "logit_blue": float(logits[1]),
                        "prob_green": float(probability[0]),
                        "prob_blue": float(probability[1]),
                        "prediction": target_index,
                        "correct": True,
                        "cross_entropy": float(np.logaddexp(logits[0], logits[1]) - 5.0),
                    }
                )
    episodes: list[dict[str, object]] = []
    score_caches: dict[int, dict[tuple[str, str, tuple[float, float]], tuple[float, ...]]] = {}
    frame_cache: dict[tuple[object, object, bool, int], str] = {}
    for seed in config["evaluation"]["seeds"]:
        score_cache: dict[tuple[str, str, tuple[float, float]], tuple[float, ...]] = {}
        score_caches[seed] = score_cache
        for root, layout in zip(roots, layouts, strict=True):
            donor = roots[1] if root == roots[0] else roots[0]
            for target_index, target in enumerate(("green", "blue")):
                for condition in config["evaluation"]["conditions"]:
                    if condition == "uniform":
                        belief, evidence = np.asarray([0.5, 0.5]), None
                    elif condition in ("oracle", "oracle_opposite"):
                        belief = np.zeros(2)
                        belief[target_index if condition == "oracle" else 1 - target_index] = 1.0
                        evidence = None
                    elif condition == "learned":
                        belief, evidence = probabilities[(seed, root, target)], root
                    elif condition == "opposite":
                        other = "blue" if target == "green" else "green"
                        belief, evidence = probabilities[(seed, root, other)], root
                    else:
                        belief, evidence = probabilities[(seed, donor, target)], donor
                    for mode in config["evaluation"]["successor_modes"]:
                        for controller in config["evaluation"]["controllers"]:
                            row: dict[str, object] = {
                                "reader_id": "t7_repaired",
                                "seed": seed,
                                "root_id": root,
                                "target_color": target,
                                "condition": condition,
                                "successor_mode": mode,
                                "controller": controller,
                                "evidence_root_id": evidence,
                                "donor_dyad_id": "root_a:root_b",
                                "belief": belief.tolist(),
                            }
                            policy = build_controller(controller)
                            state = initial_state(layout)
                            actions: list[int] = []
                            action_cap = int(
                                np.ceil(len(shortest_plan(layout, TargetColor(target))) * 3.0)
                            )
                            belief_key = tuple(
                                float(value) for value in np.asarray(belief, dtype=np.float32)
                            )
                            for _step_index in range(action_cap):
                                frame_key = (layout, state.agent, state.door_open, 112)
                                if frame_key not in frame_cache:
                                    frame_cache[frame_key] = frame_id(
                                        layout, state, resolution=112
                                    )[0]
                                current_frame = frame_cache[frame_key]
                                cache_key = (mode, current_frame, belief_key)
                                scores = score_cache.setdefault(cache_key, (0.0,) * ACTION_COUNT)
                                action = policy.select(current_frame, scores)
                                policy.record_executed(current_frame, action)
                                actions.append(action)
                                state = step(layout, state, action, TargetColor(target))
                                if state.terminated:
                                    break
                            row["actions"] = actions
                            row.update(
                                _replay_episode(
                                    row,
                                    layout=layout,
                                    action_cap_factor=3.0,
                                    resolution=112,
                                    frame_identity_cache=frame_cache,
                                    score_cache=score_cache,
                                )
                            )
                            episodes.append(row)
    graph = graph_routing_rows(root_records, action_cap_factor=3.0)
    return (
        classification,
        episodes,
        graph,
        config,
        roots,
        root_records,
        belief_records,
        score_caches,
    )


def test_formal_score_replays_actions_and_reconstructs_belief_provenance() -> None:
    (
        classification,
        episodes,
        graph,
        config,
        roots,
        root_records,
        belief_records,
        score_caches,
    ) = _replayable_formal_rows()
    result = score_rows(
        classification,
        episodes,
        graph,
        config=config,
        expected_root_ids=roots,
        root_records=root_records,
        belief_records=belief_records,
        score_caches_by_seed=score_caches,
        source_readout_gate=True,
    )
    assert result["qualified"] is False
    assert result["classification_summary"]["aggregate"]["balanced_accuracy"] == 1.0
    assert result["classification_summary"]["aggregate"]["confusion_matrix"] == [
        [4, 0],
        [0, 4],
    ]

    corrupted = copy.deepcopy(episodes)
    row = next(
        item
        for item in corrupted
        if item["condition"] == "learned"
        and item["successor_mode"] == "predicted"
        and item["controller"] == "cycle_aware"
    )
    action_cap = int(row["action_cap"])
    row.update(
        {
            "actions": [4] * action_cap,
            "actual_steps": action_cap,
            "action_decisions": action_cap,
            "success": False,
            "efficiency": 0.0,
            "first_target": None,
            "routing_goal_reached": False,
            "wrong_goal_visits": 0,
            "failure_stage": "never_reached_button",
        }
    )
    with pytest.raises(ContractError, match="frozen-score controller decision|action-trace replay"):
        score_rows(
            classification,
            corrupted,
            graph,
            config=config,
            expected_root_ids=roots,
            root_records=root_records,
            belief_records=belief_records,
            score_caches_by_seed=score_caches,
            source_readout_gate=True,
        )

    corrupted = copy.deepcopy(episodes)
    corrupted[0]["evidence_root_id"] = "another-root"
    with pytest.raises(ContractError, match="belief or evidence provenance"):
        score_rows(
            classification,
            corrupted,
            graph,
            config=config,
            expected_root_ids=roots,
            root_records=root_records,
            belief_records=belief_records,
            score_caches_by_seed=score_caches,
            source_readout_gate=True,
        )

    corrupted_classification = copy.deepcopy(classification)
    corrupted_records = copy.deepcopy(belief_records)
    corrupted_records[(roots[0], "green")]["frame_id"] = "0" * 64
    for item in corrupted_classification:
        if item["root_id"] == roots[0] and item["target_color"] == "green":
            item["frame_id"] = "0" * 64
    with pytest.raises(ContractError, match="another WIN frame"):
        score_rows(
            corrupted_classification,
            episodes,
            graph,
            config=config,
            expected_root_ids=roots,
            root_records=root_records,
            belief_records=corrupted_records,
            score_caches_by_seed=score_caches,
            source_readout_gate=True,
        )

    corrupted_classification = copy.deepcopy(classification)
    corrupted_episodes = copy.deepcopy(episodes)
    seed = config["evaluation"]["seeds"][0]
    changed_logits = np.asarray([4.0, -4.0])
    changed_probability = np.exp(changed_logits - changed_logits.max())
    changed_probability /= changed_probability.sum()
    changed_row = next(
        item
        for item in corrupted_classification
        if item["seed"] == seed and item["root_id"] == roots[0] and item["target_color"] == "green"
    )
    changed_row.update(
        {
            "logit_green": 4.0,
            "logit_blue": -4.0,
            "prob_green": float(changed_probability[0]),
            "prob_blue": float(changed_probability[1]),
            "cross_entropy": float(np.logaddexp(4.0, -4.0) - 4.0),
        }
    )
    for item in corrupted_episodes:
        uses_changed_evidence = bool(
            item["seed"] == seed
            and (
                (
                    item["root_id"] == roots[0]
                    and item["target_color"] == "green"
                    and item["condition"] == "learned"
                )
                or (
                    item["root_id"] == roots[0]
                    and item["target_color"] == "blue"
                    and item["condition"] == "opposite"
                )
                or (
                    item["root_id"] == roots[1]
                    and item["target_color"] == "green"
                    and item["condition"] == "same_color_donor"
                )
            )
        )
        if uses_changed_evidence:
            item["belief"] = changed_probability.tolist()
    with pytest.raises(ContractError, match="frozen-score audit entry"):
        score_rows(
            corrupted_classification,
            corrupted_episodes,
            graph,
            config=config,
            expected_root_ids=roots,
            root_records=root_records,
            belief_records=belief_records,
            score_caches_by_seed=score_caches,
            source_readout_gate=True,
        )


def test_donor_units_are_non_overlapping_dyads() -> None:
    roots = ["d", "b", "a", "c"]
    assert donor_dyad_id("a", roots) == donor_dyad_id("b", roots) == "a:b"
    assert donor_dyad_id("c", roots) == donor_dyad_id("d", roots) == "c:d"


class _ZeroLatent:
    def pooled_tokens(self, _frame_id: str) -> torch.Tensor:
        return torch.zeros(49, 768)


class _IdentityPredictor(nn.Module):
    def predict_next(
        self, latent: torch.Tensor, action: torch.Tensor, residual_scale: float
    ) -> torch.Tensor:
        assert residual_scale == 1.0
        return latent + action[:, None, None].float() * 0.0


class _FixedValue(nn.Module):
    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return torch.zeros(latent.shape[0], 2, device=latent.device)


def test_tiny_fake_episode_runs_both_controllers_without_extra_action() -> None:
    layout = sample_layout(
        random.Random(29),
        minimum_actions=8,
        maximum_actions=24,
        maximum_extra_walls=3,
    )
    common = {
        "layout": layout,
        "target": TargetColor.GREEN.value,
        "condition": "oracle",
        "belief": np.asarray([1.0, 0.0], dtype=np.float32),
        "successor_mode": "predicted",
        "predictor": _IdentityPredictor(),
        "dual_value": _FixedValue(),
        "residual_scale": 1.0,
        "latent": _ZeroLatent(),
        "resolution": 448,
        "action_cap_factor": 1.0,
        "device": torch.device("cpu"),
    }
    greedy = run_episode(controller_id="greedy", **common)
    cycle = run_episode(controller_id="cycle_aware", **common)
    assert greedy["actions"] and cycle["actions"]
    assert all(action in range(ACTION_COUNT) for action in greedy["actions"] + cycle["actions"])
    assert len(greedy["actions"]) <= greedy["action_cap"]
    assert len(cycle["actions"]) <= cycle["action_cap"]


def test_graph_opposite_uses_opposite_routing_goal_not_final_win() -> None:
    layout = sample_layout(
        random.Random(71),
        minimum_actions=8,
        maximum_actions=24,
        maximum_extra_walls=3,
    )
    rows = graph_routing_rows(
        [{"root_id": "root", "levels": [{}, {"layout": _layout_dict(layout)}]}],
        action_cap_factor=3.0,
    )
    for row in rows:
        if row["condition"] == "oracle_opposite":
            assert row["routing_goal"] != row["target_color"]
            assert row["routing_goal_reached"] == (row["first_target"] == row["routing_goal"])


def test_graph_ceiling_searches_under_true_target_termination() -> None:
    """A naive blue-target plan crosses green first; the exact ceiling must not."""

    layout = sample_layout(
        random.Random(10),
        minimum_actions=8,
        maximum_actions=24,
        maximum_extra_walls=3,
    )
    rows = graph_routing_rows(
        [{"root_id": "root", "levels": [{}, {"layout": _layout_dict(layout)}]}],
        action_cap_factor=3.0,
    )
    row = next(
        item
        for item in rows
        if item["target_color"] == "green" and item["condition"] == "oracle_opposite"
    )
    assert row["routing_goal"] == "blue"
    assert row["first_target"] == "blue"
    assert row["routing_goal_reached"] is True


def _layout_dict(layout: object) -> dict[str, object]:
    from switchdoor_action_jepa_v3_2_2.env import layout_to_dict

    return layout_to_dict(layout)  # type: ignore[arg-type]


def test_failure_stage_is_mutually_exclusive_and_ordered() -> None:
    assert (
        _failure_stage(
            routing_reached=False,
            reached_button=False,
            door_opened=False,
            door_crossed=False,
        )
        == "never_reached_button"
    )
    assert (
        _failure_stage(
            routing_reached=False,
            reached_button=True,
            door_opened=True,
            door_crossed=False,
        )
        == "door_opened_but_not_crossed"
    )
    assert (
        _failure_stage(
            routing_reached=True,
            reached_button=True,
            door_opened=True,
            door_crossed=True,
        )
        == "routing_goal_first_reached"
    )


def test_confirm_cli_prints_only_short_decision_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "confirmation.json"
    passes = {
        "source_readout_gate": True,
        "fresh_twin_both_correct": True,
        "primary_cycle_aware_gain": True,
        "oracle_headroom": True,
        "recovery_ratio": True,
        "opposite_directional_flip": False,
        "oracle_directional_flip_ceiling": True,
        "same_color_donor_minus_uniform": True,
        "oracle_pair_routing_goal_reach": True,
    }
    report = {
        "classification_rows": [{"secret": "RAW_SENTINEL"}] * 100,
        "episode_rows": [{"secret": "RAW_SENTINEL"}] * 100,
        "score": {
            "qualification_metrics": {
                "primary_cycle_aware_gain": {"estimate": 0.3, "ci95": [0.2, 0.4]},
                "fresh_twin_both_correct": {"estimate": 1.0, "ci95": [1.0, 1.0]},
            },
            "full_data_passes": passes,
            "leave_one_seed_out_pass": False,
            "status": "downstream_no_go",
            "qualified": False,
        },
    }

    def fake_confirm(**kwargs: object) -> dict[str, object]:
        Path(str(kwargs["output_path"])).write_text("{}\n", encoding="utf-8")
        return report

    monkeypatch.setattr(cli, "confirm", fake_confirm)
    assert (
        cli.main(
            [
                "confirm",
                "--v321-base",
                "source",
                "--reader-checkpoint-dir",
                "readers",
                "--v32-checkpoint-dir",
                "controllers",
                "--selection-receipt",
                "selection.json",
                "--source-confirmation-report",
                "source-confirmation.json",
                "--device",
                "cpu",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    stdout = capsys.readouterr().out
    assert stdout.startswith("=== V3.2.2 FINAL DECISION ===")
    assert stdout.rstrip().endswith("=== END ===")
    assert "RAW_SENTINEL" not in stdout
    assert "classification_rows" not in stdout and "episode_rows" not in stdout
    assert "opposite_directional_flip" in stdout
    assert f"报告：{output}" in stdout
    assert "SHA256：ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356" in stdout
    assert len(stdout) < 2_000
