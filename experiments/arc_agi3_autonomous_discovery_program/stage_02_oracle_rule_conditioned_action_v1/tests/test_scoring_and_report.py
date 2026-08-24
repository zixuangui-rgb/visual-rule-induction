from __future__ import annotations

import copy

import pytest
from visual_rule_baseline.core import Action, RuleConfig, WorldSpec
from visual_rule_baseline.renderer import render_png

from switchdoor_stage2_action import PROTOCOL_ID
from switchdoor_stage2_action.config import ContractError, load_config, sha256_bytes
from switchdoor_stage2_action.contracts import GoalSpec
from switchdoor_stage2_action.data import build_dataset
from switchdoor_stage2_action.planning import (
    public_statuses,
    replay_task,
    response_flip,
    task_success,
)
from switchdoor_stage2_action.scoring import score_decisions, score_episodes


def _test_config() -> dict:
    config = copy.deepcopy(load_config())
    config["design"]["splits"]["confirmation"]["roots"] = 2
    config["evaluation"]["bootstrap_replicates"] = 100
    return config


def _labels(config: dict):
    bundle = build_dataset(
        config,
        split_limits={"preflight": 2, "train": 0, "dev": 0, "confirmation": 0},
    )
    decisions = []
    for record in bundle.decisions:
        row = record.to_private_dict()
        row["split"] = "confirmation"
        decisions.append(row)
    episodes = []
    for scenario in bundle.episodes:
        row = scenario.to_private_dict()
        row["split"] = "confirmation"
        episodes.append(row)
    return decisions, episodes


def _candidate_scores(gold: str) -> dict[str, float]:
    actions = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
    return {action: (2.0 if action == gold else -2.0) for action in actions}


def test_root_first_decision_and_episode_scoring() -> None:
    config = _test_config()
    decision_labels, episode_labels = _labels(config)
    predictions = []
    for label in decision_labels:
        gold = label["optimal_actions"][0]
        for recipe in config["recipes"]:
            for seed in config["training"]["seeds"]:
                predicted = gold
                scores = _candidate_scores(predicted)
                predictions.append(
                    {
                        "protocol_id": PROTOCOL_ID,
                        "split": "confirmation",
                        "sample_id": label["sample_id"],
                        "recipe": recipe,
                        "seed": seed,
                        "status": "OK",
                        "candidate_log_scores": scores,
                        "predicted_action": predicted,
                    }
                )
    decision_score = score_decisions(decision_labels, predictions, config)
    assert decision_score["primary"]["qwen_full"] == 1.0

    episode_rows = []
    for label in episode_labels:
        parsed = RuleConfig.from_public_mapping(label["transition_rule"])
        spec = WorldSpec.from_mapping(label["world_spec"])
        goal = GoalSpec.from_payload(label["goal"])
        actions = tuple(Action(action) for action in label["gold_plan"])
        trace = replay_task(spec, goal, parsed, actions)
        frame_digests = []
        for state in trace:
            _, png = render_png(spec, state.world, renderer="salient", resolution=896)
            frame_digests.append(sha256_bytes(png))
        for seed in config["training"]["seeds"]:
            for condition in ("correct_rule", "paired_response_flipped_rule"):
                supplied = parsed if condition == "correct_rule" else response_flip(parsed)
                episode_rows.append(
                    {
                        "protocol_id": PROTOCOL_ID,
                        "split": "confirmation",
                        "episode_id": label["episode_id"],
                        "recipe": "qwen_full",
                        "seed": seed,
                        "condition": condition,
                        "status": "OK",
                        "supplied_transition_rule": supplied.public_dict(),
                        "environment_transition_rule": parsed.public_dict(),
                        "environment_uses_gold_rule": True,
                        "actions": label["gold_plan"],
                        "candidate_score_trace": [
                            {
                                "step": step,
                                "candidate_log_scores": _candidate_scores(action.value),
                                "predicted_action": action.value,
                            }
                            for step, action in enumerate(actions)
                        ],
                        "factual_statuses": list(public_statuses(trace)),
                        "trace_world_states": [state.world.to_dict() for state in trace],
                        "observed_frame_png_sha256": frame_digests,
                        "observed_success": task_success(trace[-1], goal),
                    }
                )
    episode_score = score_episodes(episode_labels, episode_rows, config)
    assert episode_score["conditions"]["correct_rule"]["success_rate"] == 1.0

    def invalid_supplied(row: dict) -> None:
        row["supplied_transition_rule"] = {
            "switch_mapping": "invalid",
            "door_response": "open_only",
        }

    def wrong_environment(row: dict) -> None:
        row["environment_uses_gold_rule"] = False

    def wrong_candidate_trace(row: dict) -> None:
        row["candidate_score_trace"][0]["predicted_action"] = next(
            action
            for action in ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
            if action != row["candidate_score_trace"][0]["predicted_action"]
        )

    def wrong_statuses(row: dict) -> None:
        row["factual_statuses"] = []

    def wrong_world_states(row: dict) -> None:
        row["trace_world_states"] = []

    def wrong_frame_digest(row: dict) -> None:
        row["observed_frame_png_sha256"][0] = "0" * 64

    def wrong_success(row: dict) -> None:
        row["observed_success"] = not row["observed_success"]

    for tamper in (
        invalid_supplied,
        wrong_environment,
        wrong_candidate_trace,
        wrong_statuses,
        wrong_world_states,
        wrong_frame_digest,
        wrong_success,
    ):
        changed_rows = copy.deepcopy(episode_rows)
        tamper(changed_rows[0])
        with pytest.raises(ContractError, match="episode trace receipt"):
            score_episodes(episode_labels, changed_rows, config)

    model_failure_rows = copy.deepcopy(episode_rows)
    failed = model_failure_rows[0]
    failed_label = next(
        label for label in episode_labels if label["episode_id"] == failed["episode_id"]
    )
    failed_spec = WorldSpec.from_mapping(failed_label["world_spec"])
    failed_goal = GoalSpec.from_payload(failed_label["goal"])
    failed_rule = RuleConfig.from_public_mapping(failed_label["transition_rule"])
    failed_trace = replay_task(failed_spec, failed_goal, failed_rule, ())
    _, failed_png = render_png(
        failed_spec, failed_trace[0].world, renderer="salient", resolution=896
    )
    failed.update(
        {
            "status": "MODEL_FAILURE",
            "failure_type": "ModelOutputError",
            "actions": [],
            "candidate_score_trace": [],
            "factual_statuses": list(public_statuses(failed_trace)),
            "trace_world_states": [state.world.to_dict() for state in failed_trace],
            "observed_frame_png_sha256": [sha256_bytes(failed_png)],
            "observed_success": False,
        }
    )
    failure_score = score_episodes(episode_labels, model_failure_rows, config)
    failed_condition = failed["condition"]
    assert failure_score["conditions"][failed_condition]["failure_counts"]["model_failure"] == 1
    assert failure_score["trace_receipt"]["invalid_trace_receipts"] == 0

    missing = score_episodes(episode_labels, [], config)
    denominator = len(episode_labels) * len(config["training"]["seeds"])
    assert missing["conditions"]["correct_rule"]["missing_or_invalid"] == denominator

    tampered = copy.deepcopy(decision_labels)
    tampered[0]["optimal_actions"] = [
        next(
            action
            for action in ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
            if action != tampered[0]["optimal_actions"][0]
        )
    ]
    with pytest.raises(ContractError, match="derivatives differ"):
        score_decisions(tampered, predictions, config)
