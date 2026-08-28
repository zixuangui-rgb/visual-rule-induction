from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from switchdoor_j2b.cli import build_parser
from switchdoor_j2b.data import MOVE_ACTIONS, assigned_cell
from switchdoor_j2b.dataset import ACTION_TO_INDEX
from switchdoor_j2b.metrics import four_move_metrics


ROOT = Path(__file__).resolve().parents[1]


def test_accepted_index_schedule_is_exact_2_by_4_factorial() -> None:
    observed = Counter(assigned_cell(index) for index in range(128))
    expected = Counter(
        {
            (direction, rule): 16
            for direction in ("red_to_blue", "blue_to_red")
            for rule in ("C0", "C1", "C2", "C3")
        }
    )
    assert observed == expected


def test_config_declares_zero_shot_query_only_primary_without_gate() -> None:
    config = json.loads(
        (ROOT / "config/experiment.json").read_text(encoding="utf-8")
    )
    assert "training" not in config
    assert config["primary_condition"] == "query_only"
    assert config["evaluation"]["primary_condition"] == "query_only"
    assert config["models"]["zero_shot_no_parameter_updates"] is True
    assert config["models"]["choose_best_seed"] is False
    assert config["models"]["seed_ensemble"] is False
    assert config["evaluation"]["performance_gate"] is None
    assert "j2b_training" in config["excluded_scope"]
    assert "checkpoint_or_seed_selection" in config["excluded_scope"]


def test_cli_has_no_training_command() -> None:
    parser = build_parser()
    subparsers = next(
        action
        for action in parser._actions
        if getattr(action, "choices", None)
    )
    assert set(subparsers.choices) == {
        "freeze",
        "verify-freeze",
        "prepare-confirmation",
        "extract",
        "evaluate",
        "audit-final",
    }


def test_action_order_and_indices_are_frozen() -> None:
    assert MOVE_ACTIONS == (
        "move_up",
        "move_down",
        "move_left",
        "move_right",
    )
    assert tuple(ACTION_TO_INDEX[action] for action in MOVE_ACTIONS) == (
        0,
        1,
        2,
        3,
    )
    assert ACTION_TO_INDEX["interact"] == 4


def _targets() -> torch.Tensor:
    # Two roots make root-macro behavior part of the synthetic contract.
    return torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)


def _metrics(prediction: torch.Tensor) -> dict:
    return four_move_metrics(
        prediction,
        _targets(),
        root_ids=np.asarray(["root_a", "root_b"]),
    )


def test_centered_metric_oracle_is_one_and_collapsed_is_zero() -> None:
    target = _targets()
    oracle = _metrics(target)
    collapsed = _metrics(target.mean(dim=1, keepdim=True).expand_as(target))
    assert oracle["root_macro_centered_four_move_r2"] == 1.0
    assert oracle["strict_nearest_target_accuracy"] == 1.0
    assert oracle["strict_identity_assignment_rate"] == 1.0
    assert collapsed["root_macro_centered_four_move_r2"] == 0.0


def test_opposite_action_permutation_does_not_masquerade_as_correct() -> None:
    opposite = _targets()[:, [1, 0, 3, 2]]
    result = _metrics(opposite)
    assert result["root_macro_centered_four_move_r2"] < 0.0
    assert result["strict_nearest_target_accuracy"] == 0.0
    assert result["strict_identity_assignment_rate"] == 0.0


def test_strict_ties_are_invalid_not_arbitrarily_assigned() -> None:
    tied = torch.zeros_like(_targets())
    result = _metrics(tied)
    assert result["strict_nearest_target_accuracy"] == 0.0
    assert result["strict_identity_assignment_rate"] == 0.0

