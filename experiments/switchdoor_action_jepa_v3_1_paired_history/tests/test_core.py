from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import pytest
import torch

from switchdoor_action_jepa_v3_1.config import ARM_IDS, ContractError, load_config
from switchdoor_action_jepa_v3_1.data import _paired_rows
from switchdoor_action_jepa_v3_1.encoder import (
    checkpoint_grid_sha256,
    scientific_config_sha256,
    state_dict_sha256,
)
from switchdoor_action_jepa_v3_1.env import (
    initial_state,
    layout_orbit_key,
    layout_to_dict,
    render_png,
    sample_layout,
)
from switchdoor_action_jepa_v3_1.evaluate import score_rows
from switchdoor_action_jepa_v3_1.models import (
    EventEncoder,
    HistoryEncoder,
    HistoryValue,
    NoHistoryValue,
    parameter_count,
)
from switchdoor_action_jepa_v3_1.train import _CriticalBatchSampler, _set_margin_loss


def test_config_and_capacity_contract() -> None:
    config = load_config()
    assert tuple(config["training"]["arms"]) == ARM_IDS
    a1 = (
        parameter_count(EventEncoder(config["model"]))
        + parameter_count(HistoryEncoder(config["model"]))
        + parameter_count(HistoryValue(config["model"]))
    )
    ratio = parameter_count(NoHistoryValue(config["model"])) / a1
    assert 0.95 <= ratio <= 1.05


def test_env_sampler_matches_v3_semantics() -> None:
    current = Path(__file__).resolve().parents[1]
    old = (
        current.parent
        / "switchdoor_action_jepa_v3_history_goal"
        / "src"
        / "switchdoor_action_jepa_v3"
        / "env.py"
    )
    if not old.is_file():
        pytest.skip("sibling v3 package not present; server package remains standalone")
    spec = importlib.util.spec_from_file_location("v3_reference_env", old)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for seed in (2026081311, 2026081411):
        left, right = random.Random(seed), random.Random(seed)
        for _ in range(10):
            expected = module.sample_layout(
                left, minimum_actions=8, maximum_actions=24, maximum_extra_walls=3
            )
            observed = sample_layout(
                right, minimum_actions=8, maximum_actions=24, maximum_extra_walls=3
            )
            assert module.layout_to_dict(expected) == layout_to_dict(observed)
            assert module.layout_orbit_key(expected) == layout_orbit_key(observed)


def test_paired_rows_identical_rgb_and_targets_are_consistent() -> None:
    layout = sample_layout(
        random.Random(11), minimum_actions=8, maximum_actions=24, maximum_extra_walls=3
    )
    rows = _paired_rows("root", 2, layout, split="train", gamma=0.95, resolution=448, images=None)
    assert rows and any(row["critical"] for row in rows)
    for row in rows:
        assert len(row["next_frame_ids"]) == 5
        for color in ("green", "blue"):
            q, mask = row[f"q_{color}"], row[f"optimal_mask_{color}"]
            assert mask == [value == max(q) for value in q]
        assert row["critical"] == (row["optimal_mask_green"] != row["optimal_mask_blue"])
    assert render_png(layout, initial_state(layout), resolution=448) == render_png(
        layout, initial_state(layout), resolution=448
    )


def _synthetic_rows(config: dict, *, roots: int = 2) -> list[dict]:
    rows = []
    for root_index in range(roots):
        root = f"r{root_index}"
        for arm in ARM_IDS:
            for seed in config["training"]["seeds"]:
                for color in ("green", "blue"):
                    for level in (2, 3):
                        for condition in config["evaluation"]["arm_history_conditions"][arm]:
                            for mode in config["evaluation"]["successor_modes"]:
                                first = color
                                if arm == "a1_paired_gru" and condition == "opposite":
                                    first = "blue" if color == "green" else "green"
                                rows.append(
                                    {
                                        "arm": arm,
                                        "seed": seed,
                                        "root_id": root,
                                        "target_color": color,
                                        "level": level,
                                        "history_condition": condition,
                                        "successor_mode": mode,
                                        "efficiency": 1.0 if condition == "correct" else 0.0,
                                        "success": condition == "correct",
                                        "first_target": first,
                                        "first_target_correct": first == color,
                                        "wrong_goal_visits": int(first != color),
                                        "invalid_actions": 0,
                                        "failure_phase": "success"
                                        if condition == "correct"
                                        else "wrong_goal",
                                    }
                                )
    config = {
        **config,
        "data": {
            **config["data"],
            "root_counts": {**config["data"]["root_counts"], "confirmation": roots},
        },
        "evaluation": {**config["evaluation"], "bootstrap_resamples": 1000},
    }
    return rows, config


def test_scoring_fixed_grid_and_primary_is_within_a1() -> None:
    rows, config = _synthetic_rows(load_config())
    result = score_rows(rows, config=config)
    assert result["primary_a1_correct_minus_reset"]["mean"] == 1.0
    assert result["a1_opposite_directional_flip"]["mean"] == 1.0
    assert result["a1_qualified"] is True
    cells = result["closed_loop_by_cell"]
    assert cells["a1_paired_gru/seed_2026081431/L2/correct/predicted"] == {
        "episodes": 4,
        "success_rate": 1.0,
        "mean_efficiency": 1.0,
        "first_target_correct_rate": 1.0,
        "no_target_reached": 0,
        "mean_wrong_goal_visits": 0.0,
        "mean_invalid_actions": 0.0,
        "failure_phase_counts": {"success": 4},
    }
    with pytest.raises(ContractError):
        score_rows(rows[:-1], config=config)


def test_no_target_reached_never_counts_as_directional_flip() -> None:
    rows, config = _synthetic_rows(load_config())
    for row in rows:
        if row["arm"] == "a1_paired_gru" and row["history_condition"] == "opposite":
            row["first_target"] = None
            row["first_target_correct"] = False
    result = score_rows(rows, config=config)
    assert result["a1_opposite_directional_flip"]["mean"] == 0.0
    assert result["a1_qualified"] is False


def test_critical_sampler_is_exact_and_reproducible() -> None:
    flags = [True] * 5 + [False] * 7
    first = list(_CriticalBatchSampler(flags, batch_size=4, critical_per_batch=2, seed=17))
    second = list(_CriticalBatchSampler(flags, batch_size=4, critical_per_batch=2, seed=17))
    assert first == second
    assert all(len(batch) == 4 and sum(flags[index] for index in batch) == 2 for batch in first)
    sampler = _CriticalBatchSampler(flags, batch_size=4, critical_per_batch=2, seed=17)
    list(sampler)
    assert sampler.last_epoch_summary is not None
    assert sampler.last_epoch_summary["actual_critical_fraction"] == 0.5
    assert sampler.last_epoch_summary["total_draws"] == 12
    assert sampler.last_epoch_summary["sampling_replacement_across_batches"] is True


def test_set_margin_uses_best_members_of_exact_sets() -> None:
    scores = torch.tensor([[0.2, 0.1, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[True, False, False, False, False]])
    assert torch.isclose(
        _set_margin_loss(scores, mask, torch.tensor([True]), margin=0.5),
        torch.tensor(0.4),
    )
    assert (
        _set_margin_loss(scores, torch.ones_like(mask), torch.tensor([True]), margin=0.5).item()
        == 0.0
    )


def test_checkpoint_grid_binds_shared_predictor_state(tmp_path: Path) -> None:
    config = load_config()
    state = {"weight": torch.tensor([1.0])}
    identity = state_dict_sha256(state)
    for arm in ARM_IDS:
        directory = tmp_path / arm
        directory.mkdir()
        for seed in config["training"]["seeds"]:
            torch.save(
                {
                    "checkpoint_schema": "switchdoor-action-jepa-v3-1-v1",
                    "protocol_id": config["protocol_id"],
                    "arm_id": arm,
                    "seed": seed,
                    "scientific_config_sha256": scientific_config_sha256(config),
                    "encoder_identity": {"bound": True},
                    "model_config": config["model"],
                    "training_config": config["training"],
                    "predictor_identity_sha256": identity,
                    "predictor": state,
                    "residual_scale": 0.25,
                },
                directory / f"seed_{seed}.pt",
            )
    checkpoint_grid_sha256(tmp_path, config)
    changed = tmp_path / ARM_IDS[-1] / f"seed_{config['training']['seeds'][0]}.pt"
    payload = torch.load(changed, weights_only=True)
    payload["predictor"] = {"weight": torch.tensor([2.0])}
    torch.save(payload, changed)
    with pytest.raises(ContractError):
        checkpoint_grid_sha256(tmp_path, config)


def test_checkpoint_grid_rejects_residual_scale_mismatch(tmp_path: Path) -> None:
    config = load_config()
    state = {"weight": torch.tensor([1.0])}
    identity = state_dict_sha256(state)
    for arm in ARM_IDS:
        directory = tmp_path / arm
        directory.mkdir()
        for seed in config["training"]["seeds"]:
            torch.save(
                {
                    "checkpoint_schema": "switchdoor-action-jepa-v3-1-v1",
                    "protocol_id": config["protocol_id"],
                    "arm_id": arm,
                    "seed": seed,
                    "scientific_config_sha256": scientific_config_sha256(config),
                    "encoder_identity": {"bound": True},
                    "model_config": config["model"],
                    "training_config": config["training"],
                    "predictor_identity_sha256": identity,
                    "predictor": state,
                    "residual_scale": 0.25,
                },
                directory / f"seed_{seed}.pt",
            )
    changed = tmp_path / ARM_IDS[-1] / f"seed_{config['training']['seeds'][0]}.pt"
    payload = torch.load(changed, weights_only=True)
    payload["residual_scale"] = 0.5
    torch.save(payload, changed)
    with pytest.raises(ContractError, match="residual scale"):
        checkpoint_grid_sha256(tmp_path, config, expected_residual_scale=0.25)
