from __future__ import annotations

import copy
import inspect
import json
import random
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from switchdoor_action_jepa_v3 import data, encoder, evaluate, train
from switchdoor_action_jepa_v3.config import ContractError
from switchdoor_action_jepa_v3.env import (
    ACTIONS,
    Action,
    State,
    TargetColor,
    frame_id,
    goal_position,
    initial_state,
    layout_from_dict,
    layout_orbit_key,
    plan_via_first_goal,
    reachable_graph,
    sample_layout,
    step,
)
from switchdoor_action_jepa_v3.models import (
    ActionPredictor,
    EventEncoder,
    HistoryEncoder,
    HistoryValue,
    encode_support_context,
    history_jepa_action_scores,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_MODEL_KEYS = {
    "private_target_color",
    "target_color",
    "twin_target",
    "distance",
    "next_distance",
    "oracle_action",
    "oracle_actions",
    "oracle_path",
    "reward",
    "discounted_return",
    "return",
}


def _model_config() -> dict[str, object]:
    return {
        "hidden_dim": 16,
        "action_embedding_dim": 8,
        "status_embedding_dim": 4,
        "event_dim": 12,
        "memory_dim": 10,
        "transformer_layers": 1,
        "attention_heads": 4,
        "feedforward_dim": 32,
        "dropout": 0.0,
    }


def _small_scientific_config() -> dict[str, object]:
    value = json.loads((PACKAGE_ROOT / "config" / "experiment.json").read_text())
    value["task"]["render_resolution"] = 112
    value["data"]["root_counts"] = {split: 1 for split in data.SPLITS}
    value["data"]["generation_seeds"] = {
        "train": 101,
        "selection": 102,
        "confirmation": 103,
    }
    value["data"]["oracle_action_range"] = [4, 30]
    value["data"]["maximum_extra_walls"] = 1
    value["training"]["terminal_value"]["bellman_rounds"] = 64
    return value


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, object]]:
    root = tmp_path_factory.mktemp("v3-data")
    config = _small_scientific_config()
    with patch.object(data, "load_config", return_value=config):
        summary = data.generate_data(base=root)
        verified = data.verify_data(base=root)
    assert summary["splits"].keys() == verified["splits"].keys()
    return root, config


def _all_keys(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(_all_keys(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_all_keys(item) for item in value))
    return set()


def test_environment_is_recoverable_and_target_is_not_rendered() -> None:
    layout = sample_layout(
        random.Random(7),
        minimum_actions=4,
        maximum_actions=30,
        maximum_extra_walls=1,
    )
    opened = step(layout, State(layout.button), Action.INTERACT, TargetColor.GREEN)
    assert opened.door_open
    assert step(layout, opened, Action.INTERACT, TargetColor.BLUE) == opened

    state = initial_state(layout)
    saw_wrong = False
    for action in plan_via_first_goal(layout, TargetColor.GREEN, TargetColor.BLUE):
        state = step(layout, state, action, TargetColor.GREEN)
        if state.agent == goal_position(layout, TargetColor.BLUE):
            saw_wrong = True
            assert not state.terminated
    assert saw_wrong and state.terminated

    green = reachable_graph(layout, TargetColor.GREEN)
    blue = reachable_graph(layout, TargetColor.BLUE)
    green_physical = {(s.agent, s.door_open): s for s in green if not s.terminated}
    blue_physical = {(s.agent, s.door_open): s for s in blue if not s.terminated}
    for key in green_physical.keys() & blue_physical.keys():
        assert frame_id(layout, green_physical[key], resolution=112) == frame_id(
            layout, blue_physical[key], resolution=112
        )


def test_small_generation_split_isolation_and_tamper_rejection(
    generated: tuple[Path, dict[str, object]],
) -> None:
    root, config = generated
    owners: dict[str, str] = {}
    for split in data.SPLITS:
        for root_row in data.load_base_roots(split, base=root):
            for level in root_row["levels"]:
                orbit = layout_orbit_key(layout_from_dict(level["layout"]))
                assert orbit not in owners
                owners[orbit] = split

    query_path = data.data_paths(root)["query_graphs"] / "selection.jsonl"
    original = query_path.read_text()
    rows = [json.loads(line) for line in original.splitlines()]
    rows[0]["action"] = (int(rows[0]["action"]) + 1) % len(ACTIONS)
    query_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with (
        patch.object(data, "load_config", return_value=config),
        pytest.raises(ContractError, match="query Bellman graph"),
    ):
        data.verify_data(base=root, splits=("selection",))
    query_path.write_text(original)

    image_path = next(data.data_paths(root)["images"].glob("*.png"))
    image = image_path.read_bytes()
    image_path.write_bytes(image + b"tamper")
    with (
        patch.object(data, "load_config", return_value=config),
        pytest.raises(ContractError, match="missing or changed frame"),
    ):
        data.verify_data(base=root)
    image_path.write_bytes(image)


def test_model_facing_history_drops_all_private_supervision(
    generated: tuple[Path, dict[str, object]],
) -> None:
    root, _config = generated
    private = data.load_private_game_records("train", base=root)[0]
    assert "private_target_color" in private
    assert "discounted_return" in private["support"]["events"][0]
    public = data.model_facing_game_record(private)
    assert not (_all_keys(public) & FORBIDDEN_MODEL_KEYS)
    safe = train._safe_event({**private["support"]["events"][0], "distance": 0})
    assert set(safe) == train.MODEL_FACING_EVENT_KEYS
    assert not (set(safe) & FORBIDDEN_MODEL_KEYS)


def test_model_shapes_zero_initialization_and_predictor_has_no_history_input() -> None:
    config = _model_config()
    predictor = ActionPredictor(config)
    event_encoder = EventEncoder(config)
    history_encoder = HistoryEncoder(config)
    value = HistoryValue(config)
    latent = torch.randn(2, 49, 768)
    action = torch.tensor([0, 4])
    next_latent = torch.randn(2, 3, 49, 768)
    statuses = torch.tensor([[0, 0, 1], [0, 1, 0]])
    actions = torch.tensor([[0, 1, 2], [3, 4, 0]])
    current = latent[:, None].expand(-1, 3, -1, -1)
    context = encode_support_context(
        event_encoder,
        history_encoder,
        current,
        actions,
        next_latent,
        statuses,
        torch.tensor([3, 2]),
    )
    zero = history_encoder.zero_context(2, device="cpu")

    assert predictor.predict_next(latent, action, 0.7).equal(latent)
    assert context.shape == zero.shape == (2, 10)
    assert torch.count_nonzero(zero) == 0
    assert not torch.equal(context, zero)
    assert list(inspect.signature(predictor.forward).parameters) == ["latent", "action"]
    assert history_jepa_action_scores(
        predictor, value, latent, context, residual_scale=0.7
    ).shape == (2, 5)
    support_batch = {
        "support_latent": current,
        "support_action": actions,
        "support_next_latent": next_latent,
        "support_status": statuses,
        "support_lengths": torch.tensor([3, 2]),
        "latent": torch.zeros(2, 49, 768),
    }
    frozen_a, _ = train._contexts(event_encoder, history_encoder, support_batch)
    support_batch["latent"] = torch.randn(2, 49, 768)
    frozen_b, _ = train._contexts(event_encoder, history_encoder, support_batch)
    assert torch.equal(frozen_a, frozen_b)  # query observations never write L1 context


class _ToyEvent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(
        self,
        latent: torch.Tensor,
        action: torch.Tensor,
        next_latent: torch.Tensor,
        status: torch.Tensor,
    ) -> torch.Tensor:
        del action, next_latent
        return (latent[..., 0, 0] + status.float()).unsqueeze(-1) * self.weight


class _ToyHistory(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))

    def forward(self, events: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        del lengths
        return events[:, -1] * self.weight

    def zero_context(
        self,
        batch_size: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.zeros(batch_size, 1, device=device, dtype=dtype)


class _ToyValue(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, latent: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return latent[:, 0, 0] * self.weight + context[:, 0]


class _ToyPredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.25))

    def predict_next(
        self, latent: torch.Tensor, action: torch.Tensor, residual_scale: float
    ) -> torch.Tensor:
        del action
        return latent + self.bias * residual_scale


def test_terminal_bellman_target_and_predicted_branch_cannot_train_predictor() -> None:
    predictor = _ToyPredictor()
    event_encoder = _ToyEvent()
    history_encoder = _ToyHistory()
    value = _ToyValue()
    target_event = copy.deepcopy(event_encoder)
    target_history = copy.deepcopy(history_encoder)
    target_value = copy.deepcopy(value)
    zeros = torch.zeros(2, 1, 49, 768)
    successors = torch.zeros(2, 5, 49, 768)
    successors[0, :, 0, 0] = torch.tensor([2.0, 3.0, 4.0, 5.0, 6.0])
    successors[1, :, 0, 0] = 99.0  # ignored by the terminal transition
    next_latent = torch.zeros(2, 49, 768)
    next_latent[:, 0, 0] = torch.tensor([0.95 * 6.0, 1.0])
    batch = {
        "support_latent": zeros,
        "support_next_latent": zeros.clone(),
        "support_action": torch.zeros(2, 1, dtype=torch.long),
        "support_status": torch.zeros(2, 1, dtype=torch.long),
        "support_lengths": torch.ones(2, dtype=torch.long),
        "latent": torch.zeros(2, 49, 768),
        "next_latent": next_latent,
        "action": torch.zeros(2, dtype=torch.long),
        "terminal": torch.tensor([False, True]),
        "target_next_latents": successors,
    }
    terms = train._history_loss_terms(
        predictor,
        event_encoder,
        history_encoder,
        value,
        batch,
        scale=1.0,
        real_pred_mix=0.5,
        target_value=target_value,
        target_event_encoder=target_event,
        target_history_encoder=target_history,
        gamma=0.95,
        terminal_reward=1.0,
    )
    assert torch.equal(terms["carry_real"], torch.zeros(2))
    assert torch.equal(terms["reset_real"], torch.zeros(2))
    terms["combined"].mean().backward()
    assert predictor.bias.grad is None
    assert value.weight.grad is not None
    assert event_encoder.weight.grad is not None
    assert history_encoder.weight.grad is not None


def test_paired_bootstrap_zero_effect_and_fixed_denominator() -> None:
    config = {
        "data": {"root_counts": {"confirmation": 2}},
        "training": {"seeds": [11, 12]},
        "evaluation": {
            "arms": ["carry_history", "reset_history"],
            "bootstrap_seed": 5,
            "bootstrap_resamples": 200,
        },
    }
    rows = [
        {
            "root_id": root,
            "seed": seed,
            "level": 2,
            "arm": arm,
            "diagnostic": "formal",
            "efficiency": 0.4,
        }
        for root in ("r1", "r2")
        for seed in (11, 12)
        for arm in ("carry_history", "reset_history")
    ]
    summary = evaluate._paired_bootstrap(rows, config=config)
    assert summary["base_game_roots"] == 2
    assert summary["ci95"] == [0.0, 0.0]
    assert summary["decision"] == "inconclusive"
    with pytest.raises(ContractError, match="denominator"):
        evaluate.score_rows(rows, config=config)


def test_swap_requires_a_directional_target_flip_not_policy_collapse() -> None:
    config = {
        "training": {"seeds": [11]},
        "evaluation": {"bootstrap_seed": 5, "bootstrap_resamples": 200},
    }
    formal = {
        (11, root, color): {
            "first_target": color,
            "first_target_correct": True,
        }
        for root in ("r1", "r2")
        for color in ("green", "blue")
    }
    collapsed = {key: {"first_target": None, "first_target_correct": False} for key in formal}
    result = evaluate._swap_bootstrap(formal, collapsed, config=config)
    assert result["mean_directional_flip_rate"] == 0.0
    assert result["decision"] == "negative"

    flipped = {
        key: {
            "first_target": "blue" if key[2] == "green" else "green",
            "first_target_correct": False,
        }
        for key in formal
    }
    result = evaluate._swap_bootstrap(formal, flipped, config=config)
    assert result["mean_directional_flip_rate"] == 1.0
    assert result["decision"] == "positive"


def _checkpoint(config: dict[str, object], *, seed: int) -> dict[str, object]:
    model = config["model"]
    predictor = ActionPredictor(model)
    event = EventEncoder(model)
    history = HistoryEncoder(model)
    value = HistoryValue(model)
    return {
        "checkpoint_schema": "switchdoor-action-jepa-v3-history-goal-v1",
        "protocol_id": config["protocol_id"],
        "model_config": model,
        "training_config": config["training"],
        "scientific_config_sha256": evaluate.scientific_config_sha256(config),
        "context_contract": {
            "L2_L3_updates": "none; context remains fixed",
            "predicted_events_write_history": False,
        },
        "seed": seed,
        "predictor": predictor.state_dict(),
        "event_encoder": event.state_dict(),
        "history_encoder": history.state_dict(),
        "history_value": value.state_dict(),
        "residual_scale": 1.0,
    }


def test_checkpoint_identity_rejects_wrong_seed_and_config(tmp_path: Path) -> None:
    config = {
        "protocol_id": "switchdoor-action-jepa-v3-history-goal",
        "model": _model_config(),
        "training": {"seeds": [7]},
    }
    wrong_seed = tmp_path / "wrong-seed.pt"
    torch.save(_checkpoint(config, seed=8), wrong_seed)
    with pytest.raises(ContractError, match="seed"):
        evaluate._load_checkpoint(wrong_seed, config=config, device=torch.device("cpu"))

    wrong_config = tmp_path / "wrong-config.pt"
    checkpoint = _checkpoint(config, seed=7)
    checkpoint["training_config"] = {"seeds": [7], "changed": True}
    torch.save(checkpoint, wrong_config)
    with pytest.raises(ContractError, match="training config"):
        evaluate._load_checkpoint(wrong_config, config=config, device=torch.device("cpu"))


def test_checkpoint_grid_binds_the_train_encoder_identity(tmp_path: Path) -> None:
    config = {
        "protocol_id": "switchdoor-action-jepa-v3-history-goal",
        "model": _model_config(),
        "training": {"seeds": [7]},
    }
    identity = {
        "factory": "fake:factory",
        "feature_contract": {"output_shape": [49, 768]},
        "frame_set_sha256": "frames",
        "latent_set_sha256": "latents",
    }
    checkpoint = _checkpoint(config, seed=7)
    checkpoint["encoder_identity"] = identity
    torch.save(checkpoint, tmp_path / "seed_7.pt")
    assert set(encoder._checkpoint_grid(tmp_path, config, encoder_identity=identity)) == {
        "seed_7.pt"
    }
    with pytest.raises(ContractError, match="scientific identity"):
        encoder._checkpoint_grid(
            tmp_path,
            config,
            encoder_identity={**identity, "latent_set_sha256": "changed"},
        )


def test_inference_path_does_not_update_parameters() -> None:
    config = _model_config()
    models = (
        ActionPredictor(config),
        EventEncoder(config),
        HistoryEncoder(config),
        HistoryValue(config),
    )
    predictor, _event, history, value = models
    before = evaluate._model_state_sha256(models)
    with torch.inference_mode():
        scores = history_jepa_action_scores(
            predictor,
            value,
            torch.randn(1, 49, 768),
            history.zero_context(1, device="cpu"),
            residual_scale=1.0,
        )
    assert scores.shape == (1, 5)
    assert evaluate._model_state_sha256(models) == before
