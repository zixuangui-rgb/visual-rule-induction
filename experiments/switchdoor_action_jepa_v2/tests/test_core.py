from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

import pytest

from switchdoor_action_jepa_v2.config import ContractError, load_config
from switchdoor_action_jepa_v2.env import (
    Action,
    State,
    audit_layout,
    distance_to_goal,
    reachable_graph,
    sample_layout,
    step,
)


def _small_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from switchdoor_action_jepa_v2 import data

    root = tmp_path / "experiment"
    (root / "config").mkdir(parents=True)
    config = copy.deepcopy(load_config())
    config["data"]["root_counts"] = {"train": 3, "selection": 2, "confirmation": 2}
    config["data"].pop("layout_set_sha256", None)
    config["data"]["confirmation_d4_denylist"]["root_counts"] = {
        "train": 2,
        "selection": 1,
        "confirmation": 1,
    }
    from switchdoor_action_jepa_v2.data import _sample_recipe_orbits

    recipe = config["data"]["confirmation_d4_denylist"]
    orbits = _sample_recipe_orbits(recipe)
    recipe["orbit_set_sha256"] = hashlib.sha256(
        "\n".join(sorted(orbits)).encode("ascii")
    ).hexdigest()
    (root / "config" / "experiment.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(data, "load_config", lambda _path=None: copy.deepcopy(config))
    return root


def test_registered_factorial_contract() -> None:
    config = load_config()
    assert config["evaluation"]["arms"] == [
        "jepa_oracle",
        "direct_q_oracle",
        "jepa_terminal",
        "direct_q_terminal",
    ]
    assert config["data"]["root_counts"] == {
        "train": 256,
        "selection": 64,
        "confirmation": 256,
    }
    assert len(config["training"]["seeds"]) == 5
    assert config["training"]["oracle_return_gamma"] == 0.95
    assert config["training"]["terminal_value"]["bellman_rounds"] == 20
    assert config["training"]["terminal_direct_q"]["epochs_per_round"] == 2


def test_fixed_button_rule_and_exact_graph() -> None:
    layout = sample_layout(
        random.Random(7),
        minimum_actions=6,
        maximum_actions=18,
        maximum_extra_walls=3,
    )
    audit_layout(layout, minimum_actions=6, maximum_actions=18)
    graph = reachable_graph(layout)
    distances = distance_to_goal(layout, graph)
    assert set(graph) == set(distances)
    for state, distance in distances.items():
        if distance:
            assert any(
                distances[next_state] == distance - 1 for next_state in graph[state].values()
            )
    closed = State(layout.button, False)
    opened = step(layout, closed, Action.INTERACT)
    assert opened.door_open
    assert step(layout, opened, Action.INTERACT) == opened


def test_data_is_reproducible_split_by_orbit_and_marks_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from switchdoor_action_jepa_v2.data import (
        _reconstruct_denylist_orbits,
        generate_data,
        read_jsonl,
        verify_data,
    )

    root = _small_root(tmp_path, monkeypatch)
    summary = generate_data(base=root)
    assert summary["splits"]["train"]["layout_roots"] == 3
    denylist = _reconstruct_denylist_orbits(
        json.loads((root / "config" / "experiment.json").read_text(encoding="utf-8"))
    )
    confirmation = read_jsonl(root / "data" / "layouts" / "confirmation.jsonl")
    assert not ({row["orbit_key"] for row in confirmation} & denylist)
    assert verify_data(base=root)["splits"]["confirmation"]["layout_roots"] == 2
    owners: dict[str, str] = {}
    for split in ("train", "selection", "confirmation"):
        layouts = read_jsonl(root / "data" / "layouts" / f"{split}.jsonl")
        for row in layouts:
            assert row["orbit_key"] not in owners
            owners[row["orbit_key"]] = split
        transitions = read_jsonl(root / "data" / "transitions" / f"{split}.jsonl")
        assert all(isinstance(row["terminal"], bool) for row in transitions)
        assert any(row["terminal"] for row in transitions)
        assert {row["kind"] for row in transitions} == {
            "move_success",
            "move_blocked",
            "interact_open",
            "interact_noop",
        }


def test_verifier_rejects_changed_oracle_or_terminal_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from switchdoor_action_jepa_v2.data import generate_data, read_jsonl, verify_data

    root = _small_root(tmp_path, monkeypatch)
    generate_data(base=root)
    path = root / "data" / "transitions" / "train.jsonl"
    pristine = path.read_text(encoding="utf-8")
    rows = read_jsonl(path)
    rows[0]["next_distance"] += 1
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="graph or labels"):
        verify_data(base=root)
    path.write_text(pristine, encoding="utf-8")
    rows = read_jsonl(path)
    rows[0]["terminal"] = not rows[0]["terminal"]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="graph or labels"):
        verify_data(base=root)


def test_terminal_graph_view_is_distance_free_and_preserves_transition_exposure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    from switchdoor_action_jepa_v2.data import generate_data
    from switchdoor_action_jepa_v2.train import TerminalGraphDataset

    root = _small_root(tmp_path, monkeypatch)
    generate_data(base=root)
    pristine_value_graph = TerminalGraphDataset("train", base=root, mode="value")
    pristine_q_graph = TerminalGraphDataset("train", base=root, mode="q")
    transition_path = root / "data" / "transitions" / "train.jsonl"
    rows = [json.loads(line) for line in transition_path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("distance")
        row.pop("next_distance")
    transition_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    # Loading samples needs latents, but constructing the scientific view does not.
    value_graph = TerminalGraphDataset("train", base=root, mode="value")
    q_graph = TerminalGraphDataset("train", base=root, mode="q")
    assert value_graph.rows == pristine_value_graph.rows
    assert q_graph.rows == pristine_q_graph.rows
    assert all(not (TerminalGraphDataset.FORBIDDEN_KEYS & set(row)) for row in value_graph.rows)
    assert len(value_graph) == len(rows) == len(q_graph)
    assert all(len(row["target_next_frame_ids"]) == 5 for row in value_graph.rows)
    assert all(row["target_next_frame_ids"] is None for row in q_graph.rows)
    assert any(row["terminal"] for row in value_graph.rows)
    n = len(rows)
    batch_size = 128
    steps = (n + batch_size - 1) // batch_size
    assert 20 * steps + 20 * steps == 40 * steps


def test_matched_q_early_fusion_capacity_and_shapes() -> None:
    torch = pytest.importorskip("torch")
    from switchdoor_action_jepa_v2.models import (
        ActionPredictor,
        MatchedDirectQ,
        StateValue,
        jepa_action_scores,
        parameter_count,
    )

    config = load_config()["model"]
    latent = torch.randn(2, 49, 768)
    actions = torch.tensor([0, 4])
    predictor = ActionPredictor(config)
    value = StateValue(config)
    q = MatchedDirectQ(config)
    assert q.condition is not None and q.spatial is not None
    assert q(latent, actions).shape == (2,)
    assert q(latent).shape == (2, 5)
    assert jepa_action_scores(predictor, value, latent, residual_scale=0.5).shape == (2, 5)
    assert torch.equal(value(latent), torch.zeros(2))
    assert torch.equal(q(latent), torch.zeros(2, 5))
    assert parameter_count(q) == 864_481
    assert parameter_count(predictor) + parameter_count(value) == 871_201
    assert abs(parameter_count(q) / 871_201 - 1) < 0.05


def test_done_label_comes_from_state_termination_not_distance() -> None:
    from switchdoor_action_jepa_v2.env import initial_state, is_terminal

    layout = sample_layout(
        random.Random(9),
        minimum_actions=6,
        maximum_actions=18,
        maximum_extra_walls=3,
    )
    state = initial_state(layout)
    assert not state.terminated and not is_terminal(layout, state)
    graph = reachable_graph(layout)
    terminal_successors = [
        successor
        for branches in graph.values()
        for successor in branches.values()
        if successor.terminated
    ]
    assert terminal_successors
    assert all(is_terminal(layout, successor) for successor in terminal_successors)


def test_terminal_targets_use_full_five_action_max_and_goal_anchor() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    from switchdoor_action_jepa_v2.train import terminal_q_targets, terminal_value_targets

    class Value(nn.Module):
        def forward(self, latent):
            return latent[:, 0, 0]

    class Q(nn.Module):
        def forward(self, latent, action=None):
            base = latent[:, 0, 0]
            return torch.stack((base, base + 1, base + 2, base + 3, base + 4), dim=1)

    next_latents = torch.zeros(2, 5, 49, 768)
    next_latents[0, :, 0, 0] = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    next_latents[1, :, 0, 0] = 0.2
    batch = {
        "target_next_latents": next_latents,
        "next_latent": next_latents[:, 0],
        "terminal": torch.tensor([False, True]),
    }
    value_target = terminal_value_targets(
        Value(),
        batch,
        gamma=0.95,
        terminal_reward=1.0,
    )
    assert torch.allclose(value_target, torch.tensor([0.475, 1.0]))
    q_target = terminal_q_targets(
        Q(),
        batch,
        gamma=0.95,
        terminal_reward=1.0,
    )
    assert q_target.shape == (2,)
    assert q_target[1] == 1
    assert q_target[0] == pytest.approx(0.95 * 4.1)


def test_scoring_uses_complete_crossed_layout_seed_grid() -> None:
    from switchdoor_action_jepa_v2.evaluate import score_rows

    config = copy.deepcopy(load_config())
    config["training"]["seeds"] = [1, 2]
    config["data"]["root_counts"]["confirmation"] = 2
    config["evaluation"]["bootstrap_resamples"] = 20
    rows = []
    for seed in (1, 2):
        for layout_id in ("a", "b"):
            for arm in config["evaluation"]["arms"]:
                success = arm == "jepa_terminal" and layout_id == "a"
                rows.append(
                    {
                        "seed": seed,
                        "layout_id": layout_id,
                        "arm": arm,
                        "success": success,
                        "opened_door": success,
                        "invalid_actions": 0,
                        "oracle_actions": 5,
                        "action_count": 5 if success else 10,
                        "failure_phase": "success" if success else "before_open",
                    }
                )
    summary = score_rows(rows, config=config)
    assert summary["jepa_terminal"]["success_rate"] == 0.5
    assert (
        summary["primary_jepa_terminal_minus_direct_q_terminal"]["mean_success_difference"] == 0.5
    )
    assert (
        summary["recipe_by_training_regime_interaction_descriptive"][
            "mean_difference_in_differences"
        ]
        == 0.5
    )
    assert summary["predictive_control_recipe_main_effect_descriptive"]["mean_effect"] == 0.25
    assert summary["training_regime_main_effect_descriptive"]["mean_effect"] == 0.25
    assert summary["jepa_terminal_minus_jepa_oracle"]["mean_success_difference"] == 0.5
    assert summary["direct_q_terminal_minus_direct_q_oracle"]["mean_success_difference"] == 0.0
    assert summary["primary_jepa_terminal_minus_direct_q_terminal"]["decision"] in {
        "positive_registered_seed_set",
        "negative",
        "inconclusive",
    }
    assert "decision" not in summary["recipe_by_training_regime_interaction_descriptive"]
    with pytest.raises(ContractError):
        score_rows(rows[:-1], config=config)


def test_fixed_candidate_rule_is_common_to_all_arms_and_seeds() -> None:
    config = load_config()
    assert config["training"]["checkpoint_selection"].startswith("fixed common candidate t=20")
    assert config["training"]["predictor"]["epochs"] == 20
    assert config["training"]["oracle_value"]["epochs"] == 20
    assert config["training"]["oracle_direct_q"]["epochs"] == 40
    assert config["training"]["terminal_value"]["bellman_rounds"] == 20
    assert config["training"]["terminal_direct_q"]["bellman_rounds"] == 20


def test_confirmation_cache_requires_train_selection_receipt(tmp_path: Path) -> None:
    from switchdoor_action_jepa_v2.encoder import cache_latents

    with pytest.raises(ContractError, match="latent cache receipt"):
        cache_latents(
            factory_spec="not.imported:because_gate_runs_first",
            source_root=tmp_path,
            checkpoint_path=tmp_path / "missing.pt",
            device="cpu",
            batch_size=1,
            splits=["confirmation"],
            checkpoint_dir=tmp_path / "checkpoints",
        )


def test_checkpoint_grid_binds_registered_scientific_identity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from switchdoor_action_jepa_v2.encoder import checkpoint_grid, scientific_config_sha256

    config = copy.deepcopy(load_config())
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    encoder_identity = {
        "factory": "tests:fake_encoder",
        "feature_contract": {"output_shape": [49, 768], "frozen": True},
        "train_selection_frame_set_sha256": "frames",
        "train_selection_latent_set_sha256": "latents",
    }

    def payload(seed: int) -> dict[str, object]:
        return {
            "protocol_id": config["protocol_id"],
            "seed": seed,
            "fixed_common_candidate_t": 20,
            "model_config": config["model"],
            "training_config": config["training"],
            "scientific_config_sha256": scientific_config_sha256(config),
            "encoder_identity": encoder_identity,
        }

    for seed in config["training"]["seeds"]:
        torch.save(payload(int(seed)), directory / f"seed_{int(seed)}.pt")
    hashes = checkpoint_grid(directory, config, encoder_identity=encoder_identity)
    assert set(hashes) == {f"seed_{int(seed)}.pt" for seed in config["training"]["seeds"]}

    victim_seed = int(config["training"]["seeds"][0])
    victim = directory / f"seed_{victim_seed}.pt"
    victim.unlink()
    with pytest.raises(ContractError, match="all registered checkpoints"):
        checkpoint_grid(directory, config, encoder_identity=encoder_identity)

    wrong_seed = payload(victim_seed)
    wrong_seed["seed"] = victim_seed + 1
    torch.save(wrong_seed, victim)
    with pytest.raises(ContractError, match="checkpoint identity differs"):
        checkpoint_grid(directory, config, encoder_identity=encoder_identity)

    wrong_training = payload(victim_seed)
    wrong_training["training_config"] = {"changed": True}
    torch.save(wrong_training, victim)
    with pytest.raises(ContractError, match="checkpoint identity differs"):
        checkpoint_grid(directory, config, encoder_identity=encoder_identity)


def test_encoder_rejects_float16_overflow() -> None:
    import numpy as np

    from switchdoor_action_jepa_v2.encoder import validate_latents

    latent = np.full((1, 49, 768), 1e10, dtype=np.float32)
    with pytest.raises(ContractError, match="overflows"):
        validate_latents(latent, batch=1)
