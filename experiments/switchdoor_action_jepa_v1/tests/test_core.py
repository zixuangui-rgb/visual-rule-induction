from __future__ import annotations

from pathlib import Path

import pytest

from switchdoor_action_jepa.config import ContractError, load_config
from switchdoor_action_jepa.data import generate_data, read_jsonl, verify_data
from switchdoor_action_jepa.env import (
    Action,
    State,
    audit_layout,
    distance_to_goal,
    reachable_graph,
    sample_layout,
    step,
)


def _config_root(tmp_path: Path) -> Path:
    root = tmp_path / "experiment"
    (root / "config").mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / "config" / "experiment.json"
    (root / "config" / "experiment.json").write_bytes(source.read_bytes())
    return root


def test_fixed_button_rule_and_distance_labels() -> None:
    import random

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
        if distance == 0:
            continue
        assert any(distances[successor] == distance - 1 for successor in graph[state].values())
    closed = State(layout.button, False)
    opened = step(layout, closed, Action.INTERACT)
    assert opened.door_open is True
    assert step(layout, opened, Action.INTERACT) == opened
    for state in graph:
        if state.agent != layout.button:
            assert step(layout, state, Action.INTERACT) == state


def test_small_data_build_is_reproducible_and_split_by_orbit(tmp_path: Path) -> None:
    root = _config_root(tmp_path)
    config_path = root / "config" / "experiment.json"
    import json

    config = json.loads(config_path.read_text())
    config["data"]["root_counts"] = {"train": 3, "selection": 2, "confirmation": 2}
    config_path.write_text(json.dumps(config))
    summary = generate_data(base=root)
    assert summary["splits"]["train"]["layout_roots"] == 3
    assert verify_data(base=root)["splits"]["confirmation"]["layout_roots"] == 2
    owners: dict[str, str] = {}
    for split in ("train", "selection", "confirmation"):
        rows = read_jsonl(root / "data" / "layouts" / f"{split}.jsonl")
        for row in rows:
            assert row["orbit_key"] not in owners
            owners[row["orbit_key"]] = split
        transitions = read_jsonl(root / "data" / "transitions" / f"{split}.jsonl")
        assert {row["kind"] for row in transitions} == {
            "move_success",
            "move_blocked",
            "interact_open",
            "interact_noop",
        }


def test_data_verifier_rejects_changed_bfs_label_or_missing_transition(tmp_path: Path) -> None:
    root = _config_root(tmp_path)
    config_path = root / "config" / "experiment.json"
    import json

    config = json.loads(config_path.read_text())
    config["data"]["root_counts"] = {"train": 2, "selection": 1, "confirmation": 1}
    config_path.write_text(json.dumps(config))
    generate_data(base=root)
    path = root / "data" / "transitions" / "train.jsonl"
    pristine = path.read_text()
    rows = read_jsonl(path)
    rows[0]["next_distance"] += 7
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ContractError, match="graph or labels"):
        verify_data(base=root)
    path.write_text(pristine)
    rows = read_jsonl(path)
    path.write_text("\n".join(json.dumps(row) for row in rows[1:]) + "\n")
    with pytest.raises(ContractError, match="graph or labels"):
        verify_data(base=root)


def test_model_shapes_zero_init_and_finite_backward() -> None:
    torch = pytest.importorskip("torch")
    from switchdoor_action_jepa.models import (
        ActionPredictor,
        DirectQ,
        StateValue,
        jepa_action_scores,
    )

    model_config = load_config()["model"]
    latent = torch.randn(2, 49, 768)
    action = torch.tensor([0, 4])
    predictor = ActionPredictor(model_config)
    value = StateValue(model_config)
    direct_q = DirectQ(model_config)
    assert torch.equal(predictor.predict_next(latent, action, 0.5), latent)
    scores = jepa_action_scores(predictor, value, latent, residual_scale=0.5)
    assert scores.shape == (2, 5)
    assert direct_q(latent).shape == (2, 5)
    loss = (
        predictor(latent, action).square().mean()
        + value(latent).square().mean()
        + direct_q(latent).square().mean()
    )
    assert torch.isfinite(loss)
    loss.backward()


def test_scoring_keeps_all_registered_episodes_in_denominator() -> None:
    from switchdoor_action_jepa.evaluate import score_rows

    config = load_config()
    config["training"]["seeds"] = [1]
    config["data"]["root_counts"]["confirmation"] = 2
    config["evaluation"]["bootstrap_resamples"] = 20
    rows = []
    for layout_id in ("a", "b"):
        for arm in config["evaluation"]["arms"]:
            rows.append(
                {
                    "seed": 1,
                    "layout_id": layout_id,
                    "arm": arm,
                    "success": layout_id == "a",
                    "opened_door": True,
                    "oracle_actions": 5,
                    "action_count": 5 if layout_id == "a" else 10,
                    "invalid_actions": 0,
                }
            )
    summary = score_rows(rows, config=config)
    assert summary["action_jepa_value"]["success_rate"] == 0.5
    assert summary["paired_action_jepa_minus_direct_q"]["decision"] == "inconclusive"
    with pytest.raises(ContractError):
        score_rows(rows[:-1], config=config)


def test_confirmation_latents_require_frozen_checkpoint_grid(tmp_path: Path) -> None:
    from switchdoor_action_jepa.encoder import cache_latents

    root = _config_root(tmp_path)
    config_path = root / "config" / "experiment.json"
    import json

    config = json.loads(config_path.read_text())
    config["training"]["seeds"] = [1]
    config_path.write_text(json.dumps(config))
    with pytest.raises(ContractError, match="registered checkpoints"):
        cache_latents(
            factory_spec="not.imported:because_gate_runs_first",
            source_root=tmp_path,
            checkpoint_path=tmp_path / "missing.pt",
            device="cpu",
            batch_size=1,
            splits=["confirmation"],
            checkpoint_dir=tmp_path / "checkpoints",
            base=root,
        )


def test_checkpoint_loader_rejects_wrong_seed_or_model_config(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from switchdoor_action_jepa.evaluate import _load_checkpoint
    from switchdoor_action_jepa.models import ActionPredictor, DirectQ, StateValue

    config = load_config()
    model_config = config["model"]
    checkpoint = {
        "protocol_id": config["protocol_id"],
        "seed": -1,
        "residual_scale": 1.0,
        "model_config": model_config,
        "encoder_identity": {"test": True},
        "predictor": ActionPredictor(model_config).state_dict(),
        "value": StateValue(model_config).state_dict(),
        "direct_q": DirectQ(model_config).state_dict(),
    }
    path = tmp_path / "seed_unregistered.pt"
    torch.save(checkpoint, path)
    with pytest.raises(ContractError, match="seed is not registered"):
        _load_checkpoint(
            path,
            config=config,
            encoder_identity={"test": True},
            device=torch.device("cpu"),
        )

    checkpoint["seed"] = int(config["training"]["seeds"][0])
    checkpoint["model_config"] = {**model_config, "hidden_dim": 64}
    torch.save(checkpoint, path)
    with pytest.raises(ContractError, match="model config differs"):
        _load_checkpoint(
            path,
            config=config,
            encoder_identity={"test": True},
            device=torch.device("cpu"),
        )


def test_training_requires_matching_latent_receipt(tmp_path: Path) -> None:
    import json

    from switchdoor_action_jepa.encoder import require_latent_receipt

    root = _config_root(tmp_path)
    with pytest.raises(ContractError, match="missing latent cache receipt"):
        require_latent_receipt(("train", "selection"), base=root)
    path = root / "data" / "audits" / "latent_cache_train_selection.json"
    path.parent.mkdir(parents=True)
    config = load_config(root / "config" / "experiment.json")
    path.write_text(
        json.dumps(
            {
                "protocol_id": config["protocol_id"],
                "splits": ["train", "selection"],
                "feature_contract": {},
                "unique_frames": 0,
                "encoded_frames": 0,
            }
        )
    )
    with pytest.raises(ContractError, match="feature contract differs"):
        require_latent_receipt(("train", "selection"), base=root)


def test_encoder_rejects_float16_overflow() -> None:
    import numpy as np

    from switchdoor_action_jepa.encoder import validate_latents

    latent = np.full((1, 49, 768), 1e10, dtype=np.float32)
    with pytest.raises(ContractError, match="overflows"):
        validate_latents(latent, batch=1)
