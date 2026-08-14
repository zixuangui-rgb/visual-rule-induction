from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from switchdoor_action_jepa_v3_2.config import (
    CONDITION_IDS,
    SUCCESSOR_MODES,
    ContractError,
    load_config,
    write_json,
    write_jsonl,
)
from switchdoor_action_jepa_v3_2.data import (
    BeliefDataset,
    DualTargetValueDataset,
    _replay_predecessor_orbits,
    _replay_registered_roots,
    _value_rows,
    collate_belief_batch,
    collate_value_batch,
    model_facing_belief_record,
    same_color_donor_map,
)
from switchdoor_action_jepa_v3_2.encoder import (
    external_predictor_grid,
    inherited_encoder_feature_identity,
    scientific_config_sha256,
    state_dict_sha256,
)
from switchdoor_action_jepa_v3_2.env import (
    goal_position,
    layout_orbit_key,
    layout_to_dict,
    reachable_graph,
    sample_layout,
)
from switchdoor_action_jepa_v3_2.evaluate import _load_checkpoint, score_rows
from switchdoor_action_jepa_v3_2.models import (
    ActionPredictor,
    BeliefHead,
    DualTargetValue,
    candidate_successors,
    dual_target_action_values,
)
from switchdoor_action_jepa_v3_2.train import (
    _checkpoint,
    _fit_belief,
    _fit_value,
    _load_external_predictor,
    _strict_directional_terms,
    _validate_external_encoder_feature_grid,
)


def test_config_is_the_registered_v32_contract() -> None:
    config = load_config()
    assert config["protocol_id"] == "switchdoor-action-jepa-v3-2-explicit-belief"
    assert config["data"]["generation_seeds"] == {
        "train": 2026081511,
        "selection": 2026081512,
        "confirmation": 2026081513,
    }
    assert tuple(config["evaluation"]["conditions"]) == CONDITION_IDS
    assert tuple(config["evaluation"]["successor_modes"]) == SUCCESSOR_MODES
    assert config["evaluation"]["formal_condition"] == "learned"
    assert config["evaluation"]["formal_successor_mode"] == "predicted"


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
    for seed in (2026081311, 2026081511):
        left, right = random.Random(seed), random.Random(seed)
        for _ in range(8):
            expected = module.sample_layout(
                left, minimum_actions=8, maximum_actions=24, maximum_extra_walls=3
            )
            observed = sample_layout(
                right, minimum_actions=8, maximum_actions=24, maximum_extra_walls=3
            )
            assert module.layout_to_dict(expected) == layout_to_dict(observed)
            assert module.layout_orbit_key(expected) == layout_orbit_key(observed)


def test_registered_root_replay_excludes_all_v3_and_v31_orbits() -> None:
    config = load_config()
    excluded = _replay_predecessor_orbits(config)
    roots, current = _replay_registered_roots(config)
    assert len(excluded) == 1728
    assert len(current) == 864
    assert excluded.isdisjoint(current)
    assert {split: len(rows) for split, rows in roots.items()} == {
        "train": 128,
        "selection": 32,
        "confirmation": 128,
    }
    assert {
        level["orbit_key"] for rows in roots.values() for root in rows for level in root["levels"]
    } == current


def test_strict_disagreement_means_disjoint_optimal_sets() -> None:
    layout = sample_layout(
        random.Random(11), minimum_actions=8, maximum_actions=24, maximum_extra_walls=3
    )
    rows = _value_rows("root", 2, layout, split="train", gamma=0.95, resolution=448, images=None)
    assert rows and any(row["strict_disagreement"] for row in rows)
    physical_graph = reachable_graph(layout, None)
    assert len(rows) == len(physical_graph)
    covered_positions = {tuple(row["state"]["agent"]) for row in rows}
    assert (
        goal_position(layout, "green").row,
        goal_position(layout, "green").col,
    ) in covered_positions
    assert (
        goal_position(layout, "blue").row,
        goal_position(layout, "blue").col,
    ) in covered_positions
    saw_old_critical_but_not_strict = False
    for row in rows:
        green, blue = row["optimal_mask_green"], row["optimal_mask_blue"]
        disjoint = not any(g and b for g, b in zip(green, blue, strict=True))
        assert row["strict_disagreement"] is disjoint
        assert green == [value == max(row["q_green"]) for value in row["q_green"]]
        assert blue == [value == max(row["q_blue"]) for value in row["q_blue"]]
        saw_old_critical_but_not_strict |= green != blue and not disjoint
    assert saw_old_critical_but_not_strict


def test_model_facing_belief_strips_trainer_label() -> None:
    private = {
        "root_id": "r0",
        "game_id": "g0",
        "target_color": "green",
        "target_index": 0,
        "win_successor_frame_id": "frame",
        "support": {"trajectory_id": "trajectory"},
    }
    visible = model_facing_belief_record(private)
    assert visible == {"win_successor_frame_id": "frame"}


def test_same_color_donor_is_next_sorted_root_and_never_self(tmp_path: Path) -> None:
    records = []
    for root in ("r2", "r0", "r1"):
        for index, color in enumerate(("green", "blue")):
            records.append(
                {
                    "root_id": root,
                    "game_id": f"{root}-{color}",
                    "target_color": color,
                    "target_index": index,
                    "win_successor_frame_id": f"{root}-{color}-frame",
                    "support": {"trajectory_id": f"{root}-{color}-trajectory"},
                }
            )
    destination = tmp_path / "data" / "belief_samples" / "confirmation.jsonl"
    write_jsonl(destination, records)
    donors = same_color_donor_map("confirmation", base=tmp_path)
    assert donors[("r0", "green")]["root_id"] == "r1"
    assert donors[("r1", "blue")]["root_id"] == "r2"
    assert donors[("r2", "green")]["root_id"] == "r0"
    assert all(
        root != row["root_id"] and color == row["target_color"]
        for (root, color), row in donors.items()
    )


def test_dataset_and_collate_tensor_contracts(tmp_path: Path) -> None:
    latent_root = tmp_path / "data" / "latents"
    latent_root.mkdir(parents=True)
    identities = ("win", "current", "n0", "n1", "n2", "n3", "n4")
    for index, identity in enumerate(identities):
        np.save(
            latent_root / f"{identity}.npy",
            np.full((49, 768), index, dtype=np.float16),
            allow_pickle=False,
        )
    write_jsonl(
        tmp_path / "data" / "belief_samples" / "train.jsonl",
        [
            {
                "root_id": "r0",
                "game_id": "g0",
                "target_color": "green",
                "target_index": 0,
                "win_successor_frame_id": "win",
                "support": {"trajectory_id": "t0"},
            }
        ],
    )
    write_jsonl(
        tmp_path / "data" / "value_rows" / "train.jsonl",
        [
            {
                "root_id": "r0",
                "level_index": 2,
                "physical_state_id": "s0",
                "frame_id": "current",
                "next_frame_ids": ["n0", "n1", "n2", "n3", "n4"],
                "actions": [0, 1, 2, 3, 4],
                "q_green": [1.0, 0.9, 0.8, 0.7, 0.6],
                "q_blue": [0.6, 0.7, 0.8, 0.9, 1.0],
                "optimal_mask_green": [True, False, False, False, False],
                "optimal_mask_blue": [False, False, False, False, True],
                "strict_disagreement": True,
            }
        ],
    )
    belief = BeliefDataset("train", base=tmp_path)
    values = DualTargetValueDataset("train", base=tmp_path)
    belief_batch = collate_belief_batch([belief[0]])
    value_batch = collate_value_batch([values[0]])
    assert belief.stratum_flags == [0]
    assert set(belief[0]) == {"win_successor_latent", "target_index"}
    assert set(belief_batch) == {"win_successor_latent", "target_index"}
    assert belief_batch["win_successor_latent"].shape == (1, 49, 768)
    assert belief_batch["target_index"].dtype == torch.long
    assert values.stratum_flags == [True]
    assert value_batch["current_latent"].shape == (1, 49, 768)
    assert value_batch["real_next_latents"].shape == (1, 5, 49, 768)
    assert value_batch["strict_disagreement"].dtype == torch.bool


def test_model_shapes_backward_and_frozen_predictor() -> None:
    config = load_config()["model"]
    predictor = ActionPredictor(config).eval().requires_grad_(False)
    belief_head = BeliefHead(config)
    dual_value = DualTargetValue(config)
    evidence = torch.randn(2, 49, 768)
    logits = belief_head(evidence)
    assert logits.shape == (2, 2) and torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert any(parameter.grad is not None for parameter in belief_head.parameters())

    current = torch.randn(2, 49, 768)
    predicted = candidate_successors(predictor, current, residual_scale=0.25)
    values = dual_target_action_values(dual_value, predicted)
    assert values.shape == (2, 5, 2) and torch.isfinite(values).all()
    values.square().mean().backward()
    assert any(parameter.grad is not None for parameter in dual_value.parameters())
    assert all(parameter.grad is None for parameter in predictor.parameters())


def test_directional_ranking_only_uses_disjoint_rows() -> None:
    target_values = torch.zeros(2, 5, 2)
    green = torch.tensor([[True, False, False, False, False], [True, True, False, False, False]])
    blue = torch.tensor([[False, True, False, False, False], [False, True, False, False, False]])
    strict = torch.tensor([True, False])
    losses, satisfied = _strict_directional_terms(target_values, green, blue, strict, margin=0.05)
    assert losses.shape == (1,) and satisfied.shape == (1,)
    with pytest.raises(ContractError, match="disjoint-set definition"):
        _strict_directional_terms(
            target_values, green, blue, torch.tensor([True, True]), margin=0.05
        )


def _synthetic_confirmation(config: dict, *, roots: int = 2):
    rows, belief_rows, strict_rows = [], [], []
    for root_index in range(roots):
        root = f"r{root_index}"
        for seed in config["training"]["seeds"]:
            for color_index, color in enumerate(("green", "blue")):
                belief_rows.append(
                    {
                        "seed": seed,
                        "root_id": root,
                        "evidence_target_color": color,
                        "target_index": color_index,
                        "p_green": float(color_index == 0),
                        "p_blue": float(color_index == 1),
                        "predicted_color": color,
                        "correct": True,
                        "correct_class_probability": 1.0,
                        "cross_entropy": 0.0,
                        "brier": 0.0,
                    }
                )
                for level in (2, 3):
                    for condition in CONDITION_IDS:
                        for mode in SUCCESSOR_MODES:
                            first_target = color
                            if condition == "opposite":
                                first_target = "blue" if color == "green" else "green"
                            efficiency = 0.0 if condition == "uniform" else 1.0
                            rows.append(
                                {
                                    "seed": seed,
                                    "root_id": root,
                                    "target_color": color,
                                    "level": level,
                                    "condition": condition,
                                    "successor_mode": mode,
                                    "success": efficiency > 0,
                                    "efficiency": efficiency,
                                    "first_target": first_target,
                                    "first_target_correct": first_target == color,
                                    "wrong_goal_visits": int(first_target != color),
                                    "invalid_actions": 0,
                                    "failure_phase": "success" if efficiency else "before_open",
                                }
                            )
                            selected = color_index
                            evidence_optimal = True
                            if condition == "opposite":
                                selected = 1 - color_index
                            strict_rows.append(
                                {
                                    "seed": seed,
                                    "root_id": root,
                                    "level": level,
                                    "physical_state_id": f"{root}:L{level}:s0",
                                    "target_color": color,
                                    "condition": condition,
                                    "successor_mode": mode,
                                    "selected_action": selected,
                                    "selected_actual_optimal": selected == color_index,
                                    "selected_evidence_optimal": evidence_optimal,
                                    "graph_q_mse": 0.0,
                                    "directional_margin_satisfied": True,
                                }
                            )
    changed = {
        **config,
        "data": {
            **config["data"],
            "root_counts": {**config["data"]["root_counts"], "confirmation": roots},
        },
        "evaluation": {**config["evaluation"], "bootstrap_resamples": 1000},
    }
    return rows, belief_rows, strict_rows, changed


def test_scoring_uses_fixed_grid_and_registered_two_part_gate() -> None:
    rows, belief_rows, strict_rows, config = _synthetic_confirmation(load_config())
    result = score_rows(rows, belief_rows=belief_rows, strict_rows=strict_rows, config=config)
    assert result["main_learned_minus_uniform"]["mean"] == 1.0
    assert result["opposite_directional_flip"]["mean"] == 1.0
    assert result["qualified"] is True
    assert result["belief"]["overall"]["classification_accuracy"] == 1.0
    assert result["strict_disagreement"]["opposite_directional_flip"]["mean"] == 1.0
    with pytest.raises(ContractError, match="grid incomplete"):
        score_rows(rows[:-1], belief_rows=belief_rows, strict_rows=strict_rows, config=config)
    with pytest.raises(ContractError, match="belief confirmation grid incomplete"):
        score_rows(rows, belief_rows=belief_rows[:-1], strict_rows=strict_rows, config=config)
    with pytest.raises(ContractError, match="strict-state condition/mode grid incomplete"):
        score_rows(rows, belief_rows=belief_rows, strict_rows=strict_rows[:-1], config=config)


def test_no_target_reached_never_counts_as_opposite_flip() -> None:
    rows, belief_rows, strict_rows, config = _synthetic_confirmation(load_config())
    for row in rows:
        if row["condition"] == "opposite":
            row["first_target"] = None
            row["first_target_correct"] = False
    result = score_rows(rows, belief_rows=belief_rows, strict_rows=strict_rows, config=config)
    assert result["opposite_directional_flip"]["mean"] == 0.0
    assert result["qualified"] is False


def test_external_predictor_grid_rejects_mutated_state(tmp_path: Path) -> None:
    config = load_config()
    directory = tmp_path / "a1_paired_gru"
    directory.mkdir(parents=True)
    predictor = ActionPredictor(config["model"])
    state = predictor.state_dict()
    identity = state_dict_sha256(state)
    for seed in config["training"]["seeds"]:
        torch.save(
            {
                "checkpoint_schema": "switchdoor-action-jepa-v3-1-v1",
                "protocol_id": config["training"]["external_predictor"]["source_protocol_id"],
                "arm_id": "a1_paired_gru",
                "seed": seed,
                "scientific_config_sha256": config["training"]["external_predictor"][
                    "source_scientific_config_sha256"
                ],
                "encoder_identity": {
                    "factory": "factory",
                    "feature_contract": {"shape": [49, 768]},
                },
                "model_config": config["model"],
                "predictor_identity_sha256": identity,
                "predictor": state,
                "residual_scale": 0.25,
            },
            directory / f"seed_{seed}.pt",
        )
    grid = external_predictor_grid(tmp_path, config)
    assert set(grid) == set(config["training"]["seeds"])
    changed = directory / f"seed_{config['training']['seeds'][0]}.pt"
    payload = torch.load(changed, weights_only=True)
    mutated = dict(payload["predictor"])
    first = next(iter(mutated))
    mutated[first] = mutated[first].clone()
    mutated[first].view(-1)[0] += 1
    payload["predictor"] = mutated
    torch.save(payload, changed)
    with pytest.raises(ContractError, match="state differs"):
        external_predictor_grid(tmp_path, config)


def test_external_encoder_feature_contract_mismatch_is_rejected() -> None:
    config = load_config()
    shared = {
        key: config["encoder"][key]
        for key in (
            "model_id",
            "source_commit",
            "checkpoint_sha256",
            "model_input_size",
            "native_patch_grid",
            "pool_grid",
            "output_shape",
            "frozen",
        )
    }
    shared["cache_dtype"] = "float16"
    current = {
        "factory": "v32:factory",
        "feature_contract": {
            **shared,
            "architecture": config["encoder"]["architecture"],
            "checkpoint_key": config["encoder"]["checkpoint_key"],
        },
    }
    grid = {
        1: {
            "encoder_identity": {
                "factory": "v31:factory",
                "feature_contract": shared,
            }
        }
    }
    assert _validate_external_encoder_feature_grid(grid, current) == {"feature_contract": shared}
    grid[1]["encoder_identity"]["feature_contract"] = {
        **shared,
        "checkpoint_sha256": "different",
    }
    with pytest.raises(ContractError, match="different encoder feature contract"):
        _validate_external_encoder_feature_grid(grid, current)


def test_encoder_checkpoint_key_is_locked(tmp_path: Path) -> None:
    config = load_config()
    config["encoder"]["checkpoint_key"] = "another_weight_tree"
    path = tmp_path / "experiment.json"
    write_json(path, config)
    with pytest.raises(ContractError, match="canonical frozen V-JEPA feature contract changed"):
        load_config(path)


def test_v32_checkpoint_loads_with_v31_shared_feature_identity(tmp_path: Path) -> None:
    config = load_config()
    seed = int(config["training"]["seeds"][0])
    feature_contract = {
        key: config["encoder"][key]
        for key in (
            "model_id",
            "architecture",
            "source_commit",
            "checkpoint_key",
            "checkpoint_sha256",
            "model_input_size",
            "native_patch_grid",
            "pool_grid",
            "output_shape",
            "frozen",
        )
    }
    feature_contract["cache_dtype"] = "float16"
    encoder_identity = {
        "factory": "v32:factory",
        "feature_contract": feature_contract,
        "frame_set_sha256": "frames",
        "latent_set_sha256": "latents",
    }
    predictor = ActionPredictor(config["model"]).eval().requires_grad_(False)
    belief = BeliefHead(config["model"])
    value = DualTargetValue(config["model"])
    predictor_identity = state_dict_sha256(predictor.state_dict())
    external = {
        "file_sha256": "1" * 64,
        "predictor_identity_sha256": predictor_identity,
        "residual_scale": 0.25,
    }
    external_identity = {
        "path_sha256": external["file_sha256"],
        "identity_sha256": predictor_identity,
        "source_config_sha256": config["training"]["external_predictor"][
            "source_scientific_config_sha256"
        ],
        "encoder_feature_identity": inherited_encoder_feature_identity(encoder_identity),
    }
    payload = _checkpoint(
        config=config,
        config_sha256=scientific_config_sha256(config),
        encoder_identity=encoder_identity,
        seed=seed,
        predictor=predictor,
        belief_head=belief,
        dual_value=value,
        residual_scale=0.25,
        external_identity=external_identity,
    )
    path = tmp_path / f"seed_{seed}.pt"
    torch.save(payload, path)
    loaded = _load_checkpoint(
        path,
        config=config,
        device=torch.device("cpu"),
        encoder_identity=encoder_identity,
        external=external,
    )
    assert loaded["seed"] == seed
    assert all(
        not parameter.requires_grad
        for module in loaded["modules"]
        for parameter in module.parameters()
    )


def test_tiny_external_predictor_belief_and_value_training_chain(tmp_path: Path) -> None:
    config = load_config()
    seed = int(config["training"]["seeds"][0])
    source = tmp_path / "a1_paired_gru"
    source.mkdir(parents=True)
    predictor = ActionPredictor(config["model"])
    state = predictor.state_dict()
    identity = state_dict_sha256(state)
    torch.save(
        {
            "protocol_id": config["training"]["external_predictor"]["source_protocol_id"],
            "arm_id": "a1_paired_gru",
            "seed": seed,
            "scientific_config_sha256": config["training"]["external_predictor"][
                "source_scientific_config_sha256"
            ],
            "model_config": config["model"],
            "predictor_identity_sha256": identity,
            "predictor": state,
            "residual_scale": 0.25,
        },
        source / f"seed_{seed}.pt",
    )
    loaded, scale, _identity = _load_external_predictor(
        tmp_path,
        seed=seed,
        model_config=config["model"],
        external_config=config["training"]["external_predictor"],
        device=torch.device("cpu"),
    )

    class TinyDataset(torch.utils.data.Dataset):
        def __init__(self, rows, flags):
            self.rows = rows
            self.stratum_flags = flags

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    belief_rows = [
        {
            "win_successor_latent": torch.randn(49, 768),
            "target_index": torch.tensor(index % 2, dtype=torch.long),
        }
        for index in range(4)
    ]
    belief_data = TinyDataset(belief_rows, [False, True, False, True])
    belief_config = {**config["training"]["belief"], "epochs": 1, "batch_size": 4}
    belief_head = BeliefHead(config["model"])
    belief_report = _fit_belief(
        belief_head,
        belief_data,
        belief_data,
        config=belief_config,
        device=torch.device("cpu"),
        seed=17,
    )

    value_rows = []
    for index in range(4):
        strict = index < 2
        green_mask = torch.tensor([True, False, False, False, False])
        blue_mask = torch.tensor(
            [False, True, False, False, False] if strict else [True, False, False, False, False]
        )
        value_rows.append(
            {
                "current_latent": torch.randn(49, 768),
                "actions": torch.arange(5),
                "real_next_latents": torch.randn(5, 49, 768),
                "q_green": torch.tensor([1.0, 0.8, 0.7, 0.6, 0.5]),
                "q_blue": torch.tensor(
                    [0.8, 1.0, 0.7, 0.6, 0.5] if strict else [1.0, 0.8, 0.7, 0.6, 0.5]
                ),
                "optimal_mask_green": green_mask,
                "optimal_mask_blue": blue_mask,
                "strict_disagreement": torch.tensor(strict),
                "root_id": f"r{index}",
                "level": 2,
                "physical_state_id": f"s{index}",
            }
        )
    value_data = TinyDataset(value_rows, [True, True, False, False])
    value_config = {**config["training"]["value"], "epochs": 1, "batch_size": 4}
    dual_value = DualTargetValue(config["model"])
    value_report = _fit_value(
        loaded,
        dual_value,
        value_data,
        value_data,
        residual_scale=scale,
        config=value_config,
        device=torch.device("cpu"),
        seed=19,
    )
    assert belief_report["fixed_epoch"] == 1
    assert value_report["fixed_epoch"] == 1
    assert all(parameter.grad is None for parameter in loaded.parameters())


def test_scientific_config_hash_is_order_invariant() -> None:
    config = load_config()
    assert scientific_config_sha256(config) == scientific_config_sha256(
        dict(reversed(list(config.items())))
    )
