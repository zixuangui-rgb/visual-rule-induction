from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from switchdoor_action_jepa_v3_2_1.config import (
    CONDITION_IDS,
    READER_IDS,
    ContractError,
    load_config,
)
from switchdoor_action_jepa_v3_2_1.data import (
    BeliefTwinDataset,
    TwinRootBatchSampler,
    _replay_registered_roots,
    collate_belief_batch,
    data_paths,
    donor_dyad_id,
)
from switchdoor_action_jepa_v3_2_1.encoder import (
    _selection_receipt_identity,
    external_v32_grid,
    scientific_config_sha256,
    validate_dual_grid,
)
from switchdoor_action_jepa_v3_2_1.env import (
    TargetColor,
    audit_layout,
    sample_layout,
    shortest_plan,
)
from switchdoor_action_jepa_v3_2_1.evaluate import (
    _load_reader,
    _recovery_summary,
    _validate_reader_source_bindings,
    _validate_recorded_selection,
    choose_winner,
    score_rows,
)
from switchdoor_action_jepa_v3_2_1.models import (
    ActionPredictor,
    DualTargetValue,
    build_reader,
    parameter_count,
    reader_architecture_identity,
    weighted_action_scores,
)
from switchdoor_action_jepa_v3_2_1.train import _state_dict_sha256


def test_config_freezes_fresh_reader_contract() -> None:
    config = load_config()
    assert config["data"]["root_counts"] == {
        "train": 512,
        "selection": 128,
        "confirmation": 128,
    }
    assert tuple(config["readers"]) == READER_IDS
    assert config["training"]["reader"]["optimizer_steps"] == 2048
    assert config["evaluation"]["conditions"] == list(CONDITION_IDS)
    assert config["qualification"]["oracle_headroom"]
    assert config["qualification"]["oracle_directional_flip_ceiling"]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    (("encoder", "architecture", "wrong"), ("diagnostic", "seed", 0)),
)
def test_config_rejects_encoder_or_diagnostic_identity_mutation(
    tmp_path: Path,
    section: str,
    key: str,
    value: object,
) -> None:
    config = copy.deepcopy(load_config())
    if section == "encoder":
        config["encoder"][key] = value
    else:
        config["diagnostics"]["legacy_v3_2"]["old_t7_extension"][key] = value
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ContractError):
        load_config(path)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    (
        ("task", "render_resolution", 224),
        ("training", "learning_rate", 9.0),
        ("evaluation", "action_cap_oracle_factor", 0.0),
        ("evaluation", "bootstrap_resamples", 1000),
        ("evaluation", "bootstrap_seed", 7),
    ),
)
def test_config_rejects_scientific_budget_mutation(
    tmp_path: Path,
    section: str,
    key: str,
    value: object,
) -> None:
    config = copy.deepcopy(load_config())
    if section == "training":
        config[section]["reader"][key] = value
    else:
        config[section][key] = value
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ContractError):
        load_config(path)


def test_registered_bank_replays_all_exclusions_and_fresh_roots() -> None:
    rows, bank = _replay_registered_roots(load_config())
    assert {split: len(split_rows) for split, split_rows in rows.items()} == {
        "train": 512,
        "selection": 128,
        "confirmation": 128,
    }
    assert len(bank) == 1536


def test_environment_has_two_distinct_factual_win_twins() -> None:
    layout = sample_layout(
        random.Random(17),
        minimum_actions=8,
        maximum_actions=24,
        maximum_extra_walls=3,
    )
    audit = audit_layout(layout, minimum_actions=8, maximum_actions=24)
    assert set(audit) == {"green", "blue"}
    green_plan = shortest_plan(layout, TargetColor.GREEN)
    blue_plan = shortest_plan(layout, TargetColor.BLUE)
    assert green_plan and blue_plan
    assert layout.green_goal != layout.blue_goal


def _fake_dataset_root(base: Path, roots: int = 2) -> None:
    paths = data_paths(base)
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for root_index in range(roots):
        for target_index, target in enumerate(("green", "blue")):
            frame = f"frame_{root_index}_{target}"
            rows.append(
                {
                    "split": "train",
                    "root_id": f"root_{root_index}",
                    "target_color": target,
                    "target_index": target_index,
                    "support": {"level_index": 1, "events": []},
                    "frame_id": frame,
                }
            )
            np.save(
                paths["latents_7x7"] / f"{frame}.npy",
                np.full((49, 768), root_index + target_index, dtype=np.float16),
                allow_pickle=False,
            )
            np.save(
                paths["latents_24x24"] / f"{frame}.npy",
                np.full((576, 768), root_index + target_index, dtype=np.float16),
                allow_pickle=False,
            )
    with (paths["beliefs"] / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_dataset_collate_and_sampler_are_exactly_root_paired(tmp_path: Path) -> None:
    _fake_dataset_root(tmp_path, roots=4)
    dataset = BeliefTwinDataset("train", base=tmp_path)
    item = dataset[0]
    assert set(item) == {
        "root_id",
        "target_color",
        "target_index",
        "frame_id",
        "tokens_7x7",
        "tokens_24x24",
    }
    batch = collate_belief_batch([dataset[0], dataset[1]])
    assert batch["tokens_7x7"].shape == (2, 49, 768)
    assert batch["tokens_24x24"].shape == (2, 576, 768)
    sampler = TwinRootBatchSampler(dataset.rows, roots_per_batch=2, seed=7)
    emitted = list(iter(sampler))
    assert len(emitted) == 2
    assert sorted(index for batch_indices in emitted for index in batch_indices) == list(range(8))
    for batch_indices in emitted:
        roots = [dataset.rows[index]["root_id"] for index in batch_indices]
        assert len(set(roots)) == 2
        assert all(roots.count(root) == 2 for root in set(roots))
    assert sampler.last_receipt == {
        "epoch": 1,
        "roots": 4,
        "unique_roots": 4,
        "batches": 2,
        "roots_per_batch": 2,
        "frames_per_batch": 4,
        "replacement": False,
    }


def test_dual_grid_cache_derives_registered_pool_from_one_native_output() -> None:
    native = np.random.default_rng(3).normal(size=(2, 576, 768)).astype(np.float32)
    native_cached, pooled_cached = validate_dual_grid(native, batch=2)
    assert native_cached.shape == (2, 576, 768)
    assert pooled_cached.shape == (2, 49, 768)
    assert native_cached.dtype == np.float16
    assert pooled_cached.dtype == np.float16
    with pytest.raises(Exception, match="native encoder output"):
        validate_dual_grid(np.zeros((2, 49, 768), dtype=np.float32), batch=2)


def test_action_scoring_rejects_nonfinite_controller_values() -> None:
    target_values = torch.zeros(1, 5, 2)
    target_values[0, 2, 0] = float("nan")
    with pytest.raises(ContractError, match="target_values"):
        weighted_action_scores(target_values, torch.tensor([[0.5, 0.5]]))


def test_confirmation_selection_binding_rejects_another_latent_cache(tmp_path: Path) -> None:
    receipt = tmp_path / "selection.json"
    receipt.write_text(
        json.dumps({"winner_reader_id": "l7", "latent_receipt_sha256": "cache-a"}),
        encoding="utf-8",
    )
    with pytest.raises(ContractError, match="selection receipt identity"):
        _selection_receipt_identity(
            receipt,
            train_selection_receipt_sha256="cache-b",
            checkpoint_dir=tmp_path / "checkpoints",
            config=load_config(),
            base=tmp_path,
        )


def _selection_rows(scores: dict[str, float], roots: int = 3) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for reader_id, score in scores.items():
        for seed in load_config()["training"]["seeds"]:
            for root_index in range(roots):
                for target in ("green", "blue"):
                    rows.append(
                        {
                            "reader_id": reader_id,
                            "seed": seed,
                            "root_id": f"root_{root_index}",
                            "target_color": target,
                            "cross_entropy": score,
                        }
                    )
    return rows


def test_selection_uses_root_mean_ce_and_exact_tie_priority() -> None:
    config = load_config()
    winner, scores = choose_winner(
        _selection_rows({"t7_repaired": 0.4, "l7": 0.2, "l24": 0.3}),
        config=config,
    )
    assert winner == "l7"
    assert scores["l7"] == pytest.approx(0.2)
    winner, _scores = choose_winner(
        _selection_rows({"t7_repaired": 0.2, "l7": 0.2, "l24": 0.2}),
        config=config,
    )
    assert winner == "t7_repaired"


def test_recorded_selection_is_recomputed_from_its_rows() -> None:
    config = load_config()
    roots = ["root_0", "root_1"]
    rows = _selection_rows({"t7_repaired": 0.3, "l7": 0.2, "l24": 0.4}, roots=2)
    winner, scores = choose_winner(rows, config=config)
    receipt = {
        "winner_reader_id": winner,
        "reader_scores": scores,
        "classification_rows": rows,
    }
    _validate_recorded_selection(receipt, config=config, roots=roots)
    receipt["winner_reader_id"] = "l24"
    with pytest.raises(Exception, match="cannot be reproduced"):
        _validate_recorded_selection(receipt, config=config, roots=roots)


def _synthetic_confirmation(
    *,
    oracle_capable: bool,
    root_count: int = 4,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[str], dict]:
    config = copy.deepcopy(load_config())
    config["evaluation"]["bootstrap_resamples"] = 300
    roots = [f"root_{index}" for index in range(root_count)]
    classification: list[dict[str, object]] = []
    episodes: list[dict[str, object]] = []
    for reader_id in READER_IDS:
        for seed in config["training"]["seeds"]:
            for root in roots:
                for target_index, target in enumerate(("green", "blue")):
                    classification.append(
                        {
                            "reader_id": reader_id,
                            "seed": seed,
                            "root_id": root,
                            "target_color": target,
                            "target_index": target_index,
                            "prediction": target_index,
                            "correct": True,
                            "cross_entropy": 0.01,
                            "correct_probability": 0.99,
                            "logit_green": 5.0 if target == "green" else -5.0,
                            "logit_blue": 5.0 if target == "blue" else -5.0,
                        }
                    )
    efficiency = {
        "learned": 0.70,
        "uniform": 0.20,
        "opposite": 0.10,
        "same_color_donor": 0.65,
        "oracle": 0.80 if oracle_capable else 0.20,
        "oracle_opposite": 0.10,
    }
    for seed in config["training"]["seeds"]:
        for root in roots:
            for target in ("green", "blue"):
                opposite = "blue" if target == "green" else "green"
                for condition in CONDITION_IDS:
                    for mode in ("predicted", "real"):
                        if condition in ("learned", "same_color_donor"):
                            first_target = target
                        elif condition == "opposite":
                            first_target = opposite
                        elif condition == "oracle":
                            first_target = target if oracle_capable else None
                        elif condition == "oracle_opposite":
                            first_target = opposite if oracle_capable else None
                        else:
                            first_target = None
                        episodes.append(
                            {
                                "seed": seed,
                                "root_id": root,
                                "target_color": target,
                                "condition": condition,
                                "successor_mode": mode,
                                "efficiency": efficiency[condition],
                                "first_target": first_target,
                            }
                        )
    return classification, episodes, roots, config


def test_score_rows_applies_all_gates_donor_dyads_and_loso() -> None:
    classification, episodes, roots, config = _synthetic_confirmation(oracle_capable=True)
    result = score_rows(
        classification,
        episodes,
        winner="l7",
        config=config,
        expected_root_ids=roots,
    )
    assert result["qualified"] is True
    assert result["status"] == "qualified"
    assert result["donor_dyad_units"] == 2
    assert result["qualification_metrics"]["recovery_ratio"]["ci95"][0] > 0.5
    assert result["leave_one_seed_out_pass"] is True
    assert len(result["leave_one_seed_out"]) == 5


def test_oracle_failure_is_indeterminate_not_reader_failure() -> None:
    classification, episodes, roots, config = _synthetic_confirmation(oracle_capable=False)
    result = score_rows(
        classification,
        episodes,
        winner="l7",
        config=config,
        expected_root_ids=roots,
    )
    assert result["qualified"] is False
    assert result["oracle_capable"] is False
    assert result["status"] == "indeterminate_downstream_no_go"
    assert result["qualification_metrics"]["recovery_ratio"]["ci95"] is None
    assert (
        result["qualification_metrics"]["recovery_ratio"]["invalid_count"]
        == config["evaluation"]["bootstrap_resamples"]
    )


def test_oracle_loso_instability_is_indeterminate_not_reader_failure() -> None:
    classification, episodes, roots, config = _synthetic_confirmation(oracle_capable=True)
    unstable_seeds = set(config["training"]["seeds"][-2:])
    for row in episodes:
        if row["seed"] in unstable_seeds and row["condition"] in (
            "oracle",
            "oracle_opposite",
        ):
            row["first_target"] = None
    result = score_rows(
        classification,
        episodes,
        winner="l7",
        config=config,
        expected_root_ids=roots,
    )
    assert result["full_data_passes"]["oracle_directional_flip_ceiling"] is True
    assert result["leave_one_seed_out_oracle_capable"] is False
    assert result["status"] == "indeterminate_downstream_no_go"


def test_recovery_keeps_rare_invalid_draws_as_failed_lower_tail_mass() -> None:
    numerator = np.asarray([0.2, 0.6], dtype=np.float64)
    denominator = np.asarray([-0.5, 1.0], dtype=np.float64)
    indices = np.ones((1000, 2), dtype=np.int64)
    indices[0] = 0
    result = _recovery_summary(numerator, denominator, indices)
    assert result["invalid_count"] == 1
    assert result["ci95"] == pytest.approx([0.6, 0.6])


@pytest.mark.parametrize(
    ("row_group", "field", "value"),
    (("classification", "cross_entropy", float("nan")), ("episodes", "efficiency", float("inf"))),
)
def test_score_rows_fails_closed_on_nonfinite_fields(
    row_group: str,
    field: str,
    value: float,
) -> None:
    classification, episodes, roots, config = _synthetic_confirmation(oracle_capable=True)
    rows = classification if row_group == "classification" else episodes
    rows[0][field] = value
    with pytest.raises(Exception, match="non-finite"):
        score_rows(
            classification,
            episodes,
            winner="l7",
            config=config,
            expected_root_ids=roots,
        )


def test_score_rows_fails_closed_on_missing_seed_cell() -> None:
    classification, episodes, roots, config = _synthetic_confirmation(oracle_capable=True)
    with pytest.raises(Exception, match="classification grid"):
        score_rows(
            classification[:-1],
            episodes,
            winner="l7",
            config=config,
            expected_root_ids=roots,
        )


def test_donor_ids_are_non_overlapping_sorted_dyads() -> None:
    roots = ["d", "b", "a", "c"]
    assert donor_dyad_id("a", roots) == "a:b"
    assert donor_dyad_id("b", roots) == "a:b"
    assert donor_dyad_id("c", roots) == "c:d"
    assert donor_dyad_id("d", roots) == "c:d"


def _source_model_config() -> dict[str, object]:
    return {
        "hidden_dim": 128,
        "action_embedding_dim": 32,
        "transformer_layers": 2,
        "attention_heads": 4,
        "belief_attention_heads": 4,
        "feedforward_dim": 256,
        "dropout": 0.0,
    }


def test_external_v32_checkpoint_and_encoder_are_bound(tmp_path: Path) -> None:
    config = load_config()
    model_config = _source_model_config()
    predictor = ActionPredictor(model_config)
    value = DualTargetValue(model_config)
    predictor_state = predictor.state_dict()
    value_state = value.state_dict()
    feature_contract = {
        "model_id": config["encoder"]["model_id"],
        "architecture": config["encoder"]["architecture"],
        "source_commit": config["encoder"]["source_commit"],
        "checkpoint_key": config["encoder"]["checkpoint_key"],
        "checkpoint_sha256": config["encoder"]["checkpoint_sha256"],
        "model_input_size": config["encoder"]["model_input_size"],
        "native_patch_grid": config["encoder"]["native_patch_grid"],
        "pool_grid": config["encoder"]["pooled_patch_grid"],
        "output_shape": config["encoder"]["pooled_output_shape"],
        "cache_dtype": config["encoder"]["cache_dtype"],
        "frozen": True,
    }
    for seed in config["training"]["seeds"]:
        torch.save(
            {
                "checkpoint_schema": "switchdoor-action-jepa-v3-2-v1",
                "protocol_id": "switchdoor-action-jepa-v3-2-explicit-belief",
                "scientific_config_sha256": config["training"]["external_v3_2"][
                    "source_scientific_config_sha256"
                ],
                "seed": seed,
                "predictor": predictor_state,
                "dual_value": value_state,
                "external_predictor_identity_sha256": _state_dict_sha256(predictor_state),
                "encoder_identity": {"feature_contract": feature_contract},
                "residual_scale": 1.0,
                "model_config": model_config,
            },
            tmp_path / f"seed_{seed}.pt",
        )
    grid = external_v32_grid(tmp_path, config)
    assert set(grid) == set(config["training"]["seeds"])
    broken = torch.load(tmp_path / f"seed_{config['training']['seeds'][0]}.pt", weights_only=True)
    broken["encoder_identity"]["feature_contract"]["pool_grid"] = [8, 8]
    torch.save(broken, tmp_path / f"seed_{config['training']['seeds'][0]}.pt")
    with pytest.raises(Exception, match="encoder feature contract"):
        external_v32_grid(tmp_path, config)
    broken["encoder_identity"]["feature_contract"]["pool_grid"] = [7, 7]
    broken["encoder_identity"]["feature_contract"]["checkpoint_key"] = "wrong_key"
    torch.save(broken, tmp_path / f"seed_{config['training']['seeds'][0]}.pt")
    with pytest.raises(Exception, match="encoder feature contract"):
        external_v32_grid(tmp_path, config)


def test_each_reader_checkpoint_is_bound_to_the_same_actual_v32_source() -> None:
    source_identity = {
        "file_sha256": "source-file",
        "state_sha256": {"predictor": "predictor", "dual_value": "value"},
        "seed": 7,
        "residual_scale": 1.0,
    }
    source = {
        "identity": source_identity,
        "source_model_config": _source_model_config(),
        "residual_scale": 1.0,
    }
    identities = {
        reader_id: {
            "external_v32_identity": copy.deepcopy(source_identity),
            "source_model_config": _source_model_config(),
            "residual_scale": 1.0,
        }
        for reader_id in READER_IDS
    }
    _validate_reader_source_bindings(identities, source)
    identities["l24"]["external_v32_identity"]["file_sha256"] = "wrong-file"
    with pytest.raises(Exception, match="different V3.2 sources"):
        _validate_reader_source_bindings(identities, source)


def _valid_reader_checkpoint(config: dict, reader_id: str, seed: int) -> dict:
    model_config = _source_model_config()
    reader = build_reader(reader_id, model_config, config["readers"][reader_id])
    with torch.no_grad():
        next(reader.parameters()).add_(1e-4)
    final_sha = _state_dict_sha256(reader.state_dict())
    recipe = config["training"]["reader"]
    return {
        "checkpoint_schema": "switchdoor-action-jepa-v3-2-1-v1",
        "protocol_id": config["protocol_id"],
        "reader_id": reader_id,
        "seed": seed,
        "scientific_config_sha256": scientific_config_sha256(config),
        "reader_spec": config["readers"][reader_id],
        "source_model_config": model_config,
        "reader_identity": reader_architecture_identity(reader_id, reader),
        "external_v32_identity": {"file_sha256": "source"},
        "train_selection_latent_receipt_sha256": "latent-receipt",
        "residual_scale": 1.0,
        "checkpoint_selection": "fixed_final_registered_epoch",
        "training_receipt": {
            "fixed_epoch": recipe["epochs"],
            "optimizer_steps": recipe["optimizer_steps"],
            "root_pair_exposures": config["data"]["root_counts"]["train"] * recipe["epochs"],
            "frame_exposures": 2 * config["data"]["root_counts"]["train"] * recipe["epochs"],
            "initial_state_sha256": "0" * 64,
            "final_state_sha256": final_sha,
            "parameter_delta": {
                "delta_l2": 1.0,
                "initial_l2": 2.0,
                "relative_delta_l2": 0.5,
                "max_absolute_delta": 0.1,
            },
        },
        "reader": reader.state_dict(),
    }


def test_registered_reader_checkpoint_loads(tmp_path: Path) -> None:
    config = load_config()
    seed = config["training"]["seeds"][0]
    directory = tmp_path / "l7"
    directory.mkdir()
    torch.save(_valid_reader_checkpoint(config, "l7", seed), directory / f"seed_{seed}.pt")
    reader, identity = _load_reader(
        tmp_path,
        reader_id="l7",
        seed=seed,
        config=config,
        device=torch.device("cpu"),
        train_selection_latent_receipt_sha256="latent-receipt",
    )
    assert parameter_count(reader) == 26_243
    assert identity["reader_id"] == "l7"


@pytest.mark.parametrize(
    "mutation",
    ("fixed_epoch", "checkpoint_selection", "reader_identity", "latent_receipt", "nan_state"),
)
def test_reader_checkpoint_rejects_unregistered_training_or_identity(
    tmp_path: Path,
    mutation: str,
) -> None:
    config = load_config()
    seed = config["training"]["seeds"][0]
    checkpoint = _valid_reader_checkpoint(config, "l7", seed)
    if mutation == "fixed_epoch":
        checkpoint["training_receipt"]["fixed_epoch"] = 0
    elif mutation == "checkpoint_selection":
        checkpoint["checkpoint_selection"] = "not-final"
    elif mutation == "reader_identity":
        checkpoint["reader_identity"] = {"parameter_count": 1}
    elif mutation == "latent_receipt":
        checkpoint["train_selection_latent_receipt_sha256"] = "other-cache"
    elif mutation == "nan_state":
        name = next(iter(checkpoint["reader"]))
        checkpoint["reader"][name] = checkpoint["reader"][name].clone()
        checkpoint["reader"][name].reshape(-1)[0] = float("nan")
    directory = tmp_path / "l7"
    directory.mkdir()
    torch.save(checkpoint, directory / f"seed_{seed}.pt")
    with pytest.raises(ContractError):
        _load_reader(
            tmp_path,
            reader_id="l7",
            seed=seed,
            config=config,
            device=torch.device("cpu"),
            train_selection_latent_receipt_sha256="latent-receipt",
        )


def test_tiny_fake_data_to_all_reader_forwards_and_one_update(tmp_path: Path) -> None:
    _fake_dataset_root(tmp_path, roots=2)
    dataset = BeliefTwinDataset("train", base=tmp_path)
    batch = collate_belief_batch([dataset[index] for index in range(len(dataset))])
    config = load_config()
    source = _source_model_config()
    counts = {}
    for reader_id in READER_IDS:
        reader = build_reader(reader_id, source, config["readers"][reader_id])
        token_key = "tokens_24x24" if reader_id == "l24" else "tokens_7x7"
        logits = reader(batch[token_key].float())
        assert logits.shape == (4, 2)
        loss = F.cross_entropy(logits, batch["target_index"])
        loss.backward()
        torch.optim.AdamW(reader.parameters(), lr=3e-4).step()
        counts[reader_id] = parameter_count(reader)
    assert counts["l7"] == counts["l24"]
