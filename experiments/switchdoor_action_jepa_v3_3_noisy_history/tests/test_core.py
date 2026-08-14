from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from switchdoor_action_jepa_v3_3.config import ContractError, load_config
from switchdoor_action_jepa_v3_3.data import (
    PROBE_ORDERS,
    _history_record,
    evidence_mask_for_record,
    l2_prefix_events,
    model_facing_history_record,
    same_color_donor_map,
    target_blind_l1_events,
)
from switchdoor_action_jepa_v3_3.env import (
    TargetColor,
    initial_state,
    sample_layout,
    step,
)
from switchdoor_action_jepa_v3_3.evaluate import _load_checkpoint, score_rows
from switchdoor_action_jepa_v3_3.models import (
    ActionPredictor,
    BeliefHead,
    DualTargetValue,
    HistoryBeliefHead,
)
from switchdoor_action_jepa_v3_3.train import (
    _BalancedCellBatchSampler,
    _checkpoint,
    _collate_feature_history_batch,
    _fit_history,
    _FrozenFeatureDataset,
    _history_logits,
    _load_external_v32,
    _scientific_config_sha256,
    _state_dict_sha256,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[1]


def _config() -> dict:
    return load_config(PACKAGE_ROOT / "config" / "experiment.json")


def _layout(seed: int = 7):
    return sample_layout(
        random.Random(seed),
        minimum_actions=8,
        maximum_actions=24,
        maximum_extra_walls=3,
    )


def _v32_model_config() -> dict:
    path = (
        REPO_ROOT
        / "experiments"
        / "switchdoor_action_jepa_v3_2_belief_bottleneck"
        / "config"
        / "experiment.json"
    )
    return json.loads(path.read_text())["model"]


def _encoder_identity(config: dict) -> dict:
    feature = dict(config["encoder"])
    feature["cache_dtype"] = "float16"
    return {
        "factory": "test:encoder",
        "feature_contract": feature,
        "frame_set_sha256": "1" * 64,
        "latent_set_sha256": "2" * 64,
    }


def test_config_locks_minimal_scientific_contract() -> None:
    config = _config()
    assert config["data"]["history_delays"]["confirmation"][-1] == 24
    assert config["training"]["history"]["batch_size"] == 16
    assert config["evaluation"]["qualification"]["requires_all"] is True
    assert config["evaluation"]["test_time_parameter_updates"] is False


def test_target_blind_probe_twins_match_until_factual_feedback() -> None:
    layout = _layout()
    for probe in PROBE_ORDERS:
        green, green_start = target_blind_l1_events(
            layout,
            TargetColor.GREEN,
            probe,
            l1_noise_blocks=2,
            resolution=112,
            images=None,
        )
        blue, blue_start = target_blind_l1_events(
            layout,
            TargetColor.BLUE,
            probe,
            l1_noise_blocks=2,
            resolution=112,
            images=None,
        )
        shorter, longer = (green, blue) if len(green) < len(blue) else (blue, green)
        assert green_start == blue_start
        assert all(
            (left["frame_id"], left["next_frame_id"], left["action"])
            == (right["frame_id"], right["next_frame_id"], right["action"])
            for left, right in zip(shorter, longer, strict=False)
        )
        assert shorter[-1]["status"] == "WIN"
        assert longer[len(shorter) - 1]["status"] == "CONTINUE"
        assert longer[-1]["status"] == "WIN"


def test_neutral_l2_noise_is_target_independent_and_returns_to_query() -> None:
    layout = _layout(8)
    green = l2_prefix_events(
        layout,
        TargetColor.GREEN,
        24,
        neutral_block_events=3,
        resolution=112,
        images=None,
    )
    blue = l2_prefix_events(
        layout,
        TargetColor.BLUE,
        24,
        neutral_block_events=3,
        resolution=112,
        images=None,
    )
    assert green == blue
    assert len(green) == 24
    state = initial_state(layout)
    for event in green:
        state = step(layout, state, int(event["action"]), TargetColor.GREEN)
    assert state == initial_state(layout)
    assert all(event["status"] == "CONTINUE" for event in green)


def test_model_facing_history_and_length_preserving_mask() -> None:
    config = _config()
    record = _history_record(
        "root",
        _layout(9),
        _layout(10),
        TargetColor.GREEN,
        "blue_first",
        6,
        split="train",
        config=config,
        images=None,
    )
    visible = model_facing_history_record(record)
    assert set(visible) == {"l1_events", "l2_events", "query_frame_id"}
    assert all(
        set(event) == {"next_frame_id", "action", "status"} for event in visible["l1_events"]
    )
    mask = evidence_mask_for_record(record)
    assert len(mask) == record["history_length"]
    assert any(mask)
    assert not any(mask[len(record["l1"]["events"]) :])


def test_history_mask_and_padding_do_not_create_hidden_inputs() -> None:
    torch.manual_seed(1)
    head = HistoryBeliefHead(_config()["history_model"], successor_feature_dim=128).eval()
    features = torch.randn(2, 5, 128)
    actions = torch.randint(0, 5, (2, 5))
    statuses = torch.randint(0, 2, (2, 5))
    lengths = torch.tensor([3, 5])
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[:, :2] = True
    changed_features = features.clone()
    changed_features[:, :2] = torch.randn_like(changed_features[:, :2]) * 20
    changed_actions = actions.clone()
    changed_actions[:, :2] = (changed_actions[:, :2] + 1) % 5
    changed_statuses = statuses.clone()
    changed_statuses[:, :2] = 1 - changed_statuses[:, :2]
    with torch.inference_mode():
        first = head(features, actions, statuses, lengths, evidence_mask=mask)
        second = head(
            changed_features,
            changed_actions,
            changed_statuses,
            lengths,
            evidence_mask=mask,
        )
        padded = features.clone()
        padded[0, 3:] = torch.randn_like(padded[0, 3:]) * 50
        third = head(padded, actions, statuses, lengths, evidence_mask=mask)
    assert torch.equal(first, second)
    assert torch.equal(first[0], third[0])


def test_labels_change_loss_but_never_history_logits() -> None:
    torch.manual_seed(2)
    head = HistoryBeliefHead(_config()["history_model"], successor_feature_dim=128)
    batch = {
        "successor_features": torch.randn(4, 6, 128),
        "actions": torch.randint(0, 5, (4, 6)),
        "statuses": torch.randint(0, 2, (4, 6)),
        "lengths": torch.tensor([6, 5, 4, 3]),
        "target_index": torch.tensor([0, 0, 1, 1]),
        "evidence_mask": torch.zeros(4, 6, dtype=torch.bool),
    }
    logits, _target, loss = _history_logits(head, batch)
    changed = dict(batch)
    changed["target_index"] = 1 - batch["target_index"]
    changed_logits, _changed_target, changed_loss = _history_logits(head, changed)
    assert torch.equal(logits, changed_logits)
    assert not torch.equal(loss, changed_loss)


def test_balanced_sampler_covers_every_row_once() -> None:
    strata = [
        (target, probe, delay)
        for target in (0, 1)
        for probe in ("green_first", "blue_first")
        for delay in (0, 3, 6, 12)
        for _repeat in range(128)
    ]
    sampler = _BalancedCellBatchSampler(
        strata,
        batch_size=16,
        seed=11,
        steps_per_epoch=128,
    )
    batches = list(sampler)
    flattened = [index for batch in batches for index in batch]
    assert len(batches) == 128
    assert all(len(batch) == 16 for batch in batches)
    assert len(flattened) == len(set(flattened)) == 2048
    assert set(flattened) == set(range(2048))
    assert all(len({strata[index] for index in batch}) == 16 for batch in batches)
    assert sampler.last_epoch_summary is not None


def test_targeted_one_epoch_history_training_chain() -> None:
    class TinyHistory(torch.utils.data.Dataset):
        def __init__(self) -> None:
            self.cells = [
                (target, probe, delay)
                for target in (0, 1)
                for probe in ("green_first", "blue_first")
                for delay in (0, 3, 6, 12)
            ]
            self.stratum_keys = list(self.cells)

        def __len__(self) -> int:
            return len(self.cells)

        def __getitem__(self, index: int) -> dict:
            target, probe, delay = self.cells[index]
            generator = torch.Generator().manual_seed(index)
            latent = torch.randn(3, 49, 768, generator=generator)
            return {
                "successor_latent": latent,
                "action": torch.tensor([0, 1, 4]),
                "status": torch.tensor([0, 0, 1]),
                "successor_frame_ids": [f"{index:062d}{event:02d}" for event in range(3)],
                "length": torch.tensor(3),
                "target_index": torch.tensor(target),
                "probe_order": probe,
                "delay": torch.tensor(delay),
                "evidence_mask": torch.zeros(3, dtype=torch.bool),
            }

    torch.manual_seed(17)
    frame_reader = BeliefHead(_v32_model_config()).eval().requires_grad_(False)
    raw = TinyHistory()
    frozen = _FrozenFeatureDataset(
        raw,
        frame_reader,
        device=torch.device("cpu"),
        feature_batch_size=16,
    )
    history = HistoryBeliefHead(_config()["history_model"], successor_feature_dim=128)
    training = copy.deepcopy(_config()["training"]["history"])
    training.update({"epochs": 1, "steps_per_epoch": 1})
    before = _state_dict_sha256(frame_reader.state_dict())
    report = _fit_history(
        history,
        frozen,
        frozen,
        collate_fn=_collate_feature_history_batch,
        config=training,
        device=torch.device("cpu"),
        seed=19,
    )
    assert report["optimizer_steps"] == 1
    assert report["trace"][0]["sampling"]["steps"] == 1
    assert _state_dict_sha256(frame_reader.state_dict()) == before
    assert all(parameter.grad is None for parameter in frame_reader.parameters())


def test_copied_v32_modules_are_strictly_state_compatible() -> None:
    source_root = (
        REPO_ROOT / "experiments" / "switchdoor_action_jepa_v3_2_belief_bottleneck" / "src"
    )
    sys.path.insert(0, str(source_root))
    try:
        from switchdoor_action_jepa_v3_2.models import (  # type: ignore[import-not-found]
            ActionPredictor as SourcePredictor,
        )
        from switchdoor_action_jepa_v3_2.models import BeliefHead as SourceBelief
        from switchdoor_action_jepa_v3_2.models import DualTargetValue as SourceValue
    finally:
        sys.path.remove(str(source_root))
    model_config = _v32_model_config()
    torch.manual_seed(3)
    source_modules = (
        SourcePredictor(model_config),
        SourceBelief(model_config),
        SourceValue(model_config),
    )
    copied_modules = (
        ActionPredictor(model_config),
        BeliefHead(model_config),
        DualTargetValue(model_config),
    )
    latent = torch.randn(2, 49, 768)
    action = torch.tensor([0, 4])
    for source, copied in zip(source_modules, copied_modules, strict=True):
        copied.load_state_dict(source.state_dict(), strict=True)
        source.eval()
        copied.eval()
    with torch.inference_mode():
        assert torch.equal(source_modules[0](latent, action), copied_modules[0](latent, action))
        assert torch.equal(source_modules[1](latent), copied_modules[1](latent))
        assert torch.equal(source_modules[2](latent), copied_modules[2](latent))
        assert torch.equal(
            copied_modules[1](latent),
            copied_modules[1].output(copied_modules[1].encode_frame(latent)),
        )


def test_external_v32_checkpoint_identity_is_fail_closed(tmp_path: Path) -> None:
    config = _config()
    seed = int(config["training"]["seeds"][0])
    model_config = _v32_model_config()
    predictor = ActionPredictor(model_config)
    belief = BeliefHead(model_config)
    value = DualTargetValue(model_config)
    payload = {
        "checkpoint_schema": "switchdoor-action-jepa-v3-2-v1",
        "protocol_id": "switchdoor-action-jepa-v3-2-explicit-belief",
        "seed": seed,
        "scientific_config_sha256": config["training"]["external_v3_2"][
            "source_scientific_config_sha256"
        ],
        "model_config": model_config,
        "encoder_identity": _encoder_identity(config),
        "predictor": predictor.state_dict(),
        "belief_head": belief.state_dict(),
        "dual_value": value.state_dict(),
        "external_predictor_identity_sha256": _state_dict_sha256(predictor.state_dict()),
        "residual_scale": 0.04,
    }
    path = tmp_path / f"seed_{seed}.pt"
    torch.save(payload, path)
    loaded = _load_external_v32(
        tmp_path,
        seed=seed,
        config=config,
        device=torch.device("cpu"),
    )
    assert loaded["seed"] == seed
    assert all(
        not parameter.requires_grad
        for module in loaded["modules"]
        for parameter in module.parameters()
    )
    payload["seed"] = seed + 1
    torch.save(payload, path)
    with pytest.raises(ContractError, match="seed differs"):
        _load_external_v32(
            tmp_path,
            seed=seed,
            config=config,
            device=torch.device("cpu"),
        )


def test_v33_checkpoint_roundtrip_binds_frozen_source(tmp_path: Path) -> None:
    config = _config()
    seed = int(config["training"]["seeds"][0])
    model_config = _v32_model_config()
    predictor = ActionPredictor(model_config)
    belief = BeliefHead(model_config)
    value = DualTargetValue(model_config)
    encoder_identity = _encoder_identity(config)
    source_checkpoint = {
        "checkpoint_schema": "switchdoor-action-jepa-v3-2-v1",
        "protocol_id": "switchdoor-action-jepa-v3-2-explicit-belief",
        "seed": seed,
        "scientific_config_sha256": config["training"]["external_v3_2"][
            "source_scientific_config_sha256"
        ],
        "model_config": model_config,
        "encoder_identity": encoder_identity,
        "predictor": predictor.state_dict(),
        "belief_head": belief.state_dict(),
        "dual_value": value.state_dict(),
        "external_predictor_identity_sha256": _state_dict_sha256(predictor.state_dict()),
        "residual_scale": 0.04,
    }
    source_path = tmp_path / f"seed_{seed}.pt"
    torch.save(source_checkpoint, source_path)
    source = _load_external_v32(
        tmp_path,
        seed=seed,
        config=config,
        device=torch.device("cpu"),
    )
    history = HistoryBeliefHead(config["history_model"], successor_feature_dim=128)
    payload = _checkpoint(
        config=config,
        config_sha256=_scientific_config_sha256(config),
        encoder_identity=encoder_identity,
        seed=seed,
        source=source,
        history_belief_head=history,
    )
    v33_path = tmp_path / "v33" / f"seed_{seed}.pt"
    v33_path.parent.mkdir()
    torch.save(payload, v33_path)
    state_hashes = source["identity"]["state_sha256"]
    external = {
        "file_sha256": source["identity"]["file_sha256"],
        "model_config": model_config,
        "encoder_feature_identity": source["identity"]["encoder_feature_identity"],
        "residual_scale": source["residual_scale"],
        "predictor_sha256": state_hashes["predictor"],
        "belief_head_sha256": state_hashes["v32_belief_head"],
        "dual_value_sha256": state_hashes["dual_value"],
    }
    loaded = _load_checkpoint(
        v33_path,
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


def _synthetic_confirmation(config: dict) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    belief_rows: list[dict] = []
    roots = ("root_a", "root_b")
    seeds = config["training"]["seeds"]
    targets = ("green", "blue")
    probes = config["data"]["probe_orders"]
    conditions = config["evaluation"]["conditions"]
    real_conditions = config["evaluation"]["real_successor_conditions"]
    delay = config["evaluation"]["formal_delay_events"]
    for seed in seeds:
        for root in roots:
            for target in targets:
                opposite = "blue" if target == "green" else "green"
                for probe in probes:
                    for condition in conditions:
                        efficiency = 1.0 if condition in {"correct", "same_color_donor"} else 0.0
                        first_target = (
                            target
                            if condition in {"correct", "same_color_donor", "oracle", "win_only"}
                            else opposite
                            if condition == "opposite"
                            else None
                        )
                        modes = (
                            ("predicted", "real")
                            if condition in real_conditions
                            else ("predicted",)
                        )
                        for mode in modes:
                            rows.append(
                                {
                                    "seed": seed,
                                    "root_id": root,
                                    "target_color": target,
                                    "probe_order": probe,
                                    "delay": delay,
                                    "condition": condition,
                                    "successor_mode": mode,
                                    "efficiency": efficiency,
                                    "success": efficiency > 0,
                                    "first_target": first_target,
                                    "first_target_correct": first_target == target,
                                    "wrong_goal_visits": int(first_target == opposite),
                                    "invalid_actions": 0,
                                    "failure_phase": "success" if efficiency else "before_open",
                                    "predicted_real_top1_agreement": 1.0
                                    if mode == "predicted"
                                    else None,
                                    "predicted_successor_mse": 0.0 if mode == "predicted" else None,
                                }
                            )
                    for curve_delay in config["data"]["history_delays"]["confirmation"]:
                        for condition in config["evaluation"]["belief_delay_curve_conditions"]:
                            truth = int(target == "blue")
                            predicted = truth if condition != "opposite" else 1 - truth
                            probability = [0.1, 0.1]
                            probability[predicted] = 0.9
                            belief_rows.append(
                                {
                                    "seed": seed,
                                    "root_id": root,
                                    "target_color": target,
                                    "target_index": truth,
                                    "probe_order": probe,
                                    "delay": curve_delay,
                                    "condition": condition,
                                    "p_green": probability[0],
                                    "p_blue": probability[1],
                                    "predicted_color": ("green", "blue")[predicted],
                                    "correct": predicted == truth,
                                    "correct_class_probability": probability[truth],
                                    "cross_entropy": float(-np.log(probability[truth])),
                                }
                            )
    return rows, belief_rows


def test_fixed_grid_and_all_four_qualification_gates() -> None:
    config = copy.deepcopy(_config())
    config["data"]["root_counts"]["confirmation"] = 2
    config["evaluation"]["bootstrap_resamples"] = 200
    rows, belief_rows = _synthetic_confirmation(config)
    score = score_rows(rows, belief_rows=belief_rows, config=config)
    assert score["qualification"]["qualified_for_v4"] is True
    assert score["opposite_directional_flip"]["mean"] == 1.0
    assert score["same_color_donor_minus_uniform_efficiency"]["donor_dyads"] == 1
    broken = copy.deepcopy(rows)
    for row in broken:
        if row["condition"] == "opposite":
            row["first_target"] = None
    score = score_rows(broken, belief_rows=belief_rows, config=config)
    assert score["qualification"]["mechanism_passed"] is False
    assert score["qualification"]["qualified_for_v4"] is False
    shortcut = copy.deepcopy(rows)
    correct_rows = {
        (
            row["seed"],
            row["root_id"],
            row["target_color"],
            row["probe_order"],
            row["successor_mode"],
        ): row
        for row in shortcut
        if row["condition"] == "correct"
    }
    for row in shortcut:
        if row["condition"] == "evidence_masked":
            source = correct_rows[
                (
                    row["seed"],
                    row["root_id"],
                    row["target_color"],
                    row["probe_order"],
                    row["successor_mode"],
                )
            ]
            for field in (
                "efficiency",
                "success",
                "first_target",
                "first_target_correct",
                "wrong_goal_visits",
                "invalid_actions",
                "failure_phase",
            ):
                row[field] = source[field]
    shortcut_score = score_rows(shortcut, belief_rows=belief_rows, config=config)
    assert shortcut_score["qualification"]["evidence_content_passed"] is False
    assert shortcut_score["qualification"]["qualified_for_v4"] is False
    with pytest.raises(ContractError, match="grid"):
        score_rows(rows[:-1], belief_rows=belief_rows, config=config)


def test_donor_mapping_is_deterministic_and_never_self(tmp_path: Path) -> None:
    histories = tmp_path / "data" / "history_samples"
    histories.mkdir(parents=True)
    rows = []
    for root in ("a", "b", "c", "d"):
        for target in ("green", "blue"):
            for probe in PROBE_ORDERS:
                rows.append(
                    {
                        "root_id": root,
                        "target_color": target,
                        "probe_order": probe,
                        "delay": 0,
                    }
                )
    (histories / "train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    donors = same_color_donor_map("train", base=tmp_path)
    assert donors[("a", "green", "green_first")]["root_id"] == "b"
    assert donors[("b", "green", "green_first")]["root_id"] == "a"
    assert donors[("c", "blue", "blue_first")]["root_id"] == "d"
    assert donors[("d", "blue", "blue_first")]["root_id"] == "c"
    assert all(query != donor["root_id"] for (query, _target, _probe), donor in donors.items())
