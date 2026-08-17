from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from switchdoor_action_jepa_v3_3.cli import _confirmation_decision, _print
from switchdoor_action_jepa_v3_3.config import ContractError, load_config
from switchdoor_action_jepa_v3_3.data import (
    PROBE_ORDERS,
    _bank_replay_summary,
    _history_record,
    _orbit_digest,
    _replay_registered_roots,
    evidence_mask_for_record,
    l2_prefix_events,
    model_facing_history_record,
    same_color_donor_map,
    target_blind_l1_events,
)
from switchdoor_action_jepa_v3_3.encoder import (
    external_v32_grid_identity,
    v322_qualification_identity,
)
from switchdoor_action_jepa_v3_3.env import (
    Action,
    TargetColor,
    frame_id,
    initial_state,
    sample_layout,
    shortest_plan,
    step,
)
from switchdoor_action_jepa_v3_3.evaluate import (
    _intervention_mask,
    _replay_episode,
    score_rows,
)
from switchdoor_action_jepa_v3_3.models import (
    ActionPredictor,
    CycleAwareController,
    DualTargetValue,
    HistoryBeliefHead,
    T7BeliefReader,
)
from switchdoor_action_jepa_v3_3.train import (
    _BalancedCellBatchSampler,
    _collate_reader_history_batch,
    _fit_history,
    _FrozenReaderLogitDataset,
    _history_logits,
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
    assert config["protocol_revision"] == 2
    assert config["data"]["history_delays"]["confirmation"][-1] == 24
    assert config["history_model"]["successor_feature_dim"] == 2
    assert config["evaluation"]["controller"] == "cycle_aware"
    assert "win_gated" in config["evaluation"]["conditions"]
    assert "oracle_opposite" in config["evaluation"]["conditions"]
    assert config["training"]["history"]["batch_size"] == 16
    assert config["evaluation"]["qualification"]["requires_all"] is True
    assert config["evaluation"]["test_time_parameter_updates"] is False


@pytest.mark.parametrize(
    ("field_path", "replacement"),
    [
        (("task", "render_resolution"), 224),
        (("history_model", "action_embedding_dim"), 16),
        (("history_model", "status_embedding_dim"), 8),
        (("history_model", "event_dim"), 64),
        (("history_model", "memory_dim"), 64),
        (("training", "history", "learning_rate"), 1e-3),
        (("evaluation", "action_cap_oracle_factor"), 2.0),
        (("evaluation", "bootstrap_resamples"), 1000),
        (("evaluation", "bootstrap_seed"), 0),
        (("training", "history", "strata"), ["target_color"]),
        (("training", "history", "target"), "target_color"),
    ],
)
def test_registered_scientific_config_mutations_fail_closed(
    tmp_path: Path,
    field_path: tuple[str, ...],
    replacement: object,
) -> None:
    changed = copy.deepcopy(_config())
    cursor = changed
    for field in field_path[:-1]:
        cursor = cursor[field]
    cursor[field_path[-1]] = replacement
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ContractError):
        load_config(path)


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


def test_history_mask_neutralizes_only_visual_logits_and_padding() -> None:
    torch.manual_seed(1)
    head = HistoryBeliefHead(_config()["history_model"]).eval()
    reader_logits = torch.randn(2, 5, 2)
    actions = torch.randint(0, 5, (2, 5))
    statuses = torch.randint(0, 2, (2, 5))
    lengths = torch.tensor([3, 5])
    mask = torch.zeros(2, 5, dtype=torch.bool)
    mask[:, :2] = True
    changed_logits = reader_logits.clone()
    changed_logits[:, :2] = reader_logits[:, :2].flip(-1)
    common_mode_shifted = reader_logits.clone()
    common_mode_shifted[:, :2] += 20.0
    changed_actions = actions.clone()
    changed_actions[:, :2] = (changed_actions[:, :2] + 1) % 5
    with torch.inference_mode():
        first = head(reader_logits, actions, statuses, lengths, evidence_mask=mask)
        visual_changed = head(changed_logits, actions, statuses, lengths, evidence_mask=mask)
        common_mode_changed = head(
            common_mode_shifted,
            actions,
            statuses,
            lengths,
            evidence_mask=mask,
        )
        action_changed = head(reader_logits, changed_actions, statuses, lengths, evidence_mask=mask)
        padded = reader_logits.clone()
        padded[0, 3:] = torch.randn_like(padded[0, 3:]) * 50
        third = head(padded, actions, statuses, lengths, evidence_mask=mask)
    assert torch.equal(first, visual_changed)
    assert not torch.equal(first, common_mode_changed)
    assert not torch.equal(first, action_changed)
    assert torch.equal(first[0], third[0])


def test_registered_visual_intervention_masks_preserve_event_grid() -> None:
    statuses = [0, 0, 1, 0, 0]
    assert (
        _intervention_mask(statuses, mask_mode=None, evidence_start=1, l1_length=3) == [False] * 5
    )
    assert _intervention_mask(
        statuses,
        mask_mode="evidence_masked",
        evidence_start=1,
        l1_length=3,
    ) == [False, True, True, False, False]
    assert _intervention_mask(
        statuses,
        mask_mode="win_gated",
        evidence_start=1,
        l1_length=3,
    ) == [True, True, False, True, True]
    with pytest.raises(ContractError, match="exactly one"):
        _intervention_mask([0, 0, 0], mask_mode="win_gated", evidence_start=0, l1_length=3)


def test_labels_change_loss_but_never_history_logits() -> None:
    torch.manual_seed(2)
    head = HistoryBeliefHead(_config()["history_model"])
    batch = {
        "reader_logits": torch.randn(4, 6, 2),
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
    frame_reader = T7BeliefReader(_v32_model_config()).eval().requires_grad_(False)
    raw = TinyHistory()
    frozen = _FrozenReaderLogitDataset(
        raw,
        frame_reader,
        device=torch.device("cpu"),
        feature_batch_size=16,
    )
    history = HistoryBeliefHead(_config()["history_model"])
    training = copy.deepcopy(_config()["training"]["history"])
    training.update({"epochs": 1, "steps_per_epoch": 1})
    before = _state_dict_sha256(frame_reader.state_dict())
    report = _fit_history(
        history,
        frozen,
        frozen,
        collate_fn=_collate_reader_history_batch,
        config=training,
        device=torch.device("cpu"),
        seed=19,
    )
    assert report["optimizer_steps"] == 1
    assert report["trace"][0]["sampling"]["steps"] == 1
    assert _state_dict_sha256(frame_reader.state_dict()) == before
    assert all(parameter.grad is None for parameter in frame_reader.parameters())


def test_copied_v32_modules_are_strictly_state_compatible() -> None:
    v32_source_root = (
        REPO_ROOT / "experiments" / "switchdoor_action_jepa_v3_2_belief_bottleneck" / "src"
    )
    v321_source_root = (
        REPO_ROOT / "experiments" / "switchdoor_action_jepa_v3_2_1_reader_qualification" / "src"
    )
    sys.path[:0] = [str(v32_source_root), str(v321_source_root)]
    try:
        from switchdoor_action_jepa_v3_2.models import (  # type: ignore[import-not-found]
            ActionPredictor as SourcePredictor,
        )
        from switchdoor_action_jepa_v3_2.models import DualTargetValue as SourceValue
        from switchdoor_action_jepa_v3_2_1.models import (
            T7BeliefReader as SourceT7,
        )
    finally:
        sys.path.remove(str(v32_source_root))
        sys.path.remove(str(v321_source_root))
    model_config = _v32_model_config()
    torch.manual_seed(3)
    source_modules = (
        SourcePredictor(model_config),
        SourceT7(model_config),
        SourceValue(model_config),
    )
    copied_modules = (
        ActionPredictor(model_config),
        T7BeliefReader(model_config),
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


def test_cycle_aware_controller_is_exact_and_resets_per_episode() -> None:
    first = CycleAwareController()
    scores = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    assert first.select("frame-a", scores) == 0
    assert first.counts("frame-a") == (0, 0, 0, 0, 0)
    first.record_executed("frame-a", 0)
    assert first.select("frame-a", scores) == 1
    assert first.select("frame-b", scores) == 0
    second = CycleAwareController()
    assert second.select("frame-a", scores) == 0


def test_action_trace_replay_rejects_a_legal_non_controller_action() -> None:
    layout = _layout(27)
    resolution = 112
    target = TargetColor.GREEN
    state = initial_state(layout)
    oracle_steps = len(shortest_plan(layout, target, state))
    action_factor = 3.0
    action_cap = max(oracle_steps, int(np.ceil(oracle_steps * action_factor)))
    belief = np.asarray([0.8, 0.2], dtype=np.float32)
    belief_key = tuple(float(value) for value in belief)
    controller = CycleAwareController()
    scores = (5.0, 4.0, 3.0, 2.0, 1.0)
    score_cache: dict[tuple[str, str, tuple[float, float]], tuple[float, ...]] = {}
    actions: list[str] = []
    for _step_index in range(action_cap):
        identity = frame_id(layout, state, resolution=resolution)[0]
        score_cache[("predicted", identity, belief_key)] = scores
        action_index = controller.select(identity, scores)
        state = step(layout, state, Action(action_index), target)
        controller.record_executed(identity, action_index)
        actions.append(Action(action_index).name)
        if state.terminated:
            break
    row = {
        "target_color": target.value,
        "query_frame_id": frame_id(layout, initial_state(layout), resolution=resolution)[0],
        "successor_mode": "predicted",
        "belief": belief.tolist(),
        "actions": actions,
    }
    replay = _replay_episode(
        row,
        layout=layout,
        resolution=resolution,
        action_factor=action_factor,
        score_cache=score_cache,
    )
    assert replay["actions"] == actions
    mutated = copy.deepcopy(row)
    mutated["actions"][0] = "MOVE_DOWN"
    with pytest.raises(ContractError, match="CycleAwareController"):
        _replay_episode(
            mutated,
            layout=layout,
            resolution=resolution,
            action_factor=action_factor,
            score_cache=score_cache,
        )


def _qualified_source_fixture(config: dict) -> tuple[dict[int, dict], dict[int, dict], dict]:
    v32_grid: dict[int, dict] = {}
    reader_grid: dict[int, dict] = {}
    receipts: dict[str, dict] = {}
    frozen: dict[str, str] = {}
    for seed in config["training"]["seeds"]:
        controller = {
            "file_sha256": f"{seed:064x}"[-64:],
            "checkpoint_schema": "switchdoor-action-jepa-v3-2-v1",
            "protocol_id": "switchdoor-action-jepa-v3-2-explicit-belief",
            "scientific_config_sha256": config["source_bindings"]["controller_v3_2"][
                "source_scientific_config_sha256"
            ],
            "seed": seed,
            "state_sha256": {
                "predictor": f"{seed + 1:064x}"[-64:],
                "legacy_belief_head": f"{seed + 2:064x}"[-64:],
                "dual_value": f"{seed + 3:064x}"[-64:],
            },
            "encoder_feature_identity": {"feature_contract": {"frozen": True}},
            "residual_scale": 0.04,
            "model_config": {"hidden_dim": 128},
        }
        v32_grid[seed] = dict(controller)
        controller_receipt = external_v32_grid_identity({seed: controller})[str(seed)]
        reader = {
            "file_sha256": f"{seed + 4:064x}"[-64:],
            "state_sha256": f"{seed + 5:064x}"[-64:],
            "external_v32_identity": controller_receipt,
            "source_model_config": {"hidden_dim": 128},
            "residual_scale": 0.04,
            "reader_id": "t7_repaired",
            "parameter_count": 1,
        }
        reader_grid[seed] = dict(reader)
        receipts[str(seed)] = {
            "reader": {
                key: reader[key]
                for key in (
                    "file_sha256",
                    "state_sha256",
                    "external_v32_identity",
                    "source_model_config",
                    "residual_scale",
                    "parameter_count",
                )
            },
            "controller_v3_2": controller_receipt,
        }
        frozen[f"reader:{seed}"] = reader["state_sha256"]
        frozen[f"predictor:{seed}"] = controller["state_sha256"]["predictor"]
        frozen[f"dual_value:{seed}"] = controller["state_sha256"]["dual_value"]
    metric_keys = (
        "fresh_twin_both_correct",
        "primary_cycle_aware_gain",
        "oracle_headroom",
        "recovery_ratio",
        "opposite_directional_flip",
        "oracle_directional_flip_ceiling",
        "same_color_donor_minus_uniform",
        "oracle_pair_routing_goal_reach",
    )
    qualification_metrics: dict[str, dict] = {}
    for key in metric_keys:
        units = 64 if key == "same_color_donor_minus_uniform" else 128
        qualification_metrics[key] = {"estimate": 1.0, "ci95": [1.0, 1.0], "units": units}
    qualification_metrics["recovery_ratio"].update(
        {"numerator": 1.0, "denominator": 1.0, "invalid_count": 0}
    )
    loso = {
        str(seed): {
            "estimates": {key: 1.0 for key in metric_keys},
            "passes": {key: True for key in metric_keys},
            "all_pass": True,
        }
        for seed in config["training"]["seeds"]
    }
    winner_files = {
        f"t7_repaired/seed_{seed}.pt": reader_grid[seed]["file_sha256"]
        for seed in config["training"]["seeds"]
    }
    report = {
        "protocol_id": config["source_bindings"]["qualification_v3_2_2"]["source_protocol_id"],
        "scientific_config_sha256": config["source_bindings"]["qualification_v3_2_2"][
            "source_scientific_config_sha256"
        ],
        "winner_reader_id": "t7_repaired",
        "model_receipts": receipts,
        "frozen_state_before": frozen,
        "frozen_state_after": dict(frozen),
        "source_binding": {
            "selection_receipt_sha256": "a" * 64,
            "source_confirmation_report": "v3_2_1_confirmation.json",
            "source_confirmation_report_sha256": "b" * 64,
            "winner_reader_id": "t7_repaired",
            "winner_checkpoint_sha256": winner_files,
            "source_readout_gate": True,
            "recomputed_twin_both_correct": {
                "estimate": 1.0,
                "ci95": [1.0, 1.0],
                "units": 128,
            },
            "recomputed_leave_one_seed_out": {
                str(seed): 1.0 for seed in config["training"]["seeds"]
            },
        },
        "score": {
            "status": "cycle_aware_controller_qualified_for_v3_3",
            "qualified": True,
            "root_units": 128,
            "donor_dyad_units": 64,
            "qualification_metrics": qualification_metrics,
            "full_data_passes": {
                "source_readout_gate": True,
                **{key: True for key in metric_keys},
            },
            "leave_one_seed_out": loso,
            "leave_one_seed_out_pass": True,
        },
    }
    return v32_grid, reader_grid, report


def test_v322_qualification_report_mutations_fail_closed(tmp_path: Path) -> None:
    config = _config()
    v32_grid, reader_grid, report = _qualified_source_fixture(config)
    path = tmp_path / "v322.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    identity = v322_qualification_identity(path, config, reader_grid=reader_grid, v32_grid=v32_grid)
    assert identity["qualified"] is True
    for mutation in (
        "protocol",
        "config",
        "status",
        "qualified",
        "gate",
        "gate_ci",
        "loso",
        "loso_estimate",
        "source_gate",
        "source_ci",
        "source_reader_hash",
        "receipt",
        "parameter_count",
        "frozen",
    ):
        changed = copy.deepcopy(report)
        seed = str(config["training"]["seeds"][0])
        if mutation == "protocol":
            changed["protocol_id"] = "wrong-protocol"
        elif mutation == "config":
            changed["scientific_config_sha256"] = "0" * 64
        elif mutation == "status":
            changed["score"]["status"] = "downstream_no_go"
        elif mutation == "qualified":
            changed["score"]["qualified"] = False
        elif mutation == "gate":
            changed["score"]["full_data_passes"]["oracle_headroom"] = False
        elif mutation == "gate_ci":
            changed["score"]["qualification_metrics"]["oracle_headroom"]["ci95"] = [
                -0.1,
                0.1,
            ]
        elif mutation == "loso":
            changed["score"]["leave_one_seed_out"][seed]["all_pass"] = False
        elif mutation == "loso_estimate":
            changed["score"]["leave_one_seed_out"][seed]["estimates"]["oracle_headroom"] = -1.0
        elif mutation == "source_gate":
            changed["source_binding"]["source_readout_gate"] = False
        elif mutation == "source_ci":
            changed["source_binding"]["recomputed_twin_both_correct"]["ci95"] = [0.4, 0.6]
        elif mutation == "source_reader_hash":
            changed["source_binding"]["winner_checkpoint_sha256"][f"t7_repaired/seed_{seed}.pt"] = (
                "0" * 64
            )
        elif mutation == "receipt":
            changed["model_receipts"][seed]["reader"]["file_sha256"] = "0" * 64
        elif mutation == "parameter_count":
            changed["model_receipts"][seed]["reader"]["parameter_count"] += 1
        else:
            changed["frozen_state_after"][f"reader:{seed}"] = "0" * 64
        path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ContractError):
            v322_qualification_identity(path, config, reader_grid=reader_grid, v32_grid=v32_grid)


def test_cli_help_requires_all_three_qualified_source_inputs() -> None:
    for command in ("cache-latents", "train", "confirm"):
        result = subprocess.run(
            [sys.executable, "-m", "switchdoor_action_jepa_v3_3", command, "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "--reader-checkpoint-dir" in result.stdout
        assert "--v3-2-checkpoint-dir" in result.stdout
        assert "--v3-2-2-confirmation-report" in result.stdout


def test_confirmation_stdout_decision_never_contains_raw_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "confirmation.json"
    output.write_text('{"durable":"report"}\n', encoding="utf-8")
    report = {
        "raw_rows": [{"secret": "must-not-reach-stdout"}],
        "belief_delay_rows": [{"secret": "must-not-reach-stdout"}],
        "summary": {
            "fresh_t7_win_twin_both_correct": {"passed": True},
            "oracle_minus_uniform_efficiency": {"passed": True},
            "oracle_directional_flip_ceiling": {"passed": True},
            "qualification": {
                "source_v3_2_2_qualified": True,
                "fresh_reader_passed": True,
                "efficiency_passed": True,
                "mechanism_passed": True,
                "cross_layout_passed": True,
                "evidence_content_passed": False,
                "leave_one_seed_out_passed": True,
                "qualified_for_v4": False,
                "status": "history_not_qualified",
            },
        },
    }
    _print(_confirmation_decision(report, output))
    stdout = capsys.readouterr().out
    assert "raw_rows" not in stdout
    assert "must-not-reach-stdout" not in stdout
    assert '"status": "history_not_qualified"' in stdout
    assert '"failed_gates"' in stdout
    assert '"evidence_content"' in stdout


def test_registered_bank_replay_keeps_v33_immutable_then_replays_later_banks() -> None:
    config = _config()
    rows, current, predecessors, later = _replay_registered_roots(config)
    assert {split: len(value) for split, value in rows.items()} == {
        "train": 128,
        "selection": 32,
        "confirmation": 128,
    }
    assert len(predecessors) == 2592
    assert len(current) == 576
    assert _orbit_digest(current) == config["data"]["current_d4_orbit_set_sha256"]
    assert len(later["switchdoor-action-jepa-v3-2-1-reader-qualification"]) == 1536
    assert len(later["switchdoor-action-jepa-v3-2-2-cycle-aware-controller"]) == 256
    assert not current & (
        later["switchdoor-action-jepa-v3-2-1-reader-qualification"]
        | later["switchdoor-action-jepa-v3-2-2-cycle-aware-controller"]
    )
    audit = _bank_replay_summary(
        protocol_id=config["protocol_id"],
        current=current,
        predecessors=predecessors,
        replayed_banks=later,
    )
    post = config["data"]["post_registration_non_overlap"]
    assert audit["current"] == {
        "count": 576,
        "sha256": config["data"]["current_d4_orbit_set_sha256"],
    }
    assert audit["later_union"] == {
        "count": 1792,
        "sha256": post["expected_later_union_d4_orbit_set_sha256"],
    }
    assert audit["all_other_registered_union"] == {
        "count": 4384,
        "sha256": post["expected_old_and_later_union_d4_orbit_set_sha256"],
    }
    assert audit["current_overlap_with_all_other"] == 0


def _synthetic_confirmation(config: dict) -> tuple[list[dict], list[dict], list[dict]]:
    rows: list[dict] = []
    belief_rows: list[dict] = []
    classification_rows: list[dict] = []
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
                truth = int(target == "blue")
                for probe in probes:
                    fresh_logits = np.asarray(
                        [2.0, -2.0] if truth == 0 else [-2.0, 2.0], dtype=np.float64
                    )
                    fresh_probability = np.exp(fresh_logits - fresh_logits.max())
                    fresh_probability /= fresh_probability.sum()
                    for condition in conditions:
                        success = condition in {
                            "correct",
                            "same_color_donor",
                            "win_gated",
                            "win_only",
                            "oracle",
                        }
                        efficiency = 1.0 if success else 0.0
                        first_target = (
                            target
                            if success
                            else opposite
                            if condition in {"opposite", "oracle_opposite"}
                            else None
                        )
                        if condition in config["evaluation"]["belief_delay_curve_conditions"]:
                            predicted = truth if condition != "opposite" else 1 - truth
                            belief = [0.1, 0.1]
                            belief[predicted] = 0.9
                        elif condition == "uniform":
                            belief = [0.5, 0.5]
                        elif condition == "win_only":
                            belief = fresh_probability.tolist()
                        else:
                            predicted = truth if condition == "oracle" else 1 - truth
                            belief = [0.0, 0.0]
                            belief[predicted] = 1.0
                        if condition in {"correct", "evidence_masked", "win_gated"}:
                            source_root, source_target = root, target
                        elif condition == "opposite":
                            source_root, source_target = root, opposite
                        elif condition == "same_color_donor":
                            source_root = roots[1] if root == roots[0] else roots[0]
                            source_target = target
                        elif condition == "win_only":
                            source_root, source_target = root, target
                        elif condition == "oracle":
                            source_root, source_target = None, target
                        elif condition == "oracle_opposite":
                            source_root, source_target = None, opposite
                        else:
                            source_root, source_target = None, None
                        modes = (
                            ("predicted", "real")
                            if condition in real_conditions
                            else ("predicted",)
                        )
                        for mode in modes:
                            actual_steps = 10 if success else 30
                            rows.append(
                                {
                                    "seed": seed,
                                    "root_id": root,
                                    "target_color": target,
                                    "probe_order": probe,
                                    "delay": delay,
                                    "condition": condition,
                                    "successor_mode": mode,
                                    "controller": "cycle_aware",
                                    "belief_source_root_id": source_root,
                                    "belief_source_target_color": source_target,
                                    "belief": belief,
                                    "efficiency": efficiency,
                                    "success": success,
                                    "actual_steps": actual_steps,
                                    "oracle_steps": 10,
                                    "action_cap": 30,
                                    "first_target": first_target,
                                    "first_target_correct": first_target == target,
                                    "wrong_goal_visits": int(first_target == opposite),
                                    "invalid_actions": 0,
                                    "failure_phase": "success" if efficiency else "before_open",
                                    "actions": ["MOVE_UP"] * actual_steps,
                                    "predicted_real_top1_agreement": 1.0
                                    if mode == "predicted"
                                    else None,
                                    "predicted_successor_mse": 0.0 if mode == "predicted" else None,
                                }
                            )
                    classification_rows.append(
                        {
                            "seed": seed,
                            "root_id": root,
                            "target_color": target,
                            "target_index": truth,
                            "probe_order": probe,
                            "frame_id": "a" * 64,
                            "logit_green": float(fresh_logits[0]),
                            "logit_blue": float(fresh_logits[1]),
                            "p_green": float(fresh_probability[0]),
                            "p_blue": float(fresh_probability[1]),
                            "prediction": truth,
                            "correct": True,
                            "cross_entropy": float(-np.log(fresh_probability[truth])),
                        }
                    )
                    for curve_delay in config["data"]["history_delays"]["confirmation"]:
                        for condition in config["evaluation"]["belief_delay_curve_conditions"]:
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
    return rows, belief_rows, classification_rows


def test_fixed_grid_and_all_four_qualification_gates() -> None:
    config = copy.deepcopy(_config())
    config["data"]["root_counts"]["confirmation"] = 2
    config["evaluation"]["bootstrap_resamples"] = 200
    rows, belief_rows, classification_rows = _synthetic_confirmation(config)
    score = score_rows(
        rows,
        belief_rows=belief_rows,
        classification_rows=classification_rows,
        config=config,
    )
    assert score["qualification"]["qualified_for_v4"] is True
    assert score["opposite_directional_flip"]["mean"] == 1.0
    assert score["same_color_donor_minus_uniform_efficiency"]["donor_dyads"] == 1
    assert set(score["fresh_t7_win_descriptive"]) >= {
        "cross_entropy",
        "balanced_accuracy",
        "confusion_matrix_actual_by_predicted",
        "twin_both_correct",
        "paired_twin_logit_gap",
    }
    assert (
        "24" in score["belief_delay_diagnostics"]["correct_vs_win_gated_probability_gap_by_delay"]
    )
    broken = copy.deepcopy(rows)
    for row in broken:
        if row["condition"] == "opposite":
            row["first_target"] = None
    score = score_rows(
        broken,
        belief_rows=belief_rows,
        classification_rows=classification_rows,
        config=config,
    )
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
                "actual_steps",
                "first_target",
                "first_target_correct",
                "wrong_goal_visits",
                "invalid_actions",
                "failure_phase",
                "actions",
            ):
                row[field] = source[field]
    shortcut_score = score_rows(
        shortcut,
        belief_rows=belief_rows,
        classification_rows=classification_rows,
        config=config,
    )
    assert shortcut_score["qualification"]["evidence_content_passed"] is False
    assert shortcut_score["qualification"]["qualified_for_v4"] is False
    with pytest.raises(ContractError, match="grid"):
        score_rows(
            rows[:-1],
            belief_rows=belief_rows,
            classification_rows=classification_rows,
            config=config,
        )


def test_positive_control_status_precedence_and_loso_gate() -> None:
    config = copy.deepcopy(_config())
    config["data"]["root_counts"]["confirmation"] = 2
    config["evaluation"]["bootstrap_resamples"] = 200
    rows, belief_rows, classification_rows = _synthetic_confirmation(config)

    fresh_broken = copy.deepcopy(classification_rows)
    fresh_episode_rows = copy.deepcopy(rows)
    wrong_probability = np.asarray([0.0, 0.0], dtype=np.float64)
    for row in fresh_broken:
        if row["target_color"] == "blue":
            wrong_logits = np.asarray([2.0, -2.0], dtype=np.float64)
            wrong_probability = np.exp(wrong_logits - wrong_logits.max())
            wrong_probability /= wrong_probability.sum()
            row["logit_green"], row["logit_blue"] = wrong_logits.tolist()
            row["p_green"], row["p_blue"] = wrong_probability.tolist()
            row["prediction"] = 0
            row["correct"] = False
            row["cross_entropy"] = float(-np.log(wrong_probability[1]))
    for row in fresh_episode_rows:
        if row["target_color"] == "blue" and row["condition"] == "win_only":
            row["belief"] = wrong_probability.tolist()
    score = score_rows(
        fresh_episode_rows,
        belief_rows=belief_rows,
        classification_rows=fresh_broken,
        config=config,
    )
    assert score["qualification"]["status"] == "fresh_reader_no_go"

    downstream_broken = copy.deepcopy(rows)
    for row in downstream_broken:
        if row["condition"] == "oracle":
            row["success"] = False
            row["efficiency"] = 0.0
            row["actual_steps"] = row["action_cap"]
            row["actions"] = ["MOVE_UP"] * row["action_cap"]
            row["first_target"] = None
            row["first_target_correct"] = False
            row["wrong_goal_visits"] = 0
            row["failure_phase"] = "before_open"
    score = score_rows(
        downstream_broken,
        belief_rows=belief_rows,
        classification_rows=classification_rows,
        config=config,
    )
    assert score["qualification"]["status"] == "downstream_positive_control_no_go"

    single_seed_effect = copy.deepcopy(rows)
    retained = config["training"]["seeds"][0]
    for row in single_seed_effect:
        if row["condition"] == "correct" and row["seed"] != retained:
            row["success"] = False
            row["efficiency"] = 0.0
            row["actual_steps"] = row["action_cap"]
            row["actions"] = ["MOVE_UP"] * row["action_cap"]
            row["first_target"] = None
            row["first_target_correct"] = False
            row["wrong_goal_visits"] = 0
            row["failure_phase"] = "before_open"
    score = score_rows(
        single_seed_effect,
        belief_rows=belief_rows,
        classification_rows=classification_rows,
        config=config,
    )
    assert score["correct_minus_uniform_efficiency"]["passed"] is True
    assert score["qualification"]["leave_one_seed_out_passed"] is False
    assert score["qualification"]["status"] == "history_not_qualified"

    score = score_rows(
        rows,
        belief_rows=belief_rows,
        classification_rows=classification_rows,
        config=config,
        source_qualified=False,
    )
    assert score["qualification"]["status"] == "source_not_qualified"


def test_score_rejects_synchronized_efficiency_mutation() -> None:
    config = copy.deepcopy(_config())
    config["data"]["root_counts"]["confirmation"] = 2
    config["evaluation"]["bootstrap_resamples"] = 200
    rows, belief_rows, classification_rows = _synthetic_confirmation(config)
    rows[0]["efficiency"] = 0.25
    with pytest.raises(ContractError, match="efficiency"):
        score_rows(
            rows,
            belief_rows=belief_rows,
            classification_rows=classification_rows,
            config=config,
        )


def test_score_rejects_reader_and_belief_wiring_mutations() -> None:
    config = copy.deepcopy(_config())
    config["data"]["root_counts"]["confirmation"] = 2
    config["evaluation"]["bootstrap_resamples"] = 200
    rows, belief_rows, classification_rows = _synthetic_confirmation(config)

    broken_reader = copy.deepcopy(classification_rows)
    broken_reader[0]["correct"] = not broken_reader[0]["correct"]
    with pytest.raises(ContractError, match="classification row"):
        score_rows(
            rows,
            belief_rows=belief_rows,
            classification_rows=broken_reader,
            config=config,
        )

    broken_belief = copy.deepcopy(rows)
    broken_belief[0]["belief"] = [0.5, 0.5]
    with pytest.raises(ContractError, match="reported evidence source"):
        score_rows(
            broken_belief,
            belief_rows=belief_rows,
            classification_rows=classification_rows,
            config=config,
        )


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
