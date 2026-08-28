from __future__ import annotations

from pathlib import Path

import pytest
import torch

from switchdoor_stage4b.config import PREDICTOR_IDS, load_config
from switchdoor_stage4b.contracts import ContractError, canonical_sha256
from switchdoor_stage4b.design import Job
from switchdoor_stage4b.model import DirectPolicy, build_predictor, build_readout
from switchdoor_stage4b.training import (
    _expected_schedule_sha_cached,
    expected_schedule_sha,
    natural_schedule,
    paired_predictor_losses,
    paired_schedule,
)


def test_all_predictors_have_the_same_narrow_io_contract() -> None:
    config = load_config()
    current = torch.randn(2, 49, 768)
    action = torch.tensor([0, 4])
    rule = torch.tensor([0, 1])
    for candidate_id in PREDICTOR_IDS:
        model = build_predictor(candidate_id, config["predictor_model"])
        assert model(current, action, rule).shape == current.shape
        assert model.predict_next(current, action, rule, 0.1).shape == current.shape
        with pytest.raises((ContractError, ValueError)):
            model(current, action, torch.tensor([0, 3]))


def test_readout_and_direct_policy_input_firewalls() -> None:
    config = load_config()
    latent = torch.randn(3, 49, 768)
    readout = build_readout(config["readout_model"])
    assert readout(latent).shape == (3,)
    assert torch.allclose(readout(latent), torch.cat([readout(item[None]) for item in latent]))
    with pytest.raises(TypeError):
        readout(latent, torch.tensor([0, 1, 2]))

    policy = DirectPolicy(config["predictor_model"])
    logits = policy(latent, torch.tensor([0, 1, 2]))
    assert logits.shape == (3, 5)
    with pytest.raises(TypeError):
        policy(latent, torch.tensor([0, 1, 2]), torch.tensor([1, 2, 3]))


def test_paired_schedule_is_complete_without_replacement() -> None:
    schedule = paired_schedule(101, seed=17, epochs=4)
    assert len(schedule) == 4
    assert all(sorted(epoch) == list(range(101)) for epoch in schedule)
    assert schedule == paired_schedule(101, seed=17, epochs=4)
    assert schedule != paired_schedule(101, seed=18, epochs=4)


def test_registered_schedule_sha_is_rebuilt_from_data_unit_and_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audits = tmp_path / "audits"
    audits.mkdir()
    (audits / "dataset_train.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("switchdoor_stage4b.training._training_rows", lambda _root: [{}] * 12)
    monkeypatch.setattr(
        "switchdoor_stage4b.training._rule_pairs",
        lambda _rows: tuple(({}, {}) for _ in range(6)),
    )
    monkeypatch.setattr(
        "switchdoor_stage4b.training._unique_successors", lambda _rows: tuple({} for _ in range(7))
    )
    monkeypatch.setattr(
        "switchdoor_stage4b.training._decision_cells", lambda _rows: tuple(({},) for _ in range(5))
    )
    _expected_schedule_sha_cached.cache_clear()
    predictor = Job(
        job_id="predictor",
        phase="test",
        kind="predictor",
        candidate_id="P1_broadcast_paired_mse",
        order_seed=17,
        max_epochs=4,
    )
    readout = Job(
        job_id="readout",
        phase="test",
        kind="readout",
        readout_id="V0_gamma_distance_mse",
        model_seed=23,
        max_epochs=4,
    )
    assert expected_schedule_sha(predictor, tmp_path) == canonical_sha256(
        [list(epoch) for epoch in paired_schedule(6, seed=17, epochs=4)]
    )
    assert expected_schedule_sha(readout, tmp_path) == canonical_sha256(
        [list(epoch) for epoch in natural_schedule(7, seed=1_000_026, epochs=4)]
    )


def test_delta_loss_detects_collapse_and_neutral_false_contrast() -> None:
    future = torch.zeros(1, 2, 49, 768)
    future[:, 0] = 1.0
    target = future.clone()
    weights = torch.ones(1, 2)
    perfect_abs, perfect_delta = paired_predictor_losses(
        target,
        target,
        future,
        weights,
        residual_scale=1.0,
        rule_delta_scale=1.0,
        include_delta=True,
    )
    collapsed = torch.zeros_like(target)
    _collapsed_abs, collapsed_delta = paired_predictor_losses(
        collapsed,
        target,
        future,
        weights,
        residual_scale=1.0,
        rule_delta_scale=1.0,
        include_delta=True,
    )
    neutral_future = torch.zeros_like(future)
    false_contrast = torch.zeros_like(target)
    false_contrast[:, 0] = 1.0
    _neutral_abs, neutral_delta = paired_predictor_losses(
        false_contrast,
        neutral_future,
        neutral_future,
        weights,
        residual_scale=1.0,
        rule_delta_scale=1.0,
        include_delta=True,
    )
    assert perfect_abs.item() == 0.0
    assert perfect_delta.item() == 0.0
    assert collapsed_delta.item() > 0.0
    assert neutral_delta.item() > 0.0
