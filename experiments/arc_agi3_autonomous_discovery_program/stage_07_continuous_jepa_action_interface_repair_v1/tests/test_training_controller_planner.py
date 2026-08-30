from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
import torch
from switchdoor_stage4b.config import load_config as load_stage4b_config
from switchdoor_stage4b.model import build_readout, state_dict_sha256

import switchdoor_stage7.training as training_module
from switchdoor_stage7.contracts import ContractError
from switchdoor_stage7.controller import RealHistoryGuard, RealTransition
from switchdoor_stage7.design import development_training_jobs
from switchdoor_stage7.model import (
    build_pcont,
    build_vcost,
    strict_v2_warm_start,
    validate_registered_final_model_state,
)
from switchdoor_stage7.planner import rank_one_step_actions
from switchdoor_stage7.training import (
    CostCell,
    PredictorTransition,
    audit_cost_roster,
    audit_predictor_roster,
    build_training_materialization_receipt,
    build_training_sample_schedule,
    cost_to_go_loss,
    cost_training_row_sha256,
    normalized_residual_mse,
    train_vcost_batches,
    validate_model_input_fields,
    vcost_materialized_row_content_sha256,
)
from switchdoor_stage7.training_receipt import build_initial_model_state_receipt


def _sha(character: str) -> str:
    return character * 64


def test_training_rows_validate_and_incomplete_rosters_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transition = PredictorTransition(
        transition_id="transition-0",
        root_id="root-0",
        transform="identity",
        level="L2",
        mapping="same_color",
        state_id="state-0",
        successor_state_id="state-0",
        current_frame_id="frame-0",
        next_frame_id="frame-0",
        action_index=0,
        typed_rule=0,
        transition_type="self_loop",
    )
    transition.validate()
    state_key = ("root-0", "identity", "L2", "same_color", 0, "state-0")
    expected_costs = {state_key: (2, 1, 3, 4, 5)}
    expected_transitions = {
        (*state_key, 0): ("state-0", "self_loop"),
        (*state_key, 1): ("state-1", "progress"),
    }
    monkeypatch.setattr(
        training_module,
        "_expected_training_roster",
        lambda: (expected_transitions, expected_costs),
    )
    with pytest.raises(ContractError, match="exact reachable-state enumeration"):
        audit_predictor_roster([transition])

    cells = [
        CostCell(
            cell_id=f"cost-{source}",
            root_id="root-0",
            transform="identity",
            level="L2",
            mapping="same_color",
            state_id="state-0",
            typed_rule=0,
            latent_source=source,  # type: ignore[arg-type]
            exact_remaining_primitive_costs=(2, 1, 3, 4, 5),
        )
        for source in ("real", "p0_predicted", "pcont_predicted")
    ]
    for cell in cells:
        cell.validate()
    missing_state_key = ("root-0", "identity", "L2", "same_color", 0, "state-1")
    monkeypatch.setattr(
        training_module,
        "_expected_training_roster",
        lambda: (
            expected_transitions,
            {**expected_costs, missing_state_key: (2, 1, 3, 4, 5)},
        ),
    )
    with pytest.raises(ContractError, match="exact reachable-state population"):
        audit_cost_roster(cells)

    with pytest.raises(ContractError, match="typed rule disagrees"):
        PredictorTransition(
            transition_id="bad-rule",
            root_id="root-0",
            transform="identity",
            level="L2",
            mapping="same_color",
            state_id="state-0",
            successor_state_id="state-1",
            current_frame_id="frame-0",
            next_frame_id="frame-1",
            action_index=1,
            typed_rule=1,
            transition_type="progress",
        ).validate()


def test_training_losses_are_finite_and_order_sensitive() -> None:
    current = torch.zeros((2, 3, 4))
    target_next = torch.ones((2, 3, 4))
    assert normalized_residual_mse(
        torch.ones((2, 3, 4)), target_next, current, residual_rms=1.0
    ).item() == pytest.approx(0.0)

    exact = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])
    good, pieces = cost_to_go_loss(exact, exact)
    reversed_cost, _ = cost_to_go_loss(torch.flip(exact, dims=(1,)), exact)
    assert torch.isfinite(good)
    assert set(pieces) == {"smooth_l1", "soft_listwise"}
    assert good.item() < reversed_cost.item()


def test_vcost_training_forwards_only_successor_and_typed_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingCost(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        def forward(self, successors: torch.Tensor, typed_rule: torch.Tensor) -> torch.Tensor:
            self.calls.append((tuple(successors.shape), tuple(typed_rule.shape)))
            return successors.mean(dim=(1, 2)) * self.scale + typed_rule.float() * 0.0

    job = next(job for job in development_training_jobs() if job.component == "v_cost")
    state_key = ("root-0", "identity", "L2", "same_color", 0, "state-0")
    exact_costs = (2, 1, 3, 4, 5)
    monkeypatch.setattr(
        training_module,
        "_expected_training_roster",
        lambda: ({}, {state_key: exact_costs}),
    )
    for cached in (
        training_module._expected_sampling_groups,
        training_module.expected_training_row_ids,
        training_module.expected_training_row_labels,
        training_module._expected_sampled_schedule,
    ):
        cached.cache_clear()
    cells = [
        CostCell(
            cell_id=f"cell-{source}",
            root_id="root-0",
            transform="identity",
            level="L2",
            mapping="same_color",
            state_id="state-0",
            typed_rule=0,
            latent_source=source,  # type: ignore[arg-type]
            exact_remaining_primitive_costs=exact_costs,
        )
        for source in ("real", "p0_predicted", "pcont_predicted")
    ]
    sampled, schedule = build_training_sample_schedule(job, cells, optimizer_updates=1)
    successors = torch.ones((128, 5, 3, 4))
    typed_rule = torch.zeros(128, dtype=torch.long)
    exact = torch.tensor([exact_costs] * 128, dtype=torch.float32)
    content_sha = vcost_materialized_row_content_sha256(successors[0], typed_rule[0], exact[0])
    row_contents = {cost_training_row_sha256(cell): content_sha for cell in cells}
    materialization = build_training_materialization_receipt(
        job,
        row_content_sha256_by_row_id=row_contents,
        vjepa_identity_receipt_sha256=_sha("7"),
        producer_identity_sha256_by_source={
            "real": _sha("7"),
            "p0_predicted": _sha("8"),
            "pcont_predicted": _sha("9"),
        },
    )
    monkeypatch.setattr(
        training_module,
        "prepare_registered_initial_model",
        lambda *, model, **_kwargs: {
            "initial_model_state_sha256": state_dict_sha256(model.state_dict()),
            "upstream_base_model_state_sha256": _sha("5"),
            "predictor_residual_scale": None,
        },
    )
    model = RecordingCost()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    result = train_vcost_batches(
        job=job,
        model=model,
        upstream_checkpoint={},
        initial_model_state_receipt_sha256=_sha("6"),
        expected_initial_model_state_sha256=state_dict_sha256(model.state_dict()),
        batches=[
            {
                "row_ids": sampled,
                "successors": successors,
                "typed_rule": typed_rule,
                "exact_remaining_primitive_costs": exact,
            }
        ],
        optimizer=optimizer,
        clip_norm=1.0,
        sampled_row_ids=sampled,
        training_schedule_receipt=schedule,
        training_materialization_receipt=materialization,
        row_content_sha256_by_row_id=row_contents,
    )
    assert result["optimizer_steps"] == 1
    assert result["training_execution_receipt"]["sampled_examples_observed"] == 128
    assert model.calls == [((640, 3, 4), (640,))]

    wrong_optimizer_model = RecordingCost()
    with pytest.raises(ContractError, match="registered AdamW"):
        train_vcost_batches(
            job=job,
            model=wrong_optimizer_model,
            upstream_checkpoint={},
            initial_model_state_receipt_sha256=_sha("6"),
            expected_initial_model_state_sha256=state_dict_sha256(
                wrong_optimizer_model.state_dict()
            ),
            batches=[],
            optimizer=torch.optim.SGD(wrong_optimizer_model.parameters(), lr=0.0003),
            clip_norm=1.0,
            sampled_row_ids=sampled,
            training_schedule_receipt=schedule,
            training_materialization_receipt=materialization,
            row_content_sha256_by_row_id=row_contents,
        )

    wrong_label_model = RecordingCost()
    wrong_label_optimizer = torch.optim.AdamW(
        wrong_label_model.parameters(), lr=0.0003, weight_decay=0.0001
    )
    with pytest.raises(ContractError, match="semantic row"):
        train_vcost_batches(
            job=job,
            model=wrong_label_model,
            upstream_checkpoint={},
            initial_model_state_receipt_sha256=_sha("6"),
            expected_initial_model_state_sha256=state_dict_sha256(wrong_label_model.state_dict()),
            batches=[
                {
                    "row_ids": sampled,
                    "successors": successors,
                    "typed_rule": torch.ones(128, dtype=torch.long),
                    "exact_remaining_primitive_costs": exact,
                }
            ],
            optimizer=wrong_label_optimizer,
            clip_norm=1.0,
            sampled_row_ids=sampled,
            training_schedule_receipt=schedule,
            training_materialization_receipt=materialization,
            row_content_sha256_by_row_id=row_contents,
        )
    for cached in (
        training_module._expected_sampling_groups,
        training_module.expected_training_row_ids,
        training_module.expected_training_row_labels,
        training_module._expected_sampled_schedule,
    ):
        cached.cache_clear()


def test_vcost_is_zero_rule_effect_at_v2_warm_start() -> None:
    config = load_stage4b_config()["readout_model"]
    v2 = build_readout(config)
    checkpoint = {
        "model_state": v2.state_dict(),
        "model_state_sha256": state_dict_sha256(v2.state_dict()),
    }
    vcost = build_vcost(17)
    assert strict_v2_warm_start(vcost, checkpoint) == checkpoint["model_state_sha256"]
    for key, value in v2.state.state_dict().items():
        assert torch.equal(vcost.state.state_dict()[key], value)
    for key, value in v2.output.state_dict().items():
        assert torch.equal(vcost.output.state_dict()[key], value)

    vcost.eval()
    latent = torch.randn((2, 49, 768))
    with torch.inference_mode():
        score = vcost(latent, torch.tensor([0, 1]))
        same_rule = vcost(latent, torch.tensor([0, 0]))
    assert torch.equal(score, same_rule)
    with pytest.raises(ContractError):
        vcost(latent, torch.tensor([0, 2]))


def test_initial_receipt_enforces_registered_seeded_vcost_warm_start() -> None:
    config = load_stage4b_config()["readout_model"]
    v2 = build_readout(config)
    checkpoint = {
        "model_state": v2.state_dict(),
        "model_state_sha256": state_dict_sha256(v2.state_dict()),
    }
    job = next(job for job in development_training_jobs() if job.component == "v_cost")
    clean = build_vcost(job.order_seed)
    receipt = build_initial_model_state_receipt(job, model=clean, upstream_checkpoint=checkpoint)
    assert receipt["warm_start_complete"] is True
    assert receipt["predictor_residual_scale"] is None

    tampered = build_vcost(job.order_seed)
    with torch.no_grad():
        tampered.rule.weight.add_(1.0)
    with pytest.raises(ContractError, match="seeded initialization"):
        build_initial_model_state_receipt(job, model=tampered, upstream_checkpoint=checkpoint)
    with pytest.raises(ContractError, match="registered rule-conditioned"):
        build_initial_model_state_receipt(
            job, model=torch.nn.Linear(3, 1), upstream_checkpoint=checkpoint
        )
    frozen = build_vcost(job.order_seed)
    next(frozen.parameters()).requires_grad_(False)
    with pytest.raises(ContractError, match="trainable parameter roster"):
        build_initial_model_state_receipt(job, model=frozen, upstream_checkpoint=checkpoint)

    swapped = torch.nn.Linear(3, 1)
    with pytest.raises(ContractError, match="registered rule-conditioned"):
        train_vcost_batches(
            job=job,
            model=swapped,
            upstream_checkpoint=checkpoint,
            initial_model_state_receipt_sha256=_sha("6"),
            expected_initial_model_state_sha256=_sha("f"),
            batches=[],
            optimizer=torch.optim.AdamW(swapped.parameters(), lr=0.0003, weight_decay=0.0001),
            clip_norm=1.0,
            sampled_row_ids=(),
            training_schedule_receipt={},
            training_materialization_receipt={},
            row_content_sha256_by_row_id={},
        )


def test_vcost_initialization_is_seeded_and_preserves_caller_rng() -> None:
    torch.manual_seed(123)
    before = torch.random.get_rng_state()
    first = build_vcost(17)
    after = torch.random.get_rng_state()
    second = build_vcost(17)
    different = build_vcost(18)
    assert torch.equal(before, after)
    assert all(
        torch.equal(first.state_dict()[key], second.state_dict()[key]) for key in first.state_dict()
    )
    assert any(
        not torch.equal(first.state_dict()[key], different.state_dict()[key])
        for key in first.state_dict()
    )
    with pytest.raises(ContractError, match="RNG seed"):
        build_vcost(-1)


def test_pcont_initialization_is_seeded_and_preserves_caller_rng() -> None:
    torch.manual_seed(456)
    before = torch.random.get_rng_state()
    first = build_pcont(23)
    after = torch.random.get_rng_state()
    second = build_pcont(23)
    different = build_pcont(24)
    assert torch.equal(before, after)
    assert all(
        torch.equal(first.state_dict()[key], second.state_dict()[key]) for key in first.state_dict()
    )
    assert any(
        not torch.equal(first.state_dict()[key], different.state_dict()[key])
        for key in first.state_dict()
    )


def test_optimizer_step_rejects_a_nonfinite_post_step_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    original_step = optimizer.step

    def corrupt_after_step(*args: Any, **kwargs: Any) -> Any:
        result = original_step(*args, **kwargs)
        with torch.no_grad():
            next(model.parameters()).fill_(float("inf"))
        return result

    monkeypatch.setattr(optimizer, "step", corrupt_after_step)
    loss = model(torch.ones((1, 2))).sum()
    with pytest.raises(ContractError, match="non-finite model state"):
        training_module._optimizer_step(loss, model, optimizer, 1.0)


def test_final_state_rejects_dtype_reinterpretation_with_the_same_upstream_hash() -> None:
    model = build_pcont(23)
    original = dict(model.state_dict())
    tampered = dict(original)
    name = next(
        key
        for key, tensor in tampered.items()
        if tensor.dtype == torch.float32 and tensor.numel() > 0
    )
    tampered[name] = tampered[name].view(torch.int32)
    assert state_dict_sha256(tampered) == state_dict_sha256(original)
    with pytest.raises(ContractError, match="tensor schema"):
        validate_registered_final_model_state(
            component="p_cont", job_rng_seed=23, model_state=tampered
        )


def test_vcost_factory_is_deterministic_under_threaded_job_arrays() -> None:
    expected = {seed: state_dict_sha256(build_vcost(seed).state_dict()) for seed in (17, 18)}
    seeds = [17, 18, 17, 18, 17, 18, 17, 18]
    torch.manual_seed(789)
    before = torch.random.get_rng_state()
    with ThreadPoolExecutor(max_workers=8) as executor:
        observed = list(
            executor.map(lambda seed: state_dict_sha256(build_vcost(seed).state_dict()), seeds)
        )
    assert torch.equal(before, torch.random.get_rng_state())
    assert observed == [expected[seed] for seed in seeds]


def test_model_input_firewall_is_exact() -> None:
    assert validate_model_input_fields(
        "pcont",
        {"current_real_RGB_vjepa_latent", "candidate_action", "typed_rule_condition"},
    )
    with pytest.raises(ContractError):
        validate_model_input_fields(
            "vcost",
            {
                "one_real_or_one_step_predicted_successor_vjepa_latent",
                "remaining_primitive_cost",
            },
        )


def test_real_history_guard_masks_observed_self_loop_and_two_cycle() -> None:
    guard = RealHistoryGuard()
    guard.record(RealTransition("L2", _sha("a"), 2, _sha("a")))
    decision = guard.choose(
        level_id="L2", current_rgb_sha256=_sha("a"), ranked_actions=(2, 1, 0, 3, 4)
    )
    assert decision.selected_action == 1
    assert decision.masked_actions == (2,)

    guard.clear_level("L2")
    guard.record(RealTransition("L2", _sha("a"), 1, _sha("b")))
    guard.record(RealTransition("L2", _sha("b"), 3, _sha("a")))
    decision = guard.choose(
        level_id="L2", current_rgb_sha256=_sha("a"), ranked_actions=(1, 4, 0, 2, 3)
    )
    assert decision.selected_action == 4
    assert decision.masked_actions == (1,)


class _Predictor(torch.nn.Module):
    def predict_next(
        self,
        current: torch.Tensor,
        action: torch.Tensor,
        rule: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        del rule, residual_scale
        return current + action.float().reshape(-1, 1, 1)


class _Readout(torch.nn.Module):
    def forward(self, latent: torch.Tensor, typed_rule: torch.Tensor | None = None) -> torch.Tensor:
        del typed_rule
        return latent.mean(dim=(1, 2))


def test_shared_planner_respects_score_semantics_and_guard() -> None:
    latent = torch.zeros((1, 2, 3))
    higher = rank_one_step_actions(
        predictor=_Predictor(),
        readout=_Readout(),
        current_vjepa_latent=latent,
        typed_rule=0,
        residual_scale=1.0,
        score_semantics="higher_is_better",
    )
    assert higher.ranked_actions == (4, 3, 2, 1, 0)

    guard = RealHistoryGuard()
    guard.record(RealTransition("L3", _sha("c"), 0, _sha("c")))
    lower = rank_one_step_actions(
        predictor=_Predictor(),
        readout=_Readout(),
        current_vjepa_latent=latent,
        typed_rule=1,
        residual_scale=1.0,
        score_semantics="lower_is_better",
        guard=guard,
        level_id="L3",
        current_rgb_sha256=_sha("c"),
    )
    assert lower.ranked_actions == (0, 1, 2, 3, 4)
    assert lower.selected_action == 1
    assert lower.model_output_failure is False
    assert lower.fallback_action_used is False


def test_model_failure_uses_fixed_action_zero_without_guard_substitution() -> None:
    class NonfiniteReadout(_Readout):
        def forward(
            self, latent: torch.Tensor, typed_rule: torch.Tensor | None = None
        ) -> torch.Tensor:
            del latent, typed_rule
            return torch.full((5,), float("nan"))

    guard = RealHistoryGuard()
    guard.record(RealTransition("L2", _sha("d"), 0, _sha("d")))
    result = rank_one_step_actions(
        predictor=_Predictor(),
        readout=NonfiniteReadout(),
        current_vjepa_latent=torch.zeros((1, 2, 3)),
        typed_rule=0,
        residual_scale=1.0,
        score_semantics="lower_is_better",
        guard=guard,
        level_id="L2",
        current_rgb_sha256=_sha("d"),
    )
    assert result.selected_action == 0
    assert result.ranked_actions == (0, 1, 2, 3, 4)
    assert result.guard is None
    assert result.model_output_failure is True
    assert result.fallback_action_used is True

    with pytest.raises(ContractError, match="residual scale"):
        rank_one_step_actions(
            predictor=_Predictor(),
            readout=_Readout(),
            current_vjepa_latent=torch.zeros((1, 2, 3)),
            typed_rule=0,
            residual_scale=0.0,
            score_semantics="higher_is_better",
        )
