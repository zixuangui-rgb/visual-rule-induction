from __future__ import annotations

import copy

import pytest
import torch
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import materialize_level
from switchdoor_three_level.model import ACTIONS, Rule, SwitchMapping, initial_state, step
from switchdoor_three_level.solver import shortest_plan

from switchdoor_stage7b.config import DIAGNOSTIC_CORE_RUNNER_CONTRACT, load_config
from switchdoor_stage7b.contracts import ContractError, canonical_sha256
from switchdoor_stage7b.diagnostic_runner import (
    CORE_RUNNER_RECEIPT_SCHEMA,
    _compute_model_quantities,
    _exact_first_action_costs,
    _require_replayed_latent_identity,
    _shortest_remaining,
    core_runner_contract_sha256,
    validate_core_runner_receipt,
)
from switchdoor_stage7b.planner import ModelOutputError


class FormulaPredictor(torch.nn.Module):
    def predict_next(
        self,
        current: torch.Tensor,
        actions: torch.Tensor,
        rules: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        del rules, residual_scale
        values = current[:, 0, 0]
        output = torch.where(
            values == 0,
            10.0 + actions.float(),
            (values - 10.0) * 5.0 + actions.float() + 2.0,
        )
        return output[:, None, None]


class ScalarReadout(torch.nn.Module):
    def __init__(self, offset: float, *, nonfinite: bool = False) -> None:
        super().__init__()
        self.offset = offset
        self.nonfinite = nonfinite

    def forward(self, latents: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
        del rules
        result = latents[:, 0, 0] + self.offset
        if self.nonfinite:
            result = result.clone()
            result[0] = float("nan")
        return result


def _receipt() -> dict[str, object]:
    value: dict[str, object] = {
        "schema": CORE_RUNNER_RECEIPT_SCHEMA,
        "protocol_id": "switchdoor-stage7b-jepa-completion-robustness-v1",
        "formal_score_sha256": "1" * 64,
        "raw_trace_set_sha256": "2" * 64,
        "model_roster_lock_sha256": "3" * 64,
        "confirmation_root_manifest_sha256": "4" * 64,
        "confirmation_roster_sha256": "5" * 64,
        "core_runner_contract_sha256": core_runner_contract_sha256(),
        "diagnostic_row_set_sha256": "6" * 64,
        "diagnostic_row_count": 10,
        "model_output_failure_count": 0,
        "status": "FINISHED",
    }
    value["core_runner_receipt_sha256"] = canonical_sha256(value)
    return value


def test_core_runner_definition_is_part_of_the_scientific_config() -> None:
    assert load_config()["diagnostics"]["core_runner"] == DIAGNOSTIC_CORE_RUNNER_CONTRACT
    assert len(core_runner_contract_sha256()) == 64


def test_exact_cost_is_one_plus_bfs_and_terminal_step_is_absorbing() -> None:
    level_row = next(row for row in load_environment_config()["levels"] if row["level_id"] == "L2")
    spec = materialize_level(level_row, "identity").spec
    rule = Rule(SwitchMapping.SAME_COLOR)
    plan = shortest_plan(spec, rule)
    assert plan
    state = initial_state(spec)
    assert _shortest_remaining(spec, state, rule) == len(plan)
    for action in plan[:-1]:
        state = step(spec, state, action, rule)
    costs, first_states, second_states = _exact_first_action_costs(spec, state, rule)
    final_action_index = ACTIONS.index(plan[-1])
    assert costs[final_action_index] == 1
    terminal = first_states[final_action_index]
    assert terminal.terminated
    assert second_states[final_action_index * 5 : final_action_index * 5 + 5] == [terminal] * 5
    assert _shortest_remaining(spec, terminal, rule) == 0


def test_model_quantities_follow_registered_mean4_teacher_and_recursive_formulas() -> None:
    exact_first = torch.arange(20.0, 25.0)[:, None, None]
    exact_second = torch.arange(25.0)[:, None, None]
    result = _compute_model_quantities(
        predictor=FormulaPredictor(),
        readouts=[ScalarReadout(offset) for offset in (0.0, 2.0, 4.0, 6.0)],
        current_latent=torch.zeros(1, 1, 1),
        exact_first_latents=exact_first,
        exact_second_latents=exact_second,
        typed_rule=0,
        residual_scale=1.0,
    )
    assert result["true_successor_cost_scores"] == pytest.approx([24, 25, 26, 27, 28])
    assert result["predicted_successor_cost_scores"] == pytest.approx([14, 15, 16, 17, 18])
    assert result["teacher_forced_depth2_first_action_scores"] == pytest.approx([5, 10, 15, 20, 25])
    assert result["recursive_depth2_first_action_scores"] == pytest.approx([7, 12, 16, 17, 18])
    assert result["depth2_latent_drift_mean"] == pytest.approx(2.0)


def test_diagnostic_model_calls_disable_outer_autocast() -> None:
    class AutocastCheckingPredictor(FormulaPredictor):
        def predict_next(
            self,
            current: torch.Tensor,
            actions: torch.Tensor,
            rules: torch.Tensor,
            residual_scale: float,
        ) -> torch.Tensor:
            assert not torch.is_autocast_enabled("cpu")
            return super().predict_next(current, actions, rules, residual_scale)

    class AutocastCheckingReadout(ScalarReadout):
        def forward(self, latents: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
            assert not torch.is_autocast_enabled("cpu")
            return super().forward(latents, rules)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = _compute_model_quantities(
            predictor=AutocastCheckingPredictor(),
            readouts=[AutocastCheckingReadout(offset) for offset in (0.0, 2.0, 4.0, 6.0)],
            current_latent=torch.zeros(1, 1, 1),
            exact_first_latents=torch.arange(20.0, 25.0)[:, None, None],
            exact_second_latents=torch.arange(25.0)[:, None, None],
            typed_rule=0,
            residual_scale=1.0,
        )
    assert result["depth2_latent_drift_mean"] == pytest.approx(2.0)


def test_any_nonfinite_member_fails_the_private_model_row() -> None:
    readouts = [ScalarReadout(offset) for offset in (0.0, 2.0, 4.0)] + [
        ScalarReadout(6.0, nonfinite=True)
    ]
    with pytest.raises(ModelOutputError, match="non-finite"):
        _compute_model_quantities(
            predictor=FormulaPredictor(),
            readouts=readouts,
            current_latent=torch.zeros(1, 1, 1),
            exact_first_latents=torch.arange(20.0, 25.0)[:, None, None],
            exact_second_latents=torch.arange(25.0)[:, None, None],
            typed_rule=0,
            residual_scale=1.0,
        )


def test_well_formed_diagnostic_latent_identity_mismatch_is_contract_failure() -> None:
    with pytest.raises(ContractError, match="identity differs from formal replay"):
        _require_replayed_latent_identity(torch.zeros(1, 49, 768), "0" * 64)


def test_runner_receipt_is_exact_and_self_hashed() -> None:
    receipt = _receipt()
    assert validate_core_runner_receipt(receipt) == receipt
    altered = copy.deepcopy(receipt)
    altered["diagnostic_row_count"] = 9
    with pytest.raises(ContractError, match="digest"):
        validate_core_runner_receipt(altered)
    extra = copy.deepcopy(receipt)
    extra["server_claim"] = True
    extra["core_runner_receipt_sha256"] = canonical_sha256(
        {key: value for key, value in extra.items() if key != "core_runner_receipt_sha256"}
    )
    with pytest.raises(ContractError, match="missing or extra"):
        validate_core_runner_receipt(extra)
