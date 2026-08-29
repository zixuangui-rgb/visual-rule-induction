from __future__ import annotations

import copy
import json
from functools import lru_cache

import pytest
import torch
from switchdoor_ab.reader import FunctionReader, GroundTruthScriptedReader
from torch import nn

from switchdoor_stage5.bridge import FrozenJepaDecisionBridge
from switchdoor_stage5.config import load_config
from switchdoor_stage5.contracts import ContractError
from switchdoor_stage5.decision_execution import (
    DecisionJournal,
    build_decision_execution_receipt,
)
from switchdoor_stage5.experiment import run_bridge_acquisitions, run_bridge_decisions
from switchdoor_stage5.scoring import score_bridge_census


class _ToyPredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def predict_next(
        self,
        current: torch.Tensor,
        actions: torch.Tensor,
        rules: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        del scale
        result = torch.zeros_like(current) + self.anchor
        result[:, 0, 0] = -actions.float() + rules.float() * 0.01
        return result


class _ToyReadout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value[:, 0, 0] + self.anchor


class _NonTensorPredictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def predict_next(self, *_args: object) -> list[str]:
        return ["invalid-model-output"]


def _binding_ids() -> dict[str, str]:
    import hashlib

    return {
        str(stack["stack_id"]): hashlib.sha256(str(stack["stack_id"]).encode()).hexdigest()
        for stack in load_config()["jepa"]["stacks"]
    }


def _bridges() -> dict[str, FrozenJepaDecisionBridge]:
    order_seed = int(load_config()["population"]["bridge"]["jepa_order_seed"])
    selected = [
        stack for stack in load_config()["jepa"]["stacks"] if stack["order_seed"] == order_seed
    ]
    return {
        str(stack["stack_id"]): FrozenJepaDecisionBridge(
            stack_id=str(stack["stack_id"]),
            oracle_predictor=_ToyPredictor(),
            oracle_residual_scale=1.0,
            blind_predictor=_ToyPredictor(),
            blind_residual_scale=1.0,
            readout=_ToyReadout(),
        )
        for stack in selected
    }


def _non_tensor_bridges() -> dict[str, FrozenJepaDecisionBridge]:
    order_seed = int(load_config()["population"]["bridge"]["jepa_order_seed"])
    selected = [
        stack for stack in load_config()["jepa"]["stacks"] if stack["order_seed"] == order_seed
    ]
    return {
        str(stack["stack_id"]): FrozenJepaDecisionBridge(
            stack_id=str(stack["stack_id"]),
            oracle_predictor=_NonTensorPredictor(),
            oracle_residual_scale=1.0,
            blind_predictor=_NonTensorPredictor(),
            blind_residual_scale=1.0,
            readout=_ToyReadout(),
        )
        for stack in selected
    }


@lru_cache(maxsize=2)
def _synthetic_bridge(unknown: bool) -> tuple[list[dict], list[dict], dict[str, str]]:
    if unknown:
        output = json.dumps(
            {
                "mapping": "UNKNOWN",
                "supporting_event_ids": [],
                "contradicting_event_ids": [],
            },
            sort_keys=True,
        )
        readers = {seed: FunctionReader(lambda _events, raw=output: raw) for seed in range(3)}
    else:
        readers = {seed: GroundTruthScriptedReader() for seed in range(3)}
    acquisitions = run_bridge_acquisitions(
        readers=readers,
        token_counter=lambda _events: 64,
    )
    bindings = _binding_ids()
    decisions = run_bridge_decisions(
        acquisitions=acquisitions,
        bridges=_bridges(),
        encode_png=lambda _png: torch.zeros(1, 49, 768),
        checkpoint_binding_sha256=bindings,
    )
    return acquisitions, decisions, bindings


@pytest.mark.parametrize("unknown", [False, True])
def test_bridge_census_replays_known_and_unknown_routes(unknown: bool) -> None:
    acquisitions, decisions, bindings = _synthetic_bridge(unknown)
    result = score_bridge_census(
        acquisitions,
        decisions,
        copy.deepcopy(decisions),
        checkpoint_binding_sha256=bindings,
        token_counter=lambda _events: 64,
    )
    assert result["status"] == "BRIDGE_INTERFACE_CENSUS_COMPLETE"
    assert result["execution"]["cells_expected_observed"] == [6, 6]
    assert result["execution"]["decision_rows_expected_observed"] == [24, 24]
    assert result["promotion_eligible"] is False
    assert result["sampling_interval"] is None
    assert result["reader"]["unknown_or_failed_cells"] == (6 if unknown else 0)
    assert result["reader"]["verified_known_cells"] == (0 if unknown else 6)


def test_bridge_census_fails_closed_on_route_and_denominator_mutations() -> None:
    acquisitions, decisions, bindings = _synthetic_bridge(False)
    with pytest.raises(ContractError, match="denominator"):
        score_bridge_census(
            acquisitions,
            decisions[:-1],
            copy.deepcopy(decisions),
            checkpoint_binding_sha256=bindings,
            token_counter=lambda _events: 64,
        )
    changed = copy.deepcopy(decisions)
    target = next(row for row in changed if row["arm_id"] == "qwen_online_verified_jepa")
    target["predictor_route"] = "rule_blind_jepa"
    with pytest.raises(ContractError, match="typed token"):
        score_bridge_census(
            acquisitions,
            changed,
            copy.deepcopy(decisions),
            checkpoint_binding_sha256=bindings,
            token_counter=lambda _events: 64,
        )


def test_non_tensor_jepa_output_is_finalized_as_penalized_model_result(tmp_path) -> None:
    acquisitions = run_bridge_acquisitions(
        readers={seed: GroundTruthScriptedReader() for seed in range(3)},
        token_counter=lambda _events: 64,
    )
    journal = DecisionJournal(panel="bridge", root=tmp_path / "decision-journal")
    decisions = run_bridge_decisions(
        acquisitions=acquisitions,
        bridges=_non_tensor_bridges(),
        encode_png=lambda _png: torch.zeros(1, 49, 768),
        checkpoint_binding_sha256=_binding_ids(),
        decision_journal=journal,
    )
    assert len(decisions) == 24
    assert all(row["model_output_status"] == "invalid_model_output" for row in decisions)
    assert all(row["chosen_action_index"] is None for row in decisions)
    assert all(
        row["post_feedback_penalized_primitive_action_cost"] == row["failure_penalty"]
        for row in decisions
    )
    receipt = build_decision_execution_receipt(panel="bridge", rows=decisions, journal=journal)
    assert len(receipt["attestations"]) == 24
