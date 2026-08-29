from __future__ import annotations

import copy
import hashlib
import json

import pytest
import torch
from switchdoor_ab.contracts import ContractError as ParserContractError
from switchdoor_ab.contracts import TypedRule
from switchdoor_ab.parser import ParsedLayout, PublicRGBParser
from switchdoor_ab.planning import shortest_plan_from_state
from switchdoor_ab.reader import GroundTruthScriptedReader
from switchdoor_stage5.bridge import FrozenJepaDecisionBridge
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import WorldSpec, initial_state
from switchdoor_three_level.render import render_rgb
from torch import nn

import switchdoor_stage6.execution as execution_module
from switchdoor_stage6.contracts import ContractError, canonical_sha256, write_json_new
from switchdoor_stage6.design import ARMS, build_formal_schedule
from switchdoor_stage6.execution import (
    _reader_query_expectations,
    _validate_decision_journal,
    _validate_reader_query_journal,
)
from switchdoor_stage6.experiment import annotate_primary_divergence, run_trajectory
from switchdoor_stage6.journals import DecisionJournal
from switchdoor_stage6.population import materialize_stage6_root
from switchdoor_stage6.replay import validate_primary_pair, validate_trajectory_replay
from switchdoor_stage6.runtime import audit_reader_evidence_window_token_budget


class _PolicyPredictor(nn.Module):
    """Decode per-rule desired actions from the public-frame test latent."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def predict_next(
        self,
        current: torch.Tensor,
        actions: torch.Tensor,
        rules: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        del residual_scale
        desired = current[torch.arange(current.shape[0]), 0, rules]
        result = torch.zeros_like(current) + self.anchor
        result[:, 0, 0] = (actions == desired.long()).float() * 10.0
        # Make the two rule-conditioned successor latents observably distinct
        # even when their greedy action happens to match.
        result[:, 0, 1] = rules.float()
        return result


class _PolicyReadout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return latent[:, 0, 0] + self.anchor


class _PublicPolicyEncoder:
    def __init__(self, specs: tuple[WorldSpec, WorldSpec, WorldSpec]) -> None:
        self.parser = PublicRGBParser.registered()
        self.render_config = load_environment_config()["render"]
        self.layouts: tuple[ParsedLayout, ...] = tuple(
            self.parser.parse_initial(
                render_rgb(spec, initial_state(spec), self.render_config)
            ).layout
            for spec in specs
        )

    def __call__(self, rgb: bytes) -> torch.Tensor:
        candidates = []
        for layout in self.layouts:
            try:
                parsed = self.parser.parse(rgb, layout)
            except (ParserContractError, ValueError):
                continue
            if render_rgb(layout.spec, parsed.state, self.render_config) == rgb:
                candidates.append(parsed)
        assert candidates
        latent = torch.zeros(1, 49, 768)
        for channel, rule in enumerate((TypedRule.SAME_COLOR, TypedRule.CROSS_COLOR)):
            plans = [
                shortest_plan_from_state(frame.layout.spec, frame.state, rule)
                for frame in candidates
            ]
            assert all(plans)
            action_names = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT", "INTERACT")
            first_actions = {plan[0].value for plan in plans if plan}
            assert len(first_actions) == 1
            latent[0, 0, channel] = action_names.index(first_actions.pop())
        latent[0, 0, 2] = 0  # paired-blind diagnostic route
        return latent


class _UnknownReader:
    def generate(self, _events) -> str:
        return json.dumps(
            {
                "mapping": "UNKNOWN",
                "supporting_event_ids": [],
                "contradicting_event_ids": [],
            },
            separators=(",", ":"),
        )


@pytest.fixture(scope="module")
def replayable_block_rows(tmp_path_factory: pytest.TempPathFactory):
    block = build_formal_schedule()[0]
    specs = tuple(level.spec for level in materialize_stage6_root(block.root_id).levels)
    bridge = FrozenJepaDecisionBridge(
        stack_id=block.lineage_id,
        oracle_predictor=_PolicyPredictor(),
        oracle_residual_scale=1.0,
        blind_predictor=_PolicyPredictor(),
        blind_residual_scale=1.0,
        readout=_PolicyReadout(),
    )
    journal = DecisionJournal(tmp_path_factory.mktemp("stage6-decisions"))
    rows = [
        run_trajectory(
            scientific_binding_id="a" * 64,
            block=block,
            arm=arm,
            execution_order_index=block.arm_order.index(arm) + 1,
            reader=None if arm == "oracle_singleton_jepa" else GroundTruthScriptedReader(),
            bridge=bridge,
            encoder=_PublicPolicyEncoder(specs),  # type: ignore[arg-type]
            token_counter=lambda _events: 64,
            decision_journal=journal,
        )
        for arm in ARMS
    ]
    annotate_primary_divergence(rows)
    return block, rows, journal.root


def test_complete_four_arm_block_replays_without_models(replayable_block_rows) -> None:
    block, rows, journal_root = replayable_block_rows
    assert {row["arm"] for row in rows} == set(ARMS)
    for row in rows:
        assert validate_trajectory_replay(row, block) == row
        calls = sum(level["reader_call_count"] for level in row["levels"])
        assert calls <= (0 if row["arm"] == "oracle_singleton_jepa" else 1)
    by_arm = {row["arm"]: row for row in rows}
    online = by_arm["online_multi_belief_jepa"]
    blocked = by_arm["reader_update_blocked_multi_belief_jepa"]
    assert sum(level["accepted_update_count"] for level in online["levels"]) == 1
    assert online["final_belief"]["verified_rule"] == block.mapping.upper()
    assert blocked["final_belief"]["verified_rule"] is None
    oracle = by_arm["oracle_singleton_jepa"]
    assert oracle["private_fields_seen_by_controller"] == ["environment_mapping_via_oracle_belief"]
    assert all(
        trace["private_fields_seen_by_controller"] == ["environment_mapping_via_oracle_belief"]
        for level in oracle["levels"]
        for trace in level["traces"]
    )
    oracle_receipts = [
        trace["decision_receipt"]
        for level in oracle["levels"]
        for trace in level["traces"]
        if trace["decision_receipt"] is not None
    ]
    assert oracle_receipts
    assert all(
        candidate["receipt"]["rule_input_source"] == "private_oracle_control"
        for receipt in oracle_receipts
        for candidate in receipt["candidate_decisions"]
    )
    validate_primary_pair(
        online,
        blocked,
    )
    assert _validate_decision_journal(rows, journal_root) == sum(
        level["actions"] for row in rows for level in row["levels"]
    )


def test_primary_pair_without_update_must_remain_identical(tmp_path) -> None:
    block = build_formal_schedule()[0]
    specs = tuple(level.spec for level in materialize_stage6_root(block.root_id).levels)
    bridge = FrozenJepaDecisionBridge(
        stack_id=block.lineage_id,
        oracle_predictor=_PolicyPredictor(),
        oracle_residual_scale=1.0,
        blind_predictor=_PolicyPredictor(),
        blind_residual_scale=1.0,
        readout=_PolicyReadout(),
    )
    journal = DecisionJournal(tmp_path / "no-update-decisions")
    token_counter_event_lengths: list[int] = []

    def token_counter(events) -> int:
        token_counter_event_lengths.append(len(events))
        return 64

    rows = [
        run_trajectory(
            scientific_binding_id="b" * 64,
            block=block,
            arm=arm,
            execution_order_index=block.arm_order.index(arm) + 1,
            reader=_UnknownReader(),
            bridge=bridge,
            encoder=_PublicPolicyEncoder(specs),  # type: ignore[arg-type]
            token_counter=token_counter,
            decision_journal=journal,
        )
        for arm in (
            "online_multi_belief_jepa",
            "reader_update_blocked_multi_belief_jepa",
        )
    ]
    online, blocked = rows
    assert token_counter_event_lengths == [3, 3]
    validate_primary_pair(online, blocked)

    changed = copy.deepcopy(blocked)
    original_action = changed["levels"][0]["traces"][0]["action"]
    changed["levels"][0]["traces"][0]["action"] = (
        "MOVE_UP" if original_action != "MOVE_UP" else "MOVE_DOWN"
    )
    with pytest.raises(ContractError, match="decisions diverged"):
        validate_primary_pair(online, changed)


def test_replay_rejects_tampered_real_transition(replayable_block_rows) -> None:
    block, rows, _journal_root = replayable_block_rows
    changed = copy.deepcopy(rows[0])
    changed["levels"][0]["traces"][0]["after_rgb_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="post-action RGB"):
        validate_trajectory_replay(changed, block)


def test_shape_rejects_a_second_reader_acquisition(replayable_block_rows) -> None:
    _block, rows, _journal_root = replayable_block_rows
    changed = copy.deepcopy(rows[0])
    first_receipt = next(
        trace["reader_receipt"]
        for level in changed["levels"]
        for trace in level["traces"]
        if trace["reader_receipt"] is not None
    )
    target_level = next(
        level
        for level in changed["levels"]
        if any(trace["reader_receipt"] is None for trace in level["traces"])
    )
    target_trace = next(
        trace for trace in target_level["traces"] if trace["reader_receipt"] is None
    )
    target_trace["reader_receipt"] = copy.deepcopy(first_receipt)
    target_level["reader_call_count"] += 1
    target_level["reader_outcome_counts"][first_receipt["outcome"]] += 1
    with pytest.raises(ContractError, match="acquisition budget"):
        validate_trajectory_replay(changed, build_formal_schedule()[0])


def test_actual_tokenizer_preflight_contract_uses_bounded_three_event_windows() -> None:
    lengths: list[int] = []

    def counter(events) -> int:
        lengths.append(len(events))
        return 221

    assert audit_reader_evidence_window_token_budget(counter) == {
        "cases": 288,
        "minimum": 221,
        "maximum": 221,
    }
    assert lengths == [3] * 288


def test_reader_query_journal_is_bound_to_trajectory_and_model(
    replayable_block_rows, tmp_path
) -> None:
    _block, rows, _decision_root = replayable_block_rows
    journal = tmp_path / "reader-journal"
    model = {
        "base_model_identity": "Qwen/Qwen3.5-9B@" + "a" * 40,
        "reader_prompt_sha256": "b" * 64,
        "adapter_tree_sha256_by_seed": {"0": "c" * 64, "1": "d" * 64, "2": "e" * 64},
    }
    from switchdoor_stage5.config import load_config as load_stage5_config
    from switchdoor_stage5.config import scientific_config_sha256 as stage5_config_sha256

    write_json_new(
        journal / "journal-marker.json",
        {
            "schema": "switchdoor-stage5-reader-query-journal-marker-v1",
            "protocol_id": load_stage5_config()["protocol_id"],
            "scientific_config_sha256": stage5_config_sha256(),
        },
    )
    expected = _reader_query_expectations(rows)
    for (seed, query_id), record in expected.items():
        seed_root = journal / "formal" / f"seed-{seed}"
        claim = record["claim"]
        write_json_new(seed_root / f"{query_id}.claim.json", claim)
        raw = record["raw_output"]
        write_json_new(
            seed_root / f"{query_id}.final.json",
            {
                "schema": "switchdoor-stage5-reader-query-final-v1",
                "claim_sha256": canonical_sha256(claim),
                "generation_status": "timeout" if raw is None else "ok",
                "raw_output": raw,
                "raw_output_sha256": record["raw_output_sha256"],
                "worker_load_receipt": {
                    "base_model_identity": model["base_model_identity"],
                    "base_model_verified_identity": model["base_model_identity"],
                    "reader_prompt_sha256": model["reader_prompt_sha256"],
                    "reader_adapter_tree_sha256": model["adapter_tree_sha256_by_seed"][str(seed)],
                    "training_mode": False,
                    "requires_grad_parameter_count": 0,
                    "optimizer_steps": 0,
                },
                "worker_load_count_after_query": 1,
            },
        )
    assert _validate_reader_query_journal(rows, journal, model) == (
        len(expected),
        len(expected),
    )
    first_final = next((journal / "formal").glob("seed-*/*.final.json"))
    tampered = json.loads(first_final.read_text())
    tampered["worker_load_receipt"]["optimizer_steps"] = 1
    first_final.unlink()
    write_json_new(first_final, tampered)
    with pytest.raises(ContractError, match="frozen query/model"):
        _validate_reader_query_journal(rows, journal, model)


def test_reader_query_expectations_normalize_malformed_leaf_errors(
    replayable_block_rows,
) -> None:
    _block, rows, _decision_root = replayable_block_rows
    changed = copy.deepcopy(rows)
    changed[0]["reader_seed"] = "not-an-integer"
    with pytest.raises(ContractError, match="Reader seed"):
        _reader_query_expectations(changed)


def test_formal_run_rejects_runtime_nonce_drift(monkeypatch, tmp_path) -> None:
    state_root = tmp_path / "state"
    freeze = {
        "bindings": {
            "run_nonce_sha256": hashlib.sha256(b"frozen-nonce").hexdigest(),
            "stage5_qualified_capsule_sha256": "a" * 64,
            "stage4b_qualified_capsule_sha256": "b" * 64,
            "stage5_reused_component_receipts_sha256": "d" * 64,
            "reader_source_identity": "c" * 64,
            "checkpoint_binding_identities": {},
        },
        "runtime": {"state_root": str(state_root)},
    }
    runtime = {"run_nonce": "changed-nonce", "state_root": str(state_root)}
    upstream = {
        "stage5_qualified_capsule_sha256": "a" * 64,
        "stage4b_qualified_capsule_sha256": "b" * 64,
        "stage5_reused_component_receipts_sha256": "d" * 64,
        "reader": {},
        "checkpoint_binding_identities": {},
    }
    monkeypatch.setattr(execution_module, "read_json", lambda _path: {})
    monkeypatch.setattr(execution_module, "validate_freeze", lambda _value: freeze)
    monkeypatch.setattr(execution_module, "load_runtime", lambda _path: runtime)
    monkeypatch.setattr(execution_module, "validate_upstream", lambda _runtime: upstream)
    monkeypatch.setattr(execution_module, "reader_binding_identity", lambda _reader: "c" * 64)

    with pytest.raises(ContractError, match="runtime source bytes differ"):
        execution_module.run_formal(
            runtime_path=tmp_path / "runtime.json",
            freeze_path=tmp_path / "freeze.json",
            trajectories_path=tmp_path / "trajectories.jsonl",
            execution_receipt_path=tmp_path / "receipt.json",
        )
