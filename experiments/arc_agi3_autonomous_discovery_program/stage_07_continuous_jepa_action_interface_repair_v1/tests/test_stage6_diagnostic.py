from __future__ import annotations

import argparse
import json
from collections import Counter
from types import SimpleNamespace

import pytest
from switchdoor_stage6.design import ARMS as STAGE6_ARMS
from switchdoor_stage6.design import build_formal_schedule
from switchdoor_stage6.population import materialize_stage6_root
from switchdoor_three_level.model import (
    MOVE_DELTAS,
    Action,
    Rule,
    SwitchMapping,
    initial_state,
    step,
)

from switchdoor_stage7 import cli, diagnostic
from switchdoor_stage7.contracts import (
    ContractError,
    canonical_sha256,
    file_sha256,
    read_json,
)


def _state_sha(state) -> str:
    return canonical_sha256(state.to_dict())


def _move_and_reverse(spec):
    state = initial_state(spec)
    opposites = {
        Action.MOVE_UP: Action.MOVE_DOWN,
        Action.MOVE_DOWN: Action.MOVE_UP,
        Action.MOVE_LEFT: Action.MOVE_RIGHT,
        Action.MOVE_RIGHT: Action.MOVE_LEFT,
    }
    for action in MOVE_DELTAS:
        successor = step(spec, state, action, Rule(SwitchMapping.SAME_COLOR))
        if successor != state:
            return action, opposites[action]
    raise AssertionError("registered level has no legal initial movement")


def _metric_row(block):
    levels = []
    materialized = materialize_stage6_root(block.root_id)
    for level_id, materialized_level in zip(diagnostic.LEVEL_IDS, materialized.levels, strict=True):
        spec = materialized_level.spec
        outbound, inbound = _move_and_reverse(spec)
        actions = (Action.INTERACT, Action.INTERACT, outbound, inbound)
        state = initial_state(spec)
        traces = []
        for index, action in enumerate(actions):
            successor = step(spec, state, action, Rule(SwitchMapping.SAME_COLOR))
            traces.append(
                {
                    "before_rgb_sha256": _state_sha(state),
                    "after_rgb_sha256": _state_sha(successor),
                    "action": action.value,
                    "decision_receipt": (
                        None
                        if index == 2
                        else {"aggregate_action_scores": [0.0, 3.0, 2.0, 1.0, -1.0]}
                    ),
                    "conditioned_vs_blind_action_changed": index % 2 == 0,
                }
            )
            state = successor
        levels.append({"level_id": level_id, "traces": traces})
    return {"mapping": "same_color", "levels": levels}


def test_trajectory_metrics_use_only_real_jepa_decisions_and_exact_distance() -> None:
    block = build_formal_schedule()[0]
    row = _metric_row(block)
    result = diagnostic._trajectory_metrics(row, block)
    for level_id in diagnostic.LEVEL_IDS:
        metrics = result[level_id]
        counts = metrics["counts"]
        assert counts["decision_count"] == 3
        assert counts["no_op_action_count"] == 2
        assert counts["self_loop_action_count"] == 2
        assert counts["repeated_state_action_count"] == 1
        assert counts["short_cycle_count"] == 1
        assert counts["actual_choice_divergence_count"] == 1
        assert 0 <= counts["nonprogress_action_count"] <= 3
        assert metrics["margins"] == pytest.approx([1.0] * 3)


def _fake_panel(monkeypatch, *, margins=(1.5,)):
    binding = "a" * 64
    blocks = tuple(
        SimpleNamespace(
            root_id=f"root_{index:03d}",
            mapping="same_color",
            lineage_id=f"lineage_{index:03d}",
            block_id=f"block_{index:03d}",
            reader_seed=index,
            prior_stratum="uniform",
            prior_top_rule="SAME_COLOR",
            arm_order=tuple(STAGE6_ARMS),
        )
        for index in range(384)
    )
    rows = [
        {
            "root_id": block.root_id,
            "mapping": block.mapping,
            "lineage_id": block.lineage_id,
            "arm": arm,
            "block_id": block.block_id,
            "reader_seed": block.reader_seed,
            "prior_stratum": block.prior_stratum,
            "prior_top_rule": block.prior_top_rule,
            "execution_order_index": block.arm_order.index(arm) + 1,
            "trajectory_id": f"trajectory_{block.block_id}_{arm}",
            "scientific_binding_id": binding,
        }
        for block in blocks
        for arm in STAGE6_ARMS
    ]
    monkeypatch.setattr(diagnostic, "build_formal_schedule", lambda: blocks)
    monkeypatch.setattr(diagnostic, "validate_trajectory_replay", lambda row, _block: row)
    monkeypatch.setattr(diagnostic, "validate_primary_pair", lambda _online, _blocked: None)
    monkeypatch.setattr(
        diagnostic,
        "_validated_valid_score",
        lambda _score: {"identity": {"scientific_binding_id": binding}},
    )

    def metrics(_row, _block):
        return {
            level_id: {
                "counts": Counter(
                    {
                        "decision_count": 1,
                        "no_op_action_count": int(level_id == "diagnostic"),
                        "self_loop_action_count": int(level_id == "diagnostic"),
                    }
                ),
                "margins": list(margins),
            }
            for level_id in diagnostic.LEVEL_IDS
        }

    monkeypatch.setattr(diagnostic, "_trajectory_metrics", metrics)
    return rows


def test_complete_panel_builds_exact_bounded_schema(monkeypatch) -> None:
    rows = _fake_panel(monkeypatch)
    score = {"result_state": diagnostic.SOURCE_RESULT_STATE}
    result = diagnostic.build_stage6_bounded_diagnostic(rows, source_score=score)
    assert result["source_score_sha256"] == canonical_sha256(score)
    assert result["diagnostic_only"] is True
    assert result["used_for_selection"] is False
    assert len(result["cells"]) == 12
    for cell in result["cells"]:
        assert cell["trajectory_rows"] == 384
        assert cell["decision_count"] == 384
        assert cell["v2_margin_mean"] == pytest.approx(1.5)


def test_cell_without_any_valid_margin_fails_closed(monkeypatch) -> None:
    rows = _fake_panel(monkeypatch, margins=())
    with pytest.raises(ContractError, match="no valid V2 margin"):
        diagnostic.build_stage6_bounded_diagnostic(
            rows, source_score={"result_state": diagnostic.SOURCE_RESULT_STATE}
        )


def test_wrong_stage6_result_state_is_rejected(monkeypatch) -> None:
    rows = _fake_panel(monkeypatch)
    with pytest.raises(ContractError, match="failure state"):
        diagnostic.build_stage6_bounded_diagnostic(
            rows, source_score={"result_state": "VALID_INCONCLUSIVE"}
        )


def test_score_file_digest_is_byte_exact(monkeypatch, tmp_path) -> None:
    rows = _fake_panel(monkeypatch)
    score_path = tmp_path / "stage6-score.json"
    score_path.write_text(
        json.dumps({"result_state": diagnostic.SOURCE_RESULT_STATE}, indent=2) + "\n",
        encoding="utf-8",
    )
    score = read_json(score_path)
    result = diagnostic.build_stage6_bounded_diagnostic(
        rows,
        source_score=score,
        source_score_sha256=file_sha256(score_path),
        source_score_path=score_path,
    )
    assert result["source_score_sha256"] == file_sha256(score_path)
    with pytest.raises(ContractError, match="does not match"):
        diagnostic.build_stage6_bounded_diagnostic(
            rows,
            source_score=score,
            source_score_sha256="b" * 64,
            source_score_path=score_path,
        )


def test_stage6_diagnostic_cli_passes_exact_score_file_digest(monkeypatch, tmp_path) -> None:
    trajectories_path = tmp_path / "trajectories.jsonl"
    trajectories_path.write_text("{}\n", encoding="utf-8")
    score_path = tmp_path / "score.json"
    score_path.write_text(
        json.dumps({"result_state": diagnostic.SOURCE_RESULT_STATE}, indent=4) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "diagnostic.json"
    captured = {}

    def build(rows, **kwargs):
        captured["rows"] = rows
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(cli, "build_stage6_bounded_diagnostic", build)
    value = cli._cmd_stage6_diagnostic(
        argparse.Namespace(
            trajectories=str(trajectories_path),
            source_score=str(score_path),
            output=str(output),
        )
    )
    assert value == {"ok": True}
    assert captured["source_score_sha256"] == file_sha256(score_path)
    assert captured["source_score_path"] == str(score_path)
    assert read_json(output) == {"ok": True}
