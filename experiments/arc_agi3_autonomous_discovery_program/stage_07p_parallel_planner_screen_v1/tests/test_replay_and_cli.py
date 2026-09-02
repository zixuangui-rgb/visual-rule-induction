from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

import numpy as np
import pytest
from conftest import digest

from switchdoor_stage7p.cli import _sequence, _write, main
from switchdoor_stage7p.config import PROTOCOL_ID, scientific_config_sha256
from switchdoor_stage7p.contracts import ContractError, canonical_sha256
from switchdoor_stage7p.design import build_selection_roster
from switchdoor_stage7p.planner import ModelOutputError
from switchdoor_stage7p.population import (
    EXCLUSION_SCHEMA,
    build_root_manifest,
    build_snapshot_manifest,
)
from switchdoor_stage7p.replay import replay_trace
from switchdoor_stage7p.runner import (
    EpisodeRunner,
    LoadedStackIdentity,
    OfflineScreenRunner,
    RuntimeLatent,
    RuntimeNode,
)


def selection_union(model_manifest_sha256: str) -> dict[str, Any]:
    result = {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": "selection",
        "model_manifest_sha256": model_manifest_sha256,
        "source_digests": {
            "stage7b_exclusion_union": digest("replay-upstream-exclusion"),
            "stage7b_root_manifest": digest("replay-upstream-roots"),
        },
        "l2_canonical_orbit_ids": sorted(digest(f"replay-l2-{index}") for index in range(217)),
        "l3_canonical_orbit_ids": sorted(digest(f"replay-l3-{index}") for index in range(868)),
    }
    result["exclusion_union_sha256"] = canonical_sha256(result)
    return result


def bind_shortlist_to_roots(
    shortlist_lock: dict[str, Any], root_manifest: dict[str, Any]
) -> dict[str, Any]:
    result = deepcopy(shortlist_lock)
    result["selection_root_manifest_sha256"] = root_manifest["root_manifest_sha256"]
    result.pop("shortlist_lock_sha256")
    result["shortlist_lock_sha256"] = canonical_sha256(result)
    return result


class FakeStack:
    def __init__(self, family: dict[str, Any], source_revision: str):
        self.family = family
        self.identity = LoadedStackIdentity(
            source_revision=source_revision,
            encoder_checkpoint_sha256=family["vjepa_encoder_checkpoint_sha256"],
            p0_model_state_sha256=family["p0_model_state_sha256"],
            predictor_residual_scale=family["predictor_residual_scale"],
            vcost_model_state_sha256_by_slot=family["vcost_model_state_sha256_by_slot"],
            eval_mode=True,
            gradients_disabled=True,
        )

    def encode_rgb(self, rgb: bytes) -> RuntimeLatent:
        values = np.frombuffer(hashlib.sha256(rgb).digest(), dtype=np.uint8).astype(np.float32)
        return RuntimeLatent(values, values)

    def evaluate_prefix(
        self, current_real_latent: RuntimeLatent, sequence: tuple[int, ...], typed_rule: int
    ) -> RuntimeNode:
        values = current_real_latent.audit_array + float(sum(sequence) + typed_rule) * 0.001
        score = float(sequence[0]) + len(sequence) * 0.01
        return RuntimeNode(
            RuntimeLatent(values, values),
            (score, score + 0.001, score + 0.002, score + 0.003),
        )

    def readout_members(
        self, real_latent: RuntimeLatent, typed_rule: int
    ) -> tuple[float, float, float, float]:
        base = float(np.mean(real_latent.audit_array)) + typed_rule
        return (base, base + 0.001, base + 0.002, base + 0.003)


class FakeRuntime:
    def __init__(self, model_manifest: dict[str, Any]):
        self.model = model_manifest

    def load_frozen_mean4_stack(self, base_family_id: str) -> FakeStack:
        family = next(
            row for row in self.model["base_families"] if row["base_family_id"] == base_family_id
        )
        return FakeStack(family, self.model["source_revision"])


class BadEncoderStack(FakeStack):
    def encode_rgb(self, rgb: bytes) -> RuntimeLatent:
        del rgb
        raise ValueError("malformed encoder tensor")


class BadEncoderRuntime(FakeRuntime):
    def load_frozen_mean4_stack(self, base_family_id: str) -> BadEncoderStack:
        family = next(
            row for row in self.model["base_families"] if row["base_family_id"] == base_family_id
        )
        return BadEncoderStack(family, self.model["source_revision"])


class PartialPlannerFailureStack(FakeStack):
    def evaluate_prefix(
        self, current_real_latent: RuntimeLatent, sequence: tuple[int, ...], typed_rule: int
    ) -> RuntimeNode:
        if sequence != (0,):
            raise ModelOutputError("deliberate failure after one finite planner node")
        return super().evaluate_prefix(current_real_latent, sequence, typed_rule)


class PartialPlannerFailureRuntime(FakeRuntime):
    def load_frozen_mean4_stack(self, base_family_id: str) -> PartialPlannerFailureStack:
        family = next(
            row for row in self.model["base_families"] if row["base_family_id"] == base_family_id
        )
        return PartialPlannerFailureStack(family, self.model["source_revision"])


def test_core_runner_receipt_replays_and_hand_forgery_is_rejected(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    exclusion = selection_union(model_manifest["model_manifest_sha256"])
    roots = build_root_manifest(exclusion_union=exclusion, phase="selection")
    shortlist_lock = bind_shortlist_to_roots(shortlist_lock, roots)
    roster = build_selection_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
    )
    row = next(item for item in roster["rows"] if item["method_id"] == "legacy_d2_mean4")
    runner = EpisodeRunner(
        roster=roster,
        root_manifest=roots,
        exclusion_union=exclusion,
        model_manifest=model_manifest,
        runtime=FakeRuntime(model_manifest),
        phase="selection",
        shortlist_lock=shortlist_lock,
    )
    trace = runner.run_row(row["row_id"])
    outcome = replay_trace(
        trace,
        roster=roster,
        root_manifest=roots,
        exclusion_union=exclusion,
        model_manifest=model_manifest,
        phase="selection",
        shortlist_lock=shortlist_lock,
    )
    assert outcome["row_id"] == row["row_id"]
    assert outcome["predictor_node_count"] > 0
    first = trace["levels"][0]["decisions"][0]["planner_receipt"]
    assert first["native_selected_action"] == first["ranked_actions"][0]
    assert first["guard"] is not None
    assert first["node_values_sha256"] == canonical_sha256(first["node_values"])

    forged = {**trace, "levels": [dict(level) for level in trace["levels"]]}
    forged_level = {**forged["levels"][0]}
    forged_decisions = [dict(item) for item in forged_level["decisions"]]
    forged_receipt = {**forged_decisions[0]["planner_receipt"], "node_values": []}
    forged_receipt["node_values_sha256"] = canonical_sha256([])
    forged_receipt["logical_node_count"] = 0
    forged_decisions[0] = {**forged_decisions[0], "planner_receipt": forged_receipt}
    forged_level["decisions"] = forged_decisions
    forged["levels"][0] = forged_level
    with pytest.raises(ContractError):
        replay_trace(
            forged,
            roster=roster,
            root_manifest=roots,
            exclusion_union=exclusion,
            model_manifest=model_manifest,
            phase="selection",
            shortlist_lock=shortlist_lock,
        )


def test_offline_screen_core_hides_labels_and_runs_all_registered_methods(
    model_manifest: dict[str, Any],
) -> None:
    exclusion = selection_union(model_manifest["model_manifest_sha256"])
    roots = build_root_manifest(exclusion_union=exclusion, phase="selection")
    snapshots = build_snapshot_manifest(
        root_manifest=roots,
        selection_exclusion_union=exclusion,
    )
    runner = OfflineScreenRunner(
        snapshot_manifest=snapshots,
        root_manifest=roots,
        selection_exclusion_union=exclusion,
        model_manifest=model_manifest,
        runtime=FakeRuntime(model_manifest),
    )
    batch = runner.run_snapshot_batch(snapshots["snapshots"][0]["snapshot_id"])
    rows = list(batch.screen_rows)
    assert len(rows) == 15
    assert len({row["method_id"] for row in rows}) == 9
    assert all(
        row["model_manifest_sha256"] == model_manifest["model_manifest_sha256"] for row in rows
    )
    receipt = batch.screen_receipt
    assert receipt["node_registry"]
    assert receipt["current_real_latent_sha256"]
    assert receipt["encoder_model_output_failure"] is False
    assert receipt["node_registry_sha256"] == canonical_sha256(receipt["node_registry"])
    assert "exact_action_costs" not in receipt
    assert "world_state" not in receipt


def test_offline_encoder_failure_preserves_every_registered_row(
    model_manifest: dict[str, Any],
) -> None:
    exclusion = selection_union(model_manifest["model_manifest_sha256"])
    roots = build_root_manifest(exclusion_union=exclusion, phase="selection")
    snapshots = build_snapshot_manifest(
        root_manifest=roots,
        selection_exclusion_union=exclusion,
    )
    runner = OfflineScreenRunner(
        snapshot_manifest=snapshots,
        root_manifest=roots,
        selection_exclusion_union=exclusion,
        model_manifest=model_manifest,
        runtime=BadEncoderRuntime(model_manifest),
    )
    batch = runner.run_snapshot_batch(snapshots["snapshots"][0]["snapshot_id"])
    rows = list(batch.screen_rows)
    assert len(rows) == 15
    assert all(row["selected_action"] == 0 for row in rows)
    assert all(row["logical_node_count"] == 0 for row in rows)
    assert all(row["model_output_failure"] for row in rows)
    assert batch.screen_receipt["encoder_model_output_failure"] is True
    assert batch.screen_receipt["current_real_latent_sha256"] is None
    assert batch.screen_receipt["node_registry"] == []


def test_offline_screen_rejects_model_manifest_not_bound_by_roots(
    model_manifest: dict[str, Any],
) -> None:
    exclusion = selection_union(model_manifest["model_manifest_sha256"])
    roots = build_root_manifest(exclusion_union=exclusion, phase="selection")
    snapshots = build_snapshot_manifest(
        root_manifest=roots,
        selection_exclusion_union=exclusion,
    )
    foreign_model = deepcopy(model_manifest)
    foreign_model["source_revision"] = "foreign-valid-revision"
    foreign_model.pop("model_manifest_sha256")
    foreign_model["model_manifest_sha256"] = canonical_sha256(foreign_model)
    with pytest.raises(ContractError, match="do not cross-bind"):
        OfflineScreenRunner(
            snapshot_manifest=snapshots,
            root_manifest=roots,
            selection_exclusion_union=exclusion,
            model_manifest=foreign_model,
            runtime=FakeRuntime(foreign_model),
        )


def test_partial_planner_failure_replays_cost_and_available_real_feedback(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    exclusion = selection_union(model_manifest["model_manifest_sha256"])
    roots = build_root_manifest(exclusion_union=exclusion, phase="selection")
    shortlist_lock = bind_shortlist_to_roots(shortlist_lock, roots)
    roster = build_selection_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
    )
    row = next(item for item in roster["rows"] if item["method_id"] == "aspiration_history_h3")
    runner = EpisodeRunner(
        roster=roster,
        root_manifest=roots,
        exclusion_union=exclusion,
        model_manifest=model_manifest,
        runtime=PartialPlannerFailureRuntime(model_manifest),
        phase="selection",
        shortlist_lock=shortlist_lock,
    )
    trace = runner.run_row(row["row_id"])
    receipt = trace["levels"][0]["decisions"][0]["planner_receipt"]
    assert receipt["model_output_failure"] is True
    assert receipt["logical_node_count"] == len(receipt["node_values"]) == 1
    assert receipt["feedback_readout_node_count"] == 1
    assert receipt["real_next_latent_sha256"] is not None
    assert receipt["feedback"]["state_updated"] is True
    outcome = replay_trace(
        trace,
        roster=roster,
        root_manifest=roots,
        exclusion_union=exclusion,
        model_manifest=model_manifest,
        phase="selection",
        shortlist_lock=shortlist_lock,
    )
    assert outcome["model_output_failure_count"] > 0
    assert outcome["predictor_node_count"] > 0

    online_row = next(
        item for item in roster["rows"] if item["method_id"] == "online_error_gate_h1_h3"
    )
    online_trace = runner.run_row(online_row["row_id"])
    online_receipt = online_trace["levels"][0]["decisions"][0]["planner_receipt"]
    assert online_receipt["model_output_failure"] is True
    assert online_receipt["node_values"][0]["sequence"] == [0]
    assert online_receipt["feedback"]["state_updated"] is True
    replay_trace(
        online_trace,
        roster=roster,
        root_manifest=roots,
        exclusion_union=exclusion,
        model_manifest=model_manifest,
        phase="selection",
        shortlist_lock=shortlist_lock,
    )
    no_one_step = deepcopy(online_trace)
    no_one_step_receipt = no_one_step["levels"][0]["decisions"][0]["planner_receipt"]
    no_one_step_receipt["node_values"] = []
    no_one_step_receipt["node_values_sha256"] = canonical_sha256([])
    no_one_step_receipt["logical_node_count"] = 0
    no_one_step_receipt["query_trace_sha256"] = canonical_sha256([])
    with pytest.raises(ContractError, match="feedback semantics"):
        replay_trace(
            no_one_step,
            roster=roster,
            root_manifest=roots,
            exclusion_union=exclusion,
            model_manifest=model_manifest,
            phase="selection",
            shortlist_lock=shortlist_lock,
        )

    forged = deepcopy(trace)
    forged_receipt = forged["levels"][0]["decisions"][0]["planner_receipt"]
    forged_receipt["node_values"].append(
        {
            "sequence": [4],
            "latent_sha256": digest("forged-failure-node"),
            "member_costs": [0.0, 0.0, 0.0, 0.0],
        }
    )
    forged_receipt["logical_node_count"] = 2
    forged_receipt["node_values_sha256"] = canonical_sha256(forged_receipt["node_values"])
    forged_receipt["query_trace_sha256"] = canonical_sha256(
        [node["sequence"] for node in forged_receipt["node_values"]]
    )
    with pytest.raises(ContractError):
        replay_trace(
            forged,
            roster=roster,
            root_manifest=roots,
            exclusion_union=exclusion,
            model_manifest=model_manifest,
            phase="selection",
            shortlist_lock=shortlist_lock,
        )

    oversized_reason = deepcopy(trace)
    oversized_reason["levels"][0]["decisions"][0]["planner_receipt"]["failure_reason"] = "x" * 241
    with pytest.raises(ContractError):
        replay_trace(
            oversized_reason,
            roster=roster,
            root_manifest=roots,
            exclusion_union=exclusion,
            model_manifest=model_manifest,
            phase="selection",
            shortlist_lock=shortlist_lock,
        )


def test_online_state_is_real_feedback_only_and_resets_per_level(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    exclusion = selection_union(model_manifest["model_manifest_sha256"])
    roots = build_root_manifest(exclusion_union=exclusion, phase="selection")
    shortlist_lock = bind_shortlist_to_roots(shortlist_lock, roots)
    roster = build_selection_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
    )
    runner = EpisodeRunner(
        roster=roster,
        root_manifest=roots,
        exclusion_union=exclusion,
        model_manifest=model_manifest,
        runtime=FakeRuntime(model_manifest),
        phase="selection",
        shortlist_lock=shortlist_lock,
    )
    for method_id, expected_kind in (
        ("online_error_gate_h1_h3", "online_error_gate_h1_h3"),
        ("aspiration_history_h3", "aspiration_history_h3"),
    ):
        row = next(item for item in roster["rows"] if item["method_id"] == method_id)
        trace = runner.run_row(row["row_id"])
        for level in trace["levels"]:
            first = level["decisions"][0]["planner_receipt"]
            assert first["method_state_before"]["kind"] == expected_kind
            count_field = (
                "real_transition_error_count"
                if method_id == "online_error_gate_h1_h3"
                else "transition_count"
            )
            assert first["method_state_before"][count_field] == 0
        replay_trace(
            trace,
            roster=roster,
            root_manifest=roots,
            exclusion_union=exclusion,
            model_manifest=model_manifest,
            phase="selection",
            shortlist_lock=shortlist_lock,
        )


def test_replay_binds_real_latent_chain_and_feedback_updates(
    model_manifest: dict[str, Any], shortlist_lock: dict[str, Any]
) -> None:
    exclusion = selection_union(model_manifest["model_manifest_sha256"])
    roots = build_root_manifest(exclusion_union=exclusion, phase="selection")
    shortlist_lock = bind_shortlist_to_roots(shortlist_lock, roots)
    roster = build_selection_roster(
        root_manifest=roots,
        model_manifest=model_manifest,
        shortlist_lock=shortlist_lock,
    )
    runner = EpisodeRunner(
        roster=roster,
        root_manifest=roots,
        exclusion_union=exclusion,
        model_manifest=model_manifest,
        runtime=FakeRuntime(model_manifest),
        phase="selection",
        shortlist_lock=shortlist_lock,
    )
    row = next(item for item in roster["rows"] if item["method_id"] == "aspiration_history_h3")
    trace = runner.run_row(row["row_id"])
    assert len(trace["levels"][0]["decisions"]) >= 2

    broken_chain = deepcopy(trace)
    broken_chain["levels"][0]["decisions"][1]["planner_receipt"]["current_real_latent_sha256"] = (
        digest("not-the-previous-real-next")
    )
    with pytest.raises(ContractError, match="does not chain"):
        replay_trace(
            broken_chain,
            roster=roster,
            root_manifest=roots,
            exclusion_union=exclusion,
            model_manifest=model_manifest,
            phase="selection",
            shortlist_lock=shortlist_lock,
        )

    missing_real_feedback_latent = deepcopy(trace)
    last = missing_real_feedback_latent["levels"][0]["decisions"][-1]["planner_receipt"]
    assert last["feedback"]["state_updated"] is True
    last["real_next_latent_sha256"] = None
    with pytest.raises(ContractError, match="feedback semantics"):
        replay_trace(
            missing_real_feedback_latent,
            roster=roster,
            root_manifest=roots,
            exclusion_union=exclusion,
            model_manifest=model_manifest,
            phase="selection",
            shortlist_lock=shortlist_lock,
        )


def test_cli_strict_array_writer_reader_and_model_free_smoke(tmp_path: Any, capsys: Any) -> None:
    path = tmp_path / "rows.json"
    path.write_text(json.dumps([{"row": 1}]), encoding="utf-8")
    assert _sequence(str(path)) == [{"row": 1}]
    path.write_text("[NaN]", encoding="utf-8")
    with pytest.raises(ContractError):
        _sequence(str(path))
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('[{"row": 1, "row": 2}]', encoding="utf-8")
    with pytest.raises(ContractError):
        _sequence(str(duplicate))
    output = tmp_path / "output.json"
    _write(str(output), [{"ok": True}])
    assert _sequence(str(output)) == [{"ok": True}]
    with pytest.raises(ContractError):
        _write(str(output), [{"overwrite": True}])
    assert main(["audit-config"]) == 0
    assert "scientific_config_sha256" in capsys.readouterr().out
    assert main(["smoke"]) == 0
    assert '"smoke": "ok"' in capsys.readouterr().out


def test_cli_formal_validation_requires_context_artifacts(tmp_path: Any) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="roster validation requires --phase"):
        main(["validate", "--kind", "roster", "--path", str(empty)])
    with pytest.raises(SystemExit, match="capsule validation requires --score"):
        main(["validate", "--kind", "capsule", "--path", str(empty)])
    with pytest.raises(SystemExit, match="confirmation root validation requires"):
        main(
            [
                "validate",
                "--kind",
                "roots",
                "--phase",
                "confirmation",
                "--path",
                str(empty),
                "--exclusion-union",
                str(empty),
            ]
        )
