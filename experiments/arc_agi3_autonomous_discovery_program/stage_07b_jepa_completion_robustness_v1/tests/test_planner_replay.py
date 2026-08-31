from __future__ import annotations

import copy
import hashlib
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from switchdoor_stage4.model import state_dict_sha256
from switchdoor_stage7.controller import RealHistoryGuard, RealTransition
from switchdoor_stage7.model import build_pcont, build_vcost
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb
from switchdoor_three_level.solver import shortest_plan

import switchdoor_stage7b.replay as replay_module
from switchdoor_stage7b.contracts import ContractError, InfrastructureError, file_sha256
from switchdoor_stage7b.locking import expected_model_stack_sha256
from switchdoor_stage7b.planner import encoder_output_failure_result, plan_action
from switchdoor_stage7b.replay import (
    EncoderOutputError,
    LoadedEncoder,
    LoadedModelStack,
    replay_episode_trace,
    validate_planner_receipt,
)


class DummyPredictor(torch.nn.Module):
    def predict_next(
        self,
        current: torch.Tensor,
        actions: torch.Tensor,
        rules: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        del residual_scale
        values = current[:, 0, 0]
        first = values < 10
        output = torch.where(first, 10 + actions.float(), 100 + (values - 10) * 10 + actions)
        return output[:, None, None] + rules.float()[:, None, None] * 1000


class BrokenPredictor(torch.nn.Module):
    def predict_next(self, *_args: Any) -> torch.Tensor:
        raise RuntimeError("adapter shape bug")


class LookupReadout(torch.nn.Module):
    def __init__(self, offset: float = 0.0, *, nonfinite: bool = False) -> None:
        super().__init__()
        self.offset = offset
        self.nonfinite = nonfinite

    def forward(self, latents: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
        del rules
        values = latents[:, 0, 0] + self.offset
        if self.nonfinite:
            values = values.clone()
            values[0] = float("nan")
        return values


class MalformedReadout(torch.nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.kind = kind

    def forward(self, latents: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
        del rules
        values = latents[:, 0, 0]
        if self.kind == "extra_axis":
            return values[:, None]
        if self.kind == "integer":
            return values.to(torch.int64)
        raise AssertionError("unknown malformed readout kind")


class FactoryFlagEncoder(torch.nn.Module):
    def __init__(self, **factory_kwargs: Any) -> None:
        super().__init__()
        self.factory_kwargs = dict(factory_kwargs)
        self.projection = torch.nn.Linear(2, 2)


def _modules(offsets: tuple[float, ...]) -> tuple[DummyPredictor, list[LookupReadout]]:
    predictor = DummyPredictor().eval()
    readouts = [LookupReadout(offset).eval() for offset in offsets]
    return predictor, readouts


def _plan(
    *,
    offsets: tuple[float, ...],
    horizon: str,
    aggregation: str,
    rgb: str = "a" * 64,
    guard: RealHistoryGuard | None = None,
    nonfinite_index: int | None = None,
) -> Any:
    predictor, readouts = _modules(offsets)
    if nonfinite_index is not None:
        readouts[nonfinite_index].nonfinite = True
    return plan_action(
        predictor=predictor,
        readouts=readouts,
        current_vjepa_latent=torch.zeros(1, 1, 1),
        typed_rule=0,
        residual_scale=1.0,
        model_stack_sha256="1" * 64,
        encoder_checkpoint_sha256="2" * 64,
        base_family_id="c0",
        head_or_ensemble_id="s0" if aggregation == "single" else "mean4",
        planning_horizon=horizon,  # type: ignore[arg-type]
        readout_aggregation=aggregation,  # type: ignore[arg-type]
        guard=guard or RealHistoryGuard(),
        level_id="L2",
        current_rgb_sha256=rgb,
    )


def test_mean4_depth2_enumeration_and_replay() -> None:
    result = _plan(
        offsets=(0.0, 2.0, 4.0, 6.0),
        horizon="depth_le_2",
        aggregation="mean4",
    )
    receipt = validate_planner_receipt(result.receipt)
    assert receipt["predictor_node_count"] == 30
    assert receipt["readout_node_count"] == 120
    assert len(receipt["node_aggregate_costs"]) == 30
    assert receipt["node_aggregate_costs"]["0"] == pytest.approx(13.0)
    assert receipt["selected_sequence"] == [0]


def test_ensemble_member_nonfinite_uses_fixed_fallback() -> None:
    result = _plan(
        offsets=(0.0, 0.0, 0.0, 0.0),
        horizon="depth_le_2",
        aggregation="mean4",
        nonfinite_index=2,
    )
    assert result.selected_action == 0
    assert result.model_output_failure
    validate_planner_receipt(result.receipt)


@pytest.mark.parametrize("kind", ["extra_axis", "integer"])
def test_malformed_vcost_shape_or_dtype_uses_fixed_fallback(kind: str) -> None:
    predictor = DummyPredictor().eval()
    result = plan_action(
        predictor=predictor,
        readouts=[MalformedReadout(kind).eval()],
        current_vjepa_latent=torch.zeros(1, 1, 1),
        typed_rule=0,
        residual_scale=1.0,
        model_stack_sha256="1" * 64,
        encoder_checkpoint_sha256="2" * 64,
        base_family_id="c0",
        head_or_ensemble_id="s0",
        planning_horizon="h1",
        readout_aggregation="single",
        guard=RealHistoryGuard(),
        level_id="L2",
        current_rgb_sha256="a" * 64,
    )
    assert result.selected_action == 0
    assert result.model_output_failure
    assert result.receipt["model_output_failure_stage"] == "predictor_or_readout"


def test_encoder_nonfinite_uses_typed_fixed_fallback_receipt() -> None:
    result = encoder_output_failure_result(
        planning_horizon="depth_le_2",
        readout_aggregation="mean4",
        readout_head_count=4,
        typed_rule=1,
        current_rgb_sha256="a" * 64,
        model_stack_sha256="b" * 64,
        encoder_checkpoint_sha256="c" * 64,
        base_family_id="c2",
        head_or_ensemble_id="mean4",
        predictor_residual_scale=1.25,
    )
    receipt = validate_planner_receipt(result.receipt)
    assert result.selected_action == 0
    assert receipt["current_real_latent_sha256"] is None
    assert receipt["model_output_failure_stage"] == "encoder"


def test_infrastructure_runtime_error_is_not_counted_as_model_failure() -> None:
    with pytest.raises(InfrastructureError, match="execution failed"):
        plan_action(
            predictor=BrokenPredictor().eval(),
            readouts=[LookupReadout().eval()],
            current_vjepa_latent=torch.zeros(1, 1, 1),
            typed_rule=0,
            residual_scale=1.0,
            model_stack_sha256="1" * 64,
            encoder_checkpoint_sha256="2" * 64,
            base_family_id="c0",
            head_or_ensemble_id="s0",
            planning_horizon="h1",
            readout_aggregation="single",
            guard=RealHistoryGuard(),
            level_id="L2",
            current_rgb_sha256="a" * 64,
        )


def test_planner_forces_frozen_modules_into_eval_mode() -> None:
    predictor = DummyPredictor()
    readout = LookupReadout()
    assert predictor.training and readout.training
    result = plan_action(
        predictor=predictor,
        readouts=[readout],
        current_vjepa_latent=torch.zeros(1, 1, 1),
        typed_rule=0,
        residual_scale=1.0,
        model_stack_sha256="1" * 64,
        encoder_checkpoint_sha256="2" * 64,
        base_family_id="c0",
        head_or_ensemble_id="s0",
        planning_horizon="h1",
        readout_aggregation="single",
        guard=RealHistoryGuard(),
        level_id="L2",
        current_rgb_sha256="a" * 64,
    )
    assert not predictor.training
    assert not readout.training
    assert result.receipt["inference_eval_mode"] is True


def test_guard_masks_first_action_but_does_not_prune_imagined_nodes() -> None:
    guard = RealHistoryGuard()
    rgb = "a" * 64
    guard.record(RealTransition("L2", rgb, 0, rgb))
    result = _plan(
        offsets=(0.0,),
        horizon="depth_le_2",
        aggregation="single",
        rgb=rgb,
        guard=guard,
    )
    assert result.selected_action == 1
    assert result.receipt["predictor_node_count"] == 30
    assert len(result.receipt["node_aggregate_costs"]) == 30
    assert result.receipt["guard"]["self_loop_masked_actions"] == [0]


def test_receipt_rejects_mean_after_min_tampering() -> None:
    result = _plan(offsets=(0.0, 2.0, 4.0, 6.0), horizon="h1", aggregation="mean4")
    altered = copy.deepcopy(result.receipt)
    altered["node_aggregate_costs"]["0"] += 1
    with pytest.raises(ContractError, match="arithmetic mean"):
        validate_planner_receipt(altered)


class ScriptedPredictor(torch.nn.Module):
    def predict_next(
        self,
        current: torch.Tensor,
        actions: torch.Tensor,
        rules: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        del rules, residual_scale
        desired = current[:, 0, 0]
        return torch.abs(actions.float() - desired)[:, None, None]


class ScriptedReadout(torch.nn.Module):
    def forward(self, latents: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
        del rules
        return latents[:, 0, 0]


class DummyRuntime:
    def __init__(
        self,
        *,
        action_by_rgb_sha256: dict[str, int],
    ) -> None:
        self.action_by_rgb_sha256 = action_by_rgb_sha256
        self.encoded_rgb_payloads: list[bytes] = []
        self.encoder = LoadedEncoder(
            module=torch.nn.Linear(1, 1).eval(),
            checkpoint_path="unused-by-scripted-test.pt",
            source_root="unused-by-scripted-test",
        )
        self.predictor = ScriptedPredictor().eval()
        self.readout = ScriptedReadout().eval()

    def scripted_encode(self, rgb: bytes) -> torch.Tensor:
        assert isinstance(rgb, bytes)
        self.encoded_rgb_payloads.append(rgb)
        desired = self.action_by_rgb_sha256[hashlib.sha256(rgb).hexdigest()]
        return torch.tensor([[[float(desired)]]])

    def load_model_stack(self, _base: str, _head: str, _aggregation: str) -> LoadedModelStack:
        return LoadedModelStack(
            encoder=self.encoder,
            predictor=self.predictor,
            readouts=[self.readout],
        )


def _patch_scripted_runtime(monkeypatch: pytest.MonkeyPatch, runtime: DummyRuntime) -> None:
    def canonical(stack: LoadedModelStack, **_kwargs: Any) -> Any:
        return replay_module._CanonicalModelStack(
            stack=stack,
            encoder_architecture_sha256="a" * 64,
            predictor_architecture_sha256="b" * 64,
            readout_architecture_sha256=tuple("c" * 64 for _ in stack.readouts),
        )

    monkeypatch.setattr(replay_module, "_validate_loaded_model_stack", canonical)
    monkeypatch.setattr(replay_module, "_validate_canonical_model_stack", lambda *_a, **_k: None)
    monkeypatch.setattr(
        replay_module,
        "_encode_loaded_vjepa",
        lambda _encoder, rgb: runtime.scripted_encode(rgb),
    )


def _single_trace(
    model_lock: dict[str, Any],
    root_manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], DummyRuntime]:
    family = model_lock["base_families"][0]
    stack_sha = expected_model_stack_sha256(model_lock, "c0", "s0", "single")
    root = root_manifest["roots"][0]
    row = {
        "row_id": "row0",
        "root_id": root["root_id"],
        "mapping": "same_color",
        "base_family_id": "c0",
        "arm_id": "single_h1_true",
        "head_or_ensemble_id": "s0",
        "readout_aggregation": "single",
        "planning_horizon": "h1",
        "typed_rule_condition": "true",
        "ensemble_head_slots": ["s0"],
        "execution_stack_sha256": stack_sha,
    }
    levels = []
    action_by_rgb_sha256: dict[str, int] = {}
    render_config = load_environment_config()["render"]
    physical_rule = Rule(SwitchMapping.SAME_COLOR)
    for level_id in ("L2", "L3"):
        spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
        oracle_actions = shortest_plan(spec, physical_rule)
        assert oracle_actions
        current = initial_state(spec)
        guard = RealHistoryGuard()
        initial_rgb = render_rgb(spec, current, render_config)
        initial_sha = hashlib.sha256(initial_rgb).hexdigest()
        decisions = []
        for oracle_action in oracle_actions:
            before_rgb = render_rgb(spec, current, render_config)
            before_sha = hashlib.sha256(before_rgb).hexdigest()
            action_index = ACTIONS.index(oracle_action)
            action_by_rgb_sha256[before_sha] = action_index
            planned = plan_action(
                predictor=ScriptedPredictor().eval(),
                readouts=[ScriptedReadout().eval()],
                current_vjepa_latent=torch.tensor([[[float(action_index)]]]),
                typed_rule=0,
                residual_scale=family["predictor_residual_scale"],
                model_stack_sha256=stack_sha,
                encoder_checkpoint_sha256=family["vjepa_encoder_checkpoint_sha256"],
                base_family_id="c0",
                head_or_ensemble_id="s0",
                planning_horizon="h1",
                readout_aggregation="single",
                guard=guard,
                level_id=level_id,
                current_rgb_sha256=before_sha,
            )
            assert planned.selected_action == action_index
            successor = step(spec, current, oracle_action, physical_rule)
            after_sha = hashlib.sha256(render_rgb(spec, successor, render_config)).hexdigest()
            decisions.append(
                {
                    "before_rgb_sha256": before_sha,
                    "executed_action": action_index,
                    "after_rgb_sha256": after_sha,
                    "terminated": successor.terminated,
                    "planner_receipt": planned.receipt,
                }
            )
            guard.record(RealTransition(level_id, before_sha, action_index, after_sha))
            current = successor
        assert current.terminated
        levels.append(
            {
                "level_id": level_id,
                "initial_rgb_sha256": initial_sha,
                "decisions": decisions,
            }
        )
    trace = {
        "schema": "switchdoor-stage7b-raw-episode-trace-v1",
        "protocol_id": "switchdoor-stage7b-jepa-completion-robustness-v1",
        **row,
        "model_roster_lock_sha256": model_lock["model_roster_lock_sha256"],
        "encoder_checkpoint_sha256": family["vjepa_encoder_checkpoint_sha256"],
        "predictor_residual_scale": family["predictor_residual_scale"],
        "wall_time_seconds": 0.1,
        "levels": levels,
    }
    runtime = DummyRuntime(
        action_by_rgb_sha256=action_by_rgb_sha256,
    )
    return trace, row, root, runtime


def test_exact_raw_action_replay_reruns_locked_models_and_reencodes(
    model_lock: dict[str, Any],
    root_manifest: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace, row, root, runtime = _single_trace(model_lock, root_manifest)
    _patch_scripted_runtime(monkeypatch, runtime)
    result = replay_episode_trace(
        trace,
        expected_row=row,
        expected_root=root,
        model_roster_lock=model_lock,
        runtime=runtime,
    )
    assert result["full_two_level_completion"]
    expected_cost = sum(len(level["decisions"]) for level in trace["levels"])
    assert result["episode_penalized_primitive_action_cost"] == expected_cost
    assert result["completed_levels"] == 2
    assert len(runtime.encoded_rgb_payloads) == expected_cost
    resolution = load_environment_config()["render"]["resolution"]
    assert all(len(rgb) == resolution * resolution * 3 for rgb in runtime.encoded_rgb_payloads)


def test_exact_replay_rejects_non_boolean_termination(
    model_lock: dict[str, Any],
    root_manifest: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace, row, root, runtime = _single_trace(model_lock, root_manifest)
    _patch_scripted_runtime(monkeypatch, runtime)
    trace["levels"][0]["decisions"][0]["terminated"] = 1
    with pytest.raises(ContractError, match="termination flag must be boolean"):
        replay_episode_trace(
            trace,
            expected_row=row,
            expected_root=root,
            model_roster_lock=model_lock,
            runtime=runtime,
        )


def test_exact_replay_uses_manifest_board_not_adapter_environment(
    model_lock: dict[str, Any],
    root_manifest: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace, row, root, runtime = _single_trace(model_lock, root_manifest)
    _patch_scripted_runtime(monkeypatch, runtime)
    substituted = copy.deepcopy(root)
    substituted["l2_materialized_rows"] = copy.deepcopy(
        root_manifest["roots"][1]["l2_materialized_rows"]
    )
    with pytest.raises(ContractError, match="initial RGB differs"):
        replay_episode_trace(
            trace,
            expected_row=row,
            expected_root=substituted,
            model_roster_lock=model_lock,
            runtime=runtime,
        )


def test_encoder_output_failure_remains_in_fixed_episode_denominator(
    model_lock: dict[str, Any],
    root_manifest: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace, row, root, runtime = _single_trace(model_lock, root_manifest)
    family = model_lock["base_families"][0]
    stack_sha = trace["execution_stack_sha256"]
    render_config = load_environment_config()["render"]
    physical_rule = Rule(SwitchMapping.SAME_COLOR)
    levels = []
    expected_failures = 0
    for level_id in ("L2", "L3"):
        spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
        shortest = shortest_plan(spec, physical_rule)
        assert shortest
        cap = 3 * len(shortest)
        current = initial_state(spec)
        initial_rgb = render_rgb(spec, current, render_config)
        decisions = []
        for _ in range(cap):
            before_rgb = render_rgb(spec, current, render_config)
            before_sha = hashlib.sha256(before_rgb).hexdigest()
            receipt = encoder_output_failure_result(
                planning_horizon="h1",
                readout_aggregation="single",
                readout_head_count=1,
                typed_rule=0,
                current_rgb_sha256=before_sha,
                model_stack_sha256=stack_sha,
                encoder_checkpoint_sha256=family["vjepa_encoder_checkpoint_sha256"],
                base_family_id="c0",
                head_or_ensemble_id="s0",
                predictor_residual_scale=family["predictor_residual_scale"],
            )
            successor = step(spec, current, ACTIONS[0], physical_rule)
            after_sha = hashlib.sha256(render_rgb(spec, successor, render_config)).hexdigest()
            decisions.append(
                {
                    "before_rgb_sha256": before_sha,
                    "executed_action": 0,
                    "after_rgb_sha256": after_sha,
                    "terminated": successor.terminated,
                    "planner_receipt": receipt.receipt,
                }
            )
            expected_failures += 1
            current = successor
            if current.terminated:
                break
        levels.append(
            {
                "level_id": level_id,
                "initial_rgb_sha256": hashlib.sha256(initial_rgb).hexdigest(),
                "decisions": decisions,
            }
        )
    trace["levels"] = levels
    _patch_scripted_runtime(monkeypatch, runtime)

    def malformed_encoder(_encoder: LoadedEncoder, _rgb: bytes) -> torch.Tensor:
        raise EncoderOutputError("non-finite")

    monkeypatch.setattr(replay_module, "_encode_loaded_vjepa", malformed_encoder)
    result = replay_episode_trace(
        trace,
        expected_row=row,
        expected_root=root,
        model_roster_lock=model_lock,
        runtime=runtime,
    )
    assert result["decision_count"] == expected_failures
    assert result["model_output_failure_count"] == expected_failures
    assert result["fallback_action_count"] == expected_failures


def test_actual_predictor_and_readout_tensors_are_verified_not_self_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictor = build_pcont(0).eval()
    readout = build_vcost(0).eval()
    family = {
        "vjepa_encoder_checkpoint_sha256": "a" * 64,
        "p0_model_state_sha256": state_dict_sha256(predictor.state_dict()),
        "vcost_model_state_sha256_by_slot": {
            slot: state_dict_sha256(readout.state_dict()) for slot in ("s0", "s1", "s2", "s3")
        },
    }
    encoder = LoadedEncoder(torch.nn.Linear(1, 1), "unused.pt", "unused")
    monkeypatch.setattr(replay_module, "_validate_loaded_encoder", lambda *_a, **_k: "a" * 64)
    monkeypatch.setattr(
        replay_module,
        "_canonicalize_loaded_encoder",
        lambda *_a, **_k: encoder,
    )
    valid = LoadedModelStack(encoder=encoder, predictor=predictor, readouts=[readout])
    canonical = replay_module._validate_loaded_model_stack(
        valid,
        family=family,
        head_or_ensemble_id="s0",
        readout_aggregation="single",
    )
    assert canonical.stack.predictor is not predictor
    assert canonical.stack.readouts[0] is not readout
    assert canonical.stack.predictor.state.spatial.layers[0].self_attn.num_heads == 4
    canonical.stack.predictor.state.spatial.layers[0].self_attn.num_heads = 8
    with pytest.raises(ContractError, match="architecture changed during execution"):
        replay_module._validate_canonical_model_stack(
            canonical,
            family=family,
            head_or_ensemble_id="s0",
            readout_aggregation="single",
        )

    class SameStateImpostor(type(predictor)):
        pass

    impostor = copy.deepcopy(predictor)
    impostor.__class__ = SameStateImpostor
    impostor.state.spatial.layers[0].self_attn.num_heads = 8
    impostor.register_forward_hook(lambda _module, _inputs, output: output + 1.0)
    assert state_dict_sha256(impostor.state_dict()) == family["p0_model_state_sha256"]
    rebuilt = replay_module._validate_loaded_model_stack(
        LoadedModelStack(encoder, impostor, [readout]),
        family=family,
        head_or_ensemble_id="s0",
        readout_aggregation="single",
    )
    assert type(rebuilt.stack.predictor) is type(predictor)
    assert rebuilt.stack.predictor.state.spatial.layers[0].self_attn.num_heads == 4
    assert not rebuilt.stack.predictor._forward_hooks

    wrong_predictor = build_pcont(0).eval()
    with torch.no_grad():
        next(wrong_predictor.parameters()).add_(1.0)
    with pytest.raises(ContractError, match="actual loaded P0 predictor tensors differ"):
        replay_module._validate_loaded_model_stack(
            LoadedModelStack(encoder, wrong_predictor, [readout]),
            family=family,
            head_or_ensemble_id="s0",
            readout_aggregation="single",
        )

    wrong_readout = build_vcost(0).eval()
    with torch.no_grad():
        next(wrong_readout.parameters()).add_(1.0)
    with pytest.raises(ContractError, match="actual loaded V-cost readout tensors differ"):
        replay_module._validate_loaded_model_stack(
            LoadedModelStack(encoder, predictor, [wrong_readout]),
            family=family,
            head_or_ensemble_id="s0",
            readout_aggregation="single",
        )


def test_actual_encoder_tensors_are_verified_against_checkpoint(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "vjepa"
    source_file = source_root / "app" / "vjepa_2_1" / "models" / "fake.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_text("# registered test source\n", encoding="utf-8")
    module = torch.nn.Linear(3, 2).eval()
    checkpoint = tmp_path / "encoder.pt"
    torch.save({"ema_encoder": module.state_dict()}, checkpoint)
    expected = file_sha256(checkpoint)
    monkeypatch.setattr(
        replay_module,
        "load_stage4_config",
        lambda: {
            "encoder": {
                "checkpoint_key": "ema_encoder",
                "source_commit": "registered-commit",
                "source_model_tree_must_match_commit": False,
            }
        },
    )
    monkeypatch.setattr(replay_module, "_git_text", lambda *_a, **_k: "registered-commit")
    monkeypatch.setattr(replay_module.inspect, "getsourcefile", lambda _type: str(source_file))

    replay_module._validate_loaded_encoder(
        LoadedEncoder(module, checkpoint, source_root),
        expected_checkpoint_sha256=expected,
    )
    wrong_module = torch.nn.Linear(3, 2).eval()
    with torch.no_grad():
        next(wrong_module.parameters()).add_(1.0)
    with pytest.raises(ContractError, match="actual loaded V-JEPA tensors differ"):
        replay_module._validate_loaded_encoder(
            LoadedEncoder(wrong_module, checkpoint, source_root),
            expected_checkpoint_sha256=expected,
        )


def test_vjepa_runtime_factory_drift_is_replaced_by_registered_factory(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "vjepa"
    factory_source = source_root / "app" / "vjepa_2_1" / "models" / "vision_transformer.py"
    factory_source.parent.mkdir(parents=True)
    factory_source.write_text("# synthetic registered factory\n", encoding="utf-8")
    registered_kwargs = {
        "img_size": [384, 384],
        "use_rope": True,
        "use_sdpa": True,
    }
    runtime_module = FactoryFlagEncoder(
        img_size=(384, 384),
        use_rope=False,
        use_sdpa=True,
    ).eval()
    checkpoint_state = copy.deepcopy(runtime_module.state_dict())

    def factory(**kwargs: Any) -> FactoryFlagEncoder:
        return FactoryFlagEncoder(**kwargs)

    fake_import = SimpleNamespace(__file__=str(factory_source), vit_base=factory)
    monkeypatch.setattr(replay_module.importlib, "import_module", lambda _name: fake_import)
    monkeypatch.setattr(replay_module.inspect, "getsourcefile", lambda _value: str(factory_source))
    monkeypatch.setattr(replay_module, "_require_vjepa_imports_from_source", lambda _root: None)
    monkeypatch.setattr(
        replay_module,
        "load_stage4_config",
        lambda: {"encoder": {"model_factory_kwargs": registered_kwargs}},
    )
    monkeypatch.setattr(replay_module, "_validate_loaded_encoder", lambda *_a, **_k: "a" * 64)
    monkeypatch.setattr(
        replay_module,
        "_checkpoint_encoder_state",
        lambda *_a, **_k: checkpoint_state,
    )
    canonical = replay_module._canonicalize_loaded_encoder(
        LoadedEncoder(runtime_module, tmp_path / "checkpoint.pt", source_root),
        expected_checkpoint_sha256="a" * 64,
    )
    assert canonical.module is not runtime_module
    assert canonical.module.factory_kwargs == {
        "img_size": (384, 384),
        "use_rope": True,
        "use_sdpa": True,
    }
    assert state_dict_sha256(canonical.module.state_dict()) == state_dict_sha256(checkpoint_state)


def test_cached_vjepa_local_dependency_from_other_checkout_is_rejected(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = tmp_path / "other_checkout" / "src" / "utils" / "tensors.py"
    other.parent.mkdir(parents=True)
    other.write_text("# wrong checkout\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "src.utils.tensors", SimpleNamespace(__file__=str(other)))
    with pytest.raises(ContractError, match="local dependency resolved from a different checkout"):
        replay_module._require_vjepa_imports_from_source(tmp_path / "registered_checkout")


def test_cached_vjepa_namespace_with_external_path_is_rejected(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered = tmp_path / "registered_checkout"
    external = tmp_path / "other_checkout" / "src"
    external.mkdir(parents=True)
    monkeypatch.setitem(
        sys.modules,
        "src",
        SimpleNamespace(__file__=None, __path__=[registered / "src", external]),
    )
    with pytest.raises(ContractError, match="namespace dependency resolved outside"):
        replay_module._require_vjepa_imports_from_source(registered)


def test_global_torch_module_hook_is_rejected_by_formal_core() -> None:
    handle = torch.nn.modules.module.register_module_forward_hook(
        lambda _module, _inputs, output: output
    )
    try:
        with pytest.raises(ContractError, match="global torch module hook"):
            replay_module._require_clean_inference_process_state()
    finally:
        handle.remove()
    replay_module._require_clean_inference_process_state()


@pytest.mark.parametrize(
    "registration",
    [
        torch.nn.modules.module.register_module_parameter_registration_hook,
        torch.nn.modules.module.register_module_module_registration_hook,
        torch.nn.modules.module.register_module_buffer_registration_hook,
    ],
)
def test_global_torch_registration_hooks_are_rejected_by_formal_core(registration: Any) -> None:
    handle = registration(lambda _module, _name, value: value)
    try:
        with pytest.raises(ContractError, match="global torch module hook"):
            replay_module._require_clean_inference_process_state()
    finally:
        handle.remove()
    replay_module._require_clean_inference_process_state()


def test_planner_and_encoder_disable_outer_cpu_autocast() -> None:
    observed: list[bool] = []

    class AutocastPredictor(DummyPredictor):
        def predict_next(self, *args: Any) -> torch.Tensor:
            observed.append(torch.is_autocast_enabled("cpu"))
            return super().predict_next(*args)

    class AutocastReadout(LookupReadout):
        def forward(self, *args: Any) -> torch.Tensor:
            observed.append(torch.is_autocast_enabled("cpu"))
            return super().forward(*args)

    with torch.autocast("cpu", enabled=True):
        plan_action(
            predictor=AutocastPredictor(),
            readouts=[AutocastReadout()],
            current_vjepa_latent=torch.zeros(1, 1, 1),
            typed_rule=0,
            residual_scale=1.0,
            model_stack_sha256="1" * 64,
            encoder_checkpoint_sha256="2" * 64,
            base_family_id="c0",
            head_or_ensemble_id="s0",
            planning_horizon="h1",
            readout_aggregation="single",
            guard=RealHistoryGuard(),
            level_id="L2",
            current_rgb_sha256="3" * 64,
        )
    assert observed == [False, False]

    class AutocastEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            del inputs
            assert not torch.is_autocast_enabled("cpu")
            return torch.zeros(1, 576, 768)

    resolution = int(load_environment_config()["render"]["resolution"])
    loaded = LoadedEncoder(AutocastEncoder(), "unused.pt", "unused-source")
    with torch.autocast("cpu", enabled=True):
        encoded = replay_module._encode_loaded_vjepa(loaded, bytes(resolution * resolution * 3))
    assert encoded.shape == (1, 49, 768)
    assert encoded.dtype == torch.float32
