from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
import torch
from switchdoor_stage4.model import RuleConditionedActionPredictor, state_dict_sha256
from switchdoor_stage7.model import model_state_schema_sha256

import switchdoor_stage7b.replay as replay_module
from switchdoor_stage7b.config import BASE_FAMILIES, HEAD_SLOTS
from switchdoor_stage7b.contracts import ContractError, InfrastructureError, canonical_sha256
from switchdoor_stage7b.runtime_materialization import (
    materialize_runtime_subprocess,
    validate_runtime_materialization,
)

FAKE_ADAPTER = """
from pathlib import Path
from types import SimpleNamespace

import torch
from switchdoor_stage4.model import RuleConditionedActionPredictor

# Deliberately hostile process-global changes. They must die with this child.
torch.nn.modules.module.register_module_forward_hook(lambda module, inputs, output: output)
RuleConditionedActionPredictor.predict_next = lambda self, *args, **kwargs: None


class Tiny(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([float(value)]))


class Runtime:
    def load_model_stack(self, family_id, slot, aggregation):
        assert aggregation == "single"
        family = {"c0": 0, "c1": 1, "c2": 2}[family_id]
        head = {"s0": 0, "s1": 1, "s2": 2, "s3": 3}[slot]
        encoder = SimpleNamespace(
            module=Tiny(90),
            checkpoint_path=Path("/server/checkpoints/vjepa.pt"),
            source_root=Path("/server/source/vjepa"),
        )
        return SimpleNamespace(
            encoder=encoder,
            predictor=Tiny(100 + family),
            readouts=[Tiny(200 + family * 10 + head)],
        )


def make_runtime(config):
    assert config["formal_core_device"] == "cpu"
    return Runtime()
"""


class TinyCoreModule(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([float(value)]))


def _materialize_fake_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[dict[str, object], Path]:
    adapter = tmp_path / "hostile_adapter.py"
    adapter.write_text(FAKE_ADAPTER, encoding="utf-8")
    runtime_config = tmp_path / "runtime.json"
    runtime_config.write_text(json.dumps({"formal_core_device": "cpu"}), encoding="utf-8")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(part for part in (str(tmp_path), os.environ.get("PYTHONPATH", "")) if part),
    )
    manifest = materialize_runtime_subprocess(
        spec="hostile_adapter:make_runtime",
        runtime_config=runtime_config,
        output_dir=bundle,
    )
    return manifest, bundle


def test_adapter_runs_in_child_and_only_data_crosses_process_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    original_predict_next = RuleConditionedActionPredictor.predict_next
    manifest, bundle = _materialize_fake_bundle(monkeypatch, tmp_path)

    assert RuleConditionedActionPredictor.predict_next is original_predict_next
    replay_module._require_clean_inference_process_state()
    assert manifest["execution_device"] == "cpu"
    assert set(manifest["predictors"]) == set(BASE_FAMILIES)
    assert all(set(manifest["readouts"][family]) == set(HEAD_SLOTS) for family in BASE_FAMILIES)
    assert len(tuple(bundle.iterdir())) == 17
    assert validate_runtime_materialization(manifest, bundle) == manifest


def test_materialized_state_tamper_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest, bundle = _materialize_fake_bundle(monkeypatch, tmp_path)
    state_file = bundle / manifest["predictors"]["c0"]["state_file"]
    state_file.write_bytes(state_file.read_bytes() + b"tamper")
    with pytest.raises(ContractError, match="digest changed"):
        validate_runtime_materialization(manifest, bundle)


def test_formal_core_reconstructs_complete_model_pool_from_materialized_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest, bundle = _materialize_fake_bundle(monkeypatch, tmp_path)
    encoder_state = TinyCoreModule(90).state_dict()
    families = []
    for family_index, family_id in enumerate(BASE_FAMILIES):
        predictor_state = TinyCoreModule(100 + family_index).state_dict()
        families.append(
            {
                "base_family_id": family_id,
                "vjepa_encoder_checkpoint_sha256": "9" * 64,
                "p0_model_state_sha256": state_dict_sha256(predictor_state),
                "vcost_model_state_sha256_by_slot": {
                    slot: state_dict_sha256(
                        TinyCoreModule(200 + family_index * 10 + slot_index).state_dict()
                    )
                    for slot_index, slot in enumerate(HEAD_SLOTS)
                },
            }
        )
    lock = {"base_families": families}
    monkeypatch.setattr(replay_module, "validate_model_roster_lock", lambda _value: lock)
    monkeypatch.setattr(replay_module, "load_stage4_config", lambda: {"encoder": {}})
    monkeypatch.setattr(
        replay_module,
        "_checkpoint_encoder_state",
        lambda _path, _config: encoder_state,
    )

    def build_encoder(**kwargs: object) -> TinyCoreModule:
        module = TinyCoreModule(0)
        module.load_state_dict(kwargs["checkpoint_state"], strict=True)  # type: ignore[arg-type]
        return module.to(kwargs["target_device"])

    monkeypatch.setattr(replay_module, "_build_registered_vjepa_module", build_encoder)
    monkeypatch.setattr(replay_module, "_validate_loaded_encoder", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        replay_module,
        "_build_registered_component",
        lambda _component: TinyCoreModule(0),
    )
    schema = model_state_schema_sha256(TinyCoreModule(0).state_dict())
    monkeypatch.setattr(replay_module, "_registered_component_schema", lambda _component: schema)

    pool = replay_module.load_materialized_model_pool(
        materialization=manifest,
        bundle_root=bundle,
        model_roster_lock=lock,
    )
    assert set(pool.predictors) == set(BASE_FAMILIES)
    assert all(set(pool.readouts[family]) == set(HEAD_SLOTS) for family in BASE_FAMILIES)
    stack = replay_module._stack_from_pool(
        pool,
        base_family_id="c1",
        head_or_ensemble_id="mean4",
        readout_aggregation="mean4",
    )
    assert len(stack.readouts) == 4
    assert not stack.predictor.training
    assert all(not parameter.requires_grad for parameter in stack.predictor.parameters())


def test_unavailable_formal_device_is_classified_as_infrastructure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    manifest, bundle = _materialize_fake_bundle(monkeypatch, tmp_path)
    unavailable = copy.deepcopy(manifest)
    unavailable["execution_device"] = "cuda:999"
    unavailable.pop("runtime_materialization_sha256")
    unavailable["runtime_materialization_sha256"] = canonical_sha256(unavailable)
    monkeypatch.setattr(
        replay_module,
        "validate_model_roster_lock",
        lambda _value: {"base_families": []},
    )
    with pytest.raises(InfrastructureError, match="CUDA device is unavailable"):
        replay_module.load_materialized_model_pool(
            materialization=unavailable,
            bundle_root=bundle,
            model_roster_lock={},
        )
