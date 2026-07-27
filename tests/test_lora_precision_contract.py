"""Fail-closed BF16 contracts for PEFT creation, serialization, and reload."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from support import protocol_copy

from switchdoor_mvp.model_backend import (
    BackendError,
    LoadedModel,
    assert_only_locked_lora_trainable,
    load_huggingface_model,
    validate_locked_lora_trainable_contract,
)
from switchdoor_mvp.training import inject_locked_lora
from switchdoor_mvp.training import (
    _enable_gradient_checkpointing_with_input_grads,
    _optimizer_step_with_gradient_contract,
)


TARGET = "language_model.layers.0.self_attn.q_proj"


class _Parameter:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: str = "torch.bfloat16",
        requires_grad: bool = False,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.requires_grad = requires_grad
        self.grad = None

    def numel(self) -> int:
        result = 1
        for value in self.shape:
            result *= value
        return result

    def requires_grad_(self, value: bool) -> "_Parameter":
        self.requires_grad = value
        return self


class _Model:
    def __init__(self, *, lora_dtype: str = "torch.bfloat16") -> None:
        self.config = SimpleNamespace(_commit_hash=None)
        self._parameters = [
            (
                f"base_model.model.{TARGET}.base_layer.weight",
                _Parameter((4, 4)),
            ),
            (
                f"base_model.model.{TARGET}.lora_A.default.weight",
                _Parameter((2, 4), dtype=lora_dtype, requires_grad=True),
            ),
            (
                f"base_model.model.{TARGET}.lora_B.default.weight",
                _Parameter((4, 2), dtype=lora_dtype, requires_grad=True),
            ),
        ]
        self.training = False

    def named_parameters(self):
        return iter(self._parameters)

    def parameters(self):
        return (parameter for _, parameter in self._parameters)

    def eval(self) -> "_Model":
        self.training = False
        return self


class _FiniteTensor:
    def __init__(self, finite: bool = True) -> None:
        self.finite = finite


class _FiniteResult:
    def __init__(self, value: bool) -> None:
        self.value = value

    def all(self) -> "_FiniteResult":
        return self

    def item(self) -> bool:
        return self.value


def _fake_torch(events: list[str]) -> SimpleNamespace:
    def clip_grad_norm_(parameters, *, max_norm):
        self_parameters = list(parameters)
        if not self_parameters or max_norm <= 0:
            raise AssertionError("invalid clipping invocation")
        events.append("clip")

    return SimpleNamespace(
        isfinite=lambda tensor: _FiniteResult(tensor.finite),
        nn=SimpleNamespace(
            utils=SimpleNamespace(clip_grad_norm_=clip_grad_norm_)
        ),
    )


class _Optimizer:
    def __init__(
        self,
        events: list[str],
        *,
        poison_after_step: _Parameter | None = None,
    ) -> None:
        self.events = events
        self.poison_after_step = poison_after_step

    def step(self) -> None:
        self.events.append("optimizer")
        if self.poison_after_step is not None:
            self.poison_after_step.grad = _FiniteTensor(False)

    def zero_grad(self, *, set_to_none: bool) -> None:
        if set_to_none is not True:
            raise AssertionError("zero_grad must use set_to_none=True")
        self.events.append("zero")


class _Scheduler:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def step(self) -> None:
        self.events.append("scheduler")


class LoraPrecisionContractTests(unittest.TestCase):
    def test_bf16_contract_records_each_tensor_and_rejects_tampering(self) -> None:
        model = _Model()
        contract = assert_only_locked_lora_trainable(model, (TARGET,))
        self.assertEqual(contract["precision"], "bfloat16")
        self.assertEqual(
            contract["trainable_dtype_numel"],
            {"torch.bfloat16": 16},
        )
        self.assertEqual(contract["total_parameter_numel"], 32)
        self.assertEqual(contract["trainable_parameter_numel"], 16)
        self.assertEqual(contract["trainable_parameter_ratio"], 0.5)
        self.assertEqual(
            [set(row) for row in contract["trainable_parameters"]],
            [{"name", "shape", "dtype", "numel"}] * 2,
        )
        self.assertEqual(
            validate_locked_lora_trainable_contract(contract, (TARGET,)),
            contract,
        )

        wrong_dtype = copy.deepcopy(contract)
        wrong_dtype["trainable_parameters"][0]["dtype"] = "torch.float32"
        with self.assertRaisesRegex(BackendError, "not BF16"):
            validate_locked_lora_trainable_contract(wrong_dtype, (TARGET,))

        wrong_ratio = copy.deepcopy(contract)
        wrong_ratio["trainable_parameter_ratio"] = 1.0
        with self.assertRaisesRegex(BackendError, "aggregate audit"):
            validate_locked_lora_trainable_contract(wrong_ratio, (TARGET,))

    def test_runtime_audit_rejects_fp32_trainable_lora(self) -> None:
        with self.assertRaisesRegex(BackendError, "not BF16"):
            assert_only_locked_lora_trainable(
                _Model(lora_dtype="torch.float32"),
                (TARGET,),
            )

    def test_peft_creation_disables_default_adapter_upcast(self) -> None:
        protocol = protocol_copy()
        model = _Model()
        calls: dict[str, object] = {}

        def get_peft_model(base, config, **kwargs):
            calls["base"] = base
            calls["config"] = config
            calls["kwargs"] = kwargs
            for name, parameter in base.named_parameters():
                parameter.requires_grad = ".lora_A." in name or ".lora_B." in name
            return base

        fake_peft = SimpleNamespace(
            LoraConfig=lambda **kwargs: dict(kwargs),
            get_peft_model=get_peft_model,
        )
        loaded = LoadedModel(
            model=model,
            processor=object(),
            device="cuda:0",
            model_id=str(protocol["model"]["model_id"]),
            revision=str(protocol["model"]["revision"]),
            adapter_path=None,
        )
        target_lock = {
            "language_root": "language_model",
            "structural_sha256": "a" * 64,
            "target_modules": [{"name": TARGET}],
        }
        with (
            patch.dict(os.environ, {"WORLD_SIZE": "1"}),
            patch(
                "switchdoor_mvp.training.validate_lora_target_lock",
                return_value=(TARGET,),
            ),
            patch(
                "switchdoor_mvp.training.importlib.import_module",
                return_value=fake_peft,
            ),
        ):
            _, contract = inject_locked_lora(
                loaded=loaded,
                protocol=protocol,
                target_lock=target_lock,
            )
        self.assertEqual(
            calls["kwargs"],
            {"autocast_adapter_dtype": False},
        )
        self.assertEqual(contract["precision"], "bfloat16")

    def test_peft_reload_disables_default_adapter_upcast(self) -> None:
        protocol = protocol_copy()
        revision = str(protocol["model"]["revision"])
        model = _Model()
        model._parameters = [model._parameters[0]]
        model.config._commit_hash = revision
        calls: dict[str, object] = {}

        class _ProcessorLoader:
            @staticmethod
            def from_pretrained(*_args, **_kwargs):
                return object()

        class _ModelLoader:
            @staticmethod
            def from_pretrained(*_args, **_kwargs):
                return model

        def adapter_from_pretrained(base, path, **kwargs):
            calls["path"] = path
            calls["kwargs"] = kwargs
            base._parameters.extend(
                [
                    (
                        f"base_model.model.{TARGET}.lora_A.default.weight",
                        _Parameter((2, 4)),
                    ),
                    (
                        f"base_model.model.{TARGET}.lora_B.default.weight",
                        _Parameter((4, 2)),
                    ),
                ]
            )
            return base

        fake_torch = SimpleNamespace(bfloat16="torch.bfloat16")
        fake_transformers = SimpleNamespace(
            AutoProcessor=_ProcessorLoader,
            AutoModelForMultimodalLM=_ModelLoader,
        )
        fake_peft = SimpleNamespace(
            PeftModel=SimpleNamespace(from_pretrained=adapter_from_pretrained)
        )

        def fake_import(name: str):
            return {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "peft": fake_peft,
            }[name]

        adapter_path = Path("/tmp/locked-bf16-adapter")
        with patch(
            "switchdoor_mvp.model_backend.importlib.import_module",
            side_effect=fake_import,
        ):
            loaded = load_huggingface_model(
                protocol=protocol,
                cache_dir=Path("/tmp/hf-cache"),
                local_files_only=True,
                device="cuda:0",
                adapter_path=adapter_path,
            )
        self.assertEqual(loaded.adapter_path, str(adapter_path))
        self.assertEqual(calls["path"], str(adapter_path))
        self.assertEqual(
            calls["kwargs"],
            {
                "is_trainable": False,
                "autocast_adapter_dtype": False,
            },
        )

    def test_checkpointing_explicitly_enables_input_gradients(self) -> None:
        calls: list[str] = []

        class _CheckpointModel:
            def __init__(self) -> None:
                self.config = SimpleNamespace(use_cache=True)

            def gradient_checkpointing_enable(self) -> None:
                calls.append("checkpointing")

            def enable_input_require_grads(self) -> None:
                calls.append("input_grads")

        model = _CheckpointModel()
        _enable_gradient_checkpointing_with_input_grads(model)
        self.assertEqual(calls, ["checkpointing", "input_grads"])
        self.assertFalse(model.config.use_cache)

    def test_checkpointing_rejects_missing_input_gradient_support(self) -> None:
        model = SimpleNamespace(
            gradient_checkpointing_enable=lambda: None,
            config=SimpleNamespace(use_cache=True),
        )
        with self.assertRaisesRegex(
            BackendError,
            "enable_input_require_grads",
        ):
            _enable_gradient_checkpointing_with_input_grads(model)
        self.assertTrue(model.config.use_cache)

    def test_optimizer_step_checks_gradients_before_and_after_update(self) -> None:
        events: list[str] = []
        parameter = _Parameter((2, 2), requires_grad=True)
        parameter.grad = _FiniteTensor()
        _optimizer_step_with_gradient_contract(
            torch=_fake_torch(events),
            optimizer=_Optimizer(events),
            scheduler=_Scheduler(events),
            trainable_named_parameters=(("lora_A.weight", parameter),),
            max_grad_norm=1.0,
            step=1,
        )
        self.assertEqual(events, ["clip", "optimizer", "scheduler", "zero"])

    def test_optimizer_step_rejects_missing_gradient_before_update(self) -> None:
        events: list[str] = []
        parameter = _Parameter((2, 2), requires_grad=True)
        with self.assertRaisesRegex(BackendError, "missing=lora_A.weight"):
            _optimizer_step_with_gradient_contract(
                torch=_fake_torch(events),
                optimizer=_Optimizer(events),
                scheduler=_Scheduler(events),
                trainable_named_parameters=(("lora_A.weight", parameter),),
                max_grad_norm=1.0,
                step=1,
            )
        self.assertEqual(events, [])

    def test_optimizer_step_rejects_non_finite_gradient_before_update(self) -> None:
        events: list[str] = []
        parameter = _Parameter((2, 2), requires_grad=True)
        parameter.grad = _FiniteTensor(False)
        with self.assertRaisesRegex(BackendError, "non_finite=lora_A.weight"):
            _optimizer_step_with_gradient_contract(
                torch=_fake_torch(events),
                optimizer=_Optimizer(events),
                scheduler=_Scheduler(events),
                trainable_named_parameters=(("lora_A.weight", parameter),),
                max_grad_norm=1.0,
                step=1,
            )
        self.assertEqual(events, [])

    def test_optimizer_step_rejects_non_finite_gradient_after_update(self) -> None:
        events: list[str] = []
        parameter = _Parameter((2, 2), requires_grad=True)
        parameter.grad = _FiniteTensor()
        with self.assertRaisesRegex(BackendError, "after optimizer.step"):
            _optimizer_step_with_gradient_contract(
                torch=_fake_torch(events),
                optimizer=_Optimizer(events, poison_after_step=parameter),
                scheduler=_Scheduler(events),
                trainable_named_parameters=(("lora_B.weight", parameter),),
                max_grad_norm=1.0,
                step=2,
            )
        self.assertEqual(events, ["clip", "optimizer"])


if __name__ == "__main__":
    unittest.main()
