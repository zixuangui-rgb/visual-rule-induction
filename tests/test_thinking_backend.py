"""Tokenizer-exact Qwen thinking/on-off backend contracts."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from switchdoor_mvp.artifacts import canonical_json_text, sha256_bytes
from switchdoor_mvp.model_backend import (
    BackendError,
    GenerationRequest,
    HuggingFaceQwenBackend,
    LoadedModel,
    ModelOutputFailure,
    _StopOnRuntimeTokenSequence,
    build_processor_interface_lock,
    probe_processor_multimodal_contract,
    runtime_marker_token_ids,
    token_subsequence_end,
)


class _Row:
    def __init__(self, values) -> None:
        self.values = list(values)
        self.shape = (len(self.values),)
        self.device = "cuda:0"

    def __getitem__(self, item):
        value = self.values[item]
        return _Row(value) if isinstance(item, slice) else value

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)


class _Tensor:
    def __init__(
        self,
        rows,
        *,
        dtype: str = "torch.int64",
        device: str = "cuda:0",
    ) -> None:
        self.rows = [list(row) for row in rows]
        if not self.rows or len({len(row) for row in self.rows}) != 1:
            raise ValueError("fake tensor rows must be a non-empty rectangle")
        self.shape = (len(self.rows), len(self.rows[0]))
        self.ndim = 2
        self.dtype = dtype
        self.device = device

    def __getitem__(self, item):
        if isinstance(item, tuple):
            row_key, column_key = item
            if isinstance(row_key, int):
                values = self.rows[row_key][column_key]
                return _Row(values) if isinstance(column_key, slice) else values
            selected = self.rows[row_key]
            return _Tensor(
                [row[column_key] for row in selected],
                dtype=self.dtype,
                device=self.device,
            )
        if isinstance(item, int):
            return _Row(self.rows[item])
        return _Tensor(
            self.rows[item],
            dtype=self.dtype,
            device=self.device,
        )

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return [list(row) for row in self.rows]

    def to(self, device: str):
        self.device = device
        return self

    def numel(self) -> int:
        return self.shape[0] * self.shape[1]


class _FakeCuda:
    @staticmethod
    def reset_peak_memory_stats(_: str) -> None:
        return None

    @staticmethod
    def synchronize(_: str) -> None:
        return None

    @staticmethod
    def max_memory_allocated(_: str) -> int:
        return 1234


class _FakeTorch:
    bool = "torch.bool"
    cuda = _FakeCuda()

    @staticmethod
    def inference_mode():
        return nullcontext()

    @staticmethod
    def cat(tensors, *, dim: int):
        if dim != -1:
            raise AssertionError("fake only supports last-dimension concatenation")
        left, right = tensors
        return _Tensor(
            [
                [*left.rows[index], *right.rows[index]]
                for index in range(left.shape[0])
            ],
            dtype=left.dtype,
            device=left.device,
        )

    @staticmethod
    def ones(shape, *, dtype, device):
        rows, columns = shape
        return _Tensor(
            [[1] * columns for _ in range(rows)],
            dtype=dtype,
            device=device,
        )

    @staticmethod
    def zeros(shape, *, dtype, device):
        rows, columns = shape
        return _Tensor(
            [[0] * columns for _ in range(rows)],
            dtype=dtype,
            device=device,
        )

    @staticmethod
    def tensor(values, *, dtype, device):
        if values and isinstance(values[0], list):
            return _Tensor(values, dtype=dtype, device=device)
        del dtype, device
        return _Row(values)


class _StoppingCriteriaList(list):
    pass


class _Tokenizer:
    eos_token_id = 99

    def encode(self, text: str, *, add_special_tokens: bool):
        if add_special_tokens:
            raise AssertionError
        mapping = {
            "</think>": [50],
            "\n\n": [60],
            "A": [1, 2],
            "B": [1, 3],
        }
        return list(mapping[text])

    def decode(
        self,
        ids,
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        if clean_up_tokenization_spaces:
            raise AssertionError
        values = list(ids)
        if skip_special_tokens and values[-1:] == [self.eos_token_id]:
            values = values[:-1]
        exact = {
            (50,): "</think>",
            (60,): "\n\n",
            (1, 2): "A",
            (1, 3): "B",
            (7,): "reason",
            (7, 50): "reason</think>",
            (7, 50, 8): "reason</think>tail",
            (10, 11, 40): "user\nassistant\n<think>\n\n</think>\n\n",
            (10, 11, 41): "user\nassistant\n<think>\n",
        }
        return exact.get(tuple(values), "not-a-round-trip")


class _Processor:
    def __init__(self, *, visual: bool = False) -> None:
        self.tokenizer = _Tokenizer()
        self.chat_template = "test-template"
        self.image_processor = None
        self.visual = visual
        self.thinking_calls: list[bool] = []

    def apply_chat_template(self, *_args, **kwargs):
        thinking = bool(kwargs["enable_thinking"])
        self.thinking_calls.append(thinking)
        prompt = [10, 11, 41] if thinking else [10, 11, 40]
        result = {
            "input_ids": _Tensor([prompt]),
            "attention_mask": _Tensor([[1] * len(prompt)]),
        }
        if self.visual:
            result.update(
                {
                    "pixel_values": _Tensor([[1, 2, 3, 4]]),
                    "image_grid_thw": _Tensor([[1, 2, 3]]),
                }
            )
        return result

    def batch_decode(
        self,
        values: _Tensor,
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ):
        return [
            self.tokenizer.decode(
                row,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            )
            for row in values.rows
        ]


class _Model:
    def __init__(self, reasoning_suffix=(7, 50)) -> None:
        self.reasoning_suffix = tuple(reasoning_suffix)
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        prompt = kwargs["input_ids"]
        if "stopping_criteria" in kwargs:
            suffix = _Tensor([self.reasoning_suffix])
        elif "prefix_allowed_tokens_fn" in kwargs:
            suffix = _Tensor([[1, 2, 99]])
        else:
            raise AssertionError("unexpected free-text answer generation")
        return _FakeTorch.cat((prompt, suffix), dim=-1)


def _backend(*, reasoning_suffix=(7, 50)):
    processor = _Processor()
    model = _Model(reasoning_suffix)
    loaded = LoadedModel(
        model=model,
        processor=processor,
        device="cuda:0",
        model_id="Qwen/Qwen3.5-9B",
        revision="a" * 40,
        adapter_path=None,
    )
    backend = object.__new__(HuggingFaceQwenBackend)
    backend.loaded = loaded
    backend.protocol = {}
    backend.require_frozen = False
    backend._environment_report = {
        "backend": "huggingface",
        "formal_model": True,
        "model_id": loaded.model_id,
        "revision": loaded.revision,
    }
    return backend, model, processor


def _module_import(name: str):
    if name == "torch":
        return _FakeTorch
    if name == "transformers":
        return SimpleNamespace(StoppingCriteriaList=_StoppingCriteriaList)
    raise AssertionError(f"unexpected dynamic import: {name}")


class ThinkingRequestIdentityTests(unittest.TestCase):
    def test_mode_and_reasoning_budget_are_hashed(self) -> None:
        messages = ({"role": "user", "content": "fixture"},)
        off = GenerationRequest(
            request_id="off",
            messages=messages,
            max_new_tokens=4,
            allowed_completions=("A", "B"),
        )
        on = GenerationRequest(
            request_id="on",
            messages=messages,
            max_new_tokens=4,
            thinking_mode="on",
            reasoning_max_new_tokens=8,
            allowed_completions=("A", "B"),
        )
        self.assertEqual(off.to_dict()["thinking_mode"], "off")
        self.assertIsNone(off.to_dict()["reasoning_max_new_tokens"])
        self.assertEqual(on.to_dict()["thinking_mode"], "on")
        self.assertEqual(on.to_dict()["reasoning_max_new_tokens"], 8)
        self.assertNotEqual(off.request_sha256, on.request_sha256)

    def test_invalid_mode_budget_combinations_fail_closed(self) -> None:
        base = {
            "request_id": "fixture",
            "messages": ({"role": "user", "content": "fixture"},),
            "max_new_tokens": 4,
            "allowed_completions": ("A",),
        }
        with self.assertRaisesRegex(ValueError, "reasoning_max_new_tokens"):
            GenerationRequest(**base, reasoning_max_new_tokens=8)
        with self.assertRaisesRegex(ValueError, "positive reasoning"):
            GenerationRequest(**base, thinking_mode="on")
        with self.assertRaisesRegex(ValueError, "finite allowed"):
            GenerationRequest(
                request_id="fixture",
                messages=base["messages"],
                max_new_tokens=4,
                thinking_mode="on",
                reasoning_max_new_tokens=8,
            )


class RuntimeMarkerTests(unittest.TestCase):
    def test_marker_is_resolved_at_runtime_and_stops_on_exact_tokens(self) -> None:
        processor = _Processor()
        marker = runtime_marker_token_ids(
            processor=processor,
            marker="</think>",
        )
        self.assertEqual(marker, (50,))
        self.assertEqual(token_subsequence_end((7, 50), marker), 2)
        self.assertIsNone(token_subsequence_end((7, 5, 0), marker))
        stopper = _StopOnRuntimeTokenSequence(
            marker_token_ids=marker,
            prompt_tokens=2,
            torch_module=_FakeTorch,
        )
        self.assertEqual(
            stopper(_Tensor([[10, 11, 7, 50]]), None).tolist(),
            [True],
        )
        self.assertEqual(
            stopper(_Tensor([[10, 11, 7]]), None).tolist(),
            [False],
        )


class TwoStageThinkingGenerationTests(unittest.TestCase):
    def _request(self) -> GenerationRequest:
        return GenerationRequest(
            request_id="thinking.fixture",
            messages=({"role": "user", "content": "fixture"},),
            max_new_tokens=4,
            thinking_mode="on",
            reasoning_max_new_tokens=8,
            allowed_completions=("A", "B"),
        )

    def test_reasoning_closes_before_finite_canonical_answer(self) -> None:
        backend, model, processor = _backend()
        with patch(
            "switchdoor_mvp.model_backend.importlib.import_module",
            side_effect=_module_import,
        ):
            result = backend.generate(self._request())
        self.assertEqual(result.raw_text, "A")
        self.assertEqual(result.completion_tokens, 3)
        self.assertEqual(processor.thinking_calls, [True])
        self.assertEqual(len(model.calls), 2)
        self.assertIn("stopping_criteria", model.calls[0])
        self.assertNotIn("prefix_allowed_tokens_fn", model.calls[0])
        self.assertIn("prefix_allowed_tokens_fn", model.calls[1])
        self.assertEqual(
            model.calls[1]["input_ids"].tolist(),
            [[10, 11, 41, 7, 50, 60]],
        )

        contract = result.metadata["output_contract"]
        self.assertEqual(contract["mode"], "thinking_then_finite_choice")
        self.assertTrue(contract["reasoning_closed"])
        self.assertEqual(contract["reasoning_tokens_including_closure"], 2)
        self.assertEqual(contract["reasoning_content_tokens"], 1)
        self.assertEqual(contract["answer_separator"], "\n\n")
        self.assertEqual(contract["answer_separator_token_ids"], [60])
        self.assertEqual(contract["answer_separator_token_count"], 1)
        self.assertRegex(
            contract["answer_separator_token_sha256"],
            r"^[0-9a-f]{64}$",
        )
        self.assertEqual(
            contract["reasoning_sha256"],
            sha256_bytes("reason</think>".encode()),
        )
        self.assertEqual(contract["reasoning_text"], "reason</think>")
        self.assertEqual(contract["reasoning_token_ids"], [7, 50])
        self.assertEqual(contract["answer_token_ids"], [1, 2, 99])
        self.assertEqual(contract["full_generation_tokens"], 5)
        self.assertEqual(contract["full_continuation_tokens"], 6)
        self.assertRegex(contract["full_continuation_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(contract["full_generation_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            result.metadata["request_runtime"]["thinking_mode"],
            "on",
        )

    def test_missing_or_nonterminal_closure_fails_closed(self) -> None:
        for suffix, error_type, message in (
            ((7,), ModelOutputFailure, "without a token-exact"),
            ((7, 50, 8), BackendError, "continued after"),
        ):
            with self.subTest(suffix=suffix):
                backend, model, _ = _backend(reasoning_suffix=suffix)
                with patch(
                    "switchdoor_mvp.model_backend.importlib.import_module",
                    side_effect=_module_import,
                ):
                    with self.assertRaisesRegex(error_type, message):
                        backend.generate(self._request())
                self.assertEqual(len(model.calls), 1)

    def test_budget_exhaustion_is_a_typed_scoreable_output_failure(self) -> None:
        suffix = tuple(range(7, 15))
        backend, model, _ = _backend(reasoning_suffix=suffix)
        with patch(
            "switchdoor_mvp.model_backend.importlib.import_module",
            side_effect=_module_import,
        ):
            with self.assertRaises(ModelOutputFailure) as raised:
                backend.generate(self._request())

        failure = raised.exception
        self.assertEqual(failure.reason, "reasoning_budget_exhausted")
        self.assertEqual(failure.prompt_tokens, 3)
        self.assertEqual(failure.completion_tokens, 0)
        self.assertTrue(failure.diagnostics["budget_exhausted"])
        self.assertFalse(failure.diagnostics["reasoning_closed"])
        self.assertEqual(failure.diagnostics["reasoning_tokens_generated"], 8)
        self.assertEqual(failure.diagnostics["reasoning_token_ids"], list(suffix))
        self.assertEqual(
            failure.diagnostics["reasoning_token_ids_sha256"],
            sha256_bytes(
                canonical_json_text(list(suffix)).encode("utf-8")
            ),
        )
        runtime = failure.diagnostics["request_runtime"]
        self.assertEqual(runtime["device"], "cuda:0")
        self.assertGreaterEqual(runtime["latency_seconds"], 0.0)
        self.assertEqual(runtime["peak_memory_allocated_bytes"], 1234)
        self.assertEqual(runtime["thinking_mode"], "on")
        self.assertEqual(len(model.calls), 1)


class ThinkingContinuationInputTests(unittest.TestCase):
    def test_qwen_mm_token_types_extend_reasoning_as_text(self) -> None:
        backend, _, _ = _backend()
        inputs = {
            "input_ids": _Tensor(
                [[10, 20, 21, 11]],
                dtype="torch.int64",
                device="cuda:0",
            ),
            "attention_mask": _Tensor(
                [[1, 1, 1, 1]],
                dtype="torch.bool",
                device="cuda:0",
            ),
            "mm_token_type_ids": _Tensor(
                [[0, 1, 1, 0]],
                dtype="torch.int32",
                device="cuda:1",
            ),
            "pixel_values": _Tensor(
                [[1, 2, 3]],
                dtype="torch.float32",
                device="cuda:0",
            ),
        }
        reasoning_ids = _Tensor(
            [[7, 50, 60]],
            dtype="torch.int64",
            device="cuda:0",
        )

        continued = backend._thinking_inputs(
            inputs=inputs,
            reasoning_ids=reasoning_ids,
            torch=_FakeTorch,
        )

        self.assertEqual(
            continued["input_ids"].tolist(),
            [[10, 20, 21, 11, 7, 50, 60]],
        )
        self.assertEqual(
            continued["attention_mask"].tolist(),
            [[1, 1, 1, 1, 1, 1, 1]],
        )
        self.assertEqual(
            continued["mm_token_type_ids"].tolist(),
            [[0, 1, 1, 0, 0, 0, 0]],
        )
        self.assertEqual(
            continued["mm_token_type_ids"].shape,
            continued["input_ids"].shape,
        )
        self.assertEqual(
            continued["mm_token_type_ids"].dtype,
            "torch.int32",
        )
        self.assertEqual(
            continued["mm_token_type_ids"].device,
            "cuda:1",
        )
        self.assertIs(continued["pixel_values"], inputs["pixel_values"])

    def test_malformed_qwen_mm_token_types_fail_closed(self) -> None:
        backend, _, _ = _backend()
        inputs = {
            "input_ids": _Tensor([[10, 20, 21, 11]]),
            "attention_mask": _Tensor([[1, 1, 1, 1]]),
            "mm_token_type_ids": _Tensor([[0, 1, 0]]),
        }

        with self.assertRaisesRegex(BackendError, "mm_token_type_ids"):
            backend._thinking_inputs(
                inputs=inputs,
                reasoning_ids=_Tensor([[7, 50, 60]]),
                torch=_FakeTorch,
            )

    def test_unknown_prompt_aligned_tensor_still_fails_closed(self) -> None:
        backend, _, _ = _backend()
        inputs = {
            "input_ids": _Tensor([[10, 20, 21, 11]]),
            "attention_mask": _Tensor([[1, 1, 1, 1]]),
            "unknown_prompt_aligned_tensor": _Tensor([[4, 3, 2, 1]]),
        }

        with self.assertRaisesRegex(
            BackendError,
            "unexpected prompt-aligned tensor",
        ):
            backend._thinking_inputs(
                inputs=inputs,
                reasoning_ids=_Tensor([[7, 50, 60]]),
                torch=_FakeTorch,
            )


class ProcessorThinkingLockTests(unittest.TestCase):
    def test_probe_and_interface_lock_record_both_templates(self) -> None:
        processor = _Processor(visual=True)
        with tempfile.TemporaryDirectory() as raw:
            image = Path(raw) / "probe.png"
            image.write_bytes(b"fixture")
            visual = probe_processor_multimodal_contract(
                processor=processor,
                image_path=image,
            )
        self.assertEqual(processor.thinking_calls, [False, True])
        self.assertEqual(
            set(visual["thinking_mode_contracts"]),
            {"off", "on"},
        )
        self.assertFalse(
            visual["thinking_mode_contracts"]["off"]["enable_thinking"]
        )
        self.assertTrue(
            visual["thinking_mode_contracts"]["on"]["enable_thinking"]
        )
        off_contract = visual["thinking_mode_contracts"]["off"]
        on_contract = visual["thinking_mode_contracts"]["on"]
        self.assertNotEqual(
            off_contract["prompt_token_sha256"],
            on_contract["prompt_token_sha256"],
        )
        self.assertNotEqual(
            off_contract["decoded_prompt_tail"],
            on_contract["decoded_prompt_tail"],
        )
        self.assertTrue(
            visual["thinking_prompt_delta"]["token_sequences_differ"]
        )
        self.assertGreater(
            visual["thinking_prompt_delta"]["common_prefix_token_count"],
            0,
        )
        lock = build_processor_interface_lock(
            processor=processor,
            protocol={
                "protocol_id": "fixture",
                "model": {"model_id": "fixture/model", "revision": "a" * 40},
            },
            visual_probe=visual,
            finite_completion_sets={"fixture": ("A", "B")},
        )
        self.assertEqual(lock["schema_version"], 2)
        modes = lock["interface"]["application"]["thinking_modes"]
        self.assertEqual(set(modes), {"off", "on"})
        self.assertEqual(modes["off"]["generation_route"], "finite_choice")
        self.assertEqual(
            modes["on"]["closing_marker_resolution"],
            "live_tokenizer_round_trip",
        )
        self.assertEqual(modes["on"]["answer_separator"], "\n\n")
        finite = lock["interface"]["finite_completions"]
        self.assertTrue(finite["includes_eos"])
        self.assertEqual(
            finite["tasks"]["fixture"][
                "completion_to_token_ids_including_eos"
            ],
            {"A": [1, 2, 99], "B": [1, 3, 99]},
        )


if __name__ == "__main__":
    unittest.main()
