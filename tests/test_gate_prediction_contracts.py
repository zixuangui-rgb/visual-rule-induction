"""Fast unit tests for formal success-row evidence validation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from support import protocol_copy

from switchdoor_mvp.artifacts import atomic_write_json, canonical_json_text
from switchdoor_mvp.contracts import (
    CANONICAL_RULE_COMPLETIONS,
    PERCEPTION_COMPLETIONS,
    PREDICTION_SCHEMA_VERSION,
    TEMPORAL_COMPLETIONS,
)
from switchdoor_mvp.gate_validation import (
    _load_formal_completion_token_locks,
    _validate_prediction_rows,
)
from switchdoor_mvp.model_backend import (
    GenerationRequest,
    build_processor_interface_lock,
)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class _RoundTripTokenizer:
    eos_token_id = 999_999

    def __init__(self) -> None:
        self.model_max_length = 131_072
        self.padding_side = "left"
        self.pad_token_id = 0
        self._ids: dict[str, int] = {}
        self._text: dict[int, str] = {}

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if add_special_tokens:
            raise AssertionError
        if text not in self._ids:
            token_id = len(self._ids) + 1
            self._ids[text] = token_id
            self._text[token_id] = text
        return [self._ids[text]]

    def decode(
        self,
        ids,
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        if not skip_special_tokens or clean_up_tokenization_spaces:
            raise AssertionError
        values = list(ids)
        return self._text.get(values[0], "") if len(values) == 1 else ""


class _RoundTripProcessor:
    def __init__(self) -> None:
        self.tokenizer = _RoundTripTokenizer()
        self.chat_template = "fixture-template"
        self.image_processor = None


class ProcessorFiniteTokenLockTests(unittest.TestCase):
    def test_schema_v2_freezes_all_formal_completion_ids_including_eos(
        self,
    ) -> None:
        protocol = protocol_copy()
        lock = build_processor_interface_lock(
            processor=_RoundTripProcessor(),
            protocol=protocol,
            visual_probe={"fixture": True},
        )
        self.assertEqual(lock["schema_version"], 2)
        tasks = lock["interface"]["finite_completions"]["tasks"]
        self.assertEqual(
            {task: record["choice_count"] for task, record in tasks.items()},
            {
                "rule_inference": len(CANONICAL_RULE_COMPLETIONS),
                "perception": len(PERCEPTION_COMPLETIONS),
                "temporal": len(TEMPORAL_COMPLETIONS),
            },
        )
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw).resolve() / "processor_interface_lock.json"
            atomic_write_json(path, lock)
            loaded = _load_formal_completion_token_locks(
                path,
                protocol=protocol,
            )
        for task_mapping in loaded.values():
            self.assertTrue(task_mapping)
            self.assertTrue(
                all(token_ids[-1] == 999_999 for token_ids in task_mapping.values())
            )


class FormalThinkingSuccessEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = protocol_copy()
        self.reasoning_text = "reason</think>"
        self.reasoning_ids = [7, 50]
        self.separator_ids = [60]
        self.answer_ids = [1, 2, 99]
        self.finite_completion_token_locks = {
            "rule_inference": {
                completion: (1, index + 2, 99)
                for index, completion in enumerate(
                    CANONICAL_RULE_COMPLETIONS
                )
            }
        }
        self.request = GenerationRequest(
            request_id="oracle_symbolic.thinking_on.frozen.e0",
            messages=({"role": "user", "content": "fixture"},),
            max_new_tokens=64,
            thinking_mode="on",
            reasoning_max_new_tokens=2048,
            allowed_completions=CANONICAL_RULE_COMPLETIONS,
        )
        full_generation = {
            "reasoning_token_ids": self.reasoning_ids,
            "answer_token_ids": self.answer_ids,
        }
        full_continuation = {
            "reasoning_token_ids": self.reasoning_ids,
            "answer_separator_token_ids": self.separator_ids,
            "answer_token_ids": self.answer_ids,
        }
        raw_text = CANONICAL_RULE_COMPLETIONS[0]
        self.row = {
            "schema_version": PREDICTION_SCHEMA_VERSION,
            "episode_id": "e0",
            "condition": "oracle_symbolic",
            "thinking_mode": "on",
            "seed": None,
            "raw_text": raw_text,
            "request": json.loads(
                canonical_json_text(self.request.to_dict())
            ),
            "request_sha256": self.request.request_sha256,
            "completion_sha256": _sha256_text(raw_text),
            "generation": {
                "prompt_tokens": 11,
                "completion_tokens": len(self.answer_ids),
                "backend": "huggingface",
                "metadata": {
                    "backend": "huggingface",
                    "formal_model": True,
                    "model_id": self.protocol["model"]["model_id"],
                    "revision": self.protocol["model"]["revision"],
                    "adapter_path": None,
                    "parameter_audit": {
                        "trainable_parameter_numel": 0,
                        "adapter_or_lora_parameter_tensor_count": 0,
                    },
                    "output_contract": {
                        "mode": "thinking_then_finite_choice",
                        "thinking_mode": "on",
                        "choice_count": len(CANONICAL_RULE_COMPLETIONS),
                        "max_new_tokens": 64,
                        "reasoning_closed": True,
                        "closing_marker": "</think>",
                        "closing_marker_token_count": 1,
                        "reasoning_max_new_tokens": 2048,
                        "reasoning_tokens_including_closure": 2,
                        "reasoning_content_tokens": 1,
                        "reasoning_text": self.reasoning_text,
                        "reasoning_token_ids": self.reasoning_ids,
                        "answer_token_ids": self.answer_ids,
                        "reasoning_sha256": _sha256_text(
                            self.reasoning_text
                        ),
                        "answer_separator": "\n\n",
                        "answer_separator_token_ids": self.separator_ids,
                        "answer_separator_token_count": 1,
                        "answer_separator_token_sha256": _sha256_text(
                            canonical_json_text(self.separator_ids)
                        ),
                        "full_generation_tokens": 5,
                        "full_generation_sha256": _sha256_text(
                            canonical_json_text(full_generation)
                        ),
                        "full_continuation_tokens": 6,
                        "full_continuation_sha256": _sha256_text(
                            canonical_json_text(full_continuation)
                        ),
                    },
                },
            },
        }

    def validate(self, row: dict) -> None:
        _validate_prediction_rows(
            (row,),
            id_field="episode_id",
            expected_condition="oracle_symbolic",
            expected_seed=None,
            expected_thinking_mode="on",
            expected_requests={"e0": self.request},
            protocol=self.protocol,
            label="formal-thinking-fixture",
            finite_completion_token_locks=(
                self.finite_completion_token_locks
            ),
        )

    def test_success_trace_is_internally_recomputable(self) -> None:
        self.validate(self.row)

    def test_success_trace_and_token_tampering_fail_closed(self) -> None:
        mutations = {
            "reasoning-text": (
                ("generation", "metadata", "output_contract", "reasoning_text"),
                "tampered</think>",
            ),
            "answer-token": (
                ("generation", "metadata", "output_contract", "answer_token_ids"),
                [1, 8, 99],
            ),
            "full-hash": (
                (
                    "generation",
                    "metadata",
                    "output_contract",
                    "full_generation_sha256",
                ),
                "0" * 64,
            ),
            "missing-token-count": (
                ("generation", "completion_tokens"),
                None,
            ),
        }
        for name, (path, replacement) in mutations.items():
            with self.subTest(name=name):
                row = copy.deepcopy(self.row)
                cursor = row
                for key in path[:-1]:
                    cursor = cursor[key]
                cursor[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    self.validate(row)

    def test_score_text_cannot_change_without_matching_locked_answer_tokens(
        self,
    ) -> None:
        row = copy.deepcopy(self.row)
        row["raw_text"] = CANONICAL_RULE_COMPLETIONS[1]
        row["completion_sha256"] = _sha256_text(row["raw_text"])
        # Keep the original answer IDs and all token-trace hashes.  Before the
        # Processor-lock binding this changed exact-match scoring and passed.
        with self.assertRaisesRegex(
            ValueError,
            "raw_text does not match answer_token_ids",
        ):
            self.validate(row)


if __name__ == "__main__":
    unittest.main()
