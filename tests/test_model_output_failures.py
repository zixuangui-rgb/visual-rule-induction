"""Scoreable model-output failures versus fail-closed backend failures."""

from __future__ import annotations

import unittest
from collections import deque
from pathlib import Path
import tempfile
from typing import Any

from support import EXPERIMENT_ROOT  # noqa: F401

from switchdoor_mvp.artifacts import atomic_write_json, read_json, sha256_bytes
from switchdoor_mvp.contracts import CANONICAL_RULE_COMPLETIONS
from switchdoor_mvp.evaluation import (
    evaluate_paired_request_block,
    evaluate_requests,
)
from switchdoor_mvp.model_backend import (
    BackendError,
    GenerationRequest,
    GenerationResult,
    ModelOutputFailure,
)
from switchdoor_mvp.reference_adapter import _summarize_stage_a_generation


def _request(
    request_id: str,
    *,
    thinking_mode: str,
) -> GenerationRequest:
    return GenerationRequest(
        request_id=request_id,
        messages=({"role": "user", "content": "fixture"},),
        max_new_tokens=64,
        thinking_mode=thinking_mode,
        reasoning_max_new_tokens=8 if thinking_mode == "on" else None,
        allowed_completions=CANONICAL_RULE_COMPLETIONS,
    )


def _success(request: GenerationRequest) -> GenerationResult:
    raw_text = CANONICAL_RULE_COMPLETIONS[0]
    output_contract: dict[str, Any] = {
        "mode": (
            "thinking_then_finite_choice"
            if request.thinking_mode == "on"
            else "finite_choice"
        ),
        "thinking_mode": request.thinking_mode,
    }
    if request.thinking_mode == "on":
        output_contract.update(
            {
                "reasoning_closed": True,
                "reasoning_tokens_including_closure": 3,
                "reasoning_max_new_tokens": 8,
                "full_generation_tokens": 7,
            }
        )
    return GenerationResult(
        request_id=request.request_id,
        raw_text=raw_text,
        request_sha256=request.request_sha256,
        completion_sha256=sha256_bytes(raw_text.encode("utf-8")),
        prompt_tokens=11,
        completion_tokens=4,
        backend="fixture",
        metadata={
            "output_contract": output_contract,
            "request_runtime": {
                "device": "fixture:0",
                "latency_seconds": 1.5,
                "peak_memory_allocated_bytes": 100,
                "thinking_mode": request.thinking_mode,
            },
        },
    )


class _OutcomeBackend:
    def __init__(self, outcomes: list[GenerationResult | BaseException]) -> None:
        self.outcomes = deque(outcomes)
        self.calls: list[str] = []

    @property
    def environment_report(self) -> dict[str, Any]:
        return {"backend": "fixture"}

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.calls.append(request.request_id)
        outcome = self.outcomes.popleft()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class ModelOutputFailureEvaluationTests(unittest.TestCase):
    def test_scoreable_failure_writes_one_invalid_row_without_retry(self) -> None:
        request = _request("normal.thinking_on.frozen.e0", thinking_mode="on")
        backend = _OutcomeBackend(
            [
                ModelOutputFailure(
                    reason="reasoning_budget_exhausted",
                    message="reasoning did not close before the frozen budget",
                    raw_text="",
                    prompt_tokens=11,
                    completion_tokens=0,
                    backend="fixture",
                    diagnostics={
                        "thinking_mode": "on",
                        "reasoning_closed": False,
                        "budget_exhausted": True,
                        "reasoning_max_new_tokens": 8,
                        "reasoning_tokens_generated": 8,
                        "reasoning_text": "unfinished trace",
                        "reasoning_token_ids": list(range(8)),
                        "request_runtime": {
                            "device": "fixture:0",
                            "latency_seconds": 2.5,
                            "peak_memory_allocated_bytes": 200,
                            "thinking_mode": "on",
                        },
                    },
                )
            ]
        )

        rows = evaluate_requests(
            backend=backend,
            requests=(request,),
            episode_ids=("e0",),
            condition="normal_rgb",
            seed=None,
            thinking_mode="on",
        )

        self.assertEqual(backend.calls, [request.request_id])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["raw_text"], "")
        self.assertEqual(
            row["completion_sha256"],
            sha256_bytes(b""),
        )
        self.assertEqual(row["request_sha256"], request.request_sha256)
        self.assertEqual(row["generation"]["prompt_tokens"], 11)
        self.assertEqual(row["generation"]["completion_tokens"], 0)
        failure = row["generation"]["metadata"]["model_output_failure"]
        self.assertEqual(failure["reason"], "reasoning_budget_exhausted")
        self.assertTrue(failure["scoreable_invalid"])
        self.assertEqual(failure["retry_count"], 0)
        self.assertTrue(failure["budget_exhausted"])
        self.assertFalse(failure["reasoning_closed"])
        self.assertEqual(failure["reasoning_tokens_generated"], 8)

    def test_plain_backend_error_still_fails_closed(self) -> None:
        request = _request("normal.thinking_on.frozen.e0", thinking_mode="on")
        backend = _OutcomeBackend([BackendError("CUDA device disappeared")])

        with self.assertRaisesRegex(BackendError, "CUDA device disappeared"):
            evaluate_requests(
                backend=backend,
                requests=(request,),
                episode_ids=("e0",),
                condition="normal_rgb",
                seed=None,
                thinking_mode="on",
            )
        self.assertEqual(backend.calls, [request.request_id])

    def test_finite_failure_raw_output_cannot_be_rescored_as_valid(self) -> None:
        request = _request("normal.thinking_off.frozen.e0", thinking_mode="off")
        almost_canonical = CANONICAL_RULE_COMPLETIONS[0] + " "
        backend = _OutcomeBackend(
            [
                ModelOutputFailure(
                    reason="finite_answer_invalid",
                    message="finite answer was not tokenizer-canonical",
                    raw_text=almost_canonical,
                    prompt_tokens=11,
                    completion_tokens=4,
                    backend="fixture",
                    diagnostics={"thinking_mode": "off"},
                )
            ]
        )

        rows = evaluate_requests(
            backend=backend,
            requests=(request,),
            episode_ids=("e0",),
            condition="normal_rgb",
            seed=None,
            thinking_mode="off",
        )

        self.assertEqual(rows[0]["raw_text"], "")
        failure = rows[0]["generation"]["metadata"]["model_output_failure"]
        self.assertEqual(failure["raw_output_text"], almost_canonical)
        self.assertEqual(
            failure["raw_output_sha256"],
            sha256_bytes(almost_canonical.encode("utf-8")),
        )

    def test_result_binding_error_is_not_downgraded_to_invalid(self) -> None:
        request = _request("normal.thinking_off.frozen.e0", thinking_mode="off")
        valid = _success(request)
        mismatched = GenerationResult(
            request_id="wrong-request",
            raw_text=valid.raw_text,
            request_sha256=valid.request_sha256,
            completion_sha256=valid.completion_sha256,
            prompt_tokens=valid.prompt_tokens,
            completion_tokens=valid.completion_tokens,
            backend=valid.backend,
            metadata=valid.metadata,
        )
        backend = _OutcomeBackend([mismatched])

        with self.assertRaisesRegex(ValueError, "mismatched request ID"):
            evaluate_requests(
                backend=backend,
                requests=(request,),
                episode_ids=("e0",),
                condition="normal_rgb",
                seed=None,
                thinking_mode="off",
            )

    def test_completed_arm_is_journaled_before_second_arm_infra_failure(
        self,
    ) -> None:
        off_requests = tuple(
            _request(
                f"normal.thinking_off.frozen.e{index}",
                thinking_mode="off",
            )
            for index in range(4)
        )
        on_requests = tuple(
            _request(
                f"normal.thinking_on.frozen.e{index}",
                thinking_mode="on",
            )
            for index in range(4)
        )
        backend = _OutcomeBackend(
            [
                *(_success(request) for request in off_requests),
                _success(on_requests[0]),
                BackendError("CUDA failed during second arm"),
            ]
        )
        completed: list[tuple[str, tuple[dict[str, Any], ...]]] = []

        with tempfile.TemporaryDirectory() as raw:
            journal_root = Path(raw)

            def journal(
                mode: str,
                rows: tuple[dict[str, Any], ...],
            ) -> None:
                completed.append((mode, rows))
                atomic_write_json(
                    journal_root / f"arm-{len(completed):06d}.json",
                    {
                        "status": "COMPLETED_ARM",
                        "thinking_mode": mode,
                        "prediction_count": len(rows),
                        "scoring_eligible": False,
                        "resume_eligible": False,
                    },
                )

            with self.assertRaisesRegex(
                BackendError,
                "CUDA failed during second arm",
            ):
                evaluate_paired_request_block(
                    backend=backend,
                    off_requests=off_requests,
                    on_requests=on_requests,
                    episode_ids=tuple(f"e{index}" for index in range(4)),
                    condition="normal_rgb",
                    seed=None,
                    first_mode="off",
                    completed_arm_callback=journal,
                )

            journal_paths = tuple(journal_root.glob("arm-*.json"))
            self.assertEqual(len(journal_paths), 1)
            self.assertEqual(
                read_json(journal_paths[0]),
                {
                    "status": "COMPLETED_ARM",
                    "thinking_mode": "off",
                    "prediction_count": 4,
                    "scoring_eligible": False,
                    "resume_eligible": False,
                },
            )
            self.assertFalse((journal_root / "scoreable_manifest.json").exists())

        self.assertEqual(len(backend.calls), 6)
        self.assertEqual([mode for mode, _ in completed], ["off"])
        self.assertEqual(len(completed[0][1]), 4)
        self.assertEqual(
            [row["episode_id"] for row in completed[0][1]],
            [f"e{index}" for index in range(4)],
        )


class StageAGenerationSummaryTests(unittest.TestCase):
    def test_summary_reports_closure_exhaustion_failures_and_tokens(self) -> None:
        success_request = _request(
            "normal.thinking_on.frozen.e0",
            thinking_mode="on",
        )
        failure_request = _request(
            "normal.thinking_on.frozen.e1",
            thinking_mode="on",
        )
        backend = _OutcomeBackend(
            [
                _success(success_request),
                ModelOutputFailure(
                    reason="reasoning_budget_exhausted",
                    message="budget exhausted",
                    raw_text="",
                    prompt_tokens=13,
                    completion_tokens=0,
                    backend="fixture",
                    diagnostics={
                        "thinking_mode": "on",
                        "reasoning_closed": False,
                        "budget_exhausted": True,
                        "reasoning_max_new_tokens": 8,
                        "reasoning_tokens_generated": 8,
                        "request_runtime": {
                            "device": "fixture:0",
                            "latency_seconds": 2.5,
                            "peak_memory_allocated_bytes": 200,
                            "thinking_mode": "on",
                        },
                    },
                ),
            ]
        )
        rows = evaluate_requests(
            backend=backend,
            requests=(success_request, failure_request),
            episode_ids=("e0", "e1"),
            condition="normal_rgb",
            seed=None,
            thinking_mode="on",
        )

        summary = _summarize_stage_a_generation(
            rows,
            expected_thinking_mode="on",
        )

        self.assertEqual(summary["request_count"], 2)
        self.assertEqual(summary["model_output_failure_count"], 1)
        self.assertEqual(summary["failure_reasons"], {"reasoning_budget_exhausted": 1})
        self.assertEqual(summary["reasoning_close_denominator"], 2)
        self.assertEqual(summary["reasoning_closed_count"], 1)
        self.assertEqual(summary["reasoning_close_rate"], 0.5)
        self.assertEqual(summary["budget_exhaustion_count"], 1)
        self.assertEqual(summary["budget_exhaustion_rate"], 0.5)
        self.assertEqual(summary["tokens"]["prompt_observed_count"], 2)
        self.assertEqual(summary["tokens"]["prompt_total"], 24)
        self.assertEqual(summary["tokens"]["answer_completion_total"], 4)
        self.assertEqual(summary["tokens"]["reasoning_observed_count"], 2)
        self.assertEqual(summary["tokens"]["reasoning_total"], 11)
        self.assertEqual(summary["tokens"]["full_generation_total"], 15)
        self.assertEqual(summary["runtime"]["latency_seconds"]["observed_count"], 2)
        self.assertEqual(summary["runtime"]["latency_seconds"]["total"], 4.0)
        self.assertEqual(summary["runtime"]["latency_seconds"]["minimum"], 1.5)
        self.assertEqual(summary["runtime"]["latency_seconds"]["maximum"], 2.5)
        self.assertEqual(summary["runtime"]["latency_seconds"]["mean"], 2.0)
        self.assertEqual(
            summary["runtime"]["peak_memory_allocated_bytes"],
            {
                "observed_count": 2,
                "total": 300,
                "minimum": 100,
                "maximum": 200,
                "mean": 150.0,
            },
        )

    def test_off_summary_has_no_reasoning_denominator(self) -> None:
        request = _request(
            "normal.thinking_off.frozen.e0",
            thinking_mode="off",
        )
        rows = evaluate_requests(
            backend=_OutcomeBackend([_success(request)]),
            requests=(request,),
            episode_ids=("e0",),
            condition="normal_rgb",
            seed=None,
            thinking_mode="off",
        )

        summary = _summarize_stage_a_generation(
            rows,
            expected_thinking_mode="off",
        )

        self.assertEqual(summary["request_count"], 1)
        self.assertEqual(summary["reasoning_close_denominator"], 0)
        self.assertIsNone(summary["reasoning_close_rate"])
        self.assertIsNone(summary["budget_exhaustion_rate"])
        self.assertEqual(summary["tokens"]["reasoning_observed_count"], 0)


if __name__ == "__main__":
    unittest.main()
