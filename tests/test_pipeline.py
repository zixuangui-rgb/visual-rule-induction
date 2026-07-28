from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from switchdoor_state_eval.backend import MockBackend, ModelResult
from switchdoor_state_eval.common import read_jsonl
from switchdoor_state_eval.pipeline import execute_experiment
from switchdoor_state_eval.reporting import write_report

from support import answer_map, prepared_root


class SelectiveMockBackend(MockBackend):
    def __init__(self, answers_by_scene: dict[str, dict[str, str]]) -> None:
        super().__init__(answers_by_scene, mode="oracle")
        self.good_conditions = {
            "r896__salient__operational",
            "r448__salient__operational",
        }

    def generate(self, *, request, image_path, prompt_text) -> ModelResult:
        if request["condition_id"] in self.good_conditions:
            target = self.answers_by_scene[request["scene_id"]]
        else:
            target = {
                "agent_on_switch": "none",
                "red_door": "closed",
                "blue_door": "closed",
            }
        raw_text = json.dumps(target, separators=(",", ":"))
        return ModelResult(
            raw_text=raw_text,
            prompt_tokens=len(prompt_text.split()),
            completion_tokens=len(raw_text),
            telemetry=self._telemetry(image_path),
            backend_metadata={
                **self.environment_report,
                "request_id": request["request_id"],
                "template": {
                    "thinking_enabled": False,
                    "message_content_order": ["text", "image"],
                },
            },
        )


class CountingMockBackend(MockBackend):
    def __init__(self, answers_by_scene: dict[str, dict[str, str]]) -> None:
        super().__init__(answers_by_scene, mode="oracle")
        self.generate_count = 0

    def generate(self, *, request, image_path, prompt_text) -> ModelResult:
        self.generate_count += 1
        result = super().generate(
            request=request,
            image_path=image_path,
            prompt_text=prompt_text,
        )
        telemetry = {
            **result.telemetry,
            "latency_seconds": self.generate_count / 1000,
        }
        return ModelResult(
            raw_text=result.raw_text,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            telemetry=telemetry,
            backend_metadata=result.backend_metadata,
        )


class PipelineTests(unittest.TestCase):
    def _run(self, backend: MockBackend):
        temporary = tempfile.TemporaryDirectory(prefix="switchdoor-run-test.")
        self.addCleanup(temporary.cleanup)
        run = Path(temporary.name) / "run"
        result = execute_experiment(
            backend=backend,
            prepared_root=prepared_root(),
            run_root=run,
        )
        write_report(run)
        return run, result

    def test_oracle_pipeline_completes_360_calls(self) -> None:
        run, result = self._run(MockBackend(answer_map(), mode="oracle"))
        summary = result["summary"]
        self.assertEqual(summary["selection_scored_requests"], 288)
        self.assertEqual(summary["confirmation_scored_requests"], 72)
        self.assertEqual(summary["total_scored_requests"], 360)
        self.assertFalse(summary["accuracy_gate_applied"])
        self.assertTrue((run / "report.md").is_file())

    def test_low_score_pipeline_still_reaches_confirmation(self) -> None:
        run, result = self._run(
            MockBackend(answer_map(), mode="constant_wrong")
        )
        self.assertEqual(result["summary"]["total_scored_requests"], 360)
        self.assertTrue((run / "confirmation" / "scores.json").is_file())
        self.assertFalse(result["summary"]["accuracy_gate_applied"])

    def test_top_two_without_baseline_runs_three_confirmation_arms(self) -> None:
        run, result = self._run(SelectiveMockBackend(answer_map()))
        self.assertEqual(
            set(result["summary"]["selection_top2"]),
            {
                "r896__salient__operational",
                "r448__salient__operational",
            },
        )
        self.assertEqual(len(result["summary"]["confirmation_conditions"]), 3)
        self.assertIn(
            "r448__legacy__legacy",
            result["summary"]["confirmation_conditions"],
        )
        self.assertEqual(result["summary"]["confirmation_scored_requests"], 108)
        self.assertEqual(result["summary"]["total_scored_requests"], 396)

    def test_resume_does_not_overwrite_completed_raw_outputs(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="switchdoor-resume-test.")
        self.addCleanup(temporary.cleanup)
        run = Path(temporary.name) / "run"
        backend = MockBackend(answer_map(), mode="oracle")
        execute_experiment(
            backend=backend,
            prepared_root=prepared_root(),
            run_root=run,
        )
        raw_files = sorted((run / "selection" / "raw").glob("*.json"))
        before = {path.name: path.stat().st_mtime_ns for path in raw_files}
        execute_experiment(
            backend=backend,
            prepared_root=prepared_root(),
            run_root=run,
        )
        after = {path.name: path.stat().st_mtime_ns for path in raw_files}
        self.assertEqual(before, after)
        self.assertEqual(len(raw_files), 288)

    def test_resume_reuses_nondeterministic_warmup_evidence(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="switchdoor-warmup-resume.")
        self.addCleanup(temporary.cleanup)
        run = Path(temporary.name) / "run"
        backend = CountingMockBackend(answer_map())
        execute_experiment(
            backend=backend,
            prepared_root=prepared_root(),
            run_root=run,
        )
        self.assertEqual(backend.generate_count, 362)
        execute_experiment(
            backend=backend,
            prepared_root=prepared_root(),
            run_root=run,
        )
        self.assertEqual(backend.generate_count, 362)


if __name__ == "__main__":
    unittest.main()
