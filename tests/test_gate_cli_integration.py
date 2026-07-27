"""Dependency-light integration of evaluator outputs and the v2 CLI surface."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from support import protocol_copy

from switchdoor_mvp.artifacts import read_jsonl, write_jsonl
from switchdoor_mvp.cli import build_parser
from switchdoor_mvp.evaluation import (
    evaluate_perception_manifest,
    evaluate_temporal_manifest,
)
from switchdoor_mvp.model_backend import MockBackend


class GateCliIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.public = self.root / "public"
        self.protocol = protocol_copy()

    def _image(self, relative: str) -> Path:
        path = self.public / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"dependency-light-image-fixture")
        return path

    def test_perception_evaluator_serializes_the_exact_finite_request(self) -> None:
        self._image("perception/fx.png")
        manifest = self.public / "manifests" / "perception.jsonl"
        write_jsonl(
            manifest,
            (
                {
                    "schema_version": "switchdoor-perception-v2",
                    "fixture_id": "fx",
                    "image_path": "perception/fx.png",
                },
            ),
        )
        prompt = self.root / "prompt.txt"
        prompt.write_text("Return the three visible fields.", encoding="utf-8")
        raw = (
            '{"agent_on_switch":"red","red_door":"closed",'
            '"blue_door":"open"}'
        )
        output = self.root / "g3.jsonl"
        evaluate_perception_manifest(
            backend=MockBackend(
                {"perception_calibration.frozen.fx": raw}
            ),
            protocol=self.protocol,
            manifest_path=manifest,
            public_root=self.public,
            prompt_path=prompt,
            output_path=output,
        )
        row = read_jsonl(output)[0]
        self.assertEqual(
            row["schema_version"],
            "switchdoor-prediction-v3-thinking",
        )
        self.assertEqual(row["thinking_mode"], "off")
        self.assertEqual(row["raw_text"], raw)
        self.assertEqual(row["request"]["max_new_tokens"], 160)
        self.assertEqual(len(row["request"]["allowed_completions"]), 12)
        self.assertTrue(row["generation"]["metadata"]["test_only"])

    def test_temporal_evaluator_preserves_frame_action_order(self) -> None:
        for index in range(3):
            self._image(f"temporal/tx/frame_{index:03d}.png")
        manifest = self.public / "manifests" / "temporal.jsonl"
        write_jsonl(
            manifest,
            (
                {
                    "schema_version": "switchdoor-temporal-v2",
                    "fixture_id": "tx",
                    "input": {
                        "frame_paths": [
                            f"temporal/tx/frame_{index:03d}.png"
                            for index in range(3)
                        ],
                        "actions": ["INTERACT", "MOVE_RIGHT"],
                    },
                },
            ),
        )
        prompt = self.root / "temporal-prompt.txt"
        prompt.write_text("Return ordered transitions.", encoding="utf-8")
        target = {
            "transitions": [
                {
                    "agent_moved": False,
                    "red_door_change": "closed_to_open",
                    "blue_door_change": "no_change",
                },
                {
                    "agent_moved": True,
                    "red_door_change": "no_change",
                    "blue_door_change": "no_change",
                },
            ]
        }
        raw = json.dumps(target, separators=(",", ":"))
        output = self.root / "g3t.jsonl"
        evaluate_temporal_manifest(
            backend=MockBackend(
                {"temporal_calibration.frozen.tx": raw}
            ),
            protocol=self.protocol,
            manifest_path=manifest,
            public_root=self.public,
            prompt_path=prompt,
            output_path=output,
        )
        request = read_jsonl(output)[0]["request"]
        text_items = [
            item["text"]
            for item in request["messages"][0]["content"]
            if item["type"] == "text"
        ]
        self.assertIn(
            "Action 0 (transforms Frame 0 into Frame 1): INTERACT",
            text_items,
        )
        self.assertIn(
            "Action 1 (transforms Frame 1 into Frame 2): MOVE_RIGHT",
            text_items,
        )
        self.assertEqual(request["max_new_tokens"], 192)
        self.assertEqual(len(request["allowed_completions"]), 324)

    def test_gate_cli_requires_both_single_frame_and_temporal_evidence(self) -> None:
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "build-gate-attestation",
                    "--release",
                    "/tmp/release",
                    "--model-lock-dir",
                    "/tmp/locks",
                    "--g3-predictions",
                    "/tmp/g3.jsonl",
                    "--g4-calibration-predictions",
                    "/tmp/g4c.jsonl",
                    "--g4-dev-predictions",
                    "/tmp/g4d.jsonl",
                    "--output",
                    "/tmp/out.json",
                ]
            )
        parsed = parser.parse_args(
            [
                "build-gate-attestation",
                "--release",
                "/tmp/release",
                "--model-lock-dir",
                "/tmp/locks",
                "--g3-predictions",
                "/tmp/g3.jsonl",
                "--g3t-predictions",
                "/tmp/g3t.jsonl",
                "--g4-calibration-predictions",
                "/tmp/g4c.jsonl",
                "--g4-dev-predictions",
                "/tmp/g4d.jsonl",
                "--output",
                "/tmp/out.json",
            ]
        )
        self.assertEqual(parsed.g3t_predictions, Path("/tmp/g3t.jsonl"))


if __name__ == "__main__":
    unittest.main()
