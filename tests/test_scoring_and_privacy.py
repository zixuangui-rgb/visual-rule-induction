"""Strict parser and public/private data-boundary tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from support import protocol_copy

from switchdoor_mvp.evaluation import (
    build_rgb_messages,
    validate_public_episode,
)
from switchdoor_mvp.generator import build_formal_groups
from switchdoor_mvp.scoring import RuleParseError, parse_rule_completion


ONE_GROUP = {
    "calibration": 1,
    "train": 0,
    "dev": 0,
    "final": 0,
}


def recursive_keys(value: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key))
            keys.update(recursive_keys(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            keys.update(recursive_keys(child))
    return keys


class StrictParserTests(unittest.TestCase):
    def test_accepts_only_a_semantically_valid_two_field_json_object(self) -> None:
        parsed = parse_rule_completion(
            ' { "door_response": "toggle", '
            '"switch_mapping": "same_color" } \n'
        )
        self.assertEqual(parsed.config_id, "C1")

    def test_rejects_repairs_prose_fences_extra_fields_and_multiple_values(self) -> None:
        invalid = (
            "",
            "The answer is "
            '{"switch_mapping":"same_color","door_response":"toggle"}',
            '```json\n{"switch_mapping":"same_color","door_response":"toggle"}\n```',
            '{"switch_mapping":"same_color","door_response":"toggle","confidence":1}',
            '{"switch_mapping":"same_color"}',
            '["same_color", "toggle"]',
            '{"switch_mapping":"same_color","door_response":"unknown"}',
            '{"switch_mapping":"same_color","door_response":"toggle"}'
            '{"switch_mapping":"same_color","door_response":"toggle"}',
            "{'switch_mapping':'same_color','door_response':'toggle'}",
        )
        for completion in invalid:
            with self.subTest(completion=completion):
                with self.assertRaises(RuleParseError):
                    parse_rule_completion(completion)


class PublicPrivateBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = protocol_copy()
        cls.episode = build_formal_groups(
            cls.protocol,
            group_counts=ONE_GROUP,
        )[0].episodes[0]

    def test_public_record_does_not_contain_labels_trace_group_or_split(self) -> None:
        frame_paths = [
            f"frames/{index:02d}.png" for index in range(len(self.episode.states))
        ]
        public = self.episode.public_dict(frame_paths)
        forbidden = {
            "scenario_group_id",
            "split",
            "rule",
            "rule_config_id",
            "ground_truth_rule",
            "ground_truth_rule_json",
            "symbolic_state_trace",
            "private_probe_set",
            "seed",
            "template_name",
        }
        self.assertTrue(forbidden.isdisjoint(recursive_keys(public)))
        serialized = json.dumps(public, sort_keys=True)
        self.assertNotIn(self.episode.rule.config_id, serialized)
        self.assertNotIn(self.episode.rule.switch_mapping.value, serialized)
        self.assertNotIn(self.episode.rule.door_response.value, serialized)

    def test_labels_and_private_audit_data_are_separate_records(self) -> None:
        label = self.episode.label_dict()
        private = self.episode.private_dict()
        self.assertEqual(set(label), {"episode_id", "target"})
        self.assertIn("ground_truth_rule", private)
        self.assertIn("symbolic_state_trace", private)
        self.assertIn("scenario_group_id", private)
        self.assertNotIn("target", self.episode.public_dict(
            [f"f{index}.png" for index in range(len(self.episode.states))]
        ))

    def test_public_validator_rejects_private_fields_and_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            public_root = Path(temporary) / "public"
            frames = public_root / "frames"
            frames.mkdir(parents=True)
            paths: list[str] = []
            for index in range(len(self.episode.states)):
                path = frames / f"{index:02d}.png"
                path.write_bytes(b"not-a-real-png-needed-for-path-validation")
                paths.append(str(path.relative_to(public_root)))
            row = self.episode.public_dict(paths)
            validated = validate_public_episode(row, public_root=public_root)
            self.assertEqual(validated["episode_id"], self.episode.episode_id)

            contaminated = dict(row)
            contaminated["ground_truth_rule"] = self.episode.rule.public_rule()
            with self.assertRaises(ValueError):
                validate_public_episode(contaminated, public_root=public_root)

            escaped = self.episode.public_dict(paths)
            escaped["input"]["frame_paths"][0] = "../private/answer.json"
            with self.assertRaises((ValueError, FileNotFoundError)):
                validate_public_episode(escaped, public_root=public_root)

    def test_prompt_text_never_contains_loader_paths_or_episode_metadata(self) -> None:
        paths = [
            f"/public/opaque/{index:02d}.png"
            for index in range(len(self.episode.states))
        ]
        messages = build_rgb_messages(
            prompt_text="Infer the hidden rule.",
            frame_paths=paths,
            actions=[action.value for action in self.episode.actions],
        )
        content = messages[0]["content"]
        text = "\n".join(
            item["text"] for item in content if item["type"] == "text"
        )
        for path in paths:
            self.assertNotIn(path, text)
        self.assertNotIn(self.episode.episode_id, text)
        self.assertNotIn(self.episode.scenario_group_id, text)
        self.assertNotIn(self.episode.rule.config_id, text)
        self.assertEqual(
            [item["path"] for item in content if item["type"] == "image"],
            paths,
        )


if __name__ == "__main__":
    unittest.main()
