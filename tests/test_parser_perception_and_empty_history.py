"""Strict JSON edges, seven-field perception, and final-frame controls."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from switchdoor_mvp.evaluation import validate_public_episode
from switchdoor_mvp.scoring import (
    NextStateParseError,
    PerceptionParseError,
    RuleParseError,
    parse_next_state_completion,
    parse_perception_completion,
    parse_rule_completion,
    score_perception_predictions,
)


PERCEPTION_TARGET = {
    "agent": {"row": 1, "col": 1},
    "red_switch": {"row": 2, "col": 2},
    "blue_switch": {"row": 2, "col": 3},
    "red_door": {"row": 3, "col": 2, "state": "closed"},
    "blue_door": {"row": 3, "col": 3, "state": "open"},
}


class StrictJSONEdgeTests(unittest.TestCase):
    def test_duplicate_keys_are_rejected_by_all_three_parsers(self) -> None:
        cases = (
            (
                RuleParseError,
                parse_rule_completion,
                '{"switch_mapping":"same_color",'
                '"switch_mapping":"cross_color","door_response":"toggle"}',
            ),
            (
                PerceptionParseError,
                parse_perception_completion,
                '{"agent":{"row":1,"row":2,"col":1},'
                '"red_switch":{"row":2,"col":2},'
                '"blue_switch":{"row":2,"col":3},'
                '"red_door":{"row":3,"col":2,"state":"closed"},'
                '"blue_door":{"row":3,"col":3,"state":"open"}}',
            ),
            (
                NextStateParseError,
                parse_next_state_completion,
                '{"agent":{"row":1,"col":1},"red_door":"open",'
                '"blue_door":"closed","terminated":false,"terminated":true}',
            ),
        )
        for error, parser, raw_text in cases:
            with self.subTest(parser=parser.__name__):
                with self.assertRaises(error):
                    parser(raw_text)

    def test_nan_and_infinity_are_rejected_by_all_three_parsers(self) -> None:
        cases = (
            (
                RuleParseError,
                parse_rule_completion,
                '{"switch_mapping":NaN,"door_response":"toggle"}',
            ),
            (
                PerceptionParseError,
                parse_perception_completion,
                '{"agent":{"row":NaN,"col":1},'
                '"red_switch":{"row":2,"col":2},'
                '"blue_switch":{"row":2,"col":3},'
                '"red_door":{"row":3,"col":2,"state":"closed"},'
                '"blue_door":{"row":3,"col":3,"state":"open"}}',
            ),
            (
                NextStateParseError,
                parse_next_state_completion,
                '{"agent":{"row":1,"col":1},"red_door":"open",'
                '"blue_door":"closed","terminated":Infinity}',
            ),
        )
        for error, parser, raw_text in cases:
            with self.subTest(parser=parser.__name__):
                with self.assertRaises(error):
                    parser(raw_text)


class PerceptionScoringTests(unittest.TestCase):
    def test_scoring_uses_exactly_seven_fields_and_keeps_parse_failures(
        self,
    ) -> None:
        wrong_red_state = {
            **PERCEPTION_TARGET,
            "red_door": {
                **PERCEPTION_TARGET["red_door"],
                "state": "open",
            },
        }
        labels = [
            {"fixture_id": fixture_id, "target": PERCEPTION_TARGET}
            for fixture_id in ("correct", "one-wrong", "invalid")
        ]
        predictions = [
            {
                "fixture_id": "correct",
                "raw_text": json.dumps(PERCEPTION_TARGET),
            },
            {
                "fixture_id": "one-wrong",
                "raw_text": json.dumps(wrong_red_state),
            },
            {"fixture_id": "invalid", "raw_text": "not-json"},
        ]
        score = score_perception_predictions(
            prediction_rows=predictions,
            label_rows=labels,
        )
        expected_fields = {
            "agent_pos",
            "red_switch_pos",
            "blue_switch_pos",
            "red_door_pos",
            "red_door_state",
            "blue_door_pos",
            "blue_door_state",
        }
        self.assertEqual(set(score.field_correct), expected_fields)
        self.assertEqual(score.total, 3)
        self.assertEqual(score.parse_count, 2)
        self.assertEqual(score.exact_count, 1)
        self.assertEqual(score.field_correct["red_door_state"], 1)
        for field in expected_fields - {"red_door_state"}:
            self.assertEqual(score.field_correct[field], 2)


class EmptyHistoryControlTests(unittest.TestCase):
    def test_final_frame_only_allows_zero_actions_but_normal_history_rejects_it(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            public_root = Path(temporary) / "public"
            frame = public_root / "frames" / "only.png"
            frame.parent.mkdir(parents=True)
            frame.write_bytes(b"fixture")
            row = {
                "schema_version": "switchdoor-rgb-v1",
                "episode_id": "opaque-episode",
                "input": {
                    "frame_paths": ["frames/only.png"],
                    "actions": [],
                },
            }
            with self.assertRaises(ValueError):
                validate_public_episode(row, public_root=public_root)
            validated = validate_public_episode(
                row,
                public_root=public_root,
                allow_empty_history=True,
            )
            self.assertEqual(validated["input"]["actions"], [])
            self.assertEqual(len(validated["input"]["frame_paths"]), 1)


if __name__ == "__main__":
    unittest.main()
