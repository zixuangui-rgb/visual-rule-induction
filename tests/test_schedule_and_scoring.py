from __future__ import annotations

from collections import Counter
import json
import unittest

from switchdoor_state_eval.common import read_jsonl
from switchdoor_state_eval.contracts import all_conditions
from switchdoor_state_eval.dataset import _assert_schedule_balance
from switchdoor_state_eval.scoring import (
    PredictionParseError,
    confirmation_condition_ids,
    parse_prediction,
    rank_condition_scores,
)

from support import prepared_root


class ScheduleAndScoringTests(unittest.TestCase):
    def test_selection_schedule_is_complete_and_position_balanced(self) -> None:
        rows = read_jsonl(prepared_root() / "schedules" / "selection.jsonl")
        self.assertEqual(len(rows), 288)
        self.assertEqual(len({row["request_id"] for row in rows}), 288)
        by_scene = Counter(row["scene_id"] for row in rows)
        self.assertEqual(set(by_scene.values()), {8})
        by_condition_position: dict[str, Counter[int]] = {}
        for row in rows:
            by_condition_position.setdefault(
                row["condition_id"], Counter()
            )[row["within_block_position"]] += 1
        self.assertEqual(
            set(by_condition_position),
            {condition.condition_id for condition in all_conditions()},
        )
        for counts in by_condition_position.values():
            self.assertEqual(set(counts), set(range(8)))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_schedule_balance_rejects_duplicate_condition_within_scene(self) -> None:
        rows = [
            dict(row)
            for row in read_jsonl(
                prepared_root() / "schedules" / "selection.jsonl"
            )
        ]
        first_scene = rows[0]["scene_id"]
        block = [row for row in rows if row["scene_id"] == first_scene]
        block[1]["condition_id"] = block[0]["condition_id"]
        with self.assertRaisesRegex(ValueError, "cover every condition"):
            _assert_schedule_balance(
                rows,
                scene_count=36,
                condition_count=8,
            )

    def test_strict_parser_accepts_spacing_and_key_order(self) -> None:
        parsed = parse_prediction(
            '{"blue_door":"open", "agent_on_switch":"none",'
            ' "red_door":"closed"}'
        )
        self.assertEqual(
            parsed,
            {
                "agent_on_switch": "none",
                "red_door": "closed",
                "blue_door": "open",
            },
        )

    def test_strict_parser_rejects_repairs_and_duplicate_keys(self) -> None:
        invalid = (
            'answer: {"agent_on_switch":"red","red_door":"open","blue_door":"closed"}',
            '{"agent_on_switch":"red","agent_on_switch":"blue",'
            '"red_door":"open","blue_door":"closed"}',
            '{"agent_on_switch":"red","red_door":"open","blue_door":"closed","x":1}',
            '{"agent_on_switch":"red","red_door":"maybe","blue_door":"closed"}',
        )
        for raw in invalid:
            with self.subTest(raw=raw):
                with self.assertRaises(PredictionParseError):
                    parse_prediction(raw)

    def test_confirmation_policy_deduplicates_baseline(self) -> None:
        ranking_with_baseline = [
            {"condition_id": "r448__legacy__legacy"},
            {"condition_id": "r896__salient__operational"},
        ]
        self.assertEqual(
            confirmation_condition_ids(ranking_with_baseline),
            (
                "r448__legacy__legacy",
                "r896__salient__operational",
            ),
        )
        ranking_without_baseline = [
            {"condition_id": "r896__salient__operational"},
            {"condition_id": "r448__salient__operational"},
        ]
        self.assertEqual(
            confirmation_condition_ids(ranking_without_baseline),
            (
                "r896__salient__operational",
                "r448__salient__operational",
                "r448__legacy__legacy",
            ),
        )

    def test_ranking_tie_break_is_deterministic(self) -> None:
        scores = []
        for condition_id in (
            "r896__salient__operational",
            "r448__legacy__legacy",
        ):
            condition = next(
                item
                for item in all_conditions()
                if item.condition_id == condition_id
            )
            scores.append(
                {
                    "condition": condition.to_dict(),
                    "full_state_exact_count": 10,
                    "door_joint_exact_count": 20,
                    "worst_field_correct_count": 25,
                    "door_counterfactual_strict_count": 12,
                    "processor_runtime": {
                        "mean_visual_token_count": (
                            196 if condition.resolution == 448 else 784
                        )
                    },
                    "prompt_utf8_bytes": 100,
                }
            )
        ranking = rank_condition_scores(scores)
        self.assertEqual(
            ranking[0]["condition_id"],
            "r448__legacy__legacy",
        )


if __name__ == "__main__":
    unittest.main()
