"""Frozen final request order and cross-condition alignment."""

from __future__ import annotations

from collections import Counter
import unittest

from support import protocol_copy

from switchdoor_mvp.controls import build_final_control_records
from switchdoor_mvp.dataset import _final_group_block_order
from switchdoor_mvp.generator import build_formal_groups


class FinalRunOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = protocol_copy()
        cls.groups = build_formal_groups(
            cls.protocol,
            group_counts={
                "calibration": 0,
                "train": 0,
                "dev": 0,
                "final": 32,
            },
        )
        cls.episodes = tuple(
            episode for group in cls.groups for episode in group.episodes
        )
        cls.seed = int(cls.protocol["data"]["seeds"]["run_order"])
        cls.ordered = _final_group_block_order(cls.episodes, seed=cls.seed)

    def test_order_is_deterministic_and_group_blocked(self) -> None:
        repeated = _final_group_block_order(self.episodes, seed=self.seed)
        changed_seed = _final_group_block_order(
            self.episodes,
            seed=self.seed + 1,
        )
        self.assertEqual(
            [row.episode_id for row in repeated],
            [row.episode_id for row in self.ordered],
        )
        self.assertNotEqual(
            [row.scenario_group_id for row in changed_seed[::4]],
            [row.scenario_group_id for row in self.ordered[::4]],
        )
        self.assertEqual(len(self.ordered), 128)
        for start in range(0, len(self.ordered), 4):
            block = self.ordered[start : start + 4]
            self.assertEqual(len({row.scenario_group_id for row in block}), 1)
            self.assertEqual(
                {row.rule.config_id for row in block},
                {"C0", "C1", "C2", "C3"},
            )

    def test_each_rule_occupies_each_temporal_slot_exactly_eight_times(self) -> None:
        by_slot = {
            slot: Counter(
                self.ordered[group_start + slot].rule.config_id
                for group_start in range(0, len(self.ordered), 4)
            )
            for slot in range(4)
        }
        expected = Counter({"C0": 8, "C1": 8, "C2": 8, "C3": 8})
        self.assertEqual(by_slot, {slot: expected for slot in range(4)})

    def test_every_control_preserves_the_same_frozen_recipient_order(self) -> None:
        records = build_final_control_records(
            self.ordered,
            seed=int(self.protocol["data"]["seeds"]["controls"]),
        )
        expected = [row.episode_id for row in self.ordered]
        conditions = tuple(self.protocol["controls"]["conditions"])
        self.assertEqual(len(records), len(expected) * len(conditions))
        for condition in conditions:
            with self.subTest(condition=condition):
                actual = [
                    str(row["episode_id"])
                    for row in records
                    if row["condition"] == condition
                ]
                self.assertEqual(actual, expected)

    def test_incomplete_final_group_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            _final_group_block_order(self.episodes[:-1], seed=self.seed)


if __name__ == "__main__":
    unittest.main()
