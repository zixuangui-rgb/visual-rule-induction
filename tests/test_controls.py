"""Frozen negative-control construction contracts."""

from __future__ import annotations

import unittest

from support import protocol_copy

from switchdoor_mvp.contracts import Action
from switchdoor_mvp.generator import build_formal_groups


TWELVE_FINAL_GROUPS = {
    "calibration": 0,
    "train": 0,
    "dev": 0,
    "final": 12,
}


class ControlConstructionTests(unittest.TestCase):
    def test_action_corruption_is_deterministic_non_identity_permutation(self) -> None:
        from switchdoor_mvp.controls import non_identity_action_corruption

        actions = (
            Action.INTERACT,
            Action.INTERACT,
            Action.MOVE_RIGHT,
            Action.INTERACT,
        )
        first = non_identity_action_corruption(actions, seed=7)
        second = non_identity_action_corruption(actions, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(actions))
        self.assertCountEqual(first, actions)
        self.assertNotEqual(first, actions)
        changed = sum(left != right for left, right in zip(actions, first, strict=True))
        self.assertGreaterEqual(changed, 2)

    def test_all_identical_actions_fail_closed(self) -> None:
        from switchdoor_mvp.controls import non_identity_action_corruption

        with self.assertRaises(ValueError):
            non_identity_action_corruption(
                (Action.INTERACT, Action.INTERACT, Action.INTERACT),
                seed=7,
            )

    def test_group_derangement_is_a_deterministic_bijection_without_fixed_points(
        self,
    ) -> None:
        from switchdoor_mvp.controls import build_group_derangement

        group_ids = tuple(f"group-{index}" for index in range(8))
        first = build_group_derangement(group_ids, seed=11)
        second = build_group_derangement(group_ids, seed=11)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(group_ids))
        self.assertEqual(set(first.values()), set(group_ids))
        self.assertTrue(all(recipient != donor for recipient, donor in first.items()))
        with self.assertRaises(ValueError):
            build_group_derangement(("only-group",), seed=11)

    def test_cross_episode_donor_map_is_matched_bijective_and_rule_wrong(
        self,
    ) -> None:
        from switchdoor_mvp.controls import build_cross_episode_donor_map

        groups = build_formal_groups(
            protocol_copy(),
            group_counts=TWELVE_FINAL_GROUPS,
        )
        episodes = [
            episode
            for group in groups
            for episode in group.episodes
        ]
        by_id = {episode.episode_id: episode for episode in episodes}
        mapping = build_cross_episode_donor_map(episodes, seed=19)
        self.assertEqual(set(mapping), set(by_id))
        self.assertEqual(set(mapping.values()), set(by_id))
        for recipient_id, donor_id in mapping.items():
            recipient = by_id[recipient_id]
            donor = by_id[donor_id]
            self.assertNotEqual(
                recipient.scenario_group_id,
                donor.scenario_group_id,
            )
            self.assertNotEqual(
                recipient.rule.config_id,
                donor.rule.config_id,
            )
            self.assertEqual(recipient.template_name, donor.template_name)
            self.assertEqual(len(recipient.actions), len(donor.actions))

    def test_cross_episode_control_uses_the_complete_donor_history(self) -> None:
        from switchdoor_mvp.controls import build_final_control_records

        groups = build_formal_groups(
            protocol_copy(),
            group_counts=TWELVE_FINAL_GROUPS,
        )
        episodes = tuple(
            episode
            for group in groups
            for episode in group.episodes
        )
        by_id = {episode.episode_id: episode for episode in episodes}
        records = build_final_control_records(episodes, seed=29)
        cross_records = [
            record for record in records if record["condition"] == "cross_episode"
        ]
        self.assertEqual(len(cross_records), len(episodes))
        for record in cross_records:
            recipient = by_id[record["episode_id"]]
            donor = by_id[record["source_episode_id"]]
            self.assertNotEqual(recipient.scenario_group_id, donor.scenario_group_id)
            self.assertNotEqual(recipient.rule, donor.rule)
            self.assertEqual(
                record["frame_indices"],
                list(range(len(donor.states))),
            )
            self.assertEqual(
                record["actions"],
                [action.value for action in donor.actions],
            )

    def test_impossible_cross_episode_panel_fails_closed(self) -> None:
        from switchdoor_mvp.controls import build_cross_episode_donor_map

        group = build_formal_groups(
            protocol_copy(),
            group_counts={
                "calibration": 1,
                "train": 0,
                "dev": 0,
                "final": 0,
            },
        )[0]
        with self.assertRaises(ValueError):
            build_cross_episode_donor_map(group.episodes, seed=23)


if __name__ == "__main__":
    unittest.main()
