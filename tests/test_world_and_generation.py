"""Reference-executor and paired scenario-group contract tests."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
import unittest

from support import protocol_copy, simple_world

from switchdoor_mvp.contracts import (
    ALL_RULES,
    RULE_BY_ID,
    Action,
    Color,
    Position,
    WorldSpec,
    WorldState,
)
from switchdoor_mvp.generator import build_formal_groups
from switchdoor_mvp.renderer import render_png_bytes
from switchdoor_mvp.world import compatible_rules, execute, initial_state, step


SMALL_SPLITS = {
    "calibration": 1,
    "train": 1,
    "dev": 1,
    "final": 1,
}


class WorldRuleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = simple_world()
        self.initial = initial_state(self.spec)

    def test_same_color_open_only_opens_and_stays_open(self) -> None:
        rule = RULE_BY_ID["C0"]
        once = step(self.spec, self.initial, Action.INTERACT, rule)
        twice = step(self.spec, once, Action.INTERACT, rule)
        self.assertTrue(once.red_door_open)
        self.assertFalse(once.blue_door_open)
        self.assertEqual(once, twice)

    def test_same_color_toggle_opens_then_closes(self) -> None:
        rule = RULE_BY_ID["C1"]
        once = step(self.spec, self.initial, Action.INTERACT, rule)
        twice = step(self.spec, once, Action.INTERACT, rule)
        self.assertTrue(once.red_door_open)
        self.assertFalse(twice.red_door_open)
        self.assertFalse(twice.blue_door_open)

    def test_cross_color_targets_the_other_door(self) -> None:
        for config_id in ("C2", "C3"):
            with self.subTest(config_id=config_id):
                after = step(
                    self.spec,
                    self.initial,
                    Action.INTERACT,
                    RULE_BY_ID[config_id],
                )
                self.assertFalse(after.red_door_open)
                self.assertTrue(after.blue_door_open)

    def test_interact_off_switch_is_deterministic_noop(self) -> None:
        state = WorldState(agent=Position(4, 2))
        for rule in ALL_RULES:
            with self.subTest(rule=rule.config_id):
                self.assertEqual(
                    step(self.spec, state, Action.INTERACT, rule),
                    state,
                )

    def test_closed_door_blocks_and_open_door_allows_movement(self) -> None:
        closed = WorldState(agent=Position(2, 2))
        blocked = step(self.spec, closed, Action.MOVE_DOWN, RULE_BY_ID["C0"])
        self.assertEqual(blocked.agent, Position(2, 2))
        opened = WorldState(agent=Position(2, 2), red_door_open=True)
        moved = step(self.spec, opened, Action.MOVE_DOWN, RULE_BY_ID["C0"])
        self.assertEqual(moved.agent, Position(3, 2))

    def test_actions_after_termination_are_noops(self) -> None:
        terminated = WorldState(agent=self.spec.goal, terminated=True)
        for action in Action:
            with self.subTest(action=action.value):
                self.assertIs(
                    step(self.spec, terminated, action, RULE_BY_ID["C0"]),
                    terminated,
                )

    def test_static_objects_cannot_overlap_across_types(self) -> None:
        with self.assertRaises(ValueError):
            WorldSpec(
                walls=self.spec.walls,
                switches=self.spec.switches,
                doors=(
                    (Color.RED, self.spec.switch_map[Color.RED]),
                    (Color.BLUE, Position(3, 3)),
                ),
                goal=Position(4, 4),
                agent_start=self.spec.agent_start,
            )
        with self.assertRaises(ValueError):
            WorldSpec(
                walls=self.spec.walls,
                switches=self.spec.switches,
                doors=self.spec.doors,
                goal=self.spec.door_map[Color.RED],
                agent_start=self.spec.agent_start,
            )


class PairedGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = protocol_copy()
        cls.groups = build_formal_groups(
            cls.protocol,
            group_counts=SMALL_SPLITS,
        )

    def test_small_fixture_has_one_group_per_split(self) -> None:
        self.assertEqual(len(self.groups), 4)
        self.assertEqual(
            {group.shell.split for group in self.groups},
            set(SMALL_SPLITS),
        )

    def test_every_group_contains_the_four_rules_exactly_once(self) -> None:
        for group in self.groups:
            with self.subTest(group=group.shell.scenario_group_id):
                self.assertEqual(
                    {episode.rule.config_id for episode in group.episodes},
                    {"C0", "C1", "C2", "C3"},
                )
                self.assertTrue(
                    all(episode.spec == group.shell.spec for episode in group.episodes)
                )
                self.assertTrue(
                    all(
                        episode.actions == group.shell.actions
                        for episode in group.episodes
                    )
                )

    def test_agent_and_interaction_target_are_rule_invariant_at_every_step(self) -> None:
        for group in self.groups:
            episodes = group.episodes
            for state_index in range(len(episodes[0].states)):
                positions = {
                    episode.states[state_index].agent for episode in episodes
                }
                self.assertEqual(
                    len(positions),
                    1,
                    f"agent path diverged in {group.shell.scenario_group_id}",
                )
            for action_index, action in enumerate(group.shell.actions):
                if action is not Action.INTERACT:
                    continue
                colors = {
                    episode.spec.switch_at(episode.states[action_index].agent)
                    for episode in episodes
                }
                self.assertEqual(len(colors), 1)
                self.assertNotEqual(colors, {None})

    def test_terminal_public_state_and_png_are_identical_across_rules(self) -> None:
        for group in self.groups:
            terminal_states = {episode.states[-1] for episode in group.episodes}
            self.assertEqual(
                len(terminal_states),
                1,
                f"terminal state leaked rule in {group.shell.scenario_group_id}",
            )
            terminal_hashes = {
                hashlib.sha256(
                    render_png_bytes(episode.spec, episode.states[-1])
                ).hexdigest()
                for episode in group.episodes
            }
            self.assertEqual(
                len(terminal_hashes),
                1,
                f"terminal pixels leaked rule in {group.shell.scenario_group_id}",
            )

    def test_every_episode_has_exactly_one_compatible_rule(self) -> None:
        for group in self.groups:
            for episode in group.episodes:
                with self.subTest(episode=episode.episode_id):
                    self.assertEqual(
                        compatible_rules(
                            episode.spec,
                            episode.actions,
                            episode.states,
                        ),
                        (episode.rule,),
                    )

    def test_history_lengths_obey_the_frozen_bounds(self) -> None:
        constraints = self.protocol["task"]["history_constraints"]
        for group in self.groups:
            self.assertGreaterEqual(
                len(group.shell.actions),
                constraints["min_actions"],
            )
            self.assertLessEqual(
                len(group.shell.actions),
                constraints["max_actions"],
            )

    def test_generation_is_reproducible_and_split_hashes_are_disjoint(self) -> None:
        repeated = build_formal_groups(
            self.protocol,
            group_counts=SMALL_SPLITS,
        )
        self.assertEqual(
            [
                (
                    group.shell.scenario_group_id,
                    group.shell.split,
                    group.shell.shell_sha256,
                    tuple(episode.states for episode in group.episodes),
                )
                for group in self.groups
            ],
            [
                (
                    group.shell.scenario_group_id,
                    group.shell.split,
                    group.shell.shell_sha256,
                    tuple(episode.states for episode in group.episodes),
                )
                for group in repeated
            ],
        )
        for field in self.protocol["data"]["cross_split_disjoint_keys"]:
            values = [getattr(group.shell, field) for group in self.groups]
            self.assertEqual(
                len(values),
                len(set(values)),
                f"{field} was reused across the four fixture splits",
            )

    def test_generated_states_are_exact_executor_replays(self) -> None:
        for group in self.groups:
            for episode in group.episodes:
                self.assertEqual(
                    execute(episode.spec, episode.actions, episode.rule),
                    episode.states,
                )


class FormalSplitBalanceTests(unittest.TestCase):
    def test_every_registered_nuisance_has_marginal_range_at_most_one(self) -> None:
        protocol = protocol_copy()
        groups = build_formal_groups(protocol)
        all_levels = {
            key: {
                json.dumps(
                    group.shell.private_dict()[key],
                    sort_keys=True,
                )
                for group in groups
            }
            for key in protocol["data"]["repeated_nuisance_balance_keys"]
        }
        for split in protocol["data"]["splits"]:
            shells = [
                group.shell for group in groups if group.shell.split == split
            ]
            for key, levels in all_levels.items():
                counts = Counter(
                    json.dumps(
                        shell.private_dict()[key],
                        sort_keys=True,
                    )
                    for shell in shells
                )
                values = [counts[level] for level in levels]
                with self.subTest(split=split, nuisance=key):
                    self.assertLessEqual(max(values) - min(values), 1)


if __name__ == "__main__":
    unittest.main()
