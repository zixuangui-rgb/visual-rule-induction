"""Deterministic rendering and private behavioral-probe tests."""

from __future__ import annotations

import hashlib
import unittest

from support import protocol_copy

from switchdoor_mvp.contracts import ALL_RULES, Color
from switchdoor_mvp.generator import build_formal_groups
from switchdoor_mvp.probes import (
    build_private_probes,
    probe_score,
    probe_set_sha256,
    probes_detect_every_wrong_rule,
    transition_input_signature,
    visible_transition_input_signatures,
)
from switchdoor_mvp.renderer import (
    load_renderer_config,
    render_png_bytes,
    switch_visibility_report,
)
from switchdoor_mvp.world import reachable_states, step


ONE_GROUP = {
    "calibration": 1,
    "train": 0,
    "dev": 0,
    "final": 0,
}


class RendererAndProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = protocol_copy()
        cls.group = build_formal_groups(
            cls.protocol,
            group_counts=ONE_GROUP,
        )[0]

    def test_renderer_is_byte_deterministic_and_png_has_no_metadata_chunks(self) -> None:
        episode = self.group.episodes[0]
        first = render_png_bytes(episode.spec, episode.states[0])
        second = render_png_bytes(episode.spec, episode.states[0])
        self.assertEqual(first, second)
        self.assertTrue(first.startswith(b"\x89PNG\r\n\x1a\n"))
        for forbidden_chunk in (b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"):
            self.assertNotIn(forbidden_chunk, first)

    def test_terminal_png_hash_is_shared_by_all_four_rules(self) -> None:
        hashes = {
            hashlib.sha256(
                render_png_bytes(episode.spec, episode.states[-1])
            ).hexdigest()
            for episode in self.group.episodes
        }
        self.assertEqual(len(hashes), 1)

    def test_each_episode_gets_exactly_four_reachable_deterministic_probes(self) -> None:
        expected = int(self.protocol["probes"]["private_probes_per_episode"])
        for episode in self.group.episodes:
            with self.subTest(rule=episode.rule.config_id):
                first = build_private_probes(
                    episode,
                    self.protocol,
                )
                second = build_private_probes(
                    episode,
                    self.protocol,
                )
                self.assertEqual(len(first), expected)
                self.assertEqual(
                    len({probe.probe_id for probe in first}),
                    expected,
                )
                self.assertEqual(probe_set_sha256(first), probe_set_sha256(second))
                signatures = {
                    transition_input_signature(
                        episode.spec,
                        probe.before,
                        probe.action,
                    )
                    for probe in first
                }
                self.assertEqual(
                    signatures,
                    {probe.transition_input_signature for probe in first},
                )
                self.assertTrue(
                    signatures.isdisjoint(
                        visible_transition_input_signatures(episode)
                    )
                )
                reachable = reachable_states(episode.spec, episode.rule)
                self.assertTrue(
                    all(
                        probe.before in reachable
                        and not probe.before.terminated
                        for probe in first
                    )
                )

    def test_probes_accept_gold_and_reject_every_wrong_rule(self) -> None:
        for episode in self.group.episodes:
            probes = build_private_probes(
                episode,
                self.protocol,
            )
            self.assertTrue(
                probes_detect_every_wrong_rule(
                    episode.spec,
                    episode.rule,
                    probes,
                )
            )
            expected = len(probes)
            self.assertEqual(
                probe_score(episode.spec, episode.rule, probes),
                (expected, expected),
            )
            for candidate in ALL_RULES:
                if candidate == episode.rule:
                    continue
                with self.subTest(
                    gold=episode.rule.config_id,
                    wrong=candidate.config_id,
                ):
                    correct, total = probe_score(
                        episode.spec,
                        candidate,
                        probes,
                    )
                    self.assertEqual(total, expected)
                    self.assertLessEqual(
                        correct,
                        int(
                            self.protocol["probes"][
                                "maximum_wrong_rule_correct"
                            ]
                        ),
                    )

    def test_occupied_switch_color_halo_exceeds_the_frozen_minimum(self) -> None:
        for color in ("red", "blue"):
            report = switch_visibility_report(
                self.group.shell.spec,
                Color(color),
            )
            self.assertGreaterEqual(
                report["occupied_color_pixels"],
                self.protocol["renderer"][
                    "minimum_occupied_switch_visible_color_pixels"
                ],
            )

    def test_old_style_occlusion_fails_the_visibility_threshold(self) -> None:
        config = load_renderer_config()
        config["geometry"] = dict(config["geometry"])
        config["geometry"]["agent_radius"] = config["geometry"][
            "switch_color_radius"
        ]
        report = switch_visibility_report(
            self.group.shell.spec,
            Color.RED,
            config,
        )
        self.assertLess(
            report["occupied_visible_fraction"],
            self.protocol["renderer"][
                "minimum_occupied_switch_visible_color_fraction"
            ],
        )

    def test_probe_panel_pairwise_distinguishes_all_rules(self) -> None:
        reference_episode = self.group.episodes[0]
        probes = build_private_probes(
            reference_episode,
            self.protocol,
        )
        for left_index, left in enumerate(ALL_RULES):
            for right in ALL_RULES[left_index + 1 :]:
                with self.subTest(left=left.config_id, right=right.config_id):
                    self.assertTrue(
                        any(
                            step(
                                reference_episode.spec,
                                probe.before,
                                probe.action,
                                left,
                            )
                            != step(
                                reference_episode.spec,
                                probe.before,
                                probe.action,
                                right,
                            )
                            for probe in probes
                        )
                    )


if __name__ == "__main__":
    unittest.main()
