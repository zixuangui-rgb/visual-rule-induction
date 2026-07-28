from __future__ import annotations

import unittest

from switchdoor_state_eval.contracts import all_conditions, all_joint_targets
from switchdoor_state_eval.protocol import (
    BASELINE_CONDITION_ID,
    MODEL_ID,
    MODEL_REVISION,
    load_protocol,
)


class ProtocolTests(unittest.TestCase):
    def test_frozen_model_and_no_accuracy_gate(self) -> None:
        protocol = load_protocol()
        self.assertEqual(protocol["model"]["model_id"], MODEL_ID)
        self.assertEqual(protocol["model"]["revision"], MODEL_REVISION)
        self.assertFalse(protocol["generation"]["thinking"])
        self.assertFalse(protocol["generation"]["do_sample"])
        self.assertEqual(protocol["execution"]["accuracy_or_parse_thresholds"], [])
        self.assertFalse(protocol["execution"]["stop_on_low_model_score"])
        self.assertFalse(protocol["model"]["adapter_allowed"])

    def test_complete_two_by_two_by_two_matrix(self) -> None:
        conditions = all_conditions()
        self.assertEqual(len(conditions), 8)
        self.assertEqual(len({condition.condition_id for condition in conditions}), 8)
        self.assertIn(
            BASELINE_CONDITION_ID,
            {condition.condition_id for condition in conditions},
        )
        self.assertEqual(
            {
                (
                    condition.resolution,
                    condition.renderer,
                    condition.prompt,
                )
                for condition in conditions
            },
            {
                (resolution, renderer, prompt)
                for resolution in (448, 896)
                for renderer in ("legacy", "salient")
                for prompt in ("legacy", "operational")
            },
        )

    def test_joint_label_space_has_twelve_states(self) -> None:
        targets = all_joint_targets()
        self.assertEqual(len(targets), 12)
        self.assertEqual(
            len(
                {
                    (
                        row["agent_on_switch"],
                        row["red_door"],
                        row["blue_door"],
                    )
                    for row in targets
                }
            ),
            12,
        )

    def test_operational_prompt_has_no_answer_valued_json_example(self) -> None:
        from switchdoor_state_eval.common import experiment_root

        prompt = (
            experiment_root() / "prompts" / "operational.txt"
        ).read_text(encoding="utf-8")
        self.assertNotIn('{"agent_on_switch"', prompt)
        self.assertIn("CLOSED", prompt)
        self.assertIn("OPEN", prompt)
        self.assertIn("independently", prompt)


if __name__ == "__main__":
    unittest.main()
