"""Cross-check prompts, schemas, parsers, and finite completion vocabularies."""

from __future__ import annotations

import json
import re
import unittest

from support import EXPERIMENT_ROOT, protocol_copy

from switchdoor_mvp.contracts import CANONICAL_RULE_COMPLETIONS
from switchdoor_mvp.evaluation import (
    PERCEPTION_COMPLETIONS,
    TEMPORAL_COMPLETIONS,
    canonical_perception_completion,
    canonical_temporal_completion,
)
from switchdoor_mvp.scoring import (
    parse_perception_completion,
    parse_rule_completion,
    parse_temporal_completion,
)


class PromptAndCompletionContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = protocol_copy()

    def test_every_finite_completion_roundtrips_through_the_strict_parser(
        self,
    ) -> None:
        for completion in CANONICAL_RULE_COMPLETIONS:
            self.assertEqual(
                json.loads(completion),
                parse_rule_completion(completion).public_rule(),
            )
        for completion in PERCEPTION_COMPLETIONS:
            parsed = parse_perception_completion(completion)
            self.assertEqual(
                canonical_perception_completion(parsed),
                completion,
            )
        for completion in TEMPORAL_COMPLETIONS:
            parsed = parse_temporal_completion(completion)
            self.assertEqual(
                canonical_temporal_completion(parsed),
                completion,
            )

    def test_rule_prompts_enumerate_each_and_only_each_valid_answer_once(
        self,
    ) -> None:
        for key in ("rule_rgb", "rule_oracle"):
            prompt = (
                EXPERIMENT_ROOT / self.protocol["prompts"][key]
            ).read_text(encoding="utf-8")
            self.assertNotIn("same_color|cross_color", prompt)
            self.assertNotIn("open_only|toggle", prompt)
            json_lines = tuple(
                line
                for line in prompt.splitlines()
                if line.startswith("{")
            )
            self.assertEqual(json_lines, CANONICAL_RULE_COMPLETIONS)
            self.assertTrue(
                all(prompt.count(completion) == 1 for completion in json_lines)
            )

    def test_calibration_prompt_examples_are_registered_completions(self) -> None:
        fixtures = (
            ("perception", PERCEPTION_COMPLETIONS, parse_perception_completion),
            ("temporal", TEMPORAL_COMPLETIONS, parse_temporal_completion),
        )
        for prompt_key, completions, parser in fixtures:
            prompt = (
                EXPERIMENT_ROOT / self.protocol["prompts"][prompt_key]
            ).read_text(encoding="utf-8")
            self.assertNotIn("|", prompt)
            examples = re.findall(r"(?m)^\{.*\}$", prompt)
            self.assertEqual(len(examples), 1)
            parser(examples[0])
            self.assertIn(examples[0], completions)

    def test_machine_schemas_match_the_frozen_task_fields(self) -> None:
        perception = json.loads(
            (
                EXPERIMENT_ROOT
                / self.protocol["prompts"]["perception_schema"]
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            perception["required"],
            ["agent_on_switch", "red_door", "blue_door"],
        )
        self.assertFalse(perception["additionalProperties"])
        self.assertEqual(
            set(perception["properties"]),
            {"agent_on_switch", "red_door", "blue_door"},
        )

        temporal = json.loads(
            (
                EXPERIMENT_ROOT
                / self.protocol["prompts"]["temporal_schema"]
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(temporal["required"], ["transitions"])
        self.assertFalse(temporal["additionalProperties"])
        self.assertEqual(
            temporal["properties"]["transitions"]["minItems"],
            2,
        )
        self.assertEqual(
            temporal["properties"]["transitions"]["maxItems"],
            2,
        )
        self.assertEqual(
            set(temporal["$defs"]["transition"]["properties"]),
            {"agent_moved", "red_door_change", "blue_door_change"},
        )

        next_state = json.loads(
            (
                EXPERIMENT_ROOT
                / self.protocol["prompts"]["next_state_schema"]
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            next_state["required"],
            ["agent", "red_door", "blue_door", "terminated"],
        )
        self.assertEqual(
            next_state["properties"]["agent"]["required"],
            ["row", "col"],
        )
        self.assertFalse(next_state["additionalProperties"])
        self.assertFalse(
            next_state["properties"]["agent"]["additionalProperties"]
        )

    def test_rule_use_prompt_names_the_exact_input_and_output_shapes(self) -> None:
        prompt = (
            EXPERIMENT_ROOT / self.protocol["prompts"]["rule_use"]
        ).read_text(encoding="utf-8")
        for token in (
            "doors.red",
            "doors.blue",
            "red_door",
            "blue_door",
            "agent",
            "row",
            "col",
            "terminated",
        ):
            self.assertIn(token, prompt)
        self.assertNotIn("column", prompt)
        self.assertEqual(re.findall(r"(?m)^\{.*\}$", prompt), [])


if __name__ == "__main__":
    unittest.main()
