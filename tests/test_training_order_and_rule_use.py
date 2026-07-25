"""Group-block LoRA ordering and executable rule-use subset contracts."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import tempfile
import unittest

from support import protocol_copy

from switchdoor_mvp.contracts import (
    Action,
    Position,
    WorldState,
    rule_from_mapping,
)
from switchdoor_mvp.dataset import _build_rule_use_subset
from switchdoor_mvp.generator import build_formal_groups
from switchdoor_mvp.model_backend import BackendError
from switchdoor_mvp.probes import (
    transition_input_signature,
    visible_transition_input_signatures,
)
from switchdoor_mvp.training import (
    SFTExample,
    _save_adapter_checkpoint,
    build_group_block_data_order,
)
from switchdoor_mvp.world import step


def example(group: str, config_id: str) -> SFTExample:
    return SFTExample(
        episode_id=f"{group}-{config_id}",
        scenario_group_id=group,
        config_id=config_id,
        user_messages=(),
        target_text="{}",
    )


def state_from_mapping(value) -> WorldState:
    doors = value["doors"]
    return WorldState(
        agent=Position(**value["agent"]),
        red_door_open=doors["red"] == "open",
        blue_door_open=doors["blue"] == "open",
        terminated=value["terminated"],
    )


class GroupBlockOrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.examples = tuple(
            example(group, config_id)
            for group in ("g2", "g0", "g1")
            for config_id in ("C2", "C0", "C3", "C1")
        )

    def test_every_schedule_chunk_is_one_complete_c0_to_c3_group(self) -> None:
        order = build_group_block_data_order(
            examples=self.examples,
            optimizer_steps=6,
            accumulation_steps=4,
            seed=73,
            within_group_rule_order=("C0", "C1", "C2", "C3"),
        )
        repeated = build_group_block_data_order(
            examples=self.examples,
            optimizer_steps=6,
            accumulation_steps=4,
            seed=73,
            within_group_rule_order=("C0", "C1", "C2", "C3"),
        )
        self.assertEqual(order, repeated)
        self.assertEqual(len(order), 24)
        for start in range(0, len(order), 4):
            block = [self.examples[index] for index in order[start : start + 4]]
            self.assertEqual(len({row.scenario_group_id for row in block}), 1)
            self.assertEqual(
                [row.config_id for row in block],
                ["C0", "C1", "C2", "C3"],
            )

    def test_incomplete_groups_and_truncated_blocks_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            build_group_block_data_order(
                examples=self.examples[:-1],
                optimizer_steps=1,
                accumulation_steps=4,
                seed=1,
                within_group_rule_order=("C0", "C1", "C2", "C3"),
            )
        with self.assertRaises(BackendError):
            build_group_block_data_order(
                examples=self.examples,
                optimizer_steps=1,
                accumulation_steps=3,
                seed=1,
                within_group_rule_order=("C0", "C1", "C2", "C3"),
            )
        with self.assertRaises(BackendError):
            build_group_block_data_order(
                examples=self.examples,
                optimizer_steps=1,
                accumulation_steps=4,
                seed=1,
                within_group_rule_order=("C0", "C2", "C1", "C3"),
            )

    def test_saved_checkpoint_path_is_canonical(self) -> None:
        class FakeModel:
            @staticmethod
            def save_pretrained(path: Path, *, safe_serialization: bool) -> None:
                if not safe_serialization:
                    raise AssertionError("checkpoint must use safe serialization")
                (path / "adapter_model.safetensors").write_bytes(b"adapter")

        with tempfile.TemporaryDirectory() as raw:
            output_root = Path(raw) / "seed"
            checkpoint = _save_adapter_checkpoint(
                model=FakeModel(),
                output_root=output_root,
                step=20,
                state={"schema_version": 1, "seed": 11, "step": 20},
            )
            self.assertEqual(
                checkpoint,
                (
                    output_root / "checkpoint-step-000020"
                ).resolve(strict=True),
            )
            self.assertTrue(checkpoint.is_absolute())
            self.assertTrue((checkpoint / "training_state.json").is_file())


class FormalRuleUseSubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = protocol_copy()
        cls.groups = build_formal_groups(
            cls.protocol,
            group_counts={
                "calibration": 0,
                "train": 0,
                "dev": 0,
                "final": 16,
            },
        )
        cls.rows = _build_rule_use_subset(
            groups=cls.groups,
            protocol=cls.protocol,
            expected_count=16,
        )
        cls.episodes = {
            episode.episode_id: episode
            for group in cls.groups
            for episode in group.episodes
        }

    def test_subset_has_sixteen_distinct_groups_and_four_per_config(self) -> None:
        self.assertEqual(len(self.rows), 16)
        self.assertEqual(
            len({row["scenario_group_id"] for row in self.rows}),
            16,
        )
        self.assertEqual(
            Counter(row["gold_config_id"] for row in self.rows),
            Counter({"C0": 4, "C1": 4, "C2": 4, "C3": 4}),
        )
        self.assertEqual(
            Counter(row["wrong_field"] for row in self.rows),
            Counter({"switch_mapping": 8, "door_response": 8}),
        )

    def test_each_wrong_rule_differs_in_one_field_and_changes_next_state(
        self,
    ) -> None:
        for row in self.rows:
            with self.subTest(episode_id=row["episode_id"]):
                episode = self.episodes[row["episode_id"]]
                self.assertEqual(row["world_spec"], episode.spec.to_dict())
                gold = rule_from_mapping(row["oracle_rule"])
                wrong = rule_from_mapping(row["wrong_one_field_rule"])
                changed_fields = {
                    field
                    for field in ("switch_mapping", "door_response")
                    if getattr(gold, field) != getattr(wrong, field)
                }
                self.assertEqual(changed_fields, {row["wrong_field"]})

                before = state_from_mapping(row["before_state"])
                action = Action(row["action"])
                gold_after = step(episode.spec, before, action, gold)
                wrong_after = step(episode.spec, before, action, wrong)
                self.assertEqual(gold_after.to_dict(), row["gold_next_state"])
                self.assertEqual(
                    wrong_after.to_dict(),
                    row["wrong_rule_next_state"],
                )
                self.assertNotEqual(gold_after, wrong_after)
                signature = transition_input_signature(
                    episode.spec,
                    before,
                    action,
                )
                self.assertEqual(
                    row["transition_input_signature"],
                    signature,
                )
                self.assertTrue(row["history_disjoint"])
                self.assertNotIn(
                    signature,
                    visible_transition_input_signatures(episode),
                )


if __name__ == "__main__":
    unittest.main()
