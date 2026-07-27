"""Small, no-model end-to-end test of the prepared data release."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from support import EXPERIMENT_ROOT, protocol_copy

from switchdoor_mvp.artifacts import (
    atomic_write_json,
    read_json,
    read_jsonl,
    write_jsonl,
)
from switchdoor_mvp.audits import PUBLIC_FORBIDDEN_KEYS, audit_prepared_tree
from switchdoor_mvp.dataset import materialize_final_condition, prepare_dataset
from switchdoor_mvp.evaluation import load_public_manifest
from switchdoor_mvp.generator import build_formal_groups
from switchdoor_mvp.orchestrator import (
    OrchestrationError,
    create_release_lock,
    validate_prepared_artifact_inventory,
    validate_release_lock,
)
from switchdoor_mvp.protocol import sha256_file


# Four calibration groups are required to construct all 32 single-frame fixtures.
# Four train groups are required for G5.  The deterministic split seed gives each
# of the three templates exactly two groups in this six-group final fixture.
SMALL_PREP_COUNTS = {
    "calibration": 4,
    "train": 4,
    "dev": 1,
    "final": 6,
}
EXPECTED_EPISODES = {
    split: groups * 4 for split, groups in SMALL_PREP_COUNTS.items()
}


def nested_keys(value: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            keys.add(str(key))
            keys.update(nested_keys(child))
    elif isinstance(value, list):
        for child in value:
            keys.update(nested_keys(child))
    return keys


class DatasetPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = protocol_copy()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.output_parent = Path(cls.temporary.name)
        cls.result = prepare_dataset(
            cls.output_parent,
            group_counts=SMALL_PREP_COUNTS,
            require_formal_counts=False,
        )
        cls.root = cls.result.prepared_root
        cls.expected_groups = build_formal_groups(
            cls.protocol,
            group_counts=SMALL_PREP_COUNTS,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_prepare_returns_a_passing_audited_release(self) -> None:
        self.assertTrue(self.root.is_dir())
        self.assertEqual(self.result.audit_report["generation"]["status"], "PASS")
        self.assertEqual(
            self.result.audit_report["prepared_tree"]["status"],
            "PASS",
        )
        rerun = audit_prepared_tree(
            self.root,
            self.protocol,
            require_formal_counts=False,
            expected_groups=self.expected_groups,
        )
        self.assertEqual(rerun["public_episode_counts"], EXPECTED_EPISODES)
        self.assertGreater(rerun["artifact_count"], 0)

    def test_split_manifest_counts_and_rule_balance_are_exact(self) -> None:
        manifest = read_json(self.root / "manifests" / "dataset_manifest.json")
        self.assertFalse(manifest["public_normal_rgb_contains_labels"])
        self.assertEqual(manifest["perception_fixtures"], 32)
        self.assertEqual(manifest["temporal_fixtures"], 16)
        for split, groups in SMALL_PREP_COUNTS.items():
            with self.subTest(split=split):
                summary = manifest["split_summary"][split]
                self.assertEqual(summary["groups"], groups)
                self.assertEqual(summary["episodes"], groups * 4)
                self.assertEqual(
                    summary["rule_counts"],
                    {rule_id: groups for rule_id in ("C0", "C1", "C2", "C3")},
                )

    def test_perception_gate_covers_agent_on_both_switch_colors(self) -> None:
        labels = read_jsonl(
            self.root / "scorer_only" / "labels" / "perception.jsonl"
        )
        colocations = Counter()
        target_cells = Counter()
        for row in labels:
            target = row["target"]
            colocations[target["agent_on_switch"]] += 1
            target_cells[
                (
                    target["agent_on_switch"],
                    target["red_door"],
                    target["blue_door"],
                )
            ] += 1
        self.assertEqual(colocations, Counter({"red": 16, "blue": 16}))
        self.assertEqual(len(target_cells), 8)
        self.assertEqual(set(target_cells.values()), {4})
        self.assertEqual(len({row["layout_sha256"] for row in labels}), 32)
        self.assertEqual(
            len(
                {
                    row["image_integrity"]["png_sha256"]
                    for row in labels
                }
            ),
            32,
        )

    def test_temporal_gate_is_independent_and_balanced(self) -> None:
        labels = read_jsonl(
            self.root / "scorer_only" / "labels" / "temporal.jsonl"
        )
        perception_layouts = {
            row["layout_sha256"]
            for row in read_jsonl(
                self.root / "scorer_only" / "labels" / "perception.jsonl"
            )
        }
        formal_layouts = {
            group.shell.layout_sha256 for group in self.expected_groups
        }
        temporal_layouts = {row["layout_sha256"] for row in labels}
        self.assertEqual(len(labels), 16)
        self.assertEqual(len(temporal_layouts), 16)
        self.assertTrue(temporal_layouts.isdisjoint(perception_layouts))
        self.assertTrue(temporal_layouts.isdisjoint(formal_layouts))
        self.assertEqual(
            Counter(row["rule_config_id"] for row in labels),
            Counter({"C0": 4, "C1": 4, "C2": 4, "C3": 4}),
        )
        self.assertEqual(
            Counter(
                "interact_then_move"
                if row["actions"][0] == "INTERACT"
                else "move_then_interact"
                for row in labels
            ),
            Counter({"interact_then_move": 8, "move_then_interact": 8}),
        )

    def test_final_contains_at_least_two_groups_for_every_template(self) -> None:
        final_private = read_jsonl(
            self.root / "scorer_only" / "episodes" / "final.jsonl"
        )
        group_templates: dict[str, str] = {}
        for row in final_private:
            group_id = row["scenario_group_id"]
            template = row["template_name"]
            previous = group_templates.setdefault(group_id, template)
            self.assertEqual(previous, template)
        counts = Counter(group_templates.values())
        self.assertEqual(
            set(counts),
            {"first3_second1", "first1_second3", "first3_second3"},
        )
        self.assertTrue(all(count >= 2 for count in counts.values()))

    def test_public_manifests_are_label_free_and_all_frames_stay_under_public_root(
        self,
    ) -> None:
        for split, expected in EXPECTED_EPISODES.items():
            path = self.root / "public" / "manifests" / f"{split}.jsonl"
            rows = load_public_manifest(path, public_root=self.root / "public")
            self.assertEqual(len(rows), expected)
            for row in rows:
                self.assertTrue(PUBLIC_FORBIDDEN_KEYS.isdisjoint(nested_keys(row)))
                self.assertEqual(
                    len(row["input"]["frame_paths"]),
                    len(row["input"]["actions"]) + 1,
                )
                for raw_path in row["input"]["frame_paths"]:
                    resolved = Path(raw_path).resolve()
                    resolved.relative_to((self.root / "public").resolve())
                    self.assertTrue(resolved.is_file())

    def test_model_public_tree_contains_no_label_probe_or_symbolic_manifest(self) -> None:
        public_relative_files = {
            path.relative_to(self.root / "public").as_posix()
            for path in (self.root / "public").rglob("*")
            if path.is_file()
        }
        for relative in public_relative_files:
            lowered = relative.lower()
            self.assertNotIn("label", lowered)
            self.assertNotIn("probe", lowered)
            self.assertNotIn("symbolic", lowered)
            self.assertNotIn("scorer", lowered)
        self.assertTrue((self.root / "scorer_only" / "labels" / "final.jsonl").is_file())
        self.assertTrue(
            (
                self.root
                / "scorer_only"
                / "private_probes"
                / "final.jsonl"
            ).is_file()
        )

    def test_trainer_receives_only_train_dev_and_the_frozen_g5_subset(self) -> None:
        label_dir = self.root / "trainer_only" / "labels"
        self.assertEqual(
            {path.name for path in label_dir.glob("*.jsonl")},
            {"train.jsonl", "dev.jsonl"},
        )
        self.assertFalse((label_dir / "final.jsonl").exists())
        selection = read_json(
            self.root / "trainer_only" / "g5_tiny_selection.json"
        )
        tiny_labels = read_jsonl(
            self.root / "trainer_only" / "g5_tiny_labels.jsonl"
        )
        self.assertEqual(
            selection["selection_unit"],
            "four_complete_scenario_groups",
        )
        self.assertEqual(len(selection["scenario_group_ids"]), 4)
        self.assertEqual(len(set(selection["scenario_group_ids"])), 4)
        self.assertEqual(len(selection["episode_ids"]), 16)
        self.assertEqual(
            {row["episode_id"] for row in tiny_labels},
            set(selection["episode_ids"]),
        )

    def test_every_episode_has_exactly_four_private_probes(self) -> None:
        expected_probes = int(
            self.protocol["probes"]["private_probes_per_episode"]
        )
        for split, expected in EXPECTED_EPISODES.items():
            rows = read_jsonl(
                self.root
                / "scorer_only"
                / "private_probes"
                / f"{split}.jsonl"
            )
            self.assertEqual(len(rows), expected)
            for row in rows:
                self.assertEqual(len(row["probes"]), expected_probes)
                self.assertEqual(
                    len({probe["probe_id"] for probe in row["probes"]}),
                    expected_probes,
                )

    def test_all_rgb_control_manifests_preserve_the_fixed_final_denominator(
        self,
    ) -> None:
        normal_rows = read_jsonl(
            self.root / "public" / "manifests" / "final.jsonl"
        )
        normal_by_id = {row["episode_id"]: row for row in normal_rows}
        for condition in (
            "normal_rgb",
            "blank_image",
            "final_frame_only",
            "action_shuffle",
            "cross_episode",
        ):
            with self.subTest(condition=condition):
                output = self.output_parent / f"materialized-{condition}.jsonl"
                rows = materialize_final_condition(
                    self.root,
                    condition=condition,
                    output_path=output,
                )
                self.assertEqual(len(rows), EXPECTED_EPISODES["final"])
                self.assertEqual(
                    [row["episode_id"] for row in rows],
                    list(normal_by_id),
                )
                for row in rows:
                    self.assertTrue(PUBLIC_FORBIDDEN_KEYS.isdisjoint(nested_keys(row)))
                    self.assertEqual(
                        len(row["input"]["frame_paths"]),
                        len(row["input"]["actions"]) + 1,
                    )
                if condition == "final_frame_only":
                    self.assertTrue(
                        all(
                            len(row["input"]["frame_paths"]) == 1
                            and row["input"]["actions"] == []
                            for row in rows
                        )
                    )
                if condition == "blank_image":
                    self.assertTrue(
                        all(
                            set(row["input"]["frame_paths"])
                            == {"control_assets/blank.png"}
                            for row in rows
                        )
                    )
                if condition == "normal_rgb":
                    self.assertEqual(
                        {row["episode_id"]: row for row in rows},
                        normal_by_id,
                    )

    def test_release_is_immutable_and_semantically_reproducible(self) -> None:
        with self.assertRaises(FileExistsError):
            prepare_dataset(
                self.output_parent,
                group_counts=SMALL_PREP_COUNTS,
                require_formal_counts=False,
            )
        with tempfile.TemporaryDirectory() as other_parent:
            repeated = prepare_dataset(
                Path(other_parent),
                group_counts=SMALL_PREP_COUNTS,
                require_formal_counts=False,
            )
            self.assertEqual(repeated.dataset_id, self.result.dataset_id)
            self.assertEqual(
                repeated.semantic_sha256,
                self.result.semantic_sha256,
            )
            self.assertEqual(
                read_json(
                    repeated.prepared_root
                    / "manifests"
                    / "dataset_manifest.json"
                )["split_summary"],
                read_json(
                    self.root / "manifests" / "dataset_manifest.json"
                )["split_summary"],
            )

    def test_artifact_manifest_never_hashes_itself(self) -> None:
        manifest = read_json(
            self.root / "manifests" / "artifact_manifest.json"
        )
        self.assertNotIn("manifests/artifact_manifest.json", manifest["files"])
        self.assertIn("locks/config/protocol.json", manifest["files"])
        self.assertIn("locks/config/renderer.json", manifest["files"])
        self.assertIn(
            "locks/docs/PROVENANCE_AND_DECISIONS.zh.md",
            manifest["files"],
        )
        self.assertEqual(
            manifest["files"]["locks/docs/PROVENANCE_AND_DECISIONS.zh.md"],
            self.protocol["provenance"]["decision_record_sha256"],
        )

    def test_prepared_inventory_rejects_extra_and_modified_files(self) -> None:
        artifact_relative = Path("manifests") / "artifact_manifest.json"
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "extra"
            shutil.copytree(self.root, copied)
            (copied / "unlisted.txt").write_text("extra", encoding="utf-8")
            with self.assertRaises(OrchestrationError):
                validate_prepared_artifact_inventory(
                    copied / artifact_relative
                )

            modified = Path(temporary) / "modified"
            shutil.copytree(self.root, modified)
            target = modified / "locks" / "config" / "renderer.json"
            target.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(OrchestrationError):
                validate_prepared_artifact_inventory(
                    modified / artifact_relative
                )

    @staticmethod
    def _transition_signature(
        world_spec: object,
        before_state: object,
        action: str,
    ) -> str:
        payload = {
            "schema_version": "switchdoor-transition-input-v2",
            "world_spec": world_spec,
            "before_state": before_state,
            "action": action,
        }
        return hashlib.sha256(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _rehash_artifact(
        prepared_root: Path,
        relative: str,
    ) -> None:
        manifest_path = prepared_root / "manifests" / "artifact_manifest.json"
        manifest = read_json(manifest_path)
        manifest["files"][relative] = sha256_file(prepared_root / relative)
        atomic_write_json(manifest_path, manifest)

    def test_on_disk_audit_rejects_private_probe_history_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "private-overlap"
            shutil.copytree(self.root, copied)
            split = "calibration"
            episode_path = copied / "scorer_only" / "episodes" / f"{split}.jsonl"
            probe_path = (
                copied / "scorer_only" / "private_probes" / f"{split}.jsonl"
            )
            episodes = read_jsonl(episode_path)
            probes = read_jsonl(probe_path)
            episode = episodes[0]
            row = probes[0]
            before = episode["symbolic_state_trace"][0]
            action = episode["actions"][0]
            row["probes"][0]["before_state"] = before
            row["probes"][0]["action"] = action
            row["probes"][0]["expected_next_state"] = episode[
                "symbolic_state_trace"
            ][1]
            row["probes"][0]["transition_input_signature"] = (
                self._transition_signature(
                    episode["world_spec"],
                    before,
                    action,
                )
            )
            row["probe_set_sha256"] = hashlib.sha256(
                json.dumps(
                    row["probes"],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            write_jsonl(probe_path, probes)
            relative = f"scorer_only/private_probes/{split}.jsonl"
            self._rehash_artifact(copied, relative)
            with self.assertRaisesRegex(ValueError, "overlap"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_on_disk_audit_rejects_an_unreachable_private_probe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "private-unreachable"
            shutil.copytree(self.root, copied)
            split = "calibration"
            episode_path = copied / "scorer_only" / "episodes" / f"{split}.jsonl"
            probe_path = (
                copied / "scorer_only" / "private_probes" / f"{split}.jsonl"
            )
            episodes = read_jsonl(episode_path)
            probes = read_jsonl(probe_path)
            episode = episodes[0]
            row = probes[0]
            before = json.loads(
                json.dumps(row["probes"][0]["before_state"])
            )
            before["agent"] = episode["world_spec"]["goal"]
            before["terminated"] = False
            row["probes"][0]["before_state"] = before
            row["probes"][0]["action"] = "INTERACT"
            row["probes"][0]["expected_next_state"] = before
            row["probes"][0]["transition_input_signature"] = (
                self._transition_signature(
                    episode["world_spec"],
                    before,
                    "INTERACT",
                )
            )
            row["probe_set_sha256"] = hashlib.sha256(
                json.dumps(
                    row["probes"],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            write_jsonl(probe_path, probes)
            self._rehash_artifact(
                copied,
                f"scorer_only/private_probes/{split}.jsonl",
            )
            with self.assertRaisesRegex(ValueError, "reachable|on-switch"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_on_disk_audit_rejects_rule_use_history_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "rule-use-overlap"
            shutil.copytree(self.root, copied)
            episode_rows = {
                row["episode_id"]: row
                for row in read_jsonl(
                    copied / "scorer_only" / "episodes" / "final.jsonl"
                )
            }
            rule_path = copied / "controls" / "rule_use_subset.jsonl"
            rows = read_jsonl(rule_path)
            row = rows[0]
            episode = episode_rows[row["episode_id"]]
            before = episode["symbolic_state_trace"][0]
            action = episode["actions"][0]
            row["before_state"] = before
            row["action"] = action
            row["gold_next_state"] = episode["symbolic_state_trace"][1]
            row["transition_input_signature"] = self._transition_signature(
                episode["world_spec"],
                before,
                action,
            )
            write_jsonl(rule_path, rows)
            self._rehash_artifact(copied, "controls/rule_use_subset.jsonl")
            with self.assertRaisesRegex(ValueError, "overlap"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_rehashed_wrong_png_still_fails_semantic_binding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "wrong-png"
            shutil.copytree(self.root, copied)
            integrity_path = copied / "scorer_only" / "frame_integrity.jsonl"
            integrity_rows = read_jsonl(integrity_path)
            first, second = integrity_rows[:2]
            target_relative = first["frames"][0]["relative_path"]
            source_relative = second["frames"][0]["relative_path"]
            target_path = copied / "public" / target_relative
            source_path = copied / "public" / source_relative
            target_path.write_bytes(source_path.read_bytes())
            first["frames"][0]["pixel_sha256"] = second["frames"][0][
                "pixel_sha256"
            ]
            first["frames"][0]["png_sha256"] = second["frames"][0][
                "png_sha256"
            ]
            write_jsonl(integrity_path, integrity_rows)
            self._rehash_artifact(copied, f"public/{target_relative}")
            self._rehash_artifact(copied, "scorer_only/frame_integrity.jsonl")
            with self.assertRaisesRegex(ValueError, "PNG/state/hash binding"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_rehashed_normal_frame_order_swap_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "swapped-normal-order"
            shutil.copytree(self.root, copied)
            manifest_path = copied / "public" / "manifests" / "calibration.jsonl"
            rows = read_jsonl(manifest_path)
            rows[0]["input"]["frame_paths"][0:2] = reversed(
                rows[0]["input"]["frame_paths"][0:2]
            )
            write_jsonl(manifest_path, rows)
            self._rehash_artifact(
                copied,
                "public/manifests/calibration.jsonl",
            )
            with self.assertRaisesRegex(ValueError, "frame order/path"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_rehashed_normal_action_order_swap_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "swapped-normal-actions"
            shutil.copytree(self.root, copied)
            manifest_path = copied / "public" / "manifests" / "calibration.jsonl"
            rows = read_jsonl(manifest_path)
            actions = rows[0]["input"]["actions"]
            other_index = next(
                index
                for index, action in enumerate(actions)
                if action != actions[0]
            )
            actions[0], actions[other_index] = actions[other_index], actions[0]
            write_jsonl(manifest_path, rows)
            self._rehash_artifact(
                copied,
                "public/manifests/calibration.jsonl",
            )
            with self.assertRaisesRegex(ValueError, "action/schema binding"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_oracle_without_world_spec_is_rejected_after_rehash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "oracle-missing-world"
            shutil.copytree(self.root, copied)
            oracle_path = copied / "controls" / "oracle" / "calibration.jsonl"
            rows = read_jsonl(oracle_path)
            del rows[0]["input"]["world_spec"]
            write_jsonl(oracle_path, rows)
            self._rehash_artifact(
                copied,
                "controls/oracle/calibration.jsonl",
            )
            with self.assertRaisesRegex(ValueError, "oracle input"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_temporal_frame_order_swap_is_rejected_after_rehash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "swapped-temporal-order"
            shutil.copytree(self.root, copied)
            manifest_path = copied / "public" / "manifests" / "temporal.jsonl"
            rows = read_jsonl(manifest_path)
            rows[0]["input"]["frame_paths"][0:2] = reversed(
                rows[0]["input"]["frame_paths"][0:2]
            )
            write_jsonl(manifest_path, rows)
            self._rehash_artifact(copied, "public/manifests/temporal.jsonl")
            with self.assertRaisesRegex(ValueError, "temporal frame order/path"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_temporal_action_order_swap_is_rejected_after_rehash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "swapped-temporal-actions"
            shutil.copytree(self.root, copied)
            manifest_path = copied / "public" / "manifests" / "temporal.jsonl"
            rows = read_jsonl(manifest_path)
            rows[0]["input"]["actions"].reverse()
            write_jsonl(manifest_path, rows)
            self._rehash_artifact(copied, "public/manifests/temporal.jsonl")
            with self.assertRaisesRegex(ValueError, "actions/events"):
                audit_prepared_tree(
                    copied,
                    self.protocol,
                    require_formal_counts=False,
                    expected_groups=self.expected_groups,
                )

    def test_release_hashes_main_adapter_and_imported_helper_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            main = root / "server_adapter.py"
            helper = root / "server_helper.py"
            main.write_text("from server_helper import helper\n", encoding="utf-8")
            helper.write_text("def helper(): return 1\n", encoding="utf-8")
            target_lock = root / "lora_target_lock.json"
            processor_lock = root / "processor_interface_lock.json"
            model_assets = root / "model_asset_manifest.json"
            for path in (target_lock, processor_lock, model_assets):
                path.write_text("{}\n", encoding="utf-8")
            sources = {
                "server_adapter/server_adapter.py": main,
                "server_adapter/server_helper.py": helper,
                "docs/PROVENANCE_AND_DECISIONS.zh.md": (
                    EXPERIMENT_ROOT / "docs" / "PROVENANCE_AND_DECISIONS.zh.md"
                ),
            }
            hashes = {
                label: sha256_file(path)
                for label, path in sources.items()
            }
            protocol_path = EXPERIMENT_ROOT / "config" / "protocol.json"
            release_path = root / "release_lock.json"
            missing_provenance_sources = {
                label: path
                for label, path in sources.items()
                if label != "docs/PROVENANCE_AND_DECISIONS.zh.md"
            }
            with self.assertRaisesRegex(
                OrchestrationError,
                "provenance",
            ):
                create_release_lock(
                    path=root / "missing_provenance_release.json",
                    protocol=self.protocol,
                    protocol_path=protocol_path,
                    scientific_input_hashes={
                        label: sha256_file(source)
                        for label, source in missing_provenance_sources.items()
                    },
                    scientific_source_paths=missing_provenance_sources,
                    prepared_manifest_path=(
                        self.root / "manifests" / "dataset_manifest.json"
                    ),
                    artifact_manifest_path=(
                        self.root / "manifests" / "artifact_manifest.json"
                    ),
                    lora_target_lock_path=target_lock,
                    processor_interface_lock_path=processor_lock,
                    model_asset_manifest_path=model_assets,
                )
            release = create_release_lock(
                path=release_path,
                protocol=self.protocol,
                protocol_path=protocol_path,
                scientific_input_hashes=hashes,
                scientific_source_paths=sources,
                prepared_manifest_path=(
                    self.root / "manifests" / "dataset_manifest.json"
                ),
                artifact_manifest_path=(
                    self.root / "manifests" / "artifact_manifest.json"
                ),
                lora_target_lock_path=target_lock,
                processor_interface_lock_path=processor_lock,
                model_asset_manifest_path=model_assets,
            )
            self.assertEqual(
                [row["label"] for row in release["adapter_sources"]],
                [
                    "server_adapter/server_adapter.py",
                    "server_adapter/server_helper.py",
                ],
            )
            provenance_records = [
                row
                for row in release["scientific_source_records"]
                if row["label"] == "docs/PROVENANCE_AND_DECISIONS.zh.md"
            ]
            self.assertEqual(len(provenance_records), 1)
            self.assertEqual(
                provenance_records[0]["sha256"],
                self.protocol["provenance"]["decision_record_sha256"],
            )
            self.assertEqual(
                validate_release_lock(
                    release_path,
                    protocol=self.protocol,
                    protocol_path=protocol_path,
                )["release_signature"],
                release["release_signature"],
            )
            helper.write_text("def helper(): return 2\n", encoding="utf-8")
            with self.assertRaises(OrchestrationError):
                validate_release_lock(
                    release_path,
                    protocol=self.protocol,
                    protocol_path=protocol_path,
                )


if __name__ == "__main__":
    unittest.main()
