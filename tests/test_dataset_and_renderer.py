from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import tempfile
import unittest

from switchdoor_state_eval.audit import audit_prepared_dataset
from switchdoor_state_eval.common import read_json, read_jsonl
from switchdoor_state_eval.contracts import Layout, Position, target_key
from switchdoor_state_eval.dataset import prepare_dataset
from switchdoor_state_eval.protocol import load_protocol
from switchdoor_state_eval.renderer import (
    cell_center,
    decode_own_png_rgb,
    door_region_report,
    load_renderer_config,
)

from support import prepared_root


class DatasetAndRendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = prepared_root()
        cls.audit = audit_prepared_dataset(cls.root)

    def test_full_audit_passes_without_model_calls(self) -> None:
        self.assertEqual(self.audit["status"], "PASS")
        self.assertEqual(self.audit["split_scene_counts"], {
            "selection": 36,
            "confirmation": 36,
        })
        self.assertEqual(self.audit["split_layout_counts"], {
            "selection": 3,
            "confirmation": 3,
        })
        self.assertEqual(self.audit["model_calls_performed"], 0)
        self.assertEqual(self.audit["accuracy_thresholds_evaluated"], 0)
        self.assertTrue(self.audit["delivery_lock_enforced"])
        for split in ("selection", "confirmation"):
            self.assertEqual(
                self.audit["pixel_audits"][split]["switch_visibility_checks"],
                96,
            )
            self.assertEqual(
                self.audit["pixel_audits"][split]["door_region_checks"],
                288,
            )

    def test_each_layout_contains_exact_full_state_product(self) -> None:
        for split in ("selection", "confirmation"):
            rows = read_jsonl(self.root / "private" / f"{split}_labels.jsonl")
            by_layout: dict[str, Counter[str]] = {}
            for row in rows:
                by_layout.setdefault(row["layout_id"], Counter())[
                    target_key(row["target"])
                ] += 1
            self.assertEqual(len(by_layout), 3)
            for counts in by_layout.values():
                self.assertEqual(len(counts), 12)
                self.assertEqual(set(counts.values()), {1})

    def test_splits_have_disjoint_layout_hashes(self) -> None:
        rows = read_jsonl(self.root / "private" / "layouts.jsonl")
        hashes = {
            split: {
                row["layout_sha256"] for row in rows if row["split"] == split
            }
            for split in ("selection", "confirmation")
        }
        self.assertFalse(hashes["selection"] & hashes["confirmation"])

    def test_public_manifest_has_no_private_state_fields(self) -> None:
        forbidden = {
            "target",
            "symbolic_state",
            "state_key",
            "agent_on_switch",
            "red_door",
            "blue_door",
            "layout_sha256",
        }
        for split in ("selection", "confirmation"):
            rows = read_jsonl(self.root / "public" / f"{split}.jsonl")
            for row in rows:
                stack = [row]
                while stack:
                    value = stack.pop()
                    if isinstance(value, dict):
                        self.assertFalse(forbidden & set(value))
                        stack.extend(value.values())
                    elif isinstance(value, list):
                        stack.extend(value)

    def test_pixel_oracle_and_locality_cover_every_image(self) -> None:
        for split in ("selection", "confirmation"):
            audit = self.audit["pixel_audits"][split]
            self.assertEqual(audit["pixel_oracle_passes"], 144)
            self.assertEqual(audit["door_flip_locality_checks"], 144)
            self.assertEqual(audit["renderer_locality_checks"], 72)

    def test_salient_open_center_is_exact_floor_legacy_is_not(self) -> None:
        config = load_renderer_config()
        public = read_jsonl(self.root / "public" / "selection.jsonl")
        labels = {
            row["scene_id"]: row
            for row in read_jsonl(
                self.root / "private" / "selection_labels.jsonl"
            )
        }
        layouts = {
            row["layout_id"]: Layout.from_private_mapping(row)
            for row in read_jsonl(self.root / "private" / "layouts.jsonl")
            if row["split"] == "selection"
        }
        scene = next(
            row
            for row in public
            if labels[row["scene_id"]]["target"]["red_door"] == "open"
        )
        layout = layouts[scene["layout_id"]]
        center = cell_center(layout.red_door, 448)
        colors = {}
        for profile in ("r448__legacy", "r448__salient"):
            image = next(
                item for item in scene["images"] if item["profile_id"] == profile
            )
            rgb, width, _ = decode_own_png_rgb(
                (self.root / "public" / image["path"]).read_bytes()
            )
            offset = (center[1] * width + center[0]) * 3
            colors[profile] = list(rgb[offset : offset + 3])
        self.assertEqual(colors["r448__salient"], config["palette"]["floor"])
        self.assertEqual(
            colors["r448__legacy"],
            config["palette"]["legacy_open_center"],
        )
        self.assertNotEqual(colors["r448__legacy"], colors["r448__salient"])

    def test_door_oracle_uses_a_region_not_one_center_pixel(self) -> None:
        public = read_jsonl(self.root / "public" / "selection.jsonl")
        labels = {
            row["scene_id"]: row
            for row in read_jsonl(
                self.root / "private" / "selection_labels.jsonl"
            )
        }
        layouts = {
            row["layout_id"]: Layout.from_private_mapping(row)
            for row in read_jsonl(self.root / "private" / "layouts.jsonl")
            if row["split"] == "selection"
        }
        scene = next(
            row
            for row in public
            if labels[row["scene_id"]]["target"]["red_door"] == "open"
        )
        layout = layouts[scene["layout_id"]]
        image = next(
            item
            for item in scene["images"]
            if item["profile_id"] == "r448__salient"
        )
        rgb, width, _ = decode_own_png_rgb(
            (self.root / "public" / image["path"]).read_bytes()
        )
        corrupted = bytearray(rgb)
        center_x, center_y = cell_center(layout.red_door, 448)
        offset = (center_y * width + center_x) * 3
        corrupted[offset : offset + 3] = bytes(
            load_renderer_config()["palette"]["dark"]
        )
        report = door_region_report(
            bytes(corrupted),
            position=layout.red_door,
            color="red",
            renderer="salient",
            resolution=448,
        )
        self.assertEqual(report["state"], "open")
        self.assertGreater(report["center_light_fraction"], 0.95)

    def test_regeneration_has_identical_semantic_and_pixel_identity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="switchdoor-regenerate.") as temp:
            regenerated = Path(temp) / "prepared"
            result = prepare_dataset(regenerated, protocol=load_protocol())
            self.assertEqual(result["semantic_sha256"], self.audit["semantic_sha256"])
            original_public = read_jsonl(
                self.root / "public" / "selection.jsonl"
            )
            new_public = read_jsonl(
                regenerated / "public" / "selection.jsonl"
            )
            original_pixels = [
                item["pixel_sha256"]
                for row in original_public
                for item in row["images"]
            ]
            new_pixels = [
                item["pixel_sha256"]
                for row in new_public
                for item in row["images"]
            ]
            self.assertEqual(original_pixels, new_pixels)


if __name__ == "__main__":
    unittest.main()
