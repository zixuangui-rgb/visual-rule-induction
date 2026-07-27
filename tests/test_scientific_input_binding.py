from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from support import EXPERIMENT_ROOT

from switchdoor_mvp.dataset import _semantic_hash
from switchdoor_mvp.scientific_inputs import (
    current_scientific_input_hashes,
    current_scientific_input_payloads,
    validate_prepared_scientific_inputs,
)


class ScientificInputBindingTests(unittest.TestCase):
    def _prepared_fixture(self, root: Path) -> Path:
        prepared = root / "switchdoor-v2-fixture"
        payloads = current_scientific_input_payloads(
            source_root=EXPERIMENT_ROOT
        )
        for relative, payload in payloads.items():
            path = prepared / "locks" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        manifest = prepared / "manifests" / "dataset_manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "scientific_input_hashes": current_scientific_input_hashes(
                        source_root=EXPERIMENT_ROOT
                    ),
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return prepared

    def test_exact_current_checkout_and_locked_copies_pass(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            report = validate_prepared_scientific_inputs(
                self._prepared_fixture(Path(raw)),
                source_root=EXPERIMENT_ROOT,
            )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["input_count"], 13)
        self.assertEqual(report["byte_identical_locked_copies"], 13)

    def test_self_consistent_stale_manifest_hash_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            prepared = self._prepared_fixture(Path(raw))
            manifest_path = prepared / "manifests" / "dataset_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["scientific_input_hashes"][
                "prompts/rule_inference_rgb.txt"
            ] = "0" * 64
            manifest_path.write_text(
                json.dumps(manifest, sort_keys=True),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "differ from current checkout",
            ):
                validate_prepared_scientific_inputs(
                    prepared,
                    source_root=EXPERIMENT_ROOT,
                )

    def test_locked_prompt_byte_tampering_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            prepared = self._prepared_fixture(Path(raw))
            locked = (
                prepared
                / "locks"
                / "prompts"
                / "rule_inference_rgb.txt"
            )
            locked.write_bytes(locked.read_bytes() + b"\ntampered\n")
            with self.assertRaisesRegex(
                ValueError,
                "differs byte-for-byte",
            ):
                validate_prepared_scientific_inputs(
                    prepared,
                    source_root=EXPERIMENT_ROOT,
                )

    def test_prompt_only_change_creates_a_new_dataset_identity(self) -> None:
        payloads = current_scientific_input_payloads(
            source_root=EXPERIMENT_ROOT
        )
        original = _semantic_hash(payloads, ())
        changed = dict(payloads)
        changed["prompts/rule_use_probe.txt"] = (
            changed["prompts/rule_use_probe.txt"] + b"\nscientific-change\n"
        )
        modified = _semantic_hash(changed, ())

        self.assertNotEqual(original, modified)
        self.assertNotEqual(
            f"switchdoor-v2-{original[:16]}",
            f"switchdoor-v2-{modified[:16]}",
        )


if __name__ == "__main__":
    unittest.main()
