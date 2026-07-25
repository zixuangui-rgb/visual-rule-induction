"""Integration contracts between real evaluation, gate recomputation, and CLI."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from support import EXPERIMENT_ROOT, protocol_copy

from switchdoor_mvp.artifacts import (
    atomic_write_json,
    read_json,
    read_jsonl,
    write_jsonl,
)
from switchdoor_mvp.cli import _validate_gate_attestation
from switchdoor_mvp.evaluation import evaluate_perception_manifest
from switchdoor_mvp.gate_validation import (
    _recompute_g3,
    write_gate_attestation,
)
from switchdoor_mvp.model_backend import MockBackend
from switchdoor_mvp.protocol import sha256_file


class GateCliIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name).resolve()
        cls.protocol = protocol_copy()
        cls.protocol_path = EXPERIMENT_ROOT / "config" / "protocol.json"
        cls.prepared = cls.root / "prepared"
        cls.public = cls.prepared / "public"

        image_path = cls.public / "perception" / "shared.png"
        image_path.parent.mkdir(parents=True)
        image_path.write_bytes(b"dependency-light-image-fixture")
        fixture_count = int(cls.protocol["gates"]["G3"]["fixtures"])
        cls.target = {
            "agent": {"row": 1, "col": 1},
            "red_switch": {"row": 2, "col": 2},
            "blue_switch": {"row": 2, "col": 3},
            "red_door": {"row": 3, "col": 2, "state": "closed"},
            "blue_door": {"row": 3, "col": 3, "state": "open"},
        }
        public_rows = [
            {
                "schema_version": "switchdoor-perception-v1",
                "fixture_id": f"fixture-{index:02d}",
                "image_path": "perception/shared.png",
            }
            for index in range(fixture_count)
        ]
        labels = [
            {
                "fixture_id": row["fixture_id"],
                "target": cls.target,
            }
            for row in public_rows
        ]
        cls.perception_manifest = (
            cls.public / "manifests" / "perception.jsonl"
        )
        write_jsonl(cls.perception_manifest, public_rows)
        write_jsonl(
            cls.prepared
            / "scorer_only"
            / "labels"
            / "perception.jsonl",
            labels,
        )
        cls.prompt_path = cls.root / "perception_prompt.txt"
        cls.prompt_path.write_text(
            "Return the five visible fields as strict JSON.",
            encoding="utf-8",
        )
        raw_target = json.dumps(
            cls.target,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        responses = {
            f"perception_calibration.frozen.{row['fixture_id']}": raw_target
            for row in public_rows
        }
        cls.g3_predictions = cls.root / "g3-real-evaluator.jsonl"
        evaluate_perception_manifest(
            backend=MockBackend(responses),
            protocol=cls.protocol,
            manifest_path=cls.perception_manifest,
            public_root=cls.public,
            prompt_path=cls.prompt_path,
            output_path=cls.g3_predictions,
        )
        # This fixture tests the file/CLI integration without loading Qwen.
        # Make the serialized evidence satisfy the production identity schema;
        # separate negative tests ensure obvious mock metadata is rejected.
        g3_rows = read_jsonl(cls.g3_predictions)
        for row in g3_rows:
            row["generation"]["backend"] = "huggingface"
            row["generation"]["metadata"] = {
                "backend": "huggingface",
                "formal_model": True,
                "model_id": cls.protocol["model"]["model_id"],
                "revision": cls.protocol["model"]["revision"],
                "adapter_path": None,
                "parameter_audit": {
                    "trainable_parameter_numel": 0,
                    "adapter_or_lora_parameter_tensor_count": 0,
                },
            }
        write_jsonl(cls.g3_predictions, g3_rows)

        dataset_manifest = cls.prepared / "manifests" / "dataset_manifest.json"
        atomic_write_json(
            dataset_manifest,
            {
                "schema_version": 1,
                "dataset_id": "cli-gate-integration-fixture",
                "semantic_sha256": "a" * 64,
                "protocol_id": cls.protocol["protocol_id"],
                "protocol_sha256": sha256_file(cls.protocol_path),
            },
        )
        atomic_write_json(
            cls.prepared / "manifests" / "artifact_manifest.json",
            {"schema_version": 1, "files": {}},
        )
        atomic_write_json(
            cls.prepared / "audits" / "generation_report.json",
            {"fixture": "G0-G1 evidence path"},
        )
        atomic_write_json(
            cls.prepared / "audits" / "prepared_tree_report.json",
            {"fixture": "G2 evidence path"},
        )
        cls.model_locks = cls.root / "model-locks"
        cls.model_locks.mkdir()
        for name in (
            "lora_target_lock.json",
            "processor_interface_lock.json",
            "model_asset_manifest.json",
        ):
            atomic_write_json(cls.model_locks / name, {"fixture": name})
        cls.g4_calibration = cls.root / "g4-calibration.jsonl"
        cls.g4_dev = cls.root / "g4-dev.jsonl"
        write_jsonl(cls.g4_calibration, ({"fixture": "calibration"},))
        write_jsonl(cls.g4_dev, ({"fixture": "dev"},))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    @staticmethod
    def fake_environment_reports():
        return (
            {"status": "PASS", "episodes": 464},
            {
                "status": "PASS",
                "denominator": 464,
                "uniquely_identifiable": 464,
                "fraction": 1.0,
            },
            {"status": "PASS", "public_private_boundary": "PASS"},
        )

    @staticmethod
    def fake_g4_report(*, split: str, **_kwargs):
        denominator = 16 if split == "calibration" else 64
        return {
            "status": "PASS",
            "denominator": denominator,
            "exact_count": denominator,
        }

    def test_real_evaluator_output_satisfies_the_g3_validator_contract(self) -> None:
        rows = read_jsonl(self.g3_predictions)
        self.assertEqual(len(rows), 32)
        self.assertTrue(
            all(
                row["request"]["request_id"]
                == (
                    "perception_calibration.frozen."
                    f"{row['fixture_id']}"
                )
                for row in rows
            )
        )
        report = _recompute_g3(
            protocol=self.protocol,
            prepared=self.prepared,
            predictions_path=self.g3_predictions,
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["denominator"], 32)

    def test_g3_rejects_obvious_mock_backend_evidence(self) -> None:
        rows = read_jsonl(self.g3_predictions)
        for row in rows:
            row["generation"]["backend"] = "mock"
            row["generation"]["metadata"] = {
                "backend": "mock",
                "formal_model": False,
            }
        path = self.root / "g3-obvious-mock.jsonl"
        write_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "clean Hugging Face base"):
            _recompute_g3(
                protocol=self.protocol,
                prepared=self.prepared,
                predictions_path=path,
            )

    def test_cli_accepts_writer_output_but_rejects_hashed_bad_raw_predictions(
        self,
    ) -> None:
        perfect_path = self.root / "perfect-attestation.json"
        with (
            patch(
                "switchdoor_mvp.gate_validation._recompute_environment_and_tree",
                return_value=self.fake_environment_reports(),
            ),
            patch(
                "switchdoor_mvp.gate_validation._recompute_g4_split",
                side_effect=self.fake_g4_report,
            ),
        ):
            written = write_gate_attestation(
                output_path=perfect_path,
                protocol=self.protocol,
                prepared_root=self.prepared,
                model_lock_dir=self.model_locks,
                g3_predictions_path=self.g3_predictions,
                g4_calibration_predictions_path=self.g4_calibration,
                g4_dev_predictions_path=self.g4_dev,
            )
            self.assertEqual(written.recomputed_report["status"], "PASS")
            evidence = _validate_gate_attestation(
                path=perfect_path,
                protocol=self.protocol,
                protocol_path=self.protocol_path,
                prepared=self.prepared,
                model_lock_dir=self.model_locks,
            )
            self.assertEqual(
                evidence["g3_predictions"],
                self.g3_predictions,
            )

            bad_rows = read_jsonl(self.g3_predictions)
            for row in bad_rows:
                row["raw_text"] = "{}"
                row["completion_sha256"] = hashlib.sha256(b"{}").hexdigest()
            bad_predictions = self.root / "g3-hashed-but-wrong.jsonl"
            write_jsonl(bad_predictions, bad_rows)
            forged = copy.deepcopy(read_json(perfect_path))
            forged["gates"]["G3"]["predictions"] = {
                "path": str(bad_predictions),
                "sha256": sha256_file(bad_predictions),
            }
            # Self-reported PASS/counts remain untouched and the substituted
            # file hash is internally correct; only independent rescoring can
            # detect that every completion is semantically wrong.
            forged_path = self.root / "forged-attestation.json"
            atomic_write_json(forged_path, forged)
            with self.assertRaisesRegex(ValueError, "G3 did not pass"):
                _validate_gate_attestation(
                    path=forged_path,
                    protocol=self.protocol,
                    protocol_path=self.protocol_path,
                    prepared=self.prepared,
                    model_lock_dir=self.model_locks,
                )


if __name__ == "__main__":
    unittest.main()
