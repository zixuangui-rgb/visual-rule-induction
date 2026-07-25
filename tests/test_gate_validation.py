"""Adversarial tests for independent G0-G4 gate recomputation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from switchdoor_mvp.artifacts import (
    atomic_write_json,
    read_json,
    read_jsonl,
    write_jsonl,
)
from switchdoor_mvp.audits import (
    audit_on_disk_probe_novelty,
    audit_scenario_groups,
)
from switchdoor_mvp.dataset import _build_rule_use_subset
from switchdoor_mvp.gate_validation import (
    build_gate_attestation,
    validate_and_recompute_gates,
    write_gate_attestation,
)
from switchdoor_mvp.generator import SPLIT_ORDER, build_formal_groups, iter_episodes
from switchdoor_mvp.protocol import (
    canonical_json_bytes,
    experiment_root,
    load_protocol,
    sha256_file,
)
from switchdoor_mvp.probes import build_private_probes, probe_set_sha256


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _prediction_row(
    *,
    identifier: str,
    id_field: str,
    condition: str,
    raw_text: str,
    max_new_tokens: int,
    seed: int | None = None,
) -> dict[str, object]:
    request = {
        "request_id": (
            f"{condition}.{seed if seed is not None else 'frozen'}.{identifier}"
        ),
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "frozen test request"}],
            }
        ],
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "seed": seed,
    }
    return {
        "schema_version": "switchdoor-prediction-v1",
        id_field: identifier,
        "condition": condition,
        "seed": seed,
        "raw_text": raw_text,
        "request": request,
        "request_sha256": hashlib.sha256(
            canonical_json_bytes(request)
        ).hexdigest(),
        "completion_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
        "generation": {
            "prompt_tokens": 8,
            "completion_tokens": 8,
            "backend": "huggingface",
            "metadata": {
                "backend": "huggingface",
                "formal_model": True,
                "model_id": "Qwen/Qwen3.5-2B",
                "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
                "adapter_path": None,
                "parameter_audit": {
                    "trainable_parameter_numel": 0,
                    "adapter_or_lora_parameter_tensor_count": 0,
                },
            },
        },
    }


class GateValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name).resolve()
        cls.prepared = cls.root / "prepared"
        cls.prepared.mkdir()
        cls.protocol_path = experiment_root() / "config" / "protocol.json"
        cls.protocol = load_protocol(cls.protocol_path)
        cls.groups = build_formal_groups(cls.protocol)
        cls.generation_report = audit_scenario_groups(
            cls.groups,
            cls.protocol,
            require_formal_counts=True,
        )
        cls.episodes = tuple(iter_episodes(cls.groups))
        cls._build_prepared_release()
        cls._build_model_locks()
        cls._build_perfect_predictions()
        cls.base_attestation = build_gate_attestation(
            protocol=cls.protocol,
            prepared_root=cls.prepared,
            model_lock_dir=cls.model_locks,
            g3_predictions_path=cls.g3_predictions,
            g4_calibration_predictions_path=cls.g4_calibration_predictions,
            g4_dev_predictions_path=cls.g4_dev_predictions,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    @classmethod
    def _build_prepared_release(cls) -> None:
        shared_frame = cls.prepared / "public" / "frames" / "shared.png"
        # A small valid PNG; visual content is irrelevant to the host-private scorer.
        _write_bytes(
            shared_frame,
            bytes.fromhex(
                "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
                "0000000d49444154789c6360f8cfc000000301010018dd8db10000000049454e44"
                "ae426082"
            ),
        )
        episodes_by_split = {
            split: [
                episode for episode in cls.episodes if episode.split == split
            ]
            for split in SPLIT_ORDER
        }
        for split, episodes in episodes_by_split.items():
            public_rows = []
            for episode in episodes:
                public_rows.append(
                    episode.public_dict(
                        ["frames/shared.png"] * (len(episode.actions) + 1)
                    )
                )
            write_jsonl(
                cls.prepared / "public" / "manifests" / f"{split}.jsonl",
                public_rows,
            )
            write_jsonl(
                cls.prepared / "scorer_only" / "labels" / f"{split}.jsonl",
                (episode.label_dict() for episode in episodes),
            )
            write_jsonl(
                cls.prepared / "scorer_only" / "episodes" / f"{split}.jsonl",
                (episode.private_dict() for episode in episodes),
            )
            write_jsonl(
                cls.prepared
                / "scorer_only"
                / "private_probes"
                / f"{split}.jsonl",
                (
                    {
                        "episode_id": episode.episode_id,
                        "probe_set_sha256": probe_set_sha256(
                            build_private_probes(episode, cls.protocol)
                        ),
                        "probes": [
                            probe.private_dict()
                            for probe in build_private_probes(
                                episode,
                                cls.protocol,
                            )
                        ],
                    }
                    for episode in episodes
                ),
            )

        write_jsonl(
            cls.prepared / "controls" / "rule_use_subset.jsonl",
            _build_rule_use_subset(
                groups=cls.groups,
                protocol=cls.protocol,
                expected_count=int(
                    cls.protocol["probes"]["rule_use_subset_episodes"]
                ),
            ),
        )

        perception_target = {
            "agent": {"row": 1, "col": 1},
            "red_switch": {"row": 2, "col": 2},
            "blue_switch": {"row": 2, "col": 3},
            "red_door": {"row": 3, "col": 2, "state": "closed"},
            "blue_door": {"row": 3, "col": 3, "state": "open"},
        }
        cls.perception_labels = [
            {
                "fixture_id": f"fixture-{index:02d}",
                "target": perception_target,
                "image_integrity": {
                    "png_sha256": "0" * 64,
                    "pixel_sha256": "1" * 64,
                },
            }
            for index in range(int(cls.protocol["gates"]["G3"]["fixtures"]))
        ]
        write_jsonl(
            cls.prepared / "scorer_only" / "labels" / "perception.jsonl",
            cls.perception_labels,
        )
        atomic_write_json(
            cls.prepared / "audits" / "generation_report.json",
            cls.generation_report,
        )
        split_summary = {
            split: {
                "groups": len(
                    {
                        episode.scenario_group_id
                        for episode in episodes_by_split[split]
                    }
                ),
                "episodes": len(episodes_by_split[split]),
                "rule_counts": {
                    config_id: sum(
                        episode.rule.config_id == config_id
                        for episode in episodes_by_split[split]
                    )
                    for config_id in ("C0", "C1", "C2", "C3")
                },
            }
            for split in SPLIT_ORDER
        }
        atomic_write_json(
            cls.prepared / "manifests" / "dataset_manifest.json",
            {
                "schema_version": 1,
                "dataset_id": "switchdoor-test-formal",
                "semantic_sha256": "a" * 64,
                "protocol_id": cls.protocol["protocol_id"],
                "protocol_sha256": sha256_file(cls.protocol_path),
                "renderer_sha256": "b" * 64,
                "scientific_input_hashes": {},
                "split_summary": split_summary,
                "perception_fixtures": len(cls.perception_labels),
                "final_run_order": {
                    "seed": int(cls.protocol["data"]["seeds"]["run_order"]),
                    "unit": "scenario_group_block",
                    "within_group_policy": "deterministic_c0_c3_rotation",
                    "episode_order_sha256": "c" * 64,
                },
                "public_normal_rgb_contains_labels": False,
                "generation_audit": cls.generation_report,
            },
        )
        prepared_tree_path = cls.prepared / "audits" / "prepared_tree_report.json"
        atomic_write_json(
            prepared_tree_path,
            {
                "status": "PASS",
                "public_episode_counts": {
                    split: len(episodes_by_split[split]) for split in SPLIT_ORDER
                },
                "artifact_count": 1,
                "public_private_boundary": "PASS",
                "probe_novelty": audit_on_disk_probe_novelty(
                    cls.prepared,
                    cls.protocol,
                    require_formal_counts=True,
                ),
            },
        )
        artifact_manifest_path = (
            cls.prepared / "manifests" / "artifact_manifest.json"
        )
        files = [
            path
            for path in cls.prepared.rglob("*")
            if path.is_file() and path != artifact_manifest_path
        ]
        report = read_json(prepared_tree_path)
        report["artifact_count"] = len(files)
        atomic_write_json(prepared_tree_path, report)
        inventory = {
            path.relative_to(cls.prepared).as_posix(): sha256_file(path)
            for path in sorted(files)
        }
        atomic_write_json(
            artifact_manifest_path,
            {"schema_version": 1, "files": inventory},
        )

    @classmethod
    def _build_model_locks(cls) -> None:
        cls.model_locks = cls.root / "model_locks"
        cls.model_locks.mkdir()
        for index, filename in enumerate(
            (
                "lora_target_lock.json",
                "processor_interface_lock.json",
                "model_asset_manifest.json",
            )
        ):
            atomic_write_json(
                cls.model_locks / filename,
                {"schema_version": 1, "fixture": index},
            )

    @classmethod
    def _build_perfect_predictions(cls) -> None:
        cls.results = cls.root / "results"
        cls.results.mkdir()
        max_new_tokens = int(cls.protocol["decoding"]["max_new_tokens"])
        cls.g3_predictions = cls.results / "g3.jsonl"
        write_jsonl(
            cls.g3_predictions,
            (
                _prediction_row(
                    identifier=str(label["fixture_id"]),
                    id_field="fixture_id",
                    condition="perception_calibration",
                    raw_text=json.dumps(
                        label["target"],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    max_new_tokens=max_new_tokens,
                )
                for label in cls.perception_labels
            ),
        )
        cls.g4_calibration_predictions = cls.results / "g4_calibration.jsonl"
        cls.g4_dev_predictions = cls.results / "g4_dev.jsonl"
        for split, path in (
            ("calibration", cls.g4_calibration_predictions),
            ("dev", cls.g4_dev_predictions),
        ):
            labels = read_jsonl(
                cls.prepared / "scorer_only" / "labels" / f"{split}.jsonl"
            )
            write_jsonl(
                path,
                (
                    _prediction_row(
                        identifier=str(label["episode_id"]),
                        id_field="episode_id",
                        condition="oracle_symbolic",
                        raw_text=json.dumps(
                            label["target"],
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        max_new_tokens=max_new_tokens,
                    )
                    for label in labels
                ),
            )

    def _write_attestation(
        self,
        value: dict[str, object],
        *,
        name: str,
    ) -> Path:
        path = self.root / f"{name}.json"
        atomic_write_json(path, value)
        self.addCleanup(path.unlink, missing_ok=True)
        return path

    @staticmethod
    def _evidence(path: Path) -> dict[str, str]:
        return {"path": str(path.resolve()), "sha256": sha256_file(path)}

    def test_writer_and_validator_roundtrip_perfect_predictions(self) -> None:
        output = self.root / "writer-roundtrip.json"
        self.addCleanup(output.unlink, missing_ok=True)
        result = write_gate_attestation(
            output_path=output,
            protocol=self.protocol,
            prepared_root=self.prepared,
            model_lock_dir=self.model_locks,
            g3_predictions_path=self.g3_predictions,
            g4_calibration_predictions_path=self.g4_calibration_predictions,
            g4_dev_predictions_path=self.g4_dev_predictions,
        )
        self.assertEqual(result.recomputed_report["status"], "PASS")
        self.assertEqual(result.recomputed_report["G3"]["denominator"], 32)
        self.assertEqual(
            result.recomputed_report["G4"]["calibration"]["exact_count"],
            16,
        )
        self.assertEqual(result.recomputed_report["G4"]["dev"]["exact_count"], 64)
        written = read_json(output)
        self.assertEqual(written["gates"]["G0"]["status"], "PASS")
        self.assertEqual(written["gates"]["G3"]["field_correct"]["agent_pos"], 32)

    def test_forged_self_reported_counts_are_rejected(self) -> None:
        forged = copy.deepcopy(self.base_attestation)
        forged["gates"]["G1"]["denominator"] = 1
        path = self._write_attestation(forged, name="forged-g1-count")
        with self.assertRaisesRegex(ValueError, "G1 self-reported"):
            validate_and_recompute_gates(
                protocol=self.protocol,
                prepared_root=self.prepared,
                attestation_path=path,
            )

        forged = copy.deepcopy(self.base_attestation)
        forged["gates"]["G3"]["denominator"] = 31
        path = self._write_attestation(forged, name="forged-g3-count")
        with self.assertRaisesRegex(ValueError, "G3 self-reported"):
            validate_and_recompute_gates(
                protocol=self.protocol,
                prepared_root=self.prepared,
                attestation_path=path,
            )

    def test_forged_pass_with_bad_predictions_is_rejected(self) -> None:
        rows = read_jsonl(self.g3_predictions)
        for row in rows:
            row["raw_text"] = "{}"
            row["completion_sha256"] = hashlib.sha256(b"{}").hexdigest()
        bad_path = self.results / "g3-bad-content.jsonl"
        write_jsonl(bad_path, rows)
        self.addCleanup(bad_path.unlink, missing_ok=True)
        forged = copy.deepcopy(self.base_attestation)
        forged["gates"]["G3"]["predictions"] = self._evidence(bad_path)
        path = self._write_attestation(forged, name="forged-g3-pass")
        with self.assertRaisesRegex(ValueError, "G3 did not pass"):
            validate_and_recompute_gates(
                protocol=self.protocol,
                prepared_root=self.prepared,
                attestation_path=path,
            )

    def test_prediction_tamper_condition_seed_extra_and_duplicate_are_rejected(
        self,
    ) -> None:
        mutations = []

        wrong_condition = read_jsonl(self.g4_calibration_predictions)
        wrong_condition[0]["condition"] = "normal_rgb"
        mutations.append(("wrong-condition", wrong_condition, "condition differs"))

        wrong_seed = read_jsonl(self.g4_calibration_predictions)
        wrong_seed[0]["seed"] = 7
        mutations.append(("wrong-seed", wrong_seed, "seed differs"))

        extra_field = read_jsonl(self.g4_calibration_predictions)
        extra_field[0]["claimed_exact"] = True
        mutations.append(("extra-field", extra_field, "schema differs"))

        duplicated = read_jsonl(self.g4_calibration_predictions)
        duplicated.append(copy.deepcopy(duplicated[0]))
        mutations.append(("duplicate", duplicated, "duplicate G4 calibration"))

        bad_completion_hash = read_jsonl(self.g4_calibration_predictions)
        bad_completion_hash[0]["raw_text"] = "{}"
        mutations.append(
            ("completion-tamper", bad_completion_hash, "completion hash mismatch")
        )

        for name, rows, message in mutations:
            with self.subTest(name=name):
                prediction_path = self.results / f"{name}.jsonl"
                write_jsonl(prediction_path, rows)
                self.addCleanup(prediction_path.unlink, missing_ok=True)
                forged = copy.deepcopy(self.base_attestation)
                forged["gates"]["G4"]["calibration"]["predictions"] = self._evidence(
                    prediction_path
                )
                attestation_path = self._write_attestation(
                    forged,
                    name=f"attestation-{name}",
                )
                with self.assertRaisesRegex(ValueError, message):
                    validate_and_recompute_gates(
                        protocol=self.protocol,
                        prepared_root=self.prepared,
                        attestation_path=attestation_path,
                    )

    def test_prediction_file_hash_tamper_is_rejected_before_scoring(self) -> None:
        copied = self.results / "outer-hash-tamper.jsonl"
        shutil.copyfile(self.g3_predictions, copied)
        self.addCleanup(copied.unlink, missing_ok=True)
        forged = copy.deepcopy(self.base_attestation)
        forged["gates"]["G3"]["predictions"] = self._evidence(copied)
        copied.write_text(copied.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        path = self._write_attestation(forged, name="outer-hash-attestation")
        with self.assertRaisesRegex(ValueError, "evidence hash mismatch"):
            validate_and_recompute_gates(
                protocol=self.protocol,
                prepared_root=self.prepared,
                attestation_path=path,
            )

    def test_g0_g1_g2_evidence_paths_cannot_be_substituted(self) -> None:
        substitutions = (
            ("G0", self.prepared / "audits" / "generation_report.json"),
            ("G1", self.prepared / "audits" / "generation_report.json"),
            ("G2", self.prepared / "audits" / "prepared_tree_report.json"),
        )
        for gate, source in substitutions:
            with self.subTest(gate=gate):
                copied = self.root / f"copied-{gate}.json"
                shutil.copyfile(source, copied)
                self.addCleanup(copied.unlink, missing_ok=True)
                forged = copy.deepcopy(self.base_attestation)
                forged["gates"][gate]["evidence"] = self._evidence(copied)
                path = self._write_attestation(
                    forged,
                    name=f"substituted-{gate}",
                )
                with self.assertRaisesRegex(
                    ValueError,
                    "not the frozen prepared-tree path",
                ):
                    validate_and_recompute_gates(
                        protocol=self.protocol,
                        prepared_root=self.prepared,
                        attestation_path=path,
                    )


if __name__ == "__main__":
    unittest.main()
