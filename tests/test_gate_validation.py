"""Adversarial tests for v2 gate recomputation and request binding."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from switchdoor_mvp.artifacts import atomic_write_json, read_jsonl, write_jsonl
from switchdoor_mvp.cli import _validate_gate_attestation
from switchdoor_mvp.contracts import canonical_rule_completion, rule_from_mapping
from switchdoor_mvp.dataset import prepare_dataset
from switchdoor_mvp.evaluation import (
    canonical_perception_completion,
    canonical_temporal_completion,
    evaluate_oracle_manifest,
    evaluate_perception_manifest,
    evaluate_temporal_manifest,
)
from switchdoor_mvp.gate_validation import (
    _expected_perception_requests,
    _expected_temporal_requests,
    _recompute_g3,
    _recompute_g3t,
    _recompute_g4_split,
    _validate_prediction_rows,
    build_gate_attestation,
    validate_and_recompute_gates,
)
from switchdoor_mvp.model_backend import MockBackend
from switchdoor_mvp.protocol import canonical_json_bytes, load_protocol, sha256_file


def _compact(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _as_formal_thinking_failure(
    row: dict[str, object],
    protocol: dict[str, object],
) -> dict[str, object]:
    """Replace one successful mock row with a typed formal output failure."""

    failed = copy.deepcopy(row)
    request = failed["request"]
    assert isinstance(request, dict)
    reasoning_budget = request["reasoning_max_new_tokens"]
    assert isinstance(reasoning_budget, int)
    reasoning_text = "unclosed reasoning"
    reasoning_token_ids = [7] * reasoning_budget
    failed["raw_text"] = ""
    failed["completion_sha256"] = hashlib.sha256(b"").hexdigest()
    failed["generation"] = {
        "prompt_tokens": 128,
        "completion_tokens": 0,
        "backend": "huggingface",
        "metadata": {
            "backend": "huggingface",
            "formal_model": True,
            "model_id": protocol["model"]["model_id"],
            "revision": protocol["model"]["revision"],
            "adapter_path": None,
            "parameter_audit": {
                "trainable_parameter_numel": 0,
                "adapter_or_lora_parameter_tensor_count": 0,
            },
            "model_output_failure": {
                "kind": "model_output_failure",
                "reason": "reasoning_budget_exhausted",
                "message": "thinking generation exhausted its reasoning budget",
                "raw_output_text": "",
                "raw_output_sha256": hashlib.sha256(b"").hexdigest(),
                "scoreable_invalid": True,
                "retry_count": 0,
                "thinking_mode": "on",
                "reasoning_closed": False,
                "budget_exhausted": True,
                "reasoning_max_new_tokens": reasoning_budget,
                "reasoning_tokens_generated": reasoning_budget,
                "reasoning_text": reasoning_text,
                "reasoning_token_ids": reasoning_token_ids,
                "reasoning_token_ids_sha256": hashlib.sha256(
                    canonical_json_bytes(reasoning_token_ids)
                ).hexdigest(),
                "reasoning_sha256": hashlib.sha256(
                    reasoning_text.encode("utf-8")
                ).hexdigest(),
                "request_runtime": {
                    "device": "cuda:0",
                    "latency_seconds": 1.0,
                    "peak_memory_allocated_bytes": 1024,
                    "thinking_mode": "on",
                },
            },
        },
    }
    return failed


class GateValidationTests(unittest.TestCase):
    """Use one real formal prepared release; never substitute fake shared PNGs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name).resolve()
        cls.protocol = load_protocol()
        cls.prepared = prepare_dataset(cls.root).prepared_root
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
        cls.results = cls.root / "results"
        cls.results.mkdir()
        cls._write_perfect_predictions()
        cls.base_attestation = build_gate_attestation(
            protocol=cls.protocol,
            prepared_root=cls.prepared,
            model_lock_dir=cls.model_locks,
            g3_predictions_path=cls.g3_predictions,
            g3t_predictions_path=cls.g3t_predictions,
            g4_calibration_predictions_path=cls.g4_calibration_predictions,
            g4_dev_predictions_path=cls.g4_dev_predictions,
            allow_test_backend=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    @classmethod
    def _write_perfect_predictions(cls) -> None:
        perception_labels = read_jsonl(
            cls.prepared / "scorer_only" / "labels" / "perception.jsonl"
        )
        perception_responses = {
            f"perception_calibration.frozen.{row['fixture_id']}": (
                canonical_perception_completion(row["target"])
            )
            for row in perception_labels
        }
        cls.g3_predictions = cls.results / "g3.jsonl"
        evaluate_perception_manifest(
            backend=MockBackend(perception_responses),
            protocol=cls.protocol,
            manifest_path=(
                cls.prepared / "public" / "manifests" / "perception.jsonl"
            ),
            public_root=cls.prepared / "public",
            prompt_path=(
                cls.prepared
                / "locks"
                / str(cls.protocol["prompts"]["perception"])
            ),
            output_path=cls.g3_predictions,
        )

        temporal_labels = read_jsonl(
            cls.prepared / "scorer_only" / "labels" / "temporal.jsonl"
        )
        temporal_responses = {
            f"temporal_calibration.frozen.{row['fixture_id']}": (
                canonical_temporal_completion(row["target"])
            )
            for row in temporal_labels
        }
        cls.g3t_predictions = cls.results / "g3t.jsonl"
        evaluate_temporal_manifest(
            backend=MockBackend(temporal_responses),
            protocol=cls.protocol,
            manifest_path=(
                cls.prepared / "public" / "manifests" / "temporal.jsonl"
            ),
            public_root=cls.prepared / "public",
            prompt_path=(
                cls.prepared
                / "locks"
                / str(cls.protocol["prompts"]["temporal"])
            ),
            output_path=cls.g3t_predictions,
        )

        cls.g4_calibration_predictions = cls.results / "g4_calibration.jsonl"
        cls.g4_dev_predictions = cls.results / "g4_dev.jsonl"
        for split, output in (
            ("calibration", cls.g4_calibration_predictions),
            ("dev", cls.g4_dev_predictions),
        ):
            labels = read_jsonl(
                cls.prepared / "scorer_only" / "labels" / f"{split}.jsonl"
            )
            responses = {
                f"oracle_symbolic.thinking_on.frozen.{row['episode_id']}": (
                    canonical_rule_completion(
                        rule_from_mapping(row["target"])
                    )
                )
                for row in labels
            }
            evaluate_oracle_manifest(
                backend=MockBackend(responses),
                protocol=cls.protocol,
                manifest_path=(
                    cls.prepared / "controls" / "oracle" / f"{split}.jsonl"
                ),
                prompt_path=(
                    cls.prepared
                    / "locks"
                    / str(cls.protocol["prompts"]["rule_oracle"])
                ),
                output_path=output,
                thinking_mode="on",
            )

    def _write_attestation(self, value: object, name: str) -> Path:
        path = self.root / name
        atomic_write_json(path, value)
        self.addCleanup(path.unlink, missing_ok=True)
        return path

    def test_complete_v2_attestation_roundtrip(self) -> None:
        path = self._write_attestation(
            self.base_attestation,
            "complete-v2-attestation.json",
        )
        result = validate_and_recompute_gates(
            protocol=self.protocol,
            prepared_root=self.prepared,
            attestation_path=path,
            allow_test_backend=True,
        )
        self.assertEqual(result.recomputed_report["status"], "PASS")
        self.assertEqual(result.recomputed_report["G1"]["visibly_unique"], 464)
        self.assertEqual(result.recomputed_report["G3"]["exact_count"], 32)
        self.assertEqual(result.recomputed_report["G3T"]["exact_count"], 16)
        self.assertEqual(
            result.recomputed_report["G4"]["calibration"]["exact_count"],
            16,
        )
        self.assertEqual(result.recomputed_report["G4"]["dev"]["exact_count"], 64)

    def test_standalone_freeze_validator_accepts_v2_and_recomputes(self) -> None:
        path = self._write_attestation(
            self.base_attestation,
            "standalone-freeze-v2-attestation.json",
        )
        evidence = _validate_gate_attestation(
            path=path,
            protocol=self.protocol,
            protocol_path=(
                Path(__file__).resolve().parents[1]
                / "config"
                / "protocol.json"
            ),
            prepared=self.prepared,
            model_lock_dir=self.model_locks,
            allow_test_backend=True,
        )
        self.assertIn("g3_predictions", evidence)
        self.assertIn("g3t_predictions", evidence)

    def test_post_attestation_raw_prediction_tampering_is_rejected(self) -> None:
        path = self._write_attestation(
            self.base_attestation,
            "post-attestation-tamper.json",
        )
        original = self.g3_predictions.read_bytes()
        try:
            self.g3_predictions.write_bytes(original + b"\\n")
            with self.assertRaisesRegex(ValueError, "evidence hash mismatch"):
                validate_and_recompute_gates(
                    protocol=self.protocol,
                    prepared_root=self.prepared,
                    attestation_path=path,
                    allow_test_backend=True,
                )
        finally:
            self.g3_predictions.write_bytes(original)

    def test_request_self_hash_cannot_hide_prompt_or_image_tampering(self) -> None:
        rows = read_jsonl(self.g3_predictions)
        rows[0]["request"]["messages"][0]["content"][0]["text"] = "tampered"
        rows[0]["request_sha256"] = hashlib.sha256(
            json.dumps(
                rows[0]["request"],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        expected = _expected_perception_requests(
            prepared=self.prepared,
            protocol=self.protocol,
        )
        with self.assertRaisesRegex(ValueError, "independently reconstructed"):
            _validate_prediction_rows(
                rows,
                id_field="fixture_id",
                expected_condition="perception_calibration",
                expected_seed=None,
                expected_thinking_mode="off",
                expected_requests=expected,
                protocol=self.protocol,
                label="G3",
                allow_test_backend=True,
            )

    def test_request_candidate_set_is_frozen_not_self_attested(self) -> None:
        rows = read_jsonl(self.g3t_predictions)
        rows[0]["request"]["allowed_completions"] = [
            rows[0]["raw_text"]
        ]
        rows[0]["request_sha256"] = hashlib.sha256(
            json.dumps(
                rows[0]["request"],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        expected = _expected_temporal_requests(
            prepared=self.prepared,
            protocol=self.protocol,
        )
        with self.assertRaisesRegex(ValueError, "independently reconstructed"):
            _validate_prediction_rows(
                rows,
                id_field="fixture_id",
                expected_condition="temporal_calibration",
                expected_seed=None,
                expected_thinking_mode="off",
                expected_requests=expected,
                protocol=self.protocol,
                label="G3T",
                allow_test_backend=True,
            )

    def test_g3_joint_exact_gate_cannot_be_replaced_by_marginals(self) -> None:
        rows = read_jsonl(self.g3_predictions)
        # Three disjoint errors leave every field at 31/32, but exact is 29/32.
        # A fourth disjoint error leaves field marginals >=30 while exact 28,
        # which must fail the frozen joint threshold.
        fields = ("agent_on_switch", "red_door", "blue_door", "agent_on_switch")
        for index, field in enumerate(fields):
            parsed = json.loads(rows[index]["raw_text"])
            if field == "agent_on_switch":
                parsed[field] = "blue" if parsed[field] == "red" else "red"
            else:
                parsed[field] = "open" if parsed[field] == "closed" else "closed"
            rows[index]["raw_text"] = _compact(parsed)
            rows[index]["completion_sha256"] = hashlib.sha256(
                rows[index]["raw_text"].encode("utf-8")
            ).hexdigest()
        path = self.results / "g3-marginals-only.jsonl"
        write_jsonl(path, rows)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaisesRegex(ValueError, "frozen threshold"):
            _recompute_g3(
                protocol=self.protocol,
                prepared=self.prepared,
                predictions_path=path,
                allow_test_backend=True,
            )

    def test_g3t_joint_exact_gate_cannot_be_replaced_by_marginals(self) -> None:
        rows = read_jsonl(self.g3t_predictions)
        fields = ("agent_moved", "red_door_change", "blue_door_change")
        alternatives = {
            "red_door_change": {
                "closed_to_open": "no_change",
                "open_to_closed": "no_change",
                "no_change": "closed_to_open",
            },
            "blue_door_change": {
                "closed_to_open": "no_change",
                "open_to_closed": "no_change",
                "no_change": "closed_to_open",
            },
        }
        for index, field in enumerate(fields):
            parsed = json.loads(rows[index]["raw_text"])
            transition = parsed["transitions"][0]
            if field == "agent_moved":
                transition[field] = not transition[field]
            else:
                transition[field] = alternatives[field][transition[field]]
            rows[index]["raw_text"] = canonical_temporal_completion(parsed)
            rows[index]["completion_sha256"] = hashlib.sha256(
                rows[index]["raw_text"].encode("utf-8")
            ).hexdigest()
        path = self.results / "g3t-marginals-only.jsonl"
        write_jsonl(path, rows)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaisesRegex(ValueError, "frozen threshold"):
            _recompute_g3t(
                protocol=self.protocol,
                prepared=self.prepared,
                predictions_path=path,
                allow_test_backend=True,
            )

    def test_g4_thinking_output_failure_is_scoreable_invalid(self) -> None:
        rows = read_jsonl(self.g4_calibration_predictions)
        rows[0] = _as_formal_thinking_failure(rows[0], self.protocol)
        path = self.results / "g4-one-scoreable-thinking-failure.jsonl"
        write_jsonl(path, rows)
        self.addCleanup(path.unlink, missing_ok=True)

        report = _recompute_g4_split(
            protocol=self.protocol,
            prepared=self.prepared,
            split="calibration",
            total_key="calibration_total",
            minimum_key="calibration_min_exact",
            predictions_path=path,
            probe_evaluator=None,
            allow_test_backend=True,
        )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["denominator"], 16)
        self.assertEqual(report["parse_count"], 15)
        self.assertEqual(report["exact_count"], 15)

    def test_tampered_g4_thinking_failure_metadata_is_rejected(self) -> None:
        base_rows = read_jsonl(self.g4_calibration_predictions)
        base_rows[0] = _as_formal_thinking_failure(
            base_rows[0],
            self.protocol,
        )
        reasoning_ids = base_rows[0]["generation"]["metadata"][
            "model_output_failure"
        ]["reasoning_token_ids"]
        same_length_tampered_ids = list(reasoning_ids)
        same_length_tampered_ids[0] += 1
        mutations = {
            "ordinary-backend-error": (
                ("kind",),
                "backend_error",
            ),
            "unknown-reason": (
                ("reason",),
                "cuda_error",
            ),
            "retry": (
                ("retry_count",),
                1,
            ),
            "wrong-thinking-mode": (
                ("thinking_mode",),
                "off",
            ),
            "reasoning-hash": (
                ("reasoning_sha256",),
                "0" * 64,
            ),
            "token-count": (
                ("reasoning_tokens_generated",),
                1,
            ),
            "same-length-token-id": (
                ("reasoning_token_ids",),
                same_length_tampered_ids,
            ),
        }
        for name, (path_parts, replacement) in mutations.items():
            with self.subTest(name=name):
                rows = copy.deepcopy(base_rows)
                failure = rows[0]["generation"]["metadata"][
                    "model_output_failure"
                ]
                cursor = failure
                for part in path_parts[:-1]:
                    cursor = cursor[part]
                cursor[path_parts[-1]] = replacement
                path = self.results / f"g4-tampered-failure-{name}.jsonl"
                write_jsonl(path, rows)
                self.addCleanup(path.unlink, missing_ok=True)
                with self.assertRaises(ValueError):
                    _recompute_g4_split(
                        protocol=self.protocol,
                        prepared=self.prepared,
                        split="calibration",
                        total_key="calibration_total",
                        minimum_key="calibration_min_exact",
                        predictions_path=path,
                        probe_evaluator=None,
                        allow_test_backend=True,
                    )

    def test_forged_attestation_count_is_not_trusted(self) -> None:
        forged = copy.deepcopy(self.base_attestation)
        forged["gates"]["G3"]["denominator"] = 31
        path = self._write_attestation(forged, "forged-count.json")
        with self.assertRaisesRegex(ValueError, "G3 self-reported"):
            validate_and_recompute_gates(
                protocol=self.protocol,
                prepared_root=self.prepared,
                attestation_path=path,
                allow_test_backend=True,
            )

    def test_prediction_evidence_outer_hash_is_checked(self) -> None:
        forged = copy.deepcopy(self.base_attestation)
        evidence = forged["gates"]["G3"]["predictions"]
        self.assertEqual(evidence["sha256"], sha256_file(self.g3_predictions))
        evidence["sha256"] = "0" * 64
        path = self._write_attestation(forged, "forged-outer-hash.json")
        with self.assertRaisesRegex(ValueError, "evidence hash mismatch"):
            validate_and_recompute_gates(
                protocol=self.protocol,
                prepared_root=self.prepared,
                attestation_path=path,
                allow_test_backend=True,
            )


if __name__ == "__main__":
    unittest.main()
