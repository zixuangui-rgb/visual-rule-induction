from __future__ import annotations

import copy
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from j4c_evidence_paths.alignment import (
    PUBLIC_RELATIVE,
    _validate_observer_bundle,
    audit_bundle,
)
from j4c_evidence_paths.common import (
    ContractError,
    canonical_json,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from j4c_evidence_paths.config import (
    EXPECTED_GENERATION_PROFILE,
    EXPECTED_MODEL_BINDING,
    EXPECTED_PATHS,
    load_config,
    validate_config,
)
from j4c_evidence_paths.dsl import artifact_for_rule, parse_artifact
from j4c_evidence_paths.inference import _validate_runtime, extract_answer
from j4c_evidence_paths.panel import (
    PANEL_MANIFEST,
    PRIVATE_INDEX,
    PUBLIC_REQUESTS,
    audit_panel,
    build_panel,
)
from j4c_evidence_paths.scoring import score_panel, score_records


ROOT = Path(__file__).resolve().parents[1]


def _generic_responses(labels: list[dict], *, perfect: bool) -> list[dict]:
    rows = []
    for label in labels:
        artifact = label["gold_artifact"] if perfect else artifact_for_rule("C0")
        for path_id in EXPECTED_PATHS:
            rows.append(
                {
                    "schema_version": 1,
                    "request_id": f"test:{label['sample_id']}:{path_id}",
                    "sample_id": label["sample_id"],
                    "root_id": label["root_id"],
                    "path_id": path_id,
                    "raw_text": canonical_json(artifact),
                    "answer_text": canonical_json(artifact),
                    "runtime_error": None,
                    "truncated": False,
                    "mock": True,
                }
            )
    return rows


class TestJ4CCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.panel = Path(cls.temp.name) / "panel"
        build_panel(cls.panel, base=ROOT)
        cls.requests = read_jsonl(cls.panel / PUBLIC_REQUESTS)
        cls.index = read_jsonl(cls.panel / PRIVATE_INDEX)
        cls.labels = read_jsonl(ROOT / "data/scorer_only/labels.jsonl")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_config_is_frozen_as_diagnostic_without_performance_gate(self) -> None:
        config = load_config(ROOT)
        formal = config["formal_run"]
        self.assertEqual(config["status"], "post_result_frozen_diagnostic")
        self.assertEqual(formal["activation_status"], "frozen_diagnostic")
        self.assertEqual(formal["active_paths"], EXPECTED_PATHS)
        self.assertEqual(formal["request_count"], 1024)
        self.assertEqual(formal["model_binding"], EXPECTED_MODEL_BINDING)
        self.assertEqual(
            formal["generation_profile"], EXPECTED_GENERATION_PROFILE
        )
        self.assertEqual(
            config["evaluation"]["secondary_metrics"],
            [
                "mapping_exact",
                "door_response_exact",
                "parse_rate",
                "truncation_rate",
                "exact_given_parsed",
                "confusion_by_gold_rule",
                "prediction_distribution",
                "paired_root_differences",
                "input_size_and_inference_cost",
            ],
        )
        self.assertFalse(formal["reuse_valid_j4a_structured_responses"])
        self.assertIsNone(config["evaluation"]["performance_gate"])
        self.assertTrue(
            config["fairness_contract"]["native_information_budgets_are_not_equal"]
        )

    def test_reference_runtime_cannot_override_visual_preprocessing(self) -> None:
        config = load_config(ROOT)
        runtime = read_json(ROOT / "config/runtime.example.json")
        _validate_runtime(runtime, config)
        runtime["processor_load_kwargs"]["max_pixels"] = 1000
        with self.assertRaises(ContractError):
            _validate_runtime(runtime, config)

    def test_validator_rejects_frozen_science_mutation(self) -> None:
        for name, path, value in (
            ("model", ("model_binding", "model_id"), "Other/Model"),
            ("generation", ("generation_profile", "temperature"), 0.2),
        ):
            with self.subTest(name=name):
                config = copy.deepcopy(load_config(ROOT))
                config["formal_run"][path[0]][path[1]] = value
                with self.assertRaises(ContractError):
                    validate_config(config)

    def test_bundled_alignment_contract(self) -> None:
        result = audit_bundle(base=ROOT)
        self.assertEqual(result["roots"], 64)
        self.assertEqual(result["tasks"], 256)
        self.assertEqual(result["paths_per_task"], 4)
        self.assertEqual(result["unique_images"], 256)
        self.assertEqual(
            result["class_counts"], {"C0": 64, "C1": 64, "C2": 64, "C3": 64}
        )
        self.assertTrue(result["data_ready"])
        self.assertIsNone(result["performance_gate"])

    def test_panel_has_complete_paired_opaque_requests(self) -> None:
        result = audit_panel(self.panel, base=ROOT)
        self.assertEqual(result["requests"], 1024)
        self.assertEqual(result["samples"], 256)
        self.assertEqual(result["roots"], 64)
        self.assertEqual(result["path_counts"], {path: 256 for path in EXPECTED_PATHS})
        self.assertTrue(result["diagnostic_not_confirmation"])

        by_sample: dict[str, list[dict]] = defaultdict(list)
        request_by_id = {row["request_id"]: row for row in self.requests}
        for row in self.index:
            by_sample[row["sample_id"]].append(row)
        for rows in by_sample.values():
            self.assertEqual({row["path_id"] for row in rows}, set(EXPECTED_PATHS))
            self.assertEqual(len({row["request_seed"] for row in rows}), 1)
        for private in self.index:
            request = request_by_id[private["request_id"]]
            self.assertEqual(
                set(request),
                {
                    "schema_version",
                    "request_id",
                    "input_sha256",
                    "request_seed",
                    "model_input",
                },
            )
            serialized = canonical_json(request["model_input"])
            self.assertNotIn(private["sample_id"], serialized)
            self.assertNotIn(private["root_id"], serialized)
            self.assertNotIn(private["path_id"], serialized)
            self.assertNotIn("gold_artifact", serialized)
            self.assertNotIn("gold_rule_id", serialized)
            images = request["model_input"]["ordered_image_assets"]
            self.assertEqual(
                len(images), 4 if private["path_id"] == "direct_rgb_public_input" else 0
            )

    def test_every_path_receives_the_same_rule_contract(self) -> None:
        contract = (ROOT / "prompts/rule_contract.txt").read_text(
            encoding="utf-8"
        ).strip()
        self.assertTrue(contract)
        self.assertTrue(
            all(request["model_input"]["system_text"].endswith(contract) for request in self.requests)
        )

    def test_catalog_envelope_is_not_a_model_message(self) -> None:
        row = read_jsonl(ROOT / "data" / PUBLIC_RELATIVE)[0]
        self.assertEqual(set(row["paths"]), set(EXPECTED_PATHS))
        for path_id in EXPECTED_PATHS:
            payload = row["paths"][path_id]["payload"]
            text = canonical_json(payload)
            self.assertNotIn(row["sample_id"], text)
            self.assertNotIn(row["root_id"], text)
            self.assertNotIn(path_id, text)
            self.assertNotIn("gold_artifact", text)
            self.assertNotIn("gold_rule_id", text)

    def test_strict_rule_parser_rejects_repairs_extra_text_and_duplicates(self) -> None:
        self.assertEqual(
            parse_artifact('{"switch_mapping":"cross_color","door_response":"toggle"}'),
            artifact_for_rule("C3"),
        )
        for invalid in (
            'Answer: {"switch_mapping":"cross_color","door_response":"toggle"}',
            '{"switch_mapping":"cross_color","door_response":"toggle","confidence":1}',
            '{"switch_mapping":"same_color","switch_mapping":"cross_color",'
            '"door_response":"toggle"}',
        ):
            with self.assertRaises(ContractError):
                parse_artifact(invalid)

    def test_warning_vocabulary_cannot_carry_answer_text(self) -> None:
        row = read_jsonl(ROOT / "data" / PUBLIC_RELATIVE)[0]
        payload = copy.deepcopy(row["paths"]["structured_observed_support"]["payload"])
        payload["observer_records"][0]["low_level_warnings"].append("gold_rule_C3")
        with self.assertRaises(ContractError):
            _validate_observer_bundle(payload, expected_count=3, label="test")

    def test_model_independent_scorer_sanity_bounds(self) -> None:
        constant = score_records(
            self.labels,
            _generic_responses(self.labels, perfect=False),
            EXPECTED_PATHS,
            bootstrap_resamples=40,
            allow_mock=True,
        )
        perfect = score_records(
            self.labels,
            _generic_responses(self.labels, perfect=True),
            EXPECTED_PATHS,
            bootstrap_resamples=40,
            allow_mock=True,
        )
        for path_id in EXPECTED_PATHS:
            self.assertEqual(constant["paths"][path_id]["sample_full_rule_exact"], 0.25)
            self.assertEqual(
                constant["paths"][path_id]["root_macro_full_rule_exact"]["estimate"],
                0.25,
            )
            self.assertEqual(constant["paths"][path_id]["prediction_distribution"], {"C0": 256})
            self.assertEqual(perfect["paths"][path_id]["sample_full_rule_exact"], 1.0)
            self.assertEqual(perfect["paths"][path_id]["parse_rate"], 1.0)

        mixed = _generic_responses(self.labels, perfect=False)
        labels = {row["sample_id"]: row for row in self.labels}
        for response in mixed:
            if response["path_id"] == "structured_predicted_query":
                answer = canonical_json(labels[response["sample_id"]]["gold_artifact"])
                response["raw_text"] = answer
                response["answer_text"] = answer
        directional = score_records(
            self.labels,
            mixed,
            EXPECTED_PATHS,
            bootstrap_resamples=40,
            allow_mock=True,
        )
        self.assertEqual(
            directional["paired_root_differences"][
                "structured_predicted_query_minus_direct_rgb_public_input"
            ]["estimate"],
            0.75,
        )

    def _formal_responses(self) -> list[dict]:
        labels = {row["sample_id"]: row for row in self.labels}
        private = {row["request_id"]: row for row in self.index}
        rows = []
        for request in self.requests:
            index = private[request["request_id"]]
            answer = canonical_json(labels[index["sample_id"]]["gold_artifact"])
            rows.append(
                {
                    "schema_version": 1,
                    "request_id": request["request_id"],
                    "input_sha256": request["input_sha256"],
                    "request_seed": request["request_seed"],
                    "raw_text": "<think>test</think>" + answer,
                    "answer_text": answer,
                    "runtime_error": None,
                    "truncated": False,
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "image_count": len(request["model_input"]["ordered_image_assets"]),
                    "latency_seconds": 0.1,
                    "mock": False,
                }
            )
        return rows

    def _write_run(self, name: str, responses: list[dict]) -> tuple[Path, Path]:
        run = Path(self.temp.name) / name
        run.mkdir()
        response_path = run / "responses.jsonl"
        meta_path = run / "run_meta.json"
        write_jsonl(response_path, responses)
        config = load_config(ROOT)
        write_json(
            meta_path,
            {
                "schema_version": 1,
                "protocol_id": config["protocol_id"],
                "backend_id": "unit_test_backend",
                "model_binding": config["formal_run"]["model_binding"],
                "generation_profile": config["formal_run"]["generation_profile"],
                "request_seed_applied": True,
                "config_sha256": sha256_file(ROOT / "config/experiment.json"),
                "panel_manifest_sha256": sha256_file(self.panel / PANEL_MANIFEST),
                "requests_sha256": sha256_file(self.panel / PUBLIC_REQUESTS),
                "responses_sha256": sha256_file(response_path),
                "rows": len(responses),
                "runtime_errors": 0,
                "mock": False,
                "performance_gate": None,
            },
        )
        return response_path, meta_path

    def test_formal_score_joins_private_index_and_keeps_fixed_denominator(self) -> None:
        responses = self._formal_responses()
        responses[0]["truncated"] = True
        responses[0]["output_tokens"] = 8192
        response_path, meta_path = self._write_run("formal_truncated", responses)
        output = response_path.parent / "report.json"
        report = score_panel(self.panel, response_path, meta_path, output, base=ROOT)
        affected = next(
            row["path_id"]
            for row in self.index
            if row["request_id"] == responses[0]["request_id"]
        )
        self.assertEqual(report["score"]["paths"][affected]["responses"], 256)
        self.assertEqual(report["score"]["paths"][affected]["truncation_rate"], 1 / 256)
        self.assertEqual(
            report["score"]["paths"][affected]["sample_full_rule_exact"],
            255 / 256,
        )
        self.assertEqual(
            report["labels_sha256"],
            sha256_file(ROOT / "data/scorer_only/labels.jsonl"),
        )
        self.assertEqual(
            report["secondary_metrics"],
            load_config(ROOT)["evaluation"]["secondary_metrics"],
        )
        self.assertIsNone(report["performance_gate"])

    def test_formal_score_rejects_mock_extraction_error_and_runtime_error(self) -> None:
        mutations = {
            "mock": lambda rows: rows[0].__setitem__("mock", True),
            "extraction": lambda rows: rows[0].__setitem__("answer_text", "{}"),
            "runtime": lambda rows: rows[0].__setitem__("runtime_error", "oom"),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                rows = self._formal_responses()
                mutate(rows)
                response_path, meta_path = self._write_run(f"reject_{name}", rows)
                with self.assertRaises(ContractError):
                    score_panel(
                        self.panel,
                        response_path,
                        meta_path,
                        response_path.parent / "report.json",
                        base=ROOT,
                    )

    def test_formal_score_rejects_inconsistent_truncation_metadata(self) -> None:
        cases = {
            "cap_without_flag": (8192, False),
            "flag_below_cap": (20, True),
        }
        for name, (output_tokens, truncated) in cases.items():
            with self.subTest(name=name):
                rows = self._formal_responses()
                rows[0]["output_tokens"] = output_tokens
                rows[0]["truncated"] = truncated
                response_path, meta_path = self._write_run(
                    f"reject_truncation_{name}", rows
                )
                with self.assertRaises(ContractError):
                    score_panel(
                        self.panel,
                        response_path,
                        meta_path,
                        response_path.parent / "report.json",
                        base=ROOT,
                    )

    def test_formal_score_allows_unavailable_descriptive_cost_fields(self) -> None:
        rows = self._formal_responses()
        affected_request = rows[0]["request_id"]
        rows[0]["input_tokens"] = None
        rows[0]["latency_seconds"] = None
        response_path, meta_path = self._write_run("optional_cost", rows)
        report = score_panel(
            self.panel,
            response_path,
            meta_path,
            response_path.parent / "report.json",
            base=ROOT,
        )
        affected_path = next(
            row["path_id"] for row in self.index if row["request_id"] == affected_request
        )
        cost = report["inference_cost_by_path"][affected_path]
        self.assertEqual(cost["input_tokens_coverage"], 255 / 256)
        self.assertEqual(cost["latency_coverage"], 255 / 256)

    def test_formal_score_rejects_missing_and_duplicate_responses(self) -> None:
        cases = {
            "missing": self._formal_responses()[:-1],
            "duplicate": self._formal_responses() + [self._formal_responses()[0]],
        }
        for name, rows in cases.items():
            with self.subTest(name=name):
                response_path, meta_path = self._write_run(f"reject_{name}", rows)
                with self.assertRaises(ContractError):
                    score_panel(
                        self.panel,
                        response_path,
                        meta_path,
                        response_path.parent / "report.json",
                        base=ROOT,
                    )

    def test_h0_and_q0_are_rule_invariant_within_each_root(self) -> None:
        rows = read_jsonl(ROOT / "data" / PUBLIC_RELATIVE)
        h0_by_root: dict[str, set[str]] = defaultdict(set)
        q0_by_root: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            direct = row["paths"]["direct_rgb_public_input"]["payload"]
            h0_by_root[row["root_id"]].add(
                direct["support_history"]["frames"][0]["frame_id"]
            )
            q0_by_root[row["root_id"]].add(
                direct["query_context"]["current_frame"]["frame_id"]
            )
        self.assertEqual(len(h0_by_root), 64)
        self.assertTrue(all(len(values) == 1 for values in h0_by_root.values()))
        self.assertTrue(all(len(values) == 1 for values in q0_by_root.values()))

    def test_receipt_remains_a_data_construction_receipt(self) -> None:
        receipt = read_json(ROOT / "data/source_receipt.json")
        self.assertFalse(receipt["formal_requests_built"])
        self.assertFalse(receipt["formal_model_bound"])
        self.assertIsNone(receipt["performance_gate"])

    def test_answer_extraction_never_repairs_json(self) -> None:
        self.assertEqual(extract_answer("<think>x</think>{}", thinking=True), "{}")
        self.assertEqual(extract_answer("not-json", thinking=True), "not-json")

    def test_shared_json_reader_rejects_duplicate_keys_and_nonfinite_numbers(self) -> None:
        directory = Path(self.temp.name) / "strict_json"
        directory.mkdir()
        for name, text in {
            "duplicate.json": '{"x":1,"x":2}',
            "nan.json": '{"x":NaN}',
            "overflow.json": '{"x":1e9999}',
        }.items():
            path = directory / name
            path.write_text(text, encoding="utf-8")
            with self.subTest(name=name), self.assertRaises(ContractError):
                read_json(path)


if __name__ == "__main__":
    unittest.main()
