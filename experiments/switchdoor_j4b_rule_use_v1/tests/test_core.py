from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile
import unittest

from j4b_rule_use.common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    sha256_file,
    stable_digest,
    write_json,
    write_jsonl,
)
from j4b_rule_use.config import load_config
from j4b_rule_use.data import audit_source
from j4b_rule_use.dsl import parse_doors
from j4b_rule_use.panel import audit_panel, build_panel
from j4b_rule_use.scoring import make_mock_responses, score


class J4BContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = package_root()
        self.config = load_config(self.root)
        self.temporary = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temporary.name)
        self.j4a_records, self.j4a_report = self._write_j4a_sources()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_j4a_sources(
        self, *, invalid_sample: str | None = None, all_invalid: bool = False
    ) -> tuple[Path, Path]:
        samples = read_jsonl(self.root / "data/source/samples.jsonl")
        records = []
        for sample in samples:
            invalid = all_invalid or sample["sample_id"] == invalid_sample
            records.append(
                {
                    "schema_version": 1,
                    "request_id": f"j4a_{sample['sample_id']}",
                    "sample_id": sample["sample_id"],
                    "root_id": sample["root_id"],
                    "profile": self.config["source"]["j4a_profile"],
                    "condition": self.config["source"]["j4a_condition"],
                    "gold_rule_id": sample["gold_rule_id"],
                    "predicted_rule_id": (
                        "INVALID" if invalid else sample["gold_rule_id"]
                    ),
                    "parse_valid": not invalid,
                    "full_exact": not invalid,
                    "mapping_exact": not invalid,
                    "response_exact": not invalid,
                    "behavioral_all8_exact": not invalid,
                    "runtime_error": None,
                    "truncated": False,
                }
            )
        records_path = self.tmp / (
            "j4a_records_invalid.jsonl"
            if invalid_sample or all_invalid
            else "j4a_records.jsonl"
        )
        report_path = self.tmp / (
            "j4a_report_invalid.json"
            if invalid_sample or all_invalid
            else "j4a_report.json"
        )
        write_jsonl(records_path, records)
        write_json(
            report_path,
            {
                "schema_version": 1,
                "protocol_id": self.config["source"]["j4a_protocol_id"],
                "stage": "J4A",
                "model": self.config["model"],
                "primary": {
                    "profile": self.config["source"]["j4a_profile"],
                    "condition": self.config["source"]["j4a_condition"],
                },
                "execution_metadata": {
                    self.config["source"]["j4a_profile"]: {
                        "model_id": self.config["model"]["model_id"],
                        "model_revision": self.config["model"]["revision"],
                        "adapter_path": None,
                        "new_training": False,
                        "precision": self.config["model"]["precision"],
                        "quantization": self.config["model"]["quantization"],
                        "profile": self.config["source"]["j4a_profile"],
                        "runtime_errors": 0,
                    }
                },
                "performance_gate": None,
            },
        )
        return records_path, report_path

    def _panel(self, name: str = "panel") -> Path:
        panel = self.tmp / name
        build_panel(self.j4a_records, self.j4a_report, panel, base=self.root)
        return panel

    def test_config_and_frozen_source(self) -> None:
        audit = audit_source(base=self.root)
        self.assertEqual(audit["roots"], 16)
        self.assertEqual(audit["samples"], 64)
        self.assertEqual(audit["probes"], 128)
        self.assertEqual(audit["red_switch_roots"], 8)
        self.assertEqual(audit["blue_switch_roots"], 8)
        self.assertIsNone(self.config["evaluation"]["performance_gate"])
        receipt = read_json(self.root / "data/source/receipt.json")
        expected = sorted(
            receipt["source_root_ids"],
            key=lambda value: (
                stable_digest(self.config["source"]["selection_salt"], value),
                value,
            ),
        )[:16]
        self.assertEqual(receipt["selected_root_ids"], expected)

    def test_panel_is_complete_paired_and_private(self) -> None:
        panel = self._panel()
        audit = audit_panel(
            self.j4a_records, self.j4a_report, panel, base=self.root
        )
        self.assertEqual(audit["requests"], 640)
        self.assertEqual(audit["paired_seed_groups"], 128)
        self.assertEqual(set(audit["contexts"].values()), {128})
        public = read_jsonl(panel / "public/requests.jsonl")
        private = read_jsonl(panel / "scorer_only/labels.jsonl")
        self.assertEqual(Counter(row["context"] for row in private), {
            "oracle_rule": 128,
            "predicted_rule": 128,
            "flip_mapping_rule": 128,
            "flip_response_rule": 128,
            "no_rule": 128,
        })
        seeds: dict[tuple[str, str], set[int]] = defaultdict(set)
        for row in private:
            seeds[(row["sample_id"], row["probe_role"])].add(row["request_seed"])
        self.assertTrue(all(len(values) == 1 for values in seeds.values()))
        for row in public:
            self.assertEqual(
                set(row),
                {"schema_version", "request_id", "messages", "messages_sha256", "request_seed"},
            )
            visible = canonical_json(row["messages"])
            for forbidden in (
                "oracle_rule",
                "flip_mapping_rule",
                "gold_rule_id",
                "sample_id",
                "root_id",
                "expected_under",
            ):
                self.assertNotIn(forbidden, visible)

    def test_registered_interventions_always_change_consequence(self) -> None:
        panel = self._panel()
        labels = read_jsonl(panel / "scorer_only/labels.jsonl")
        by_key = {
            (row["sample_id"], row["probe_role"], row["context"]): row
            for row in labels
        }
        sample_ids = {row["sample_id"] for row in labels}
        for sample_id in sample_ids:
            oracle_mapping = by_key[
                (sample_id, "mapping_both_closed", "oracle_rule")
            ]["expected_under_supplied_rule"]
            flipped_mapping = by_key[
                (sample_id, "mapping_both_closed", "flip_mapping_rule")
            ]["expected_under_supplied_rule"]
            oracle_response = by_key[
                (sample_id, "response_both_open", "oracle_rule")
            ]["expected_under_supplied_rule"]
            flipped_response = by_key[
                (sample_id, "response_both_open", "flip_response_rule")
            ]["expected_under_supplied_rule"]
            self.assertNotEqual(oracle_mapping, flipped_mapping)
            self.assertNotEqual(oracle_response, flipped_response)

    def test_strict_output_parser(self) -> None:
        self.assertEqual(
            parse_doors('{"red":"open","blue":"closed"}'),
            {"red": "open", "blue": "closed"},
        )
        for invalid in (
            '{"red":"open"}',
            '{"red":"open","blue":"closed","extra":1}',
            '{"red":"ajar","blue":"closed"}',
            '{"red":"open","red":"closed","blue":"closed"}',
            "```json\n{\"red\":\"open\",\"blue\":\"closed\"}\n```",
        ):
            with self.assertRaises(ContractError):
                parse_doors(invalid)

    def _mock_score(self, mode: str, name: str) -> dict:
        panel = self._panel(f"panel_{name}")
        responses = self.tmp / f"responses_{name}.jsonl"
        make_mock_responses(panel, responses, mode, base=self.root)
        return score(
            panel,
            responses,
            self.tmp / f"score_{name}",
            allow_mock=True,
            base=self.root,
        )

    def test_perfect_supplied_rule_mock_passes_causal_metric(self) -> None:
        report = self._mock_score("supplied", "supplied")
        self.assertEqual(report["primary"]["estimate"], 1.0)
        self.assertEqual(report["interventions"]["mapping"], 1.0)
        self.assertEqual(report["interventions"]["response"], 1.0)
        self.assertEqual(report["predicted_chain"]["application_given_valid"], 1.0)
        self.assertIsNone(report["performance_gate"])

    def test_true_rule_and_constant_mocks_fail_causal_metric(self) -> None:
        true_report = self._mock_score("true", "true")
        constant_report = self._mock_score("constant", "constant")
        self.assertEqual(true_report["primary"]["estimate"], 0.0)
        self.assertEqual(constant_report["primary"]["estimate"], 0.0)

    def test_invalid_j4a_source_stays_in_full_chain_denominator(self) -> None:
        first_sample = read_jsonl(self.root / "data/source/samples.jsonl")[0]["sample_id"]
        invalid_records, invalid_report = self._write_j4a_sources(
            invalid_sample=first_sample
        )
        panel = self.tmp / "panel_invalid_source"
        build_panel(invalid_records, invalid_report, panel, base=self.root)
        responses = self.tmp / "responses_invalid_source.jsonl"
        make_mock_responses(panel, responses, "supplied", base=self.root)
        report = score(
            panel,
            responses,
            self.tmp / "score_invalid_source",
            allow_mock=True,
            base=self.root,
        )
        self.assertEqual(report["predicted_chain"]["valid_source_samples"], 63)
        self.assertAlmostEqual(
            report["predicted_chain"]["source_rule_valid_rate"], 63 / 64
        )
        self.assertEqual(report["predicted_chain"]["application_given_valid"], 1.0)
        self.assertAlmostEqual(
            report["predicted_chain"]["full_chain_root_macro"]["estimate"],
            63 / 64,
        )

    def test_missing_response_is_rejected(self) -> None:
        panel = self._panel("panel_missing")
        responses = self.tmp / "responses_missing.jsonl"
        make_mock_responses(panel, responses, "supplied", base=self.root)
        rows = read_jsonl(responses)[:-1]
        write_jsonl(responses, rows)
        meta_path = responses.with_suffix(".meta.json")
        meta = read_json(meta_path)
        meta["rows"] = len(rows)
        meta["response_file_sha256"] = sha256_file(responses)
        write_json(meta_path, meta)
        with self.assertRaises(ContractError):
            score(
                panel,
                responses,
                self.tmp / "score_missing",
                allow_mock=True,
                base=self.root,
            )

    def test_tampered_panel_is_rejected_at_score_time(self) -> None:
        panel = self._panel("panel_tampered")
        responses = self.tmp / "responses_tampered.jsonl"
        make_mock_responses(panel, responses, "supplied", base=self.root)
        public_path = panel / "public/requests.jsonl"
        rows = read_jsonl(public_path)
        rows[0]["messages"][1]["content"] += "\nGOLD_OUTPUT"
        write_jsonl(public_path, rows)
        meta_path = responses.with_suffix(".meta.json")
        meta = read_json(meta_path)
        meta["request_file_sha256"] = sha256_file(public_path)
        write_json(meta_path, meta)
        with self.assertRaises(ContractError, msg="tampered panel must fail closed"):
            score(
                panel,
                responses,
                self.tmp / "score_tampered",
                allow_mock=True,
                base=self.root,
            )

    def test_raw_and_extracted_answer_must_match(self) -> None:
        panel = self._panel("panel_raw_mismatch")
        responses = self.tmp / "responses_raw_mismatch.jsonl"
        make_mock_responses(panel, responses, "supplied", base=self.root)
        rows = read_jsonl(responses)
        rows[0]["raw_text"] = "explanation before a repaired answer"
        write_jsonl(responses, rows)
        meta_path = responses.with_suffix(".meta.json")
        meta = read_json(meta_path)
        meta["response_file_sha256"] = sha256_file(responses)
        write_json(meta_path, meta)
        with self.assertRaisesRegex(ContractError, "registered extraction"):
            score(
                panel,
                responses,
                self.tmp / "score_raw_mismatch",
                allow_mock=True,
                base=self.root,
            )

    def test_application_given_valid_is_undefined_with_zero_denominator(self) -> None:
        invalid_records, invalid_report = self._write_j4a_sources(all_invalid=True)
        panel = self.tmp / "panel_all_invalid_source"
        build_panel(invalid_records, invalid_report, panel, base=self.root)
        responses = self.tmp / "responses_all_invalid_source.jsonl"
        make_mock_responses(panel, responses, "supplied", base=self.root)
        report = score(
            panel,
            responses,
            self.tmp / "score_all_invalid_source",
            allow_mock=True,
            base=self.root,
        )
        self.assertEqual(report["predicted_chain"]["valid_source_samples"], 0)
        self.assertIsNone(report["predicted_chain"]["application_given_valid"])
        markdown = (self.tmp / "score_all_invalid_source/report.zh.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("`—` (n=0)", markdown)


if __name__ == "__main__":
    unittest.main()
