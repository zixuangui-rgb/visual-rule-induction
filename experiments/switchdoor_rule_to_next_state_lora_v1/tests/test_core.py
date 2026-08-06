from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from switchdoor_rule_lora.common import (
    ContractError,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from switchdoor_rule_lora.config import load_config, package_root, prompt_text
from switchdoor_rule_lora.data import (
    CONFIRMATION_REQUEST_FILE,
    DEV_REQUEST_FILE,
    FINAL_TRAIN_FILE,
    SEEN_REQUEST_FILE,
    TRAIN_FILE,
    audit,
    audit_training_rows,
    canonical_training_sha256,
    enumerate_cells,
    prepare,
)
from switchdoor_rule_lora.domain import apply_rule, parse_doors, semantic_key
from switchdoor_rule_lora.hf_backend import _encode_training_row
from switchdoor_rule_lora.scoring import (
    _load_selection,
    compare_confirmation,
    mock_responses,
    score_files,
    score_rows,
    select_checkpoint,
)


class ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config()

    def test_config_has_no_performance_gate_or_fake_ci(self) -> None:
        self.assertIsNone(self.config["evaluation"]["performance_gate"])
        self.assertIsNone(self.config["evaluation"]["confidence_interval"])
        self.assertEqual(self.config["training"]["tuning"]["candidate_epochs"], [10, 20, 40])
        self.assertEqual(len(self.config["training"]["final_seeds"]), 3)

    def test_scientific_contract_binds_config_and_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "config" / "experiment.json", self.config)
            prompt_path = root / "prompts" / "apply_rule.txt"
            prompt_path.parent.mkdir(parents=True)
            prompt_path.write_text(prompt_text() + "\n", encoding="utf-8")
            self.assertEqual(load_config(root)["protocol_id"], self.config["protocol_id"])
            prompt_path.write_text(prompt_text() + "\nchanged\n", encoding="utf-8")
            with self.assertRaises(ContractError):
                load_config(root)

    def test_complete_universe_and_split_counts(self) -> None:
        cells = enumerate_cells(self.config)
        self.assertEqual(len(cells), 32)
        keys = {
            semantic_key(
                {"state": row["state"], "action": row["action"], "supplied_rule": row["supplied_rule"]}
            )
            for row in cells
        }
        self.assertEqual(len(keys), 32)
        self.assertEqual(
            Counter(row["split"] for row in cells),
            Counter({"development_train": 12, "development_holdout": 4, "confirmation": 16}),
        )
        for row in cells:
            self.assertEqual(
                row["target_text"],
                json.dumps(
                    apply_rule(row["state"], row["supplied_rule"]),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )

    def test_development_holdout_is_registered_and_balanced(self) -> None:
        dev = [row for row in enumerate_cells(self.config) if row["split"] == "development_holdout"]
        self.assertEqual(len(dev), 4)
        self.assertEqual(Counter(row["state"]["agent_on_switch"] for row in dev), {"red": 2, "blue": 2})
        self.assertEqual(Counter(row["door_pattern"] for row in dev), {"10": 2, "01": 2})
        self.assertEqual(Counter(row["supplied_rule"]["switch_mapping"] for row in dev), {"same_color": 2, "cross_color": 2})
        self.assertEqual(Counter(row["supplied_rule"]["door_response"] for row in dev), {"open_only": 2, "toggle": 2})

    def test_development_train_remains_factor_balanced(self) -> None:
        train = [
            row for row in enumerate_cells(self.config) if row["split"] == "development_train"
        ]
        self.assertEqual(
            Counter(
                (
                    row["supplied_rule"]["switch_mapping"],
                    row["supplied_rule"]["door_response"],
                )
                for row in train
            ),
            {
                ("same_color", "open_only"): 3,
                ("same_color", "toggle"): 3,
                ("cross_color", "open_only"): 3,
                ("cross_color", "toggle"): 3,
            },
        )
        self.assertEqual(
            Counter(row["state"]["agent_on_switch"] for row in train),
            {"red": 6, "blue": 6},
        )
        self.assertEqual(Counter(row["door_pattern"] for row in train), {"10": 6, "01": 6})

    def test_confirmation_has_eight_unique_causal_edges(self) -> None:
        confirmation = [row for row in enumerate_cells(self.config) if row["split"] == "confirmation"]
        edges: dict[str, list[dict]] = {}
        for row in confirmation:
            edges.setdefault(row["edge_id"], []).append(row)
        self.assertEqual(len(edges), 8)
        self.assertEqual(Counter(rows[0]["edge_kind"] for rows in edges.values()), {"mapping": 4, "response": 4})
        for rows in edges.values():
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["state"], rows[1]["state"])
            self.assertEqual(rows[0]["action"], rows[1]["action"])
            self.assertNotEqual(rows[0]["target_text"], rows[1]["target_text"])

    def test_model_messages_do_not_contain_targets_or_private_labels(self) -> None:
        for row in enumerate_cells(self.config):
            text = json.dumps(row["messages"], ensure_ascii=False)
            for fragment in ("target_text", "edge_id", "edge_kind", "root_id", "sample_id"):
                self.assertNotIn(fragment, text)
            self.assertNotIn(row["target_text"], text)

    def test_strict_parser(self) -> None:
        self.assertEqual(parse_doors('{"red":"open","blue":"closed"}'), {"red": "open", "blue": "closed"})
        for text in (
            '```json\n{"red":"open","blue":"closed"}\n```',
            '{"red":"open","blue":"closed","note":"x"}',
            '{"red":"open","red":"closed","blue":"closed"}',
            'red open, blue closed',
        ):
            with self.assertRaises(ContractError):
                parse_doors(text)


class PreparedDataAndScoringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data_dir = self.root / "prepared"
        prepare(self.data_dir)
        self.config = load_config()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_prepared_artifacts_and_audit(self) -> None:
        result = audit(self.data_dir)
        self.assertEqual(result["audit"], "PASS")
        self.assertEqual(len(read_jsonl(self.data_dir / TRAIN_FILE)), 12)
        self.assertEqual(len(read_jsonl(self.data_dir / FINAL_TRAIN_FILE)), 16)
        self.assertEqual(len(read_jsonl(self.data_dir / DEV_REQUEST_FILE)), 12)
        self.assertEqual(len(read_jsonl(self.data_dir / CONFIRMATION_REQUEST_FILE)), 48)
        self.assertEqual(len(read_jsonl(self.data_dir / SEEN_REQUEST_FILE)), 16)
        receipt = read_json(self.data_dir / "data_receipt.json")
        self.assertEqual(receipt["unique_semantic_cells"], 32)
        self.assertEqual(
            canonical_training_sha256(mode="tuning"),
            receipt["files"][TRAIN_FILE]["sha256"],
        )
        self.assertEqual(
            canonical_training_sha256(mode="final"),
            receipt["files"][FINAL_TRAIN_FILE]["sha256"],
        )

    def test_training_artifact_must_equal_the_registered_split(self) -> None:
        rows = read_jsonl(self.data_dir / TRAIN_FILE)
        self.assertEqual(len(audit_training_rows(rows, mode="tuning")), 12)
        rows[0]["target_text"] = "tampered"
        with self.assertRaises(ContractError):
            audit_training_rows(rows, mode="tuning")

    def test_train_dev_confirmation_visible_keys_are_disjoint(self) -> None:
        train_rows = read_jsonl(self.data_dir / TRAIN_FILE)
        final_rows = read_jsonl(self.data_dir / FINAL_TRAIN_FILE)
        dev = read_jsonl(self.data_dir / DEV_REQUEST_FILE)
        confirmation = read_jsonl(self.data_dir / CONFIRMATION_REQUEST_FILE)
        train_keys = {semantic_key(json.loads(row["messages"][1]["content"])) for row in train_rows}
        final_keys = {semantic_key(json.loads(row["messages"][1]["content"])) for row in final_rows}
        dev_keys = {semantic_key(row) for row in dev}
        confirmation_keys = {semantic_key(row) for row in confirmation}
        self.assertFalse(train_keys & dev_keys)
        self.assertFalse(final_keys & confirmation_keys)
        self.assertEqual(final_keys, train_keys | dev_keys)
        self.assertEqual(len(train_keys | dev_keys | confirmation_keys), 32)

    def _mock(
        self,
        name: str,
        mode: str,
        *,
        adapter: str | None,
        requests: Path | None = None,
        adapter_mode: str | None = None,
        training_seed: int | None = None,
        adapter_epoch: int | None = None,
    ) -> Path:
        path = self.root / f"{name}.jsonl"
        mock_responses(
            requests or self.data_dir / CONFIRMATION_REQUEST_FILE,
            path,
            mode=mode,
            condition_id=name,
            adapter_path=adapter,
            adapter_mode=adapter_mode,
            training_seed=training_seed,
            adapter_epoch=adapter_epoch,
        )
        return path

    def test_perfect_and_constant_mocks_validate_causal_metric(self) -> None:
        requests = read_jsonl(self.data_dir / CONFIRMATION_REQUEST_FILE)
        perfect_path = self._mock("perfect", "perfect", adapter=None)
        constant_path = self._mock("constant", "constant", adapter=None)
        perfect = score_rows(requests, read_jsonl(perfect_path))
        constant = score_rows(requests, read_jsonl(constant_path))
        self.assertEqual(perfect["unique_edge_macro_causal_rule_use_exact"], 1.0)
        self.assertEqual(perfect["strict_cell_exact"], 1.0)
        self.assertEqual(constant["unique_edge_macro_causal_rule_use_exact"], 0.0)

    def test_invalid_and_truncated_stay_in_fixed_denominator(self) -> None:
        requests = read_jsonl(self.data_dir / CONFIRMATION_REQUEST_FILE)
        invalid = self._mock("invalid", "invalid", adapter=None)
        score = score_rows(requests, read_jsonl(invalid))
        self.assertEqual(score["request_count"], 48)
        self.assertEqual(score["parse_rate"], 0.0)
        self.assertEqual(score["strict_cell_exact"], 0.0)
        perfect = read_jsonl(self._mock("truncated", "perfect", adapter=None))
        perfect[0]["truncated"] = True
        truncated_score = score_rows(requests, perfect)
        self.assertEqual(truncated_score["request_count"], 48)
        self.assertLess(truncated_score["strict_cell_exact"], 1.0)

    def test_missing_response_is_rejected(self) -> None:
        requests = read_jsonl(self.data_dir / CONFIRMATION_REQUEST_FILE)
        responses = read_jsonl(self._mock("missing", "perfect", adapter=None))[:-1]
        with self.assertRaises(ContractError):
            score_rows(requests, responses)

    def test_formal_scorer_rejects_tampered_request_panel(self) -> None:
        response_path = self._mock("canonical", "perfect", adapter=None)
        rows = read_jsonl(self.data_dir / CONFIRMATION_REQUEST_FILE)
        old_mapping = rows[0]["supplied_rule"]["switch_mapping"]
        rows[0]["supplied_rule"]["switch_mapping"] = (
            "cross_color" if old_mapping == "same_color" else "same_color"
        )
        tampered = self.root / "tampered_requests.jsonl"
        write_jsonl(tampered, rows)
        with self.assertRaises(ContractError):
            score_files(tampered, response_path)

    def test_formal_scorer_rejects_response_changed_after_metadata(self) -> None:
        response_path = self._mock("hash_bound", "perfect", adapter=None)
        rows = read_jsonl(response_path)
        rows[0]["raw_text"] = "changed"
        write_jsonl(response_path, rows)
        with self.assertRaises(ContractError):
            score_files(self.data_dir / CONFIRMATION_REQUEST_FILE, response_path)

    def test_formal_scorer_cannot_relabel_mock_rows_as_real(self) -> None:
        response_path = self._mock("mock_relabel", "perfect", adapter=None)
        meta_path = response_path.with_suffix(".meta.json")
        meta = read_json(meta_path)
        meta["mock"] = False
        write_json(meta_path, meta)
        with self.assertRaises(ContractError):
            score_files(self.data_dir / CONFIRMATION_REQUEST_FILE, response_path)

    def test_formal_scorer_requires_explicit_truncation_field(self) -> None:
        response_path = self._mock("missing_truncation", "perfect", adapter=None)
        rows = read_jsonl(response_path)
        rows[0].pop("truncated")
        write_jsonl(response_path, rows)
        meta_path = response_path.with_suffix(".meta.json")
        meta = read_json(meta_path)
        meta["response_file_sha256"] = sha256_file(response_path)
        write_json(meta_path, meta)
        with self.assertRaises(ContractError):
            score_files(
                self.data_dir / CONFIRMATION_REQUEST_FILE,
                response_path,
                allow_mock=True,
            )

    def test_generation_cap_hit_must_be_marked_truncated(self) -> None:
        response_path = self._mock("cap_without_flag", "perfect", adapter=None)
        rows = read_jsonl(response_path)
        rows[0]["output_tokens"] = int(self.config["generation"]["max_new_tokens"])
        write_jsonl(response_path, rows)
        meta_path = response_path.with_suffix(".meta.json")
        meta = read_json(meta_path)
        meta["response_file_sha256"] = sha256_file(response_path)
        write_json(meta_path, meta)
        with self.assertRaises(ContractError):
            score_files(
                self.data_dir / CONFIRMATION_REQUEST_FILE,
                response_path,
                allow_mock=True,
            )

    def test_adapter_training_seed_identity_is_enforced(self) -> None:
        seeds = [int(value) for value in self.config["training"]["final_seeds"]]
        path = self._mock(
            "seed_identity",
            "perfect",
            adapter="adapter_seed_a",
            adapter_mode="final",
            training_seed=seeds[0],
            adapter_epoch=10,
        )
        with self.assertRaises(ContractError):
            score_files(
                self.data_dir / CONFIRMATION_REQUEST_FILE,
                path,
                expect_adapter=True,
                adapter_expectation={
                    "mode": "final",
                    "training_seed": seeds[1],
                    "trained_epochs": 10,
                    "evaluated_epoch": 10,
                    "unique_semantic_cells": 16,
                },
                allow_mock=True,
            )

    def test_checkpoint_selection_uses_registered_dev_candidates(self) -> None:
        request_path = self.data_dir / DEV_REQUEST_FILE
        epoch_paths: dict[int, Path] = {}
        for epoch, mode in ((10, "perfect"), (20, "constant"), (40, "invalid")):
            path = self.root / f"epoch_{epoch}.jsonl"
            mock_responses(
                request_path,
                path,
                mode=mode,
                condition_id=f"epoch_{epoch}",
                adapter_path=f"adapter_epoch_{epoch}",
                adapter_mode="tuning",
                training_seed=int(self.config["training"]["tuning"]["seed"]),
                adapter_epoch=epoch,
            )
            epoch_paths[epoch] = path
        output = self.root / "selection.json"
        result = select_checkpoint(request_path, epoch_paths, output, allow_mock=True)
        self.assertEqual(result["selected_epoch"], 10)
        self.assertFalse(result["confirmation_consulted"])
        tampered = dict(result)
        tampered["selected_epoch"] = 20
        tampered_path = self.root / "tampered_selection.json"
        write_json(tampered_path, tampered)
        with self.assertRaises(ContractError):
            _load_selection(tampered_path, self.config, allow_mock=True)

        original_metas = {
            epoch: read_json(path.with_suffix(".meta.json"))
            for epoch, path in epoch_paths.items()
        }
        duplicate_digest = original_metas[10]["adapter_artifact_sha256"]
        for epoch, path in epoch_paths.items():
            meta = dict(original_metas[epoch])
            meta["adapter_artifact_sha256"] = duplicate_digest
            write_json(path.with_suffix(".meta.json"), meta)
        with self.assertRaises(ContractError):
            select_checkpoint(
                request_path,
                epoch_paths,
                self.root / "duplicate_adapter_selection.json",
                allow_mock=True,
            )
        for epoch, path in epoch_paths.items():
            write_json(path.with_suffix(".meta.json"), original_metas[epoch])

        meta_path = epoch_paths[20].with_suffix(".meta.json")
        meta = read_json(meta_path)
        meta["adapter_training"]["resolved_target_modules"] = ["different.module"]
        write_json(meta_path, meta)
        with self.assertRaises(ContractError):
            select_checkpoint(
                request_path,
                epoch_paths,
                self.root / "module_mismatch_selection.json",
                allow_mock=True,
            )

    def test_full_confirmation_report_has_fixed_three_seed_contrast(self) -> None:
        request_path = self.data_dir / CONFIRMATION_REQUEST_FILE
        seen_request_path = self.data_dir / SEEN_REQUEST_FILE
        dev_request_path = self.data_dir / DEV_REQUEST_FILE
        epoch_paths: dict[int, Path] = {}
        for epoch in self.config["training"]["tuning"]["candidate_epochs"]:
            epoch_paths[int(epoch)] = self._mock(
                f"selection_epoch_{epoch}",
                "perfect",
                adapter=f"tuning_adapter_{epoch}",
                requests=dev_request_path,
                adapter_mode="tuning",
                training_seed=int(self.config["training"]["tuning"]["seed"]),
                adapter_epoch=int(epoch),
            )
        selection_path = self.root / "formal_selection.json"
        selection = select_checkpoint(
            dev_request_path, epoch_paths, selection_path, allow_mock=True
        )
        selected_epoch = int(selection["selected_epoch"])
        base = self._mock("base", "perfect", adapter=None)
        base_seen = self._mock(
            "base_seen", "perfect", adapter=None, requests=seen_request_path
        )
        loras = {
            int(seed): self._mock(
                f"lora_{seed}",
                "perfect",
                adapter=f"adapter_{seed}",
                adapter_mode="final",
                training_seed=int(seed),
                adapter_epoch=selected_epoch,
            )
            for seed in self.config["training"]["final_seeds"]
        }
        lora_seen = {
            int(seed): self._mock(
                f"lora_{seed}_seen",
                "perfect",
                adapter=f"adapter_{seed}",
                requests=seen_request_path,
                adapter_mode="final",
                training_seed=int(seed),
                adapter_epoch=selected_epoch,
            )
            for seed in self.config["training"]["final_seeds"]
        }
        output = self.root / "report"
        report = compare_confirmation(
            dev_request_path,
            epoch_paths,
            request_path,
            base,
            loras,
            seen_request_path,
            base_seen,
            lora_seen,
            selection_path,
            output,
            allow_mock=True,
        )
        self.assertEqual(report["mean_lora_primary"], 1.0)
        self.assertEqual(report["mean_lora_minus_frozen"], 0.0)
        self.assertIsNone(report["confidence_interval"])
        self.assertTrue((output / "report.json").is_file())
        self.assertTrue((output / "REPORT.zh.md").is_file())


class CompletionMaskTest(unittest.TestCase):
    class CharacterTokenizer:
        def __call__(
            self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
        ) -> dict[str, list]:
            self.assert_false(add_special_tokens)
            self.assert_true(return_offsets_mapping)
            return {
                "input_ids": [ord(character) for character in text],
                "offset_mapping": [(index, index + 1) for index in range(len(text))],
            }

        @staticmethod
        def assert_false(value: bool) -> None:
            if value:
                raise AssertionError

        @staticmethod
        def assert_true(value: bool) -> None:
            if not value:
                raise AssertionError

    class Processor:
        def __init__(self) -> None:
            self.tokenizer = CompletionMaskTest.CharacterTokenizer()

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
            enable_thinking: bool,
        ) -> str:
            del tokenize, add_generation_prompt, enable_thinking
            content = "|".join(message["content"] for message in messages)
            return f"<chat>{content}</chat>"

    def test_only_exact_final_json_characters_receive_labels(self) -> None:
        target = '{"blue":"closed","red":"open"}'
        encoded = _encode_training_row(
            {
                "messages": [
                    {"role": "system", "content": "instructions"},
                    {"role": "user", "content": "input"},
                ],
                "target_text": target,
            },
            self.Processor(),
            enable_thinking=True,
        )
        supervised = [
            token
            for token, label in zip(encoded["input_ids"], encoded["labels"])
            if label != -100
        ]
        self.assertEqual("".join(chr(value) for value in supervised), target)
        self.assertEqual(sum(label != -100 for label in encoded["labels"]), len(target))


if __name__ == "__main__":
    unittest.main()
