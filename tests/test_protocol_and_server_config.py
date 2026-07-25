"""Machine-enforced scientific protocol and server-adaptation boundaries."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

from support import EXPERIMENT_ROOT, protocol_copy

from switchdoor_mvp.cli import (
    _scientific_paths,
    _stable_runtime_identity,
    _validate_runtime_identity,
)
from switchdoor_mvp.protocol import (
    IMPLEMENTATION_SCOPE,
    load_protocol,
    scientific_contract_sha256,
    validate_protocol,
    validate_provenance,
    validate_server_config,
)


class ProtocolContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = protocol_copy()

    def assert_protocol_mutation_rejected(
        self,
        path: tuple[str, ...],
        value: object,
    ) -> None:
        mutated = deepcopy(self.protocol)
        cursor = mutated
        for key in path[:-1]:
            cursor = cursor[key]
        cursor[path[-1]] = value
        with self.subTest(path=".".join(path), value=value):
            with self.assertRaises((TypeError, ValueError)):
                validate_protocol(mutated)

    def test_repository_protocol_loads_and_preserves_the_claim_boundary(self) -> None:
        loaded = load_protocol()
        self.assertEqual(loaded["model"]["model_id"], "Qwen/Qwen3.5-2B")
        self.assertIn("JEPA is useful or unnecessary", loaded["claim_boundary"]["forbidden_claims"])
        self.assertFalse(loaded["model"]["vision_encoder_trainable"])
        self.assertFalse(loaded["model"]["vision_connector_trainable"])
        self.assertEqual(
            validate_provenance(loaded),
            {
                "docs/PROVENANCE_AND_DECISIONS.zh.md": (
                    loaded["provenance"]["decision_record_sha256"]
                )
            },
        )

    def test_scientific_contract_is_unchanged_by_provenance_packaging(self) -> None:
        expected = "1c265672f2abafb542351a2715c0c849de18ddf67717f8d31515bcfa3addc1e3"
        self.assertEqual(scientific_contract_sha256(self.protocol), expected)
        repackaged = deepcopy(self.protocol)
        repackaged["status"] = "OTHER_STATUS"
        repackaged["provenance"] = {"historical_packaging": "changed"}
        self.assertEqual(scientific_contract_sha256(repackaged), expected)
        changed = deepcopy(self.protocol)
        changed["model"]["model_id"] = "other/model"
        self.assertNotEqual(scientific_contract_sha256(changed), expected)

    def test_scientific_source_set_uses_only_the_in_repository_decision_record(
        self,
    ) -> None:
        paths = _scientific_paths(
            self.protocol,
            project_root=EXPERIMENT_ROOT,
        )
        self.assertEqual(
            paths.count("docs/PROVENANCE_AND_DECISIONS.zh.md"),
            1,
        )
        self.assertFalse(
            any(
                marker in path
                for path in paths
                for marker in ("upstream_plan", "meeting_minutes", "../")
            )
        )

    def test_provenance_record_missing_tampered_and_symlinked_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            docs = root / "docs"
            docs.mkdir()
            with self.assertRaisesRegex(ValueError, "missing"):
                validate_provenance(self.protocol, project_root=root)

            source = EXPERIMENT_ROOT / "docs" / "PROVENANCE_AND_DECISIONS.zh.md"
            destination = docs / source.name
            destination.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                validate_provenance(self.protocol, project_root=root)

            destination.unlink()
            destination.symlink_to(source)
            with self.assertRaisesRegex(ValueError, "symlink"):
                validate_provenance(self.protocol, project_root=root)

    def test_old_or_weakened_provenance_contract_is_rejected(self) -> None:
        cases = []
        old_fields = deepcopy(self.protocol)
        old_fields["provenance"] = {
            "upstream_plan": "../../docs/old.md",
            "meeting_minutes": "../../meetings/old.md",
        }
        cases.append(old_fields)
        raw_required = deepcopy(self.protocol)
        raw_required["provenance"]["raw_sources_required_at_runtime"] = True
        cases.append(raw_required)
        widened_scope = deepcopy(self.protocol)
        widened_scope["provenance"]["implementation_scope"] = "Any visual task"
        cases.append(widened_scope)
        escaped = deepcopy(self.protocol)
        escaped["provenance"]["decision_record"] = "../outside.md"
        cases.append(escaped)
        for case in cases:
            with self.subTest(provenance=case["provenance"]):
                with self.assertRaises((TypeError, ValueError)):
                    validate_protocol(case, enforce_release_lock=False)
        self.assertEqual(
            self.protocol["provenance"]["implementation_scope"],
            IMPLEMENTATION_SCOPE,
        )

    def test_protocol_source_bytes_are_bound_not_only_canonical_json(self) -> None:
        source = EXPERIMENT_ROOT / "config" / "protocol.json"
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "protocol.json"
            copied.write_bytes(source.read_bytes())
            self.assertEqual(load_protocol(copied), self.protocol)
            # Appending whitespace preserves parsed/canonical JSON but changes
            # the reviewed source artifact and therefore must fail closed.
            copied.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                load_protocol(copied)

    def test_core_model_data_and_execution_mutations_are_rejected(self) -> None:
        mutations = (
            (("model", "model_id"), "some/fallback"),
            (("model", "revision"), "floating-main"),
            (("model", "fallback_model_allowed"), True),
            (("task", "grid_size"), 8),
            (
                ("task", "history_constraints", "require_unique_compatible_rule"),
                False,
            ),
            (
                (
                    "task",
                    "history_constraints",
                    "require_terminal_public_state_equal_across_rules",
                ),
                False,
            ),
            (
                (
                    "task",
                    "history_constraints",
                    "require_terminal_png_equal_across_rules",
                ),
                False,
            ),
            (("data", "scenario_group_is_independent_unit"), False),
            (("data", "split_unit"), "episode"),
            (("renderer", "metadata_allowed"), True),
            (("decoding", "do_sample"), True),
            (("decoding", "retry_count"), 1),
            (("execution", "stage_a_must_precede_any_optimizer_step"), False),
            (("execution", "formal_prediction_retry_allowed"), True),
        )
        for path, value in mutations:
            self.assert_protocol_mutation_rejected(path, value)

    def test_training_controls_probes_and_statistics_are_frozen(self) -> None:
        mutations = (
            (("lora", "rank"), 32),
            (("lora", "effective_batch_size"), 8),
            (("lora", "world_size_per_seed"), 2),
            (("lora", "loss_scope"), "all_tokens"),
            (("lora", "target_policy", "actual_module_names_must_be_locked"), False),
            (("controls", "derive_from_same_final_episodes"), False),
            (
                ("controls", "causal_negative_controls_for_signal_gate"),
                ["blank_image", "final_frame_only", "action_shuffle"],
            ),
            (("probes", "private_probes_per_episode"), 19),
            (("probes", "private_probes_are_not_independent_samples"), False),
            (
                (
                    "probes",
                    "history_disjoint_transition_input_signature",
                    "require_private_probes",
                ),
                False,
            ),
            (
                (
                    "probes",
                    "history_disjoint_transition_input_signature",
                    "require_rule_use",
                ),
                False,
            ),
            (("statistics", "independent_unit"), "episode"),
            (("statistics", "bootstrap_resampling_unit"), "episode"),
        )
        for path, value in mutations:
            self.assert_protocol_mutation_rejected(path, value)

    def test_protocol_rejects_missing_or_extra_top_level_sections(self) -> None:
        missing = deepcopy(self.protocol)
        del missing["statistics"]
        with self.assertRaises(ValueError):
            validate_protocol(missing)
        extra = deepcopy(self.protocol)
        extra["unapproved"] = {}
        with self.assertRaises(ValueError):
            validate_protocol(extra)


class ServerConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = protocol_copy()
        self.server = json.loads(
            (EXPERIMENT_ROOT / "config" / "server.example.json").read_text(
                encoding="utf-8"
            )
        )

    def test_example_server_config_is_valid_without_gpu_or_transformers(self) -> None:
        validate_server_config(self.server, self.protocol)

    def test_environment_only_runtime_choices_are_adaptable(self) -> None:
        adapted = deepcopy(self.server)
        adapted["runtime"]["visible_gpu_ids"] = [7]
        adapted["runtime"]["evaluation_gpu_id"] = 7
        adapted["runtime"]["dataloader_workers"] = 0
        adapted["runtime"]["attention_implementation"] = "sdpa"
        adapted["runtime"]["expected_gpu_name_contains"] = ""
        adapted["runtime"]["max_parallel_lora_jobs"] = 1
        validate_server_config(adapted, self.protocol)

    def test_server_config_cannot_override_scientific_fields(self) -> None:
        for key, value in (
            ("model_id", "other/model"),
            ("revision", "main"),
            ("learning_rate", 0.1),
            ("rank", 64),
            ("seed", 1),
            ("splits", {"final": 1}),
        ):
            contaminated = deepcopy(self.server)
            contaminated["runtime"][key] = value
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    validate_server_config(contaminated, self.protocol)

    def test_server_batching_must_preserve_single_gpu_effective_batch(self) -> None:
        changed = deepcopy(self.server)
        changed["runtime"]["gradient_accumulation_steps"] = 8
        with self.assertRaises(ValueError):
            validate_server_config(changed, self.protocol)

    def test_server_config_rejects_unknown_top_level_fields_and_parallelism(self) -> None:
        extra = deepcopy(self.server)
        extra["scientific_overrides"] = {}
        with self.assertRaises(ValueError):
            validate_server_config(extra, self.protocol)
        excessive = deepcopy(self.server)
        excessive["runtime"]["max_parallel_lora_jobs"] = 4
        with self.assertRaises(ValueError):
            validate_server_config(excessive, self.protocol)

    def test_formal_network_mode_must_be_offline(self) -> None:
        changed = deepcopy(self.server)
        changed["network"]["offline_during_formal_run"] = False
        with self.assertRaises(ValueError):
            validate_server_config(changed, self.protocol)

    def test_environment_deviation_ids_must_be_unique_nonempty_text(self) -> None:
        for values in ([""], ["pkg-upgrade", "pkg-upgrade"], [1]):
            changed = deepcopy(self.server)
            changed["change_control"]["approved_environment_deviations"] = values
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    validate_server_config(changed, self.protocol)


class StableRuntimeIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.observation = {
            "python_executable": "/runtime/python",
            "repository_root": "/srv/repository",
            "model_cache_dir": "/srv/model-cache",
            "storage": {
                "prepared_root": {
                    "configured_path": "/data/prepared",
                    "checked_ancestor": "/data",
                    "free_bytes": 1_000,
                    "total_bytes": 2_000,
                },
                "runs_root": {
                    "configured_path": "/runs/formal",
                    "checked_ancestor": "/runs",
                    "free_bytes": 3_000,
                    "total_bytes": 4_000,
                },
            },
        }

    def test_capacity_observations_do_not_change_resumable_identity(self) -> None:
        later = deepcopy(self.observation)
        later["storage"]["prepared_root"]["free_bytes"] = 700
        later["storage"]["prepared_root"]["total_bytes"] = 2_100
        later["storage"]["runs_root"]["free_bytes"] = 2_500
        later["storage"]["runs_root"]["total_bytes"] = 4_100
        self.assertEqual(
            _stable_runtime_identity(self.observation),
            _stable_runtime_identity(later),
        )

    def test_configured_or_resolved_path_changes_identity(self) -> None:
        configured = deepcopy(self.observation)
        configured["storage"]["prepared_root"]["configured_path"] = (
            "/data/other-prepared"
        )
        ancestor = deepcopy(self.observation)
        ancestor["storage"]["runs_root"]["checked_ancestor"] = "/mnt/runs"
        repository = deepcopy(self.observation)
        repository["repository_root"] = "/srv/other-repository"
        baseline = _stable_runtime_identity(self.observation)
        self.assertNotEqual(
            baseline,
            _stable_runtime_identity(configured),
        )
        self.assertNotEqual(
            baseline,
            _stable_runtime_identity(ancestor),
        )
        self.assertNotEqual(
            baseline,
            _stable_runtime_identity(repository),
        )

    def test_runtime_identity_rejects_a_different_repository_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_cache = root / "model-cache"
            wrong_repository = root / "other-repository"
            model_cache.mkdir()
            wrong_repository.mkdir()
            paths = {
                "python_executable": Path(sys.executable),
                "repository_root": wrong_repository,
                "model_cache_dir": model_cache,
                "prepared_root": root / "prepared",
                "runs_root": root / "runs",
            }
            with self.assertRaisesRegex(ValueError, "standalone repository"):
                _validate_runtime_identity(paths)

    def test_runtime_observation_schema_drift_is_rejected(self) -> None:
        top_level_extra = deepcopy(self.observation)
        top_level_extra["unreviewed"] = True
        storage_extra = deepcopy(self.observation)
        storage_extra["storage"]["unreviewed_root"] = {
            "configured_path": "/extra",
            "checked_ancestor": "/",
            "free_bytes": 1,
            "total_bytes": 1,
        }
        record_extra = deepcopy(self.observation)
        record_extra["storage"]["runs_root"]["filesystem"] = "unknown"
        for changed in (top_level_extra, storage_extra, record_extra):
            with self.subTest(keys=sorted(changed)):
                with self.assertRaises(ValueError):
                    _stable_runtime_identity(changed)


if __name__ == "__main__":
    unittest.main()
