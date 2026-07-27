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
    generation_budget,
    load_protocol,
    reasoning_generation_budget,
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
                validate_protocol(mutated, enforce_release_lock=False)

    def test_repository_protocol_loads_and_preserves_the_claim_boundary(self) -> None:
        loaded = load_protocol()
        self.assertEqual(
            loaded["protocol_id"],
            "qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3",
        )
        self.assertEqual(loaded["protocol_version"], 3)
        self.assertEqual(loaded["model"]["model_id"], "Qwen/Qwen3.5-9B")
        self.assertEqual(
            loaded["model"]["revision"],
            "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        )
        self.assertIn(
            "JEPA is useful or unnecessary",
            loaded["claim_boundary"]["forbidden_claims"],
        )
        self.assertEqual(
            loaded["provenance"]["implementation_scope"],
            (
                "Native RGB history to a fixed two-field hidden rule, paired "
                "frozen thinking ablation followed by off-mode language-side "
                "LoRA."
            ),
        )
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

    def test_thinking_ablation_modes_and_two_stage_budgets_are_frozen(
        self,
    ) -> None:
        validate_protocol(self.protocol, enforce_release_lock=False)
        decoding = self.protocol["decoding"]
        self.assertEqual(
            decoding["thinking_strategy"],
            "free_reasoning_then_finite_answer",
        )
        self.assertEqual(
            decoding["frozen_rule_inference_modes"],
            ["off", "on"],
        )
        self.assertEqual(decoding["visual_calibration_mode"], "off")
        self.assertEqual(decoding["oracle_gate_mode"], "on")
        self.assertEqual(decoding["lora_training_mode"], "off")
        self.assertEqual(decoding["lora_checkpoint_eval_mode"], "off")
        self.assertEqual(decoding["lora_final_eval_mode"], "off")
        self.assertEqual(generation_budget(self.protocol, "rule_inference"), 64)
        self.assertEqual(
            reasoning_generation_budget(self.protocol, "rule_inference"),
            2048,
        )
        with self.assertRaises(ValueError):
            reasoning_generation_budget(self.protocol, "perception")

        mutations = (
            (("decoding", "thinking_strategy"), "finite_answer_only"),
            (("decoding", "frozen_rule_inference_modes"), ["on", "off"]),
            (("decoding", "visual_calibration_mode"), "on"),
            (("decoding", "oracle_gate_mode"), "off"),
            (("decoding", "lora_training_mode"), "on"),
            (("decoding", "lora_checkpoint_eval_mode"), "on"),
            (("decoding", "lora_final_eval_mode"), "on"),
            (
                (
                    "decoding",
                    "reasoning_max_new_tokens_by_task",
                    "rule_inference",
                ),
                2047,
            ),
            (
                ("decoding", "max_new_tokens_by_task", "rule_inference"),
                65,
            ),
        )
        for path, value in mutations:
            self.assert_protocol_mutation_rejected(path, value)

    def test_stage_a_paired_run_order_controls_and_budget_are_frozen(
        self,
    ) -> None:
        validate_protocol(self.protocol, enforce_release_lock=False)
        expected_conditions = [
            "normal_rgb",
            "oracle_symbolic",
            "blank_image",
            "final_frame_only",
            "action_shuffle",
            "cross_episode",
        ]
        self.assertEqual(
            self.protocol["controls"]["conditions"],
            expected_conditions,
        )

        paired_order = self.protocol["execution"][
            "stage_a_paired_mode_run_order"
        ]
        self.assertEqual(
            paired_order,
            {
                "unit": "scenario_group_block",
                "group_size": 4,
                "paired_arms_adjacent": True,
                "final_scenario_groups": 32,
                "balance": "exact_half_off_first_exact_half_on_first",
                "order_seed_source": "data.seeds.run_order",
                "order_seed": 2026072407,
            },
        )
        self.assertEqual(
            paired_order["group_size"],
            self.protocol["data"]["episodes_per_group"],
        )
        self.assertEqual(
            paired_order["final_scenario_groups"],
            self.protocol["data"]["splits"]["final"]["groups"],
        )
        self.assertEqual(
            paired_order["order_seed"],
            self.protocol["data"]["seeds"]["run_order"],
        )
        self.assertEqual(
            self.protocol["execution"]["core_prediction_budget"],
            {
                "unit": "top_level_prediction",
                "upper_bound": 6480,
                "excludes": ["MODEL_COMPATIBILITY", "T20"],
                "thinking_on_two_stage_counts_as_one_prediction": True,
                "not_low_level_generate_call_count": True,
            },
        )
        self.assertEqual(
            self.protocol["probes"]["private_probe_scope"],
            {
                "frozen_thinking_modes": ["off", "on"],
                "include_all_registered_lora_seeds": True,
                "lora_thinking_mode": "off",
            },
        )
        self.assertEqual(
            self.protocol["probes"]["qwen_rule_use_scope"],
            {
                "frozen_thinking_modes": ["off"],
                "include_all_registered_lora_seeds": True,
                "lora_thinking_mode": "off",
            },
        )

        mutations = (
            (("controls", "conditions"), list(reversed(expected_conditions))),
            (
                ("probes", "private_probe_scope", "frozen_thinking_modes"),
                ["off"],
            ),
            (
                (
                    "probes",
                    "private_probe_scope",
                    "include_all_registered_lora_seeds",
                ),
                False,
            ),
            (
                ("probes", "private_probe_scope", "lora_thinking_mode"),
                "on",
            ),
            (
                ("probes", "qwen_rule_use_scope", "frozen_thinking_modes"),
                ["off", "on"],
            ),
            (
                (
                    "probes",
                    "qwen_rule_use_scope",
                    "include_all_registered_lora_seeds",
                ),
                False,
            ),
            (
                ("probes", "qwen_rule_use_scope", "lora_thinking_mode"),
                "on",
            ),
            (
                ("execution", "stage_a_paired_mode_run_order", "unit"),
                "episode",
            ),
            (
                ("execution", "stage_a_paired_mode_run_order", "group_size"),
                1,
            ),
            (
                (
                    "execution",
                    "stage_a_paired_mode_run_order",
                    "paired_arms_adjacent",
                ),
                False,
            ),
            (
                (
                    "execution",
                    "stage_a_paired_mode_run_order",
                    "final_scenario_groups",
                ),
                31,
            ),
            (
                ("execution", "stage_a_paired_mode_run_order", "balance"),
                "random_unbalanced",
            ),
            (
                (
                    "execution",
                    "stage_a_paired_mode_run_order",
                    "order_seed_source",
                ),
                "runtime_random",
            ),
            (
                ("execution", "stage_a_paired_mode_run_order", "order_seed"),
                2026072408,
            ),
            (
                ("execution", "core_prediction_budget", "unit"),
                "generate_call",
            ),
            (
                ("execution", "core_prediction_budget", "upper_bound"),
                6481,
            ),
            (
                ("execution", "core_prediction_budget", "excludes"),
                ["T20", "MODEL_COMPATIBILITY"],
            ),
            (
                (
                    "execution",
                    "core_prediction_budget",
                    "thinking_on_two_stage_counts_as_one_prediction",
                ),
                False,
            ),
            (
                (
                    "execution",
                    "core_prediction_budget",
                    "not_low_level_generate_call_count",
                ),
                False,
            ),
        )
        for path, value in mutations:
            self.assert_protocol_mutation_rejected(path, value)

    def test_primary_claim_and_metrics_match_the_thinking_ablation(self) -> None:
        self.assertIn(
            "does native thinking improve",
            self.protocol["claim_boundary"]["primary_question"],
        )
        self.assertEqual(
            self.protocol["metrics"]["primary"],
            "final_frozen_normal_rgb_thinking_on_minus_off_rule_exact_match",
        )
        self.assertEqual(
            self.protocol["metrics"]["thinking_ablation"],
            {
                "primary_contrast": (
                    "frozen_normal_rgb_thinking_on_minus_off_rule_exact_match"
                ),
                "paired_on_same_episode": True,
                "report_both_arms_without_selection": True,
                "minimum_mean_exact_gain": 0.1,
                "paired_bootstrap_lower_bound_must_exceed": 0.0,
            },
        )
        self.assertEqual(
            self.protocol["metrics"]["lora_gain"],
            {
                "baseline_thinking_mode": "off",
                "minimum_seeds_improving": 2,
                "minimum_mean_exact_gain": 0.15,
                "paired_bootstrap_lower_bound_must_exceed": 0.0,
                "minimum_margin_over_strongest_causal_negative_control": 0.15,
                "minimum_private_probe_episode_gain": 0.1,
            },
        )
        self.assertEqual(
            self.protocol["metrics"]["frozen_signal"],
            {
                "minimum_exact_match": 0.5,
                "minimum_margin_over_strongest_causal_negative_control": 0.15,
            },
        )

    def test_protocol_and_server_schemas_bind_the_v3_identity(self) -> None:
        protocol_schema = json.loads(
            (EXPERIMENT_ROOT / "config" / "protocol.schema.json").read_text(
                encoding="utf-8"
            )
        )
        server_schema = json.loads(
            (EXPERIMENT_ROOT / "config" / "server.schema.json").read_text(
                encoding="utf-8"
            )
        )
        identity = "qwen35-9b-switchdoor-rgb-lora-thinking-ablation-v3"
        self.assertEqual(
            protocol_schema["$id"],
            f"{identity}/protocol.schema.json",
        )
        self.assertEqual(
            server_schema["$id"],
            f"{identity}/server.schema.json",
        )
        self.assertEqual(
            protocol_schema["properties"]["protocol_id"]["const"],
            identity,
        )
        self.assertEqual(
            protocol_schema["properties"]["model"]["properties"]["revision"][
                "const"
            ],
            "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        )
        self.assertEqual(
            protocol_schema["properties"]["decoding"]["properties"][
                "frozen_rule_inference_modes"
            ]["const"],
            ["off", "on"],
        )
        self.assertEqual(
            protocol_schema["properties"]["controls"]["properties"][
                "conditions"
            ]["const"],
            [
                "normal_rgb",
                "oracle_symbolic",
                "blank_image",
                "final_frame_only",
                "action_shuffle",
                "cross_episode",
            ],
        )
        probe_schema = protocol_schema["properties"]["probes"]["properties"]
        self.assertEqual(
            probe_schema["private_probe_scope"]["properties"][
                "frozen_thinking_modes"
            ]["const"],
            ["off", "on"],
        )
        self.assertEqual(
            probe_schema["qwen_rule_use_scope"]["properties"][
                "frozen_thinking_modes"
            ]["const"],
            ["off"],
        )
        execution_schema = protocol_schema["properties"]["execution"]
        self.assertEqual(
            execution_schema["properties"]["stage_a_paired_mode_run_order"][
                "properties"
            ]["balance"]["const"],
            "exact_half_off_first_exact_half_on_first",
        )
        self.assertEqual(
            execution_schema["properties"]["core_prediction_budget"][
                "properties"
            ]["upper_bound"]["const"],
            6480,
        )
        metric_schema = protocol_schema["properties"]["metrics"]["properties"]
        self.assertEqual(
            metric_schema["lora_gain"]["properties"][
                "minimum_private_probe_episode_gain"
            ]["const"],
            0.1,
        )
        self.assertEqual(
            metric_schema["frozen_signal"]["properties"][
                "minimum_exact_match"
            ]["const"],
            0.5,
        )
        statistic_schema = protocol_schema["properties"]["statistics"][
            "properties"
        ]
        self.assertEqual(
            statistic_schema["bootstrap_replicates"]["const"],
            10_000,
        )
        self.assertEqual(
            statistic_schema["bootstrap_seed"]["const"],
            2026072420,
        )

    def test_scientific_contract_is_unchanged_by_provenance_packaging(self) -> None:
        expected = "10bdd593f3d92aac706e132f70bbba09112021eeb2129916411a3acac80f137f"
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
            (
                ("metrics", "thinking_ablation", "paired_on_same_episode"),
                False,
            ),
            (
                (
                    "metrics",
                    "thinking_ablation",
                    "report_both_arms_without_selection",
                ),
                False,
            ),
            (
                ("metrics", "lora_gain", "baseline_thinking_mode"),
                "on",
            ),
            (("metrics", "lora_gain", "minimum_seeds_improving"), 1),
            (("metrics", "lora_gain", "minimum_mean_exact_gain"), 0.1),
            (
                (
                    "metrics",
                    "lora_gain",
                    "paired_bootstrap_lower_bound_must_exceed",
                ),
                -0.1,
            ),
            (
                (
                    "metrics",
                    "lora_gain",
                    "minimum_margin_over_strongest_causal_negative_control",
                ),
                0.1,
            ),
            (
                (
                    "metrics",
                    "lora_gain",
                    "minimum_private_probe_episode_gain",
                ),
                0.0,
            ),
            (("metrics", "frozen_signal", "minimum_exact_match"), 0.4),
            (
                (
                    "metrics",
                    "frozen_signal",
                    "minimum_margin_over_strongest_causal_negative_control",
                ),
                0.1,
            ),
            (("metrics", "ceiling_effect_threshold"), 0.9),
            (("statistics", "independent_unit"), "episode"),
            (("statistics", "bootstrap_resampling_unit"), "episode"),
            (("statistics", "bootstrap_replicates"), 1_000),
            (("statistics", "bootstrap_seed"), 7),
            (("statistics", "confidence_level"), 0.9),
            (("statistics", "require_frozen_exact_interval"), False),
            (
                ("statistics", "require_paired_control_margin_interval"),
                False,
            ),
            (
                ("statistics", "training_seed_inference_scope"),
                "population",
            ),
        )
        for path, value in mutations:
            self.assert_protocol_mutation_rejected(path, value)

    def test_protocol_rejects_missing_or_extra_top_level_sections(self) -> None:
        missing = deepcopy(self.protocol)
        del missing["statistics"]
        with self.assertRaises(ValueError):
            validate_protocol(missing, enforce_release_lock=False)
        extra = deepcopy(self.protocol)
        extra["unapproved"] = {}
        with self.assertRaises(ValueError):
            validate_protocol(extra, enforce_release_lock=False)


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
