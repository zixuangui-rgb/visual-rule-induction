"""Scenario-group statistics, evidence gates, and checkpoint selection."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from support import protocol_copy

from switchdoor_mvp.contracts import RULE_BY_ID
from switchdoor_mvp.artifacts import atomic_write_json
from switchdoor_mvp.model_backend import (
    BackendError,
    _validate_serialized_training_result_for_selection,
)
from switchdoor_mvp.scoring import (
    CheckpointMetrics,
    EpisodeRuleScore,
    PairedBootstrap,
    RuleScore,
    classify_results,
    paired_group_bootstrap_mean_candidate,
    select_checkpoint,
)
from switchdoor_mvp.training import (
    TrainingResult,
    ValidationSnapshot,
    verify_tiny_overfit,
)


def rule_score(
    *,
    exact: float,
    probe: float,
    condition: str,
    seed: int | None,
    exact_indices: set[int] | None = None,
) -> RuleScore:
    total = 128
    config_ids = ("C0", "C1", "C2", "C3")
    if exact_indices is None:
        exact_indices = set(range(round(exact * total)))
    if any(index < 0 or index >= total for index in exact_indices):
        raise ValueError("test exact index is outside the final panel")
    probe_episode_count = round(probe * total)
    rows: list[EpisodeRuleScore] = []
    confusion = {
        gold: {
            predicted: 0
            for predicted in ("C0", "C1", "C2", "C3", "INVALID")
        }
        for gold in ("C0", "C1", "C2", "C3")
    }
    for index in range(total):
        config_id = config_ids[index % 4]
        is_exact = index in exact_indices
        predicted_config_id = (
            config_id
            if is_exact
            else config_ids[(index % 4 + 1) % 4]
        )
        gold_rule = RULE_BY_ID[config_id]
        predicted_rule = RULE_BY_ID[predicted_config_id]
        confusion[config_id][predicted_config_id] += 1
        rows.append(
            EpisodeRuleScore(
                episode_id=f"episode-{index:03d}",
                scenario_group_id=f"group-{index // 4:02d}",
                gold_config_id=config_id,
                predicted_config_id=predicted_config_id,
                parse_valid=True,
                exact=is_exact,
                switch_mapping_correct=(
                    predicted_rule.switch_mapping is gold_rule.switch_mapping
                ),
                door_response_correct=(
                    predicted_rule.door_response is gold_rule.door_response
                ),
                private_probe_correct=(
                    20 if index < probe_episode_count else 0
                ),
                private_probe_total=20,
                private_probe_episode_success=index < probe_episode_count,
                parse_error=None,
            )
        )
    exact_count = len(exact_indices)
    probe_correct = probe_episode_count * 20
    return RuleScore(
        condition=condition,
        seed=seed,
        total=total,
        parse_count=total,
        exact_count=exact_count,
        switch_mapping_correct=sum(row.switch_mapping_correct for row in rows),
        door_response_correct=sum(row.door_response_correct for row in rows),
        private_probe_correct=probe_correct,
        private_probe_total=total * 20,
        private_probe_episode_success_count=probe_episode_count,
        confusion=confusion,
        parser_errors={},
        per_episode=tuple(rows),
    )


def bootstrap_for(
    frozen: RuleScore,
    lora_scores: tuple[RuleScore, ...],
) -> PairedBootstrap:
    return paired_group_bootstrap_mean_candidate(
        baseline={
            row.episode_id: row.exact for row in frozen.per_episode
        },
        candidates=tuple(
            {
                row.episode_id: row.exact
                for row in score.per_episode
            }
            for score in lora_scores
        ),
        episode_to_group={
            row.episode_id: row.scenario_group_id
            for row in frozen.per_episode
        },
        replicates=10_000,
        seed=2026072420,
        confidence_level=0.95,
    )


def controls(exact: float, *, seed: int | None) -> dict[str, RuleScore]:
    return {
        condition: rule_score(
            exact=exact,
            probe=0.0,
            condition=condition,
            seed=seed,
        )
        for condition in (
            "oracle_symbolic",
            "blank_image",
            "final_frame_only",
            "action_shuffle",
            "cross_episode",
        )
    }


class BootstrapTests(unittest.TestCase):
    def test_mean_candidate_is_averaged_over_seeds_before_group_resampling(
        self,
    ) -> None:
        baseline = {f"e{index}": 0 for index in range(8)}
        episode_to_group = {
            **{f"e{index}": "g0" for index in range(4)},
            **{f"e{index}": "g1" for index in range(4, 8)},
        }
        seed_one = {
            **{f"e{index}": 1 for index in range(4)},
            **{f"e{index}": 0 for index in range(4, 8)},
        }
        seed_two = {episode_id: 0 for episode_id in baseline}
        first = paired_group_bootstrap_mean_candidate(
            baseline=baseline,
            candidates=(seed_one, seed_two),
            episode_to_group=episode_to_group,
            replicates=500,
            seed=27,
            confidence_level=0.95,
        )
        second = paired_group_bootstrap_mean_candidate(
            baseline=baseline,
            candidates=(seed_one, seed_two),
            episode_to_group=episode_to_group,
            replicates=500,
            seed=27,
            confidence_level=0.95,
        )
        self.assertAlmostEqual(first.observed_difference, 0.25)
        self.assertEqual(first, second)
        self.assertEqual(first.groups, 2)


class ClassificationGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = protocol_copy()
        self.seeds = tuple(int(seed) for seed in self.protocol["lora"]["seeds"])
        self.frozen = rule_score(
            exact=0.40,
            probe=0.40,
            condition="normal_rgb",
            seed=None,
        )
        self.lora = (
            rule_score(
                exact=0.60,
                probe=0.55,
                condition="normal_rgb",
                seed=self.seeds[0],
            ),
            rule_score(
                exact=0.60,
                probe=0.50,
                condition="normal_rgb",
                seed=self.seeds[1],
            ),
            rule_score(
                exact=0.50,
                probe=0.55,
                condition="normal_rgb",
                seed=self.seeds[2],
            ),
        )
        self.frozen_controls = controls(0.20, seed=None)
        self.lora_controls = (
            controls(0.40, seed=self.seeds[0]),
            controls(0.40, seed=self.seeds[1]),
            controls(0.40, seed=self.seeds[2]),
        )

    def classify(
        self,
        *,
        lora=None,
        lora_controls=None,
    ):
        selected_lora = tuple(lora or self.lora)
        return classify_results(
            protocol=self.protocol,
            frozen=self.frozen,
            frozen_controls=self.frozen_controls,
            lora_scores=selected_lora,
            lora_controls=lora_controls or self.lora_controls,
            mean_exact_bootstrap=bootstrap_for(
                self.frozen,
                selected_lora,
            ),
        )

    def test_predeclared_lora_gates_pass_together(self) -> None:
        result = self.classify()
        self.assertTrue(result["lora_signal"])
        self.assertAlmostEqual(
            result["lora"]["mean_exact_gain"],
            65 / 384,
        )
        self.assertAlmostEqual(
            result["lora"]["mean_private_probe_fraction_gain"],
            17 / 128,
        )

    def test_bootstrap_control_margin_and_probe_gain_each_fail_closed(self) -> None:
        with self.subTest(gate="strictly-positive-bootstrap-lower-bound"):
            negative_groups = set(range(13))
            positive_groups = set(range(13, 32))
            baseline_indices = {
                group * 4 + slot
                for group in negative_groups
                for slot in range(4)
            }
            candidate_indices = {
                group * 4 + slot
                for group in positive_groups
                for slot in range(4)
            }
            frozen = rule_score(
                exact=0.0,
                exact_indices=baseline_indices,
                probe=0.40,
                condition="normal_rgb",
                seed=None,
            )
            candidates = tuple(
                rule_score(
                    exact=0.0,
                    exact_indices=candidate_indices,
                    probe=0.60,
                    condition="normal_rgb",
                    seed=seed,
                )
                for seed in self.seeds
            )
            result = classify_results(
                protocol=self.protocol,
                frozen=frozen,
                frozen_controls=controls(0.20, seed=None),
                lora_scores=candidates,
                lora_controls=tuple(
                    controls(0.20, seed=seed) for seed in self.seeds
                ),
                mean_exact_bootstrap=bootstrap_for(frozen, candidates),
            )
            self.assertLessEqual(
                result["lora"]["mean_seed_paired_bootstrap"]["lower"],
                0.0,
            )
            self.assertFalse(result["lora_signal"])

        high_controls = tuple(
            controls(0.45, seed=seed) for seed in self.seeds
        )
        with self.subTest(gate="mean-causal-control-margin"):
            self.assertFalse(
                self.classify(lora_controls=high_controls)["lora_signal"]
            )

        low_probe_lora = tuple(
            rule_score(
                exact=score.exact_match,
                probe=0.45,
                condition="normal_rgb",
                seed=score.seed,
            )
            for score in self.lora
        )
        with self.subTest(gate="mean-private-probe-fraction-gain"):
            self.assertFalse(
                self.classify(lora=low_probe_lora)["lora_signal"]
            )

    def test_seed_count_and_mean_gain_are_independent_hard_gates(self) -> None:
        only_one_seed_improves = (
            rule_score(
                exact=0.85,
                probe=0.55,
                condition="normal_rgb",
                seed=self.seeds[0],
            ),
            rule_score(
                exact=0.40,
                probe=0.55,
                condition="normal_rgb",
                seed=self.seeds[1],
            ),
            rule_score(
                exact=0.40,
                probe=0.55,
                condition="normal_rgb",
                seed=self.seeds[2],
            ),
        )
        self.assertFalse(
            self.classify(lora=only_one_seed_improves)["lora_signal"]
        )

        insufficient_mean_gain = tuple(
            rule_score(
                exact=0.54,
                probe=0.55,
                condition="normal_rgb",
                seed=seed,
            )
            for seed in self.seeds
        )
        self.assertFalse(
            self.classify(lora=insufficient_mean_gain)["lora_signal"]
        )

    def test_frozen_gate_uses_only_predeclared_causal_controls(self) -> None:
        frozen = rule_score(
            exact=0.50,
            probe=0.40,
            condition="normal_rgb",
            seed=None,
        )
        frozen_controls = {
            **controls(0.34, seed=None),
            "action_shuffle": rule_score(
                exact=0.99,
                probe=0.0,
                condition="action_shuffle",
                seed=None,
            ),
            "oracle_symbolic": rule_score(
                exact=0.99,
                probe=0.0,
                condition="oracle_symbolic",
                seed=None,
            ),
        }
        result = classify_results(
            protocol=self.protocol,
            frozen=frozen,
            frozen_controls=frozen_controls,
            lora_scores=self.lora,
            lora_controls=self.lora_controls,
            mean_exact_bootstrap=bootstrap_for(frozen, self.lora),
        )
        self.assertTrue(result["frozen_signal"])
        self.assertNotEqual(
            result["frozen"]["strongest_negative_control"],
            "action_shuffle",
        )

    def test_classification_requires_all_three_frozen_lora_seeds(self) -> None:
        with self.assertRaises(ValueError):
            classify_results(
                protocol=self.protocol,
                frozen=self.frozen,
                frozen_controls=self.frozen_controls,
                lora_scores=self.lora[:2],
                lora_controls=self.lora_controls[:2],
                mean_exact_bootstrap=bootstrap_for(
                    self.frozen,
                    self.lora,
                ),
            )

    def test_classification_requires_all_five_auxiliary_conditions(self) -> None:
        missing_oracle = dict(self.frozen_controls)
        missing_oracle.pop("oracle_symbolic")
        with self.assertRaises(ValueError):
            classify_results(
                protocol=self.protocol,
                frozen=self.frozen,
                frozen_controls=missing_oracle,
                lora_scores=self.lora,
                lora_controls=self.lora_controls,
                mean_exact_bootstrap=bootstrap_for(
                    self.frozen,
                    self.lora,
                ),
            )

    def test_forged_aggregate_or_per_episode_semantics_fail_closed(self) -> None:
        forged_aggregate = replace(
            self.frozen,
            exact_count=self.frozen.exact_count + 1,
        )
        with self.assertRaises(ValueError):
            classify_results(
                protocol=self.protocol,
                frozen=forged_aggregate,
                frozen_controls=self.frozen_controls,
                lora_scores=self.lora,
                lora_controls=self.lora_controls,
                mean_exact_bootstrap=bootstrap_for(
                    self.frozen,
                    self.lora,
                ),
            )

        rows = list(self.frozen.per_episode)
        original = rows[0]
        rows[0] = replace(
            original,
            switch_mapping_correct=not original.switch_mapping_correct,
        )
        forged_row = replace(
            self.frozen,
            switch_mapping_correct=(
                self.frozen.switch_mapping_correct
                + (1 if not original.switch_mapping_correct else -1)
            ),
            per_episode=tuple(rows),
        )
        with self.assertRaises(ValueError):
            classify_results(
                protocol=self.protocol,
                frozen=forged_row,
                frozen_controls=self.frozen_controls,
                lora_scores=self.lora,
                lora_controls=self.lora_controls,
                mean_exact_bootstrap=bootstrap_for(
                    self.frozen,
                    self.lora,
                ),
            )


class SelectionTests(unittest.TestCase):
    def test_serialized_selector_rejects_forged_best_and_step_schedule(self) -> None:
        protocol = protocol_copy()
        seed = int(protocol["lora"]["seeds"][0])
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            evaluations = []
            optimizer = {"fixture": True}
            for step in range(20, 201, 20):
                checkpoint = root / f"checkpoint-step-{step:06d}"
                checkpoint.mkdir()
                atomic_write_json(
                    checkpoint / "training_state.json",
                    {
                        "schema_version": 1,
                        "seed": seed,
                        "step": step,
                        "data_order_sha256": "d" * 64,
                        "optimizer_contract": optimizer,
                    },
                )
                evaluations.append(
                    {
                        "checkpoint_path": str(checkpoint.resolve(strict=True)),
                        "step": step,
                        "parse_count": 64,
                        "exact_count": 64,
                        "total": 64,
                        "private_probe_accuracy": 1.0,
                        "completion_loss": 0.1,
                    }
                )
            result_path = root / "training_result.json"
            result = {
                "seed": seed,
                "optimizer_steps": 200,
                "best_checkpoint": evaluations[0]["checkpoint_path"],
                "best_step": 20,
                "best_dev_rule_exact_match": 1.0,
                "evaluations": evaluations,
                "data_order_sha256": "d" * 64,
                "trainable_contract": {"fixture": True},
                "optimizer_contract": optimizer,
            }
            _validate_serialized_training_result_for_selection(
                result,
                protocol=protocol,
                seed=seed,
                result_path=result_path,
            )
            forged = copy.deepcopy(result)
            forged["best_step"] = 40
            forged["best_checkpoint"] = evaluations[1]["checkpoint_path"]
            with self.assertRaises(BackendError):
                _validate_serialized_training_result_for_selection(
                    forged,
                    protocol=protocol,
                    seed=seed,
                    result_path=result_path,
                )
            missing = copy.deepcopy(result)
            missing["evaluations"].pop()
            with self.assertRaises(BackendError):
                _validate_serialized_training_result_for_selection(
                    missing,
                    protocol=protocol,
                    seed=seed,
                    result_path=result_path,
                )
            duplicate = copy.deepcopy(result)
            duplicate["evaluations"][1]["step"] = 20
            with self.assertRaises(BackendError):
                _validate_serialized_training_result_for_selection(
                    duplicate,
                    protocol=protocol,
                    seed=seed,
                    result_path=result_path,
                )

    def test_checkpoint_selection_applies_every_tie_breaker_in_order(self) -> None:
        rows = (
            CheckpointMetrics("primary-loses", 10, 0.70, 0.99, 0.01),
            CheckpointMetrics("probe-loses", 20, 0.80, 0.70, 0.01),
            CheckpointMetrics("loss-loses", 30, 0.80, 0.80, 0.20),
            CheckpointMetrics("late-loses", 40, 0.80, 0.80, 0.10),
            CheckpointMetrics("winner", 35, 0.80, 0.80, 0.10),
        )
        self.assertEqual(select_checkpoint(rows).path, "winner")

    def test_g5_chooses_earliest_eligible_checkpoint_and_reloads_it(self) -> None:
        protocol = protocol_copy()
        evaluations = (
            ValidationSnapshot("step-10", 10, 16, 15, 16, 0.95, 0.2),
            ValidationSnapshot("step-20", 20, 16, 16, 16, 0.90, 0.2),
            ValidationSnapshot("step-30", 30, 16, 16, 16, 1.00, 0.1),
        )
        result = TrainingResult(
            seed=1,
            optimizer_steps=30,
            best_checkpoint="step-30",
            best_step=30,
            best_dev_rule_exact_match=1.0,
            evaluations=evaluations,
            data_order_sha256="d" * 64,
            trainable_contract={},
            optimizer_contract={},
        )
        reload_calls: list[str] = []

        def reload(path):
            reload_calls.append(str(path))
            return ValidationSnapshot(
                str(path),
                20,
                16,
                16,
                16,
                0.90,
                0.2,
            )

        outcome = verify_tiny_overfit(
            protocol=protocol,
            training_result=result,
            reloaded_evaluation=reload,
        )
        self.assertEqual(outcome["status"], "COMPLETED")
        self.assertEqual(outcome["selected_step"], 20)
        self.assertEqual(reload_calls, ["step-20"])

    def test_g5_rejects_reload_result_from_a_different_checkpoint(self) -> None:
        protocol = protocol_copy()
        eligible = ValidationSnapshot(
            "step-20",
            20,
            16,
            16,
            16,
            1.0,
            0.0,
        )
        result = TrainingResult(
            seed=1,
            optimizer_steps=20,
            best_checkpoint="step-20",
            best_step=20,
            best_dev_rule_exact_match=1.0,
            evaluations=(eligible,),
            data_order_sha256="d" * 64,
            trainable_contract={},
            optimizer_contract={},
        )

        def wrong_reload(_path):
            return ValidationSnapshot(
                "different-checkpoint",
                999,
                16,
                16,
                16,
                1.0,
                0.0,
            )

        outcome = verify_tiny_overfit(
            protocol=protocol,
            training_result=result,
            reloaded_evaluation=wrong_reload,
        )
        self.assertEqual(outcome["status"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
