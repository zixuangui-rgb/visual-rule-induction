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
    classify_thinking_ablation,
    paired_group_bootstrap_mean_candidate,
    paired_seed_group_bootstrap_mean_candidate,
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
                    4 if index < probe_episode_count else 0
                ),
                private_probe_total=4,
                private_probe_episode_success=index < probe_episode_count,
                parse_error=None,
            )
        )
    exact_count = len(exact_indices)
    probe_correct = probe_episode_count * 4
    return RuleScore(
        condition=condition,
        seed=seed,
        total=total,
        parse_count=total,
        exact_count=exact_count,
        switch_mapping_correct=sum(row.switch_mapping_correct for row in rows),
        door_response_correct=sum(row.door_response_correct for row in rows),
        private_probe_correct=probe_correct,
        private_probe_total=total * 4,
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


class ThinkingAblationGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = protocol_copy()
        statistics = self.protocol["statistics"]
        self.bootstrap_fields = {
            "confidence_level": float(statistics["confidence_level"]),
            "replicates": int(statistics["bootstrap_replicates"]),
            "seed": int(statistics["bootstrap_seed"]),
            "groups": 32,
        }

    def bootstrap(
        self,
        observed: float,
        *,
        lower: float = 0.01,
    ) -> PairedBootstrap:
        return PairedBootstrap(
            observed_difference=observed,
            lower=lower,
            upper=max(observed + 0.05, lower),
            **self.bootstrap_fields,
        )

    def classify(
        self,
        *,
        off: float = 0.45,
        on: float = 0.60,
        control: float = 0.40,
        gain_lower: float = 0.01,
        control_lower: float = 0.01,
    ) -> dict:
        return classify_thinking_ablation(
            protocol=self.protocol,
            off_exact_match=off,
            on_exact_match=on,
            strongest_negative_control_name="cross_episode",
            strongest_negative_control_exact_match=control,
            on_minus_off_bootstrap=self.bootstrap(
                on - off,
                lower=gain_lower,
            ),
            on_control_margin_bootstrap=self.bootstrap(
                on - control,
                lower=control_lower,
            ),
        )

    def test_complete_preregistered_gate_passes(self) -> None:
        result = self.classify()
        self.assertTrue(result["signal"])
        self.assertEqual(result["thinking_off_exact_match"], 0.45)
        self.assertEqual(result["thinking_on_exact_match"], 0.60)
        self.assertAlmostEqual(result["thinking_on_control_margin"], 0.20)
        self.assertTrue(result["report_both_arms_without_selection"])

    def test_each_preregistered_gate_fails_independently(self) -> None:
        cases = {
            "minimum_mean_gain": {
                "off": 0.51,
                "on": 0.60,
            },
            "strictly_positive_gain_interval": {
                "gain_lower": 0.0,
            },
            "thinking_on_absolute_floor": {
                "off": 0.30,
                "on": 0.49,
                "control": 0.20,
            },
            "minimum_negative_control_margin": {
                "control": 0.46,
            },
            "strictly_positive_control_margin_interval": {
                "control_lower": 0.0,
            },
        }
        for gate, overrides in cases.items():
            with self.subTest(gate=gate):
                self.assertFalse(self.classify(**overrides)["signal"])

    def test_bootstrap_contrasts_and_contract_are_bound_to_scores(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "on-minus-off bootstrap does not match",
        ):
            classify_thinking_ablation(
                protocol=self.protocol,
                off_exact_match=0.45,
                on_exact_match=0.60,
                strongest_negative_control_name="cross_episode",
                strongest_negative_control_exact_match=0.40,
                on_minus_off_bootstrap=self.bootstrap(0.10),
                on_control_margin_bootstrap=self.bootstrap(0.20),
            )
        wrong_contract = PairedBootstrap(
            observed_difference=0.15,
            lower=0.01,
            upper=0.20,
            confidence_level=0.95,
            replicates=9_999,
            seed=int(self.protocol["statistics"]["bootstrap_seed"]),
            groups=32,
        )
        with self.assertRaisesRegex(
            ValueError,
            "differs from the frozen contract",
        ):
            classify_thinking_ablation(
                protocol=self.protocol,
                off_exact_match=0.45,
                on_exact_match=0.60,
                strongest_negative_control_name="cross_episode",
                strongest_negative_control_exact_match=0.40,
                on_minus_off_bootstrap=wrong_contract,
                on_control_margin_bootstrap=self.bootstrap(0.20),
            )


def with_partial_probe_hits(
    score: RuleScore,
    *,
    fully_correct_episodes: int,
) -> RuleScore:
    """Keep episode success fixed while adding 1/4, 2/4, and 3/4 hits."""

    rows: list[EpisodeRuleScore] = []
    for index, row in enumerate(score.per_episode):
        if index < fully_correct_episodes:
            correct = row.private_probe_total
            episode_success = True
        else:
            correct = (index - fully_correct_episodes) % 3 + 1
            episode_success = False
        rows.append(
            replace(
                row,
                private_probe_correct=correct,
                private_probe_episode_success=episode_success,
            )
        )
    return replace(
        score,
        private_probe_correct=sum(row.private_probe_correct for row in rows),
        private_probe_episode_success_count=fully_correct_episodes,
        per_episode=tuple(rows),
    )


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

    def test_two_level_bootstrap_resamples_seed_and_group_without_fake_episodes(
        self,
    ) -> None:
        baseline = {f"e{i}": 0 for i in range(8)}
        groups = {f"e{i}": f"g{i // 2}" for i in range(8)}
        candidates = (
            {f"e{i}": int(i < 4) for i in range(8)},
            {f"e{i}": int(i >= 4) for i in range(8)},
            {f"e{i}": 1 for i in range(8)},
        )
        first = paired_seed_group_bootstrap_mean_candidate(
            baseline=baseline,
            candidates=candidates,
            episode_to_group=groups,
            replicates=1_000,
            seed=17,
            confidence_level=0.95,
        )
        second = paired_seed_group_bootstrap_mean_candidate(
            baseline=baseline,
            candidates=candidates,
            episode_to_group=groups,
            replicates=1_000,
            seed=17,
            confidence_level=0.95,
        )
        self.assertEqual(first, second)
        self.assertEqual(first.training_seeds, 3)
        self.assertEqual(first.groups, 4)
        self.assertEqual(
            first.resampling_levels,
            ("training_seed", "scenario_group"),
        )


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
            result["lora"]["mean_private_probe_episode_success_gain"],
            17 / 128,
        )
        self.assertIn(
            "not independent evidence",
            result["lora"]["private_probe_episode_success_evidence_role"],
        )

    def test_partial_probe_hits_do_not_satisfy_episode_success_gate(self) -> None:
        fully_correct = self.frozen.private_probe_episode_success_count
        partial_lora = tuple(
            with_partial_probe_hits(
                score,
                fully_correct_episodes=fully_correct,
            )
            for score in self.lora
        )
        for score in partial_lora:
            with self.subTest(seed=score.seed):
                self.assertGreater(
                    score.private_probe_accuracy
                    - self.frozen.private_probe_accuracy,
                    0.10,
                )
                self.assertEqual(
                    score.private_probe_episode_success
                    - self.frozen.private_probe_episode_success,
                    0.0,
                )

        result = self.classify(lora=partial_lora)
        self.assertFalse(result["lora_signal"])
        self.assertEqual(
            result["lora"]["private_probe_episode_success_gains_by_seed"],
            [0.0, 0.0, 0.0],
        )
        self.assertEqual(
            result["lora"]["mean_private_probe_episode_success_gain"],
            0.0,
        )
        self.assertNotIn(
            "mean_private_probe_fraction_gain",
            result["lora"],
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
        with self.subTest(gate="mean-private-probe-episode-success-gain"):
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
