"""Fast, model-free tests for the experiment's scientific invariants."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PACKAGE_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from visual_rule_baseline.config import (  # noqa: E402
    canonical_json,
    ConfigError,
    load_config,
    validate_config,
)
from visual_rule_baseline.controls import (  # noqa: E402
    materialize_controls,
    materialize_rule_use_requests,
)
from visual_rule_baseline.core import compatible_rules  # noqa: E402
from visual_rule_baseline.dataset import (  # noqa: E402
    SPLIT_ORDER,
    ScenarioGroup,
    audit_materialized_dataset,
    build_groups,
    materialize_dataset,
    read_jsonl,
)
from visual_rule_baseline.evaluation import (  # noqa: E402
    private_executor_evaluator,
    score_rule_use,
)
from visual_rule_baseline.renderer import render_png  # noqa: E402
from visual_rule_baseline.reporting import primary_result  # noqa: E402
from visual_rule_baseline.retention import score_static_retention  # noqa: E402
from visual_rule_baseline.scoring import (  # noqa: E402
    CONFIG_IDS,
    PredictionParseError,
    RULE_CONFIGS,
    ScoringError,
    parse_rule_completion,
    score_cross_episode_panel,
    score_primary_contrast,
    score_rule_panel,
)
def _canonical(rule: Mapping[str, str]) -> str:
    return json.dumps(dict(rule), separators=(",", ":"))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _wrong_rule(rule: Mapping[str, str]) -> dict[str, str]:
    config_id = next(
        key for key, candidate in RULE_CONFIGS.items() if candidate == rule
    )
    next_id = CONFIG_IDS[(CONFIG_IDS.index(config_id) + 1) % len(CONFIG_IDS)]
    return dict(RULE_CONFIGS[next_id])


def _label_rows(group: ScenarioGroup) -> list[dict[str, Any]]:
    return [
        {
            "episode_id": episode.episode_id,
            "scenario_group_id": episode.scenario_group_id,
            "root_family_id": episode.root_family_id,
            "config_id": episode.rule.config_id.value,
            "target": episode.rule.public_dict(),
        }
        for episode in group.episodes
    ]


@pytest.fixture(scope="module")
def resolved_config() -> dict[str, Any]:
    return load_config(require_resolved_profile=True)


@pytest.fixture(scope="module")
def one_group(resolved_config: Mapping[str, Any]) -> ScenarioGroup:
    limits = {split: 0 for split in SPLIT_ORDER}
    limits["final_combined_ood"] = 1
    groups = build_groups(resolved_config, group_limits=limits)
    assert len(groups) == 1
    return groups[0]


@pytest.fixture(scope="module")
def smoke_dataset(
    tmp_path_factory: pytest.TempPathFactory,
    resolved_config: Mapping[str, Any],
) -> Path:
    root = tmp_path_factory.mktemp("scientific-contract-data")
    smoke_config = deepcopy(resolved_config)
    # Direct function-level smoke override; the formal config itself remains
    # immutable and validate_config still rejects changed panel sizes.
    smoke_config["diagnostics"]["control_groups"] = 1
    limits = {split: 0 for split in SPLIT_ORDER}
    limits["train"] = 1
    limits["final_combined_ood"] = 1
    summary = materialize_dataset(
        smoke_config,
        root,
        group_limits=limits,
    )
    assert summary["model_performance_gate"] is False
    controls = materialize_controls(smoke_config, root)
    assert controls["episodes_per_condition"] == 4
    return root


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "before "
        '{"switch_mapping":"same_color","door_response":"open_only"}',
        '{"switch_mapping":"same_color","door_response":"open_only"} after',
        "```json\n"
        '{"switch_mapping":"same_color","door_response":"open_only"}'
        "\n```",
        '{"switch_mapping":"same_color",'
        '"switch_mapping":"cross_color","door_response":"open_only"}',
        '{"switch_mapping":"same_color","door_response":"open_only","x":0}',
        '{"switch_mapping":"unknown","door_response":"open_only"}',
        "[1,2]",
        "NaN",
    ],
)
def test_rule_parser_rejects_every_noncanonical_single_object(
    invalid: str,
) -> None:
    with pytest.raises(PredictionParseError):
        parse_rule_completion(invalid)


def test_rule_parser_accepts_exact_object_with_surrounding_whitespace() -> None:
    parsed = parse_rule_completion(
        ' \n{"switch_mapping":"cross_color","door_response":"toggle"}\t '
    )
    assert parsed == RULE_CONFIGS["C3"]


def test_fixed_denominator_keeps_missing_and_invalid_as_zero(
    one_group: ScenarioGroup,
) -> None:
    labels = _label_rows(one_group)
    predictions = [
        {
            "episode_id": labels[0]["episode_id"],
            "condition_id": "bare_thinking_off",
            "raw_text": _canonical(labels[0]["target"]),
        },
        {
            "episode_id": labels[1]["episode_id"],
            "condition_id": "bare_thinking_off",
            "raw_text": _canonical(labels[1]["target"]),
        },
        {
            "episode_id": labels[2]["episode_id"],
            "condition_id": "bare_thinking_off",
            "raw_text": "not-json",
        },
        # labels[3] is deliberately missing.
    ]
    score = score_rule_panel(
        prediction_rows=predictions,
        label_rows=labels,
        expected_denominator=4,
    )

    assert score.denominator == 4
    assert score.parse_count == 2
    assert score.exact_count == 2
    assert score.switch_mapping_correct == 2
    assert score.door_response_correct == 2
    assert score.prediction_distribution["INVALID"] == 2
    assert score.parser_errors == {
        "missing_prediction": 1,
        "not_exactly_one_json_value": 1,
    }
    assert sum(
        sum(row.values()) for row in score.confusion_matrix.values()
    ) == 4


def test_generated_group_is_unique_c0_c3_and_has_one_terminal_state_and_png(
    one_group: ScenarioGroup,
    resolved_config: Mapping[str, Any],
) -> None:
    assert {
        episode.rule.config_id.value for episode in one_group.episodes
    } == set(CONFIG_IDS)
    for episode in one_group.episodes:
        assert compatible_rules(
            episode.spec,
            episode.actions,
            episode.states,
        ) == (episode.rule,)

    terminal_states = {episode.states[-1] for episode in one_group.episodes}
    assert len(terminal_states) == 1
    terminal = next(iter(terminal_states))
    assert terminal.red_door_open and terminal.blue_door_open

    profile_id = resolved_config["visual_profile_selection"][
        "selected_condition_id"
    ]
    assert profile_id == "r896__salient__operational"
    resolution = int(profile_id.split("__", maxsplit=1)[0][1:])
    renderer = profile_id.split("__")[1]
    assert resolution == 896
    assert renderer == "salient"
    terminal_pngs = {
        render_png(
            episode.spec,
            episode.states[-1],
            renderer=renderer,
            resolution=resolution,
        )[1]
        for episode in one_group.episodes
    }
    assert len(terminal_pngs) == 1
    legacy_terminal_pngs = {
        render_png(
            episode.spec,
            episode.states[-1],
            renderer="legacy",
            resolution=resolution,
        )[1]
        for episode in one_group.episodes
    }
    assert terminal_pngs != legacy_terminal_pngs


def test_rule_use_builder_rejects_rewritten_answer_text(
    smoke_dataset: Path,
    resolved_config: Mapping[str, Any],
) -> None:
    scorer = read_jsonl(
        smoke_dataset / "scorer_only" / "final_combined_ood.jsonl"
    )
    target = _canonical(scorer[0]["target"])
    rows = [
        {
            "raw_text": "not-json",
            "answer_text": target,
            "thinking": False,
        }
    ]
    digest = hashlib.sha256()
    for row in rows:
        digest.update(canonical_json(row).encode("utf-8"))
        digest.update(b"\n")
    smoke_config = deepcopy(resolved_config)
    smoke_config["diagnostics"]["rule_use"]["groups"] = 1
    with pytest.raises(ValueError, match="bound to its raw generation"):
        materialize_rule_use_requests(
            smoke_config,
            smoke_dataset,
            main_prediction_rows=rows,
            model_run_id="bare-test",
            source_prediction_rows_sha256=digest.hexdigest(),
        )


def test_cross_episode_control_reports_recipient_and_donor_separately(
    smoke_dataset: Path,
) -> None:
    public_rows = read_jsonl(
        smoke_dataset / "controls" / "public" / "cross_episode.jsonl"
    )
    label_rows = read_jsonl(
        smoke_dataset
        / "controls"
        / "scorer_only"
        / "cross_episode.jsonl"
    )
    assert len(public_rows) == len(label_rows) == 4
    assert len({row["donor_episode_id"] for row in public_rows}) == 4
    assert all(
        row["donor_episode_id"] != row["episode_id"] for row in public_rows
    )
    assert all(row["donor_target"] != row["target"] for row in label_rows)

    # A model that follows the actually presented donor history must score
    # donor agreement=1 and recipient accuracy=0.  Conflating these labels
    # would reverse the scientific interpretation of this control.
    predictions = [
        {
            "episode_id": row["episode_id"],
            "raw_text": _canonical(row["donor_target"]),
            "input_sha256": row["input_sha256"],
            "input_condition": "cross_episode",
        }
        for row in label_rows
    ]
    score = score_cross_episode_panel(
        prediction_rows=predictions,
        recipient_label_rows=label_rows,
        donor_label_rows=label_rows,
        expected_denominator=4,
    )
    assert score.rule_exact == 0.0
    assert score.donor_agreement == 1.0


def test_action_shuffle_is_one_group_level_intervention(
    smoke_dataset: Path,
) -> None:
    rows = read_jsonl(
        smoke_dataset / "controls" / "public" / "action_shuffle.jsonl"
    )
    assert len(rows) == 4
    assert len(
        {
            tuple(row["input"]["actions"])
            for row in rows
        }
    ) == 1


def test_scoring_rejects_prediction_from_a_different_input(
    one_group: ScenarioGroup,
) -> None:
    labels = _label_rows(one_group)
    labels[0]["input_sha256"] = "a" * 64
    predictions = [
        {
            "episode_id": labels[0]["episode_id"],
            "input_sha256": "b" * 64,
            "raw_text": _canonical(labels[0]["target"]),
        }
    ]
    with pytest.raises(ScoringError, match="input fingerprint"):
        score_rule_panel(
            prediction_rows=predictions,
            label_rows=labels,
        )


@pytest.mark.parametrize("tamper", ["target", "probe", "trainer"])
def test_disk_audit_recomputes_every_answer_source(
    tmp_path: Path,
    smoke_dataset: Path,
    resolved_config: Mapping[str, Any],
    tamper: str,
) -> None:
    copied = tmp_path / tamper
    shutil.copytree(smoke_dataset, copied)
    smoke_config = deepcopy(resolved_config)
    smoke_config["diagnostics"]["control_groups"] = 1
    if tamper == "trainer":
        path = copied / "trainer_only" / "train_targets.jsonl"
        rows = read_jsonl(path)
        rows[0]["target"] = dict(RULE_CONFIGS["C3"])
    else:
        path = copied / "scorer_only" / "final_combined_ood.jsonl"
        rows = read_jsonl(path)
        if tamper == "target":
            rows[0]["target"] = dict(RULE_CONFIGS["C3"])
        else:
            expected = rows[0]["private_probes"][0]["expected_next_state"]
            expected["doors"]["red"] = (
                "closed" if expected["doors"]["red"] == "open" else "open"
            )
    _write_jsonl(path, rows)
    with pytest.raises(ValueError):
        audit_materialized_dataset(
            smoke_config,
            copied,
            expect_formal=False,
        )


def _bootstrap_fixture() -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[int, list[dict[str, Any]]],
]:
    labels: list[dict[str, Any]] = []
    bare: list[dict[str, Any]] = []
    lora: dict[int, list[dict[str, Any]]] = {
        101: [],
        102: [],
        103: [],
    }
    # root_a contains one four-rule scenario group; root_b contains two.
    # The root-level deltas are +1 and -1, hence the registered cluster-macro
    # effect is zero.  An incorrect episode-level analysis would return -1/3.
    for root, groups in (("root_a", ("a",)), ("root_b", ("b1", "b2"))):
        for group in groups:
            for config_id in CONFIG_IDS:
                target = dict(RULE_CONFIGS[config_id])
                episode_id = f"{group}_{config_id}"
                labels.append(
                    {
                        "episode_id": episode_id,
                        "scenario_group_id": group,
                        "root_family_id": root,
                        "config_id": config_id,
                        "target": target,
                    }
                )
                bare_answer = _wrong_rule(target) if root == "root_a" else target
                lora_answer = target if root == "root_a" else _wrong_rule(target)
                bare.append(
                    {
                        "episode_id": episode_id,
                        "raw_text": _canonical(bare_answer),
                    }
                )
                for seed, rows in lora.items():
                    rows.append(
                        {
                            "episode_id": episode_id,
                            "seed": seed,
                            "raw_text": _canonical(lora_answer),
                        }
                    )
    return labels, bare, lora


def test_primary_bootstrap_uses_root_family_and_three_seed_mean() -> None:
    labels, bare, lora = _bootstrap_fixture()
    result = score_primary_contrast(
        bare_rows=bare,
        lora_rows_by_seed=lora,
        label_rows=labels,
        bootstrap_seed=19,
    )
    bootstrap = result["paired_bootstrap"]
    assert bootstrap["iterations"] == 10_000
    assert bootstrap["cluster_key"] == "root_family_id"
    assert bootstrap["clusters"] == 2
    assert bootstrap["denominator"] == 12
    assert bootstrap["observed_delta"] == pytest.approx(0.0)
    assert all(
        item["delta"] == pytest.approx(0.0)
        for item in result["per_seed"].values()
    )


def test_primary_bootstrap_rejects_missing_root_family() -> None:
    labels, bare, lora = _bootstrap_fixture()
    labels[0] = dict(labels[0])
    labels[0].pop("root_family_id")
    with pytest.raises(ScoringError, match="root_family_id"):
        score_primary_contrast(
            bare_rows=bare,
            lora_rows_by_seed=lora,
            label_rows=labels,
            bootstrap_seed=19,
            iterations=10,
        )


def test_private_executor_functional_equivalence_uses_fixed_probe_denominator(
    smoke_dataset: Path,
) -> None:
    scorer_rows = read_jsonl(
        smoke_dataset / "scorer_only" / "final_combined_ood.jsonl"
    )
    predictions: list[dict[str, Any]] = []
    for index, row in enumerate(scorer_rows):
        answer = row["target"]
        if index == 0:
            answer = _wrong_rule(answer)
        predictions.append(
            {
                "episode_id": row["episode_id"],
                "raw_text": _canonical(answer),
                "input_sha256": row["input_sha256"],
            }
        )
    score = score_rule_panel(
        prediction_rows=predictions,
        label_rows=scorer_rows,
        private_rows=scorer_rows,
        private_evaluator=private_executor_evaluator,
        expected_denominator=4,
    )
    assert score.parse_count == 4
    assert score.exact_count == 3
    assert score.private_probe_total == 4 * 8
    assert score.private_probe_correct < score.private_probe_total
    assert score.private_functional_exact_count == 3
    assert score.private_functional_exact == 0.75


def test_low_scores_are_results_not_execution_gates(
    resolved_config: Mapping[str, Any],
    one_group: ScenarioGroup,
) -> None:
    assert (
        resolved_config["analysis"]["performance_thresholds_stop_execution"]
        is False
    )
    invalid_config = deepcopy(resolved_config)
    invalid_config["analysis"]["performance_thresholds_stop_execution"] = True
    with pytest.raises(ConfigError, match="performance"):
        validate_config(invalid_config)

    # All four predictions are absent for bare and every LoRA seed.  The full
    # analysis must still complete and report zero evidence rather than stop.
    labels = _label_rows(one_group)
    smoke_config = deepcopy(resolved_config)
    smoke_config["data"]["splits"]["final_combined_ood"].update(
        {"groups": 1, "episodes": 4}
    )
    seeds = smoke_config["lora"]["final_training_seeds"]
    result = primary_result(
        config=smoke_config,
        bare_rows=[],
        lora_rows_by_seed={seed: [] for seed in seeds},
        label_rows=labels,
    )
    assert result["bare"]["rule_exact"] == 0.0
    assert result["paired_bootstrap"]["observed_delta"] == 0.0
    assert result["interpretation"]["numeric_criteria_all_met"] is False


def test_rule_use_keeps_missing_or_invalid_outputs_in_fixed_denominator() -> None:
    target = {
        "agent": {"row": 1, "col": 2},
        "red_door": "open",
        "blue_door": "closed",
        "terminated": False,
    }
    labels = [
        {
            "request_id": "r1",
            "context": "oracle_rule",
            "input_sha256": "a" * 64,
            "expected_model_identity": {
                "model_id": "model",
                "thinking": False,
            },
            "expected_under_true_rule": target,
            "expected_under_supplied_rule": target,
        },
        {
            "request_id": "r2",
            "context": "oracle_rule",
            "input_sha256": "b" * 64,
            "expected_model_identity": {
                "model_id": "model",
                "thinking": False,
            },
            "expected_under_true_rule": target,
            "expected_under_supplied_rule": target,
        },
    ]
    predictions = [
        {
            "request_id": "r1",
            "input_sha256": "a" * 64,
            "model_id": "model",
            "thinking": False,
            "answer_text": json.dumps(target),
        }
    ]
    result = score_rule_use(predictions, labels)
    oracle = result["contexts"]["oracle_rule"]
    assert result["fixed_total_requests"] == 2
    assert oracle["denominator"] == 2
    assert oracle["parse_rate"] == 0.5
    assert oracle["true_rule_utility"] == 0.5
    assert oracle["parser_errors"] == {"missing_prediction": 1}


def test_static_retention_keeps_missing_outputs_in_fixed_denominator() -> None:
    target = {
        "agent_on_switch": "red",
        "red_door": "open",
        "blue_door": "closed",
    }
    labels = [
        {"scene_id": "s1", "input_sha256": "a" * 64, "target": target},
        {"scene_id": "s2", "input_sha256": "b" * 64, "target": target},
    ]
    predictions = [
        {
            "scene_id": "s1",
            "input_sha256": "a" * 64,
            "answer_text": json.dumps(target),
        }
    ]
    result = score_static_retention(predictions, labels)
    assert result["denominator"] == 2
    assert result["parse_rate"] == 0.5
    assert result["full_state_exact"] == 0.5
    assert result["parser_errors"] == {"missing_prediction": 1}
