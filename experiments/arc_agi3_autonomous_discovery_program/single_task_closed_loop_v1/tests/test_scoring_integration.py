from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import SwitchMapping, initial_state
from switchdoor_three_level.render import render_rgb

import switchdoor_ab.cli as cli_module
from switchdoor_ab.cli import main
from switchdoor_ab.config import load_config, scientific_config_sha256
from switchdoor_ab.experiment_a import (
    ExperimentAArm,
    history_swap_assay,
    run_experiment_a_episode,
    typed_rule_flip_assay,
)
from switchdoor_ab.reader import GroundTruthScriptedReader
from switchdoor_ab.reader_data import build_public_reader_examples_for_materialized
from switchdoor_ab.topology import materialize_root


def test_score_a_closes_registered_rows_assays_and_root_first_outputs(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    registered_config = load_config()
    root = cli_module.registry("development")[0]
    original_registry = cli_module.registry

    def one_root_registry(split: str):
        return (root,) if split == "development" else original_registry(split)

    def one_signature_config():
        value = copy.deepcopy(registered_config)
        census = value["protocols"]["A"]["reader_prompt_signature_census"]
        census["unique_prompt_signatures_per_split"] = 4
        census["unique_prompt_signatures_by_view"] = {
            "pre_evidence_unknown": 1,
            "noop_unknown": 1,
            "same_color_informative": 1,
            "cross_color_informative": 1,
        }
        census["unique_history_swap_pairs"] = 1
        return value

    monkeypatch.setattr(cli_module, "registry", one_root_registry)
    monkeypatch.setattr(cli_module, "load_config", one_signature_config)
    d4_seed = int(
        registered_config["shared_scientific_contract"]["randomization"]["split_assignment_seed"]
    )
    materialized = materialize_root(root, d4_seed=d4_seed)
    specs = tuple(level.spec for level in materialized.levels)
    reader = GroundTruthScriptedReader()
    prompt_identity = cli_module._prompt_sha256()
    implementation_identity = cli_module._scientific_implementation_sha256()
    rows = []
    for seed in registered_config["shared_scientific_contract"]["model_seeds"]:
        for mapping in SwitchMapping:
            for arm in ExperimentAArm:
                result = run_experiment_a_episode(
                    root_id=root.root_id,
                    specs=specs,
                    mapping=mapping,
                    model_seed=int(seed),
                    arm=arm,
                    reader=None if arm is ExperimentAArm.ORACLE_RULE else reader,
                )
                row = result.to_json()
                row.update(
                    {
                        "split": "development",
                        "transforms": list(materialized.transforms),
                        "scientific_config_sha256": scientific_config_sha256(),
                        "scientific_implementation_sha256": implementation_identity,
                        "prompt_sha256": prompt_identity,
                        "adapter_tree_sha256": hashlib.sha256(
                            f"adapter:{seed}".encode()
                        ).hexdigest(),
                        "training_manifest_sha256": "b" * 64,
                        "base_model_identity": "Qwen/Qwen3.5-9B@test",
                        "runtime_model_source_record": "/runtime/qwen",
                        "freeze_id": None,
                    }
                )
                rows.append(row)

    examples = build_public_reader_examples_for_materialized(materialized)
    views = {example.view_id: example for example in examples}
    prefix = cli_module._evaluate_reader_examples(reader, examples)
    history = history_swap_assay(
        reader,
        same_history=views["same_color_informative"].events,
        cross_history=views["cross_color_informative"].events,
    )
    history["fixed_l2_start_rgb_sha256"] = hashlib.sha256(
        render_rgb(
            specs[1],
            initial_state(specs[1]),
            load_environment_config()["render"],
        )
    ).hexdigest()
    history["fixed_request_prompt_sha256"] = prompt_identity
    assays = {
        "schema": "switchdoor-ab-experiment-a-assays-v1",
        "split": "development",
        "scientific_config_sha256": scientific_config_sha256(),
        "prompt_sha256": prompt_identity,
        "freeze_id": None,
        "reader_prefix_by_seed_root": {
            str(seed): {root.root_id: prefix}
            for seed in registered_config["shared_scientific_contract"]["model_seeds"]
        },
        "history_swap_by_seed_root": {
            str(seed): {root.root_id: history}
            for seed in registered_config["shared_scientific_contract"]["model_seeds"]
        },
        "typed_rule_flip_by_root": {
            root.root_id: {
                "L2": typed_rule_flip_assay(specs[1]),
                "L3": typed_rule_flip_assay(specs[2]),
            }
        },
    }
    row_path = tmp_path / "development.jsonl"
    row_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    assay_path = row_path.with_suffix(".assays.json")
    assay_path.write_text(json.dumps(assays, sort_keys=True), encoding="utf-8")
    score_path = tmp_path / "score.json"
    assert (
        main(
            [
                "score-a",
                "--input",
                str(row_path),
                "--assays",
                str(assay_path),
                "--output",
                str(score_path),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "EXPERIMENT_A_SCORED"
    assert report["primary"]["independent_roots_n"] == 1
    history_census = report["mechanisms"]["history_swap_aligned_belief_flip"]
    assert history_census["unique_model_visible_signatures"] == 1
    assert all(row["exact_signatures"] == 1 for row in history_census["per_model_seed"].values())
    assert report["primary_claim_supported_under_preregistered_rule"] is None
    assert report["claim_evaluation"] == "not_applicable_development_qualification_only"
    assert score_path.is_file()

    # A formally shaped infrastructure-failure row cannot replace the
    # registered L1 red-probe acquisition trace.  It must be recovered under
    # the same freeze rather than entering the scored denominator as if the
    # discovery policy had run.
    broken_rows = copy.deepcopy(rows)
    broken = broken_rows[0]
    initial_call = broken["reader_calls"][0]
    broken["traces"] = []
    broken["reader_calls"] = [initial_call]
    blocked_reason = "PLANNER:ContractError"
    for level_index, level in enumerate(broken["levels"]):
        level["completed"] = False
        level["outcome"] = blocked_reason if level_index == 0 else f"NOT_REACHED:{blocked_reason}"
        level["actions"] = 0
        level["penalized_normalized_cost"] = level["action_cap"] / level["oracle_actions"]
        level["first_effective_switch"] = None
        level["reader_output_failures"] = (
            int(not initial_call["accepted"]) if level_index == 0 else 0
        )
    broken["completed_all_levels"] = False
    broken["primary_cost_l2_l3"] = (
        sum(broken["levels"][index]["penalized_normalized_cost"] for index in (1, 2)) / 2
    )
    broken_path = tmp_path / "development_missing_l1_probe.jsonl"
    broken_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in broken_rows),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "score-a",
                "--input",
                str(broken_path),
                "--assays",
                str(assay_path),
            ]
        )
        == 2
    )
    assert "L1 lacks the registered informative red-switch" in capsys.readouterr().err

    # A normal L1 followed by an invented deterministic planner stop would
    # otherwise let a truncated L2/L3 row bias the penalized primary metric.
    # Parser/planner infrastructure stops lack a replayable failing transition
    # and must be recovered as missing cells under the same freeze.
    truncated_rows = copy.deepcopy(rows)
    truncated = truncated_rows[0]
    l1_actions = truncated["levels"][0]["actions"]
    truncated["traces"] = truncated["traces"][:l1_actions]
    for level_index, level in enumerate(truncated["levels"][1:], start=1):
        level["completed"] = False
        level["outcome"] = (
            "PLANNER:ContractError" if level_index == 1 else "NOT_REACHED:PLANNER:ContractError"
        )
        level["actions"] = 0
        level["penalized_normalized_cost"] = level["action_cap"] / level["oracle_actions"]
        level["first_effective_switch"] = None
        level["reader_output_failures"] = 0
    truncated["completed_all_levels"] = False
    truncated["primary_cost_l2_l3"] = (
        sum(truncated["levels"][index]["penalized_normalized_cost"] for index in (1, 2)) / 2
    )
    truncated_path = tmp_path / "development_truncated_l2.jsonl"
    truncated_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in truncated_rows),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "score-a",
                "--input",
                str(truncated_path),
                "--assays",
                str(assay_path),
            ]
        )
        == 2
    )
    assert "unverified deterministic parser/planner stop" in capsys.readouterr().err
