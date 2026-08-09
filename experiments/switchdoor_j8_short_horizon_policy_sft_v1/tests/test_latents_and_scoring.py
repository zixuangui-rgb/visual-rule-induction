from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from visual_rule_baseline.renderer import render_png

from j8_policy import CANONICAL_ACTIONS, ContractError
from j8_policy.common import sha256_bytes
from j8_policy.data import RENDERER, RESOLUTION, prepare_training_records
from j8_policy.datasets import (
    NpyLatentStore,
    PolicyExampleFactory,
    load_registered_decision_records,
)
from j8_policy.domain import parse_action, parse_spec, rule_from_id
from j8_policy.latents import audit_latent_cache
from j8_policy.planning import TaskSpec, initial_task_state, task_step, task_success
from j8_policy.scoring import (
    _episode_index,
    _score_episode,
    score_closed_loop,
    score_fixed_decisions,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PACKAGE_ROOT / "config" / "experiment.json"
ATTESTATION = PACKAGE_ROOT / "config" / "encoder_attestation.example.json"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_latent_cache_is_content_bound_and_consumable(
    mini_data: Path, mini_latents: Path
) -> None:
    report = audit_latent_cache(mini_data, mini_latents, ATTESTATION, config_path=CONFIG)
    assert report["valid"] is True
    store = NpyLatentStore(mini_latents)
    first = _read_jsonl(mini_latents)[0]["frame_id"]
    value = store.load(first)
    assert value.shape == (49, 768)
    assert np.isfinite(value).all()


def test_fixed_decision_scoring_recomputes_argmax_and_fixed_grid(
    mini_data: Path,
) -> None:
    labels = _read_jsonl(mini_data / "private" / "preflight.jsonl")
    rows = []
    for condition in ("predicted_branches", "current_repeat"):
        for label in labels:
            gold = label["gold_action"]
            rows.append(
                {
                    "sample_id": label["sample_id"],
                    "condition": condition,
                    "training_seed": 7,
                    "predicted_action": gold,
                    "candidate_mean_log_likelihood": {
                        action: float(action == gold) for action in CANONICAL_ACTIONS
                    },
                }
            )
    report = score_fixed_decisions(
        mini_data,
        "preflight",
        rows,
        expected_conditions=("predicted_branches", "current_repeat"),
        expected_seeds=(7,),
        bootstrap_resamples=100,
    )
    assert (
        report["conditions"]["predicted_branches"][
            "root_macro_fixed_decision_next_action_exact"
        ]
        == 1.0
    )

    bad = [dict(row) for row in rows]
    bad[0] = dict(bad[0], predicted_action="MOVE_UP")
    if rows[0]["predicted_action"] == "MOVE_UP":
        bad[0]["predicted_action"] = "MOVE_DOWN"
    with pytest.raises(ContractError, match="argmax"):
        score_fixed_decisions(
            mini_data,
            "preflight",
            bad,
            expected_conditions=("predicted_branches", "current_repeat"),
            expected_seeds=(7,),
            bootstrap_resamples=10,
        )


def test_fixed_decision_scoring_rejects_missing_row(mini_data: Path) -> None:
    labels = _read_jsonl(mini_data / "private" / "preflight.jsonl")
    rows = []
    for label in labels:
        gold = label["gold_action"]
        rows.append(
            {
                "sample_id": label["sample_id"],
                "condition": "predicted_branches",
                "training_seed": 1,
                "predicted_action": gold,
                "candidate_mean_log_likelihood": {
                    action: float(action == gold) for action in CANONICAL_ACTIONS
                },
            }
        )
    with pytest.raises(ContractError, match="grid"):
        score_fixed_decisions(
            mini_data,
            "preflight",
            rows[:-1],
            expected_conditions=("predicted_branches",),
            expected_seeds=(1,),
            bootstrap_resamples=10,
        )


def test_closed_loop_scorer_replays_gold_actions(mini_data: Path) -> None:
    episodes = []
    for root in _read_jsonl(mini_data / "roots" / "preflight.jsonl"):
        for role_payload in root["roles"].values():
            for rule_payload in role_payload["rules"].values():
                for condition in ("predicted_branches", "current_repeat"):
                    episodes.append(
                        {
                            "task_id": rule_payload["task_id"],
                            "root_id": root["root_id"],
                            "condition": condition,
                            "training_seed": 9,
                            "actions": rule_payload["gold_plan"],
                            "action_cap": rule_payload["gold_shortest_actions"] + 8,
                        }
                    )
    report = score_closed_loop(
        mini_data,
        "preflight",
        episodes,
        expected_conditions=("predicted_branches", "current_repeat"),
        expected_seeds=(9,),
        bootstrap_resamples=100,
    )
    assert (
        report["conditions"]["predicted_branches"]["root_macro_closed_loop_task_success"] == 1.0
    )


def test_formal_closed_loop_rejects_truncation_and_wrong_observation(
    mini_data: Path,
) -> None:
    roots = _read_jsonl(mini_data / "roots" / "preflight.jsonl")
    root = roots[0]
    _, role_payload = next(iter(root["roles"].items()))
    rule_id, rule_payload = next(iter(role_payload["rules"].items()))
    task_id = rule_payload["task_id"]
    task_row = _episode_index(mini_data, "preflight")[task_id]
    spec = parse_spec(task_row["world_spec"])
    task = TaskSpec.from_mapping(task_row["task_spec"])
    rule = rule_from_id(rule_id)
    state = initial_task_state(task)
    _, initial_png = render_png(spec, state.world, renderer=RENDERER, resolution=RESOLUTION)
    cap = int(task_row["gold_shortest_actions"]) + 8
    truncated = {
        "actions": [],
        "trace": [],
        "action_cap": cap,
        "initial_query_png_sha256": sha256_bytes(initial_png),
        "terminated": False,
        "success": False,
    }
    with pytest.raises(ContractError, match="truncated"):
        _score_episode(truncated, task_row, require_trace=True)

    actions = list(rule_payload["gold_plan"])
    trace = []
    for index, action_name in enumerate(actions):
        action = parse_action(action_name)
        state = task_step(spec, state, action, rule, task)
        _, png = render_png(spec, state.world, renderer=RENDERER, resolution=RESOLUTION)
        scores = {candidate: float(candidate == action_name) for candidate in CANONICAL_ACTIONS}
        trace.append(
            {
                "step": index,
                "action": action_name,
                "candidate_mean_log_likelihood": scores,
                "query_png_sha256": sha256_bytes(png),
                "terminated": state.world.terminated,
                "success": task_success(state, task),
            }
        )
    complete = {
        "actions": actions,
        "trace": trace,
        "action_cap": cap,
        "initial_query_png_sha256": sha256_bytes(initial_png),
        "terminated": state.world.terminated,
        "success": task_success(state, task),
    }
    assert _score_episode(complete, task_row, require_trace=True)["objective_success"] is True
    attacked = {**complete, "trace": [dict(value) for value in trace]}
    attacked["trace"][0]["query_png_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="observation differs"):
        _score_episode(attacked, task_row, require_trace=True)


def test_training_record_and_latent_manifest_cover_same_frames(
    mini_data: Path, mini_latents: Path, tmp_path: Path
) -> None:
    records_path = tmp_path / "records.jsonl"
    prepare_training_records(mini_data, records_path, splits=["preflight"])
    records = _read_jsonl(records_path)
    manifest_ids = {row["frame_id"] for row in _read_jsonl(mini_latents)}
    used = {
        frame_id
        for row in records
        for frame_id in (*row["support_frame_ids"], *row["query_frame_ids"])
    }
    assert used <= manifest_ids


def test_current_repeat_repeats_exact_current_latent(
    mini_data: Path, mini_latents: Path, tmp_path: Path
) -> None:
    records_path = tmp_path / "records.jsonl"
    prepare_training_records(mini_data, records_path, splits=["preflight"])
    record = load_registered_decision_records(
        records_path,
        split="preflight",
        expected_roots=1,
        decisions_per_root=16,
    )[0]
    factory = PolicyExampleFactory(
        arm="current_repeat",
        latent_store=NpyLatentStore(mini_latents),
        system_prompt="Choose one action.",
    )
    sample = factory.build(record)
    current = sample.query_frames[-1]
    for action in CANONICAL_ACTIONS:
        assert np.array_equal(sample.branch_frames[action], current)
