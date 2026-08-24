from __future__ import annotations

import copy

import pytest

from switchdoor_stage2_action.config import (
    ContractError,
    canonical_config_path,
    load_config,
    registered_run_order,
    validate_config,
    write_json,
    write_jsonl,
)
from switchdoor_stage2_action.contracts import audit_public_payload
from switchdoor_stage2_action.data import DecisionRecord, build_dataset
from switchdoor_stage2_action.latent_cache import validate_encoder_identity
from switchdoor_stage2_action.materialize import audit_materialized_data, materialize_dataset
from switchdoor_stage2_action.planning import response_flip
from switchdoor_stage2_action.registry import (
    _build_dev_completion,
    build_frozen_registry,
    build_implementation_identity,
    checkpoint_grid_scientific_sha256,
    registry_scientific_sha256,
)


def _smoke_limits(preflight: int = 1) -> dict[str, int]:
    return {"preflight": preflight, "train": 0, "dev": 0, "confirmation": 0}


def test_config_and_confirmation_are_fail_closed() -> None:
    config = load_config()
    validate_config(config)
    with pytest.raises(ContractError, match="confirmation"):
        build_dataset(config)
    bad = copy.deepcopy(config)
    bad["design"]["episode_panel"]["environment_always_uses_gold_rule"] = False
    with pytest.raises(ContractError):
        validate_config(bad)
    undersized = copy.deepcopy(config)
    undersized["design"]["splits"]["confirmation"]["roots"] = 1
    with pytest.raises(ContractError, match="formal root denominator"):
        validate_config(undersized)
    retuned = copy.deepcopy(config)
    retuned["training"]["projector_learning_rate"] = 0.001
    with pytest.raises(ContractError, match="canonical Stage 2 semantic digest"):
        validate_config(retuned)
    order = registered_run_order(config)
    assert len(order) == 21 and len(set(order)) == 21
    assert order == registered_run_order(config)


def test_one_root_has_all_registered_causal_pairs() -> None:
    config = load_config()
    bundle = build_dataset(config, split_limits=_smoke_limits())
    assert bundle.audit["roots"] == 1
    assert len(bundle.decisions) == 16
    panels = {
        panel: [row for row in bundle.decisions if row.panel == panel]
        for panel in config["design"]["decision_panels"]
    }
    assert {panel: len(rows) for panel, rows in panels.items()} == {panel: 4 for panel in panels}
    for panel, rows in panels.items():
        for pair_id in {row.pair_id for row in rows}:
            left, right = sorted(
                (row for row in rows if row.pair_id == pair_id),
                key=lambda row: row.endpoint,
            )
            assert {left.endpoint, right.endpoint} == {"left", "right"}
            if panel in {"mapping_direct", "response_direct", "neutral_specificity"}:
                assert left.default_frame_ids() == right.default_frame_ids()
                assert left.prefix_actions == right.prefix_actions
            if panel == "history_direct":
                assert left.current.world == right.current.world
                assert left.rule == right.rule and left.goal == right.goal
            if panel == "neutral_specificity":
                assert left.target_action == right.target_action
            else:
                assert left.target_action != right.target_action
            audit_public_payload(left.model_input().to_payload())


def test_private_record_reload_recomputes_teacher_and_rejects_tamper() -> None:
    config = load_config()
    record = build_dataset(config, split_limits=_smoke_limits()).decisions[0]
    payload = record.to_private_dict()
    loaded = DecisionRecord.from_private_dict(
        payload, max_actions=config["public_input"]["maximum_actions"]
    )
    assert loaded == record
    payload["optimal_actions"] = ["MOVE_UP"]
    with pytest.raises(ContractError):
        DecisionRecord.from_private_dict(
            payload, max_actions=config["public_input"]["maximum_actions"]
        )


def test_materialized_smoke_reaudits_frames_and_firewall(tmp_path) -> None:
    result = materialize_dataset(
        tmp_path,
        splits=["preflight"],
        split_limits=_smoke_limits(),
    )
    assert result["formal"] is False
    audit = audit_materialized_data(tmp_path, require_formal=False)
    assert audit["status"] == "PASS"
    assert audit["splits"]["preflight"]["decisions"] == 16


def test_encoder_identity_binds_preprocessing_and_pooling() -> None:
    config = load_config()
    identity = {
        key: config["encoder"][key]
        for key in (
            "model_id",
            "revision",
            "checkpoint_sha256",
            "input_size",
            "native_shape",
            "pooled_shape",
            "preprocess",
            "pooling",
            "frozen",
        )
    }
    validate_encoder_identity(identity, config)
    identity["pooling"] = "different pooling"
    with pytest.raises(ContractError, match="encoder identity differs"):
        validate_encoder_identity(identity, config)


def test_frozen_registry_binds_exact_dev_labels_and_stable_grid(tmp_path) -> None:
    config = copy.deepcopy(load_config())
    config["design"]["splits"]["dev"]["roots"] = 1
    prompt_path = canonical_config_path().parent.parent / "prompts" / "action_policy.txt"
    implementation = build_implementation_identity(prompt_path)
    prompt_digest = implementation["prompt"]["sha256"]
    latent_digest = "b" * 64
    bundle = build_dataset(
        config,
        split_limits={"preflight": 0, "train": 0, "dev": 1, "confirmation": 0},
    )
    decision_labels = tmp_path / "dev_decision_labels.jsonl"
    episode_labels = tmp_path / "dev_episode_labels.jsonl"
    write_jsonl(decision_labels, [record.to_private_dict() for record in bundle.decisions])
    write_jsonl(episode_labels, [episode.to_private_dict() for episode in bundle.episodes])
    grid = {recipe: {} for recipe in config["recipes"]}
    checkpoint_digests = {}
    for recipe_index, recipe in enumerate(config["recipes"]):
        for seed_index, seed in enumerate(config["training"]["seeds"]):
            digest = f"{recipe_index * 10 + seed_index + 1:064x}"[-64:]
            checkpoint_digests[(recipe, seed)] = digest
            grid[recipe][str(seed)] = {
                "recipe": recipe,
                "seed": seed,
                "family": config["recipes"][recipe]["family"],
                "final_epoch": config["training"]["epochs"],
                "checkpoint_sha256": digest,
                "training_receipt_sha256": "2" * 64,
                "initial_trainable_state_sha256": "3" * 64,
                "training_records_sha256": "4" * 64,
                "training_latent_manifest_sha256": latent_digest,
            }
    decision_rows = []
    actions = list(config["scientific_sources"]["actions"])
    candidate_scores = {action: float(-index) for index, action in enumerate(actions)}
    predicted_action = actions[0]
    for recipe in config["recipes"]:
        for seed in config["training"]["seeds"]:
            for record in bundle.decisions:
                decision_rows.append(
                    {
                        "protocol_id": config["protocol_id"],
                        "split": "dev",
                        "sample_id": record.sample_id,
                        "root_id": record.root_id,
                        "panel": record.panel,
                        "pair_id": record.pair_id,
                        "recipe": recipe,
                        "seed": seed,
                        "status": "OK",
                        "checkpoint_sha256": checkpoint_digests[(recipe, seed)],
                        "prompt_sha256": prompt_digest,
                        "implementation_identity_sha256": implementation["aggregate_sha256"],
                        "latent_manifest_sha256": latent_digest,
                        "candidate_log_scores": candidate_scores,
                        "predicted_action": predicted_action,
                    }
                )
    episode_rows = []
    for seed in config["training"]["seeds"]:
        for episode in bundle.episodes:
            for condition in config["design"]["episode_panel"]["conditions"]:
                episode_rows.append(
                    {
                        "protocol_id": config["protocol_id"],
                        "split": "dev",
                        "episode_id": episode.episode_id,
                        "root_id": episode.root_id,
                        "recipe": "qwen_full",
                        "seed": seed,
                        "condition": condition,
                        "status": "OK",
                        "checkpoint_sha256": checkpoint_digests[("qwen_full", seed)],
                        "prompt_sha256": prompt_digest,
                        "implementation_identity_sha256": implementation["aggregate_sha256"],
                        "online_encoder_identity_sha256": "c" * 64,
                        "failure_type": None,
                        "actions": [predicted_action],
                        "candidate_score_trace": [
                            {
                                "step": 0,
                                "candidate_log_scores": candidate_scores,
                                "predicted_action": predicted_action,
                            }
                        ],
                        "factual_statuses": ["active"],
                        "trace_world_states": [{}, {}],
                        "observed_frame_png_sha256": ["d" * 64, "e" * 64],
                        "observed_success": False,
                        "supplied_transition_rule": (
                            episode.rule.public_dict()
                            if condition == "correct_rule"
                            else response_flip(episode.rule).public_dict()
                        ),
                        "environment_transition_rule": episode.rule.public_dict(),
                        "environment_uses_gold_rule": True,
                    }
                )
    dev_decisions = tmp_path / "dev_decisions.jsonl"
    dev_episodes = tmp_path / "dev_episodes.jsonl"
    write_jsonl(dev_decisions, decision_rows)
    write_jsonl(dev_episodes, episode_rows)
    dev = _build_dev_completion(
        [dev_decisions],
        [dev_episodes],
        decision_labels_path=decision_labels,
        episode_labels_path=episode_labels,
        config=config,
        grid=grid,
        implementation=implementation,
    )
    registry = {
        "protocol_id": config["protocol_id"],
        "config_sha256": "5" * 64,
        "source_commit": "test-source-commit",
        "implementation_identity": implementation,
        "dev_completion": dev,
        "frozen_at_utc": "2026-08-24T00:00:00+00:00",
        "confirmation_opened_at_utc": None,
        "confirmation_data_sha256": None,
        "checkpoints": grid,
    }
    grid_digest = checkpoint_grid_scientific_sha256(grid)
    registry_digest = registry_scientific_sha256(registry)
    opened = copy.deepcopy(registry)
    opened["confirmation_opened_at_utc"] = "2026-08-24T01:00:00+00:00"
    opened["confirmation_data_sha256"] = "6" * 64
    assert checkpoint_grid_scientific_sha256(opened["checkpoints"]) == grid_digest
    assert registry_scientific_sha256(opened) == registry_digest
    changed = copy.deepcopy(registry)
    changed["checkpoints"]["qwen_full"][str(config["training"]["seeds"][0])][
        "checkpoint_sha256"
    ] = "f" * 64
    assert checkpoint_grid_scientific_sha256(changed["checkpoints"]) != grid_digest
    assert registry_scientific_sha256(changed) != registry_digest

    malformed_decisions = copy.deepcopy(decision_rows)
    malformed_decisions[0].pop("candidate_log_scores")
    malformed_decision_results = tmp_path / "malformed_dev_decisions.jsonl"
    write_jsonl(malformed_decision_results, malformed_decisions)
    with pytest.raises(ContractError, match="invalid candidate-score payload"):
        _build_dev_completion(
            [malformed_decision_results],
            [dev_episodes],
            decision_labels_path=decision_labels,
            episode_labels_path=episode_labels,
            config=config,
            grid=grid,
            implementation=implementation,
        )

    malformed_episodes = copy.deepcopy(episode_rows)
    malformed_episodes[0].pop("candidate_score_trace")
    malformed_episode_results = tmp_path / "malformed_dev_episodes.jsonl"
    write_jsonl(malformed_episode_results, malformed_episodes)
    with pytest.raises(ContractError, match="output schema is malformed"):
        _build_dev_completion(
            [dev_decisions],
            [malformed_episode_results],
            decision_labels_path=decision_labels,
            episode_labels_path=episode_labels,
            config=config,
            grid=grid,
            implementation=implementation,
        )

    empty_ok_episodes = copy.deepcopy(episode_rows)
    empty_ok_episodes[0].update(
        {
            "actions": [],
            "candidate_score_trace": [],
            "factual_statuses": [],
            "trace_world_states": [{}],
            "observed_frame_png_sha256": ["d" * 64],
        }
    )
    empty_ok_episode_results = tmp_path / "empty_ok_dev_episodes.jsonl"
    write_jsonl(empty_ok_episode_results, empty_ok_episodes)
    with pytest.raises(ContractError, match="must contain at least one action"):
        _build_dev_completion(
            [dev_decisions],
            [empty_ok_episode_results],
            decision_labels_path=decision_labels,
            episode_labels_path=episode_labels,
            config=config,
            grid=grid,
            implementation=implementation,
        )

    incomplete_rows = copy.deepcopy(decision_rows)
    incomplete_rows[0]["sample_id"] = "unregistered_sample"
    incomplete_results = tmp_path / "incomplete_dev_decisions.jsonl"
    write_jsonl(incomplete_results, incomplete_rows)
    with pytest.raises(ContractError, match="frozen cell identity"):
        _build_dev_completion(
            [incomplete_results],
            [dev_episodes],
            decision_labels_path=decision_labels,
            episode_labels_path=episode_labels,
            config=config,
            grid=grid,
            implementation=implementation,
        )

    frozen_path = tmp_path / "registry.json"
    write_json(frozen_path, {"already": "frozen"})
    with pytest.raises(ContractError, match="write-once"):
        build_frozen_registry(
            {},
            output_path=frozen_path,
            source_commit="test-source-commit",
            dev_decision_labels=decision_labels,
            dev_episode_labels=episode_labels,
            dev_decision_results=[dev_decisions],
            dev_episode_results=[dev_episodes],
        )
