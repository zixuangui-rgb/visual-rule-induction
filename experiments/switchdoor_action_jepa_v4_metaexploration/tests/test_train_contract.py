from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from collections.abc import Mapping

import numpy as np
import pytest
import torch
from torch import nn

from switchdoor_action_jepa_v4.config import (
    ContractError,
    load_config,
    scientific_config_sha256,
)
from switchdoor_action_jepa_v4.data import generate_root_records
from switchdoor_action_jepa_v4.encoder import (
    FEATURE_RECIPE_ID,
    FrozenSourceBundle,
    LazyFeatureCache,
)
from switchdoor_action_jepa_v4.evaluate import ReferenceTrainingDataProvider
from switchdoor_action_jepa_v4.models import (
    V4_CHECKPOINT_SCHEMA,
    FrozenSourceGuard,
    MetaExplorer,
    metaexplorer_identity,
    parameter_count,
    state_dict_sha256,
)
from switchdoor_action_jepa_v4.train import (
    STAGE_DAGGER,
    STAGE_EVENT_BELIEF,
    BalancedRootBatchSampler,
    FrozenSeedSource,
    _fit_fixed_updates,
    collate_metaexplorer_batch,
    compute_metaexplorer_losses,
    load_metaexplorer_checkpoint,
    train_seed,
    validate_training_data_identity,
    validate_training_storage_receipt,
)


@pytest.fixture(scope="module")
def config():
    return load_config()


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _canonical(value: Mapping) -> str:
    return hashlib.sha256(
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _data_identity(config: Mapping) -> dict:
    manifest = {
        split: {
            "root_manifest_sha256": _sha(f"{split}:records"),
            "root_id_set_sha256": _sha(f"{split}:ids"),
        }
        for split in config["data"]["splits"]
    }
    return {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "data_manifest": manifest,
        "data_manifest_sha256": _canonical(manifest),
        "splits": copy.deepcopy(manifest),
    }


class _MetadataDataset(torch.utils.data.Dataset):
    def __init__(self, metadata: Mapping[str, list]) -> None:
        self.sampling_metadata = dict(metadata)

    def __len__(self) -> int:
        return len(self.sampling_metadata["group_ids"])

    def __getitem__(self, index: int):  # pragma: no cover - sampler-only fixture
        raise AssertionError(index)


def _sampler_metadata(*, dagger: bool) -> dict[str, list]:
    metadata = {
        key: []
        for key in (
            "group_ids",
            "root_ids",
            "strata",
            "target_indices",
            "target_weights",
            "level_indices",
            "trajectory_sources",
        )
    }
    sources = ("bayes_teacher", "random", "nearest", "count_novelty", "try_both")
    for root in range(4096):
        groups = (
            (("student", level) for level in range(1, root % 5 + 2))
            if dagger
            else ((source, level) for source in sources for level in range(1, 6))
        )
        p_green = (0.25, 0.5, 0.75)[root % 3]
        for source, level in groups:
            group = (root, source, level)
            for target in (0, 1):
                metadata["group_ids"].append(group)
                metadata["root_ids"].append(root)
                metadata["strata"].append((root % 4, level % 2))
                metadata["target_indices"].append(target)
                metadata["target_weights"].append(p_green if target == 0 else 1.0 - p_green)
                metadata["level_indices"].append(level)
                metadata["trajectory_sources"].append(source)
    return metadata


def test_registered_root_samplers_cover_static_and_variable_dagger_groups():
    static_metadata = _sampler_metadata(dagger=False)
    static = _MetadataDataset(static_metadata)
    sampler = BalancedRootBatchSampler(
        static,
        root_batch_size=64,
        updates=8192,
        seed=2026081931,
    )
    for batch in sampler:
        assert len(batch) == 128
        assert len({static_metadata["root_ids"][index] for index in batch}) == 64
    receipt = sampler.last_receipt
    assert receipt is not None
    assert receipt["unique_base_roots_exposed"] == 4096
    assert receipt["base_root_exposure_min"] == 128
    assert receipt["base_root_exposure_max"] == 128
    assert receipt["registered_groups"] == 4096 * 25
    assert receipt["zero_exposure_groups"] == 0
    assert receipt["group_exposure_min_including_zero"] == 5
    assert receipt["group_exposure_max"] == 6

    dagger_metadata = _sampler_metadata(dagger=True)
    dagger = _MetadataDataset(dagger_metadata)
    dagger_sampler = BalancedRootBatchSampler(
        dagger,
        root_batch_size=64,
        updates=2048,
        seed=2026081932,
    )
    for batch in dagger_sampler:
        assert len({dagger_metadata["root_ids"][index] for index in batch}) == 64
    dagger_receipt = dagger_sampler.last_receipt
    assert dagger_receipt is not None
    assert dagger_receipt["base_root_exposure_min"] == 32
    assert dagger_receipt["base_root_exposure_max"] == 32
    assert dagger_receipt["available_groups_per_root_min"] == 1
    assert dagger_receipt["available_groups_per_root_max"] == 5


class _TensorDataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        self.rows = []
        self.sampling_metadata = {
            key: []
            for key in (
                "group_ids",
                "root_ids",
                "strata",
                "target_indices",
                "target_weights",
            )
        }
        for root in range(64):
            for target in (0, 1):
                self.rows.append(
                    {
                        "root_id": root,
                        "group_id": root,
                        "stratum": root % 2,
                        "target_index": target,
                        "target_weight": 0.5,
                        "context_p_green": 0.5,
                        "length": 2,
                        "real_event_features": torch.zeros(2, 256),
                        "primitive_actions": torch.tensor([5, 0]),
                        "statuses": torch.tensor([0, 0]),
                        "level_boundaries": torch.tensor([1, 0]),
                        "candidate_features": torch.zeros(2, 2, 8),
                        "event_targets": torch.tensor([-100, 0]),
                        "event_supervision_mask": torch.tensor([False, True]),
                        "belief_targets": torch.tensor([[0.5, 0.5, 0.0]] * 2),
                        "teacher_q": torch.zeros(2, 2),
                        "teacher_optimal_mask": torch.ones(2, 2, dtype=torch.bool),
                        "decision_mask": torch.zeros(2, dtype=torch.bool),
                        "pre_evidence_mask": torch.ones(2, dtype=torch.bool),
                        "candidate_successor_mode": "predicted",
                        "real_event_source": "executed real observations only",
                    }
                )
                self.sampling_metadata["group_ids"].append(root)
                self.sampling_metadata["root_ids"].append(root)
                self.sampling_metadata["strata"].append(root % 2)
                self.sampling_metadata["target_indices"].append(target)
                self.sampling_metadata["target_weights"].append(0.5)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        return self.rows[index]


def test_optimizer_state_is_continuous_and_loss_contract_rejects_twin_mutation(config):
    model = MetaExplorer(config["metaexplorer"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    common = {
        "model": model,
        "optimizer": optimizer,
        "dataset": _TensorDataset(),
        "stage": STAGE_EVENT_BELIEF,
        "updates": 1,
        "root_batch_size": 64,
        "device": torch.device("cpu"),
        "collate_fn": collate_metaexplorer_batch,
        "training_config": config["training"],
        "receipt_interval": 1,
    }
    first = _fit_fixed_updates(
        **common,
        optimizer_update_start=0,
        sampling_seed=1,
    )
    second = _fit_fixed_updates(
        **common,
        optimizer_update_start=1,
        sampling_seed=2,
    )
    assert first["optimizer_state_sha256_after"] == second["optimizer_state_sha256_before"]
    assert second["optimizer_step_min_after"] == 2
    assert second["optimizer_step_max_after"] == 2
    with pytest.raises(ContractError, match="AdamW"):
        _fit_fixed_updates(
            **common,
            optimizer_update_start=0,
            sampling_seed=3,
        )

    batch = collate_metaexplorer_batch([common["dataset"][0], common["dataset"][1]])
    batch["pre_evidence_mask"][1, 1] = False
    with pytest.raises(ContractError, match="identical complete pre-evidence masks"):
        compute_metaexplorer_losses(
            model,
            batch,
            stage=STAGE_EVENT_BELIEF,
            loss_weights=config["training"]["loss_weights"],
            teacher_temperature=1.0,
            optimal_margin=0.1,
        )


def _exposures(values, total: int) -> dict[str, int]:
    quotient, remainder = divmod(total, len(values))
    return {repr(value): quotient + (index < remainder) for index, value in enumerate(values)}


def _sampling_receipt(
    *,
    updates: int,
    seed: int,
    groups: int,
    available: int,
    static_sources: list[str] | None,
) -> dict:
    receipt = {
        "sampling_seed": seed,
        "updates": updates,
        "root_batch_size": 64,
        "rows_per_batch": 128,
        "distinct_base_roots_per_batch": 64,
        "batches_per_complete_root_pass": 64,
        "complete_root_passes": updates // 64,
        "one_level_or_source_group_per_selected_root": True,
        "target_twins_kept_together": True,
        "replacement_within_per_root_group_cycle": False,
        "unique_base_roots_exposed": 4096,
        "base_root_exposure_min": updates // 64,
        "base_root_exposure_max": updates // 64,
        "available_groups_per_root_min": available,
        "available_groups_per_root_max": available,
        "registered_groups": groups,
        "unique_groups_exposed": groups,
        "zero_exposure_groups": 0,
        "group_exposure_min_including_zero": 5 if static_sources else 1,
        "group_exposure_max": 6 if static_sources else 32,
        "stratum_root_exposures": {"only": updates * 64},
        "context_prior_weighted_target_exposures": {
            "green": updates * 32.0,
            "blue": updates * 32.0,
        },
        "target_weighting": "green=p_green(context), blue=1-p_green(context)",
    }
    if static_sources:
        receipt["trajectory_sources_group_exposures"] = _exposures(static_sources, updates * 64)
        receipt["level_indices_group_exposures"] = _exposures(list(range(1, 6)), updates * 64)
    return receipt


def _dagger_storage(round_index: int, student_state: str) -> dict:
    rows = [
        ("trajectory", f"/artifact/round-{round_index}.pt", _sha(f"shard-{round_index}")),
        (
            "frozen_scores",
            f"/artifact/round-{round_index}-scores.jsonl.gz",
            _sha(f"score-{round_index}"),
        ),
    ]
    return {
        "backend": "content-digested torch symbolic shards",
        "shard_count": 1,
        "artifact_index_sha256": hashlib.sha256(
            json.dumps(rows, separators=(",", ":")).encode()
        ).hexdigest(),
        "rows": 8192,
        "student_state_sha256": student_state,
        "shard_size_roots": 4096,
        "in_memory_event_roots_upper_bound": 4096,
        "artifacts": [
            {"kind": kind, "path": path, "sha256": digest} for kind, path, digest in rows
        ],
        "audit_payload": [
            "raw_events_with_teacher_posterior_q_optimal",
            "student_event_and_belief_logits",
            "selector_q_and_selected_intent",
            "executed_action_trace_and_frozen_score_key",
        ],
        "frozen_score_artifact": {"path": rows[1][1], "sha256": rows[1][2]},
    }


def _source_identity(config: Mapping, seed: int, source_hashes: Mapping[str, str]) -> dict:
    binding = config["source_bindings"]["v3_3"]
    source_seed = int(binding["v4_seed_to_source_seed"][str(seed)])
    qualification = binding["qualification_report"]
    return {
        "checkpoint_schema": binding["required_checkpoint_schema"],
        "protocol_id": binding["source_protocol_id"],
        "seed": source_seed,
        "scientific_config_sha256": binding["source_scientific_config_sha256"],
        "state_sha256": dict(source_hashes),
        "controller_identity": {"controller_id": "cycle_aware"},
        "residual_scale": 1.0,
        "qualification_report": {
            "status": qualification["required_status"],
            "qualified": qualification["required_qualified"],
            "all_gates_recomputed_from_raw_metrics": True,
        },
        "encoder_identity": {"checkpoint_sha256": _sha("encoder")},
        "feature_recipe": FEATURE_RECIPE_ID,
        "checkpoint_file_sha256": _sha("source-checkpoint"),
    }


def _feature_receipt(source_identity: Mapping) -> dict:
    encoder = source_identity["encoder_identity"]
    encoder_hash = _canonical(encoder)
    hashes = source_identity["state_sha256"]
    return {
        "source_seed": source_identity["seed"],
        "t7_state_sha256": hashes["t7_reader"],
        "encoder_identity": dict(encoder),
        "encoder_identity_sha256": encoder_hash,
        "feature_recipe": FEATURE_RECIPE_ID,
        "feature_shape": [256],
        "cache_dtype": "float32",
        "visited_unique_frames": 1,
        "visited_frame_set_sha256": _sha("frames"),
        "visited_content_set_sha256": _sha("content"),
        "candidate_value_identity": {
            "encoder_identity_sha256": encoder_hash,
            "predictor_state_sha256": hashes["predictor"],
            "dual_value_state_sha256": hashes["dual_value"],
            "residual_scale": 1.0,
            "recipe": "five-action-dual-target-values-v1",
        },
        "visited_candidate_values": 1,
        "visited_candidate_content_set_sha256": _sha("candidate-content"),
        "cache_stats": {"created_features": 1},
        "lazy_content_addressed": True,
        "eager_png_storage": False,
    }


def _storage_receipt(seed: int, artifact_count: int = 16) -> dict:
    return {
        "backend": "bounded deterministic static replay plus content-digested DAgger shards",
        "training_seed": seed,
        "artifact_count": artifact_count,
        "artifact_index_sha256": _sha(f"storage-{artifact_count}"),
        "static_trajectory_count": 4096 * 5 * 2,
        "dagger_trajectory_count": 4096 * 2 * 8,
        "tensorized_trajectory_count": 0,
        "bounded_memory": True,
        "static_event_lru_limit": 4,
        "dagger_shard_lru_limit": 2,
    }


def _checkpoint(config: Mapping) -> tuple[dict, dict, dict]:
    seed = int(config["training"]["seeds"][0])
    required = config["source_bindings"]["v3_3"]["required_frozen_state_hashes"]
    source_hashes = {name: _sha(f"source:{name}") for name in required}
    source_identity = _source_identity(config, seed, source_hashes)
    source_seed = int(source_identity["seed"])
    model = MetaExplorer(config["metaexplorer"])
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    final_hash = state_dict_sha256(state)
    model_hashes = [_sha(f"model-{index}") for index in range(11)]
    model_hashes[-1] = final_hash
    optimizer_hashes = [_sha(f"optimizer-{index}") for index in range(11)]
    static_sources = list(config["training"]["stages"][STAGE_EVENT_BELIEF]["trajectory_sources"])
    collections = []
    for round_index in range(1, 9):
        storage = _dagger_storage(round_index, model_hashes[round_index + 1])
        zero = {str(level): 0 for level in range(1, 6)}
        collections.append(
            {
                "round": round_index,
                "complete_rollouts": True,
                "root_count": 4096,
                "target_twins_per_root": 2,
                "levels_per_rollout": 5,
                "level_progression": config["training"]["stages"][STAGE_DAGGER][
                    "level_progression"
                ],
                "unreached_levels_materialized": False,
                "teacher_queried_on_every_student_state": True,
                "teacher_q_semantics": "negative_expected_remaining_real_primitive_actions",
                "teacher_direction": "argmax",
                "candidate_successor_mode": "predicted",
                "real_event_source": "executed real observations only",
                "test_time_parameter_updates": False,
                "dataset_rows": 8192,
                "sampling_groups": 4096,
                "paired_groups_by_level": {**zero, "1": 4096},
                "joint_successes_by_level": zero,
                "joint_failures_by_level": {**zero, "1": 4096},
                "roots_by_reached_prefix_length": {**zero, "1": 4096},
                "all_roots_have_paired_l1": True,
                "all_reached_levels_are_contiguous_prefixes": True,
                "storage_receipt": storage,
                "storage_contract": storage,
            }
        )

    def stage(
        index: int,
        name: str,
        updates: int,
        start: int,
        groups: int,
        sampling: dict,
        round_index: int | None,
    ) -> dict:
        result = {
            "stage": name,
            "optimizer_updates": updates,
            "optimizer_update_start": start,
            "optimizer_update_end": start + updates,
            "optimizer_state_continued_from_previous_stage": start > 0,
            "optimizer_state_sha256_before": optimizer_hashes[index],
            "optimizer_state_sha256_after": optimizer_hashes[index + 1],
            "optimizer_initialized_parameter_tensor_count_before": 0 if start == 0 else 10,
            "optimizer_initialized_parameter_tensor_count_after": 10,
            "optimizer_parameter_tensor_count": 10,
            "optimizer_trainable_scalar_count": parameter_count(model),
            "optimizer_step_min_before": None if start == 0 else start,
            "optimizer_step_max_before": None if start == 0 else start,
            "optimizer_step_min_after": start + updates,
            "optimizer_step_max_after": start + updates,
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "learning_rate_schedule": "constant",
            "warmup_updates": 0,
            "candidate_successor_mode": "predicted",
            "real_event_source": "executed real observations only",
            "checkpoint_selected_from_stage": False,
            "model_state_sha256_before": model_hashes[index],
            "model_state_sha256_after": model_hashes[index + 1],
            "dataset": {
                "rows": groups * 2,
                "unique_base_roots": 4096,
                "unique_root_level_or_source_groups": groups,
            },
            "sampling": sampling,
            "trace": [{"update": updates, "window_updates": updates, "mean": {"total": 1.0}}],
        }
        if round_index is None:
            result["registered_static_coverage"] = {
                "base_roots": 4096,
                "trajectory_sources": static_sources,
                "levels_per_root": 5,
                "root_source_level_groups": groups,
                "target_twins_per_group": 2,
                "dataset_rows": groups * 2,
                "complete_registered_grid": True,
            }
        else:
            result.update(dagger_round=round_index, aggregate_rounds=round_index)
        return result

    static_groups = 4096 * 25
    stages = [
        stage(
            0,
            STAGE_EVENT_BELIEF,
            8192,
            0,
            static_groups,
            _sampling_receipt(
                updates=8192,
                seed=seed + 101,
                groups=static_groups,
                available=25,
                static_sources=static_sources,
            ),
            None,
        ),
        stage(
            1,
            "teacher_imitation",
            8192,
            8192,
            static_groups,
            _sampling_receipt(
                updates=8192,
                seed=seed + 201,
                groups=static_groups,
                available=25,
                static_sources=static_sources,
            ),
            None,
        ),
    ]
    for round_index in range(1, 9):
        groups = 4096 * round_index
        stages.append(
            stage(
                round_index + 1,
                STAGE_DAGGER,
                2048,
                16384 + (round_index - 1) * 2048,
                groups,
                _sampling_receipt(
                    updates=2048,
                    seed=seed + 300 + round_index,
                    groups=groups,
                    available=round_index,
                    static_sources=None,
                ),
                round_index,
            )
        )
    full_data_identity = _data_identity(config)
    bound_data_identity = validate_training_data_identity(full_data_identity, config=config)
    feature_receipt = _feature_receipt(source_identity)
    storage_receipt = _storage_receipt(seed)
    training_receipt = {
        "seed": seed,
        "source_seed": source_seed,
        "optimizer": "AdamW",
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "learning_rate_schedule": "constant",
        "warmup_updates": 0,
        "optimizer_state_continuous_across_all_stages_and_dagger_rounds": True,
        "candidate_successor_mode": "predicted",
        "real_event_source": "executed real observations only",
        "teacher_q_semantics": "negative_expected_remaining_real_primitive_actions",
        "student_intent_q_semantics": "larger_is_better_preference_logits",
        "absolute_expected_action_calibration_claimed": False,
        "checkpoint_selection": "fixed final registered update only",
        "ppo_or_policy_gradient": False,
        "test_time_parameter_updates": False,
        "data_loader_workers": 0,
        "process_safe_worker_receipts": True,
        "total_optimizer_updates": 32768,
        "fixed_final_update": 32768,
        "initial_metaexplorer_state_sha256": model_hashes[0],
        "final_metaexplorer_state_sha256": final_hash,
        "parameters_changed_from_initialization": True,
        "initial_optimizer_state_sha256": optimizer_hashes[0],
        "final_optimizer_state_sha256": optimizer_hashes[-1],
        "trainable_parameter_count": parameter_count(model),
        "trainable_parameter_tensor_count": 10,
        "frozen_source_state_sha256_before": source_hashes,
        "frozen_source_state_sha256_after": source_hashes,
        "data_identity_sha256": _canonical(bound_data_identity),
        "feature_cache_receipt_sha256": _canonical(feature_receipt),
        "storage_receipt_sha256": _canonical(storage_receipt),
        "dagger_collections": collections,
        "stages": stages,
    }
    payload = {
        "checkpoint_schema": V4_CHECKPOINT_SCHEMA,
        "protocol_id": config["protocol_id"],
        "seed": seed,
        "scientific_config_sha256": scientific_config_sha256(config),
        "model_config": config["metaexplorer"],
        "training_config": config["training"],
        "checkpoint_selection": config["training"]["checkpoint_selection"],
        "test_time_parameter_updates": False,
        "data_identity": bound_data_identity,
        "source_seed": source_seed,
        "source_identity": source_identity,
        "frozen_source_state_sha256_before": source_hashes,
        "frozen_source_state_sha256_after": source_hashes,
        "model_identity": metaexplorer_identity(model),
        "metaexplorer_state_sha256": final_hash,
        "metaexplorer": state,
        "training_feature_cache_receipt": feature_receipt,
        "training_storage_receipt": storage_receipt,
        "training_receipt_sha256": _canonical(training_receipt),
        "training_receipt": training_receipt,
    }
    return payload, full_data_identity, source_identity


def test_checkpoint_loader_rejects_data_optimizer_and_storage_mutations(config):
    payload, data_identity, source_identity = _checkpoint(config)
    model = load_metaexplorer_checkpoint(
        payload,
        config=config,
        seed=int(config["training"]["seeds"][0]),
        source_identity=source_identity,
        data_identity=data_identity,
        device=torch.device("cpu"),
    )
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.parameters())

    optimizer_mutation = copy.deepcopy(payload)
    optimizer_mutation["training_receipt"]["stages"][2]["optimizer_step_min_before"] = 0
    optimizer_mutation["training_receipt_sha256"] = _canonical(
        optimizer_mutation["training_receipt"]
    )
    with pytest.raises(ContractError):
        load_metaexplorer_checkpoint(
            optimizer_mutation,
            config=config,
            seed=int(config["training"]["seeds"][0]),
            source_identity=source_identity,
            data_identity=data_identity,
            device=torch.device("cpu"),
        )

    storage_mutation = copy.deepcopy(payload)
    storage_mutation["training_storage_receipt"]["artifact_count"] = 15
    storage_mutation["training_receipt"]["storage_receipt_sha256"] = _canonical(
        storage_mutation["training_storage_receipt"]
    )
    storage_mutation["training_receipt_sha256"] = _canonical(storage_mutation["training_receipt"])
    with pytest.raises(ContractError):
        load_metaexplorer_checkpoint(
            storage_mutation,
            config=config,
            seed=int(config["training"]["seeds"][0]),
            source_identity=source_identity,
            data_identity=data_identity,
            device=torch.device("cpu"),
        )

    changed_data = copy.deepcopy(data_identity)
    changed_data["data_manifest"]["train"]["root_manifest_sha256"] = _sha("changed")
    changed_data["splits"]["train"]["root_manifest_sha256"] = _sha("changed")
    changed_data["data_manifest_sha256"] = _canonical(changed_data["data_manifest"])
    with pytest.raises(ContractError):
        load_metaexplorer_checkpoint(
            payload,
            config=config,
            seed=int(config["training"]["seeds"][0]),
            source_identity=source_identity,
            data_identity=changed_data,
            device=torch.device("cpu"),
        )


def test_storage_and_worker_receipts_fail_closed(config):
    seed = int(config["training"]["seeds"][0])
    validate_training_storage_receipt(_storage_receipt(seed), training_seed=seed)
    for key, value in (
        ("static_trajectory_count", 40959),
        ("dagger_trajectory_count", 65535),
        ("tensorized_trajectory_count", 1),
    ):
        receipt = _storage_receipt(seed)
        receipt[key] = value
        with pytest.raises(ContractError):
            validate_training_storage_receipt(receipt, training_seed=seed)

    class UnsafeProvider:
        pass

    with pytest.raises(ContractError, match="process-safe"):
        train_seed(
            config=config,
            seed=seed,
            data_provider=UnsafeProvider(),  # type: ignore[arg-type]
            data_identity=_data_identity(config),
            frozen_source=FrozenSeedSource({}, {}),
            device=torch.device("cpu"),
            data_loader_workers=1,
        )


class _Predictor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))

    def predict_next(self, latent, action, residual_scale):
        return latent.detach() + self.scale * 0


class _T7(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def encode_frame(self, tokens):
        return tokens.mean(1)[:, :128] * self.scale


class _Dual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, latent):
        return self.bias[None].expand(latent.shape[0], -1) + latent.mean((1, 2))[:, None] * 0


class _History(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.value = nn.Parameter(torch.zeros(()))


def _provider_source(source_seed: int) -> FrozenSourceBundle:
    modules = {
        "predictor": _Predictor(),
        "t7_reader": _T7(),
        "dual_value": _Dual(),
        "history_belief_head": _History(),
    }
    guard = FrozenSourceGuard.capture(modules)
    encoder_identity = {
        "factory": "smoke",
        "checkpoint_sha256": _sha("smoke-encoder"),
        "pool_grid": [7, 7],
    }
    return FrozenSourceBundle(
        seed=source_seed,
        predictor=modules["predictor"],
        t7_reader=modules["t7_reader"],
        dual_value=modules["dual_value"],
        history_belief_head=modules["history_belief_head"],
        residual_scale=1.0,
        guard=guard,
        identity={
            "state_sha256": {
                name: state_dict_sha256(module.state_dict()) for name, module in modules.items()
            },
            "checkpoint_file_sha256": _sha(f"source-{source_seed}"),
            "encoder_identity": encoder_identity,
            "feature_recipe": FEATURE_RECIPE_ID,
            "residual_scale": 1.0,
        },
        encoder_identity=encoder_identity,
    )


def test_tiny_real_lazy_provider_static_and_paired_dagger_backward(config):
    roots = generate_root_records(
        config,
        split="confirmation",
        used_orbits=set(),
        prior_legacy_orbits=set(),
        limit=1,
    )
    training_seeds = list(map(int, config["training"]["seeds"]))
    source_grid = {
        seed: _provider_source(2026081400 + index) for index, seed in enumerate(training_seeds)
    }

    def encode(paths):
        return np.ones((len(paths), 49, 768), dtype=np.float32)

    with tempfile.TemporaryDirectory() as temporary:
        cache_grid = {
            seed: LazyFeatureCache(
                base=temporary,
                encoder=encode,
                source=source_grid[seed],
                resolution=448,
                device="cpu",
            )
            for seed in training_seeds
        }
        provider = ReferenceTrainingDataProvider(
            config=config,
            roots=roots,
            source_grid=source_grid,
            cache_grid=cache_grid,
        )
        seed = training_seeds[0]
        static = provider.static_dataset(STAGE_EVENT_BELIEF, seed)
        static_batch = collate_metaexplorer_batch([static[0], static[1]])
        model = MetaExplorer(config["metaexplorer"])
        loss, _, _ = compute_metaexplorer_losses(
            model,
            static_batch,
            stage=STAGE_EVENT_BELIEF,
            loss_weights=config["training"]["loss_weights"],
            teacher_temperature=1.0,
            optimal_margin=0.1,
        )
        loss.backward()
        assert torch.isfinite(loss)

        model.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            dagger, collection = provider.collect_dagger(model, seed, 1, torch.device("cpu"))
        assert len(dagger) >= 2
        assert collection["storage_receipt"]["rows"] == len(dagger)
        dagger_batch = collate_metaexplorer_batch([dagger[0], dagger[1]])
        model.train()
        dagger_loss, _, _ = compute_metaexplorer_losses(
            model,
            dagger_batch,
            stage=STAGE_DAGGER,
            loss_weights=config["training"]["loss_weights"],
            teacher_temperature=1.0,
            optimal_margin=0.1,
        )
        dagger_loss.backward()
        assert torch.isfinite(dagger_loss)
        cache_receipt = provider.final_cache_receipts()[seed]
        storage_receipt = provider.storage_receipt(seed)
        assert cache_receipt["visited_unique_frames"] > 0
        assert cache_receipt["visited_candidate_values"] > 0
        assert storage_receipt["static_trajectory_count"] >= 2
        assert storage_receipt["dagger_trajectory_count"] == 2
        assert storage_receipt["tensorized_trajectory_count"] == 0
