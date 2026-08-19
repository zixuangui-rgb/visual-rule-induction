from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from switchdoor_r1.adapter import EXPECTED_ADAPTER_PARAMETERS, AdapterContractError, build_adapter
from switchdoor_r1.contracts import canonical_json_bytes, sha256_bytes
from switchdoor_r1.losses import LossContractError, R1LossTerms
from switchdoor_r1.schedules import UpdateBatch, build_training_plan
from switchdoor_r1.sources import R1_PROTOCOL_ID, state_dict_sha256
from switchdoor_r1.training import (
    ALGORITHMIC_TRAINING_FAILURE,
    CLIP_GRAD_NORM,
    FAILURE_CONDITIONED_PREDICTION_NONFINITE,
    FAILURE_GRADIENT_NORM_NONFINITE,
    FAILURE_GRADIENTS_MISSING_OR_NONFINITE,
    FAILURE_LOSS_NONFINITE,
    FAILURE_PARAMETERS_NONFINITE,
    LEARNING_RATE,
    OPTIMIZER_UPDATES,
    SCHEDULER,
    WEIGHT_DECAY,
    TrainingContractError,
    collect_training_collection,
    freeze_training_collection,
    load_adapter_checkpoint,
    load_freeze_registry,
    predict_checkpoint_rows,
    save_adapter_checkpoint,
    train_job,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _factory_identity(body: dict[str, Any]) -> dict[str, Any]:
    return {**body, "identity_sha256": sha256_bytes(canonical_json_bytes(body))}


def _feature_receipt(*, mutation: bool = False) -> dict[str, Any]:
    source_grid: dict[str, Any] = {"predictors": {}, "probes": {}}
    for seed in (2026073101, 2026073102, 2026073103):
        source_grid["predictors"][str(seed)] = {
            "source_type": "j2f_predictor",
            "seed": seed,
            "checkpoint_sha256": _sha(f"predictor-checkpoint-{seed}"),
            "state_sha256": _sha(f"predictor-state-{seed}"),
            "parameter_count": 1,
            "metadata": {},
        }
    for seed in (2026072901, 2026072902, 2026072903):
        source_grid["probes"][str(seed)] = {
            "source_type": "j3_probe_head",
            "seed": seed,
            "checkpoint_sha256": _sha(f"probe-checkpoint-{seed}"),
            "state_sha256": _sha(f"probe-state-{seed}"),
            "parameter_count": 1,
            "metadata": {},
        }
    suffix = "mutated" if mutation else "registered"
    return {
        "schema_version": 1,
        "protocol_id": R1_PROTOCOL_ID,
        "scientific_config_sha256": _sha("config"),
        "split": "train",
        "roots": 4096,
        "symbolic_rows": 4096 * 32,
        "feature_rows": 4096 * 32 * 3,
        "renderer_identity": _factory_identity({"factory_identity": "renderer"}),
        "encoder_identity": _factory_identity({"factory_identity": "encoder"}),
        "source_identities": source_grid,
        "root_manifest_sha256": _sha("roots"),
        "context_manifest_sha256": _sha("contexts"),
        "frame_manifest_sha256": _sha("frames"),
        "feature_manifest_path": "data/features/train.jsonl",
        "feature_manifest_sha256": _sha(f"features-{suffix}"),
        "receipt_sha256": _sha(f"feature-receipt-{suffix}"),
    }


def _checkpoint_receipt(
    run: Any,
    adapter: Any,
    feature_receipt: dict[str, Any],
    *,
    status: str = "complete",
    completed_updates: int = OPTIMIZER_UPDATES,
    failure_reason: str | None = None,
) -> dict[str, Any]:
    adapter_sha = state_dict_sha256(adapter)
    source_identities = {
        "predictor": {
            "source_type": "j2f_predictor",
            "seed": run.lineage_seed,
        },
        "source_files": {"training.py": _sha("training-source")},
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": R1_PROTOCOL_ID,
        "scientific_config_sha256": _sha("config"),
        "status": status,
        "run": asdict(run),
        "fixed_final": status == "complete",
        "completed_updates": completed_updates,
        "optimizer": {
            "updates": OPTIMIZER_UPDATES,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "clip_grad_norm": CLIP_GRAD_NORM,
            "scheduler": SCHEDULER,
        },
        "adapter": {
            "parameter_count": EXPECTED_ADAPTER_PARAMETERS,
            "initial_state_sha256": adapter_sha,
            "final_state_sha256": adapter_sha,
        },
        "schedule": {"sha256": _sha(f"schedule-{run.adapter_seed}")},
        "shuffled_rule_schedule": {
            "sha256": _sha("shuffled-schedule"),
            "artifact_file_sha256": _sha("shuffled-file"),
        },
        "source_identities": source_identities,
        "train_feature_cache_receipt": feature_receipt,
        "loss_curve": [{"update": index + 1} for index in range(completed_updates)],
    }
    if status == ALGORITHMIC_TRAINING_FAILURE:
        receipt["failure_reason"] = failure_reason
        receipt["failure_update"] = completed_updates + 1
    return receipt


def test_collection_rejects_one_checkpoint_with_another_train_feature_identity(
    tmp_path: Path,
) -> None:
    paths: list[Path] = []
    plan = build_training_plan()
    for index, run in enumerate(plan):
        adapter = build_adapter(run.adapter_seed)
        feature_receipt = _feature_receipt(mutation=index == len(plan) - 1)
        receipt = _checkpoint_receipt(run, adapter, feature_receipt)
        path = tmp_path / f"{run.run_id}.pt"
        save_adapter_checkpoint(
            path,
            adapter=adapter,
            receipt=receipt,
            source_identities=receipt["source_identities"],
        )
        paths.append(path)

    with pytest.raises(TrainingContractError, match="multiple train FeatureStore receipts"):
        collect_training_collection(paths)


def test_collection_accepts_registered_algorithmic_failure_on_fixed_denominator(
    tmp_path: Path,
) -> None:
    paths: list[Path] = []
    plan = build_training_plan()
    failed_run = plan[-1]
    for run in plan:
        adapter = build_adapter(run.adapter_seed)
        if run == failed_run:
            receipt = _checkpoint_receipt(
                run,
                adapter,
                _feature_receipt(),
                status=ALGORITHMIC_TRAINING_FAILURE,
                completed_updates=0,
                failure_reason=FAILURE_GRADIENTS_MISSING_OR_NONFINITE,
            )
        else:
            receipt = _checkpoint_receipt(run, adapter, _feature_receipt())
        path = tmp_path / f"{run.run_id}.pt"
        save_adapter_checkpoint(
            path,
            adapter=adapter,
            receipt=receipt,
            source_identities=receipt["source_identities"],
        )
        paths.append(path)

    registry_path = tmp_path / "registry.json"
    collection, _ = freeze_training_collection(paths, registry_path)
    loaded_registry = load_freeze_registry(registry_path)

    assert collection["checkpoint_count"] == 45
    assert collection["entries"][failed_run.run_id]["status"] == ALGORITHMIC_TRAINING_FAILURE
    assert collection["entries"][failed_run.run_id]["fixed_final"] is False
    assert collection["entries"][failed_run.run_id]["completed_updates"] == 0
    assert loaded_registry == collection

    mutated = json.loads(registry_path.read_text(encoding="utf-8"))
    mutated["entries"][failed_run.run_id]["failure_reason"] = "ordinary_environment_error"
    mutated_path = tmp_path / "mutated-registry.json"
    mutated_path.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(TrainingContractError, match="entry outcome differs"):
        load_freeze_registry(mutated_path, verify_checkpoint_files=False)


def test_failure_checkpoint_rejects_mutated_failure_progress(tmp_path: Path) -> None:
    run = build_training_plan()[0]
    adapter = build_adapter(run.adapter_seed)
    receipt = _checkpoint_receipt(
        run,
        adapter,
        _feature_receipt(),
        status=ALGORITHMIC_TRAINING_FAILURE,
        completed_updates=0,
        failure_reason=FAILURE_GRADIENTS_MISSING_OR_NONFINITE,
    )
    receipt["failure_update"] = 2

    with pytest.raises(TrainingContractError, match="failure update/progress"):
        save_adapter_checkpoint(
            tmp_path / "mutated.pt",
            adapter=adapter,
            receipt=receipt,
            source_identities=receipt["source_identities"],
        )


class _DummyBatch:
    def to(self, _device: torch.device) -> _DummyBatch:
        return self


def _invoke_first_update(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trigger: str,
) -> Any:
    import switchdoor_r1.training as training_impl

    run = build_training_plan()[0]
    root_ids = tuple(f"root-{index:04d}" for index in range(4096))
    first_update = UpdateBatch(
        update_index=0,
        pass_index=0,
        batch_index_in_pass=0,
        root_ids=root_ids[:32],
    )
    schedule = SimpleNamespace(
        batches=(first_update,) * OPTIMIZER_UPDATES,
        sha256=_sha("root-schedule"),
    )
    shuffled = SimpleNamespace(
        seed=2026081801,
        sha256=_sha("shuffled-schedule"),
        contingency=((256,) * 4,) * 4,
        mutual_information_nats=0.0,
        conditional_contingency={},
        conditional_mutual_information_nats={},
    )
    identity = SimpleNamespace(
        seed=run.lineage_seed,
        state_sha256=_sha("predictor-state"),
        to_dict=lambda: {
            "source_type": "j2f_predictor",
            "seed": run.lineage_seed,
        },
    )
    bound_predictor = SimpleNamespace(
        model=torch.nn.Linear(1, 1),
        residual_scale=1.0,
        identity=identity,
    )
    source_identities = {
        "predictor": identity.to_dict(),
        "source_files": {"training.py": _sha("training-source")},
    }
    feature_receipt = _feature_receipt()

    monkeypatch.setattr(training_impl, "validate_training_recipe", lambda _: _sha("config"))
    monkeypatch.setattr(
        training_impl,
        "_bind_train_feature_receipt",
        lambda *_args, **_kwargs: feature_receipt,
    )
    monkeypatch.setattr(training_impl, "_predictor_device", lambda _bound: torch.device("cpu"))
    monkeypatch.setattr(training_impl, "assert_frozen", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(training_impl, "build_root_schedule", lambda *_args, **_kwargs: schedule)
    monkeypatch.setattr(training_impl, "schedule_root_counts", lambda _schedule: {})
    monkeypatch.setattr(
        training_impl,
        "load_shuffled_rule_schedule",
        lambda *_args, **_kwargs: shuffled,
    )
    monkeypatch.setattr(
        training_impl,
        "validate_shuffled_rule_schedule",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        training_impl,
        "prepare_query_only_context",
        lambda *_args, **_kwargs: (
            torch.zeros(1, 128),
            SimpleNamespace(to_dict=lambda: {"mode": "query_only"}),
        ),
    )
    monkeypatch.setattr(training_impl, "_source_receipt", lambda _bound: source_identities)

    def fake_loss(**kwargs: Any) -> R1LossTerms:
        if trigger == "ordinary_exception":
            raise ValueError("ordinary batch-provider failure")
        if trigger == "shape_exception":
            raise AdapterContractError("current latent must have shape [B,49,768]")
        if trigger == "conditioned_prediction":
            raise AdapterContractError("Predictor normalized delta is non-finite")
        if trigger == "loss":
            raise LossContractError("R1 total loss is non-finite")
        total = sum(parameter.sum() * 0.0 for parameter in kwargs["adapter"].parameters()) + 1.0
        return R1LossTerms(
            total=total,
            absolute=total,
            counterfactual=total,
            neutral_pair=total,
            neutral_base=total,
        )

    monkeypatch.setattr(training_impl, "compute_training_batch_loss", fake_loss)
    if trigger == "missing_gradient":
        monkeypatch.setattr(training_impl, "_adapter_gradients_finite", lambda _adapter: False)
    elif trigger == "gradient_norm":
        monkeypatch.setattr(
            torch.nn.utils,
            "clip_grad_norm_",
            lambda *_args, **_kwargs: torch.tensor(float("inf")),
        )
    elif trigger == "parameters":
        original_step = torch.optim.AdamW.step

        def nonfinite_step(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
            result = original_step(optimizer, *args, **kwargs)
            with torch.no_grad():
                optimizer.param_groups[0]["params"][0].fill_(float("nan"))
            return result

        monkeypatch.setattr(torch.optim.AdamW, "step", nonfinite_step)

    return train_job(
        scientific_config={},
        bound_predictor=bound_predictor,
        feature_cache_receipt={},
        run=run,
        train_root_ids=root_ids,
        root_to_stratum={root_id: "stratum" for root_id in root_ids},
        shuffled_schedule_path=tmp_path / "shuffled.json",
        shuffled_schedule_file_sha256=_sha("shuffled-file"),
        batch_provider=lambda _roots: _DummyBatch(),
        checkpoint_path=tmp_path / "adapter.pt",
    )


@pytest.mark.parametrize(
    ("trigger", "expected_reason"),
    (
        ("missing_gradient", FAILURE_GRADIENTS_MISSING_OR_NONFINITE),
        ("gradient_norm", FAILURE_GRADIENT_NORM_NONFINITE),
        ("parameters", FAILURE_PARAMETERS_NONFINITE),
        ("conditioned_prediction", FAILURE_CONDITIONED_PREDICTION_NONFINITE),
        ("loss", FAILURE_LOSS_NONFINITE),
    ),
)
def test_train_job_saves_only_registered_algorithmic_failures_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trigger: str,
    expected_reason: str,
) -> None:
    result = _invoke_first_update(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        trigger=trigger,
    )

    assert result.receipt["status"] == ALGORITHMIC_TRAINING_FAILURE
    assert result.receipt["fixed_final"] is False
    assert result.receipt["failure_reason"] == expected_reason
    assert result.receipt["failure_update"] == 1
    assert result.receipt["completed_updates"] == 0
    assert (
        result.receipt["adapter"]["final_state_sha256"]
        == result.receipt["adapter"]["initial_state_sha256"]
    )
    assert Path(result.checkpoint_path).is_file()
    assert not Path(f"{result.checkpoint_path}.tmp").exists()
    loaded = load_adapter_checkpoint(result.checkpoint_path)
    assert loaded.receipt == result.receipt
    assert all(bool(torch.isfinite(parameter).all()) for parameter in loaded.adapter.parameters())


def test_train_job_does_not_swallow_ordinary_exceptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="ordinary batch-provider failure"):
        _invoke_first_update(
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            trigger="ordinary_exception",
        )

    assert not (tmp_path / "adapter.pt").exists()
    assert not (tmp_path / "adapter.pt.tmp").exists()


def test_train_job_does_not_swallow_shape_contract_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AdapterContractError, match="current latent must have shape"):
        _invoke_first_update(
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            trigger="shape_exception",
        )

    assert not (tmp_path / "adapter.pt").exists()


def test_public_prediction_api_rejects_algorithmic_failure_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import switchdoor_r1.training as training_impl

    monkeypatch.setattr(training_impl, "_predictor_device", lambda _bound: torch.device("cpu"))
    monkeypatch.setattr(
        training_impl,
        "load_bound_adapter_checkpoint",
        lambda *_args, **_kwargs: SimpleNamespace(receipt={"status": ALGORITHMIC_TRAINING_FAILURE}),
    )
    with pytest.raises(TrainingContractError, match="no prediction surface"):
        predict_checkpoint_rows(
            "failure.pt",
            bound_predictor=SimpleNamespace(),
            scientific_config={},
            current_latent=torch.zeros(1, 49, 768),
            action=torch.zeros(1, dtype=torch.long),
            rule_code=torch.zeros(1, 4),
            valid_rule=torch.ones(1, dtype=torch.bool),
        )


def test_training_source_receipt_covers_the_exact_training_semantic_source_set() -> None:
    import switchdoor_r1.training as training_impl

    receipt = training_impl._source_receipt(
        SimpleNamespace(identity=SimpleNamespace(to_dict=lambda: {"seed": 2026073101}))
    )
    files = set(receipt["source_files"])
    expected = {
        *(f"switchdoor_r1/{name}" for name in training_impl.TRAINING_SEMANTIC_SOURCE_FILES),
        "switchdoor_r1/sources.py",
        "switchdoor_r1/vendor/j2_predictor.py",
    }
    assert files == expected
