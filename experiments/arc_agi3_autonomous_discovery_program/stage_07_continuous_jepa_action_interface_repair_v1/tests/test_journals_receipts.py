from __future__ import annotations

from typing import Any

import pytest
import torch

import switchdoor_stage7.training as training_module
import switchdoor_stage7.training_receipt as receipt_module
from switchdoor_stage7.config import load_config, scientific_config_sha256
from switchdoor_stage7.contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
)
from switchdoor_stage7.design import development_training_jobs
from switchdoor_stage7.journals import TrainingJobJournal, TrajectoryJournal
from switchdoor_stage7.model import build_pcont
from switchdoor_stage7.training import (
    PredictorTransition,
    build_training_materialization_receipt,
    build_training_sample_schedule,
    predictor_training_row_sha256,
)
from switchdoor_stage7.training_receipt import (
    build_training_receipt,
    training_inputs_sha256,
    validate_training_receipt,
    write_registered_final_checkpoint,
)


def _sha(character: str) -> str:
    return character * 64


def _training_inputs(
    job: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> tuple[dict[str, Any], dict[str, Any], Any, dict[str, Any]]:
    row = PredictorTransition(
        transition_id="transition-0",
        root_id="root-0",
        transform="identity",
        level="L2",
        mapping="same_color",
        state_id="state-0",
        successor_state_id="state-0",
        current_frame_id="frame-0",
        next_frame_id="frame-0",
        action_index=0,
        typed_rule=0,
        transition_type="self_loop",
    )
    state_key = ("root-0", "identity", "L2", "same_color", 0, "state-0")
    row_id = predictor_training_row_sha256(row)
    monkeypatch.setattr(
        training_module,
        "_expected_training_roster",
        lambda: ({(*state_key, 0): ("state-0", "self_loop")}, {state_key: (1, 2, 3, 4, 5)}),
    )
    monkeypatch.setattr(
        training_module, "_expected_sampling_groups", lambda _component: ((row_id,),)
    )
    monkeypatch.setattr(training_module, "expected_training_row_ids", lambda _component: (row_id,))
    training_module._expected_sampled_schedule.cache_clear()
    sampled, schedule = build_training_sample_schedule(job, [row], optimizer_updates=1)
    row_contents = {row_id: _sha("c")}
    materialization = build_training_materialization_receipt(
        job,
        row_content_sha256_by_row_id=row_contents,
        vjepa_identity_receipt_sha256=_sha("7"),
        producer_identity_sha256_by_source={"real": _sha("7")},
    )
    initial_payload = {
        "schema": "switchdoor-stage7-initial-model-state-receipt-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "job": job.to_dict(),
        "training_job_sha256": canonical_sha256(job.to_dict()),
        "job_rng_seed": job.order_seed,
        "component": "p_cont",
        "warm_start_contract": "complete_p0_state_strict_load",
        "upstream_base_model_state_sha256": _sha("4"),
        "initial_model_state_sha256": _sha("4"),
        "predictor_residual_scale": 1.0,
        "warm_start_complete": True,
    }
    initial = {**initial_payload, "receipt_sha256": canonical_sha256(initial_payload)}
    checkpoint_path = tmp_path / "registered-final.pt"
    checkpoint_binding = write_registered_final_checkpoint(
        job,
        model=build_pcont(job.order_seed),
        predictor_residual_scale=1.0,
        output_path=checkpoint_path,
    )
    execution = training_module._build_training_execution_receipt(
        job,
        schedule=schedule,
        materialization=materialization,
        initial_model_state_receipt_sha256=initial["receipt_sha256"],
        initial_model_state_sha256=initial["initial_model_state_sha256"],
        upstream_base_model_state_sha256=initial["upstream_base_model_state_sha256"],
        sampled_row_ids=sampled,
        optimizer_updates_observed=1,
        predictor_residual_scale=1.0,
        final_model_state_sha256=checkpoint_binding["model_state_sha256"],
    )
    inputs = {
        "training_schedule_receipt": schedule,
        "training_materialization_receipt": materialization,
        "materialized_row_content_sha256_by_row_id": row_contents,
        "upstream_base_checkpoint_sha256": _sha("3"),
        "upstream_base_model_state_sha256": _sha("4"),
        "upstream_training_receipt_sha256": _sha("5"),
        "dependency_training_receipt_sha256_by_job_id": {
            dependency: _sha("6") for dependency in job.depends_on_job_ids
        },
        "vjepa_identity_receipt_sha256": _sha("7"),
        "p0_predictor_checkpoint_sha256": None,
        "optimizer_updates_expected": 1,
        "initial_model_state_receipt": initial,
    }
    return inputs, execution, checkpoint_path, checkpoint_binding


def test_training_journal_is_create_once_and_receipt_binds_seed(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = development_training_jobs()[0]
    inputs, execution, checkpoint_path, checkpoint_binding = _training_inputs(
        job, monkeypatch, tmp_path
    )
    inputs_sha = training_inputs_sha256(job, **inputs)
    journal = TrainingJobJournal(tmp_path / "state")
    calls = 0

    def compute() -> dict[str, str]:
        nonlocal calls
        calls += 1
        assert list((tmp_path / "state" / "training-jobs").glob("*.claim.json"))
        return {
            "final_checkpoint_sha256": checkpoint_binding["checkpoint_sha256"],
            "final_model_state_sha256": checkpoint_binding["model_state_sha256"],
        }

    claim, first = journal.run(job, training_inputs_sha256=inputs_sha, compute=compute)
    reused_claim, reused_first = journal.run(
        job,
        training_inputs_sha256=inputs_sha,
        compute=lambda: pytest.fail("a first-final training job must not rerun"),
    )
    assert calls == 1
    assert reused_claim == claim
    assert reused_first == first
    receipt = build_training_receipt(
        job,
        **inputs,
        training_execution_receipt=execution,
        optimizer_updates_observed=1,
        training_claim_receipt=claim,
        training_first_result_receipt=first,
        final_checkpoint_path=checkpoint_path,
        final_checkpoint_sha256=checkpoint_binding["checkpoint_sha256"],
        final_model_state_sha256=checkpoint_binding["model_state_sha256"],
    )
    assert validate_training_receipt(receipt, expected_job=job) == receipt
    tampered = dict(receipt)
    tampered["job_rng_seed"] = job.order_seed + 1
    with pytest.raises(ContractError, match="training budget"):
        validate_training_receipt(tampered, expected_job=job)

    wrong_model = build_pcont(job.order_seed)
    with torch.no_grad():
        next(wrong_model.parameters()).add_(1.0)
    wrong_path = tmp_path / "wrong-final.pt"
    wrong_binding = write_registered_final_checkpoint(
        job,
        model=wrong_model,
        predictor_residual_scale=1.0,
        output_path=wrong_path,
    )
    wrong_journal = TrainingJobJournal(tmp_path / "wrong-state")
    wrong_claim, wrong_first = wrong_journal.run(
        job,
        training_inputs_sha256=inputs_sha,
        compute=lambda: {
            "final_checkpoint_sha256": wrong_binding["checkpoint_sha256"],
            "final_model_state_sha256": checkpoint_binding["model_state_sha256"],
        },
    )
    with pytest.raises(ContractError, match="checkpoint file differs"):
        build_training_receipt(
            job,
            **inputs,
            training_execution_receipt=execution,
            optimizer_updates_observed=1,
            training_claim_receipt=wrong_claim,
            training_first_result_receipt=wrong_first,
            final_checkpoint_path=wrong_path,
            final_checkpoint_sha256=wrong_binding["checkpoint_sha256"],
            final_model_state_sha256=checkpoint_binding["model_state_sha256"],
        )
    training_module._expected_sampled_schedule.cache_clear()


def test_training_unresolved_claim_forbids_resampling(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = development_training_jobs()[0]
    inputs, _execution, _checkpoint_path, _checkpoint_binding = _training_inputs(
        job, monkeypatch, tmp_path
    )
    inputs_sha = training_inputs_sha256(job, **inputs)
    journal = TrainingJobJournal(tmp_path / "state")

    def crash() -> dict[str, str]:
        raise RuntimeError("simulated worker loss")

    with pytest.raises(RuntimeError, match="worker loss"):
        journal.run(job, training_inputs_sha256=inputs_sha, compute=crash)
    with pytest.raises(InfrastructureError, match="resampling is forbidden"):
        journal.run(job, training_inputs_sha256=inputs_sha, compute=crash)
    training_module._expected_sampled_schedule.cache_clear()


def test_frozen_base_provenance_rejects_wrong_p0_producer_and_residual_scale() -> None:
    pcont_job = next(job for job in development_training_jobs() if job.component == "p_cont")
    vcost_job = next(
        job
        for job in development_training_jobs()
        if job.component == "v_cost" and job.base_lineage_id == pcont_job.base_lineage_id
    )
    bases = {
        pcont_job.base_lineage_id: {
            "p_old": {
                "checkpoint_sha256": _sha("a"),
                "model_state_sha256": _sha("b"),
                "training_receipt_sha256": _sha("c"),
                "optimizer_updates": 2,
                "predictor_residual_scale": 1.25,
            },
            "v2": {
                "checkpoint_sha256": _sha("d"),
                "model_state_sha256": _sha("e"),
                "training_receipt_sha256": _sha("f"),
                "optimizer_updates": 2,
                "predictor_residual_scale": None,
            },
        }
    }
    pcont_receipt = {
        "upstream_base_checkpoint_sha256": _sha("a"),
        "upstream_base_model_state_sha256": _sha("b"),
        "upstream_training_receipt_sha256": _sha("c"),
        "vjepa_identity_receipt_sha256": _sha("7"),
        "optimizer_updates_expected_observed": [2, 2],
        "initial_model_state_receipt": {"predictor_residual_scale": 9.0},
    }
    with pytest.raises(ContractError, match="frozen base"):
        receipt_module._validate_receipt_base_provenance(
            receipt=pcont_receipt,
            job=pcont_job,
            bases=bases,
            vjepa_identity_receipt_sha256=_sha("7"),
        )

    vcost_receipt = {
        "upstream_base_checkpoint_sha256": _sha("d"),
        "upstream_base_model_state_sha256": _sha("e"),
        "upstream_training_receipt_sha256": _sha("f"),
        "vjepa_identity_receipt_sha256": _sha("7"),
        "p0_predictor_checkpoint_sha256": _sha("9"),
        "optimizer_updates_expected_observed": [2, 2],
    }
    with pytest.raises(ContractError, match="frozen base"):
        receipt_module._validate_receipt_base_provenance(
            receipt=vcost_receipt,
            job=vcost_job,
            bases=bases,
            vjepa_identity_receipt_sha256=_sha("7"),
        )


def test_trajectory_journal_persists_before_compute_and_reuses_first_final(
    tmp_path: Any,
) -> None:
    work_key = _sha("c")
    root = tmp_path / "state"
    journal = TrajectoryJournal(root)
    calls = 0

    def compute() -> list[dict[str, int]]:
        nonlocal calls
        calls += 1
        assert list((root / "trajectories").glob("*.claim.json"))
        return [{"selected_action_index": 2}]

    claim, first, steps = journal.run(work_key, compute=compute)
    reused = journal.run(
        work_key,
        compute=lambda: pytest.fail("a first-final trajectory must not rerun"),
    )
    assert calls == 1
    assert reused == (claim, first, steps)


def test_trajectory_unresolved_claim_forbids_resampling(tmp_path: Any) -> None:
    journal = TrajectoryJournal(tmp_path / "state")

    def crash() -> list[dict[str, int]]:
        raise RuntimeError("simulated worker loss")

    with pytest.raises(RuntimeError, match="worker loss"):
        journal.run(_sha("d"), compute=crash)
    with pytest.raises(InfrastructureError, match="resampling is forbidden"):
        journal.run(_sha("d"), compute=crash)
