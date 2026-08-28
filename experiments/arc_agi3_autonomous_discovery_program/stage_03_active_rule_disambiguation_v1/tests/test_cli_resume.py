from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import ExactNextControl

import switchdoor_stage3.cli as cli_module
from switchdoor_stage3.binding import file_sha256
from switchdoor_stage3.experiment import run_pair
from switchdoor_stage3.topology import build_run_schedule

BINDING = "a" * 64
CHECKPOINT = "b" * 64


def test_resume_rejects_duplicate_arm_rows_before_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    block = build_run_schedule()[0]
    rows = list(
        run_pair(
            scientific_binding_id=BINDING,
            block=block,
            predictor=ExactNextControl(),
            predictor_checkpoint_sha256=CHECKPOINT,
        )
    )
    path = tmp_path / "block.json"
    path.write_text(
        json.dumps(
            {
                "schema": "switchdoor-stage3-block-v1",
                "block": block.to_dict(),
                "rows": [rows[0], rows[0]],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli_module,
        "validate_trajectory_replay",
        lambda *_args, **_kwargs: pytest.fail("replay must not start"),
    )
    with pytest.raises(ContractError, match="frozen order"):
        cli_module._validate_block_file(
            path,
            block=block,
            predictor=ExactNextControl(),
            checkpoint_sha256=CHECKPOINT,
            binding_id=BINDING,
        )


@pytest.mark.parametrize(
    "terminal_name",
    (
        "stage3_score.json",
        "stage3_essential_artifact_manifest.json",
        "stage3_decision_capsule.json",
    ),
)
def test_run_refuses_selective_resume_after_terminal_scoring(
    monkeypatch: pytest.MonkeyPatch, tmp_path, terminal_name: str
) -> None:
    freeze_path = tmp_path / "stage3_freeze.json"
    (tmp_path / terminal_name).write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        cli_module,
        "validate_freeze",
        lambda *_args, **_kwargs: pytest.fail("freeze validation must not start"),
    )
    with pytest.raises(ContractError, match="terminal scoring artifacts"):
        cli_module.run_confirmation(freeze_path, tmp_path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda receipt: receipt.update({"extra": True}), "missing or extra"),
        (lambda receipt: receipt.update({"run_nonce": "forged"}), "differs"),
        (lambda receipt: receipt.update({"lease_sha256": "0" * 64}), "differs"),
    ),
)
def test_execution_receipt_identity_and_schema_are_strict(tmp_path, mutation, message) -> None:
    trajectories_path = tmp_path / "stage3_trajectories.jsonl"
    trajectories_path.write_text("{}\n", encoding="utf-8")
    freeze = {
        "scientific_binding_id": BINDING,
        "runtime": {"run_nonce": "registered"},
    }
    lease = {"lease": "registered"}
    receipt = {
        "schema": "switchdoor-stage3-execution-receipt-v1",
        "status": "STAGE3_EXECUTION_COMPLETE",
        "scientific_binding_id": BINDING,
        "run_nonce": "registered",
        "lease_sha256": cli_module.canonical_sha256(lease),
        "run_blocks": 192,
        "trajectory_rows": 384,
        "level_rows": 1152,
        "trajectories_sha256": file_sha256(trajectories_path),
        "resumed_existing_blocks": 0,
        "optimizer_updates": 0,
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }
    mutation(receipt)
    with pytest.raises(ContractError, match=message):
        cli_module._validate_execution_receipt(
            receipt,
            freeze=freeze,
            lease=lease,
            trajectories_path=trajectories_path,
        )
