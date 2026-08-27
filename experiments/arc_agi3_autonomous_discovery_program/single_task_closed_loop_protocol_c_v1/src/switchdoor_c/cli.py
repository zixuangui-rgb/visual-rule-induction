"""Command-line lifecycle for freezing, running, and scoring Protocol C."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import load_checkpoint

from .artifacts import (
    acquisition_record,
    block_record,
    deep_validate_block_record,
    trajectory_record,
)
from .binding import (
    file_sha256,
    freeze_protocol_c,
    protocol_c_implementation_sha256,
    read_json,
    tree_sha256,
    validate_freeze,
    write_json,
    write_jsonl,
)
from .config import load_config, scientific_config_sha256
from .experiment import (
    InfrastructureError,
    ProtocolCArm,
    acquire_l1,
    acquisition_from_json,
    canonical_sha256,
    run_arm_from_acquisition,
    trajectory_from_json,
    validate_acquisition_receipt,
    validate_trajectory_result,
)
from .reader_process import HardTimeoutQwenReader
from .scoring import score_protocol_c
from .topology import audit_protocol_c_topology, build_run_schedule, materialize_protocol_c_root

CONSUMPTION_SCHEMA = "switchdoor-c-consumption-v1"
EXECUTION_SCHEMA = "switchdoor-c-execution-receipt-v1"
CONFIRMATION_SCHEMA = "switchdoor-c-confirmation-receipt-v1"
EXECUTION_RECEIPT_FIELDS = frozenset(
    {
        "schema",
        "status",
        "c_binding_id",
        "confirmation_run_id",
        "acquisition_receipts",
        "trajectory_rows",
        "l2_l3_level_rows",
        "block_receipts",
        "stage_and_intent_files",
        "external_phase_claims",
        "blocks_tree_sha256",
        "staging_tree_sha256",
        "phase_journal_tree_sha256",
        "acquisitions_sha256",
        "trajectories_sha256",
        "incidents_recorded",
        "incidents_tree_sha256",
        "completed_at_utc",
    }
)
CONFIRMATION_RECEIPT_FIELDS = frozenset(
    {
        "schema",
        "status",
        "c_binding_id",
        "confirmation_run_id",
        "freeze_sha256",
        "root_manifest_sha256",
        "consumption_sha256",
        "execution_receipt_sha256",
        "phase_journal_tree_sha256",
        "acquisition_receipts",
        "trajectory_rows",
        "l2_l3_level_rows",
        "acquisitions_sha256",
        "trajectories_sha256",
        "score_sha256",
        "scientific_config_sha256",
        "scientific_implementation_sha256",
        "incidents_recorded",
        "incidents_tree_sha256",
        "completed_at_utc",
    }
)
INCIDENT_FIELDS = frozenset(
    {
        "schema",
        "c_binding_id",
        "block_id",
        "classification",
        "error_type",
        "error",
        "recorded_at_utc",
        "placeholder_model_row_created",
    }
)


def _emit(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _run_id(c_binding_id: str) -> str:
    return canonical_sha256({"c_binding_id": c_binding_id, "confirmation_run": 1})


def _validate_external_governance_paths(
    output: Path,
    freeze: Mapping[str, Any],
) -> None:
    runtime = freeze.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ContractError("Protocol C freeze lacks runtime governance paths")
    lease_value = runtime.get("confirmation_lease_path")
    phase_value = runtime.get("phase_journal_dir")
    if (
        not isinstance(lease_value, str)
        or not lease_value
        or not isinstance(phase_value, str)
        or not phase_value
    ):
        raise ContractError("Protocol C freeze lacks runtime governance paths")
    lease = Path(lease_value)
    phase = Path(phase_value)
    output_resolved = output.resolve()
    lease_resolved = lease.resolve(strict=False)
    phase_resolved = phase.resolve(strict=False)
    if (
        lease.is_symlink()
        or phase.is_symlink()
        or output_resolved == lease_resolved
        or output_resolved in lease_resolved.parents
        or output_resolved == phase_resolved
        or output_resolved in phase_resolved.parents
        or phase_resolved in output_resolved.parents
    ):
        raise ContractError("confirmation lease and phase journal must remain outside run output")


def _validate_new_confirmation_storage(
    output: Path,
    freeze: Mapping[str, Any],
) -> None:
    """Reject stale phase state before a new persistent lease can be consumed."""

    _validate_external_governance_paths(output, freeze)
    runtime = freeze["runtime"]
    lease = Path(str(runtime["confirmation_lease_path"]))
    phase = Path(str(runtime["phase_journal_dir"]))
    if lease.exists():
        return
    if phase.is_symlink() or (phase.exists() and not phase.is_dir()):
        raise ContractError("a new confirmation lease requires a real phase-journal directory")
    if phase.exists() and any(phase.iterdir()):
        raise ContractError("a new confirmation lease requires an empty phase journal")


def _write_exclusive_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except OSError:
        # Some filesystems do not support directory fsync; O_EXCL + file fsync
        # still prevents duplicate live claims, and the limitation is recorded
        # by the server as an environment adaptation.
        pass


@contextmanager
def _exclusive_run_lock(output: Path) -> Any:
    """Prevent concurrent run-c processes from issuing duplicate model calls."""

    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".protocol_c_run.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ContractError("another run-c process holds the Protocol C output lock") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _confirmation_lease(
    output: Path,
    freeze_path: Path,
    freeze: Mapping[str, Any],
    *,
    create: bool,
) -> tuple[dict[str, Any], bool]:
    """Claim or verify the persistent cross-output one-confirmation lease."""

    _validate_external_governance_paths(output, freeze)
    lease_path = Path(str(freeze["runtime"]["confirmation_lease_path"]))
    expected = {
        "schema": "switchdoor-c-confirmation-lease-v1",
        "status": "PROTOCOL_C_CONFIRMATION_LEASE_CLAIMED",
        "c_binding_id": freeze["c_binding_id"],
        "confirmation_run_id": _run_id(str(freeze["c_binding_id"])),
        "freeze_sha256": file_sha256(freeze_path),
        "output_directory": str(output.resolve()),
    }
    if lease_path.exists():
        value = read_json(lease_path)
        if (
            set(value) != {*expected, "claimed_at_utc"}
            or any(value.get(field) != expected_value for field, expected_value in expected.items())
            or not isinstance(value.get("claimed_at_utc"), str)
            or not value["claimed_at_utc"]
        ):
            raise ContractError("Protocol C confirmation lease is already claimed elsewhere")
        return value, False
    if not create:
        raise ContractError("Protocol C confirmation lease is missing")
    _validate_new_confirmation_storage(output, freeze)
    value = {**expected, "claimed_at_utc": datetime.now(UTC).isoformat()}
    try:
        _write_exclusive_json(lease_path, value)
    except FileExistsError:
        return _confirmation_lease(output, freeze_path, freeze, create=False)
    return value, True


def _require_output_parent(freeze_path: Path, output_dir: Path) -> None:
    if output_dir.resolve() != freeze_path.resolve().parent:
        raise ContractError("run/score output must be the directory containing the freeze")


def _consumption(
    output: Path,
    freeze_path: Path,
    freeze: Mapping[str, Any],
    *,
    allow_create: bool,
) -> dict[str, Any]:
    destination = output / "protocol_c_consumption.json"
    expected = {
        "schema": CONSUMPTION_SCHEMA,
        "status": "PROTOCOL_C_CONFIRMATION_STARTED",
        "c_binding_id": freeze["c_binding_id"],
        "confirmation_run_id": _run_id(str(freeze["c_binding_id"])),
        "freeze_sha256": file_sha256(freeze_path),
        "confirmation_run_number": 1,
    }
    if destination.exists():
        value = read_json(destination)
        if (
            set(value) != {*expected, "started_at_utc"}
            or any(value.get(field) != expected_value for field, expected_value in expected.items())
            or not isinstance(value.get("started_at_utc"), str)
            or not value["started_at_utc"]
        ):
            raise ContractError("Protocol C consumption claim differs from its frozen identity")
        return value
    if not allow_create:
        raise ContractError(
            "persistent confirmation lease exists but local consumption evidence is missing"
        )
    value = {**expected, "started_at_utc": datetime.now(UTC).isoformat()}
    try:
        _write_exclusive_json(destination, value)
    except FileExistsError:
        return _consumption(output, freeze_path, freeze, allow_create=False)
    return value


def _block_path(output: Path, block_index: int, block_id: str) -> Path:
    return output / "blocks" / f"{block_index:03d}_{block_id}.json"


def _staging_path(output: Path, block_id: str, name: str) -> Path:
    return output / "staging" / block_id / name


def _intent_path(stage_path: Path) -> Path:
    return stage_path.with_suffix(".intent.json")


def _external_phase_path(phase_journal_dir: Path, block: Any, stage_path: Path) -> Path:
    return phase_journal_dir / (f"{block.block_index:03d}_{block.block_id}_{stage_path.stem}.json")


def _expected_external_phase_paths(
    output: Path,
    phase_journal_dir: Path,
    schedule: Sequence[Any],
) -> set[Path]:
    expected: set[Path] = set()
    for block in schedule:
        stages = [_staging_path(output, block.block_id, "acquisition.json")]
        stages.extend(
            _staging_path(output, block.block_id, f"trajectory_{index}_{arm}.json")
            for index, arm in enumerate(block.arm_order, start=1)
        )
        expected.update(_external_phase_path(phase_journal_dir, block, stage) for stage in stages)
    return expected


def _validate_external_phase_leaf(
    path: Path,
    phase_journal_dir: Path,
    output: Path,
    *,
    require_file: bool,
) -> None:
    """Keep every persistent claim a real leaf in the external journal."""

    if path.parent != phase_journal_dir or phase_journal_dir.is_symlink() or path.is_symlink():
        raise ContractError("persistent phase claim may not be a symbolic link")
    journal_resolved = phase_journal_dir.resolve(strict=False)
    path_resolved = path.resolve(strict=False)
    output_resolved = output.resolve()
    if (
        path_resolved.parent != journal_resolved
        or output_resolved == path_resolved
        or output_resolved in path_resolved.parents
    ):
        raise ContractError("persistent phase claim escaped its external journal")
    if require_file and (not path.exists() or not path.is_file()):
        raise ContractError("persistent phase journal contains a non-file entry")


def _validate_phase_journal_file_set(
    output: Path,
    phase_journal_dir: Path,
    schedule: Sequence[Any],
    *,
    newly_claimed_lease: bool,
) -> None:
    expected = _expected_external_phase_paths(output, phase_journal_dir, schedule)
    if len(expected) != 1152:
        raise ContractError("registered persistent phase-journal denominator changed")
    if phase_journal_dir.exists() and (
        phase_journal_dir.is_symlink() or not phase_journal_dir.is_dir()
    ):
        raise ContractError("persistent phase journal must be a real directory")
    actual = set(phase_journal_dir.iterdir()) if phase_journal_dir.exists() else set()
    if newly_claimed_lease and actual:
        raise ContractError("a new confirmation lease has a pre-existing phase journal")
    if not actual <= expected:
        raise ContractError("persistent phase journal contains an unregistered entry")
    for path in actual:
        _validate_external_phase_leaf(
            path,
            phase_journal_dir,
            output,
            require_file=True,
        )


def _validate_phase_intent(path: Path, expected: Mapping[str, Any]) -> dict[str, Any]:
    value = read_json(path)
    if (
        set(value) != {*expected, "claimed_at_utc"}
        or any(value.get(field) != expected_value for field, expected_value in expected.items())
        or not isinstance(value.get("claimed_at_utc"), str)
        or not value["claimed_at_utc"]
    ):
        raise ContractError("model-phase invocation intent differs from its frozen identity")
    return value


def _external_phase_payload(expected: Mapping[str, Any], output: Path) -> dict[str, Any]:
    return {**expected, "output_directory": str(output.resolve())}


def _validate_phase_claim_pair(
    local_path: Path,
    external_path: Path,
    expected: Mapping[str, Any],
    output: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    local = _validate_phase_intent(local_path, expected)
    _validate_external_phase_leaf(
        external_path,
        external_path.parent,
        output,
        require_file=True,
    )
    external = _validate_phase_intent(
        external_path,
        _external_phase_payload(expected, output),
    )
    if local["claimed_at_utc"] != external["claimed_at_utc"]:
        raise ContractError("local and persistent model-phase claims do not match")
    return local, external


def _claim_phase_intent(
    local_path: Path,
    external_path: Path,
    expected: Mapping[str, Any],
    output: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_external_phase_leaf(
        external_path,
        external_path.parent,
        output,
        require_file=False,
    )
    if external_path.exists():
        _validate_external_phase_leaf(
            external_path,
            external_path.parent,
            output,
            require_file=True,
        )
        _validate_phase_intent(external_path, _external_phase_payload(expected, output))
        raise InfrastructureError(
            "model phase has a persistent prior invocation claim; automatic semantic retry is forbidden"
        )
    if local_path.exists():
        _validate_phase_intent(local_path, expected)
        raise ContractError("local model-phase intent exists without its persistent claim")
    claimed_at = datetime.now(UTC).isoformat()
    local = {**expected, "claimed_at_utc": claimed_at}
    external = {
        **_external_phase_payload(expected, output),
        "claimed_at_utc": claimed_at,
    }
    try:
        # The persistent claim is authoritative and is always written first.
        # A crash before the local claim therefore fails closed on resume.
        _write_exclusive_json(external_path, external)
        _write_exclusive_json(local_path, local)
    except FileExistsError as error:
        raise InfrastructureError(
            "model-phase claim raced with another invocation; automatic retry is forbidden"
        ) from error
    return local, external


def _validate_stage_prefix(output: Path, block: Any) -> None:
    acquisition = _staging_path(output, block.block_id, "acquisition.json")
    trajectories = [
        _staging_path(
            output,
            block.block_id,
            f"trajectory_{index}_{arm}.json",
        )
        for index, arm in enumerate(block.arm_order, start=1)
    ]
    stages = [acquisition, *trajectories]
    completed = [stage.exists() for stage in stages]
    if completed not in (
        [False, False, False],
        [True, False, False],
        [True, True, False],
        [True] * 3,
    ):
        raise ContractError("staged acquisition/arms do not form the frozen execution prefix")
    first_missing = next(
        (index for index, exists in enumerate(completed) if not exists), len(stages)
    )
    for index, stage in enumerate(stages):
        intent_exists = _intent_path(stage).exists()
        if index < first_missing and not intent_exists:
            raise ContractError("completed model stage lacks its pre-invocation intent")
        if index == first_missing and intent_exists:
            raise InfrastructureError(
                "next model phase has an unresolved invocation intent; automatic retry is forbidden"
            )
        if index > first_missing and intent_exists:
            raise ContractError(
                "later model-phase intent exists before the frozen execution prefix"
            )


def _acquisition_intent_payload(
    block: Any,
    *,
    c_binding_id: str,
    confirmation_run_id: str,
    adapter_sha256: str,
) -> dict[str, Any]:
    return {
        "schema": "switchdoor-c-model-phase-intent-v1",
        "phase": "acquisition",
        "c_binding_id": c_binding_id,
        "confirmation_run_id": confirmation_run_id,
        "block": block.to_dict(),
        "reader_adapter_tree_sha256": adapter_sha256,
    }


def _trajectory_intent_payload(
    block: Any,
    *,
    arm: ProtocolCArm,
    order_index: int,
    c_binding_id: str,
    confirmation_run_id: str,
    predictor_sha256: str,
) -> dict[str, Any]:
    return {
        "schema": "switchdoor-c-model-phase-intent-v1",
        "phase": "trajectory",
        "c_binding_id": c_binding_id,
        "confirmation_run_id": confirmation_run_id,
        "block": block.to_dict(),
        "arm": arm.value,
        "arm_order_index": order_index,
        "predictor_checkpoint_sha256": predictor_sha256,
    }


def _preflight_stage_state(
    output: Path,
    phase_journal_dir: Path,
    block: Any,
    *,
    completed_block: bool,
    c_binding_id: str,
    confirmation_run_id: str,
    adapter_sha256: str,
    predictor_sha256: str,
) -> None:
    _validate_stage_prefix(output, block)
    acquisition = _staging_path(output, block.block_id, "acquisition.json")
    trajectories = [
        (
            ProtocolCArm(arm),
            index,
            _staging_path(output, block.block_id, f"trajectory_{index}_{arm}.json"),
        )
        for index, arm in enumerate(block.arm_order, start=1)
    ]
    if completed_block and not (
        acquisition.exists() and all(path.exists() for _arm, _index, path in trajectories)
    ):
        raise ContractError("completed run block lacks its complete atomic stage evidence")
    phase_rows = [
        (
            acquisition,
            _acquisition_intent_payload(
                block,
                c_binding_id=c_binding_id,
                confirmation_run_id=confirmation_run_id,
                adapter_sha256=adapter_sha256,
            ),
        ),
        *[
            (
                path,
                _trajectory_intent_payload(
                    block,
                    arm=arm,
                    order_index=index,
                    c_binding_id=c_binding_id,
                    confirmation_run_id=confirmation_run_id,
                    predictor_sha256=predictor_sha256,
                ),
            )
            for arm, index, path in trajectories
        ],
    ]
    completed = [stage.exists() for stage, _expected in phase_rows]
    first_missing = next((index for index, exists in enumerate(completed) if not exists), 3)
    for index, (stage, expected) in enumerate(phase_rows):
        local = _intent_path(stage)
        external = _external_phase_path(phase_journal_dir, block, stage)
        local_exists = local.exists()
        external_exists = external.exists()
        if index < first_missing:
            if not local_exists or not external_exists:
                raise ContractError(
                    "completed model stage lacks paired persistent invocation claims"
                )
            _validate_phase_claim_pair(local, external, expected, output)
            continue
        if index == first_missing and (local_exists or external_exists):
            if local_exists and external_exists:
                _validate_phase_claim_pair(local, external, expected, output)
                raise InfrastructureError(
                    "next model phase has an unresolved persistent invocation claim"
                )
            if external_exists:
                _validate_external_phase_leaf(
                    external,
                    phase_journal_dir,
                    output,
                    require_file=True,
                )
                _validate_phase_intent(external, _external_phase_payload(expected, output))
                raise InfrastructureError(
                    "persistent model-phase claim exists without completed local evidence"
                )
            _validate_phase_intent(local, expected)
            raise ContractError("local model-phase claim exists without persistent evidence")
        if index > first_missing and (local_exists or external_exists):
            raise ContractError("later model-phase claim exists before the frozen execution prefix")


def _validate_complete_phase_claims(
    output: Path,
    phase_journal_dir: Path,
    *,
    freeze: Mapping[str, Any],
    confirmation_run_id: str,
) -> None:
    """Revalidate all 1152 local/external claim pairs before receipts or scoring."""

    schedule = build_run_schedule()
    _validate_phase_journal_file_set(
        output,
        phase_journal_dir,
        schedule,
        newly_claimed_lease=False,
    )
    adapters, predictors = _frozen_model_maps(freeze)
    for block in schedule:
        seed = str(block.model_seed)
        _preflight_stage_state(
            output,
            phase_journal_dir,
            block,
            completed_block=True,
            c_binding_id=str(freeze["c_binding_id"]),
            confirmation_run_id=confirmation_run_id,
            adapter_sha256=adapters[seed],
            predictor_sha256=predictors[seed],
        )


def _validate_reader_runtime(
    receipt: Any,
    *,
    adapter_sha256: str,
    base_model_identity: str,
    base_model_source_record: str,
    base_model_verification_mode: str,
    reader_prompt_sha256: str,
) -> dict[str, Any]:
    if not isinstance(receipt, Mapping):
        raise ContractError("staged acquisition lacks a Reader runtime receipt")
    expected = {
        "training_mode": False,
        "requires_grad_parameter_count": 0,
        "optimizer_steps": 0,
        "reader_adapter_tree_sha256": adapter_sha256,
        "base_model_identity": base_model_identity,
        "base_model_verified_identity": base_model_identity,
        "base_model_source_record": base_model_source_record,
        "base_model_verification_mode": base_model_verification_mode,
        "reader_prompt_sha256": reader_prompt_sha256,
    }
    if any(receipt.get(field) != value for field, value in expected.items()):
        raise ContractError("staged Reader runtime receipt differs from the freeze")
    return dict(receipt)


def _load_acquisition_stage(
    path: Path,
    *,
    block: Any,
    freeze: Mapping[str, Any],
    confirmation_run_id: str,
    adapter_sha256: str,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    stage = read_json(path)
    expected = {
        "schema": "switchdoor-c-acquisition-stage-v1",
        "c_binding_id": freeze["c_binding_id"],
        "confirmation_run_id": confirmation_run_id,
        "block": block.to_dict(),
    }
    if any(stage.get(field) != value for field, value in expected.items()):
        raise ContractError("staged acquisition differs from its frozen run block")
    row = stage.get("acquisition")
    if not isinstance(row, Mapping):
        raise ContractError("staged acquisition row is missing")
    acquisition = acquisition_from_json(row.get("raw_acquisition"))
    validate_acquisition_receipt(
        protocol_id=load_config()["protocol_id"],
        c_binding_id=str(freeze["c_binding_id"]),
        root=materialize_protocol_c_root(block.root_id),
        mapping=block.mapping,
        model_seed=block.model_seed,
        acquisition=acquisition,
    )
    if canonical_sha256(acquisition_record(block, acquisition)) != canonical_sha256(row):
        raise ContractError("staged acquisition differs from raw deterministic replay")
    runtime_receipt = _validate_reader_runtime(
        stage.get("reader_runtime_receipt"),
        adapter_sha256=adapter_sha256,
        base_model_identity=str(freeze["bindings"]["base_model_identity"]),
        base_model_source_record=str(freeze["runtime"]["base_model_path"]),
        base_model_verification_mode=str(freeze["bindings"]["base_model_verification"]["mode"]),
        reader_prompt_sha256=str(freeze["bindings"]["reader_prompt_sha256"]),
    )
    return acquisition, dict(row), runtime_receipt


def _load_trajectory_stage(
    path: Path,
    *,
    block: Any,
    arm: ProtocolCArm,
    order_index: int,
    freeze: Mapping[str, Any],
    confirmation_run_id: str,
    predictor_sha256: str,
    acquisition: Any,
    acquisition_row: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    stage = read_json(path)
    expected = {
        "schema": "switchdoor-c-trajectory-stage-v1",
        "c_binding_id": freeze["c_binding_id"],
        "confirmation_run_id": confirmation_run_id,
        "block": block.to_dict(),
        "arm": arm.value,
        "arm_order_index": order_index,
        "predictor_checkpoint_sha256_before": predictor_sha256,
        "predictor_checkpoint_sha256_after": predictor_sha256,
    }
    if any(stage.get(field) != value for field, value in expected.items()):
        raise ContractError("staged trajectory differs from its frozen arm/checkpoint")
    runtime = stage.get("predictor_runtime_receipt")
    if not isinstance(runtime, Mapping) or any(
        runtime.get(field) != value
        for field, value in {
            "training_mode": False,
            "requires_grad_parameter_count": 0,
            "optimizer_steps": 0,
        }.items()
    ):
        raise ContractError("staged predictor runtime receipt is not frozen evaluation")
    row = stage.get("trajectory")
    if not isinstance(row, Mapping):
        raise ContractError("staged trajectory row is missing")
    result = trajectory_from_json(row.get("raw_trajectory"))
    validate_trajectory_result(
        protocol_id=load_config()["protocol_id"],
        c_binding_id=str(freeze["c_binding_id"]),
        root=materialize_protocol_c_root(block.root_id),
        mapping=block.mapping,
        model_seed=block.model_seed,
        arm=arm,
        acquisition=acquisition,
        result=result,
        predictor_checkpoint_sha256=predictor_sha256,
    )
    if canonical_sha256(
        trajectory_record(block, acquisition_row, result, arm_order_index=order_index)
    ) != canonical_sha256(row):
        raise ContractError("staged trajectory differs from raw deterministic replay")
    return result, dict(runtime)


def _incident(
    output: Path,
    *,
    block_id: str,
    c_binding_id: str,
    classification: str,
    error: BaseException,
) -> None:
    incident_dir = output / "incidents"
    incident_index = len(tuple(incident_dir.glob("*.json"))) + 1 if incident_dir.exists() else 1
    write_json(
        incident_dir / f"incident_{incident_index:04d}.json",
        {
            "schema": "switchdoor-c-incident-v1",
            "c_binding_id": c_binding_id,
            "block_id": block_id,
            "classification": classification,
            "error_type": type(error).__name__,
            "error": str(error),
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "placeholder_model_row_created": False,
        },
    )


def _incident_evidence(output: Path) -> tuple[int, str | None]:
    incident_dir = output / "incidents"
    if not incident_dir.exists():
        return 0, None
    files = tuple(path for path in incident_dir.rglob("*") if path.is_file())
    if not files:
        return 0, None
    if any(path.suffix != ".json" for path in files):
        raise ContractError("Protocol C incident ledger contains an unregistered file type")
    return len(files), tree_sha256(incident_dir)


def _incident_records(output: Path, *, c_binding_id: str) -> list[dict[str, Any]]:
    """Read the exact incident schema without inferring that recovery is complete."""

    incident_dir = output / "incidents"
    if not incident_dir.exists():
        return []
    registered_blocks = {block.block_id for block in build_run_schedule()}
    rows: list[dict[str, Any]] = []
    for path in sorted(candidate for candidate in incident_dir.rglob("*") if candidate.is_file()):
        value = read_json(path)
        if (
            set(value) != INCIDENT_FIELDS
            or value.get("schema") != "switchdoor-c-incident-v1"
            or value.get("c_binding_id") != c_binding_id
            or value.get("block_id") not in registered_blocks
            or value.get("classification") not in {"INFRASTRUCTURE_INCOMPLETE", "CONTRACT_INVALID"}
            or not isinstance(value.get("error_type"), str)
            or not isinstance(value.get("error"), str)
            or not isinstance(value.get("recorded_at_utc"), str)
            or value.get("placeholder_model_row_created") is not False
        ):
            raise ContractError("Protocol C incident ledger contains a malformed incident")
        rows.append(
            {
                "path": str(path),
                "sha256": file_sha256(path),
                "block_id": value["block_id"],
                "classification": value["classification"],
                "error_type": value["error_type"],
                "error": value["error"],
                "recorded_at_utc": value["recorded_at_utc"],
                "placeholder_model_row_created": False,
            }
        )
    return rows


def _validate_incident_ledger_for_resume(output: Path, *, c_binding_id: str) -> None:
    for row in _incident_records(output, c_binding_id=c_binding_id):
        if row["classification"] == "CONTRACT_INVALID":
            raise ContractError(
                "a recorded CONTRACT_INVALID incident forbids Protocol C confirmation; "
                "start a new empty freeze after resolving the cause"
            )


def _incident_details(output: Path, *, c_binding_id: str) -> list[dict[str, Any]]:
    """Return incident rows after final complete replay has established closure."""

    _validate_incident_ledger_for_resume(output, c_binding_id=c_binding_id)
    return [
        {
            **row,
            "closure": {
                "status": "CLOSED_BY_COMPLETE_REGISTERED_REPLAY",
                "evidence": (
                    "the affected block, its three atomic stages, and all paired external "
                    "phase claims passed final deep replay before confirmation"
                ),
            },
        }
        for row in _incident_records(output, c_binding_id=c_binding_id)
    ]


def _frozen_model_maps(freeze: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    bindings = freeze["bindings"]
    adapters = dict(bindings["reader_adapter_tree_sha256_by_seed"])
    predictors = dict(bindings["conditioned_predictor_sha256_by_seed"])
    if set(adapters) != {"0", "1", "2"} or set(predictors) != {"0", "1", "2"}:
        raise ContractError("Protocol C freeze lacks the three paired model identities")
    return adapters, predictors


def _reader_for_seed(
    freeze: Mapping[str, Any],
    *,
    seed: str,
    adapter_sha256: str,
    device: str | None,
    cache_dir: str | None,
    startup_timeout: float,
    reader_limits: Mapping[str, Any],
) -> HardTimeoutQwenReader:
    runtime = freeze["runtime"]
    return HardTimeoutQwenReader(
        model_name=str(runtime["base_model_path"]),
        base_model_identity=str(freeze["bindings"]["base_model_identity"]),
        adapter_dir=str(runtime["reader_adapters"][seed]["path"]),
        expected_adapter_tree_sha256=adapter_sha256,
        expected_reader_prompt_sha256=str(freeze["bindings"]["reader_prompt_sha256"]),
        device=device,
        max_new_tokens=int(reader_limits["max_new_tokens"]),
        timeout_seconds=float(reader_limits["wall_clock_timeout_seconds"]),
        startup_timeout_seconds=startup_timeout,
        cache_dir=cache_dir,
    )


def _preflight_reader_loads(
    freeze: Mapping[str, Any],
    *,
    adapters: Mapping[str, str],
    device: str | None,
    cache_dir: str | None,
    startup_timeout: float,
    reader_limits: Mapping[str, Any],
) -> None:
    """Validate all three loaders before consuming the one-shot confirmation."""

    for seed in ("0", "1", "2"):
        reader = _reader_for_seed(
            freeze,
            seed=seed,
            adapter_sha256=adapters[seed],
            device=device,
            cache_dir=cache_dir,
            startup_timeout=startup_timeout,
            reader_limits=reader_limits,
        )
        try:
            receipt = reader.preflight_load()
            _validate_reader_runtime(
                receipt,
                adapter_sha256=adapters[seed],
                base_model_identity=str(freeze["bindings"]["base_model_identity"]),
                base_model_source_record=str(freeze["runtime"]["base_model_path"]),
                base_model_verification_mode=str(
                    freeze["bindings"]["base_model_verification"]["mode"]
                ),
                reader_prompt_sha256=str(freeze["bindings"]["reader_prompt_sha256"]),
            )
        finally:
            reader.close()


def _deep_read_block(
    path: Path,
    *,
    block: Any,
    freeze: Mapping[str, Any],
    confirmation_run_id: str,
    adapter_sha256: str,
    predictor_sha256: str,
) -> dict[str, Any]:
    value = read_json(path)
    deep_validate_block_record(
        value,
        block=block,
        c_binding_id=str(freeze["c_binding_id"]),
        confirmation_run_id=confirmation_run_id,
        reader_adapter_tree_sha256=adapter_sha256,
        reader_prompt_sha256=str(freeze["bindings"]["reader_prompt_sha256"]),
        base_model_identity=str(freeze["bindings"]["base_model_identity"]),
        base_model_source_record=str(freeze["runtime"]["base_model_path"]),
        predictor_checkpoint_sha256=predictor_sha256,
    )
    return value


def _validate_stages_against_block(
    output: Path,
    *,
    block: Any,
    block_value: Mapping[str, Any],
    freeze: Mapping[str, Any],
    confirmation_run_id: str,
    adapter_sha256: str,
    predictor_sha256: str,
) -> None:
    acquisition, acquisition_row, reader_runtime = _load_acquisition_stage(
        _staging_path(output, block.block_id, "acquisition.json"),
        block=block,
        freeze=freeze,
        confirmation_run_id=confirmation_run_id,
        adapter_sha256=adapter_sha256,
    )
    if canonical_sha256(acquisition_row) != canonical_sha256(
        block_value["acquisition"]
    ) or canonical_sha256(reader_runtime) != canonical_sha256(
        block_value["reader_runtime_receipt"]
    ):
        raise ContractError("completed block differs from its staged acquisition evidence")
    staged_trajectories: list[dict[str, Any]] = []
    for index, arm_name in enumerate(block.arm_order, start=1):
        arm = ProtocolCArm(arm_name)
        result, predictor_runtime = _load_trajectory_stage(
            _staging_path(output, block.block_id, f"trajectory_{index}_{arm_name}.json"),
            block=block,
            arm=arm,
            order_index=index,
            freeze=freeze,
            confirmation_run_id=confirmation_run_id,
            predictor_sha256=predictor_sha256,
            acquisition=acquisition,
            acquisition_row=acquisition_row,
        )
        if canonical_sha256(predictor_runtime) != canonical_sha256(
            block_value["predictor_runtime_receipt"]
        ):
            raise ContractError("completed block differs from its staged predictor receipt")
        staged_trajectories.append(
            trajectory_record(
                block,
                acquisition_row,
                result,
                arm_order_index=index,
            )
        )
    if canonical_sha256(staged_trajectories) != canonical_sha256(block_value["trajectories"]):
        raise ContractError("completed block differs from its staged trajectory evidence")


def _aggregate_blocks(
    output: Path,
    *,
    freeze: Mapping[str, Any],
    consumption: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    adapters, predictors = _frozen_model_maps(freeze)
    acquisitions: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    for block in build_run_schedule():
        seed = str(block.model_seed)
        path = _block_path(output, block.block_index, block.block_id)
        if not path.is_file():
            raise ContractError(f"registered run block is missing: {block.block_id}")
        value = _deep_read_block(
            path,
            block=block,
            freeze=freeze,
            confirmation_run_id=str(consumption["confirmation_run_id"]),
            adapter_sha256=adapters[seed],
            predictor_sha256=predictors[seed],
        )
        _validate_stages_against_block(
            output,
            block=block,
            block_value=value,
            freeze=freeze,
            confirmation_run_id=str(consumption["confirmation_run_id"]),
            adapter_sha256=adapters[seed],
            predictor_sha256=predictors[seed],
        )
        acquisitions.append(dict(value["acquisition"]))
        trajectories.extend(dict(row) for row in value["trajectories"])
    write_jsonl(output / "protocol_c_acquisitions.jsonl", acquisitions)
    write_jsonl(output / "protocol_c_trajectories.jsonl", trajectories)
    return acquisitions, trajectories


def command_audit_c(_args: argparse.Namespace) -> None:
    _emit(
        {
            "status": "PROTOCOL_C_READINESS_VALID",
            "scientific_config_sha256": scientific_config_sha256(),
            "scientific_implementation_sha256": protocol_c_implementation_sha256(),
            "topology": audit_protocol_c_topology(),
            "model_calls": 0,
            "result_claimed": False,
        }
    )


def command_freeze_c(args: argparse.Namespace) -> None:
    freeze = freeze_protocol_c(args.runtime, args.output)
    _emit(
        {
            "status": freeze["status"],
            "c_binding_id": freeze["c_binding_id"],
            "freeze": str(Path(args.output).resolve() / "protocol_c_freeze.json"),
            "root_manifest": str(Path(args.output).resolve() / "protocol_c_root_manifest.jsonl"),
        }
    )


def _command_run_c_locked(args: argparse.Namespace) -> None:
    freeze_path = Path(args.freeze)
    output = Path(args.output)
    _require_output_parent(freeze_path, output)
    freeze = validate_freeze(freeze_path)
    if (output / "protocol_c_confirmation_receipt.json").exists():
        raise ContractError("this Protocol C freeze already has a formal confirmation receipt")
    adapters, predictors = _frozen_model_maps(freeze)
    runtime = freeze["runtime"]
    environment = runtime.get("environment", {})
    if not isinstance(environment, Mapping):
        raise ContractError("frozen runtime environment notes must be an object")
    configured_device = args.device or environment.get("device")
    device = None if configured_device in (None, "auto") else str(configured_device)
    cache_dir = environment.get("cache_dir")
    startup_timeout = float(environment.get("reader_startup_timeout_seconds", 1800.0))
    config = load_config()
    reader_limits = config["reader_decoding"]
    lease_exists = Path(str(runtime["confirmation_lease_path"])).exists()
    if not lease_exists:
        _validate_new_confirmation_storage(output, freeze)
        _preflight_reader_loads(
            freeze,
            adapters=adapters,
            device=device,
            cache_dir=None if cache_dir is None else str(cache_dir),
            startup_timeout=startup_timeout,
            reader_limits=reader_limits,
        )
        _validate_new_confirmation_storage(output, freeze)
    _lease, lease_created = _confirmation_lease(output, freeze_path, freeze, create=True)
    consumption = _consumption(
        output,
        freeze_path,
        freeze,
        allow_create=lease_created,
    )
    _validate_incident_ledger_for_resume(
        output,
        c_binding_id=str(freeze["c_binding_id"]),
    )
    schedule = build_run_schedule()
    phase_journal_dir = Path(str(runtime["phase_journal_dir"]))
    _validate_phase_journal_file_set(
        output,
        phase_journal_dir,
        schedule,
        newly_claimed_lease=lease_created,
    )

    # Validate every pre-existing phase/block before issuing any new model call.
    for block in schedule:
        seed_text = str(block.model_seed)
        block_path = _block_path(output, block.block_index, block.block_id)
        _preflight_stage_state(
            output,
            phase_journal_dir,
            block,
            completed_block=block_path.exists(),
            c_binding_id=str(freeze["c_binding_id"]),
            confirmation_run_id=str(consumption["confirmation_run_id"]),
            adapter_sha256=adapters[seed_text],
            predictor_sha256=predictors[seed_text],
        )
        if block_path.exists():
            block_value = _deep_read_block(
                block_path,
                block=block,
                freeze=freeze,
                confirmation_run_id=str(consumption["confirmation_run_id"]),
                adapter_sha256=adapters[seed_text],
                predictor_sha256=predictors[seed_text],
            )
            _validate_stages_against_block(
                output,
                block=block,
                block_value=block_value,
                freeze=freeze,
                confirmation_run_id=str(consumption["confirmation_run_id"]),
                adapter_sha256=adapters[seed_text],
                predictor_sha256=predictors[seed_text],
            )

    for seed in (0, 1, 2):
        seed_text = str(seed)
        seed_blocks = tuple(block for block in schedule if block.model_seed == seed)
        missing: list[Any] = []
        for block in seed_blocks:
            path = _block_path(output, block.block_index, block.block_id)
            if not path.exists():
                missing.append(block)
        if not missing:
            continue

        predictor_path = runtime["conditioned_predictors"][seed_text]["path"]
        if file_sha256(predictor_path) != predictors[seed_text]:
            raise ContractError(f"predictor seed {seed} changed before execution")
        loaded = load_checkpoint(predictor_path, expected_sha256=predictors[seed_text])
        predictor = loaded.model.requires_grad_(False).eval()
        predictor_runtime = {
            "device": "cpu",
            "parameter_dtypes": sorted(
                {str(parameter.dtype) for parameter in predictor.parameters()}
            ),
            "training_mode": bool(predictor.training),
            "requires_grad_parameter_count": sum(
                parameter.requires_grad for parameter in predictor.parameters()
            ),
            "optimizer_steps": 0,
        }
        reader = _reader_for_seed(
            freeze,
            seed=seed_text,
            adapter_sha256=adapters[seed_text],
            device=device,
            cache_dir=None if cache_dir is None else str(cache_dir),
            startup_timeout=startup_timeout,
            reader_limits=reader_limits,
        )
        try:
            for block in missing:
                path = _block_path(output, block.block_index, block.block_id)
                try:
                    _validate_stage_prefix(output, block)
                    acquisition_path = _staging_path(output, block.block_id, "acquisition.json")
                    acquisition_intent_path = _intent_path(acquisition_path)
                    acquisition_external_path = _external_phase_path(
                        phase_journal_dir,
                        block,
                        acquisition_path,
                    )
                    acquisition_intent = _acquisition_intent_payload(
                        block,
                        c_binding_id=str(freeze["c_binding_id"]),
                        confirmation_run_id=str(consumption["confirmation_run_id"]),
                        adapter_sha256=adapters[seed_text],
                    )
                    if acquisition_path.exists():
                        _validate_phase_claim_pair(
                            acquisition_intent_path,
                            acquisition_external_path,
                            acquisition_intent,
                            output,
                        )
                        acquisition, acquisition_row, reader_runtime = _load_acquisition_stage(
                            acquisition_path,
                            block=block,
                            freeze=freeze,
                            confirmation_run_id=str(consumption["confirmation_run_id"]),
                            adapter_sha256=adapters[seed_text],
                        )
                    else:
                        acquisition = acquire_l1(
                            protocol_id=config["protocol_id"],
                            c_binding_id=str(freeze["c_binding_id"]),
                            root=materialize_protocol_c_root(block.root_id),
                            mapping=block.mapping,
                            model_seed=seed,
                            reader_adapter_tree_sha256=adapters[seed_text],
                            reader=reader,
                            expected_reader_prompt_sha256=str(
                                freeze["bindings"]["reader_prompt_sha256"]
                            ),
                            before_reader_query=partial(
                                _claim_phase_intent,
                                acquisition_intent_path,
                                acquisition_external_path,
                                acquisition_intent,
                                output,
                            ),
                        )
                        if not reader.load_receipts:
                            raise InfrastructureError("Reader worker lacks its frozen load receipt")
                        acquisition_row = acquisition_record(block, acquisition)
                        write_json(
                            acquisition_path,
                            {
                                "schema": "switchdoor-c-acquisition-stage-v1",
                                "c_binding_id": freeze["c_binding_id"],
                                "confirmation_run_id": consumption["confirmation_run_id"],
                                "block": block.to_dict(),
                                "reader_runtime_receipt": reader.load_receipts[-1],
                                "acquisition": acquisition_row,
                            },
                        )
                        _validate_phase_claim_pair(
                            acquisition_intent_path,
                            acquisition_external_path,
                            acquisition_intent,
                            output,
                        )
                        acquisition, acquisition_row, reader_runtime = _load_acquisition_stage(
                            acquisition_path,
                            block=block,
                            freeze=freeze,
                            confirmation_run_id=str(consumption["confirmation_run_id"]),
                            adapter_sha256=adapters[seed_text],
                        )

                    trajectory_results: list[Any] = []
                    predictor_receipts: list[dict[str, Any]] = []
                    for order_index, arm_value in enumerate(block.arm_order, start=1):
                        arm = ProtocolCArm(arm_value)
                        trajectory_path = _staging_path(
                            output,
                            block.block_id,
                            f"trajectory_{order_index}_{arm.value}.json",
                        )
                        trajectory_intent_path = _intent_path(trajectory_path)
                        trajectory_external_path = _external_phase_path(
                            phase_journal_dir,
                            block,
                            trajectory_path,
                        )
                        trajectory_intent = _trajectory_intent_payload(
                            block,
                            arm=arm,
                            order_index=order_index,
                            c_binding_id=str(freeze["c_binding_id"]),
                            confirmation_run_id=str(consumption["confirmation_run_id"]),
                            predictor_sha256=predictors[seed_text],
                        )
                        if trajectory_path.exists():
                            _validate_phase_claim_pair(
                                trajectory_intent_path,
                                trajectory_external_path,
                                trajectory_intent,
                                output,
                            )
                            result, staged_predictor_runtime = _load_trajectory_stage(
                                trajectory_path,
                                block=block,
                                arm=arm,
                                order_index=order_index,
                                freeze=freeze,
                                confirmation_run_id=str(consumption["confirmation_run_id"]),
                                predictor_sha256=predictors[seed_text],
                                acquisition=acquisition,
                                acquisition_row=acquisition_row,
                            )
                        else:
                            _claim_phase_intent(
                                trajectory_intent_path,
                                trajectory_external_path,
                                trajectory_intent,
                                output,
                            )
                            before = file_sha256(predictor_path)
                            result = run_arm_from_acquisition(
                                protocol_id=config["protocol_id"],
                                c_binding_id=str(freeze["c_binding_id"]),
                                root=materialize_protocol_c_root(block.root_id),
                                mapping=block.mapping,
                                model_seed=seed,
                                arm=arm,
                                acquisition=acquisition,
                                predictor=predictor,
                                predictor_checkpoint_sha256=predictors[seed_text],
                            )
                            after = file_sha256(predictor_path)
                            row = trajectory_record(
                                block,
                                acquisition_row,
                                result,
                                arm_order_index=order_index,
                            )
                            write_json(
                                trajectory_path,
                                {
                                    "schema": "switchdoor-c-trajectory-stage-v1",
                                    "c_binding_id": freeze["c_binding_id"],
                                    "confirmation_run_id": consumption["confirmation_run_id"],
                                    "block": block.to_dict(),
                                    "arm": arm.value,
                                    "arm_order_index": order_index,
                                    "predictor_checkpoint_sha256_before": before,
                                    "predictor_checkpoint_sha256_after": after,
                                    "predictor_runtime_receipt": predictor_runtime,
                                    "trajectory": row,
                                },
                            )
                            _validate_phase_claim_pair(
                                trajectory_intent_path,
                                trajectory_external_path,
                                trajectory_intent,
                                output,
                            )
                            result, staged_predictor_runtime = _load_trajectory_stage(
                                trajectory_path,
                                block=block,
                                arm=arm,
                                order_index=order_index,
                                freeze=freeze,
                                confirmation_run_id=str(consumption["confirmation_run_id"]),
                                predictor_sha256=predictors[seed_text],
                                acquisition=acquisition,
                                acquisition_row=acquisition_row,
                            )
                        trajectory_results.append(result)
                        predictor_receipts.append(staged_predictor_runtime)
                    if any(
                        canonical_sha256(receipt) != canonical_sha256(predictor_receipts[0])
                        for receipt in predictor_receipts[1:]
                    ):
                        raise ContractError("paired arms use different predictor runtime receipts")
                    value = block_record(
                        block,
                        acquisition,
                        trajectory_results,
                        confirmation_run_id=str(consumption["confirmation_run_id"]),
                        checkpoint_sha256_before=predictors[seed_text],
                        checkpoint_sha256_after=predictors[seed_text],
                        reader_runtime_receipt=reader_runtime,
                        predictor_runtime_receipt=predictor_receipts[0],
                    )
                    write_json(path, value)
                    _deep_read_block(
                        path,
                        block=block,
                        freeze=freeze,
                        confirmation_run_id=str(consumption["confirmation_run_id"]),
                        adapter_sha256=adapters[seed_text],
                        predictor_sha256=predictors[seed_text],
                    )
                except InfrastructureError as error:
                    _incident(
                        output,
                        block_id=block.block_id,
                        c_binding_id=str(freeze["c_binding_id"]),
                        classification="INFRASTRUCTURE_INCOMPLETE",
                        error=error,
                    )
                    raise
                except ContractError as error:
                    _incident(
                        output,
                        block_id=block.block_id,
                        c_binding_id=str(freeze["c_binding_id"]),
                        classification="CONTRACT_INVALID",
                        error=error,
                    )
                    raise
        finally:
            reader.close()
            del predictor, loaded
            gc.collect()

    _validate_complete_phase_claims(
        output,
        phase_journal_dir,
        freeze=freeze,
        confirmation_run_id=str(consumption["confirmation_run_id"]),
    )
    acquisitions, trajectories = _aggregate_blocks(
        output,
        freeze=freeze,
        consumption=consumption,
    )
    block_files = tuple((output / "blocks").glob("*.json"))
    stage_files = tuple((output / "staging").glob("*/*.json"))
    external_phase_files = tuple(phase_journal_dir.glob("*.json"))
    if len(block_files) != 384 or len(stage_files) != 2304 or len(external_phase_files) != 1152:
        raise ContractError("formal block/stage evidence denominator is incomplete")
    incident_count, incident_tree_sha256 = _incident_evidence(output)
    _incident_details(output, c_binding_id=str(freeze["c_binding_id"]))
    execution = {
        "schema": EXECUTION_SCHEMA,
        "status": "PROTOCOL_C_EXECUTION_COMPLETE",
        "c_binding_id": freeze["c_binding_id"],
        "confirmation_run_id": consumption["confirmation_run_id"],
        "acquisition_receipts": len(acquisitions),
        "trajectory_rows": len(trajectories),
        "l2_l3_level_rows": sum(len(row["levels"]) for row in trajectories),
        "block_receipts": len(block_files),
        "stage_and_intent_files": len(stage_files),
        "external_phase_claims": len(external_phase_files),
        "blocks_tree_sha256": tree_sha256(output / "blocks"),
        "staging_tree_sha256": tree_sha256(output / "staging"),
        "phase_journal_tree_sha256": tree_sha256(phase_journal_dir),
        "acquisitions_sha256": file_sha256(output / "protocol_c_acquisitions.jsonl"),
        "trajectories_sha256": file_sha256(output / "protocol_c_trajectories.jsonl"),
        "incidents_recorded": incident_count,
        "incidents_tree_sha256": incident_tree_sha256,
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }
    execution_path = output / "protocol_c_execution_receipt.json"
    if execution_path.exists():
        execution = _reuse_exact_completed_receipt(
            read_json(execution_path),
            execution,
            label="execution",
        )
    else:
        write_json(execution_path, execution)
    _emit(execution)


def command_run_c(args: argparse.Namespace) -> None:
    output = Path(args.output)
    with _exclusive_run_lock(output):
        _command_run_c_locked(args)


def _write_or_validate_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        if canonical_sha256(read_json(path)) != canonical_sha256(value):
            raise ContractError(f"existing formal artifact differs from recomputation: {path}")
    else:
        write_json(path, value)


def _reuse_exact_completed_receipt(
    existing: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    if (
        set(existing) != set(expected)
        or not isinstance(existing.get("completed_at_utc"), str)
        or not existing["completed_at_utc"]
    ):
        raise ContractError(f"existing {label} receipt schema changed")
    for field, expected_value in expected.items():
        if field != "completed_at_utc" and existing.get(field) != expected_value:
            raise ContractError(f"existing {label} receipt mismatch: {field}")
    return dict(existing)


def _write_text_atomic(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _unique_runtime_receipts(output: Path) -> dict[str, Any]:
    block_paths = sorted((output / "blocks").glob("*.json"))
    if len(block_paths) != 384:
        raise ContractError("formal server return lacks 384 verified block receipts")
    unique: dict[str, dict[str, dict[str, Any]]] = {
        "reader": {},
        "predictor": {},
    }
    for path in block_paths:
        block = read_json(path)
        for label, field in (
            ("reader", "reader_runtime_receipt"),
            ("predictor", "predictor_runtime_receipt"),
        ):
            receipt = block.get(field)
            if not isinstance(receipt, Mapping):
                raise ContractError(f"block runtime receipt is missing: {field}")
            identity = canonical_sha256(receipt)
            unique[label].setdefault(identity, dict(receipt))
    return {
        "verified_block_receipts": len(block_paths),
        "reader_unique_load_receipts": [
            {"receipt_sha256": identity, **receipt}
            for identity, receipt in sorted(unique["reader"].items())
        ],
        "predictor_unique_load_receipts": [
            {"receipt_sha256": identity, **receipt}
            for identity, receipt in sorted(unique["predictor"].items())
        ],
    }


def _render_server_return(
    score: Mapping[str, Any],
    receipt: Mapping[str, Any],
    freeze: Mapping[str, Any],
    execution: Mapping[str, Any],
    output: Path,
) -> str:
    primary = score["primary"]
    decision = score["decision"]
    denominator = score["fixed_denominator"]
    ci = primary["ci95"]
    arms = score["arms"]

    def compact(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)

    arm_rows: list[str] = []
    for arm in ("full_carry", "level_reset"):
        arm_score = arms[arm]
        arm_primary = arm_score["primary_cost"]
        completion = arm_score["l2_l3_completion"]
        counts = arm_score["raw_technical_event_counts_descriptive_only"]
        arm_rows.append(
            "| "
            f"{arm} | {arm_primary['root_mean']:.12g} | "
            f"{compact(arm_primary['root_bootstrap_ci95'])} | "
            f"{completion['root_mean']:.12g} | {counts['unknown_fallback_count']} | "
            f"{counts['predictor_no_plan_fallback_count']} |"
        )
    bindings = freeze["bindings"]
    upstream = bindings["upstream"]
    runtime = freeze["runtime"]
    artifacts = {
        "confirmation_lease": Path(runtime["confirmation_lease_path"]),
        "freeze": output / "protocol_c_freeze.json",
        "consumption": output / "protocol_c_consumption.json",
        "execution": output / "protocol_c_execution_receipt.json",
        "roots": output / "protocol_c_root_manifest.jsonl",
        "acquisitions": output / "protocol_c_acquisitions.jsonl",
        "trajectories": output / "protocol_c_trajectories.jsonl",
        "score": output / "protocol_c_score.json",
        "confirmation": output / "protocol_c_confirmation_receipt.json",
    }
    artifact_lines = "\n".join(
        f"- {role}：`{path}` (`{file_sha256(path)}`)" for role, path in artifacts.items()
    )
    phase_journal = Path(str(runtime["phase_journal_dir"]))
    topology = audit_protocol_c_topology()
    runtime_evidence = _unique_runtime_receipts(output)
    incident_details = _incident_details(output, c_binding_id=str(receipt["c_binding_id"]))
    resumed_blocks = sorted({row["block_id"] for row in incident_details})
    environment = runtime.get("environment", {})
    raw_log_paths = environment.get("log_paths", []) if isinstance(environment, Mapping) else []
    if isinstance(raw_log_paths, str):
        raw_log_paths = [raw_log_paths]
    scheduler_logs: list[dict[str, Any]] = []
    if isinstance(raw_log_paths, Sequence) and not isinstance(raw_log_paths, (str, bytes)):
        for value in raw_log_paths:
            if not isinstance(value, str) or not value:
                continue
            path = Path(value)
            row: dict[str, Any] = {
                "path": str(path),
                "exists_at_score_time": path.exists(),
                "scientific_validity_input": False,
            }
            if path.is_file():
                row.update({"kind": "file", "sha256": file_sha256(path)})
            elif path.is_dir():
                row.update({"kind": "directory"})
            else:
                row.update({"kind": "missing_or_other"})
            scheduler_logs.append(row)
    source_root = Path(__file__).resolve().parent
    source_evidence = {
        name: {
            "path": str(source_root / filename),
            "sha256": file_sha256(source_root / filename),
        }
        for name, filename in {
            "cli": "cli.py",
            "runner": "experiment.py",
            "scorer": "scoring.py",
        }.items()
    }
    score_evidence = {
        key: score[key]
        for key in (
            "status",
            "contrast",
            "fixed_denominator",
            "independent_unit",
            "primary",
            "decision",
            "arms",
            "reader_acquisition",
            "predictor_request_coverage",
            "primary_by_model_seed_diagnostic_only",
            "primary_by_mapping_diagnostic_only",
            "claim_boundary",
        )
    }
    upstream_evidence = {
        "artifact_paths": runtime["artifact_paths"],
        "artifact_sha256_by_role": bindings["upstream_artifact_sha256_by_role"],
        "upstream_scientific_identities": upstream,
        "reader_prompt_sha256": bindings["reader_prompt_sha256"],
        "base_model_identity": bindings["base_model_identity"],
        "reader_adapters": runtime["reader_adapters"],
        "conditioned_predictors": runtime["conditioned_predictors"],
        "protocol_c_topology": topology,
    }
    lifecycle_evidence = {
        "confirmation_lease": {
            "path": str(artifacts["confirmation_lease"]),
            "sha256": file_sha256(artifacts["confirmation_lease"]),
            "receipt": read_json(artifacts["confirmation_lease"]),
        },
        "consumption": read_json(artifacts["consumption"]),
        "execution": execution,
        "confirmation": receipt,
        "unresolved_invocation_intents": [],
        "incident_records": incident_details,
        "completed_blocks_with_prior_incident": resumed_blocks,
        "recovery_evidence": {
            "all_registered_blocks_deep_replayed": True,
            "all_registered_model_phase_claims_matched": True,
            "completed_blocks_with_prior_incident": resumed_blocks,
            "process_restart_count": "NOT_INFERRED",
        },
    }
    validity_evidence = {
        "status": "PASS_BY_SCORE_C_DEEP_REPLAY",
        "result_interpretable": True,
        "overlap_with_source_roots": topology["overlap_with_source_roots"],
        "checks": [
            "upstream_A_B_C0_identity_and_raw_route_closed",
            "fresh_root_D4_headroom_and_fixed_schedule",
            "mapping_twins_and_seed_checkpoint_pairing",
            "shared_acquisition_and_L2_start_between_arms",
            "reader_call_location_and_public_input_firewall",
            "conditioned_predictor_in_full_carry_and_zero_requests_in_reset",
            "prediction_fact_separation_and_real_transition_replay",
            "frozen_eval_zero_optimizer_and_checkpoint_identity",
            "fixed_denominator_failure_retention_and_root_first_analysis",
            "stage_block_claim_and_external_journal_consistency",
        ],
        "protocol_deviations": [],
        "unresolved_risks_within_registered_contract": [],
        "performance_gate_applied": False,
    }

    def file_evidence(path: Path) -> dict[str, Any]:
        payload = path.read_bytes()
        return {
            "path": str(path),
            "bytes": len(payload),
            "lines": len(payload.splitlines()),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    artifact_registry = {role: file_evidence(path) for role, path in artifacts.items()}
    artifact_registry.update(
        {
            "blocks": {
                "path": str(output / "blocks"),
                "files": execution["block_receipts"],
                "tree_sha256": execution["blocks_tree_sha256"],
            },
            "staging": {
                "path": str(output / "staging"),
                "files": execution["stage_and_intent_files"],
                "tree_sha256": execution["staging_tree_sha256"],
            },
            "phase_journal": {
                "path": str(phase_journal),
                "files": execution["external_phase_claims"],
                "tree_sha256": execution["phase_journal_tree_sha256"],
            },
            "incident_ledger": {
                "path": str(output / "incidents"),
                "files": execution.get("incidents_recorded", 0),
                "tree_sha256": execution.get("incidents_tree_sha256"),
                "records": incident_details,
            },
            "scheduler_logs_nonbinding": scheduler_logs,
        }
    )

    def evidence_json(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

    return f"""# SwitchDoor Protocol C 服务器正式回传

状态：`{receipt["status"]}`<br>
scorer 状态：`{score["status"]}`<br>
`c_binding_id`：`{receipt["c_binding_id"]}`<br>
`confirmation_run_id`：`{receipt["confirmation_run_id"]}`

本文件由 `score-c` 从深度重放后的机器工件自动生成；没有人工覆盖或另算数值。

## 冻结身份与上游闭合

- Protocol C config SHA-256：`{bindings["scientific_config_sha256"]}`
- Protocol C implementation SHA-256：`{bindings["scientific_implementation_sha256"]}`
- runner/scorer 源码与身份：`{compact(source_evidence)}`
- run schedule SHA-256：`{bindings["run_schedule_sha256"]}`
- root manifest SHA-256：`{bindings["root_manifest_sha256"]}`
- base model identity：`{bindings["base_model_identity"]}`
- Experiment A freeze ID：`{upstream["a_freeze_id"]}`
- Experiment B semantic-space SHA-256：`{upstream["b_semantic_space_sha256"]}`
- C0 binding ID：`{upstream["c0_binding_id"]}`
- Reader adapter hashes by seed：`{compact(bindings["reader_adapter_tree_sha256_by_seed"])}`
- conditioned predictor hashes by seed：`{compact(bindings["conditioned_predictor_sha256_by_seed"])}`

## 固定分母

- canonical roots：{denominator["canonical_roots"]}
- L1 acquisition receipts：{denominator["acquisition_receipts"]}
- trajectories：{denominator["trajectory_rows"]}
- L2/L3 level rows：{denominator["l2_l3_level_rows"]}
- 独立统计单位：`canonical_base_root`，n={primary["independent_roots_n"]}
- 分母闭合：`{denominator["closed"]}`
- Full Carry trajectories：{arms["full_carry"]["primary_cost"]["registered_cells"]}
- Level Reset trajectories：{arms["level_reset"]["primary_cost"]["registered_cells"]}
- 与 A/C0 canonical root + D4 orbit overlap：{topology["overlap_with_source_roots"]}

所有登记行均经过 raw JSON reconstruction、确定性环境/控制器/predictor-response replay 与冻结
provenance 校验；基础设施缺失没有被伪造成模型结果。

## 预注册主结果

- contrast：`{score["contrast"]}`
- root-first paired mean：{primary["mean_paired_difference"]:.12g}
- 95% paired root bootstrap CI：[{ci[0]:.12g}, {ci[1]:.12g}]
- bootstrap draws：{primary["bootstrap_draws"]}
- bootstrap seed：{primary["bootstrap_seed"]}
- CI lower bound > 0：{decision["ci_lower_bound_greater_than_zero"]}
- 每个 mapping × seed predictor request coverage：{decision["each_mapping_seed_has_full_carry_predictor_request"]}
- 预注册支持规则满足：{decision["primary_support_rule_satisfied"]}
- performance 不是有效性或停止门：{decision["performance_is_not_a_validity_or_run_stopping_gate"]}
- 解释：`{decision["interpretation"]}`

负、零或不确定结果同样是正式结果；没有应用 performance early stop。

## 逐臂结果与预注册诊断

| arm | root-level penalized cost | root-first 95% CI | L2/L3 completion | UNKNOWN fallback events | predictor-no-plan fallback events |
|---|---:|---:|---:|---:|---:|
{chr(10).join(arm_rows)}

- Reader outcome counts：`{compact(score["reader_acquisition"]["outcome_counts"])}`
- predictor request coverage：`{compact(score["predictor_request_coverage"])}`
- Full Carry technical event counts：`{compact(arms["full_carry"]["raw_technical_event_counts_descriptive_only"])}`
- Level Reset technical event counts：`{compact(arms["level_reset"]["raw_technical_event_counts_descriptive_only"])}`
- by-seed paired diagnostic：`{compact(score["primary_by_model_seed_diagnostic_only"])}`
- by-mapping paired diagnostic：`{compact(score["primary_by_mapping_diagnostic_only"])}`
- three-level completion：`{compact({arm: arms[arm]["three_level_completion"] for arm in arms})}`
- episode failure：`{compact({arm: arms[arm]["episode_failure"] for arm in arms})}`
- first-effective-switch alignment：`{compact({arm: arms[arm]["first_effective_switch_alignment"] for arm in arms})}`
- action-cap level rate：`{compact({arm: arms[arm]["action_cap_level_rate"] for arm in arms})}`
- encountered predictor effect exact：`{compact({arm: arms[arm]["encountered_predictor_effect_exact"] for arm in arms})}`

技术 event counts 仅为描述性诊断，不扩大独立统计单位 `n=64`。

## 环境、恢复与 incidents

- frozen runtime environment：`{compact(runtime.get("environment", {}))}`
- actual Reader/predictor device、dtype 与 frozen/eval receipts：见下方 `runtime_evidence`
- engineering adaptations：`{compact(runtime.get("environment", {}).get("runtime_notes", "NONE"))}`
- protocol deviations：`NONE`
- infrastructure incidents recorded：{execution.get("incidents_recorded", 0)}
- incident ledger tree SHA-256：`{execution.get("incidents_tree_sha256")}`
- completed blocks with prior incident：`{compact(resumed_blocks) if resumed_blocks else "NONE"}`
- incident records：`{compact(incident_details) if incident_details else "NONE"}`
- scheduler logs (optional, non-binding)：`{compact(scheduler_logs) if scheduler_logs else "NONE"}`
- consumption status：`PROTOCOL_C_CONFIRMATION_STARTED`
- execution status：`{execution["status"]}`
- `blocks/` 与 `staging/` 已保留，用于证明原子阶段恢复、frozen/eval receipts 与 checkpoint 前后身份。
- persistent phase journal：`{phase_journal}`（1152 claims，tree SHA-256 `{execution["phase_journal_tree_sha256"]}`）
- unresolved invocation intents：`NONE`

## 机器工件

{artifact_lines}
- block receipts：`{output / "blocks"}`（384 个）
- atomic stages：`{output / "staging"}`（384 acquisitions + 768 arms）
- persistent phase claims：`{phase_journal}`（1152 个）
- incident ledger：`{output / "incidents"}`（若无 incident 可不存在）

## 结论边界

### 观察到什么

主差、CI、两臂结果与全部模型失败计数以本文件的 `score_evidence` 原样记录为准。

### 支持什么

`primary_support_rule_satisfied={decision["primary_support_rule_satisfied"]}`；解释为
`{decision["interpretation"]}`。

### 不支持什么

{score["claim_boundary"]}

## Canonical JSON evidence

以下 JSON 不是第二套计算：科学结果逐字段复制自 `protocol_c_score.json`；provenance 来自 immutable
freeze、lease、consumption、execution/confirmation receipts、深度验证后的 block runtime receipts
与 topology audit。

### score_evidence

```json
{evidence_json(score_evidence)}
```

### upstream_and_topology_evidence

```json
{evidence_json(upstream_evidence)}
```

### validity_evidence

```json
{evidence_json(validity_evidence)}
```

### lifecycle_evidence

```json
{evidence_json(lifecycle_evidence)}
```

### runtime_evidence

```json
{evidence_json(runtime_evidence)}
```

### artifact_registry

```json
{evidence_json(artifact_registry)}
```
"""


def command_score_c(args: argparse.Namespace) -> None:
    freeze_path = Path(args.freeze)
    output = Path(args.output)
    _require_output_parent(freeze_path, output)
    freeze = validate_freeze(freeze_path)
    _confirmation_lease(output, freeze_path, freeze, create=False)
    consumption_path = output / "protocol_c_consumption.json"
    if not consumption_path.is_file():
        raise ContractError("Protocol C has not been consumed by run-c")
    consumption = _consumption(output, freeze_path, freeze, allow_create=False)
    execution_path = output / "protocol_c_execution_receipt.json"
    if not execution_path.is_file():
        raise ContractError("Protocol C execution is incomplete")
    execution = read_json(execution_path)
    _validate_complete_phase_claims(
        output,
        Path(str(freeze["runtime"]["phase_journal_dir"])),
        freeze=freeze,
        confirmation_run_id=str(consumption["confirmation_run_id"]),
    )
    acquisitions, trajectories = _aggregate_blocks(
        output,
        freeze=freeze,
        consumption=consumption,
    )
    acquisition_path = output / "protocol_c_acquisitions.jsonl"
    trajectory_path = output / "protocol_c_trajectories.jsonl"
    incident_count, incident_tree_sha256 = _incident_evidence(output)
    if (
        set(execution) != EXECUTION_RECEIPT_FIELDS
        or not isinstance(execution.get("completed_at_utc"), str)
        or not execution["completed_at_utc"]
        or execution.get("schema") != EXECUTION_SCHEMA
        or execution.get("status") != "PROTOCOL_C_EXECUTION_COMPLETE"
        or execution.get("c_binding_id") != freeze["c_binding_id"]
        or execution.get("confirmation_run_id") != consumption["confirmation_run_id"]
        or execution.get("acquisition_receipts") != 384
        or execution.get("trajectory_rows") != 768
        or execution.get("l2_l3_level_rows") != 1536
        or execution.get("block_receipts") != 384
        or execution.get("stage_and_intent_files") != 2304
        or execution.get("external_phase_claims") != 1152
        or execution.get("acquisitions_sha256") != file_sha256(acquisition_path)
        or execution.get("trajectories_sha256") != file_sha256(trajectory_path)
        or execution.get("blocks_tree_sha256") != tree_sha256(output / "blocks")
        or execution.get("staging_tree_sha256") != tree_sha256(output / "staging")
        or execution.get("phase_journal_tree_sha256")
        != tree_sha256(Path(str(freeze["runtime"]["phase_journal_dir"])))
        or execution.get("incidents_recorded") != incident_count
        or execution.get("incidents_tree_sha256") != incident_tree_sha256
    ):
        raise ContractError("Protocol C execution receipt differs from complete raw artifacts")
    _incident_details(output, c_binding_id=str(freeze["c_binding_id"]))
    adapters, predictors = _frozen_model_maps(freeze)
    predictor_paths = {
        seed: str(value["path"])
        for seed, value in freeze["runtime"]["conditioned_predictors"].items()
    }
    score = score_protocol_c(
        acquisitions,
        trajectories,
        expected_c_binding_id=str(freeze["c_binding_id"]),
        expected_reader_adapter_by_seed=adapters,
        expected_predictor_by_seed=predictors,
        expected_predictor_path_by_seed=predictor_paths,
    )
    score["confirmation_run_id"] = consumption["confirmation_run_id"]
    score["acquisitions_sha256"] = file_sha256(acquisition_path)
    score["trajectories_sha256"] = file_sha256(trajectory_path)
    score_path = output / "protocol_c_score.json"
    _write_or_validate_json(score_path, score)
    receipt = {
        "schema": CONFIRMATION_SCHEMA,
        "status": "PROTOCOL_C_CONFIRMATION_COMPLETE",
        "c_binding_id": freeze["c_binding_id"],
        "confirmation_run_id": consumption["confirmation_run_id"],
        "freeze_sha256": file_sha256(freeze_path),
        "root_manifest_sha256": freeze["bindings"]["root_manifest_sha256"],
        "consumption_sha256": file_sha256(consumption_path),
        "execution_receipt_sha256": file_sha256(execution_path),
        "phase_journal_tree_sha256": execution["phase_journal_tree_sha256"],
        "acquisition_receipts": len(acquisitions),
        "trajectory_rows": len(trajectories),
        "l2_l3_level_rows": sum(len(row["levels"]) for row in trajectories),
        "acquisitions_sha256": file_sha256(acquisition_path),
        "trajectories_sha256": file_sha256(trajectory_path),
        "score_sha256": file_sha256(score_path),
        "scientific_config_sha256": freeze["bindings"]["scientific_config_sha256"],
        "scientific_implementation_sha256": freeze["bindings"]["scientific_implementation_sha256"],
        "incidents_recorded": execution.get("incidents_recorded", 0),
        "incidents_tree_sha256": execution.get("incidents_tree_sha256"),
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }
    receipt_path = output / "protocol_c_confirmation_receipt.json"
    if receipt_path.exists():
        receipt = _reuse_exact_completed_receipt(
            read_json(receipt_path),
            receipt,
            label="confirmation",
        )
    else:
        write_json(receipt_path, receipt)
    return_path = output / "PROTOCOL_C_SERVER_RETURN.zh.md"
    rendered = _render_server_return(score, receipt, freeze, execution, output.resolve())
    if return_path.exists() and return_path.read_text(encoding="utf-8") != rendered:
        raise ContractError("existing human return differs from score/receipt generation")
    if not return_path.exists():
        _write_text_atomic(return_path, rendered)
    _emit(receipt)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-c",
        description="Frozen SwitchDoor single-task Protocol C lifecycle",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit-c", help="audit config, topology, and schedule")
    audit.set_defaults(function=command_audit_c)
    freeze = commands.add_parser("freeze-c", help="bind A/B/C0 artifacts before model calls")
    freeze.add_argument("--runtime", required=True)
    freeze.add_argument("--output", required=True)
    freeze.set_defaults(function=command_freeze_c)
    run = commands.add_parser("run-c", help="run or resume the fixed 384 paired blocks")
    run.add_argument("--freeze", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--device")
    run.set_defaults(function=command_run_c)
    score = commands.add_parser("score-c", help="deep-replay and score the closed denominator")
    score.add_argument("--freeze", required=True)
    score.add_argument("--output", required=True)
    score.set_defaults(function=command_score_c)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except (ContractError, InfrastructureError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
