"""Strict two-phase orchestration with dependency-injected server actions.

The scientific order is fixed, while CUDA placement, scheduler launch, and
filesystem layout remain environment concerns.  A server adapter supplies one
callable per stage; missing integration fails closed instead of guessing.
"""

from __future__ import annotations

import hashlib
import fcntl
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence

from .artifacts import (
    RunArtifacts,
    atomic_write_json,
    canonical_json_text,
    compute_release_signature,
    hash_named_files,
    read_json,
    sha256_bytes,
    sha256_file as artifact_sha256_file,
    utc_now,
)
from .protocol import sha256_file
from .reporting import write_blocker_markdown


class OrchestrationError(RuntimeError):
    pass


class StageBlocked(OrchestrationError):
    """A gate or environment contract prevents the next formal stage."""


@dataclass(frozen=True, slots=True)
class StageOutcome:
    output_paths: dict[str, Path]
    details: dict[str, Any] = field(default_factory=dict)
    state_updates: dict[str, Any] = field(default_factory=dict)
    input_hashes: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class StageContext:
    protocol: Mapping[str, Any]
    server: Mapping[str, Any]
    project_root: Path
    protocol_path: Path
    server_path: Path
    phase_root: Path
    runtime_facts: Mapping[str, Any]
    shared: MutableMapping[str, Any]

    def output_path(self, stage: str, name: str) -> Path:
        return self.phase_root / "stage_outputs" / stage / name


StageHandler = Callable[[StageContext], StageOutcome]


def split_formal_order(protocol: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    order = tuple(str(item) for item in protocol["execution"]["formal_order"])
    try:
        freeze_index = order.index("FREEZE_RELEASE")
    except ValueError as exc:
        raise OrchestrationError("formal order does not contain FREEZE_RELEASE") from exc
    pre_release = order[: freeze_index + 1]
    formal = order[freeze_index + 1 :]
    if not formal or formal[0] != "STAGE_A_FROZEN":
        raise OrchestrationError("STAGE_A_FROZEN must immediately follow release freeze")
    return pre_release, formal


def compute_preparation_signature(
    *,
    protocol_path: Path,
    server_path: Path,
    scientific_input_hashes: Mapping[str, str],
    scientific_source_paths: Mapping[str, str],
) -> str:
    """Bind preparatory resume to protocol, inputs, and environment overlay."""

    payload = {
        "schema_version": 1,
        "protocol_sha256": sha256_file(protocol_path),
        "server_sha256": sha256_file(server_path),
        "scientific_input_hashes": dict(sorted(scientific_input_hashes.items())),
        "scientific_source_paths": dict(sorted(scientific_source_paths.items())),
    }
    return sha256_bytes(canonical_json_text(payload).encode("utf-8"))


def validate_prepared_artifact_inventory(
    artifact_manifest_path: Path,
) -> dict[str, Any]:
    """Re-hash the exact prepared tree, rejecting extras and all symlinks."""

    manifest_path = artifact_manifest_path.resolve(strict=True)
    if (
        manifest_path.name != "artifact_manifest.json"
        or manifest_path.parent.name != "manifests"
    ):
        raise OrchestrationError("artifact manifest has an unexpected location")
    prepared_root = manifest_path.parent.parent.resolve(strict=True)
    inventory = read_json(manifest_path)
    if set(inventory) != {"schema_version", "files"} or inventory["schema_version"] != 1:
        raise OrchestrationError("artifact manifest schema changed")
    files = inventory["files"]
    if not isinstance(files, dict) or not files:
        raise OrchestrationError("artifact manifest file inventory is empty")
    expected: dict[str, str] = {}
    for raw_relative, digest in files.items():
        if not isinstance(raw_relative, str):
            raise OrchestrationError("artifact manifest path is not text")
        relative = Path(raw_relative)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
            or relative.as_posix() == "manifests/artifact_manifest.json"
        ):
            raise OrchestrationError(f"unsafe prepared artifact path: {raw_relative}")
        if not isinstance(digest, str) or len(digest) != 64:
            raise OrchestrationError("prepared artifact digest is not SHA-256")
        expected[relative.as_posix()] = digest
    actual_paths: dict[str, Path] = {}
    for path in sorted(prepared_root.rglob("*")):
        if path.is_symlink():
            raise OrchestrationError(f"prepared release contains symlink: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise OrchestrationError(f"unsupported prepared release entry: {path}")
        if path == manifest_path:
            continue
        actual_paths[path.relative_to(prepared_root).as_posix()] = path
    if set(actual_paths) != set(expected):
        missing = sorted(set(expected) - set(actual_paths))
        extra = sorted(set(actual_paths) - set(expected))
        raise OrchestrationError(
            f"prepared artifact inventory differs: missing={missing}, extra={extra}"
        )
    for relative, path in actual_paths.items():
        if sha256_file(path) != expected[relative]:
            raise OrchestrationError(
                f"prepared artifact changed after manifest: {relative}"
            )
    return {
        "prepared_root": str(prepared_root),
        "file_count": len(expected),
        "artifact_manifest_sha256": sha256_file(manifest_path),
    }


def create_release_lock(
    *,
    path: Path,
    protocol: Mapping[str, Any],
    protocol_path: Path,
    scientific_input_hashes: Mapping[str, str],
    scientific_source_paths: Mapping[str, Path],
    prepared_manifest_path: Path,
    artifact_manifest_path: Path,
    lora_target_lock_path: Path,
    processor_interface_lock_path: Path,
    model_asset_manifest_path: Path,
) -> dict[str, Any]:
    """Create the immutable boundary consumed by every formal model stage."""

    if path.exists():
        raise FileExistsError(f"refusing to overwrite release lock: {path}")
    inventory_audit = validate_prepared_artifact_inventory(artifact_manifest_path)
    prepared_root = Path(inventory_audit["prepared_root"])
    try:
        path.resolve().relative_to(prepared_root)
    except ValueError:
        pass
    else:
        raise OrchestrationError(
            "release lock output must be outside the immutable prepared tree"
        )
    if prepared_manifest_path.resolve(strict=True) != (
        prepared_root / "manifests" / "dataset_manifest.json"
    ).resolve(strict=True):
        raise OrchestrationError(
            "dataset manifest and artifact manifest do not share one prepared root"
        )
    if set(scientific_input_hashes) != set(scientific_source_paths):
        raise OrchestrationError(
            "every scientific input hash requires an explicit source path"
        )
    provenance = protocol.get("provenance")
    if not isinstance(provenance, Mapping):
        raise OrchestrationError("protocol provenance is missing at release freeze")
    provenance_label = provenance.get("decision_record")
    provenance_hash = provenance.get("decision_record_sha256")
    if (
        not isinstance(provenance_label, str)
        or not isinstance(provenance_hash, str)
        or scientific_input_hashes.get(provenance_label) != provenance_hash
        or provenance_label not in scientific_source_paths
    ):
        raise OrchestrationError(
            "protocol-bound provenance is absent or changed at release freeze"
        )
    expected_provenance_source = (
        protocol_path.resolve(strict=True).parent.parent / provenance_label
    ).resolve(strict=True)
    if (
        scientific_source_paths[provenance_label].resolve(strict=True)
        != expected_provenance_source
    ):
        raise OrchestrationError(
            "protocol-bound provenance does not come from this repository checkout"
        )
    source_records: list[dict[str, str]] = []
    for label, expected_hash in sorted(scientific_input_hashes.items()):
        source = scientific_source_paths[label].resolve(strict=True)
        actual_hash = sha256_file(source)
        if actual_hash != expected_hash:
            raise OrchestrationError(f"scientific input changed before freeze: {label}")
        source_records.append(
            {
                "label": label,
                "path": str(source),
                "sha256": actual_hash,
            }
        )
    extended_inputs = dict(scientific_input_hashes)
    extended_inputs["prepared/artifact_manifest.json"] = sha256_file(
        artifact_manifest_path
    )
    extended_inputs["model/processor_interface_lock.json"] = sha256_file(
        processor_interface_lock_path
    )
    extended_inputs["model/model_asset_manifest.json"] = sha256_file(
        model_asset_manifest_path
    )
    signature = compute_release_signature(
        protocol_id=str(protocol["protocol_id"]),
        protocol_sha256=sha256_file(protocol_path),
        scientific_input_hashes=extended_inputs,
        prepared_manifest_sha256=sha256_file(prepared_manifest_path),
        lora_target_lock_sha256=sha256_file(lora_target_lock_path),
    )
    payload = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "release_signature": signature,
        "protocol_sha256": sha256_file(protocol_path),
        "scientific_input_hashes": dict(sorted(extended_inputs.items())),
        "scientific_source_records": source_records,
        "adapter_sources": [
            record
            for record in source_records
            if record["label"].startswith("server_adapter/")
        ],
        "prepared_manifest": {
            "path": str(prepared_manifest_path),
            "sha256": sha256_file(prepared_manifest_path),
        },
        "artifact_manifest": {
            "path": str(artifact_manifest_path),
            "sha256": sha256_file(artifact_manifest_path),
        },
        "lora_target_lock": {
            "path": str(lora_target_lock_path),
            "sha256": sha256_file(lora_target_lock_path),
        },
        "processor_interface_lock": {
            "path": str(processor_interface_lock_path),
            "sha256": sha256_file(processor_interface_lock_path),
        },
        "model_asset_manifest": {
            "path": str(model_asset_manifest_path),
            "sha256": sha256_file(model_asset_manifest_path),
        },
        "created_at_utc": utc_now(),
        "prepared_inventory_audit": inventory_audit,
    }
    atomic_write_json(path, payload)
    return payload


def validate_release_lock(
    path: Path,
    *,
    protocol: Mapping[str, Any],
    protocol_path: Path,
) -> dict[str, Any]:
    value = read_json(path)
    required_fields = {
        "schema_version",
        "protocol_id",
        "release_signature",
        "protocol_sha256",
        "scientific_input_hashes",
        "scientific_source_records",
        "adapter_sources",
        "prepared_manifest",
        "artifact_manifest",
        "lora_target_lock",
        "processor_interface_lock",
        "model_asset_manifest",
        "created_at_utc",
        "prepared_inventory_audit",
    }
    if set(value) != required_fields or value.get("schema_version") != 1:
        raise OrchestrationError("release lock schema changed")
    if value.get("protocol_id") != protocol["protocol_id"]:
        raise OrchestrationError("release lock protocol ID mismatch")
    if value.get("protocol_sha256") != sha256_file(protocol_path):
        raise OrchestrationError("protocol changed after release freeze")
    scientific = value.get("scientific_input_hashes")
    if not isinstance(scientific, dict):
        raise OrchestrationError("release scientific input hashes are missing")
    source_records = value.get("scientific_source_records")
    if not isinstance(source_records, list) or not source_records:
        raise OrchestrationError("release has no scientific source records")
    source_by_label: dict[str, dict[str, str]] = {}
    for raw_record in source_records:
        if not isinstance(raw_record, dict) or set(raw_record) != {
            "label",
            "path",
            "sha256",
        }:
            raise OrchestrationError("scientific source record schema changed")
        record = {key: str(value) for key, value in raw_record.items()}
        label = record["label"]
        if label in source_by_label:
            raise OrchestrationError(f"duplicate scientific source label: {label}")
        source = Path(record["path"])
        if not source.is_absolute() or not source.is_file():
            raise OrchestrationError(f"scientific source is missing: {label}")
        actual_hash = sha256_file(source)
        if actual_hash != record["sha256"] or scientific.get(label) != actual_hash:
            raise OrchestrationError(f"scientific source changed after freeze: {label}")
        source_by_label[label] = record
    provenance = protocol.get("provenance")
    if not isinstance(provenance, Mapping):
        raise OrchestrationError("protocol provenance is missing")
    provenance_label = provenance.get("decision_record")
    provenance_hash = provenance.get("decision_record_sha256")
    if not isinstance(provenance_label, str) or not isinstance(
        provenance_hash,
        str,
    ):
        raise OrchestrationError("protocol provenance binding is invalid")
    provenance_record = source_by_label.get(provenance_label)
    expected_provenance_source = (
        protocol_path.resolve(strict=True).parent.parent / provenance_label
    ).resolve(strict=True)
    if (
        provenance_record is None
        or provenance_record["sha256"] != provenance_hash
        or scientific.get(provenance_label) != provenance_hash
        or Path(provenance_record["path"]).resolve(strict=True)
        != expected_provenance_source
    ):
        raise OrchestrationError(
            "release does not contain exactly one protocol-bound provenance record"
        )
    independent_records = {
        "prepared/artifact_manifest.json",
        "model/processor_interface_lock.json",
        "model/model_asset_manifest.json",
    }
    if set(scientific) != set(source_by_label) | independent_records:
        raise OrchestrationError(
            "release scientific hashes are not fully backed by source records"
        )
    adapters = value.get("adapter_sources")
    expected_adapters = [
        record
        for record in source_records
        if str(record["label"]).startswith("server_adapter/")
    ]
    if adapters != expected_adapters or not expected_adapters:
        raise OrchestrationError("release adapter source records are missing or changed")
    for key in (
        "prepared_manifest",
        "artifact_manifest",
        "lora_target_lock",
        "processor_interface_lock",
        "model_asset_manifest",
    ):
        record = value.get(key)
        if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
            raise OrchestrationError(f"release lock is missing {key}")
        record_path = Path(str(record.get("path", "")))
        if not record_path.is_file() or sha256_file(record_path) != record.get("sha256"):
            raise OrchestrationError(f"release input changed: {key}")
    independent_bindings = {
        "prepared/artifact_manifest.json": "artifact_manifest",
        "model/processor_interface_lock.json": "processor_interface_lock",
        "model/model_asset_manifest.json": "model_asset_manifest",
    }
    for scientific_label, record_key in independent_bindings.items():
        if scientific.get(scientific_label) != value[record_key]["sha256"]:
            raise OrchestrationError(
                f"release scientific hash is not bound to {record_key}"
            )
    inventory_audit = validate_prepared_artifact_inventory(
        Path(str(value["artifact_manifest"]["path"]))
    )
    if value.get("prepared_inventory_audit") != inventory_audit:
        raise OrchestrationError("prepared inventory audit differs from release freeze")
    expected = compute_release_signature(
        protocol_id=str(protocol["protocol_id"]),
        protocol_sha256=str(value["protocol_sha256"]),
        scientific_input_hashes=value["scientific_input_hashes"],
        prepared_manifest_sha256=value["prepared_manifest"]["sha256"],
        lora_target_lock_sha256=value["lora_target_lock"]["sha256"],
    )
    if expected != value.get("release_signature"):
        raise OrchestrationError("release signature is internally inconsistent")
    return value


class StrictStageRunner:
    """Execute one already-signed phase and write one immutable receipt per stage."""

    def __init__(
        self,
        *,
        context: StageContext,
        phase_signature: str,
        ordered_stages: Sequence[str],
        handlers: Mapping[str, StageHandler],
    ) -> None:
        self.context = context
        self.phase_signature = phase_signature
        self.ordered_stages = tuple(ordered_stages)
        self.handlers = dict(handlers)
        self._initial_shared = dict(context.shared)
        self.store = RunArtifacts(
            root=context.phase_root,
            protocol_id=str(context.protocol["protocol_id"]),
            release_signature=phase_signature,
            formal_order=self.ordered_stages,
        )
        self.state_path = context.phase_root / "shared_state.json"

    def _state_snapshot_path(self, stage: str) -> Path:
        return self.context.phase_root / "state_snapshots" / f"{stage}.json"

    def _load_state(self) -> None:
        completed = self.store.completed_stages()
        snapshots = self.context.phase_root / "state_snapshots"
        existing = (
            {path.stem for path in snapshots.glob("*.json")}
            if snapshots.exists()
            else set()
        )
        if existing != set(completed):
            raise OrchestrationError(
                "state snapshot set differs from completed stage receipts"
            )
        if not completed:
            if self.state_path.exists():
                raise OrchestrationError(
                    "shared_state exists without a completed stage receipt"
                )
            self.context.shared.clear()
            self.context.shared.update(self._initial_shared)
            return
        snapshot = read_json(self._state_snapshot_path(completed[-1]))
        if not self.state_path.is_file() or read_json(self.state_path) != snapshot:
            raise OrchestrationError(
                "active shared_state differs from the last signed stage snapshot"
            )
        if snapshot.get("phase_signature") != self.phase_signature:
            raise OrchestrationError("shared state signature mismatch")
        if snapshot.get("completed_stage") != completed[-1]:
            raise OrchestrationError("shared state stage mismatch")
        shared = snapshot.get("shared")
        if not isinstance(shared, dict):
            raise OrchestrationError("shared state is invalid")
        self.context.shared.clear()
        self.context.shared.update(shared)

    def _reconcile_orphan_state_snapshot(self) -> None:
        """Archive the one crash shape between state commit and receipt commit.

        A stage handler can finish and ``_save_state`` can durably write both
        state files immediately before the process dies while writing its
        receipt.  On an explicit resume, exactly one snapshot for the unique
        next stage is therefore a recoverable transaction orphan.  We archive
        (never delete) that snapshot and the active shared state, write a
        content-hashed recovery record, and restore the last receipted state.

        Missing completed snapshots, multiple extras, or an orphan for any
        stage other than the unique next stage remain fail-closed.
        """

        completed = self.store.completed_stages()
        snapshots_dir = self.context.phase_root / "state_snapshots"
        existing_paths = (
            {path.stem: path for path in snapshots_dir.glob("*.json")}
            if snapshots_dir.exists()
            else {}
        )
        completed_set = set(completed)
        missing = completed_set - set(existing_paths)
        extras = set(existing_paths) - completed_set
        if missing:
            raise OrchestrationError(
                f"completed stages are missing state snapshots: {sorted(missing)}"
            )
        if not extras:
            return
        next_stage = self.store.next_stage()
        if next_stage is None or extras != {next_stage}:
            raise OrchestrationError(
                "state snapshot extras are not the unique next-stage crash orphan: "
                f"{sorted(extras)}"
            )
        orphan_path = existing_paths[next_stage]
        orphan = read_json(orphan_path)
        if (
            orphan.get("schema_version") != 1
            or orphan.get("phase_signature") != self.phase_signature
            or orphan.get("completed_stage") != next_stage
            or not isinstance(orphan.get("shared"), dict)
        ):
            raise OrchestrationError("next-stage orphan state snapshot is invalid")

        active_state: dict[str, Any] | None = None
        if self.state_path.exists():
            active_state = read_json(self.state_path)
            last_completed = (
                read_json(self._state_snapshot_path(completed[-1]))
                if completed
                else None
            )
            if active_state != orphan and active_state != last_completed:
                raise OrchestrationError(
                    "active shared_state is neither the orphan nor last completed state"
                )

        orphan_sha256 = artifact_sha256_file(orphan_path)
        active_sha256 = (
            artifact_sha256_file(self.state_path)
            if self.state_path.is_file()
            else None
        )
        recovery_id = sha256_bytes(
            canonical_json_text(
                {
                    "phase_signature": self.phase_signature,
                    "stage": next_stage,
                    "orphan_sha256": orphan_sha256,
                    "active_sha256": active_sha256,
                }
            ).encode("utf-8")
        )
        recovery_dir = self.context.phase_root / "crash_recovery" / recovery_id
        if recovery_dir.exists():
            raise OrchestrationError(
                "crash recovery archive already exists without an active record"
            )
        recovery_dir.mkdir(parents=True)
        archived_orphan = recovery_dir / "orphan_state_snapshot.json"
        orphan_path.replace(archived_orphan)
        archived_active: Path | None = None
        if self.state_path.exists():
            archived_active = recovery_dir / "orphan_shared_state.json"
            self.state_path.replace(archived_active)

        if completed:
            committed = read_json(self._state_snapshot_path(completed[-1]))
            atomic_write_json(self.state_path, committed)

        record = {
            "schema_version": 1,
            "phase_signature": self.phase_signature,
            "orphan_stage": next_stage,
            "completed_stages_before_recovery": list(completed),
            "orphan_snapshot": {
                "path": archived_orphan.relative_to(self.context.phase_root).as_posix(),
                "sha256": artifact_sha256_file(archived_orphan),
            },
            "orphan_shared_state": (
                {
                    "path": archived_active.relative_to(
                        self.context.phase_root
                    ).as_posix(),
                    "sha256": artifact_sha256_file(archived_active),
                }
                if archived_active is not None
                else None
            ),
            "restored_completed_stage": completed[-1] if completed else None,
            "recorded_at_utc": utc_now(),
        }
        atomic_write_json(recovery_dir / "recovery_record.json", record)

    def _save_state(self, stage: str) -> Path:
        snapshot_path = self._state_snapshot_path(stage)
        if snapshot_path.exists():
            raise OrchestrationError(
                f"refusing to overwrite state snapshot for stage {stage}"
            )
        payload = {
            "schema_version": 1,
            "phase_signature": self.phase_signature,
            "completed_stage": stage,
            "shared": dict(self.context.shared),
        }
        atomic_write_json(snapshot_path, payload)
        atomic_write_json(self.state_path, payload)
        return snapshot_path

    @contextmanager
    def _exclusive_phase_lock(self):
        """Guarantee one writer per preparation/formal phase on this filesystem."""

        self.context.phase_root.mkdir(parents=True, exist_ok=True)
        lock_path = self.context.phase_root / ".phase.lock"
        handle = lock_path.open("a+", encoding="utf-8")
        locked = False
        try:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except (BlockingIOError, OSError) as exc:
                raise OrchestrationError(
                    "phase is already owned by another process, or the filesystem "
                    "cannot provide the required exclusive flock"
                ) from exc
            handle.seek(0)
            handle.truncate()
            handle.write(f"pid={os.getpid()}\n")
            handle.flush()
            yield
        finally:
            try:
                if locked:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()

    def run(self, *, resume: bool) -> tuple[str, ...]:
        with self._exclusive_phase_lock():
            return self._run_locked(resume=resume)

    def _run_locked(self, *, resume: bool) -> tuple[str, ...]:
        self.store.initialize(self.context.runtime_facts)
        self.store.verify_resolved_blockers()
        blocker = self.context.phase_root / "BLOCKER_REPORT.json"
        if blocker.exists():
            raise OrchestrationError(
                f"phase has a prior blocker report; inspect it before any action: {blocker}"
            )
        if resume:
            self.store.verify_all_receipts()
            self._reconcile_orphan_state_snapshot()
            self._load_state()
        elif self.store.completed_stages():
            raise OrchestrationError(
                "existing completed stages require explicit resume"
            )

        while (stage := self.store.next_stage()) is not None:
            if stage not in self.handlers:
                error = StageBlocked(
                    f"no server adapter is registered for required stage {stage}"
                )
                self._record_blocker(stage, error)
                raise error
            if stage in {"G5", "STAGE_B_LORA"}:
                stage_a = self.store.load_receipt("STAGE_A_FROZEN")
                if stage_a is None or stage_a.status != "COMPLETED":
                    error = StageBlocked(
                        "optimizer stage requested before completed Stage A receipt"
                    )
                    self._record_blocker(stage, error)
                    raise error
            started = utc_now()
            try:
                outcome = self.handlers[stage](self.context)
                if "_shared_state_snapshot" in outcome.output_paths:
                    raise OrchestrationError(
                        "stage output label _shared_state_snapshot is reserved"
                    )
                self.store.validate_output_paths(outcome.output_paths)
                for label, digest in outcome.input_hashes.items():
                    if (
                        not isinstance(label, str)
                        or not label
                        or not isinstance(digest, str)
                        or len(digest) != 64
                    ):
                        raise OrchestrationError("stage input hash contract is invalid")
                # Force JSON serialization before state files are written.
                canonical_json_text(
                    {
                        "details": outcome.details,
                        "state_updates": outcome.state_updates,
                    }
                )
                for key, value in outcome.state_updates.items():
                    self.context.shared[key] = value
                state_snapshot = self._save_state(stage)
                output_paths = {
                    **outcome.output_paths,
                    "_shared_state_snapshot": state_snapshot,
                }
                self.store.write_receipt(
                    stage=stage,
                    status="COMPLETED",
                    started_at_utc=started,
                    input_hashes=outcome.input_hashes,
                    output_paths=output_paths,
                    details=outcome.details,
                )
            except BaseException as exc:
                self._record_blocker(stage, exc)
                raise
        return self.store.completed_stages()

    def _record_blocker(self, stage: str, error: BaseException) -> None:
        guidance = (
            "Inspect the stage output and server environment. Environment-only "
            "adaptation is allowed; any scientific change requires a new protocol "
            "version and release."
        )
        model_stages = {
            "STAGE_A_FROZEN",
            "G5",
            "STAGE_B_LORA",
            "FINAL_EVALUATION",
        }
        transaction_orphan = (
            self._state_snapshot_path(stage).is_file()
            and not self.store.receipt_path(stage).exists()
        )
        recoverable = (
            stage in {"SERVER_PREFLIGHT", "MODEL_COMPATIBILITY", "PREPARE_DATA"}
            or transaction_orphan
            or (stage in model_stages and not isinstance(error, StageBlocked))
        )
        self.store.write_failure(
            stage=stage,
            error=error,
            recoverable=recoverable,
            guidance=guidance,
        )
        markdown = self.context.phase_root / "BLOCKER_REPORT.md"
        if not markdown.exists():
            write_blocker_markdown(
                markdown,
                protocol=self.context.protocol,
                stage=stage,
                error=error,
                guidance=guidance,
                runtime_facts=self.context.runtime_facts,
            )


def assert_handler_coverage(
    protocol: Mapping[str, Any],
    handlers: Mapping[str, StageHandler],
) -> None:
    expected = set(protocol["execution"]["formal_order"])
    missing = sorted(expected - set(handlers))
    extra = sorted(set(handlers) - expected)
    if missing or extra:
        raise OrchestrationError(
            f"stage handler coverage differs: missing={missing}, extra={extra}"
        )
