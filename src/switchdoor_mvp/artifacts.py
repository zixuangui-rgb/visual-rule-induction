"""Immutable, hash-verified artifacts for a resumable formal experiment.

This module deliberately knows nothing about CUDA, Hugging Face, or the data
generator.  Its job is to make every completed stage auditable and to refuse
silent reuse when the release inputs differ.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .protocol import canonical_json_bytes, sha256_file


_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")
RECEIPT_SCHEMA_VERSION = 2


def utc_now() -> str:
    """Return an RFC-3339 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def canonical_json_text(value: object) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write one UTF-8 file with fsync and an atomic final replacement."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: object) -> None:
    atomic_write_text(path, canonical_json_text(value) + "\n")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    text = "".join(canonical_json_text(dict(row)) + "\n" for row in rows)
    atomic_write_text(path, text)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON object at {path}:{line_number}")
        rows.append(value)
    return rows


def _safe_component(value: str, *, field: str) -> str:
    if not value or not _SAFE_COMPONENT.fullmatch(value):
        raise ValueError(f"unsafe {field}: {value!r}")
    return value


def hash_named_files(
    root: Path,
    relative_paths: Iterable[str | Path],
) -> dict[str, str]:
    """Hash an explicitly selected file set using normalized relative names."""

    result: dict[str, str] = {}
    for raw_relative in sorted({Path(item) for item in relative_paths}):
        if raw_relative.is_absolute() or ".." in raw_relative.parts:
            raise ValueError(f"path must stay below release root: {raw_relative}")
        path = root / raw_relative
        if not path.is_file():
            raise FileNotFoundError(path)
        key = raw_relative.as_posix()
        result[key] = sha256_file(path)
    return result


def hash_tree(
    root: Path,
    *,
    excluded_names: Sequence[str] = (),
) -> dict[str, str]:
    """Return content hashes for every regular file below ``root``.

    Symlinks are rejected because their targets can change outside the release.
    """

    excluded = set(excluded_names)
    if not root.is_dir():
        raise NotADirectoryError(root)
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part in excluded for part in relative.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"release tree may not contain symlink: {path}")
        if path.is_file():
            result[relative.as_posix()] = sha256_file(path)
    return result


def compute_release_signature(
    *,
    protocol_id: str,
    protocol_sha256: str,
    scientific_input_hashes: Mapping[str, str],
    prepared_manifest_sha256: str,
    lora_target_lock_sha256: str,
) -> str:
    """Bind every formal stage to the same scientific release.

    The server overlay is intentionally absent: path layout and GPU allocation
    may change without changing the scientific experiment.  Runtime facts are
    recorded separately in the run manifest.
    """

    payload = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "protocol_sha256": protocol_sha256,
        "scientific_input_hashes": dict(sorted(scientific_input_hashes.items())),
        "prepared_manifest_sha256": prepared_manifest_sha256,
        "lora_target_lock_sha256": lora_target_lock_sha256,
    }
    return sha256_bytes(canonical_json_bytes(payload))


@dataclass(frozen=True, slots=True)
class StageReceipt:
    schema_version: int
    protocol_id: str
    stage: str
    status: str
    release_signature: str
    started_at_utc: str
    completed_at_utc: str
    input_hashes: dict[str, str]
    output_records: dict[str, dict[str, Any]]
    details: dict[str, Any]
    receipt_sha256: str = ""

    def __post_init__(self) -> None:
        if self.schema_version != RECEIPT_SCHEMA_VERSION:
            raise ValueError("unsupported receipt schema")
        _safe_component(self.stage, field="stage")
        if self.status not in {"COMPLETED", "BLOCKED", "FAILED"}:
            raise ValueError("invalid stage receipt status")
        if len(self.release_signature) != 64:
            raise ValueError("release_signature must be a SHA-256 digest")
        for digest in self.input_hashes.values():
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("receipt input hashes must be SHA-256")
        for label, record in self.output_records.items():
            _safe_component(label, field="output label")
            if not isinstance(record, dict):
                raise ValueError("receipt output record must be an object")
            kind = record.get("kind")
            required = (
                {"kind", "path", "sha256", "size_bytes"}
                if kind == "file"
                else {
                    "kind",
                    "path",
                    "tree_sha256",
                    "file_count",
                    "total_size_bytes",
                }
                if kind == "directory"
                else set()
            )
            if not required or set(record) != required:
                raise ValueError("receipt output record schema differs")
            raw_path = Path(str(record["path"]))
            if raw_path.is_absolute() or ".." in raw_path.parts:
                raise ValueError("receipt output path must be safe and relative")
            digest = (
                record["sha256"]
                if kind == "file"
                else record["tree_sha256"]
            )
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError("receipt output digest must be SHA-256")
            for key in (
                ("size_bytes",)
                if kind == "file"
                else ("file_count", "total_size_bytes")
            ):
                value = record[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError("receipt output counts must be non-negative integers")

    def unsigned_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("receipt_sha256", None)
        return payload

    def expected_sha256(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.unsigned_dict()))

    def to_dict(self) -> dict[str, Any]:
        payload = self.unsigned_dict()
        payload["receipt_sha256"] = self.expected_sha256()
        return payload

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "StageReceipt":
        required = {
            "schema_version",
            "protocol_id",
            "stage",
            "status",
            "release_signature",
            "started_at_utc",
            "completed_at_utc",
            "input_hashes",
            "output_records",
            "details",
            "receipt_sha256",
        }
        if set(value) != required:
            raise ValueError("stage receipt fields differ from the frozen schema")
        receipt = cls(
            schema_version=int(value["schema_version"]),
            protocol_id=str(value["protocol_id"]),
            stage=str(value["stage"]),
            status=str(value["status"]),
            release_signature=str(value["release_signature"]),
            started_at_utc=str(value["started_at_utc"]),
            completed_at_utc=str(value["completed_at_utc"]),
            input_hashes=dict(value["input_hashes"]),
            output_records={
                str(label): dict(record)
                for label, record in dict(value["output_records"]).items()
            },
            details=dict(value["details"]),
            receipt_sha256=str(value["receipt_sha256"]),
        )
        if receipt.receipt_sha256 != receipt.expected_sha256():
            raise ValueError(f"receipt digest mismatch for stage {receipt.stage}")
        return receipt


class RunArtifacts:
    """Write-once run store with strict stage ordering and exact resume."""

    def __init__(
        self,
        *,
        root: Path,
        protocol_id: str,
        release_signature: str,
        formal_order: Sequence[str],
    ) -> None:
        if len(release_signature) != 64:
            raise ValueError("release_signature must be a SHA-256 digest")
        if not formal_order or len(set(formal_order)) != len(formal_order):
            raise ValueError("formal stage order must be non-empty and unique")
        for stage in formal_order:
            _safe_component(stage, field="stage")
        self.root = root
        self.protocol_id = protocol_id
        self.release_signature = release_signature
        self.formal_order = tuple(formal_order)

    @property
    def manifest_path(self) -> Path:
        return self.root / "run_manifest.json"

    @property
    def receipts_dir(self) -> Path:
        return self.root / "receipts"

    @property
    def blockers_dir(self) -> Path:
        return self.root / "blockers"

    def _resolved_root(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root.resolve(strict=True)

    @staticmethod
    def _stable_runtime_facts(value: Mapping[str, Any]) -> dict[str, Any]:
        """Remove observational disk-free counters from resume identity."""

        copied = json.loads(canonical_json_text(dict(value)))
        runtime_identity = copied.get("runtime_identity")
        if isinstance(runtime_identity, dict):
            storage = runtime_identity.get("storage")
            if isinstance(storage, dict):
                for record in storage.values():
                    if isinstance(record, dict):
                        record.pop("free_bytes", None)
        return copied

    def _record_runtime_observation(self, runtime_facts: Mapping[str, Any]) -> Path:
        payload = {
            "schema_version": 1,
            "protocol_id": self.protocol_id,
            "release_signature": self.release_signature,
            "runtime_facts": dict(runtime_facts),
        }
        digest = sha256_bytes(canonical_json_bytes(payload))
        payload["observation_sha256"] = digest
        path = self.root / "runtime_observations" / f"{digest}.json"
        if path.exists():
            if read_json(path) != payload:
                raise ValueError("runtime observation digest collision")
            return path
        atomic_write_json(path, payload)
        return path

    def _safe_relative_artifact(self, path: Path) -> tuple[Path, str]:
        root = self._resolved_root()
        resolved = path.resolve(strict=True)
        try:
            relative = resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"stage output escapes phase root: {path}") from exc
        cursor = self.root
        for part in relative.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ValueError(f"stage output may not traverse symlinks: {cursor}")
        return resolved, relative.as_posix()

    def _directory_fingerprint(self, path: Path) -> dict[str, Any]:
        resolved, relative = self._safe_relative_artifact(path)
        if not resolved.is_dir():
            raise NotADirectoryError(resolved)
        files: list[dict[str, Any]] = []
        for candidate in sorted(resolved.rglob("*")):
            if candidate.is_symlink():
                raise ValueError(
                    f"stage output directory may not contain symlinks: {candidate}"
                )
            if candidate.is_dir():
                continue
            if not candidate.is_file():
                raise ValueError(f"unsupported stage output entry: {candidate}")
            files.append(
                {
                    "path": candidate.relative_to(resolved).as_posix(),
                    "sha256": sha256_file(candidate),
                    "size_bytes": int(candidate.stat().st_size),
                }
            )
        if not files:
            raise ValueError(f"stage output directory is empty: {resolved}")
        return {
            "kind": "directory",
            "path": relative,
            "tree_sha256": sha256_bytes(canonical_json_bytes(files)),
            "file_count": len(files),
            "total_size_bytes": sum(int(row["size_bytes"]) for row in files),
        }

    def _output_record(self, path: Path) -> dict[str, Any]:
        resolved, relative = self._safe_relative_artifact(path)
        if resolved.is_file():
            return {
                "kind": "file",
                "path": relative,
                "sha256": sha256_file(resolved),
                "size_bytes": int(resolved.stat().st_size),
            }
        if resolved.is_dir():
            return self._directory_fingerprint(resolved)
        raise ValueError(f"unsupported stage output: {resolved}")

    def _verify_output_records(self, receipt: StageReceipt) -> None:
        for label, expected in receipt.output_records.items():
            path = self.root / str(expected["path"])
            try:
                actual = self._output_record(path)
            except (FileNotFoundError, NotADirectoryError) as exc:
                raise ValueError(
                    f"stage output is missing for {receipt.stage}/{label}"
                ) from exc
            if actual != expected:
                raise ValueError(
                    f"stage output changed after receipt: {receipt.stage}/{label}"
                )

    def validate_output_paths(
        self,
        output_paths: Mapping[str, Path],
    ) -> dict[str, dict[str, Any]]:
        """Preflight output artifacts before mutating resumable shared state."""

        records: dict[str, dict[str, Any]] = {}
        for label, path in sorted(output_paths.items()):
            _safe_component(label, field="output label")
            records[label] = self._output_record(path)
        return records

    def initialize(self, runtime_facts: Mapping[str, Any]) -> None:
        payload = {
            "schema_version": 1,
            "protocol_id": self.protocol_id,
            "release_signature": self.release_signature,
            "formal_order": list(self.formal_order),
            "runtime_facts": dict(runtime_facts),
            "created_at_utc": utc_now(),
        }
        if self.manifest_path.exists():
            existing = read_json(self.manifest_path)
            for key in (
                "schema_version",
                "protocol_id",
                "release_signature",
                "formal_order",
            ):
                if existing.get(key) != payload[key]:
                    raise ValueError(f"run manifest mismatch at {key}")
            existing_runtime = existing.get("runtime_facts")
            if not isinstance(existing_runtime, dict):
                raise ValueError("run manifest runtime_facts is invalid")
            if self._stable_runtime_facts(existing_runtime) != (
                self._stable_runtime_facts(payload["runtime_facts"])
            ):
                # Stable environment changes are allowed only after an explicit,
                # verified recovery record.  Dynamic disk-free drift is merely
                # observed and never changes phase identity.
                if not self.verify_resolved_blockers():
                    raise ValueError(
                        "run runtime facts changed without a resolved blocker"
                    )
            if existing_runtime != payload["runtime_facts"]:
                self._record_runtime_observation(payload["runtime_facts"])
            return
        atomic_write_json(self.manifest_path, payload)

    def receipt_path(self, stage: str) -> Path:
        _safe_component(stage, field="stage")
        return self.receipts_dir / f"{stage}.json"

    def load_receipt(self, stage: str) -> StageReceipt | None:
        path = self.receipt_path(stage)
        if not path.exists():
            return None
        receipt = StageReceipt.from_mapping(read_json(path))
        if receipt.stage != stage:
            raise ValueError(
                f"receipt stage mismatch: expected {stage}, got {receipt.stage}"
            )
        if receipt.protocol_id != self.protocol_id:
            raise ValueError(f"protocol mismatch in stage receipt: {stage}")
        if receipt.release_signature != self.release_signature:
            raise ValueError(f"release signature mismatch in stage receipt: {stage}")
        self._verify_output_records(receipt)
        return receipt

    def completed_stages(self) -> tuple[str, ...]:
        result: list[str] = []
        for stage in self.formal_order:
            receipt = self.load_receipt(stage)
            if receipt is None:
                break
            if receipt.status != "COMPLETED":
                break
            result.append(stage)
        return tuple(result)

    def next_stage(self) -> str | None:
        completed = self.completed_stages()
        if len(completed) == len(self.formal_order):
            return None
        return self.formal_order[len(completed)]

    def assert_stage_ready(self, stage: str) -> None:
        if stage not in self.formal_order:
            raise ValueError(f"unknown formal stage: {stage}")
        expected = self.next_stage()
        if expected != stage:
            raise ValueError(
                f"formal stage order violation: expected {expected!r}, got {stage!r}"
            )
        if self.receipt_path(stage).exists():
            raise ValueError(f"refusing to overwrite completed stage: {stage}")

    def write_receipt(
        self,
        *,
        stage: str,
        status: str,
        started_at_utc: str,
        input_hashes: Mapping[str, str],
        output_paths: Mapping[str, Path],
        details: Mapping[str, Any] | None = None,
    ) -> StageReceipt:
        self.assert_stage_ready(stage)
        output_records = self.validate_output_paths(output_paths)
        receipt = StageReceipt(
            schema_version=RECEIPT_SCHEMA_VERSION,
            protocol_id=self.protocol_id,
            stage=stage,
            status=status,
            release_signature=self.release_signature,
            started_at_utc=started_at_utc,
            completed_at_utc=utc_now(),
            input_hashes=dict(sorted(input_hashes.items())),
            output_records=output_records,
            details=dict(details or {}),
        )
        atomic_write_json(self.receipt_path(stage), receipt.to_dict())
        return receipt

    def verify_all_receipts(self) -> tuple[StageReceipt, ...]:
        receipts: list[StageReceipt] = []
        found_gap = False
        for stage in self.formal_order:
            receipt = self.load_receipt(stage)
            if receipt is None:
                found_gap = True
                continue
            if found_gap:
                raise ValueError(f"stage receipt exists after a gap: {stage}")
            receipts.append(receipt)
        return tuple(receipts)

    def write_failure(
        self,
        *,
        stage: str,
        error: BaseException,
        recoverable: bool,
        guidance: str,
    ) -> Path:
        payload = {
            "schema_version": 1,
            "protocol_id": self.protocol_id,
            "release_signature": self.release_signature,
            "stage": stage,
            "recorded_at_utc": utc_now(),
            "error_type": type(error).__name__,
            "error": str(error),
            "recoverable": recoverable,
            "guidance": guidance,
            "automatic_retry_attempted": False,
        }
        path = self.root / "BLOCKER_REPORT.json"
        if path.exists():
            existing = read_json(path)
            if existing != payload:
                raise ValueError("refusing to overwrite an existing blocker report")
            return path
        atomic_write_json(path, payload)
        return path

    def verify_resolved_blockers(self) -> tuple[dict[str, Any], ...]:
        """Verify every archived blocker has a matching immutable resolution."""

        if not self.blockers_dir.exists():
            return ()
        resolutions: list[dict[str, Any]] = []
        for resolution_path in sorted(self.blockers_dir.glob("*.resolution.json")):
            resolution = read_json(resolution_path)
            required = {
                "schema_version",
                "protocol_id",
                "release_signature",
                "stage",
                "blocker_sha256",
                "blocker_archive",
                "markdown_sha256",
                "markdown_archive",
                "reason",
                "resolved_at_utc",
                "resolution_sha256",
            }
            if set(resolution) != required or resolution["schema_version"] != 1:
                raise ValueError("blocker resolution schema changed")
            if (
                resolution["protocol_id"] != self.protocol_id
                or resolution["release_signature"] != self.release_signature
            ):
                raise ValueError("blocker resolution belongs to another phase")
            if not isinstance(resolution["reason"], str) or not resolution["reason"]:
                raise ValueError("blocker resolution reason is empty")
            unsigned_resolution = dict(resolution)
            supplied_resolution_sha256 = unsigned_resolution.pop(
                "resolution_sha256"
            )
            if supplied_resolution_sha256 != sha256_bytes(
                canonical_json_bytes(unsigned_resolution)
            ):
                raise ValueError("blocker resolution digest mismatch")
            blocker_relative = Path(str(resolution["blocker_archive"]))
            if blocker_relative.is_absolute() or ".." in blocker_relative.parts:
                raise ValueError("blocker archive path is unsafe")
            blocker_path = self.root / blocker_relative
            if (
                blocker_path.is_symlink()
                or not blocker_path.is_file()
                or sha256_file(blocker_path) != resolution["blocker_sha256"]
            ):
                raise ValueError("archived blocker is missing or changed")
            markdown_archive = resolution["markdown_archive"]
            markdown_sha256 = resolution["markdown_sha256"]
            if (markdown_archive is None) != (markdown_sha256 is None):
                raise ValueError("blocker Markdown archive fields are inconsistent")
            if markdown_archive is not None:
                markdown_relative = Path(str(markdown_archive))
                if markdown_relative.is_absolute() or ".." in markdown_relative.parts:
                    raise ValueError("blocker Markdown archive path is unsafe")
                markdown_path = self.root / markdown_relative
                if (
                    markdown_path.is_symlink()
                    or not markdown_path.is_file()
                    or sha256_file(markdown_path) != markdown_sha256
                ):
                    raise ValueError("archived blocker Markdown is missing or changed")
            resolutions.append(resolution)
        archived = tuple(sorted(self.blockers_dir.glob("*.blocker.json")))
        referenced = {
            (self.root / str(item["blocker_archive"])).resolve()
            for item in resolutions
        }
        if {path.resolve() for path in archived} != referenced:
            raise ValueError("an archived blocker lacks a valid resolution record")
        return tuple(resolutions)

    def resolve_failure(self, *, reason: str) -> Path:
        """Archive one recoverable blocker without deleting or overwriting evidence."""

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("blocker resolution requires a non-empty reason")
        blocker_path = self.root / "BLOCKER_REPORT.json"
        markdown_path = self.root / "BLOCKER_REPORT.md"
        orphan_archives = [
            path
            for path in sorted(self.blockers_dir.glob("*.blocker.json"))
            if not path.with_name(
                path.name.removesuffix(".blocker.json") + ".resolution.json"
            ).exists()
        ] if self.blockers_dir.exists() else []
        if blocker_path.is_file():
            move_active_blocker = True
            if orphan_archives:
                raise ValueError("active blocker coexists with an unresolved archive")
            blocker = read_json(blocker_path)
            blocker_sha256 = sha256_file(blocker_path)
            stage = _safe_component(str(blocker.get("stage", "")), field="stage")
            stem = f"{stage}-{blocker_sha256}"
            blocker_archive = self.blockers_dir / f"{stem}.blocker.json"
            if blocker_archive.exists():
                raise ValueError("blocker archive target already exists")
        else:
            move_active_blocker = False
            if len(orphan_archives) != 1:
                raise FileNotFoundError(
                    "no active blocker or unique interrupted blocker archive exists"
                )
            blocker_archive = orphan_archives[0]
            blocker = read_json(blocker_archive)
            blocker_sha256 = sha256_file(blocker_archive)
            stage = _safe_component(str(blocker.get("stage", "")), field="stage")
            stem = f"{stage}-{blocker_sha256}"
            if blocker_archive.name != f"{stem}.blocker.json":
                raise ValueError("orphan blocker archive filename/hash mismatch")
        if (
            blocker.get("protocol_id") != self.protocol_id
            or blocker.get("release_signature") != self.release_signature
        ):
            raise ValueError("active blocker belongs to another phase")
        if blocker.get("recoverable") is not True:
            raise ValueError(
                "this blocker is not marked recoverable; create a new release/phase"
            )
        if move_active_blocker:
            self.blockers_dir.mkdir(parents=True, exist_ok=True)
            # Move the immutable evidence first.  If interrupted, the next
            # explicit resolve call detects this single orphan and completes it.
            os.replace(blocker_path, blocker_archive)
        resolution_path = self.blockers_dir / f"{stem}.resolution.json"
        markdown_archive = self.blockers_dir / f"{stem}.blocker.md"
        if resolution_path.exists():
            raise ValueError("this blocker already has a resolution record")
        if markdown_archive.is_file():
            markdown_sha256 = sha256_file(markdown_archive)
        elif markdown_path.is_file():
            os.replace(markdown_path, markdown_archive)
            markdown_sha256 = sha256_file(markdown_archive)
        else:
            markdown_sha256 = None
        resolution = {
            "schema_version": 1,
            "protocol_id": self.protocol_id,
            "release_signature": self.release_signature,
            "stage": stage,
            "blocker_sha256": blocker_sha256,
            "blocker_archive": blocker_archive.relative_to(self.root).as_posix(),
            "markdown_sha256": markdown_sha256,
            "markdown_archive": (
                markdown_archive.relative_to(self.root).as_posix()
                if markdown_sha256 is not None
                else None
            ),
            "reason": reason.strip(),
            "resolved_at_utc": utc_now(),
        }
        resolution["resolution_sha256"] = sha256_bytes(
            canonical_json_bytes(resolution)
        )
        # Resolution is the commit marker and is therefore written last.
        atomic_write_json(resolution_path, resolution)
        self.verify_resolved_blockers()
        return resolution_path
