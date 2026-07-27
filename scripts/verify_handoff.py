#!/usr/bin/env python3
"""Verify that a cloned server handoff is complete and byte-identical.

This is a source-package transport check.  It does not replace protocol
validation, data audits, model locks, gates, or a formal release signature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Iterable


ROOT = Path(__file__).resolve().parent.parent
PACKAGE_MANIFEST = ROOT / "handoff" / "PACKAGE_MANIFEST.json"
SOURCE_MANIFEST = ROOT / "handoff" / "SOURCE_MANIFEST.sha256"
SOURCE_MANIFEST_RELATIVE = "handoff/SOURCE_MANIFEST.sha256"
SHA256_LINE = re.compile(r"^([0-9a-f]{64})  ([^\0\r\n]+)$")


class HandoffError(ValueError):
    """Raised when the source handoff is incomplete or inconsistent."""


def _safe_relative(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise HandoffError(f"{label} must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise HandoffError(f"{label} is not a safe relative path: {value!r}")
    return path.as_posix()


def _regular_file(relative: str, *, label: str) -> Path:
    safe = _safe_relative(relative, label=label)
    candidate = ROOT / safe
    if candidate.is_symlink() or not candidate.is_file():
        raise HandoffError(f"{label} is missing or not a regular file: {safe}")
    resolved = candidate.resolve(strict=True)
    if resolved == ROOT or ROOT not in resolved.parents:
        raise HandoffError(f"{label} escapes repository root: {safe}")
    return resolved


def _regular_directory(relative: str, *, label: str) -> Path:
    safe = _safe_relative(relative, label=label)
    candidate = ROOT / safe
    if candidate.is_symlink() or not candidate.is_dir():
        raise HandoffError(f"{label} is missing or not a directory: {safe}")
    resolved = candidate.resolve(strict=True)
    if resolved == ROOT or ROOT not in resolved.parents:
        raise HandoffError(f"{label} escapes repository root: {safe}")
    return resolved


def _load_json(path: Path, *, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HandoffError(f"{label} is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise HandoffError(f"{label} must be a JSON object")
    return value


def _string_list(value: object, *, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise HandoffError(f"{label} must be an array of strings")
    if len(value) != len(set(value)):
        raise HandoffError(f"{label} contains duplicate entries")
    return list(value)


def _git_tracked_files() -> set[str] | None:
    """Return the exact tracked file set, or None for a non-Git source bundle."""

    try:
        top = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    if Path(top).resolve() != ROOT:
        raise HandoffError(
            f"Git top-level is not the delivery root: expected {ROOT}, observed {top}"
        )
    raw = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout
    entries = raw.split(b"\0")
    tracked: set[str] = set()
    for item in entries:
        if not item:
            continue
        try:
            relative = item.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HandoffError("Git contains a non-UTF-8 tracked path") from exc
        tracked.add(_safe_relative(relative, label="Git tracked path"))
    return tracked


def _git_index_bytes(relative: str) -> bytes:
    """Read the exact staged blob that the next commit would contain."""

    safe = _safe_relative(relative, label="Git index path")
    return subprocess.run(
        ["git", "-C", str(ROOT), "show", f":{safe}"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def _git_state() -> tuple[str | None, list[str] | None]:
    tracked = _git_tracked_files()
    if tracked is None:
        return None, None
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout.strip()
    raw_status = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout
    return head, [line for line in raw_status.splitlines() if line]


def _read_source_manifest() -> dict[str, str]:
    path = _regular_file(SOURCE_MANIFEST_RELATIVE, label="source manifest")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise HandoffError("source manifest is not UTF-8") from exc
    if not lines:
        raise HandoffError("source manifest is empty")
    entries: dict[str, str] = {}
    for number, line in enumerate(lines, start=1):
        match = SHA256_LINE.fullmatch(line)
        if match is None:
            raise HandoffError(f"invalid source manifest line {number}: {line!r}")
        digest, raw_relative = match.groups()
        relative = _safe_relative(raw_relative, label=f"manifest line {number}")
        if relative == SOURCE_MANIFEST_RELATIVE:
            raise HandoffError("source manifest must exclude itself")
        if relative in entries:
            raise HandoffError(f"duplicate source manifest path: {relative}")
        entries[relative] = digest
    if list(entries) != sorted(entries):
        raise HandoffError("source manifest paths must be lexicographically sorted")
    return entries


def _forbidden(relative: str) -> bool:
    path = PurePosixPath(relative)
    parts = path.parts
    if relative in {".env", "config/server.local.json"}:
        return True
    if any(part in {".venv", "__pycache__", "models", "cache"} for part in parts):
        return True
    if path.suffix in {".pyc", ".pyo", ".log"}:
        return True
    if parts and parts[0] == "prepared" and relative != "prepared/README.md":
        return True
    if parts and parts[0] == "runs" and relative != "runs/README.md":
        return True
    return relative in {"BLOCKER_REPORT.md", "protocol_deviations.md"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_identity(package: dict[str, object]) -> None:
    protocol = _load_json(
        _regular_file("config/protocol.json", label="protocol"),
        label="protocol",
    )
    lock = _load_json(
        _regular_file("config/protocol.lock.json", label="protocol lock"),
        label="protocol lock",
    )
    expected_protocol = package.get("protocol_id")
    if protocol.get("protocol_id") != expected_protocol:
        raise HandoffError("package protocol_id differs from config/protocol.json")
    if lock.get("protocol_id") != expected_protocol:
        raise HandoffError("package protocol_id differs from protocol lock")
    model = protocol.get("model")
    if not isinstance(model, dict):
        raise HandoffError("protocol.model must be an object")
    if model.get("model_id") != package.get("model_id"):
        raise HandoffError("package model_id differs from protocol")
    if model.get("revision") != package.get("model_revision"):
        raise HandoffError("package model_revision differs from protocol")
    if protocol.get("status") != package.get("implementation_status"):
        raise HandoffError("package implementation status differs from protocol")


def _validate_package() -> dict[str, object]:
    package = _load_json(
        _regular_file("handoff/PACKAGE_MANIFEST.json", label="package manifest"),
        label="package manifest",
    )
    if package.get("schema_version") != 1:
        raise HandoffError("unsupported package manifest schema_version")
    if package.get("repository_is_delivery_unit") is not True:
        raise HandoffError("repository_is_delivery_unit must be true")
    required_directories = _string_list(
        package.get("required_directories"),
        label="required_directories",
    )
    required_entrypoints = _string_list(
        package.get("required_entrypoints"),
        label="required_entrypoints",
    )
    required_executables = _string_list(
        package.get("required_executables"),
        label="required_executables",
    )
    for relative in required_directories:
        _regular_directory(relative, label="required directory")
    for relative in required_entrypoints:
        _regular_file(relative, label="required entrypoint")
    for relative in required_executables:
        path = _regular_file(relative, label="required executable")
        if not path.stat().st_mode & stat.S_IXUSR:
            raise HandoffError(f"required executable lacks owner execute bit: {relative}")
    _validate_identity(package)
    return package


def verify(*, require_clean: bool = False) -> dict[str, object]:
    package = _validate_package()
    entries = _read_source_manifest()
    forbidden = sorted(relative for relative in entries if _forbidden(relative))
    if forbidden:
        raise HandoffError(f"source manifest contains forbidden paths: {forbidden}")

    changed: list[str] = []
    for relative, expected in entries.items():
        observed = _sha256(_regular_file(relative, label="manifest source"))
        if observed != expected:
            changed.append(relative)
    if changed:
        raise HandoffError(f"source files differ from handoff manifest: {changed}")

    tracked = _git_tracked_files()
    if tracked is not None:
        expected_tracked = set(entries) | {SOURCE_MANIFEST_RELATIVE}
        missing_from_manifest = sorted(tracked - expected_tracked)
        not_tracked = sorted(expected_tracked - tracked)
        if missing_from_manifest or not_tracked:
            raise HandoffError(
                "Git/source manifest coverage mismatch "
                f"(missing_from_manifest={missing_from_manifest}, "
                f"not_tracked={not_tracked})"
            )
        tracked_forbidden = sorted(relative for relative in tracked if _forbidden(relative))
        if tracked_forbidden:
            raise HandoffError(f"Git tracks forbidden paths: {tracked_forbidden}")

    git_head, git_status = _git_state()
    git_clean = git_status == [] if git_status is not None else None
    if require_clean and git_clean is not True:
        if git_status is None:
            raise HandoffError("--require-clean requires a Git checkout")
        raise HandoffError(
            "Git checkout is not clean; verify the committed clone, not a staged or "
            f"modified working tree (status={git_status})"
        )

    return {
        "status": "HANDOFF_VERIFICATION_PASS",
        "package_id": package["package_id"],
        "protocol_id": package["protocol_id"],
        "source_files_verified": len(entries),
        "git_coverage_checked": tracked is not None,
        "git_head": git_head,
        "git_clean": git_clean,
        "delivery_commit_verified": git_clean is True,
    }


def _candidate_files_for_write() -> Iterable[str]:
    tracked = _git_tracked_files()
    if tracked is None:
        raise HandoffError("--write requires a Git checkout")
    for relative in sorted(tracked):
        if relative != SOURCE_MANIFEST_RELATIVE:
            yield relative


def write_source_manifest() -> dict[str, object]:
    lines: list[str] = []
    forbidden: list[str] = []
    for relative in _candidate_files_for_write():
        if _forbidden(relative):
            forbidden.append(relative)
            continue
        _regular_file(relative, label="tracked source")
        digest = hashlib.sha256(_git_index_bytes(relative)).hexdigest()
        lines.append(f"{digest}  {relative}")
    if forbidden:
        raise HandoffError(f"refusing to hash forbidden tracked paths: {forbidden}")
    SOURCE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    SOURCE_MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "status": "SOURCE_MANIFEST_WRITTEN",
        "path": SOURCE_MANIFEST_RELATIVE,
        "source_files": len(lines),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="regenerate SOURCE_MANIFEST.sha256 from exact current Git index blobs",
    )
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="fail unless the Git checkout is clean; use after clone and before handoff",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        if args.write and args.require_clean:
            raise HandoffError("--write and --require-clean are mutually exclusive")
        result = (
            write_source_manifest()
            if args.write
            else verify(require_clean=args.require_clean)
        )
    except (HandoffError, OSError, subprocess.CalledProcessError) as exc:
        print(f"HANDOFF_VERIFICATION_FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
