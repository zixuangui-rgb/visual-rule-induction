"""Narrow scientific-source freeze for the J0.5 confirmation stage.

The freeze deliberately covers only the machine-readable scientific config
and executable Python sources inside this experiment.  It does not hash the
whole repository, runtime paths, caches, reports, or model files whose
identities are already fixed separately by ``config/experiment.json``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from .io_utils import read_json, sha256_file, write_json


FREEZE_SCHEMA_VERSION = 1
DEFAULT_FREEZE_PATH = Path("artifacts/scientific_freeze.json")


class FreezeMismatchError(RuntimeError):
    """The confirmation-stage scientific implementation no longer matches."""


def scientific_files(experiment_root: str | Path) -> tuple[Path, ...]:
    """Return the intentionally narrow, deterministic scientific file set."""

    root = Path(experiment_root).resolve()
    config = root / "config" / "experiment.json"
    source_root = root / "src"
    if not config.is_file():
        raise FileNotFoundError(f"scientific config not found: {config}")
    if not source_root.is_dir():
        raise FileNotFoundError(f"source directory not found: {source_root}")
    sources = tuple(sorted(source_root.rglob("*.py")))
    if not sources:
        raise ValueError(f"no Python scientific sources found under {source_root}")
    return (config, *sources)


def _relative_hashes(experiment_root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in scientific_files(experiment_root):
        relative = path.relative_to(experiment_root).as_posix()
        hashes[relative] = sha256_file(path)
    return hashes


def _bundle_sha256(file_hashes: dict[str, str]) -> str:
    canonical = json.dumps(
        file_hashes,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def create_scientific_freeze(
    experiment_root: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create a confirmation freeze after development has been audited.

    Whether development is complete is checked by the caller/CLI because this
    module has no reason to know result locations.  This function only records
    and writes the narrow source identity.
    """

    root = Path(experiment_root).resolve()
    config = read_json(root / "config" / "experiment.json")
    file_hashes = _relative_hashes(root)
    manifest: dict[str, Any] = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "protocol_id": config.get("protocol_id"),
        "scope": "config/experiment.json plus src/**/*.py",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_hashes": file_hashes,
        "bundle_sha256": _bundle_sha256(file_hashes),
    }
    destination = (
        root / DEFAULT_FREEZE_PATH
        if output_path is None
        else Path(output_path).resolve()
    )
    write_json(destination, manifest)
    return manifest


def verify_scientific_freeze(
    experiment_root: str | Path,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify the complete narrow file set and return the manifest."""

    root = Path(experiment_root).resolve()
    source = (
        root / DEFAULT_FREEZE_PATH
        if manifest_path is None
        else Path(manifest_path).resolve()
    )
    manifest = read_json(source)
    if manifest.get("schema_version") != FREEZE_SCHEMA_VERSION:
        raise FreezeMismatchError("unsupported scientific freeze schema")
    config = read_json(root / "config" / "experiment.json")
    if manifest.get("protocol_id") != config.get("protocol_id"):
        raise FreezeMismatchError("freeze protocol_id differs from config")
    expected = manifest.get("file_hashes")
    if not isinstance(expected, dict) or not expected:
        raise FreezeMismatchError("freeze file_hashes is missing or empty")
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in expected.items()):
        raise FreezeMismatchError("freeze file_hashes must map strings to strings")

    actual = _relative_hashes(root)
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        added = sorted(set(actual) - set(expected))
        raise FreezeMismatchError(
            f"scientific file set changed; missing={missing}, added={added}"
        )
    changed = sorted(
        relative for relative, digest in actual.items() if expected[relative] != digest
    )
    if changed:
        raise FreezeMismatchError(
            "scientific files changed after freeze: " + ", ".join(changed)
        )
    actual_bundle = _bundle_sha256(actual)
    if manifest.get("bundle_sha256") != actual_bundle:
        raise FreezeMismatchError("freeze bundle_sha256 is inconsistent")
    return manifest

