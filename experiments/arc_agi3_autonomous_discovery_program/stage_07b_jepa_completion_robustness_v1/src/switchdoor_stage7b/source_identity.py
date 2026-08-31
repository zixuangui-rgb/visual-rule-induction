"""Path-independent binding for the finite local code surface used by formal core."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import PROTOCOL_ID
from .contracts import (
    ContractError,
    canonical_sha256,
    file_sha256,
    require_exact_fields,
    require_sha256,
)

SOURCE_MANIFEST_SCHEMA = "switchdoor-stage7b-core-source-manifest-v1"
SOURCE_MANIFEST_FIELDS = {
    "schema",
    "protocol_id",
    "source_revision",
    "files",
    "core_source_manifest_sha256",
}
SOURCE_FILE_FIELDS = {"logical_path", "sha256"}

# These packages are the finite local behavior surface used by Stage 7B core.
# Documentation, caches, server paths and framework/accelerator versions are
# deliberately excluded: they are not scientific code identities.
BOUND_PACKAGES = (
    "switchdoor_stage7b",
    "switchdoor_stage7",
    "switchdoor_stage6",
    "switchdoor_stage5",
    "switchdoor_stage4b",
    "switchdoor_stage4",
    "switchdoor_ab",
    "switchdoor_three_level",
)


def _fail(message: str) -> None:
    raise ContractError(message)


def _package_root(package_name: str) -> Path:
    try:
        package = importlib.import_module(package_name)
    except ImportError as exc:
        raise ContractError(f"bound source package {package_name!r} cannot be imported") from exc
    paths = tuple(Path(path).resolve() for path in getattr(package, "__path__", ()))
    if len(paths) != 1 or not paths[0].is_dir():
        _fail(f"bound source package {package_name!r} must resolve to one package directory")
    return paths[0]


def _config_path(package_name: str) -> Path:
    module = importlib.import_module(f"{package_name}.config")
    if package_name == "switchdoor_stage7b":
        path = module.default_config_path()
    elif package_name in {"switchdoor_stage7", "switchdoor_stage6"}:
        path = module._config_path()
    elif hasattr(module, "DEFAULT_CONFIG_PATH"):
        path = module.DEFAULT_CONFIG_PATH
    else:
        _fail(f"bound source package {package_name!r} has no registered config path")
    result = Path(path).resolve()
    if not result.is_file():
        _fail(f"bound source package {package_name!r} lacks its loaded experiment config")
    return result


def build_core_source_manifest() -> dict[str, Any]:
    """Hash behavior-bearing local Python/config bytes without binding server paths."""

    rows: list[dict[str, str]] = []
    for package_name in BOUND_PACKAGES:
        root = _package_root(package_name)
        python_files = sorted(path for path in root.rglob("*.py") if path.is_file())
        if not python_files:
            _fail(f"bound source package {package_name!r} contains no Python files")
        rows.extend(
            {
                "logical_path": f"{package_name}/{path.relative_to(root).as_posix()}",
                "sha256": file_sha256(path),
            }
            for path in python_files
        )
        rows.append(
            {
                "logical_path": f"{package_name}/config/experiment.json",
                "sha256": file_sha256(_config_path(package_name)),
            }
        )
    rows.sort(key=lambda row: row["logical_path"])
    logical_paths = [row["logical_path"] for row in rows]
    if len(logical_paths) != len(set(logical_paths)):
        _fail("bound core source manifest contains duplicate logical paths")
    source_revision = canonical_sha256(
        {
            "schema": "switchdoor-stage7b-core-source-bytes-v1",
            "files": rows,
        }
    )
    result = {
        "schema": SOURCE_MANIFEST_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "source_revision": source_revision,
        "files": rows,
    }
    result["core_source_manifest_sha256"] = canonical_sha256(result)
    return result


def validate_core_source_manifest(
    value: Mapping[str, Any], *, require_current: bool = True
) -> dict[str, Any]:
    """Validate a frozen manifest and, by default, replay it from current bytes."""

    require_exact_fields(value, SOURCE_MANIFEST_FIELDS, label="core source manifest")
    if value.get("schema") != SOURCE_MANIFEST_SCHEMA or value.get("protocol_id") != PROTOCOL_ID:
        _fail("core source manifest metadata is invalid")
    source_revision = require_sha256(value.get("source_revision"), label="core source revision")
    digest = require_sha256(value.get("core_source_manifest_sha256"), label="core source manifest")
    rows = value.get("files")
    if not isinstance(rows, list) or not rows or any(not isinstance(row, Mapping) for row in rows):
        _fail("core source manifest files are malformed")
    normalized: list[dict[str, str]] = []
    for row in rows:
        require_exact_fields(row, SOURCE_FILE_FIELDS, label="core source file")
        logical_path = row.get("logical_path")
        if (
            not isinstance(logical_path, str)
            or not logical_path
            or logical_path.startswith("/")
            or ".." in Path(logical_path).parts
            or "\\" in logical_path
        ):
            _fail("core source manifest contains an invalid logical path")
        normalized.append(
            {
                "logical_path": logical_path,
                "sha256": require_sha256(row.get("sha256"), label=logical_path),
            }
        )
    if normalized != sorted(normalized, key=lambda row: row["logical_path"]) or len(
        {row["logical_path"] for row in normalized}
    ) != len(normalized):
        _fail("core source manifest files must be unique and sorted")
    expected_revision = canonical_sha256(
        {
            "schema": "switchdoor-stage7b-core-source-bytes-v1",
            "files": normalized,
        }
    )
    unsigned = dict(value)
    unsigned.pop("core_source_manifest_sha256", None)
    if source_revision != expected_revision or canonical_sha256(unsigned) != digest:
        _fail("core source manifest digest does not match its content")
    if require_current and dict(value) != build_core_source_manifest():
        _fail("current core source bytes differ from the pre-root manifest")
    return dict(value)


__all__ = [
    "BOUND_PACKAGES",
    "SOURCE_MANIFEST_FIELDS",
    "SOURCE_MANIFEST_SCHEMA",
    "build_core_source_manifest",
    "validate_core_source_manifest",
]
