from __future__ import annotations

import copy
from pathlib import Path

import pytest

import switchdoor_stage7b.source_identity as source_module
from switchdoor_stage7b.contracts import ContractError, canonical_sha256
from switchdoor_stage7b.source_identity import (
    BOUND_PACKAGES,
    build_core_source_manifest,
    validate_core_source_manifest,
)


def test_current_core_source_manifest_is_path_free_and_replayable() -> None:
    manifest = build_core_source_manifest()
    assert validate_core_source_manifest(manifest) == manifest
    assert len(manifest["source_revision"]) == 64
    logical_paths = [row["logical_path"] for row in manifest["files"]]
    assert logical_paths == sorted(logical_paths)
    assert all(not Path(path).is_absolute() for path in logical_paths)
    assert {path.split("/", 1)[0] for path in logical_paths} == set(BOUND_PACKAGES)


def test_source_manifest_rejects_rehashed_behavior_tamper() -> None:
    manifest = build_core_source_manifest()
    altered = copy.deepcopy(manifest)
    altered["files"][0]["sha256"] = "0" * 64
    altered["source_revision"] = canonical_sha256(
        {
            "schema": "switchdoor-stage7b-core-source-bytes-v1",
            "files": altered["files"],
        }
    )
    altered.pop("core_source_manifest_sha256")
    altered["core_source_manifest_sha256"] = canonical_sha256(altered)
    with pytest.raises(ContractError, match="current core source bytes differ"):
        validate_core_source_manifest(altered)


def test_source_identity_ignores_location_docs_and_cache_but_binds_code_and_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    roots = [tmp_path / "checkout-a", tmp_path / "checkout-b"]
    for index, root in enumerate(roots):
        (root / "config").mkdir(parents=True)
        (root / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
        (root / "behavior.py").write_text("def decide(): return 1\n", encoding="utf-8")
        (root / "config" / "experiment.json").write_text('{"fixed":true}\n', encoding="utf-8")
        (root / "README.md").write_text(f"different docs {index}\n", encoding="utf-8")
        (root / "__pycache__").mkdir()
        (root / "__pycache__" / "behavior.pyc").write_bytes(bytes([index]))

    selected = {"root": roots[0]}
    monkeypatch.setattr(source_module, "BOUND_PACKAGES", ("fake_core",))
    monkeypatch.setattr(source_module, "_package_root", lambda _name: selected["root"])
    monkeypatch.setattr(
        source_module,
        "_config_path",
        lambda _name: selected["root"] / "config" / "experiment.json",
    )
    first = source_module.build_core_source_manifest()
    selected["root"] = roots[1]
    second = source_module.build_core_source_manifest()
    assert first == second
    assert source_module.validate_core_source_manifest(first) == first

    (roots[1] / "README.md").write_text("another irrelevant edit\n", encoding="utf-8")
    (roots[1] / "__pycache__" / "behavior.pyc").write_bytes(b"new cache")
    assert source_module.build_core_source_manifest() == first

    (roots[1] / "behavior.py").write_text("def decide(): return 2\n", encoding="utf-8")
    with pytest.raises(ContractError, match="current core source bytes differ"):
        source_module.validate_core_source_manifest(first)
