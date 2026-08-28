from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from .common import (
    ContractError,
    experiment_root,
    load_config,
    paths,
    sha256_file,
    write_json,
)


def j2a_root(base: Path | None = None) -> Path:
    root = experiment_root() if base is None else base
    sibling = load_config(root)["dependencies"]["j2a_sibling"]
    return root.parent / str(sibling)


def bootstrap_j2a(base: Path | None = None) -> dict[str, Any]:
    parent = j2a_root(base)
    source = (parent / "src").resolve()
    if not source.is_dir():
        raise ContractError(f"J2a source missing: {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from switchdoor_j2a import data, dependency, freeze, training

    return {
        "root": parent,
        "data": data,
        "dependency": dependency,
        "freeze": freeze,
        "training": training,
    }


def bootstrap_j1(base: Path | None = None) -> tuple[Any, Any, Any]:
    modules = bootstrap_j2a(base)
    return modules["dependency"].bootstrap_j1(modules["root"])


def prior_data_roots(base: Path | None = None) -> list[Path]:
    root = experiment_root() if base is None else base
    modules = bootstrap_j2a(root)
    j2a = modules["root"]
    j1, j15, probe = modules["dependency"].dependency_roots(j2a)
    static = root.parent / str(
        load_config(root)["dependencies"]["static_probe_sibling"]
    )
    return [j1, j15, probe, static, j2a]


def _checkpoint_paths(base: Path) -> list[Path]:
    config = load_config(base)
    parent = j2a_root(base)
    return [
        parent
        / "artifacts/checkpoints"
        / condition
        / f"seed_{int(seed)}.pt"
        for condition in config["models"]["checkpoint_conditions"]
        for seed in config["models"]["checkpoint_seeds"]
    ]


def verify_dependencies(
    base: Path | None = None, *, write_snapshot: bool = False
) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root)
    modules = bootstrap_j2a(root)
    parent = modules["root"]
    modules["freeze"].verify_freeze(parent)
    j2a_config = json.loads(
        (parent / "config/experiment.json").read_text(encoding="utf-8")
    )
    if j2a_config.get("protocol_id") != config["models"]["source_protocol"]:
        raise ContractError("J2a source protocol differs")
    final_audit = parent / "results/FINAL_AUDIT.json"
    if not final_audit.is_file():
        raise ContractError("J2a final audit is missing")
    final_value = json.loads(final_audit.read_text(encoding="utf-8"))
    if final_value.get("evidence_validity_audit") != "pass":
        raise ContractError("J2a final audit did not pass")
    freeze_value = json.loads(
        (parent / "SCIENTIFIC_FREEZE.json").read_text(encoding="utf-8")
    )
    frozen_hashes = freeze_value.get("scientific_file_sha256", {})
    checkpoints: dict[str, str] = {}
    for path in _checkpoint_paths(root):
        if not path.is_file():
            raise ContractError(f"J2a checkpoint missing: {path}")
        relative_to_j2a = str(path.relative_to(parent))
        actual = sha256_file(path)
        if frozen_hashes.get(relative_to_j2a) != actual:
            raise ContractError(f"J2a checkpoint is not the frozen file: {path}")
        checkpoints[str(path.relative_to(root.parent))] = actual
    snapshot = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "j2a_protocol_id": j2a_config["protocol_id"],
        "j2a_freeze_sha256": sha256_file(parent / "SCIENTIFIC_FREEZE.json"),
        "j2a_final_audit_sha256": sha256_file(final_audit),
        "j2a_train_stats_sha256": sha256_file(
            parent / "artifacts/train_latent_stats.json"
        ),
        "j2a_checkpoints": dict(sorted(checkpoints.items())),
        "j2a_files_are_read_only_dependencies": True,
    }
    if write_snapshot:
        destination = paths(root)["snapshot"]
        if destination.is_file():
            observed = json.loads(destination.read_text(encoding="utf-8"))
            if observed != snapshot:
                raise ContractError("dependency snapshot changed")
        else:
            write_json(destination, snapshot)
    return snapshot

