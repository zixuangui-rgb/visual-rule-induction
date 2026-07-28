#!/usr/bin/env python3
"""Build the protocol lock and scoped handoff source manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switchdoor_state_eval.common import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    read_json,
    sha256_file,
)
from switchdoor_state_eval.audit import audit_prepared_dataset  # noqa: E402
from switchdoor_state_eval.protocol import (  # noqa: E402
    load_protocol,
    scientific_input_hashes,
)


MANIFEST_PATHS = {
    "handoff/PACKAGE_MANIFEST.json",
    "handoff/SOURCE_MANIFEST.sha256",
}
IGNORED_PARTS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "prepared",
    "runs",
    "model-cache",
}


def delivery_files() -> list[Path]:
    result = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        relative_text = relative.as_posix()
        if (
            not path.is_file()
            or path.is_symlink()
            or relative_text in MANIFEST_PATHS
            or any(part in IGNORED_PARTS for part in relative.parts)
            or any(part.endswith(".egg-info") for part in relative.parts)
            or relative_text == "config/server.local.json"
            or path.suffix in {".pyc", ".tmp"}
        ):
            continue
        result.append(path)
    return sorted(result)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepared",
        type=Path,
        required=True,
        help="A freshly audited prepared root made from this checkout.",
    )
    args = parser.parse_args()
    protocol = load_protocol()
    prepared_audit = audit_prepared_dataset(
        args.prepared,
        protocol=protocol,
        enforce_delivery_lock=False,
    )
    prepared_manifest = read_json(args.prepared / "dataset_manifest.json")
    if prepared_manifest["protocol_id"] != protocol["protocol_id"]:
        raise SystemExit("prepared protocol differs")
    expected_semantic = prepared_audit["semantic_sha256"]
    lock = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "scientific_input_hashes": scientific_input_hashes(),
        "expected_dataset_id": prepared_manifest["dataset_id"],
        "expected_dataset_semantic_sha256": expected_semantic,
        "expected_selection_scored_requests": 288,
        "expected_confirmation_scored_requests": [72, 108],
        "expected_total_scored_requests": [360, 396],
        "accuracy_gate_count": 0,
        "note": (
            "Artifact-manifest and PNG-compressed-byte hashes are machine-local; "
            "semantic and decoded-pixel identities are the cross-machine contract."
        ),
    }
    atomic_write_json(
        ROOT / "config" / "protocol.lock.json",
        lock,
        overwrite=True,
    )
    lines = [
        f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}"
        for path in delivery_files()
    ]
    source_text = "\n".join(lines) + "\n"
    source_path = ROOT / "handoff" / "SOURCE_MANIFEST.sha256"
    atomic_write_text(source_path, source_text, overwrite=True)
    package = {
        "schema_version": 1,
        "package_id": "qwen35-9b-switchdoor-state-perception-factorial-v1-handoff",
        "protocol_id": protocol["protocol_id"],
        "intended_branch": "codex/state-perception-factorial-v1",
        "source_manifest": "handoff/SOURCE_MANIFEST.sha256",
        "source_manifest_sha256": sha256_file(source_path),
        "source_file_count": len(lines),
        "manifest_self_exclusions": sorted(MANIFEST_PATHS),
        "scientific_input_hashes": scientific_input_hashes(),
        "expected_dataset_semantic_sha256": expected_semantic,
    }
    atomic_write_json(
        ROOT / "handoff" / "PACKAGE_MANIFEST.json",
        package,
        overwrite=True,
    )
    print("PACKAGE_MANIFEST_BUILT")
    print(json.dumps(package, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
