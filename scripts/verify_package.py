#!/usr/bin/env python3
"""Verify the new branch as a self-contained, scoped server handoff."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switchdoor_state_eval.common import read_json, sha256_file  # noqa: E402
from switchdoor_state_eval.protocol import (  # noqa: E402
    load_protocol,
    scientific_input_hashes,
)

from build_package_manifest import (  # noqa: E402
    MANIFEST_PATHS,
    delivery_files,
)


def _git(*args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-clean", action="store_true")
    args = parser.parse_args()
    protocol = load_protocol()
    lock = read_json(ROOT / "config" / "protocol.lock.json")
    package = read_json(ROOT / "handoff" / "PACKAGE_MANIFEST.json")
    source_path = ROOT / package["source_manifest"]
    if sha256_file(source_path) != package["source_manifest_sha256"]:
        raise SystemExit("source manifest hash differs")
    actual_lines = [
        f"{sha256_file(path)}  {path.relative_to(ROOT).as_posix()}"
        for path in delivery_files()
    ]
    recorded_lines = source_path.read_text(encoding="utf-8").splitlines()
    if recorded_lines != actual_lines:
        raise SystemExit("source manifest content or coverage differs")
    if package["source_file_count"] != len(actual_lines):
        raise SystemExit("source manifest file count differs")
    if package["manifest_self_exclusions"] != sorted(MANIFEST_PATHS):
        raise SystemExit("manifest self-exclusion contract differs")
    hashes = scientific_input_hashes()
    if (
        package["protocol_id"] != protocol["protocol_id"]
        or package["scientific_input_hashes"] != hashes
        or lock["protocol_id"] != protocol["protocol_id"]
        or lock["scientific_input_hashes"] != hashes
        or package["expected_dataset_semantic_sha256"]
        != lock["expected_dataset_semantic_sha256"]
        or lock["accuracy_gate_count"] != 0
    ):
        raise SystemExit("protocol lock or scientific input binding differs")
    tracked = set(_git("ls-files").splitlines())
    expected_tracked = {
        path.relative_to(ROOT).as_posix() for path in delivery_files()
    } | MANIFEST_PATHS
    if tracked and tracked != expected_tracked:
        missing = sorted(expected_tracked - tracked)
        extra = sorted(tracked - expected_tracked)
        raise SystemExit(
            f"Git tracked coverage differs; missing={missing[:5]}, extra={extra[:5]}"
        )
    if args.require_clean:
        status = _git("status", "--porcelain=v1", "--untracked-files=all")
        if status:
            raise SystemExit("checkout is not clean:\n" + status)
    print("PACKAGE_VERIFICATION_PASS")
    print(f"protocol_id={protocol['protocol_id']}")
    print(f"source_files={len(actual_lines)}")
    print(f"semantic_sha256={lock['expected_dataset_semantic_sha256']}")
    if tracked:
        print(f"git_commit={_git('rev-parse', 'HEAD').strip()}")
        print(f"git_branch={_git('branch', '--show-current').strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
