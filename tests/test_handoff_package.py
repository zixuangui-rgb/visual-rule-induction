from __future__ import annotations

import importlib.util
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
VERIFIER_SPEC = importlib.util.spec_from_file_location(
    "handoff_verifier_under_test",
    ROOT / "scripts" / "verify_handoff.py",
)
if VERIFIER_SPEC is None or VERIFIER_SPEC.loader is None:
    raise RuntimeError("could not load handoff verifier")
VERIFIER = importlib.util.module_from_spec(VERIFIER_SPEC)
VERIFIER_SPEC.loader.exec_module(VERIFIER)


class HandoffPackageTests(unittest.TestCase):
    def test_handoff_verifier_accepts_current_checkout(self) -> None:
        completed = subprocess.run(
            [sys.executable, "scripts/verify_handoff.py"],
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["status"], "HANDOFF_VERIFICATION_PASS")
        self.assertTrue(payload["git_coverage_checked"])

    def test_package_identity_matches_protocol_and_lock(self) -> None:
        package = json.loads(
            (ROOT / "handoff" / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8")
        )
        protocol = json.loads(
            (ROOT / "config" / "protocol.json").read_text(encoding="utf-8")
        )
        lock = json.loads(
            (ROOT / "config" / "protocol.lock.json").read_text(encoding="utf-8")
        )
        self.assertEqual(package["protocol_id"], protocol["protocol_id"])
        self.assertEqual(package["protocol_id"], lock["protocol_id"])
        self.assertEqual(package["model_id"], protocol["model"]["model_id"])
        self.assertEqual(package["model_revision"], protocol["model"]["revision"])
        self.assertEqual(
            package["implementation_status"],
            protocol["status"],
        )
        for relative in package["required_executables"]:
            mode = (ROOT / relative).stat().st_mode
            self.assertTrue(mode & stat.S_IXUSR, relative)

    def test_require_clean_rejects_dirty_git_state(self) -> None:
        package = {"package_id": "fixture", "protocol_id": "fixture-protocol"}
        with (
            mock.patch.object(VERIFIER, "_validate_package", return_value=package),
            mock.patch.object(VERIFIER, "_read_source_manifest", return_value={}),
            mock.patch.object(
                VERIFIER,
                "_git_tracked_files",
                return_value={VERIFIER.SOURCE_MANIFEST_RELATIVE},
            ),
            mock.patch.object(
                VERIFIER,
                "_git_state",
                return_value=("a" * 40, [" M tracked.txt"]),
            ),
        ):
            with self.assertRaisesRegex(
                VERIFIER.HandoffError,
                "Git checkout is not clean",
            ):
                VERIFIER.verify(require_clean=True)

    def test_index_reader_ignores_unstaged_worktree_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(
                ["git", "init", "-q"],
                cwd=root,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            path = root / "tracked.txt"
            path.write_bytes(b"committed\n")
            subprocess.run(["git", "add", "tracked.txt"], cwd=root, check=True)
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Handoff Test",
                    "-c",
                    "user.email=handoff@example.invalid",
                    "commit",
                    "-q",
                    "-m",
                    "fixture",
                ],
                cwd=root,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            path.write_bytes(b"staged\n")
            subprocess.run(["git", "add", "tracked.txt"], cwd=root, check=True)
            path.write_bytes(b"unstaged-working-tree\n")

            with mock.patch.object(VERIFIER, "ROOT", root):
                self.assertEqual(
                    VERIFIER._git_index_bytes("tracked.txt"),
                    b"staged\n",
                )
            self.assertEqual(path.read_bytes(), b"unstaged-working-tree\n")


if __name__ == "__main__":
    unittest.main()
