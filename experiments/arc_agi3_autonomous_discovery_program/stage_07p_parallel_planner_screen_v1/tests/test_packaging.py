from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile


def test_built_wheel_runs_audit_config_from_packaged_resource(tmp_path: Path) -> None:
    package_root = Path(__file__).resolve().parents[1]
    wheel_dir = tmp_path / "wheel"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(wheel_dir),
        ],
        cwd=package_root,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = next(wheel_dir.glob("*.whl"))
    target = tmp_path / "site"
    with ZipFile(wheel) as archive:
        assert "switchdoor_stage7p/data/experiment.json" in archive.namelist()
        archive.extractall(target)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(target)
    completed = subprocess.run(
        [sys.executable, "-m", "switchdoor_stage7p", "audit-config"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    audit = json.loads(completed.stdout)
    assert audit["protocol_id"] == "switchdoor-stage7p-parallel-planner-screen-v1"
    assert audit["snapshot_rows"] == 2_048
