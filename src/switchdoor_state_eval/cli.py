"""Command-line entrypoints used by local tests and server Claude Code."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Sequence

from .audit import audit_prepared_dataset
from .backend import (
    HuggingFaceQwenBackend,
    MockBackend,
    cache_fixed_snapshot,
    load_server_config,
)
from .common import read_jsonl
from .dataset import prepare_dataset
from .pipeline import execute_experiment
from .protocol import load_protocol
from .reporting import write_report


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _verify_delivery_checkout() -> None:
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "verify_package.py"),
            "--require-clean",
        ],
        cwd=root,
        check=True,
    )


@contextmanager
def _formal_run_startup_lock(run_root: Path):
    """Prevent a second formal process from loading another 9B before run locking."""

    root = run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        root / ".formal-run-startup.lock",
        os.O_RDWR | os.O_CREAT,
        0o600,
    )
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "another formal run owns this runs_root; model was not loaded"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-state-eval",
        description="Auditable Qwen3.5-9B single-frame state-perception experiment.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "validate-protocol",
        help="Validate only frozen scientific inputs; performs no model call.",
    )

    prepare = subparsers.add_parser(
        "prepare",
        help="Generate both splits, images, labels, schedule, and audits.",
    )
    prepare.add_argument("--output", type=Path, required=True)

    audit = subparsers.add_parser(
        "audit",
        help="Recompute all model-free prepared-data checks.",
    )
    audit.add_argument("--prepared", type=Path, required=True)

    cache = subparsers.add_parser(
        "cache-model",
        help="Download the frozen model snapshot, then exit before formal scoring.",
    )
    cache.add_argument("--server", type=Path, required=True)

    run = subparsers.add_parser(
        "run-all",
        help="Run Selection, freeze Top-2, run Confirmation, and report.",
    )
    run.add_argument("--server", type=Path, required=True)

    report = subparsers.add_parser(
        "report",
        help="Rebuild report.md from immutable run artifacts.",
    )
    report.add_argument("--run", type=Path, required=True)

    smoke = subparsers.add_parser(
        "mock-smoke",
        help="Run the complete pipeline without Torch, CUDA, or model weights.",
    )
    smoke.add_argument(
        "--work-root",
        type=Path,
        default=None,
        help="Optional empty parent directory for visible smoke artifacts.",
    )
    smoke.add_argument(
        "--mode",
        choices=("oracle", "constant_wrong"),
        default="oracle",
    )
    return parser


def _mock_smoke(
    *,
    protocol: dict[str, Any],
    work_root: Path | None,
    mode: str,
) -> dict[str, Any]:
    if work_root is None:
        parent = Path(tempfile.mkdtemp(prefix="switchdoor-state-smoke."))
    else:
        parent = work_root.resolve()
        parent.mkdir(parents=True, exist_ok=True)
    prepared = parent / "prepared"
    run = parent / "run"
    if not prepared.exists():
        prepare_dataset(prepared, protocol=protocol)
    audit_prepared_dataset(prepared, protocol=protocol)
    labels = (
        read_jsonl(prepared / "private" / "selection_labels.jsonl")
        + read_jsonl(prepared / "private" / "confirmation_labels.jsonl")
    )
    answers = {row["scene_id"]: row["target"] for row in labels}
    backend = MockBackend(answers, mode=mode)
    result = execute_experiment(
        backend=backend,
        prepared_root=prepared,
        run_root=run,
        protocol=protocol,
    )
    report_path = write_report(run)
    return {
        "status": "PASS",
        "formal_model_calls": 0,
        "mock_mode": mode,
        "prepared_root": str(prepared),
        "run_root": str(run),
        "report_path": str(report_path),
        "summary": result["summary"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = load_protocol()
    if args.command == "validate-protocol":
        _print({"status": "PASS", "protocol_id": protocol["protocol_id"]})
        return 0
    if args.command == "prepare":
        _print(prepare_dataset(args.output, protocol=protocol))
        return 0
    if args.command == "audit":
        _print(audit_prepared_dataset(args.prepared, protocol=protocol))
        return 0
    if args.command == "cache-model":
        server = load_server_config(args.server)
        _print(cache_fixed_snapshot(protocol=protocol, server=server))
        return 0
    if args.command == "run-all":
        server = load_server_config(args.server)
        prepared = Path(server["prepared_root"])
        run = Path(server["runs_root"])
        with _formal_run_startup_lock(run):
            _verify_delivery_checkout()
            audit_prepared_dataset(prepared, protocol=protocol)
            backend = HuggingFaceQwenBackend.load(
                protocol=protocol,
                server=server,
            )
            result = execute_experiment(
                backend=backend,
                prepared_root=prepared,
                run_root=run,
                protocol=protocol,
            )
            report_path = write_report(run)
        _print(
            {
                "status": "COMPLETE",
                "summary": result["summary"],
                "report_path": str(report_path),
            }
        )
        return 0
    if args.command == "report":
        _print({"report_path": str(write_report(args.run))})
        return 0
    if args.command == "mock-smoke":
        _print(
            _mock_smoke(
                protocol=protocol,
                work_root=args.work_root,
                mode=args.mode,
            )
        )
        return 0
    raise AssertionError("unreachable CLI command")
