from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .contracts import CONFIG_PATH, ContractError, canonical_json_sha256, load_config
from .replay import replay_baselines
from .report import write_json, write_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-predictor-baselines",
        description="Replay the source-matched J2b and J2h baseline controls.",
    )
    parser.add_argument("--config", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate-config")

    replay = commands.add_parser("replay")
    replay.add_argument("--j2b-config", type=Path, required=True)
    replay.add_argument("--j2h-config", type=Path, required=True)
    replay.add_argument("--j2b-summary", type=Path, required=True)
    replay.add_argument("--j2h-summary", type=Path, required=True)
    replay.add_argument("--j2b-result", type=Path, action="append", required=True)
    replay.add_argument("--j2h-result", type=Path, action="append", required=True)
    replay.add_argument("--result-json", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "replay":
            _prepare_replay_outputs(args)
        config = load_config(args.config)
        if args.command == "validate-config":
            print(f"VALID {canonical_json_sha256(config)}")
            return
        result = replay_baselines(
            args.j2b_config,
            args.j2h_config,
            args.j2b_summary,
            args.j2h_summary,
            args.j2b_result,
            args.j2h_result,
            config,
        )
        write_json(args.result_json, result)
        write_markdown(args.output, result)
    except ContractError as exc:
        raise SystemExit(f"CONTRACT_INVALID: {exc}") from exc


def _prepare_replay_outputs(args: argparse.Namespace) -> None:
    config_path = args.config if args.config is not None else CONFIG_PATH
    inputs = [
        config_path,
        args.j2b_config,
        args.j2h_config,
        args.j2b_summary,
        args.j2h_summary,
        *args.j2b_result,
        *args.j2h_result,
    ]
    input_paths = {Path(path).resolve() for path in inputs}
    outputs = [args.result_json, args.output]
    output_paths = [Path(path).resolve() for path in outputs]
    if len(set(output_paths)) != len(output_paths):
        raise ContractError("result JSON and returned Markdown must be different files")
    if any(path in input_paths for path in output_paths):
        raise ContractError("an output path overlaps a source input")
    for path in output_paths:
        if path.is_dir():
            raise ContractError(f"output path is a directory: {path}")
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise ContractError(f"cannot clear stale output: {path}") from exc
