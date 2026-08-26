from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .contracts import CONFIG_PATH, ContractError, canonical_json_sha256, load_config
from .measurement import measure_baselines
from .report import write_json, write_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-predictor-baselines",
        description="Measure the source-matched J2b and J2h baseline controls.",
    )
    parser.add_argument("--config", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate-config")

    measure = commands.add_parser("measure")
    measure.add_argument("--j2b-root", type=Path, required=True)
    measure.add_argument("--j2h-root", type=Path, required=True)
    measure.add_argument("--device", default="cuda")
    measure.add_argument("--batch-size", type=int, default=64)
    measure.add_argument("--result-json", type=Path, required=True)
    measure.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "measure":
            _prepare_measurement_outputs(args)
        config = load_config(args.config)
        if args.command == "validate-config":
            print(f"VALID {canonical_json_sha256(config)}")
            return
        result = measure_baselines(
            args.j2b_root,
            args.j2h_root,
            device=args.device,
            batch_size=args.batch_size,
            config=config,
        )
        write_json(args.result_json, result)
        write_markdown(args.output, result)
    except ContractError as exc:
        raise SystemExit(f"CONTRACT_INVALID: {exc}") from exc


def _prepare_measurement_outputs(args: argparse.Namespace) -> None:
    config_path = args.config if args.config is not None else CONFIG_PATH
    input_paths = {
        Path(config_path).resolve(),
        Path(args.j2b_root).resolve(),
        Path(args.j2h_root).resolve(),
    }
    source_roots = [Path(args.j2b_root).resolve(), Path(args.j2h_root).resolve()]
    if source_roots[0] == source_roots[1]:
        raise ContractError("J2b and J2h source roots must be distinct")
    outputs = [Path(args.result_json), Path(args.output)]
    if any(path.is_symlink() for path in outputs):
        raise ContractError("output paths must not be symbolic links")
    output_paths = [path.resolve() for path in outputs]
    if len(set(output_paths)) != len(output_paths):
        raise ContractError("result JSON and returned Markdown must be different files")
    if (
        output_paths[0] in output_paths[1].parents
        or output_paths[1] in output_paths[0].parents
    ):
        raise ContractError("one output path must not contain the other")
    if any(path in input_paths for path in output_paths):
        raise ContractError("an output path overlaps a source input")
    if any(
        output.is_relative_to(source_root)
        for output in output_paths
        for source_root in source_roots
    ):
        raise ContractError("outputs must be outside both frozen source experiments")
    for path in outputs:
        if path.is_dir():
            raise ContractError(f"output path is a directory: {path}")
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise ContractError(f"cannot clear stale output: {path}") from exc
