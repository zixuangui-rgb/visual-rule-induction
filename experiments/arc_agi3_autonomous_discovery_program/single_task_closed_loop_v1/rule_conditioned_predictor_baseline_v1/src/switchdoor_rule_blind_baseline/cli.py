from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .canonicalize import canonicalize_npz, read_rows
from .contracts import canonical_json_sha256, load_config
from .report import load_score, write_report
from .scoring import score_rows, write_score


def _default_config() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "experiment.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SwitchDoor rule-blind baseline")
    parser.add_argument("--config", type=Path, default=_default_config())
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate-config")

    canonicalize = subparsers.add_parser("canonicalize")
    canonicalize.add_argument("--input", type=Path, required=True)
    canonicalize.add_argument("--receipt", type=Path, required=True)
    canonicalize.add_argument("--output", type=Path, required=True)

    score = subparsers.add_parser("score")
    score.add_argument("--rows", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)

    render = subparsers.add_parser("render")
    render.add_argument("--input", type=Path, required=True)
    render.add_argument("--receipt", type=Path, required=True)
    render.add_argument("--score", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "validate-config":
        print(f"VALID {canonical_json_sha256(config)}")
        return
    if args.command == "canonicalize":
        rows = canonicalize_npz(args.input, args.receipt, args.output, config)
        print(f"WROTE {len(rows)} {args.output}")
        return
    if args.command == "score":
        value = score_rows(read_rows(args.rows), config)
        write_score(args.output, value)
        print(f"WROTE {args.output}")
        return
    if args.command == "render":
        write_report(args.output, load_score(args.score), args.input, args.receipt, config)
        print(f"WROTE {args.output}")
        return
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    main()
