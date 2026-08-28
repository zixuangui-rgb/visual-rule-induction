from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .configuration import load_config
from .evaluation import make_report, run_suite, validate_scientific_contract


def _write_json(payload: dict[str, object], output: str | None) -> None:
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if output is None:
        print(rendered)
        return
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered + "\n", encoding="utf-8")
    print(f"wrote {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the lightweight Switch-Door symbolic Oracle diagnostic."
    )
    parser.add_argument(
        "--config",
        default="config/experiment.json",
        help="Path to the scientific configuration JSON.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate scenarios, solvability, and identifiability.",
    )
    validate_parser.add_argument("--output")

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Run both Oracle conditions on every configured episode.",
    )
    evaluate_parser.add_argument("--output")
    evaluate_parser.add_argument(
        "--include-traces",
        action="store_true",
        help="Include every state/action/candidate transition in the report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)

    if args.command == "validate":
        payload = validate_scientific_contract(config)
    elif args.command == "evaluate":
        episodes = run_suite(config)
        payload = make_report(
            config,
            episodes,
            include_traces=args.include_traces,
        )
    else:
        raise AssertionError(f"unhandled command: {args.command}")

    _write_json(payload, args.output)
    return 0

