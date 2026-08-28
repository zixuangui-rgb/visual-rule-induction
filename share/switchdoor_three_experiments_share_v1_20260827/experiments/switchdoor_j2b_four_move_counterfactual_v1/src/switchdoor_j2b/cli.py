from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .audit import audit_final
from .data import extract_features, prepare_confirmation
from .evaluation import evaluate_all
from .freeze import create_freeze, verify_freeze


def _print(value: object) -> None:
    print(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "SwitchDoor J2b frozen J2a same-state four-MOVE evaluation"
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "freeze",
        help="freeze the J2b protocol and the six existing J2a checkpoints",
    )
    subparsers.add_parser(
        "verify-freeze",
        help="verify the scientific freeze without changing evidence",
    )
    subparsers.add_parser(
        "prepare-confirmation",
        help="generate the fresh, post-freeze J2b confirmation split",
    )

    extract = subparsers.add_parser(
        "extract",
        help="extract frozen V-JEPA features for J2b confirmation frames",
    )
    extract.add_argument("--source-root", type=Path, required=True)
    extract.add_argument("--checkpoint", type=Path, required=True)
    extract.add_argument("--device", default="cpu")
    extract.add_argument("--batch-size", type=int, default=8)

    evaluate = subparsers.add_parser(
        "evaluate",
        help="evaluate all six frozen J2a checkpoints; no training occurs",
    )
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--batch-size", type=int, default=64)

    subparsers.add_parser(
        "audit-final",
        help="verify evidence identity, denominators, and reported results",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "freeze":
        _print(create_freeze())
    elif args.command == "verify-freeze":
        _print(verify_freeze())
    elif args.command == "prepare-confirmation":
        _print(prepare_confirmation())
    elif args.command == "extract":
        _print(
            extract_features(
                source_root=args.source_root,
                checkpoint_path=args.checkpoint,
                device=args.device,
                batch_size=args.batch_size,
            )
        )
    elif args.command == "evaluate":
        _print(
            evaluate_all(
                device=args.device,
                batch_size=args.batch_size,
            )
        )
    elif args.command == "audit-final":
        _print(audit_final())
    else:
        raise AssertionError(args.command)
    return 0
