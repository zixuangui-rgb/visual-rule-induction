from __future__ import annotations

import argparse
import json

from .config import load_config
from .data import audit_dataset, build_dataset
from .inference import run_reference_hf
from .requests import audit_requests, build_requests
from .scoring import score


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SwitchDoor J4A bare Qwen3.5-9B evidence-to-rule experiment"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-data")
    prepare.add_argument("--source", required=True)

    subparsers.add_parser("validate-config")
    subparsers.add_parser("audit-data")

    build = subparsers.add_parser("build-requests")
    build.add_argument("--output-dir", required=True)

    audit = subparsers.add_parser("audit-requests")
    audit.add_argument("--request-dir", required=True)

    run = subparsers.add_parser("run-hf")
    run.add_argument("--requests", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--runtime", required=True)

    scoring = subparsers.add_parser("score")
    scoring.add_argument("--request-dir", required=True)
    scoring.add_argument("--response-dir", required=True)
    scoring.add_argument("--output-dir", required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "prepare-data":
        result = build_dataset(args.source)
    elif args.command == "validate-config":
        config = load_config()
        result = {
            "protocol_id": config["protocol_id"],
            "model_id": config["model"]["model_id"],
            "model_revision": config["model"]["revision"],
            "adapter": config["model"]["adapter"],
            "new_training": config["model"]["new_training"],
            "precision": config["model"]["precision"],
            "quantization": config["model"]["quantization"],
            "performance_gate": config["evaluation"]["performance_gate"],
        }
    elif args.command == "audit-data":
        result = audit_dataset()
    elif args.command == "build-requests":
        result = build_requests(args.output_dir)
    elif args.command == "audit-requests":
        result = audit_requests(args.request_dir)
    elif args.command == "run-hf":
        result = run_reference_hf(args.requests, args.output, args.runtime)
    elif args.command == "score":
        result = score(args.request_dir, args.response_dir, args.output_dir)
    else:  # pragma: no cover
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
