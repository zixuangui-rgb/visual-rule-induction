from __future__ import annotations

import argparse
import json

from .config import load_config
from .data import audit_source, import_j4a_source
from .inference import run_reference_hf
from .panel import audit_panel, build_panel
from .scoring import make_mock_responses, score


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SwitchDoor J4B explicit-rule causal use experiment"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate-config")

    import_source = subparsers.add_parser("import-source")
    import_source.add_argument("--j4a-package", required=True)

    subparsers.add_parser("audit-source")

    build = subparsers.add_parser("build-panel")
    build.add_argument("--j4a-records", required=True)
    build.add_argument("--j4a-report", required=True)
    build.add_argument("--output-dir", required=True)

    audit = subparsers.add_parser("audit-panel")
    audit.add_argument("--j4a-records", required=True)
    audit.add_argument("--j4a-report", required=True)
    audit.add_argument("--panel-dir", required=True)

    run = subparsers.add_parser("run-hf")
    run.add_argument("--panel-dir", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--runtime", required=True)

    mock = subparsers.add_parser("mock-responses")
    mock.add_argument("--panel-dir", required=True)
    mock.add_argument("--output", required=True)
    mock.add_argument(
        "--mode", choices=("supplied", "true", "constant", "invalid"), required=True
    )

    scoring = subparsers.add_parser("score")
    scoring.add_argument("--panel-dir", required=True)
    scoring.add_argument("--responses", required=True)
    scoring.add_argument("--response-meta")
    scoring.add_argument("--output-dir", required=True)
    scoring.add_argument("--allow-mock", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "validate-config":
        config = load_config()
        result = {
            "protocol_id": config["protocol_id"],
            "stage": config["stage"],
            "model": config["model"],
            "request_count": config["design"]["request_count"],
            "primary_metric": config["evaluation"]["primary_metric"],
            "performance_gate": config["evaluation"]["performance_gate"],
        }
    elif args.command == "import-source":
        result = import_j4a_source(args.j4a_package)
    elif args.command == "audit-source":
        result = audit_source()
    elif args.command == "build-panel":
        result = build_panel(
            args.j4a_records, args.j4a_report, args.output_dir
        )
    elif args.command == "audit-panel":
        result = audit_panel(
            args.j4a_records, args.j4a_report, args.panel_dir
        )
    elif args.command == "run-hf":
        result = run_reference_hf(args.panel_dir, args.output, args.runtime)
    elif args.command == "mock-responses":
        result = make_mock_responses(args.panel_dir, args.output, args.mode)
    elif args.command == "score":
        result = score(
            args.panel_dir,
            args.responses,
            args.output_dir,
            response_meta=args.response_meta,
            allow_mock=args.allow_mock,
        )
    else:  # pragma: no cover
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
