from __future__ import annotations

import argparse
import json

from .alignment import audit_bundle, build_alignment, inventory_sources
from .config import load_config
from .inference import run_reference_hf
from .panel import audit_panel, build_panel
from .scoring import score_panel


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SwitchDoor J4C frozen paired evidence-path diagnostic"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-config")
    subparsers.add_parser("show-contract")

    inventory = subparsers.add_parser("inventory-sources")
    inventory.add_argument("--j4a-package", required=True)
    inventory.add_argument("--upstream-package", required=True)

    build = subparsers.add_parser("build-alignment")
    build.add_argument("--j4a-package", required=True)
    build.add_argument("--upstream-package", required=True)
    build.add_argument("--output-dir", required=True)

    audit = subparsers.add_parser("audit-bundle")
    audit.add_argument("--data-dir")

    panel = subparsers.add_parser("build-panel")
    panel.add_argument("--output-dir", required=True)

    panel_audit = subparsers.add_parser("audit-panel")
    panel_audit.add_argument("--panel-dir", required=True)

    run = subparsers.add_parser("run-hf")
    run.add_argument("--panel-dir", required=True)
    run.add_argument("--responses", required=True)
    run.add_argument("--run-meta", required=True)
    run.add_argument("--runtime", required=True)

    score = subparsers.add_parser("score")
    score.add_argument("--panel-dir", required=True)
    score.add_argument("--responses", required=True)
    score.add_argument("--run-meta", required=True)
    score.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "validate-config":
        config = load_config()
        result = {
            "protocol_id": config["protocol_id"],
            "stage": config["stage"],
            "status": config["status"],
            "candidate_paths": config["candidate_paths"],
            "candidate_roots": config["candidate_data"]["root_count"],
            "candidate_tasks": config["candidate_data"]["task_count"],
            "run_frozen": True,
            "diagnostic_not_confirmation": True,
            "request_count": config["formal_run"]["request_count"],
            "performance_gate": config["evaluation"]["performance_gate"],
        }
    elif args.command == "show-contract":
        config = load_config()
        result = {
            "status": config["status"],
            "research_question": config["research_question"],
            "claim_boundary": config["claim_boundary"],
            "formal_run": config["formal_run"],
            "primary_metric": config["evaluation"]["primary_metric_family"],
            "performance_gate": None,
        }
    elif args.command == "inventory-sources":
        result = inventory_sources(args.j4a_package, args.upstream_package)
    elif args.command == "build-alignment":
        result = build_alignment(
            args.j4a_package, args.upstream_package, args.output_dir
        )
    elif args.command == "audit-bundle":
        result = audit_bundle(args.data_dir)
    elif args.command == "build-panel":
        result = build_panel(args.output_dir)
    elif args.command == "audit-panel":
        result = audit_panel(args.panel_dir)
    elif args.command == "run-hf":
        result = run_reference_hf(
            args.panel_dir,
            args.responses,
            args.run_meta,
            args.runtime,
        )
    elif args.command == "score":
        report = score_panel(
            args.panel_dir,
            args.responses,
            args.run_meta,
            args.output,
        )
        result = {
            "output": args.output,
            "primary_contrast": report["primary_contrast"],
            "primary_result": report["primary_result"],
            "performance_gate": None,
        }
    else:  # pragma: no cover
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
