from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from .assets import materialize_probe_assets
from .common import ContractError, package_root, sha256_file, write_json
from .config import contract_summary, load_config, validate_config
from .data import audit_dataset, materialize_dataset
from .evidence import validate_evidence_file
from .freshness import build_prior_registry
from .inference import run_adapter
from .observed_exporter import (
    FORMAL_J4C_SAMPLE_COUNT,
    build_j4c_parity_receipt,
    check_j4c_parity,
    create_verified_vjepa_observer,
    export_observed_evidence,
    validate_formal_j4c_parity_receipt,
    validate_j4c_public_source,
)
from .panel import audit_panel, build_panel
from .scoring import score_experiment
from .selection import freeze_j4c_selection


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def _add_observer_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    """Add environment-adaptable paths for the frozen observed front end."""

    parser.add_argument("--vjepa-source-root", required=True)
    parser.add_argument("--encoder-checkpoint", required=True)
    parser.add_argument(
        "--probe",
        action="append",
        required=True,
        metavar="SEED=PATH",
        help="repeat once for each of the three frozen probe heads",
    )
    parser.add_argument("--feature-cache", required=True)
    parser.add_argument(
        "--device",
        default="auto",
        help="runtime device such as auto, cuda, mps or cpu; not a scientific variable",
    )


def _probe_paths(values: Sequence[str]) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for value in values:
        seed_text, separator, path_text = value.partition("=")
        if not separator or not path_text:
            raise ContractError("each --probe must be SEED=PATH")
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ContractError("each --probe seed must be an integer") from exc
        if seed in result:
            raise ContractError(f"duplicate --probe seed: {seed}")
        result[seed] = Path(path_text)
    return result


def _export_parity_inputs(
    *,
    split: str,
    parity_receipt: str | None,
    j4c_package: str | None,
) -> tuple[Path, Path] | None:
    """Validate the paired provenance inputs required by formal export."""

    if split not in {"development", "confirmation"}:
        raise ContractError("observed evidence split is unsupported")
    if split == "confirmation" and (not parity_receipt or not j4c_package):
        raise ContractError(
            "confirmation export requires the full J4C parity receipt and its "
            "J4C package"
        )
    if bool(parity_receipt) != bool(j4c_package):
        raise ContractError(
            "--parity-receipt and --j4c-package must be supplied together"
        )
    if not parity_receipt:
        return None
    return Path(parity_receipt), Path(str(j4c_package))


def _verified_observer(args: argparse.Namespace, config: dict[str, Any]) -> Any:
    spec = config["j4c_selection"]["structured_frontend_spec"]
    encoder = spec["encoder"]
    probes = spec["probes"]
    return create_verified_vjepa_observer(
        source_root=args.vjepa_source_root,
        checkpoint_path=args.encoder_checkpoint,
        cache_dir=args.feature_cache,
        probe_paths=_probe_paths(args.probe),
        expected_source_commit=encoder["source_commit"],
        expected_checkpoint_sha256=encoder["checkpoint_sha256"],
        expected_probe_sha256={item["seed"]: item["sha256"] for item in probes},
        device=args.device,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-j5a",
        description="Fresh paired SwitchDoor rule-to-action evaluation",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("summary", help="show the current scientific freeze state")

    materialize = subparsers.add_parser(
        "materialize-probes",
        help="decode and verify the three bundled frozen probe heads",
    )
    materialize.add_argument("--output-dir", required=True)

    freeze = subparsers.add_parser(
        "freeze-j4c-selection",
        help="verify the real J4C report and atomically freeze J5A",
    )
    freeze.add_argument("--report", required=True)

    registry = subparsers.add_parser(
        "build-prior-registry", help="build the prior semantic-orbit registry"
    )
    registry.add_argument("--source", action="append", required=True)
    registry.add_argument("--output", required=True)

    generate = subparsers.add_parser(
        "generate-data", help="materialize deterministic fresh J5A data"
    )
    generate.add_argument("--output", required=True)
    generate.add_argument("--prior-registry")
    generate.add_argument(
        "--smoke-roots-per-split",
        type=int,
        help="integration-only root limit; omitted means the formal 8/64 dataset",
    )

    audit_data = subparsers.add_parser(
        "audit-data", help="re-open and audit a generated dataset"
    )
    audit_data.add_argument("--data-dir", required=True)
    audit_data.add_argument("--prior-registry")

    parity = subparsers.add_parser(
        "check-j4c-observed-parity",
        help="replay public J4C rows and verify exact observed-payload compatibility",
    )
    parity.add_argument("--j4c-package", required=True)
    parity.add_argument(
        "--limit",
        type=int,
        help="development smoke only; omit for the full formal compatibility check",
    )
    parity.add_argument(
        "--output",
        required=True,
        help="machine-readable parity receipt (formal when --limit is omitted)",
    )
    _add_observer_runtime_arguments(parity)

    export = subparsers.add_parser(
        "export-observed-evidence",
        help="produce the selected three-record observed evidence from fresh H0/H1/H2 PNGs",
    )
    export.add_argument(
        "--split", choices=("development", "confirmation"), required=True
    )
    export.add_argument("--data-dir", default="data")
    export.add_argument("--output", required=True)
    export.add_argument(
        "--parity-receipt",
        help="required for confirmation; output of the full J4C parity command",
    )
    export.add_argument(
        "--j4c-package",
        help="required with a parity receipt to recheck its public aligned-sample hash",
    )
    _add_observer_runtime_arguments(export)

    evidence = subparsers.add_parser(
        "validate-evidence", help="validate selected-path observer evidence"
    )
    evidence.add_argument("--input", required=True)
    evidence.add_argument(
        "--split", choices=("development", "confirmation"), required=True
    )
    evidence.add_argument("--data-dir", default="data")

    panel = subparsers.add_parser(
        "build-panel", help="build the frozen paired model request panel"
    )
    panel.add_argument("--data-dir", required=True)
    panel.add_argument("--evidence", required=True)
    panel.add_argument("--output", required=True)
    panel.add_argument(
        "--split", choices=("development", "confirmation"), default="confirmation"
    )

    audit_panel_parser = subparsers.add_parser(
        "audit-panel", help="reconstruct and audit a paired request panel"
    )
    audit_panel_parser.add_argument("--panel-dir", required=True)
    audit_panel_parser.add_argument("--data-dir", required=True)
    audit_panel_parser.add_argument("--evidence", required=True)
    audit_panel_parser.add_argument(
        "--split", choices=("development", "confirmation"), default="confirmation"
    )

    run = subparsers.add_parser(
        "run", help="run the portable server adapter on a sealed request panel"
    )
    run.add_argument("--panel-dir", required=True)
    run.add_argument("--runtime", required=True)
    run.add_argument("--output-dir", required=True)

    score = subparsers.add_parser(
        "score", help="execute inferred rules and score the fixed denominator"
    )
    score.add_argument("--data-dir", required=True)
    score.add_argument("--panel-dir", required=True)
    score.add_argument("--evidence", required=True)
    score.add_argument("--responses", required=True)
    score.add_argument("--run-meta", required=True)
    score.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    root = package_root()
    try:
        if args.command == "summary":
            _print(contract_summary(root))
        elif args.command == "materialize-probes":
            _print(materialize_probe_assets(args.output_dir, base=root))
        elif args.command == "freeze-j4c-selection":
            _print(
                freeze_j4c_selection(
                    config_path=root / "config/experiment.json",
                    report_path=args.report,
                )
            )
        elif args.command == "build-prior-registry":
            _print(build_prior_registry(args.source, args.output))
        elif args.command == "generate-data":
            limit = args.smoke_roots_per_split
            if limit is not None and limit <= 0:
                raise ContractError("smoke root limit must be positive")
            split_limits = (
                None
                if limit is None
                else {"development": limit, "confirmation": limit}
            )
            _print(
                materialize_dataset(
                    args.output,
                    prior_registry_path=args.prior_registry,
                    split_limits=split_limits,
                )
            )
        elif args.command == "audit-data":
            _print(
                audit_dataset(
                    args.data_dir,
                    prior_registry_path=args.prior_registry,
                )
            )
        elif args.command == "check-j4c-observed-parity":
            if args.limit is not None and args.limit <= 0:
                raise ContractError("parity limit must be positive")
            config = load_config(root)
            formal_full_parity = args.limit is None
            if formal_full_parity:
                validate_config(config, require_frozen=True)
            j4c = Path(args.j4c_package)
            validate_j4c_public_source(
                j4c,
                expected_receipt_sha256=str(
                    config["j4c_selection"]["source_data_receipt_sha256"]
                ),
            )
            observer = _verified_observer(args, config)
            aligned_samples = j4c / "data/public/aligned_samples.jsonl"
            parity_result = check_j4c_parity(
                j4c_aligned_sample_path=aligned_samples,
                j4c_public_data_root=j4c / "data/public",
                observer=observer,
                limit=args.limit,
                expected_sample_count=(
                    FORMAL_J4C_SAMPLE_COUNT if formal_full_parity else None
                ),
            )
            receipt = build_j4c_parity_receipt(
                parity_result=parity_result,
                j4c_package=j4c,
                config=config,
                formal_full_parity=formal_full_parity,
            )
            write_json(args.output, receipt)
            _print(receipt)
        elif args.command == "export-observed-evidence":
            config = load_config(root)
            validate_config(config, require_frozen=True)
            binding = config["j4c_selection"]["structured_frontend_binding"]
            parity_receipt_sha256 = None
            parity_inputs = _export_parity_inputs(
                split=args.split,
                parity_receipt=args.parity_receipt,
                j4c_package=args.j4c_package,
            )
            if parity_inputs is not None:
                parity_receipt_path, j4c_package_path = parity_inputs
                validate_formal_j4c_parity_receipt(
                    parity_receipt_path,
                    config=config,
                    j4c_package=j4c_package_path,
                )
                parity_receipt_sha256 = sha256_file(parity_receipt_path)
            observer = _verified_observer(args, config)
            data_dir = Path(args.data_dir)
            result = export_observed_evidence(
                public_sample_path=(
                    data_dir / "public" / f"{args.split}_samples.jsonl"
                ),
                public_data_root=data_dir / "public",
                output_path=args.output,
                observer=observer,
                frontend_binding_id=binding["binding_id"],
            )
            result["formal_j4c_parity_receipt_sha256"] = parity_receipt_sha256
            _print(result)
        elif args.command == "validate-evidence":
            sample_path = (
                Path(args.data_dir) / "public" / f"{args.split}_samples.jsonl"
            )
            _print(
                validate_evidence_file(
                    args.input,
                    public_sample_path=sample_path,
                    base=root,
                )
            )
        elif args.command == "build-panel":
            _print(
                build_panel(
                    args.output,
                    data_dir=args.data_dir,
                    evidence_path=args.evidence,
                    base=root,
                    split=args.split,
                )
            )
        elif args.command == "audit-panel":
            _print(
                audit_panel(
                    args.panel_dir,
                    data_dir=args.data_dir,
                    evidence_path=args.evidence,
                    base=root,
                    split=args.split,
                )
            )
        elif args.command == "run":
            _print(
                run_adapter(
                    args.panel_dir,
                    args.runtime,
                    args.output_dir,
                    base=root,
                )
            )
        elif args.command == "score":
            _print(
                score_experiment(
                    data_dir=args.data_dir,
                    panel_dir=args.panel_dir,
                    evidence_path=args.evidence,
                    responses_path=args.responses,
                    run_meta_path=args.run_meta,
                    output_dir=args.output_dir,
                    base=root,
                )
            )
        else:  # pragma: no cover - argparse owns this branch
            parser.error(f"unknown command: {args.command}")
    except (ContractError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0
