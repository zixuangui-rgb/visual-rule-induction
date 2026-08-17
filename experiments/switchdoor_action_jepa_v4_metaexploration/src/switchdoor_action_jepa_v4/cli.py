from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .config import (
    ContractError,
    experiment_root,
    load_config,
    scientific_config_sha256,
    write_json,
)
from .data import (
    generate_data,
    load_roots,
    rollout_public_policy,
    verify_data,
)
from .encoder import (
    LazyFeatureCache,
    cache_events,
    create_vjepa_encoder,
    load_source_grid,
    shared_encoder_identity,
    write_feature_receipt,
)
from .env import TargetColor
from .evaluate import (
    BASELINES,
    ReferenceTrainingDataProvider,
    evaluate_registered_panels,
    load_score_cache_artifact,
    replay_trace,
    row_has_trace,
    score_rows,
    select_baseline,
    validate_panel_grid,
)
from .train import FrozenSeedSource, load_metaexplorer_checkpoint, train_all


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_jsonl_gz(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(dict(row), sort_keys=True, separators=(",", ":"), allow_nan=False)
            )
            handle.write("\n")


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ContractError(f"missing registered evaluation artifact: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _offline_replay_saved_rows(
    rows_path: Path,
    score_artifact: Mapping[str, Any],
    roots: Sequence[Mapping[str, Any]],
) -> int:
    score_path = Path(str(score_artifact["path"]))
    if _sha256(score_path) != score_artifact["sha256"]:
        raise ContractError("persisted frozen-score artifact changed")
    score_cache = load_score_cache_artifact(score_path)
    root_index = {str(root["root_id"]): root for root in roots}
    replayed = 0
    with gzip.open(rows_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row_has_trace(row):
                replay_trace(root_index[str(row["root_id"])], row, score_cache=score_cache)
                replayed += 1
    return replayed


def _decision_handoff(report: Mapping[str, Any]) -> dict[str, Any]:
    failed_positive = [
        name for name, passed in report["positive_control_passes"].items() if not passed
    ]
    failed_gates = [name for name, passed in report["gates"].items() if not passed]
    failed_loso = [
        seed for seed, value in report["leave_one_seed_out"].items() if not value["all_pass"]
    ]
    failed_estimands = set(failed_gates)
    for value in report["leave_one_seed_out"].values():
        failed_estimands.update(
            name for name, passed in value.get("passes", {}).items() if not passed
        )
    localization = report["descriptive"]["registered_panel_localization"]["contrasts"]

    history_gates = {"cross_level_carry", "cross_layout_history", "opposite_direction"}
    localization_evidence: dict[str, Any] = {}
    cause_signatures: list[frozenset[str]] = []
    for estimand in sorted(failed_estimands):
        real = localization.get("real_minus_predicted", {}).get(estimand)
        composition = localization.get("c_id_minus_c_compose", {}).get(estimand)
        causes = set()
        if real and float(real["ci95"][0]) > 0.0:
            causes.add("predictor_interface")
        if composition and float(composition["ci95"][0]) > 0.0:
            causes.add("composition_generalization")
        cause_signatures.append(frozenset(causes))
        localization_evidence[estimand] = {
            "real_minus_predicted": real,
            "c_id_minus_c_compose": composition,
            "supported_causes": sorted(causes),
        }
    common_cause = (
        cause_signatures[0]
        if cause_signatures
        and cause_signatures[0]
        and all(value == cause_signatures[0] for value in cause_signatures)
        else frozenset()
    )

    if report["qualified"]:
        branch = "proceed_to_v5"
        conclusion = "V4的探索先验、跨关保持和跨地图历史证据均通过，可按结论边界进入V5。"
    elif report["status"] == "source_not_qualified":
        branch = "repair_source_binding"
        conclusion = "冻结的V3.3来源或其绑定未通过，V4结果不能解释，应先修来源资格链。"
    elif failed_positive:
        if any(name.startswith("oracle_intent") for name in failed_positive):
            branch = "repair_frozen_predictor_value_controller"
        elif "teacher_headroom" in failed_positive:
            branch = "repair_exploration_assay_headroom"
        else:
            branch = "repair_positive_control_or_evidence_interface"
        conclusion = "V4正控未通过，当前差异不可归因于元探索能力，应先修复列出的正控。"
    elif common_cause == {"predictor_interface", "composition_generalization"}:
        branch = "multi_cause_predictor_and_composition"
        conclusion = "每个失败估计量的差中差都同时指向预测接口和组合泛化，两条链路都应隔离诊断。"
    elif common_cause == {"predictor_interface"}:
        branch = "diagnose_predictor_interface"
        conclusion = (
            "每个失败估计量在RealNext相对Predicted的差中差均明确为正，应优先定位Predictor接口。"
        )
    elif common_cause == {"composition_generalization"}:
        branch = "improve_composition_generalization"
        conclusion = "每个失败估计量在C-ID相对C-Compose的差中差均明确为正，应优先提升组合泛化。"
    elif (
        failed_estimands
        and failed_estimands <= history_gates
        and all(not causes for causes in cause_signatures)
    ):
        branch = "repair_belief_carry_and_history_selection"
        conclusion = (
            "历史类门失败且定位区间未排除零，当前只支持继续修跨关belief/history，不能归因于接口。"
        )
    elif len(failed_estimands) > 1:
        branch = "multi_axis_or_indeterminate"
        conclusion = "不同失败估计量没有共享同一明确定位原因，应分轴诊断，不能给出单一路线。"
    else:
        branch = "exploration_failure_indeterminate"
        conclusion = "失败估计量的定位差中差区间包含零，不能归因于Predictor或组合泛化。"
    return {
        "status": report["status"],
        "qualified": report["qualified"],
        "comparisons": report["comparisons"],
        "failed_positive_controls": failed_positive,
        "failed_gates": failed_gates,
        "failed_leave_one_seed_out": failed_loso,
        "failed_estimands": sorted(failed_estimands),
        "diagnostic_branch": branch,
        "localization_evidence": localization_evidence,
        "conclusion": conclusion,
        "claim_boundary": "本结论仅覆盖SwitchDoor V4注册任务，不证明通用ARC-AGI-3能力。",
    }


def _runtime(
    args: argparse.Namespace,
    *,
    base: Path,
    config: Mapping[str, Any],
) -> tuple[dict[int, Any], dict[int, LazyFeatureCache]]:
    sources = load_source_grid(
        args.source_checkpoint_dir,
        args.v33_qualification_report,
        config=config,
        device=args.device,
    )
    encoder_identity, _ = shared_encoder_identity(sources)
    encoder = create_vjepa_encoder(
        encoder_identity=encoder_identity,
        source_root=args.encoder_source_root,
        checkpoint_path=args.encoder_checkpoint,
        device=args.device,
    )
    caches = {
        training_seed: LazyFeatureCache(
            base=base,
            encoder=encoder,
            source=source,
            resolution=int(config["task"]["render_resolution"]),
            device=args.device,
        )
        for training_seed, source in sources.items()
    }
    return sources, caches


def _execution_environment(args: argparse.Namespace) -> dict[str, Any]:
    metadata_path = getattr(args, "execution_metadata", None)
    metadata: Mapping[str, Any] = {}
    if metadata_path is not None:
        value = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        if not isinstance(value, Mapping):
            raise ContractError("execution metadata must be a JSON mapping")
        metadata = value
    adaptations = metadata.get("engineering_adaptations", [])
    deviations = metadata.get("protocol_deviations", [])
    if not isinstance(adaptations, list) or not all(
        isinstance(value, str) for value in adaptations
    ):
        raise ContractError("engineering_adaptations must be a JSON string list")
    if not isinstance(deviations, list) or not all(isinstance(value, str) for value in deviations):
        raise ContractError("protocol_deviations must be a JSON string list")
    if deviations:
        raise ContractError(
            "a protocol deviation cannot qualify under this protocol; register a new protocol"
        )
    return {
        "runtime_environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "requested_device": str(args.device),
        },
        "engineering_adaptations": adaptations,
        "protocol_deviations": deviations,
        "execution_metadata_provided": metadata_path is not None,
        "qualification_role": "observational_only",
    }


def _add_runtime(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source-checkpoint-dir", required=True)
    parser.add_argument("--v33-qualification-report", required=True)
    parser.add_argument("--encoder-source-root", required=True)
    parser.add_argument("--encoder-checkpoint", required=True)
    parser.add_argument("--device", required=True)


def _load_models(
    checkpoint_dir: str | Path,
    *,
    config: Mapping[str, Any],
    sources: Mapping[int, Any],
    data_identity: Mapping[str, Any],
    device: str,
) -> tuple[dict[int, Any], dict[str, Any]]:
    directory = Path(checkpoint_dir)
    result = {}
    provenance = {}
    torch_device = torch.device(device)
    for seed in map(int, config["training"]["seeds"]):
        path = directory / f"seed_{seed}.pt"
        if not path.is_file():
            raise ContractError(f"missing frozen V4 checkpoint: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping):
            raise ContractError("V4 checkpoint must contain a mapping")
        result[seed] = load_metaexplorer_checkpoint(
            payload,
            config=config,
            seed=seed,
            source_identity=sources[seed].identity,
            data_identity=data_identity,
            device=torch_device,
        )
        training_receipt = payload.get("training_receipt")
        if not isinstance(training_receipt, Mapping):
            raise ContractError("V4 checkpoint lacks its final training receipt")
        provenance[str(seed)] = {
            "checkpoint_file": path.name,
            "checkpoint_file_sha256": _sha256(path),
            "metaexplorer_state_sha256": payload["metaexplorer_state_sha256"],
            "source_seed": payload["source_seed"],
            "source_checkpoint_file_sha256": sources[seed].identity["checkpoint_file_sha256"],
            "training_receipt_sha256": hashlib.sha256(
                json.dumps(
                    dict(training_receipt),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            ).hexdigest(),
        }
    return result, provenance


def _selection_command(
    args: argparse.Namespace, *, base: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    data_verification = verify_data(base=base)
    sources, caches = _runtime(args, base=base, config=config)
    roots = load_roots("selection", base=base)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = evaluate_registered_panels(
        config=config,
        roots=roots,
        panel_names=("selection_baseline",),
        selected_baseline=None,
        source_grid=sources,
        cache_grid=caches,
        model_grid=None,
        artifact_dir=output,
    )
    panel_grid = validate_panel_grid(
        result["rows"],
        roots=roots,
        config=config,
        selected_baseline="nearest",
        panel_names=("selection_baseline",),
    )
    decision = select_baseline(
        result["rows"], config["evaluation"]["baseline_selection"]["tie_order"]
    )
    rows_path = output / "selection_rows.jsonl.gz"
    _write_jsonl_gz(rows_path, result["rows"])
    saved_replay_rows = _offline_replay_saved_rows(
        rows_path,
        result["receipts"]["frozen_score_artifact"],
        roots,
    )
    if saved_replay_rows != int(result["receipts"]["expected_nonempty_trace_rows"]):
        raise ContractError("selection saved artifacts do not replay the full trace denominator")
    receipt = {
        **decision,
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "rows_path": str(rows_path.resolve()),
        "rows_sha256": _sha256(rows_path),
        "receipts": result["receipts"],
        "panel_grid": panel_grid,
        "saved_artifact_action_replay_rows": saved_replay_rows,
        "data_verification": data_verification,
        "confirmation_reselection": False,
    }
    write_json(output / "baseline_selection.json", receipt)
    return receipt


def _confirmation_command(
    args: argparse.Namespace, *, base: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    selection_path = Path(args.selection_receipt)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (
        selection.get("scientific_config_sha256") != scientific_config_sha256(config)
        or selection.get("winner") not in BASELINES
        or selection.get("confirmation_reselection") is not False
    ):
        raise ContractError("confirmation baseline receipt differs from frozen selection")
    selection_rows_path = Path(selection["rows_path"])
    if _sha256(selection_rows_path) != selection["rows_sha256"]:
        raise ContractError("selection raw rows changed after baseline freeze")
    selection_rows = _read_jsonl_gz(selection_rows_path)
    selection_roots = load_roots("selection", base=base)
    validate_panel_grid(
        selection_rows,
        roots=selection_roots,
        config=config,
        selected_baseline=str(selection["winner"]),
        panel_names=("selection_baseline",),
    )
    recomputed_selection = select_baseline(
        selection_rows,
        config["evaluation"]["baseline_selection"]["tie_order"],
    )
    for key in ("winner", "root_means", "tie_order", "confirmation_reselection"):
        if recomputed_selection[key] != selection.get(key):
            raise ContractError("frozen baseline receipt differs from raw-row recomputation")
    data_verification = verify_data(base=base)
    if (
        selection.get("data_verification", {}).get("data_manifest_sha256")
        != data_verification["data_manifest_sha256"]
    ):
        raise ContractError("selection and confirmation root manifests differ")
    sources, caches = _runtime(args, base=base, config=config)
    models, model_provenance = _load_models(
        args.v4_checkpoint_dir,
        config=config,
        sources=sources,
        data_identity=data_verification,
        device=args.device,
    )
    confirmation_roots = load_roots("confirmation", base=base)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    panel_names = tuple(
        name for name in config["evaluation"]["registered_panels"] if name != "selection_baseline"
    )
    result = evaluate_registered_panels(
        config=config,
        roots=confirmation_roots,
        panel_names=panel_names,
        selected_baseline=str(selection["winner"]),
        source_grid=sources,
        cache_grid=caches,
        model_grid=models,
        artifact_dir=output,
    )
    rows_path = output / "confirmation_rows.jsonl.gz"
    _write_jsonl_gz(rows_path, result["rows"])
    saved_replay_rows = _offline_replay_saved_rows(
        rows_path,
        result["receipts"]["frozen_score_artifact"],
        confirmation_roots,
    )
    all_rows = selection_rows + result["rows"]
    event_receipt = result["receipts"]["event_audit"]
    score_cache = result["receipts"]["frozen_score_cache"]
    source_qualified = all(
        source.identity["qualification_report"].get("qualified") is True
        for source in sources.values()
    )
    controls = {
        "pre_evidence_invariance": bool(event_receipt and event_receipt["pre_evidence_invariance"]),
        "frozen_source_before_after": all(
            source.guard.assert_unchanged() == dict(source.guard.state_sha256)
            for source in sources.values()
        ),
        "predicted_candidates_never_write_history": (
            result["receipts"]["predicted_candidates_never_write_history"] is True
        ),
        "exact_action_replay": (
            int(result["receipts"]["exact_action_replay_rows"])
            == int(result["receipts"]["expected_nonempty_trace_rows"])
            == int(result["receipts"]["persisted_score_action_replay_rows"])
            == saved_replay_rows
            and int(result["receipts"]["exact_action_replay_rows"]) > 0
        ),
        "frozen_score_provenance": (
            int(score_cache["entries"]) > 0
            and int(result["receipts"]["frozen_score_artifact"]["entries"])
            == int(score_cache["entries"])
        ),
        "context_blind_low_level_pairing": bool(
            result["receipts"]["context_blind_pairing"]
            and result["receipts"]["context_blind_pairing"]["passed"]
        ),
    }
    report = score_rows(
        all_rows,
        roots=load_roots("selection", base=base) + confirmation_roots,
        selected_baseline=str(selection["winner"]),
        config=config,
        source_qualified=source_qualified,
        positive_control_receipt=controls,
    )
    handoff = _decision_handoff(report)
    full = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "selection_receipt_sha256": _sha256(selection_path),
        "rows": {"path": str(rows_path.resolve()), "sha256": _sha256(rows_path)},
        "event_audit": {
            "artifacts": result["receipts"]["event_audit_artifacts"],
            "summary": event_receipt,
        },
        "v4_checkpoint_provenance": model_provenance,
        "execution_receipts": result["receipts"],
        "positive_control_receipt": controls,
        "saved_artifact_action_replay_rows": saved_replay_rows,
        "data_verification": data_verification,
        **_execution_environment(args),
        "summary": report,
        "decision_handoff": handoff,
    }
    write_json(output / "confirmation_report.json", full)
    return {
        **handoff,
        "selected_non_learning_baseline": selection["winner"],
        "report_path": str((output / "confirmation_report.json").resolve()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SwitchDoor Action-JEPA V4 MetaExplorer")
    parser.add_argument("--base", default=str(experiment_root()))
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate-data")
    generate.add_argument("--force", action="store_true")
    subparsers.add_parser("verify-data")

    cache = subparsers.add_parser("cache-features")
    _add_runtime(cache)
    cache.add_argument(
        "--splits", nargs="+", choices=("train", "selection"), default=("train", "selection")
    )
    cache.add_argument("--chunk-size", type=int, default=32)

    train = subparsers.add_parser("train")
    _add_runtime(train)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--data-loader-workers", type=int, default=0)

    selection = subparsers.add_parser("select-baseline")
    _add_runtime(selection)
    selection.add_argument("--output-dir", required=True)

    confirm = subparsers.add_parser("confirm")
    _add_runtime(confirm)
    confirm.add_argument("--v4-checkpoint-dir", required=True)
    confirm.add_argument("--selection-receipt", required=True)
    confirm.add_argument("--output-dir", required=True)
    confirm.add_argument(
        "--execution-metadata",
        help="optional JSON with engineering_adaptations/protocol_deviations string lists",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    base = Path(args.base)
    config = load_config(base / "config" / "experiment.json")
    if args.command == "generate-data":
        result = generate_data(base=base, force=args.force)
    elif args.command == "verify-data":
        result = verify_data(base=base)
    elif args.command == "cache-features":
        data_verification = verify_data(base=base)
        sources, caches = _runtime(args, base=base, config=config)
        receipts = {}
        policies = tuple(
            config["training"]["stages"]["event_belief_pretraining"]["trajectory_sources"]
        )
        for training_seed, cache in caches.items():
            aggregate = {"real_event_rows": 0, "visited_unique_frames": 0}
            for split in args.splits:
                for root in load_roots(split, base=base):
                    for policy in policies:
                        for target in TargetColor:
                            events = rollout_public_policy(
                                root,
                                target,
                                policy=policy,
                                config=config,
                            )
                            current = cache_events(events, cache=cache, chunk_size=args.chunk_size)
                            aggregate["real_event_rows"] += int(current["real_event_rows"])
            aggregate.update(cache.receipt())
            path = base / "data" / "audits" / f"feature_cache_seed_{training_seed}.json"
            write_feature_receipt(path, aggregate, config=config)
            receipts[str(training_seed)] = {"path": str(path.resolve()), **aggregate}
        result = {
            "seeds": receipts,
            "source_seeds": [source.seed for source in sources.values()],
            "data_verification": data_verification,
        }
    elif args.command == "train":
        data_verification = verify_data(base=base)
        sources, caches = _runtime(args, base=base, config=config)
        provider = ReferenceTrainingDataProvider(
            config=config,
            roots=load_roots("train", base=base),
            source_grid=sources,
            cache_grid=caches,
        )
        frozen = {
            seed: FrozenSeedSource(modules=source.modules, identity=source.identity)
            for seed, source in sources.items()
        }
        result = train_all(
            config=config,
            data_provider=provider,
            data_identity=data_verification,
            frozen_sources=frozen,
            output_dir=args.output_dir,
            device=args.device,
            data_loader_workers=args.data_loader_workers,
        )
        result["data_verification"] = data_verification
        write_json(Path(args.output_dir) / "training_report.json", result)
    elif args.command == "select-baseline":
        result = _selection_command(args, base=base, config=config)
    elif args.command == "confirm":
        result = _confirmation_command(args, base=base, config=config)
    else:  # pragma: no cover
        raise AssertionError(args.command)
    _print(result)


if __name__ == "__main__":
    main()
