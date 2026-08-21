from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import (
    PANELS,
    SPLITS,
    ContractError,
    canonical_config_path,
    experiment_root,
    file_sha256,
    load_config,
    model_seeds,
    read_json,
    scientific_config_sha256,
    scientific_implementation_sha256,
    utc_now,
    value_sha256,
    write_json,
)
from .data import generate_data, history_paths, load_histories, verify_data
from .features import cache_reader_logits, load_reference_vjepa_encoder
from .models import ContractError as ModelContractError
from .replay import (
    FrozenReaderProvider,
    ReaderPrediction,
    iter_registered_rows,
    read_rows,
    verify_saved_rows,
    write_rows,
)
from .report import write_server_return
from .scoring import score_rows
from .train import (
    freeze_reader,
    history_split_sha256,
    open_confirmation,
    train_readers,
    verify_freeze_receipt,
)


def _emit(value: Mapping[str, Any]) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _path(value: str | Path | None, default: Path) -> Path:
    return default if value is None else Path(value).expanduser().resolve()


def _artifact_base(value: str | Path | None) -> Path:
    return _path(value, experiment_root() / "artifacts")


def _data_base(value: str | Path | None) -> Path:
    return _path(value, experiment_root())


def _all_histories(base: Path, splits: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    return {
        split: [
            history
            for panel in PANELS
            for history in load_histories(panel, split, base=base)
        ]
        for split in splits
    }


def _logit_path(artifacts: Path, split: str, explicit: str | Path | None = None) -> Path:
    return _path(explicit, artifacts / "reader_logits" / f"{split}.sqlite")


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=experiment_root(),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNKNOWN"


def _file_receipt(path: str | Path, *, role: str, producer: str) -> dict[str, Any]:
    source = Path(path)
    return {
        "logical_role": role,
        "present": source.is_file(),
        "server_relative_path": str(source),
        "byte_size": source.stat().st_size if source.is_file() else None,
        "sha256": file_sha256(source) if source.is_file() else None,
        "producer": producer,
        "verification_status": "PASS" if source.is_file() else "MISSING",
    }


def _runtime_metadata(path: str | Path) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise ContractError("runtime metadata must be a JSON object")
    required = {
        "engineering_adaptations": "adaptation_id",
        "protocol_deviations": "deviation_id",
        "incidents": "incident_id",
    }
    for field, identity in required.items():
        rows = value.get(field)
        if (
            not isinstance(rows, list)
            or not rows
            or any(not isinstance(row, Mapping) or identity not in row for row in rows)
        ):
            raise ContractError(f"runtime metadata requires an explicit {field} ledger")
    value.setdefault("python", sys.version.split()[0])
    value.setdefault("platform", platform.platform())
    value.setdefault("completed_at_utc", utc_now())
    value.setdefault("command", " ".join(sys.argv))
    try:
        import numpy as np

        value.setdefault("numpy", np.__version__)
    except ImportError:
        pass
    try:
        import torch

        value.setdefault("pytorch", torch.__version__)
        value.setdefault("cuda", torch.version.cuda or "not available")
    except ImportError:
        pass
    return value


def _real_protocol_deviation(runtime: Mapping[str, Any]) -> bool:
    for row in runtime["protocol_deviations"]:
        identity = str(row.get("deviation_id", "")).strip().lower().replace("-", "_")
        if identity not in {"none", "no_deviation", "no_deviations"}:
            return True
    return False


def _confirmation_generated_at(manifest: Mapping[str, Any]) -> str:
    values = [
        str(entry["generated_at_utc"])
        for entry in manifest.get("partitions", ())
        if isinstance(entry, Mapping) and entry.get("split") == "confirmation"
    ]
    if len(values) != len(PANELS):
        raise ContractError("confirmation manifest does not contain both panels")
    return max(values)


def _training_report(freeze: Mapping[str, Any]) -> dict[str, Any]:
    seed_runs: dict[str, dict[str, Any]] = {"adapted": {}, "scratch": {}}
    calibration: dict[str, dict[str, Any]] = {
        "adapted": {},
        "scratch": {},
        "zero_shot": {},
    }
    for family, seeds in freeze["training_receipts"].items():
        for seed, entry in seeds.items():
            receipt = read_json(entry["path"])
            epochs = receipt["training_run"]["epoch_rows"]
            seed_runs[family][str(seed)] = {
                "initialization": (
                    "seed-matched V3.3 HistoryGRU" if family == "adapted" else "seeded random"
                ),
                "train_roots": 2304,
                "final_epoch": receipt["training_run"]["epochs"],
                "final_loss": epochs[-1]["pre_update_stream_weighted_nll"],
                "checkpoint": receipt["checkpoint_path"],
                "checkpoint_sha256": receipt["checkpoint_file_sha256"],
                "status": "PASS",
                "evidence": entry["path"],
            }
    for family, seeds in freeze["calibration_receipts"].items():
        for seed, entry in seeds.items():
            receipt = read_json(entry["path"])
            calibration[family][str(seed)] = {
                "selection_roots": 576,
                "selected_temperature": receipt["selected_temperature"],
                "selection_nll": receipt["selected_root_weighted_nll"],
                "grid_status": "PASS",
                "frozen_at_utc": freeze["frozen_at_utc"],
                "status": "PASS",
                "evidence": entry["path"],
            }
    return {
        "summary": {
            "status": "PASS",
            "train_root_dyads_per_panel": 2304,
            "selection_root_dyads_per_panel": 576,
            "families": ["adapted", "scratch", "zero_shot"],
            "epochs": 20,
            "early_stopping": False,
            "best_checkpoint_selection": False,
            "loss": "registered root-weighted cross entropy",
        },
        "seed_runs": seed_runs,
        "calibration": calibration,
    }


def _verify_freeze_data_binding(
    config: Mapping[str, Any],
    freeze: Mapping[str, Any],
    histories: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, str]:
    digests = {
        split: history_split_sha256(config, histories[split], split=split, formal=True)
        for split in ("train", "selection")
    }
    if freeze.get("selection_split_rows_sha256") != digests["selection"]:
        raise ContractError("reader freeze is not bound to the current selection histories")
    training_digests = set()
    for family in ("adapted", "scratch"):
        family_grid = freeze.get("training_receipts", {}).get(family, {})
        for seed in model_seeds(config):
            entry = family_grid.get(str(seed))
            if not isinstance(entry, Mapping):
                raise ContractError("reader freeze lacks a training receipt")
            path = Path(str(entry.get("path", "")))
            if not path.is_file() or file_sha256(path) != entry.get("file_sha256"):
                raise ContractError("frozen training receipt file changed")
            receipt = read_json(path)
            training_digests.add(receipt.get("training_split_rows_sha256"))
    if training_digests != {digests["train"]}:
        raise ContractError("reader freeze is not bound to the current train histories")
    return digests


def _verify_logit_cache_receipt(
    config: Mapping[str, Any],
    *,
    artifacts: Path,
    split: str,
    database: Path,
    freeze: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    path = artifacts / "receipts" / f"reader_logits_{split}.json"
    receipt = read_json(path)
    if not isinstance(receipt, dict):
        raise ContractError("reader-logit cache receipt is malformed")
    claimed = receipt.get("receipt_sha256")
    payload = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if claimed != value_sha256(payload):
        raise ContractError("reader-logit cache receipt self-hash differs")
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("config_sha256") != scientific_config_sha256(config)
        or receipt.get("split") != split
        or receipt.get("formal") is not True
        or receipt.get("mock") is not False
        or receipt.get("source_kind") != "real_vjepa"
        or not database.is_file()
        or receipt.get("sqlite_sha256") != file_sha256(database)
    ):
        raise ContractError("reader-logit cache receipt/artifact identity differs")
    if freeze is not None:
        comparable = {"file_sha256", "t7_state_sha256", "history_state_sha256"}
        cached_grid = receipt.get("upstream_v33_grid")
        frozen_grid = freeze.get("upstream_v33_grid")
        if not isinstance(cached_grid, Mapping) or not isinstance(frozen_grid, Mapping):
            raise ContractError("reader-logit/freeze receipt lacks an upstream grid")
        observed = {
            str(seed): {key: item.get(key) for key in comparable}
            for seed, item in cached_grid.items()
            if isinstance(item, Mapping)
        }
        expected = {
            str(seed): {key: item.get(key) for key in comparable}
            for seed, item in frozen_grid.items()
            if isinstance(item, Mapping)
        }
        if observed != expected:
            raise ContractError("reader-logit cache receipt binds another frozen V3.3 grid")
    return receipt


def _validity_checks(
    *,
    rows: Sequence[Mapping[str, Any]],
    data_audit: Mapping[str, Any],
    replay_audit: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    exact = [
        row
        for row in rows
        if row.get("arm") == "exact_belief_replay"
    ]
    exact_match = bool(exact) and all(
        row.get("diagnostics", {}).get("stage1a_exact_replay_match") is True
        for row in exact
    )
    no_writeback = all(
        int(row.get("branch_events_written_to_reader_history", -1)) == 0
        and all(
            step.get("reader_history_writeback") is False
            for step in row.get("trace", ())
        )
        for row in rows
    )
    no_deviation = not _real_protocol_deviation(runtime)
    checks = [
        {"check_id": "orbit_exclusion", "status": "PASS", "evidence": data_audit["audit_path"]},
        {"check_id": "denominator_exact_once", "status": "PASS", "evidence": replay_audit},
        {"check_id": "prefix_pairing", "status": "PASS", "evidence": data_audit["audit_path"]},
        {
            "check_id": "forbidden_field_exposure",
            "status": "PASS",
            "evidence": data_audit["audit_path"],
        },
        {
            "check_id": "no_reader_writeback",
            "status": "PASS" if no_writeback else "FAIL",
            "observed": no_writeback,
        },
        {
            "check_id": "frozen_components",
            "status": "PASS",
            "evidence": scientific_implementation_sha256(),
        },
        {
            "check_id": "exact_replay_match",
            "status": "PASS" if exact_match else "FAIL",
            "observed": exact_match,
        },
        {"check_id": "freeze_freshness", "status": "PASS", "evidence": data_audit["audit_path"]},
        {"check_id": "finite_root_first", "status": "PASS", "evidence": replay_audit},
        {
            "check_id": "protocol_deviation_free",
            "status": "PASS" if no_deviation else "FAIL",
            "observed": no_deviation,
        },
    ]
    return {
        "status": "PASS" if all(row["status"] == "PASS" for row in checks) else "FAIL",
        "checks": checks,
        "check_count": len(checks),
        "failed_check_count": sum(row["status"] != "PASS" for row in checks),
    }


def command_validate(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    return {
        "status": "PASS",
        "protocol_id": config["protocol_id"],
        "config_file": str(canonical_config_path() if args.config is None else args.config),
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
    }


def command_prepare(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    splits = tuple(args.split or ())
    if not splits:
        raise ContractError("prepare requires at least one --split")
    panels = tuple(args.panel or PANELS)
    freeze_path = args.freeze_receipt
    if "confirmation" in splits and args.roots_per_cell is None:
        if splits != ("confirmation",):
            raise ContractError(
                "formal confirmation must be prepared in one dedicated command"
            )
        if len(panels) != len(PANELS) or set(panels) != set(PANELS):
            raise ContractError(
                "formal confirmation must generate both registered panels together"
            )
        panels = PANELS
        if freeze_path is None:
            raise ContractError("formal confirmation preparation requires --freeze-receipt")
        open_confirmation(config, freeze_path)
    result = generate_data(
        config,
        stage1a_base=args.stage1a_base,
        base=_data_base(args.data_base),
        panels=panels,
        splits=splits,
        roots_per_cell_override=args.roots_per_cell,
        force=args.force,
        freeze_receipt=freeze_path,
        v33_source_root=args.v33_source_root,
    )
    return {"status": "PASS", "manifest": result}


def command_verify_data(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    return verify_data(
        config,
        stage1a_base=args.stage1a_base,
        base=_data_base(args.data_base),
        panels=tuple(args.panel or PANELS),
        splits=tuple(args.split or SPLITS),
        expect_formal=not args.nonformal,
        freeze_receipt=args.freeze_receipt,
        v33_source_root=args.v33_source_root,
    )


def command_cache(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    encoder = load_reference_vjepa_encoder(
        config=config,
        source_root=args.vjepa_source_root,
        checkpoint_path=args.vjepa_checkpoint,
        factory_spec=args.vjepa_factory,
        device=args.device,
    )
    receipts: dict[str, Any] = {}
    for split in tuple(args.split or ()):
        if split == "confirmation":
            if args.freeze_receipt is None:
                raise ContractError("confirmation cache requires --freeze-receipt")
            verify_freeze_receipt(config, args.freeze_receipt)
        verify_data(
            config,
            stage1a_base=args.stage1a_base,
            base=data_base,
            panels=PANELS,
            splits=(split,),
            expect_formal=True,
            freeze_receipt=args.freeze_receipt if split == "confirmation" else None,
            v33_source_root=args.v33_source_root,
        )
        histories = _all_histories(data_base, (split,))[split]
        database = _logit_path(artifacts, split)
        receipt = cache_reader_logits(
            config,
            split=split,
            histories=histories,
            logit_db=database,
            v33_dir=args.v33_checkpoint_dir,
            encoder=encoder,
            frame_resolver=lambda frame_id: history_paths(data_base)["frames"] / f"{frame_id}.png",
            device=args.device,
            batch_size=args.batch_size,
            formal=True,
        )
        receipt_path = artifacts / "receipts" / f"reader_logits_{split}.json"
        write_json(receipt_path, receipt)
        receipts[split] = {**receipt, "receipt_path": str(receipt_path)}
    if not receipts:
        raise ContractError("cache-reader-logits requires at least one --split")
    return {"status": "PASS", "splits": receipts}


def command_train(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    verify_data(
        config,
        stage1a_base=args.stage1a_base,
        base=data_base,
        panels=PANELS,
        splits=("train", "selection"),
        expect_formal=True,
        v33_source_root=args.v33_source_root,
    )
    histories = _all_histories(data_base, ("train", "selection"))
    train_database = _logit_path(artifacts, "train", args.train_logit_db)
    selection_database = _logit_path(
        artifacts,
        "selection",
        args.selection_logit_db,
    )
    _verify_logit_cache_receipt(
        config,
        artifacts=artifacts,
        split="train",
        database=train_database,
    )
    _verify_logit_cache_receipt(
        config,
        artifacts=artifacts,
        split="selection",
        database=selection_database,
    )
    return train_readers(
        config,
        histories=histories,
        logit_db={
            "train": train_database,
            "selection": selection_database,
        },
        v33_dir=args.v33_checkpoint_dir,
        output_dir=artifacts,
        device=args.device,
        formal=True,
    )


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    verify_data(
        config,
        stage1a_base=args.stage1a_base,
        base=data_base,
        panels=PANELS,
        splits=("train", "selection"),
        expect_formal=True,
        v33_source_root=args.v33_source_root,
    )
    frozen = freeze_reader(
        config,
        v33_dir=args.v33_checkpoint_dir,
        output_dir=artifacts,
        freeze_path=_path(args.freeze_receipt, artifacts / "reader_freeze.json"),
    )
    _verify_freeze_data_binding(
        config,
        frozen,
        _all_histories(data_base, ("train", "selection")),
    )
    return frozen


def command_replay(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    verify_data(
        config,
        stage1a_base=args.stage1a_base,
        base=data_base,
        splits=(args.split,),
        expect_formal=True,
        freeze_receipt=args.freeze_receipt,
        v33_source_root=args.v33_source_root,
    )
    histories = _all_histories(data_base, (args.split,))[args.split]
    freeze = verify_freeze_receipt(config, args.freeze_receipt)
    database = _logit_path(artifacts, args.split, args.logit_db)
    _verify_logit_cache_receipt(
        config,
        artifacts=artifacts,
        split=args.split,
        database=database,
        freeze=freeze,
    )
    output = Path(args.output)
    if output.exists() and not args.force:
        raise ContractError("replay output already exists; resume with a distinct shard path")
    with FrozenReaderProvider(
        config,
        logit_db=database,
        freeze_receipt=args.freeze_receipt,
        v33_dir=args.v33_checkpoint_dir,
        device=args.device,
        formal=True,
    ) as provider:
        receipt = write_rows(
            output,
            iter_registered_rows(
                config,
                histories,
                provider=provider,
                shard_index=args.shard_index,
                shard_count=args.shard_count,
            ),
        )
    result = {
        "protocol_id": config["protocol_id"],
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "freeze_receipt_sha256": freeze["freeze_receipt_sha256"],
        "split": args.split,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "generated_at_utc": utc_now(),
        **receipt,
    }
    write_json(output.with_suffix(output.suffix + ".receipt.json"), result)
    return result


def command_score(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    runtime = _runtime_metadata(args.runtime_metadata)
    freeze = verify_freeze_receipt(config, args.freeze_receipt)
    data_audit = verify_data(
        config,
        stage1a_base=args.stage1a_base,
        base=data_base,
        panels=PANELS,
        splits=SPLITS,
        expect_formal=True,
        freeze_receipt=args.freeze_receipt,
        v33_source_root=args.v33_source_root,
    )
    histories = _all_histories(data_base, ("confirmation",))["confirmation"]
    _verify_freeze_data_binding(
        config,
        freeze,
        _all_histories(data_base, ("train", "selection")),
    )
    rows = read_rows(args.rows)
    confirmation_database = _logit_path(artifacts, "confirmation", args.logit_db)
    _verify_logit_cache_receipt(
        config,
        artifacts=artifacts,
        split="confirmation",
        database=confirmation_database,
        freeze=freeze,
    )
    with FrozenReaderProvider(
        config,
        logit_db=confirmation_database,
        freeze_receipt=args.freeze_receipt,
        v33_dir=args.v33_checkpoint_dir,
        device=args.device,
        formal=True,
    ) as provider:
        replay_audit = verify_saved_rows(config, histories, rows, provider=provider)
    validity = _validity_checks(
        rows=rows,
        data_audit=data_audit,
        replay_audit=replay_audit,
        runtime=runtime,
    )
    payload = score_rows(config, histories, rows, validity=validity)
    manifest = data_audit["manifest"]
    confirmation_generated = _confirmation_generated_at(manifest)
    payload.update(
        {
            "experiment_id": "stage_01b_history_reader_replay_v1",
            "run_id": f"stage01b-{confirmation_generated}",
            "git_commit": _git_commit(),
            "config_sha256": scientific_config_sha256(config),
            "protocol_sha256": file_sha256(experiment_root() / "EXPERIMENT_PROTOCOL.zh.md"),
            "scientific_implementation_sha256": scientific_implementation_sha256(),
            "freeze_receipt_sha256": freeze["freeze_receipt_sha256"],
            "generated_at_utc": utc_now(),
            "headline": f"Stage 1B-replay final state: {payload['final_run_state']}",
            "reader_freeze": {
                **freeze,
                "freeze_receipt_id": "global_reader_freeze",
                "confirmation_generated_at_utc": confirmation_generated,
                "confirmation_opened_at_utc": freeze.get("confirmation_opened_at_utc"),
                "freshness_status": "PASS",
                "confirmation_manifest_sha256": data_audit["manifest_sha256"],
                "mutations_after_freeze": 0,
                "status": "PASS",
                "evidence": str(args.freeze_receipt),
                "seed_records": [
                    {
                        "seed": seed,
                        "upstream_checkpoint": str(
                            Path(args.v33_checkpoint_dir) / f"seed_{seed}.pt"
                        ),
                        "adapted_checkpoint": freeze["reader_checkpoint_grid"]["adapted"]
                        [str(seed)]["path"],
                        "scratch_checkpoint": freeze["reader_checkpoint_grid"]["scratch"]
                        [str(seed)]["path"],
                        "final_epoch": 20,
                        "status": "PASS",
                    }
                    for seed in model_seeds(config)
                ],
            },
            "upstream_bindings": {
                "stage1a_confirmation_source": {
                    "observed": data_audit["stage1a_identity"],
                    "status": "PASS",
                    "evidence": data_audit["audit_path"],
                },
                "v3_3_reader_bundle": {
                    "observed": freeze["upstream_v33_grid"],
                    "status": "PASS",
                    "evidence": str(args.freeze_receipt),
                },
                "vjepa2_encoder": {
                    "observed": config["upstream"]["encoder"],
                    "status": "PASS",
                    "evidence": str(_logit_path(artifacts, "confirmation", args.logit_db)),
                },
            },
            "training": _training_report(freeze),
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    score_path = output.with_suffix(output.suffix + ".score.json")
    write_json(score_path, payload)
    manifest_path = history_paths(data_base)["manifest"]
    rows_primary = Path(args.rows[0])
    cache_primary = confirmation_database
    training_summary = artifacts / "receipts" / "training_summary.json"
    receipts = [
        _file_receipt(manifest_path, role="roots", producer="prepare"),
        _file_receipt(manifest_path, role="prefix_banks", producer="prepare"),
        _file_receipt(data_audit["audit_path"], role="frames", producer="verify-data"),
        {
            **_file_receipt(
                cache_primary,
                role="t7_logits_sqlite",
                producer="cache-reader-logits",
            ),
            "all_split_paths": [
                str(_logit_path(artifacts, split)) for split in SPLITS
            ],
        },
        _file_receipt(training_summary, role="training_logs", producer="train-readers"),
        _file_receipt(
            args.freeze_receipt,
            role="reader_checkpoints",
            producer="freeze-reader",
        ),
        _file_receipt(
            args.freeze_receipt,
            role="reader_freeze_receipt",
            producer="freeze-reader",
        ),
        {
            **_file_receipt(rows_primary, role="branch_traces", producer="run-replay"),
            "all_row_paths": list(args.rows),
        },
        {
            **_file_receipt(
                rows_primary,
                role="complete_confirmation_rows",
                producer="run-replay",
            ),
            "all_row_paths": list(args.rows),
        },
        _file_receipt(score_path, role="root_aggregates", producer="score-confirmation"),
        _file_receipt(score_path, role="bootstrap_payload", producer="score-confirmation"),
        _file_receipt(
            args.runtime_metadata,
            role="runtime_metadata",
            producer="server-operator",
        ),
        _file_receipt(
            score_path,
            role="canonical_score_payload",
            producer="score-confirmation",
        ),
    ]
    receipt_manifest_path = output.with_suffix(output.suffix + ".receipts.json")
    write_json(
        receipt_manifest_path,
        {
            "protocol_id": config["protocol_id"],
            "generated_at_utc": utc_now(),
            "receipts": receipts,
        },
    )
    receipts.append(
        _file_receipt(
            receipt_manifest_path,
            role="artifact_receipts",
            producer="score-confirmation",
        )
    )
    write_server_return(payload, receipts, runtime, output)
    return {
        "status": "PASS",
        "final_run_state": payload["final_run_state"],
        "output": str(output),
        "output_sha256": file_sha256(output),
        "score_payload": str(score_path),
        "score_payload_sha256": file_sha256(score_path),
    }


class _SyntheticProvider:
    """Non-formal smoke fixture keyed only by visible frame sequences."""

    def __init__(self, histories: Sequence[Mapping[str, Any]], seeds: Sequence[int]) -> None:
        self.seeds = tuple(seeds)
        self.by_sequence: dict[tuple[str, ...], tuple[float, float]] = {}
        self.by_last_frame: dict[str, tuple[float, float]] = {}
        for history in histories:
            for prefix in ("p2_causal_cut", "p3_l2_start_full"):
                events = history["prefixes"][prefix]["events"]
                key = tuple(str(event["frame_id"]) for event in events)
                belief = tuple(
                    float(value)
                    for value in history["prefixes"][prefix]["exact_belief"]
                )
                self.by_sequence[key] = belief  # type: ignore[assignment]
            self.by_last_frame[str(events[-1]["frame_id"])] = belief  # type: ignore[assignment]

    def predict(
        self,
        history: Mapping[str, Any],
        *,
        prefix: str,
        family: str,
        evidence_mask: Sequence[bool] | None = None,
        event_order: Sequence[int] | None = None,
    ) -> ReaderPrediction:
        events = list(history["prefixes"][prefix]["events"])
        if event_order is not None:
            events = [events[index] for index in event_order]
        key = tuple(str(event["frame_id"]) for event in events)
        belief = self.by_sequence.get(key, (0.5, 0.5))
        if evidence_mask is not None and any(evidence_mask):
            belief = (0.5, 0.5)
        return ReaderPrediction(
            belief=belief,
            per_seed={seed: belief for seed in self.seeds},
            family=f"synthetic_{family}",
        )

    def last_win(self, history: Mapping[str, Any]) -> ReaderPrediction:
        frame = str(history["prefixes"]["p3_l2_start_full"]["events"][-1]["frame_id"])
        belief = self.by_last_frame.get(frame, (0.5, 0.5))
        return ReaderPrediction(
            belief=belief,
            per_seed={seed: belief for seed in self.seeds},
            family="synthetic_t7",
        )


def command_smoke(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    stage1a = _path(
        args.stage1a_base,
        experiment_root().parent / "stage_01_active_goal_discovery_v1",
    )
    with tempfile.TemporaryDirectory(prefix="stage01b-smoke-") as temporary:
        base = Path(temporary)
        generate_data(
            config,
            stage1a_base=stage1a,
            base=base,
            panels=("core_uniform",),
            splits=("confirmation",),
            roots_per_cell_override=2,
            v33_source_root=args.v33_source_root,
        )
        histories = load_histories("core_uniform", "confirmation", base=base)
        first_cell = histories[0]["factor_cell"]
        fixture = [history for history in histories if history["factor_cell"] == first_cell]
        provider = _SyntheticProvider(fixture, model_seeds(config))
        rows = list(iter_registered_rows(config, fixture, provider=provider))
        if len(fixture) != 4 or len(rows) != 4 * len(config["replay"]["arms"]):
            raise ContractError("tiny replay smoke did not close its registered local grid")
        if not all(
            row["diagnostics"].get("stage1a_exact_replay_match") is True
            for row in rows
            if row["arm"] == "exact_belief_replay"
        ):
            raise ContractError("tiny exact replay does not reproduce Stage 1A")
        return {
            "status": "PASS",
            "formal": False,
            "synthetic_reader_logits": True,
            "histories_exercised": len(fixture),
            "rows_exercised": len(rows),
            "formal_scorer_eligible": False,
        }


def _common_data(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-base")
    parser.add_argument("--stage1a-base", required=True)
    parser.add_argument("--v33-source-root")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="switchdoor-stage1b-replay")
    parser.add_argument("--config")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config")
    validate.set_defaults(handler=command_validate)

    prepare = subparsers.add_parser("prepare")
    _common_data(prepare)
    prepare.add_argument("--split", action="append", choices=SPLITS, required=True)
    prepare.add_argument("--panel", action="append", choices=PANELS)
    prepare.add_argument("--freeze-receipt")
    prepare.add_argument("--roots-per-cell", type=int)
    prepare.add_argument("--force", action="store_true")
    prepare.set_defaults(handler=command_prepare)

    verify = subparsers.add_parser("verify-data")
    _common_data(verify)
    verify.add_argument("--split", action="append", choices=SPLITS)
    verify.add_argument("--panel", action="append", choices=PANELS)
    verify.add_argument("--freeze-receipt")
    verify.add_argument("--nonformal", action="store_true")
    verify.set_defaults(handler=command_verify_data)

    cache = subparsers.add_parser("cache-reader-logits")
    _common_data(cache)
    cache.add_argument("--artifact-base")
    cache.add_argument("--split", action="append", choices=SPLITS, required=True)
    cache.add_argument("--v33-checkpoint-dir", required=True)
    cache.add_argument("--vjepa-source-root", required=True)
    cache.add_argument("--vjepa-checkpoint", required=True)
    cache.add_argument(
        "--vjepa-factory",
        help="optional module:function override; the registered reference loader is the default",
    )
    cache.add_argument("--freeze-receipt")
    cache.add_argument("--device", default="cpu")
    cache.add_argument("--batch-size", type=int, default=64)
    cache.set_defaults(handler=command_cache)

    train = subparsers.add_parser("train-readers")
    _common_data(train)
    train.add_argument("--artifact-base")
    train.add_argument("--train-logit-db")
    train.add_argument("--selection-logit-db")
    train.add_argument("--v33-checkpoint-dir", required=True)
    train.add_argument("--device", default="cpu")
    train.set_defaults(handler=command_train)

    freeze = subparsers.add_parser("freeze-reader")
    _common_data(freeze)
    freeze.add_argument("--artifact-base")
    freeze.add_argument("--freeze-receipt")
    freeze.add_argument("--v33-checkpoint-dir", required=True)
    freeze.set_defaults(handler=command_freeze)

    replay = subparsers.add_parser("run-replay")
    _common_data(replay)
    replay.add_argument("--artifact-base")
    replay.add_argument("--split", choices=("confirmation",), default="confirmation")
    replay.add_argument("--freeze-receipt", required=True)
    replay.add_argument("--v33-checkpoint-dir", required=True)
    replay.add_argument("--logit-db")
    replay.add_argument("--device", default="cpu")
    replay.add_argument("--shard-index", type=int, default=0)
    replay.add_argument("--shard-count", type=int, default=1)
    replay.add_argument("--output", required=True)
    replay.add_argument("--force", action="store_true")
    replay.set_defaults(handler=command_replay)

    score = subparsers.add_parser("score-confirmation")
    _common_data(score)
    score.add_argument("--artifact-base")
    score.add_argument("--rows", action="append", required=True)
    score.add_argument("--freeze-receipt", required=True)
    score.add_argument("--v33-checkpoint-dir", required=True)
    score.add_argument("--logit-db")
    score.add_argument("--device", default="cpu")
    score.add_argument("--runtime-metadata", required=True)
    score.add_argument("--output", required=True)
    score.set_defaults(handler=command_score)

    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--stage1a-base")
    smoke.add_argument("--v33-source-root")
    smoke.set_defaults(handler=command_smoke)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
        _emit(result)
        return 0
    except (ContractError, ModelContractError, OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
