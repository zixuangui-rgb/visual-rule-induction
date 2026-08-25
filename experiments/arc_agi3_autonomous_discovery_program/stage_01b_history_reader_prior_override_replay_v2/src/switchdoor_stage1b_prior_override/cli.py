"""Command-line orchestration for the Stage 1B prior-override replay.

The CLI is deliberately thin: scientific generation, inference, replay, and
scoring live in their dedicated modules.  This file owns phase ordering,
artifact recovery, receipt closure, and the single renderer-produced Markdown.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .bindings import stage1b_v1_modules
from .config import (
    MODEL_SEEDS,
    SPLITS,
    ContractError,
    canonical_config_path,
    experiment_root,
    factor_cells,
    file_sha256,
    has_real_protocol_deviation,
    load_config,
    parse_utc,
    read_json,
    replay_arms,
    scientific_config_sha256,
    scientific_implementation_sha256,
    utc_now,
    value_sha256,
)
from .data import (
    data_paths,
    generate_root_bank,
    histories_path,
    load_histories,
    load_roots,
    materialize_histories,
    roots_path,
    verify_data,
    verify_root_bank,
)
from .features import (
    LOGIT_CACHE_RECEIPT_SCHEMA,
    cache_v2_reader_logits,
    load_adopted_vjepa_encoder,
)
from .lineage import (
    DRY_RUN_COMPLETION_SCHEMA,
    adopt_v1_reader,
    create_confirmation_exposure,
    open_confirmation_exposure,
    verify_adoption_receipt,
    verify_confirmation_exposure,
    verify_v1_core_report,
)
from .preflight import (
    run_confirmation_assay,
    run_preflight,
    verify_assay_certificate,
)
from .reader import (
    FrozenAdaptedReader,
    ReaderPrediction,
    infer_belief_rows,
    read_belief_cache,
    verify_belief_cache,
    verify_formal_confirmation_evidence,
    write_belief_cache,
)
from .replay import (
    iter_registered_rows,
    read_replay_rows,
    verify_replay_rows,
    write_replay_rows,
)
from .scoring import render_confirmation_report, render_early_stop_report


class CliError(ContractError):
    """Raised when command orchestration would violate the registered phase graph."""


def _emit(value: Mapping[str, Any]) -> None:
    print(json.dumps(dict(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _path(value: str | Path | None, default: Path) -> Path:
    return (default if value is None else Path(value)).expanduser().resolve()


def _data_base(value: str | Path | None) -> Path:
    return _path(value, experiment_root())


def _artifact_base(value: str | Path | None) -> Path:
    return _path(value, experiment_root() / "artifacts")


def _adoption_path(artifacts: Path, explicit: str | Path | None) -> Path:
    return _path(explicit, artifacts / "receipts" / "reader_adoption.json")


def _preflight_path(data_base: Path, explicit: str | Path | None) -> Path:
    return _path(
        explicit,
        data_paths(data_base)["receipts"] / "preflight_certificate.json",
    )


def _completion_path(artifacts: Path, explicit: str | Path | None) -> Path:
    return _path(explicit, artifacts / "receipts" / "dry_run_completion.json")


def _exposure_path(artifacts: Path, explicit: str | Path | None) -> Path:
    return _path(explicit, artifacts / "receipts" / "confirmation_exposure.json")


def _assay_path(data_base: Path, explicit: str | Path | None) -> Path:
    return _path(
        explicit,
        data_paths(data_base)["receipts"] / "confirmation_assay_certificate.json",
    )


def _history_receipt_path(data_base: Path, split: str) -> Path:
    return (data_paths(data_base)["receipts"] / f"{split}_histories.json").resolve()


def _logit_path(artifacts: Path, split: str, explicit: str | Path | None) -> Path:
    return _path(explicit, artifacts / "reader_logits" / f"{split}.sqlite")


def _logit_receipt_path(artifacts: Path, split: str, explicit: str | Path | None) -> Path:
    return _path(explicit, artifacts / "receipts" / f"reader_logits_{split}.json")


def _belief_path(artifacts: Path, split: str, explicit: str | Path | None) -> Path:
    return _path(explicit, artifacts / "beliefs" / f"{split}.jsonl.gz")


def _belief_receipt_path(artifacts: Path, split: str, explicit: str | Path | None) -> Path:
    return _path(explicit, artifacts / "receipts" / f"beliefs_{split}.json")


def _default_replay_path(artifacts: Path, split: str, shard_index: int, shard_count: int) -> Path:
    suffix = "" if shard_count == 1 else f".part-{shard_index:05d}-of-{shard_count:05d}"
    return artifacts / "replay" / f"{split}{suffix}.jsonl.gz"


def _replay_path(
    artifacts: Path,
    split: str,
    shard_index: int,
    shard_count: int,
    explicit: str | Path | None,
) -> Path:
    return _path(explicit, _default_replay_path(artifacts, split, shard_index, shard_count))


def _replay_receipt_path(rows: Path, explicit: str | Path | None) -> Path:
    return _path(explicit, rows.with_name(rows.name + ".receipt.json"))


def _read_mapping(path: str | Path, *, name: str) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise CliError(f"{name} must be a JSON object: {path}")
    return value


def _verify_self_hash(value: Mapping[str, Any], field: str) -> None:
    claimed = value.get(field)
    payload = {key: item for key, item in value.items() if key != field}
    if claimed != value_sha256(payload):
        raise CliError(f"{field} does not verify")


def _atomic_create_text(path: str | Path, text: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise CliError(f"refusing to overwrite existing artifact: {destination}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError as error:
            raise CliError(f"refusing to overwrite existing artifact: {destination}") from error
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_create_json(path: str | Path, value: Mapping[str, Any]) -> None:
    text = (
        json.dumps(dict(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )
    _atomic_create_text(path, text)


def _require_absent(paths: Sequence[Path], *, reason: str) -> None:
    present = [str(path) for path in paths if path.exists()]
    if present:
        raise CliError(f"{reason}; already present: {present}")


def _file_receipt(path: str | Path, *, role: str, producer: str) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise CliError(f"cannot register missing {role} artifact: {source}")
    return {
        "logical_role": role,
        "server_path": str(source),
        "byte_size": source.stat().st_size,
        "sha256": file_sha256(source),
        "producer": producer,
        "verification_status": "PASS",
    }


def _verify_adoption(
    config: Mapping[str, Any],
    path: Path,
    *,
    v1_base: str | Path | None,
    require_core: bool | None = None,
) -> dict[str, Any]:
    if not path.is_file():
        raise CliError(f"missing reader-adoption receipt: {path}")
    return verify_adoption_receipt(
        config,
        path,
        v1_base=v1_base,
        require_core_evidence=require_core,
    )


def _verify_preflight(
    config: Mapping[str, Any],
    path: Path,
    *,
    data_base: Path,
    stage1a_base: str | Path,
    v1_data_base: str | Path,
    v1_base: str | Path | None,
    require_pass: bool,
    adoption: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    root_audit = verify_root_bank(
        config,
        "preflight",
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        base=data_base,
        formal=True,
    )
    certificate = verify_assay_certificate(
        config,
        path,
        split="preflight",
        base=data_base,
        require_pass=require_pass,
        stage1a_base=stage1a_base,
        v1_base=v1_base,
        expected_root_audit_sha256=str(root_audit["audit_sha256"]),
    )
    if certificate.get("formal") is not True:
        raise CliError("the registered preflight certificate must be formal")
    if adoption is not None and parse_utc(
        certificate.get("generated_at_utc"), name="preflight completion"
    ) <= parse_utc(adoption.get("adopted_at_utc"), name="reader adoption"):
        raise CliError("preflight was not completed after reader adoption")
    return certificate


def _verify_confirmation_assay(
    config: Mapping[str, Any],
    path: Path,
    *,
    data_base: Path,
    stage1a_base: str | Path,
    v1_data_base: str | Path,
    v1_base: str | Path | None,
    exposure: Mapping[str, Any],
    exposure_path: str | Path,
    require_pass: bool,
) -> dict[str, Any]:
    root_audit = verify_root_bank(
        config,
        "confirmation",
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        base=data_base,
        formal=True,
        confirmation_exposure=exposure_path,
        prior_v2_base=data_base,
    )
    certificate = verify_assay_certificate(
        config,
        path,
        split="confirmation",
        base=data_base,
        require_pass=require_pass,
        stage1a_base=stage1a_base,
        v1_base=v1_base,
        expected_root_audit_sha256=str(root_audit["audit_sha256"]),
    )
    if certificate.get("formal") is not True or certificate.get(
        "confirmation_exposure_sha256"
    ) != exposure.get("exposure_receipt_sha256"):
        raise CliError("confirmation assay does not bind the opened exposure")
    if parse_utc(
        certificate.get("generated_at_utc"), name="confirmation assay completion"
    ) <= parse_utc(exposure.get("confirmation_opened_at_utc"), name="confirmation exposure"):
        raise CliError("confirmation assay did not complete after one-shot exposure")
    return certificate


def _verify_dry_run_completion(
    config: Mapping[str, Any],
    path: Path,
    *,
    data_base: Path,
    preflight: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _verify_registered_dry_denominator(config, data_base=data_base)
    value = _read_mapping(path, name="dry-run completion receipt")
    _verify_self_hash(value, "dry_run_completion_sha256")
    verification = value.get("verification")
    expected = {
        "receipt_schema": DRY_RUN_COMPLETION_SCHEMA,
        "protocol_id": config.get("protocol_id"),
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "status": "COMPLETE",
        "split": "dry_run",
        "formal": False,
        "non_evidentiary": True,
        "root_bank_sha256": file_sha256(roots_path("dry_run", base=data_base)),
        "history_bank_sha256": file_sha256(histories_path("dry_run", base=data_base)),
    }
    if any(value.get(key) != wanted for key, wanted in expected.items()):
        raise CliError("dry-run completion receipt binds another registered chain")
    if (
        not isinstance(verification, Mapping)
        or set(verification) != {"data", "logit", "belief", "replay"}
        or any(verification.get(name) != "PASS" for name in verification)
    ):
        raise CliError("dry-run completion does not close data/logit/belief/replay")
    artifacts = value.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise CliError("dry-run completion lacks its artifact registry")
    for role, hash_field in (
        ("logit_db", "logit_db_sha256"),
        ("belief_cache", "belief_cache_sha256"),
        ("replay_rows", "replay_rows_sha256"),
    ):
        entry = artifacts.get(role)
        if not isinstance(entry, Mapping):
            raise CliError(f"dry-run completion lacks {role}")
        artifact = Path(str(entry.get("path", "")))
        if not str(entry.get("path", "")) or not isinstance(entry.get("receipt"), str):
            raise CliError(f"dry-run completion {role} registry is malformed")
        # Paths are runtime hints and may be relocated after content-identity
        # verification.  If the original path is still present, its bytes must
        # match; absence alone does not mutate the immutable completion fact.
        if artifact.is_file() and file_sha256(artifact) != value.get(hash_field):
            raise CliError(f"dry-run completion {role} bytes changed")
    if preflight is not None and parse_utc(
        value.get("completed_at_utc"), name="dry-run completion"
    ) <= parse_utc(preflight.get("generated_at_utc"), name="preflight completion"):
        raise CliError("dry-run completion did not occur after preflight")
    return value


def _verify_registered_dry_roots(
    config: Mapping[str, Any], *, data_base: Path
) -> list[dict[str, Any]]:
    roots = load_roots("dry_run", base=data_base)
    expected_roots = int(config["design"]["splits"]["dry_run"]["independent_root_dyad_count"])
    counts = Counter(
        (
            str(root["factor_cell"]["topology"]),
            str(root["factor_cell"]["probe_cost_direction"]),
            str(root["factor_cell"]["button_position"]),
        )
        for root in roots
    )
    if (
        len(roots) != expected_roots
        or expected_roots != 36
        or set(counts) != set(factor_cells(config))
        or set(counts.values()) != {1}
    ):
        raise CliError("dry-run must contain exactly 36 roots: one in each registered factor cell")
    return roots


def _verify_registered_dry_denominator(config: Mapping[str, Any], *, data_base: Path) -> None:
    roots = _verify_registered_dry_roots(config, data_base=data_base)
    histories = load_histories("dry_run", base=data_base)
    if len(histories) != len(roots) * 4 or len(histories) != 144:
        raise CliError("dry-run must contain exactly four histories per root (144 total)")


def _verify_exposure_chain(
    config: Mapping[str, Any],
    exposure: Mapping[str, Any],
    *,
    adoption_path: Path,
    preflight_path: Path,
    completion_path: Path,
    data_base: Path,
) -> None:
    adoption = _read_mapping(adoption_path, name="reader-adoption receipt")
    preflight = _read_mapping(preflight_path, name="preflight certificate")
    completion = _verify_dry_run_completion(
        config,
        completion_path,
        data_base=data_base,
        preflight=preflight,
    )
    expected = {
        "reader_adoption_receipt_sha256": adoption.get("adoption_receipt_sha256"),
        "reader_adoption_file_sha256": file_sha256(adoption_path),
        "preflight_certificate_sha256": value_sha256(preflight),
        "preflight_certificate_file_sha256": file_sha256(preflight_path),
        "preflight_root_bank_sha256": preflight.get("root_bank_sha256"),
        "dry_run_completion_sha256": value_sha256(completion),
        "dry_run_completion_file_sha256": file_sha256(completion_path),
        "dry_run_root_bank_sha256": completion.get("root_bank_sha256"),
    }
    if any(exposure.get(key) != wanted for key, wanted in expected.items()):
        raise CliError("confirmation exposure does not bind the current adoption/preflight/dry-run")


def _verify_phase_receipt_order(
    *,
    data_base: Path,
    split: str,
    after: object,
    after_name: str,
) -> None:
    root_receipt = _read_mapping(
        data_paths(data_base)["receipts"] / f"{split}_roots.json",
        name=f"{split} root receipt",
    )
    if parse_utc(
        root_receipt.get("generation_started_at_utc"), name=f"{split} root generation"
    ) <= parse_utc(after, name=after_name):
        raise CliError(f"{split} root generation did not start after {after_name}")
    if split != "preflight" and histories_path(split, base=data_base).is_file():
        history_receipt = _read_mapping(
            data_paths(data_base)["receipts"] / f"{split}_histories.json",
            name=f"{split} history receipt",
        )
        if parse_utc(
            history_receipt.get("generation_started_at_utc"),
            name=f"{split} history generation",
        ) <= parse_utc(root_receipt.get("generated_at_utc"), name=f"{split} root completion"):
            raise CliError(f"{split} histories did not start after root generation")


def _frame_ids(histories: Sequence[Mapping[str, Any]]) -> list[str]:
    values: set[str] = set()
    for history in histories:
        prefixes = history.get("prefixes")
        if not isinstance(prefixes, Mapping):
            raise CliError("history lacks registered prefixes")
        for prefix in ("p2_causal_cut", "p3_l2_start_full"):
            selected = prefixes.get(prefix)
            events = selected.get("events") if isinstance(selected, Mapping) else None
            if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
                raise CliError(f"history prefix is malformed: {prefix}")
            for event in events:
                if not isinstance(event, Mapping) or not isinstance(event.get("frame_id"), str):
                    raise CliError("history contains a malformed frame identity")
                values.add(str(event["frame_id"]))
    return sorted(values)


def _verify_logit_cache(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    *,
    split: str,
    history_bank_sha256: str,
    database: Path,
    receipt_path: Path,
    adoption_path: Path,
    v1_base: str | Path | None,
    formal: bool,
    history_receipt: Path | None = None,
    confirmation_assay_certificate: Path | None = None,
) -> dict[str, Any]:
    receipt = _read_mapping(receipt_path, name="reader-logit receipt")
    _verify_self_hash(receipt, "receipt_sha256")
    adoption = _verify_adoption(config, adoption_path, v1_base=v1_base, require_core=False)
    history_ids = sorted(str(history.get("history_id")) for history in histories)
    if any(not value or value == "None" for value in history_ids) or len(history_ids) != len(
        set(history_ids)
    ):
        raise CliError("history bank has missing or duplicate identities")
    frames = _frame_ids(histories)
    confirmation_evidence: dict[str, Any] = {}
    if formal and split == "confirmation":
        if history_receipt is None or confirmation_assay_certificate is None:
            raise CliError(
                "formal confirmation logit verification requires its history receipt "
                "and PASS assay certificate"
            )
        confirmation_evidence = verify_formal_confirmation_evidence(
            config,
            history_bank_sha256=history_bank_sha256,
            history_receipt=history_receipt,
            confirmation_assay_certificate=confirmation_assay_certificate,
        )
    expected = {
        "receipt_schema": LOGIT_CACHE_RECEIPT_SCHEMA,
        "cache_schema": LOGIT_CACHE_RECEIPT_SCHEMA,
        "protocol_id": config.get("protocol_id"),
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "split": split,
        "formal": formal,
        "mock": False,
        "source_kind": "real_vjepa",
        "histories": len(histories),
        "history_bank_sha256": history_bank_sha256,
        "history_id_set_sha256": value_sha256(history_ids),
        "unique_frames": len(frames),
        "frame_set_sha256": hashlib.sha256("\n".join(frames).encode()).hexdigest(),
        "entries": len(frames) * len(MODEL_SEEDS),
        "adoption_receipt_sha256": adoption.get("adoption_receipt_sha256"),
        "adoption_receipt_file_sha256": file_sha256(adoption_path),
        "logit_db_sha256": file_sha256(database),
        **confirmation_evidence,
    }
    if any(receipt.get(key) != wanted for key, wanted in expected.items()):
        raise CliError("reader-logit receipt or database lineage differs")
    if tuple(int(seed) for seed in receipt.get("seeds", ())) != MODEL_SEEDS:
        raise CliError("reader-logit receipt seed grid differs")
    modules = stage1b_v1_modules(v1_base)
    with modules.features.ReaderLogitStore(database, read_only=True) as store:
        metadata = store.metadata()
        metadata_fields = (
            "cache_schema",
            "protocol_id",
            "config_sha256",
            "scientific_implementation_sha256",
            "adoption_receipt_sha256",
            "adoption_receipt_file_sha256",
            "split",
            "formal",
            "mock",
            "source_kind",
            "seeds",
            "histories",
            "history_bank_sha256",
            "history_id_set_sha256",
            "unique_frames",
            "frame_set_sha256",
            "encoder_identity",
            "upstream_v33_grid",
        ) + tuple(confirmation_evidence)
        for key in metadata_fields:
            if metadata.get(key) != receipt.get(key):
                raise CliError(f"reader-logit SQLite metadata differs at {key}")
        store.verify_exact_grid(frames, MODEL_SEEDS)
        if formal:
            store.require_formal(
                split=split,
                seeds=MODEL_SEEDS,
                config_sha256=scientific_config_sha256(config),
            )
    return receipt


def _ensure_logit_cache(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    *,
    split: str,
    history_bank_sha256: str,
    database: Path,
    receipt_path: Path,
    adoption_path: Path,
    v1_base: str | Path | None,
    v33_dir: str | Path | None,
    vjepa_source_root: str | Path | None,
    vjepa_checkpoint: str | Path | None,
    vjepa_factory: str | None,
    frame_root: Path,
    device: str,
    batch_size: int,
    formal: bool,
    history_receipt: Path | None = None,
    confirmation_assay_certificate: Path | None = None,
) -> dict[str, Any]:
    if database.exists() or receipt_path.exists():
        if not database.is_file() or not receipt_path.is_file():
            raise CliError("partial reader-logit cache/receipt cannot be treated as complete")
        receipt = _verify_logit_cache(
            config,
            histories,
            split=split,
            history_bank_sha256=history_bank_sha256,
            database=database,
            receipt_path=receipt_path,
            adoption_path=adoption_path,
            v1_base=v1_base,
            formal=formal,
            history_receipt=history_receipt,
            confirmation_assay_certificate=confirmation_assay_certificate,
        )
        return {**receipt, "receipt_path": str(receipt_path), "resumed": True}
    missing = [
        name
        for name, value in (
            ("--v33-checkpoint-dir", v33_dir),
            ("--vjepa-source-root", vjepa_source_root),
            ("--vjepa-checkpoint", vjepa_checkpoint),
        )
        if value is None
    ]
    if missing:
        raise CliError(f"creating a reader-logit cache requires: {', '.join(missing)}")
    encoder = load_adopted_vjepa_encoder(
        config,
        adoption_receipt=adoption_path,
        source_root=str(vjepa_source_root),
        checkpoint_path=str(vjepa_checkpoint),
        device=device,
        factory_spec=vjepa_factory,
        v1_base=v1_base,
    )
    modules = stage1b_v1_modules(v1_base)
    receipt = cache_v2_reader_logits(
        config,
        split=split,
        histories=histories,
        history_bank_sha256=history_bank_sha256,
        logit_db=database,
        adoption_receipt=adoption_path,
        history_receipt=history_receipt,
        confirmation_assay_certificate=confirmation_assay_certificate,
        v33_dir=str(v33_dir),
        encoder=encoder,
        frame_resolver=lambda frame_id: modules.render_adapter.frame_path(frame_root, frame_id),
        device=device,
        batch_size=batch_size,
        formal=formal,
        v1_base=v1_base,
    )
    try:
        _atomic_create_json(receipt_path, receipt)
    except Exception:
        database.unlink(missing_ok=True)
        raise
    verified = _verify_logit_cache(
        config,
        histories,
        split=split,
        history_bank_sha256=history_bank_sha256,
        database=database,
        receipt_path=receipt_path,
        adoption_path=adoption_path,
        v1_base=v1_base,
        formal=formal,
        history_receipt=history_receipt,
        confirmation_assay_certificate=confirmation_assay_certificate,
    )
    return {**verified, "receipt_path": str(receipt_path), "resumed": False}


def _ensure_belief_cache(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    *,
    split: str,
    history_bank_sha256: str,
    cache_path: Path,
    receipt_path: Path,
    logit_db: Path,
    adoption_path: Path,
    v1_base: str | Path | None,
    checkpoint_dir: str | Path | None,
    checkpoint_map: str | Path | None,
    device: str,
    formal: bool,
    history_receipt: Path | None = None,
    confirmation_assay_certificate: Path | None = None,
) -> dict[str, Any]:
    if cache_path.exists() or receipt_path.exists():
        if not cache_path.is_file() or not receipt_path.is_file():
            raise CliError("partial belief cache/receipt cannot be treated as complete")
        audit = verify_belief_cache(
            config,
            histories,
            cache_path=cache_path,
            receipt_path=receipt_path,
            history_bank_sha256=history_bank_sha256,
            logit_db=logit_db,
            adoption_receipt=adoption_path,
            history_receipt=history_receipt,
            confirmation_assay_certificate=confirmation_assay_certificate,
            v1_base=v1_base,
        )
        return {**audit, "receipt_path": str(receipt_path), "resumed": True}
    with FrozenAdaptedReader(
        config,
        adoption_receipt=adoption_path,
        logit_db=logit_db,
        expected_history_bank_sha256=history_bank_sha256,
        history_receipt=history_receipt,
        confirmation_assay_certificate=confirmation_assay_certificate,
        v1_base=v1_base,
        checkpoint_dir=checkpoint_dir,
        checkpoint_map=checkpoint_map,
        device=device,
        split=split,
        formal=formal,
    ) as provider:
        rows = infer_belief_rows(
            config,
            histories,
            provider,
            expected_history_bank_sha256=history_bank_sha256,
        )
        reader_summary = provider.cache_summary()
    receipt = write_belief_cache(
        config,
        rows,
        cache_path=cache_path,
        receipt_path=receipt_path,
        history_bank_sha256=history_bank_sha256,
        logit_db=logit_db,
        adoption_receipt=adoption_path,
        history_receipt=history_receipt,
        confirmation_assay_certificate=confirmation_assay_certificate,
        v1_base=v1_base,
    )
    audit = verify_belief_cache(
        config,
        histories,
        cache_path=cache_path,
        receipt_path=receipt_path,
        history_bank_sha256=history_bank_sha256,
        logit_db=logit_db,
        adoption_receipt=adoption_path,
        history_receipt=history_receipt,
        confirmation_assay_certificate=confirmation_assay_certificate,
        v1_base=v1_base,
    )
    return {
        **receipt,
        **audit,
        "reader_summary": reader_summary,
        "resumed": False,
    }


def _verify_replay_receipt(
    config: Mapping[str, Any],
    *,
    split: str,
    formal: bool,
    rows_path: Path,
    receipt_path: Path,
    history_bank_sha256: str,
    belief_cache_sha256: str,
    stage1a_base: str | Path,
    v1_base: str | Path | None,
) -> dict[str, Any]:
    receipt = _read_mapping(receipt_path, name="replay receipt")
    _verify_self_hash(receipt, "receipt_sha256")
    stage1a_identity = dict(stage1b_v1_modules(v1_base).bindings.stage1a_identity(stage1a_base))
    expected = {
        "protocol_id": config.get("protocol_id"),
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": stage1a_identity,
        "split": split,
        "formal": formal,
        "history_bank_sha256": history_bank_sha256,
        "belief_cache_sha256": belief_cache_sha256,
        "replay_rows_sha256": file_sha256(rows_path),
        "reader_inference_during_replay": False,
    }
    if any(receipt.get(key) != wanted for key, wanted in expected.items()):
        raise CliError("replay receipt binds another artifact lineage")
    observed_rows = read_replay_rows(rows_path)
    if int(receipt.get("rows", -1)) != len(observed_rows):
        raise CliError("replay receipt row count differs from saved rows")
    return receipt


def _ensure_replay_shard(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    belief_rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    formal: bool,
    rows_path: Path,
    receipt_path: Path,
    history_bank_sha256: str,
    belief_cache_sha256: str,
    stage1a_base: str | Path,
    v1_base: str | Path | None,
    shard_index: int,
    shard_count: int,
) -> dict[str, Any]:
    if rows_path.exists() or receipt_path.exists():
        if not rows_path.is_file() or not receipt_path.is_file():
            raise CliError("partial replay rows/receipt cannot be treated as complete")
        receipt = _verify_replay_receipt(
            config,
            split=split,
            formal=formal,
            rows_path=rows_path,
            receipt_path=receipt_path,
            history_bank_sha256=history_bank_sha256,
            belief_cache_sha256=belief_cache_sha256,
            stage1a_base=stage1a_base,
            v1_base=v1_base,
        )
        resumed = True
    else:
        receipt = write_replay_rows(
            config,
            iter_registered_rows(
                config,
                histories,
                belief_rows,
                v1_base=v1_base,
                stage1a_base=stage1a_base,
                shard_index=shard_index,
                shard_count=shard_count,
            ),
            destination=rows_path,
            receipt_path=receipt_path,
            history_bank_sha256=history_bank_sha256,
            belief_cache_sha256=belief_cache_sha256,
            shard_index=shard_index,
            shard_count=shard_count,
            stage1a_base=stage1a_base,
            v1_base=v1_base,
            split=split,
            formal=formal,
        )
        resumed = False
    if (
        int(receipt.get("shard_index", -1)) != shard_index
        or int(receipt.get("shard_count", -1)) != shard_count
    ):
        raise CliError("replay receipt shard identity differs")
    observed = read_replay_rows(rows_path)
    expected = list(
        iter_registered_rows(
            config,
            histories,
            belief_rows,
            v1_base=v1_base,
            stage1a_base=stage1a_base,
            shard_index=shard_index,
            shard_count=shard_count,
        )
    )
    if value_sha256(observed) != value_sha256(expected):
        raise CliError("saved replay shard differs from full symbolic recomputation")
    if shard_count == 1:
        verify_replay_rows(
            config,
            histories,
            belief_rows,
            observed,
            v1_base=v1_base,
            stage1a_base=stage1a_base,
            recompute_planner=False,
        )
    return {
        **receipt,
        "path": str(rows_path),
        "receipt_path": str(receipt_path),
        "resumed": resumed,
    }


def _verify_replay_collection(
    config: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]],
    belief_rows: Sequence[Mapping[str, Any]],
    *,
    rows_paths: Sequence[Path],
    receipt_paths: Sequence[Path],
    history_bank_sha256: str,
    belief_cache_sha256: str,
    stage1a_base: str | Path,
    v1_base: str | Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    if len(rows_paths) != len(receipt_paths) or not rows_paths:
        raise CliError("scoring requires one replay receipt for every replay-row file")
    records: list[tuple[int, Path, Path, dict[str, Any]]] = []
    for rows_path, receipt_path in zip(rows_paths, receipt_paths, strict=True):
        receipt = _verify_replay_receipt(
            config,
            split="confirmation",
            formal=True,
            rows_path=rows_path,
            receipt_path=receipt_path,
            history_bank_sha256=history_bank_sha256,
            belief_cache_sha256=belief_cache_sha256,
            stage1a_base=stage1a_base,
            v1_base=v1_base,
        )
        records.append((int(receipt.get("shard_index", -1)), rows_path, receipt_path, receipt))
    counts = {int(record[3].get("shard_count", -1)) for record in records}
    if len(counts) != 1:
        raise CliError("replay receipts disagree on shard_count")
    shard_count = counts.pop()
    if shard_count <= 0 or {record[0] for record in records} != set(range(shard_count)):
        raise CliError("replay receipts do not close the complete shard grid")
    ordered = sorted(records, key=lambda item: item[0])
    rows = read_replay_rows([record[1] for record in ordered])
    audit = verify_replay_rows(
        config,
        histories,
        belief_rows,
        rows,
        v1_base=v1_base,
        stage1a_base=stage1a_base,
        recompute_planner=True,
    )
    if sum(int(record[3].get("rows", -1)) for record in ordered) != len(rows):
        raise CliError("replay shard receipts do not sum to the complete denominator")
    return rows, audit, [record[3] for record in ordered]


def _ensure_root(
    config: Mapping[str, Any],
    split: str,
    *,
    stage1a_base: str | Path,
    v1_data_base: str | Path,
    v1_base: str | Path | None,
    data_base: Path,
    formal: bool,
    confirmation_exposure: Path | None = None,
) -> dict[str, Any]:
    path = roots_path(split, base=data_base)
    if not path.exists():
        generate_root_bank(
            config,
            split,
            stage1a_base=stage1a_base,
            v1_data_base=v1_data_base,
            v1_base=v1_base,
            base=data_base,
            formal=formal,
            confirmation_exposure=confirmation_exposure,
            prior_v2_base=data_base,
        )
    return verify_root_bank(
        config,
        split,
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        base=data_base,
        formal=formal,
        confirmation_exposure=confirmation_exposure,
        prior_v2_base=data_base,
    )


def _ensure_histories(
    config: Mapping[str, Any],
    split: str,
    *,
    stage1a_base: str | Path,
    v1_data_base: str | Path,
    v1_base: str | Path | None,
    v33_source_root: str | Path | None,
    data_base: Path,
    formal: bool,
    confirmation_exposure: Path | None = None,
    confirmation_assay: Path | None = None,
) -> dict[str, Any]:
    path = histories_path(split, base=data_base)
    if not path.exists():
        materialize_histories(
            config,
            split,
            stage1a_base=stage1a_base,
            v1_base=v1_base,
            v33_source_root=v33_source_root,
            base=data_base,
            formal=formal,
            confirmation_exposure=confirmation_exposure,
            confirmation_assay_certificate=confirmation_assay,
        )
    return verify_data(
        config,
        split,
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        base=data_base,
        formal=formal,
        confirmation_exposure=confirmation_exposure,
        confirmation_assay_certificate=confirmation_assay,
        prior_v2_base=data_base,
        v33_source_root=v33_source_root,
    )


def _real_protocol_deviation(runtime: Mapping[str, Any]) -> bool:
    return has_real_protocol_deviation(runtime.get("protocol_deviations"))


def _runtime_metadata(path: str | Path) -> dict[str, Any]:
    value = _read_mapping(path, name="runtime ledger")
    if value.get("example_only") is True:
        raise CliError("runtime.example.json must be copied and filled before formal scoring")
    schema = value.get("schema_version")
    if not isinstance(schema, str) or not schema:
        raise CliError("runtime ledger requires schema_version")
    for field, identity in (
        ("engineering_adaptations", "adaptation_id"),
        ("protocol_deviations", "deviation_id"),
        ("incidents", "incident_id"),
    ):
        rows = value.get(field)
        if (
            not isinstance(rows, list)
            or not rows
            or any(
                not isinstance(row, Mapping) or not str(row.get(identity, "")).strip()
                for row in rows
            )
        ):
            raise CliError(f"runtime ledger requires a non-empty explicit {field} ledger")
    forbidden_fragments = (
        "password",
        "passwd",
        "secret",
        "token",
        "cookie",
        "credential",
        "api_key",
        "private_key",
        "access_key",
    )

    def inspect(candidate: object, prefix: str = "runtime") -> None:
        if isinstance(candidate, Mapping):
            for key, item in candidate.items():
                normalised = str(key).lower().replace("-", "_")
                has_value = item is not None and item != "" and item != "REDACTED"
                if has_value and any(fragment in normalised for fragment in forbidden_fragments):
                    raise CliError(f"runtime ledger must not contain credentials at {prefix}.{key}")
                inspect(item, f"{prefix}.{key}")
        elif isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
            for index, item in enumerate(candidate):
                inspect(item, f"{prefix}[{index}]")

    inspect(value)
    value.setdefault("python_runtime", sys.version.split()[0])
    value.setdefault("platform_runtime", platform.platform())
    value.setdefault("report_command", " ".join(sys.argv))
    value.setdefault("report_generated_at_utc", utc_now())
    return value


def _verified_parent_core_for_score(
    adoption: Mapping[str, Any],
    v1_server_return: str | Path | None,
) -> dict[str, Any]:
    unavailable = {
        "available": False,
        "qualification_consequence": (
            "v1 core report was not reverified at final scoring; live qualification is forbidden"
        ),
    }
    adopted = adoption.get("v1_core_evidence")
    if v1_server_return is None or not isinstance(adopted, Mapping):
        return unavailable
    if adopted.get("available") is not True:
        return unavailable
    source = adoption.get("source_v1")
    if not isinstance(source, Mapping):
        raise CliError("reader adoption lacks its v1 source identity")
    verified = verify_v1_core_report(
        v1_server_return,
        expected_config_sha256=str(source.get("config_sha256")),
        expected_protocol_sha256=str(source.get("protocol_file_sha256")),
        expected_scientific_implementation_sha256=str(
            source.get("scientific_implementation_sha256")
        ),
        expected_freeze_receipt_sha256=str(source.get("freeze_receipt_sha256")),
    )
    if dict(adopted) != verified:
        raise CliError("final v1 core report differs from the evidence bound at reader adoption")
    return verified


def _lineage_payload(
    adoption: Mapping[str, Any],
    exposure: Mapping[str, Any] | None = None,
    *,
    verified_parent_core: Mapping[str, Any] | None = None,
    adoption_receipt_file_sha256: str | None = None,
) -> dict[str, Any]:
    core = (
        {
            "available": False,
            "qualification_consequence": "v1 core was not independently reverified for scoring",
        }
        if verified_parent_core is None
        else dict(verified_parent_core)
    )
    safe_adoption = dict(adoption)
    safe_adoption["v1_core_evidence"] = core
    reader = dict(adoption["reader"])
    adoption_self_hash = adoption.get("adoption_receipt_sha256")
    reader_adoption_verified = all(
        isinstance(value, str) and len(value) == 64
        for value in (adoption_self_hash, adoption_receipt_file_sha256)
    )
    result: dict[str, Any] = {
        "status": "PASS",
        "reader_adoption_verified": reader_adoption_verified,
        "reader_adoption_verification_source": (
            "FINAL_SCORE_REVERIFIED_ADOPTION_RECEIPT"
            if reader_adoption_verified
            else "NOT_REVERIFIED_FOR_FINAL_SCORE"
        ),
        "reader_adoption_receipt_sha256": adoption_self_hash,
        "reader_adoption_receipt_file_sha256": adoption_receipt_file_sha256,
        "reader_payload_sha256": value_sha256(reader),
        "adoption": safe_adoption,
        "reader": reader,
        "v1_core_evidence": core,
        "parent_core_verified": core.get("available") is True,
        "parent_core_verification_source": (
            "FINAL_SCORE_REVERIFIED_V1_SERVER_RETURN"
            if core.get("available") is True
            else "NOT_REVERIFIED_FOR_FINAL_SCORE"
        ),
    }
    if exposure is not None:
        result["confirmation_exposure"] = dict(exposure)
        result["confirmation_write_once_verified"] = True
    return result


def _validity_payload(
    *,
    data_audit: Mapping[str, Any] | None,
    belief_audit: Mapping[str, Any] | None,
    replay_audit: Mapping[str, Any] | None,
    runtime: Mapping[str, Any],
    early_stop: bool,
    confirmation_completed: bool = True,
) -> dict[str, Any]:
    checks = [
        {"check_id": "reader_adoption_lineage", "status": "PASS"},
        {"check_id": "preflight_model_free_certificate", "status": "PASS"},
        {
            "check_id": "confirmation_write_once_and_assay",
            "status": "PASS" if confirmation_completed else "NOT_APPLICABLE",
        },
        {
            "check_id": "runtime_protocol_deviation_free",
            "status": "FAIL" if _real_protocol_deviation(runtime) else "PASS",
        },
    ]
    if early_stop:
        checks.append({"check_id": "zero_neural_and_replay_rows", "status": "PASS"})
    else:
        checks.extend(
            [
                {
                    "check_id": "confirmation_data_audit",
                    "status": "PASS"
                    if data_audit and data_audit.get("status") == "PASS"
                    else "FAIL",
                },
                {
                    "check_id": "belief_cache_fixed_denominator",
                    "status": "PASS"
                    if belief_audit and belief_audit.get("status") == "PASS"
                    else "FAIL",
                },
                {
                    "check_id": "full_replay_recomputation",
                    "status": "PASS"
                    if replay_audit and replay_audit.get("status") == "PASS"
                    else "FAIL",
                },
            ]
        )
    return {
        "status": "PASS" if all(check["status"] != "FAIL" for check in checks) else "FAIL",
        "checks": checks,
    }


def _assert_zero_confirmation_model_artifacts(
    *,
    data_base: Path,
    artifacts: Path,
    explicit_rows: Sequence[str] | None = None,
    explicit_logit: str | Path | None = None,
    explicit_logit_receipt: str | Path | None = None,
    explicit_belief: str | Path | None = None,
    explicit_belief_receipt: str | Path | None = None,
    explicit_replay_receipts: Sequence[str] | None = None,
) -> None:
    candidates = [
        histories_path("confirmation", base=data_base),
        data_paths(data_base)["receipts"] / "confirmation_histories.json",
        _logit_path(artifacts, "confirmation", explicit_logit),
        _logit_receipt_path(artifacts, "confirmation", explicit_logit_receipt),
        _belief_path(artifacts, "confirmation", explicit_belief),
        _belief_receipt_path(artifacts, "confirmation", explicit_belief_receipt),
        _default_replay_path(artifacts, "confirmation", 0, 1),
    ]
    candidates.extend(Path(value).expanduser().resolve() for value in (explicit_rows or ()))
    candidates.extend(
        Path(value).expanduser().resolve() for value in (explicit_replay_receipts or ())
    )
    for pattern in (
        "reader_logits/confirmation*",
        "beliefs/confirmation*",
        "replay/confirmation*",
        "receipts/reader_logits_confirmation*",
        "receipts/beliefs_confirmation*",
    ):
        candidates.extend(artifacts.glob(pattern))
    present = sorted({str(path) for path in candidates if path.exists()})
    if present:
        raise CliError(
            "model-free assay early stop requires zero confirmation history/neural/replay artifacts; "
            f"found: {present}"
        )


def command_validate(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    source = (
        canonical_config_path() if args.config is None else Path(args.config).expanduser().resolve()
    )
    return {
        "status": "PASS",
        "protocol_id": config["protocol_id"],
        "config_file": str(source),
        "config_file_sha256": file_sha256(source),
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "splits": {name: config["design"]["splits"][name] for name in SPLITS},
        "replay_arms": list(replay_arms(config)),
    }


def command_bind_reader(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    artifacts = _artifact_base(args.artifact_base)
    data_base = _data_base(args.data_base)
    destination = _adoption_path(artifacts, args.adoption_receipt)
    if destination.exists():
        receipt = _verify_adoption(
            config,
            destination,
            v1_base=args.v1_package_root,
            require_core=True if args.require_v1_core_evidence else None,
        )
        return {**receipt, "receipt_path": str(destination), "resumed": True}
    _require_absent(
        [roots_path("preflight", base=data_base)],
        reason="reader adoption must precede preflight generation",
    )
    if args.v1_freeze_receipt is None:
        raise CliError("creating reader adoption requires --v1-freeze-receipt")
    receipt = adopt_v1_reader(
        config,
        v1_freeze_receipt=args.v1_freeze_receipt,
        destination=destination,
        v1_base=args.v1_package_root,
        checkpoint_dir=args.adapted_checkpoint_dir,
        checkpoint_map=args.checkpoint_map,
        v33_dir=args.v33_checkpoint_dir,
        v1_server_return=args.v1_server_return,
        require_v1_core_evidence=(True if args.require_v1_core_evidence else None),
    )
    return {**receipt, "receipt_path": str(destination), "resumed": False}


def command_run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    adoption_path = _adoption_path(artifacts, args.adoption_receipt)
    adoption = _verify_adoption(config, adoption_path, v1_base=args.v1_package_root)
    certificate_path = _preflight_path(data_base, args.preflight_certificate)
    registered_certificate_path = _preflight_path(data_base, None)
    if not certificate_path.exists() and certificate_path != registered_certificate_path:
        raise CliError(
            "new preflight certificates are written under --data-base; "
            "--preflight-certificate may only point to an existing relocated artifact"
        )
    if certificate_path.is_file():
        certificate = _verify_preflight(
            config,
            certificate_path,
            data_base=data_base,
            stage1a_base=args.stage1a_base,
            v1_data_base=args.v1_data_base,
            v1_base=args.v1_package_root,
            require_pass=False,
            adoption=adoption,
        )
        return {**certificate, "certificate_path": str(certificate_path), "resumed": True}
    _require_absent(
        [
            roots_path("dry_run", base=data_base),
            roots_path("confirmation", base=data_base),
            _completion_path(artifacts, args.dry_run_completion),
            _exposure_path(artifacts, args.confirmation_exposure),
        ],
        reason="preflight cannot be created after downstream phases",
    )
    _ensure_root(
        config,
        "preflight",
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        data_base=data_base,
        formal=True,
    )
    _verify_phase_receipt_order(
        data_base=data_base,
        split="preflight",
        after=adoption.get("adopted_at_utc"),
        after_name="reader adoption",
    )
    certificate = run_preflight(
        config,
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        base=data_base,
        formal=True,
    )
    written = Path(str(certificate["certificate_path"]))
    if written != certificate_path:
        raise CliError(
            "run_preflight writes its registered data-root certificate; do not redirect it "
            "with --preflight-certificate"
        )
    verified = _verify_preflight(
        config,
        certificate_path,
        data_base=data_base,
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        require_pass=False,
        adoption=adoption,
    )
    return {**verified, "certificate_path": str(certificate_path), "resumed": False}


def command_run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    adoption_path = _adoption_path(artifacts, args.adoption_receipt)
    adoption = _verify_adoption(config, adoption_path, v1_base=args.v1_package_root)
    preflight_path = _preflight_path(data_base, args.preflight_certificate)
    preflight = _verify_preflight(
        config,
        preflight_path,
        data_base=data_base,
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        require_pass=True,
        adoption=adoption,
    )
    completion_path = _completion_path(artifacts, args.dry_run_completion)
    if completion_path.is_file():
        completion = _verify_dry_run_completion(
            config,
            completion_path,
            data_base=data_base,
            preflight=preflight,
        )
        return {**completion, "receipt_path": str(completion_path), "resumed": True}
    _require_absent(
        [
            _exposure_path(artifacts, args.confirmation_exposure),
            roots_path("confirmation", base=data_base),
        ],
        reason="dry-run must complete before confirmation exposure",
    )
    _ensure_root(
        config,
        "dry_run",
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        data_base=data_base,
        formal=False,
    )
    _verify_phase_receipt_order(
        data_base=data_base,
        split="dry_run",
        after=preflight.get("generated_at_utc"),
        after_name="preflight completion",
    )
    _verify_registered_dry_roots(config, data_base=data_base)
    data_audit = _ensure_histories(
        config,
        "dry_run",
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        v33_source_root=args.v33_source_root,
        data_base=data_base,
        formal=False,
    )
    _verify_phase_receipt_order(
        data_base=data_base,
        split="dry_run",
        after=preflight.get("generated_at_utc"),
        after_name="preflight completion",
    )
    _verify_registered_dry_denominator(config, data_base=data_base)
    histories = load_histories("dry_run", base=data_base)
    history_sha = file_sha256(histories_path("dry_run", base=data_base))
    logit_db = _logit_path(artifacts, "dry_run", args.logit_db)
    logit_receipt_path = _logit_receipt_path(artifacts, "dry_run", args.logit_receipt)
    logit_receipt = _ensure_logit_cache(
        config,
        histories,
        split="dry_run",
        history_bank_sha256=history_sha,
        database=logit_db,
        receipt_path=logit_receipt_path,
        adoption_path=adoption_path,
        v1_base=args.v1_package_root,
        v33_dir=args.v33_checkpoint_dir,
        vjepa_source_root=args.vjepa_source_root,
        vjepa_checkpoint=args.vjepa_checkpoint,
        vjepa_factory=args.vjepa_factory,
        frame_root=data_paths(data_base)["frames"],
        device=args.device,
        batch_size=args.batch_size,
        formal=False,
    )
    belief_cache = _belief_path(artifacts, "dry_run", args.belief_cache)
    belief_receipt_path = _belief_receipt_path(artifacts, "dry_run", args.belief_receipt)
    belief_audit = _ensure_belief_cache(
        config,
        histories,
        split="dry_run",
        history_bank_sha256=history_sha,
        cache_path=belief_cache,
        receipt_path=belief_receipt_path,
        logit_db=logit_db,
        adoption_path=adoption_path,
        v1_base=args.v1_package_root,
        checkpoint_dir=args.adapted_checkpoint_dir,
        checkpoint_map=args.checkpoint_map,
        device=args.device,
        formal=False,
    )
    belief_rows = read_belief_cache(belief_cache)
    replay_path = _replay_path(artifacts, "dry_run", 0, 1, args.replay_output)
    replay_receipt_path = _replay_receipt_path(replay_path, args.replay_receipt)
    replay_receipt = _ensure_replay_shard(
        config,
        histories,
        belief_rows,
        split="dry_run",
        formal=False,
        rows_path=replay_path,
        receipt_path=replay_receipt_path,
        history_bank_sha256=history_sha,
        belief_cache_sha256=file_sha256(belief_cache),
        stage1a_base=args.stage1a_base,
        v1_base=args.v1_package_root,
        shard_index=0,
        shard_count=1,
    )
    payload: dict[str, Any] = {
        "receipt_schema": DRY_RUN_COMPLETION_SCHEMA,
        "protocol_id": config["protocol_id"],
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "status": "COMPLETE",
        "split": "dry_run",
        "formal": False,
        "non_evidentiary": True,
        "root_bank_sha256": file_sha256(roots_path("dry_run", base=data_base)),
        "history_bank_sha256": history_sha,
        "logit_db_sha256": file_sha256(logit_db),
        "belief_cache_sha256": file_sha256(belief_cache),
        "replay_rows_sha256": file_sha256(replay_path),
        "preflight_certificate_sha256": preflight["preflight_certificate_sha256"],
        "adoption_receipt_sha256": adoption["adoption_receipt_sha256"],
        "verification": {"data": "PASS", "logit": "PASS", "belief": "PASS", "replay": "PASS"},
        "artifacts": {
            "logit_db": {"path": str(logit_db), "receipt": str(logit_receipt_path)},
            "belief_cache": {"path": str(belief_cache), "receipt": str(belief_receipt_path)},
            "replay_rows": {"path": str(replay_path), "receipt": str(replay_receipt_path)},
        },
        "audit_sha256": {
            "data": data_audit["audit_sha256"],
            "logit": logit_receipt["receipt_sha256"],
            "belief": belief_audit["receipt_sha256"],
            "replay": replay_receipt["receipt_sha256"],
        },
        "completed_at_utc": utc_now(),
    }
    payload["dry_run_completion_sha256"] = value_sha256(payload)
    _atomic_create_json(completion_path, payload)
    verified = _verify_dry_run_completion(
        config,
        completion_path,
        data_base=data_base,
        preflight=preflight,
    )
    return {**verified, "receipt_path": str(completion_path), "resumed": False}


def command_prepare_confirmation(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    adoption_path = _adoption_path(artifacts, args.adoption_receipt)
    adoption = _verify_adoption(config, adoption_path, v1_base=args.v1_package_root)
    preflight_path = _preflight_path(data_base, args.preflight_certificate)
    preflight = _verify_preflight(
        config,
        preflight_path,
        data_base=data_base,
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        require_pass=True,
        adoption=adoption,
    )
    completion_path = _completion_path(artifacts, args.dry_run_completion)
    _verify_dry_run_completion(config, completion_path, data_base=data_base, preflight=preflight)
    assay_path = _assay_path(data_base, args.confirmation_assay_certificate)
    registered_assay_path = _assay_path(data_base, None)
    if not assay_path.exists() and assay_path != registered_assay_path:
        raise CliError(
            "new confirmation-assay certificates are written under --data-base; "
            "--confirmation-assay-certificate may only point to an existing relocated artifact"
        )
    exposure_path = _exposure_path(artifacts, args.confirmation_exposure)
    if exposure_path.exists():
        exposure = verify_confirmation_exposure(config, exposure_path, require_open=None)
        if exposure.get("confirmation_generated_or_read") is False:
            exposure = open_confirmation_exposure(config, exposure_path)
    else:
        _require_absent(
            [
                roots_path("confirmation", base=data_base),
                histories_path("confirmation", base=data_base),
                _assay_path(data_base, args.confirmation_assay_certificate),
            ],
            reason="confirmation data cannot predate its exposure receipt",
        )
        create_confirmation_exposure(
            config,
            adoption_receipt=adoption_path,
            preflight_certificate=preflight_path,
            dry_run_completion=completion_path,
            destination=exposure_path,
            v1_base=args.v1_package_root,
        )
        exposure = open_confirmation_exposure(config, exposure_path)
    exposure = verify_confirmation_exposure(config, exposure_path, require_open=True)
    _verify_exposure_chain(
        config,
        exposure,
        adoption_path=adoption_path,
        preflight_path=preflight_path,
        completion_path=completion_path,
        data_base=data_base,
    )
    _ensure_root(
        config,
        "confirmation",
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        data_base=data_base,
        formal=True,
        confirmation_exposure=exposure_path,
    )
    # First generation atomically registers the unique root-bank digest and
    # therefore changes the exposure self-hash.  All later assay/history
    # bindings must use the refreshed receipt, never the pre-registration map.
    exposure = verify_confirmation_exposure(config, exposure_path, require_open=True)
    if assay_path.exists():
        assay = _verify_confirmation_assay(
            config,
            assay_path,
            data_base=data_base,
            stage1a_base=args.stage1a_base,
            v1_data_base=args.v1_data_base,
            v1_base=args.v1_package_root,
            exposure=exposure,
            exposure_path=exposure_path,
            require_pass=False,
        )
        resumed_assay = True
    else:
        _require_absent(
            [histories_path("confirmation", base=data_base)],
            reason="confirmation assay must precede history/RGB materialization",
        )
        assay = run_confirmation_assay(
            config,
            stage1a_base=args.stage1a_base,
            v1_data_base=args.v1_data_base,
            confirmation_exposure=exposure_path,
            v1_base=args.v1_package_root,
            base=data_base,
            prior_v2_base=data_base,
        )
        written = Path(str(assay["certificate_path"]))
        if written != assay_path:
            raise CliError(
                "run_confirmation_assay writes its registered data-root certificate; do not "
                "redirect it with --confirmation-assay-certificate"
            )
        assay = _verify_confirmation_assay(
            config,
            assay_path,
            data_base=data_base,
            stage1a_base=args.stage1a_base,
            v1_data_base=args.v1_data_base,
            v1_base=args.v1_package_root,
            exposure=exposure,
            exposure_path=exposure_path,
            require_pass=False,
        )
        resumed_assay = False
    if assay.get("status") == "FAIL":
        _assert_zero_confirmation_model_artifacts(
            data_base=data_base,
            artifacts=artifacts,
        )
        return {
            "status": "EARLY_STOP",
            "terminal_state": assay.get("terminal_state"),
            "confirmation_assay": assay,
            "confirmation_exposure": exposure,
            "learned_model_calls": 0,
            "neural_or_replay_rows": 0,
            "resumed_assay": resumed_assay,
        }
    data_audit = _ensure_histories(
        config,
        "confirmation",
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        v33_source_root=args.v33_source_root,
        data_base=data_base,
        formal=True,
        confirmation_exposure=exposure_path,
        confirmation_assay=assay_path,
    )
    return {
        "status": "READY_FOR_FROZEN_READER_INFERENCE",
        "confirmation_exposure": exposure,
        "confirmation_assay": assay,
        "data_audit": data_audit,
        "resumed_assay": resumed_assay,
    }


def _verified_split_data(
    args: argparse.Namespace, split: str
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    adoption = _verify_adoption(
        config,
        _adoption_path(artifacts, args.adoption_receipt),
        v1_base=args.v1_package_root,
    )
    preflight = _verify_preflight(
        config,
        _preflight_path(data_base, args.preflight_certificate),
        data_base=data_base,
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        require_pass=True,
        adoption=adoption,
    )
    if split == "preflight":
        audit = verify_root_bank(
            config,
            split,
            stage1a_base=args.stage1a_base,
            v1_data_base=args.v1_data_base,
            v1_base=args.v1_package_root,
            base=data_base,
            formal=True,
        )
        _verify_phase_receipt_order(
            data_base=data_base,
            split="preflight",
            after=adoption.get("adopted_at_utc"),
            after_name="reader adoption",
        )
        return audit, None
    if split == "dry_run":
        audit = verify_data(
            config,
            split,
            stage1a_base=args.stage1a_base,
            v1_data_base=args.v1_data_base,
            v1_base=args.v1_package_root,
            base=data_base,
            formal=False,
            prior_v2_base=data_base,
            v33_source_root=args.v33_source_root,
        )
        _verify_phase_receipt_order(
            data_base=data_base,
            split="dry_run",
            after=preflight.get("generated_at_utc"),
            after_name="preflight completion",
        )
        return audit, None
    completion_path = _completion_path(artifacts, args.dry_run_completion)
    _verify_dry_run_completion(
        config,
        completion_path,
        data_base=data_base,
        preflight=preflight,
    )
    exposure_path = _exposure_path(artifacts, args.confirmation_exposure)
    exposure = verify_confirmation_exposure(config, exposure_path, require_open=True)
    _verify_exposure_chain(
        config,
        exposure,
        adoption_path=_adoption_path(artifacts, args.adoption_receipt),
        preflight_path=_preflight_path(data_base, args.preflight_certificate),
        completion_path=completion_path,
        data_base=data_base,
    )
    assay_path = _assay_path(data_base, args.confirmation_assay_certificate)
    assay = _verify_confirmation_assay(
        config,
        assay_path,
        data_base=data_base,
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        exposure=exposure,
        exposure_path=exposure_path,
        require_pass=False,
    )
    if assay.get("status") != "PASS":
        audit = verify_root_bank(
            config,
            "confirmation",
            stage1a_base=args.stage1a_base,
            v1_data_base=args.v1_data_base,
            v1_base=args.v1_package_root,
            base=data_base,
            formal=True,
            confirmation_exposure=exposure_path,
            prior_v2_base=data_base,
        )
        return audit, assay
    audit = verify_data(
        config,
        "confirmation",
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        base=data_base,
        formal=True,
        confirmation_exposure=exposure_path,
        confirmation_assay_certificate=assay_path,
        prior_v2_base=data_base,
        v33_source_root=args.v33_source_root,
    )
    return audit, assay


def command_verify_data(args: argparse.Namespace) -> dict[str, Any]:
    audit, assay = _verified_split_data(args, args.split)
    result = {"status": "PASS", "split": args.split, "audit": audit}
    if assay is not None:
        result["confirmation_assay_status"] = assay.get("status")
        result["history_audit_scope"] = (
            "ROOT_ONLY_EARLY_STOP" if assay.get("status") != "PASS" else "FULL_DATA"
        )
    return result


def command_cache_logits(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    audit, assay = _verified_split_data(args, args.split)
    if args.split == "confirmation" and (assay is None or assay.get("status") != "PASS"):
        raise CliError("confirmation logit caching is forbidden unless its model-free assay passed")
    if audit.get("status") != "PASS":
        raise CliError("data audit did not pass")
    histories = load_histories(args.split, base=data_base)
    history_sha = file_sha256(histories_path(args.split, base=data_base))
    history_receipt = (
        _history_receipt_path(data_base, args.split) if args.split == "confirmation" else None
    )
    assay_path = (
        _assay_path(data_base, args.confirmation_assay_certificate)
        if args.split == "confirmation"
        else None
    )
    receipt = _ensure_logit_cache(
        config,
        histories,
        split=args.split,
        history_bank_sha256=history_sha,
        database=_logit_path(artifacts, args.split, args.logit_db),
        receipt_path=_logit_receipt_path(artifacts, args.split, args.logit_receipt),
        adoption_path=_adoption_path(artifacts, args.adoption_receipt),
        v1_base=args.v1_package_root,
        v33_dir=args.v33_checkpoint_dir,
        vjepa_source_root=args.vjepa_source_root,
        vjepa_checkpoint=args.vjepa_checkpoint,
        vjepa_factory=args.vjepa_factory,
        frame_root=data_paths(data_base)["frames"],
        device=args.device,
        batch_size=args.batch_size,
        formal=args.split == "confirmation",
        history_receipt=history_receipt,
        confirmation_assay_certificate=assay_path,
    )
    return {"status": "PASS", "split": args.split, "logit_cache": receipt}


def command_infer_beliefs(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    audit, assay = _verified_split_data(args, args.split)
    if args.split == "confirmation" and (assay is None or assay.get("status") != "PASS"):
        raise CliError(
            "confirmation belief inference is forbidden unless its model-free assay passed"
        )
    if audit.get("status") != "PASS":
        raise CliError("data audit did not pass")
    histories = load_histories(args.split, base=data_base)
    history_sha = file_sha256(histories_path(args.split, base=data_base))
    history_receipt = (
        _history_receipt_path(data_base, args.split) if args.split == "confirmation" else None
    )
    assay_path = (
        _assay_path(data_base, args.confirmation_assay_certificate)
        if args.split == "confirmation"
        else None
    )
    adoption_path = _adoption_path(artifacts, args.adoption_receipt)
    logit_db = _logit_path(artifacts, args.split, args.logit_db)
    _verify_logit_cache(
        config,
        histories,
        split=args.split,
        history_bank_sha256=history_sha,
        database=logit_db,
        receipt_path=_logit_receipt_path(artifacts, args.split, args.logit_receipt),
        adoption_path=adoption_path,
        v1_base=args.v1_package_root,
        formal=args.split == "confirmation",
        history_receipt=history_receipt,
        confirmation_assay_certificate=assay_path,
    )
    result = _ensure_belief_cache(
        config,
        histories,
        split=args.split,
        history_bank_sha256=history_sha,
        cache_path=_belief_path(artifacts, args.split, args.belief_cache),
        receipt_path=_belief_receipt_path(artifacts, args.split, args.belief_receipt),
        logit_db=logit_db,
        adoption_path=adoption_path,
        v1_base=args.v1_package_root,
        checkpoint_dir=args.adapted_checkpoint_dir,
        checkpoint_map=args.checkpoint_map,
        device=args.device,
        formal=args.split == "confirmation",
        history_receipt=history_receipt,
        confirmation_assay_certificate=assay_path,
    )
    return {"status": "PASS", "split": args.split, "belief_cache": result}


def command_run_replay(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    audit, assay = _verified_split_data(args, args.split)
    if args.split == "confirmation" and (assay is None or assay.get("status") != "PASS"):
        raise CliError("confirmation replay is forbidden unless its model-free assay passed")
    if audit.get("status") != "PASS":
        raise CliError("data audit did not pass")
    histories = load_histories(args.split, base=data_base)
    history_sha = file_sha256(histories_path(args.split, base=data_base))
    history_receipt = (
        _history_receipt_path(data_base, args.split) if args.split == "confirmation" else None
    )
    assay_path = (
        _assay_path(data_base, args.confirmation_assay_certificate)
        if args.split == "confirmation"
        else None
    )
    adoption_path = _adoption_path(artifacts, args.adoption_receipt)
    logit_db = _logit_path(artifacts, args.split, args.logit_db)
    belief_cache = _belief_path(artifacts, args.split, args.belief_cache)
    belief_receipt = _belief_receipt_path(artifacts, args.split, args.belief_receipt)
    _verify_logit_cache(
        config,
        histories,
        split=args.split,
        history_bank_sha256=history_sha,
        database=logit_db,
        receipt_path=_logit_receipt_path(artifacts, args.split, args.logit_receipt),
        adoption_path=adoption_path,
        v1_base=args.v1_package_root,
        formal=args.split == "confirmation",
        history_receipt=history_receipt,
        confirmation_assay_certificate=assay_path,
    )
    verify_belief_cache(
        config,
        histories,
        cache_path=belief_cache,
        receipt_path=belief_receipt,
        history_bank_sha256=history_sha,
        logit_db=logit_db,
        adoption_receipt=adoption_path,
        history_receipt=history_receipt,
        confirmation_assay_certificate=assay_path,
        v1_base=args.v1_package_root,
    )
    belief_rows = read_belief_cache(belief_cache)
    rows_path = _replay_path(
        artifacts,
        args.split,
        args.shard_index,
        args.shard_count,
        args.output,
    )
    receipt_path = _replay_receipt_path(rows_path, args.replay_receipt)
    receipt = _ensure_replay_shard(
        config,
        histories,
        belief_rows,
        split=args.split,
        formal=args.split == "confirmation",
        rows_path=rows_path,
        receipt_path=receipt_path,
        history_bank_sha256=history_sha,
        belief_cache_sha256=file_sha256(belief_cache),
        stage1a_base=args.stage1a_base,
        v1_base=args.v1_package_root,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    return {"status": "PASS", "split": args.split, "replay": receipt}


def command_score(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    data_base = _data_base(args.data_base)
    artifacts = _artifact_base(args.artifact_base)
    runtime = _runtime_metadata(args.runtime_metadata)
    adoption_path = _adoption_path(artifacts, args.adoption_receipt)
    adoption = _verify_adoption(config, adoption_path, v1_base=args.v1_package_root)
    adoption_file_sha = file_sha256(adoption_path)
    verified_parent_core = _verified_parent_core_for_score(adoption, args.v1_server_return)
    preflight_path = _preflight_path(data_base, args.preflight_certificate)
    preflight = _verify_preflight(
        config,
        preflight_path,
        data_base=data_base,
        stage1a_base=args.stage1a_base,
        v1_data_base=args.v1_data_base,
        v1_base=args.v1_package_root,
        require_pass=False,
        adoption=adoption,
    )
    output = _path(
        args.output,
        artifacts / str(config["handoff"]["only_return_file"]),
    )
    artifact_receipts = [
        _file_receipt(adoption_path, role="reader_adoption", producer="bind-reader"),
        _file_receipt(preflight_path, role="preflight_certificate", producer="run-preflight"),
        _file_receipt(
            data_paths(data_base)["data"] / "preflight_branches.jsonl",
            role="preflight_assay_branch_rows",
            producer="run-preflight",
        ),
        _file_receipt(
            data_paths(data_base)["audits"] / "preflight_assay_audit.json",
            role="preflight_assay_source_reconstruction_audit",
            producer="score-confirmation",
        ),
        _file_receipt(args.runtime_metadata, role="runtime_ledger", producer="server-operator"),
    ]
    if verified_parent_core.get("available") is True:
        artifact_receipts.append(
            _file_receipt(
                args.v1_server_return,
                role="stage1b_v1_server_return_core_evidence",
                producer="score-confirmation",
            )
        )
    lineage = _lineage_payload(
        adoption,
        verified_parent_core=verified_parent_core,
        adoption_receipt_file_sha256=adoption_file_sha,
    )
    if preflight.get("status") == "FAIL":
        _require_absent(
            [
                roots_path("dry_run", base=data_base),
                roots_path("confirmation", base=data_base),
                _completion_path(artifacts, args.dry_run_completion),
                _exposure_path(artifacts, args.confirmation_exposure),
            ],
            reason="preflight early stop requires no downstream phase artifacts",
        )
        _assert_zero_confirmation_model_artifacts(
            data_base=data_base,
            artifacts=artifacts,
            explicit_rows=args.rows,
            explicit_logit=args.logit_db,
            explicit_logit_receipt=args.logit_receipt,
            explicit_belief=args.belief_cache,
            explicit_belief_receipt=args.belief_receipt,
            explicit_replay_receipts=args.replay_receipts,
        )
        validity = _validity_payload(
            data_audit=None,
            belief_audit=None,
            replay_audit=None,
            runtime=runtime,
            early_stop=True,
            confirmation_completed=False,
        )
        markdown = render_early_stop_report(
            config,
            preflight=preflight,
            validity=validity,
            lineage=lineage,
            runtime_metadata=runtime,
            artifact_receipts=artifact_receipts,
        )
    else:
        completion_path = _completion_path(artifacts, args.dry_run_completion)
        _verify_dry_run_completion(
            config,
            completion_path,
            data_base=data_base,
            preflight=preflight,
        )
        exposure_path = _exposure_path(artifacts, args.confirmation_exposure)
        exposure = verify_confirmation_exposure(config, exposure_path, require_open=True)
        _verify_exposure_chain(
            config,
            exposure,
            adoption_path=adoption_path,
            preflight_path=preflight_path,
            completion_path=completion_path,
            data_base=data_base,
        )
        lineage = _lineage_payload(
            adoption,
            exposure,
            verified_parent_core=verified_parent_core,
            adoption_receipt_file_sha256=adoption_file_sha,
        )
        assay_path = _assay_path(data_base, args.confirmation_assay_certificate)
        assay = _verify_confirmation_assay(
            config,
            assay_path,
            data_base=data_base,
            stage1a_base=args.stage1a_base,
            v1_data_base=args.v1_data_base,
            v1_base=args.v1_package_root,
            exposure=exposure,
            exposure_path=exposure_path,
            require_pass=False,
        )
        artifact_receipts.extend(
            [
                _file_receipt(
                    completion_path,
                    role="dry_run_completion",
                    producer="run-dry-run",
                ),
                _file_receipt(
                    exposure_path,
                    role="confirmation_exposure",
                    producer="prepare-confirmation",
                ),
                _file_receipt(
                    roots_path("confirmation", base=data_base),
                    role="confirmation_roots",
                    producer="prepare-confirmation",
                ),
                _file_receipt(
                    assay_path,
                    role="confirmation_assay_certificate",
                    producer="prepare-confirmation",
                ),
                _file_receipt(
                    data_paths(data_base)["data"] / "confirmation_assay_branches.jsonl",
                    role="confirmation_assay_branch_rows",
                    producer="prepare-confirmation",
                ),
                _file_receipt(
                    data_paths(data_base)["audits"] / "confirmation_assay_audit.json",
                    role="confirmation_assay_source_reconstruction_audit",
                    producer="score-confirmation",
                ),
            ]
        )
        if assay.get("status") == "FAIL":
            _assert_zero_confirmation_model_artifacts(
                data_base=data_base,
                artifacts=artifacts,
                explicit_rows=args.rows,
                explicit_logit=args.logit_db,
                explicit_logit_receipt=args.logit_receipt,
                explicit_belief=args.belief_cache,
                explicit_belief_receipt=args.belief_receipt,
                explicit_replay_receipts=args.replay_receipts,
            )
            root_audit = verify_root_bank(
                config,
                "confirmation",
                stage1a_base=args.stage1a_base,
                v1_data_base=args.v1_data_base,
                v1_base=args.v1_package_root,
                base=data_base,
                formal=True,
                confirmation_exposure=exposure_path,
                prior_v2_base=data_base,
            )
            artifact_receipts.append(
                _file_receipt(
                    root_audit["audit_path"],
                    role="confirmation_root_audit",
                    producer="prepare-confirmation",
                )
            )
            validity = _validity_payload(
                data_audit=root_audit,
                belief_audit=None,
                replay_audit=None,
                runtime=runtime,
                early_stop=True,
            )
            markdown = render_early_stop_report(
                config,
                preflight=preflight,
                confirmation_assay=assay,
                validity=validity,
                lineage=lineage,
                runtime_metadata=runtime,
                artifact_receipts=artifact_receipts,
            )
        else:
            data_audit = verify_data(
                config,
                "confirmation",
                stage1a_base=args.stage1a_base,
                v1_data_base=args.v1_data_base,
                v1_base=args.v1_package_root,
                base=data_base,
                formal=True,
                confirmation_exposure=exposure_path,
                confirmation_assay_certificate=assay_path,
                prior_v2_base=data_base,
                v33_source_root=args.v33_source_root,
            )
            histories = load_histories("confirmation", base=data_base)
            history_sha = file_sha256(histories_path("confirmation", base=data_base))
            history_receipt = _history_receipt_path(data_base, "confirmation")
            logit_db = _logit_path(artifacts, "confirmation", args.logit_db)
            logit_receipt_path = _logit_receipt_path(artifacts, "confirmation", args.logit_receipt)
            _verify_logit_cache(
                config,
                histories,
                split="confirmation",
                history_bank_sha256=history_sha,
                database=logit_db,
                receipt_path=logit_receipt_path,
                adoption_path=adoption_path,
                v1_base=args.v1_package_root,
                formal=True,
                history_receipt=history_receipt,
                confirmation_assay_certificate=assay_path,
            )
            belief_cache = _belief_path(artifacts, "confirmation", args.belief_cache)
            belief_receipt_path = _belief_receipt_path(
                artifacts, "confirmation", args.belief_receipt
            )
            belief_audit = verify_belief_cache(
                config,
                histories,
                cache_path=belief_cache,
                receipt_path=belief_receipt_path,
                history_bank_sha256=history_sha,
                logit_db=logit_db,
                adoption_receipt=adoption_path,
                history_receipt=history_receipt,
                confirmation_assay_certificate=assay_path,
                v1_base=args.v1_package_root,
            )
            belief_rows = read_belief_cache(belief_cache)
            rows_paths = (
                [Path(value).expanduser().resolve() for value in args.rows]
                if args.rows
                else [_default_replay_path(artifacts, "confirmation", 0, 1).resolve()]
            )
            receipt_paths = (
                [Path(value).expanduser().resolve() for value in args.replay_receipts]
                if args.replay_receipts
                else [path.with_name(path.name + ".receipt.json") for path in rows_paths]
            )
            rows, replay_audit, replay_receipts = _verify_replay_collection(
                config,
                histories,
                belief_rows,
                rows_paths=rows_paths,
                receipt_paths=receipt_paths,
                history_bank_sha256=history_sha,
                belief_cache_sha256=file_sha256(belief_cache),
                stage1a_base=args.stage1a_base,
                v1_base=args.v1_package_root,
            )
            validity = _validity_payload(
                data_audit=data_audit,
                belief_audit=belief_audit,
                replay_audit=replay_audit,
                runtime=runtime,
                early_stop=False,
            )
            artifact_receipts.extend(
                [
                    _file_receipt(
                        histories_path("confirmation", base=data_base),
                        role="confirmation_histories",
                        producer="prepare-confirmation",
                    ),
                    _file_receipt(
                        data_audit["audit_path"],
                        role="confirmation_data_audit",
                        producer="verify-data",
                    ),
                    _file_receipt(
                        logit_db,
                        role="confirmation_reader_logits",
                        producer="cache-reader-logits",
                    ),
                    _file_receipt(
                        logit_receipt_path,
                        role="confirmation_reader_logits_receipt",
                        producer="cache-reader-logits",
                    ),
                    _file_receipt(
                        belief_cache,
                        role="confirmation_beliefs",
                        producer="infer-beliefs",
                    ),
                    _file_receipt(
                        belief_receipt_path,
                        role="confirmation_belief_receipt",
                        producer="infer-beliefs",
                    ),
                ]
            )
            for index, (rows_path, receipt_path, receipt) in enumerate(
                zip(rows_paths, receipt_paths, replay_receipts, strict=True)
            ):
                artifact_receipts.extend(
                    [
                        {
                            **_file_receipt(
                                rows_path,
                                role=f"confirmation_replay_rows_shard_{index}",
                                producer="run-replay",
                            ),
                            "shard_index": receipt["shard_index"],
                            "shard_count": receipt["shard_count"],
                        },
                        _file_receipt(
                            receipt_path,
                            role=f"confirmation_replay_receipt_shard_{index}",
                            producer="run-replay",
                        ),
                    ]
                )
            markdown = render_confirmation_report(
                config,
                histories,
                rows,
                preflight=preflight,
                confirmation_assay=assay,
                validity=validity,
                lineage=lineage,
                runtime_metadata=runtime,
                artifact_receipts=artifact_receipts,
            )
    appendix = json.loads(markdown.rsplit("```json\n", 1)[1].split("\n```", 1)[0])
    state = appendix.get("state") if isinstance(appendix, Mapping) else None
    if not isinstance(state, Mapping) or not isinstance(state.get("final_run_state"), str):
        raise CliError("renderer output lacks a parseable canonical final state")
    _atomic_create_text(output, markdown)
    return {
        "status": "PASS",
        "final_run_state": state["final_run_state"],
        "output": str(output),
        "output_sha256": file_sha256(output),
        "renderer_only_markdown": True,
    }


class _SyntheticProvider:
    """Non-formal smoke provider that exposes exact beliefs through the reader API."""

    def predict(
        self,
        history: Mapping[str, Any],
        *,
        prefix: str,
        family: str = "adapted",
        evidence_mask: Sequence[bool] | None = None,
        event_order: Sequence[int] | None = None,
    ) -> ReaderPrediction:
        del prefix
        belief = (1.0, 0.0) if history["target"] == "green" else (0.0, 1.0)
        intervention = (
            "event_order"
            if event_order is not None
            else "direction_mask"
            if evidence_mask is not None
            else "none"
        )
        return ReaderPrediction(
            belief=belief,
            per_seed={seed: belief for seed in MODEL_SEEDS},
            family=family,
            intervention=intervention,
        )

    def last_win(self, history: Mapping[str, Any]) -> ReaderPrediction:
        belief = (1.0, 0.0) if history["target"] == "green" else (0.0, 1.0)
        return ReaderPrediction(
            belief=belief,
            per_seed={seed: belief for seed in MODEL_SEEDS},
            family="frozen_t7",
            intervention="last_factual_win",
        )


def command_smoke(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    stage1a_base = _path(
        args.stage1a_base,
        experiment_root().parent / "stage_01_active_goal_discovery_v1",
    )
    with tempfile.TemporaryDirectory(prefix="stage01b-v2-smoke-") as temporary:
        data_base = Path(temporary)
        generate_root_bank(
            config,
            "dry_run",
            stage1a_base=stage1a_base,
            v1_data_base=None,
            v1_base=args.v1_package_root,
            base=data_base,
            formal=False,
            roots_per_cell_override=1,
            factor_cells_override=factor_cells(config)[:1],
        )
        verify_root_bank(
            config,
            "dry_run",
            stage1a_base=stage1a_base,
            v1_data_base=None,
            v1_base=args.v1_package_root,
            base=data_base,
            formal=False,
        )
        materialize_histories(
            config,
            "dry_run",
            stage1a_base=stage1a_base,
            v1_base=args.v1_package_root,
            v33_source_root=args.v33_source_root,
            base=data_base,
            formal=False,
        )
        data_audit = verify_data(
            config,
            "dry_run",
            stage1a_base=stage1a_base,
            v1_data_base=None,
            v1_base=args.v1_package_root,
            base=data_base,
            formal=False,
            v33_source_root=args.v33_source_root,
        )
        histories = load_histories("dry_run", base=data_base)
        beliefs = infer_belief_rows(config, histories, _SyntheticProvider())
        rows = list(
            iter_registered_rows(
                config,
                histories,
                beliefs,
                v1_base=args.v1_package_root,
                stage1a_base=stage1a_base,
            )
        )
        replay_audit = verify_replay_rows(
            config,
            histories,
            beliefs,
            rows,
            v1_base=args.v1_package_root,
            stage1a_base=stage1a_base,
            recompute_planner=True,
        )
        if len(histories) != 4 or len(rows) != 4 * len(replay_arms(config)):
            raise CliError("smoke did not close one complete four-cell, nine-arm grid")
        return {
            "status": "PASS",
            "formal": False,
            "synthetic_reader": True,
            "data_audit": data_audit["status"],
            "replay_audit": replay_audit["status"],
            "histories": len(histories),
            "rows": len(rows),
            "formal_evidence": False,
        }


def _add_data_sources(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-base", help="writable v2 data root (defaults to this package)")
    parser.add_argument("--artifact-base", help="writable runtime-artifact root")
    parser.add_argument("--stage1a-base", required=True, help="Stage 1A package/source root")
    parser.add_argument(
        "--v33-source-root",
        help="relocatable V3.3 renderer source root used to verify exact history RGB",
    )
    parser.add_argument(
        "--v1-package-root",
        help="Stage 1B replay-v1 package root; adjacent checkout is the fallback",
    )
    parser.add_argument(
        "--v1-data-base",
        required=True,
        help="complete audited Stage 1B replay-v1 data/root-bank base",
    )


def _add_phase_receipts(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--adoption-receipt")
    parser.add_argument("--preflight-certificate")
    parser.add_argument("--dry-run-completion")
    parser.add_argument("--confirmation-exposure")
    parser.add_argument("--confirmation-assay-certificate")


def _add_cache_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--logit-db")
    parser.add_argument("--logit-receipt")
    parser.add_argument("--belief-cache")
    parser.add_argument("--belief-receipt")


def _add_model_paths(parser: argparse.ArgumentParser, *, include_encoder: bool) -> None:
    parser.add_argument("--adapted-checkpoint-dir")
    parser.add_argument("--checkpoint-map", help="optional JSON seed-to-checkpoint relocation map")
    if include_encoder:
        parser.add_argument("--v33-checkpoint-dir")
        parser.add_argument("--vjepa-source-root")
        parser.add_argument("--vjepa-checkpoint")
        parser.add_argument("--vjepa-factory", help="optional module:function loader adapter")
        parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-stage1b-prior-override",
        description="Frozen-reader prior-override replay orchestration",
    )
    parser.add_argument("--config", help="scientific config JSON; canonical config is the default")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate-config", help="validate the frozen scientific contract"
    )
    validate.set_defaults(handler=command_validate)

    bind = subparsers.add_parser("bind-reader", help="adopt the already-frozen replay-v1 reader")
    bind.add_argument("--data-base")
    bind.add_argument("--artifact-base")
    bind.add_argument("--v1-package-root")
    bind.add_argument("--v1-freeze-receipt")
    bind.add_argument("--v1-server-return")
    bind.add_argument("--adapted-checkpoint-dir")
    bind.add_argument("--checkpoint-map")
    bind.add_argument("--v33-checkpoint-dir")
    bind.add_argument("--adoption-receipt")
    bind.add_argument("--require-v1-core-evidence", action="store_true")
    bind.set_defaults(handler=command_bind_reader)

    preflight = subparsers.add_parser(
        "run-preflight", help="generate and score the 288-root model-free preflight"
    )
    _add_data_sources(preflight)
    preflight.add_argument("--adoption-receipt")
    preflight.add_argument("--preflight-certificate")
    preflight.add_argument("--dry-run-completion")
    preflight.add_argument("--confirmation-exposure")
    preflight.set_defaults(handler=command_run_preflight)

    dry = subparsers.add_parser(
        "run-dry-run", help="close the one-shot non-evidentiary end-to-end rehearsal"
    )
    _add_data_sources(dry)
    _add_phase_receipts(dry)
    _add_cache_paths(dry)
    _add_model_paths(dry, include_encoder=True)
    dry.add_argument("--replay-output")
    dry.add_argument("--replay-receipt")
    dry.set_defaults(handler=command_run_dry_run)

    confirmation = subparsers.add_parser(
        "prepare-confirmation",
        help="open confirmation once, run the model-free assay, then materialize histories only on PASS",
    )
    _add_data_sources(confirmation)
    _add_phase_receipts(confirmation)
    confirmation.set_defaults(handler=command_prepare_confirmation)

    verify = subparsers.add_parser("verify-data", help="re-audit one registered split")
    _add_data_sources(verify)
    _add_phase_receipts(verify)
    verify.add_argument("--split", choices=SPLITS, required=True)
    verify.set_defaults(handler=command_verify_data)

    cache = subparsers.add_parser(
        "cache-reader-logits", help="create or verify the frozen V-JEPA/T7 SQLite cache"
    )
    _add_data_sources(cache)
    _add_phase_receipts(cache)
    cache.add_argument("--split", choices=("dry_run", "confirmation"), required=True)
    cache.add_argument("--logit-db")
    cache.add_argument("--logit-receipt")
    _add_model_paths(cache, include_encoder=True)
    cache.set_defaults(handler=command_cache_logits)

    beliefs = subparsers.add_parser(
        "infer-beliefs", help="create or verify the fixed-denominator belief cache"
    )
    _add_data_sources(beliefs)
    _add_phase_receipts(beliefs)
    _add_cache_paths(beliefs)
    beliefs.add_argument("--split", choices=("dry_run", "confirmation"), required=True)
    _add_model_paths(beliefs, include_encoder=False)
    beliefs.set_defaults(handler=command_infer_beliefs)

    replay = subparsers.add_parser(
        "run-replay", help="create or verify one CPU symbolic replay shard"
    )
    _add_data_sources(replay)
    _add_phase_receipts(replay)
    _add_cache_paths(replay)
    replay.add_argument("--split", choices=("dry_run", "confirmation"), required=True)
    replay.add_argument("--shard-index", type=int, default=0)
    replay.add_argument("--shard-count", type=int, default=1)
    replay.add_argument("--output")
    replay.add_argument("--replay-receipt")
    replay.set_defaults(handler=command_run_replay)

    score = subparsers.add_parser(
        "score-confirmation",
        help="verify the complete chain and render the sole server-return Markdown",
    )
    _add_data_sources(score)
    _add_phase_receipts(score)
    _add_cache_paths(score)
    score.add_argument("--rows", action="append", help="replay row shard; repeat in any order")
    score.add_argument(
        "--replay-receipt",
        dest="replay_receipts",
        action="append",
        help="receipt paired with each --rows path",
    )
    score.add_argument("--runtime-metadata", required=True)
    score.add_argument(
        "--v1-server-return",
        help="original v1 server-return Markdown; required to reverify the parent core live gate",
    )
    score.add_argument("--output")
    score.set_defaults(handler=command_score)

    smoke = subparsers.add_parser("smoke", help="run a tiny non-formal synthetic-reader closure")
    smoke.add_argument("--stage1a-base")
    smoke.add_argument("--v1-package-root")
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
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        # CLI boundary only: the command fails and is never recategorised as a
        # model output or scientific result.
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
