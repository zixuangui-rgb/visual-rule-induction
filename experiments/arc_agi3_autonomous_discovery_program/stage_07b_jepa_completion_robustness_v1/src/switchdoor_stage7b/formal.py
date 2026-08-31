"""Single atomic producer for formal replay, score, diagnostic, and capsule."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .capsule import build_result_capsule, validate_capsule
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    write_bytes_new,
    write_json_new,
)
from .diagnostic import incomplete_diagnostic_summary, validate_diagnostic_summary
from .diagnostic_runner import run_private_diagnostic_core
from .formal_receipt import build_formal_run_receipt, validate_formal_run_receipt
from .locking import validate_model_roster_lock
from .replay import build_execution_audit, load_materialized_model_pool
from .runtime_materialization import (
    materialize_runtime_subprocess,
    validate_runtime_materialization,
)
from .scoring import score_confirmation, validate_score
from .source_identity import validate_core_source_manifest


@dataclass(frozen=True)
class CoreExecutionResult:
    """In-memory output of strict replay; never deserialized from server JSON."""

    episodes: tuple[dict[str, Any], ...]
    audit: dict[str, Any]


@dataclass(frozen=True)
class FormalRunResult:
    output_dir: Path
    score: dict[str, Any]
    capsule: dict[str, Any]
    receipt: dict[str, Any]


def preflight_formal_output_dir(output_dir: str | Path) -> Path:
    target = Path(output_dir).resolve()
    if target.exists():
        raise ContractError("formal output directory already exists")
    if not target.parent.is_dir():
        raise InfrastructureError("formal output parent directory does not exist")
    return target


def _write_jsonl_new(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    write_bytes_new(path, b"".join(canonical_json_bytes(dict(row)) + b"\n" for row in rows))


def run_formal_evaluation(
    *,
    raw_traces: Sequence[Mapping[str, Any]],
    first_final_claims: Mapping[str, Any],
    finalization_receipts: Sequence[Mapping[str, Any]],
    claim_ledger_snapshot: Mapping[str, Any],
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_roster_lock: Mapping[str, Any],
    upstream_binding: Mapping[str, Any],
    new_training_receipts: Sequence[Mapping[str, Any]],
    stage7_scientific_config: Mapping[str, Any],
    stage7_checkpoint_registry: Mapping[str, Any],
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_formal_score: Mapping[str, Any],
    stage7_result_capsule: Mapping[str, Any],
    stage7_execution_source_receipt: Mapping[str, Any],
    stage7_historical_union: Mapping[str, Any],
    stage7_confirmation_manifest: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
    core_source_manifest: Mapping[str, Any],
    runtime_adapter_spec: str,
    runtime_config: str | Path,
    incidents_and_deviations: Mapping[str, Any],
    output_dir: str | Path,
) -> FormalRunResult:
    """Publish no normal artifact unless the complete trusted-core chain succeeds."""

    target = preflight_formal_output_dir(output_dir)
    parent = target.parent
    source = validate_core_source_manifest(core_source_manifest)
    lock = validate_model_roster_lock(model_roster_lock)
    if (
        lock["source_revision"] != source["source_revision"]
        or lock["core_source_manifest_sha256"] != source["core_source_manifest_sha256"]
    ):
        raise ContractError("formal model lock does not bind the supplied core source manifest")
    try:
        temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=parent)).resolve()
    except OSError as exc:
        raise InfrastructureError("formal temporary directory could not be created") from exc
    published = False
    try:
        bundle_root = temporary / "_runtime_bundle"
        bundle_root.mkdir()
        materialization = materialize_runtime_subprocess(
            spec=runtime_adapter_spec,
            runtime_config=runtime_config,
            output_dir=bundle_root,
        )
        # The adapter child may read arbitrary server code, but it cannot mutate
        # the source identity accepted by the fresh parent core.
        validate_core_source_manifest(source)
        pool = load_materialized_model_pool(
            materialization=materialization,
            bundle_root=bundle_root,
            model_roster_lock=lock,
        )
        episodes, audit = build_execution_audit(
            raw_traces=raw_traces,
            first_final_claims=first_final_claims,
            finalization_receipts=finalization_receipts,
            claim_ledger_snapshot=claim_ledger_snapshot,
            roster=roster,
            root_manifest=root_manifest,
            exclusion_union=exclusion_union,
            model_roster_lock=lock,
            upstream_binding=upstream_binding,
            new_training_receipts=new_training_receipts,
            stage7_scientific_config=stage7_scientific_config,
            stage7_checkpoint_registry=stage7_checkpoint_registry,
            stage7_scientific_freeze=stage7_scientific_freeze,
            stage7_formal_score=stage7_formal_score,
            stage7_result_capsule=stage7_result_capsule,
            stage7_execution_source_receipt=stage7_execution_source_receipt,
            stage7_historical_union=stage7_historical_union,
            stage7_confirmation_manifest=stage7_confirmation_manifest,
            stage7_selection_lock=stage7_selection_lock,
            runtime=None,
            incidents_and_deviations=incidents_and_deviations,
            _preloaded_pool=pool,
        )
        execution = CoreExecutionResult(tuple(episodes), audit)
        score = validate_score(
            score_confirmation(
                roster=roster,
                episodes=execution.episodes,
                execution_audit=execution.audit,
            )
        )
        diagnostic_rows: list[dict[str, Any]] | None
        diagnostic_receipt: dict[str, Any] | None
        try:
            diagnostic = run_private_diagnostic_core(
                formal_score=score,
                raw_traces=raw_traces,
                roster=roster,
                root_manifest=root_manifest,
                model_roster_lock=lock,
                runtime=None,
                _preloaded_pool=pool,
            )
        except InfrastructureError:
            diagnostic_rows = None
            diagnostic_receipt = None
            diagnostic_summary = incomplete_diagnostic_summary(
                formal_score_sha256=score["score_sha256"],
                raw_trace_set_sha256=score["raw_trace_set_sha256"],
                reason_code="DIAGNOSTIC_INFRASTRUCTURE_FAILURE",
            )
        else:
            diagnostic_rows = diagnostic.rows
            diagnostic_receipt = diagnostic.receipt
            diagnostic_summary = diagnostic.summary
        diagnostic_summary = validate_diagnostic_summary(diagnostic_summary)
        receipt = validate_formal_run_receipt(
            build_formal_run_receipt(
                core_source_manifest_sha256=source["core_source_manifest_sha256"],
                runtime_materialization_sha256=materialization["runtime_materialization_sha256"],
                execution_audit_sha256=audit["execution_audit_sha256"],
                formal_score_sha256=score["score_sha256"],
                diagnostic_summary_sha256=diagnostic_summary["diagnostic_summary_sha256"],
                diagnostic_status=diagnostic_summary["diagnostic_status"],
            )
        )
        capsule = validate_capsule(
            build_result_capsule(
                score=score,
                diagnostic_summary=diagnostic_summary,
                formal_run_receipt=receipt,
            )
        )
        _write_jsonl_new(temporary / "replayed_episodes.jsonl", execution.episodes)
        write_json_new(temporary / "execution_audit.json", audit)
        write_json_new(temporary / "formal_score.json", score)
        write_json_new(temporary / "diagnostic_summary.json", diagnostic_summary)
        if diagnostic_rows is not None and diagnostic_receipt is not None:
            _write_jsonl_new(temporary / "diagnostic_rows.jsonl", diagnostic_rows)
            write_json_new(temporary / "diagnostic_runner_receipt.json", diagnostic_receipt)
        write_json_new(temporary / "core_source_manifest.json", source)
        write_json_new(temporary / "formal_run_receipt.json", receipt)
        write_json_new(temporary / "result_capsule.json", capsule)
        validate_runtime_materialization(materialization, bundle_root)
        shutil.rmtree(bundle_root)
        validate_core_source_manifest(source)
        validate_model_roster_lock(lock)
        os.replace(temporary, target)
        published = True
        return FormalRunResult(target, score, capsule, receipt)
    except OSError as exc:
        raise InfrastructureError("formal output package could not be published") from exc
    finally:
        if not published and temporary.exists():
            with suppress(OSError):
                shutil.rmtree(temporary)


__all__ = [
    "CoreExecutionResult",
    "FormalRunResult",
    "preflight_formal_output_dir",
    "run_formal_evaluation",
]
