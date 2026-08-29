"""Small command-line surface for audit, split execution and scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .binding import jepa_source_implementation_sha256, validate_stage4b_binding
from .capsule import build_capsule, write_capsule
from .config import DEFAULT_CONFIG_PATH, load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    read_jsonl,
    require_sha256,
    write_new_json,
    write_new_jsonl,
)
from .decision_execution import (
    DecisionJournal,
    build_decision_execution_receipt,
    validate_decision_execution_receipt,
)
from .design import schedule_manifest
from .execution_audit import execution_is_scientifically_valid, validate_execution_audit
from .experiment import (
    run_bridge_acquisitions,
    run_bridge_decisions,
    run_formal_acquisitions,
    run_formal_decisions,
)
from .history import audit_history_templates
from .population import audit_population, formal_registry
from .reader_execution import (
    build_reader_execution_receipt,
    validate_reader_execution_receipt,
)
from .runtime import (
    FrozenPngEncoder,
    build_bridges,
    build_readers,
    build_token_counter,
    load_runtime,
    validate_reader_source,
    validated_checkpoint_binding_identities,
)
from .scoring import (
    invalid_score,
    score_bridge_census,
    score_formal_panel,
    validate_bridge_acquisitions,
    validate_bridge_decisions,
    validate_formal_acquisitions,
    validate_formal_decisions,
)


def _emit(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


def _require_distinct_destinations(*values: str) -> tuple[Path, ...]:
    destinations = tuple(Path(value).expanduser().resolve(strict=False) for value in values)
    if len(set(destinations)) != len(destinations):
        raise ContractError("artifact output paths must be distinct")
    return destinations


def _audit(deep: bool) -> dict[str, Any]:
    assignments = formal_registry()
    manifest = schedule_manifest(assignments)
    return {
        "schema": "switchdoor-stage5-design-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "history": audit_history_templates(),
        "population": audit_population(replay_all_causal_cubes=deep),
        "schedule": {
            "block_count": manifest["block_count"],
            "decision_row_count": manifest["decision_row_count"],
            "schedule_sha256": manifest["schedule_sha256"],
        },
        "deep_causal_cube_replay": deep,
        "status": "STAGE5_DESIGN_AUDIT_PASSED",
    }


def _runtime_digest(runtime: Mapping[str, Any], *keys: str) -> str:
    value: Any = runtime
    for key in keys:
        if not isinstance(value, Mapping):
            raise ContractError("runtime receipt structure changed")
        value = value.get(key)
    if not isinstance(value, Mapping):
        raise ContractError("runtime receipt entry is missing")
    return require_sha256(value.get("sha256"), label="runtime source receipt")


def _execution_state_root(runtime: Mapping[str, Any]) -> Path:
    value = runtime.get("execution_state_root")
    if not isinstance(value, str) or not value:
        raise ContractError("runtime.execution_state_root is required")
    root = Path(value)
    if not root.is_absolute():
        raise ContractError("runtime.execution_state_root must be a server-chosen absolute path")
    return root


def _reader_journal_root(runtime: Mapping[str, Any]) -> Path:
    return _execution_state_root(runtime) / ".switchdoor-stage5-reader-query-journal-v1"


def _decision_journal_root(runtime: Mapping[str, Any]) -> Path:
    return _execution_state_root(runtime) / ".switchdoor-stage5-decision-journal-v1"


def _stage5_source_sha256() -> str:
    module_root = Path(__file__).resolve().parent
    files = {
        f"switchdoor_stage5/{path.name}": file_sha256(path)
        for path in sorted(module_root.glob("*.py"))
    }
    files["config/experiment.json"] = file_sha256(DEFAULT_CONFIG_PATH)
    return canonical_sha256(files)


def _source_receipts(
    *,
    runtime: Mapping[str, Any],
    runtime_path: str,
    reader_source: Mapping[str, Any],
    checkpoint_bindings: Mapping[str, str],
    execution_audit_sha256: str,
    bridge_acquisitions_path: str,
    bridge_reader_execution_sha256: str,
    bridge_decisions_path: str,
    bridge_decision_execution_sha256: str,
    bridge_decision_replay: list[dict[str, Any]],
    bridge_census: Mapping[str, Any],
    formal_acquisitions_path: str,
    formal_reader_execution_sha256: str,
    formal_decisions_path: str,
    formal_decision_execution_sha256: str,
    formal_decision_replay: list[dict[str, Any]],
) -> dict[str, str]:
    adapters = reader_source.get("adapters")
    if not isinstance(adapters, Mapping):
        raise ContractError("validated Reader source lacks adapter identities")
    adapter_set = {
        str(seed): value["tree_sha256"]
        for seed, value in adapters.items()
        if isinstance(value, Mapping)
    }
    if set(adapter_set) != {"0", "1", "2"}:
        raise ContractError("validated Reader adapter roster changed")
    bridge_census_sha = hashlib.sha256(canonical_json_bytes(bridge_census) + b"\n").hexdigest()

    def rows_sha256(rows: list[dict[str, Any]]) -> str:
        return hashlib.sha256(
            b"".join(canonical_json_bytes(row) + b"\n" for row in rows)
        ).hexdigest()

    return {
        "stage5_source": _stage5_source_sha256(),
        "runtime_config": file_sha256(runtime_path),
        "protocol_c_freeze": _runtime_digest(runtime, "protocol_c_freeze"),
        "protocol_c_score": _runtime_digest(runtime, "protocol_c_score"),
        "protocol_c_confirmation_receipt": _runtime_digest(
            runtime, "protocol_c_confirmation_receipt"
        ),
        "qwen_base_model_identity": canonical_sha256(
            {"identity": reader_source["base_model_identity"]}
        ),
        "reader_prompt": require_sha256(
            reader_source["reader_prompt_sha256"], label="Reader prompt source receipt"
        ),
        "reader_adapter_set": canonical_sha256(adapter_set),
        "stage4b_confirmation_freeze": _runtime_digest(runtime, "stage4b", "confirmation_freeze"),
        "stage4b_confirmation_capsule": _runtime_digest(runtime, "stage4b", "confirmation_capsule"),
        "stage4b_selection_lock": _runtime_digest(runtime, "stage4b", "selection_lock"),
        "stage4b_vjepa_identity": _runtime_digest(runtime, "stage4b", "vjepa_identity_receipt"),
        "stage4b_checkpoint_binding_set": canonical_sha256(
            dict(sorted(checkpoint_bindings.items()))
        ),
        "stage4_stage4b_implementation": jepa_source_implementation_sha256(),
        "execution_audit": execution_audit_sha256,
        "bridge_acquisitions": file_sha256(bridge_acquisitions_path),
        "bridge_reader_execution": bridge_reader_execution_sha256,
        "bridge_decisions": file_sha256(bridge_decisions_path),
        "bridge_decision_execution": bridge_decision_execution_sha256,
        "bridge_decision_replay": rows_sha256(bridge_decision_replay),
        "bridge_census": bridge_census_sha,
        "formal_acquisitions": file_sha256(formal_acquisitions_path),
        "formal_reader_execution": formal_reader_execution_sha256,
        "formal_decisions": file_sha256(formal_decisions_path),
        "formal_decision_execution": formal_decision_execution_sha256,
        "formal_decision_replay": rows_sha256(formal_decision_replay),
    }


def _write_final_outputs(
    *,
    score_path: str,
    capsule_path: str,
    score: Mapping[str, Any],
    capsule: Mapping[str, Any],
    bridge_path: str | None = None,
    bridge_census: Mapping[str, Any] | None = None,
) -> None:
    values = [score_path, capsule_path]
    if bridge_path is not None:
        values.append(bridge_path)
    destinations = _require_distinct_destinations(*values)
    if any(path.exists() for path in destinations):
        raise ContractError("refusing to partially overwrite final artifacts")
    if bridge_path is not None and bridge_census is not None:
        write_new_json(bridge_path, bridge_census)
    write_new_json(score_path, score)
    write_capsule(capsule_path, capsule)


def _run_reader_panel(
    *,
    runtime: Mapping[str, Any],
    panel: str,
    output: str,
    receipt_output: str,
) -> int:
    destinations = _require_distinct_destinations(output, receipt_output)
    if any(path.exists() for path in destinations):
        raise ContractError("refusing to partially overwrite Reader panel artifacts")
    query_journal = _reader_journal_root(runtime)
    readers = build_readers(runtime, panel=panel, query_journal=query_journal)
    try:
        if panel == "formal":
            rows = run_formal_acquisitions(
                assignments=formal_registry(),
                readers=readers,
                token_counter=build_token_counter(runtime),
            )
        elif panel == "bridge":
            rows = run_bridge_acquisitions(
                readers=readers,
                token_counter=build_token_counter(runtime),
            )
        else:
            raise ContractError("unknown Reader panel")
        receipt = build_reader_execution_receipt(panel=panel, rows=rows, readers=readers)
    finally:
        for reader in readers.values():
            reader.close()
    write_new_jsonl(output, rows)
    write_new_json(receipt_output, receipt)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit-design")
    audit.add_argument("--deep", action="store_true")
    manifest = sub.add_parser("write-schedule")
    manifest.add_argument("--output", required=True)
    binding = sub.add_parser("validate-binding")
    binding.add_argument("--runtime", required=True)
    run_reader = sub.add_parser("run-acquisitions")
    run_reader.add_argument("--runtime", required=True)
    run_reader.add_argument("--output", required=True)
    run_reader.add_argument("--execution-receipt-output", required=True)
    run_jepa = sub.add_parser("run-decisions")
    run_jepa.add_argument("--runtime", required=True)
    run_jepa.add_argument("--acquisitions", required=True)
    run_jepa.add_argument("--reader-execution", required=True)
    run_jepa.add_argument("--output", required=True)
    run_jepa.add_argument("--execution-receipt-output", required=True)
    run_bridge_reader = sub.add_parser("run-bridge-acquisitions")
    run_bridge_reader.add_argument("--runtime", required=True)
    run_bridge_reader.add_argument("--output", required=True)
    run_bridge_reader.add_argument("--execution-receipt-output", required=True)
    run_bridge_jepa = sub.add_parser("run-bridge-decisions")
    run_bridge_jepa.add_argument("--runtime", required=True)
    run_bridge_jepa.add_argument("--acquisitions", required=True)
    run_bridge_jepa.add_argument("--reader-execution", required=True)
    run_bridge_jepa.add_argument("--output", required=True)
    run_bridge_jepa.add_argument("--execution-receipt-output", required=True)
    score = sub.add_parser("score")
    score.add_argument("--runtime", required=True)
    score.add_argument("--execution-audit", required=True)
    score.add_argument("--bridge-acquisitions", required=True)
    score.add_argument("--bridge-reader-execution", required=True)
    score.add_argument("--bridge-decisions", required=True)
    score.add_argument("--bridge-decision-execution", required=True)
    score.add_argument("--bridge-score-output", required=True)
    score.add_argument("--acquisitions", required=True)
    score.add_argument("--reader-execution", required=True)
    score.add_argument("--decisions", required=True)
    score.add_argument("--decision-execution", required=True)
    score.add_argument("--score-output", required=True)
    score.add_argument("--capsule-output", required=True)
    args = parser.parse_args(argv)

    if args.command == "audit-design":
        _emit(_audit(bool(args.deep)))
    elif args.command == "write-schedule":
        value = schedule_manifest(formal_registry())
        write_new_json(args.output, value)
        _emit({"status": "SCHEDULE_WRITTEN", "output": str(Path(args.output))})
    elif args.command == "validate-binding":
        runtime = load_runtime(args.runtime)
        _execution_state_root(runtime)
        reader = validate_reader_source(runtime)
        jepa = validate_stage4b_binding(runtime)
        _emit(
            {
                "status": "STAGE5_RUNTIME_BINDING_VALID",
                "reader_protocol_c_binding_id": reader["protocol_c_binding_id"],
                "jepa_stack_count": len(jepa),
                "paths_are_runtime_records_not_scientific_conditions": True,
            }
        )
    elif args.command == "run-acquisitions":
        runtime = load_runtime(args.runtime)
        row_count = _run_reader_panel(
            runtime=runtime,
            panel="formal",
            output=args.output,
            receipt_output=args.execution_receipt_output,
        )
        _emit({"status": "FORMAL_ACQUISITIONS_COMPLETE", "rows": row_count})
    elif args.command == "run-decisions":
        destinations = _require_distinct_destinations(args.output, args.execution_receipt_output)
        if any(path.exists() for path in destinations):
            raise ContractError("refusing to partially overwrite JEPA decision artifacts")
        runtime = load_runtime(args.runtime)
        reader_source = validate_reader_source(runtime)
        acquisitions = read_jsonl(args.acquisitions)
        validate_reader_execution_receipt(
            args.reader_execution,
            panel="formal",
            acquisitions_path=args.acquisitions,
            reader_source=reader_source,
            journal_root=_reader_journal_root(runtime),
        )
        validate_formal_acquisitions(
            acquisitions,
            formal_registry(),
            build_token_counter(runtime),
        )
        bridges, identities = build_bridges(runtime)
        journal = DecisionJournal(panel="formal", root=_decision_journal_root(runtime))
        with FrozenPngEncoder(runtime) as encoder:
            rows = run_formal_decisions(
                assignments=formal_registry(),
                acquisitions=acquisitions,
                bridges=bridges,
                encode_png=encoder,
                checkpoint_binding_sha256=identities,
                decision_journal=journal,
            )
        receipt = build_decision_execution_receipt(panel="formal", rows=rows, journal=journal)
        write_new_jsonl(args.output, rows)
        write_new_json(args.execution_receipt_output, receipt)
        _emit({"status": "FORMAL_DECISIONS_COMPLETE", "rows": len(rows)})
    elif args.command == "run-bridge-acquisitions":
        runtime = load_runtime(args.runtime)
        row_count = _run_reader_panel(
            runtime=runtime,
            panel="bridge",
            output=args.output,
            receipt_output=args.execution_receipt_output,
        )
        _emit({"status": "BRIDGE_ACQUISITIONS_COMPLETE", "rows": row_count})
    elif args.command == "run-bridge-decisions":
        destinations = _require_distinct_destinations(args.output, args.execution_receipt_output)
        if any(path.exists() for path in destinations):
            raise ContractError("refusing to partially overwrite JEPA decision artifacts")
        runtime = load_runtime(args.runtime)
        reader_source = validate_reader_source(runtime)
        acquisitions = read_jsonl(args.acquisitions)
        validate_reader_execution_receipt(
            args.reader_execution,
            panel="bridge",
            acquisitions_path=args.acquisitions,
            reader_source=reader_source,
            journal_root=_reader_journal_root(runtime),
        )
        validate_bridge_acquisitions(acquisitions, build_token_counter(runtime))
        bridges, identities = build_bridges(runtime)
        journal = DecisionJournal(panel="bridge", root=_decision_journal_root(runtime))
        with FrozenPngEncoder(runtime) as encoder:
            rows = run_bridge_decisions(
                acquisitions=acquisitions,
                bridges=bridges,
                encode_png=encoder,
                checkpoint_binding_sha256=identities,
                decision_journal=journal,
            )
        receipt = build_decision_execution_receipt(panel="bridge", rows=rows, journal=journal)
        write_new_jsonl(args.output, rows)
        write_new_json(args.execution_receipt_output, receipt)
        _emit({"status": "BRIDGE_DECISIONS_COMPLETE", "rows": len(rows)})
    elif args.command == "score":
        runtime = load_runtime(args.runtime)
        try:
            _execution_state_root(runtime)
            reader_source = validate_reader_source(runtime)
            token_counter = build_token_counter(runtime)
        except ContractError:
            result = invalid_score("runtime_source_binding_contract_failed")
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        try:
            execution_incident_counts, execution_audit_sha256 = validate_execution_audit(
                args.execution_audit
            )
        except ContractError:
            result = invalid_score("execution_audit_contract_failed")
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        if not execution_is_scientifically_valid(execution_incident_counts):
            result = invalid_score(
                "execution_audit_contract_failed",
                execution_incident_counts=execution_incident_counts,
            )
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        try:
            bridge_reader_execution_sha256 = validate_reader_execution_receipt(
                args.bridge_reader_execution,
                panel="bridge",
                acquisitions_path=args.bridge_acquisitions,
                reader_source=reader_source,
                journal_root=_reader_journal_root(runtime),
            )
            bridge_acquisitions = read_jsonl(args.bridge_acquisitions)
            validate_bridge_acquisitions(bridge_acquisitions, token_counter)
            bridge_decision_execution_sha256 = validate_decision_execution_receipt(
                args.bridge_decision_execution,
                panel="bridge",
                decisions_path=args.bridge_decisions,
                journal_root=_decision_journal_root(runtime),
            )
            bridge_decisions = read_jsonl(args.bridge_decisions)
        except ContractError:
            result = invalid_score(
                "bridge_census_contract_failed",
                execution_incident_counts=execution_incident_counts,
            )
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        try:
            formal_reader_execution_sha256 = validate_reader_execution_receipt(
                args.reader_execution,
                panel="formal",
                acquisitions_path=args.acquisitions,
                reader_source=reader_source,
                journal_root=_reader_journal_root(runtime),
            )
            formal_acquisitions = read_jsonl(args.acquisitions)
            validate_formal_acquisitions(
                formal_acquisitions,
                formal_registry(),
                token_counter,
            )
            formal_decision_execution_sha256 = validate_decision_execution_receipt(
                args.decision_execution,
                panel="formal",
                decisions_path=args.decisions,
                journal_root=_decision_journal_root(runtime),
            )
            formal_decisions = read_jsonl(args.decisions)
        except ContractError:
            result = invalid_score(
                "formal_raw_contract_failed",
                execution_incident_counts=execution_incident_counts,
            )
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        try:
            identities = validated_checkpoint_binding_identities(runtime)
        except ContractError:
            result = invalid_score(
                "runtime_source_binding_contract_failed",
                execution_incident_counts=execution_incident_counts,
            )
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        try:
            validate_bridge_decisions(
                bridge_acquisitions,
                bridge_decisions,
                checkpoint_binding_sha256=identities,
                token_counter=token_counter,
            )
        except ContractError:
            result = invalid_score(
                "bridge_census_contract_failed",
                execution_incident_counts=execution_incident_counts,
            )
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        try:
            validate_formal_decisions(
                formal_acquisitions,
                formal_decisions,
                formal_registry(),
                checkpoint_binding_sha256=identities,
                token_counter=token_counter,
            )
        except ContractError:
            result = invalid_score(
                "formal_raw_contract_failed",
                execution_incident_counts=execution_incident_counts,
            )
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        try:
            bridges, replay_identities = build_bridges(runtime)
            if replay_identities != identities:
                raise ContractError("loaded JEPA stacks differ from validated source bindings")
            encoder = FrozenPngEncoder(runtime)
        except ContractError:
            result = invalid_score(
                "runtime_source_binding_contract_failed",
                execution_incident_counts=execution_incident_counts,
            )
            capsule = build_capsule(result)
            _write_final_outputs(
                score_path=args.score_output,
                capsule_path=args.capsule_output,
                score=result,
                capsule=capsule,
            )
            _emit(capsule)
            return 0
        with encoder:
            try:
                bridge_replay = run_bridge_decisions(
                    acquisitions=bridge_acquisitions,
                    bridges=bridges,
                    encode_png=encoder,
                    checkpoint_binding_sha256=identities,
                )
                bridge_census = score_bridge_census(
                    bridge_acquisitions,
                    bridge_decisions,
                    bridge_replay,
                    checkpoint_binding_sha256=identities,
                    token_counter=token_counter,
                )
            except ContractError:
                result = invalid_score(
                    "bridge_census_contract_failed",
                    execution_incident_counts=execution_incident_counts,
                )
                capsule = build_capsule(result)
                _write_final_outputs(
                    score_path=args.score_output,
                    capsule_path=args.capsule_output,
                    score=result,
                    capsule=capsule,
                )
                _emit(capsule)
                return 0
            try:
                formal_replay = run_formal_decisions(
                    assignments=formal_registry(),
                    acquisitions=formal_acquisitions,
                    bridges=bridges,
                    encode_png=encoder,
                    checkpoint_binding_sha256=identities,
                )
                result = score_formal_panel(
                    formal_acquisitions,
                    formal_decisions,
                    formal_replay,
                    formal_registry(),
                    checkpoint_binding_sha256=identities,
                    execution_incident_counts=execution_incident_counts,
                    token_counter=token_counter,
                )
            except ContractError:
                result = invalid_score(
                    "formal_raw_contract_failed",
                    execution_incident_counts=execution_incident_counts,
                )
                capsule = build_capsule(result, bridge_census=bridge_census)
                _write_final_outputs(
                    score_path=args.score_output,
                    capsule_path=args.capsule_output,
                    score=result,
                    capsule=capsule,
                    bridge_path=args.bridge_score_output,
                    bridge_census=bridge_census,
                )
                _emit(capsule)
                return 0
        receipts = _source_receipts(
            runtime=runtime,
            runtime_path=args.runtime,
            reader_source=reader_source,
            checkpoint_bindings=identities,
            execution_audit_sha256=execution_audit_sha256,
            bridge_acquisitions_path=args.bridge_acquisitions,
            bridge_reader_execution_sha256=bridge_reader_execution_sha256,
            bridge_decisions_path=args.bridge_decisions,
            bridge_decision_execution_sha256=bridge_decision_execution_sha256,
            bridge_decision_replay=bridge_replay,
            bridge_census=bridge_census,
            formal_acquisitions_path=args.acquisitions,
            formal_reader_execution_sha256=formal_reader_execution_sha256,
            formal_decisions_path=args.decisions,
            formal_decision_execution_sha256=formal_decision_execution_sha256,
            formal_decision_replay=formal_replay,
        )
        capsule = build_capsule(
            result,
            source_receipt_sha256=receipts,
            bridge_census=bridge_census,
        )
        _write_final_outputs(
            score_path=args.score_output,
            capsule_path=args.capsule_output,
            score=result,
            capsule=capsule,
            bridge_path=args.bridge_score_output,
            bridge_census=bridge_census,
        )
        _emit(capsule)
    return 0


__all__ = ["main"]
