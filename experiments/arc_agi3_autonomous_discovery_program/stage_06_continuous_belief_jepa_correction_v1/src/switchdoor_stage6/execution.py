"""Durable block-first formal execution and fixed-denominator collection."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from switchdoor_stage5.config import load_config as load_stage5_config
from switchdoor_stage5.config import scientific_config_sha256 as stage5_config_sha256

from .binding import reader_binding_identity, validate_freeze, validate_upstream
from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    read_json,
    reject_outputs_within_directory,
    require_exact_fields,
    require_sha256,
    write_bytes_new,
    write_json_new,
)
from .design import ARMS, FormalBlock, build_formal_schedule, expected_trajectory_keys
from .experiment import annotate_primary_divergence, run_trajectory, validate_trajectory_shape
from .journals import DecisionJournal
from .runtime import (
    FrozenPngEncoder,
    audit_reader_evidence_window_token_budget,
    build_primary_bridges,
    build_primary_readers,
    build_token_counter,
    load_runtime,
)


def _leaf_path(root: Path, block: FormalBlock, arm: str) -> Path:
    identity = canonical_sha256({"block_id": block.block_id, "arm": arm})
    return root / "trajectory-leaves" / f"{identity}.json"


def _marker(freeze: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": "switchdoor-stage6-state-marker-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_binding_id": freeze["scientific_binding_id"],
    }


def _ensure_state_marker(root: Path, freeze: Mapping[str, Any]) -> None:
    path = root / "state-marker.json"
    expected = _marker(freeze)
    if path.exists():
        if read_json(path) != expected:
            raise ContractError("state_root belongs to another Stage 6 freeze")
    else:
        write_json_new(path, expected)


def _load_complete_block(root: Path, block: FormalBlock) -> list[dict[str, Any]] | None:
    paths = [_leaf_path(root, block, arm) for arm in ARMS]
    existing = [path.exists() for path in paths]
    if not any(existing):
        return None
    if not all(existing):
        # A crash while publishing leaves is safe: rerun from immutable Reader
        # and decision journals, then compare/publish the missing leaves.
        return None
    rows = [validate_trajectory_shape(read_json(path)) for path in paths]
    if {row["arm"] for row in rows} != set(ARMS):
        raise ContractError("complete block leaves do not contain all four arms")
    return rows


def _publish_block(root: Path, block: FormalBlock, rows: list[dict[str, Any]]) -> None:
    annotate_primary_divergence(rows)
    for row in rows:
        validate_trajectory_shape(row)
        path = _leaf_path(root, block, str(row["arm"]))
        if path.exists():
            if canonical_json_bytes(read_json(path)) != canonical_json_bytes(row):
                raise ContractError("replayed trajectory differs from its immutable leaf")
        else:
            write_json_new(path, row)


def _collect_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in build_formal_schedule():
        block_rows = _load_complete_block(root, block)
        if block_rows is None:
            raise ContractError("formal execution is missing one or more trajectory leaves")
        rows.extend(block_rows)
    observed = {(row["root_id"], row["mapping"], row["lineage_id"], row["arm"]) for row in rows}
    if observed != expected_trajectory_keys() or len(rows) != 1536:
        raise ContractError("formal trajectory denominator is incomplete or duplicated")
    expected_files = {
        _leaf_path(root, block, arm) for block in build_formal_schedule() for arm in ARMS
    }
    actual_files = {path for path in (root / "trajectory-leaves").rglob("*") if path.is_file()}
    if actual_files != expected_files:
        raise ContractError("trajectory leaf tree contains an unregistered file")
    rows.sort(
        key=lambda row: (
            str(row["root_id"]),
            str(row["mapping"]),
            str(row["lineage_id"]),
            str(row["arm"]),
        )
    )
    return rows


def tree_sha256(root: str | Path) -> str:
    selected = Path(root)
    if not selected.is_dir():
        raise ContractError("journal tree is missing")
    digest = hashlib.sha256()
    try:
        for path in sorted(item for item in selected.rglob("*") if item.is_file()):
            digest.update(path.relative_to(selected).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
    except OSError as exc:
        raise InfrastructureError(f"cannot hash journal tree: {selected}") from exc
    return digest.hexdigest()


def _reader_query_expectations(
    rows: list[dict[str, Any]],
) -> dict[tuple[int, str], dict[str, Any]]:
    expected: dict[tuple[int, str], dict[str, Any]] = {}
    for row in rows:
        seed = row.get("reader_seed")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed not in {0, 1, 2}:
            raise ContractError("trajectory Reader seed is malformed")
        for level in row["levels"]:
            level_events: list[dict[str, Any]] = []
            for trace in level["traces"]:
                event = trace.get("event")
                if not isinstance(event, Mapping):
                    raise ContractError("trajectory factual event is malformed")
                level_events.append(dict(event))
                receipt = trace.get("reader_receipt")
                if receipt is None:
                    continue
                if not isinstance(receipt, Mapping):
                    raise ContractError("trajectory Reader receipt is malformed")
                reader_events = level_events[-3:]
                query_id = require_sha256(receipt.get("query_id"), label="Reader query")
                prompt_sha = require_sha256(receipt.get("prompt_sha256"), label="Reader prompt")
                raw = receipt.get("raw_output")
                raw_sha = receipt.get("raw_output_sha256")
                if raw is None:
                    if raw_sha is not None:
                        raise ContractError("timeout Reader receipt has a raw-output digest")
                elif (
                    not isinstance(raw, str)
                    or require_sha256(raw_sha, label="Reader raw output")
                    != hashlib.sha256(raw.encode()).hexdigest()
                ):
                    raise ContractError("Reader raw output digest is malformed")
                try:
                    event_ledger_sha = canonical_sha256(reader_events)
                except (TypeError, ValueError) as exc:
                    raise ContractError("Reader evidence window is not canonical JSON") from exc
                claim = {
                    "schema": "switchdoor-stage5-reader-query-claim-v1",
                    "protocol_id": load_stage5_config()["protocol_id"],
                    "scientific_config_sha256": stage5_config_sha256(),
                    "panel": "formal",
                    "reader_seed": seed,
                    "query_id": query_id,
                    "query_point": "post_informative_interact",
                    "event_ledger_sha256": event_ledger_sha,
                    "prompt_sha256": prompt_sha,
                }
                record = {
                    "claim": claim,
                    "raw_output": raw,
                    "raw_output_sha256": raw_sha,
                }
                key = (seed, query_id)
                if key in expected and expected[key] != record:
                    raise ContractError("a shared Reader query has inconsistent trajectory bytes")
                expected[key] = record
    return expected


def _validate_reader_query_journal(
    rows: list[dict[str, Any]], root: Path, reader_model: Mapping[str, Any]
) -> tuple[int, int]:
    expected = _reader_query_expectations(rows)
    marker = read_json(root / "journal-marker.json")
    if marker != {
        "schema": "switchdoor-stage5-reader-query-journal-marker-v1",
        "protocol_id": load_stage5_config()["protocol_id"],
        "scientific_config_sha256": stage5_config_sha256(),
    }:
        raise ContractError("Reader query journal marker differs from Stage 5")
    try:
        actual_claims = {
            (
                int(path.parent.name.removeprefix("seed-")),
                path.name.removesuffix(".claim.json"),
            )
            for path in (root / "formal").glob("seed-*/*.claim.json")
        }
        actual_finals = {
            (
                int(path.parent.name.removeprefix("seed-")),
                path.name.removesuffix(".final.json"),
            )
            for path in (root / "formal").glob("seed-*/*.final.json")
        }
    except ValueError as exc:
        raise ContractError("Reader query journal has an invalid seed directory") from exc
    if actual_claims != set(expected) or actual_finals != set(expected):
        raise ContractError("Reader query journal roster differs from trajectory calls")
    allowed_files = {root / "journal-marker.json"}
    for seed, query_id in expected:
        seed_root = root / "formal" / f"seed-{seed}"
        allowed_files.update(
            {
                seed_root / f"{query_id}.claim.json",
                seed_root / f"{query_id}.final.json",
            }
        )
    actual_files = {path for path in root.rglob("*") if path.is_file()}
    if actual_files != allowed_files:
        raise ContractError("Reader query journal contains an unregistered file")
    adapters = reader_model.get("adapter_tree_sha256_by_seed")
    if not isinstance(adapters, Mapping):
        raise ContractError("freeze Reader adapter binding is malformed")
    for (seed, query_id), record in expected.items():
        seed_root = root / "formal" / f"seed-{seed}"
        claim = read_json(seed_root / f"{query_id}.claim.json")
        if claim != record["claim"]:
            raise ContractError("Reader query claim differs from its replayed trajectory")
        final = read_json(seed_root / f"{query_id}.final.json")
        require_exact_fields(
            final,
            {
                "schema",
                "claim_sha256",
                "generation_status",
                "raw_output",
                "raw_output_sha256",
                "worker_load_receipt",
                "worker_load_count_after_query",
            },
            label="Reader query final",
        )
        load_receipt = final.get("worker_load_receipt")
        load_count = final.get("worker_load_count_after_query")
        status = "timeout" if record["raw_output"] is None else "ok"
        if (
            final.get("schema") != "switchdoor-stage5-reader-query-final-v1"
            or final.get("claim_sha256") != canonical_sha256(claim)
            or final.get("generation_status") != status
            or final.get("raw_output") != record["raw_output"]
            or final.get("raw_output_sha256") != record["raw_output_sha256"]
            or not isinstance(load_receipt, Mapping)
            or not isinstance(load_count, int)
            or isinstance(load_count, bool)
            or load_count < 1
            or load_receipt.get("base_model_identity") != reader_model.get("base_model_identity")
            or load_receipt.get("base_model_verified_identity")
            != reader_model.get("base_model_identity")
            or load_receipt.get("reader_prompt_sha256") != reader_model.get("reader_prompt_sha256")
            or load_receipt.get("reader_adapter_tree_sha256") != adapters.get(str(seed))
            or load_receipt.get("training_mode") is not False
            or load_receipt.get("requires_grad_parameter_count") != 0
            or load_receipt.get("optimizer_steps") != 0
        ):
            raise ContractError("Reader final does not attest the frozen query/model bytes")
    return len(actual_claims), len(actual_finals)


def _validate_decision_journal(rows: list[dict[str, Any]], root: Path) -> int:
    expected: dict[str, tuple[Mapping[str, Any], str]] = {}
    for row in rows:
        for level in row["levels"]:
            for trace in level["traces"]:
                key_sha = require_sha256(trace["decision_key_sha256"], label="decision journal key")
                leaf_sha = require_sha256(
                    trace["decision_leaf_sha256"], label="decision journal leaf"
                )
                conditioned = trace["decision_receipt"]
                blind = trace["blind_decision_receipt"]
                if (conditioned is not None and not isinstance(conditioned, Mapping)) or (
                    blind is not None and not isinstance(blind, Mapping)
                ):
                    raise ContractError("trajectory decision receipt is malformed")
                decision = {
                    "action": trace["action"],
                    "decision_source": trace["decision_source"],
                    "decision_reason": trace["decision_reason"],
                    "decision_receipt": trace["decision_receipt"],
                    "blind_decision_receipt": trace["blind_decision_receipt"],
                    "conditioned_vs_blind_action_changed": bool(
                        conditioned is not None
                        and blind is not None
                        and conditioned.get("chosen_action") is not None
                        and blind.get("chosen_action") is not None
                        and conditioned.get("chosen_action") != blind.get("chosen_action")
                    ),
                }
                if key_sha in expected:
                    raise ContractError("decision journal key was reused across real actions")
                expected[key_sha] = (decision, leaf_sha)
    actual_files = {path for path in root.glob("*.json") if path.is_file()}
    expected_files = {root / f"{key_sha}.json" for key_sha in expected}
    if actual_files != expected_files:
        raise ContractError("decision journal roster differs from trajectory actions")
    for key_sha, (decision, leaf_sha) in expected.items():
        leaf = read_json(root / f"{key_sha}.json")
        key = leaf.get("key")
        if (
            not isinstance(key, Mapping)
            or canonical_sha256(key) != key_sha
            or leaf.get("decision") != decision
            or canonical_sha256(leaf) != leaf_sha
        ):
            raise ContractError("decision journal leaf differs from its trajectory action")
    return len(expected)


def _trajectory_payload(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical_json_bytes(row) + b"\n" for row in rows)


def run_formal(
    *,
    runtime_path: str | Path,
    freeze_path: str | Path,
    trajectories_path: str | Path,
    execution_receipt_path: str | Path,
) -> dict[str, Any]:
    """Execute every registered arm; no performance-based stopping exists."""

    outputs = {Path(trajectories_path).resolve(), Path(execution_receipt_path).resolve()}
    if len(outputs) != 2:
        raise ContractError("trajectory and receipt outputs must be distinct")
    if any(path.exists() for path in outputs):
        raise ContractError("refusing to overwrite an existing formal output")
    freeze = validate_freeze(read_json(freeze_path))
    runtime = load_runtime(runtime_path)
    upstream = validate_upstream(runtime)
    bindings = freeze["bindings"]
    run_nonce = runtime.get("run_nonce")
    if (
        not isinstance(run_nonce, str)
        or not run_nonce
        or hashlib.sha256(run_nonce.encode()).hexdigest() != bindings["run_nonce_sha256"]
        or upstream["stage5_qualified_capsule_sha256"]
        != bindings["stage5_qualified_capsule_sha256"]
        or upstream["stage4b_qualified_capsule_sha256"]
        != bindings["stage4b_qualified_capsule_sha256"]
        or upstream["stage5_reused_component_receipts_sha256"]
        != bindings["stage5_reused_component_receipts_sha256"]
        or reader_binding_identity(upstream["reader"]) != bindings["reader_source_identity"]
        or upstream["checkpoint_binding_identities"] != bindings["checkpoint_binding_identities"]
    ):
        raise ContractError("runtime source bytes differ from the scientific freeze")
    state_root_value = runtime.get("state_root")
    if state_root_value != freeze["runtime"]["state_root"]:
        raise ContractError("runtime state_root differs from the durable freeze path")
    state_root = Path(str(state_root_value))
    reject_outputs_within_directory(outputs, state_root, label="durable state_root")
    try:
        state_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise InfrastructureError(f"cannot create durable state_root: {state_root}") from exc
    _ensure_state_marker(state_root, freeze)
    incomplete = [
        block
        for block in build_formal_schedule()
        if _load_complete_block(state_root, block) is None
    ]
    token_counter = build_token_counter(runtime)
    token_budget_audit = audit_reader_evidence_window_token_budget(token_counter)
    if incomplete:
        bridges, identities = build_primary_bridges(runtime)
        if identities != bindings["checkpoint_binding_identities"]:
            raise ContractError("loaded JEPA stack identities differ from the freeze")
        readers = build_primary_readers(runtime, state_root=state_root)
        journal = DecisionJournal(state_root / "decision-journal")
        try:
            with FrozenPngEncoder(runtime) as encoder:
                for block in incomplete:
                    rows = [
                        run_trajectory(
                            scientific_binding_id=str(freeze["scientific_binding_id"]),
                            block=block,
                            arm=arm,
                            execution_order_index=index,
                            reader=None
                            if arm == "oracle_singleton_jepa"
                            else readers[block.reader_seed],
                            bridge=bridges[block.lineage_id],
                            encoder=encoder,
                            token_counter=token_counter,
                            decision_journal=journal,
                        )
                        for index, arm in enumerate(block.arm_order, start=1)
                    ]
                    _publish_block(state_root, block, rows)
        finally:
            for reader in readers.values():
                reader.close()
    rows = _collect_rows(state_root)
    claims, finals = _validate_reader_query_journal(
        rows,
        state_root / "reader-query-journal",
        bindings["reader_model_binding"],
    )
    decision_leaves = _validate_decision_journal(rows, state_root / "decision-journal")
    payload = _trajectory_payload(rows)
    trajectory_sha = hashlib.sha256(payload).hexdigest()
    write_bytes_new(trajectories_path, payload)
    receipt = {
        "schema": "switchdoor-stage6-execution-receipt-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_binding_id": freeze["scientific_binding_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "blocks": 384,
        "trajectory_rows": len(rows),
        "canonical_roots": 64,
        "arms": list(ARMS),
        "optimizer_updates": 0,
        "performance_based_early_stop": False,
        "scientific_freeze_sha256": file_sha256(freeze_path),
        "trajectory_rows_sha256": trajectory_sha,
        "reader_query_journal_tree_sha256": tree_sha256(state_root / "reader-query-journal"),
        "decision_journal_tree_sha256": tree_sha256(state_root / "decision-journal"),
        "trajectory_leaf_tree_sha256": tree_sha256(state_root / "trajectory-leaves"),
        "reader_query_claims": claims,
        "reader_query_finals": finals,
        "reader_evidence_window_token_budget_audit": token_budget_audit,
        "decision_journal_leaves": decision_leaves,
        "trajectory_leaves": len(rows),
        "all_registered_rows_present": True,
    }
    write_json_new(execution_receipt_path, receipt)
    return receipt


def validate_execution_receipt(
    value: Mapping[str, Any],
    *,
    freeze_path: str | Path,
    trajectories_path: str | Path,
) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_binding_id",
        "scientific_config_sha256",
        "blocks",
        "trajectory_rows",
        "canonical_roots",
        "arms",
        "optimizer_updates",
        "performance_based_early_stop",
        "scientific_freeze_sha256",
        "trajectory_rows_sha256",
        "reader_query_journal_tree_sha256",
        "decision_journal_tree_sha256",
        "trajectory_leaf_tree_sha256",
        "reader_query_claims",
        "reader_query_finals",
        "reader_evidence_window_token_budget_audit",
        "decision_journal_leaves",
        "trajectory_leaves",
        "all_registered_rows_present",
    }
    require_exact_fields(value, fields, label="Stage 6 execution receipt")
    freeze = validate_freeze(read_json(freeze_path))
    state_root = Path(str(freeze["runtime"]["state_root"]))
    rows = _collect_rows(state_root)
    claims, finals = _validate_reader_query_journal(
        rows,
        state_root / "reader-query-journal",
        freeze["bindings"]["reader_model_binding"],
    )
    actual_decision_leaves = _validate_decision_journal(rows, state_root / "decision-journal")
    expected_payload = _trajectory_payload(rows)
    try:
        observed_payload = Path(trajectories_path).read_bytes()
    except OSError as exc:
        raise InfrastructureError("cannot read the formal trajectory artifact") from exc
    expected_decisions = sum(int(level["actions"]) for row in rows for level in row["levels"])
    actual_trajectory_leaves = len(list((state_root / "trajectory-leaves").glob("*.json")))
    token_audit = value.get("reader_evidence_window_token_budget_audit")
    if (
        not isinstance(token_audit, Mapping)
        or set(token_audit) != {"cases", "minimum", "maximum"}
        or any(
            not isinstance(token_audit.get(key), int) or isinstance(token_audit.get(key), bool)
            for key in ("cases", "minimum", "maximum")
        )
        or token_audit.get("cases") != 288
        or not 1 <= int(token_audit.get("minimum", 0)) <= int(token_audit.get("maximum", 0)) <= 1024
    ):
        raise ContractError("execution receipt has an invalid Reader token-budget audit")
    if (
        value.get("schema") != "switchdoor-stage6-execution-receipt-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_binding_id") != freeze["scientific_binding_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("blocks") != 384
        or value.get("trajectory_rows") != 1536
        or value.get("canonical_roots") != 64
        or value.get("arms") != list(ARMS)
        or value.get("optimizer_updates") != 0
        or value.get("performance_based_early_stop") is not False
        or value.get("scientific_freeze_sha256") != file_sha256(freeze_path)
        or value.get("trajectory_rows_sha256") != file_sha256(trajectories_path)
        or observed_payload != expected_payload
        or value.get("reader_query_journal_tree_sha256")
        != tree_sha256(state_root / "reader-query-journal")
        or value.get("decision_journal_tree_sha256") != tree_sha256(state_root / "decision-journal")
        or value.get("trajectory_leaf_tree_sha256") != tree_sha256(state_root / "trajectory-leaves")
        or value.get("reader_query_claims") != claims
        or value.get("reader_query_finals") != finals
        or actual_decision_leaves != expected_decisions
        or value.get("decision_journal_leaves") != actual_decision_leaves
        or actual_trajectory_leaves != 1536
        or value.get("trajectory_leaves") != actual_trajectory_leaves
        or value.get("all_registered_rows_present") is not True
    ):
        raise ContractError("execution receipt does not bind the complete journaled run")
    for key in (
        "scientific_freeze_sha256",
        "trajectory_rows_sha256",
        "reader_query_journal_tree_sha256",
        "decision_journal_tree_sha256",
        "trajectory_leaf_tree_sha256",
    ):
        require_sha256(value.get(key), label=f"execution receipt {key}")
    return dict(value)


__all__ = ["run_formal", "tree_sha256", "validate_execution_receipt"]
