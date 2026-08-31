from __future__ import annotations

import copy
import hashlib
from typing import Any

import pytest
import switchdoor_stage7.binding as stage7_binding
import switchdoor_stage7.capsule as stage7_capsule
import switchdoor_stage7.config as stage7_config
import switchdoor_stage7.population as stage7_population
import switchdoor_stage7.replay as stage7_replay
import switchdoor_stage7.selection as stage7_selection
import switchdoor_stage7.training_receipt as stage7_training_receipt

from switchdoor_stage7b.config import PROTOCOL_ID, scientific_config_sha256
from switchdoor_stage7b.contracts import ContractError, canonical_json_bytes, canonical_sha256
from switchdoor_stage7b.design import (
    EXCLUSION_SCHEMA,
    build_root_manifest,
)
from switchdoor_stage7b.ledger import EVENT_SCHEMA, SNAPSHOT_SCHEMA
from switchdoor_stage7b.locking import (
    build_model_roster_lock,
    build_new_training_receipts,
    build_stage7_checkpoint_registry,
    build_training_roster,
    build_upstream_binding,
)


def sha(character: str) -> str:
    return character * 64


def digest_number(value: int) -> str:
    return f"{value:064x}"


def serialized_receipt_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(value) + b"\n").hexdigest()


@pytest.fixture(scope="session")
def claim_ledger_snapshot_factory() -> Any:
    """Build a full immutable journal fixture for audit-validator tests."""

    def event(
        *,
        ledger_id: str,
        sequence: int,
        event_type: str,
        claim: dict[str, Any],
        lease_sha256: str | None = None,
        raw_trace_sha256: str | None = None,
        receipt_sha256: str | None = None,
    ) -> dict[str, Any]:
        result = {
            "schema": EVENT_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "ledger_id": ledger_id,
            "sequence": sequence,
            "event_type": event_type,
            "row_id": claim["row_id"],
            "claim_id": claim["claim_id"],
            "claim_sha256": claim["claim_sha256"],
            "lease_token_sha256": lease_sha256,
            "raw_trace_sha256": raw_trace_sha256,
            "finalization_receipt_sha256": receipt_sha256,
        }
        result["event_sha256"] = canonical_sha256(result)
        return result

    def factory(
        claims: dict[str, Any],
        roster: dict[str, Any],
        receipts: list[dict[str, Any]],
        traces: list[dict[str, Any]],
    ) -> dict[str, Any]:
        del roster
        ledger_id = digest_number(8_000)
        receipts_by_row = {row["row_id"]: row for row in receipts}
        traces_by_row = {row["row_id"]: row for row in traces}
        events = [
            event(
                ledger_id=ledger_id,
                sequence=index,
                event_type="CLAIMED",
                claim=claim,
            )
            for index, claim in enumerate(claims["claims"], start=1)
        ]
        sequence = 8_449
        for claim in claims["claims"]:
            row_id = claim["row_id"]
            lease_sha = canonical_sha256({"fixture_lease_for": row_id})
            events.append(
                event(
                    ledger_id=ledger_id,
                    sequence=sequence,
                    event_type="ACQUIRED",
                    claim=claim,
                    lease_sha256=lease_sha,
                )
            )
            sequence += 1
            events.append(
                event(
                    ledger_id=ledger_id,
                    sequence=sequence,
                    event_type="FINALIZED",
                    claim=claim,
                    lease_sha256=lease_sha,
                    raw_trace_sha256=canonical_sha256(traces_by_row[row_id]),
                    receipt_sha256=receipts_by_row[row_id]["finalization_receipt_sha256"],
                )
            )
            sequence += 1
        ordered_rows = sorted(traces_by_row)
        ordered_traces = [traces_by_row[row_id] for row_id in ordered_rows]
        ordered_receipts = [receipts_by_row[row_id] for row_id in ordered_rows]
        result = {
            "schema": SNAPSHOT_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "ledger_id": ledger_id,
            "first_final_claim_set_sha256": claims["first_final_claim_set_sha256"],
            "confirmation_roster_sha256": claims["confirmation_roster_sha256"],
            "claim_count": 8_448,
            "state_counts": {"CLAIMED": 0, "FINALIZED": 8_448},
            "journal_event_count": 25_344,
            "journal_entries": events,
            "finalization_receipt_set_sha256": canonical_sha256(ordered_receipts),
            "sealed_raw_trace_set_sha256": canonical_sha256(ordered_traces),
        }
        result["ledger_snapshot_sha256"] = canonical_sha256(result)
        return result

    return factory


@pytest.fixture(scope="session")
def stage7_checkpoint_sources() -> Any:
    lineages = [
        "c0_from_r0_i2026082961_o2026082991_v2026082971",
        "c1_from_r1_i2026082962_o2026082991_v2026082972",
        "c2_from_r2_i2026082963_o2026082991_v2026082973",
    ]
    freeze = {"scientific_freeze_sha256": digest_number(501)}
    selection = {
        "selection_lock_sha256": digest_number(502),
        "selected_arm_id": "p0__vcost__guarded",
    }
    receipts_by_job: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for index, lineage in enumerate(lineages):
        p0 = {
            "component": "p_old",
            "checkpoint_sha256": digest_number(100 + index),
            "model_state_sha256": digest_number(105 + index),
            "predictor_residual_scale": 1.0 + index / 10,
        }
        v2 = {
            "component": "v2",
            "checkpoint_sha256": digest_number(110 + index),
        }
        vcost = {
            "component": "v_cost",
            "checkpoint_sha256": digest_number(120 + index),
            "model_state_sha256": digest_number(130 + index),
        }
        baseline_stack = {
            "vjepa_checkpoint_sha256": digest_number(90),
            "predictor": p0,
            "readout": v2,
        }
        selected_stack = {
            "vjepa_checkpoint_sha256": digest_number(90),
            "predictor": p0,
            "readout": vcost,
        }
        for arm, recipe, stack in (
            (
                "baseline_true_rule",
                {"predictor": "p_old", "readout": "v2", "controller": "stateless"},
                baseline_stack,
            ),
            (
                "selected_true_rule",
                {"predictor": "p_old", "readout": "v_cost", "controller": "g_guard"},
                selected_stack,
            ),
            (
                "selected_wrong_rule",
                {"predictor": "p_old", "readout": "v_cost", "controller": "g_guard"},
                selected_stack,
            ),
        ):
            rows.append(
                {
                    "lineage_id": lineage,
                    "arm_id": arm,
                    "recipe": recipe,
                    "stack": stack,
                    "checkpoint_stack_sha256": canonical_sha256(stack),
                }
            )
        pcont_job_id = f"confirm__pcont__{lineage}"
        vcost_job_id = f"confirm__vcost__{lineage}"
        base_lineage = f"r{index}_i202608296{index + 1}_o2026082991_v202608297{index + 1}"
        pcont_receipt = {
            "job": {
                "job_id": pcont_job_id,
                "base_lineage_id": base_lineage,
            },
            "final_checkpoint_sha256": digest_number(140 + index),
        }
        pcont_digest = serialized_receipt_sha256(pcont_receipt)
        materialization = {
            "component": "v_cost",
            "row_count": 384,
            "semantic_row_ids_sha256": digest_number(151 + index),
            "row_content_manifest_sha256": digest_number(150 + index),
            "vjepa_identity_receipt_sha256": digest_number(160),
            "producer_identity_sha256_by_source": {
                "real": digest_number(160),
                "p0_predicted": digest_number(100 + index),
                "pcont_predicted": pcont_digest,
            },
            "receipt_sha256": digest_number(152 + index),
        }
        initial = {
            "component": "v_cost",
            "warm_start_contract": ("v2_state_output_strict_load_plus_zero_effect_rule_branch"),
            "upstream_base_model_state_sha256": digest_number(170 + index),
            "initial_model_state_sha256": digest_number(180 + index),
            "predictor_residual_scale": None,
            "warm_start_complete": True,
        }
        receipts_by_job[pcont_job_id] = pcont_receipt
        receipts_by_job[vcost_job_id] = {
            "job": {
                "job_id": vcost_job_id,
                "base_lineage_id": base_lineage,
            },
            "selection_lock_sha256": selection["selection_lock_sha256"],
            "training_population_manifest_sha256": digest_number(190),
            "upstream_base_checkpoint_sha256": digest_number(110 + index),
            "upstream_base_model_state_sha256": digest_number(170 + index),
            "upstream_training_receipt_sha256": digest_number(200 + index),
            "vjepa_identity_receipt_sha256": digest_number(160),
            "p0_predictor_checkpoint_sha256": digest_number(100 + index),
            "deployment_input_allowlist": ["successors", "typed_rule"],
            "sampler_contract": {"sampler": "stage7"},
            "loss_contract_sha256": digest_number(210),
            "optimizer_contract_sha256": digest_number(211),
            "optimizer_updates_expected_observed": [100, 100],
            "registered_final_checkpoint_only": True,
            "performance_selection_performed": False,
            "dependency_training_receipt_sha256_by_job_id": {pcont_job_id: pcont_digest},
            "training_materialization_receipt": materialization,
            "initial_model_state_receipt": initial,
            "final_checkpoint_binding_receipt": {"model_state_schema_sha256": digest_number(212)},
            "final_checkpoint_sha256": digest_number(120 + index),
            "final_model_state_sha256": digest_number(130 + index),
            "training_execution_receipt": {"receipt_sha256": digest_number(220 + index)},
        }
    manifest = {"rows": rows}
    patch = pytest.MonkeyPatch()
    patch.setattr(stage7_binding, "validate_scientific_freeze", lambda value: dict(value))
    patch.setattr(stage7_selection, "validate_selection_lock", lambda value: dict(value))
    patch.setattr(
        stage7_training_receipt,
        "validate_training_receipt_values",
        lambda receipts, *, phase, selection_lock=None: dict(receipts_by_job),
    )
    patch.setattr(
        stage7_training_receipt,
        "derive_checkpoint_stack_manifest",
        lambda scientific_freeze, receipts, *, phase, selection_lock=None: dict(manifest),
    )
    patch.setattr(
        stage7_training_receipt,
        "validate_training_receipt",
        lambda value, *, expected_job, selection_lock=None: dict(value),
    )
    registry = build_stage7_checkpoint_registry(
        stage7_scientific_freeze=freeze,
        stage7_selection_lock=selection,
        confirmation_training_receipts=list(receipts_by_job.values()),
    )
    scientific_config = {"fixture": "actual-stage7-scientific-config"}
    config_sha = canonical_sha256(scientific_config)
    confirmation = {
        "fixture": "actual-stage7-confirmation-manifest",
        "selection_lock_sha256": selection["selection_lock_sha256"],
    }
    historical = {"fixture": "actual-stage7-historical-union"}
    score = {
        "scientific_config_sha256": config_sha,
        "scientific_freeze_sha256": freeze["scientific_freeze_sha256"],
        "selection_lock_sha256": selection["selection_lock_sha256"],
        "selected_arm_id": "p0__vcost__guarded",
        "result_state": "PARTIAL_CONTROLLER_REPAIR_NO_COMPLETION",
        "fixture": "actual-stage7-formal-score",
    }
    execution_source = {
        "selection_lock_sha256": selection["selection_lock_sha256"],
        "source_bindings": {
            "scientific_freeze": freeze["scientific_freeze_sha256"],
            "population_manifest": canonical_sha256(confirmation),
        },
        "fixture": "actual-stage7-execution-source-receipt",
    }
    source_receipts = {"fixture_receipt": digest_number(510)}
    capsule = {
        "source_receipts": source_receipts,
        "result_state": score["result_state"],
        "fixture": "actual-stage7-result-capsule",
    }

    def validate_fixture_config(value: dict[str, Any]) -> dict[str, Any]:
        if value != scientific_config:
            raise ContractError("mutated Stage 7 scientific config")
        return dict(value)

    def validate_fixture_execution(value: dict[str, Any], *, phase: str) -> dict[str, Any]:
        if phase != "confirmation" or value != execution_source:
            raise ContractError("mutated Stage 7 execution source receipt")
        return dict(value)

    def fixture_population_manifest(
        split: str, *, selection_lock: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if split != "confirmation" or selection_lock != selection:
            raise ContractError("mutated Stage 7 confirmation manifest source")
        return dict(confirmation)

    def validate_fixture_history(value: dict[str, Any]) -> dict[str, Any]:
        if value != historical:
            raise ContractError("mutated Stage 7 historical union")
        return dict(value)

    def rebuild_fixture_capsule(
        value: dict[str, Any],
        *,
        source_receipts: dict[str, str],
        execution_source_receipt: dict[str, Any],
    ) -> dict[str, Any]:
        if (
            value != score
            or source_receipts != capsule["source_receipts"]
            or execution_source_receipt != execution_source
        ):
            raise ContractError("mutated Stage 7 score, capsule, or execution receipt")
        return dict(capsule)

    patch.setattr(stage7_config, "validate_config", validate_fixture_config)
    patch.setattr(stage7_config, "load_config", lambda: dict(scientific_config))
    patch.setattr(stage7_config, "scientific_config_sha256", lambda: config_sha)
    patch.setattr(
        stage7_replay,
        "validate_execution_source_receipt",
        validate_fixture_execution,
    )
    patch.setattr(stage7_population, "population_manifest", fixture_population_manifest)
    patch.setattr(
        stage7_population,
        "validate_historical_exclusion_union",
        validate_fixture_history,
    )
    patch.setattr(stage7_capsule, "build_confirmation_capsule", rebuild_fixture_capsule)
    result_sources = {
        "stage7_scientific_config": scientific_config,
        "stage7_scientific_freeze": freeze,
        "stage7_formal_score": score,
        "stage7_result_capsule": capsule,
        "stage7_execution_source_receipt": execution_source,
        "stage7_confirmation_manifest": confirmation,
        "stage7_checkpoint_registry": registry,
        "stage7_historical_union": historical,
        "stage7_selection_lock": selection,
    }
    yield {
        "registry": registry,
        "freeze": freeze,
        "selection": selection,
        "receipts_by_job": receipts_by_job,
        "result_sources": result_sources,
    }
    patch.undo()


@pytest.fixture(scope="session")
def upstream_binding(stage7_checkpoint_sources: dict[str, Any]) -> dict[str, Any]:
    return build_upstream_binding(**stage7_checkpoint_sources["result_sources"])


@pytest.fixture(scope="session")
def training_receipts(
    upstream_binding: dict[str, Any],
    stage7_checkpoint_sources: dict[str, Any],
) -> list[dict[str, Any]]:
    source_receipts = stage7_checkpoint_sources["receipts_by_job"]
    stage7_receipts: list[dict[str, Any]] = []
    for index, job in enumerate(build_training_roster()["jobs"]):
        lineage = job["stage7_lineage_id"]
        pcont_job_id = f"confirm__pcont__{lineage}"
        source = source_receipts[f"confirm__vcost__{lineage}"]
        nested = copy.deepcopy(source)
        nested["job"] = {
            "job_id": job["job_id"],
            "phase": "confirmation",
            "component": "v_cost",
            "lineage_id": lineage,
            "base_lineage_id": source["job"]["base_lineage_id"],
            "order_seed": job["order_seed"],
            "deployment_role": "selected_pipeline_component",
            "depends_on_job_ids": [pcont_job_id],
        }
        nested["final_checkpoint_sha256"] = digest_number(300 + index)
        nested["final_model_state_sha256"] = digest_number(320 + index)
        nested["training_execution_receipt"] = {"receipt_sha256": digest_number(340 + index)}
        nested["dependency_training_receipt_sha256_by_job_id"] = {
            pcont_job_id: serialized_receipt_sha256(source_receipts[pcont_job_id])
        }
        stage7_receipts.append(nested)
    return build_new_training_receipts(
        stage7_training_receipts=stage7_receipts,
        upstream=upstream_binding,
        stage7_checkpoint_registry=stage7_checkpoint_sources["registry"],
        stage7_scientific_freeze=stage7_checkpoint_sources["freeze"],
        stage7_selection_lock=stage7_checkpoint_sources["selection"],
    )


@pytest.fixture(scope="session")
def model_lock(
    upstream_binding: dict[str, Any],
    training_receipts: list[dict[str, Any]],
    stage7_checkpoint_sources: dict[str, Any],
) -> dict[str, Any]:
    return build_model_roster_lock(
        upstream=upstream_binding,
        new_training_receipts=training_receipts,
        **stage7_checkpoint_sources["result_sources"],
    )


@pytest.fixture(scope="session")
def exclusion_union() -> dict[str, Any]:
    return {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "source_digests": {
            "stage7_historical_exclusion_union": sha("1"),
            "stage7_confirmation_root_manifest": sha("2"),
        },
        "l2_canonical_orbit_ids": [digest_number(1_000 + index) for index in range(89)],
        "l3_canonical_orbit_ids": [digest_number(2_000 + index) for index in range(740)],
    }


@pytest.fixture(scope="session")
def root_manifest(model_lock: dict[str, Any], exclusion_union: dict[str, Any]) -> dict[str, Any]:
    return build_root_manifest(
        exclusion_union=exclusion_union,
        model_roster_lock=model_lock,
    )
