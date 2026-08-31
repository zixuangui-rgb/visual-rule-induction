from __future__ import annotations

import copy
import hashlib
from types import SimpleNamespace
from typing import Any

import pytest
import switchdoor_stage7.population as stage7_population
import switchdoor_stage7.selection as stage7_selection
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import WorldSpec, initial_state
from switchdoor_three_level.render import render_rgb

import switchdoor_stage7b.locking as locking_module
import switchdoor_stage7b.replay as replay_module
from switchdoor_stage7b.claims import (
    build_finalization_receipt,
    build_first_final_claim_set,
)
from switchdoor_stage7b.contracts import ContractError, canonical_sha256
from switchdoor_stage7b.design import (
    build_confirmation_roster,
    build_exclusion_union,
    build_root_manifest,
    validate_exclusion_union,
    validate_root_manifest,
)
from switchdoor_stage7b.locking import build_model_roster_lock
from switchdoor_stage7b.replay import build_execution_audit


def _stage7_sources(
    monkeypatch: pytest.MonkeyPatch,
    selection_lock: dict[str, Any] | None = None,
) -> tuple[dict, dict, dict]:
    historical = {
        "protocol_id": "switchdoor-stage7-continuous-jepa-action-interface-repair-v1",
        "canonical_orbits_by_level": {
            "L2": [[f"historical-L2-{index}"] for index in range(25)],
            "L3": [[f"historical-L3-{index}"] for index in range(676)],
        },
    }
    selection = (
        {"selection_lock_sha256": "9" * 64}
        if selection_lock is None
        else copy.deepcopy(selection_lock)
    )
    confirmation = {
        "schema": "switchdoor-stage7-confirmation-population-manifest-v1",
        "protocol_id": historical["protocol_id"],
        "selection_lock_sha256": selection["selection_lock_sha256"],
        "root_count": 64,
        "rows": [{"root_id": f"stage7-root-{index}"} for index in range(64)],
    }
    roots = tuple(
        SimpleNamespace(
            levels=(
                SimpleNamespace(rows=(f"confirmation-L2-{index}",)),
                SimpleNamespace(rows=(f"confirmation-L3-{index}",)),
            )
        )
        for index in range(64)
    )
    monkeypatch.setattr(
        stage7_population,
        "validate_historical_exclusion_union",
        lambda value: dict(value),
    )
    monkeypatch.setattr(stage7_selection, "validate_selection_lock", lambda value: dict(value))
    monkeypatch.setattr(stage7_population, "confirmation_registry", lambda _selection: roots)
    monkeypatch.setattr(
        stage7_population,
        "population_manifest",
        lambda split, *, selection_lock=None: (
            copy.deepcopy(confirmation)
            if split == "confirmation" and selection_lock == selection
            else None
        ),
    )
    return historical, selection, confirmation


def _full_stage7_sources(
    monkeypatch: pytest.MonkeyPatch,
    *,
    upstream: dict[str, Any],
    stage7_checkpoint_sources: dict[str, Any],
    historical: dict[str, Any],
    selection: dict[str, Any],
    confirmation: dict[str, Any],
) -> dict[str, Any]:
    sources = copy.deepcopy(stage7_checkpoint_sources["result_sources"])
    sources["stage7_historical_union"] = historical
    sources["stage7_selection_lock"] = selection
    sources["stage7_confirmation_manifest"] = confirmation
    expected_digests = {
        "stage7_scientific_config": canonical_sha256(sources["stage7_scientific_config"]),
        "stage7_scientific_freeze": canonical_sha256(sources["stage7_scientific_freeze"]),
        "stage7_formal_score": canonical_sha256(sources["stage7_formal_score"]),
        "stage7_result_capsule": canonical_sha256(sources["stage7_result_capsule"]),
        "stage7_execution_source_receipt": canonical_sha256(
            sources["stage7_execution_source_receipt"]
        ),
        "stage7_confirmation_root_manifest": canonical_sha256(confirmation),
        "stage7_checkpoint_registry": canonical_sha256(sources["stage7_checkpoint_registry"]),
        "stage7_historical_exclusion_union": canonical_sha256(historical),
        "stage7_selection_lock": canonical_sha256(selection),
    }
    upstream["stage7_artifact_digests"] = expected_digests

    def validate_fixture_sources(**kwargs: Any) -> tuple[dict[str, str], list[dict[str, Any]]]:
        assert kwargs == sources
        return expected_digests, copy.deepcopy(upstream["base_families"])

    monkeypatch.setattr(
        locking_module,
        "_validate_stage7_result_evidence",
        validate_fixture_sources,
    )
    return sources


def _minimal_raw_traces(roster: dict[str, Any], roots: dict[str, Any]) -> list[dict[str, Any]]:
    render_config = load_environment_config()["render"]
    initial_by_root: dict[str, dict[str, str]] = {}
    for root in roots["roots"]:
        initial_by_root[root["root_id"]] = {}
        for level_id in ("L2", "L3"):
            spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
            rgb = render_rgb(spec, initial_state(spec), render_config)
            initial_by_root[root["root_id"]][level_id] = hashlib.sha256(rgb).hexdigest()
    return [
        {
            "row_id": row["row_id"],
            "root_id": row["root_id"],
            "levels": [
                {
                    "level_id": level_id,
                    "initial_rgb_sha256": initial_by_root[row["root_id"]][level_id],
                }
                for level_id in ("L2", "L3")
            ],
        }
        for row in roster["rows"]
    ]


def _first_final_artifacts(
    roster: dict[str, Any], raw_traces: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    claims = build_first_final_claim_set(roster=roster)
    claims_by_row = {claim["row_id"]: claim for claim in claims["claims"]}
    receipts = [
        build_finalization_receipt(
            claim=claims_by_row[trace["row_id"]],
            raw_trace=trace,
        )
        for trace in raw_traces
    ]
    return claims, receipts


def test_exclusion_union_binds_actual_stage7_confirmation_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    historical, selection, confirmation = _stage7_sources(monkeypatch)
    union = build_exclusion_union(
        stage7_historical_union=historical,
        stage7_confirmation_manifest=confirmation,
        stage7_selection_lock=selection,
    )
    assert union["source_digests"] == {
        "stage7_historical_exclusion_union": canonical_sha256(historical),
        "stage7_confirmation_root_manifest": canonical_sha256(confirmation),
    }
    assert (
        validate_exclusion_union(
            union,
            stage7_historical_union=historical,
            stage7_confirmation_manifest=confirmation,
            stage7_selection_lock=selection,
        )
        == union
    )

    altered = copy.deepcopy(confirmation)
    altered["rows"][0]["root_id"] = "substituted-stage7-root"
    with pytest.raises(ContractError, match="does not rebuild"):
        build_exclusion_union(
            stage7_historical_union=historical,
            stage7_confirmation_manifest=altered,
            stage7_selection_lock=selection,
        )


def test_execution_audit_accepts_one_consistent_canonical_upstream_chain(
    monkeypatch: pytest.MonkeyPatch,
    upstream_binding: dict[str, Any],
    training_receipts: list[dict[str, Any]],
    stage7_checkpoint_sources: dict[str, Any],
    claim_ledger_snapshot_factory: Any,
) -> None:
    historical, selection, confirmation = _stage7_sources(
        monkeypatch, stage7_checkpoint_sources["selection"]
    )
    union = build_exclusion_union(
        stage7_historical_union=historical,
        stage7_confirmation_manifest=confirmation,
        stage7_selection_lock=selection,
    )
    upstream = copy.deepcopy(upstream_binding)
    stage7_sources = _full_stage7_sources(
        monkeypatch,
        upstream=upstream,
        stage7_checkpoint_sources=stage7_checkpoint_sources,
        historical=historical,
        selection=selection,
        confirmation=confirmation,
    )
    model_lock = build_model_roster_lock(
        upstream=upstream,
        new_training_receipts=training_receipts,
        **stage7_sources,
    )
    roots = build_root_manifest(
        exclusion_union=union,
        model_roster_lock=model_lock,
    )
    roster = build_confirmation_roster(
        root_manifest=roots,
        exclusion_union=union,
        model_roster_lock=model_lock,
    )
    raw_traces = _minimal_raw_traces(roster, roots)
    claims, finalization_receipts = _first_final_artifacts(roster, raw_traces)
    ledger_snapshot = claim_ledger_snapshot_factory(
        claims, roster, finalization_receipts, raw_traces
    )

    def fake_replay(
        trace: dict[str, Any],
        *,
        expected_row: dict[str, Any],
        expected_root: dict[str, Any],
        model_roster_lock: dict[str, Any],
        runtime: object,
        _preloaded_stack: object,
    ) -> dict[str, Any]:
        del expected_root, model_roster_lock, runtime, _preloaded_stack
        assert trace["row_id"] == expected_row["row_id"]
        return {"row_id": trace["row_id"]}

    monkeypatch.setattr(replay_module, "replay_episode_trace", fake_replay)
    monkeypatch.setattr(replay_module, "_preload_locked_model_pool", lambda *_a, **_k: object())
    monkeypatch.setattr(replay_module, "_stack_from_pool", lambda *_a, **_k: object())
    monkeypatch.setattr(replay_module, "_validate_loaded_model_pool", lambda *_a, **_k: None)
    episodes, audit = build_execution_audit(
        raw_traces=raw_traces,
        first_final_claims=claims,
        finalization_receipts=finalization_receipts,
        claim_ledger_snapshot=ledger_snapshot,
        roster=roster,
        root_manifest=roots,
        exclusion_union=union,
        model_roster_lock=model_lock,
        upstream_binding=upstream,
        new_training_receipts=training_receipts,
        **stage7_sources,
        runtime=object(),  # type: ignore[arg-type]
        incidents_and_deviations={
            "scientific_deviation_count": 0,
            "resolved_infrastructure_incident_count": 0,
            "unresolved_validity_threat_count": 0,
            "unresolved_nonvalidity_incident_count": 0,
        },
    )
    assert len(episodes) == 8_448
    assert audit["episode_rows_expected_observed"] == [8_448, 8_448]
    assert audit["raw_trace_set_sha256"] == canonical_sha256(
        sorted(raw_traces, key=lambda row: row["row_id"])
    )
    assert audit["first_final_claim_set_sha256"] == claims["first_final_claim_set_sha256"]
    assert audit["finalization_receipt_set_sha256"] == canonical_sha256(
        sorted(finalization_receipts, key=lambda row: row["row_id"])
    )
    assert audit["claim_ledger_snapshot_sha256"] == ledger_snapshot["ledger_snapshot_sha256"]


def test_root_manifest_rejects_self_consistent_reordered_generation(
    root_manifest: dict[str, Any],
    exclusion_union: dict[str, Any],
    model_lock: dict[str, Any],
) -> None:
    altered = copy.deepcopy(root_manifest)
    altered["roots"][0], altered["roots"][1] = altered["roots"][1], altered["roots"][0]
    receipt = altered["generation_receipt"]
    receipt["canonical_root_set_sha256"] = canonical_sha256(
        [
            {
                "root_id": row["root_id"],
                "l2_canonical_rows": row["l2_canonical_rows"],
                "l3_canonical_rows": row["l3_canonical_rows"],
            }
            for row in altered["roots"]
        ]
    )
    receipt["materialized_root_set_sha256"] = canonical_sha256(
        [
            {
                "root_id": row["root_id"],
                "l2_materialized_rows": row["l2_materialized_rows"],
                "l3_materialized_rows": row["l3_materialized_rows"],
            }
            for row in altered["roots"]
        ]
    )
    altered["generation_receipt_sha256"] = canonical_sha256(receipt)
    with pytest.raises(ContractError, match="does not rebuild"):
        validate_root_manifest(
            altered,
            exclusion_union=exclusion_union,
            model_roster_lock=model_lock,
        )


def test_execution_audit_rejects_one_condition_with_different_initial_rgb(
    monkeypatch: pytest.MonkeyPatch,
    upstream_binding: dict[str, Any],
    training_receipts: list[dict[str, Any]],
    stage7_checkpoint_sources: dict[str, Any],
    claim_ledger_snapshot_factory: Any,
) -> None:
    historical, selection, confirmation = _stage7_sources(
        monkeypatch, stage7_checkpoint_sources["selection"]
    )
    union = build_exclusion_union(
        stage7_historical_union=historical,
        stage7_confirmation_manifest=confirmation,
        stage7_selection_lock=selection,
    )
    upstream = copy.deepcopy(upstream_binding)
    stage7_sources = _full_stage7_sources(
        monkeypatch,
        upstream=upstream,
        stage7_checkpoint_sources=stage7_checkpoint_sources,
        historical=historical,
        selection=selection,
        confirmation=confirmation,
    )
    model_lock = build_model_roster_lock(
        upstream=upstream,
        new_training_receipts=training_receipts,
        **stage7_sources,
    )
    roots = build_root_manifest(exclusion_union=union, model_roster_lock=model_lock)
    roster = build_confirmation_roster(
        root_manifest=roots,
        exclusion_union=union,
        model_roster_lock=model_lock,
    )
    raw_traces = _minimal_raw_traces(roster, roots)
    raw_traces[0]["levels"][0]["initial_rgb_sha256"] = "f" * 64
    claims, finalization_receipts = _first_final_artifacts(roster, raw_traces)
    ledger_snapshot = claim_ledger_snapshot_factory(
        claims, roster, finalization_receipts, raw_traces
    )
    with pytest.raises(ContractError, match="same-root condition"):
        build_execution_audit(
            raw_traces=raw_traces,
            first_final_claims=claims,
            finalization_receipts=finalization_receipts,
            claim_ledger_snapshot=ledger_snapshot,
            roster=roster,
            root_manifest=roots,
            exclusion_union=union,
            model_roster_lock=model_lock,
            upstream_binding=upstream,
            new_training_receipts=training_receipts,
            **stage7_sources,
            runtime=object(),  # type: ignore[arg-type]
            incidents_and_deviations={
                "scientific_deviation_count": 0,
                "resolved_infrastructure_incident_count": 0,
                "unresolved_validity_threat_count": 0,
                "unresolved_nonvalidity_incident_count": 0,
            },
        )
