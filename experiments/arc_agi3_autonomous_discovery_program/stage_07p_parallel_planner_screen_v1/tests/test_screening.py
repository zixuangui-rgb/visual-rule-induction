from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

import pytest
from conftest import digest

import switchdoor_stage7p.screening as screening
from switchdoor_stage7p.config import PROTOCOL_ID, method_specs, scientific_config_sha256
from switchdoor_stage7p.contracts import ContractError, canonical_sha256
from switchdoor_stage7p.model_manifest import mean4_stack_sha256
from switchdoor_stage7p.planner import NodeValue, deterministic_seed
from switchdoor_stage7p.population import (
    EXCLUSION_SCHEMA,
    build_root_manifest,
    build_snapshot_manifest,
)
from switchdoor_stage7p.screening import (
    STACK_IDENTITY_SCHEMA,
    build_screen_receipt,
    build_shortlist_lock,
    run_snapshot_methods,
    screen_replicates,
    validate_screen_evidence,
    validate_screen_receipts,
    validate_screen_rows,
    validate_shortlist_lock,
)


def snapshot_artifacts(model_manifest_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    exclusion = {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": "selection",
        "model_manifest_sha256": model_manifest_sha256,
        "source_digests": {
            "stage7b_exclusion_union": digest("screen-upstream-exclusion"),
            "stage7b_root_manifest": digest("screen-upstream-roots"),
        },
        "l2_canonical_orbit_ids": sorted(digest(f"screen-l2-{i}") for i in range(217)),
        "l3_canonical_orbit_ids": sorted(digest(f"screen-l3-{i}") for i in range(868)),
    }
    exclusion["exclusion_union_sha256"] = canonical_sha256(exclusion)
    roots = build_root_manifest(exclusion_union=exclusion, phase="selection")
    snapshots = build_snapshot_manifest(root_manifest=roots, selection_exclusion_union=exclusion)
    return snapshots, roots


def test_full_screen_has_fixed_denominator_and_selects_one_per_family(
    model_manifest: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots, roots = snapshot_artifacts(model_manifest["model_manifest_sha256"])
    preferred = {"risk_h3", "beam_h6_b160", "uct_h12_b160"}
    stack_sha = mean4_stack_sha256(model_manifest, "c0")
    rows = []
    for snapshot in snapshots["snapshots"]:
        for method_id, spec in method_specs().items():
            costs = snapshot["exact_action_costs"]
            selected_action = (
                min(range(5), key=lambda action: (costs[action], action))
                if method_id in preferred
                else max(range(5), key=lambda action: (costs[action], -action))
            )
            regret = costs[selected_action] - min(costs)
            for replicate in screen_replicates(method_id):
                identity = {
                    "snapshot_id": snapshot["snapshot_id"],
                    "method_id": method_id,
                    "planner_replicate": replicate,
                }
                rows.append(
                    {
                        "schema": screening.ROW_SCHEMA,
                        "protocol_id": PROTOCOL_ID,
                        "row_id": f"s7p_screen_{canonical_sha256(identity)[:24]}",
                        "root_id": snapshot["root_id"],
                        "snapshot_id": snapshot["snapshot_id"],
                        "method_id": method_id,
                        "planner_replicate": replicate,
                        "planner_seed": deterministic_seed(
                            "screen",
                            snapshot["root_id"],
                            snapshot["snapshot_id"],
                            method_id,
                            replicate,
                        ),
                        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
                        "execution_stack_sha256": stack_sha,
                        "selected_action": selected_action,
                        "exact_action_regret": regret,
                        "exact_optimal_action": regret == 0,
                        "logical_node_count": spec["max_nodes"],
                        "model_output_failure": False,
                        "query_trace_sha256": digest(
                            f"{snapshot['snapshot_id']}-{method_id}-{replicate}"
                        ),
                    }
                )
    assert len(rows) == 30_720
    validated_rows = validate_screen_rows(
        rows,
        snapshot_manifest=snapshots,
        root_manifest=roots,
        model_manifest=model_manifest,
    )
    receipts = [{"receipt_sha256": digest("mocked-aggregate-receipt-set")}]
    monkeypatch.setattr(
        screening,
        "validate_screen_evidence",
        lambda **_kwargs: (validated_rows, receipts),
    )
    lock = build_shortlist_lock(
        screen_rows=rows,
        screen_receipts=receipts,
        snapshot_manifest=snapshots,
        root_manifest=roots,
        model_manifest=model_manifest,
    )
    assert lock["selected_by_family"] == {
        "scoring": "risk_h3",
        "deterministic_search": "beam_h6_b160",
        "stochastic_search": "uct_h12_b160",
    }
    assert lock["screen_receipt_set_sha256"] == canonical_sha256(receipts)
    assert lock["creates_final_selected_challenger"] is False
    with pytest.raises(ContractError):
        validate_screen_rows(
            rows[:-1],
            snapshot_manifest=snapshots,
            root_manifest=roots,
            model_manifest=model_manifest,
        )
    with pytest.raises(ContractError):
        validate_screen_receipts(
            [],
            snapshot_manifest=snapshots,
            root_manifest=roots,
            model_manifest=model_manifest,
        )


def test_screen_receipt_exactly_replays_shared_registry_and_rejects_rehash(
    model_manifest: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = {
        "snapshot_id": "semantic-screen-snapshot",
        "root_id": "semantic-screen-root",
        "mapping": "same_color",
        "level_id": "L2",
        "exact_action_costs": [1, 2, 3, 4, 5],
    }
    identity = {key: snapshot[key] for key in ("snapshot_id", "root_id", "mapping", "level_id")}
    registry: list[dict[str, Any]] = []

    def provider(sequence: tuple[int, ...]) -> NodeValue:
        value = float(sequence[0]) + 0.01 * sum(sequence[1:])
        registry.append(
            {
                "sequence": list(sequence),
                "latent_sha256": digest(f"latent-{sequence}"),
                "member_costs": [value, value + 0.1, value + 0.2, value + 0.3],
            }
        )
        return NodeValue(sequence, tuple(registry[-1]["member_costs"]))  # type: ignore[arg-type]

    rows = run_snapshot_methods(
        snapshot_identity=identity,
        exact_action_costs=snapshot["exact_action_costs"],
        provider_factory=lambda _method, _seed: provider,
        model_manifest=model_manifest,
    )
    family = model_manifest["base_families"][0]
    loaded_identity = {
        "schema": STACK_IDENTITY_SCHEMA,
        "source_revision": model_manifest["source_revision"],
        "encoder_checkpoint_sha256": family["vjepa_encoder_checkpoint_sha256"],
        "p0_model_state_sha256": family["p0_model_state_sha256"],
        "predictor_residual_scale": family["predictor_residual_scale"],
        "vcost_model_state_sha256_by_slot": family["vcost_model_state_sha256_by_slot"],
        "eval_mode": True,
        "gradients_disabled": True,
    }
    receipt = build_screen_receipt(
        snapshot_identity=identity,
        model_manifest=model_manifest,
        loaded_stack_identity=loaded_identity,
        current_real_latent_sha256=digest("current-real-latent"),
        encoder_model_output_failure=False,
        node_registry=registry,
    )
    tiny_manifest = {"snapshots": [snapshot]}
    monkeypatch.setattr(
        screening,
        "validate_snapshot_manifest",
        lambda _manifest, *, root_manifest: tiny_manifest,
    )
    validated_rows, validated_receipts = validate_screen_evidence(
        screen_rows=rows,
        screen_receipts=[receipt],
        snapshot_manifest=tiny_manifest,
        root_manifest={"server_private": True},
        model_manifest=model_manifest,
    )
    assert len(validated_rows) == 15
    assert validated_receipts == [receipt]

    forged = deepcopy(receipt)
    forged["node_registry"].pop()
    forged["node_registry_sha256"] = canonical_sha256(forged["node_registry"])
    forged.pop("receipt_sha256")
    forged["receipt_sha256"] = canonical_sha256(forged)
    with pytest.raises(ContractError, match="do not exactly reconstruct"):
        validate_screen_evidence(
            screen_rows=rows,
            screen_receipts=[forged],
            snapshot_manifest=tiny_manifest,
            root_manifest={"server_private": True},
            model_manifest=model_manifest,
        )


def test_shortlist_validator_recomputes_rankings_from_finite_summaries(
    shortlist_lock: dict[str, Any],
) -> None:
    assert validate_shortlist_lock(shortlist_lock) == shortlist_lock

    reversed_ranking = deepcopy(shortlist_lock)
    reversed_ranking["family_rankings"]["scoring"].reverse()
    reversed_ranking["selected_by_family"]["scoring"] = reversed_ranking["family_rankings"][
        "scoring"
    ][0]
    reversed_ranking["shortlist_lock_sha256"] = canonical_sha256(
        {key: value for key, value in reversed_ranking.items() if key != "shortlist_lock_sha256"}
    )
    with pytest.raises(ContractError):
        validate_shortlist_lock(reversed_ranking)

    non_finite = deepcopy(shortlist_lock)
    non_finite["method_summaries"]["risk_h3"]["mean_exact_action_regret"] = "nan"
    non_finite["shortlist_lock_sha256"] = canonical_sha256(
        {key: value for key, value in non_finite.items() if key != "shortlist_lock_sha256"}
    )
    with pytest.raises(ContractError):
        validate_shortlist_lock(non_finite)


def test_snapshot_screen_shares_physical_nodes_but_keeps_logical_budgets_separate(
    model_manifest: dict[str, Any],
) -> None:
    factory_calls: list[tuple[str, int]] = []
    physical_calls: Counter[tuple[int, ...]] = Counter()

    def provider_factory(method_id: str, seed: int) -> Any:
        factory_calls.append((method_id, seed))

        def provider(sequence: tuple[int, ...]) -> NodeValue:
            physical_calls[sequence] += 1
            cost = float(len(sequence) + sum(sequence))
            return NodeValue(sequence=sequence, member_costs=(cost, cost, cost, cost))

        return provider

    rows = run_snapshot_methods(
        snapshot_identity={
            "snapshot_id": "shared-cache-snapshot",
            "root_id": "shared-cache-root",
            "mapping": "same_color",
            "level_id": "L2",
        },
        exact_action_costs=[1, 2, 3, 4, 5],
        provider_factory=provider_factory,
        model_manifest=model_manifest,
    )

    assert len(rows) == sum(len(screen_replicates(method_id)) for method_id in method_specs())
    assert len(factory_calls) == 1
    assert physical_calls and max(physical_calls.values()) == 1
    assert sum(row["logical_node_count"] for row in rows) > len(physical_calls)
    for row in rows:
        assert row["logical_node_count"] <= method_specs()[row["method_id"]]["max_nodes"]
