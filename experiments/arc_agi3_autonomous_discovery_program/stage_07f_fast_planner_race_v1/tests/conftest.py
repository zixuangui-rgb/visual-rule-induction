from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from switchdoor_stage7p.config import PROTOCOL_ID as STAGE7P_PROTOCOL_ID
from switchdoor_stage7p.config import method_specs
from switchdoor_stage7p.config import scientific_config_sha256 as stage7p_config_sha256
from switchdoor_stage7p.model_manifest import SCHEMA as MODEL_SCHEMA
from switchdoor_stage7p.population import EXCLUSION_SCHEMA as STAGE7P_EXCLUSION_SCHEMA
from switchdoor_stage7p.population import build_root_manifest as build_stage7p_root_manifest
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb
from switchdoor_three_level.solver import shortest_plan

from switchdoor_stage7f.config import PROTOCOL_ID, scientific_config_sha256
from switchdoor_stage7f.contracts import canonical_sha256
from switchdoor_stage7f.population import (
    build_population_commitment,
    build_root_plan,
    build_snapshot_manifest,
)
from switchdoor_stage7f.screening import ROW_SCHEMA, deterministic_seed


def digest(label: str) -> str:
    return canonical_sha256({"test": label})


def make_model_manifest() -> dict[str, Any]:
    encoder = digest("encoder")
    families = []
    for base in ("c0", "c1", "c2"):
        families.append(
            {
                "base_family_id": base,
                "vjepa_encoder_checkpoint_sha256": encoder,
                "p0_checkpoint_sha256": digest(f"{base}-p0-checkpoint"),
                "p0_model_state_sha256": digest(f"{base}-p0-state"),
                "predictor_residual_scale": 1.0,
                "vcost_checkpoint_sha256_by_slot": {
                    slot: digest(f"{base}-{slot}-checkpoint") for slot in ("s0", "s1", "s2", "s3")
                },
                "vcost_model_state_sha256_by_slot": {
                    slot: digest(f"{base}-{slot}-state") for slot in ("s0", "s1", "s2", "s3")
                },
                "mean4_membership": ["s0", "s1", "s2", "s3"],
            }
        )
    result = {
        "schema": MODEL_SCHEMA,
        "protocol_id": STAGE7P_PROTOCOL_ID,
        "scientific_config_sha256": stage7p_config_sha256(),
        "source_stage7b_model_roster_lock_sha256": digest("stage7b-lock"),
        "source_revision": "test-revision",
        "base_families": families,
        "training_performed": False,
    }
    result["model_manifest_sha256"] = canonical_sha256(result)
    return result


def make_exclusion_union(model_manifest: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "schema": "switchdoor-stage7f-exclusion-union-v1",
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
        "source_stage7p_selection_exclusion_union_sha256": digest("source-exclusion"),
        "source_stage7p_root_manifest_sha256s": [digest("stage7p-selection-roots")],
        "source_stage7p_phases": ["selection"],
        "l2_canonical_orbit_ids": [],
        "l3_canonical_orbit_ids": [],
    }
    result["exclusion_union_sha256"] = canonical_sha256(result)
    return result


def make_stage7p_selection_exclusion(model_manifest: Mapping[str, Any]) -> dict[str, Any]:
    result = {
        "schema": STAGE7P_EXCLUSION_SCHEMA,
        "protocol_id": STAGE7P_PROTOCOL_ID,
        "scientific_config_sha256": stage7p_config_sha256(),
        "phase": "selection",
        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
        "source_digests": {
            "stage7b_exclusion_union": digest("stage7p-source-exclusion"),
            "stage7b_root_manifest": digest("stage7p-source-roots"),
        },
        "l2_canonical_orbit_ids": sorted(digest(f"stage7p-l2-{index}") for index in range(217)),
        "l3_canonical_orbit_ids": sorted(digest(f"stage7p-l3-{index}") for index in range(868)),
    }
    result["exclusion_union_sha256"] = canonical_sha256(result)
    return result


@pytest.fixture(scope="session")
def model_manifest() -> dict[str, Any]:
    return make_model_manifest()


@pytest.fixture(scope="session")
def exclusion_union(model_manifest: Mapping[str, Any]) -> dict[str, Any]:
    return make_exclusion_union(model_manifest)


@pytest.fixture(scope="session")
def stage7p_selection_exclusion(model_manifest: Mapping[str, Any]) -> dict[str, Any]:
    return make_stage7p_selection_exclusion(model_manifest)


@pytest.fixture(scope="session")
def stage7p_selection_roots(stage7p_selection_exclusion: Mapping[str, Any]) -> dict[str, Any]:
    return build_stage7p_root_manifest(
        exclusion_union=stage7p_selection_exclusion,
        phase="selection",
    )


@pytest.fixture(scope="session")
def root_plan(
    exclusion_union: Mapping[str, Any], model_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    return build_root_plan(exclusion_union=exclusion_union, model_manifest=model_manifest)


@pytest.fixture(scope="session")
def snapshot_manifest(
    root_plan: Mapping[str, Any], exclusion_union: Mapping[str, Any]
) -> dict[str, Any]:
    return build_snapshot_manifest(root_plan=root_plan, exclusion_union=exclusion_union)


@pytest.fixture(scope="session")
def population_commitment(
    root_plan: Mapping[str, Any],
    snapshot_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    return build_population_commitment(
        root_plan=root_plan,
        snapshot_manifest=snapshot_manifest,
        exclusion_union=exclusion_union,
        model_manifest=model_manifest,
    )


def make_screen_rows(
    snapshot_manifest: Mapping[str, Any], model_manifest: Mapping[str, Any]
) -> list[dict[str, Any]]:
    from switchdoor_stage7p.model_manifest import mean4_stack_sha256

    rows = []
    for snapshot in snapshot_manifest["snapshots"]:
        costs = snapshot["exact_action_costs"]
        selected = min(range(5), key=lambda action: (costs[action], action))
        for method_id, spec in method_specs().items():
            identity = {"snapshot_id": snapshot["snapshot_id"], "method_id": method_id}
            rows.append(
                {
                    "schema": ROW_SCHEMA,
                    "protocol_id": PROTOCOL_ID,
                    "row_id": f"s7f_f0_{canonical_sha256(identity)[:24]}",
                    "root_id": snapshot["root_id"],
                    "snapshot_id": snapshot["snapshot_id"],
                    "mapping": snapshot["mapping"],
                    "level_id": snapshot["level_id"],
                    "snapshot_rank": snapshot["rank"],
                    "method_id": method_id,
                    "planner_seed": deterministic_seed(
                        "f0", snapshot["root_id"], snapshot["snapshot_id"], method_id
                    ),
                    "model_manifest_sha256": model_manifest["model_manifest_sha256"],
                    "execution_stack_sha256": mean4_stack_sha256(model_manifest, "c0"),
                    "selected_action": selected,
                    "exact_action_regret": 0,
                    "exact_optimal_action": True,
                    "logical_node_count": int(spec["max_nodes"]),
                    "model_output_failure": False,
                    "query_trace_sha256": digest(f"{snapshot['snapshot_id']}-{method_id}"),
                }
            )
    return rows


def _failure_action(spec: WorldSpec, rule: Rule) -> int:
    start = initial_state(spec)
    for index, action in enumerate(ACTIONS):
        if step(spec, start, action, rule) == start:
            return index
    raise AssertionError("test root has no initial self-loop action")


def make_traces(
    roster: Mapping[str, Any],
    root_plan: Mapping[str, Any],
    *,
    failing_methods: Sequence[str] = (),
    logical_nodes_by_method: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    split = "development_roots" if roster["phase"] == "f1" else "confirmation_roots"
    roots = {row["root_id"]: row for row in root_plan[split]}
    render_config = load_environment_config()["render"]
    logical_nodes_by_method = logical_nodes_by_method or {}
    traces = []
    for row in roster["rows"]:
        root = roots[row["root_id"]]
        mapping = SwitchMapping(row["mapping"])
        rule = Rule(mapping)
        levels = []
        for level_id in ("L2", "L3"):
            spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
            oracle = shortest_plan(spec, rule)
            assert oracle
            cap = 3 * len(oracle)
            if row["method_id"] in failing_methods:
                actions = [ACTIONS[_failure_action(spec, rule)]] * cap
            else:
                actions = list(oracle)
            state = initial_state(spec)
            decisions = []
            for index, action in enumerate(actions):
                before = hashlib.sha256(render_rgb(spec, state, render_config)).hexdigest()
                action_index = ACTIONS.index(action)
                successor = step(spec, state, action, rule)
                after = hashlib.sha256(render_rgb(spec, successor, render_config)).hexdigest()
                nodes = logical_nodes_by_method.get(row["method_id"], 1)
                decisions.append(
                    {
                        "schema": "switchdoor-stage7f-light-decision-v1",
                        "decision_index": index,
                        "before_rgb_sha256": before,
                        "native_selected_action": action_index,
                        "executed_action": action_index,
                        "after_rgb_sha256": after,
                        "terminated": successor.terminated,
                        "logical_node_count": nodes,
                        "physical_predictor_edge_count": nodes,
                        "query_trace_sha256": digest(f"{row['row_id']}-{level_id}-{index}"),
                        "model_output_failure": False,
                        "failure_reason": None,
                        "guard": None,
                        "feedback_updated": False,
                        "feedback_readout_count": 0,
                        "feedback_output_failure": False,
                        "feedback_failure_reason": None,
                    }
                )
                state = successor
            levels.append(
                {
                    "level_id": level_id,
                    "oracle_shortest_length": len(oracle),
                    "action_cap": cap,
                    "completed": state.terminated,
                    "decisions": decisions,
                }
            )
        traces.append(
            {
                "schema": "switchdoor-stage7f-light-episode-trace-v1",
                "protocol_id": PROTOCOL_ID,
                "phase": roster["phase"],
                "row_id": row["row_id"],
                "root_id": row["root_id"],
                "mapping": row["mapping"],
                "base_family_id": "c0",
                "method_id": row["method_id"],
                "method_config_sha256": row["method_config_sha256"],
                "execution_stack_sha256": row["execution_stack_sha256"],
                "model_manifest_sha256": roster["model_manifest_sha256"],
                "roster_sha256": roster["roster_sha256"],
                "wall_time_seconds": 0.01,
                "levels": levels,
            }
        )
    return traces
