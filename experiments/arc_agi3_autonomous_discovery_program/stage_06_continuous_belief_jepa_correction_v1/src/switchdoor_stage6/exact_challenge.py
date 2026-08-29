"""Model-free continuous challenge proving that the frozen task has correction headroom."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from switchdoor_ab.contracts import TypedRule
from switchdoor_ab.planning import movement_plan, shortest_plan_from_state
from switchdoor_three_level.model import Action, Rule, SwitchMapping, initial_state, step
from switchdoor_three_level.solver import shortest_plan

from .config import load_config, scientific_config_sha256
from .contracts import ContractError
from .population import build_stage6_registry, materialize_stage6_root, prior_assignment


def _typed(mapping: SwitchMapping) -> TypedRule:
    return TypedRule.SAME_COLOR if mapping is SwitchMapping.SAME_COLOR else TypedRule.CROSS_COLOR


def _mapping(value: str) -> SwitchMapping:
    return SwitchMapping.SAME_COLOR if value == "SAME_COLOR" else SwitchMapping.CROSS_COLOR


def _cost_one(
    *, root_id: str, mapping: SwitchMapping, lineage_id: str, update_enabled: bool
) -> int:
    root = materialize_stage6_root(root_id)
    specs = tuple(level.spec for level in root.levels)
    assignment = prior_assignment(root_id, lineage_id)
    planning_rule = _mapping(assignment.map_rule)
    verified: TypedRule | None = None
    total = 0
    failed = False
    for level_index, spec in enumerate(specs):
        oracle = shortest_plan(spec, Rule(mapping))
        if oracle is None or not oracle:
            raise ContractError("exact challenge received an unsolvable registered level")
        cap = int(load_config()["design"]["action_cap"]["multiplier"]) * len(oracle)
        if failed:
            total += cap
            continue
        state = initial_state(spec)
        probed = False
        completed = False
        for _step_index in range(1, cap + 1):
            if level_index == 0:
                route = movement_plan(spec, state, spec.goal)
                if route is None:
                    raise ContractError("diagnostic goal route disappeared")
                at_red = state.agent == spec.red_switch
                action = Action.INTERACT if at_red and not probed else route[0]
                if action is Action.INTERACT:
                    probed = True
            else:
                direct = movement_plan(spec, state, spec.goal)
                if direct:
                    action = direct[0]
                else:
                    typed = verified or _typed(planning_rule)
                    plan = shortest_plan_from_state(spec, state, typed)
                    if not plan:
                        raise ContractError("exact challenge policy found no plan")
                    action = plan[0]
            before = state
            state = step(spec, state, action, Rule(mapping))
            informative = (
                before.red_door_open != state.red_door_open
                or before.blue_door_open != state.blue_door_open
            )
            if update_enabled and informative:
                verified = _typed(mapping)
            total += 1
            if state.terminated:
                completed = True
                break
        if not completed:
            failed = True
            # Actions already consumed up to cap; later levels receive their cap.
    return total


def exact_headroom_rows() -> list[dict[str, Any]]:
    """Average nested mapping/lineage repeats before returning one row per root."""

    mappings = (SwitchMapping.SAME_COLOR, SwitchMapping.CROSS_COLOR)
    lineages = tuple(row["lineage_id"] for row in load_config()["population"]["lineages"])
    rows: list[dict[str, Any]] = []
    for root in build_stage6_registry():
        online: list[int] = []
        reactive: list[int] = []
        for mapping in mappings:
            for lineage_id in lineages:
                online.append(
                    _cost_one(
                        root_id=root.root_id,
                        mapping=mapping,
                        lineage_id=str(lineage_id),
                        update_enabled=True,
                    )
                )
                reactive.append(
                    _cost_one(
                        root_id=root.root_id,
                        mapping=mapping,
                        lineage_id=str(lineage_id),
                        update_enabled=False,
                    )
                )
        online_mean = sum(online) / len(online)
        reactive_mean = sum(reactive) / len(reactive)
        rows.append(
            {
                "schema": "switchdoor-stage6-exact-challenge-v1",
                "protocol_id": load_config()["protocol_id"],
                "scientific_config_sha256": scientific_config_sha256(),
                "root_id": root.root_id,
                "prior_stratum": root.prior_stratum,
                "exact_reactive_cost": reactive_mean,
                "exact_online_cost": online_mean,
                "paired_difference": reactive_mean - online_mean,
            }
        )
    return rows


def audit_exact_challenge() -> dict[str, Any]:
    """Prove the registered continuous task has root-level correction headroom."""

    rows = exact_headroom_rows()
    root_values = {str(row["root_id"]): float(row["paired_difference"]) for row in rows}
    root_strata = {str(row["root_id"]): str(row["prior_stratum"]) for row in rows}
    if (
        len(rows) != 64
        or len(root_values) != 64
        or any(value <= 0 for value in root_values.values())
    ):
        raise ContractError("exact continuous challenge lacks positive per-root headroom")
    from .scoring import stratified_root_bootstrap

    config = load_config()["statistics"]
    summary = stratified_root_bootstrap(
        root_values,
        root_strata,
        draws=int(config["bootstrap_draws"]),
        seed=int(config["exact_bootstrap_seed"]),
    )
    if summary["estimate"] <= 0 or summary["ci95"][0] <= 0:
        raise ContractError("exact continuous challenge headroom is not qualified")
    return {
        "schema": "switchdoor-stage6-exact-challenge-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "status": "STAGE6_EXACT_CHALLENGE_VALID",
        "independent_roots": 64,
        "all_root_differences_positive": True,
        "root_first_estimate": summary["estimate"],
        "root_first_ci95": summary["ci95"],
        "ci_lower_gt_zero": True,
        "formal_arm": False,
        "model_result": False,
        "used_for_root_selection": False,
    }


def jsonl_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    from .contracts import canonical_json_bytes

    return b"".join(canonical_json_bytes(row) + b"\n" for row in rows)


__all__ = ["audit_exact_challenge", "exact_headroom_rows", "jsonl_bytes"]
