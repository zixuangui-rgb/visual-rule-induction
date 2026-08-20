from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import (
    PROTOCOL_ID,
    ContractError,
    file_sha256,
    panel_arms,
    scientific_config_sha256,
    stable_domain_seed,
)
from .data import load_roots
from .env import (
    TargetColor,
    initial_state,
    layout_from_dict,
    plan_to_intent,
    reached_goal,
    state_to_dict,
    status_for_state,
    step,
    transition_kind,
    update_public_posterior,
)
from .policies import PolicyContext, decide, public_state_key


def _row_id(parts: Sequence[object]) -> str:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _registered_instances(config: Mapping[str, Any], arm: str) -> tuple[tuple[int, str], ...]:
    policies = config["policies"]
    if arm == "scripted_v33":
        return tuple(
            (index, order) for index, order in enumerate(policies["scripted_probe_orders"])
        )
    if arm == "random_legal_cycle_safe":
        return tuple(
            (index, "not_applicable") for index in range(int(policies["random_repetitions"]))
        )
    return ((0, "not_applicable"),)


def expected_rows_per_root(config: Mapping[str, Any], panel: str) -> int:
    priors = config["design"]["panels"][panel]["priors_p_green"]
    twins = config["design"]["target_twins"]
    instances = sum(len(_registered_instances(config, arm)) for arm in panel_arms(config, panel))
    return len(priors) * len(twins) * instances


def _episode(
    config: Mapping[str, Any],
    *,
    root: Mapping[str, Any],
    level: Mapping[str, Any],
    arm: str,
    target: TargetColor,
    prior: tuple[float, float],
    belief: tuple[float, float],
    repetition: int,
    scripted_order: str,
) -> tuple[dict[str, Any], tuple[float, float]]:
    layout = layout_from_dict(level["layout"])
    state = initial_state(layout)
    action_cap = int(root["shared_per_level_action_cap"])
    visited = {public_state_key(state)}
    trace: list[dict[str, Any]] = []
    committed_intent: TargetColor | None = None
    first_intent: str | None = None
    first_feedback_action: int | None = None
    wrong_goal_entries = 0
    blocked_or_noop = 0
    invalid_actions = 0
    initial_belief = belief

    for step_index in range(action_cap):
        context = PolicyContext(
            root_id=str(root["root_id"]),
            panel=str(root["panel"]),
            level_index=int(level["level_index"]),
            layout=layout,
            state=state,
            belief=belief,
            visited_public_states=frozenset(visited),
            step_index=step_index,
            repetition=repetition,
            random_seed=int(config["randomization"]["random_policy_seed"]),
            scripted_order=None if scripted_order == "not_applicable" else scripted_order,
            committed_intent=committed_intent,
        )
        decision = decide(
            arm,
            context,
            privileged_target=target if arm == "oracle_target" else None,
        )
        if first_intent is None:
            first_intent = decision.intent.value
        before_state = state
        before_belief = belief
        visited_before = frozenset(visited)
        successor = step(layout, state, decision.action, target)
        status = status_for_state(successor)
        reached = reached_goal(layout, state, successor)
        kind = transition_kind(layout, state, decision.action, successor, target)
        if successor == state:
            blocked_or_noop += 1
        if decision.action.name not in config["task"]["actions"]:
            invalid_actions += 1

        if reached is not None:
            if first_feedback_action is None:
                first_feedback_action = step_index + 1
            wrong_goal_entries += int(status == "CONTINUE")
            committed_intent = None
        else:
            committed_intent = decision.intent

        if arm != "no_feedback_update":
            belief = update_public_posterior(belief, reached=reached, status=status)
        state = successor
        visited.add(public_state_key(state))
        trace.append(
            {
                "step_index": step_index,
                "real": True,
                "planner_request": {
                    "public_state": state_to_dict(before_state),
                    "belief": list(before_belief),
                    "visited_public_states": [list(value) for value in sorted(visited_before)],
                    "candidate_intents": list(config["policies"]["common_candidate_intents"]),
                },
                "candidate_evaluations": decision.candidate_evaluations,
                "selected_by": decision.selected_by,
                "chosen_intent": decision.intent.value,
                "action": decision.action.name,
                "state_before": state_to_dict(before_state),
                "state_after": state_to_dict(successor),
                "event_kind": kind,
                "reached_goal": None if reached is None else reached.value,
                "status": status,
                "belief_before": list(before_belief),
                "belief_after": list(belief),
            }
        )
        if successor.terminated:
            break

    success = bool(state.terminated)
    actions = len(trace)
    return (
        {
            "level_index": int(level["level_index"]),
            "layout_id": str(level["layout_id"]),
            "success": success,
            "actions": actions,
            "capped_cost": actions if success else action_cap,
            "action_cap": action_cap,
            "first_intent": first_intent,
            "first_decisive_feedback_action": first_feedback_action,
            "wrong_goal_entries": wrong_goal_entries,
            "blocked_or_noop": blocked_or_noop,
            "invalid_actions": invalid_actions,
            "belief_initial": list(initial_belief),
            "belief_final": list(belief),
            "failure_code": None if success else "ACTION_CAP_EXHAUSTED",
            "trace": trace,
        },
        belief,
    )


def run_dyad_row(
    config: Mapping[str, Any],
    root: Mapping[str, Any],
    *,
    arm: str,
    target: TargetColor | str,
    p_green: float,
    repetition: int = 0,
    scripted_order: str = "not_applicable",
) -> dict[str, Any]:
    if arm not in panel_arms(config, str(root["panel"])):
        raise ContractError(f"arm {arm} is not registered for panel {root['panel']}")
    target = TargetColor(target)
    prior = (float(p_green), 1.0 - float(p_green))
    if float(p_green) not in tuple(root["priors_p_green"]):
        raise ContractError("unregistered root prior variant")
    belief = (0.5, 0.5) if arm == "prior_blind" else prior
    level_rows = []
    for level in root["levels"]:
        if int(level["level_index"]) == 2 and arm == "level_reset":
            belief = prior
        level_row, belief = _episode(
            config,
            root=root,
            level=level,
            arm=arm,
            target=target,
            prior=prior,
            belief=belief,
            repetition=repetition,
            scripted_order=scripted_order,
        )
        level_rows.append(level_row)

    oracle_actions = 0
    for level in root["levels"]:
        layout = layout_from_dict(level["layout"])
        oracle_actions += len(plan_to_intent(layout, initial_state(layout), target))
    actual_actions = sum(int(level["actions"]) for level in level_rows)
    dyad_cap = int(root["shared_per_level_action_cap"]) * len(root["levels"])
    joint_success = all(bool(level["success"]) for level in level_rows)
    if joint_success and dyad_cap > oracle_actions:
        efficiency = max(
            0.0,
            min(1.0, 1.0 - (actual_actions - oracle_actions) / (dyad_cap - oracle_actions)),
        )
    else:
        efficiency = 1.0 if joint_success and actual_actions <= oracle_actions else 0.0
    key = (
        root["panel"],
        root["split"],
        root["root_id"],
        p_green,
        target.value,
        arm,
        repetition,
        scripted_order,
    )
    return {
        "protocol_id": PROTOCOL_ID,
        "schema_version": "stage01-dyad-run-v1",
        "row_id": _row_id(key),
        "panel": root["panel"],
        "split": root["split"],
        "root_id": root["root_id"],
        "dyad_id": root["dyad_id"],
        "factor_cell": root["factor_cell"],
        "p_green": float(p_green),
        "target": target.value,
        "target_weight_within_prior": float(p_green)
        if target is TargetColor.GREEN
        else 1.0 - float(p_green),
        "prior_variant_weight": 1.0 / len(root["priors_p_green"]),
        "arm": arm,
        "repetition": int(repetition),
        "scripted_order": scripted_order,
        "shared_per_level_action_cap": int(root["shared_per_level_action_cap"]),
        "dyad_action_cap": dyad_cap,
        "oracle_actions": oracle_actions,
        "actual_actions": actual_actions,
        "joint_success": joint_success,
        "l1_success": bool(level_rows[0]["success"]),
        "l2_success": bool(level_rows[1]["success"]),
        "l1_capped_cost": int(level_rows[0]["capped_cost"]),
        "l2_capped_cost": int(level_rows[1]["capped_cost"]),
        "efficiency": efficiency,
        "levels": level_rows,
    }


def iter_registered_rows(
    config: Mapping[str, Any],
    root: Mapping[str, Any],
) -> Iterator[dict[str, Any]]:
    arms = list(panel_arms(config, str(root["panel"])))
    rng = random.Random(
        stable_domain_seed(
            int(config["randomization"]["arm_order_seed"]),
            root["panel"],
            root["split"],
            root["root_id"],
        )
    )
    rng.shuffle(arms)
    for p_green in root["priors_p_green"]:
        for target in config["design"]["target_twins"]:
            for arm in arms:
                for repetition, order in _registered_instances(config, arm):
                    yield run_dyad_row(
                        config,
                        root,
                        arm=arm,
                        target=target,
                        p_green=float(p_green),
                        repetition=repetition,
                        scripted_order=order,
                    )


def write_rows(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    opener = gzip.open if destination.suffix == ".gz" else open
    mode = "wt"
    count = 0
    with opener(temporary, mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True, separators=(",", ":")))
            handle.write("\n")
            count += 1
    temporary.replace(destination)
    digest = file_sha256(destination)
    return {"path": str(destination), "rows": count, "sha256": digest}


def read_rows(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    rows = []
    for value in paths:
        path = Path(value)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def run_partition(
    config: Mapping[str, Any],
    panel: str,
    split: str,
    *,
    output: str | Path,
    base: str | Path | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    root_limit: int | None = None,
) -> dict[str, Any]:
    if shard_count <= 0 or not 0 <= shard_index < shard_count:
        raise ContractError("invalid shard index/count")
    roots = sorted(load_roots(panel, split, base=base), key=lambda row: str(row["root_id"]))
    roots = [root for index, root in enumerate(roots) if index % shard_count == shard_index]
    if root_limit is not None:
        if root_limit <= 0:
            raise ContractError("root_limit must be positive")
        roots = roots[:root_limit]
    receipt = write_rows(
        output,
        (row for root in roots for row in iter_registered_rows(config, root)),
    )
    receipt.update(
        {
            "protocol_id": PROTOCOL_ID,
            "config_sha256": scientific_config_sha256(config),
            "panel": panel,
            "split": split,
            "root_dyads": len(roots),
            "expected_rows_per_root": expected_rows_per_root(config, panel),
            "shard_index": shard_index,
            "shard_count": shard_count,
            "root_limit": root_limit,
        }
    )
    return receipt


def replay_row(config: Mapping[str, Any], root: Mapping[str, Any], row: Mapping[str, Any]) -> None:
    """Recompute every registered scientific field and fail closed on drift.

    Replaying only the saved primitive transitions is insufficient because a
    tampered summary score or candidate utility could otherwise survive.  The
    reference replay therefore reruns the deterministic row from its registered
    identity, then compares every generated field recursively.  Extra top-level
    storage metadata is tolerated, but it is never consumed by the scorer.
    """

    expected = run_dyad_row(
        config,
        root,
        arm=str(row["arm"]),
        target=TargetColor(str(row["target"])),
        p_green=float(row["p_green"]),
        repetition=int(row["repetition"]),
        scripted_order=str(row["scripted_order"]),
    )
    missing = [key for key in expected if key not in row]
    if missing:
        raise ContractError(f"replay row is missing registered fields: {missing}")
    for key, value in expected.items():
        if row[key] != value:
            raise ContractError(f"recomputed row mismatch at top-level field: {key}")


def root_index(
    panel: str, split: str, *, base: str | Path | None = None
) -> dict[str, dict[str, Any]]:
    return {str(root["root_id"]): root for root in load_roots(panel, split, base=base)}
