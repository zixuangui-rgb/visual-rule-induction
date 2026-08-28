from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

from .common import (
    ContractError,
    experiment_root,
    paths,
    read_jsonl,
    sha256_file,
    write_json,
)
from .data import (
    MOVE_ACTIONS,
    MOVE_DELTAS,
    assigned_cell,
    verify_evidence,
    verify_prior_isolation,
)
from .dataset import load_confirmation
from .dependency import bootstrap_j1, j2a_root, verify_dependencies
from .freeze import (
    _validate_dependency_snapshot,
    _validate_protocol_config,
    verify_freeze,
)


def _walk_numbers(value: Any, location: str = "$") -> Iterable[tuple[str, float]]:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        yield location, float(value)
        return
    if isinstance(value, Mapping):
        for key, nested in value.items():
            yield from _walk_numbers(nested, f"{location}.{key}")
        return
    if isinstance(value, list):
        for index, nested in enumerate(value):
            yield from _walk_numbers(nested, f"{location}[{index}]")


def _require_finite(value: Any, *, name: str) -> None:
    nonfinite = [
        location
        for location, number in _walk_numbers(value)
        if not math.isfinite(number)
    ]
    if nonfinite:
        raise ContractError(f"{name} contains non-finite numbers: {nonfinite}")


def _performance_gate_values(
    value: Any, location: str = "$"
) -> Iterable[tuple[str, Any]]:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            child = f"{location}.{key}"
            if key == "performance_gate":
                yield child, nested
            yield from _performance_gate_values(nested, child)
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            yield from _performance_gate_values(
                nested, f"{location}[{index}]"
            )


def _require_no_performance_gate(value: Any, *, name: str) -> None:
    invalid = [
        location
        for location, gate in _performance_gate_values(value)
        if gate is not None
    ]
    if invalid:
        raise ContractError(f"{name} defines a performance gate: {invalid}")


def _expected_records(config: dict[str, Any]) -> dict[str, tuple[str, int]]:
    return {
        f"{condition}__{int(seed)}": (str(condition), int(seed))
        for condition in config["models"]["checkpoint_conditions"]
        for seed in config["models"]["checkpoint_seeds"]
    }


def _checkpoint_path(root: Path, condition: str, seed: int) -> Path:
    return (
        j2a_root(root)
        / "artifacts/checkpoints"
        / condition
        / f"seed_{seed}.pt"
    )


def _validate_record(
    *,
    root: Path,
    config: dict[str, Any],
    key: str,
    record: dict[str, Any],
    condition: str,
    seed: int,
    expected_digest: str,
) -> None:
    expected_history = condition == "history"
    if (
        record.get("protocol_id") != config["protocol_id"]
        or record.get("split") != "confirmation"
        or record.get("condition") != condition
        or record.get("condition_role")
        != ("primary" if condition == "query_only" else "secondary")
        or int(record.get("seed", -1)) != seed
        or record.get("history") is not expected_history
        or int(record.get("root_count", -1)) != 128
        or int(record.get("action_quartet_count", -1)) != 128
        or record.get("no_j2b_training") is not True
        or record.get("all_outputs_finite") is not True
        or record.get("performance_gate", "missing") is not None
    ):
        raise ContractError(f"evaluation record identity differs: {key}")
    path = _checkpoint_path(root, condition, seed)
    if (
        not path.is_file()
        or sha256_file(path) != expected_digest
        or record.get("checkpoint_sha256") != expected_digest
        or record.get("checkpoint_path")
        != str(path.relative_to(root.parent))
    ):
        raise ContractError(f"evaluation checkpoint identity differs: {key}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        int(record.get("selected_step", -1))
        != int(checkpoint.get("selected_step", -2))
        or not math.isclose(
            float(record.get("residual_scale", float("nan"))),
            float(checkpoint.get("residual_scale", float("nan"))),
            rel_tol=0.0,
            abs_tol=1e-15,
        )
    ):
        raise ContractError(
            f"evaluation did not use frozen checkpoint metadata: {key}"
        )
    primary = record.get("primary")
    normal = record.get("normal_metrics")
    controls = record.get("controls")
    if (
        not isinstance(primary, dict)
        or not isinstance(normal, dict)
        or not isinstance(controls, dict)
    ):
        raise ContractError(f"evaluation metrics missing: {key}")
    centered = primary.get("root_macro_centered_four_move_r2")
    baseline = primary.get("action_ignored_baseline")
    ci95 = primary.get("ci95")
    if (
        isinstance(centered, bool)
        or not isinstance(centered, (int, float))
        or baseline != 0
        or not isinstance(ci95, list)
        or len(ci95) != 2
    ):
        raise ContractError(f"primary metric contract differs: {key}")
    collapsed = controls.get("collapsed")
    opposite = controls.get("opposite")
    oracle = controls.get("oracle")
    order = controls.get("action_order_invariance")
    if (
        not isinstance(collapsed, dict)
        or not isinstance(opposite, dict)
        or not isinstance(oracle, dict)
        or not isinstance(order, dict)
    ):
        raise ContractError(f"required action controls missing: {key}")
    collapsed_score = collapsed.get("root_macro_centered_four_move_r2")
    oracle_score = oracle.get("root_macro_centered_four_move_r2")
    tolerances = config["evaluation"]["numerical_tolerances"]
    collapsed_tolerance = float(tolerances["collapsed_centered_r2_abs"])
    order_tolerance = float(tolerances["action_order_max_abs_difference"])
    recorded_collapsed_tolerance = controls.get(
        "collapsed_centered_r2_abs_tolerance"
    )
    if (
        isinstance(collapsed_score, bool)
        or not isinstance(collapsed_score, (int, float))
        or recorded_collapsed_tolerance != collapsed_tolerance
        or abs(float(collapsed_score)) > collapsed_tolerance
    ):
        raise ContractError(f"collapsed-action control is not zero: {key}")
    if (
        isinstance(oracle_score, bool)
        or not isinstance(oracle_score, (int, float))
        or abs(float(oracle_score) - 1.0) > 1e-12
    ):
        raise ContractError(f"oracle four-MOVE control is not one: {key}")
    order_difference = order.get("max_abs_difference")
    if (
        not isinstance(order.get("exact_equal"), bool)
        or isinstance(order_difference, bool)
        or not isinstance(order_difference, (int, float))
        or order.get("frozen_tolerance") != order_tolerance
        or order.get("within_frozen_tolerance") is not True
        or abs(float(order_difference)) > order_tolerance
    ):
        raise ContractError(f"action-order invariance failed: {key}")
    _require_finite(record, name=f"record {key}")
    _require_no_performance_gate(record, name=f"record {key}")


def audit_source(base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = _validate_protocol_config(root)
    snapshot = verify_dependencies(root, write_snapshot=False)
    _validate_dependency_snapshot(root, config, snapshot)
    source_files = sorted((root / "src").rglob("*.py"))
    if not source_files:
        raise ContractError("J2b source package is empty")
    result = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_contract": "pass",
        "dependency_identity": "pass",
        "j2a_checkpoint_count": len(snapshot["j2a_checkpoints"]),
        "python_source_file_count": len(source_files),
        "confirmation_root_denominator": int(config["data"]["root_count"]),
        "direction_x_rule_cell_quota": int(
            config["data"]["roots_per_direction_x_rule_cell"]
        ),
        "zero_j2b_training": True,
        "no_performance_gate": True,
        "performance_gate": None,
    }
    return result


def _frame_state(j1_data: Any, row: Mapping[str, Any]) -> Any:
    payload = row.get("state")
    if not isinstance(payload, Mapping) or set(payload) != {
        "agent",
        "red_door_open",
        "blue_door_open",
        "terminated",
    }:
        raise ContractError("confirmation frame state schema differs")
    agent = payload.get("agent")
    if (
        not isinstance(agent, list)
        or len(agent) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in agent)
        or not isinstance(payload.get("red_door_open"), bool)
        or not isinstance(payload.get("blue_door_open"), bool)
        or not isinstance(payload.get("terminated"), bool)
    ):
        raise ContractError("confirmation frame state value differs")
    return j1_data.WorldState(
        agent=(int(agent[0]), int(agent[1])),
        red_door_open=bool(payload["red_door_open"]),
        blue_door_open=bool(payload["blue_door_open"]),
        terminated=bool(payload["terminated"]),
    )


def _independent_oracle_replay(
    root: Path, config: dict[str, Any]
) -> dict[str, int]:
    j1_data, _, _ = bootstrap_j1(root)
    root_rows = read_jsonl(paths(root)["roots"] / "confirmation.jsonl")
    frame_rows = read_jsonl(paths(root)["frames"] / "confirmation.jsonl")
    episodes = read_jsonl(paths(root)["episodes"] / "confirmation.jsonl")
    expected = int(config["data"]["root_count"])
    roots = {str(row.get("root_id")): row for row in root_rows}
    frames = {str(row.get("frame_id")): row for row in frame_rows}
    if (
        len(root_rows) != expected
        or len(roots) != expected
        or len(episodes) != expected
        or len(frames) != len(frame_rows)
    ):
        raise ContractError("oracle-replay manifest denominator differs")
    referenced_frames: set[str] = set()
    replayed_roots: set[str] = set()
    support_transition_count = 0
    move_transition_count = 0

    def observed_state(frame_id: Any, root_id: str, spec: Any) -> Any:
        key = str(frame_id)
        row = frames.get(key)
        if row is None or str(row.get("root_id")) != root_id:
            raise ContractError("episode frame/root identity differs")
        state = _frame_state(j1_data, row)
        try:
            j1_data.validate_state(spec, state)
        except ValueError as error:
            raise ContractError("manifest contains an invalid world state") from error
        referenced_frames.add(key)
        return state

    for episode in episodes:
        root_id = str(episode.get("root_id"))
        if root_id in replayed_roots or root_id not in roots:
            raise ContractError("root does not have exactly one replay episode")
        replayed_roots.add(root_id)
        root_row = roots[root_id]
        direction = str(episode.get("direction"))
        rule_id = str(episode.get("rule_id_scorer_only"))
        if (
            direction != str(root_row.get("assigned_direction"))
            or rule_id != str(root_row.get("assigned_rule_id"))
            or direction not in config["data"]["query_directions"]
            or rule_id not in config["data"]["rule_ids"]
            or episode.get("reset_between_support_and_query") is not True
        ):
            raise ContractError("oracle-replay root/episode assignment differs")
        spec = j1_data.world_spec_from_dict(root_row["world_spec"])
        try:
            spec.validate()
        except ValueError as error:
            raise ContractError(
                "oracle-replay world specification is invalid"
            ) from error
        if str(root_row.get("visible_orbit_hash")) != (
            j1_data.visual_orbit_hash(spec)
        ):
            raise ContractError("manifest visible-orbit hash differs from world spec")
        rule = next(
            (candidate for candidate in j1_data.RULES if candidate.rule_id == rule_id),
            None,
        )
        if rule is None:
            raise ContractError("oracle-replay rule is unknown")
        support_position = (
            spec.red_switch
            if direction == "red_to_blue"
            else spec.blue_switch
        )
        query_position = (
            spec.blue_switch
            if direction == "red_to_blue"
            else spec.red_switch
        )
        support = episode.get("support")
        if (
            not isinstance(support, list)
            or len(support) != 2
            or any(row.get("action") != "interact" for row in support)
            or support[0].get("after_frame_id")
            != support[1].get("before_frame_id")
        ):
            raise ContractError("oracle-replay support chain differs")
        h0 = j1_data.WorldState(agent=support_position)
        h1 = j1_data.step(spec, h0, j1_data.Action.INTERACT, rule)
        h2 = j1_data.step(spec, h1, j1_data.Action.INTERACT, rule)
        observed_support = (
            observed_state(support[0].get("before_frame_id"), root_id, spec),
            observed_state(support[0].get("after_frame_id"), root_id, spec),
            observed_state(support[1].get("after_frame_id"), root_id, spec),
        )
        if observed_support != (h0, h1, h2):
            raise ContractError("support frame state differs from oracle replay")
        compatible: list[str] = []
        for candidate in j1_data.RULES:
            candidate_h1 = j1_data.step(
                spec, h0, j1_data.Action.INTERACT, candidate
            )
            candidate_h2 = j1_data.step(
                spec, candidate_h1, j1_data.Action.INTERACT, candidate
            )
            if (candidate_h1, candidate_h2) == (h1, h2):
                compatible.append(candidate.rule_id)
        if (
            compatible != [rule_id]
            or episode.get("compatible_rule_ids_scorer_only") != [rule_id]
        ):
            raise ContractError("support does not uniquely identify its rule")
        support_transition_count += 2

        query = episode.get("query")
        if not isinstance(query, Mapping) or query.get("phase") != 0:
            raise ContractError("oracle-replay query is not q0")
        q0 = j1_data.WorldState(agent=query_position)
        current = observed_state(
            query.get("current_frame_id"), root_id, spec
        )
        if (
            current != q0
            or current.red_door_open
            or current.blue_door_open
            or current.terminated
            or current.agent != query_position
        ):
            raise ContractError("query frame is not the declared closed-door q0")
        targets = query.get("move_target_frame_ids_by_action")
        declared_destinations = root_row.get("query_move_destinations")
        if (
            not isinstance(targets, Mapping)
            or set(targets) != set(MOVE_ACTIONS)
            or not isinstance(declared_destinations, Mapping)
            or set(declared_destinations) != set(MOVE_ACTIONS)
        ):
            raise ContractError("oracle-replay four-action mapping differs")
        special_or_blocked = set(spec.walls) | {
            spec.red_switch,
            spec.blue_switch,
            spec.red_door,
            spec.blue_door,
            spec.goal,
            spec.agent_start,
        }
        target_ids: set[str] = set()
        target_states: set[Any] = set()
        for action_name in MOVE_ACTIONS:
            action = j1_data.Action(action_name)
            target = j1_data.step(spec, q0, action, rule)
            observed_target = observed_state(
                targets[action_name], root_id, spec
            )
            dr, dc = MOVE_DELTAS[action_name]
            expected_agent = q0.agent[0] + dr, q0.agent[1] + dc
            declared_agent = tuple(declared_destinations[action_name])
            if (
                observed_target != target
                or target.agent != expected_agent
                or target.agent != declared_agent
                or target.agent in special_or_blocked
                or abs(target.agent[0] - q0.agent[0])
                + abs(target.agent[1] - q0.agent[1])
                != 1
                or target.red_door_open != q0.red_door_open
                or target.blue_door_open != q0.blue_door_open
                or target.terminated
            ):
                raise ContractError("MOVE frame state differs from oracle replay")
            target_ids.add(str(targets[action_name]))
            target_states.add(target)
            move_transition_count += 1
        if len(target_ids) != 4 or len(target_states) != 4:
            raise ContractError("four oracle MOVE targets are not distinct")

    if replayed_roots != set(roots):
        raise ContractError("not every J2b root was independently replayed")
    if referenced_frames != set(frames):
        raise ContractError("confirmation frame manifest contains orphan frames")
    return {
        "roots_replayed": len(replayed_roots),
        "support_transitions_replayed": support_transition_count,
        "move_transitions_replayed": move_transition_count,
        "unique_frames_referenced": len(referenced_frames),
    }


def _validate_confirmation(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    evidence = verify_evidence(root)
    prior = verify_prior_isolation(root)
    confirmation = load_confirmation(
        device="cpu", base=root, verify_hashes=True
    )
    expected = int(config["data"]["root_count"])
    if (
        len(confirmation.roots) != expected
        or len(confirmation.episodes) != expected
        or confirmation.size != expected
        or tuple(confirmation.targets.shape) != (expected, 4)
    ):
        raise ContractError("J2b confirmation denominator differs")
    schedule: Counter[tuple[str, str]] = Counter()
    generation_indices: list[int] = []
    for root_row in confirmation.roots.values():
        index = int(root_row.get("generation_index", -1))
        generation_indices.append(index)
        observed = (
            str(root_row.get("assigned_direction")),
            str(root_row.get("assigned_rule_id")),
        )
        if index < 0 or assigned_cell(index) != observed:
            raise ContractError("J2b pre-layout assignment schedule differs")
        schedule[observed] += 1
    if (
        len(set(generation_indices)) != expected
        or set(generation_indices) != set(range(expected))
    ):
        raise ContractError(
            "J2b accepted generation_index set is not exactly range(128)"
        )
    quota = int(config["data"]["roots_per_direction_x_rule_cell"])
    expected_schedule = Counter(
        {
            (str(direction), str(rule)): quota
            for direction in config["data"]["query_directions"]
            for rule in config["data"]["rule_ids"]
        }
    )
    if schedule != expected_schedule:
        raise ContractError("J2b direction x rule cell counts differ")
    if (
        prior.get("overlap") != 0
        or prior.get("exact_png_overlap") != 0
        or prior.get("j2b_roots") != expected
        or evidence.get("protocol_id") != config["protocol_id"]
        or evidence.get("split") != "confirmation"
        or int(evidence.get("unique_frame_ids", -1))
        != len(confirmation.frame_ids)
    ):
        raise ContractError("J2b confirmation evidence identity differs")
    data_audit_path = root / "data/audits/confirmation.json"
    if not data_audit_path.is_file():
        raise ContractError("J2b confirmation construction audit is missing")
    construction = json.loads(data_audit_path.read_text(encoding="utf-8"))
    expected_cells = {
        f"{direction}__{rule}": quota
        for direction in config["data"]["query_directions"]
        for rule in config["data"]["rule_ids"]
    }
    if (
        construction.get("protocol_id") != config["protocol_id"]
        or int(construction.get("roots", -1)) != expected
        or int(construction.get("episodes", -1)) != expected
        or int(construction.get("action_quartets", -1)) != expected
        or int(construction.get("real_move_rows", -1)) != expected * 4
        or construction.get("direction_x_rule_counts") != expected_cells
        or construction.get("all_four_branches_share_support_and_current")
        is not True
        or construction.get("all_targets_generated_by_oracle_step") is not True
        or construction.get("all_moves_succeeded_and_targets_are_distinct")
        is not True
        or construction.get("performance_gate", "missing") is not None
    ):
        raise ContractError("J2b confirmation construction audit differs")
    oracle_replay = _independent_oracle_replay(root, config)
    return {
        "roots": expected,
        "episodes": expected,
        "action_quartets": expected,
        "real_move_rows": expected * 4,
        "unique_frames": len(confirmation.frame_ids),
        "direction_x_rule_counts": dict(sorted(expected_cells.items())),
        "prior_orbit_isolation": prior,
        "independent_oracle_replay": oracle_replay,
    }


def audit_final(base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = _validate_protocol_config(root)
    freeze = verify_freeze(root)
    snapshot = verify_dependencies(root, write_snapshot=False)
    _validate_dependency_snapshot(root, config, snapshot)
    confirmation_summary = _validate_confirmation(root, config)
    expected = _expected_records(config)
    summary_path = paths(root)["evaluation"] / "confirmation_summary.json"
    if not summary_path.is_file():
        raise ContractError("J2b confirmation summary is missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = summary.get("records")
    if not isinstance(records, dict) or set(records) != set(expected):
        raise ContractError("J2b six-model result set differs")
    if (
        summary.get("protocol_id") != config["protocol_id"]
        or summary.get("split") != "confirmation"
        or int(summary.get("root_count", -1)) != 128
        or int(summary.get("action_quartet_count", -1)) != 128
        or summary.get("primary_condition") != "query_only"
        or summary.get("six_frozen_j2a_checkpoints_scored") is not True
        or summary.get("no_j2b_training") is not True
        or int(summary.get("j2b_parameter_updates", -1)) != 0
        or summary.get("checkpoint_or_seed_selection") is not False
        or summary.get("performance_gate", "missing") is not None
    ):
        raise ContractError("J2b evaluation summary identity differs")
    condition_summaries = summary.get("condition_summaries")
    if (
        not isinstance(condition_summaries, dict)
        or set(condition_summaries) != {"query_only", "history"}
    ):
        raise ContractError("J2b condition summary set differs")
    if (
        not isinstance(condition_summaries["query_only"], dict)
        or not isinstance(condition_summaries["history"], dict)
        or condition_summaries["query_only"].get("role") != "primary"
        or condition_summaries["history"].get("role") != "secondary"
    ):
        raise ContractError("J2b condition summary roles differ")
    for key, (condition, seed) in expected.items():
        record_path = (
            paths(root)["evaluation"] / "confirmation" / f"{key}.json"
        )
        if not record_path.is_file():
            raise ContractError(f"J2b per-model result missing: {key}")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if records[key] != record:
            raise ContractError(
                f"summary/per-model result mismatch for {key}"
            )
        checkpoint = _checkpoint_path(root, condition, seed)
        snapshot_key = str(checkpoint.relative_to(root.parent))
        expected_digest = snapshot["j2a_checkpoints"].get(snapshot_key)
        if not isinstance(expected_digest, str):
            raise ContractError(f"checkpoint absent from snapshot: {key}")
        _validate_record(
            root=root,
            config=config,
            key=key,
            record=record,
            condition=condition,
            seed=seed,
            expected_digest=expected_digest,
        )
    for condition in config["models"]["checkpoint_conditions"]:
        expected_per_seed = {
            str(int(seed)): float(
                records[f"{condition}__{int(seed)}"]["primary"][
                    "root_macro_centered_four_move_r2"
                ]
            )
            for seed in config["models"]["checkpoint_seeds"]
        }
        condition_summary = condition_summaries[str(condition)]
        observed_per_seed = condition_summary.get(
            "per_seed_root_macro_centered_four_move_r2"
        )
        if observed_per_seed != expected_per_seed:
            raise ContractError(
                f"condition/per-record seed scores differ: {condition}"
            )
        expected_mean = sum(expected_per_seed.values()) / len(
            expected_per_seed
        )
        observed_mean = condition_summary.get(
            "mean_of_three_seed_root_macro_centered_four_move_r2"
        )
        ci95 = condition_summary.get(
            "ci95_root_bootstrap_of_three_seed_mean"
        )
        if (
            isinstance(observed_mean, bool)
            or not isinstance(observed_mean, (int, float))
            or not math.isclose(
                float(observed_mean),
                expected_mean,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or not isinstance(ci95, list)
            or len(ci95) != 2
        ):
            raise ContractError(
                f"condition summary aggregate differs: {condition}"
            )
    _require_finite(summary, name="confirmation summary")
    _require_no_performance_gate(summary, name="confirmation summary")
    result = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "scientific_freeze": "pass",
        "frozen_source_file_count": len(
            freeze["scientific_file_sha256"]
        ),
        "dependency_identity": "pass",
        "confirmation_evidence": "pass",
        "confirmation": confirmation_summary,
        "six_frozen_j2a_models_scored": True,
        "all_reported_numbers_finite": True,
        "collapsed_action_control": "pass_all_six",
        "zero_j2b_training": True,
        "no_performance_gate": True,
        "performance_gate": None,
        "evidence_validity_audit": "pass",
    }
    write_json(root / "results/FINAL_AUDIT.json", result)
    return result
