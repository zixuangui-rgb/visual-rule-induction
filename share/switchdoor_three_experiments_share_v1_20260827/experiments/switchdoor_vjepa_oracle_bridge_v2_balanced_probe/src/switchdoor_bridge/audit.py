"""Scientific-validity audit for J0.5 stage outputs.

This module never rejects a run because its score is low.  It only checks
identity, split isolation, fixed denominators, condition contracts,
frame/action alignment, true-environment scoring, and confirmation freeze.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from switchdoor_oracle.model import (
    RULE_BY_ID,
    Action,
    WorldState,
    initial_state,
    state_to_dict,
    step,
)

from .adapters import true_seven_fields
from .experiment import (
    CONDITIONS,
    SYMBOLIC_CONDITIONS,
    StageRoot,
    load_stage_roots,
    root_manifest_sha256,
    stage_config,
    validate_experiment_config,
)
from .freeze import verify_scientific_freeze
from .io_utils import read_jsonl, sha256_file, write_json
from .layouts import (
    load_forbidden_orbit_hashes,
    load_forbidden_root_orbit_hashes,
    read_roots_jsonl,
)


class AuditError(RuntimeError):
    """A run cannot support the declared evidence role."""


def _state_from_dict(value: Any, *, label: str) -> WorldState:
    if not isinstance(value, Mapping):
        raise AuditError(f"{label} must be an object")
    agent = value.get("agent")
    if (
        not isinstance(agent, list)
        or len(agent) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) for item in agent)
    ):
        raise AuditError(f"{label}.agent must be two integers")
    red = value.get("red_door_open")
    blue = value.get("blue_door_open")
    terminated = value.get("terminated")
    if not all(isinstance(item, bool) for item in (red, blue, terminated)):
        raise AuditError(f"{label} door/termination fields must be boolean")
    return WorldState(
        agent=(agent[0], agent[1]),
        red_door_open=red,
        blue_door_open=blue,
        terminated=terminated,
    )


def _expected_keys(
    roots: Sequence[StageRoot],
    seeds: Sequence[int],
) -> set[tuple[str, str, str, int | None]]:
    keys: set[tuple[str, str, str, int | None]] = set()
    for root in roots:
        for rule_id in RULE_BY_ID:
            for condition in CONDITIONS:
                if condition in SYMBOLIC_CONDITIONS:
                    keys.add((root.root_id, rule_id, condition, None))
                else:
                    for seed in seeds:
                        keys.add((root.root_id, rule_id, condition, seed))
    return keys


def _audit_trace(
    row: Mapping[str, Any],
    root: StageRoot,
) -> None:
    trace = row.get("trace")
    if not isinstance(trace, list):
        raise AuditError("every row must retain its action trace")
    total_actions = row.get("total_actions")
    if (
        not isinstance(total_actions, int)
        or isinstance(total_actions, bool)
        or total_actions < 0
        or len(trace) != total_actions
    ):
        raise AuditError("trace length must equal non-negative total_actions")
    rule = RULE_BY_ID[str(row["actual_rule_id"])]
    previous = initial_state(root.world_spec)
    previous_observed_after: Mapping[str, Any] | None = None
    for index, event in enumerate(trace, start=1):
        if not isinstance(event, Mapping):
            raise AuditError("trace event must be an object")
        if event.get("action_index") != index:
            raise AuditError("trace action_index is not contiguous")
        try:
            action = Action(str(event["action"]))
        except (KeyError, ValueError) as exc:
            raise AuditError("trace contains an invalid action") from exc
        if row["condition_id"] in SYMBOLIC_CONDITIONS:
            before_value = event.get("state_before")
            after_value = event.get("state_after")
        else:
            before_value = event.get("true_before")
            after_value = event.get("true_after")
            observed_before = event.get("observed_before")
            observed_after = event.get("observed_after")
            if not isinstance(observed_before, Mapping) or not isinstance(
                observed_after, Mapping
            ):
                raise AuditError("visual trace must contain both observations")
            if observed_before.get("step_index") != index - 1:
                raise AuditError("visual observed_before is not step aligned")
            if observed_after.get("step_index") != index:
                raise AuditError("visual observed_after is not step aligned")
            if observed_before.get("seed") != row.get("probe_seed") or observed_after.get(
                "seed"
            ) != row.get("probe_seed"):
                raise AuditError("visual observation seed differs from result row")
            if (
                previous_observed_after is not None
                and observed_before.get("png_sha256")
                != previous_observed_after.get("png_sha256")
            ):
                raise AuditError("same visual step changed between adjacent actions")
            transition_consistent = event.get("transition_consistent")
            if transition_consistent is not None and not isinstance(
                transition_consistent, bool
            ):
                raise AuditError("transition_consistent must be boolean or null")
        before = _state_from_dict(before_value, label="trace.before")
        after = _state_from_dict(after_value, label="trace.after")
        if before != previous:
            raise AuditError("true trace state chain is discontinuous")
        expected_after = step(root.world_spec, before, action, rule)
        if after != expected_after:
            raise AuditError("true trace transition differs from environment step")
        if row["condition_id"] not in SYMBOLIC_CONDITIONS:
            before_truth = observed_before.get("truth")
            after_truth = observed_after.get("truth")
            if before_truth != true_seven_fields(root.world_spec, before):
                raise AuditError("observed_before truth is frame-step misaligned")
            if after_truth != true_seven_fields(root.world_spec, after):
                raise AuditError("observed_after truth is frame-step misaligned")
            previous_observed_after = observed_after
        previous = after

    final_state = _state_from_dict(
        row.get("true_final_state"),
        label="true_final_state",
    )
    if final_state != previous:
        raise AuditError("true_final_state differs from trace terminal state")
    if row.get("task_success") is not final_state.terminated:
        raise AuditError("task_success was not scored from true environment")
    if row["condition_id"] not in SYMBOLIC_CONDITIONS:
        standalone = row.get("standalone_observation")
        if trace:
            if standalone is not None:
                raise AuditError("standalone observation must only cover zero-action rows")
        else:
            if not isinstance(standalone, Mapping):
                raise AuditError("zero-action visual row lacks its raw observation")
            if standalone.get("step_index") != 0:
                raise AuditError("standalone observation must be environment step zero")
            if standalone.get("seed") != row.get("probe_seed"):
                raise AuditError("standalone observation seed mismatch")
            if standalone.get("truth") != true_seven_fields(
                root.world_spec, final_state
            ):
                raise AuditError("standalone observation is frame-step misaligned")


def _audit_row_contract(
    row: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    stage: Mapping[str, Any],
    roots_by_id: Mapping[str, StageRoot],
    manifest_sha256: str,
    freeze_sha256: str | None,
) -> tuple[str, str, str, int | None]:
    if row.get("schema_version") != 1:
        raise AuditError("raw result schema_version mismatch")
    if row.get("protocol_id") != config["protocol_id"]:
        raise AuditError("raw result protocol_id mismatch")
    if row.get("stage_id") != stage["stage_id"]:
        raise AuditError("raw result stage_id mismatch")
    if row.get("evidence_role") != stage["evidence_role"]:
        raise AuditError("raw result evidence_role mismatch")
    if (
        row.get("may_support_confirmation_claim")
        is not stage["may_support_confirmation_claim"]
    ):
        raise AuditError("confirmation claim role mismatch")
    root_id = row.get("root_id")
    rule_id = row.get("actual_rule_id")
    condition = row.get("condition_id")
    seed = row.get("probe_seed")
    if not isinstance(root_id, str) or root_id not in roots_by_id:
        raise AuditError("unknown root_id in result")
    root = roots_by_id[root_id]
    if row.get("root_split") != root.split:
        raise AuditError("root split mismatch")
    if row.get("root_orbit_hash") != root.orbit_hash:
        raise AuditError("root orbit hash mismatch")
    if row.get("root_manifest_sha256") != manifest_sha256:
        raise AuditError("result references a different root manifest")
    if rule_id not in RULE_BY_ID:
        raise AuditError("unknown rule id in result")
    if condition not in CONDITIONS:
        raise AuditError("unknown condition in result")
    seeds = config["visual_observer"]["probe"]["seeds"]
    if condition in SYMBOLIC_CONDITIONS:
        if seed is not None:
            raise AuditError("symbolic condition must have null probe seed")
    elif seed not in seeds:
        raise AuditError("visual condition has unknown probe seed")

    condition_specs = {
        item["condition_id"]: item for item in config["conditions"]
    }
    expected_contract = condition_specs[condition]
    if row.get("input_dynamic_source") != expected_contract["dynamic_state_source"]:
        raise AuditError("condition dynamic-state source mismatch")
    if row.get("input_rule_source") != expected_contract["rule_source"]:
        raise AuditError("condition rule source mismatch")
    if row.get("success_scoring_source") != "true_environment_terminated":
        raise AuditError("success scoring source is not the true environment")
    if row.get("scientific_freeze_bundle_sha256") != freeze_sha256:
        raise AuditError("row scientific freeze identity mismatch")

    for field in ("task_success", "condition_success"):
        if not isinstance(row.get(field), bool):
            raise AuditError(f"{field} must be boolean")
    inferred = row.get("inferred_rule_id")
    rule_exact = row.get("rule_exact")
    joint = row.get("joint_success")
    if condition.endswith("full_rule"):
        if inferred is not None or rule_exact is not None or joint is not None:
            raise AuditError("full-rule controls must not claim rule inference")
        expected_condition_success = bool(row["task_success"])
    else:
        if inferred is not None and inferred not in RULE_BY_ID:
            raise AuditError("state-only inferred_rule_id is invalid")
        expected_exact = inferred == rule_id
        if rule_exact is not expected_exact:
            raise AuditError("rule_exact differs from inferred vs actual rule")
        expected_joint = bool(row["task_success"]) and expected_exact
        if joint is not expected_joint:
            raise AuditError("joint_success definition mismatch")
        expected_condition_success = expected_joint
    if row["condition_success"] is not expected_condition_success:
        raise AuditError("condition_success differs from config definition")

    identification = row.get("identification_actions")
    goal = row.get("goal_actions")
    total = row.get("total_actions")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in (identification, goal, total)
    ):
        raise AuditError("action counts must be non-negative integers")
    if identification + goal != total:
        raise AuditError("total_actions does not equal phase action counts")
    if total > config["closed_loop"]["max_actions_per_episode"]:
        raise AuditError("episode exceeded the fixed action budget")
    observer_calls = row.get("observer_calls")
    if not isinstance(observer_calls, int) or isinstance(observer_calls, bool):
        raise AuditError("observer_calls must be an integer")
    if condition in SYMBOLIC_CONDITIONS:
        if observer_calls != 0 or row.get("observation_summary") is not None:
            raise AuditError("symbolic condition used a visual observation")
    else:
        summary = row.get("observation_summary")
        if not isinstance(summary, Mapping):
            raise AuditError("visual condition lacks observation summary")
        if observer_calls != total + 1:
            raise AuditError("visual condition did not observe exactly once per step")
        if summary.get("observation_count") != observer_calls:
            raise AuditError("visual observation denominator differs from calls")
    _audit_trace(row, root)
    return root_id, str(rule_id), str(condition), seed


def audit_rows(
    *,
    config: Mapping[str, Any],
    stage_id: str,
    rows: Sequence[Mapping[str, Any]],
    roots: Sequence[StageRoot],
    manifest_sha256: str,
    freeze_sha256: str | None,
    forbidden_orbit_hashes: Iterable[str] | None = None,
    dev_orbit_hashes: Iterable[str] | None = None,
) -> dict[str, Any]:
    validate_experiment_config(config)
    stage = stage_config(config, stage_id)
    roots_by_id = {root.root_id: root for root in roots}
    if len(roots_by_id) != len(roots) or len(roots) != stage["root_count"]:
        raise AuditError("root count or root_id uniqueness mismatch")
    if stage_id in {"dev", "confirmation"}:
        if len({root.orbit_hash for root in roots}) != len(roots):
            raise AuditError("generated split contains orbit-equivalent roots")
        if forbidden_orbit_hashes is None:
            raise AuditError("generated split audit requires upstream forbidden orbits")
        overlap = {root.orbit_hash for root in roots} & set(forbidden_orbit_hashes)
        if overlap:
            raise AuditError("generated roots overlap a forbidden root orbit")
    if stage_id == "confirmation":
        if freeze_sha256 is None:
            raise AuditError("confirmation lacks scientific freeze")
        if dev_orbit_hashes is None:
            raise AuditError("confirmation audit requires dev roots")
        overlap = {root.orbit_hash for root in roots} & set(dev_orbit_hashes)
        if overlap:
            raise AuditError("dev and confirmation roots overlap by orbit")

    seen: set[tuple[str, str, str, int | None]] = set()
    for row in rows:
        key = _audit_row_contract(
            row,
            config=config,
            stage=stage,
            roots_by_id=roots_by_id,
            manifest_sha256=manifest_sha256,
            freeze_sha256=freeze_sha256,
        )
        if key in seen:
            raise AuditError(f"duplicate result key: {key}")
        seen.add(key)
    expected = _expected_keys(
        roots,
        config["visual_observer"]["probe"]["seeds"],
    )
    if seen != expected:
        raise AuditError(
            f"fixed denominator mismatch: missing={len(expected - seen)}, "
            f"extra={len(seen - expected)}"
        )
    expected_rows = int(stage["root_count"]) * 4 * (2 + 2 * 3)
    if len(rows) != expected_rows:
        raise AuditError(
            f"row denominator is {len(rows)}, expected {expected_rows}"
        )
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "stage_id": stage_id,
        "valid": True,
        "performance_gate_applied": False,
        "root_count": len(roots),
        "raw_row_count": len(rows),
        "expected_raw_row_count": expected_rows,
        "unique_episode_condition_seed_keys": len(seen),
        "root_manifest_sha256": manifest_sha256,
        "scientific_freeze_bundle_sha256": freeze_sha256,
        "checks": [
            "protocol_stage_and_condition_identity",
            "root_and_orbit_identity",
            "fixed_condition_rule_seed_denominator",
            "condition_specific_success_definition",
            "true_environment_success_scoring",
            "action_and_frame_step_alignment",
            "one_visual_observation_per_environment_step",
            "no_seed_ensemble_or_selection",
            "no_performance_threshold",
        ],
    }


def audit_jsonl(
    *,
    experiment_root: str | Path,
    config: Mapping[str, Any],
    stage_id: str,
    results_path: str | Path,
    roots_path: str | Path | None,
    output_path: str | Path | None = None,
    freeze_manifest_path: str | Path | None = None,
    scorer_only_dir: str | Path | None = None,
    dev_roots_path: str | Path | None = None,
    forbidden_root_files: Iterable[str | Path] = (),
) -> dict[str, Any]:
    root = Path(experiment_root).resolve()
    stage = stage_config(config, stage_id)
    freeze_sha: str | None = None
    if stage_id == "confirmation":
        if freeze_manifest_path is None:
            raise AuditError("confirmation audit requires --freeze-manifest")
        freeze = verify_scientific_freeze(root, freeze_manifest_path)
        freeze_sha = str(freeze["bundle_sha256"])
    elif freeze_manifest_path is not None:
        freeze = verify_scientific_freeze(root, freeze_manifest_path)
        freeze_sha = str(freeze["bundle_sha256"])

    if stage_id in {"dev", "confirmation"}:
        if roots_path is None:
            raise AuditError(f"{stage_id} audit requires --roots")
        # Re-run the exact symbolic admission checks during the formal audit.
        generated = read_roots_jsonl(roots_path, revalidate=True)
        roots = tuple(
            StageRoot(
                root_id=record.root_id,
                split=record.split,
                orbit_hash=record.orbit_hash,
                world_spec=record.world_spec,
            )
            for record in generated
        )
        if scorer_only_dir is None:
            raise AuditError(
                f"{stage_id} audit requires --scorer-only-dir for leakage checks"
            )
        forbidden = load_forbidden_orbit_hashes(scorer_only_dir)
        forbidden.update(
            load_forbidden_root_orbit_hashes(forbidden_root_files)
        )
    else:
        roots = load_stage_roots(config, stage_id, roots_path)
        forbidden = None

    dev_orbits: set[str] | None = None
    if stage_id == "confirmation":
        if dev_roots_path is None:
            raise AuditError("confirmation audit requires --dev-roots")
        dev_records = read_roots_jsonl(dev_roots_path, revalidate=False)
        dev_orbits = {record.orbit_hash for record in dev_records}

    manifest_sha = root_manifest_sha256(roots, roots_path)
    rows = read_jsonl(Path(results_path))
    report = audit_rows(
        config=config,
        stage_id=stage_id,
        rows=rows,
        roots=roots,
        manifest_sha256=manifest_sha,
        freeze_sha256=freeze_sha,
        forbidden_orbit_hashes=forbidden,
        dev_orbit_hashes=dev_orbits,
    )
    report["results_sha256"] = sha256_file(Path(results_path))
    if stage_id in {"dev", "confirmation"}:
        report["forbidden_orbit_count"] = len(forbidden)
        report["forbidden_root_files"] = [
            str(Path(path).resolve()) for path in forbidden_root_files
        ]
    if output_path is not None:
        write_json(Path(output_path), report)
    return report
