"""Fixed-denominator, root-first scoring for the Stage 6 formal panel."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    finite_number,
    require_exact_fields,
    require_sha256,
)
from .design import ARMS, MAPPINGS, build_formal_schedule, registered_primary_lineages
from .population import build_stage6_registry, population_semantic_sha256

RESULT_STATES = tuple(
    str(value) for value in load_config()["qualification"]["result_state_precedence"]
)
CALL_OUTCOMES = {
    "accepted_known",
    "accepted_known_blocked",
    "accepted_unknown",
    "rejected",
    "format_error",
    "timeout",
}
INCIDENT_COUNT_KEYS = {
    "scientific_deviation_count",
    "resolved_infrastructure_incident_count",
    "unresolved_infrastructure_incident_count",
    "infrastructure_missing_key_count",
}
INVALID_REASON_CODES = {
    "scientific_binding_contract_failed",
    "execution_audit_contract_failed",
    "formal_roster_contract_failed",
    "trajectory_replay_contract_failed",
    "exact_headroom_contract_failed",
}
EXACT_HEADROOM_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "root_id",
    "prior_stratum",
    "exact_reactive_cost",
    "exact_online_cost",
    "paired_difference",
}
READER_RECEIPT_FIELDS = {
    "schema",
    "query_point",
    "prompt_sha256",
    "raw_output",
    "raw_output_sha256",
    "outcome",
    "proposal",
    "verification",
    "belief_before",
    "belief_after",
    "update_blocked",
    "semantic_retries",
    "input_token_count",
    "query_id",
}


def _validate_trajectory_shape(value: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve lazily so the scorer stays importable during package assembly."""

    from .experiment import validate_trajectory_shape

    return validate_trajectory_shape(value)


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values or not 0 <= probability <= 1:
        raise ContractError("quantile input is invalid")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def stratified_root_bootstrap(
    root_values: Mapping[str, float],
    root_strata: Mapping[str, str],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """Percentile bootstrap over roots, preserving the registered 32/32 strata."""

    if (
        set(root_values) != set(root_strata)
        or len(root_values) != 64
        or draws != 10_000
        or not isinstance(seed, int)
        or isinstance(seed, bool)
    ):
        raise ContractError("root bootstrap requires the frozen 64-root/10000-draw design")
    by_stratum: dict[str, list[str]] = defaultdict(list)
    normalized: dict[str, float] = {}
    for root_id, stratum in root_strata.items():
        value = finite_number(root_values[root_id], label="root statistic")
        if stratum not in {"uniform", "skew"}:
            raise ContractError("root bootstrap has an unregistered prior stratum")
        normalized[root_id] = value
        by_stratum[stratum].append(root_id)
    if set(by_stratum) != {"uniform", "skew"} or any(
        len(root_ids) != 32 for root_ids in by_stratum.values()
    ):
        raise ContractError("root bootstrap prior strata are not exactly 32/32")
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(draws):
        selected: list[float] = []
        for stratum in ("skew", "uniform"):
            root_ids = sorted(by_stratum[stratum])
            selected.extend(
                normalized[root_ids[rng.randrange(len(root_ids))]] for _ in range(len(root_ids))
            )
        samples.append(sum(selected) / 64)
    estimate = sum(normalized.values()) / 64
    return {
        "method": "prior_stratum_stratified_root_first_paired_percentile",
        "independent_roots_n": 64,
        "prior_strata": {"skew": 32, "uniform": 32},
        "estimate": estimate,
        "ci95": [_quantile(samples, 0.025), _quantile(samples, 0.975)],
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def _incident_counts(value: Mapping[str, int]) -> dict[str, int]:
    if set(value) != INCIDENT_COUNT_KEYS or any(
        not isinstance(count, int) or isinstance(count, bool) or count < 0
        for count in value.values()
    ):
        raise ContractError("execution incident counts are malformed")
    if (
        value["scientific_deviation_count"] != 0
        or value["unresolved_infrastructure_incident_count"] != 0
        or value["infrastructure_missing_key_count"] != 0
    ):
        raise ContractError("formal scoring requires a complete deviation-free execution")
    return {key: int(value[key]) for key in sorted(INCIDENT_COUNT_KEYS)}


def _level_aggregates(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    outcomes: Counter[str] = Counter()
    reader_calls = 0
    accepted_updates = 0
    grounded_correct_updates = 0
    jepa_decisions = 0
    jepa_invalid_outputs = 0
    fallbacks = 0
    action_cap_levels = 0
    conditioned_blind_changes = 0
    for row in rows:
        levels = row["levels"]
        if not isinstance(levels, list) or len(levels) != 3:
            raise ContractError("trajectory does not contain three registered levels")
        row_reader_calls = 0
        for level in levels:
            if not isinstance(level, Mapping):
                raise ContractError("trajectory level is malformed")
            for field in ("actions", "action_cap", "oracle_actions", "penalized_actions"):
                count = level.get(field)
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    raise ContractError(f"level {field} must be a non-negative integer")
            completed = level.get("completed")
            if not isinstance(completed, bool) or level["oracle_actions"] < 1:
                raise ContractError("level completion or oracle denominator is malformed")
            if completed:
                if (
                    level.get("outcome") != "WIN"
                    or level["actions"] > level["action_cap"]
                    or level["penalized_actions"] != level["actions"]
                ):
                    raise ContractError("completed level cost does not close")
            elif (
                level.get("outcome") not in {"ACTION_CAP", "NOT_REACHED:PRIOR_LEVEL_FAILED"}
                or level["penalized_actions"] != level["action_cap"]
            ):
                raise ContractError("incomplete level penalty does not close")
            counts = level.get("reader_outcome_counts")
            if not isinstance(counts, Mapping) or set(counts) != CALL_OUTCOMES:
                raise ContractError("Reader outcome counts changed their closed enum")
            if any(
                not isinstance(count, int) or isinstance(count, bool) or count < 0
                for count in counts.values()
            ):
                raise ContractError("Reader outcome counts must be non-negative integers")
            call_count = level.get("reader_call_count")
            if (
                not isinstance(call_count, int)
                or isinstance(call_count, bool)
                or call_count < 0
                or sum(int(count) for count in counts.values()) != call_count
            ):
                raise ContractError("Reader outcome counts do not close their denominator")
            reader_calls += call_count
            row_reader_calls += call_count
            outcomes.update({str(key): int(value) for key, value in counts.items()})
            for field in (
                "accepted_update_count",
                "grounded_correct_update_count",
                "jepa_decisions",
                "jepa_invalid_outputs",
                "fallback_decisions",
            ):
                value = level.get(field)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ContractError(f"level {field} is malformed")
            if level["grounded_correct_update_count"] > level["accepted_update_count"]:
                raise ContractError("grounded updates exceed accepted updates")
            if level["accepted_update_count"] > counts["accepted_known"]:
                raise ContractError("belief updates exceed accepted known Reader outputs")
            if level["jepa_invalid_outputs"] > level["jepa_decisions"]:
                raise ContractError("invalid JEPA outputs exceed JEPA decisions")
            accepted_updates += int(level["accepted_update_count"])
            grounded_correct_updates += int(level["grounded_correct_update_count"])
            jepa_decisions += int(level["jepa_decisions"])
            jepa_invalid_outputs += int(level["jepa_invalid_outputs"])
            fallbacks += int(level["fallback_decisions"])
            action_cap_levels += int(level.get("outcome") == "ACTION_CAP")
            changed = level.get("conditioned_vs_blind_action_changed")
            if not isinstance(changed, bool):
                raise ContractError("conditioned-vs-blind diagnostic must be boolean")
            if not isinstance(level.get("informative_probe_executed"), bool):
                raise ContractError("informative-probe diagnostic must be boolean")
            conditioned_blind_changes += int(changed)
        expected_max_calls = 0 if row.get("arm") == "oracle_singleton_jepa" else 1
        if row_reader_calls > expected_max_calls:
            raise ContractError("trajectory exceeds the frozen Reader acquisition budget")
    return {
        "reader_calls": reader_calls,
        "reader_outcome_counts": {key: outcomes[key] for key in sorted(CALL_OUTCOMES)},
        "accepted_updates": accepted_updates,
        "grounded_correct_updates": grounded_correct_updates,
        "jepa_decisions": jepa_decisions,
        "jepa_invalid_outputs": jepa_invalid_outputs,
        "fallback_decisions": fallbacks,
        "action_cap_levels": action_cap_levels,
        "conditioned_vs_blind_action_changes": conditioned_blind_changes,
    }


def _validated_reader_receipt(value: Any, *, expected_blocked: bool) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("Reader receipt in a trajectory trace is malformed")
    require_exact_fields(value, READER_RECEIPT_FIELDS, label="Reader receipt")
    raw = value.get("raw_output")
    raw_sha = value.get("raw_output_sha256")
    outcome = value.get("outcome")
    if (
        value.get("schema") != "switchdoor-stage5-reader-call-v1"
        or value.get("query_point") != "post_informative_interact"
        or outcome not in CALL_OUTCOMES
        or value.get("update_blocked") is not expected_blocked
        or value.get("semantic_retries") != 0
    ):
        raise ContractError("Reader receipt changed its registered query contract")
    require_sha256(value.get("prompt_sha256"), label="Reader prompt")
    require_sha256(value.get("query_id"), label="Reader query")
    if raw is None:
        if raw_sha is not None or outcome != "timeout":
            raise ContractError("only a timeout may omit Reader raw bytes")
    elif (
        not isinstance(raw, str)
        or not isinstance(raw_sha, str)
        or hashlib.sha256(raw.encode("utf-8")).hexdigest() != raw_sha
    ):
        raise ContractError("Reader raw-output digest does not recompute")
    token_count = value.get("input_token_count")
    if token_count is not None and (
        not isinstance(token_count, int)
        or isinstance(token_count, bool)
        or not 1 <= token_count <= 1024
    ):
        raise ContractError("Reader receipt lacks an in-budget token count")
    return dict(value)


def _receipt_sharing_audit(
    rows: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify shared first bytes for identical online/blocked prompt bytes."""

    by_row: dict[tuple[str, str, str, str], dict[str, dict[str, Any]]] = {}
    for identity, row in rows.items():
        prompt_receipts: dict[str, dict[str, Any]] = {}
        for level in row["levels"]:
            for trace in level["traces"]:
                receipt = trace.get("reader_receipt")
                if receipt is None:
                    continue
                validated = _validated_reader_receipt(
                    receipt,
                    expected_blocked=row["arm"] == "reader_update_blocked_multi_belief_jepa",
                )
                prompt_sha = str(validated["prompt_sha256"])
                if prompt_sha in prompt_receipts:
                    raise ContractError("one arm queried identical Reader prompt bytes twice")
                prompt_receipts[prompt_sha] = validated
        by_row[identity] = prompt_receipts

    eligible = 0
    shared = 0
    for block in build_formal_schedule():
        online = by_row[
            (block.root_id, block.mapping, block.lineage_id, "online_multi_belief_jepa")
        ]
        blocked = by_row[
            (
                block.root_id,
                block.mapping,
                block.lineage_id,
                "reader_update_blocked_multi_belief_jepa",
            )
        ]
        for prompt_sha in sorted(set(online) & set(blocked)):
            eligible += 1
            online_receipt = online[prompt_sha]
            blocked_receipt = blocked[prompt_sha]
            online_raw_sha = online_receipt["raw_output_sha256"]
            blocked_raw_sha = blocked_receipt["raw_output_sha256"]
            if (
                online_receipt["query_id"] != blocked_receipt["query_id"]
                or online_raw_sha != blocked_raw_sha
            ):
                raise ContractError("identical primary-arm prompt bytes did not share first output")
            shared += 1
    return {
        "eligible_identical_prompt_receipts": eligible,
        "shared_first_output_receipts": shared,
        "all_eligible_receipts_shared": eligible == shared,
    }


def _validate_trajectories(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[tuple[str, str, str, str], dict[str, Any]], str]:
    config = load_config()
    expected_rows = int(config["population"]["trajectory_rows"])
    if len(rows) != expected_rows:
        raise ContractError("formal trajectory denominator changed")
    blocks = build_formal_schedule()
    block_map = {(block.root_id, block.mapping, block.lineage_id): block for block in blocks}
    expected = {
        (block.root_id, block.mapping, block.lineage_id, arm) for block in blocks for arm in ARMS
    }
    observed: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    trajectory_ids: set[str] = set()
    bindings: set[str] = set()
    for source in rows:
        row = _validate_trajectory_shape(source)
        identity = (
            str(row["root_id"]),
            str(row["mapping"]),
            str(row["lineage_id"]),
            str(row["arm"]),
        )
        if identity not in expected or identity in observed:
            raise ContractError("trajectory roster has an unexpected or duplicate cell")
        block = block_map[identity[:3]]
        from .replay import validate_trajectory_replay

        row = validate_trajectory_replay(row, block)
        if (
            row.get("schema") != "switchdoor-stage6-trajectory-v1"
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("block_id") != block.block_id
            or row.get("reader_seed") != block.reader_seed
            or row.get("prior_stratum") != block.prior_stratum
            or row.get("prior_top_rule") != block.prior_top_rule
            or row.get("execution_order_index") != block.arm_order.index(identity[3]) + 1
        ):
            raise ContractError("trajectory identity differs from the frozen schedule")
        trajectory_id = row.get("trajectory_id")
        if (
            not isinstance(trajectory_id, str)
            or not trajectory_id
            or trajectory_id in trajectory_ids
        ):
            raise ContractError("trajectory id is missing or duplicated")
        trajectory_ids.add(trajectory_id)
        binding = require_sha256(row.get("scientific_binding_id"), label="scientific binding")
        bindings.add(binding)
        total = sum(int(level["penalized_actions"]) for level in row["levels"])
        primary_cost = row.get("primary_total_penalized_actions")
        expected_wrong_skew = (
            block.prior_stratum == "skew" and block.prior_top_rule != block.mapping.upper()
        )
        from .experiment import ORACLE_PRIVATE_FIELDS

        expected_private = (
            list(ORACLE_PRIVATE_FIELDS) if identity[3] == "oracle_singleton_jepa" else []
        )
        if (
            not isinstance(primary_cost, int)
            or isinstance(primary_cost, bool)
            or total != primary_cost
            or not isinstance(row.get("completed_episode"), bool)
            or row.get("completed_episode")
            != all(bool(level["completed"]) for level in row["levels"])
        ):
            raise ContractError("trajectory cost does not recompute from its level rows")
        if (
            row.get("wrong_skew_initial_commitment") is not expected_wrong_skew
            or not isinstance(row.get("recovered_after_wrong_commitment"), bool)
            or not isinstance(row.get("first_post_update_action_diverged_from_blocked"), bool)
        ):
            raise ContractError("trajectory mechanism labels differ from the frozen design")
        if (
            row.get("prediction_written_to_fact_or_belief") is not False
            or row.get("private_fields_seen_by_controller") != expected_private
            or row.get("optimizer_updates") != 0
        ):
            raise ContractError("trajectory violates the information or frozen-model firewall")
        observed[identity] = row
    if set(observed) != expected or len(bindings) != 1:
        raise ContractError("formal trajectory roster or binding does not close")
    from .replay import validate_primary_pair

    for block_key in block_map:
        validate_primary_pair(
            observed[(*block_key, "online_multi_belief_jepa")],
            observed[(*block_key, "reader_update_blocked_multi_belief_jepa")],
        )
    return observed, next(iter(bindings))


def _validate_exact_headroom_rows(
    rows: Sequence[Mapping[str, Any]], root_strata: Mapping[str, str]
) -> dict[str, float]:
    config = load_config()
    if len(rows) != 64:
        raise ContractError("exact challenge requires one row per independent root")
    expected_roots = {root.root_id for root in build_stage6_registry()}
    from .exact_challenge import exact_headroom_rows

    expected_rows = {row["root_id"]: row for row in exact_headroom_rows()}
    result: dict[str, float] = {}
    for row in rows:
        require_exact_fields(row, EXACT_HEADROOM_FIELDS, label="exact challenge row")
        root_id = row.get("root_id")
        if not isinstance(root_id, str) or root_id not in expected_roots or root_id in result:
            raise ContractError("exact challenge root roster changed")
        if (
            row.get("schema") != "switchdoor-stage6-exact-challenge-v1"
            or row.get("protocol_id") != config["protocol_id"]
            or row.get("scientific_config_sha256") != scientific_config_sha256()
            or row.get("prior_stratum") != root_strata[root_id]
        ):
            raise ContractError("exact challenge identity changed")
        if dict(row) != expected_rows[root_id]:
            raise ContractError("exact challenge row does not replay from the registered policy")
        reactive = finite_number(row.get("exact_reactive_cost"), label="exact reactive cost")
        online = finite_number(row.get("exact_online_cost"), label="exact online cost")
        difference = finite_number(row.get("paired_difference"), label="exact paired difference")
        if reactive < 0 or online < 0 or abs((reactive - online) - difference) > 1e-12:
            raise ContractError("exact challenge paired contrast does not recompute")
        result[root_id] = difference
    if set(result) != expected_roots:
        raise ContractError("exact challenge root roster does not close")
    return result


def _root_arm_means(
    rows: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    roots = tuple(root.root_id for root in build_stage6_registry())
    lineages = tuple(lineage.lineage_id for lineage in registered_primary_lineages())
    result: dict[str, dict[str, float]] = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for root_id in roots:
            values = [
                finite_number(
                    rows[(root_id, mapping, lineage_id, arm)]["primary_total_penalized_actions"],
                    label="episode cost",
                )
                for mapping in MAPPINGS
                for lineage_id in lineages
            ]
            if len(values) != 6:
                raise ContractError("root/arm repeated-measure denominator changed")
            result[arm][root_id] = sum(values) / 6
    return result


def determine_result_state(
    *,
    exact_headroom: Mapping[str, Any],
    primary: Mapping[str, Any],
    online_update_mechanism_complete: bool,
    jepa_action_coupling_complete: bool,
    lineage_directions: Mapping[str, float],
) -> str:
    """Apply the eight preregistered states in their exact precedence order."""

    exact_estimate = finite_number(exact_headroom.get("estimate"), label="exact estimate")
    primary_estimate = finite_number(primary.get("estimate"), label="primary estimate")
    exact_ci = exact_headroom.get("ci95")
    primary_ci = primary.get("ci95")
    if (
        not isinstance(exact_ci, list)
        or len(exact_ci) != 2
        or not isinstance(primary_ci, list)
        or len(primary_ci) != 2
    ):
        raise ContractError("registered bootstrap CI is malformed")
    exact_lower = finite_number(exact_ci[0], label="exact CI lower")
    primary_lower = finite_number(primary_ci[0], label="primary CI lower")
    expected_lineages = {lineage.lineage_id for lineage in registered_primary_lineages()}
    if set(lineage_directions) != expected_lineages:
        raise ContractError("lineage direction roster changed")
    if exact_estimate <= 0:
        state = "INDETERMINATE_NO_CONTINUOUS_HEADROOM"
    elif not online_update_mechanism_complete:
        state = "ONLINE_BELIEF_UPDATE_FAILED"
    elif not jepa_action_coupling_complete:
        state = "JEPA_BELIEF_ACTION_COUPLING_FAILED"
    elif primary_estimate <= 0:
        state = "VALID_NO_ONLINE_CORRECTION_GAIN"
    elif primary_lower <= 0 or exact_lower <= 0:
        state = "VALID_INCONCLUSIVE"
    elif not all(
        finite_number(value, label="lineage direction") > 0 for value in lineage_directions.values()
    ):
        state = "UNSTABLE_CONTINUOUS_BELIEF_LOOP"
    else:
        state = "QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION"
    if state not in RESULT_STATES:
        raise ContractError("result-state implementation differs from the frozen config")
    return state


def score_formal_panel(
    rows: Sequence[Mapping[str, Any]],
    exact_headroom_rows: Sequence[Mapping[str, Any]],
    *,
    execution_incident_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Validate the full panel, then compute only root-level registered estimands."""

    incidents = _incident_counts(execution_incident_counts)
    trajectories, binding_id = _validate_trajectories(rows)
    root_strata = {root.root_id: root.prior_stratum for root in build_stage6_registry()}
    exact_root_values = _validate_exact_headroom_rows(exact_headroom_rows, root_strata)
    root_arm = _root_arm_means(trajectories)
    receipt_sharing = _receipt_sharing_audit(trajectories)
    primary_roots = {
        root_id: root_arm["reader_update_blocked_multi_belief_jepa"][root_id]
        - root_arm["online_multi_belief_jepa"][root_id]
        for root_id in root_strata
    }
    config = load_config()
    draws = int(config["statistics"]["bootstrap_draws"])
    seed = int(config["statistics"]["bootstrap_seed"])
    primary = stratified_root_bootstrap(primary_roots, root_strata, draws=draws, seed=seed)
    exact = stratified_root_bootstrap(
        exact_root_values,
        root_strata,
        draws=draws,
        seed=int(config["statistics"]["exact_bootstrap_seed"]),
    )
    lineage_directions: dict[str, float] = {}
    for lineage in registered_primary_lineages():
        values = [
            finite_number(
                trajectories[
                    (
                        root_id,
                        mapping,
                        lineage.lineage_id,
                        "reader_update_blocked_multi_belief_jepa",
                    )
                ]["primary_total_penalized_actions"],
                label="blocked episode cost",
            )
            - finite_number(
                trajectories[(root_id, mapping, lineage.lineage_id, "online_multi_belief_jepa")][
                    "primary_total_penalized_actions"
                ],
                label="online episode cost",
            )
            for root_id in root_strata
            for mapping in MAPPINGS
        ]
        lineage_directions[lineage.lineage_id] = sum(values) / len(values)

    all_rows = list(trajectories.values())
    level_aggregates = _level_aggregates(all_rows)
    online_rows = [row for row in all_rows if row["arm"] == "online_multi_belief_jepa"]
    online_level_aggregates = _level_aggregates(online_rows)
    wrong_skew = [
        row
        for row in online_rows
        if row["prior_stratum"] == "skew" and row["wrong_skew_initial_commitment"]
    ]
    recovered_wrong = sum(bool(row["recovered_after_wrong_commitment"]) for row in wrong_skew)
    action_diverged = sum(
        bool(row["first_post_update_action_diverged_from_blocked"]) for row in online_rows
    )
    coupling_by_lineage: dict[str, int] = {}
    for lineage in registered_primary_lineages():
        count = 0
        for row in online_rows:
            if row["lineage_id"] != lineage.lineage_id:
                continue
            for level in row["levels"]:
                for trace in level["traces"]:
                    belief_before = trace.get("belief_before")
                    changed = trace.get("conditioned_vs_blind_action_changed")
                    if not isinstance(belief_before, Mapping) or not isinstance(changed, bool):
                        raise ContractError("post-update JEPA influence trace is malformed")
                    count += int(
                        changed
                        and belief_before.get("verified_rule") in {"SAME_COLOR", "CROSS_COLOR"}
                    )
        coupling_by_lineage[lineage.lineage_id] = count
    online_update_complete = (
        online_level_aggregates["accepted_updates"] > 0
        and level_aggregates["accepted_updates"] == level_aggregates["grounded_correct_updates"]
        and len(wrong_skew) > 0
        and recovered_wrong == len(wrong_skew)
    )
    coupling_complete = all(value > 0 for value in coupling_by_lineage.values())
    result_state = determine_result_state(
        exact_headroom=exact,
        primary=primary,
        online_update_mechanism_complete=online_update_complete,
        jepa_action_coupling_complete=coupling_complete,
        lineage_directions=lineage_directions,
    )

    arm_root_mean_cost = {arm: sum(values.values()) / 64 for arm, values in root_arm.items()}
    reactive_minus_online = {
        root_id: root_arm["reactive_map_jepa"][root_id]
        - root_arm["online_multi_belief_jepa"][root_id]
        for root_id in root_strata
    }
    online_minus_oracle = {
        root_id: root_arm["online_multi_belief_jepa"][root_id]
        - root_arm["oracle_singleton_jepa"][root_id]
        for root_id in root_strata
    }
    primary_by_prior_stratum = {
        stratum: {
            "independent_roots_n": sum(value == stratum for value in root_strata.values()),
            "estimate": sum(
                primary_roots[root_id] for root_id, value in root_strata.items() if value == stratum
            )
            / 32,
            "promotion_eligible": False,
        }
        for stratum in ("uniform", "skew")
    }
    lineage_values = sorted(lineage_directions.values())
    qualification_checks = {
        "fixed_denominator_complete": True,
        "model_free_exact_challenge_headroom_ci_lower_gt_zero": exact["ci95"][0] > 0,
        "primary_ci_lower_gt_zero": primary["ci95"][0] > 0,
        "all_three_lineage_primary_directions_positive": all(value > 0 for value in lineage_values),
        "all_accepted_updates_grounded_in_real_events_and_correct": level_aggregates[
            "accepted_updates"
        ]
        == level_aggregates["grounded_correct_updates"],
        "all_wrong_skew_online_rows_recover_after_first_accepted_decisive_event": len(wrong_skew)
        > 0
        and recovered_wrong == len(wrong_skew),
        "each_lineage_has_post_update_conditioned_vs_blind_action_influence": coupling_complete,
        "qualified": result_state == "QUALIFIED_CONTINUOUS_BELIEF_JEPA_CORRECTION",
    }
    return {
        "schema": "switchdoor-stage6-formal-score-v1",
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_binding_id": binding_id,
        "root_manifest_sha256": population_semantic_sha256(),
        "formal_schedule_sha256": canonical_schedule_sha256(),
        "result_state": result_state,
        "execution": {
            "formal_roots_expected_observed": [64, len(root_strata)],
            "blocks_expected_observed": [384, len(trajectories) // 4],
            "trajectory_rows_expected_observed": [1536, len(trajectories)],
            "level_rows_expected_observed": [4608, sum(len(row["levels"]) for row in all_rows)],
            "exact_headroom_rows_expected_observed": [64, len(exact_headroom_rows)],
            "completed_episode_rows": sum(bool(row["completed_episode"]) for row in all_rows),
            "incomplete_episode_rows_retained": sum(
                not bool(row["completed_episode"]) for row in all_rows
            ),
            "independent_n": 64,
            "mapping_twins_and_lineages_count_as_independent_n": False,
            "optimizer_updates_zero": True,
        },
        "primary": primary,
        "model_free_exact_challenge_headroom": exact,
        "model_free_exact_challenge_scope": {
            "formal_arm": False,
            "model_result": False,
            "used_for_root_selection": False,
        },
        "diagnostic_contrasts": {
            "reactive_minus_online": sum(reactive_minus_online.values()) / 64,
            "online_minus_oracle": sum(online_minus_oracle.values()) / 64,
            "promotion_eligible": False,
        },
        "primary_by_prior_stratum": primary_by_prior_stratum,
        "arm_root_mean_cost": arm_root_mean_cost,
        "per_lineage_primary_direction": lineage_directions,
        "lineage_primary_summary": {
            "registered_lineages": 3,
            "positive_direction_count": sum(value > 0 for value in lineage_values),
            "minimum": lineage_values[0],
            "median": lineage_values[1],
            "maximum": lineage_values[2],
        },
        "mechanism": {
            "online_accepted_updates": online_level_aggregates["accepted_updates"],
            "all_accepted_updates": level_aggregates["accepted_updates"],
            "grounded_correct_updates": level_aggregates["grounded_correct_updates"],
            "wrong_skew_online_rows": len(wrong_skew),
            "recovered_wrong_skew_online_rows": recovered_wrong,
            "first_post_update_action_diverged_from_blocked_rows": action_diverged,
            "post_update_conditioned_vs_blind_action_changes_by_lineage": coupling_by_lineage,
            "online_update_complete": online_update_complete,
            "jepa_action_coupling_complete": coupling_complete,
        },
        "reader_and_fallback": level_aggregates,
        "online_blocked_receipt_sharing": receipt_sharing,
        "incident_counts": incidents,
        "validity_checks": {
            "registered_roster_replayed": True,
            "root_first_pairing_replayed": True,
            "real_event_only_belief_updates_replayed": True,
            "prediction_never_entered_fact_or_belief": True,
            "controller_private_field_firewall_replayed": True,
            "frozen_models_zero_updates": True,
            "model_failures_retained_in_fixed_denominator": True,
            "diagnostic_arms_excluded_from_promotion": True,
            "online_blocked_shared_first_receipts_replayed": True,
        },
        "qualification_checks": qualification_checks,
        "raw_artifacts_remain_server_internal": True,
        "claim_boundary": config["claim_boundary"],
    }


def canonical_schedule_sha256() -> str:
    from .design import schedule_manifest

    return str(schedule_manifest()["schedule_sha256"])


def invalid_score(
    reason: str, *, execution_incident_counts: Mapping[str, int] | None = None
) -> dict[str, Any]:
    if reason not in INVALID_REASON_CODES:
        raise ContractError("invalid score needs a registered non-sensitive reason code")
    value: dict[str, Any] = {
        "schema": "switchdoor-stage6-formal-score-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "result_state": "INVALID_EXECUTION_CONTRACT",
        "invalid_reason": reason,
        "raw_artifacts_remain_server_internal": True,
        "claim_boundary": load_config()["claim_boundary"],
    }
    if execution_incident_counts is not None:
        if set(execution_incident_counts) != INCIDENT_COUNT_KEYS or any(
            not isinstance(count, int) or isinstance(count, bool) or count < 0
            for count in execution_incident_counts.values()
        ):
            raise ContractError("invalid-score incident counts are malformed")
        value["incident_counts"] = {
            key: int(execution_incident_counts[key]) for key in sorted(INCIDENT_COUNT_KEYS)
        }
    return value


__all__ = [
    "CALL_OUTCOMES",
    "EXACT_HEADROOM_FIELDS",
    "INCIDENT_COUNT_KEYS",
    "INVALID_REASON_CODES",
    "RESULT_STATES",
    "determine_result_state",
    "invalid_score",
    "score_formal_panel",
    "stratified_root_bootstrap",
]
