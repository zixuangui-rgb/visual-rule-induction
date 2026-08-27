"""Fail-closed, root-first scoring for frozen SwitchDoor Protocol C.

The scorer deliberately separates two kinds of failure:

* registered model outcomes (Reader UNKNOWN/rejection/format error/timeout,
  predictor no-plan, NO_ACTION, and action-cap failure) remain in the fixed
  denominator and receive the registered penalized cost; and
* missing infrastructure work or an invalid scientific contract is rejected
  rather than converted into a synthetic model result.

Canonical roots are the only independent units.  Mapping twins and the three
paired model seeds are averaged inside each root before the paired
``level_reset - full_carry`` contrast and bootstrap are computed.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from switchdoor_ab.contracts import ContractError
from switchdoor_ab.experiment_b import load_checkpoint
from switchdoor_ab.stats import root_first_paired_bootstrap

from .artifacts import acquisition_record, trajectory_record
from .binding import file_sha256
from .config import load_config
from .experiment import (
    ProtocolCArm,
    acquisition_from_json,
    canonical_sha256,
    trajectory_from_json,
    validate_acquisition_receipt,
    validate_trajectory_result,
)
from .schemas import ACQUISITION_SCHEMA, TRAJECTORY_SCHEMA
from .topology import (
    ARMS,
    ProtocolCRunBlock,
    build_run_schedule,
    materialize_protocol_c_root,
)

READER_OUTCOMES = (
    "accepted",
    "unknown",
    "rejected",
    "format_error",
    "timeout",
)
LEVEL_IDS = ("L2", "L3")
LEVEL_COUNT_FIELDS = (
    "predictor_request_count",
    "predictor_effect_encountered_count",
    "predictor_effect_exact_count",
    "predictor_no_plan_fallback_count",
    "unknown_fallback_count",
    "invalid_predictor_output_count",
    "no_action_count",
)


class ProtocolCScoringError(ContractError):
    """Raised when a result artifact cannot support the frozen analysis."""


def _load_frozen_predictors(
    paths_by_seed: Mapping[str, str],
    sha256_by_seed: Mapping[str, str],
) -> dict[int, Any]:
    """Load the three tiny checkpoints used to reproduce every recorded request."""

    expected = {"0", "1", "2"}
    if set(paths_by_seed) != expected or set(sha256_by_seed) != expected:
        raise ProtocolCScoringError("formal scoring lacks the three frozen predictor paths")
    predictors: dict[int, Any] = {}
    for seed_text in sorted(expected):
        path = paths_by_seed[seed_text]
        expected_sha256 = sha256_by_seed[seed_text]
        if file_sha256(path) != expected_sha256:
            raise ProtocolCScoringError(f"predictor seed {seed_text} changed before scoring")
        loaded = load_checkpoint(path, expected_sha256=expected_sha256)
        if (
            loaded.info.model_config.rule_conditioned is not True
            or loaded.info.training_config.seed != int(seed_text)
        ):
            raise ProtocolCScoringError(f"predictor seed {seed_text} metadata changed")
        predictors[int(seed_text)] = loaded.model.requires_grad_(False).eval()
    return predictors


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProtocolCScoringError(f"{label} must be an object")
    return value


def _array(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ProtocolCScoringError(f"{label} must be an array")
    return value


def _plain_int(value: Any, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolCScoringError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ProtocolCScoringError(f"{label} must be at least {minimum}")
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolCScoringError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ProtocolCScoringError(f"{label} must be finite")
    return result


def _required(row: Mapping[str, Any], fields: Sequence[str], label: str) -> None:
    missing = [field for field in fields if field not in row]
    if missing:
        raise ProtocolCScoringError(f"{label} lacks required fields: {missing}")


def _identity(row: Mapping[str, Any], label: str) -> tuple[str, str, int]:
    _required(row, ("root_id", "mapping", "model_seed"), label)
    root_id = row["root_id"]
    mapping = row["mapping"]
    seed = row["model_seed"]
    if not isinstance(root_id, str) or not root_id:
        raise ProtocolCScoringError(f"{label}.root_id must be a non-empty string")
    if not isinstance(mapping, str) or not mapping:
        raise ProtocolCScoringError(f"{label}.mapping must be a non-empty string")
    return root_id, mapping, _plain_int(seed, f"{label}.model_seed", minimum=0)


def _assert_complete_valid(row: Mapping[str, Any], label: str) -> None:
    _required(row, ("infrastructure_status", "contract_valid"), label)
    if row["infrastructure_status"] != "COMPLETE":
        raise ProtocolCScoringError(
            f"{label} is incomplete infrastructure work and must be resumed, not scored"
        )
    if row["contract_valid"] is not True:
        raise ProtocolCScoringError(f"{label} failed its scientific contract")


def _expected_schedule() -> tuple[
    tuple[ProtocolCRunBlock, ...],
    dict[tuple[str, str, int], ProtocolCRunBlock],
]:
    schedule = build_run_schedule()
    by_identity = {
        (block.root_id, block.mapping.value, block.model_seed): block for block in schedule
    }
    if len(by_identity) != len(schedule):
        raise ProtocolCScoringError("frozen Protocol C schedule contains duplicate blocks")
    return schedule, by_identity


def _validate_receipts(
    receipts: Sequence[Mapping[str, Any]],
    schedule: Sequence[ProtocolCRunBlock],
    expected_by_identity: Mapping[tuple[str, str, int], ProtocolCRunBlock],
    *,
    expected_count: int,
    expected_c_binding_id: str,
    expected_reader_adapter_by_seed: Mapping[str, str],
) -> dict[tuple[str, str, int], dict[str, Any]]:
    if len(receipts) != expected_count:
        raise ProtocolCScoringError(
            f"acquisition denominator mismatch: expected {expected_count}, got {len(receipts)}"
        )
    if expected_count != len(schedule):
        raise ProtocolCScoringError("config and frozen acquisition schedule disagree")

    observed: dict[tuple[str, str, int], dict[str, Any]] = {}
    block_ids: set[str] = set()
    for index, candidate in enumerate(receipts):
        label = f"acquisition_receipts[{index}]"
        row = _object(candidate, label)
        _required(
            row,
            (
                "schema",
                "block_id",
                "block_index",
                "candidate_position",
                "arm_order",
                "reader_outcome",
                "verified_belief",
                "l1_completed",
                "protocol_id",
                "c_binding_id",
                "acquisition_id",
                "acquisition_sha256",
                "raw_acquisition",
                "reader_adapter_tree_sha256",
            ),
            label,
        )
        if row["schema"] != ACQUISITION_SCHEMA:
            raise ProtocolCScoringError(f"{label} has the wrong schema")
        _assert_complete_valid(row, label)
        identity = _identity(row, label)
        expected = expected_by_identity.get(identity)
        if expected is None:
            raise ProtocolCScoringError(f"{label} is outside the frozen root/mapping/seed roster")
        if row["c_binding_id"] != expected_c_binding_id:
            raise ProtocolCScoringError(f"{label} differs from the supplied frozen C binding")
        if row["reader_adapter_tree_sha256"] != expected_reader_adapter_by_seed.get(
            str(expected.model_seed)
        ):
            raise ProtocolCScoringError(f"{label} uses the wrong frozen Reader adapter")
        if identity in observed:
            raise ProtocolCScoringError(f"duplicate acquisition identity: {identity}")
        if row["block_id"] != expected.block_id:
            raise ProtocolCScoringError(f"{label}.block_id differs from the frozen schedule")
        if _plain_int(row["block_index"], f"{label}.block_index", minimum=1) != (
            expected.block_index
        ):
            raise ProtocolCScoringError(f"{label}.block_index differs from seeded block order")
        if (
            _plain_int(row["candidate_position"], f"{label}.candidate_position", minimum=0)
            != expected.candidate_position
        ):
            raise ProtocolCScoringError(
                f"{label}.candidate_position differs from the frozen root roster"
            )
        arm_order = tuple(_array(row["arm_order"], f"{label}.arm_order"))
        if arm_order != expected.arm_order:
            raise ProtocolCScoringError(f"{label}.arm_order differs from seeded randomization")
        if expected.block_id in block_ids:
            raise ProtocolCScoringError(f"duplicate acquisition block_id: {expected.block_id}")

        outcome = row["reader_outcome"]
        belief = row["verified_belief"]
        if outcome not in READER_OUTCOMES:
            raise ProtocolCScoringError(f"{label}.reader_outcome is not registered")
        if belief not in {"same_color", "cross_color", "unknown"}:
            raise ProtocolCScoringError(f"{label}.verified_belief is invalid")
        if outcome == "accepted":
            if belief != identity[1]:
                raise ProtocolCScoringError(
                    f"{label} claims an accepted belief not grounded in the true mapping"
                )
        elif belief != "unknown":
            raise ProtocolCScoringError(
                f"{label} retains a known belief after a non-accepted Reader outcome"
            )
        if not isinstance(row["l1_completed"], bool):
            raise ProtocolCScoringError(f"{label}.l1_completed must be boolean")

        try:
            raw_acquisition = acquisition_from_json(row["raw_acquisition"])
            validate_acquisition_receipt(
                protocol_id=load_config()["protocol_id"],
                c_binding_id=str(row["c_binding_id"]),
                root=materialize_protocol_c_root(expected.root_id),
                mapping=expected.mapping,
                model_seed=expected.model_seed,
                acquisition=raw_acquisition,
            )
            derived = acquisition_record(expected, raw_acquisition)
        except ContractError as error:
            raise ProtocolCScoringError(f"{label} raw replay failed: {error}") from error
        for field, derived_value in derived.items():
            observed_value = row.get(field)
            matches = (
                canonical_sha256(observed_value) == canonical_sha256(derived_value)
                if field == "raw_acquisition"
                else observed_value == derived_value
            )
            if not matches:
                raise ProtocolCScoringError(
                    f"{label}.{field} differs from its replayed raw acquisition"
                )

        normalized = dict(row)
        normalized["arm_order"] = list(arm_order)
        normalized["_validated_raw_acquisition"] = raw_acquisition
        observed[identity] = normalized
        block_ids.add(expected.block_id)

    if set(observed) != set(expected_by_identity):
        raise ProtocolCScoringError("acquisition receipts do not close the frozen roster")
    if len({str(row["c_binding_id"]) for row in observed.values()}) != 1:
        raise ProtocolCScoringError("acquisition receipts mix multiple Protocol C bindings")
    return observed


def _validate_level(
    candidate: Any,
    *,
    label: str,
    expected_level_id: str,
    expected_belief: str,
    arm: str,
    cap_multiplier: int,
) -> dict[str, Any]:
    row = _object(candidate, label)
    _required(
        row,
        (
            "level_id",
            "belief_at_entry",
            "reader_call_count",
            "completed",
            "outcome",
            "actions",
            "action_cap",
            "oracle_actions",
            "penalized_normalized_cost",
            "first_effective_switch_alignment",
            *LEVEL_COUNT_FIELDS,
        ),
        label,
    )
    if row["level_id"] != expected_level_id:
        raise ProtocolCScoringError(f"{label} is not the registered {expected_level_id} row")
    if row["belief_at_entry"] != expected_belief:
        raise ProtocolCScoringError(f"{label}.belief_at_entry violates the arm intervention")
    if _plain_int(row["reader_call_count"], f"{label}.reader_call_count", minimum=0) != 0:
        raise ProtocolCScoringError("L2/L3 Reader calls are forbidden")

    completed = row["completed"]
    if not isinstance(completed, bool):
        raise ProtocolCScoringError(f"{label}.completed must be boolean")
    outcome = row["outcome"]
    if not isinstance(outcome, str) or not outcome:
        raise ProtocolCScoringError(f"{label}.outcome must be a non-empty string")
    actions = _plain_int(row["actions"], f"{label}.actions", minimum=0)
    action_cap = _plain_int(row["action_cap"], f"{label}.action_cap", minimum=1)
    oracle = _plain_int(row["oracle_actions"], f"{label}.oracle_actions", minimum=1)
    if action_cap != cap_multiplier * oracle:
        raise ProtocolCScoringError(f"{label}.action_cap is not the registered oracle multiple")
    if actions > action_cap:
        raise ProtocolCScoringError(f"{label}.actions exceeds its action cap")
    if completed:
        if outcome != "WIN" or actions == 0:
            raise ProtocolCScoringError(f"{label} has an inconsistent completed outcome")
        expected_cost = actions / oracle
    else:
        if outcome == "WIN":
            raise ProtocolCScoringError(f"{label} marks WIN as incomplete")
        if outcome == "ACTION_CAP" and actions != action_cap:
            raise ProtocolCScoringError(f"{label} ACTION_CAP stopped before its cap")
        expected_cost = action_cap / oracle
    cost = _finite_number(row["penalized_normalized_cost"], f"{label}.cost")
    if not math.isclose(cost, expected_cost, rel_tol=0, abs_tol=1e-12):
        raise ProtocolCScoringError(f"{label}.penalized_normalized_cost is inconsistent")
    if not isinstance(row["first_effective_switch_alignment"], bool):
        raise ProtocolCScoringError(f"{label}.first_effective_switch_alignment must be boolean")

    counts = {
        field: _plain_int(row[field], f"{label}.{field}", minimum=0) for field in LEVEL_COUNT_FIELDS
    }
    if counts["predictor_effect_exact_count"] > counts["predictor_effect_encountered_count"]:
        raise ProtocolCScoringError(f"{label} has more exact than encountered predictor effects")
    if counts["predictor_no_plan_fallback_count"] > counts["predictor_request_count"]:
        raise ProtocolCScoringError(f"{label} has unbound predictor no-plan fallbacks")
    if counts["invalid_predictor_output_count"] > counts["predictor_request_count"]:
        raise ProtocolCScoringError(f"{label} has unbound invalid predictor outputs")
    if arm == "level_reset" and any(
        counts[field]
        for field in (
            "predictor_request_count",
            "predictor_effect_encountered_count",
            "predictor_effect_exact_count",
            "predictor_no_plan_fallback_count",
            "invalid_predictor_output_count",
        )
    ):
        raise ProtocolCScoringError("Level Reset called or credited the predictor while UNKNOWN")
    if expected_belief == "unknown":
        if any(
            counts[field]
            for field in (
                "predictor_request_count",
                "predictor_effect_encountered_count",
                "predictor_effect_exact_count",
                "predictor_no_plan_fallback_count",
                "invalid_predictor_output_count",
            )
        ):
            raise ProtocolCScoringError("an UNKNOWN belief called or credited the predictor")
        if actions > 0 and counts["unknown_fallback_count"] == 0:
            raise ProtocolCScoringError("an UNKNOWN trajectory bypassed its registered fallback")
    else:
        if counts["unknown_fallback_count"]:
            raise ProtocolCScoringError("a known Full Carry belief used the UNKNOWN fallback")
        if actions > 0 and counts["predictor_request_count"] == 0:
            raise ProtocolCScoringError("a known Full Carry trajectory bypassed the predictor")

    normalized = dict(row)
    normalized["penalized_normalized_cost"] = cost
    normalized.update(counts)
    return normalized


def _validate_trajectories(
    trajectories: Sequence[Mapping[str, Any]],
    expected_by_identity: Mapping[tuple[str, str, int], ProtocolCRunBlock],
    receipts: Mapping[tuple[str, str, int], Mapping[str, Any]],
    *,
    expected_count: int,
    expected_level_count: int,
    cap_multiplier: int,
    expected_c_binding_id: str,
    expected_predictor_by_seed: Mapping[str, str],
    predictor_models_by_seed: Mapping[int, Any],
) -> list[dict[str, Any]]:
    if len(trajectories) != expected_count:
        raise ProtocolCScoringError(
            f"trajectory denominator mismatch: expected {expected_count}, got {len(trajectories)}"
        )
    expected_cells = {(*identity, arm) for identity in expected_by_identity for arm in ARMS}
    if len(expected_cells) != expected_count:
        raise ProtocolCScoringError("config and frozen trajectory schedule disagree")

    observed: set[tuple[str, str, int, str]] = set()
    normalized: list[dict[str, Any]] = []
    level_rows = 0
    for index, candidate in enumerate(trajectories):
        label = f"trajectory_rows[{index}]"
        row = _object(candidate, label)
        _required(
            row,
            (
                "schema",
                "block_id",
                "block_index",
                "candidate_position",
                "arm",
                "arm_order_index",
                "completed_all_levels",
                "primary_cost_l2_l3",
                "levels",
                "protocol_id",
                "c_binding_id",
                "acquisition_id",
                "acquisition_sha256",
                "predictor_checkpoint_sha256",
                "raw_trajectory",
            ),
            label,
        )
        if row["schema"] != TRAJECTORY_SCHEMA:
            raise ProtocolCScoringError(f"{label} has the wrong schema")
        _assert_complete_valid(row, label)
        base_identity = _identity(row, label)
        arm = row["arm"]
        if arm not in ARMS:
            raise ProtocolCScoringError(f"{label}.arm is not registered")
        cell = (*base_identity, arm)
        if cell not in expected_cells:
            raise ProtocolCScoringError(f"{label} is outside the frozen trajectory roster")
        if cell in observed:
            raise ProtocolCScoringError(f"duplicate trajectory identity: {cell}")

        block = expected_by_identity[base_identity]
        if row["c_binding_id"] != expected_c_binding_id:
            raise ProtocolCScoringError(f"{label} differs from the supplied frozen C binding")
        if row["predictor_checkpoint_sha256"] != expected_predictor_by_seed.get(
            str(block.model_seed)
        ):
            raise ProtocolCScoringError(f"{label} uses the wrong frozen conditioned predictor")
        receipt = receipts.get(base_identity)
        if receipt is None:
            raise ProtocolCScoringError(f"{label} lacks its shared L1 acquisition receipt")
        if row["block_id"] != block.block_id or row["block_id"] != receipt["block_id"]:
            raise ProtocolCScoringError(f"{label} is not bound to its shared L1 acquisition")
        if (
            row["c_binding_id"] != receipt["c_binding_id"]
            or row["acquisition_id"] != receipt["acquisition_id"]
            or row["acquisition_sha256"] != receipt["acquisition_sha256"]
        ):
            raise ProtocolCScoringError(
                f"{label} does not consume the exact shared L1 acquisition receipt"
            )
        if _plain_int(row["block_index"], f"{label}.block_index", minimum=1) != (block.block_index):
            raise ProtocolCScoringError(f"{label}.block_index differs from seeded block order")
        if (
            _plain_int(row["candidate_position"], f"{label}.candidate_position", minimum=0)
            != block.candidate_position
        ):
            raise ProtocolCScoringError(
                f"{label}.candidate_position differs from the frozen root roster"
            )
        order_index = _plain_int(row["arm_order_index"], f"{label}.arm_order_index", minimum=1)
        if order_index not in (1, 2) or block.arm_order[order_index - 1] != arm:
            raise ProtocolCScoringError(f"{label} violates the seeded within-block arm order")

        try:
            raw_trajectory = trajectory_from_json(row["raw_trajectory"])
            raw_acquisition = receipt["_validated_raw_acquisition"]
            validate_trajectory_result(
                protocol_id=load_config()["protocol_id"],
                c_binding_id=str(row["c_binding_id"]),
                root=materialize_protocol_c_root(block.root_id),
                mapping=block.mapping,
                model_seed=block.model_seed,
                arm=ProtocolCArm(str(arm)),
                acquisition=raw_acquisition,
                result=raw_trajectory,
                predictor_checkpoint_sha256=str(row["predictor_checkpoint_sha256"]),
                predictor=predictor_models_by_seed[block.model_seed],
            )
            derived = trajectory_record(
                block,
                receipt,
                raw_trajectory,
                arm_order_index=order_index,
            )
        except (ContractError, ValueError) as error:
            raise ProtocolCScoringError(f"{label} raw replay failed: {error}") from error
        for field, derived_value in derived.items():
            observed_value = row.get(field)
            matches = (
                canonical_sha256(observed_value) == canonical_sha256(derived_value)
                if field == "raw_trajectory"
                else observed_value == derived_value
            )
            if not matches:
                raise ProtocolCScoringError(
                    f"{label}.{field} differs from its replayed raw trajectory"
                )

        expected_belief = str(receipt["verified_belief"]) if arm == "full_carry" else "unknown"
        levels_value = _array(row["levels"], f"{label}.levels")
        if len(levels_value) != len(LEVEL_IDS):
            raise ProtocolCScoringError(f"{label} must contain exactly L2 and L3")
        levels = [
            _validate_level(
                level,
                label=f"{label}.levels[{level_index}]",
                expected_level_id=level_id,
                expected_belief=expected_belief,
                arm=str(arm),
                cap_multiplier=cap_multiplier,
            )
            for level_index, (level, level_id) in enumerate(
                zip(levels_value, LEVEL_IDS, strict=True)
            )
        ]
        level_rows += len(levels)
        completed_all = bool(receipt["l1_completed"]) and all(
            bool(level["completed"]) for level in levels
        )
        if row["completed_all_levels"] is not completed_all:
            raise ProtocolCScoringError(f"{label}.completed_all_levels is inconsistent")
        expected_primary = sum(float(level["penalized_normalized_cost"]) for level in levels) / len(
            levels
        )
        primary = _finite_number(row["primary_cost_l2_l3"], f"{label}.primary_cost_l2_l3")
        if not math.isclose(primary, expected_primary, rel_tol=0, abs_tol=1e-12):
            raise ProtocolCScoringError(f"{label}.primary_cost_l2_l3 is inconsistent")

        result = dict(row)
        result["levels"] = levels
        result["primary_cost_l2_l3"] = primary
        normalized.append(result)
        observed.add(cell)

    if observed != expected_cells:
        raise ProtocolCScoringError("trajectory rows do not close the frozen roster")
    if level_rows != expected_level_count:
        raise ProtocolCScoringError(
            f"L2/L3 level denominator mismatch: expected {expected_level_count}, got {level_rows}"
        )
    checkpoint_by_seed: dict[int, set[str]] = defaultdict(set)
    for row in normalized:
        checkpoint_by_seed[int(row["model_seed"])].add(str(row["predictor_checkpoint_sha256"]))
    if set(checkpoint_by_seed) != {0, 1, 2} or any(
        len(values) != 1 for values in checkpoint_by_seed.values()
    ):
        raise ProtocolCScoringError("trajectory rows mix predictor identities within a model seed")
    return normalized


def _root_summary(
    observations: Sequence[tuple[str, float]],
    *,
    expected_cells_per_root: int,
    draws: int,
    seed: int,
    analysis_unit: str,
) -> dict[str, Any]:
    by_root: dict[str, list[float]] = defaultdict(list)
    for root_id, value in observations:
        if not math.isfinite(value):
            raise ProtocolCScoringError("diagnostic observation must be finite")
        by_root[root_id].append(value)
    if not by_root or any(len(values) != expected_cells_per_root for values in by_root.values()):
        raise ProtocolCScoringError("diagnostic cells do not close equally inside every root")
    root_values = {root_id: sum(values) / len(values) for root_id, values in by_root.items()}
    interval = root_first_paired_bootstrap(root_values, draws=draws, seed=seed)
    return {
        "analysis_unit": analysis_unit,
        "registered_cells": len(observations),
        "independent_roots_n": interval["independent_roots_n"],
        "root_mean": interval["mean_paired_difference"],
        "root_bootstrap_ci95": interval["ci95"],
    }


def _trajectory_level_mean(row: Mapping[str, Any], field: str) -> float:
    levels = row["levels"]
    return sum(float(level[field]) for level in levels) / len(levels)


def _trajectory_count(row: Mapping[str, Any], field: str) -> int:
    return sum(int(level[field]) for level in row["levels"])


def _paired_root_differences(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_replicates_per_root_arm: int,
) -> dict[str, float]:
    by_root_arm: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        by_root_arm[(str(row["root_id"]), str(row["arm"]))].append(float(row["primary_cost_l2_l3"]))
    roots = sorted({str(row["root_id"]) for row in rows})
    differences: dict[str, float] = {}
    for root_id in roots:
        full = by_root_arm[(root_id, "full_carry")]
        reset = by_root_arm[(root_id, "level_reset")]
        if len(full) != expected_replicates_per_root_arm or len(reset) != (
            expected_replicates_per_root_arm
        ):
            raise ProtocolCScoringError("primary cells do not close inside a root/arm")
        differences[root_id] = sum(reset) / len(reset) - sum(full) / len(full)
    return differences


def _arm_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for arm in ARMS:
        selected = tuple(row for row in rows if row["arm"] == arm)
        if len(selected) != 64 * 2 * 3:
            raise ProtocolCScoringError(f"{arm} diagnostic denominator is incomplete")

        def summary(
            selector: Callable[[Mapping[str, Any]], float],
            unit: str,
            selected_rows: tuple[Mapping[str, Any], ...] = selected,
        ) -> dict[str, Any]:
            return _root_summary(
                [(str(row["root_id"]), selector(row)) for row in selected_rows],
                expected_cells_per_root=6,
                draws=draws,
                seed=seed,
                analysis_unit=unit,
            )

        technical_counts = {
            field: sum(_trajectory_count(row, field) for row in selected)
            for field in LEVEL_COUNT_FIELDS
        }
        encountered = technical_counts["predictor_effect_encountered_count"]
        exact = technical_counts["predictor_effect_exact_count"]
        output[arm] = {
            "primary_cost": summary(
                lambda row: float(row["primary_cost_l2_l3"]),
                "trajectory_cell_then_canonical_base_root",
            ),
            "three_level_completion": summary(
                lambda row: float(bool(row["completed_all_levels"])),
                "trajectory_cell_then_canonical_base_root",
            ),
            "episode_failure": summary(
                lambda row: float(not bool(row["completed_all_levels"])),
                "trajectory_cell_then_canonical_base_root",
            ),
            "l2_l3_completion": summary(
                lambda row: _trajectory_level_mean(row, "completed"),
                "L2_L3_within_trajectory_then_cell_then_canonical_base_root",
            ),
            "first_effective_switch_alignment": summary(
                lambda row: _trajectory_level_mean(row, "first_effective_switch_alignment"),
                "L2_L3_within_trajectory_then_cell_then_canonical_base_root",
            ),
            "action_cap_level_rate": summary(
                lambda row: (
                    sum(
                        float(
                            (not bool(level["completed"]))
                            and (
                                level["outcome"] == "ACTION_CAP"
                                or int(level["actions"]) == int(level["action_cap"])
                            )
                        )
                        for level in row["levels"]
                    )
                    / 2
                ),
                "L2_L3_within_trajectory_then_cell_then_canonical_base_root",
            ),
            "trajectory_any_event_root_first": {
                field: summary(
                    lambda row, field=field: float(_trajectory_count(row, field) > 0),
                    "trajectory_indicator_then_canonical_base_root",
                )
                for field in LEVEL_COUNT_FIELDS
                if field
                not in {
                    "predictor_effect_encountered_count",
                    "predictor_effect_exact_count",
                }
            },
            "raw_technical_event_counts_descriptive_only": technical_counts,
            "encountered_predictor_effect_exact": {
                "exact_events": exact,
                "encountered_events": encountered,
                "exact_rate": None if encountered == 0 else exact / encountered,
                "sampling_interval": None,
                "unit_note": "technical events are descriptive and do not enlarge n=64 roots",
            },
        }
    return output


def score_protocol_c(
    acquisition_receipts: Sequence[Mapping[str, Any]],
    trajectory_rows: Sequence[Mapping[str, Any]],
    *,
    expected_c_binding_id: str,
    expected_reader_adapter_by_seed: Mapping[str, str],
    expected_predictor_by_seed: Mapping[str, str],
    expected_predictor_path_by_seed: Mapping[str, str],
) -> dict[str, Any]:
    """Validate the frozen denominator and return the registered C analysis.

    The function accepts in-memory JSON-shaped records.  Extra provenance
    fields are allowed, but every scientific field consumed here is required
    and checked.  It never infers the roster from observed data: expected
    identities and arm order come from the frozen topology schedule.
    """

    config = load_config()
    expected_seed_keys = {"0", "1", "2"}
    if not isinstance(expected_c_binding_id, str) or len(expected_c_binding_id) != 64:
        raise ProtocolCScoringError("formal scoring requires one frozen C binding SHA-256")
    if (
        set(expected_reader_adapter_by_seed) != expected_seed_keys
        or set(expected_predictor_by_seed) != expected_seed_keys
    ):
        raise ProtocolCScoringError(
            "formal scoring requires frozen model identities for seeds 0,1,2"
        )
    if any(
        not isinstance(value, str) or len(value) != 64
        for value in (
            *expected_reader_adapter_by_seed.values(),
            *expected_predictor_by_seed.values(),
        )
    ):
        raise ProtocolCScoringError("formal model identities must be SHA-256 digests")
    predictor_models = _load_frozen_predictors(
        expected_predictor_path_by_seed,
        expected_predictor_by_seed,
    )
    denominator = config["fixed_denominator"]
    population = config["population"]
    analysis = config["analysis"]
    randomization = config["randomization"]
    schedule, expected_by_identity = _expected_schedule()

    receipts = _validate_receipts(
        acquisition_receipts,
        schedule,
        expected_by_identity,
        expected_count=int(denominator["registered_acquisition_receipts"]),
        expected_c_binding_id=expected_c_binding_id,
        expected_reader_adapter_by_seed=expected_reader_adapter_by_seed,
    )
    rows = _validate_trajectories(
        trajectory_rows,
        expected_by_identity,
        receipts,
        expected_count=int(denominator["registered_trajectory_rows"]),
        expected_level_count=int(denominator["registered_l2_l3_level_rows"]),
        cap_multiplier=int(config["design"]["action_cap"]["multiplier"]),
        expected_c_binding_id=expected_c_binding_id,
        expected_predictor_by_seed=expected_predictor_by_seed,
        predictor_models_by_seed=predictor_models,
    )

    roots = {block.root_id for block in schedule}
    expected_roots = int(population["confirmation_canonical_roots"])
    if len(roots) != expected_roots:
        raise ProtocolCScoringError("frozen schedule does not contain exactly 64 roots")
    draws = int(analysis["bootstrap"]["draws"])
    bootstrap_seed = int(randomization["bootstrap_seed"])
    root_differences = _paired_root_differences(
        rows,
        expected_replicates_per_root_arm=(
            len(population["mapping_twins"]) * len(population["model_seeds"])
        ),
    )
    primary = root_first_paired_bootstrap(
        root_differences,
        draws=draws,
        seed=bootstrap_seed,
    )
    if primary["independent_roots_n"] != expected_roots:
        raise ProtocolCScoringError("primary bootstrap did not receive exactly 64 roots")

    primary_by_model_seed: dict[str, Any] = {}
    for model_seed in population["model_seeds"]:
        selected = [row for row in rows if int(row["model_seed"]) == int(model_seed)]
        differences = _paired_root_differences(
            selected,
            expected_replicates_per_root_arm=len(population["mapping_twins"]),
        )
        primary_by_model_seed[str(model_seed)] = root_first_paired_bootstrap(
            differences,
            draws=draws,
            seed=bootstrap_seed,
        )

    primary_by_mapping: dict[str, Any] = {}
    for mapping in population["mapping_twins"]:
        selected = [row for row in rows if row["mapping"] == mapping]
        differences = _paired_root_differences(
            selected,
            expected_replicates_per_root_arm=len(population["model_seeds"]),
        )
        primary_by_mapping[str(mapping)] = root_first_paired_bootstrap(
            differences,
            draws=draws,
            seed=bootstrap_seed,
        )

    reader_counts = Counter(str(receipt["reader_outcome"]) for receipt in receipts.values())
    reader_outcome_counts = {outcome: reader_counts[outcome] for outcome in READER_OUTCOMES}
    reader_by_mapping_seed = {
        mapping: {
            str(model_seed): dict(
                sorted(
                    Counter(
                        str(receipt["reader_outcome"])
                        for (root_id, receipt_mapping, receipt_seed), receipt in receipts.items()
                        if receipt_mapping == mapping and receipt_seed == int(model_seed)
                    ).items()
                )
            )
            for model_seed in population["model_seeds"]
        }
        for mapping in population["mapping_twins"]
    }
    reader_accepted_root_first = _root_summary(
        [
            (root_id, float(receipt["reader_outcome"] == "accepted"))
            for (root_id, _mapping, _seed), receipt in receipts.items()
        ],
        expected_cells_per_root=6,
        draws=draws,
        seed=bootstrap_seed,
        analysis_unit="acquisition_cell_then_canonical_base_root",
    )

    full_rows = [row for row in rows if row["arm"] == "full_carry"]
    request_coverage: dict[str, dict[str, Any]] = {}
    for mapping in population["mapping_twins"]:
        request_coverage[str(mapping)] = {}
        for model_seed in population["model_seeds"]:
            selected = [
                row
                for row in full_rows
                if row["mapping"] == mapping and int(row["model_seed"]) == int(model_seed)
            ]
            requesting = sum(
                _trajectory_count(row, "predictor_request_count") > 0 for row in selected
            )
            if len(selected) != expected_roots:
                raise ProtocolCScoringError("predictor-request coverage cell is incomplete")
            request_coverage[str(mapping)][str(model_seed)] = {
                "registered_full_carry_trajectories": len(selected),
                "trajectories_with_predictor_request": requesting,
                "covered": requesting > 0,
            }
    all_request_cells_covered = all(
        cell["covered"] for by_seed in request_coverage.values() for cell in by_seed.values()
    )
    ci_lower_positive = float(primary["ci95"][0]) > 0
    support = bool(ci_lower_positive and all_request_cells_covered)
    if support:
        interpretation = "supports_registered_composition_claim"
    elif float(primary["ci95"][1]) < 0:
        interpretation = "registered_effect_favors_level_reset"
    else:
        interpretation = "registered_composition_claim_not_supported"

    return {
        "schema": "switchdoor-c-score-v1",
        "status": "PROTOCOL_C_SCORED",
        "c_binding_id": expected_c_binding_id,
        "fixed_denominator": {
            "canonical_roots": len(roots),
            "acquisition_receipts": len(receipts),
            "trajectory_rows": len(rows),
            "l2_l3_level_rows": sum(len(row["levels"]) for row in rows),
            "mapping_twins_per_root": len(population["mapping_twins"]),
            "paired_model_seeds_per_root": len(population["model_seeds"]),
            "arms_per_acquisition": len(ARMS),
            "closed": True,
        },
        "independent_unit": "canonical_base_root",
        "contrast": "level_reset_minus_full_carry",
        "primary": primary,
        "primary_by_model_seed_diagnostic_only": primary_by_model_seed,
        "primary_by_mapping_diagnostic_only": primary_by_mapping,
        "arms": _arm_diagnostics(rows, draws=draws, seed=bootstrap_seed),
        "reader_acquisition": {
            "registered_receipts": len(receipts),
            "outcome_counts": reader_outcome_counts,
            "outcome_counts_by_mapping_seed": reader_by_mapping_seed,
            "accepted_root_first": reader_accepted_root_first,
            "unit_note": "mapping and model-seed cells are repeated measures inside roots",
        },
        "predictor_request_coverage": request_coverage,
        "decision": {
            "ci_lower_bound_greater_than_zero": ci_lower_positive,
            "each_mapping_seed_has_full_carry_predictor_request": all_request_cells_covered,
            "primary_support_rule_satisfied": support,
            "interpretation": interpretation,
            "performance_is_not_a_validity_or_run_stopping_gate": True,
        },
        "claim_boundary": config["claim_boundary"],
    }


__all__ = [
    "ACQUISITION_SCHEMA",
    "LEVEL_COUNT_FIELDS",
    "READER_OUTCOMES",
    "TRAJECTORY_SCHEMA",
    "ProtocolCScoringError",
    "score_protocol_c",
]
