"""Model-agnostic training contracts and registered Stage 7 losses."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Any, Literal

import torch
from switchdoor_stage4b.model import state_dict_sha256
from switchdoor_three_level.layouts import TRANSFORMS

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    require_exact_fields,
    require_sha256,
)
from .design import TrainingJob
from .model import prepare_registered_initial_model

LatentSource = Literal["real", "p0_predicted", "pcont_predicted"]
Level = Literal["L2", "L3"]
MappingId = Literal["same_color", "cross_color"]
TransitionType = Literal["terminal", "self_loop", "progress", "neutral", "regress", "dead_end"]

PREDICTOR_INPUT_FIELDS = frozenset(
    {"current_real_RGB_vjepa_latent", "candidate_action", "typed_rule_condition"}
)
READOUT_INPUT_FIELDS = frozenset(
    {"one_real_or_one_step_predicted_successor_vjepa_latent", "typed_rule_condition"}
)
DEPLOYMENT_FORBIDDEN_FIELDS = frozenset(
    {
        "private_state",
        "exact_path",
        "gold_action",
        "remaining_primitive_cost",
        "root_id",
        "future_rgb",
    }
)

TRAINING_SCHEDULE_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "job",
    "training_job_sha256",
    "job_rng_seed",
    "training_roster_audit",
    "training_data_roster_sha256",
    "sampler_contract",
    "optimizer_updates",
    "effective_examples_per_optimizer_update",
    "sampled_examples",
    "sampled_row_ids_sha256",
    "nonempty_sampler_cells",
    "receipt_sha256",
}

TRAINING_MATERIALIZATION_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "job",
    "training_job_sha256",
    "component",
    "row_count",
    "semantic_row_ids_sha256",
    "row_content_manifest_sha256",
    "vjepa_identity_receipt_sha256",
    "producer_identity_sha256_by_source",
    "receipt_sha256",
}

TRAINING_EXECUTION_RECEIPT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "job",
    "training_job_sha256",
    "training_schedule_receipt_sha256",
    "training_materialization_receipt_sha256",
    "initial_model_state_receipt_sha256",
    "initial_model_state_sha256",
    "upstream_base_model_state_sha256",
    "sampled_row_ids_sha256",
    "predictor_residual_scale",
    "optimizer_updates_observed",
    "effective_examples_per_optimizer_update",
    "sampled_examples_observed",
    "final_model_state_sha256",
    "receipt_sha256",
}


@dataclass(frozen=True)
class PredictorTransition:
    """One server-internal, exact-environment transition used for P-cont."""

    transition_id: str
    root_id: str
    transform: str
    level: Level
    mapping: MappingId
    state_id: str
    successor_state_id: str
    current_frame_id: str
    next_frame_id: str
    action_index: int
    typed_rule: int
    transition_type: TransitionType

    def validate(self) -> None:
        if not all(
            isinstance(value, str) and value
            for value in (
                self.transition_id,
                self.root_id,
                self.transform,
                self.state_id,
                self.successor_state_id,
                self.current_frame_id,
                self.next_frame_id,
            )
        ):
            raise ContractError("predictor transition identities must be non-empty")
        if self.level not in {"L2", "L3"} or self.mapping not in {
            "same_color",
            "cross_color",
        }:
            raise ContractError("predictor transition has an unregistered cell")
        if self.transform not in TRANSFORMS:
            raise ContractError("predictor transition has an unregistered D4 transform")
        if isinstance(self.action_index, bool) or not 0 <= self.action_index < 5:
            raise ContractError("candidate action must be in [0, 4]")
        if isinstance(self.typed_rule, bool) or self.typed_rule not in {0, 1}:
            raise ContractError("typed rule must encode same/cross as 0/1")
        if self.typed_rule != (0 if self.mapping == "same_color" else 1):
            raise ContractError("typed rule disagrees with the registered mapping twin")
        if self.transition_type not in {
            "terminal",
            "self_loop",
            "progress",
            "neutral",
            "regress",
            "dead_end",
        }:
            raise ContractError("transition type is not registered")
        if (self.transition_type == "self_loop") != (self.current_frame_id == self.next_frame_id):
            raise ContractError("self-loop type disagrees with the frame identities")


@dataclass(frozen=True)
class CostCell:
    """Five successors at one real decision state for V-cost training."""

    cell_id: str
    root_id: str
    transform: str
    level: Level
    mapping: MappingId
    state_id: str
    typed_rule: int
    latent_source: LatentSource
    exact_remaining_primitive_costs: tuple[int, int, int, int, int]

    def validate(self) -> None:
        if not self.cell_id or not self.root_id or not self.state_id:
            raise ContractError("cost cell identities must be non-empty")
        if self.level not in {"L2", "L3"} or self.mapping not in {
            "same_color",
            "cross_color",
        }:
            raise ContractError("cost cell has an unregistered factor")
        if self.transform not in TRANSFORMS:
            raise ContractError("cost cell has an unregistered D4 transform")
        if (
            isinstance(self.typed_rule, bool)
            or self.typed_rule not in {0, 1}
            or self.typed_rule != (0 if self.mapping == "same_color" else 1)
        ):
            raise ContractError("cost cell typed rule disagrees with its mapping twin")
        if self.latent_source not in {"real", "p0_predicted", "pcont_predicted"}:
            raise ContractError("cost cell has an unregistered latent source")
        costs = self.exact_remaining_primitive_costs
        if len(costs) != 5 or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in costs
        ):
            raise ContractError("cost cell must provide five non-negative exact costs")


def validate_model_input_fields(kind: str, fields: Iterable[str]) -> tuple[str, ...]:
    """Fail closed if a deployment input can leak exact solver/private truth."""

    actual = frozenset(fields)
    expected = PREDICTOR_INPUT_FIELDS if kind == "pcont" else READOUT_INPUT_FIELDS
    if kind not in {"pcont", "vcost"}:
        raise ContractError("unknown trainable component")
    if actual & DEPLOYMENT_FORBIDDEN_FIELDS:
        raise ContractError("deployment input contains a forbidden supervision field")
    if actual != expected:
        raise ContractError(f"{kind} deployment input allowlist changed")
    return tuple(sorted(actual))


@lru_cache(maxsize=1)
def _expected_training_roster() -> tuple[
    dict[tuple[str, str, str, str, int, str, int], tuple[str, TransitionType]],
    dict[tuple[str, str, str, str, int, str], tuple[int, int, int, int, int]],
]:
    """Reconstruct the exact registered reachable-state/action population.

    Imports are intentionally local: :mod:`population` uses ``TransitionType``
    through the enumerator, so importing it while this module is initializing
    would create a cycle.
    """

    from .enumeration import enumerate_level_decisions
    from .population import materialize_pair_root, training_registry, training_transform_pairs

    transitions: dict[tuple[str, str, str, str, int, str, int], tuple[str, TransitionType]] = {}
    costs: dict[tuple[str, str, str, str, int, str], tuple[int, int, int, int, int]] = {}
    mapping_rules = (("same_color", 0), ("cross_color", 1))
    for root in training_registry():
        for transform_pair in training_transform_pairs():
            if transform_pair[0] != transform_pair[1]:
                raise ContractError("training D4 augmentation is no longer joint across levels")
            transform = transform_pair[0]
            materialized = materialize_pair_root(root, transform_pair)
            for level in materialized.levels:
                for mapping, typed_rule in mapping_rules:
                    decisions = enumerate_level_decisions(
                        root_id=root.root_id,
                        level_id=level.level_id,  # type: ignore[arg-type]
                        spec=level.spec,
                        mapping=mapping,  # type: ignore[arg-type]
                    )
                    for decision in decisions:
                        state_key = (
                            root.root_id,
                            transform,
                            level.level_id,
                            mapping,
                            typed_rule,
                            decision.state_id,
                        )
                        if state_key in costs:
                            raise ContractError("exact training state roster is duplicated")
                        costs[state_key] = decision.exact_remaining_costs
                        for action_index in range(5):
                            transition_key = (*state_key, action_index)
                            if transition_key in transitions:
                                raise ContractError(
                                    "exact training transition roster is duplicated"
                                )
                            transitions[transition_key] = (
                                decision.successor_state_ids[action_index],
                                decision.transition_types[action_index],
                            )
    if (
        {key[0] for key in costs} != {root.root_id for root in training_registry()}
        or {key[1] for key in costs} != set(TRANSFORMS)
        or {key[3] for key in costs} != {"same_color", "cross_color"}
        or len(transitions) != 5 * len(costs)
    ):
        raise ContractError("reconstructed training roster changed its registered factors")
    return transitions, costs


def audit_predictor_roster(rows: Sequence[PredictorTransition]) -> dict[str, Any]:
    """Bind P-cont to all reachable states and five actions in all 128x8x2x2 cells."""

    if not rows:
        raise ContractError("P-cont roster is empty")
    for row in rows:
        row.validate()
    identities = [row.transition_id for row in rows]
    if len(set(identities)) != len(identities):
        raise ContractError("P-cont roster contains duplicate transition identities")
    expected, expected_costs = _expected_training_roster()
    observed: dict[tuple[str, str, str, str, int, str, int], tuple[str, TransitionType]] = {}
    current_frames: dict[tuple[str, str, str, str, int, str], str] = {}
    for row in rows:
        key = (
            row.root_id,
            row.transform,
            row.level,
            row.mapping,
            row.typed_rule,
            row.state_id,
            row.action_index,
        )
        if key in observed:
            raise ContractError("P-cont roster duplicates one reachable state/action cell")
        observed[key] = (row.successor_state_id, row.transition_type)
        state_key = key[:-1]
        if state_key in current_frames and current_frames[state_key] != row.current_frame_id:
            raise ContractError("P-cont five-action cell uses different current real frames")
        current_frames[state_key] = row.current_frame_id
    if observed != expected:
        missing = len(set(expected) - set(observed))
        extra = len(set(observed) - set(expected))
        mismatched = sum(
            observed.get(key) is not None and observed[key] != value
            for key, value in expected.items()
        )
        raise ContractError(
            "P-cont roster differs from exact reachable-state enumeration "
            f"(missing={missing}, extra={extra}, mismatched={mismatched})"
        )
    semantic_row_ids = sorted(predictor_training_row_sha256(row) for row in rows)
    transition_types = Counter(row.transition_type for row in rows)
    return {
        "schema": "switchdoor-stage7-pcont-roster-audit-v1",
        "rows": len(rows),
        "unique_roots": 128,
        "d4_transforms": 8,
        "mapping_twins": 2,
        "levels": 2,
        "reachable_state_rule_cells": len(expected_costs),
        "actions_per_state": 5,
        "transition_type_counts": dict(sorted(transition_types.items())),
        "roster_sha256": canonical_sha256(semantic_row_ids),
    }


def audit_cost_roster(rows: Sequence[CostCell]) -> dict[str, Any]:
    """Pair real/P0/P-cont successors on every exact state/action/rule target."""

    if not rows:
        raise ContractError("V-cost roster is empty")
    for row in rows:
        row.validate()
    identities = [row.cell_id for row in rows]
    if len(set(identities)) != len(identities):
        raise ContractError("V-cost roster contains duplicate cell identities")
    _expected_transitions, expected = _expected_training_roster()
    grouped: dict[tuple[str, str, str, str, int, str], dict[LatentSource, tuple[int, ...]]] = {}
    for row in rows:
        key = (
            row.root_id,
            row.transform,
            row.level,
            row.mapping,
            row.typed_rule,
            row.state_id,
        )
        sources = grouped.setdefault(key, {})
        if row.latent_source in sources:
            raise ContractError("V-cost roster duplicates one state/source pairing")
        sources[row.latent_source] = row.exact_remaining_primitive_costs
    if set(grouped) != set(expected):
        raise ContractError("V-cost roster does not cover the exact reachable-state population")
    required_sources = {"real", "p0_predicted", "pcont_predicted"}
    for key, exact_costs in expected.items():
        sources = grouped[key]
        if set(sources) != required_sources or any(
            tuple(costs) != exact_costs for costs in sources.values()
        ):
            raise ContractError(
                "V-cost real/P0/P-cont rows are not strictly paired on one exact target"
            )
    semantic_row_ids = sorted(cost_training_row_sha256(row) for row in rows)
    return {
        "schema": "switchdoor-stage7-vcost-roster-audit-v1",
        "cells": len(rows),
        "unique_roots": 128,
        "d4_transforms": 8,
        "mapping_twins": 2,
        "levels": 2,
        "paired_state_rule_cells": len(expected),
        "latent_sources_per_state": 3,
        "actions_per_source_row": 5,
        "roster_sha256": canonical_sha256(semantic_row_ids),
    }


def sampler_contract(component: str) -> Any:
    """Return the sole machine sampler fact bound by schedule and job receipts."""

    if component == "p_cont":
        return load_config()["predictors"]["p_cont"]["sampler"]
    if component == "v_cost":
        return dict(load_config()["readouts"]["v_cost"]["sampler"])
    raise ContractError("unknown training component")


def predictor_training_row_sha256(row: PredictorTransition) -> str:
    row.validate()
    return canonical_sha256(
        {
            "root_id": row.root_id,
            "transform": row.transform,
            "level": row.level,
            "mapping": row.mapping,
            "typed_rule": row.typed_rule,
            "state_id": row.state_id,
            "action_index": row.action_index,
            "successor_state_id": row.successor_state_id,
            "transition_type": row.transition_type,
        }
    )


def cost_training_row_sha256(row: CostCell) -> str:
    row.validate()
    return canonical_sha256(
        {
            "root_id": row.root_id,
            "transform": row.transform,
            "level": row.level,
            "mapping": row.mapping,
            "typed_rule": row.typed_rule,
            "state_id": row.state_id,
            "latent_source": row.latent_source,
            "exact_remaining_primitive_costs": list(row.exact_remaining_primitive_costs),
        }
    )


def _pcont_expected_row_sha256(
    key: tuple[str, str, str, str, int, str, int],
    value: tuple[str, TransitionType],
) -> str:
    return canonical_sha256(
        {
            "root_id": key[0],
            "transform": key[1],
            "level": key[2],
            "mapping": key[3],
            "typed_rule": key[4],
            "state_id": key[5],
            "action_index": key[6],
            "successor_state_id": value[0],
            "transition_type": value[1],
        }
    )


def _vcost_expected_row_sha256(
    key: tuple[str, str, str, str, int, str],
    source: str,
    costs: tuple[int, int, int, int, int],
) -> str:
    return canonical_sha256(
        {
            "root_id": key[0],
            "transform": key[1],
            "level": key[2],
            "mapping": key[3],
            "typed_rule": key[4],
            "state_id": key[5],
            "latent_source": source,
            "exact_remaining_primitive_costs": list(costs),
        }
    )


def _ordered_group_keys(component: str, groups: Mapping[tuple[Any, ...], Any]) -> list[Any]:
    if component == "p_cont":
        precedence = {
            value: index
            for index, value in enumerate(
                load_config()["predictors"]["p_cont"]["transition_types_in_precedence_order"]
            )
        }
        return sorted(
            groups,
            key=lambda key: (
                ("L2", "L3").index(key[0]),
                key[1],
                key[2],
                precedence[key[3]],
            ),
        )
    if component == "v_cost":
        source_order = tuple(load_config()["readouts"]["v_cost"]["successor_latent_sources"])
        return sorted(
            groups,
            key=lambda key: (
                ("L2", "L3").index(key[0]),
                key[1],
                source_order.index(key[2]),
            ),
        )
    raise ContractError("unknown training component")


@lru_cache(maxsize=2)
def _expected_sampling_groups(component: str) -> tuple[tuple[str, ...], ...]:
    transitions, costs = _expected_training_roster()
    groups: dict[tuple[Any, ...], list[str]] = {}
    if component == "p_cont":
        for key, value in transitions.items():
            group = (key[2], key[4], key[6], value[1])
            groups.setdefault(group, []).append(_pcont_expected_row_sha256(key, value))
    elif component == "v_cost":
        sources = tuple(load_config()["readouts"]["v_cost"]["successor_latent_sources"])
        for key, exact_costs in costs.items():
            for source in sources:
                group = (key[2], key[4], source)
                groups.setdefault(group, []).append(
                    _vcost_expected_row_sha256(key, source, exact_costs)
                )
    else:
        raise ContractError("unknown training component")
    ordered = _ordered_group_keys(component, groups)
    return tuple(tuple(sorted(groups[key])) for key in ordered)


@lru_cache(maxsize=2)
def expected_training_row_ids(component: str) -> tuple[str, ...]:
    """Canonical semantic row IDs for one complete registered training roster."""

    row_ids = tuple(
        sorted(row_id for group in _expected_sampling_groups(component) for row_id in group)
    )
    if not row_ids or len(set(row_ids)) != len(row_ids):
        raise ContractError("registered training semantic row IDs are empty or duplicated")
    return row_ids


@lru_cache(maxsize=2)
def expected_training_row_labels(component: str) -> dict[str, dict[str, Any]]:
    """Discrete labels that must agree with each semantic row identity."""

    transitions, costs = _expected_training_roster()
    labels: dict[str, dict[str, Any]] = {}
    if component == "p_cont":
        for key, value in transitions.items():
            row_id = _pcont_expected_row_sha256(key, value)
            labels[row_id] = {"typed_rule": key[4], "action_index": key[6]}
    elif component == "v_cost":
        for key, exact_costs in costs.items():
            for source in load_config()["readouts"]["v_cost"]["successor_latent_sources"]:
                row_id = _vcost_expected_row_sha256(key, source, exact_costs)
                labels[row_id] = {
                    "typed_rule": key[4],
                    "exact_remaining_primitive_costs": list(exact_costs),
                }
    else:
        raise ContractError("unknown training component")
    if tuple(sorted(labels)) != expected_training_row_ids(component):
        raise ContractError("training row label registry differs from its semantic roster")
    return labels


def _expected_roster_sha256(component: str) -> str:
    return canonical_sha256(list(expected_training_row_ids(component)))


@cache
def _expected_sampled_schedule(job: TrainingJob, *, optimizer_updates: int) -> tuple[str, int]:
    groups = _expected_sampling_groups(job.component)
    if not groups or any(not group for group in groups):
        raise ContractError("registered training sampler has no nonempty cells")
    draws = optimizer_updates * load_config()["training"]["effective_examples_per_optimizer_update"]
    rng = random.Random(job.order_seed)
    selected: list[str] = []
    for _ in range(draws):
        group = groups[rng.randrange(len(groups))]
        selected.append(group[rng.randrange(len(group))])
    return canonical_sha256(selected), len(groups)


def _self_hashed(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["receipt_sha256"] = canonical_sha256(result)
    return result


def _validate_roster_audit(component: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("training roster audit is not an object")
    result = dict(value)
    expected_transitions, expected_costs = _expected_training_roster()
    if component == "p_cont":
        fields = {
            "schema",
            "rows",
            "unique_roots",
            "d4_transforms",
            "mapping_twins",
            "levels",
            "reachable_state_rule_cells",
            "actions_per_state",
            "transition_type_counts",
            "roster_sha256",
        }
        require_exact_fields(result, fields, label="P-cont roster audit")
        counts = result.get("transition_type_counts")
        expected_counts = dict(
            sorted(Counter(value[1] for value in expected_transitions.values()).items())
        )
        if (
            result.get("schema") != "switchdoor-stage7-pcont-roster-audit-v1"
            or result.get("unique_roots") != 128
            or result.get("d4_transforms") != 8
            or result.get("mapping_twins") != 2
            or result.get("levels") != 2
            or result.get("actions_per_state") != 5
            or result.get("rows") != len(expected_transitions)
            or result.get("reachable_state_rule_cells") != len(expected_costs)
            or isinstance(result.get("rows"), bool)
            or isinstance(result.get("reachable_state_rule_cells"), bool)
            or counts != expected_counts
            or result.get("roster_sha256") != _expected_roster_sha256("p_cont")
        ):
            raise ContractError("P-cont roster audit changed its exact registered population")
    elif component == "v_cost":
        fields = {
            "schema",
            "cells",
            "unique_roots",
            "d4_transforms",
            "mapping_twins",
            "levels",
            "paired_state_rule_cells",
            "latent_sources_per_state",
            "actions_per_source_row",
            "roster_sha256",
        }
        require_exact_fields(result, fields, label="V-cost roster audit")
        if (
            result.get("schema") != "switchdoor-stage7-vcost-roster-audit-v1"
            or result.get("unique_roots") != 128
            or result.get("d4_transforms") != 8
            or result.get("mapping_twins") != 2
            or result.get("levels") != 2
            or result.get("latent_sources_per_state") != 3
            or result.get("actions_per_source_row") != 5
            or result.get("cells") != 3 * len(expected_costs)
            or result.get("paired_state_rule_cells") != len(expected_costs)
            or isinstance(result.get("cells"), bool)
            or isinstance(result.get("paired_state_rule_cells"), bool)
            or result.get("roster_sha256") != _expected_roster_sha256("v_cost")
        ):
            raise ContractError("V-cost roster audit changed its exact registered population")
    else:
        raise ContractError("unknown training component")
    require_sha256(result.get("roster_sha256"), label="training roster")
    return result


def validate_training_schedule_receipt(
    value: Any,
    *,
    expected_job: TrainingJob,
    expected_optimizer_updates: int,
) -> dict[str, Any]:
    """Validate the bounded receipt for one private sampled-row schedule."""

    if not isinstance(value, Mapping):
        raise ContractError("training schedule receipt is not an object")
    require_exact_fields(value, TRAINING_SCHEDULE_RECEIPT_FIELDS, label="training schedule receipt")
    result = dict(value)
    receipt_sha = require_sha256(result.pop("receipt_sha256"), label="training schedule receipt")
    if receipt_sha != canonical_sha256(result):
        raise ContractError("training schedule receipt digest differs from its payload")
    result["receipt_sha256"] = receipt_sha
    audit = _validate_roster_audit(expected_job.component, result.get("training_roster_audit"))
    effective_batch = load_config()["training"]["effective_examples_per_optimizer_update"]
    expected_schedule_sha, expected_cells = _expected_sampled_schedule(
        expected_job, optimizer_updates=expected_optimizer_updates
    )
    if (
        isinstance(expected_optimizer_updates, bool)
        or not isinstance(expected_optimizer_updates, int)
        or expected_optimizer_updates <= 0
        or result.get("schema") != "switchdoor-stage7-training-schedule-receipt-v1"
        or result.get("protocol_id") != load_config()["protocol_id"]
        or result.get("scientific_config_sha256") != scientific_config_sha256()
        or result.get("job") != expected_job.to_dict()
        or result.get("training_job_sha256") != canonical_sha256(expected_job.to_dict())
        or result.get("job_rng_seed") != expected_job.order_seed
        or result.get("training_data_roster_sha256") != audit["roster_sha256"]
        or result.get("sampler_contract") != sampler_contract(expected_job.component)
        or result.get("optimizer_updates") != expected_optimizer_updates
        or result.get("effective_examples_per_optimizer_update") != effective_batch
        or result.get("sampled_examples") != expected_optimizer_updates * effective_batch
        or result.get("sampled_row_ids_sha256") != expected_schedule_sha
        or result.get("nonempty_sampler_cells") != expected_cells
        or isinstance(result.get("nonempty_sampler_cells"), bool)
    ):
        raise ContractError("training schedule differs from its registered job/roster/sampler")
    require_sha256(result.get("sampled_row_ids_sha256"), label="sampled row IDs")
    return result


def build_training_sample_schedule(
    job: TrainingJob,
    rows: Sequence[PredictorTransition] | Sequence[CostCell],
    *,
    optimizer_updates: int,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Audit the exact roster, then deterministically sample a private job order."""

    if (
        isinstance(optimizer_updates, bool)
        or not isinstance(optimizer_updates, int)
        or optimizer_updates <= 0
    ):
        raise ContractError("optimizer update budget must be a positive integer")
    groups: dict[tuple[Any, ...], list[str]] = {}
    if job.component == "p_cont":
        if any(not isinstance(row, PredictorTransition) for row in rows):
            raise ContractError("P-cont schedule received a non-predictor row")
        predictor_rows = [row for row in rows if isinstance(row, PredictorTransition)]
        audit = audit_predictor_roster(predictor_rows)
        for row in predictor_rows:
            key = (row.level, row.typed_rule, row.action_index, row.transition_type)
            groups.setdefault(key, []).append(predictor_training_row_sha256(row))
    elif job.component == "v_cost":
        if any(not isinstance(row, CostCell) for row in rows):
            raise ContractError("V-cost schedule received a non-cost row")
        cost_rows = [row for row in rows if isinstance(row, CostCell)]
        audit = audit_cost_roster(cost_rows)
        for row in cost_rows:
            key = (row.level, row.typed_rule, row.latent_source)
            groups.setdefault(key, []).append(cost_training_row_sha256(row))
    else:
        raise ContractError("unknown training component")
    group_order = _ordered_group_keys(job.component, groups)
    for values in groups.values():
        values.sort()
    if not group_order or any(not groups[key] for key in group_order):
        raise ContractError("registered training sampler contains an empty selected cell")
    draws = optimizer_updates * load_config()["training"]["effective_examples_per_optimizer_update"]
    rng = random.Random(job.order_seed)
    selected: list[str] = []
    for _ in range(draws):
        key = group_order[rng.randrange(len(group_order))]
        selected.append(groups[key][rng.randrange(len(groups[key]))])
    sampled_ids = tuple(selected)
    receipt = _self_hashed(
        {
            "schema": "switchdoor-stage7-training-schedule-receipt-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "job": job.to_dict(),
            "training_job_sha256": canonical_sha256(job.to_dict()),
            "job_rng_seed": job.order_seed,
            "training_roster_audit": audit,
            "training_data_roster_sha256": audit["roster_sha256"],
            "sampler_contract": sampler_contract(job.component),
            "optimizer_updates": optimizer_updates,
            "effective_examples_per_optimizer_update": load_config()["training"][
                "effective_examples_per_optimizer_update"
            ],
            "sampled_examples": draws,
            "sampled_row_ids_sha256": canonical_sha256(list(sampled_ids)),
            "nonempty_sampler_cells": len(group_order),
        }
    )
    return sampled_ids, validate_training_schedule_receipt(
        receipt,
        expected_job=job,
        expected_optimizer_updates=optimizer_updates,
    )


def _materialization_sources(component: str) -> tuple[str, ...]:
    if component == "p_cont":
        return ("real",)
    if component == "v_cost":
        return tuple(load_config()["readouts"]["v_cost"]["successor_latent_sources"])
    raise ContractError("unknown training component")


def _validated_row_content_manifest(component: str, value: Mapping[str, str]) -> dict[str, str]:
    expected = expected_training_row_ids(component)
    if set(value) != set(expected):
        raise ContractError("materialized training rows differ from the exact semantic roster")
    result = {
        row_id: require_sha256(value[row_id], label=f"materialized row {row_id}")
        for row_id in expected
    }
    return result


def build_training_materialization_receipt(
    job: TrainingJob,
    *,
    row_content_sha256_by_row_id: Mapping[str, str],
    vjepa_identity_receipt_sha256: str,
    producer_identity_sha256_by_source: Mapping[str, str],
) -> dict[str, Any]:
    """Bind private latent contents and their producers without exporting tensors."""

    rows = _validated_row_content_manifest(job.component, row_content_sha256_by_row_id)
    vjepa = require_sha256(vjepa_identity_receipt_sha256, label="V-JEPA identity receipt")
    sources = _materialization_sources(job.component)
    if set(producer_identity_sha256_by_source) != set(sources):
        raise ContractError("latent producer roster differs from the registered component")
    producers = {
        source: require_sha256(
            producer_identity_sha256_by_source[source],
            label=f"latent producer {source}",
        )
        for source in sources
    }
    if producers["real"] != vjepa:
        raise ContractError("real latent cache is not bound to the frozen V-JEPA identity")
    return _self_hashed(
        {
            "schema": "switchdoor-stage7-training-materialization-receipt-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "job": job.to_dict(),
            "training_job_sha256": canonical_sha256(job.to_dict()),
            "component": job.component,
            "row_count": len(rows),
            "semantic_row_ids_sha256": canonical_sha256(list(rows)),
            "row_content_manifest_sha256": canonical_sha256(rows),
            "vjepa_identity_receipt_sha256": vjepa,
            "producer_identity_sha256_by_source": producers,
        }
    )


def validate_training_materialization_receipt(
    value: Any,
    *,
    expected_job: TrainingJob,
    expected_producer_identity_sha256_by_source: Mapping[str, str] | None = None,
    row_content_sha256_by_row_id: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate a bounded cache receipt; optionally recheck the private manifest."""

    if not isinstance(value, Mapping):
        raise ContractError("training materialization receipt is not an object")
    require_exact_fields(
        value,
        TRAINING_MATERIALIZATION_RECEIPT_FIELDS,
        label="training materialization receipt",
    )
    result = dict(value)
    receipt_sha = require_sha256(
        result.pop("receipt_sha256"), label="training materialization receipt"
    )
    if receipt_sha != canonical_sha256(result):
        raise ContractError("training materialization receipt digest differs from its payload")
    result["receipt_sha256"] = receipt_sha
    expected_rows = expected_training_row_ids(expected_job.component)
    producers = result.get("producer_identity_sha256_by_source")
    sources = _materialization_sources(expected_job.component)
    if not isinstance(producers, Mapping) or set(producers) != set(sources):
        raise ContractError("training materialization producer roster changed")
    normalized_producers = {
        source: require_sha256(producers[source], label=f"latent producer {source}")
        for source in sources
    }
    vjepa = require_sha256(
        result.get("vjepa_identity_receipt_sha256"), label="V-JEPA identity receipt"
    )
    if (
        result.get("schema") != "switchdoor-stage7-training-materialization-receipt-v1"
        or result.get("protocol_id") != load_config()["protocol_id"]
        or result.get("scientific_config_sha256") != scientific_config_sha256()
        or result.get("job") != expected_job.to_dict()
        or result.get("training_job_sha256") != canonical_sha256(expected_job.to_dict())
        or result.get("component") != expected_job.component
        or result.get("row_count") != len(expected_rows)
        or isinstance(result.get("row_count"), bool)
        or result.get("semantic_row_ids_sha256") != canonical_sha256(list(expected_rows))
        or normalized_producers["real"] != vjepa
    ):
        raise ContractError("training materialization differs from its registered job")
    require_sha256(result.get("row_content_manifest_sha256"), label="row content manifest")
    if expected_producer_identity_sha256_by_source is not None:
        if set(expected_producer_identity_sha256_by_source) != set(sources):
            raise ContractError("expected latent producer roster changed")
        expected_producers = {
            source: require_sha256(
                expected_producer_identity_sha256_by_source[source],
                label=f"expected latent producer {source}",
            )
            for source in sources
        }
        if normalized_producers != expected_producers:
            raise ContractError("materialized latents come from different producers")
    if row_content_sha256_by_row_id is not None:
        rows = _validated_row_content_manifest(expected_job.component, row_content_sha256_by_row_id)
        if result.get("row_content_manifest_sha256") != canonical_sha256(rows):
            raise ContractError("private materialized rows differ from their locked manifest")
    return result


def tensor_content_sha256(value: torch.Tensor) -> str:
    """Stable identity for a dense materialized tensor before device-side casting."""

    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise ContractError("materialized training value must be a dense tensor")
    tensor = value.detach().cpu().contiguous()
    if (
        tensor.numel()
        and (torch.is_floating_point(tensor) or torch.is_complex(tensor))
        and not torch.isfinite(tensor).all()
    ):
        raise ContractError("materialized training tensor is non-finite")
    digest = hashlib.sha256()
    digest.update(canonical_json_bytes({"dtype": str(tensor.dtype), "shape": list(tensor.shape)}))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def pcont_materialized_row_content_sha256(
    current: torch.Tensor,
    action: torch.Tensor,
    typed_rule: torch.Tensor,
    target_next: torch.Tensor,
) -> str:
    return canonical_sha256(
        {
            "current": tensor_content_sha256(current),
            "action": tensor_content_sha256(action),
            "typed_rule": tensor_content_sha256(typed_rule),
            "target_next": tensor_content_sha256(target_next),
        }
    )


def vcost_materialized_row_content_sha256(
    successors: torch.Tensor,
    typed_rule: torch.Tensor,
    exact_remaining_primitive_costs: torch.Tensor,
) -> str:
    return canonical_sha256(
        {
            "successors": tensor_content_sha256(successors),
            "typed_rule": tensor_content_sha256(typed_rule),
            "exact_remaining_primitive_costs": tensor_content_sha256(
                exact_remaining_primitive_costs
            ),
        }
    )


def validate_training_execution_receipt(
    value: Any,
    *,
    expected_job: TrainingJob,
    training_schedule_receipt: Mapping[str, Any],
    training_materialization_receipt: Mapping[str, Any],
    expected_initial_model_state_receipt_sha256: str,
    expected_initial_model_state_sha256: str,
    expected_upstream_base_model_state_sha256: str,
    expected_predictor_residual_scale: float | None,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError("training execution receipt is not an object")
    require_exact_fields(
        value, TRAINING_EXECUTION_RECEIPT_FIELDS, label="training execution receipt"
    )
    result = dict(value)
    receipt_sha = require_sha256(result.pop("receipt_sha256"), label="training execution receipt")
    if receipt_sha != canonical_sha256(result):
        raise ContractError("training execution receipt digest differs from its payload")
    result["receipt_sha256"] = receipt_sha
    updates = training_schedule_receipt.get("optimizer_updates")
    if isinstance(updates, bool) or not isinstance(updates, int) or updates <= 0:
        raise ContractError("training execution update count is malformed")
    effective_batch = load_config()["training"]["effective_examples_per_optimizer_update"]
    initial_receipt_sha = require_sha256(
        expected_initial_model_state_receipt_sha256,
        label="initial model state receipt",
    )
    initial_state_sha = require_sha256(
        expected_initial_model_state_sha256,
        label="initial model state",
    )
    upstream_state_sha = require_sha256(
        expected_upstream_base_model_state_sha256,
        label="upstream base model state",
    )
    residual_scale = result.get("predictor_residual_scale")
    require_sha256(result.get("final_model_state_sha256"), label="final model state")
    if expected_job.component == "p_cont":
        if (
            expected_predictor_residual_scale is None
            or not math.isfinite(float(expected_predictor_residual_scale))
            or float(expected_predictor_residual_scale) <= 0
            or residual_scale != float(expected_predictor_residual_scale)
        ):
            raise ContractError("P-cont execution residual scale differs from its base checkpoint")
    elif expected_predictor_residual_scale is not None or residual_scale is not None:
        raise ContractError("V-cost execution cannot bind a predictor residual scale")
    if (
        result.get("schema") != "switchdoor-stage7-training-execution-receipt-v1"
        or result.get("protocol_id") != load_config()["protocol_id"]
        or result.get("scientific_config_sha256") != scientific_config_sha256()
        or result.get("job") != expected_job.to_dict()
        or result.get("training_job_sha256") != canonical_sha256(expected_job.to_dict())
        or result.get("training_schedule_receipt_sha256")
        != training_schedule_receipt.get("receipt_sha256")
        or result.get("training_materialization_receipt_sha256")
        != training_materialization_receipt.get("receipt_sha256")
        or result.get("initial_model_state_receipt_sha256") != initial_receipt_sha
        or result.get("initial_model_state_sha256") != initial_state_sha
        or result.get("upstream_base_model_state_sha256") != upstream_state_sha
        or result.get("sampled_row_ids_sha256")
        != training_schedule_receipt.get("sampled_row_ids_sha256")
        or result.get("optimizer_updates_observed") != updates
        or isinstance(result.get("optimizer_updates_observed"), bool)
        or result.get("effective_examples_per_optimizer_update") != effective_batch
        or result.get("sampled_examples_observed") != updates * effective_batch
        or isinstance(result.get("sampled_examples_observed"), bool)
    ):
        raise ContractError("training execution differs from its locked schedule/materialization")
    return result


def _build_training_execution_receipt(
    job: TrainingJob,
    *,
    schedule: Mapping[str, Any],
    materialization: Mapping[str, Any],
    initial_model_state_receipt_sha256: str,
    initial_model_state_sha256: str,
    upstream_base_model_state_sha256: str,
    sampled_row_ids: Sequence[str],
    optimizer_updates_observed: int,
    predictor_residual_scale: float | None,
    final_model_state_sha256: str,
) -> dict[str, Any]:
    value = _self_hashed(
        {
            "schema": "switchdoor-stage7-training-execution-receipt-v1",
            "protocol_id": load_config()["protocol_id"],
            "scientific_config_sha256": scientific_config_sha256(),
            "job": job.to_dict(),
            "training_job_sha256": canonical_sha256(job.to_dict()),
            "training_schedule_receipt_sha256": schedule["receipt_sha256"],
            "training_materialization_receipt_sha256": materialization["receipt_sha256"],
            "initial_model_state_receipt_sha256": require_sha256(
                initial_model_state_receipt_sha256,
                label="initial model state receipt",
            ),
            "initial_model_state_sha256": require_sha256(
                initial_model_state_sha256,
                label="initial model state",
            ),
            "upstream_base_model_state_sha256": require_sha256(
                upstream_base_model_state_sha256,
                label="upstream base model state",
            ),
            "sampled_row_ids_sha256": canonical_sha256(list(sampled_row_ids)),
            "predictor_residual_scale": predictor_residual_scale,
            "optimizer_updates_observed": optimizer_updates_observed,
            "effective_examples_per_optimizer_update": load_config()["training"][
                "effective_examples_per_optimizer_update"
            ],
            "sampled_examples_observed": len(sampled_row_ids),
            "final_model_state_sha256": require_sha256(
                final_model_state_sha256,
                label="final model state",
            ),
        }
    )
    return validate_training_execution_receipt(
        value,
        expected_job=job,
        training_schedule_receipt=schedule,
        training_materialization_receipt=materialization,
        expected_initial_model_state_receipt_sha256=initial_model_state_receipt_sha256,
        expected_initial_model_state_sha256=initial_model_state_sha256,
        expected_upstream_base_model_state_sha256=upstream_base_model_state_sha256,
        expected_predictor_residual_scale=predictor_residual_scale,
    )


def normalized_residual_mse(
    predicted_residual: torch.Tensor,
    target_next: torch.Tensor,
    current: torch.Tensor,
    *,
    residual_rms: float,
) -> torch.Tensor:
    """The P0-compatible normalized next-latent residual objective."""

    if (
        predicted_residual.shape != target_next.shape
        or target_next.shape != current.shape
        or predicted_residual.ndim != 3
    ):
        raise ContractError("P-cont loss tensors must share shape [B,T,D]")
    if not math.isfinite(float(residual_rms)) or residual_rms <= 0:
        raise ContractError("P-cont residual RMS must be finite and positive")
    tensors = (predicted_residual, target_next, current)
    if any(
        not torch.is_floating_point(value) or not torch.isfinite(value).all() for value in tensors
    ):
        raise ContractError("P-cont loss received a non-finite/non-floating tensor")
    target = (target_next.float() - current.float()) / float(residual_rms)
    return torch.nn.functional.mse_loss(predicted_residual.float(), target)


def _optimizer_step(
    loss: torch.Tensor,
    model: torch.nn.Module,
    optimizer: Any,
    clip_norm: float,
) -> float:
    if not torch.isfinite(loss):
        raise ContractError("training produced a non-finite loss")
    if not math.isfinite(float(clip_norm)) or clip_norm <= 0:
        raise ContractError("gradient clip must be finite and positive")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip_norm))
    if not torch.isfinite(norm):
        raise ContractError("training produced a non-finite gradient")
    optimizer.step()
    final_tensors = tuple(model.parameters()) + tuple(model.buffers())
    if not final_tensors or any(not torch.isfinite(tensor).all() for tensor in final_tensors):
        raise ContractError("optimizer step produced a non-finite model state")
    return float(loss.detach().cpu())


def _validate_registered_optimizer(
    optimizer: Any,
    model: torch.nn.Module,
    clip_norm: float,
    *,
    require_empty_state: bool,
) -> None:
    contract = load_config()["training"]["optimizer_contract"]
    if type(optimizer) is not torch.optim.AdamW or not optimizer.param_groups:
        raise ContractError("training optimizer is not the registered AdamW implementation")
    model_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_parameters = [
        parameter for group in optimizer.param_groups for parameter in group.get("params", [])
    ]
    if (
        len({id(parameter) for parameter in model_parameters}) != len(model_parameters)
        or len({id(parameter) for parameter in optimizer_parameters}) != len(optimizer_parameters)
        or {id(parameter) for parameter in optimizer_parameters}
        != {id(parameter) for parameter in model_parameters}
    ):
        raise ContractError("training optimizer parameter roster differs from the model")
    if require_empty_state and optimizer.state:
        raise ContractError("training optimizer must begin from an empty state")
    if any(
        float(group.get("lr", float("nan"))) != float(contract["learning_rate"])
        or float(group.get("weight_decay", float("nan"))) != float(contract["weight_decay"])
        or tuple(group.get("betas", ())) != tuple(contract["betas"])
        or float(group.get("eps", float("nan"))) != float(contract["eps"])
        or group.get("amsgrad") is not contract["amsgrad"]
        or group.get("maximize") is not contract["maximize"]
        for group in optimizer.param_groups
    ):
        raise ContractError("training optimizer hyperparameters differ from the registry")
    if float(clip_norm) != float(contract["gradient_clip"]):
        raise ContractError("training gradient clip differs from the registry")


def _validated_training_execution_inputs(
    job: TrainingJob,
    *,
    expected_component: str,
    sampled_row_ids: Sequence[str],
    training_schedule_receipt: Mapping[str, Any],
    training_materialization_receipt: Mapping[str, Any],
    row_content_sha256_by_row_id: Mapping[str, str],
) -> tuple[tuple[str, ...], dict[str, Any], dict[str, Any], dict[str, str]]:
    if job.component != expected_component:
        raise ContractError("training function received the wrong registered component")
    updates = training_schedule_receipt.get("optimizer_updates")
    if isinstance(updates, bool) or not isinstance(updates, int) or updates <= 0:
        raise ContractError("training schedule update count is malformed")
    schedule = validate_training_schedule_receipt(
        training_schedule_receipt,
        expected_job=job,
        expected_optimizer_updates=updates,
    )
    rows = _validated_row_content_manifest(job.component, row_content_sha256_by_row_id)
    materialization = validate_training_materialization_receipt(
        training_materialization_receipt,
        expected_job=job,
        row_content_sha256_by_row_id=rows,
    )
    sampled = tuple(sampled_row_ids)
    if (
        any(not isinstance(row_id, str) or row_id not in rows for row_id in sampled)
        or canonical_sha256(list(sampled)) != schedule["sampled_row_ids_sha256"]
        or len(sampled) != schedule["sampled_examples"]
    ):
        raise ContractError("training execution row order differs from the locked schedule")
    return sampled, schedule, materialization, rows


def _batch_row_ids(
    batch: Mapping[str, Any], *, cursor: int, sampled_row_ids: Sequence[str]
) -> tuple[str, ...]:
    value = batch.get("row_ids")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError("training batch row IDs are missing")
    observed = tuple(value)
    effective_batch = load_config()["training"]["effective_examples_per_optimizer_update"]
    if (
        len(observed) != effective_batch
        or any(not isinstance(row_id, str) for row_id in observed)
        or observed != tuple(sampled_row_ids[cursor : cursor + len(observed)])
    ):
        raise ContractError("effective training batch differs from the locked row order")
    return observed


def train_pcont_batches(
    *,
    job: TrainingJob,
    model: torch.nn.Module,
    batches: Iterable[Mapping[str, Any]],
    optimizer: Any,
    upstream_checkpoint: Mapping[str, Any],
    initial_model_state_receipt_sha256: str,
    expected_initial_model_state_sha256: str,
    residual_rms: float,
    registered_residual_scale: float,
    clip_norm: float,
    sampled_row_ids: Sequence[str],
    training_schedule_receipt: Mapping[str, Any],
    training_materialization_receipt: Mapping[str, Any],
    row_content_sha256_by_row_id: Mapping[str, str],
) -> dict[str, Any]:
    """Run the exact registered P-cont schedule over audited effective batches."""

    prepared = prepare_registered_initial_model(
        component=job.component,
        job_rng_seed=job.order_seed,
        model=model,
        upstream_checkpoint=upstream_checkpoint,
    )
    expected_initial_state = require_sha256(
        expected_initial_model_state_sha256, label="expected initial model state"
    )
    if prepared["initial_model_state_sha256"] != expected_initial_state:
        raise ContractError("actual P-cont model differs from its claimed registered initial state")
    sampled, schedule, materialization, rows = _validated_training_execution_inputs(
        job,
        expected_component="p_cont",
        sampled_row_ids=sampled_row_ids,
        training_schedule_receipt=training_schedule_receipt,
        training_materialization_receipt=training_materialization_receipt,
        row_content_sha256_by_row_id=row_content_sha256_by_row_id,
    )
    labels = expected_training_row_labels("p_cont")
    _validate_registered_optimizer(optimizer, model, clip_norm, require_empty_state=True)
    if prepared["predictor_residual_scale"] != float(registered_residual_scale) or float(
        residual_rms
    ) != float(registered_residual_scale):
        raise ContractError("P-cont residual scale differs from the bound P0 checkpoint")
    model.train()
    losses: list[float] = []
    cursor = 0
    for batch in batches:
        if cursor == 0 and state_dict_sha256(model.state_dict()) != expected_initial_state:
            raise ContractError("P-cont model changed between claim and its first optimizer step")
        _validate_registered_optimizer(optimizer, model, clip_norm, require_empty_state=False)
        if set(batch) != {"row_ids", "current", "action", "typed_rule", "target_next"}:
            raise ContractError("P-cont batch fields changed")
        batch_row_ids = _batch_row_ids(batch, cursor=cursor, sampled_row_ids=sampled)
        tensors = tuple(batch[name] for name in ("current", "action", "typed_rule", "target_next"))
        if any(not isinstance(value, torch.Tensor) for value in tensors):
            raise ContractError("P-cont batch contains a non-tensor model field")
        current, action, typed_rule, target_next = tensors
        if any(value.shape[0] != len(batch_row_ids) for value in tensors):
            raise ContractError("P-cont batch tensors differ from the effective row denominator")
        for index, row_id in enumerate(batch_row_ids):
            expected_label = labels[row_id]
            if (
                action[index].numel() != 1
                or typed_rule[index].numel() != 1
                or torch.is_floating_point(action)
                or torch.is_floating_point(typed_rule)
                or int(action[index].item()) != expected_label["action_index"]
                or int(typed_rule[index].item()) != expected_label["typed_rule"]
            ):
                raise ContractError("P-cont batch label differs from its semantic row")
            observed_content = pcont_materialized_row_content_sha256(
                current[index], action[index], typed_rule[index], target_next[index]
            )
            if observed_content != rows[row_id]:
                raise ContractError("P-cont batch tensor content differs from its locked row")
        predicted = model(batch["current"], batch["action"], batch["typed_rule"])
        loss = normalized_residual_mse(
            predicted,
            batch["target_next"],
            batch["current"],
            residual_rms=residual_rms,
        )
        losses.append(_optimizer_step(loss, model, optimizer, clip_norm))
        cursor += len(batch_row_ids)
    if cursor != len(sampled) or len(losses) != schedule["optimizer_updates"]:
        raise ContractError("P-cont execution did not consume its complete registered schedule")
    execution = _build_training_execution_receipt(
        job,
        schedule=schedule,
        materialization=materialization,
        initial_model_state_receipt_sha256=initial_model_state_receipt_sha256,
        initial_model_state_sha256=prepared["initial_model_state_sha256"],
        upstream_base_model_state_sha256=prepared["upstream_base_model_state_sha256"],
        sampled_row_ids=sampled,
        optimizer_updates_observed=len(losses),
        predictor_residual_scale=float(registered_residual_scale),
        final_model_state_sha256=state_dict_sha256(model.state_dict()),
    )
    return {
        "optimizer_steps": len(losses),
        "mean_loss": sum(losses) / len(losses),
        "training_execution_receipt": execution,
    }


def train_vcost_batches(
    *,
    job: TrainingJob,
    model: torch.nn.Module,
    batches: Iterable[Mapping[str, Any]],
    optimizer: Any,
    upstream_checkpoint: Mapping[str, Any],
    initial_model_state_receipt_sha256: str,
    expected_initial_model_state_sha256: str,
    clip_norm: float,
    sampled_row_ids: Sequence[str],
    training_schedule_receipt: Mapping[str, Any],
    training_materialization_receipt: Mapping[str, Any],
    row_content_sha256_by_row_id: Mapping[str, str],
    smooth_l1_weight: float = 1.0,
    listwise_weight: float = 1.0,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Run the exact V-cost schedule; exact costs never enter model forward."""

    prepared = prepare_registered_initial_model(
        component=job.component,
        job_rng_seed=job.order_seed,
        model=model,
        upstream_checkpoint=upstream_checkpoint,
    )
    expected_initial_state = require_sha256(
        expected_initial_model_state_sha256, label="expected initial model state"
    )
    if (
        prepared["initial_model_state_sha256"] != expected_initial_state
        or prepared["predictor_residual_scale"] is not None
    ):
        raise ContractError("actual V-cost model differs from its claimed registered initial state")
    sampled, schedule, materialization, manifest_rows = _validated_training_execution_inputs(
        job,
        expected_component="v_cost",
        sampled_row_ids=sampled_row_ids,
        training_schedule_receipt=training_schedule_receipt,
        training_materialization_receipt=training_materialization_receipt,
        row_content_sha256_by_row_id=row_content_sha256_by_row_id,
    )
    labels = expected_training_row_labels("v_cost")
    _validate_registered_optimizer(optimizer, model, clip_norm, require_empty_state=True)
    vcost_config = load_config()["readouts"]["v_cost"]
    if (
        float(smooth_l1_weight) != float(vcost_config["pointwise_loss"]["weight"])
        or float(listwise_weight) != float(vcost_config["listwise_loss"]["weight"])
        or float(temperature) != float(vcost_config["listwise_loss"]["temperature"])
    ):
        raise ContractError("V-cost loss hyperparameters differ from the registry")
    model.train()
    total_losses: list[float] = []
    absolute_losses: list[float] = []
    listwise_losses: list[float] = []
    cursor = 0
    for batch in batches:
        if cursor == 0 and state_dict_sha256(model.state_dict()) != expected_initial_state:
            raise ContractError("V-cost model changed between claim and its first optimizer step")
        _validate_registered_optimizer(optimizer, model, clip_norm, require_empty_state=False)
        if set(batch) != {
            "row_ids",
            "successors",
            "typed_rule",
            "exact_remaining_primitive_costs",
        }:
            raise ContractError("V-cost batch fields changed")
        batch_row_ids = _batch_row_ids(batch, cursor=cursor, sampled_row_ids=sampled)
        successors = batch["successors"]
        exact = batch["exact_remaining_primitive_costs"]
        typed_rule = batch["typed_rule"]
        if any(not isinstance(value, torch.Tensor) for value in (successors, exact, typed_rule)):
            raise ContractError("V-cost batch contains a non-tensor model field")
        if (
            successors.ndim != 4
            or successors.shape[1] != 5
            or exact.shape != (len(batch_row_ids), 5)
            or successors.shape[0] != len(batch_row_ids)
        ):
            raise ContractError("V-cost successors must have shape [B,5,T,D]")
        rows = successors.shape[0]
        if (
            typed_rule.ndim != 1
            or typed_rule.shape[0] != rows
            or torch.is_floating_point(typed_rule)
            or bool(((typed_rule < 0) | (typed_rule > 1)).any())
        ):
            raise ContractError("V-cost typed rule must have shape [B] with values 0/1")
        for index, row_id in enumerate(batch_row_ids):
            expected_label = labels[row_id]
            if (
                int(typed_rule[index].item()) != expected_label["typed_rule"]
                or exact[index].detach().cpu().tolist()
                != expected_label["exact_remaining_primitive_costs"]
            ):
                raise ContractError("V-cost batch label differs from its semantic row")
            observed_content = vcost_materialized_row_content_sha256(
                successors[index], typed_rule[index], exact[index]
            )
            if observed_content != manifest_rows[row_id]:
                raise ContractError("V-cost batch tensor content differs from its locked row")
        expanded_rule = typed_rule[:, None].expand(-1, 5).reshape(-1)
        predicted = model(
            successors.reshape(rows * 5, *successors.shape[2:]), expanded_rule
        ).reshape(rows, 5)
        loss, pieces = cost_to_go_loss(
            predicted,
            exact,
            smooth_l1_weight=smooth_l1_weight,
            listwise_weight=listwise_weight,
            temperature=temperature,
        )
        total_losses.append(_optimizer_step(loss, model, optimizer, clip_norm))
        absolute_losses.append(float(pieces["smooth_l1"].detach().cpu()))
        listwise_losses.append(float(pieces["soft_listwise"].detach().cpu()))
        cursor += len(batch_row_ids)
    if cursor != len(sampled) or len(total_losses) != schedule["optimizer_updates"]:
        raise ContractError("V-cost execution did not consume its complete registered schedule")
    execution = _build_training_execution_receipt(
        job,
        schedule=schedule,
        materialization=materialization,
        initial_model_state_receipt_sha256=initial_model_state_receipt_sha256,
        initial_model_state_sha256=prepared["initial_model_state_sha256"],
        upstream_base_model_state_sha256=prepared["upstream_base_model_state_sha256"],
        sampled_row_ids=sampled,
        optimizer_updates_observed=len(total_losses),
        predictor_residual_scale=None,
        final_model_state_sha256=state_dict_sha256(model.state_dict()),
    )
    return {
        "optimizer_steps": len(total_losses),
        "mean_loss": sum(total_losses) / len(total_losses),
        "mean_smooth_l1": sum(absolute_losses) / len(absolute_losses),
        "mean_soft_listwise": sum(listwise_losses) / len(listwise_losses),
        "training_execution_receipt": execution,
    }


def cost_to_go_loss(
    predicted_cost: torch.Tensor,
    exact_cost: torch.Tensor,
    *,
    smooth_l1_weight: float = 1.0,
    listwise_weight: float = 1.0,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Calibrate absolute cost and within-state action ordering jointly.

    Both tensors are [B,5].  Exact costs are supervision only; the V-cost model
    itself receives each successor latent plus the typed rule, never the exact
    target cost.  Lower predicted cost is better.
    """

    if predicted_cost.ndim != 2 or predicted_cost.shape != exact_cost.shape:
        raise ContractError("V-cost loss tensors must share shape [B,A]")
    if predicted_cost.shape[1] != 5:
        raise ContractError("V-cost listwise loss requires exactly five actions")
    if any(
        not math.isfinite(float(value)) or float(value) <= 0
        for value in (smooth_l1_weight, listwise_weight, temperature)
    ):
        raise ContractError("V-cost loss weights and temperature must be positive")
    if not torch.isfinite(predicted_cost).all() or not torch.isfinite(exact_cost).all():
        raise ContractError("V-cost loss received non-finite values")
    predicted = predicted_cost.float()
    target = exact_cost.float()
    absolute = torch.nn.functional.smooth_l1_loss(predicted, target)
    minimum = target.min(dim=1, keepdim=True).values
    minimum_mask = target == minimum
    target_distribution = minimum_mask.float() / minimum_mask.sum(dim=1, keepdim=True)
    predicted_log_distribution = torch.log_softmax(-predicted / float(temperature), dim=1)
    listwise = -(target_distribution * predicted_log_distribution).sum(dim=1).mean()
    total = float(smooth_l1_weight) * absolute + float(listwise_weight) * listwise
    return total, {"smooth_l1": absolute, "soft_listwise": listwise}


__all__ = [
    "CostCell",
    "DEPLOYMENT_FORBIDDEN_FIELDS",
    "PREDICTOR_INPUT_FIELDS",
    "PredictorTransition",
    "READOUT_INPUT_FIELDS",
    "TRAINING_EXECUTION_RECEIPT_FIELDS",
    "TRAINING_MATERIALIZATION_RECEIPT_FIELDS",
    "TRAINING_SCHEDULE_RECEIPT_FIELDS",
    "audit_cost_roster",
    "audit_predictor_roster",
    "build_training_sample_schedule",
    "build_training_materialization_receipt",
    "cost_training_row_sha256",
    "cost_to_go_loss",
    "normalized_residual_mse",
    "expected_training_row_ids",
    "expected_training_row_labels",
    "pcont_materialized_row_content_sha256",
    "predictor_training_row_sha256",
    "sampler_contract",
    "train_pcont_batches",
    "train_vcost_batches",
    "tensor_content_sha256",
    "TransitionType",
    "validate_model_input_fields",
    "validate_training_schedule_receipt",
    "validate_training_execution_receipt",
    "validate_training_materialization_receipt",
    "vcost_materialized_row_content_sha256",
]
