"""Deterministic, lineage-robust selection for the Stage 7 development panel.

The development panel is deliberately exposed.  This module therefore selects
one *complete recipe* only; it never selects an initialization lineage and it
never consumes confirmation rows.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DEVELOPMENT_ARM_IDS = (
    "p0__v2__stateless",
    "p0__v2__guarded",
    "p0__vcost__stateless",
    "p0__vcost__guarded",
    "pcont__v2__stateless",
    "pcont__v2__guarded",
    "pcont__vcost__stateless",
    "pcont__vcost__guarded",
)
SELECTION_CRITERION = (
    "maximize_worst_lineage_mean_completed_levels",
    "maximize_worst_lineage_full_episode_completion_rate",
    "minimize_worst_lineage_l2_action_cap_rate",
    "minimize_root_first_mean_penalized_action_cost",
    "minimize_recipe_complexity",
    "lexicographic_arm_id",
)
DEVELOPMENT_SCHEMA = "switchdoor-stage7-development-episode-v1"
SELECTION_LOCK_SCHEMA = "switchdoor-stage7-selection-lock-v1"
_COUNT_FIELDS = (
    "invalid_model_outputs",
    "fallback_actions",
    "guard_interventions",
    "nonprogress_actions",
    "self_loops",
    "short_cycles",
)
_FACTOR_METRICS = (
    "mean_completed_levels",
    "full_episode_completion_rate",
    "l2_action_cap_rate",
    "l3_action_cap_rate",
    "root_first_mean_penalized_action_cost",
)
_FACTOR_EFFECTS = (
    "predictor",
    "readout",
    "controller",
    "predictor_x_readout",
    "predictor_x_controller",
    "readout_x_controller",
    "predictor_x_readout_x_controller",
)


def _fail(message: str) -> None:
    from .contracts import ContractError

    raise ContractError(message)


def _config() -> dict[str, Any]:
    from .config import load_config

    value = load_config()
    if not isinstance(value, dict):
        _fail("scientific config must be one JSON object")
    return value


def _config_sha256() -> str:
    from .config import scientific_config_sha256

    return str(scientific_config_sha256())


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        _fail(f"{label} must be finite")
    return result


def _nonnegative_int(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return int(value)


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        _fail(f"{label} must be a lowercase SHA-256 digest")
    return value


def _development_config() -> dict[str, Any]:
    value = _config().get("population", {}).get("development")
    if not isinstance(value, dict):
        _fail("config lacks population.development")
    required = {
        "roots": 64,
        "factorial_cells": 8,
        "episode_rows": 6_144,
        "levels": ["L2", "L3"],
    }
    for key, expected in required.items():
        if value.get(key) != expected:
            _fail(f"population.development.{key} differs from the registered design")
    mappings = value.get("mapping_twins")
    lineages = value.get("lineages")
    if (
        mappings != ["same_color", "cross_color"]
        or not isinstance(lineages, list)
        or len(lineages) != 6
        or len(set(lineages)) != 6
        or any(not isinstance(item, str) or not item for item in lineages)
    ):
        _fail("development mapping or lineage roster changed")
    return value


def registered_recipes() -> dict[str, dict[str, str]]:
    """Materialize the registered 2x2x2 cells from the config factor levels."""

    factors = _config().get("factors")
    if not isinstance(factors, dict):
        _fail("config lacks the registered factors")
    if (
        factors.get("predictor") != ["p_old", "p_cont"]
        or factors.get("readout") != ["v2", "v_cost"]
        or factors.get("controller") != ["stateless", "g_guard"]
    ):
        _fail("factor levels or their simplicity order changed")
    predictor_names = {"p_old": "p0", "p_cont": "pcont"}
    readout_names = {"v2": "v2", "v_cost": "vcost"}
    controller_names = {"stateless": "stateless", "g_guard": "guarded"}
    result: dict[str, dict[str, str]] = {}
    for predictor in factors["predictor"]:
        for readout in factors["readout"]:
            for controller in factors["controller"]:
                arm_id = "__".join(
                    (
                        predictor_names[predictor],
                        readout_names[readout],
                        controller_names[controller],
                    )
                )
                result[arm_id] = {
                    "predictor": predictor,
                    "readout": readout,
                    "controller": controller,
                }
    if set(result) != set(DEVELOPMENT_ARM_IDS):
        _fail("config factors do not produce the registered eight development arms")
    configured = _config().get("recipes")
    if not isinstance(configured, list) or len(configured) != 8:
        _fail("config lacks the eight explicit recipe records")
    configured_by_arm: dict[str, dict[str, str]] = {}
    for row in configured:
        if not isinstance(row, dict) or set(row) != {
            "arm_id",
            "predictor",
            "readout",
            "controller",
        }:
            _fail("configured recipe schema changed")
        arm_id = str(row["arm_id"])
        if arm_id in configured_by_arm:
            _fail("configured recipe arm is duplicated")
        configured_by_arm[arm_id] = {
            "predictor": str(row["predictor"]),
            "readout": str(row["readout"]),
            "controller": str(row["controller"]),
        }
    if configured_by_arm != result:
        _fail("explicit recipe records disagree with the config factors")
    development = _config().get("development", {})
    if (
        development.get("selection_criterion") != list(SELECTION_CRITERION)
        or development.get("simplicity_order") != list(DEVELOPMENT_ARM_IDS)
        or development.get("recipe_complexity")
        != "count_of_repaired_factor_levels_among_p_cont_v_cost_and_g_guard"
    ):
        _fail("development selection or simplicity contract changed")
    return result


def _simplicity_rank(recipe: Mapping[str, str]) -> int:
    factors = _config()["factors"]
    return sum(
        list(factors[name]).index(recipe[name]) for name in ("predictor", "readout", "controller")
    )


def _validate_row(row: Mapping[str, Any]) -> dict[str, Any]:
    config = _config()
    required = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "root_id",
        "mapping",
        "lineage_id",
        "arm_id",
        "completed_levels",
        "full_episode_completed",
        "l2_action_cap_hit",
        "l3_action_cap_hit",
        "penalized_action_cost",
        *_COUNT_FIELDS,
    }
    if set(row) != required:
        _fail("development row has missing or extra fields")
    if (
        row.get("schema") != DEVELOPMENT_SCHEMA
        or row.get("protocol_id") != config.get("protocol_id")
        or row.get("scientific_config_sha256") != _config_sha256()
        or row.get("arm_id") not in DEVELOPMENT_ARM_IDS
    ):
        _fail("development row identity differs from this protocol")
    development = _development_config()
    if (
        row.get("mapping") not in development["mapping_twins"]
        or row.get("lineage_id") not in development["lineages"]
    ):
        _fail("development row has an unregistered mapping or lineage")
    root_id = row.get("root_id")
    if not isinstance(root_id, str) or not root_id:
        _fail("development root id must be non-empty text")
    completed = row.get("completed_levels")
    full = row.get("full_episode_completed")
    cap = row.get("l2_action_cap_hit")
    l3_cap = row.get("l3_action_cap_hit")
    if (
        not isinstance(completed, int)
        or isinstance(completed, bool)
        or not 0 <= completed <= 2
        or not isinstance(full, bool)
        or full is not (completed == 2)
        or not isinstance(cap, bool)
        or not isinstance(l3_cap, bool)
        or completed != int(not cap) + int(not l3_cap)
    ):
        _fail("development completion or L2-cap fields are inconsistent")
    cost = _finite(row.get("penalized_action_cost"), label="penalized action cost")
    if cost < 0:
        _fail("penalized action cost must be non-negative")
    counts = {field: _nonnegative_int(row.get(field), label=field) for field in _COUNT_FIELDS}
    return {
        "root_id": root_id,
        "mapping": str(row["mapping"]),
        "lineage_id": str(row["lineage_id"]),
        "arm_id": str(row["arm_id"]),
        "completed_levels": int(completed),
        "full_episode_completed": bool(full),
        "l2_action_cap_hit": bool(cap),
        "l3_action_cap_hit": bool(l3_cap),
        "penalized_action_cost": cost,
        **counts,
    }


def validate_development_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """Close the exact 64 x 2 x 6 x 8 development denominator."""

    development = _development_config()
    if len(rows) != development["episode_rows"]:
        _fail("development denominator is not exactly 6144 rows")
    validated: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    roots: set[str] = set()
    for source in rows:
        if not isinstance(source, Mapping):
            _fail("development row must be an object")
        row = _validate_row(source)
        identity = (
            row["root_id"],
            row["mapping"],
            row["lineage_id"],
            row["arm_id"],
        )
        if identity in validated:
            _fail("development panel contains a duplicate cell")
        validated[identity] = row
        roots.add(row["root_id"])
    if len(roots) != development["roots"]:
        _fail("development panel does not contain exactly 64 roots")
    expected = {
        (root, mapping, lineage, arm)
        for root in roots
        for mapping in development["mapping_twins"]
        for lineage in development["lineages"]
        for arm in DEVELOPMENT_ARM_IDS
    }
    if set(validated) != expected:
        _fail("development panel is not the complete registered Cartesian product")
    from .design import expected_development_keys

    if set(validated) != set(expected_development_keys()):
        _fail("development panel identities differ from the registered exposed schedule")
    return validated


def summarize_development_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return eight aggregate summaries; no root or per-lineage values escape."""

    panel = validate_development_rows(rows)
    development = _development_config()
    recipes = registered_recipes()
    summaries: list[dict[str, Any]] = []
    for arm_id in DEVELOPMENT_ARM_IDS:
        arm_rows = [row for row in panel.values() if row["arm_id"] == arm_id]
        by_lineage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in arm_rows:
            by_lineage[row["lineage_id"]].append(row)
            by_root[row["root_id"]].append(row)
        if (
            set(by_lineage) != set(development["lineages"])
            or any(len(values) != 128 for values in by_lineage.values())
            or len(by_root) != 64
            or any(len(values) != 12 for values in by_root.values())
        ):
            _fail("development repeated-measure block changed")
        lineage_completed = [
            statistics.fmean(row["completed_levels"] for row in by_lineage[lineage])
            for lineage in development["lineages"]
        ]
        lineage_full = [
            statistics.fmean(row["full_episode_completed"] for row in by_lineage[lineage])
            for lineage in development["lineages"]
        ]
        lineage_caps = [
            statistics.fmean(row["l2_action_cap_hit"] for row in by_lineage[lineage])
            for lineage in development["lineages"]
        ]
        root_costs = [
            statistics.fmean(row["penalized_action_cost"] for row in root_rows)
            for root_rows in by_root.values()
        ]
        successful_roots = {row["root_id"] for row in arm_rows if row["full_episode_completed"]}
        successful_lineages = {
            row["lineage_id"] for row in arm_rows if row["full_episode_completed"]
        }
        recipe = recipes[arm_id]
        summaries.append(
            {
                "arm_id": arm_id,
                "recipe": dict(recipe),
                "episode_rows": len(arm_rows),
                "worst_lineage_mean_completed_levels": min(lineage_completed),
                "worst_lineage_full_episode_completion_rate": min(lineage_full),
                "worst_lineage_l2_action_cap_rate": max(lineage_caps),
                "mean_completed_levels": statistics.fmean(
                    row["completed_levels"] for row in arm_rows
                ),
                "full_episode_completion_rate": statistics.fmean(
                    row["full_episode_completed"] for row in arm_rows
                ),
                "l2_action_cap_rate": statistics.fmean(
                    row["l2_action_cap_hit"] for row in arm_rows
                ),
                "l3_action_cap_rate": statistics.fmean(
                    row["l3_action_cap_hit"] for row in arm_rows
                ),
                "root_first_mean_penalized_action_cost": statistics.fmean(root_costs),
                "full_success_root_count": len(successful_roots),
                "full_success_lineage_count": len(successful_lineages),
                "simplicity_rank": _simplicity_rank(recipe),
                **{
                    f"{field}_count": sum(row[field] for row in arm_rows) for field in _COUNT_FIELDS
                },
            }
        )
    return summaries


def descriptive_factor_effects(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute the seven balanced 2x2x2 contrasts without inferential claims."""

    if len(summaries) != 8 or {row.get("arm_id") for row in summaries} != set(DEVELOPMENT_ARM_IDS):
        _fail("factor effects require the complete eight-cell summary")
    signs: dict[str, dict[str, int]] = {}
    for row in summaries:
        recipe = row.get("recipe")
        if not isinstance(recipe, Mapping):
            _fail("factor summary lacks a recipe")
        signs[str(row["arm_id"])] = {
            "predictor": 1 if recipe.get("predictor") == "p_cont" else -1,
            "readout": 1 if recipe.get("readout") == "v_cost" else -1,
            "controller": 1 if recipe.get("controller") == "g_guard" else -1,
        }
    factors_by_effect = {
        "predictor": ("predictor",),
        "readout": ("readout",),
        "controller": ("controller",),
        "predictor_x_readout": ("predictor", "readout"),
        "predictor_x_controller": ("predictor", "controller"),
        "readout_x_controller": ("readout", "controller"),
        "predictor_x_readout_x_controller": ("predictor", "readout", "controller"),
    }
    effects: dict[str, dict[str, float]] = {}
    for metric in _FACTOR_METRICS:
        by_arm = {
            str(row["arm_id"]): _finite(row.get(metric), label=f"factor metric {metric}")
            for row in summaries
        }
        effects[metric] = {}
        for effect in _FACTOR_EFFECTS:
            factors = factors_by_effect[effect]
            positive = [
                by_arm[arm_id]
                for arm_id, arm_signs in signs.items()
                if math.prod(arm_signs[factor] for factor in factors) == 1
            ]
            negative = [
                by_arm[arm_id]
                for arm_id, arm_signs in signs.items()
                if math.prod(arm_signs[factor] for factor in factors) == -1
            ]
            if len(positive) != 4 or len(negative) != 4:
                _fail("factor contrast is not balanced")
            effects[metric][effect] = statistics.fmean(positive) - statistics.fmean(negative)
    return {
        "contrast_orientation": (
            "repaired_or_positive_interaction_minus_old_or_negative_interaction"
        ),
        "inferential_or_promotion_eligible": False,
        "effects": effects,
    }


def _selection_rank(summary: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        -float(summary["worst_lineage_mean_completed_levels"]),
        -float(summary["worst_lineage_full_episode_completion_rate"]),
        float(summary["worst_lineage_l2_action_cap_rate"]),
        float(summary["root_first_mean_penalized_action_cost"]),
        int(summary["simplicity_rank"]),
        str(summary["arm_id"]),
    )


def create_selection_lock(
    rows: Sequence[Mapping[str, Any]],
    *,
    scientific_freeze: Mapping[str, Any],
    development_execution_audit: Mapping[str, Any],
    development_execution_source_receipt: Mapping[str, Any],
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Select one recipe only after exact replay closes every development source."""

    summaries = summarize_development_rows(rows)
    if len(summaries) != 8:
        _fail("selection requires all eight development cells")
    selected = min(summaries, key=_selection_rank)
    development = _development_config()
    from .binding import validate_scientific_freeze
    from .design import development_schedule_manifest
    from .population import population_manifest
    from .replay import (
        validate_development_execution_audit,
        validate_execution_source_receipt,
    )

    development_schedule_sha256 = str(development_schedule_manifest()["schedule_sha256"])
    freeze = validate_scientific_freeze(scientific_freeze)
    audit = validate_development_execution_audit(development_execution_audit)
    source = validate_execution_source_receipt(
        development_execution_source_receipt, phase="development"
    )
    source_bindings = source["source_bindings"]
    rows_sha256 = _canonical_sha256(list(rows))
    freeze_sha256 = str(freeze["scientific_freeze_sha256"])
    training_receipts = list(source["training_receipt_sha256_set"])
    frozen_files = freeze["runtime_binding"]["scientific_file_receipts"]
    expected_population_sha256 = _canonical_sha256(population_manifest("development"))
    if (
        audit["scientific_freeze_sha256"] != freeze_sha256
        or audit["development_schedule_sha256"] != development_schedule_sha256
        or audit["development_rows_sha256"] != rows_sha256
        or audit["training_receipt_sha256_set"] != training_receipts
        or source_bindings["scientific_freeze"] != freeze_sha256
        or source_bindings["schedule"] != development_schedule_sha256
        or source_bindings["scored_rows"] != rows_sha256
        or source_bindings["population_manifest"] != expected_population_sha256
        or source_bindings["stage4b_qualified_capsule"] != frozen_files["stage4b_qualified_capsule"]
        or source_bindings["stage6_formal_score"] != frozen_files["stage6_formal_score"]
    ):
        _fail("development replay sources do not bind the rows, freeze, or registered design")
    source_revision = str(freeze["source_revision"])
    identities = sorted(
        (str(row["root_id"]), str(row["mapping"]), str(row["lineage_id"]), str(row["arm_id"]))
        for row in rows
    )
    value = {
        "schema": SELECTION_LOCK_SCHEMA,
        "protocol_id": _config()["protocol_id"],
        "scientific_config_sha256": _config_sha256(),
        "development_rows_expected_observed": [6_144, len(rows)],
        "development_roots": 64,
        "mapping_twins": list(development["mapping_twins"]),
        "registered_development_lineages": list(development["lineages"]),
        "all_registered_lineages_used_for_every_recipe": True,
        "lineage_or_seed_selection_performed": False,
        "selection_criterion": list(SELECTION_CRITERION),
        "arm_summaries": sorted(summaries, key=lambda item: str(item["arm_id"])),
        "descriptive_factor_effects": descriptive_factor_effects(summaries),
        "selected_arm_id": selected["arm_id"],
        "selected_recipe": dict(selected["recipe"]),
        "development_roster_sha256": _canonical_sha256(identities),
        "development_schedule_sha256": development_schedule_sha256,
        "complete_development_score_sha256": rows_sha256,
        "training_receipt_sha256_set": training_receipts,
        "scientific_freeze_sha256": freeze_sha256,
        "development_checkpoint_stack_manifest_sha256": source_bindings[
            "checkpoint_stack_manifest"
        ],
        "development_execution_audit_sha256": _canonical_sha256(audit),
        "development_execution_source_receipt_sha256": _canonical_sha256(source),
        "development_population_manifest_sha256": expected_population_sha256,
        "stage4b_qualified_capsule_sha256": source_bindings["stage4b_qualified_capsule"],
        "stage6_formal_score_sha256": source_bindings["stage6_formal_score"],
        "source_revision": source_revision,
        "confirmation_rows_used": False,
    }
    value["selection_lock_sha256"] = _canonical_sha256(value)
    if output_path is not None:
        from .contracts import write_json_new

        write_json_new(output_path, value)
    return value


def validate_selection_lock(value: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute structural invariants before a lock can bind confirmation."""

    from .design import development_schedule_manifest, expected_development_keys

    expected_schedule_sha256 = development_schedule_manifest()["schedule_sha256"]
    expected_fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "development_rows_expected_observed",
        "development_roots",
        "mapping_twins",
        "registered_development_lineages",
        "all_registered_lineages_used_for_every_recipe",
        "lineage_or_seed_selection_performed",
        "selection_criterion",
        "arm_summaries",
        "descriptive_factor_effects",
        "selected_arm_id",
        "selected_recipe",
        "development_roster_sha256",
        "development_schedule_sha256",
        "complete_development_score_sha256",
        "training_receipt_sha256_set",
        "scientific_freeze_sha256",
        "development_checkpoint_stack_manifest_sha256",
        "development_execution_audit_sha256",
        "development_execution_source_receipt_sha256",
        "development_population_manifest_sha256",
        "stage4b_qualified_capsule_sha256",
        "stage6_formal_score_sha256",
        "source_revision",
        "confirmation_rows_used",
        "selection_lock_sha256",
    }
    if (
        not isinstance(value, Mapping)
        or set(value) != expected_fields
        or value.get("schema") != SELECTION_LOCK_SCHEMA
        or value.get("protocol_id") != _config().get("protocol_id")
        or value.get("scientific_config_sha256") != _config_sha256()
        or value.get("development_rows_expected_observed") != [6_144, 6_144]
        or value.get("development_roots") != 64
        or value.get("mapping_twins") != _development_config()["mapping_twins"]
        or value.get("registered_development_lineages") != _development_config()["lineages"]
        or value.get("all_registered_lineages_used_for_every_recipe") is not True
        or value.get("lineage_or_seed_selection_performed") is not False
        or value.get("selection_criterion") != list(SELECTION_CRITERION)
        or value.get("confirmation_rows_used") is not False
    ):
        _fail("selection lock identity or no-seed-selection contract changed")
    summaries = value.get("arm_summaries")
    if (
        not isinstance(summaries, list)
        or len(summaries) != 8
        or {item.get("arm_id") for item in summaries if isinstance(item, Mapping)}
        != set(DEVELOPMENT_ARM_IDS)
    ):
        _fail("selection lock lacks the eight registered summaries")
    summary_fields = {
        "arm_id",
        "recipe",
        "episode_rows",
        "worst_lineage_mean_completed_levels",
        "worst_lineage_full_episode_completion_rate",
        "worst_lineage_l2_action_cap_rate",
        "mean_completed_levels",
        "full_episode_completion_rate",
        "l2_action_cap_rate",
        "l3_action_cap_rate",
        "root_first_mean_penalized_action_cost",
        "full_success_root_count",
        "full_success_lineage_count",
        "simplicity_rank",
        *(f"{field}_count" for field in _COUNT_FIELDS),
    }
    recipes = registered_recipes()
    for summary in summaries:
        if not isinstance(summary, Mapping) or set(summary) != summary_fields:
            _fail("selection lock arm summary schema changed")
        arm_id = str(summary["arm_id"])
        completed = _finite(
            summary["worst_lineage_mean_completed_levels"], label="completed levels"
        )
        full = _finite(
            summary["worst_lineage_full_episode_completion_rate"], label="completion rate"
        )
        cap = _finite(summary["worst_lineage_l2_action_cap_rate"], label="L2 cap rate")
        mean_completed = _finite(summary["mean_completed_levels"], label="mean completed")
        mean_full = _finite(summary["full_episode_completion_rate"], label="mean completion")
        mean_cap = _finite(summary["l2_action_cap_rate"], label="mean L2 cap")
        mean_l3_cap = _finite(summary["l3_action_cap_rate"], label="mean L3 cap")
        cost = _finite(summary["root_first_mean_penalized_action_cost"], label="root cost")
        success_roots = _nonnegative_int(summary["full_success_root_count"], label="success roots")
        success_lineages = _nonnegative_int(
            summary["full_success_lineage_count"], label="success lineages"
        )
        simplicity = _nonnegative_int(summary["simplicity_rank"], label="simplicity rank")
        if (
            arm_id not in DEVELOPMENT_ARM_IDS
            or summary["recipe"] != recipes[arm_id]
            or summary["episode_rows"] != 768
            or not 0 <= completed <= 2
            or not 0 <= full <= 1
            or not 0 <= cap <= 1
            or not 0 <= mean_completed <= 2
            or not 0 <= mean_full <= 1
            or not 0 <= mean_cap <= 1
            or not 0 <= mean_l3_cap <= 1
            or cost < 0
            or success_roots > 64
            or success_lineages > 6
            or simplicity != _simplicity_rank(recipes[arm_id])
        ):
            _fail("selection lock arm summary is outside its registered range")
        for field in _COUNT_FIELDS:
            _nonnegative_int(summary[f"{field}_count"], label=f"{field} count")
    if value.get("descriptive_factor_effects") != descriptive_factor_effects(summaries):
        _fail("selection lock factor effects do not recompute")
    selected = min(summaries, key=_selection_rank)
    expected_roster_sha256 = _canonical_sha256(sorted(expected_development_keys()))
    source_revision = value.get("source_revision")
    if (
        value.get("selected_arm_id") != selected.get("arm_id")
        or value.get("selected_recipe") != registered_recipes()[str(selected["arm_id"])]
    ):
        _fail("selection lock does not follow the registered lexicographic rule")
    receipts = value.get("training_receipt_sha256_set")
    if (
        not isinstance(receipts, list)
        or len(receipts) != 12
        or receipts != sorted(receipts)
        or len(set(receipts)) != 12
        or any(
            not isinstance(item, str)
            or len(item) != 64
            or any(character not in "0123456789abcdef" for character in item)
            for item in receipts
        )
        or not isinstance(source_revision, str)
        or not source_revision
        or len(source_revision) > 128
        or source_revision.startswith(("/", "~"))
        or "\\" in source_revision
        or _require_sha256(
            value.get("complete_development_score_sha256"), label="development score"
        )
        != value["complete_development_score_sha256"]
        or value.get("development_roster_sha256") != expected_roster_sha256
        or value.get("development_schedule_sha256") != expected_schedule_sha256
        or _require_sha256(value.get("scientific_freeze_sha256"), label="scientific freeze")
        != value["scientific_freeze_sha256"]
        or _require_sha256(
            value.get("development_checkpoint_stack_manifest_sha256"),
            label="development checkpoint stack manifest",
        )
        != value["development_checkpoint_stack_manifest_sha256"]
        or _require_sha256(
            value.get("development_execution_audit_sha256"),
            label="development execution audit",
        )
        != value["development_execution_audit_sha256"]
        or _require_sha256(
            value.get("development_execution_source_receipt_sha256"),
            label="development execution source receipt",
        )
        != value["development_execution_source_receipt_sha256"]
        or _require_sha256(
            value.get("development_population_manifest_sha256"),
            label="development population manifest",
        )
        != value["development_population_manifest_sha256"]
        or _require_sha256(
            value.get("stage4b_qualified_capsule_sha256"),
            label="Stage 4B qualified capsule",
        )
        != value["stage4b_qualified_capsule_sha256"]
        or _require_sha256(value.get("stage6_formal_score_sha256"), label="Stage 6 formal score")
        != value["stage6_formal_score_sha256"]
    ):
        _fail("selection lock lacks its training, score, or source binding")
    payload = dict(value)
    digest = payload.pop("selection_lock_sha256", None)
    if digest != _canonical_sha256(payload):
        _fail("selection lock SHA-256 does not match its payload")
    return dict(value)


__all__ = [
    "DEVELOPMENT_ARM_IDS",
    "DEVELOPMENT_SCHEMA",
    "SELECTION_CRITERION",
    "SELECTION_LOCK_SCHEMA",
    "create_selection_lock",
    "descriptive_factor_effects",
    "registered_recipes",
    "summarize_development_rows",
    "validate_development_rows",
    "validate_selection_lock",
]
