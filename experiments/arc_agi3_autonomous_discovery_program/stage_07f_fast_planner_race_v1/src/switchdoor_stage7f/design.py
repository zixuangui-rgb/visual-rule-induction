"""F1/F2 complete-block rosters with pre-registered successive selection."""

from __future__ import annotations

import random
from collections.abc import Mapping
from itertools import product
from typing import Any

from switchdoor_stage7p.config import load_config as load_stage7p_config
from switchdoor_stage7p.config import method_specs as static_specs
from switchdoor_stage7p.model_manifest import mean4_stack_sha256, validate_model_manifest

from .config import PROTOCOL_ID, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .screening import deterministic_seed, validate_family_lock

ROSTER_SCHEMA = "switchdoor-stage7f-episode-roster-v1"
ROW_FIELDS = {
    "row_id",
    "phase",
    "root_id",
    "mapping",
    "base_family_id",
    "method_id",
    "role",
    "method_config_sha256",
    "execution_stack_sha256",
    "planner_seed",
    "block_id",
    "order_within_block",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def method_config(method_id: str) -> dict[str, Any]:
    if method_id in static_specs():
        return dict(static_specs()[method_id])
    online = load_stage7p_config()["online_methods"].get(method_id)
    if not isinstance(online, Mapping):
        _fail(f"unregistered inherited planner: {method_id}")
    return {"method_id": method_id, **dict(online), "max_nodes": 155}


def _validate_population_envelope(
    *,
    root_plan: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    model = validate_model_manifest(model_manifest)
    plan_digest = require_sha256(root_plan.get("root_plan_sha256"), label="root plan")
    unsigned_plan = dict(root_plan)
    unsigned_plan.pop("root_plan_sha256", None)
    if (
        root_plan.get("schema") != "switchdoor-stage7f-root-plan-v1"
        or root_plan.get("protocol_id") != PROTOCOL_ID
        or root_plan.get("scientific_config_sha256") != scientific_config_sha256()
        or root_plan.get("model_manifest_sha256") != model["model_manifest_sha256"]
        or root_plan.get("generated_before_any_model_call") is not True
        or canonical_sha256(unsigned_plan) != plan_digest
        or not isinstance(root_plan.get("development_roots"), list)
        or len(root_plan["development_roots"]) != 8
        or not isinstance(root_plan.get("confirmation_roots"), list)
        or len(root_plan["confirmation_roots"]) != 16
    ):
        _fail("roster received an invalid precommitted root-plan envelope")
    commitment_fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "model_manifest_sha256",
        "exclusion_union_sha256",
        "root_plan_sha256",
        "snapshot_manifest_sha256",
        "development_root_count",
        "confirmation_root_count",
        "snapshot_count",
        "fixed_before_any_model_call",
        "population_commitment_sha256",
    }
    require_exact_fields(
        population_commitment, commitment_fields, label="population commitment envelope"
    )
    commitment_digest = require_sha256(
        population_commitment.get("population_commitment_sha256"), label="population commitment"
    )
    unsigned_commitment = dict(population_commitment)
    unsigned_commitment.pop("population_commitment_sha256", None)
    if (
        population_commitment.get("schema") != "switchdoor-stage7f-population-commitment-v1"
        or population_commitment.get("protocol_id") != PROTOCOL_ID
        or population_commitment.get("scientific_config_sha256") != scientific_config_sha256()
        or population_commitment.get("model_manifest_sha256") != model["model_manifest_sha256"]
        or population_commitment.get("root_plan_sha256") != plan_digest
        or population_commitment.get("development_root_count") != 8
        or population_commitment.get("confirmation_root_count") != 16
        or population_commitment.get("snapshot_count") != 128
        or population_commitment.get("fixed_before_any_model_call") is not True
        or canonical_sha256(unsigned_commitment) != commitment_digest
    ):
        _fail("roster inputs do not match the pre-model population commitment")
    return dict(root_plan), model


def _f1_methods(family_lock: Mapping[str, Any]) -> list[tuple[str, str]]:
    lock = validate_family_lock(family_lock)
    selected = lock["selected_by_family"]
    return [
        ("legacy_d2_mean4", "legacy_anchor"),
        ("exhaustive_h3_mean4", "h3_anchor"),
        (selected["scoring"], "challenger"),
        (selected["deterministic_search"], "challenger"),
        (selected["stochastic_search"], "challenger"),
        ("online_error_gate_h1_h3", "challenger"),
        ("aspiration_history_h3", "challenger"),
    ]


def _f2_methods(
    top2_lock: Mapping[str, Any], family_lock: Mapping[str, Any]
) -> list[tuple[str, str]]:
    from .scoring import validate_top2_lock

    lock = validate_top2_lock(top2_lock, family_lock=family_lock)
    return [
        ("exhaustive_h3_mean4", "h3_anchor"),
        (lock["top2_challenger_ids"][0], "locked_challenger"),
        (lock["top2_challenger_ids"][1], "locked_challenger"),
    ]


def _row(
    *,
    phase: str,
    root_id: str,
    mapping: str,
    method_id: str,
    role: str,
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    block = {"phase": phase, "root_id": root_id, "mapping": mapping, "base_family_id": "c0"}
    identity = {**block, "method_id": method_id}
    return {
        "row_id": f"s7f_{phase}_{canonical_sha256(identity)[:24]}",
        "phase": phase,
        "root_id": root_id,
        "mapping": mapping,
        "base_family_id": "c0",
        "method_id": method_id,
        "role": role,
        "method_config_sha256": canonical_sha256(method_config(method_id)),
        "execution_stack_sha256": mean4_stack_sha256(model_manifest, "c0"),
        "planner_seed": deterministic_seed("episode", phase, root_id, mapping, method_id),
        "block_id": f"s7f_block_{canonical_sha256(block)[:24]}",
    }


def _build_roster(
    *,
    phase: str,
    roots: list[Mapping[str, Any]],
    methods: list[tuple[str, str]],
    model_manifest: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    family_lock_sha256: str,
    top2_lock_sha256: str,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    mappings = load_config()["population"]["development" if phase == "f1" else "confirmation"][
        "mappings"
    ]
    for root in roots:
        root_id = root.get("root_id")
        if not isinstance(root_id, str) or not root_id:
            _fail("roster root identity is malformed")
        for mapping in mappings:
            block_rows = [
                _row(
                    phase=phase,
                    root_id=root_id,
                    mapping=mapping,
                    method_id=method_id,
                    role=role,
                    model_manifest=model_manifest,
                )
                for method_id, role in methods
            ]
            block_id = block_rows[0]["block_id"]
            rng = random.Random(deterministic_seed("block_order", phase, block_id))
            rng.shuffle(block_rows)
            for order, row in enumerate(block_rows):
                row["order_within_block"] = order
            rows.extend(block_rows)
    result = {
        "schema": ROSTER_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": phase,
        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
        "population_commitment_sha256": population_commitment["population_commitment_sha256"],
        "family_lock_sha256": family_lock_sha256,
        "top2_lock_sha256": top2_lock_sha256,
        "root_count": len(roots),
        "method_count": len(methods),
        "episode_row_count": len(rows),
        "rows": rows,
    }
    result["roster_sha256"] = canonical_sha256(result)
    return result


def build_f1_roster(
    *,
    root_plan: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    family_lock: Mapping[str, Any],
) -> dict[str, Any]:
    plan, model = _validate_population_envelope(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
    )
    lock = validate_family_lock(family_lock)
    if (
        lock["population_commitment_sha256"]
        != population_commitment["population_commitment_sha256"]
        or lock["model_manifest_sha256"] != model["model_manifest_sha256"]
    ):
        _fail("F0 family lock and precommitted population/model do not cross-bind")
    return _build_roster(
        phase="f1",
        roots=plan["development_roots"],
        methods=_f1_methods(lock),
        model_manifest=model,
        population_commitment=population_commitment,
        family_lock_sha256=lock["family_lock_sha256"],
        top2_lock_sha256="0" * 64,
    )


def build_f2_roster(
    *,
    root_plan: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    family_lock: Mapping[str, Any],
    top2_lock: Mapping[str, Any],
) -> dict[str, Any]:
    from .scoring import validate_top2_lock

    plan, model = _validate_population_envelope(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
    )
    family = validate_family_lock(family_lock)
    top2 = validate_top2_lock(top2_lock, family_lock=family)
    if (
        family["population_commitment_sha256"]
        != population_commitment["population_commitment_sha256"]
        or top2["family_lock_sha256"] != family["family_lock_sha256"]
        or top2["population_commitment_sha256"]
        != population_commitment["population_commitment_sha256"]
        or top2["model_manifest_sha256"] != model["model_manifest_sha256"]
    ):
        _fail("F2 roster inputs do not cross-bind the F0/F1 lineage")
    return _build_roster(
        phase="f2",
        roots=plan["confirmation_roots"],
        methods=_f2_methods(top2, family),
        model_manifest=model,
        population_commitment=population_commitment,
        family_lock_sha256=family["family_lock_sha256"],
        top2_lock_sha256=top2["top2_lock_sha256"],
    )


def _expected_methods(
    *, phase: str, family_lock: Mapping[str, Any], top2_lock: Mapping[str, Any] | None
) -> list[tuple[str, str]]:
    if phase == "f1":
        if top2_lock is not None:
            _fail("F1 roster cannot depend on an F1 result lock")
        return _f1_methods(family_lock)
    if phase != "f2" or top2_lock is None:
        _fail("F2 roster requires the precomputed F1 top-2 lock")
    return _f2_methods(top2_lock, family_lock)


def validate_roster(
    value: Mapping[str, Any],
    *,
    phase: str,
    root_plan: Mapping[str, Any],
    population_commitment: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    family_lock: Mapping[str, Any],
    top2_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "phase",
        "model_manifest_sha256",
        "population_commitment_sha256",
        "family_lock_sha256",
        "top2_lock_sha256",
        "root_count",
        "method_count",
        "episode_row_count",
        "rows",
        "roster_sha256",
    }
    require_exact_fields(value, fields, label=f"{phase} roster")
    plan, model = _validate_population_envelope(
        root_plan=root_plan,
        population_commitment=population_commitment,
        model_manifest=model_manifest,
    )
    family = validate_family_lock(family_lock)
    if (
        family["population_commitment_sha256"]
        != population_commitment["population_commitment_sha256"]
        or family["model_manifest_sha256"] != model["model_manifest_sha256"]
    ):
        _fail("roster family lock does not bind the supplied population/model")
    if phase == "f2":
        from .scoring import validate_top2_lock

        if not isinstance(top2_lock, Mapping):
            _fail("F2 roster requires a top-2 lock")
        top2 = validate_top2_lock(top2_lock, family_lock=family)
        if (
            top2["population_commitment_sha256"]
            != population_commitment["population_commitment_sha256"]
            or top2["model_manifest_sha256"] != model["model_manifest_sha256"]
        ):
            _fail("F2 top-2 lock does not bind the supplied population/model")
    methods = _expected_methods(phase=phase, family_lock=family, top2_lock=top2_lock)
    roots = plan["development_roots"] if phase == "f1" else plan["confirmation_roots"]
    expected = _build_roster(
        phase=phase,
        roots=roots,
        methods=methods,
        model_manifest=model,
        population_commitment=population_commitment,
        family_lock_sha256=family["family_lock_sha256"],
        top2_lock_sha256=(
            "0" * 64
            if phase == "f1"
            else require_sha256(top2_lock["top2_lock_sha256"], label="F1 top-2 lock")
        ),
    )
    if dict(value) != expected:
        _fail(f"{phase} roster is not the exact registered complete-block design")
    return dict(value)


def validate_roster_shape(value: Mapping[str, Any], *, phase: str) -> dict[str, Any]:
    """Runtime-safe shape validation after the full source audit created the roster."""

    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "phase",
        "model_manifest_sha256",
        "population_commitment_sha256",
        "family_lock_sha256",
        "top2_lock_sha256",
        "root_count",
        "method_count",
        "episode_row_count",
        "rows",
        "roster_sha256",
    }
    require_exact_fields(value, fields, label=f"{phase} roster envelope")
    expected_roots = 8 if phase == "f1" else 16
    expected_methods = 7 if phase == "f1" else 3
    expected_rows = expected_roots * 2 * expected_methods
    if (
        phase not in {"f1", "f2"}
        or value.get("schema") != ROSTER_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("phase") != phase
        or value.get("root_count") != expected_roots
        or value.get("method_count") != expected_methods
        or value.get("episode_row_count") != expected_rows
        or not isinstance(value.get("rows"), list)
        or len(value["rows"]) != expected_rows
    ):
        _fail(f"{phase} roster envelope or denominator is invalid")
    for field in (
        "model_manifest_sha256",
        "population_commitment_sha256",
        "family_lock_sha256",
        "top2_lock_sha256",
        "roster_sha256",
    ):
        require_sha256(value.get(field), label=f"{phase} roster {field}")
    seen: set[str] = set()
    cells: set[tuple[str, str, str]] = set()
    roots: set[str] = set()
    methods: set[str] = set()
    roles: dict[str, str] = {}
    for row in value["rows"]:
        if not isinstance(row, Mapping):
            _fail("roster row is malformed")
        require_exact_fields(row, ROW_FIELDS, label="roster row")
        row_id = row.get("row_id")
        cell = (str(row.get("root_id")), str(row.get("mapping")), str(row.get("method_id")))
        if not isinstance(row_id, str) or row_id in seen or cell in cells:
            _fail("roster row/cell identity is duplicated")
        seen.add(row_id)
        cells.add(cell)
        roots.add(cell[0])
        methods.add(cell[2])
        roles[cell[2]] = str(row.get("role"))
        if (
            row.get("phase") != phase
            or row.get("mapping") not in {"same_color", "cross_color"}
            or row.get("base_family_id") != "c0"
            or not isinstance(row.get("order_within_block"), int)
            or isinstance(row.get("order_within_block"), bool)
        ):
            _fail("roster row contains an invalid registered factor")
        require_sha256(row.get("method_config_sha256"), label="method config")
        require_sha256(row.get("execution_stack_sha256"), label="execution stack")
    if len(roots) != expected_roots or len(methods) != expected_methods:
        _fail("roster root or method set has the wrong size")
    expected_cells = set(product(roots, {"same_color", "cross_color"}, methods))
    if cells != expected_cells:
        _fail("roster does not contain the full root x mapping x method grid")
    if phase == "f1":
        if set(roles.values()) != {"legacy_anchor", "h3_anchor", "challenger"}:
            _fail("F1 roster roles changed")
    elif set(roles.values()) != {"h3_anchor", "locked_challenger"}:
        _fail("F2 roster roles changed")
    unsigned = dict(value)
    digest = unsigned.pop("roster_sha256")
    if canonical_sha256(unsigned) != digest:
        _fail("roster digest does not match its content")
    return dict(value)


__all__ = [
    "build_f1_roster",
    "build_f2_roster",
    "method_config",
    "validate_roster",
    "validate_roster_shape",
]
