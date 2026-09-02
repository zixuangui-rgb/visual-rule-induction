"""Complete-block live-selection and fresh-confirmation rosters."""

from __future__ import annotations

import random
from collections.abc import Mapping
from itertools import product
from typing import Any

from .config import PROTOCOL_ID, load_config, method_specs, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256
from .model_manifest import mean4_stack_sha256, validate_model_manifest
from .planner import deterministic_seed
from .screening import validate_shortlist_lock

ROSTER_SCHEMA = "switchdoor-stage7p-roster-v1"
ROW_FIELDS = {
    "row_id",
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
    if method_id in method_specs():
        return method_specs()[method_id]
    online = load_config()["online_methods"].get(method_id)
    if not isinstance(online, Mapping):
        _fail(f"roster contains an unregistered method: {method_id}")
    return {"method_id": method_id, **dict(online), "max_nodes": 155}


def _roots(root_manifest: Mapping[str, Any], *, phase: str) -> list[Mapping[str, Any]]:
    if (
        root_manifest.get("schema") != "switchdoor-stage7p-root-manifest-v1"
        or root_manifest.get("protocol_id") != PROTOCOL_ID
        or root_manifest.get("phase") != phase
        or not isinstance(root_manifest.get("roots"), list)
        or len(root_manifest["roots"]) != load_config()["population"][phase]["roots"]
    ):
        _fail(f"{phase} roster received a malformed root manifest")
    require_sha256(root_manifest.get("root_manifest_sha256"), label=f"{phase} roots")
    if len({row.get("root_id") for row in root_manifest["roots"]}) != len(root_manifest["roots"]):
        _fail(f"{phase} roster roots are missing or duplicated")
    return list(root_manifest["roots"])


def execution_stack_sha256(model_manifest: Mapping[str, Any], base_family_id: str) -> str:
    return mean4_stack_sha256(model_manifest, base_family_id)


def _row(
    *,
    phase: str,
    root_id: str,
    mapping: str,
    base_family_id: str,
    method_id: str,
    role: str,
    model_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    block = {"root_id": root_id, "mapping": mapping, "base_family_id": base_family_id}
    identity = {**block, "method_id": method_id}
    return {
        "row_id": f"s7p_{phase}_{canonical_sha256(identity)[:24]}",
        **identity,
        "role": role,
        "method_config_sha256": canonical_sha256(method_config(method_id)),
        "execution_stack_sha256": execution_stack_sha256(model_manifest, base_family_id),
        "planner_seed": deterministic_seed(phase, root_id, mapping, base_family_id, method_id),
        "block_id": f"s7p_block_{canonical_sha256(block)[:24]}",
    }


def _randomize_block(rows: list[dict[str, Any]], *, block_id: str, phase: str) -> None:
    rng = random.Random(deterministic_seed(phase, "block_order", block_id))
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["order_within_block"] = index


def _roster(
    *,
    phase: str,
    root_manifest: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    methods: list[tuple[str, str]],
    base_families: list[str],
    shortlist_lock_sha256: str,
    selection_lock_sha256: str,
) -> dict[str, Any]:
    roots = _roots(root_manifest, phase=phase)
    model = validate_model_manifest(model_manifest)
    if root_manifest.get("model_manifest_sha256") != model["model_manifest_sha256"]:
        _fail(f"{phase} roots and model manifest do not cross-bind")
    if root_manifest.get("selection_lock_sha256") != selection_lock_sha256:
        _fail(f"{phase} roots and selected challenger lock do not cross-bind")
    rows = []
    for root in roots:
        for mapping in load_config()["population"][phase]["mappings"]:
            for base in base_families:
                block_rows = [
                    _row(
                        phase=phase,
                        root_id=root["root_id"],
                        mapping=mapping,
                        base_family_id=base,
                        method_id=method_id,
                        role=role,
                        model_manifest=model,
                    )
                    for method_id, role in methods
                ]
                _randomize_block(block_rows, block_id=block_rows[0]["block_id"], phase=phase)
                rows.extend(block_rows)
    result = {
        "schema": ROSTER_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": phase,
        "model_manifest_sha256": model["model_manifest_sha256"],
        "root_manifest_sha256": root_manifest["root_manifest_sha256"],
        "shortlist_lock_sha256": shortlist_lock_sha256,
        "selection_lock_sha256": selection_lock_sha256,
        "root_count": len(roots),
        "block_count": len(roots) * 2 * len(base_families),
        "episode_row_count": len(rows),
        "rows": rows,
    }
    result["roster_sha256"] = canonical_sha256(result)
    return result


def build_selection_roster(
    *,
    root_manifest: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    shortlist_lock: Mapping[str, Any],
) -> dict[str, Any]:
    shortlist = validate_shortlist_lock(shortlist_lock)
    model = validate_model_manifest(model_manifest)
    if (
        shortlist["model_manifest_sha256"] != model["model_manifest_sha256"]
        or shortlist["execution_stack_sha256"] != mean4_stack_sha256(model, "c0")
        or shortlist["selection_root_manifest_sha256"] != root_manifest.get("root_manifest_sha256")
    ):
        _fail("selection shortlist and frozen c0 model stack do not cross-bind")
    selected = shortlist["selected_by_family"]
    methods = [
        ("legacy_d2_mean4", "legacy_anchor"),
        ("exhaustive_h3_mean4", "same_ceiling_anchor"),
        (selected["scoring"], "challenger"),
        (selected["deterministic_search"], "challenger"),
        (selected["stochastic_search"], "challenger"),
        ("online_error_gate_h1_h3", "challenger"),
        ("aspiration_history_h3", "challenger"),
    ]
    return _roster(
        phase="selection",
        root_manifest=root_manifest,
        model_manifest=model,
        methods=methods,
        base_families=["c0"],
        shortlist_lock_sha256=shortlist["shortlist_lock_sha256"],
        selection_lock_sha256="0" * 64,
    )


def build_confirmation_roster(
    *,
    root_manifest: Mapping[str, Any],
    model_manifest: Mapping[str, Any],
    shortlist_lock: Mapping[str, Any],
    selection_lock: Mapping[str, Any],
) -> dict[str, Any]:
    from .selection import validate_selection_lock

    shortlist = validate_shortlist_lock(shortlist_lock)
    lock = validate_selection_lock(selection_lock)
    model = validate_model_manifest(model_manifest)
    if (
        lock["shortlist_lock_sha256"] != shortlist["shortlist_lock_sha256"]
        or lock["selection_root_manifest_sha256"] != shortlist["selection_root_manifest_sha256"]
        or shortlist["model_manifest_sha256"] != model["model_manifest_sha256"]
        or shortlist["execution_stack_sha256"] != mean4_stack_sha256(model, "c0")
    ):
        _fail("confirmation locks and frozen model stack do not cross-bind")
    methods = [
        ("legacy_d2_mean4", "legacy_anchor"),
        ("exhaustive_h3_mean4", "same_ceiling_anchor"),
        (lock["selected_challenger_id"], "selected_challenger"),
    ]
    return _roster(
        phase="confirmation",
        root_manifest=root_manifest,
        model_manifest=model,
        methods=methods,
        base_families=list(load_config()["confirmation"]["base_families"]),
        shortlist_lock_sha256=shortlist["shortlist_lock_sha256"],
        selection_lock_sha256=lock["selection_lock_sha256"],
    )


def _registered_phase_methods(
    *, phase: str, observed_method_ids: set[str]
) -> list[tuple[str, str]]:
    anchors = [
        ("legacy_d2_mean4", "legacy_anchor"),
        ("exhaustive_h3_mean4", "same_ceiling_anchor"),
    ]
    family_candidates = load_config()["offline_screen"]["shortlist"]["families"]
    online_ids = list(load_config()["online_methods"])
    if phase == "selection":
        shortlisted: list[str] = []
        for family, candidates in family_candidates.items():
            selected = observed_method_ids.intersection(candidates)
            if len(selected) != 1:
                _fail(f"selection roster must contain one {family} shortlist winner")
            shortlisted.append(next(iter(selected)))
        methods = [
            *anchors,
            *((method_id, "challenger") for method_id in shortlisted),
            *((method_id, "challenger") for method_id in online_ids),
        ]
    else:
        challenger_ids = {
            method_id for candidates in family_candidates.values() for method_id in candidates
        } | set(online_ids)
        selected = observed_method_ids.intersection(challenger_ids)
        if len(selected) != 1:
            _fail("confirmation roster must contain one locked registered challenger")
        methods = [*anchors, (next(iter(selected)), "selected_challenger")]
    if observed_method_ids != {method_id for method_id, _role in methods}:
        _fail(f"{phase} roster method set is not the registered design")
    return methods


def validate_roster(
    value: Mapping[str, Any],
    *,
    phase: str,
    shortlist_lock: Mapping[str, Any] | None = None,
    selection_lock: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fields = {
        "schema",
        "protocol_id",
        "scientific_config_sha256",
        "phase",
        "model_manifest_sha256",
        "root_manifest_sha256",
        "shortlist_lock_sha256",
        "selection_lock_sha256",
        "root_count",
        "block_count",
        "episode_row_count",
        "rows",
        "roster_sha256",
    }
    require_exact_fields(value, fields, label=f"{phase} roster")
    if phase not in {"selection", "confirmation"}:
        _fail("roster phase must be selection or confirmation")
    expected_rows = (
        load_config()["live_selection"]["episode_rows"]
        if phase == "selection"
        else load_config()["confirmation"]["episode_rows"]
    )
    expected_roots = load_config()["population"][phase]["roots"]
    mappings = list(load_config()["population"][phase]["mappings"])
    bases = (
        list(load_config()["live_selection"]["base_families"])
        if phase == "selection"
        else list(load_config()["confirmation"]["base_families"])
    )
    if (
        value.get("schema") != ROSTER_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("phase") != phase
        or value.get("root_count") != expected_roots
        or value.get("block_count") != expected_roots * len(mappings) * len(bases)
        or value.get("episode_row_count") != expected_rows
        or not isinstance(value.get("rows"), list)
        or len(value["rows"]) != expected_rows
    ):
        _fail(f"{phase} roster metadata or fixed denominator is invalid")
    for field in (
        "model_manifest_sha256",
        "root_manifest_sha256",
        "shortlist_lock_sha256",
        "selection_lock_sha256",
    ):
        require_sha256(value.get(field), label=f"roster {field}")
    if phase == "selection" and value["selection_lock_sha256"] != "0" * 64:
        _fail("selection roster must precede the selected-challenger lock")
    if phase == "confirmation" and value["selection_lock_sha256"] == "0" * 64:
        _fail("confirmation roster lacks the selected-challenger lock")
    seen: set[str] = set()
    roots: set[str] = set()
    observed_method_ids: set[str] = set()
    for row in value["rows"]:
        if not isinstance(row, Mapping):
            _fail("roster row is not an object")
        require_exact_fields(row, ROW_FIELDS, label="roster row")
        if not isinstance(row["row_id"], str) or row["row_id"] in seen:
            _fail("roster row identity is duplicated")
        seen.add(row["row_id"])
        if not isinstance(row["root_id"], str) or not row["root_id"]:
            _fail("roster root identity is malformed")
        roots.add(row["root_id"])
        if not isinstance(row["method_id"], str):
            _fail("roster method identity is malformed")
        if any(
            not isinstance(row[field], str) or not row[field]
            for field in ("mapping", "base_family_id", "role", "block_id")
        ):
            _fail("roster row contains a malformed categorical field")
        observed_method_ids.add(row["method_id"])
        require_sha256(row["method_config_sha256"], label="roster method config")
        require_sha256(row["execution_stack_sha256"], label="roster execution stack")
    if len(roots) != expected_roots:
        _fail(f"{phase} roster root set is incomplete")

    methods = _registered_phase_methods(phase=phase, observed_method_ids=observed_method_ids)
    method_roles = dict(methods)
    validated_shortlist: dict[str, Any] | None = None
    if shortlist_lock is not None:
        validated_shortlist = validate_shortlist_lock(shortlist_lock)
        if (
            value["shortlist_lock_sha256"] != validated_shortlist["shortlist_lock_sha256"]
            or value["model_manifest_sha256"] != validated_shortlist["model_manifest_sha256"]
        ):
            _fail("roster does not bind the supplied shortlist and frozen model")
        if (
            phase == "selection"
            and value["root_manifest_sha256"]
            != validated_shortlist["selection_root_manifest_sha256"]
        ):
            _fail("selection roster does not use the shortlist's bound development roots")
        c0_stacks = {
            row["execution_stack_sha256"] for row in value["rows"] if row["base_family_id"] == "c0"
        }
        if c0_stacks != {validated_shortlist["execution_stack_sha256"]}:
            _fail("roster c0 execution stack differs from the supplied shortlist")
        if phase == "selection":
            expected_selection_methods = {
                "legacy_d2_mean4",
                "exhaustive_h3_mean4",
                *load_config()["online_methods"],
                *validated_shortlist["selected_by_family"].values(),
            }
            if observed_method_ids != expected_selection_methods:
                _fail("selection roster substituted a shortlisted family winner")

    if selection_lock is not None:
        if phase != "confirmation" or validated_shortlist is None:
            _fail("selected-challenger validation requires both confirmation locks")
        from .selection import validate_selection_lock

        validated_selection = validate_selection_lock(selection_lock)
        if (
            value["selection_lock_sha256"] != validated_selection["selection_lock_sha256"]
            or validated_selection["shortlist_lock_sha256"]
            != validated_shortlist["shortlist_lock_sha256"]
            or validated_selection["selection_root_manifest_sha256"]
            != validated_shortlist["selection_root_manifest_sha256"]
        ):
            _fail("confirmation roster does not cross-bind both supplied locks")
        selected_in_roster = {
            method_id for method_id, role in methods if role == "selected_challenger"
        }
        if selected_in_roster != {validated_selection["selected_challenger_id"]}:
            _fail("confirmation roster substituted the locked selected challenger")
    elif phase == "confirmation" and shortlist_lock is not None:
        _fail("formal confirmation roster validation requires the selection lock")

    expected_cells = set(product(roots, mappings, bases, method_roles))
    observed_cells: set[tuple[str, str, str, str]] = set()
    stack_by_base: dict[str, str] = {}
    block_rows: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for row in value["rows"]:
        cell = (row["root_id"], row["mapping"], row["base_family_id"], row["method_id"])
        if cell in observed_cells:
            _fail("roster scientific cell is duplicated")
        observed_cells.add(cell)
        if row["role"] != method_roles.get(row["method_id"]):
            _fail("roster method role changed")
        identity = {
            "root_id": row["root_id"],
            "mapping": row["mapping"],
            "base_family_id": row["base_family_id"],
            "method_id": row["method_id"],
        }
        block = {key: identity[key] for key in ("root_id", "mapping", "base_family_id")}
        if row["row_id"] != f"s7p_{phase}_{canonical_sha256(identity)[:24]}":
            _fail("roster row identity is not derived from its scientific cell")
        expected_block_id = f"s7p_block_{canonical_sha256(block)[:24]}"
        if row["block_id"] != expected_block_id:
            _fail("roster block identity is not derived from its scientific cell")
        if row["method_config_sha256"] != canonical_sha256(method_config(row["method_id"])):
            _fail("roster method configuration changed")
        expected_seed = deterministic_seed(
            phase,
            row["root_id"],
            row["mapping"],
            row["base_family_id"],
            row["method_id"],
        )
        if row["planner_seed"] != expected_seed:
            _fail("roster planner seed is not derived from its scientific cell")
        stack = stack_by_base.setdefault(row["base_family_id"], row["execution_stack_sha256"])
        if row["execution_stack_sha256"] != stack:
            _fail("roster methods do not share one frozen execution stack per base family")
        block_rows.setdefault((row["root_id"], row["mapping"], row["base_family_id"]), []).append(
            row
        )
    if observed_cells != expected_cells:
        _fail(f"{phase} roster lacks the exact root x mapping x base x method cells")

    expected_blocks = set(product(roots, mappings, bases))
    if set(block_rows) != expected_blocks:
        _fail(f"{phase} roster blocks are incomplete or extra")
    for block_key, rows in block_rows.items():
        block = {
            "root_id": block_key[0],
            "mapping": block_key[1],
            "base_family_id": block_key[2],
        }
        block_id = f"s7p_block_{canonical_sha256(block)[:24]}"
        randomized_method_ids = [method_id for method_id, _role in methods]
        rng = random.Random(deterministic_seed(phase, "block_order", block_id))
        rng.shuffle(randomized_method_ids)
        expected_order = {method_id: index for index, method_id in enumerate(randomized_method_ids)}
        if any(
            not isinstance(row["order_within_block"], int)
            or isinstance(row["order_within_block"], bool)
            or row["order_within_block"] != expected_order[row["method_id"]]
            for row in rows
        ):
            _fail("roster randomized block order is not reproducible from its registered seed")
    digest = require_sha256(value.get("roster_sha256"), label="roster")
    unsigned = dict(value)
    unsigned.pop("roster_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("roster digest does not match its content")
    return dict(value)
