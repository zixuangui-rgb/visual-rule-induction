from __future__ import annotations

import copy
import hashlib
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import (
    CONTEXT_IDS,
    DEVELOPMENT_ROOT_LIMIT,
    DEVELOPMENT_SMOKE_BASE_SEED,
    DEVELOPMENT_SMOKE_NAMESPACE,
    PROTOCOL_ID,
    RULE_IDS,
    SPLITS,
    experiment_root,
    load_config,
    root_count,
    scientific_config_sha256,
)
from .contracts import (
    ContractError,
    canonical_json_bytes,
    read_json,
    read_jsonl,
    require,
    sha256_bytes,
    sha256_file,
    write_json,
    write_jsonl,
)
from .environment import (
    State,
    audit_registered_probe_identifiability,
    context_events,
    generate_world,
    grounding_payload,
    observable_effect,
    registered_probe_history,
    semantic_orbit_id,
    state_from_dict,
    state_to_dict,
    step,
    validate_context_events,
    validate_world,
    world_from_dict,
    world_id,
    world_to_dict,
)
from .rule_api import RULES, encode_rule, flip_rule, rule_from_id
from .splits import (
    allocate_strata,
    audit_split_isolation,
    root_to_stratum_map,
    stratum_by_id,
)

if TYPE_CHECKING:
    from .schedules import ShuffledRuleSchedule

NEUTRAL_CONTEXT_IDS = (
    "neutral_free_move",
    "neutral_blocked_move",
    "neutral_off_switch_interact0",
    "neutral_off_switch_interact1",
)
STRICT_CONTEXT_IDS_BY_FACTOR = {
    "mapping": ("mapping_slot0", "mapping_slot1"),
    "response": ("response_slot0", "response_slot1"),
}
FACTOR_INDEX = {"mapping": 0, "response": 1, "neutral": 2}
ROOT_MANIFEST_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "split",
        "root_index",
        "root_id",
        "orbit_id",
        "stratum_id",
        "stratum",
        "world_id",
        "world",
        "grounding",
        "generation_receipt",
    }
)
CONTEXT_ROW_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "split",
        "row_id",
        "root_id",
        "orbit_id",
        "stratum_id",
        "context_id",
        "factor",
        "rule_id",
        "rule_payload",
        "rule_code",
        "action_index",
        "action_name",
        "current_state",
        "target_state",
        "true_effect",
        "current_frame_key",
        "target_frame_key",
        "mapping_flip_rule_id",
        "response_flip_rule_id",
        "both_flip_rule_id",
        "mapping_pair_id",
        "response_pair_id",
        "mapping_strict",
        "response_strict",
        "rule_neutral_context",
        "neutral_pair_factors",
        "base_anchor",
        "formal_history_recipe",
        "actual_history_events",
    }
)
FEATURE_RECORD_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "split",
        "row_id",
        "root_id",
        "orbit_id",
        "stratum_id",
        "lineage_seed",
        "current_frame_key",
        "target_frame_key",
        "current_latent_path",
        "target_latent_path",
        "current_latent_sha256",
        "target_latent_sha256",
        "latent_shape",
        "formal_history_context_path",
        "formal_history_context_sha256",
        "actual_history_context_path",
        "actual_history_context_sha256",
        "history_context_shape",
        "visual_condition_id",
        "render_resolution",
        "latent_cache_dtype",
        "latent_cache_round_trip_exact",
        "history_context_cache_dtype",
        "scoring_dtype",
    }
)
FRAME_REQUEST_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "split",
        "frame_key",
        "root_id",
        "orbit_id",
        "stratum_id",
        "world_id",
        "state",
        "roles",
    }
)


def _domain_seed(seed: int, domain: str) -> int:
    payload = f"switchdoor-r1:{domain}:{seed}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def data_paths(base: str | Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else Path(base)
    data = root / "data"
    return {
        "root": data,
        "roots": data / "roots",
        "contexts": data / "contexts",
        "frames": data / "frames",
        "schedules": data / "schedules",
        "features": data / "features",
        "audits": data / "audits",
    }


def _frame_key(root_id: str, state: State) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {
                "schema": "switchdoor.r1-frame-key.v1",
                "root_id": root_id,
                "state": state_to_dict(state),
            }
        )
    )


def _root_id(split: str, root_index: int, orbit_id: str, stratum_id: str) -> str:
    digest = sha256_bytes(
        canonical_json_bytes(
            {
                "protocol_id": PROTOCOL_ID,
                "split": split,
                "root_index": root_index,
                "orbit_id": orbit_id,
                "stratum_id": stratum_id,
            }
        )
    )
    return f"r1_{split}_{root_index:05d}_{digest[:16]}"


def generate_root_manifest(
    config: Mapping[str, Any],
    *,
    split: str,
    used_orbits: set[str] | None = None,
    prior_orbits: set[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Generate formal roots while unconditionally excluding development orbits."""

    return _generate_root_manifest_impl(
        config,
        split=split,
        used_orbits=used_orbits,
        prior_orbits=prior_orbits,
        limit=limit,
        exclude_reserved_development=True,
        generation_namespace="formal",
    )


def _generate_root_manifest_impl(
    config: Mapping[str, Any],
    *,
    split: str,
    used_orbits: set[str] | None,
    prior_orbits: set[str] | None,
    limit: int | None,
    exclude_reserved_development: bool,
    generation_namespace: str,
) -> list[dict[str, Any]]:
    """Internal generator; only the fixed development bank may skip its own orbits."""

    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    registered_count = root_count(config, split)
    if limit is not None and not 1 <= limit <= registered_count:
        raise ContractError("root limit lies outside the registered split")
    schedule = allocate_strata(config, split)
    if limit is not None:
        schedule = schedule[:limit]
    external_used = set() if used_orbits is None else used_orbits
    prior = set() if prior_orbits is None else set(prior_orbits)
    if exclude_reserved_development:
        prior.update(development_reserved_orbit_ids(config))
    seed = int(config["data"]["splits"][split]["generation_seed"])
    rng = random.Random(_domain_seed(seed, "score-independent-world-generation"))
    rows: list[dict[str, Any]] = []
    for root_index, stratum in enumerate(schedule):
        accepted = None
        attempts = 0
        while accepted is None:
            attempts += 1
            if attempts > 10000:
                raise ContractError(f"could not sample a fresh orbit for {split}:{root_index}")
            candidate = generate_world(
                rng,
                topology_family=stratum.topology_family,
                d4_orientation=stratum.d4_orientation,
                palette_slot_permutation=stratum.palette_slot_permutation,
            )
            orbit_id = semantic_orbit_id(candidate)
            if orbit_id in external_used or orbit_id in prior:
                continue
            accepted = candidate
        orbit_id = semantic_orbit_id(accepted)
        external_used.add(orbit_id)
        root_id = _root_id(split, root_index, orbit_id, stratum.stratum_id)
        rows.append(
            {
                "schema_version": 1,
                "protocol_id": PROTOCOL_ID,
                "split": split,
                "root_index": root_index,
                "root_id": root_id,
                "orbit_id": orbit_id,
                "stratum_id": stratum.stratum_id,
                "stratum": stratum.to_dict(),
                "world_id": world_id(accepted),
                "world": world_to_dict(accepted),
                "grounding": grounding_payload(accepted),
                "generation_receipt": {
                    "generation_namespace": generation_namespace,
                    "generation_seed": seed,
                    "attempts_for_root": attempts,
                    "selection_uses_model_score": False,
                    "freshness_rejection_keys": [
                        "current_r1_orbit",
                        "explicit_prior_orbit",
                        *(["reserved_development_orbit"] if exclude_reserved_development else []),
                    ],
                },
            }
        )
    _verify_root_manifest_impl(
        rows,
        config=config,
        split=split,
        formal_count=limit is None,
        generation_namespace=generation_namespace,
        require_reserved_development_exclusion=exclude_reserved_development,
    )
    return rows


def verify_root_manifest(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    split: str,
    formal_count: bool = True,
) -> dict[str, Any]:
    """Verify a formal manifest, including actual development-bank exclusion."""

    return _verify_root_manifest_impl(
        rows,
        config=config,
        split=split,
        formal_count=formal_count,
        generation_namespace="formal",
        require_reserved_development_exclusion=True,
    )


def _verify_root_manifest_impl(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    split: str,
    formal_count: bool,
    generation_namespace: str = "formal",
    require_reserved_development_exclusion: bool = True,
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    if not rows:
        raise ContractError("root manifest is empty")
    if formal_count and len(rows) != root_count(config, split):
        raise ContractError(f"{split} root manifest has the wrong fixed denominator")
    known_strata = stratum_by_id(config)
    reserved_development_orbits = (
        development_reserved_orbit_ids(config) if require_reserved_development_exclusion else set()
    )
    root_ids: set[str] = set()
    orbit_ids: set[str] = set()
    counts: Counter[str] = Counter()
    for expected_index, row in enumerate(rows):
        missing = ROOT_MANIFEST_REQUIRED_FIELDS - set(row)
        if missing:
            raise ContractError(f"root manifest row is missing fields: {sorted(missing)}")
        if row["protocol_id"] != PROTOCOL_ID or row["split"] != split:
            raise ContractError("root manifest protocol/split mismatch")
        if int(row["root_index"]) != expected_index:
            raise ContractError("root manifest indices are not canonical and contiguous")
        root_id = str(row["root_id"])
        orbit_id = str(row["orbit_id"])
        stratum_id = str(row["stratum_id"])
        if orbit_id in reserved_development_orbits:
            raise ContractError("formal root overlaps the reserved development orbit bank")
        if root_id in root_ids or orbit_id in orbit_ids:
            raise ContractError("root manifest contains a duplicate root or D4 orbit")
        if stratum_id not in known_strata:
            raise ContractError(f"unregistered stratum: {stratum_id}")
        spec = world_from_dict(row["world"])
        registered_stratum = known_strata[stratum_id]
        if row["stratum"] != registered_stratum.to_dict() or (
            spec.topology_family,
            spec.d4_orientation,
            spec.palette_slot_permutation,
        ) != (
            registered_stratum.topology_family,
            registered_stratum.d4_orientation,
            registered_stratum.palette_slot_permutation,
        ):
            raise ContractError(f"root world does not match its public stratum: {root_id}")
        validate_world(spec)
        validate_context_events(spec)
        audit_registered_probe_identifiability(spec)
        if semantic_orbit_id(spec) != orbit_id or world_id(spec) != row["world_id"]:
            raise ContractError(f"root identity mismatch: {root_id}")
        if row["grounding"] != grounding_payload(spec):
            raise ContractError(f"grounding mismatch: {root_id}")
        receipt = row["generation_receipt"]
        base_receipt_keys = {
            "generation_namespace",
            "generation_seed",
            "attempts_for_root",
            "selection_uses_model_score",
            "freshness_rejection_keys",
        }
        allowed_receipt_keys = {frozenset(base_receipt_keys)}
        if split == "confirmation":
            allowed_receipt_keys.add(
                frozenset(base_receipt_keys | {"confirmation_unlock_receipt_sha256"})
            )
        attempts = receipt.get("attempts_for_root") if isinstance(receipt, Mapping) else None
        expected_rejection_keys = [
            "current_r1_orbit",
            "explicit_prior_orbit",
            *(["reserved_development_orbit"] if require_reserved_development_exclusion else []),
        ]
        if (
            not isinstance(receipt, Mapping)
            or frozenset(receipt) not in allowed_receipt_keys
            or receipt.get("generation_namespace") != generation_namespace
            or receipt.get("generation_seed")
            != int(config["data"]["splits"][split]["generation_seed"])
            or isinstance(attempts, bool)
            or not isinstance(attempts, int)
            or attempts <= 0
            or receipt.get("selection_uses_model_score") is not False
            or receipt.get("freshness_rejection_keys") != expected_rejection_keys
            or root_id != _root_id(split, expected_index, orbit_id, stratum_id)
        ):
            raise ContractError("root generation used or failed to exclude model-score selection")
        root_ids.add(root_id)
        orbit_ids.add(orbit_id)
        counts[stratum_id] += 1
    if formal_count:
        expected = len(rows) // len(known_strata)
        if set(counts) != set(known_strata) or set(counts.values()) != {expected}:
            raise ContractError(f"{split} root manifest is not exactly stratum-balanced")
    return {
        "pass": True,
        "split": split,
        "roots": len(rows),
        "unique_orbits": len(orbit_ids),
        "stratum_counts": dict(sorted(counts.items())),
        "formal_count": formal_count,
    }


def load_root_manifest(
    split: str,
    *,
    base: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    formal_count: bool = True,
) -> list[dict[str, Any]]:
    cfg = load_config() if config is None else dict(config)
    source = data_paths(base)["roots"] / f"{split}.jsonl"
    rows = read_jsonl(source)
    verify_root_manifest(rows, config=cfg, split=split, formal_count=formal_count)
    return rows


def _actual_history_events(spec: Any, rule_id: str) -> list[dict[str, Any]]:
    rule = rule_from_id(rule_id)
    return [
        {
            "state": state_to_dict(event.state),
            "action_index": int(event.action),
            "next_state": state_to_dict(event.next_state),
        }
        for event in registered_probe_history(spec, rule)
    ]


def _pair_id(root_id: str, context_id: str, factor: str, rule_id: str) -> str:
    other = flip_rule(rule_id, factor)  # type: ignore[arg-type]
    pair = sorted((rule_id, other.rule_id))
    return f"{root_id}|{context_id}|{factor}|{pair[0]}-{pair[1]}"


def _build_context_bundle(root: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build canonical rows without recursively invoking the public validator."""

    missing = ROOT_MANIFEST_REQUIRED_FIELDS - set(root)
    if missing:
        raise ContractError(f"root is missing manifest fields: {sorted(missing)}")
    spec = world_from_dict(root["world"])
    context_audit = validate_context_events(spec)
    require(context_audit["rows_per_root"] == 32, "root context panel changed")
    root_id = str(root["root_id"])
    rows: list[dict[str, Any]] = []
    for event in context_events(spec):
        targets = {rule.rule_id: step(spec, event.state, event.action, rule) for rule in RULES}
        rule_neutral = len(set(targets.values())) == 1
        for rule in RULES:
            rule_id = rule.rule_id
            target = targets[rule_id]
            mapping_flip = flip_rule(rule, "mapping")
            response_flip = flip_rule(rule, "response")
            both_flip = flip_rule(rule, "both")
            mapping_strict = target != targets[mapping_flip.rule_id]
            response_strict = target != targets[response_flip.rule_id]
            neutral_pair_factors = [
                factor
                for factor, is_strict in (
                    ("mapping", mapping_strict),
                    ("response", response_strict),
                )
                if not is_strict
            ]
            row_id = f"{root_id}|{event.context_id}|{rule_id}"
            rows.append(
                {
                    "schema_version": 1,
                    "protocol_id": PROTOCOL_ID,
                    "split": root["split"],
                    "row_id": row_id,
                    "root_id": root_id,
                    "orbit_id": root["orbit_id"],
                    "stratum_id": root["stratum_id"],
                    "context_id": event.context_id,
                    "factor": event.factor,
                    "rule_id": rule_id,
                    "rule_payload": rule.to_payload(),
                    "rule_code": list(encode_rule(rule)),
                    "action_index": int(event.action),
                    "action_name": event.action.name,
                    "current_state": state_to_dict(event.state),
                    "target_state": state_to_dict(target),
                    "true_effect": observable_effect(event.state, target, event.action),
                    "current_frame_key": _frame_key(root_id, event.state),
                    "target_frame_key": _frame_key(root_id, target),
                    "mapping_flip_rule_id": mapping_flip.rule_id,
                    "response_flip_rule_id": response_flip.rule_id,
                    "both_flip_rule_id": both_flip.rule_id,
                    "mapping_pair_id": _pair_id(root_id, event.context_id, "mapping", rule_id),
                    "response_pair_id": _pair_id(root_id, event.context_id, "response", rule_id),
                    "mapping_strict": mapping_strict,
                    "response_strict": response_strict,
                    "rule_neutral_context": rule_neutral,
                    "neutral_pair_factors": neutral_pair_factors,
                    "base_anchor": rule_neutral,
                    "formal_history_recipe": {
                        "kind": "two_invalid_placeholders",
                        "valid_mask": [False, False],
                        "semantic_role": "registered h_null native context; oracle code is the only rule input",
                    },
                    "actual_history_events": _actual_history_events(spec, rule_id),
                }
            )
    return rows


def generate_context_bundle(root: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Materialize the immutable 8-context x 4-rule symbolic panel for one root."""

    rows = _build_context_bundle(root)
    verify_context_bundle(rows, root=root)
    return rows


def verify_context_bundle(
    rows: Sequence[Mapping[str, Any]],
    *,
    root: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if len(rows) != 32:
        raise ContractError("a complete root bundle must contain exactly 32 rows")
    root_ids = {row.get("root_id") for row in rows}
    if len(root_ids) != 1:
        raise ContractError("context bundle mixes roots")
    root_id = str(next(iter(root_ids)))
    if root is not None:
        if root_id != root.get("root_id"):
            raise ContractError("context bundle root identity differs from its manifest")
        expected_identity = (root.get("orbit_id"), root.get("stratum_id"), root.get("split"))
        canonical_rows = {
            (str(row["context_id"]), str(row["rule_id"])): row
            for row in _build_context_bundle(root)
        }
    else:
        expected_identity = (
            rows[0].get("orbit_id"),
            rows[0].get("stratum_id"),
            rows[0].get("split"),
        )
        canonical_rows = None
    seen: set[tuple[str, str]] = set()
    by_context: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        missing = CONTEXT_ROW_REQUIRED_FIELDS - set(row)
        if missing:
            raise ContractError(f"context row is missing fields: {sorted(missing)}")
        if row["protocol_id"] != PROTOCOL_ID:
            raise ContractError("context row protocol mismatch")
        if (row["orbit_id"], row["stratum_id"], row["split"]) != expected_identity:
            raise ContractError("context bundle root/orbit/stratum/split identity drifted")
        context_id = str(row["context_id"])
        rule_id = str(row["rule_id"])
        if context_id not in CONTEXT_IDS or rule_id not in RULE_IDS:
            raise ContractError("context bundle contains an unregistered context or rule")
        key = (context_id, rule_id)
        if key in seen:
            raise ContractError(f"duplicate context/rule row: {key}")
        if tuple(float(item) for item in row["rule_code"]) != encode_rule(rule_id):
            raise ContractError("context row rule code differs from the canonical factorized code")
        if canonical_rows is not None:
            canonical = canonical_rows[key]
            for field, expected_value in canonical.items():
                if row.get(field) != expected_value:
                    raise ContractError(
                        f"context row differs from root-derived gold at {context_id}/{rule_id}/{field}"
                    )
        state_from_dict(row["current_state"])
        state_from_dict(row["target_state"])
        seen.add(key)
        by_context[context_id].append(row)
    expected = {(context_id, rule_id) for context_id in CONTEXT_IDS for rule_id in RULE_IDS}
    if seen != expected:
        raise ContractError("context bundle is not the complete 8x4 panel")
    for context_id in NEUTRAL_CONTEXT_IDS:
        if not all(bool(row["rule_neutral_context"]) for row in by_context[context_id]):
            raise ContractError(f"neutral context is not marked invariant: {context_id}")
    for factor, contexts in STRICT_CONTEXT_IDS_BY_FACTOR.items():
        flag = f"{factor}_strict"
        for context_id in contexts:
            if not all(bool(row[flag]) for row in by_context[context_id]):
                raise ContractError(f"{factor} context lacks bidirectional strict rows")
    return {
        "pass": True,
        "root_id": root_id,
        "rows": 32,
        "contexts": 8,
        "rules_per_context": 4,
        "strict_pair_counts": {
            factor: len(strict_pair_ids_by_factor(rows)[factor])
            for factor in ("mapping", "response")
        },
        "neutral_contexts": list(NEUTRAL_CONTEXT_IDS),
    }


def context_bundles_by_root(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        root_id = row.get("root_id")
        if not isinstance(root_id, str) or not root_id:
            raise ContractError("context row lacks root_id")
        grouped[root_id].append(row)
    for bundle in grouped.values():
        verify_context_bundle(bundle)
    return dict(grouped)


def strict_pair_ids_by_factor(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[str, ...]]:
    result: dict[str, set[str]] = {"mapping": set(), "response": set()}
    for row in rows:
        for factor, pair_ids in result.items():
            if row.get("factor") == factor and bool(row.get(f"{factor}_strict")):
                pair_id = row.get(f"{factor}_pair_id")
                if not isinstance(pair_id, str) or not pair_id:
                    raise ContractError(f"strict {factor} row lacks pair ID")
                pair_ids.add(pair_id)
    return {factor: tuple(sorted(values)) for factor, values in result.items()}


def training_structure_from_bundles(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build canonical row/pair metadata for `TrainingBatch` tensor materialization."""

    bundles = context_bundles_by_root(rows)
    ordered_rows: list[Mapping[str, Any]] = []
    row_factor: list[int] = []
    counterfactual_pairs: list[list[int]] = []
    counterfactual_pair_factor: list[int] = []
    neutral_pairs: list[list[int]] = []
    for root_id in sorted(bundles):
        by_key = {(str(row["context_id"]), str(row["rule_id"])): row for row in bundles[root_id]}
        bundle = [
            by_key[(context_id, rule_id)] for context_id in CONTEXT_IDS for rule_id in RULE_IDS
        ]
        offset = len(ordered_rows)
        local_index = {str(row["row_id"]): offset + index for index, row in enumerate(bundle)}
        ordered_rows.extend(bundle)
        row_factor.extend(FACTOR_INDEX[str(row["factor"])] for row in bundle)

        for factor in ("mapping", "response"):
            pair_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
            for row in bundle:
                if row["factor"] == factor and bool(row[f"{factor}_strict"]):
                    pair_rows[str(row[f"{factor}_pair_id"])].append(row)
            for pair_id in sorted(pair_rows):
                endpoints = pair_rows[pair_id]
                if len(endpoints) != 2:
                    raise ContractError(f"strict pair does not have two endpoints: {pair_id}")
                indices = sorted(local_index[str(row["row_id"])] for row in endpoints)
                if any(row_factor[index] != FACTOR_INDEX[factor] for index in indices):
                    raise ContractError("counterfactual pair factor differs from its row factors")
                counterfactual_pairs.append(indices)
                counterfactual_pair_factor.append(FACTOR_INDEX[factor])

        neutral_pair_rows: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for row in bundle:
            if row["factor"] != "neutral":
                continue
            for factor in ("mapping", "response"):
                neutral_pair_rows[(factor, str(row[f"{factor}_pair_id"]))].append(row)
        for key in sorted(neutral_pair_rows):
            endpoints = neutral_pair_rows[key]
            if len(endpoints) != 2:
                raise ContractError(f"neutral pair does not have two endpoints: {key}")
            indices = sorted(local_index[str(row["row_id"])] for row in endpoints)
            if any(row_factor[index] != FACTOR_INDEX["neutral"] for index in indices):
                raise ContractError("neutral pair crosses a non-neutral row")
            neutral_pairs.append(indices)

    neutral_mask = [factor == FACTOR_INDEX["neutral"] for factor in row_factor]
    if sum(neutral_mask) != len(bundles) * len(NEUTRAL_CONTEXT_IDS) * len(RULE_IDS):
        raise ContractError("neutral mask differs from the four explicit neutral contexts")
    return {
        "rows": ordered_rows,
        "row_ids": [str(row["row_id"]) for row in ordered_rows],
        "row_root_ids": [str(row["root_id"]) for row in ordered_rows],
        "row_factor": row_factor,
        "counterfactual_pairs": counterfactual_pairs,
        "counterfactual_pair_factor": counterfactual_pair_factor,
        "neutral_pairs": neutral_pairs,
        "neutral_mask": neutral_mask,
        "factor_index": dict(FACTOR_INDEX),
    }


def load_context_rows(
    split: str,
    *,
    base: str | Path | None = None,
    roots: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    source = data_paths(base)["contexts"] / f"{split}.jsonl"
    rows = read_jsonl(source)
    grouped = context_bundles_by_root(rows)
    if roots is not None:
        expected = {str(root["root_id"]) for root in roots}
        if set(grouped) != expected:
            raise ContractError("context rows and root manifest have different fixed denominators")
        root_map = {str(root["root_id"]): root for root in roots}
        for root_id, bundle in grouped.items():
            verify_context_bundle(bundle, root=root_map[root_id])
    return rows


def frame_requests_from_bundles(
    roots: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """List unique symbolic frames for a runtime-supplied renderer.

    This is deliberately a renderer-neutral manifest.  The server factory must
    turn `(world, state)` into canonical salient-896 RGB, then bind the frozen
    encoder and save the registered float16 latent cache with exact float16
    round-trip. Native history contexts and scoring remain float32. No local
    renderer path is assumed.
    """

    root_map = {str(root["root_id"]): root for root in roots}
    if len(root_map) != len(roots):
        raise ContractError("frame request roots contain duplicate root IDs")
    bundles = context_bundles_by_root(rows)
    if set(bundles) != set(root_map):
        raise ContractError("frame requests require matching root and context denominators")
    records: dict[str, dict[str, Any]] = {}

    def add(root: Mapping[str, Any], state_payload: Mapping[str, Any], role: str) -> None:
        state = state_from_dict(state_payload)
        frame_key = _frame_key(str(root["root_id"]), state)
        record = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "split": root["split"],
            "frame_key": frame_key,
            "root_id": root["root_id"],
            "orbit_id": root["orbit_id"],
            "stratum_id": root["stratum_id"],
            "world_id": root["world_id"],
            "state": state_to_dict(state),
            "roles": [role],
        }
        previous = records.get(frame_key)
        if previous is None:
            records[frame_key] = record
            return
        identity_fields = (
            "protocol_id",
            "split",
            "frame_key",
            "root_id",
            "orbit_id",
            "stratum_id",
            "world_id",
            "state",
        )
        if any(previous[field] != record[field] for field in identity_fields):
            raise ContractError("one frame key maps to multiple symbolic states")
        if role not in previous["roles"]:
            previous["roles"].append(role)

    for root_id, bundle in bundles.items():
        root = root_map[root_id]
        for row in bundle:
            add(root, row["current_state"], f"{row['row_id']}:current")
            add(root, row["target_state"], f"{row['row_id']}:target")
            for index, event in enumerate(row["actual_history_events"]):
                add(root, event["state"], f"{row['row_id']}:actual_history_{index}_current")
                add(root, event["next_state"], f"{row['row_id']}:actual_history_{index}_target")
    result = sorted(records.values(), key=lambda record: (record["root_id"], record["frame_key"]))
    for record in result:
        record["roles"] = sorted(record["roles"])
        validate_frame_request(record)
    return result


def validate_frame_request(row: Mapping[str, Any]) -> dict[str, Any]:
    missing = FRAME_REQUEST_REQUIRED_FIELDS - set(row)
    if missing:
        raise ContractError(f"frame request is missing fields: {sorted(missing)}")
    if row["protocol_id"] != PROTOCOL_ID or row["split"] not in SPLITS:
        raise ContractError("frame request protocol/split mismatch")
    if not isinstance(row["roles"], list) or not row["roles"]:
        raise ContractError("frame request must retain at least one panel role")
    if len(row["roles"]) != len(set(row["roles"])):
        raise ContractError("frame request roles must be unique")
    state = state_from_dict(row["state"])
    if _frame_key(str(row["root_id"]), state) != row["frame_key"]:
        raise ContractError("frame request content key differs from root/state")
    return dict(row)


def resolve_frame_request(
    request: Mapping[str, Any],
    root: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return canonical symbolic `(world, state)` inputs for a renderer factory."""

    validate_frame_request(request)
    if (
        request["root_id"] != root.get("root_id")
        or request["orbit_id"] != root.get("orbit_id")
        or request["stratum_id"] != root.get("stratum_id")
        or request["world_id"] != root.get("world_id")
    ):
        raise ContractError("frame request does not bind to the supplied root manifest")
    spec = world_from_dict(root["world"])
    state = state_from_dict(request["state"])
    return world_to_dict(spec), state_to_dict(state)


def load_frame_requests(
    split: str,
    *,
    base: str | Path | None = None,
) -> list[dict[str, Any]]:
    rows = read_jsonl(data_paths(base)["frames"] / f"{split}.jsonl")
    seen: set[str] = set()
    for row in rows:
        validate_frame_request(row)
        frame_key = str(row["frame_key"])
        if frame_key in seen:
            raise ContractError(f"duplicate frame request: {frame_key}")
        seen.add(frame_key)
    return rows


def build_frozen_shuffled_schedule(
    train_roots: Sequence[Mapping[str, Any]],
) -> ShuffledRuleSchedule:
    """Delegate to the single schedule implementation used by training."""

    from .schedules import build_shuffled_rule_schedule, validate_shuffled_rule_schedule

    root_strata = root_to_stratum_map(train_roots)
    root_ids = tuple(root_strata)
    schedule = build_shuffled_rule_schedule(
        root_ids,
        root_to_stratum=root_strata,
        context_ids=CONTEXT_IDS,
    )
    validate_shuffled_rule_schedule(
        schedule,
        root_ids=root_ids,
        root_to_stratum=root_strata,
        context_ids=CONTEXT_IDS,
    )
    return schedule


def shuffled_input_for_row(
    row: Mapping[str, Any],
    schedule: ShuffledRuleSchedule,
) -> tuple[str, tuple[float, ...]]:
    """Map a train row through the frozen artifact without constructing a schedule."""

    root_id = str(row.get("root_id"))
    gold_rule = str(row.get("rule_id"))
    if root_id not in schedule.root_to_shift or gold_rule not in RULE_IDS:
        raise ContractError("row is not covered by the frozen shuffled-rule schedule")
    input_index = (RULE_IDS.index(gold_rule) + int(schedule.root_to_shift[root_id])) % 4
    input_rule_id = RULE_IDS[input_index]
    return input_rule_id, encode_rule(input_rule_id)


def validate_feature_record(row: Mapping[str, Any]) -> dict[str, Any]:
    missing = FEATURE_RECORD_REQUIRED_FIELDS - set(row)
    if missing:
        raise ContractError(f"feature record is missing fields: {sorted(missing)}")
    if row["protocol_id"] != PROTOCOL_ID or row["split"] not in SPLITS:
        raise ContractError("feature record protocol/split mismatch")
    if int(row["lineage_seed"]) not in (2026073101, 2026073102, 2026073103):
        raise ContractError("feature record has an unregistered predictor lineage")
    if row["latent_shape"] != [49, 768] or row["history_context_shape"] != [128]:
        raise ContractError("feature record tensor shape changed")
    if (
        row["visual_condition_id"] != "r896__salient__operational"
        or row["render_resolution"] != 896
        or row["latent_cache_dtype"] != "float16"
        or row["latent_cache_round_trip_exact"] is not True
        or row["history_context_cache_dtype"] != "float32"
        or row["scoring_dtype"] != "float32"
    ):
        raise ContractError("source visual/cache/scoring parity contract changed")
    for key in (
        "current_latent_sha256",
        "target_latent_sha256",
        "formal_history_context_sha256",
        "actual_history_context_sha256",
    ):
        value = row[key]
        if not isinstance(value, str) or len(value) != 64:
            raise ContractError(f"feature record has an invalid {key}")
    for prefix in ("current", "target"):
        frame_key = row[f"{prefix}_frame_key"]
        path = row[f"{prefix}_latent_path"]
        if (
            not isinstance(frame_key, str)
            or len(frame_key) != 64
            or not isinstance(path, str)
            or Path(path).suffix != ".npy"
            or Path(path).stem != frame_key
        ):
            raise ContractError(f"feature record {prefix} frame/path identity differs")
    return dict(row)


def load_feature_records(
    split: str,
    *,
    base: str | Path | None = None,
) -> list[dict[str, Any]]:
    rows = read_jsonl(data_paths(base)["features"] / f"{split}.jsonl")
    seen: set[tuple[str, int]] = set()
    for row in rows:
        validate_feature_record(row)
        key = (str(row["row_id"]), int(row["lineage_seed"]))
        if key in seen:
            raise ContractError(f"duplicate row/lineage feature record: {key}")
        seen.add(key)
    return rows


def validate_confirmation_unlock_receipt(
    receipt: str | Path | Mapping[str, Any],
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(receipt, (str, Path)):
        source = Path(receipt)
        value = read_json(source)
        receipt_sha256 = sha256_file(source)
    else:
        value = dict(receipt)
        receipt_sha256 = sha256_bytes(canonical_json_bytes(value))
    if not isinstance(value, dict):
        raise ContractError("confirmation unlock receipt must be a JSON object")
    expected_config_hash = scientific_config_sha256(config)
    required = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": expected_config_hash,
        "all_registered_training_outcomes_frozen": True,
        "analysis_code_frozen": True,
        "confirmation_unlocked": True,
    }
    for key, expected in required.items():
        if value.get(key) != expected:
            raise ContractError(f"confirmation unlock receipt has invalid {key}")
    for key in (
        "checkpoint_registry_sha256",
        "analysis_freeze_sha256",
        "neutral_tau_receipt_sha256",
        "validation_report_sha256",
    ):
        identity = value.get(key)
        if not isinstance(identity, str) or len(identity) != 64:
            raise ContractError(f"confirmation unlock receipt lacks a valid {key}")
        try:
            int(identity, 16)
        except ValueError as error:
            raise ContractError(f"confirmation unlock receipt {key} is not hexadecimal") from error
    artifact_paths = value.get("artifact_paths")
    artifact_hashes = {
        "checkpoint_registry": "checkpoint_registry_sha256",
        "neutral_tau_receipt": "neutral_tau_receipt_sha256",
        "analysis_freeze": "analysis_freeze_sha256",
        "validation_report": "validation_report_sha256",
    }
    if not isinstance(artifact_paths, Mapping) or set(artifact_paths) != set(artifact_hashes):
        raise ContractError("confirmation unlock receipt has an invalid artifact path registry")
    for name, hash_name in artifact_hashes.items():
        artifact_path = artifact_paths[name]
        if not isinstance(artifact_path, str) or not Path(artifact_path).is_file():
            raise ContractError(f"confirmation unlock artifact is missing: {name}")
        if sha256_file(artifact_path) != value[hash_name]:
            raise ContractError(f"confirmation unlock artifact identity differs: {name}")
    return {
        "receipt": value,
        "receipt_sha256": receipt_sha256,
    }


def load_symbolic_split_receipt(
    split: str,
    *,
    base: str | Path | None = None,
    expected_confirmation_unlock_sha256: str | None = None,
) -> dict[str, Any]:
    """Bind an on-disk symbolic split to the lifecycle token that exposed it."""

    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    source = paths["audits"] / f"symbolic_split_{split}.json"
    value = read_json(source)
    if not isinstance(value, Mapping):
        raise ContractError("symbolic split receipt must be a JSON object")
    required = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(config),
        "split": split,
        "root_count": root_count(config, split),
        "context_row_count": root_count(config, split) * 32,
        "root_manifest_sha256": sha256_file(paths["roots"] / f"{split}.jsonl"),
        "context_manifest_sha256": sha256_file(paths["contexts"] / f"{split}.jsonl"),
        "frame_manifest_sha256": sha256_file(paths["frames"] / f"{split}.jsonl"),
        "development_reserved_orbit_set_sha256": development_reservation_receipt(config)[
            "reserved_orbit_set_sha256"
        ],
    }
    for key, expected in required.items():
        if value.get(key) != expected:
            raise ContractError(f"symbolic split receipt differs at {key}")
    unlock_sha = value.get("confirmation_unlock_receipt_sha256")
    roots = load_root_manifest(split, base=root, config=config)
    embedded = {
        row["generation_receipt"].get("confirmation_unlock_receipt_sha256") for row in roots
    }
    if split == "confirmation":
        if not isinstance(unlock_sha, str) or len(unlock_sha) != 64 or embedded != {unlock_sha}:
            raise ContractError("confirmation roots are not bound to one unlock receipt")
        try:
            int(unlock_sha, 16)
        except ValueError as error:
            raise ContractError("confirmation unlock binding is not hexadecimal") from error
        if (
            expected_confirmation_unlock_sha256 is not None
            and unlock_sha != expected_confirmation_unlock_sha256
        ):
            raise ContractError("confirmation was exposed under another unlock receipt")
    elif unlock_sha is not None or embedded != {None}:
        raise ContractError("pre-confirmation split unexpectedly carries an unlock binding")
    result = dict(value)
    result["receipt_path"] = str(source)
    result["receipt_sha256"] = sha256_file(source)
    return result


def prepare_symbolic_data(
    *,
    splits: Sequence[str],
    base: str | Path | None = None,
    prior_orbits: set[str] | None = None,
    prior_overlap_declaration: str | None = None,
    confirmation_unlock_receipt: str | Path | Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Prepare explicit lifecycle stages; confirmation is never a default side effect."""

    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    requested = tuple(splits)
    if not requested or len(set(requested)) != len(requested):
        raise ContractError("prepare_symbolic_data requires unique explicit splits")
    if any(split not in SPLITS for split in requested):
        raise ContractError("prepare_symbolic_data received an unregistered split")
    if tuple(sorted(requested, key=SPLITS.index)) != requested:
        raise ContractError("requested splits must follow train/validation/confirmation order")
    unlock: dict[str, Any] | None = None
    if "confirmation" in requested:
        if requested != ("confirmation",):
            raise ContractError("confirmation must be generated in a dedicated post-freeze call")
        if overwrite:
            raise ContractError("formal confirmation cannot overwrite an exposed split")
        if confirmation_unlock_receipt is None:
            raise ContractError("confirmation generation requires a freeze/unlock receipt")
        if not isinstance(confirmation_unlock_receipt, (str, Path)):
            raise ContractError("formal confirmation requires an on-disk unlock receipt")
        unlock = validate_confirmation_unlock_receipt(
            confirmation_unlock_receipt,
            config=config,
        )
        artifact_paths = unlock["receipt"]["artifact_paths"]
        from .evaluation import _validate_confirmation_chain

        _validate_confirmation_chain(
            unlock_path=confirmation_unlock_receipt,
            checkpoint_registry_path=artifact_paths["checkpoint_registry"],
            neutral_tau_path=artifact_paths["neutral_tau_receipt"],
            analysis_freeze_path=artifact_paths["analysis_freeze"],
            validation_report_path=artifact_paths["validation_report"],
            base=root,
            config=config,
        )
    elif confirmation_unlock_receipt is not None:
        raise ContractError("confirmation unlock receipt supplied without confirmation generation")

    if prior_overlap_declaration not in {
        "manifests_complete",
        "fresh_generator_namespace_verified",
    }:
        raise ContractError("formal data generation requires a runtime prior-overlap declaration")
    if prior_overlap_declaration == "manifests_complete" and not prior_orbits:
        raise ContractError("manifests_complete requires nonempty explicit prior orbits")

    manifests: dict[str, list[dict[str, Any]]] = {}
    used_orbits: set[str] = set()
    prior = set() if prior_orbits is None else set(prior_orbits)
    for split in SPLITS:
        source = paths["roots"] / f"{split}.jsonl"
        if split in requested:
            if source.exists() and not overwrite:
                raise ContractError(f"formal {split} root manifest already exists")
            continue
        if source.exists():
            existing = load_root_manifest(split, base=root, config=config, formal_count=True)
            manifests[split] = existing
            used_orbits.update(str(row["orbit_id"]) for row in existing)
    if "validation" in requested and "train" not in requested and "train" not in manifests:
        raise ContractError("validation generation requires the frozen train manifest")
    if requested == ("confirmation",) and not {"train", "validation"} <= set(manifests):
        raise ContractError(
            "confirmation generation requires frozen train and validation manifests"
        )

    development_reservation = development_reservation_receipt(config)
    generated_summary: dict[str, Any] = {}
    for split in requested:
        roots = generate_root_manifest(
            config,
            split=split,
            used_orbits=used_orbits,
            prior_orbits=prior,
        )
        if split == "confirmation":
            assert unlock is not None
            for root_row in roots:
                root_row["generation_receipt"]["confirmation_unlock_receipt_sha256"] = unlock[
                    "receipt_sha256"
                ]
        rows = [row for root_row in roots for row in generate_context_bundle(root_row)]
        if len(rows) != root_count(config, split) * 32:
            raise ContractError(f"{split} context fixed denominator changed")
        manifests[split] = roots
        frames = frame_requests_from_bundles(roots, rows)
        write_jsonl(paths["roots"] / f"{split}.jsonl", manifests[split], overwrite=overwrite)
        write_jsonl(
            paths["contexts"] / f"{split}.jsonl",
            rows,
            overwrite=overwrite,
        )
        write_jsonl(paths["frames"] / f"{split}.jsonl", frames, overwrite=overwrite)
        split_receipt = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "scientific_config_sha256": scientific_config_sha256(config),
            "split": split,
            "root_count": len(roots),
            "context_row_count": len(rows),
            "root_manifest_sha256": sha256_file(paths["roots"] / f"{split}.jsonl"),
            "context_manifest_sha256": sha256_file(paths["contexts"] / f"{split}.jsonl"),
            "frame_manifest_sha256": sha256_file(paths["frames"] / f"{split}.jsonl"),
            "development_reserved_orbit_set_sha256": development_reservation[
                "reserved_orbit_set_sha256"
            ],
            "prior_overlap_declaration": prior_overlap_declaration,
            "confirmation_unlock_receipt_sha256": (
                None if unlock is None else unlock["receipt_sha256"]
            ),
        }
        split_receipt_path = paths["audits"] / f"symbolic_split_{split}.json"
        write_json(split_receipt_path, split_receipt, overwrite=overwrite)
        split_summary: dict[str, Any] = {
            "roots": len(roots),
            "rows": len(rows),
            "unique_frame_requests": len(frames),
            "root_to_stratum_count": len(root_to_stratum_map(roots)),
            "symbolic_split_receipt_sha256": sha256_file(split_receipt_path),
        }
        if split == "train":
            from .schedules import save_shuffled_rule_schedule

            schedule = build_frozen_shuffled_schedule(roots)
            schedule_path, schedule_file_sha256 = save_shuffled_rule_schedule(
                schedule,
                paths["schedules"] / "shuffled_rule_train.json",
            )
            split_summary["conditional_zero_mi"] = {
                "conditioning": ["stratum_id", "context_id"],
                "schedule_sha256": schedule.sha256,
                "artifact_path": str(schedule_path.relative_to(root)),
                "artifact_file_sha256": schedule_file_sha256,
                "global_mutual_information_nats": schedule.mutual_information_nats,
                "all_conditional_mutual_information_zero": all(
                    value == 0.0 for value in schedule.conditional_mutual_information_nats.values()
                ),
                "complete_conditional_table_count": len(schedule.conditional_contingency),
            }
        generated_summary[split] = split_summary

    isolation: dict[str, Any] | None = None
    if set(manifests) == set(SPLITS):
        isolation = audit_split_isolation(
            manifests,
            config=config,
            prior_orbits=prior,
            formal_counts=True,
        )
    else:
        all_orbits = [str(row["orbit_id"]) for rows in manifests.values() for row in rows]
        if len(all_orbits) != len(set(all_orbits)):
            raise ContractError("available formal split manifests overlap by D4 orbit")
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(config),
        "generation_uses_model_scores": False,
        "prior_overlap_declaration": prior_overlap_declaration,
        "explicit_prior_orbit_count": len(prior),
        "development_reservation": development_reservation,
        "requested_splits": list(requested),
        "confirmation_was_not_a_default_side_effect": "confirmation" not in requested,
        "confirmation_unlock_receipt_sha256": (
            None if unlock is None else unlock["receipt_sha256"]
        ),
        "split_isolation": isolation,
        "generated": generated_summary,
        "available_formal_manifests": sorted(manifests, key=SPLITS.index),
    }
    receipt_name = "symbolic_data_" + "_".join(requested) + ".json"
    write_json(paths["audits"] / receipt_name, receipt, overwrite=overwrite)
    return receipt


def smoke_symbolic_data(config: Mapping[str, Any], *, roots_per_split: int = 2) -> dict[str, Any]:
    manifests = generate_development_root_manifests(
        config,
        roots_per_split=roots_per_split,
    )
    reservation = development_reservation_receipt(config)
    result: dict[str, Any] = {
        "development_namespace": DEVELOPMENT_SMOKE_NAMESPACE,
        "development_seed_by_split": {split: _development_smoke_seed(split) for split in SPLITS},
        "development_reservation": {
            key: value for key, value in reservation.items() if key != "reserved_orbit_ids"
        },
        "splits": {},
    }
    for split, roots in manifests.items():
        bundles = [generate_context_bundle(root) for root in roots]
        result["splits"][split] = {
            "roots": len(roots),
            "rows": sum(len(bundle) for bundle in bundles),
            "all_bundles_complete": all(len(bundle) == 32 for bundle in bundles),
        }
    result["pass"] = True
    return result


def _development_smoke_seed(split: str) -> int:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    return _domain_seed(
        DEVELOPMENT_SMOKE_BASE_SEED,
        f"{DEVELOPMENT_SMOKE_NAMESPACE}:{split}:world-generation",
    )


def development_reserved_root_manifests(
    config: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Build the complete preregistered development bank without formal recursion."""

    development_config = copy.deepcopy(dict(config))
    formal_seeds = {int(config["data"]["splits"][split]["generation_seed"]) for split in SPLITS}
    development_seeds = {_development_smoke_seed(split) for split in SPLITS}
    if formal_seeds & development_seeds:
        raise ContractError("development smoke seed collides with a formal split seed")
    for split in SPLITS:
        development_config["data"]["splits"][split]["generation_seed"] = _development_smoke_seed(
            split
        )

    used_orbits: set[str] = set()
    manifests: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        manifests[split] = _generate_root_manifest_impl(
            development_config,
            split=split,
            used_orbits=used_orbits,
            prior_orbits=None,
            limit=DEVELOPMENT_ROOT_LIMIT,
            exclude_reserved_development=False,
            generation_namespace=DEVELOPMENT_SMOKE_NAMESPACE,
        )
    return manifests


def development_reserved_orbit_ids(config: Mapping[str, Any]) -> set[str]:
    return {
        str(row["orbit_id"])
        for rows in development_reserved_root_manifests(config).values()
        for row in rows
    }


def development_reservation_receipt(config: Mapping[str, Any]) -> dict[str, Any]:
    manifests = development_reserved_root_manifests(config)
    orbit_ids = sorted(str(row["orbit_id"]) for rows in manifests.values() for row in rows)
    if len(orbit_ids) != DEVELOPMENT_ROOT_LIMIT * len(SPLITS) or len(set(orbit_ids)) != len(
        orbit_ids
    ):
        raise ContractError("development reserved orbit bank is incomplete or duplicated")
    payload = {
        "namespace": DEVELOPMENT_SMOKE_NAMESPACE,
        "base_seed": DEVELOPMENT_SMOKE_BASE_SEED,
        "reserved_root_count_per_split": DEVELOPMENT_ROOT_LIMIT,
        "reserved_orbit_count": len(orbit_ids),
        "reserved_orbit_ids": orbit_ids,
    }
    return {**payload, "reserved_orbit_set_sha256": sha256_bytes(canonical_json_bytes(payload))}


def generate_development_root_manifests(
    config: Mapping[str, Any],
    *,
    roots_per_split: int = 2,
    formal_manifests: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return a prefix of the bank that every formal generator must exclude."""

    if not 1 <= roots_per_split <= DEVELOPMENT_ROOT_LIMIT:
        raise ContractError("smoke roots exceed the registered development limit")
    reserved = development_reserved_root_manifests(config)
    manifests = {split: rows[:roots_per_split] for split, rows in reserved.items()}

    development_rows = [row for rows in manifests.values() for row in rows]
    if formal_manifests is not None:
        formal = {split: [dict(row) for row in rows] for split, rows in formal_manifests.items()}
        audit_split_isolation(formal, config=config, formal_counts=True)
        for identity in ("root_id", "world_id", "orbit_id"):
            formal_values = {str(row[identity]) for rows in formal.values() for row in rows}
            development_values = {str(row[identity]) for row in development_rows}
            if formal_values & development_values:
                raise ContractError(f"development smoke {identity} overlaps a formal manifest")
    return manifests


def stratum_fixed_weights(config: Mapping[str, Any]) -> dict[str, float]:
    strata = stratum_by_id(config)
    weight = 1.0 / len(strata)
    weights = {stratum_id: weight for stratum_id in sorted(strata)}
    if not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ContractError("registered stratum weights do not sum to one")
    return weights
