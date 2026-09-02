"""Minimal immutable projection of the allowed Stage 7B model-roster artifact."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .config import PROTOCOL_ID, scientific_config_sha256
from .contracts import ContractError, canonical_sha256, require_exact_fields, require_sha256

SCHEMA = "switchdoor-stage7p-frozen-model-manifest-v1"
BASES = ("c0", "c1", "c2")
SLOTS = ("s0", "s1", "s2", "s3")
FAMILY_FIELDS = {
    "base_family_id",
    "vjepa_encoder_checkpoint_sha256",
    "p0_checkpoint_sha256",
    "p0_model_state_sha256",
    "predictor_residual_scale",
    "vcost_checkpoint_sha256_by_slot",
    "vcost_model_state_sha256_by_slot",
    "mean4_membership",
}
FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "source_stage7b_model_roster_lock_sha256",
    "source_revision",
    "base_families",
    "training_performed",
    "model_manifest_sha256",
}


def _fail(message: str) -> None:
    raise ContractError(message)


def _bounded_source_revision(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > 128
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
    ):
        _fail("Stage 7B source revision must be one bounded non-path identity")
    return value


def _valid_family(row: Mapping[str, Any]) -> dict[str, Any]:
    base = row.get("base_family_id")
    if base not in BASES:
        _fail("Stage 7B model roster has an unknown base family")
    projection = {field: row.get(field) for field in FAMILY_FIELDS}
    require_exact_fields(projection, FAMILY_FIELDS, label=f"{base} frozen model family")
    for field in (
        "vjepa_encoder_checkpoint_sha256",
        "p0_checkpoint_sha256",
        "p0_model_state_sha256",
    ):
        require_sha256(projection[field], label=f"{base}.{field}")
    scale = projection["predictor_residual_scale"]
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(float(scale))
        or float(scale) <= 0
    ):
        _fail(f"{base} predictor residual scale must be positive and finite")
    projection["predictor_residual_scale"] = float(scale)
    if projection["mean4_membership"] != list(SLOTS):
        _fail(f"{base} mean4 membership changed")
    for field in ("vcost_checkpoint_sha256_by_slot", "vcost_model_state_sha256_by_slot"):
        values = projection[field]
        if not isinstance(values, Mapping) or set(values) != set(SLOTS):
            _fail(f"{base} lacks the exact four V-cost members")
        normalized = {
            slot: require_sha256(values[slot], label=f"{base}.{slot}.{field}") for slot in SLOTS
        }
        if len(set(normalized.values())) != 4:
            _fail(f"{base} four V-cost identities must be distinct")
        projection[field] = normalized
    return projection


def build_model_manifest(stage7b_model_roster_lock: Mapping[str, Any]) -> dict[str, Any]:
    """Project only frozen tensor identities; no Stage 7B result artifact is accepted."""

    source = dict(stage7b_model_roster_lock)
    if source.get("protocol_id") != "switchdoor-stage7b-jepa-completion-robustness-v1":
        _fail("model source is not a Stage 7B model-roster lock")
    source_digest = require_sha256(
        source.get("model_roster_lock_sha256"), label="Stage 7B model-roster lock"
    )
    unsigned = dict(source)
    unsigned.pop("model_roster_lock_sha256", None)
    if canonical_sha256(unsigned) != source_digest:
        _fail("Stage 7B model-roster lock content does not match its digest")
    families = source.get("base_families")
    if not isinstance(families, list) or len(families) != 3:
        _fail("Stage 7B model-roster lock must expose three base families")
    projection = [_valid_family(row) for row in families if isinstance(row, Mapping)]
    if [row["base_family_id"] for row in projection] != list(BASES):
        _fail("Stage 7B model-roster base order changed")
    if len({row["vjepa_encoder_checkpoint_sha256"] for row in projection}) != 1:
        _fail("frozen base families do not share one V-JEPA encoder")
    source_revision = _bounded_source_revision(source.get("source_revision"))
    result = {
        "schema": SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "source_stage7b_model_roster_lock_sha256": source_digest,
        "source_revision": source_revision,
        "base_families": projection,
        "training_performed": False,
    }
    result["model_manifest_sha256"] = canonical_sha256(result)
    return result


def validate_model_manifest(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, FIELDS, label="Stage 7P model manifest")
    if (
        value.get("schema") != SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("training_performed") is not False
    ):
        _fail("Stage 7P model manifest metadata is invalid")
    require_sha256(
        value.get("source_stage7b_model_roster_lock_sha256"),
        label="source Stage 7B model-roster lock",
    )
    families = value.get("base_families")
    if not isinstance(families, list) or len(families) != 3:
        _fail("Stage 7P model manifest lacks three base families")
    normalized = [_valid_family(row) for row in families if isinstance(row, Mapping)]
    if [row["base_family_id"] for row in normalized] != list(BASES):
        _fail("Stage 7P model manifest base order changed")
    if len({row["vjepa_encoder_checkpoint_sha256"] for row in normalized}) != 1:
        _fail("frozen base families do not share one V-JEPA encoder")
    _bounded_source_revision(value.get("source_revision"))
    digest = require_sha256(value.get("model_manifest_sha256"), label="model manifest")
    unsigned = dict(value)
    unsigned.pop("model_manifest_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("Stage 7P model manifest digest does not match its content")
    return dict(value)


def family_by_id(manifest: Mapping[str, Any], base_family_id: str) -> dict[str, Any]:
    value = validate_model_manifest(manifest)
    for family in value["base_families"]:
        if family["base_family_id"] == base_family_id:
            return dict(family)
    _fail("requested base family is not frozen")


def mean4_stack_sha256(manifest: Mapping[str, Any], base_family_id: str) -> str:
    family = family_by_id(manifest, base_family_id)
    return canonical_sha256(
        {
            "vjepa": family["vjepa_encoder_checkpoint_sha256"],
            "p0_state": family["p0_model_state_sha256"],
            "residual_scale": family["predictor_residual_scale"],
            "vcost_states": family["vcost_model_state_sha256_by_slot"],
            "aggregation": "mean4",
            "typed_rule": "true",
        }
    )
