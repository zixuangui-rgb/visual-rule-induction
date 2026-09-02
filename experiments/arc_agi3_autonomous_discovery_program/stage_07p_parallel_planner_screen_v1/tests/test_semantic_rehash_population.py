from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from conftest import digest, make_model_manifest

from switchdoor_stage7p.config import PROTOCOL_ID, scientific_config_sha256
from switchdoor_stage7p.contracts import ContractError, canonical_sha256
from switchdoor_stage7p.model_manifest import validate_model_manifest
from switchdoor_stage7p.population import (
    EXCLUSION_SCHEMA,
    build_root_manifest,
    build_snapshot_manifest,
    validate_root_manifest,
    validate_snapshot_manifest,
)


def _resign(value: dict[str, Any], digest_field: str) -> None:
    unsigned = dict(value)
    unsigned.pop(digest_field, None)
    value[digest_field] = canonical_sha256(unsigned)


def _empty_selection_union(model_manifest_sha256: str) -> dict[str, Any]:
    result = {
        "schema": EXCLUSION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": "selection",
        "model_manifest_sha256": model_manifest_sha256,
        "source_digests": {
            "stage7b_exclusion_union": digest("semantic-rehash-upstream-exclusion"),
            "stage7b_root_manifest": digest("semantic-rehash-upstream-roots"),
        },
        "l2_canonical_orbit_ids": sorted(digest(f"semantic-l2-{i}") for i in range(217)),
        "l3_canonical_orbit_ids": sorted(digest(f"semantic-l3-{i}") for i in range(868)),
    }
    result["exclusion_union_sha256"] = canonical_sha256(result)
    return result


@pytest.fixture(scope="module")
def population_artifacts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    union = _empty_selection_union(digest("semantic-rehash-model"))
    roots = build_root_manifest(exclusion_union=union, phase="selection")
    snapshots = build_snapshot_manifest(
        root_manifest=roots,
        selection_exclusion_union=union,
    )
    return union, roots, snapshots


@pytest.mark.parametrize("tamper", ("different_encoder", "path_revision"))
def test_model_manifest_semantic_rehash_is_rejected(tamper: str) -> None:
    manifest = make_model_manifest()
    if tamper == "different_encoder":
        manifest["base_families"][1]["vjepa_encoder_checkpoint_sha256"] = digest(
            "different-encoder"
        )
    else:
        manifest["source_revision"] = "../unbounded/source"
    _resign(manifest, "model_manifest_sha256")

    with pytest.raises(ContractError):
        validate_model_manifest(manifest)


@pytest.mark.parametrize("tamper", ("root_id", "deterministic_order"))
def test_root_manifest_semantic_rehash_is_rejected(
    population_artifacts: tuple[dict[str, Any], dict[str, Any], dict[str, Any]], tamper: str
) -> None:
    union, valid_roots, _snapshots = population_artifacts
    roots = deepcopy(valid_roots)
    if tamper == "root_id":
        roots["roots"][0]["root_id"] = "s7p_selection_000000000000000000000000"
    else:
        roots["roots"][0], roots["roots"][1] = roots["roots"][1], roots["roots"][0]
    _resign(roots, "root_manifest_sha256")

    with pytest.raises(ContractError):
        validate_root_manifest(roots, exclusion_union=union, phase="selection")


def test_snapshot_manifest_round_trips_exact_reconstruction(
    population_artifacts: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    _union, roots, snapshots = population_artifacts
    assert validate_snapshot_manifest(snapshots, root_manifest=roots) == snapshots


@pytest.mark.parametrize(
    "tamper",
    ("unknown_root", "illegal_mapping", "illegal_level", "illegal_rank", "snapshot_id"),
)
def test_snapshot_identity_grid_semantic_rehash_is_rejected(
    population_artifacts: tuple[dict[str, Any], dict[str, Any], dict[str, Any]], tamper: str
) -> None:
    _union, roots, valid_snapshots = population_artifacts
    snapshots = deepcopy(valid_snapshots)
    row = snapshots["snapshots"][0]
    if tamper == "unknown_root":
        row["root_id"] = "unknown-root"
    elif tamper == "illegal_mapping":
        row["mapping"] = "UNKNOWN"
    elif tamper == "illegal_level":
        row["level_id"] = "L4"
    elif tamper == "illegal_rank":
        row["rank"] = 8
    else:
        row["snapshot_id"] = "s7p_snap_000000000000000000000000"
    if tamper != "snapshot_id":
        identity = {key: row[key] for key in ("root_id", "mapping", "level_id", "rank")}
        row["snapshot_id"] = f"s7p_snap_{canonical_sha256(identity)[:24]}"
    _resign(snapshots, "snapshot_manifest_sha256")

    with pytest.raises(ContractError):
        validate_snapshot_manifest(snapshots, root_manifest=roots)


@pytest.mark.parametrize("tamper", ("world_state", "exact_action_costs"))
def test_snapshot_private_payload_semantic_rehash_is_rejected(
    population_artifacts: tuple[dict[str, Any], dict[str, Any], dict[str, Any]], tamper: str
) -> None:
    _union, roots, valid_snapshots = population_artifacts
    snapshots = deepcopy(valid_snapshots)
    row = snapshots["snapshots"][0]
    if tamper == "world_state":
        row["world_state"] = {"forged": True}
    else:
        row["exact_action_costs"][0] += 1
    _resign(snapshots, "snapshot_manifest_sha256")

    with pytest.raises(ContractError):
        validate_snapshot_manifest(snapshots, root_manifest=roots)
