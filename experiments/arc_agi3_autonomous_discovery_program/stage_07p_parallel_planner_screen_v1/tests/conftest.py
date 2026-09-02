from __future__ import annotations

from typing import Any

import pytest

from switchdoor_stage7p.config import (
    PROTOCOL_ID,
    load_config,
    method_specs,
    scientific_config_sha256,
)
from switchdoor_stage7p.contracts import canonical_sha256
from switchdoor_stage7p.model_manifest import SCHEMA as MODEL_SCHEMA
from switchdoor_stage7p.model_manifest import mean4_stack_sha256
from switchdoor_stage7p.screening import LOCK_SCHEMA as SHORTLIST_SCHEMA


def digest(label: str) -> str:
    return canonical_sha256({"test": label})


def make_model_manifest() -> dict[str, Any]:
    encoder = digest("encoder")
    families = []
    for base in ("c0", "c1", "c2"):
        families.append(
            {
                "base_family_id": base,
                "vjepa_encoder_checkpoint_sha256": encoder,
                "p0_checkpoint_sha256": digest(f"{base}-p0-checkpoint"),
                "p0_model_state_sha256": digest(f"{base}-p0-state"),
                "predictor_residual_scale": 1.0,
                "vcost_checkpoint_sha256_by_slot": {
                    slot: digest(f"{base}-{slot}-checkpoint") for slot in ("s0", "s1", "s2", "s3")
                },
                "vcost_model_state_sha256_by_slot": {
                    slot: digest(f"{base}-{slot}-state") for slot in ("s0", "s1", "s2", "s3")
                },
                "mean4_membership": ["s0", "s1", "s2", "s3"],
            }
        )
    result = {
        "schema": MODEL_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "source_stage7b_model_roster_lock_sha256": digest("stage7b-lock"),
        "source_revision": "b966183",
        "base_families": families,
        "training_performed": False,
    }
    result["model_manifest_sha256"] = canonical_sha256(result)
    return result


def make_root_manifest(
    phase: str, model_manifest_sha256: str, *, selection_lock_sha256: str = "0" * 64
) -> dict[str, Any]:
    count = load_config()["population"][phase]["roots"]
    result = {
        "schema": "switchdoor-stage7p-root-manifest-v1",
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": phase,
        "model_manifest_sha256": model_manifest_sha256,
        "exclusion_union_sha256": digest(f"{phase}-exclusion"),
        "selection_lock_sha256": selection_lock_sha256,
        "root_generation_seed": load_config()["population"][phase]["root_generation_seed"],
        "roots": [{"root_id": f"{phase}-root-{index:03d}"} for index in range(count)],
    }
    result["root_manifest_sha256"] = canonical_sha256(result)
    return result


def make_shortlist_lock(model_manifest: dict[str, Any]) -> dict[str, Any]:
    families = load_config()["offline_screen"]["shortlist"]["families"]
    rankings = {family: list(candidates) for family, candidates in families.items()}
    rank_by_method = {
        method_id: rank
        for candidates in rankings.values()
        for rank, method_id in enumerate(candidates)
    }
    summaries = {
        method_id: {
            "root_count": load_config()["population"]["selection"]["roots"],
            "mean_exact_action_regret": float(rank_by_method.get(method_id, 0)),
            "mean_exact_optimal_action_rate": float(rank_by_method.get(method_id, 0) == 0),
            "mean_logical_nodes": float(spec["max_nodes"]),
            "mean_model_failure_rate": 0.0,
        }
        for method_id, spec in method_specs().items()
    }
    result = {
        "schema": SHORTLIST_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "selection_root_manifest_sha256": make_root_manifest(
            "selection", model_manifest["model_manifest_sha256"]
        )["root_manifest_sha256"],
        "snapshot_manifest_sha256": digest("snapshots"),
        "screen_row_set_sha256": digest("screen-rows"),
        "screen_receipt_set_sha256": digest("screen-receipts"),
        "model_manifest_sha256": model_manifest["model_manifest_sha256"],
        "execution_stack_sha256": mean4_stack_sha256(model_manifest, "c0"),
        "root_count": 64,
        "method_summaries": summaries,
        "family_rankings": rankings,
        "selected_by_family": {family: rows[0] for family, rows in rankings.items()},
        "creates_final_selected_challenger": False,
    }
    result["shortlist_lock_sha256"] = canonical_sha256(result)
    return result


@pytest.fixture
def model_manifest() -> dict[str, Any]:
    return make_model_manifest()


@pytest.fixture
def shortlist_lock(model_manifest: dict[str, Any]) -> dict[str, Any]:
    return make_shortlist_lock(model_manifest)
