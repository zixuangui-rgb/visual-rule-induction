from __future__ import annotations

import inspect
from typing import Any

import pytest
from conftest import digest, make_model_manifest

from switchdoor_stage7p import planner
from switchdoor_stage7p.contracts import ContractError, canonical_sha256
from switchdoor_stage7p.model_manifest import build_model_manifest, validate_model_manifest


def stage7b_lock_source() -> dict[str, Any]:
    manifest = make_model_manifest()
    families = []
    for row in manifest["base_families"]:
        families.append({**row, "extra_stage7b_metadata": "ignored"})
    result = {
        "schema": "switchdoor-stage7b-model-roster-lock-v1",
        "protocol_id": "switchdoor-stage7b-jepa-completion-robustness-v1",
        "source_revision": "b966183",
        "base_families": families,
        "other_stage7b_lock_field": digest("other"),
    }
    result["model_roster_lock_sha256"] = canonical_sha256(result)
    return result


def test_model_projection_accepts_only_tensor_identities_and_no_training() -> None:
    source = stage7b_lock_source()
    projected = build_model_manifest(source)
    assert validate_model_manifest(projected) == projected
    assert projected["training_performed"] is False
    assert (
        projected["source_stage7b_model_roster_lock_sha256"] == source["model_roster_lock_sha256"]
    )
    assert all("extra_stage7b_metadata" not in row for row in projected["base_families"])
    source["base_families"][0]["p0_model_state_sha256"] = digest("tampered")
    with pytest.raises(ContractError):
        build_model_manifest(source)


def test_planner_source_has_no_oracle_environment_or_scorer_import() -> None:
    source = inspect.getsource(planner)
    forbidden = (
        "switchdoor_three_level",
        "shortest_distance",
        "shortest_plan",
        "exact_action_cost",
        "from .scoring",
        "from .population",
        "render_rgb",
    )
    assert not any(token in source for token in forbidden)
