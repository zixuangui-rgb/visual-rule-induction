from __future__ import annotations

from pathlib import Path

import pytest

from switchdoor_j6_method_core import (
    ContractError,
    paired_stream_contract,
    validate_runtime_initialization,
)
from switchdoor_j6_method_core.alignment import SemanticAtom, _render_target
from switchdoor_j6_method_core.contract import EXPECTED_RECIPE_IDS
from switchdoor_j6_method_core.initialization import GLOBAL16_RECIPES
from switchdoor_j6_method_core.io import sha256_file


def test_live_raw_lora_and_rng_initialization_receipts(tmp_path: Path) -> None:
    seed = 2026081601
    raw = tmp_path / "raw.bin"
    lora = tmp_path / "lora.bin"
    raw.write_bytes(b"raw")
    lora.write_bytes(b"lora")
    runtime = {
        "raw_projector_initialization": {
            "schema_version": 1,
            "kind": "global16_raw",
            "training_seed": seed,
            "artifact_path": str(raw),
            "artifact_sha256": sha256_file(raw),
            "paired_recipes": list(GLOBAL16_RECIPES),
        },
        "lora_initialization": {
            "schema_version": 1,
            "kind": "rank16_lora_raw",
            "training_seed": seed,
            "artifact_path": str(lora),
            "artifact_sha256": sha256_file(lora),
            "paired_recipes": list(EXPECTED_RECIPE_IDS),
        },
        "paired_stochastic_stream": paired_stream_contract(seed),
    }
    receipt = validate_runtime_initialization(
        runtime, seed=seed, recipe_id="j66.latent_reconstruction"
    )
    assert len(receipt["raw_initialization_identity"]) == 64
    raw.write_bytes(b"tampered")
    with pytest.raises(ContractError, match="raw"):
        validate_runtime_initialization(
            runtime, seed=seed, recipe_id="j66.latent_reconstruction"
        )


def test_transition_and_history_text_do_not_claim_noop_changed() -> None:
    transition = (
        SemanticAtom(
            "w.switch",
            "interacted_switch",
            "red switch",
            ("red switch", "blue switch"),
            (0, 1),
        ),
        SemanticAtom(
            "w.door", "affected_door", "red door", ("red door", "blue door"), (0, 1)
        ),
        SemanticAtom("w.before", "before_state", "open", ("closed", "open"), (0, 1)),
        SemanticAtom("w.after", "after_state", "open", ("closed", "open"), (0, 1)),
    )
    text = _render_target("transition.response_witness.v1", transition)
    assert "was open before and open after" in text
    assert "changed" not in text
