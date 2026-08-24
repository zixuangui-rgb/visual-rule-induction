from __future__ import annotations

import copy

import pytest

from switchdoor_stage2_action.cli import _validate_evaluation_row_identities
from switchdoor_stage2_action.config import ContractError, load_config


def _dev_rows(config: dict) -> tuple[list[dict], list[dict]]:
    digest = "a" * 64
    decisions = [
        {
            "protocol_id": config["protocol_id"],
            "split": "dev",
            "sample_id": f"{recipe}:{seed}:{index}",
            "recipe": recipe,
            "seed": seed,
            "status": "MODEL_FAILURE",
            "checkpoint_sha256": digest,
            "prompt_sha256": digest,
            "implementation_identity_sha256": digest,
            "latent_manifest_sha256": digest,
        }
        for recipe in config["recipes"]
        for seed in config["training"]["seeds"]
        for index in range(config["design"]["decisions_per_root"])
    ]
    episodes = [
        {
            "protocol_id": config["protocol_id"],
            "split": "dev",
            "episode_id": f"{seed}:{condition}:{index}",
            "recipe": "qwen_full",
            "seed": seed,
            "condition": condition,
            "status": "MODEL_FAILURE",
            "checkpoint_sha256": digest,
            "prompt_sha256": digest,
            "implementation_identity_sha256": digest,
            "online_encoder_identity_sha256": digest,
        }
        for seed in config["training"]["seeds"]
        for condition in config["design"]["episode_panel"]["conditions"]
        for index in range(config["design"]["episode_panel"]["scenarios_per_root"])
    ]
    return decisions, episodes


def test_formal_score_requires_explicit_rows_for_every_registered_cell() -> None:
    config = copy.deepcopy(load_config())
    config["design"]["splits"]["dev"]["roots"] = 1
    decisions, episodes = _dev_rows(config)
    identity = _validate_evaluation_row_identities(
        decisions,
        episodes,
        split="dev",
        checkpoint_registry=None,
        confirmation_exposure_receipt=None,
        decision_labels_path="unused",
        episode_labels_path="unused",
        config=config,
        config_path="unused",
    )
    assert identity["checkpoint_cells_observed"] == 21

    with pytest.raises(ContractError, match="decision result grid"):
        _validate_evaluation_row_identities(
            decisions[:-1],
            episodes,
            split="dev",
            checkpoint_registry=None,
            confirmation_exposure_receipt=None,
            decision_labels_path="unused",
            episode_labels_path="unused",
            config=config,
            config_path="unused",
        )
