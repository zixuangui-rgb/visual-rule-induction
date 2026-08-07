from __future__ import annotations

import pytest

from j6_direct_latent.common import (
    ContractError,
    checkpoint_artifact_sha256,
    sha256_file,
    write_json,
)
from j6_direct_latent.config import load_config
from j6_direct_latent.selection import (
    select_development_checkpoint,
    summarize_confirmation,
    validate_frozen_selection,
)


def _report(tmp_path, *, recipe: str, epoch: int, edge: float, full: float):
    config = load_config()
    checkpoint = tmp_path / f"{recipe}_{epoch}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "projector.pt").write_bytes(f"{recipe}:{epoch}".encode())
    write_json(
        checkpoint / "training_meta.json",
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "stage": "stage_b",
            "recipe": recipe,
            "splits": ["train"],
            "epochs": epoch,
            "trajectory_horizon_epochs": config["training"]["stage_b_rule_sft"][
                "trajectory_horizon_epochs"
            ],
            "trajectory_run_id": f"{recipe}-shared-development-trajectory",
            "seed": config["training"]["selection_seed"],
            "training_examples": config["data"]["rule_sft_episode_counts"]["train"],
            "global_effective_batch": config["training"]["stage_b_rule_sft"][
                "global_effective_batch"
            ],
            "initialized_from_projector_sha256": "a" * 64,
            "input_artifact_identity": "b" * 64,
        },
    )
    if recipe == "projector_plus_lora":
        (checkpoint / "lora").mkdir()
        (checkpoint / "lora" / "adapter_model.safetensors").write_bytes(
            f"lora:{epoch}".encode()
        )
    path = tmp_path / f"report_{recipe}_{epoch}.json"
    write_json(
        path,
        {
            "protocol_id": config["protocol_id"],
            "split": "dev",
            "condition": "full_history",
            "recipe": recipe,
            "checkpoint_dir": str(checkpoint),
            "checkpoint_projector_sha256": sha256_file(checkpoint / "projector.pt"),
            "checkpoint_artifact_sha256": checkpoint_artifact_sha256(checkpoint),
            "training_seed": config["training"]["selection_seed"],
            "training_epoch": epoch,
            "training_splits": ["train"],
            "input_artifact_identity": "b" * 64,
            "roots": config["data"]["rule_sft_root_counts"]["dev"],
            "samples": config["data"]["rule_sft_episode_counts"]["dev"],
            "root_values": {
                f"r{index:02d}": {
                    "edge_exact": edge,
                    "full_rule_exact": full,
                }
                for index in range(config["data"]["rule_sft_root_counts"]["dev"])
            },
            "root_macro_single_factor_edge_exact": edge,
            "root_macro_full_rule_exact": full,
        },
    )
    return path


def test_registered_selection_ties_prefer_smaller_recipe_then_earlier_epoch(tmp_path) -> None:
    reports = [
        _report(tmp_path, recipe=recipe, epoch=epoch, edge=0.8, full=0.9)
        for recipe in ("projector_only", "projector_plus_lora")
        for epoch in (1, 3, 5)
    ]
    selection = select_development_checkpoint(reports)
    assert selection["selected"]["recipe"] == "projector_only"
    assert selection["selected"]["epoch"] == 1
    assert selection["confirmation_read"] is False
    assert selection["performance_gate"] is None


def test_confirmation_report_cannot_enter_selection(tmp_path) -> None:
    paths = [
        _report(tmp_path, recipe=recipe, epoch=epoch, edge=0.8, full=0.9)
        for recipe in ("projector_only", "projector_plus_lora")
        for epoch in (1, 3, 5)
    ]
    path = paths[0]
    payload = __import__("json").loads(path.read_text(encoding="utf-8"))
    payload["split"] = "confirmation"
    write_json(path, payload)
    with pytest.raises(ContractError):
        select_development_checkpoint(paths)


def test_selection_recomputes_registered_metrics_from_roots(tmp_path) -> None:
    paths = [
        _report(tmp_path, recipe=recipe, epoch=epoch, edge=0.8, full=0.9)
        for recipe in ("projector_only", "projector_plus_lora")
        for epoch in (1, 3, 5)
    ]
    payload = __import__("json").loads(paths[0].read_text(encoding="utf-8"))
    payload["root_macro_single_factor_edge_exact"] = 1.0
    write_json(paths[0], payload)
    with pytest.raises(ContractError, match="aggregate"):
        select_development_checkpoint(paths)


def test_frozen_selection_rejects_a_manually_reordered_winner(tmp_path) -> None:
    config = load_config()
    paths = [
        _report(tmp_path, recipe=recipe, epoch=epoch, edge=0.8, full=0.9)
        for recipe in ("projector_only", "projector_plus_lora")
        for epoch in (1, 3, 5)
    ]
    selection = select_development_checkpoint(paths)
    selection["ranked_candidates"][0], selection["ranked_candidates"][1] = (
        selection["ranked_candidates"][1],
        selection["ranked_candidates"][0],
    )
    selection["selected"] = selection["ranked_candidates"][0]
    with pytest.raises(ContractError, match="ranking"):
        validate_frozen_selection(selection, config)


def test_confirmation_summary_keeps_three_seeds_clustered_within_root(tmp_path) -> None:
    config = load_config()
    selection_path = tmp_path / "selection.json"
    selected = {
        "recipe": "projector_only",
        "epoch": 1,
        "root_macro_single_factor_edge_exact": 1.0,
        "root_macro_full_rule_exact": 1.0,
    }
    ranked = [
        selected,
        *[
            {
                "recipe": recipe,
                "epoch": epoch,
                "root_macro_single_factor_edge_exact": 0.5,
                "root_macro_full_rule_exact": 0.5,
            }
            for recipe in ("projector_only", "projector_plus_lora")
            for epoch in (1, 3, 5)
            if (recipe, epoch) != ("projector_only", 1)
        ],
    ]
    write_json(
        selection_path,
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "selection_split": "dev",
            "selection_condition": "full_history",
            "registered_rule": config["training"]["selection_rule"],
            "selected": selected,
            "ranked_candidates": ranked,
            "input_artifact_identity": "b" * 64,
            "confirmation_read": False,
            "performance_gate": None,
        },
    )
    values = {
        "full_history": 1.0,
        "history_masked": 0.0,
        "middle_frame_only": 0.25,
        "final_frame_only": 0.5,
        "cross_episode_swap": 0.0,
    }
    paths = []
    for seed in config["training"]["final_training"]["training_seeds"]:
        for condition, value in values.items():
            path = tmp_path / f"{seed}_{condition}.json"
            write_json(
                path,
                {
                    "protocol_id": config["protocol_id"],
                    "split": "confirmation",
                    "condition": condition,
                    "recipe": "projector_only",
                    "training_seed": seed,
                    "training_epoch": 1,
                    "training_splits": ["train", "dev"],
                    "checkpoint_dir": str(tmp_path / f"checkpoint_{seed}"),
                    "checkpoint_projector_sha256": f"{seed:064x}"[-64:],
                    "checkpoint_artifact_sha256": f"{seed + 1:064x}"[-64:],
                    "input_artifact_identity": "b" * 64,
                    "roots": config["data"]["rule_sft_root_counts"][
                        "confirmation"
                    ],
                    "samples": config["data"]["rule_sft_episode_counts"][
                        "confirmation"
                    ],
                    "root_macro_single_factor_edge_exact": value,
                    "root_macro_full_rule_exact": value,
                    "root_values": {
                        f"r{index:03d}": {
                            "edge_exact": value,
                            "full_rule_exact": value,
                        }
                        for index in range(
                            config["data"]["rule_sft_root_counts"]["confirmation"]
                        )
                    },
                },
            )
            paths.append(path)
    summary = summarize_confirmation(paths, selection_path=selection_path)
    assert summary["headline"]["edge_exact"]["estimate"] == pytest.approx(1.0)
    assert summary["registered_history_contrasts"][
        "full_history_minus_history_masked_edge_exact"
    ]["estimate"] == pytest.approx(1.0)
    assert len(summary["per_seed"]) == 3
