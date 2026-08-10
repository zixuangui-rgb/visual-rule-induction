from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from switchdoor_j6_method_core import (
    ContractError,
    aggregate_seed_reports,
    canonical_rule_target,
    load_rule_examples,
    score_rule_predictions,
)
from switchdoor_j6_method_core import registry as registry_module
from switchdoor_j6_method_core import scoring as scoring_module
from switchdoor_j6_method_core.contract import EXPECTED_RECIPE_IDS
from switchdoor_j6_method_core.io import sha256_file, write_json, write_jsonl
from switchdoor_j6_method_core.scoring import (
    aggregate_suite_confirmation,
    paired_stratum_bootstrap_differences,
)


def _tiny_j62_artifact(root: Path, latent: Path, config: dict) -> None:
    (root / "public").mkdir(parents=True)
    (root / "private").mkdir()
    (root / "encoder_only").mkdir()
    latent.mkdir()
    frame_ids = [f"frame-{index}" for index in range(8)]
    feature_hashes = {}
    for frame_id in frame_ids:
        path = latent / f"{frame_id}.npy"
        np.save(path, np.zeros((49, 768), dtype=np.float16), allow_pickle=False)
        feature_hashes[frame_id] = sha256_file(path)
    write_json(latent / "FEATURE_CONTRACT.json", config["encoder"]["feature_contract"])
    write_json(
        latent / "FEATURE_INDEX.json",
        {
            "schema_version": 1,
            "feature_shape": [49, 768],
            "dtype": "float16",
            "frame_feature_sha256": feature_hashes,
        },
    )
    actions = ["MOVE_UP"] * 7
    public = []
    private = []
    for rule_id in ("C0", "C1", "C2", "C3"):
        sample = f"sample-{rule_id}"
        public.append(
            {
                "schema_version": "switchdoor-j62-public-latent-history-v1",
                "sample_id": sample,
                "history": {"frame_ids": frame_ids, "actions": actions},
            }
        )
        private.append(
            {
                "schema_version": "switchdoor-j62-private-rule-label-v1",
                "sample_id": sample,
                "root_id": "root-one",
                "stratum": "iid",
                "gold_rule_id": rule_id,
                "frame_ids": frame_ids,
                "target": config["output_contract"]["rule_configs"][rule_id],
                "target_text": canonical_rule_target(rule_id),
            }
        )
    files = {
        "public/train.jsonl": public,
        "private/labels_train.jsonl": private,
        "encoder_only/frames.jsonl": [{"frame_id": value} for value in frame_ids],
    }
    receipt_files = {}
    for name, rows in files.items():
        path = root / name
        write_jsonl(path, rows)
        receipt_files[name] = {"rows": len(rows), "sha256": sha256_file(path)}
    write_json(
        root / "data_receipt.json",
        {
            "schema_version": 1,
            "protocol_id": "switchdoor-j6-2-factor-balanced-no-anchor-v1",
            "data_contract_sha256": config["data"]["source_data_contract_sha256"],
            "formal": False,
            "performance_gate": None,
            "files": receipt_files,
            "audit": {
                "public_private_join_pass": True,
                "root_orbit_png_isolation_pass": True,
                "symbolic_replay_and_task_state_pass": True,
            },
        },
    )


def test_j62_adapter_checks_complete_feature_contract_and_exact_npy_coverage(
    tmp_path: Path, suite_config: dict
) -> None:
    data = tmp_path / "data"
    latent = tmp_path / "latent"
    _tiny_j62_artifact(data, latent, suite_config)
    examples = load_rule_examples(data, latent, "train", suite_config, formal=False)
    assert len(examples) == 4
    payload = examples[0].model_payload()
    assert set(payload) == {"frames", "actions", "frame_indices", "incoming_actions"}
    assert "sample-C0" not in repr(payload)
    np.save(latent / "extra.npy", np.zeros((49, 768), dtype=np.float16))
    with pytest.raises(ContractError, match="unindexed"):
        load_rule_examples(data, latent, "train", suite_config, formal=False)


def _perfect_rows() -> list[dict]:
    rows = []
    for rule_id in ("C0", "C1", "C2", "C3"):
        fields = {
            candidate: {
                "switch_mapping": float(candidate == rule_id),
                "door_response": float(candidate == rule_id),
            }
            for candidate in ("C0", "C1", "C2", "C3")
        }
        scores = {
            candidate: 0.5 * value["switch_mapping"] + 0.5 * value["door_response"]
            for candidate, value in fields.items()
        }
        rows.append(
            {
                "sample_id": f"s-{rule_id}",
                "root_id": "root",
                "stratum": "iid",
                "gold_rule_id": rule_id,
                "predicted_rule_id": rule_id,
                "candidate_field_scores": fields,
                "candidate_scores": scores,
            }
        )
    return rows


def test_formal_scoring_recomputes_candidate_argmax_and_keeps_fixed_quartet() -> None:
    rows = _perfect_rows()
    report = score_rule_predictions(rows)
    assert report["root_macro_full_rule_exact"] == 1.0
    rows[0]["predicted_rule_id"] = "C1"
    with pytest.raises(ContractError, match="argmax"):
        score_rule_predictions(rows)


def test_seed_aggregation_requires_exact_registered_three() -> None:
    base = score_rule_predictions(_perfect_rows())
    reports = [
        {**base, "training_seed": seed} for seed in (2026081601, 2026081602, 2026081603)
    ]
    aggregate = aggregate_seed_reports(
        reports, bootstrap_resamples=100, bootstrap_seed=7
    )
    assert aggregate["root_macro_full_rule_exact"] == 1.0
    assert aggregate["mapping_exact"] == 1.0
    assert aggregate["door_response_exact"] == 1.0
    assert aggregate["by_stratum"]["iid"]["root_macro_full_rule_exact"] == 1.0
    with pytest.raises(ContractError, match="three registered"):
        aggregate_seed_reports(reports[:2], bootstrap_resamples=10, bootstrap_seed=7)


def test_stratified_exploratory_effect_keeps_every_registered_root_group() -> None:
    left = {
        "root_values": {
            "iid-root": {"edge_exact": 1.0},
            "ood-root": {"edge_exact": 0.5},
        },
        "root_strata": {"iid-root": "iid", "ood-root": "layout_ood"},
    }
    right = {
        "root_values": {
            "iid-root": {"edge_exact": 0.5},
            "ood-root": {"edge_exact": 0.0},
        },
        "root_strata": {"iid-root": "iid", "ood-root": "layout_ood"},
    }
    result = paired_stratum_bootstrap_differences(
        left,
        right,
        strata=("iid", "layout_ood"),
        resamples=20,
        seed=3,
    )
    assert set(result) == {"iid", "layout_ood"}
    assert result["iid"]["difference"] == 0.5
    assert result["layout_ood"]["difference"] == 0.5


def test_suite_report_labels_stratum_comparisons_exploratory(
    monkeypatch: pytest.MonkeyPatch, suite_config: dict
) -> None:
    roots_by_stratum = {
        stratum: [f"{stratum}-root"]
        for stratum in suite_config["data"]["confirmation_strata"]
    }
    root_strata = {
        root: stratum for stratum, roots in roots_by_stratum.items() for root in roots
    }
    root_values = {root: {"edge_exact": 0.5} for root in root_strata}
    checkpoint_registry = {"registry_sha256": "a" * 64}
    confirmation_registry = {
        "registry_sha256": "b" * 64,
        "root_ids_by_stratum": roots_by_stratum,
        "panel_status": "post_unblinding_holdout",
        "labels_sealed": False,
        "independent_confirmation_claim_allowed": False,
        "claim_scope": "post_unblinding_holdout_only",
    }
    authorization = {
        "authorization_sha256": "c" * 64,
        "checkpoint_registry_sha256": checkpoint_registry["registry_sha256"],
        "confirmation_registry_sha256": confirmation_registry["registry_sha256"],
        "panel_status": confirmation_registry["panel_status"],
        "labels_sealed": confirmation_registry["labels_sealed"],
        "independent_confirmation_claim_allowed": confirmation_registry[
            "independent_confirmation_claim_allowed"
        ],
        "claim_scope": confirmation_registry["claim_scope"],
    }
    monkeypatch.setattr(
        registry_module,
        "validate_checkpoint_registry",
        lambda registry, config: checkpoint_registry,
    )
    monkeypatch.setattr(
        registry_module,
        "validate_confirmation_registry",
        lambda registry, config: confirmation_registry,
    )
    monkeypatch.setattr(
        registry_module,
        "validate_confirmation_authorization",
        lambda value, config: authorization,
    )
    monkeypatch.setattr(
        scoring_module,
        "aggregate_registered_seed_reports",
        lambda reports, **kwargs: {
            "root_values": root_values,
            "root_strata": root_strata,
        },
    )
    monkeypatch.setattr(
        scoring_module,
        "paired_root_bootstrap_difference",
        lambda *args, **kwargs: {
            "difference": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
        },
    )
    exploratory = {
        stratum: {"difference": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
        for stratum in roots_by_stratum
    }
    monkeypatch.setattr(
        scoring_module,
        "paired_stratum_bootstrap_differences",
        lambda *args, **kwargs: exploratory,
    )
    reports = {
        recipe: [
            {
                "checkpoint_registry_sha256": checkpoint_registry["registry_sha256"],
                "confirmation_registry_sha256": confirmation_registry[
                    "registry_sha256"
                ],
                "confirmation_authorization_sha256": authorization[
                    "authorization_sha256"
                ],
                "panel_status": confirmation_registry["panel_status"],
                "labels_sealed": confirmation_registry["labels_sealed"],
                "independent_confirmation_claim_allowed": confirmation_registry[
                    "independent_confirmation_claim_allowed"
                ],
                "claim_scope": confirmation_registry["claim_scope"],
                "root_values": root_values,
            }
        ]
        for recipe in reversed(EXPECTED_RECIPE_IDS)
    }
    result = aggregate_suite_confirmation(
        reports,
        config=suite_config,
        checkpoint_registry=checkpoint_registry,
        confirmation_registry=confirmation_registry,
        confirmation_authorization=authorization,
    )
    assert result["exploratory_comparisons_by_stratum"]
    assert "primary_comparisons_by_stratum" not in result
    assert result["stratum_comparison_policy"].startswith("exploratory diagnostics")
    assert tuple(result["recipe_aggregates"]) == EXPECTED_RECIPE_IDS
    assert result["panel_status"] == "post_unblinding_holdout"
    assert result["independent_confirmation_claim_allowed"] is False


def test_common_plugin_builds_real_global16_projector(suite_config: dict) -> None:
    torch = pytest.importorskip("torch")
    from switchdoor_j6_method_core.common_plugin import CommonGlobal16Plugin

    model = CommonGlobal16Plugin.build_projector(
        llm_hidden_size=32, suite_config=suite_config
    )
    frames = torch.zeros(2, 49, 768)
    conditioned, base = model(
        frames,
        frame_indices=(0, 1),
        incoming_actions=("START", "INTERACT"),
        return_base=True,
    )
    assert conditioned.shape == (2, 16, 32)
    assert base.shape == (2, 16, 32)
