from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from switchdoor_stage2_action import PROTOCOL_ID
from switchdoor_stage2_action.cli import main
from switchdoor_stage2_action.config import (
    ContractError,
    load_config,
    sha256_file,
    sha256_value,
    write_json,
)
from switchdoor_stage2_action.identity import implementation_identity_sha256
from switchdoor_stage2_action.registry import (
    checkpoint_grid_scientific_sha256,
    registry_scientific_sha256,
)
from switchdoor_stage2_action.report import (
    _contrast_from_source,
    _redact_runtime_environment,
    _validate_model_bindings,
    build_canonical_result,
    render_report,
)
from switchdoor_stage2_action.training import trainable_state_schema

_SHA = "a" * 64


def test_runtime_environment_credentials_are_redacted() -> None:
    secret = "SECRET_SENTINEL"
    redacted = _redact_runtime_environment(
        {
            "language_model": {
                "load_kwargs": {
                    "token": secret,
                    "proxies": {"https": f"https://user:{secret}@proxy"},
                    "access_token": secret,
                    "client_secret": secret,
                    "private_key": secret,
                    "cache_dir": "/server/cache",
                }
            },
            "password": secret,
        }
    )
    assert secret not in json.dumps(redacted, sort_keys=True)
    assert redacted["language_model"]["load_kwargs"]["token"] == "[REDACTED]"
    assert redacted["language_model"]["load_kwargs"]["cache_dir"] == "/server/cache"


def _receipt(path: Path) -> dict[str, object]:
    return {"path": str(path), "sha256": sha256_file(path)}


def _validity(config: dict, evidence: Path, *, fail: bool = False) -> dict:
    checks = []
    for index, check_id in enumerate(config["reporting"]["required_validity_check_ids"]):
        status = "FAIL" if fail and index == 0 else "PASS"
        checks.append(
            {
                "check_id": check_id,
                "expected": "registered contract",
                "observed": "invalid" if status == "FAIL" else "registered contract",
                "status": status,
                "evidence": _receipt(evidence),
                "consequence": "invalid contract" if status == "FAIL" else "none",
            }
        )
    denominators = []
    for split, split_config in config["design"]["splits"].items():
        roots = split_config["roots"]
        expected = {
            "roots": roots,
            "decisions": roots * config["design"]["decisions_per_root"],
            "episodes": roots * config["design"]["episode_panel"]["scenarios_per_root"],
        }
        denominators.append(
            {
                "split": split,
                "expected": expected,
                "observed": expected,
                "status": "PASS",
                "evidence": _receipt(evidence),
            }
        )
    return {
        "status": "FAIL" if fail else "PASS",
        "checks": checks,
        "split_denominators": denominators,
    }


def _runtime() -> dict:
    return {
        "launcher": "test",
        "engineering_adaptations": [{"adaptation_id": "NONE"}],
        "protocol_deviations": [{"deviation_id": "NONE"}],
        "incidents": [{"incident_id": "NONE"}],
    }


def _base_identity(config: dict) -> dict:
    return {
        "protocol_id": PROTOCOL_ID,
        "run_id": "report-contract-test",
        "source_commit": "deadbeef",
        "config_sha256": sha256_value(config),
        "protocol_sha256": sha256_file(
            Path(__file__).resolve().parents[1] / "EXPERIMENT_PROTOCOL.zh.md"
        ),
        "run_started_at_utc": "2026-08-24T00:00:00+00:00",
        "run_finished_at_utc": "2026-08-24T01:00:00+00:00",
        "generated_at_utc": "2026-08-24T01:01:00+00:00",
    }


def _artifact_rows(
    config: dict,
    artifact: Path,
    score_artifact: Path,
    *,
    registry_artifact: Path | None = None,
    latent_artifact: Path | None = None,
) -> list[dict[str, object]]:
    paths = {
        "canonical_score_payload": score_artifact,
        "checkpoint_registry": registry_artifact or artifact,
        "latent_receipt": latent_artifact or artifact,
    }
    return [
        {
            "logical_role": role,
            "present": True,
            "path": str(paths.get(role, artifact)),
            "bytes": paths.get(role, artifact).stat().st_size,
            "sha256": sha256_file(paths.get(role, artifact)),
            "producer": "pytest",
            "verification_status": "PASS",
        }
        for role in config["reporting"]["required_artifact_roles"]
    ]


def _checkpoint_rows(
    config: dict,
    artifact_root: Path | None = None,
    implementation: dict | None = None,
) -> list[dict[str, object]]:
    rows = []
    train_roots = config["design"]["splits"]["train"]["roots"]
    confirmation_roots = config["design"]["splits"]["confirmation"]["roots"]
    for recipe, recipe_config in config["recipes"].items():
        for seed in config["training"]["seeds"]:
            train_records = train_roots * (
                config["design"]["decisions_per_root"]
                - (
                    config["training"]["expected_rule_records_per_root"]["C3"]
                    if recipe == "qwen_c3_composition"
                    else 0
                )
            )
            checkpoint_path = Path(f"/server/{recipe}/{seed}/checkpoint.pt")
            training_receipt_path = Path(f"/server/{recipe}/{seed}/training_receipt.json")
            checkpoint_digest = _SHA
            training_receipt_digest = _SHA
            if artifact_root is not None:
                if implementation is None:
                    raise AssertionError("materialized checkpoint fixtures require implementation")
                cell_dir = artifact_root / recipe / str(seed)
                cell_dir.mkdir(parents=True)
                checkpoint_path = cell_dir / "checkpoint.pt"
                training_receipt_path = cell_dir / "training_receipt.json"
                model_identity = (
                    _qwen_model_identity(config, seed=seed)
                    if recipe_config["family"] == "qwen"
                    else {"family": "compact", "initialization_seed": seed, "device": "cpu"}
                )
                header = {
                    "schema_version": 1,
                    "protocol_id": PROTOCOL_ID,
                    "recipe": recipe,
                    "seed": seed,
                    "final_epoch": config["training"]["epochs"],
                    "config_sha256": sha256_value(config),
                    "model_family": recipe_config["family"],
                }
                if recipe_config["family"] == "qwen":
                    sections = {
                        "projector_state": {"fixture.weight": torch.zeros(1)},
                        "lora_state": {"fixture.lora_A.weight": torch.zeros(1)},
                    }
                    torch.save({**header, **sections}, checkpoint_path)
                else:
                    sections = {"compact_state": {"fixture.weight": torch.zeros(1)}}
                    torch.save({**header, **sections}, checkpoint_path)
                checkpoint_digest = sha256_file(checkpoint_path)
                write_json(
                    training_receipt_path,
                    {
                        **header,
                        "checkpoint_file": checkpoint_path.name,
                        "checkpoint_sha256": checkpoint_digest,
                        "training_summary": _formal_training_summary(
                            config, implementation, recipe=recipe, seed=seed
                        ),
                        "model_identity": model_identity,
                        "trainable_state_schema": trainable_state_schema(sections),
                    },
                )
                training_receipt_digest = sha256_file(training_receipt_path)
            row = {
                "recipe": recipe,
                "seed": seed,
                "family": recipe_config["family"],
                "initial_trainable_state_sha256": sha256_value({"seed": seed}),
                "train_roots": train_roots,
                "train_records": train_records,
                "final_epoch": config["training"]["epochs"],
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_digest,
                "training_receipt_path": str(training_receipt_path),
                "training_receipt_sha256": training_receipt_digest,
                "train_status": "PASS",
                "dev_status": "PASS",
                "confirmation_decisions": confirmation_roots
                * config["design"]["decisions_per_root"],
                "confirmation_episodes": (
                    confirmation_roots
                    * config["design"]["episode_panel"]["scenarios_per_root"]
                    * len(config["design"]["episode_panel"]["conditions"])
                    if recipe == "qwen_full"
                    else 0
                ),
            }
            rows.append(row)
    return rows


def _scores(config: dict, execution: dict) -> tuple[dict, dict]:
    roots = config["design"]["splits"]["confirmation"]["roots"]
    replicates = config["evaluation"]["bootstrap_replicates"]

    base_seed = config["design"]["randomization"]["bootstrap_seed"]
    offsets = config["evaluation"]["bootstrap_seed_offsets"]

    def effect(criterion_id: str) -> dict[str, object]:
        return {
            "estimate": 0.2,
            "ci95": [0.1, 0.3],
            "roots": roots,
            "replicates": replicates,
            "seed": base_seed + offsets[criterion_id],
        }

    contrast_ids = (
        "response_rule",
        "history_content",
        "visual_content",
        "correct_rule_alignment",
        "compact_headroom",
    )
    decision_rows = (
        roots * config["design"]["decisions_per_root"] * config["training"]["checkpoint_count"]
    )
    episode_rows = (
        roots
        * config["design"]["episode_panel"]["scenarios_per_root"]
        * len(config["training"]["seeds"])
        * len(config["design"]["episode_panel"]["conditions"])
    )
    root_digest = "b" * 64
    decision = {
        "protocol_id": PROTOCOL_ID,
        "split": "confirmation",
        "registered_prediction_rows": decision_rows,
        "observed_prediction_rows": decision_rows,
        "label_roots": roots,
        "label_root_ids_sha256": root_digest,
        "recipes": {recipe: {} for recipe in config["recipes"]},
        "primary": {
            "qwen_full": 0.8,
            "qwen_rule_blind": 0.6,
            "qwen_full_minus_qwen_rule_blind": effect("primary_mapping_rule_effect"),
        },
        "recipe_contrasts": [
            {"contrast_id": contrast_id, "paired_root_bootstrap": effect(contrast_id)}
            for contrast_id in contrast_ids
        ],
        "specificity_contrast": {"paired_root_bootstrap": effect("neutral_specificity")},
        "composition_challenge": {"status": "REPORTED"},
        "execution_identity": execution,
    }
    episode = {
        "protocol_id": PROTOCOL_ID,
        "split": "confirmation",
        "registered_rows": episode_rows,
        "observed_rows": episode_rows,
        "label_roots": roots,
        "label_root_ids_sha256": root_digest,
        "conditions": {
            condition: {} for condition in config["design"]["episode_panel"]["conditions"]
        },
        "paired_response_flipped_minus_correct_action_regret": effect("natural_response_rollout"),
        "trace_receipt": {
            "observed_rows": episode_rows,
            "verified_ok_rows": episode_rows,
            "invalid_trace_receipts": 0,
            "gold_environment_rule_checked_by_independent_replay": True,
        },
        "execution_identity": execution,
    }
    return decision, episode


def _qwen_model_identity(config: dict, *, seed: int | None = None) -> dict[str, object]:
    language = config["language_model"]
    projector = config["projector"]
    targets = []
    for layer in range(language["num_hidden_layers"]):
        suffixes = ["gate_proj", "up_proj", "down_proj"]
        if layer in language["full_attention_layers"]:
            suffixes.extend(("q_proj", "k_proj", "v_proj", "o_proj"))
        targets.extend(f"model.layers.{layer}.{suffix}" for suffix in suffixes)
    projector_names = ["projector.query_tokens"]
    lora_names = [f"base_model.{targets[0]}.lora_A.default.weight"]
    return {
        "registered_model_id": language["model_id"],
        "registered_revision": language["revision"],
        "initialization_seed": (config["training"]["seeds"][0] if seed is None else int(seed)),
        "scientific_state": "frozen_base_embedding_lm_head_plus_projector_rank16_language_lora",
        "runtime_source_mode": "registered_remote",
        "resolved_local_snapshot_revision": None,
        "dtype": "bfloat16",
        "llm_hidden_size": language["text_hidden_size"],
        "num_hidden_layers": language["num_hidden_layers"],
        "projector_contract": {
            field: projector[field]
            for field in (
                "latent_dim",
                "patch_count",
                "soft_tokens_per_frame",
                "attention_heads",
                "mlp_width",
                "dropout",
            )
        },
        "lora_targets": targets,
        "trainable_scope": {
            "lora_rank": config["training"]["lora"]["rank"],
            "projector_parameter_count": 1,
            "lora_parameter_count": 1,
            "projector_parameter_names": projector_names,
            "lora_parameter_names": lora_names,
            "trainable_parameter_names": projector_names + lora_names,
        },
    }


def _formal_training_summary(
    config: dict,
    implementation: dict,
    *,
    recipe: str,
    seed: int,
) -> dict[str, object]:
    train_roots = config["design"]["splits"]["train"]["roots"]
    input_records = train_roots * config["design"]["decisions_per_root"]
    rule_counts = {
        rule: per_root * train_roots
        for rule, per_root in config["training"]["expected_rule_records_per_root"].items()
    }
    records = sum(
        count
        for rule, count in rule_counts.items()
        if rule in config["recipes"][recipe]["train_rules"]
    )
    return {
        "recipe": recipe,
        "seed": seed,
        "family": config["recipes"][recipe]["family"],
        "epochs": config["training"]["epochs"],
        "records": records,
        "roots": train_roots,
        "global_batch_size": config["training"]["global_effective_batch_size"],
        "input_split": "train",
        "input_records": input_records,
        "input_roots": train_roots,
        "input_rule_class_counts": rule_counts,
        "performance_gate": None,
        "optimizer_steps": config["training"]["epochs"]
        * math.ceil(records / config["training"]["global_effective_batch_size"]),
        "schedule_sha256": "6" * 64,
        "initial_trainable_state_sha256": sha256_value({"seed": seed}),
        "training_records_sha256": "5" * 64,
        "training_latent_manifest_sha256": "4" * 64,
        "training_implementation_identity_sha256": implementation["aggregate_sha256"],
        "prompt_sha256": implementation["prompt"]["sha256"],
        "training_records_path": "/server/data/train.jsonl",
        "prompt_path": implementation["prompt"]["path"],
        "micro_batch_size": 1,
        "final_epoch_mean_loss": 0.1,
    }


def _write_freeze_receipts(
    tmp_path: Path,
    config: dict,
    implementation: dict,
    checkpoint_rows: list[dict[str, object]],
    *,
    encoder_identity_sha256: str,
) -> dict[str, object]:
    grid: dict[str, dict[str, dict[str, object]]] = {recipe: {} for recipe in config["recipes"]}
    for row in checkpoint_rows:
        recipe = str(row["recipe"])
        seed = str(row["seed"])
        grid[recipe][seed] = {
            key: row[key]
            for key in (
                "recipe",
                "seed",
                "family",
                "final_epoch",
                "checkpoint_path",
                "checkpoint_sha256",
                "training_receipt_path",
                "training_receipt_sha256",
                "initial_trainable_state_sha256",
            )
        }
        grid[recipe][seed].update(
            {
                "training_records_sha256": "5" * 64,
                "training_latent_manifest_sha256": "4" * 64,
                "training_implementation_identity_sha256": implementation["aggregate_sha256"],
            }
        )

    dev_roots = config["design"]["splits"]["dev"]["roots"]
    dev_completion = {
        "status": "PASS",
        "decision_rows": dev_roots
        * config["design"]["decisions_per_root"]
        * config["training"]["checkpoint_count"],
        "episode_rows": dev_roots
        * config["design"]["episode_panel"]["scenarios_per_root"]
        * len(config["design"]["episode_panel"]["conditions"])
        * len(config["training"]["seeds"]),
        "prompt_sha256": implementation["prompt"]["sha256"],
        "implementation_identity_sha256": implementation["aggregate_sha256"],
        "decision_latent_manifest_sha256": "4" * 64,
        "episode_online_encoder_identity_sha256": encoder_identity_sha256,
        "decision_labels": {
            "path": "/server/data/dev-decisions.jsonl",
            "sha256": "7" * 64,
            "rows": dev_roots * config["design"]["decisions_per_root"],
            "roots": dev_roots,
        },
        "episode_labels": {
            "path": "/server/data/dev-episodes.jsonl",
            "sha256": "8" * 64,
            "rows": dev_roots * config["design"]["episode_panel"]["scenarios_per_root"],
            "roots": dev_roots,
        },
        "decision_files": [{"path": "/server/dev/decisions.jsonl", "sha256": "9" * 64}],
        "episode_files": [{"path": "/server/dev/episodes.jsonl", "sha256": "a" * 64}],
    }
    frozen_at = "2026-08-24T00:20:00+00:00"
    opened_at = "2026-08-24T00:30:00+00:00"
    registry: dict[str, object] = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": sha256_value(config),
        "source_commit": "deadbeef",
        "implementation_identity": implementation,
        "dev_completion": dev_completion,
        "frozen_at_utc": frozen_at,
        "confirmation_opened_at_utc": None,
        "confirmation_data_sha256": None,
        "checkpoints": grid,
    }
    registry["checkpoint_grid_sha256"] = checkpoint_grid_scientific_sha256(grid)
    registry["registry_scientific_sha256"] = registry_scientific_sha256(registry)
    pre_open = {
        "registry_scientific_sha256": registry["registry_scientific_sha256"],
        "frozen_at_utc": frozen_at,
        "checkpoint_grid_sha256": registry["checkpoint_grid_sha256"],
    }
    data_dir = tmp_path / "data"
    confirmation_paths = {
        "labels": data_dir / "decisions" / "confirmation.jsonl",
        "frames": data_dir / "frames" / "confirmation.jsonl",
        "roots": data_dir / "roots" / "confirmation.jsonl",
        "episodes": data_dir / "episodes" / "confirmation.jsonl",
    }
    for role, path in confirmation_paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'{{"role":"{role}"}}\n', encoding="utf-8")

    def file_summary(path: Path) -> dict[str, object]:
        return {
            "relative_path": path.relative_to(data_dir).as_posix(),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    confirmation_files = {role: file_summary(path) for role, path in confirmation_paths.items()}
    claim = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": sha256_value(config),
        "opened_at_utc": opened_at,
        "pre_open_registry": pre_open,
    }
    claim["claim_sha256"] = sha256_value(claim)
    claim_path = data_dir / "receipts" / "confirmation_exposure_claim.json"
    write_json(claim_path, claim)
    materialize_receipt = {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": sha256_value(config),
        "formal": True,
        "requested_splits": ["confirmation"],
        "generation_limits": {
            split: int(spec["roots"]) for split, spec in config["design"]["splits"].items()
        },
        "dataset_audit": {},
        "splits": [
            {
                "split": "confirmation",
                "roots": config["design"]["splits"]["confirmation"]["roots"],
                "decisions": config["design"]["splits"]["confirmation"]["roots"]
                * config["design"]["decisions_per_root"],
                "episodes": config["design"]["splits"]["confirmation"]["roots"]
                * config["design"]["episode_panel"]["scenarios_per_root"],
                "unique_frames": 1,
                "files": {
                    "decisions": {
                        "path": str(confirmation_paths["labels"]),
                        "sha256": confirmation_files["labels"]["sha256"],
                    },
                    "frames": {
                        "path": str(confirmation_paths["frames"]),
                        "sha256": confirmation_files["frames"]["sha256"],
                    },
                    "roots": {
                        "path": str(confirmation_paths["roots"]),
                        "sha256": confirmation_files["roots"]["sha256"],
                    },
                    "episodes": {
                        "path": str(confirmation_paths["episodes"]),
                        "sha256": confirmation_files["episodes"]["sha256"],
                    },
                },
            }
        ],
    }
    materialize_receipt["receipt_sha256"] = sha256_value(materialize_receipt)
    materialize_receipt_path = data_dir / "receipts" / "materialize_confirmation.json"
    write_json(materialize_receipt_path, materialize_receipt)
    exposure_unsigned = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": sha256_value(config),
        "opened_at_utc": opened_at,
        "pre_open_registry": pre_open,
        "confirmation_files": confirmation_files,
        "exposure_claim": {
            **file_summary(claim_path),
            "claim_sha256": claim["claim_sha256"],
        },
        "materialize_receipt": {
            **file_summary(materialize_receipt_path),
            "receipt_sha256": materialize_receipt["receipt_sha256"],
        },
    }
    exposure = {
        **exposure_unsigned,
        "exposure_sha256": sha256_value(exposure_unsigned),
    }
    registry["confirmation_opened_at_utc"] = opened_at
    registry["confirmation_data_sha256"] = exposure["exposure_sha256"]
    registry_path = tmp_path / "registry.json"
    exposure_path = data_dir / "receipts" / "confirmation_exposure.json"
    write_json(registry_path, registry)
    write_json(exposure_path, exposure)
    return {
        "status": "PASS",
        "checkpoint_registry_receipt": _receipt(registry_path),
        "registry_scientific_sha256": registry["registry_scientific_sha256"],
        "checkpoint_grid_sha256": registry["checkpoint_grid_sha256"],
        "frozen_at_utc": frozen_at,
        "confirmation_exposure_receipt": _receipt(exposure_path),
        "confirmation_opened_at_utc": opened_at,
        "confirmation_data_sha256": exposure["exposure_sha256"],
    }


def test_complete_and_early_invalid_report_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "switchdoor_stage2_action.registry._validate_qwen_checkpoint_state",
        lambda **_: None,
    )
    monkeypatch.setattr(
        "switchdoor_stage2_action.materialize.audit_materialized_data",
        lambda *args, **kwargs: {"status": "PASS", "splits": {"confirmation": {}}},
    )
    config = load_config()
    evidence = tmp_path / "evidence.json"
    evidence.write_text("{}", encoding="utf-8")
    prompt_path = tmp_path / "prompt.txt"
    implementation_path = tmp_path / "report.py"
    prompt_path.write_text("registered prompt", encoding="utf-8")
    implementation_path.write_text("# registered implementation\n", encoding="utf-8")
    implementation_payload = {
        "prompt": _receipt(prompt_path),
        "implementation_files": [_receipt(implementation_path)],
    }
    implementation = {
        **implementation_payload,
        "aggregate_sha256": implementation_identity_sha256(
            implementation_payload["prompt"]["sha256"],
            (row["sha256"] for row in implementation_payload["implementation_files"]),
        ),
    }
    encoder_identity = dict(config["encoder"])
    encoder_identity_sha = sha256_value(encoder_identity)
    latent_cache_receipt_path = tmp_path / "latent_cache_receipt.json"
    write_json(
        latent_cache_receipt_path,
        {
            "protocol_id": PROTOCOL_ID,
            "config_sha256": sha256_value(config),
            "encoder_identity": encoder_identity,
            "encoder_checkpoint_receipt": {
                "path": "/server/vjepa-checkpoint.pt",
                "sha256": config["encoder"]["checkpoint_sha256"],
            },
            "manifest_sha256": "c" * 64,
        },
    )
    model_identity = _qwen_model_identity(config)
    checkpoint_rows = _checkpoint_rows(
        config,
        tmp_path / "checkpoints",
        implementation,
    )
    reference_seed = config["training"]["seeds"][0]
    reference_row = next(
        row
        for row in checkpoint_rows
        if row["recipe"] == "qwen_full" and row["seed"] == reference_seed
    )
    model_receipt_path = Path(str(reference_row["training_receipt_path"]))
    freeze = _write_freeze_receipts(
        tmp_path,
        config,
        implementation,
        checkpoint_rows,
        encoder_identity_sha256=encoder_identity_sha,
    )
    execution = {
        "prompt_sha256": implementation["prompt"]["sha256"],
        "implementation_identity_sha256": implementation["aggregate_sha256"],
        "decision_latent_manifest_sha256": "c" * 64,
        "episode_online_encoder_identity_sha256": encoder_identity_sha,
        "checkpoint_cells_observed": config["training"]["checkpoint_count"],
        "checkpoint_registry_sha256": freeze["checkpoint_registry_receipt"]["sha256"],
        "registry_scientific_sha256": freeze["registry_scientific_sha256"],
        "checkpoint_grid_sha256": freeze["checkpoint_grid_sha256"],
        "confirmation_opened_at_utc": freeze["confirmation_opened_at_utc"],
        "confirmation_data_sha256": freeze["confirmation_data_sha256"],
        "confirmation_exposure_receipt_sha256": freeze["confirmation_exposure_receipt"]["sha256"],
    }
    decision, episode = _scores(config, execution)
    score_sources = tmp_path / "score_sources"
    score_sources.mkdir()
    decision_labels_path = score_sources / "decision_labels.jsonl"
    decision_rows_path = score_sources / "decision_rows.jsonl"
    episode_labels_path = score_sources / "episode_labels.jsonl"
    episode_rows_path = score_sources / "episode_rows.jsonl"
    for path in (
        decision_labels_path,
        decision_rows_path,
        episode_labels_path,
        episode_rows_path,
    ):
        path.write_text("{}\n", encoding="utf-8")
    decision["source_receipts"] = {
        "labels": _receipt(decision_labels_path),
        "rows": [_receipt(decision_rows_path)],
    }
    episode["source_receipts"] = {
        "labels": _receipt(episode_labels_path),
        "rows": [_receipt(episode_rows_path)],
    }
    reproduced_decision = {
        key: value
        for key, value in decision.items()
        if key not in {"execution_identity", "source_receipts"}
    }
    reproduced_episode = {
        key: value
        for key, value in episode.items()
        if key not in {"execution_identity", "source_receipts"}
    }
    monkeypatch.setattr(
        "switchdoor_stage2_action.scoring.score_decisions",
        lambda *args, **kwargs: copy.deepcopy(reproduced_decision),
    )
    monkeypatch.setattr(
        "switchdoor_stage2_action.scoring.score_episodes",
        lambda *args, **kwargs: copy.deepcopy(reproduced_episode),
    )
    monkeypatch.setattr(
        "switchdoor_stage2_action.cli._validate_evaluation_row_identities",
        lambda *args, **kwargs: copy.deepcopy(execution),
    )
    score_path = tmp_path / "score.json"
    write_json(score_path, {"decision_score": decision, "episode_score": episode})
    language_expected = {
        key: config["language_model"][key]
        for key in (
            "model_id",
            "revision",
            "text_hidden_size",
            "num_hidden_layers",
            "base_weights_frozen",
            "token_embeddings_frozen",
            "lm_head_frozen",
            "thinking",
        )
    }
    frozen_expected = {
        "base_weights_frozen": True,
        "token_embeddings_frozen": True,
        "lm_head_frozen": True,
        "projector_trainable": True,
        "language_lora_trainable": True,
        "lora_rank": config["training"]["lora"]["rank"],
        "paired_qwen_initialization_verified": True,
    }
    identity = {
        **_base_identity(config),
        "implementation_identity": implementation,
        "model_bindings": {
            "encoder": {
                "status": "PASS",
                "expected": dict(config["encoder"]),
                "observed": encoder_identity,
                "observed_sha256": encoder_identity_sha,
                "decision_latent_cache_receipt": _receipt(latent_cache_receipt_path),
            },
            "language_model": {
                "status": "PASS",
                "expected": language_expected,
                "observed": model_identity,
                "reference_recipe": "qwen_full",
                "reference_seed": config["training"]["seeds"][0],
                "model_identity_receipt": _receipt(model_receipt_path),
            },
            "frozen_parameter_audit": {
                "status": "PASS",
                "expected": frozen_expected,
                "observed": frozen_expected,
            },
        },
        "freeze_and_freshness": freeze,
    }

    def complete_artifacts(score_artifact: Path) -> list[dict[str, object]]:
        return _artifact_rows(
            config,
            evidence,
            score_artifact,
            registry_artifact=Path(str(freeze["checkpoint_registry_receipt"]["path"])),
            latent_artifact=latent_cache_receipt_path,
        )

    complete = build_canonical_result(
        config=config,
        identity=identity,
        runtime=_runtime(),
        validity=_validity(config, evidence),
        checkpoint_completion=checkpoint_rows,
        decision_score=decision,
        episode_score=episode,
        score_receipt=_receipt(score_path),
        artifacts=complete_artifacts(score_path),
        operator_conclusion="Operator interpretation only.",
        operator_next_step="Operator next step only.",
    )
    assert complete["adjudication"]["final_result_state"] == "QUALIFIED_STAGE2_DIRECT_RULE_ACTION"
    assert complete["claim_boundary"]["supported"] == [config["scope"]["highest_claim"]]
    complete_markdown = render_report(complete)
    assert complete_markdown.count("```canonical_result_json") == 1
    assert "## 4. Primary" in complete_markdown
    for contrast_id in (
        "response_rule",
        "history_content",
        "visual_content",
        "correct_rule_alignment",
        "compact_headroom",
    ):
        assert f"| {contrast_id} |" in complete_markdown

    cli_inputs = {
        "identity": identity,
        "runtime": _runtime(),
        "validity": _validity(config, evidence),
        "checkpoint_completion": checkpoint_rows,
        "score": {"decision_score": decision, "episode_score": episode},
        "artifacts": complete_artifacts(score_path),
    }
    cli_paths = {}
    for name, payload in cli_inputs.items():
        path = tmp_path / f"{name}.json"
        write_json(path, payload)
        cli_paths[name] = path
    cli_report = tmp_path / "STAGE2_SERVER_REPORT.md"
    assert (
        main(
            [
                "report",
                "--identity",
                str(cli_paths["identity"]),
                "--runtime",
                str(cli_paths["runtime"]),
                "--validity",
                str(cli_paths["validity"]),
                "--checkpoint-completion",
                str(cli_paths["checkpoint_completion"]),
                "--score",
                str(cli_paths["score"]),
                "--artifacts",
                str(cli_paths["artifacts"]),
                "--conclusion",
                "Operator interpretation only.",
                "--next-step",
                "Operator next step only.",
                "--output",
                str(cli_report),
            ]
        )
        == 0
    )
    assert cli_report.read_text(encoding="utf-8") == complete_markdown

    common = {
        "config": config,
        "identity": identity,
        "runtime": _runtime(),
        "validity": _validity(config, evidence),
        "checkpoint_completion": checkpoint_rows,
        "decision_score": decision,
        "episode_score": episode,
        "score_receipt": _receipt(score_path),
        "artifacts": complete_artifacts(score_path),
        "operator_conclusion": "Operator interpretation only.",
        "operator_next_step": "Operator next step only.",
    }

    secret = "SECRET_SENTINEL"
    secret_runtime = _runtime()
    secret_runtime["language_model"] = {
        "load_kwargs": {"access_token": secret, "http_proxy": secret}
    }
    secret_runtime["engineering_adaptations"][0]["token"] = secret
    secret_runtime["protocol_deviations"][0]["client_secret"] = secret
    secret_runtime["incidents"][0]["password"] = secret
    redacted_result = build_canonical_result(**{**common, "runtime": secret_runtime})
    assert secret not in json.dumps(redacted_result, sort_keys=True)
    assert (
        redacted_result["environment"]["language_model"]["load_kwargs"]["access_token"]
        == "[REDACTED]"
    )
    assert redacted_result["ledgers"]["engineering_adaptations"][0]["token"] == "[REDACTED]"

    monkeypatch.setattr(
        "switchdoor_stage2_action.cli._validate_evaluation_row_identities",
        lambda *args, **kwargs: {
            **copy.deepcopy(execution),
            "checkpoint_cells_observed": 0,
        },
    )
    with pytest.raises(ContractError, match="raw inputs execution identity differs"):
        build_canonical_result(**common)
    monkeypatch.setattr(
        "switchdoor_stage2_action.cli._validate_evaluation_row_identities",
        lambda *args, **kwargs: copy.deepcopy(execution),
    )

    reference_checkpoint = Path(str(reference_row["checkpoint_path"]))
    original_checkpoint_bytes = reference_checkpoint.read_bytes()
    reference_checkpoint.write_bytes(b"mutated after registry freeze")
    try:
        with pytest.raises(ContractError, match="registered checkpoint bytes differ"):
            build_canonical_result(**common)
    finally:
        reference_checkpoint.write_bytes(original_checkpoint_bytes)

    bad_model_receipt_payload = json.loads(model_receipt_path.read_text(encoding="utf-8"))
    bad_model_receipt_payload["trainable_state_schema"]["schema_sha256"] = "d" * 64
    bad_model_receipt_path = tmp_path / "bad_qwen_training_receipt.json"
    write_json(bad_model_receipt_path, bad_model_receipt_payload)
    bad_model_completion = copy.deepcopy(checkpoint_rows)
    bad_reference_row = next(
        row
        for row in bad_model_completion
        if row["recipe"] == "qwen_full" and row["seed"] == reference_seed
    )
    bad_reference_row["training_receipt_path"] = str(bad_model_receipt_path)
    bad_reference_row["training_receipt_sha256"] = sha256_file(bad_model_receipt_path)
    bad_model_bindings = copy.deepcopy(identity["model_bindings"])
    bad_model_bindings["language_model"]["model_identity_receipt"] = _receipt(
        bad_model_receipt_path
    )
    with pytest.raises(ContractError, match="state schema differs"):
        _validate_model_bindings(
            config,
            bad_model_bindings,
            execution,
            bad_model_completion,
        )
    fake_validity = copy.deepcopy(common["validity"])
    fake_validity["checks"][0]["evidence"] = {
        "path": str(tmp_path / "missing-evidence.json"),
        "sha256": _SHA,
    }
    with pytest.raises(ContractError, match="missing or its SHA-256 differs"):
        build_canonical_result(**{**common, "validity": fake_validity})

    status_only = copy.deepcopy(identity)
    status_only["model_bindings"] = {
        "encoder": {"status": "PASS"},
        "language_model": {"status": "PASS"},
        "frozen_parameter_audit": {"status": "PASS"},
    }
    with pytest.raises(ContractError, match="encoder binding"):
        build_canonical_result(**{**common, "identity": status_only})

    missing_implementation = copy.deepcopy(identity)
    missing_implementation["implementation_identity"]["implementation_files"][0]["path"] = str(
        tmp_path / "missing-report.py"
    )
    with pytest.raises(ContractError, match="missing or its SHA-256 differs"):
        build_canonical_result(**{**common, "identity": missing_implementation})

    drifted_registry = copy.deepcopy(identity)
    drifted_registry["freeze_and_freshness"]["checkpoint_registry_receipt"]["sha256"] = _SHA
    with pytest.raises(ContractError, match="missing or its SHA-256 differs"):
        build_canonical_result(**{**common, "identity": drifted_registry})

    wrong_artifacts = complete_artifacts(score_path)
    canonical_row = next(
        row for row in wrong_artifacts if row["logical_role"] == "canonical_score_payload"
    )
    canonical_row.update(
        {
            "path": str(evidence),
            "bytes": evidence.stat().st_size,
            "sha256": sha256_file(evidence),
        }
    )
    with pytest.raises(ContractError, match="score input differs"):
        build_canonical_result(**{**common, "artifacts": wrong_artifacts})

    wrong_identity_artifacts = complete_artifacts(score_path)
    registry_artifact = next(
        row for row in wrong_identity_artifacts if row["logical_role"] == "checkpoint_registry"
    )
    registry_artifact.update(
        {
            "path": str(evidence),
            "bytes": evidence.stat().st_size,
            "sha256": sha256_file(evidence),
        }
    )
    with pytest.raises(ContractError, match="checkpoint_registry differs"):
        build_canonical_result(**{**common, "artifacts": wrong_identity_artifacts})

    mismatched_decision = copy.deepcopy(decision)
    mismatched_decision["primary"]["qwen_full"] = 0.0
    with pytest.raises(ContractError, match="score objects differ"):
        build_canonical_result(**{**common, "decision_score": mismatched_decision})

    forged_decision = copy.deepcopy(decision)
    forged_decision["primary"]["qwen_full"] = 0.0
    forged_score_path = tmp_path / "forged_score.json"
    write_json(
        forged_score_path,
        {"decision_score": forged_decision, "episode_score": episode},
    )
    with pytest.raises(ContractError, match="not reproducible"):
        build_canonical_result(
            **{
                **common,
                "decision_score": forged_decision,
                "score_receipt": _receipt(forged_score_path),
                "artifacts": complete_artifacts(forged_score_path),
            }
        )

    for criterion in config["evaluation"]["adjudication"]["criteria"]:
        for field in ("roots", "replicates", "seed"):
            bad_decision = copy.deepcopy(decision)
            bad_episode = copy.deepcopy(episode)
            contrast = _contrast_from_source(criterion, bad_decision, bad_episode)
            contrast[field] = int(contrast[field]) + 1
            bad_score_path = tmp_path / f"bad_{criterion['criterion_id']}_{field}.json"
            write_json(
                bad_score_path,
                {"decision_score": bad_decision, "episode_score": bad_episode},
            )
            with pytest.raises(ContractError, match="root/bootstrap identity differs"):
                build_canonical_result(
                    **{
                        **common,
                        "decision_score": bad_decision,
                        "episode_score": bad_episode,
                        "score_receipt": _receipt(bad_score_path),
                        "artifacts": complete_artifacts(bad_score_path),
                    }
                )

    invalid_validity = _validity(config, evidence, fail=True)
    invalid_validity["early_stop"] = {
        "stopped_at_stage": "data_audit",
        "registered_stop_reason": config["stopping"]["valid_stop_reasons"][0],
        "detail": "registered decision pair was non-discriminative",
        "missing_registered_work": ["21-cell training", "confirmation scoring"],
    }
    early_identity = {
        **_base_identity(config),
        "implementation_identity": {"status": "NOT_AVAILABLE", "reason": "stopped before freeze"},
        "model_bindings": {"status": "NOT_AVAILABLE", "reason": "stopped before model load"},
        "freeze_and_freshness": {
            "status": "NOT_AVAILABLE",
            "reason": "stopped before registry freeze",
        },
    }
    early_checkpoint = _checkpoint_rows(
        config,
        tmp_path / "early_checkpoints",
        implementation,
    )[:1]
    early_checkpoint[0]["dev_status"] = "NOT_RUN"
    early_checkpoint[0]["confirmation_decisions"] = 0
    early_checkpoint[0]["confirmation_episodes"] = 0
    early_score_path = tmp_path / "early_score.json"
    write_json(
        early_score_path,
        {
            "decision_score": {},
            "episode_score": {
                "status": "NOT_AVAILABLE",
                "reason": "stopped before scoring",
            },
        },
    )
    early_artifacts = [
        row
        for row in _artifact_rows(config, evidence, early_score_path)
        if row["logical_role"] == "canonical_score_payload"
    ]
    early = build_canonical_result(
        config=config,
        identity=early_identity,
        runtime=_runtime(),
        validity=invalid_validity,
        checkpoint_completion=early_checkpoint,
        decision_score={},
        episode_score={"status": "NOT_AVAILABLE", "reason": "stopped before scoring"},
        score_receipt=_receipt(early_score_path),
        artifacts=early_artifacts,
        operator_conclusion="The contract stopped before model evidence.",
        operator_next_step="Repair the registered data contract.",
    )
    assert early["execution_mode"] == "EARLY_INVALID"
    assert len(early["checkpoint_completion"]) == 1
    assert early["adjudication"]["final_result_state"] == "CONTRACT_INVALID"
    assert early["claim_boundary"]["supported"] == []
    early_markdown = render_report(early)
    assert "NOT_MODEL_EVIDENCE" in early_markdown
    assert "## 4. Primary" not in early_markdown
    assert (
        json.loads(early_markdown.split("```canonical_result_json\n", 1)[1].split("\n```", 1)[0])[
            "execution_mode"
        ]
        == "EARLY_INVALID"
    )

    early_status_only = copy.deepcopy(early_identity)
    early_status_only["model_bindings"] = {
        "encoder": {"status": "PASS"},
        "language_model": {"status": "PASS"},
        "frozen_parameter_audit": {"status": "PASS"},
    }
    with pytest.raises(ContractError, match="encoder binding"):
        build_canonical_result(
            config=config,
            identity=early_status_only,
            runtime=_runtime(),
            validity=invalid_validity,
            checkpoint_completion=early_checkpoint,
            decision_score={},
            episode_score={"status": "NOT_AVAILABLE", "reason": "stopped before scoring"},
            score_receipt=_receipt(early_score_path),
            artifacts=early_artifacts,
            operator_conclusion="Invalid contract.",
            operator_next_step="Repair it.",
        )

    tampered = _artifact_rows(config, evidence, early_score_path)
    next(row for row in tampered if row["logical_role"] != "canonical_score_payload")["bytes"] = 99
    with pytest.raises(ContractError, match="artifact bytes differ"):
        build_canonical_result(
            config=config,
            identity=early_identity,
            runtime=_runtime(),
            validity=invalid_validity,
            checkpoint_completion=[],
            decision_score={},
            episode_score={"status": "NOT_AVAILABLE", "reason": "stopped before scoring"},
            score_receipt=_receipt(early_score_path),
            artifacts=tampered,
            operator_conclusion="Invalid contract.",
            operator_next_step="Repair it.",
        )
