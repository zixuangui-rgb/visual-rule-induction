from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from switchdoor_j6_method_core import (
    ContractError,
    authorize_confirmation,
    freeze_checkpoint_registry,
    make_confirmation_registry,
    validate_checkpoint_registry,
    write_training_meta,
)
from switchdoor_j6_method_core.artifacts import (
    REQUIRED_BINDINGS,
    alignment_artifact_identity,
    checkpoint_artifact_identity,
    validate_alignment_artifact,
    write_alignment_meta,
)
from switchdoor_j6_method_core.cli import build_parser
from switchdoor_j6_method_core.contract import (
    EXPECTED_RECIPE_IDS,
    suite_config_identity,
)
from switchdoor_j6_method_core.initialization import GLOBAL16_RECIPES
from switchdoor_j6_method_core.io import sha256_file, sha256_json


def _grid(tmp_path: Path, config: dict) -> list[dict]:
    static = {
        name: sha256_json(["static", name])
        for name in (
            "input_artifact_identity",
            "alignment_source_identity",
            "encoder_contract_identity",
            "language_model_identity",
            "prompt_contract_identity",
            "execution_attestation_identity",
        )
    }
    static["suite_config_identity"] = suite_config_identity(config)
    receipts = []
    for seed in config["training"]["training_seeds"]:
        teacher_alignment: tuple[str, str] | None = None
        global_raw = sha256_json([seed, "global-raw"])
        lora = sha256_json([seed, "lora"])
        stream = sha256_json([seed, "stream"])
        for recipe in EXPECTED_RECIPE_IDS:
            method_config_identity = (
                sha256_json({})
                if recipe == "common.global16_reference"
                else sha256_json([recipe, "method-config"])
            )
            bindings = {
                **static,
                "recipe_contract_identity": sha256_json(
                    config["recipe_contracts"][recipe]
                ),
                "alignment_data_order_identity": sha256_json([seed, "alignment-order"]),
                "rule_data_order_identity": sha256_json([seed, "rule-order"]),
                "raw_initialization_identity": (
                    global_raw
                    if recipe in GLOBAL16_RECIPES
                    else sha256_json([seed, "direct49-raw"])
                ),
                "lora_initialization_identity": lora,
                "paired_stochastic_stream_identity": stream,
            }
            assert set(bindings) == set(REQUIRED_BINDINGS)
            root = tmp_path / f"{recipe}-{seed}"
            root.mkdir()
            alignment_root = tmp_path / f"{recipe}-{seed}-alignment"
            alignment_root.mkdir()
            (alignment_root / "alignment.bin").write_bytes(
                f"alignment-{recipe}-{seed}".encode()
            )
            write_alignment_meta(
                alignment_root,
                protocol_id=config["protocol_id"],
                recipe_id=recipe,
                training_seed=seed,
                bindings=bindings,
                trainable_scope=config["recipe_contracts"][recipe][
                    "alignment_trainable_scope"
                ],
                weight_files=["alignment.bin"],
                raw_initialization_identity=bindings["raw_initialization_identity"],
                extra={"method_config_identity": method_config_identity},
            )
            alignment_identity = alignment_artifact_identity(alignment_root)
            if recipe == "j67.direct49_teacher":
                teacher_alignment = (str(alignment_root), alignment_identity)
            lineage = {}
            if recipe == "j67.global16_distilled_student":
                assert teacher_alignment is not None
                lineage = {
                    "teacher_alignment_checkpoint_path": teacher_alignment[0],
                    "teacher_alignment_checkpoint_identity": teacher_alignment[1],
                }
            runner_audit = {
                "raw_initialization_identity": bindings["raw_initialization_identity"],
                "lora_initialization_identity": bindings[
                    "lora_initialization_identity"
                ],
                "paired_stochastic_stream_identity": bindings[
                    "paired_stochastic_stream_identity"
                ],
                "alignment_checkpoint_identity": alignment_identity,
                "method_config_identity": method_config_identity,
                "lineage": lineage,
            }
            (root / "weights.bin").write_bytes(f"{recipe}-{seed}".encode())
            scope = [
                *(
                    f"alignment:{value}"
                    for value in config["recipe_contracts"][recipe][
                        "alignment_trainable_scope"
                    ]
                ),
                *(
                    f"rule_sft:{value}"
                    for value in config["recipe_contracts"][recipe][
                        "rule_trainable_scope"
                    ]
                ),
            ]
            write_training_meta(
                root,
                protocol_id=config["protocol_id"],
                recipe_id=recipe,
                training_seed=seed,
                alignment_epochs=2,
                rule_sft_epochs=5,
                bindings=bindings,
                trainable_scope=scope,
                weight_files=["weights.bin"],
                extra={"runner_audit": runner_audit},
            )
            receipts.append(
                {
                    "recipe_id": recipe,
                    "training_seed": seed,
                    "alignment_epochs": 2,
                    "rule_sft_epochs": 5,
                    "checkpoint_identity": checkpoint_artifact_identity(root),
                    "checkpoint_path": str(root),
                    "completed": True,
                    "non_finite_steps": 0,
                    "performance_gate": None,
                    "scientific_bindings": bindings,
                    "runner_audit": runner_audit,
                    "alignment_checkpoint_path": str(alignment_root),
                    "alignment_checkpoint_identity": alignment_identity,
                }
            )
    return receipts


def test_alignment_diagnostic_sidecar_is_hash_bound(tmp_path: Path) -> None:
    root = tmp_path / "alignment"
    root.mkdir()
    (root / "projector.pt").write_bytes(b"projector")
    diagnostic_path = root / "method_diagnostics.json"
    diagnostic_path.write_text(
        '{"enters_loss_or_selection":false,"metrics":{},'
        '"scope":"training_trajectory_diagnostics"}\n',
        encoding="utf-8",
    )
    bindings = {name: sha256_json(["binding", name]) for name in REQUIRED_BINDINGS}
    write_alignment_meta(
        root,
        protocol_id="switchdoor-j6-method-suite-v1",
        recipe_id="j66.latent_reconstruction",
        training_seed=7,
        bindings=bindings,
        trainable_scope=["projector", "reconstruction_decoder"],
        weight_files=["projector.pt"],
        raw_initialization_identity=bindings["raw_initialization_identity"],
        extra={
            "method_metadata": {
                "method_diagnostics_sidecar": {
                    "path": "method_diagnostics.json",
                    "sha256": sha256_file(diagnostic_path),
                }
            }
        },
    )
    identity = alignment_artifact_identity(root)
    validate_alignment_artifact(
        root,
        expected_identity=identity,
        expected_protocol_id="switchdoor-j6-method-suite-v1",
        expected_recipe_id="j66.latent_reconstruction",
        expected_seed=7,
        expected_bindings=bindings,
    )

    diagnostic_path.write_text('{"tampered":true}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="diagnostic sidecar bytes differ"):
        validate_alignment_artifact(
            root,
            expected_identity=identity,
            expected_protocol_id="switchdoor-j6-method-suite-v1",
            expected_recipe_id="j66.latent_reconstruction",
            expected_seed=7,
            expected_bindings=bindings,
        )


def test_registry_rehashes_21_grid_and_enforces_paired_initializations(
    tmp_path: Path, suite_config: dict
) -> None:
    receipts = _grid(tmp_path, suite_config)
    registry = freeze_checkpoint_registry(receipts, suite_config)
    assert registry["checkpoint_count"] == 21
    validate_checkpoint_registry(registry, suite_config)
    broken = deepcopy(receipts)
    target = next(
        row for row in broken if row["recipe_id"] == "j66.latent_reconstruction"
    )
    target["scientific_bindings"]["raw_initialization_identity"] = sha256_json(
        ["wrong-raw"]
    )
    recipe = target["recipe_id"]
    target["runner_audit"]["raw_initialization_identity"] = target[
        "scientific_bindings"
    ]["raw_initialization_identity"]
    write_alignment_meta(
        target["alignment_checkpoint_path"],
        protocol_id=suite_config["protocol_id"],
        recipe_id=recipe,
        training_seed=target["training_seed"],
        bindings=target["scientific_bindings"],
        trainable_scope=suite_config["recipe_contracts"][recipe][
            "alignment_trainable_scope"
        ],
        weight_files=["alignment.bin"],
        raw_initialization_identity=target["scientific_bindings"][
            "raw_initialization_identity"
        ],
        extra={
            "method_config_identity": target["runner_audit"]["method_config_identity"]
        },
    )
    target["alignment_checkpoint_identity"] = alignment_artifact_identity(
        target["alignment_checkpoint_path"]
    )
    target["runner_audit"]["alignment_checkpoint_identity"] = target[
        "alignment_checkpoint_identity"
    ]
    scope = [
        *(
            f"alignment:{value}"
            for value in suite_config["recipe_contracts"][recipe][
                "alignment_trainable_scope"
            ]
        ),
        *(
            f"rule_sft:{value}"
            for value in suite_config["recipe_contracts"][recipe][
                "rule_trainable_scope"
            ]
        ),
    ]
    write_training_meta(
        target["checkpoint_path"],
        protocol_id=suite_config["protocol_id"],
        recipe_id=recipe,
        training_seed=target["training_seed"],
        alignment_epochs=2,
        rule_sft_epochs=5,
        bindings=target["scientific_bindings"],
        trainable_scope=scope,
        weight_files=["weights.bin"],
        extra={"runner_audit": target["runner_audit"]},
    )
    target["checkpoint_identity"] = checkpoint_artifact_identity(
        target["checkpoint_path"]
    )
    with pytest.raises(ContractError, match="raw projector"):
        freeze_checkpoint_registry(broken, suite_config)


def test_authorization_binds_both_live_registries(
    tmp_path: Path, suite_config: dict
) -> None:
    checkpoints = freeze_checkpoint_registry(
        _grid(tmp_path, suite_config), suite_config
    )
    roots = {
        stratum: [f"{stratum}-{index}" for index in range(128)]
        for stratum in suite_config["data"]["confirmation_strata"]
    }
    panel = make_confirmation_registry(
        panel_id="panel-v1",
        panel_status="suite_train_selection_isolated",
        data_identity=checkpoints["entries"][0]["scientific_bindings"][
            "input_artifact_identity"
        ],
        root_ids_by_stratum=roots,
        config=suite_config,
    )
    authorization = authorize_confirmation(checkpoints, panel, suite_config)
    assert authorization["checkpoint_registry_sha256"] == checkpoints["registry_sha256"]
    assert authorization["confirmation_registry_sha256"] == panel["registry_sha256"]
    assert authorization["panel_status"] == "suite_train_selection_isolated"
    assert authorization["independent_confirmation_claim_allowed"] is False

    post_unblinding = make_confirmation_registry(
        panel_id="panel-post-unblinding",
        panel_status="post_unblinding_holdout",
        data_identity=checkpoints["entries"][0]["scientific_bindings"][
            "input_artifact_identity"
        ],
        root_ids_by_stratum=roots,
        config=suite_config,
    )
    assert post_unblinding["labels_sealed"] is False
    assert post_unblinding["independent_confirmation_claim_allowed"] is False


def test_evaluate_cli_exposes_both_registry_arguments() -> None:
    parser = build_parser()
    arguments = parser.parse_args(
        [
            "evaluate-plugin",
            "--plugin",
            "m:f",
            "--config",
            "c",
            "--runtime",
            "r",
            "--data-dir",
            "d",
            "--latent-dir",
            "l",
            "--output-dir",
            "o",
            "--split",
            "confirmation",
            "--checkpoint-receipt",
            "receipt",
            "--confirmation-authorization",
            "auth",
            "--checkpoint-registry",
            "checkpoints",
            "--confirmation-registry",
            "panel",
        ]
    )
    assert arguments.checkpoint_registry == "checkpoints"
    assert arguments.confirmation_registry == "panel"


def test_derive_alignment_cli_binds_data_latents_and_excludes_confirmation() -> None:
    arguments = build_parser().parse_args(
        [
            "derive-alignment",
            "--config",
            "suite.json",
            "--data-dir",
            "data",
            "--latent-dir",
            "latents",
            "--output",
            "alignment.jsonl",
            "--splits",
            "train",
            "dev",
        ]
    )
    assert arguments.splits == ["train", "dev"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "derive-alignment",
                "--config",
                "suite.json",
                "--data-dir",
                "data",
                "--latent-dir",
                "latents",
                "--output",
                "alignment.jsonl",
                "--splits",
                "confirmation",
            ]
        )
