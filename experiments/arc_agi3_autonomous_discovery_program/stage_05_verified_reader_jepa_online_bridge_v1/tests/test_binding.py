from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from switchdoor_stage4.config import load_config as load_stage4_config
from switchdoor_stage4.encoder import encoder_factory_source_sha256
from switchdoor_stage4b.config import scientific_config_sha256 as stage4b_config_sha256
from switchdoor_stage4b.design import Job, confirmation_jobs
from switchdoor_stage4b.model import state_dict_sha256

from switchdoor_stage5.binding import (
    QUALIFIED_STAGE4B_RULE_KEYS,
    VJEPA_FACTORY,
    validate_stage4b_binding,
    validate_stage4b_binding_metadata,
)
from switchdoor_stage5.config import load_config
from switchdoor_stage5.contracts import (
    ContractError,
    canonical_json_bytes,
    file_sha256,
)
from switchdoor_stage5.design import registered_stacks


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(canonical_json_bytes(value) + b"\n")


def _selected_pipeline() -> dict[str, Any]:
    config = load_config()["jepa"]
    return {
        "candidate_id": config["selected_predictor_id"],
        "optimizer_recipe": config["selected_predictor_optimizer"],
        "checkpoint_epoch": config["selected_predictor_checkpoint_epoch"],
        "weight_mode": config["selected_predictor_weight_mode"],
        "predictor_development_eligible": True,
        "readout_id": config["selected_readout_id"],
        "readout_checkpoint_epoch": config["selected_readout_checkpoint_epoch"],
        "readout_weight_mode": config["selected_readout_weight_mode"],
    }


def _checkpoint_binding(
    tmp_path: Path,
    *,
    label: str,
    registry_row: dict[str, Any],
    job: Job,
    lineage: dict[str, Any],
) -> dict[str, str]:
    path = tmp_path / f"{label}.pt"
    model_state = {"weight": torch.tensor([float(len(label))])}
    registry_row["model_state_sha256"] = state_dict_sha256(model_state)
    torch.save(
        {
            "protocol_id": load_config()["jepa"]["source_protocol_id"],
            "scientific_config_sha256": stage4b_config_sha256(),
            "job": job.to_dict(),
            "epoch": registry_row["checkpoint_epoch"],
            "weight_mode": registry_row["weight_mode"],
            "training_scales_sha256": registry_row["training_scales_sha256"],
            "training_lineage": lineage,
            "residual_scale": 1.0,
            "model_state": model_state,
        },
        path,
    )
    registry_row["checkpoint_sha256"] = file_sha256(path)
    return {
        "path": str(path),
        "sha256": registry_row["checkpoint_sha256"],
        "model_state_sha256": registry_row["model_state_sha256"],
    }


def _valid_fixture(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_config()["jepa"]
    source_config_sha256 = stage4b_config_sha256()
    scale_sha256 = _sha("shared-training-scales")
    selected = _selected_pipeline()
    selection = {
        "schema": "switchdoor-stage4b-selection-lock-v1",
        "protocol_id": config["source_protocol_id"],
        "scientific_config_sha256": source_config_sha256,
        "training_scales_sha256": scale_sha256,
        "selected_pipeline": selected,
    }
    selection_path = tmp_path / "selection.json"
    _write_json(selection_path, selection)

    registry: list[dict[str, Any]] = []
    runtime_bindings: list[dict[str, Any]] = []
    readout_rows: dict[int, dict[str, Any]] = {}
    readout_runtime: dict[int, dict[str, str]] = {}
    jobs = confirmation_jobs(selection)

    def selected_job(*, kind: str, **fields: Any) -> Job:
        matches = [
            job
            for job in jobs
            if job.kind == kind
            and "__selected__" in job.job_id
            and all(getattr(job, key) == value for key, value in fields.items())
        ]
        assert len(matches) == 1
        return matches[0]

    for stack in registered_stacks():
        oracle_job = selected_job(
            kind="predictor",
            arm_id="oracle_rule_jepa",
            candidate_id=config["selected_predictor_id"],
            initialization_seed=stack.initialization_seed,
            order_seed=stack.order_seed,
        )
        blind_job = selected_job(
            kind="predictor",
            arm_id="rule_blind_jepa",
            candidate_id=config["selected_predictor_id"],
            initialization_seed=stack.initialization_seed,
            order_seed=stack.order_seed,
        )
        predictor_lineage = {
            "initial_state_sha256": _sha(f"init:{stack.initialization_seed}"),
            "schedule_sha256": _sha(f"schedule:{stack.initialization_seed}:{stack.order_seed}"),
            "optimizer_steps": 40,
            "parameter_count": 1,
        }
        oracle_row = {
            "job_id": oracle_job.job_id,
            "kind": "predictor",
            "role": "selected",
            "arm_id": "oracle_rule_jepa",
            "candidate_id": config["selected_predictor_id"],
            "initialization_seed": stack.initialization_seed,
            "order_seed": stack.order_seed,
            "model_seed": None,
            "readout_id": None,
            "checkpoint_epoch": config["selected_predictor_checkpoint_epoch"],
            "weight_mode": config["selected_predictor_weight_mode"],
            "training_scales_sha256": scale_sha256,
            "job_receipt_sha256": _sha(f"oracle-job:{stack.stack_id}"),
        }
        blind_row = {
            "job_id": blind_job.job_id,
            "kind": "predictor",
            "role": "selected",
            "arm_id": "rule_blind_jepa",
            "candidate_id": config["selected_predictor_id"],
            "initialization_seed": stack.initialization_seed,
            "order_seed": stack.order_seed,
            "model_seed": None,
            "readout_id": None,
            "checkpoint_epoch": config["selected_predictor_checkpoint_epoch"],
            "weight_mode": config["selected_predictor_weight_mode"],
            "training_scales_sha256": scale_sha256,
            "job_receipt_sha256": _sha(f"blind-job:{stack.stack_id}"),
        }
        oracle_runtime = _checkpoint_binding(
            tmp_path,
            label=f"oracle-{stack.stack_id}",
            registry_row=oracle_row,
            job=oracle_job,
            lineage=predictor_lineage,
        )
        blind_runtime = _checkpoint_binding(
            tmp_path,
            label=f"blind-{stack.stack_id}",
            registry_row=blind_row,
            job=blind_job,
            lineage=predictor_lineage,
        )
        registry.extend((oracle_row, blind_row))

        if stack.readout_seed not in readout_rows:
            readout_job = selected_job(
                kind="readout",
                readout_id=config["selected_readout_id"],
                model_seed=stack.readout_seed,
            )
            readout_row = {
                "job_id": readout_job.job_id,
                "kind": "readout",
                "role": "selected",
                "arm_id": None,
                "candidate_id": None,
                "readout_id": config["selected_readout_id"],
                "initialization_seed": None,
                "order_seed": None,
                "model_seed": stack.readout_seed,
                "checkpoint_epoch": config["selected_readout_checkpoint_epoch"],
                "weight_mode": config["selected_readout_weight_mode"],
                "training_scales_sha256": scale_sha256,
                "job_receipt_sha256": _sha(f"readout-job:{stack.readout_seed}"),
            }
            readout_rows[stack.readout_seed] = readout_row
            readout_runtime[stack.readout_seed] = _checkpoint_binding(
                tmp_path,
                label=f"readout-{stack.readout_seed}",
                registry_row=readout_row,
                job=readout_job,
                lineage={
                    "initial_state_sha256": _sha(f"readout-init:{stack.readout_seed}"),
                    "schedule_sha256": _sha(f"readout-schedule:{stack.readout_seed}"),
                    "optimizer_steps": 40,
                    "parameter_count": 1,
                },
            )
            registry.append(readout_row)
        runtime_bindings.append(
            {
                "stack_id": stack.stack_id,
                "oracle_predictor": oracle_runtime,
                "blind_predictor": blind_runtime,
                "readout": readout_runtime[stack.readout_seed],
            }
        )

    stage4 = load_stage4_config()
    encoder = stage4["encoder"]
    feature_contract = {
        key: encoder[key]
        for key in (
            "model_id",
            "architecture",
            "checkpoint_key",
            "source_model_tree_must_match_commit",
            "model_factory_kwargs",
            "preprocess",
            "model_input_size",
            "native_patch_grid",
            "pool_grid",
            "pooling",
            "output_shape",
            "frozen",
        )
    } | {
        "source_commit": encoder["source_commit"],
        "checkpoint_sha256": encoder["checkpoint_sha256"],
    }
    vjepa_path = tmp_path / "vjepa.json"
    vjepa = {
        "schema": "switchdoor-stage4b-confirmation-latents-v1",
        "protocol_id": config["source_protocol_id"],
        "scientific_config_sha256": source_config_sha256,
        "split": "confirmation",
        "dataset_receipt_sha256": _sha("dataset"),
        "unique_frames": 10,
        "frame_set_sha256": _sha("frames"),
        "latent_set_sha256": _sha("latents"),
        "feature_contract": feature_contract,
        "source_commit": encoder["source_commit"],
        "factory": VJEPA_FACTORY,
        "factory_source_sha256": encoder_factory_source_sha256(VJEPA_FACTORY),
        "cache_dtype": "float16",
        "device_record": "test-only",
    }
    _write_json(vjepa_path, vjepa)

    freeze = {
        "schema": "switchdoor-stage4b-confirmation-freeze-v1",
        "protocol_id": config["source_protocol_id"],
        "scientific_config_sha256": source_config_sha256,
        "selection_lock_sha256": file_sha256(selection_path),
        "selection_lock": selection,
        "latent_receipt_sha256": file_sha256(vjepa_path),
        "checkpoint_registry": registry,
        "training_scales_sha256": scale_sha256,
    }
    freeze_path = tmp_path / "freeze.json"
    _write_json(freeze_path, freeze)
    capsule = {
        "schema": "switchdoor-stage4b-confirmation-capsule-v1",
        "protocol_id": config["source_protocol_id"],
        "scientific_config_sha256": source_config_sha256,
        "execution_contract_valid": True,
        "result_state": config["required_source_result_state"],
        "identity": {
            "selection_lock_sha256": file_sha256(selection_path),
            "confirmation_freeze_sha256": file_sha256(freeze_path),
        },
        "selected_pipeline": selected,
        "execution": {
            "fresh_l3_roots_expected_observed": [256, 256],
            "initialization_seeds_expected_observed": [8, 8],
            "readout_seeds_expected_observed": [6, 6],
            "record_counts_expected_observed": {
                "true_next_readout": [12 * 256, 12 * 256],
                "predictor_support": [64 * 256, 64 * 256],
                "privileged_decision": [64 * 256, 64 * 256],
                "pipeline_action": [64 * 12 * 256, 64 * 12 * 256],
            },
            "model_output_failures": {
                "true_next_readout": 0,
                "predictor_support": 0,
                "privileged_decision": 0,
                "pipeline_action": 0,
            },
            "scientific_deviation_count": 0,
        },
        "qualification": {
            "rules": {key: True for key in QUALIFIED_STAGE4B_RULE_KEYS},
            "rules_are_not_execution_gates": True,
            "all_pass": True,
        },
    }
    capsule_path = tmp_path / "capsule.json"
    _write_json(capsule_path, capsule)

    runtime = {
        "stage4b": {
            "confirmation_freeze": {
                "path": str(freeze_path),
                "sha256": file_sha256(freeze_path),
            },
            "confirmation_capsule": {
                "path": str(capsule_path),
                "sha256": file_sha256(capsule_path),
            },
            "selection_lock": {
                "path": str(selection_path),
                "sha256": file_sha256(selection_path),
            },
            "vjepa_identity_receipt": {
                "path": str(vjepa_path),
                "sha256": file_sha256(vjepa_path),
            },
            "checkpoint_bindings": runtime_bindings,
        }
    }
    artifacts = {
        "selection_path": selection_path,
        "selection": selection,
        "freeze_path": freeze_path,
        "freeze": freeze,
        "capsule_path": capsule_path,
        "capsule": capsule,
        "vjepa_path": vjepa_path,
        "vjepa": vjepa,
    }
    return runtime, artifacts


def _replace_external(
    runtime: dict[str, Any],
    artifacts: dict[str, Any],
    name: str,
    value: dict[str, Any],
) -> None:
    path = artifacts[f"{name}_path"]
    _write_json(path, value)
    artifacts[name] = value
    runtime["stage4b"][
        {
            "freeze": "confirmation_freeze",
            "capsule": "confirmation_capsule",
            "selection": "selection_lock",
            "vjepa": "vjepa_identity_receipt",
        }.get(name, name)
    ]["sha256"] = file_sha256(path)


def _rebind_freeze_and_capsule(
    runtime: dict[str, Any], artifacts: dict[str, Any], freeze: dict[str, Any]
) -> None:
    _replace_external(runtime, artifacts, "freeze", freeze)
    capsule = copy.deepcopy(artifacts["capsule"])
    capsule["identity"]["confirmation_freeze_sha256"] = file_sha256(artifacts["freeze_path"])
    _replace_external(runtime, artifacts, "capsule", capsule)


def _mutate_checkpoint_payload(
    runtime: dict[str, Any],
    artifacts: dict[str, Any],
    *,
    component: str,
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    runtime_binding = runtime["stage4b"]["checkpoint_bindings"][0][component]
    path = Path(runtime_binding["path"])
    payload = torch.load(path, map_location="cpu", weights_only=True)
    old_sha256 = runtime_binding["sha256"]
    mutate(payload)
    torch.save(payload, path)
    new_sha256 = file_sha256(path)
    runtime_binding["sha256"] = new_sha256
    freeze = copy.deepcopy(artifacts["freeze"])
    registry_row = next(
        row for row in freeze["checkpoint_registry"] if row["checkpoint_sha256"] == old_sha256
    )
    registry_row["checkpoint_sha256"] = new_sha256
    _rebind_freeze_and_capsule(runtime, artifacts, freeze)


def test_valid_binding_composes_independent_stage4b_artifacts(tmp_path: Path) -> None:
    runtime, _artifacts = _valid_fixture(tmp_path)
    bindings = validate_stage4b_binding(runtime)
    assert len(bindings) == 6
    assert all(
        binding.oracle_predictor.registry["job_receipt_sha256"]
        != binding.blind_predictor.registry["job_receipt_sha256"]
        for binding in bindings
    )


def test_metadata_binding_does_not_deserialize_checkpoint_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, _artifacts = _valid_fixture(tmp_path)

    def forbidden_load(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("metadata-only binding must not deserialize checkpoint tensors")

    monkeypatch.setattr(torch, "load", forbidden_load)
    assert len(validate_stage4b_binding_metadata(runtime)) == 6


@pytest.mark.parametrize("artifact_name", ["freeze", "capsule"])
def test_freeze_and_capsule_require_installed_scientific_config(
    tmp_path: Path, artifact_name: str
) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    changed = copy.deepcopy(artifacts[artifact_name])
    changed["scientific_config_sha256"] = _sha("different-scientific-config")
    if artifact_name == "freeze":
        _replace_external(runtime, artifacts, "freeze", changed)
        capsule = copy.deepcopy(artifacts["capsule"])
        capsule["identity"]["confirmation_freeze_sha256"] = file_sha256(artifacts["freeze_path"])
        _replace_external(runtime, artifacts, "capsule", capsule)
    else:
        _replace_external(runtime, artifacts, "capsule", changed)
    with pytest.raises(ContractError, match="installed scientific config"):
        validate_stage4b_binding(runtime)


def test_capsule_must_bind_the_exact_freeze_file(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    capsule = copy.deepcopy(artifacts["capsule"])
    capsule["identity"]["confirmation_freeze_sha256"] = _sha("other-freeze")
    _replace_external(runtime, artifacts, "capsule", capsule)
    with pytest.raises(ContractError, match="identities do not compose"):
        validate_stage4b_binding(runtime)


def test_stage4b_qualified_label_requires_a_valid_qualified_execution(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    capsule = copy.deepcopy(artifacts["capsule"])
    capsule["qualification"]["all_pass"] = False
    _replace_external(runtime, artifacts, "capsule", capsule)
    with pytest.raises(ContractError, match="qualification fields contradict"):
        validate_stage4b_binding(runtime)


@pytest.mark.parametrize("mutation", ["false", "missing", "extra"])
def test_stage4b_qualified_label_requires_complete_true_rule_roster(
    tmp_path: Path, mutation: str
) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    capsule = copy.deepcopy(artifacts["capsule"])
    rules = capsule["qualification"]["rules"]
    if mutation == "false":
        rules["readout_ok"] = False
    elif mutation == "missing":
        del rules["stable_across_order_seeds"]
    else:
        rules["unregistered_positive_rule"] = True
    _replace_external(runtime, artifacts, "capsule", capsule)
    with pytest.raises(ContractError, match="qualification fields contradict"):
        validate_stage4b_binding(runtime)


def test_freeze_and_capsule_must_bind_independent_selection_file(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    selection = copy.deepcopy(artifacts["selection"])
    selection["server_runtime_note"] = "scientifically irrelevant but byte-distinct"
    _replace_external(runtime, artifacts, "selection", selection)
    with pytest.raises(ContractError, match="identities do not compose"):
        validate_stage4b_binding(runtime)


def test_selection_identity_uses_stage4b_canonical_newline_contract(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    selection_path = artifacts["selection_path"]
    selection_path.write_bytes(canonical_json_bytes(artifacts["selection"]) + b"\n\n")
    noncanonical_sha256 = file_sha256(selection_path)
    runtime["stage4b"]["selection_lock"]["sha256"] = noncanonical_sha256

    freeze = copy.deepcopy(artifacts["freeze"])
    freeze["selection_lock_sha256"] = noncanonical_sha256
    _replace_external(runtime, artifacts, "freeze", freeze)
    capsule = copy.deepcopy(artifacts["capsule"])
    capsule["identity"]["selection_lock_sha256"] = noncanonical_sha256
    capsule["identity"]["confirmation_freeze_sha256"] = file_sha256(artifacts["freeze_path"])
    _replace_external(runtime, artifacts, "capsule", capsule)

    with pytest.raises(ContractError, match="identities do not compose"):
        validate_stage4b_binding(runtime)


def test_oracle_blind_training_scale_identity_is_unconditional(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    freeze = copy.deepcopy(artifacts["freeze"])
    oracle = next(
        row for row in freeze["checkpoint_registry"] if row.get("arm_id") == "oracle_rule_jepa"
    )
    blind = next(
        row
        for row in freeze["checkpoint_registry"]
        if row.get("arm_id") == "rule_blind_jepa"
        and row.get("initialization_seed") == oracle["initialization_seed"]
        and row.get("order_seed") == oracle["order_seed"]
    )
    blind["job_receipt_sha256"] = oracle["job_receipt_sha256"]
    blind["training_scales_sha256"] = _sha("different-training-scales")
    _replace_external(runtime, artifacts, "freeze", freeze)
    capsule = copy.deepcopy(artifacts["capsule"])
    capsule["identity"]["confirmation_freeze_sha256"] = file_sha256(artifacts["freeze_path"])
    _replace_external(runtime, artifacts, "capsule", capsule)
    with pytest.raises(ContractError, match="training-scale|training lineage"):
        validate_stage4b_binding(runtime)


def test_vjepa_receipt_must_be_the_exact_receipt_frozen_by_stage4b(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    changed = copy.deepcopy(artifacts["vjepa"])
    changed["device_record"] = "different-but-self-consistent"
    _replace_external(runtime, artifacts, "vjepa", changed)
    with pytest.raises(ContractError, match="one frozen by Stage 4B"):
        validate_stage4b_binding(runtime)


def test_vjepa_factory_must_be_the_stage5_runtime_factory(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    changed = copy.deepcopy(artifacts["vjepa"])
    changed["factory"] = "switchdoor_stage4.encoder:load_encoder_factory"
    changed["factory_source_sha256"] = encoder_factory_source_sha256(changed["factory"])
    _replace_external(runtime, artifacts, "vjepa", changed)
    freeze = copy.deepcopy(artifacts["freeze"])
    freeze["latent_receipt_sha256"] = file_sha256(artifacts["vjepa_path"])
    _replace_external(runtime, artifacts, "freeze", freeze)
    capsule = copy.deepcopy(artifacts["capsule"])
    capsule["identity"]["confirmation_freeze_sha256"] = file_sha256(artifacts["freeze_path"])
    _replace_external(runtime, artifacts, "capsule", capsule)
    with pytest.raises(ContractError, match="frozen Stage 4B encoder"):
        validate_stage4b_binding(runtime)


def test_registry_checkpoint_choice_cannot_change_after_freeze(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)
    freeze = copy.deepcopy(artifacts["freeze"])
    next(row for row in freeze["checkpoint_registry"] if row["kind"] == "predictor")[
        "checkpoint_epoch"
    ] = 20
    _rebind_freeze_and_capsule(runtime, artifacts, freeze)
    with pytest.raises(ContractError, match="metadata changed after freeze"):
        validate_stage4b_binding(runtime)


def test_checkpoint_payload_metadata_is_independently_replayed(tmp_path: Path) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)

    def change_epoch(payload: dict[str, Any]) -> None:
        payload["epoch"] = int(payload["epoch"]) - 1

    _mutate_checkpoint_payload(
        runtime,
        artifacts,
        component="oracle_predictor",
        mutate=change_epoch,
    )
    with pytest.raises(ContractError, match="checkpoint contents differ"):
        validate_stage4b_binding(runtime)


def test_oracle_blind_checkpoint_payloads_must_retain_paired_lineage(
    tmp_path: Path,
) -> None:
    runtime, artifacts = _valid_fixture(tmp_path)

    def change_schedule(payload: dict[str, Any]) -> None:
        payload["training_lineage"]["schedule_sha256"] = _sha("unpaired-schedule")

    _mutate_checkpoint_payload(
        runtime,
        artifacts,
        component="blind_predictor",
        mutate=change_schedule,
    )
    with pytest.raises(ContractError, match="training lineage is not paired"):
        validate_stage4b_binding(runtime)
