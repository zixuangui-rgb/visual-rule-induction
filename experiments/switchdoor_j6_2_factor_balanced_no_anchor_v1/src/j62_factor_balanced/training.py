from __future__ import annotations

import hashlib
import importlib
import json
import math
import random
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    checkpoint_artifact_sha256,
    is_sha256,
    projector_contract_identity,
    read_json,
    sha256_file,
    sha256_json,
    validate_stage_a_lineage_receipt,
    write_json,
)
from .config import RULE_IDS, load_config
from .datasets import StateExample, load_rule_examples, load_state_examples
from .latent import input_artifact_identity
from .model_io import (
    audit_trainable_scope,
    discover_language_linear_targets,
    inject_lora,
    load_base_model,
    model_source_identity,
)
from .projector import LatentResamplerProjector
from .selection import validate_frozen_selection
from .soft_prefix import PrefixSample, SoftPrefixCausalLM

STAGES = ("a", "b")
ARMS = (
    "direct_projector_only",
    "direct_projector_plus_lora",
    "state_prealigned_projector_only",
    "state_prealigned_projector_plus_lora",
)
FINAL_BUNDLE_TYPE = "j62_final_checkpoint_bundle_v1"


def set_seed(seed: int, torch: Any) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _input_device(model: Any) -> Any:
    embeddings = model.get_input_embeddings()
    weight = getattr(embeddings, "weight", None)
    if weight is not None and weight.device.type != "meta":
        return weight.device
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise ContractError("could not locate a concrete model input device")


def resolve_arm(config: Mapping[str, Any], arm: str) -> dict[str, Any]:
    arms = config["training"]["development_arms"]
    if arm not in arms or arm not in ARMS:
        raise ContractError(f"unsupported J6.2 arm: {arm}")
    value = dict(arms[arm])
    if value.get("recipe") not in {"projector_only", "projector_plus_lora"}:
        raise ContractError("arm recipe is unsupported")
    if not isinstance(value.get("state_prealignment"), bool):
        raise ContractError("arm state-prealignment factor must be Boolean")
    value["name"] = arm
    return value


# Compatibility name used by a few thin server adapters from J6.1.
def bridge_contract_identity(config: Mapping[str, Any], arm: str | None = None) -> str:
    if arm is not None:
        resolve_arm(config, arm)
    return projector_contract_identity(config)


def module_state_sha256(module: Any) -> str:
    """Content identity independent of torch.save container metadata."""

    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(value.numpy().tobytes(order="C"))
        digest.update(b"\0")
    return digest.hexdigest()


def _weight_artifact_manifest(root: Path) -> dict[str, Any]:
    paths = [root / "projector.pt"]
    lora = root / "lora"
    if lora.is_dir():
        paths.extend(path for path in lora.rglob("*") if path.is_file())
    if any(not path.is_file() for path in paths):
        raise ContractError("checkpoint weight artifact set is incomplete")
    files = {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(paths, key=lambda value: str(value.relative_to(root)))
    }
    return {"files": files, "artifact_identity": sha256_json(files)}


def verify_checkpoint_artifacts(
    checkpoint_dir: str | Path, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    meta = read_json(root / "training_meta.json") if metadata is None else metadata
    registered = meta.get("checkpoint_artifacts")
    if not isinstance(registered, Mapping):
        raise ContractError("checkpoint metadata lacks weight artifact identity")
    actual = _weight_artifact_manifest(root)
    if dict(registered) != actual:
        raise ContractError("checkpoint weight artifacts differ from training metadata")
    return actual


def checkpoint_contract_sha256(metadata: Mapping[str, Any]) -> str:
    """Digest the complete saved metadata without recursively hashing itself."""

    payload = dict(metadata)
    payload.pop("checkpoint_contract_sha256", None)
    serialized = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _stage_a_lineage_receipt(
    checkpoint_dir: str | Path, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "protocol_id": metadata["protocol_id"],
        "stage": "a",
        "arm": metadata["arm"],
        "recipe": metadata["recipe"],
        "state_prealignment": True,
        "seed": metadata["seed"],
        "epochs": metadata["epochs"],
        "splits": list(metadata["splits"]),
        "input_artifact_identity": metadata["input_artifact_identity"],
        "projector_contract_identity": metadata["projector_contract_identity"],
        "raw_projector_initialization_sha256": metadata[
            "raw_projector_initialization_sha256"
        ],
        "checkpoint_projector_sha256": metadata["checkpoint_projector_sha256"],
        "weight_artifact_identity": metadata["checkpoint_artifacts"][
            "artifact_identity"
        ],
        "full_checkpoint_identity": checkpoint_artifact_sha256(checkpoint_dir),
        "checkpoint_contract_sha256": metadata["checkpoint_contract_sha256"],
    }


def _validate_trainable_scope(
    metadata: Mapping[str, Any], *, stage: str, recipe: str
) -> None:
    model = metadata.get("model")
    if not isinstance(model, Mapping):
        raise ContractError("checkpoint metadata lacks model contract")
    scope = model.get("trainable_scope")
    if not isinstance(scope, Mapping):
        raise ContractError("checkpoint metadata lacks trainable scope")
    names = scope.get("trainable_parameter_names")
    count = scope.get("trainable_parameter_count")
    if (
        not isinstance(names, list)
        or not names
        or len(set(names)) != len(names)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        or metadata.get("trainable_parameter_count") != count
        or not all(isinstance(name, str) and name for name in names)
        or not any(name.startswith("projector.") for name in names)
    ):
        raise ContractError("checkpoint trainable scope is invalid")
    expect_lora = stage == "b" and recipe == "projector_plus_lora"
    has_lora = any("lora_" in name.lower() for name in names)
    invalid = [
        name
        for name in names
        if not name.startswith("projector.")
        and not (expect_lora and "lora_" in name.lower())
    ]
    if invalid or has_lora is not expect_lora:
        raise ContractError("checkpoint trainable scope differs from its recipe")


def _validate_sampling_execution(
    metadata: Mapping[str, Any],
    *,
    stage: str,
    splits: Sequence[str],
    epoch: int,
    config: Mapping[str, Any],
) -> None:
    """Bind complete registered data use without constraining server topology."""

    sampling = metadata.get("sampling")
    if not isinstance(sampling, Mapping):
        raise ContractError("checkpoint lacks sampling execution evidence")
    expected_roots = sum(int(config["data"]["root_counts"][split]) for split in splits)
    if stage == "b":
        expected_examples = sum(
            int(config["data"]["rule_episode_counts"][split]) for split in splits
        )
        if (
            sampling.get("unit") != "root_quartet"
            or sampling.get("roots") != expected_roots
            or sampling.get("examples") != expected_examples
            or sampling.get("quartets_kept_contiguous") is not True
            or expected_examples != expected_roots * len(RULE_IDS)
            or metadata.get("training_examples") != expected_examples
        ):
            raise ContractError("Stage-B sampling differs from complete root quartets")
    else:
        integers = {
            name: sampling.get(name)
            for name in (
                "unique_root_frame_observations",
                "class_balance_reuse",
                "root_balance_reuse",
                "occurrences",
                "roots",
                "occurrences_per_root",
            )
        }
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in integers.values()
        ):
            raise ContractError("Stage-A sampling counts must be integers")
        unique = int(integers["unique_root_frame_observations"])
        class_reuse = int(integers["class_balance_reuse"])
        root_reuse = int(integers["root_balance_reuse"])
        occurrences = int(integers["occurrences"])
        roots = int(integers["roots"])
        per_root = int(integers["occurrences_per_root"])
        if (
            sampling.get("unit") != "unique_root_frame_observation"
            or sampling.get("epochs")
            != int(config["training"]["stage_a_state_prealignment"]["epochs"])
            or roots != expected_roots
            or min(unique, occurrences, roots, per_root) <= 0
            or min(class_reuse, root_reuse) < 0
            or unique + class_reuse + root_reuse != occurrences
            or roots * per_root != occurrences
            or metadata.get("training_examples") != occurrences
        ):
            raise ContractError("Stage-A sampling/balancing evidence is inconsistent")

    training_examples = metadata.get("training_examples")
    global_batch = metadata.get("global_effective_batch")
    if (
        isinstance(training_examples, bool)
        or not isinstance(training_examples, int)
        or isinstance(global_batch, bool)
        or not isinstance(global_batch, int)
        or training_examples <= 0
        or global_batch <= 0
        or training_examples % global_batch
        or metadata.get("optimizer_steps_so_far")
        != training_examples // global_batch * epoch
    ):
        raise ContractError("checkpoint optimizer-step evidence differs from data use")


def validate_checkpoint_contract(
    checkpoint_dir: str | Path,
    *,
    config: Mapping[str, Any],
    expected_stage: str | None = None,
    expected_arm: str | None = None,
    expected_splits: Sequence[str] | None = None,
    expected_seed: int | None = None,
    expected_input_identity: str | None = None,
    expected_epoch: int | None = None,
) -> dict[str, Any]:
    """Validate one saved checkpoint against the complete J6.2 science contract."""

    root = Path(checkpoint_dir)
    metadata = read_json(root / "training_meta.json")
    stage = metadata.get("stage")
    arm = metadata.get("arm")
    if stage not in STAGES or (expected_stage is not None and stage != expected_stage):
        raise ContractError("checkpoint stage differs from the expected contract")
    if not isinstance(arm, str) or (expected_arm is not None and arm != expected_arm):
        raise ContractError("checkpoint arm differs from the expected contract")
    arm_config = resolve_arm(config, arm)
    recipe = str(arm_config["recipe"])
    state_prealignment = bool(arm_config["state_prealignment"])
    splits = metadata.get("splits")
    if splits not in (["train"], ["train", "dev"]):
        raise ContractError("checkpoint split contract is invalid")
    if expected_splits is not None and splits != list(expected_splits):
        raise ContractError("checkpoint splits differ from the expected contract")
    seed = metadata.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ContractError("checkpoint seed must be an integer")
    registered_seed = (
        seed == int(config["training"]["selection_seed"])
        if splits == ["train"]
        else seed in config["training"]["final_training"]["training_seeds"]
    )
    if not registered_seed or (expected_seed is not None and seed != expected_seed):
        raise ContractError("checkpoint seed differs from the registered split")
    input_identity = metadata.get("input_artifact_identity")
    if not is_sha256(input_identity) or (
        expected_input_identity is not None
        and input_identity != expected_input_identity
    ):
        raise ContractError("checkpoint input identity differs")

    epoch = metadata.get("epochs")
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise ContractError("checkpoint epoch must be an integer")
    stage_config = _stage_config(config, stage)
    registered_epochs = (
        {int(stage_config["epochs"])}
        if stage == "a"
        else {int(value) for value in stage_config["candidate_epochs"]}
    )
    if epoch not in registered_epochs or (
        expected_epoch is not None and epoch != expected_epoch
    ):
        raise ContractError("checkpoint epoch differs from the registered trajectory")
    horizon = (
        int(stage_config["epochs"])
        if stage == "a"
        else int(stage_config["scheduler_horizon_epochs"])
    )
    expected_weights = dict(
        stage_config["loss"][
            "field_weights" if stage == "a" else "factor_weights"
        ]
    )
    data_order = metadata.get("stage_b_data_order_sha256")
    if (
        metadata.get("schema_version") != 1
        or metadata.get("protocol_id") != config["protocol_id"]
        or metadata.get("recipe") != recipe
        or metadata.get("state_prealignment") is not state_prealignment
        or (stage == "a" and not state_prealignment)
        or metadata.get("trajectory_horizon_epochs") != horizon
        or metadata.get("scheduler_horizon_epochs") != horizon
        or metadata.get("global_effective_batch")
        != int(stage_config["global_effective_batch"])
        or metadata.get("semantic_loss_type") != stage_config["loss"]["type"]
        or metadata.get("field_weights") != expected_weights
        or metadata.get("projector_contract_identity")
        != projector_contract_identity(config)
        or metadata.get("state_head") is not None
        or metadata.get("state_anchor") is not None
        or metadata.get("state_loss")
        != ("semantic_value_only" if stage == "a" else None)
        or metadata.get("performance_gate") is not None
        or (stage == "a" and data_order is not None)
        or (stage == "b" and not is_sha256(data_order))
    ):
        raise ContractError("checkpoint metadata differs from the stage contract")

    raw = metadata.get("raw_projector_initialization_sha256")
    predecessor = metadata.get("predecessor_projector_sha256")
    checkpoint_projector = metadata.get("checkpoint_projector_sha256")
    if not all(is_sha256(value) for value in (raw, predecessor, checkpoint_projector)):
        raise ContractError("checkpoint projector lineage identity is invalid")
    if metadata.get("initial_projector_sha256") != predecessor:
        raise ContractError("checkpoint initial-projector alias differs")

    model = metadata.get("model")
    if (
        not isinstance(model, Mapping)
        or model.get("model_id") != config["language_model"]["model_id"]
        or model.get("model_revision") != config["language_model"]["revision"]
        or model.get("stage") != stage
        or model.get("arm") != arm
        or model.get("recipe") != recipe
        or model.get("state_prealignment") is not state_prealignment
        or model.get("projector_contract_identity")
        != projector_contract_identity(config)
        or model.get("raw_projector_initialization_sha256") != raw
        or model.get("predecessor_projector_sha256") != predecessor
        or model.get("state_head_present") is not False
    ):
        raise ContractError("checkpoint model metadata differs from training metadata")
    _validate_trainable_scope(metadata, stage=stage, recipe=recipe)
    _validate_sampling_execution(
        metadata,
        stage=stage,
        splits=splits,
        epoch=epoch,
        config=config,
    )

    state_head_path = root / "state_head.pt"
    lora_path = root / "lora"
    if state_head_path.exists():
        raise ContractError("J6.2 checkpoint unexpectedly contains a state head")
    if lora_path.exists() and not lora_path.is_dir():
        raise ContractError("checkpoint LoRA artifact is not a directory")
    has_lora_artifacts = lora_path.is_dir() and any(
        path.is_file() for path in lora_path.rglob("*")
    )
    expect_lora = stage == "b" and recipe == "projector_plus_lora"
    if has_lora_artifacts is not expect_lora:
        raise ContractError("checkpoint LoRA artifacts differ from its recipe")
    active_dropout = metadata.get("active_lora_dropout_modules")
    if (
        not isinstance(active_dropout, list)
        or bool(active_dropout) is not expect_lora
        or not all(isinstance(name, str) and name for name in active_dropout)
    ):
        raise ContractError("checkpoint LoRA dropout scope differs from its recipe")

    initialized = metadata.get("initialized_from_checkpoint_artifact")
    lineage = metadata.get("stage_a_predecessor_receipt")
    if stage == "b" and state_prealignment:
        validate_stage_a_lineage_receipt(
            lineage,
            config=config,
            expected_seed=seed,
            expected_splits=splits,
            expected_input_identity=str(input_identity),
            expected_raw_initialization=str(raw),
            expected_projector=str(predecessor),
        )
        if (
            not isinstance(initialized, Mapping)
            or initialized.get("artifact_identity")
            != lineage["weight_artifact_identity"]
            or initialized.get("projector_sha256")
            != lineage["checkpoint_projector_sha256"]
            or initialized.get("full_checkpoint_identity")
            != lineage["full_checkpoint_identity"]
            or initialized.get("checkpoint_contract_sha256")
            != lineage["checkpoint_contract_sha256"]
        ):
            raise ContractError("Stage-B initialization receipt differs from Stage A")
    elif initialized is not None or lineage is not None or predecessor != raw:
        raise ContractError("raw-initialized checkpoint has unexpected ancestry")

    verify_checkpoint_artifacts(root, metadata)
    if metadata.get("checkpoint_contract_sha256") != checkpoint_contract_sha256(
        metadata
    ):
        raise ContractError("checkpoint contract digest differs from metadata")
    return metadata


def _final_checkpoint_receipt(
    checkpoint_dir: str | Path,
    *,
    selection: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate one final checkpoint and return its path-independent receipt."""

    checkpoint = Path(checkpoint_dir)
    selected = selection["selected"]
    arm = selected["arm"]
    arm_config = config["training"]["development_arms"].get(arm)
    if not isinstance(arm_config, Mapping):
        raise ContractError("final selection names an unregistered arm")
    if (
        selected["recipe"] != arm_config.get("recipe")
        or selected["state_prealignment"]
        is not arm_config.get("state_prealignment")
    ):
        raise ContractError("final selection factors differ from config")
    metadata = validate_checkpoint_contract(
        checkpoint,
        config=config,
        expected_stage="b",
        expected_arm=str(arm),
        expected_splits=["train", "dev"],
        expected_input_identity=str(selection["input_artifact_identity"]),
        expected_epoch=int(selected["epoch"]),
    )
    seed = int(metadata["seed"])
    weights = metadata["checkpoint_artifacts"]
    weight_identity = weights.get("artifact_identity")
    full_identity = checkpoint_artifact_sha256(checkpoint)
    if not is_sha256(weight_identity) or not is_sha256(full_identity):
        raise ContractError("final checkpoint artifact identity is invalid")
    return {
        "seed": seed,
        "weight_artifact_identity": weight_identity,
        "full_checkpoint_identity": full_identity,
        "checkpoint_contract_sha256": metadata["checkpoint_contract_sha256"],
    }


def validate_final_bundle(
    bundle: Mapping[str, Any],
    *,
    selection: Mapping[str, Any],
    selection_sha256: str,
    config: Mapping[str, Any],
) -> None:
    """Validate the minimal frozen membership list for final confirmation."""

    validate_frozen_selection(selection, config)
    expected_seeds = sorted(
        int(value)
        for value in config["training"]["final_training"]["training_seeds"]
    )
    checkpoints = bundle.get("checkpoints")
    if (
        bundle.get("schema_version") != 1
        or bundle.get("bundle_type") != FINAL_BUNDLE_TYPE
        or bundle.get("protocol_id") != config["protocol_id"]
        or bundle.get("config_sha256") != sha256_json(config)
        or bundle.get("selection_sha256") != selection_sha256
        or bundle.get("input_artifact_identity")
        != selection["input_artifact_identity"]
        or bundle.get("selected") != dict(selection["selected"])
        or bundle.get("registered_seeds") != expected_seeds
        or bundle.get("performance_gate") is not None
        or not isinstance(checkpoints, list)
        or len(checkpoints) != len(expected_seeds)
    ):
        raise ContractError("final checkpoint bundle differs from selection/config")

    receipts: dict[int, Mapping[str, Any]] = {}
    weight_identities: set[str] = set()
    full_identities: set[str] = set()
    for item in checkpoints:
        if not isinstance(item, Mapping):
            raise ContractError("final checkpoint bundle contains an invalid receipt")
        seed = item.get("seed")
        weight_identity = item.get("weight_artifact_identity")
        full_identity = item.get("full_checkpoint_identity")
        contract_identity = item.get("checkpoint_contract_sha256")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed in receipts
            or not is_sha256(weight_identity)
            or not is_sha256(full_identity)
            or not is_sha256(contract_identity)
        ):
            raise ContractError("final checkpoint bundle receipt is invalid")
        receipts[seed] = item
        weight_identities.add(str(weight_identity))
        full_identities.add(str(full_identity))
    if sorted(receipts) != expected_seeds:
        raise ContractError("final checkpoint bundle seeds differ from registration")
    if len(weight_identities) != len(expected_seeds):
        raise ContractError("final checkpoints do not have distinct weight identities")
    if len(full_identities) != len(expected_seeds):
        raise ContractError("final checkpoints do not have distinct full identities")


def freeze_final_bundle(
    checkpoint_dirs: Sequence[str | Path],
    *,
    selection_path: str | Path,
    config: Mapping[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Freeze the complete three-seed final checkpoint set before confirmation."""

    expected_seeds = sorted(
        int(value)
        for value in config["training"]["final_training"]["training_seeds"]
    )
    if len(checkpoint_dirs) != len(expected_seeds):
        raise ContractError("final bundle requires exactly three checkpoint directories")
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("refusing to overwrite an existing final checkpoint bundle")
    selection = read_json(selection_path)
    validate_frozen_selection(selection, config)
    receipts = sorted(
        (
            _final_checkpoint_receipt(
                checkpoint_dir,
                selection=selection,
                config=config,
            )
            for checkpoint_dir in checkpoint_dirs
        ),
        key=lambda item: int(item["seed"]),
    )
    if [int(item["seed"]) for item in receipts] != expected_seeds:
        raise ContractError("final checkpoint seeds differ from registration")
    if len({item["weight_artifact_identity"] for item in receipts}) != len(receipts):
        raise ContractError("final checkpoints do not have distinct weight identities")
    if len({item["full_checkpoint_identity"] for item in receipts}) != len(receipts):
        raise ContractError("final checkpoints do not have distinct full identities")

    selection_identity = sha256_file(selection_path)
    bundle = {
        "schema_version": 1,
        "bundle_type": FINAL_BUNDLE_TYPE,
        "protocol_id": config["protocol_id"],
        "config_sha256": sha256_json(config),
        "selection_sha256": selection_identity,
        "input_artifact_identity": selection["input_artifact_identity"],
        "selected": dict(selection["selected"]),
        "registered_seeds": expected_seeds,
        "checkpoints": receipts,
        "performance_gate": None,
    }
    validate_final_bundle(
        bundle,
        selection=selection,
        selection_sha256=selection_identity,
        config=config,
    )
    write_json(destination, bundle)
    return bundle


def validate_checkpoint_against_final_bundle(
    checkpoint_dir: str | Path,
    *,
    final_bundle_path: str | Path,
    selection_path: str | Path,
    config: Mapping[str, Any],
) -> str:
    """Require the evaluated checkpoint to be one member of the frozen bundle."""

    selection = read_json(selection_path)
    bundle = read_json(final_bundle_path)
    validate_final_bundle(
        bundle,
        selection=selection,
        selection_sha256=sha256_file(selection_path),
        config=config,
    )
    actual = _final_checkpoint_receipt(
        checkpoint_dir,
        selection=selection,
        config=config,
    )
    expected = {
        int(item["seed"]): dict(item)
        for item in bundle["checkpoints"]
    }.get(int(actual["seed"]))
    if expected != actual:
        raise ContractError("confirmation checkpoint is not in the frozen final bundle")
    return sha256_file(final_bundle_path)


def _load_projector_checkpoint(
    *, checkpoint_dir: str | Path, projector: Any, torch: Any
) -> dict[str, Any]:
    root = Path(checkpoint_dir)
    metadata = read_json(root / "training_meta.json")
    verify_checkpoint_artifacts(root, metadata)
    path = root / "projector.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    result = projector.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("projector checkpoint did not strictly load")
    if (root / "state_head.pt").exists():
        raise ContractError("J6.2 checkpoint unexpectedly contains a state head")
    return metadata


def build_soft_model(
    runtime: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    arm: str,
    stage: str,
    trainable: bool,
    checkpoint_dir: str | Path | None = None,
    lora_checkpoint: str | Path | None = None,
) -> tuple[SoftPrefixCausalLM, dict[str, Any]]:
    """Build the frozen-LLM soft-prefix stack for one factorial arm."""

    if stage not in STAGES:
        raise ContractError(f"unsupported training stage: {stage}")
    arm_config = resolve_arm(config, arm)
    if stage == "a" and not arm_config["state_prealignment"]:
        raise ContractError("Stage A applies only to state-prealigned arms")
    recipe = str(arm_config["recipe"])
    use_lora = stage == "b" and recipe == "projector_plus_lora"
    torch, peft, base_model, tokenizer = load_base_model(runtime, config)
    embeddings = base_model.get_input_embeddings()
    hidden_size = int(embeddings.weight.shape[-1])
    registered = config["projector"]
    action_names = tuple(
        str(value) for value in registered["action_encoding"]["vocabulary"]
    )
    projector = LatentResamplerProjector(
        latent_dim=int(registered["input_dim"]),
        llm_hidden_size=hidden_size,
        soft_tokens_per_frame=int(registered["soft_tokens_per_frame"]),
        attention_heads=int(registered["resampler_heads"]),
        mlp_width=int(registered["mlp_width"]),
        dropout=float(registered["dropout"]),
        patch_count=int(registered["input_tokens_per_frame"]),
        max_history_frames=int(config["data"]["history_contract"]["maximum_frames"]),
        action_names=action_names,
        use_time_action_context=True,
    )
    raw_initialization = module_state_sha256(projector)

    # The projector is created before LoRA so all four dev arms consume exactly
    # the same RNG stream for their registered raw ancestor.
    target_audit: dict[str, Any] | None = None
    if use_lora:
        target_audit = discover_language_linear_targets(base_model)
        if lora_checkpoint is None:
            if not trainable:
                raise ContractError("LoRA evaluation is missing the trained adapter")
            base_model = inject_lora(
                base_model,
                target_modules=target_audit["target_modules"],
                lora_config=config["training"]["stage_b_rule_sft"]["lora"],
            )
        else:
            base_model = peft.PeftModel.from_pretrained(
                base_model, str(lora_checkpoint), is_trainable=trainable
            )
    elif lora_checkpoint is not None:
        raise ContractError("projector-only arm received an unexpected LoRA checkpoint")
    for name, parameter in base_model.named_parameters():
        parameter.requires_grad_(trainable and use_lora and "lora_" in name.lower())

    device = _input_device(base_model)
    projector.to(device=device, dtype=torch.float32)
    source_checkpoint_meta: Mapping[str, Any] | None = None
    if checkpoint_dir is not None:
        source_checkpoint_meta = _load_projector_checkpoint(
            checkpoint_dir=checkpoint_dir,
            projector=projector,
            torch=torch,
        )
    predecessor = module_state_sha256(projector)
    for parameter in projector.parameters():
        parameter.requires_grad_(trainable)

    model = SoftPrefixCausalLM(
        base_model=base_model,
        tokenizer=tokenizer,
        projector=projector,
        enable_thinking=bool(config["language_model"].get("thinking", False)),
    )
    if trainable:
        scope = audit_trainable_scope(model, allow_lora=use_lora)
    else:
        model.eval()
        scope = {"trainable_parameter_names": [], "trainable_parameter_count": 0}
    return model, {
        "model_id": config["language_model"]["model_id"],
        "model_revision": config["language_model"]["revision"],
        "runtime_model_source": str(
            runtime.get("model_path_or_id", config["language_model"]["model_id"])
        ),
        "source_identity": model_source_identity(runtime, config),
        "hidden_size": hidden_size,
        "device": str(device),
        "arm": arm,
        "recipe": recipe,
        "state_prealignment": bool(arm_config["state_prealignment"]),
        "stage": stage,
        "projector_contract_identity": projector_contract_identity(config),
        "raw_projector_initialization_sha256": raw_initialization,
        "predecessor_projector_sha256": predecessor,
        "soft_tokens_per_frame": int(registered["soft_tokens_per_frame"]),
        "time_action_encoding": True,
        "state_head_present": False,
        "projector_parameter_dtype": str(next(projector.parameters()).dtype),
        "language_target_audit": target_audit,
        "source_checkpoint_meta": source_checkpoint_meta,
        "trainable_scope": scope,
    }


def _stage_config(config: Mapping[str, Any], stage: str) -> Mapping[str, Any]:
    return config["training"][
        "stage_a_state_prealignment" if stage == "a" else "stage_b_rule_sft"
    ]


def _effective_batch(
    runtime: Mapping[str, Any], expected_global_batch: int
) -> tuple[int, int]:
    """Resolve the single-process reference batch.

    A distributed server adapter may replace this loop and choose any topology,
    but must preserve the registered effective batch and complete quartets.
    """

    micro = int(runtime.get("micro_batch_size", 1))
    default_accumulation = expected_global_batch // max(1, micro)
    accumulation = int(
        runtime.get("gradient_accumulation_steps", default_accumulation)
    )
    if min(micro, accumulation) <= 0:
        raise ContractError("batch components must be positive")
    if micro * accumulation != expected_global_batch:
        raise ContractError(
            "the reference loop requires microbatch × accumulation to equal "
            f"the registered effective batch {expected_global_batch}; a distributed "
            "server implementation may preserve it across workers instead"
        )
    return micro, accumulation


def scheduler_total_steps(
    *, examples_per_epoch: int, global_effective_batch: int, horizon_epochs: int
) -> int:
    """Return the fixed-horizon schedule length for one dataset size."""

    if min(examples_per_epoch, global_effective_batch, horizon_epochs) <= 0:
        raise ContractError("scheduler dimensions must be positive")
    if examples_per_epoch % global_effective_batch:
        raise ContractError("an epoch must contain whole effective batches")
    return examples_per_epoch // global_effective_batch * horizon_epochs


def _optimizer_and_scheduler(
    model: SoftPrefixCausalLM,
    *,
    stage: str,
    total_steps: int,
    config: Mapping[str, Any],
    torch: Any,
) -> tuple[Any, Any]:
    stage_config = _stage_config(config, stage)
    bridge_parameters = [
        parameter for parameter in model.projector.parameters() if parameter.requires_grad
    ]
    if not bridge_parameters:
        raise ContractError("projector is not trainable")
    groups: list[dict[str, Any]] = [
        {
            "params": bridge_parameters,
            "lr": float(stage_config["projector_learning_rate"]),
        }
    ]
    lora_parameters = [
        parameter
        for name, parameter in model.base_model.named_parameters()
        if parameter.requires_grad and "lora_" in name.lower()
    ]
    if lora_parameters:
        if stage != "b":
            raise ContractError("LoRA is allowed only in Stage B")
        groups.append(
            {
                "params": lora_parameters,
                "lr": float(stage_config["lora_learning_rate"]),
            }
        )
    training = config["training"]
    optimizer = torch.optim.AdamW(
        groups,
        weight_decay=float(training["weight_decay"]),
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    warmup = math.ceil(total_steps * float(training["warmup_ratio"]))

    def factor(step: int) -> float:
        if warmup and step < warmup:
            return float(step + 1) / float(warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def set_registered_training_modes(
    model: SoftPrefixCausalLM, *, enable_lora_dropout: bool
) -> tuple[str, ...]:
    """Train the projector/adapter without activating frozen-base dropout."""

    model.train()
    model.projector.train()
    model.base_model.eval()
    activated: list[str] = []
    if enable_lora_dropout:
        for name, module in model.base_model.named_modules():
            if "lora_dropout" in name.lower():
                module.train()
                activated.append(name)
        if not activated:
            raise ContractError("LoRA recipe exposes no registered LoRA dropout module")
    return tuple(sorted(set(activated)))


def _save_checkpoint(
    model: SoftPrefixCausalLM,
    output: Path,
    *,
    metadata: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    if output.exists() and any(output.iterdir()):
        raise ContractError(f"refusing to overwrite a non-empty checkpoint: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch = importlib.import_module("torch")
    torch.save(model.projector.state_dict(), output / "projector.pt")
    if any("lora_" in name.lower() for name, _ in model.base_model.named_parameters()):
        model.base_model.save_pretrained(output / "lora")
    completed = dict(metadata)
    completed["checkpoint_projector_sha256"] = module_state_sha256(model.projector)
    completed["checkpoint_artifacts"] = _weight_artifact_manifest(output)
    completed["checkpoint_contract_sha256"] = checkpoint_contract_sha256(completed)
    write_json(output / "training_meta.json", completed)
    validate_checkpoint_contract(output, config=config)


def _state_epoch_schedule(
    examples: Sequence[StateExample], *, seed: int, epoch: int
) -> tuple[list[PrefixSample], dict[str, int]]:
    """Balance state classes inside root, then balance root contribution."""

    by_root: dict[str, dict[str, list[StateExample]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for example in examples:
        by_root[example.root_id][str(example.state_target["agent_on_switch"])].append(
            example
        )
    expected_classes = {"none", "red", "blue"}
    if not by_root or any(set(classes) != expected_classes for classes in by_root.values()):
        raise ContractError("every Stage A root must expose none/red/blue observations")

    local_blocks: dict[str, list[StateExample]] = {}
    unique_count = len(examples)
    local_total = 0
    for root_index, root_id in enumerate(sorted(by_root)):
        pools = by_root[root_id]
        local_max = max(len(pool) for pool in pools.values())
        balanced: dict[str, list[StateExample]] = {}
        for class_index, class_name in enumerate(("none", "red", "blue")):
            pool = sorted(pools[class_name], key=lambda item: item.frame_id)
            random.Random(
                seed + epoch * 1_000_003 + root_index * 10_007 + class_index * 101
            ).shuffle(pool)
            balanced[class_name] = [pool[index % len(pool)] for index in range(local_max)]
        # Interleave classes so every prefix containing a multiple of three stays
        # exactly class-balanced when the complete block is cycled below.
        block = [
            balanced[class_name][index]
            for index in range(local_max)
            for class_name in ("none", "red", "blue")
        ]
        local_blocks[root_id] = block
        local_total += len(block)

    global_length = max(len(block) for block in local_blocks.values())
    if global_length % 3:
        raise ContractError("Stage A balanced root-block length must be divisible by three")
    roots = sorted(local_blocks)
    random.Random(seed + epoch * 1_000_003 + 0x5A17E).shuffle(roots)
    ordered: list[PrefixSample] = []
    for root_id in roots:
        block = local_blocks[root_id]
        expanded = [block[index % len(block)] for index in range(global_length)]
        ordered.extend(example.prefix_sample() for example in expanded)
    return ordered, {
        "unique_root_frame_observations": unique_count,
        "class_balance_reuse": local_total - unique_count,
        "root_balance_reuse": len(roots) * global_length - local_total,
        "occurrences": len(ordered),
        "roots": len(roots),
        "occurrences_per_root": global_length,
    }


def _rule_epoch_schedule(
    samples: Sequence[PrefixSample], *, seed: int, epoch: int
) -> list[PrefixSample]:
    by_root: dict[str, dict[str, PrefixSample]] = defaultdict(dict)
    for sample in samples:
        if sample.private_root_id is None or sample.private_rule_id is None:
            raise ContractError("Stage B sample lacks private root/rule scheduling metadata")
        rules = by_root[sample.private_root_id]
        if sample.private_rule_id in rules:
            raise ContractError("duplicate root/rule sample in Stage B")
        rules[sample.private_rule_id] = sample
    if any(set(rules) != set(RULE_IDS) for rules in by_root.values()):
        raise ContractError("Stage B requires complete C0-C3 root quartets")
    roots = sorted(by_root)
    random.Random(seed + epoch * 1_000_003).shuffle(roots)
    return [
        by_root[root_id][rule_id]
        for root_id in roots
        for rule_id in RULE_IDS
    ]


def stage_b_data_order_sha256(
    samples: Sequence[PrefixSample], *, seed: int, epochs: int
) -> str:
    trajectory = [
        [sample.sample_id for sample in _rule_epoch_schedule(samples, seed=seed, epoch=epoch)]
        for epoch in range(1, epochs + 1)
    ]
    return sha256_json(trajectory)


def _validate_predecessor(
    *,
    checkpoint_dir: str | Path,
    arm: str,
    seed: int,
    splits: Sequence[str],
    input_identity: str,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    arm_config = resolve_arm(config, arm)
    if arm_config["state_prealignment"] is not True:
        raise ContractError("Stage A predecessor differs from the Stage B trajectory")
    return validate_checkpoint_contract(
        checkpoint_dir,
        config=config,
        expected_stage="a",
        expected_splits=splits,
        expected_seed=seed,
        expected_input_identity=input_identity,
        expected_epoch=int(
            config["training"]["stage_a_state_prealignment"]["epochs"]
        ),
    )


def _selection_context(
    *,
    config: Mapping[str, Any],
    arm: str,
    seed: int,
    splits: Sequence[str],
    selection_path: str | Path | None,
) -> Mapping[str, Any] | None:
    final = list(splits) == ["train", "dev"]
    if not final:
        if seed != int(config["training"]["selection_seed"]):
            raise ContractError("development training must use the selection seed")
        return None
    if selection_path is None:
        raise ContractError("final training requires frozen development selection")
    selection = read_json(selection_path)
    validate_frozen_selection(selection, config)
    selected = selection["selected"]
    if selected["arm"] != arm:
        raise ContractError("final arm differs from frozen development selection")
    if seed not in config["training"]["final_training"]["training_seeds"]:
        raise ContractError("final training seed is not registered")
    return selection


def train_reference(
    *,
    stage: str,
    arm: str,
    data_dir: str | Path,
    latent_dir: str | Path,
    runtime_path: str | Path,
    output_dir: str | Path,
    splits: Sequence[str],
    epochs: int,
    seed: int,
    checkpoint_dir: str | Path | None = None,
    save_epochs: Sequence[int] | None = None,
    selection_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Minimal A/B loop expressing the frozen J6.2 scientific contract."""

    if stage not in STAGES:
        raise ContractError(f"stage must be one of {STAGES}")
    if epochs <= 0:
        raise ContractError("epochs must be positive")
    config = load_config() if config_path is None else load_config(config_path)
    runtime = read_json(runtime_path)
    arm_config = resolve_arm(config, arm)
    split_list = list(splits)
    if split_list not in (["train"], ["train", "dev"]):
        raise ContractError("training may use train or frozen train+dev, never confirmation")
    selection = _selection_context(
        config=config,
        arm=arm,
        seed=seed,
        splits=split_list,
        selection_path=selection_path,
    )
    final_training = selection is not None
    stage_config = _stage_config(config, stage)
    if stage == "a":
        if not arm_config["state_prealignment"]:
            raise ContractError("direct arms skip Stage A")
        if checkpoint_dir is not None:
            raise ContractError("Stage A starts from the registered raw projector")
        expected_epochs = int(stage_config["epochs"])
    else:
        if arm_config["state_prealignment"]:
            if checkpoint_dir is None:
                raise ContractError("state-prealigned Stage B requires its Stage A checkpoint")
        elif checkpoint_dir is not None:
            raise ContractError("direct Stage B must start from the raw projector")
        expected_epochs = (
            int(selection["selected"]["epoch"])
            if final_training and selection is not None
            else int(stage_config["trajectory_horizon_epochs"])
        )
    if epochs != expected_epochs:
        raise ContractError("epoch horizon differs from the registered trajectory")

    input_identity = input_artifact_identity(data_dir, latent_dir, config)
    if (
        selection is not None
        and selection.get("input_artifact_identity") != input_identity
    ):
        raise ContractError("final training input artifacts differ from selection")
    predecessor_meta: Mapping[str, Any] | None = None
    if stage == "b" and checkpoint_dir is not None:
        predecessor_meta = _validate_predecessor(
            checkpoint_dir=checkpoint_dir,
            arm=arm,
            seed=seed,
            splits=split_list,
            input_identity=input_identity,
            config=config,
        )

    state_examples: list[StateExample] = []
    base_samples: list[PrefixSample] = []
    if stage == "a":
        state_examples = load_state_examples(
            data_dir, latent_dir, splits=split_list, config=config
        )
        epoch_schedules = [
            _state_epoch_schedule(state_examples, seed=seed, epoch=epoch)
            for epoch in range(1, epochs + 1)
        ]
        sample_orders = [item[0] for item in epoch_schedules]
        audits = [item[1] for item in epoch_schedules]
        if any(audit != audits[0] for audit in audits[1:]):
            raise ContractError("Stage A balancing counts changed across epochs")
        sampling_audit: dict[str, Any] = {
            "unit": "unique_root_frame_observation",
            **audits[0],
            "epochs": epochs,
        }
    else:
        rule_examples = load_rule_examples(
            data_dir,
            latent_dir,
            splits=split_list,
            control="full_history",
            config=config,
        )
        base_samples = [example.prefix_sample() for example in rule_examples]
        expected = sum(
            int(config["data"]["rule_episode_counts"][split]) for split in split_list
        )
        if len(base_samples) != expected:
            raise ContractError(
                f"Stage B example count differs: {len(base_samples)} != {expected}"
            )
        sample_orders = [
            _rule_epoch_schedule(base_samples, seed=seed, epoch=epoch)
            for epoch in range(1, epochs + 1)
        ]
        sampling_audit = {
            "unit": "root_quartet",
            "roots": len(base_samples) // len(RULE_IDS),
            "examples": len(base_samples),
            "quartets_kept_contiguous": True,
        }

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:  # pragma: no cover - execution-server dependency
        raise RuntimeError("reference training requires PyTorch") from exc
    set_seed(seed, torch)
    model, model_meta = build_soft_model(
        runtime,
        config,
        arm=arm,
        stage=stage,
        trainable=True,
        checkpoint_dir=checkpoint_dir,
    )
    if predecessor_meta is not None:
        if (
            predecessor_meta.get("raw_projector_initialization_sha256")
            != model_meta["raw_projector_initialization_sha256"]
        ):
            raise ContractError(
                "Stage A and Stage B do not share the registered raw projector ancestor"
            )
        if (
            predecessor_meta.get("checkpoint_projector_sha256")
            != model_meta["predecessor_projector_sha256"]
        ):
            raise ContractError(
                "loaded Stage A projector differs from the Stage B predecessor"
            )
    set_seed(seed, torch)
    active_lora_dropout_modules = set_registered_training_modes(
        model,
        enable_lora_dropout=(
            stage == "b" and arm_config["recipe"] == "projector_plus_lora"
        ),
    )

    micro, accumulation = _effective_batch(
        runtime, int(stage_config["global_effective_batch"])
    )
    if stage == "b" and int(stage_config["global_effective_batch"]) % len(RULE_IDS):
        raise ContractError("Stage B effective batch must contain complete quartets")
    microbatches_per_epoch = math.ceil(len(sample_orders[0]) / micro)
    if any(math.ceil(len(order) / micro) != microbatches_per_epoch for order in sample_orders):
        raise ContractError("training occurrence count changed across epochs")
    if microbatches_per_epoch % accumulation:
        raise ContractError(
            "each registered epoch must end on an optimizer-step boundary"
        )
    scheduler_horizon_epochs = (
        int(config["training"]["stage_b_rule_sft"]["scheduler_horizon_epochs"])
        if stage == "b"
        else epochs
    )
    total_steps = scheduler_total_steps(
        examples_per_epoch=len(sample_orders[0]),
        global_effective_batch=int(stage_config["global_effective_batch"]),
        horizon_epochs=scheduler_horizon_epochs,
    )
    optimizer, scheduler = _optimizer_and_scheduler(
        model,
        stage=stage,
        total_steps=total_steps,
        config=config,
        torch=torch,
    )
    optimizer.zero_grad(set_to_none=True)

    save_set = set(save_epochs or (epochs,))
    if not save_set or min(save_set) <= 0 or max(save_set) > epochs:
        raise ContractError("save_epochs must lie inside the trajectory")
    if stage == "a" and save_set != {epochs}:
        raise ContractError("Stage A saves only its final checkpoint")
    if stage == "b":
        expected_saves = (
            {epochs}
            if final_training
            else {int(value) for value in stage_config["candidate_epochs"]}
        )
        if save_set != expected_saves:
            raise ContractError("Stage B save epochs differ from the registered policy")

    if stage == "a":
        field_weights = dict(stage_config["loss"]["field_weights"])
    else:
        field_weights = dict(stage_config["loss"]["factor_weights"])
    output = Path(output_dir)
    trajectory_run_id = str(uuid.uuid4())
    data_order_identity = (
        stage_b_data_order_sha256(base_samples, seed=seed, epochs=epochs)
        if stage == "b"
        else None
    )
    if stage == "b":
        recomputed = sha256_json(
            [[sample.sample_id for sample in order] for order in sample_orders]
        )
        if recomputed != data_order_identity:
            raise ContractError("executed Stage B order differs from its registered digest")
    stage_a_receipt = (
        _stage_a_lineage_receipt(checkpoint_dir, predecessor_meta)
        if checkpoint_dir is not None and predecessor_meta is not None
        else None
    )

    total_losses: list[float] = []
    field_losses: dict[str, list[float]] = {
        field: [] for field in field_weights
    }
    optimizer_steps = 0
    pending = 0
    for epoch, order in enumerate(sample_orders, start=1):
        for start in range(0, len(order), micro):
            batch = order[start : start + micro]
            components = model.semantic_value_loss(
                batch, field_weights=field_weights
            )
            loss = components["total"]
            (loss / accumulation).backward()
            total_losses.append(float(loss.detach().float().item()))
            for field, value in components["semantic_fields"].items():
                field_losses[field].append(float(value.detach().float().item()))
            pending += 1
            end_of_trajectory = epoch == epochs and start + micro >= len(order)
            if pending == accumulation or end_of_trajectory:
                trainable_parameters = [
                    parameter for parameter in model.parameters() if parameter.requires_grad
                ]
                if any(
                    parameter.grad is not None
                    and not torch.isfinite(parameter.grad).all()
                    for parameter in trainable_parameters
                ):
                    raise ContractError("training produced a non-finite gradient")
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    float(config["training"]["max_grad_norm"]),
                )
                optimizer.step()
                if any(
                    not torch.isfinite(parameter).all()
                    for parameter in trainable_parameters
                ):
                    raise ContractError("training produced a non-finite parameter")
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                pending = 0

        if epoch in save_set:
            metadata = {
                "schema_version": 1,
                "protocol_id": config["protocol_id"],
                "stage": stage,
                "arm": arm,
                "recipe": arm_config["recipe"],
                "state_prealignment": bool(arm_config["state_prealignment"]),
                "seed": seed,
                "epochs": epoch,
                "trajectory_horizon_epochs": scheduler_horizon_epochs,
                "scheduler_horizon_epochs": scheduler_horizon_epochs,
                "trajectory_run_id": trajectory_run_id,
                "splits": split_list,
                "training_examples": len(sample_orders[0]),
                "sampling": sampling_audit,
                "global_effective_batch": int(stage_config["global_effective_batch"]),
                "semantic_loss_type": stage_config["loss"]["type"],
                "field_weights": field_weights,
                "optimizer_steps_so_far": optimizer_steps,
                "mean_total_loss_so_far": sum(total_losses) / len(total_losses),
                "mean_semantic_field_losses_so_far": {
                    field: sum(values) / len(values)
                    for field, values in field_losses.items()
                },
                "projector_contract_identity": projector_contract_identity(config),
                "raw_projector_initialization_sha256": model_meta[
                    "raw_projector_initialization_sha256"
                ],
                "predecessor_projector_sha256": model_meta[
                    "predecessor_projector_sha256"
                ],
                # Compatibility alias consumed by the thin evaluation adapter;
                # the canonical report field remains predecessor_projector_sha256.
                "initial_projector_sha256": model_meta[
                    "predecessor_projector_sha256"
                ],
                "stage_b_data_order_sha256": data_order_identity,
                "model": model_meta,
                "active_lora_dropout_modules": list(
                    active_lora_dropout_modules
                ),
                "trainable_parameter_count": int(
                    model_meta["trainable_scope"]["trainable_parameter_count"]
                ),
                "input_artifact_identity": input_identity,
                "initialized_from_checkpoint_artifact": (
                    {
                        "path": str(checkpoint_dir),
                        "artifact_identity": stage_a_receipt[
                            "weight_artifact_identity"
                        ],
                        "projector_sha256": stage_a_receipt[
                            "checkpoint_projector_sha256"
                        ],
                        "full_checkpoint_identity": stage_a_receipt[
                            "full_checkpoint_identity"
                        ],
                        "checkpoint_contract_sha256": stage_a_receipt[
                            "checkpoint_contract_sha256"
                        ],
                    }
                    if stage_a_receipt is not None
                    else None
                ),
                "stage_a_predecessor_receipt": stage_a_receipt,
                "state_head": None,
                "state_loss": None if stage == "b" else "semantic_value_only",
                "state_anchor": None,
                "performance_gate": None,
            }
            _save_checkpoint(
                model,
                output / f"epoch_{epoch}",
                metadata=metadata,
                config=config,
            )

    return {
        "stage": stage,
        "arm": arm,
        "recipe": arm_config["recipe"],
        "state_prealignment": bool(arm_config["state_prealignment"]),
        "epochs": epochs,
        "scheduler_horizon_epochs": scheduler_horizon_epochs,
        "examples_per_epoch": len(sample_orders[0]),
        "sampling": sampling_audit,
        "optimizer_steps": optimizer_steps,
        "mean_total_loss": sum(total_losses) / len(total_losses),
        "mean_semantic_field_losses": {
            field: sum(values) / len(values) for field, values in field_losses.items()
        },
        "raw_projector_initialization_sha256": model_meta[
            "raw_projector_initialization_sha256"
        ],
        "predecessor_projector_sha256": model_meta[
            "predecessor_projector_sha256"
        ],
        "stage_b_data_order_sha256": data_order_identity,
        "checkpoints": [str(output / f"epoch_{epoch}") for epoch in sorted(save_set)],
        "performance_gate": None,
    }
