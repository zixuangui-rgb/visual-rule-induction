from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .common import ContractError, package_root, read_json, sha256_file
from .config import load_config


def load_j6_interface(
    *,
    runtime_path: str | Path,
    checkpoint_dir: str | Path,
    expected_seed: int,
    expected_artifact_sha256: str,
    expected_input_artifact_identity: str,
    config_path: str | Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load one frozen J6 projector+LLM without reusing J6's data-bound evaluator."""

    try:
        from j6_direct_latent.common import checkpoint_artifact_sha256
        from j6_direct_latent.config import load_config as load_j6_config
        from j6_direct_latent.training import build_soft_model
    except ImportError as exc:  # pragma: no cover - server integration path
        raise RuntimeError("install the J6 package before J7 LLM evaluation") from exc
    config = load_config(config_path)
    if expected_seed not in config["upstream"]["j6_training_seeds"]:
        raise ContractError("J6 training seed is not registered")
    checkpoint = Path(checkpoint_dir).resolve()
    projector_path = checkpoint / "projector.pt"
    metadata_path = checkpoint / "training_meta.json"
    if not projector_path.is_file() or not metadata_path.is_file():
        raise ContractError("J6 checkpoint lacks projector.pt or training_meta.json")
    if (checkpoint / "lora").exists():
        raise ContractError("registered J6 projector-only checkpoint contains LoRA")
    artifact_sha = checkpoint_artifact_sha256(checkpoint)
    if len(expected_artifact_sha256) != 64 or artifact_sha != expected_artifact_sha256:
        raise ContractError("J6 checkpoint differs from the runtime binding")
    metadata = read_json(metadata_path)
    j6_config = load_j6_config()
    stage_b = j6_config["training"]["stage_b_rule_sft"]
    expected_examples = sum(
        int(j6_config["data"]["rule_sft_episode_counts"][split])
        for split in ("train", "dev")
    )
    if (
        j6_config.get("protocol_id") != config["upstream"]["j6_protocol_id"]
        or metadata.get("protocol_id") != config["upstream"]["j6_protocol_id"]
        or metadata.get("stage") != "stage_b"
        or metadata.get("recipe") != config["upstream"]["j6_recipe"]
        or metadata.get("seed") != expected_seed
        or metadata.get("epochs") != config["upstream"]["j6_training_epoch"]
        or metadata.get("trajectory_horizon_epochs")
        != stage_b["trajectory_horizon_epochs"]
        or metadata.get("splits") != ["train", "dev"]
        or metadata.get("training_examples") != expected_examples
        or metadata.get("global_effective_batch") != stage_b["global_effective_batch"]
        or not isinstance(metadata.get("trajectory_run_id"), str)
        or not isinstance(metadata.get("initialized_from_projector_sha256"), str)
        or metadata.get("input_artifact_identity") != expected_input_artifact_identity
    ):
        raise ContractError("J6 final checkpoint metadata differs")
    runtime = read_json(runtime_path)
    model, model_meta = build_soft_model(
        runtime,
        j6_config,
        recipe="projector_only",
        trainable=False,
        projector_checkpoint=projector_path,
    )
    trained_model = metadata.get("model")
    if not isinstance(trained_model, Mapping) or any(
        trained_model.get(field) != model_meta.get(field)
        for field in ("model_id", "model_revision", "source_identity", "hidden_size")
    ):
        raise ContractError("J6 evaluation model identity differs from training")
    return model, {
        "seed": expected_seed,
        "recipe": "projector_only",
        "training_epoch": metadata["epochs"],
        "checkpoint_dir": str(checkpoint),
        "projector_sha256": sha256_file(projector_path),
        "artifact_sha256": artifact_sha,
        "model": model_meta,
    }


def make_rule_sample(sample_id: str, frames: tuple[Any, Any, Any]) -> Any:
    try:
        from j6_direct_latent.soft_prefix import PrefixSample, rule_user_content
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "install the J6 package before assembling J7 inputs"
        ) from exc
    prompt = (
        (package_root() / "prompts" / "rule_inference.txt")
        .read_text(encoding="utf-8")
        .strip()
    )
    return PrefixSample(
        sample_id=sample_id,
        system_prompt=prompt,
        user_content=rule_user_content(("INTERACT", "INTERACT"), 3),
        frames=frames,
        target_text=None,
    )
