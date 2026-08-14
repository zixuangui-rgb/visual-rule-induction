from __future__ import annotations

import hashlib
import importlib
import json
import math
import subprocess
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .config import SPLITS, ContractError, experiment_root, load_config, write_json
from .data import data_paths, iter_frame_paths, verify_data

FEATURE_SHAPE = (49, 768)
INHERITED_ENCODER_FEATURE_KEYS = (
    "model_id",
    "source_commit",
    "checkpoint_sha256",
    "model_input_size",
    "native_patch_grid",
    "pool_grid",
    "output_shape",
    "frozen",
    "cache_dtype",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def state_dict_sha256(state: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def encoder_identity_from_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("factory", "feature_contract", "frame_set_sha256", "latent_set_sha256")
    if any(key not in receipt for key in keys):
        raise ContractError("latent receipt lacks encoder identity")
    return {key: receipt[key] for key in keys}


def inherited_encoder_feature_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Return the scientific feature contract shared with the frozen V3.1 encoder.

    V3.1 receipts predate the explicit `checkpoint_key` field, so cross-protocol
    comparison uses their complete common contract. V3.2 separately locks and binds
    `checkpoint_key` in its own config and latent receipts.
    """

    feature = identity.get("feature_contract")
    if not isinstance(feature, Mapping):
        raise ContractError("encoder identity lacks feature_contract")
    missing = [key for key in INHERITED_ENCODER_FEATURE_KEYS if key not in feature]
    if missing:
        raise ContractError(f"encoder feature contract lacks shared keys: {missing}")
    return {"feature_contract": {key: feature[key] for key in INHERITED_ENCODER_FEATURE_KEYS}}


def _git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError("V-JEPA source root is not a readable Git checkout") from exc


def load_encoder_factory(spec: str) -> Callable[..., Any]:
    try:
        module_name, function_name = spec.split(":", 1)
        factory = getattr(importlib.import_module(module_name), function_name)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ContractError("encoder factory must be importable as module:function") from exc
    if not callable(factory):
        raise ContractError("encoder factory is not callable")
    return factory


def validate_latents(value: Any, *, batch: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (batch, *FEATURE_SHAPE) or not np.issubdtype(array.dtype, np.floating):
        raise ContractError(f"encoder output must be floating [B,49,768], got {array.shape}")
    if not np.isfinite(array).all():
        raise ContractError("encoder output is non-finite")
    cached = array.astype(np.float16)
    if not np.isfinite(cached).all():
        raise ContractError("encoder output overflows float16 cache")
    return cached


def _external_predictor_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("external_predictor")
    if value is None:
        value = config.get("training", {}).get("external_predictor")
    if not isinstance(value, Mapping):
        raise ContractError("external predictor binding is missing")
    return value


def external_predictor_path(
    checkpoint_dir: str | Path, seed: int, config: Mapping[str, Any]
) -> Path:
    binding = _external_predictor_config(config)
    template = str(binding.get("checkpoint_relative_template", "a1_paired_gru/seed_{seed}.pt"))
    try:
        relative = template.format(seed=int(seed))
    except (KeyError, ValueError) as exc:
        raise ContractError("external predictor path template must contain {seed}") from exc
    path = Path(checkpoint_dir) / relative
    if not path.is_file():
        raise ContractError(f"missing external predictor checkpoint: {relative}")
    return path


def external_predictor_grid(
    checkpoint_dir: str | Path, config: Mapping[str, Any]
) -> dict[int, dict[str, Any]]:
    """Validate and identify the frozen V3.1 A1 predictor grid."""

    import torch

    binding = _external_predictor_config(config)
    expected_schema = str(binding.get("checkpoint_schema", "switchdoor-action-jepa-v3-1-v1"))
    expected_protocol = str(
        binding.get("source_protocol_id", "switchdoor-action-jepa-v3-1-paired-history")
    )
    expected_arm = str(binding.get("source_arm_id", "a1_paired_gru"))
    expected_config_sha = str(binding.get("source_scientific_config_sha256", ""))
    if len(expected_config_sha) != 64:
        raise ContractError("external predictor source config SHA256 is missing")
    grid: dict[int, dict[str, Any]] = {}
    encoder_identity: Any = None
    residual_scale: float | None = None
    for seed_value in config["training"]["seeds"]:
        seed = int(seed_value)
        path = external_predictor_path(checkpoint_dir, seed, config)
        value = torch.load(path, map_location="cpu", weights_only=True)
        if (
            value.get("checkpoint_schema") != expected_schema
            or value.get("protocol_id") != expected_protocol
            or value.get("arm_id") != expected_arm
            or int(value.get("seed", -1)) != seed
            or value.get("scientific_config_sha256") != expected_config_sha
        ):
            raise ContractError(f"external predictor scientific identity differs: {path}")
        predictor = value.get("predictor")
        identity = value.get("predictor_identity_sha256")
        if not isinstance(predictor, dict) or state_dict_sha256(predictor) != identity:
            raise ContractError("external predictor state differs from its identity")
        scale = float(value.get("residual_scale", float("nan")))
        if not math.isfinite(scale) or scale <= 0:
            raise ContractError("external predictor residual scale is invalid")
        if residual_scale is None:
            residual_scale = scale
        elif not math.isclose(scale, residual_scale, rel_tol=0.0, abs_tol=1e-12):
            raise ContractError("external predictors do not share one residual scale")
        current_encoder = value.get("encoder_identity")
        if not isinstance(current_encoder, dict):
            raise ContractError("external predictor lacks encoder identity")
        if encoder_identity is None:
            encoder_identity = current_encoder
        elif current_encoder != encoder_identity:
            raise ContractError("external predictors do not share one encoder identity")
        grid[seed] = {
            "path": str(path),
            "file_sha256": file_sha256(path),
            "predictor_identity_sha256": identity,
            "residual_scale": scale,
            "encoder_identity": current_encoder,
            "model_config": value.get("model_config"),
            "predictor": predictor,
        }
    return grid


def external_predictor_grid_identity(grid: Mapping[int, Mapping[str, Any]]) -> dict[str, str]:
    return {str(seed): str(value["file_sha256"]) for seed, value in sorted(grid.items())}


def checkpoint_grid_sha256(checkpoint_dir: str | Path, config: Mapping[str, Any]) -> dict[str, str]:
    directory = Path(checkpoint_dir)
    expected = {f"seed_{int(seed)}.pt" for seed in config["training"]["seeds"]}
    observed = {path.name for path in directory.glob("seed_*.pt")}
    if observed != expected:
        raise ContractError("V3.2 checkpoint seed grid differs")
    return {name: file_sha256(directory / name) for name in sorted(expected)}


def _latent_set_sha256(frames: list[tuple[str, Path]], root: Path) -> str:
    digest, latent_root = hashlib.sha256(), data_paths(root)["latents"]
    for identity, _path in frames:
        digest.update(identity.encode())
        digest.update(file_sha256(latent_root / f"{identity}.npy").encode())
    return digest.hexdigest()


def cache_latents(
    *,
    factory_spec: str,
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str,
    batch_size: int,
    splits: Iterable[str] = ("train", "selection"),
    checkpoint_dir: str | Path | None = None,
    predictor_checkpoint_dir: str | Path | None = None,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config, requested = load_config(root / "config" / "experiment.json"), tuple(splits)
    if batch_size <= 0 or not requested or any(split not in SPLITS for split in requested):
        raise ContractError("invalid cache split or batch size")
    confirmation = requested == ("confirmation",)
    if "confirmation" in requested and not confirmation:
        raise ContractError("cache confirmation separately after model freeze")
    if confirmation and (checkpoint_dir is None or predictor_checkpoint_dir is None):
        raise ContractError("confirmation cache requires frozen model and predictor grids")
    verify_data(
        base=root,
        splits=("train", "selection", "confirmation") if confirmation else requested,
    )
    checkpoint = Path(checkpoint_path)
    if file_sha256(checkpoint) != config["encoder"]["checkpoint_sha256"]:
        raise ContractError("V-JEPA checkpoint differs")
    if _git_head(Path(source_root)) != config["encoder"]["source_commit"]:
        raise ContractError("V-JEPA source commit differs")
    feature_contract = {
        key: config["encoder"][key]
        for key in (
            "model_id",
            "architecture",
            "source_commit",
            "checkpoint_key",
            "checkpoint_sha256",
            "model_input_size",
            "native_patch_grid",
            "pool_grid",
            "output_shape",
            "frozen",
        )
    }
    feature_contract["cache_dtype"] = "float16"
    model_grid = checkpoint_grid_sha256(checkpoint_dir, config) if confirmation else None
    predictor_grid = (
        external_predictor_grid_identity(external_predictor_grid(predictor_checkpoint_dir, config))
        if confirmation
        else None
    )
    if confirmation:
        prior = require_latent_receipt(("train", "selection"), base=root)
        if prior["factory"] != factory_spec or prior["feature_contract"] != feature_contract:
            raise ContractError("confirmation encoder differs from train/selection")
    encoder = load_encoder_factory(factory_spec)(
        config=config["encoder"],
        source_root=Path(source_root),
        checkpoint_path=checkpoint,
        device=device,
    )
    if not callable(encoder):
        raise ContractError("encoder factory must return callable")
    paths, frames = data_paths(root), iter_frame_paths(requested, base=root)
    paths["latents"].mkdir(parents=True, exist_ok=True)
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        if any(file_sha256(path) != identity for identity, path in batch):
            raise ContractError("frame content differs from identity")
        values = validate_latents(encoder([path for _, path in batch]), batch=len(batch))
        for (identity, _path), latent in zip(batch, values, strict=True):
            with (paths["latents"] / f"{identity}.npy").open("wb") as handle:
                np.save(handle, latent, allow_pickle=False)
    receipt = {
        "protocol_id": config["protocol_id"],
        "splits": list(requested),
        "unique_frames": len(frames),
        "frame_set_sha256": hashlib.sha256(
            "\n".join(identity for identity, _path in frames).encode()
        ).hexdigest(),
        "latent_set_sha256": _latent_set_sha256(frames, root),
        "factory": factory_spec,
        "feature_contract": feature_contract,
        "checkpoint_grid_sha256": model_grid,
        "external_predictor_grid_sha256": predictor_grid,
        "scientific_config_sha256": scientific_config_sha256(config) if confirmation else None,
        "device_record": device,
    }
    destination = paths["audits"] / f"latent_cache_{'_'.join(requested)}.json"
    if confirmation and destination.exists() and json.loads(destination.read_text()) != receipt:
        raise ContractError("confirmation cache was already opened with another binding")
    write_json(destination, receipt)
    return receipt


def load_latent(identity: str, *, base: Path | None = None) -> np.ndarray:
    root = experiment_root() if base is None else Path(base)
    value = np.load(data_paths(root)["latents"] / f"{identity}.npy", allow_pickle=False)
    if value.shape != FEATURE_SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ContractError(f"invalid latent cache entry: {identity}")
    return value


def require_latent_receipt(splits: Iterable[str], *, base: Path | None = None) -> dict[str, Any]:
    root, requested = (experiment_root() if base is None else Path(base)), tuple(splits)
    path = data_paths(root)["audits"] / f"latent_cache_{'_'.join(requested)}.json"
    if not path.is_file():
        raise ContractError("missing latent receipt")
    receipt = json.loads(path.read_text())
    config = load_config(root / "config" / "experiment.json")
    frames = iter_frame_paths(requested, base=root)
    expected_digest = hashlib.sha256(
        "\n".join(identity for identity, _path in frames).encode()
    ).hexdigest()
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("splits") != list(requested)
        or receipt.get("frame_set_sha256") != expected_digest
    ):
        raise ContractError("latent receipt identity differs")
    for identity, _path in frames:
        load_latent(identity, base=root)
    if receipt.get("latent_set_sha256") != _latent_set_sha256(frames, root):
        raise ContractError("latent content differs from receipt")
    if requested == ("confirmation",):
        prior = require_latent_receipt(("train", "selection"), base=root)
        if (
            receipt.get("factory") != prior.get("factory")
            or receipt.get("feature_contract") != prior.get("feature_contract")
            or receipt.get("scientific_config_sha256") != scientific_config_sha256(config)
        ):
            raise ContractError("confirmation encoder/config differs")
    return receipt


def create_vjepa_encoder(
    *, config: dict[str, Any], source_root: Path, checkpoint_path: Path, device: str
) -> Callable[[list[Path]], np.ndarray]:
    """Reference V-JEPA 2.1 loader; a server may adapt only this backend."""

    import sys

    import torch
    from PIL import Image
    from torch.nn import functional
    from torchvision import transforms

    source = str(source_root.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from app.vjepa_2_1.models import vision_transformer as vm

    model = vm.vit_base(
        patch_size=16,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        n_output_distillation=1,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    key = str(config["checkpoint_key"])
    if key not in checkpoint:
        raise ContractError(f"checkpoint lacks {key}")
    state = {
        name.replace("module.", "").replace("backbone.", ""): value
        for name, value in checkpoint[key].items()
    }
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("V-JEPA weights did not load strictly")
    torch_device = torch.device(device)
    model.eval().to(torch_device).requires_grad_(False)
    transform = transforms.Compose(
        [
            transforms.Resize(384, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    def encode(paths: list[Path]) -> np.ndarray:
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        with torch.inference_mode():
            latent = model(torch.stack(images).unsqueeze(2).to(torch_device))
            if tuple(latent.shape[1:]) != (576, 768):
                raise ContractError(f"native encoder output differs: {tuple(latent.shape)}")
            spatial = latent.float().reshape(-1, 24, 24, 768).permute(0, 3, 1, 2)
            return (
                functional.adaptive_avg_pool2d(spatial, (7, 7))
                .permute(0, 2, 3, 1)
                .reshape(-1, 49, 768)
                .cpu()
                .numpy()
            )

    return encode
