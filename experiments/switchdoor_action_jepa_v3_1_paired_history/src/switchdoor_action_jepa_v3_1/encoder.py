from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .config import ARM_IDS, SPLITS, ContractError, experiment_root, load_config, write_json
from .data import data_paths, iter_frame_paths, verify_data

FEATURE_SHAPE = (49, 768)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def scientific_config_sha256(config: dict[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def state_dict_sha256(state: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def encoder_identity_from_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    keys = ("factory", "feature_contract", "frame_set_sha256", "latent_set_sha256")
    if any(key not in receipt for key in keys):
        raise ContractError("latent receipt lacks encoder identity")
    return {key: receipt[key] for key in keys}


def _git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=path, check=True, capture_output=True, text=True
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


def checkpoint_grid_sha256(
    checkpoint_dir: str | Path,
    config: dict[str, Any],
    *,
    expected_residual_scale: float | None = None,
) -> dict[str, str]:
    import torch

    directory, result = Path(checkpoint_dir), {}
    predictor_by_seed: dict[int, str] = {}
    registered_scale: float | None = None
    expected_paths = {
        f"{arm}/seed_{int(seed)}.pt" for arm in ARM_IDS for seed in config["training"]["seeds"]
    }
    observed_paths = {str(path.relative_to(directory)) for path in directory.glob("*/seed_*.pt")}
    if observed_paths != expected_paths:
        raise ContractError("checkpoint arm/seed grid differs")
    config_sha = scientific_config_sha256(config)
    for relative in sorted(expected_paths):
        path = directory / relative
        value = torch.load(path, map_location="cpu", weights_only=True)
        arm, filename = relative.split("/")
        seed = int(filename.removeprefix("seed_").removesuffix(".pt"))
        if (
            value.get("checkpoint_schema") != "switchdoor-action-jepa-v3-1-v1"
            or value.get("protocol_id") != config["protocol_id"]
            or value.get("arm_id") != arm
            or value.get("seed") != seed
            or value.get("scientific_config_sha256") != config_sha
            or value.get("encoder_identity") is None
            or value.get("model_config") != config["model"]
            or value.get("training_config") != config["training"]
        ):
            raise ContractError(f"checkpoint identity differs: {relative}")
        predictor_identity = value.get("predictor_identity_sha256")
        if not isinstance(predictor_identity, str) or not predictor_identity:
            raise ContractError("checkpoint lacks predictor identity")
        if (
            not isinstance(value.get("predictor"), dict)
            or state_dict_sha256(value["predictor"]) != predictor_identity
        ):
            raise ContractError("predictor state differs from its bound identity")
        prior = predictor_by_seed.setdefault(seed, predictor_identity)
        if prior != predictor_identity:
            raise ContractError("the four arms do not share the same predictor within seed")
        scale = float(value.get("residual_scale", float("nan")))
        if not np.isfinite(scale) or scale <= 0:
            raise ContractError("checkpoint residual scale invalid")
        if registered_scale is None:
            registered_scale = scale
        if not np.isclose(scale, registered_scale, rtol=0, atol=1e-12):
            raise ContractError("the checkpoint grid does not share one residual scale")
        if expected_residual_scale is not None and not np.isclose(
            scale, expected_residual_scale, rtol=0, atol=1e-12
        ):
            raise ContractError("checkpoint residual scale differs from train latents")
        result[relative] = file_sha256(path)
    return result


def _latent_set_sha256(frames: list[tuple[str, Path]], root: Path) -> str:
    digest, latent_root = hashlib.sha256(), data_paths(root)["latents"]
    for identity, _ in frames:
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
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config, requested = load_config(root / "config" / "experiment.json"), tuple(splits)
    if batch_size <= 0 or not requested or any(split not in SPLITS for split in requested):
        raise ContractError("invalid cache split or batch size")
    confirmation = requested == ("confirmation",)
    if "confirmation" in requested and not confirmation:
        raise ContractError("cache confirmation separately after model freeze")
    if confirmation and checkpoint_dir is None:
        raise ContractError("confirmation cache requires frozen checkpoint grid")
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
            "source_commit",
            "checkpoint_sha256",
            "model_input_size",
            "native_patch_grid",
            "pool_grid",
            "output_shape",
            "frozen",
        )
    }
    feature_contract["cache_dtype"] = "float16"
    expected_scale = None
    if confirmation:
        from .data import PredictorTransitionDataset, residual_scale

        expected_scale = residual_scale(PredictorTransitionDataset("train", base=root))
    grid = (
        checkpoint_grid_sha256(checkpoint_dir, config, expected_residual_scale=expected_scale)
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
        for (identity, _), latent in zip(batch, values, strict=True):
            with (paths["latents"] / f"{identity}.npy").open("wb") as handle:
                np.save(handle, latent, allow_pickle=False)
    receipt = {
        "protocol_id": config["protocol_id"],
        "splits": list(requested),
        "unique_frames": len(frames),
        "frame_set_sha256": hashlib.sha256(
            "\n".join(identity for identity, _ in frames).encode()
        ).hexdigest(),
        "latent_set_sha256": _latent_set_sha256(frames, root),
        "factory": factory_spec,
        "feature_contract": feature_contract,
        "checkpoint_grid_sha256": grid,
        "residual_scale": expected_scale,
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
    receipt, config = json.loads(path.read_text()), load_config(root / "config" / "experiment.json")
    frames = iter_frame_paths(requested, base=root)
    expected_digest = hashlib.sha256(
        "\n".join(identity for identity, _ in frames).encode()
    ).hexdigest()
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("splits") != list(requested)
        or receipt.get("frame_set_sha256") != expected_digest
    ):
        raise ContractError("latent receipt identity differs")
    for identity, _ in frames:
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
    """Reference V-JEPA 2.1 loader; the server may adapt only this backend."""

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
