from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .config import SPLITS, ContractError, experiment_root, load_config, write_json
from .data import data_paths, iter_frame_paths

FEATURE_SHAPE = (49, 768)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def scientific_config_sha256(config: dict[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def encoder_identity_from_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Return the scientific encoder/cache facts bound into every checkpoint."""

    keys = ("factory", "feature_contract", "frame_set_sha256", "latent_set_sha256")
    if any(key not in receipt for key in keys):
        raise ContractError("train/selection latent receipt lacks encoder identity")
    return {key: receipt[key] for key in keys}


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
        module_name, function_name = spec.split(":", maxsplit=1)
        factory = getattr(importlib.import_module(module_name), function_name)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ContractError("encoder factory must be importable as module:function") from exc
    if not callable(factory):
        raise ContractError("encoder factory is not callable")
    return factory


def validate_latents(value: Any, *, batch: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (batch, *FEATURE_SHAPE):
        raise ContractError(f"encoder output must be [B,49,768], got {array.shape}")
    if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all():
        raise ContractError("encoder output must be finite floating point")
    with np.errstate(over="ignore"):
        cached = array.astype(np.float16)
    if not np.isfinite(cached).all():
        raise ContractError("encoder output overflows the float16 latent cache")
    return cached


def _latent_set_sha256(frames: list[tuple[str, Path]], root: Path) -> str:
    digest = hashlib.sha256()
    latent_root = data_paths(root)["latents"]
    for identity, _ in frames:
        digest.update(identity.encode("ascii"))
        digest.update(_file_sha256(latent_root / f"{identity}.npy").encode("ascii"))
    return digest.hexdigest()


def _checkpoint_grid(
    checkpoint_dir: str | Path,
    config: dict[str, Any],
    *,
    encoder_identity: dict[str, Any],
) -> dict[str, str]:
    import torch

    directory = Path(checkpoint_dir)
    expected = {f"seed_{int(seed)}.pt" for seed in config["training"]["seeds"]}
    observed = {path.name for path in directory.glob("seed_*.pt")}
    if observed != expected:
        raise ContractError("confirmation requires the registered checkpoint grid")
    result: dict[str, str] = {}
    config_sha = scientific_config_sha256(config)
    for name in sorted(expected):
        path = directory / name
        value = torch.load(path, map_location="cpu", weights_only=True)
        seed = int(name.removeprefix("seed_").removesuffix(".pt"))
        if (
            value.get("protocol_id") != config["protocol_id"]
            or value.get("seed") != seed
            or value.get("model_config") != config["model"]
            or value.get("training_config") != config["training"]
            or value.get("scientific_config_sha256") != config_sha
            or value.get("encoder_identity") != encoder_identity
        ):
            raise ContractError("confirmation checkpoint scientific identity differs")
        result[name] = _file_sha256(path)
    return result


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
    root = experiment_root() if base is None else base
    config = load_config(root / "config" / "experiment.json")
    requested = tuple(splits)
    if batch_size <= 0 or not requested or any(split not in SPLITS for split in requested):
        raise ContractError("latent cache split or batch size is invalid")
    confirmation = requested == ("confirmation",)
    if "confirmation" in requested and not confirmation:
        raise ContractError("cache confirmation separately after training")
    if confirmation and checkpoint_dir is None:
        raise ContractError("confirmation cache requires the frozen checkpoint grid")

    checkpoint = Path(checkpoint_path)
    if _file_sha256(checkpoint) != config["encoder"]["checkpoint_sha256"]:
        raise ContractError("V-JEPA checkpoint differs from config")
    if _git_head(Path(source_root)) != config["encoder"]["source_commit"]:
        raise ContractError("V-JEPA source commit differs from config")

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
    prior = None
    grid = None
    if confirmation:
        prior = require_latent_receipt(("train", "selection"), base=root)
        grid = _checkpoint_grid(
            checkpoint_dir,
            config,
            encoder_identity=encoder_identity_from_receipt(prior),
        )
        if prior["factory"] != factory_spec or prior["feature_contract"] != feature_contract:
            raise ContractError("confirmation encoder differs from train/selection")

    factory = load_encoder_factory(factory_spec)
    encoder = factory(
        config=config["encoder"],
        source_root=Path(source_root),
        checkpoint_path=checkpoint,
        device=device,
    )
    if not callable(encoder):
        raise ContractError("encoder factory must return a callable")

    paths = data_paths(root)
    paths["latents"].mkdir(parents=True, exist_ok=True)
    frames = iter_frame_paths(requested, base=root)
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        if any(_file_sha256(path) != identity for identity, path in batch):
            raise ContractError("PNG content differs from its frame identity")
        values = validate_latents(encoder([path for _, path in batch]), batch=len(batch))
        for (identity, _), latent in zip(batch, values, strict=True):
            with (paths["latents"] / f"{identity}.npy").open("wb") as handle:
                np.save(handle, latent, allow_pickle=False)

    frame_digest = hashlib.sha256(
        "\n".join(identity for identity, _ in frames).encode("utf-8")
    ).hexdigest()
    receipt = {
        "protocol_id": config["protocol_id"],
        "splits": list(requested),
        "unique_frames": len(frames),
        "frame_set_sha256": frame_digest,
        "latent_set_sha256": _latent_set_sha256(frames, root),
        "factory": factory_spec,
        "feature_contract": feature_contract,
        "checkpoint_grid_sha256": grid,
        "scientific_config_sha256": scientific_config_sha256(config) if confirmation else None,
        "device_record": device,
    }
    role = "_".join(requested)
    receipt_path = paths["audits"] / f"latent_cache_{role}.json"
    if confirmation and receipt_path.exists():
        existing = json.loads(receipt_path.read_text(encoding="utf-8"))
        if existing != receipt:
            raise ContractError("confirmation cache was already opened with another binding")
    write_json(receipt_path, receipt)
    return receipt


def load_latent(frame_identity: str, *, base: Path | None = None) -> np.ndarray:
    root = experiment_root() if base is None else base
    path = data_paths(root)["latents"] / f"{frame_identity}.npy"
    value = np.load(path, allow_pickle=False)
    if value.shape != FEATURE_SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ContractError(f"invalid latent cache entry: {path}")
    return value


def require_latent_receipt(splits: Iterable[str], *, base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    requested = tuple(splits)
    role = "_".join(requested)
    path = data_paths(root)["audits"] / f"latent_cache_{role}.json"
    if not path.is_file():
        raise ContractError(f"missing latent cache receipt for {role}")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    config = load_config(root / "config" / "experiment.json")
    expected_contract = {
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
    expected_contract["cache_dtype"] = "float16"
    frames = iter_frame_paths(requested, base=root)
    expected_frame_digest = hashlib.sha256(
        "\n".join(identity for identity, _ in frames).encode("utf-8")
    ).hexdigest()
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("splits") != list(requested)
        or receipt.get("unique_frames") != len(frames)
        or receipt.get("frame_set_sha256") != expected_frame_digest
        or receipt.get("feature_contract") != expected_contract
        or not isinstance(receipt.get("factory"), str)
        or not receipt.get("factory")
    ):
        raise ContractError(f"latent receipt identity differs for {role}")
    for identity, _ in frames:
        load_latent(identity, base=root)
    if receipt.get("latent_set_sha256") != _latent_set_sha256(frames, root):
        raise ContractError(f"latent content differs from its receipt for {role}")
    if requested == ("confirmation",):
        prior = require_latent_receipt(("train", "selection"), base=root)
        if receipt.get("factory") != prior.get("factory"):
            raise ContractError("confirmation encoder factory differs")
        if receipt.get("feature_contract") != prior.get("feature_contract"):
            raise ContractError("confirmation encoder feature contract differs")
        if receipt.get("scientific_config_sha256") != scientific_config_sha256(config):
            raise ContractError("confirmation scientific config differs")
    return receipt


def create_vjepa_encoder(
    *,
    config: dict[str, Any],
    source_root: Path,
    checkpoint_path: Path,
    device: str,
) -> Callable[[list[Path]], np.ndarray]:
    """Reference V-JEPA 2.1 loader; the server may adapt this factory only."""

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
        raise ContractError(f"checkpoint lacks {key!r}")
    state = {
        name.replace("module.", "").replace("backbone.", ""): value
        for name, value in checkpoint[key].items()
    }
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("V-JEPA weights did not load strictly")
    torch_device = torch.device(device)
    model.eval().to(torch_device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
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
        inputs = torch.stack(images).unsqueeze(2).to(torch_device)
        with torch.inference_mode():
            latent = model(inputs)
            if tuple(latent.shape[1:]) != (576, 768):
                raise ContractError(f"native V-JEPA output differs: {tuple(latent.shape)}")
            spatial = latent.float().reshape(-1, 24, 24, 768).permute(0, 3, 1, 2)
            pooled = functional.adaptive_avg_pool2d(spatial, (7, 7))
            return pooled.permute(0, 2, 3, 1).reshape(-1, 49, 768).cpu().numpy()

    return encode
