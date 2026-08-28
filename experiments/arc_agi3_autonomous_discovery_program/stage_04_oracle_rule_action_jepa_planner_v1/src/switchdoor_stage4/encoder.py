"""Frozen V-JEPA 2.1 adapter and content-addressed latent cache."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .config import SPLITS, load_config
from .contracts import ContractError, bytes_sha256, canonical_json_bytes
from .data import data_paths, read_jsonl, require_dataset_receipt

FEATURE_SHAPE = (49, 768)


def validate_latents(value: Any, *, batch: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (batch, *FEATURE_SHAPE):
        raise ContractError(f"encoder output must be [B,49,768], got {array.shape}")
    if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all():
        raise ContractError("encoder output must be finite floating point")
    return array.astype(np.float32, copy=False)


def load_encoder_factory(spec: str) -> Callable[..., Any]:
    try:
        module_name, function_name = spec.split(":", maxsplit=1)
        factory = getattr(importlib.import_module(module_name), function_name)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ContractError("encoder_factory must be importable as module:function") from exc
    if not callable(factory):
        raise ContractError("encoder_factory is not callable")
    return factory


def encoder_factory_source_sha256(spec: str) -> str:
    """Bind a latent cache to the source file that implemented its adapter."""

    factory = load_encoder_factory(spec)
    source = inspect.getsourcefile(factory)
    if source is None:
        raise ContractError("encoder factory must have a hashable Python source file")
    return _file_sha256(Path(source).resolve())


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"cannot hash file: {path}") from exc
    return digest.hexdigest()


def _git_head(path: str | Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(path),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError("V-JEPA source root is not a readable Git checkout") from exc


def _require_clean_model_tree(path: str | Path) -> None:
    """Dirty model code can change the registered representation at the same commit."""

    try:
        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=all",
                "--",
                "app/vjepa_2_1/models",
            ],
            cwd=Path(path),
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError("cannot audit the registered V-JEPA model source tree") from exc
    if status:
        raise ContractError("registered V-JEPA model source tree differs from its commit")


def create_vjepa_encoder(
    *,
    config: dict[str, Any],
    source_root: Path,
    checkpoint_path: Path,
    device: str,
) -> Callable[[list[Path]], np.ndarray]:
    """Reference loader; a server may adapt imports/batching without changing outputs."""

    import sys

    import torch
    from PIL import Image
    from torch.nn import functional
    from torchvision import transforms

    source = str(source_root.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from app.vjepa_2_1.models import vision_transformer as vm

    if source_root.resolve() not in Path(vm.__file__).resolve().parents:
        raise ContractError("V-JEPA module resolved outside the configured source tree")
    factory_kwargs = dict(config["model_factory_kwargs"])
    factory_kwargs["img_size"] = tuple(factory_kwargs["img_size"])
    model = vm.vit_base(**factory_kwargs)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    key = str(config["checkpoint_key"])
    if key not in checkpoint:
        raise ContractError(f"checkpoint lacks {key!r}")
    state = {
        name.replace("module.", "").replace("backbone.", ""): tensor
        for name, tensor in checkpoint[key].items()
    }
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("V-JEPA weights did not load strictly")
    torch_device = torch.device(device)
    model.eval().to(torch_device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    preprocess = config["preprocess"]
    if preprocess["resize_interpolation"] != "bilinear":
        raise ContractError("unsupported registered resize interpolation")
    transform = transforms.Compose(
        [
            transforms.Resize(
                int(preprocess["resize_short_side"]),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.CenterCrop(tuple(preprocess["center_crop"])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=tuple(preprocess["normalize_mean"]),
                std=tuple(preprocess["normalize_std"]),
            ),
        ]
    )

    def encode(paths: list[Path]) -> np.ndarray:
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(transform(image.convert(str(preprocess["convert_mode"]))))
        inputs = torch.stack(images).unsqueeze(2).to(torch_device)
        with torch.inference_mode():
            latent = model(inputs)
            if tuple(latent.shape[1:]) != (576, 768):
                raise ContractError(f"native V-JEPA output differs: {tuple(latent.shape)}")
            spatial = latent.float().reshape(-1, 24, 24, 768).permute(0, 3, 1, 2)
            pooled = functional.adaptive_avg_pool2d(spatial, (7, 7))
            return pooled.permute(0, 2, 3, 1).reshape(-1, 49, 768).cpu().numpy()

    return encode


def _feature_contract(config: dict[str, Any], *, source_commit: str, checkpoint_sha256: str) -> dict[str, Any]:
    encoder = config["encoder"]
    return {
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
    } | {"source_commit": source_commit, "checkpoint_sha256": checkpoint_sha256}


def cache_latents(
    split: str,
    artifact_root: str | Path,
    *,
    factory_spec: str,
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str,
    batch_size: int,
    confirmation_receipt: str | Path | None = None,
) -> dict[str, Any]:
    if split not in SPLITS or batch_size <= 0:
        raise ContractError("latent cache requires a valid split and positive batch size")
    if split == "confirmation":
        if confirmation_receipt is None:
            raise ContractError("confirmation latent cache requires the freeze receipt")
        from .freeze import validate_freeze_receipt

        validate_freeze_receipt(
            confirmation_receipt,
            artifact_root=artifact_root,
            require_checkpoints=True,
        )
    config = load_config()
    paths = data_paths(artifact_root)
    require_dataset_receipt(split, artifact_root)
    rows = read_jsonl(paths["transitions"] / f"{split}.jsonl")
    frame_ids = sorted(
        {
            str(row[key])
            for row in rows
            for key in ("current_frame_id", "next_frame_id")
        }
    )
    if not frame_ids:
        raise ContractError(f"{split} contains no frames")
    actual_checkpoint = _file_sha256(checkpoint_path)
    actual_commit = _git_head(source_root)
    encoder_config = config["encoder"]
    if actual_checkpoint != encoder_config["checkpoint_sha256"]:
        raise ContractError("V-JEPA checkpoint identity differs from the scientific config")
    if actual_commit != encoder_config["source_commit"]:
        raise ContractError("V-JEPA source commit differs from the scientific config")
    if encoder_config["source_model_tree_must_match_commit"]:
        _require_clean_model_tree(source_root)
    contract = _feature_contract(
        config,
        source_commit=actual_commit,
        checkpoint_sha256=actual_checkpoint,
    )
    factory_source_sha256 = encoder_factory_source_sha256(factory_spec)
    if split == "confirmation":
        train_receipt_path = paths["audits"] / "latent_cache_train.json"
        if not train_receipt_path.exists():
            raise ContractError("confirmation cache requires the train encoder receipt")
        train_receipt = json.loads(train_receipt_path.read_text(encoding="utf-8"))
        if (
            train_receipt.get("factory") != factory_spec
            or train_receipt.get("factory_source_sha256") != factory_source_sha256
            or train_receipt.get("feature_contract") != contract
        ):
            raise ContractError("confirmation encoder differs from the training encoder")
    factory = load_encoder_factory(factory_spec)
    encoder = factory(
        config=encoder_config,
        source_root=Path(source_root),
        checkpoint_path=Path(checkpoint_path),
        device=device,
    )
    if not callable(encoder):
        raise ContractError("encoder factory must return a callable")
    paths["latents"].mkdir(parents=True, exist_ok=True)
    for start in range(0, len(frame_ids), batch_size):
        identities = frame_ids[start : start + batch_size]
        frame_paths = [paths["frames"] / f"{identity}.png" for identity in identities]
        if any(not path.is_file() or bytes_sha256(path.read_bytes()) != identity for identity, path in zip(identities, frame_paths, strict=True)):
            raise ContractError("content-addressed PNG frame is missing or corrupt")
        values = validate_latents(encoder(frame_paths), batch=len(frame_paths)).astype(np.float16)
        if not np.isfinite(values).all():
            raise ContractError("float16 latent cache overflowed")
        for identity, value in zip(identities, values, strict=True):
            destination = paths["latents"] / f"{identity}.npy"
            if destination.exists():
                prior = np.load(destination, allow_pickle=False)
                if prior.shape != FEATURE_SHAPE or prior.dtype != np.float16 or not np.array_equal(prior, value):
                    raise ContractError("existing latent cache entry differs from this encoder")
                continue
            with destination.open("wb") as handle:
                np.save(handle, value, allow_pickle=False)
    digest = hashlib.sha256()
    for identity in frame_ids:
        digest.update(identity.encode("ascii"))
        digest.update(b"\0")
        digest.update(_file_sha256(paths["latents"] / f"{identity}.npy").encode("ascii"))
        digest.update(b"\n")
    receipt = {
        "protocol_id": config["protocol_id"],
        "split": split,
        "unique_frames": len(frame_ids),
        "frame_set_sha256": bytes_sha256("\n".join(frame_ids).encode("ascii")),
        "latent_set_sha256": digest.hexdigest(),
        "feature_contract": contract,
        "factory": factory_spec,
        "factory_source_sha256": factory_source_sha256,
        "cache_dtype": "float16",
        "device_record": device,
        "source_root_record": str(Path(source_root).resolve()),
        "checkpoint_path_record": str(Path(checkpoint_path).resolve()),
    }
    destination = paths["audits"] / f"latent_cache_{split}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ContractError(f"refusing to overwrite {split} latent-cache receipt")
    destination.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


def load_latent(frame_id: str, artifact_root: str | Path) -> np.ndarray:
    path = data_paths(artifact_root)["latents"] / f"{frame_id}.npy"
    try:
        value = np.load(path, allow_pickle=False)
    except OSError as exc:
        raise ContractError(f"missing latent: {frame_id}") from exc
    if value.shape != FEATURE_SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ContractError(f"invalid latent cache entry: {frame_id}")
    return value


def require_latent_receipt(split: str, artifact_root: str | Path) -> dict[str, Any]:
    if split not in SPLITS:
        raise ContractError(f"unknown latent split: {split}")
    paths = data_paths(artifact_root)
    receipt_path = paths["audits"] / f"latent_cache_{split}.json"
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"missing latent-cache receipt for {split}") from exc
    config = load_config()
    expected_contract = _feature_contract(
        config,
        source_commit=str(config["encoder"]["source_commit"]),
        checkpoint_sha256=str(config["encoder"]["checkpoint_sha256"]),
    )
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("split") != split
        or receipt.get("feature_contract") != expected_contract
        or not isinstance(receipt.get("factory"), str)
        or not receipt["factory"]
        or receipt.get("factory_source_sha256")
        != encoder_factory_source_sha256(str(receipt.get("factory")))
    ):
        raise ContractError(f"{split} latent-cache binding changed")
    rows = read_jsonl(paths["transitions"] / f"{split}.jsonl")
    frame_ids = sorted(
        {
            str(row[key])
            for row in rows
            for key in ("current_frame_id", "next_frame_id")
        }
    )
    if (
        receipt.get("unique_frames") != len(frame_ids)
        or receipt.get("frame_set_sha256")
        != bytes_sha256("\n".join(frame_ids).encode("ascii"))
    ):
        raise ContractError(f"{split} latent frame set changed")
    digest = hashlib.sha256()
    for identity in frame_ids:
        load_latent(identity, artifact_root)
        digest.update(identity.encode("ascii"))
        digest.update(b"\0")
        digest.update(_file_sha256(paths["latents"] / f"{identity}.npy").encode("ascii"))
        digest.update(b"\n")
    if receipt.get("latent_set_sha256") != digest.hexdigest():
        raise ContractError(f"{split} latent cache changed after encoding")
    return receipt


__all__ = [
    "FEATURE_SHAPE",
    "cache_latents",
    "create_vjepa_encoder",
    "encoder_factory_source_sha256",
    "load_encoder_factory",
    "load_latent",
    "require_latent_receipt",
    "validate_latents",
]
