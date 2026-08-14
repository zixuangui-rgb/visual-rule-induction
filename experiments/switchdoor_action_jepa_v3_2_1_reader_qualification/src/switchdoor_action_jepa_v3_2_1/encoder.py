from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .config import ContractError, experiment_root, load_config, write_json
from .data import (
    data_paths,
    iter_native_frame_paths,
    iter_pooled_frame_paths,
    load_base_roots,
    verify_data,
)

NATIVE_SHAPE = (576, 768)
POOLED_SHAPE = (49, 768)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _state_dict_sha256(state: Mapping[str, Any]) -> str:
    import torch

    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ContractError("checkpoint state contains a non-tensor value")
        tensor = value.detach().cpu().contiguous()
        if (torch.is_floating_point(tensor) or torch.is_complex(tensor)) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ContractError("checkpoint state contains a non-finite tensor")
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ContractError("V-JEPA source root is not a readable Git checkout") from error


def load_encoder_factory(spec: str) -> Callable[..., Any]:
    try:
        module_name, function_name = spec.split(":", 1)
        factory = getattr(importlib.import_module(module_name), function_name)
    except (ValueError, ImportError, AttributeError) as error:
        raise ContractError("encoder factory must be importable as module:function") from error
    if not callable(factory):
        raise ContractError("encoder factory is not callable")
    return factory


def _pool_native(native: np.ndarray) -> np.ndarray:
    import torch
    from torch.nn import functional

    tensor = torch.as_tensor(native, dtype=torch.float32)
    spatial = tensor.reshape(-1, 24, 24, 768).permute(0, 3, 1, 2)
    return (
        functional.adaptive_avg_pool2d(spatial, (7, 7))
        .permute(0, 2, 3, 1)
        .reshape(-1, 49, 768)
        .cpu()
        .numpy()
    )


def validate_dual_grid(value: Any, *, batch: int) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(value, Mapping):
        native = value.get("tokens_24x24", value.get("native"))
        pooled = value.get("tokens_7x7", value.get("pooled"))
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        native, pooled = value
    else:
        native, pooled = value, None
    native_array = np.asarray(native)
    if native_array.shape != (batch, *NATIVE_SHAPE) or not np.issubdtype(
        native_array.dtype, np.floating
    ):
        raise ContractError(f"native encoder output must be [B,576,768], got {native_array.shape}")
    if not np.isfinite(native_array).all():
        raise ContractError("native encoder output is non-finite")
    canonical_pool = _pool_native(native_array)
    if pooled is None:
        pooled_array = canonical_pool
    else:
        pooled_array = np.asarray(pooled)
        if pooled_array.shape != (batch, *POOLED_SHAPE) or not np.issubdtype(
            pooled_array.dtype, np.floating
        ):
            raise ContractError("pooled encoder output must be [B,49,768]")
        if not np.isfinite(pooled_array).all():
            raise ContractError("pooled encoder output is non-finite")
        if not np.allclose(pooled_array.astype(np.float32), canonical_pool, atol=2e-5, rtol=2e-5):
            raise ContractError("pooled tokens differ from registered adaptive pooling")
    native_cached = native_array.astype(np.float16)
    pooled_cached = pooled_array.astype(np.float16)
    if not np.isfinite(native_cached).all() or not np.isfinite(pooled_cached).all():
        raise ContractError("encoder output overflows float16 cache")
    return native_cached, pooled_cached


def _latent_set_sha256(
    pooled_frames: list[tuple[str, Path]],
    native_frames: list[tuple[str, Path]],
    root: Path,
) -> dict[str, str]:
    paths = data_paths(root)
    result: dict[str, str] = {}
    for key, directory, frames in (
        ("7x7", paths["latents_7x7"], pooled_frames),
        ("24x24", paths["latents_24x24"], native_frames),
    ):
        digest = hashlib.sha256()
        for identity, _frame in frames:
            digest.update(identity.encode())
            digest.update(file_sha256(directory / f"{identity}.npy").encode())
        result[key] = digest.hexdigest()
    return result


def checkpoint_grid_sha256(checkpoint_dir: str | Path, config: Mapping[str, Any]) -> dict[str, str]:
    directory = Path(checkpoint_dir)
    expected = {
        f"{reader_id}/seed_{int(seed)}.pt"
        for reader_id in config["selection"]["candidate_readers"]
        for seed in config["training"]["seeds"]
    }
    observed = {
        str(path.relative_to(directory)) for path in directory.glob("*/seed_*.pt") if path.is_file()
    }
    if observed != expected:
        raise ContractError("reader checkpoint grid is incomplete")
    return {relative: file_sha256(directory / relative) for relative in sorted(expected)}


def external_v32_grid(
    checkpoint_dir: str | Path,
    config: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
    import torch

    binding = config["training"]["external_v3_2"]
    directory = Path(checkpoint_dir)
    result: dict[int, dict[str, Any]] = {}
    common_encoder: Any = None
    for raw_seed in config["training"]["seeds"]:
        seed = int(raw_seed)
        relative = str(binding["checkpoint_relative_template"]).format(seed=seed)
        path = directory / relative
        if not path.is_file():
            raise ContractError(f"missing external V3.2 checkpoint: {relative}")
        value = torch.load(path, map_location="cpu", weights_only=True)
        if (
            value.get("checkpoint_schema") != binding["required_checkpoint_schema"]
            or value.get("protocol_id") != binding["source_protocol_id"]
            or value.get("scientific_config_sha256") != binding["source_scientific_config_sha256"]
            or int(value.get("seed", -1)) != seed
        ):
            raise ContractError(f"external V3.2 identity differs for seed {seed}")
        predictor = value.get("predictor")
        dual_value = value.get("dual_value")
        if not isinstance(predictor, Mapping) or not isinstance(dual_value, Mapping):
            raise ContractError("external V3.2 checkpoint lacks frozen controller states")
        predictor_sha = _state_dict_sha256(predictor)
        if value.get("external_predictor_identity_sha256") != predictor_sha:
            raise ContractError("external predictor state identity differs")
        encoder = value.get("encoder_identity")
        if not isinstance(encoder, Mapping):
            raise ContractError("external V3.2 checkpoint lacks encoder identity")
        if common_encoder is None:
            common_encoder = encoder
        elif encoder != common_encoder:
            raise ContractError("external V3.2 seeds use different encoder identities")
        feature = encoder.get("feature_contract")
        current = config["encoder"]
        if not isinstance(feature, Mapping) or not (
            feature.get("model_id") == current["model_id"]
            and feature.get("architecture") == current["architecture"]
            and feature.get("source_commit") == current["source_commit"]
            and feature.get("checkpoint_key") == current["checkpoint_key"]
            and feature.get("checkpoint_sha256") == current["checkpoint_sha256"]
            and feature.get("model_input_size") == current["model_input_size"]
            and feature.get("native_patch_grid") == current["native_patch_grid"]
            and feature.get("pool_grid") == current["pooled_patch_grid"]
            and feature.get("output_shape") == current["pooled_output_shape"]
            and feature.get("cache_dtype") == current["cache_dtype"]
            and feature.get("frozen") is True
        ):
            raise ContractError("external V3.2 encoder feature contract differs")
        scale = float(value.get("residual_scale", float("nan")))
        if not np.isfinite(scale) or scale <= 0:
            raise ContractError("external residual_scale is invalid")
        result[seed] = {
            "path": str(path),
            "file_sha256": file_sha256(path),
            "encoder_identity": dict(encoder),
            "residual_scale": scale,
            "model_config": value.get("model_config"),
            "predictor": predictor,
            "dual_value": dual_value,
        }
    return result


def external_v32_grid_identity(grid: Mapping[int, Mapping[str, Any]]) -> dict[str, str]:
    return {str(seed): str(row["file_sha256"]) for seed, row in sorted(grid.items())}


def _selection_receipt_identity(
    path: str | Path,
    *,
    train_selection_receipt_sha256: str,
    checkpoint_dir: str | Path,
    config: Mapping[str, Any],
    base: Path,
) -> dict[str, str]:
    source = Path(path)
    if not source.is_file():
        raise ContractError("missing frozen selection receipt")
    value = json.loads(source.read_text(encoding="utf-8"))
    winner = value.get("winner_reader_id")
    if (
        value.get("protocol_id") != config["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256(config)
        or value.get("split") != "selection"
        or winner not in ("t7_repaired", "l7", "l24")
        or value.get("checkpoint_grid_sha256") != checkpoint_grid_sha256(checkpoint_dir, config)
        or value.get("latent_receipt_sha256") != train_selection_receipt_sha256
    ):
        raise ContractError("selection receipt identity differs before confirmation opening")
    # Import lazily to avoid a module-level encoder/evaluator cycle. This repeats
    # the canonical raw-row decision before any confirmation latent is exposed.
    from .evaluate import _validate_recorded_selection

    roots = sorted(str(row["root_id"]) for row in load_base_roots("selection", base=base))
    _validate_recorded_selection(value, config=config, roots=roots)
    return {"path_sha256": file_sha256(source), "winner_reader_id": str(winner)}


def cache_latents(
    *,
    factory_spec: str,
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str,
    batch_size: int,
    splits: Iterable[str] = ("train", "selection"),
    checkpoint_dir: str | Path | None = None,
    v32_checkpoint_dir: str | Path | None = None,
    selection_receipt: str | Path | None = None,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    requested = tuple(splits)
    if (
        batch_size <= 0
        or not requested
        or any(split not in ("train", "selection", "confirmation") for split in requested)
    ):
        raise ContractError("invalid cache split or batch size")
    confirmation = requested == ("confirmation",)
    if "confirmation" in requested and not confirmation:
        raise ContractError("confirmation must be cached separately after selection freeze")
    if confirmation and any(
        item is None for item in (checkpoint_dir, v32_checkpoint_dir, selection_receipt)
    ):
        raise ContractError(
            "confirmation cache requires frozen reader/controller/selection bindings"
        )
    verify_data(base=root, splits=requested)
    checkpoint = Path(checkpoint_path)
    if file_sha256(checkpoint) != config["encoder"]["checkpoint_sha256"]:
        raise ContractError("V-JEPA checkpoint differs from the registered identity")
    if _git_head(Path(source_root)) != config["encoder"]["source_commit"]:
        raise ContractError("V-JEPA source commit differs")
    feature_contract = dict(config["encoder"])
    model_grid = checkpoint_grid_sha256(checkpoint_dir, config) if confirmation else None
    v32_grid = (
        external_v32_grid_identity(external_v32_grid(v32_checkpoint_dir, config))
        if confirmation
        else None
    )
    train_selection_receipt_sha256: str | None = None
    if confirmation:
        prior = require_latent_receipt(("train", "selection"), base=root)
        prior_path = data_paths(root)["audits"] / "latent_cache_train_selection.json"
        train_selection_receipt_sha256 = file_sha256(prior_path)
        if (
            prior.get("factory") != factory_spec
            or prior.get("feature_contract") != feature_contract
        ):
            raise ContractError("confirmation encoder differs from train/selection")
    winner_identity = (
        _selection_receipt_identity(
            selection_receipt,
            train_selection_receipt_sha256=str(train_selection_receipt_sha256),
            checkpoint_dir=checkpoint_dir,
            config=config,
            base=root,
        )
        if confirmation
        else None
    )
    encoder = load_encoder_factory(factory_spec)(
        config=config["encoder"],
        source_root=Path(source_root),
        checkpoint_path=checkpoint,
        device=device,
    )
    if not callable(encoder):
        raise ContractError("encoder factory must return a callable")
    paths = data_paths(root)
    paths["latents_7x7"].mkdir(parents=True, exist_ok=True)
    paths["latents_24x24"].mkdir(parents=True, exist_ok=True)
    pooled_frames = iter_pooled_frame_paths(requested, base=root)
    native_frames = iter_native_frame_paths(requested, base=root)
    native_ids = {identity for identity, _path in native_frames}
    pooled_only = [row for row in pooled_frames if row[0] not in native_ids]

    # Factual WIN frames are encoded once and both token grids from that single
    # forward are retained. Query/controller frames retain pooled 7x7 tokens only.
    for start in range(0, len(native_frames), batch_size):
        batch = native_frames[start : start + batch_size]
        if any(file_sha256(path) != identity for identity, path in batch):
            raise ContractError("frame content differs from identity")
        native, pooled = validate_dual_grid(
            encoder([path for _identity, path in batch]),
            batch=len(batch),
        )
        for index, (identity, _path) in enumerate(batch):
            for directory, value in (
                (paths["latents_24x24"], native[index]),
                (paths["latents_7x7"], pooled[index]),
            ):
                with (directory / f"{identity}.npy").open("wb") as handle:
                    np.save(handle, value, allow_pickle=False)
    for start in range(0, len(pooled_only), batch_size):
        batch = pooled_only[start : start + batch_size]
        if any(file_sha256(path) != identity for identity, path in batch):
            raise ContractError("frame content differs from identity")
        _native, pooled = validate_dual_grid(
            encoder([path for _identity, path in batch]),
            batch=len(batch),
        )
        for index, (identity, _path) in enumerate(batch):
            with (paths["latents_7x7"] / f"{identity}.npy").open("wb") as handle:
                np.save(handle, pooled[index], allow_pickle=False)
    frame_digest = {
        "7x7": hashlib.sha256(
            "\n".join(identity for identity, _path in pooled_frames).encode()
        ).hexdigest(),
        "24x24": hashlib.sha256(
            "\n".join(identity for identity, _path in native_frames).encode()
        ).hexdigest(),
    }
    receipt = {
        "protocol_id": config["protocol_id"],
        "splits": list(requested),
        "unique_frames": {"7x7": len(pooled_frames), "24x24": len(native_frames)},
        "frame_set_sha256": frame_digest,
        "latent_set_sha256": _latent_set_sha256(pooled_frames, native_frames, root),
        "factory": factory_spec,
        "feature_contract": feature_contract,
        "scientific_config_sha256": scientific_config_sha256(config),
        "reader_checkpoint_grid_sha256": model_grid,
        "external_v32_grid_sha256": v32_grid,
        "selection_receipt": winner_identity,
        "train_selection_latent_receipt_sha256": train_selection_receipt_sha256,
        "device_record": device,
    }
    destination = paths["audits"] / f"latent_cache_{'_'.join(requested)}.json"
    if confirmation and destination.exists():
        prior_value = json.loads(destination.read_text(encoding="utf-8"))
        if prior_value != receipt:
            raise ContractError("confirmation cache was already opened with another binding")
    write_json(destination, receipt)
    return receipt


def load_dual_latent(identity: str, *, base: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    root = experiment_root() if base is None else Path(base)
    paths = data_paths(root)
    pooled = np.load(paths["latents_7x7"] / f"{identity}.npy", allow_pickle=False)
    native = np.load(paths["latents_24x24"] / f"{identity}.npy", allow_pickle=False)
    if (
        pooled.shape != POOLED_SHAPE
        or native.shape != NATIVE_SHAPE
        or pooled.dtype != np.float16
        or native.dtype != np.float16
        or not np.isfinite(pooled).all()
        or not np.isfinite(native).all()
    ):
        raise ContractError(f"invalid dual-grid cache entry: {identity}")
    return pooled, native


def require_latent_receipt(
    splits: Iterable[str],
    *,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    requested = tuple(splits)
    path = data_paths(root)["audits"] / f"latent_cache_{'_'.join(requested)}.json"
    if not path.is_file():
        raise ContractError("missing latent cache receipt")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    config = load_config(root / "config" / "experiment.json")
    pooled_frames = iter_pooled_frame_paths(requested, base=root)
    native_frames = iter_native_frame_paths(requested, base=root)
    expected_frames = {
        "7x7": hashlib.sha256(
            "\n".join(identity for identity, _path in pooled_frames).encode()
        ).hexdigest(),
        "24x24": hashlib.sha256(
            "\n".join(identity for identity, _path in native_frames).encode()
        ).hexdigest(),
    }
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("splits") != list(requested)
        or receipt.get("frame_set_sha256") != expected_frames
        or receipt.get("feature_contract") != config["encoder"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256(config)
    ):
        raise ContractError("latent receipt identity differs")
    paths = data_paths(root)
    for identity, _path in pooled_frames:
        value = np.load(paths["latents_7x7"] / f"{identity}.npy", allow_pickle=False)
        if value.shape != POOLED_SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
            raise ContractError(f"invalid pooled cache entry: {identity}")
    for identity, _path in native_frames:
        load_dual_latent(identity, base=root)
    if receipt.get("latent_set_sha256") != _latent_set_sha256(pooled_frames, native_frames, root):
        raise ContractError("latent cache content differs from receipt")
    if requested == ("confirmation",):
        prior = require_latent_receipt(("train", "selection"), base=root)
        prior_path = data_paths(root)["audits"] / "latent_cache_train_selection.json"
        if (
            receipt.get("factory") != prior.get("factory")
            or receipt.get("feature_contract") != prior.get("feature_contract")
            or receipt.get("train_selection_latent_receipt_sha256") != file_sha256(prior_path)
            or not receipt.get("reader_checkpoint_grid_sha256")
            or not receipt.get("external_v32_grid_sha256")
            or not receipt.get("selection_receipt")
        ):
            raise ContractError("confirmation cache lacks frozen pre-confirmation bindings")
    return receipt


def create_vjepa_encoder(
    *,
    config: Mapping[str, Any],
    source_root: Path,
    checkpoint_path: Path,
    device: str,
) -> Callable[[list[Path]], dict[str, np.ndarray]]:
    """Reference native-token V-JEPA loader; servers may adapt only this backend."""

    import sys

    import torch
    from PIL import Image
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

    def encode(paths: list[Path]) -> dict[str, np.ndarray]:
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        with torch.inference_mode():
            latent = model(torch.stack(images).unsqueeze(2).to(torch_device))
        if tuple(latent.shape[1:]) != NATIVE_SHAPE:
            raise ContractError(f"native encoder output differs: {tuple(latent.shape)}")
        native = latent.float().cpu().numpy()
        return {"tokens_24x24": native, "tokens_7x7": _pool_native(native)}

    return encode
