from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping

from .common import (
    ContractError,
    package_root,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    write_json,
)
from .config import load_config


FEATURE_SHAPE = (49, 768)
FEATURE_CONTRACT_NAME = "FEATURE_CONTRACT.json"
FEATURE_INDEX_NAME = "FEATURE_INDEX.json"


def feature_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    encoder = config["encoder"]
    return {
        "schema_version": 1,
        "model_id": encoder["model_id"],
        "source_commit": encoder["source_commit"],
        "checkpoint_sha256": encoder["checkpoint_sha256"],
        "checkpoint_key": encoder["checkpoint_key"],
        "model_input_size": encoder["model_input_size"],
        "native_patch_grid": encoder["native_patch_grid"],
        "pool_grid": encoder["pool_grid"],
        "output_shape": list(FEATURE_SHAPE),
        "cache_dtype": "float16",
        "pooling": "cpu_adaptive_average_pool_24x24_to_7x7",
    }


def validate_feature(path: str | Path) -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("feature validation requires numpy") from exc
    source = Path(path)
    try:
        value = np.load(source, allow_pickle=False)
    except Exception as exc:
        raise ContractError(f"could not load latent feature: {source}") from exc
    if value.shape != FEATURE_SHAPE or value.dtype != np.dtype(np.float16):
        raise ContractError(
            f"latent must be float16 {FEATURE_SHAPE}, got {value.dtype} {value.shape}"
        )
    if not np.isfinite(value).all():
        raise ContractError("latent contains non-finite values")
    return value


def _git_head(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError("could not resolve the V-JEPA source commit") from exc


def _verify_loaded_source_modules(source_root: Path, commit: str) -> int:
    """Compare only actually imported V-JEPA source files with the pinned commit."""

    resolved_root = source_root.resolve()
    checked: set[Path] = set()
    for module in tuple(sys.modules.values()):
        raw_path = getattr(module, "__file__", None)
        if not isinstance(raw_path, str):
            continue
        path = Path(raw_path)
        if path.suffix in {".pyc", ".pyo"}:
            path = path.with_suffix(".py")
        try:
            resolved = path.resolve()
            relative = resolved.relative_to(resolved_root)
        except (OSError, ValueError):
            continue
        if (
            resolved.suffix != ".py"
            or resolved in checked
            or not relative.parts
            or relative.parts[0] not in {"app", "src"}
        ):
            continue
        try:
            committed = subprocess.check_output(
                ["git", "-C", str(resolved_root), "show", f"{commit}:{relative.as_posix()}"],
                stderr=subprocess.PIPE,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ContractError(
                f"loaded V-JEPA source is not tracked at the pinned commit: {relative}"
            ) from exc
        if resolved.read_bytes() != committed:
            raise ContractError(
                f"loaded V-JEPA source differs from the pinned commit: {relative}"
            )
        checked.add(resolved)
    if not checked:
        raise ContractError("no loaded V-JEPA Python source files were verified")
    return len(checked)


def _load_vjepa(
    *,
    source_root: Path,
    checkpoint_path: Path,
    device_name: str,
    config: Mapping[str, Any],
) -> tuple[Any, Any, Any, Any]:
    encoder = config["encoder"]
    if _git_head(source_root) != encoder["source_commit"]:
        raise ContractError("V-JEPA source commit differs from the scientific config")
    if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != encoder[
        "checkpoint_sha256"
    ]:
        raise ContractError("V-JEPA checkpoint identity differs from the scientific config")
    try:
        import torch
        from torchvision import transforms
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("V-JEPA extraction requires torch and torchvision") from exc

    source = str(source_root.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    try:
        from app.vjepa_2_1.models import vision_transformer as vm
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("the configured V-JEPA source tree could not be imported") from exc
    if source_root.resolve() not in Path(vm.__file__).resolve().parents:
        raise ContractError("V-JEPA module resolved outside the configured source tree")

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
    _verify_loaded_source_modules(source_root, str(encoder["source_commit"]))
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    key = str(encoder["checkpoint_key"])
    if not isinstance(checkpoint, Mapping) or key not in checkpoint:
        raise ContractError(f"V-JEPA checkpoint lacks {key!r}")
    state = {
        name.replace("module.", "").replace("backbone.", ""): value
        for name, value in checkpoint[key].items()
    }
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("V-JEPA checkpoint did not strictly match the architecture")
    del state
    del checkpoint
    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_name)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    transform = transforms.Compose(
        [
            transforms.Resize(
                384, interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    return torch, model, transform, device


def _atomic_save_npy(path: Path, value: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.stem}.",
            suffix=".npy",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()


def extract_features(
    data_dir: str | Path,
    cache_dir: str | Path,
    *,
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str = "auto",
    batch_size: int = 16,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = load_config() if config is None else dict(config)
    if batch_size <= 0:
        raise ContractError("batch_size must be positive")
    data_root = Path(data_dir)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    expected_contract = feature_contract(cfg)
    contract_path = cache / FEATURE_CONTRACT_NAME
    if contract_path.exists():
        if read_json(contract_path) != expected_contract:
            raise ContractError("latent cache belongs to a different feature contract")
    else:
        if any(cache.glob("*.npy")):
            raise ContractError("unbound latent cache already contains .npy files")
        write_json(contract_path, expected_contract)

    frames = read_jsonl(data_root / "frames.jsonl")
    by_id: dict[str, dict[str, Any]] = {}
    for row in frames:
        frame_id = str(row["frame_id"])
        image_path = data_root / str(row["image_path"])
        if not image_path.is_file() or sha256_file(image_path) != frame_id:
            raise ContractError("frame image is missing or has the wrong identity")
        if frame_id in by_id:
            raise ContractError("duplicate frame ID in frames manifest")
        by_id[frame_id] = row

    index_path = cache / FEATURE_INDEX_NAME
    indexed: dict[str, str] = {}
    if index_path.exists():
        value = read_json(index_path)
        if (
            value.get("schema_version") != 1
            or value.get("feature_shape") != list(FEATURE_SHAPE)
            or value.get("dtype") != "float16"
            or not isinstance(value.get("frame_feature_sha256"), dict)
        ):
            raise ContractError("feature index contract differs")
        indexed = {str(key): str(digest) for key, digest in value["frame_feature_sha256"].items()}

    missing: list[dict[str, Any]] = []
    for frame_id, row in by_id.items():
        path = cache / f"{frame_id}.npy"
        if path.exists():
            validate_feature(path)
            digest = sha256_file(path)
            if frame_id in indexed and indexed[frame_id] != digest:
                raise ContractError("cached latent changed after indexing")
            indexed[frame_id] = digest
        else:
            missing.append(row)

    if missing:
        try:
            import numpy as np
            from PIL import Image
            import torch.nn.functional as functional
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("latent extraction dependencies are missing") from exc
        torch, model, transform, torch_device = _load_vjepa(
            source_root=Path(source_root),
            checkpoint_path=Path(checkpoint_path),
            device_name=device,
            config=cfg,
        )
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        with torch.inference_mode():
            for start in range(0, len(missing), batch_size):
                rows = missing[start : start + batch_size]
                images = []
                for row in rows:
                    path = data_root / str(row["image_path"])
                    with Image.open(path) as image:
                        image.load()
                        if image.format != "PNG" or image.mode != "RGB" or image.size != (896, 896):
                            raise ContractError("input image contract differs")
                        images.append(image.copy())
                inputs = torch.stack([transform(image) for image in images])
                latent = model(inputs.unsqueeze(2).to(torch_device))
                if (
                    not isinstance(latent, torch.Tensor)
                    or tuple(latent.shape[1:]) != (576, 768)
                    or not torch.isfinite(latent).all()
                ):
                    raise ContractError("V-JEPA output must be finite [B,576,768]")
                spatial = (
                    latent.detach()
                    .float()
                    .cpu()
                    .reshape(-1, 24, 24, 768)
                    .permute(0, 3, 1, 2)
                )
                pooled = (
                    functional.adaptive_avg_pool2d(spatial, (7, 7))
                    .permute(0, 2, 3, 1)
                    .reshape(-1, 49, 768)
                    .numpy()
                    .astype(np.float16)
                )
                if not np.isfinite(pooled).all():
                    raise ContractError("pooled latent became non-finite")
                for row, value in zip(rows, pooled, strict=True):
                    path = cache / f"{row['frame_id']}.npy"
                    _atomic_save_npy(path, value)
                    validate_feature(path)
                    indexed[str(row["frame_id"])] = sha256_file(path)
        # Catch helper modules that may have been imported lazily during forward.
        _verify_loaded_source_modules(
            Path(source_root), str(cfg["encoder"]["source_commit"])
        )

    write_json(
        index_path,
        {
            "schema_version": 1,
            "feature_shape": list(FEATURE_SHAPE),
            "dtype": "float16",
            "frame_feature_sha256": dict(sorted(indexed.items())),
        },
    )
    verified = verify_features(data_root, cache, cfg)
    return {
        "requested_frames": len(by_id),
        "new_features_extracted": len(missing),
        "verified_features": verified["verified_features"],
        "device_record": device,
        "performance_gate": None,
    }


def verify_features(
    data_dir: str | Path,
    cache_dir: str | Path,
    config: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    cfg = load_config() if config is None else dict(config)
    cache = Path(cache_dir)
    indexed = load_feature_registry(data_dir, cache, cfg)
    for frame_id in sorted(indexed):
        path = cache / f"{frame_id}.npy"
        validate_feature(path)
        if sha256_file(path) != indexed[frame_id]:
            raise ContractError("feature/index hash mismatch")
    return {"verified_features": len(indexed)}


def load_feature_registry(
    data_dir: str | Path,
    cache_dir: str | Path,
    config: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Bind a latent cache to the registered encoder and exact frame set.

    This is the lightweight preflight used by training/evaluation.  Individual
    `.npy` hashes, shape, dtype and finiteness are then checked when loaded.
    `audit-latents` performs the same checks eagerly for every frame.
    """

    cfg = load_config() if config is None else dict(config)
    data_root = Path(data_dir)
    cache = Path(cache_dir)
    if read_json(cache / FEATURE_CONTRACT_NAME) != feature_contract(cfg):
        raise ContractError("feature contract differs")
    index = read_json(cache / FEATURE_INDEX_NAME)
    if (
        index.get("schema_version") != 1
        or index.get("feature_shape") != list(FEATURE_SHAPE)
        or index.get("dtype") != "float16"
        or not isinstance(index.get("frame_feature_sha256"), Mapping)
    ):
        raise ContractError("feature index contract differs")
    indexed = {
        str(frame_id): str(digest)
        for frame_id, digest in index["frame_feature_sha256"].items()
    }
    if any(len(frame_id) != 64 or len(digest) != 64 for frame_id, digest in indexed.items()):
        raise ContractError("feature index identities are malformed")
    frame_ids = {
        str(row["frame_id"]) for row in read_jsonl(data_root / "frames.jsonl")
    }
    if set(indexed) != frame_ids:
        raise ContractError("feature index does not exactly cover the frame manifest")
    return indexed


def input_artifact_identity(
    data_dir: str | Path,
    cache_dir: str | Path,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Bind formal JSONL data and the exact latent registry without hashing PNGs twice."""

    cfg = load_config() if config is None else dict(config)
    data_root = Path(data_dir)
    cache = Path(cache_dir)
    receipt_path = data_root / "data_receipt.json"
    receipt = read_json(receipt_path)
    files = receipt.get("files")
    audit = receipt.get("audit")
    registered_source = package_root() / str(cfg["data"]["source_root_manifest"])
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != cfg["protocol_id"]
        or receipt.get("formal") is not True
        or receipt.get("performance_gate") is not None
        or not isinstance(files, Mapping)
        or not isinstance(audit, Mapping)
        or audit.get("formal") is not True
        or audit.get("source_roots") != cfg["data"]["source_root_counts"]
        or audit.get("split_roots") != cfg["data"]["rule_sft_root_counts"]
        or audit.get("split_tasks") != cfg["data"]["rule_sft_episode_counts"]
        or receipt.get("source_manifest_sha256") != sha256_file(registered_source)
    ):
        raise ContractError("formal data receipt is missing or invalid")
    actual_names = {
        path.relative_to(data_root).as_posix() for path in data_root.rglob("*.jsonl")
    }
    if set(files) != actual_names:
        raise ContractError("data receipt does not cover the exact JSONL artifact set")
    for name, metadata in files.items():
        relative = Path(str(name))
        if relative.is_absolute() or ".." in relative.parts or not isinstance(metadata, Mapping):
            raise ContractError("data receipt contains an unsafe or malformed file entry")
        path = data_root / relative
        if not path.is_file() or metadata.get("sha256") != sha256_file(path):
            raise ContractError("data JSONL differs from the formal receipt")
    load_feature_registry(data_root, cache, cfg)
    contract_path = cache / FEATURE_CONTRACT_NAME
    index_path = cache / FEATURE_INDEX_NAME
    return sha256_json(
        {
            "schema_version": 1,
            "protocol_id": cfg["protocol_id"],
            "data_receipt_sha256": sha256_file(receipt_path),
            "feature_contract_sha256": sha256_file(contract_path),
            "feature_index_sha256": sha256_file(index_path),
        }
    )
