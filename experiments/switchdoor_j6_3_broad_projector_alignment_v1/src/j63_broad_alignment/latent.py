from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .common import ContractError, read_json, read_jsonl, sha256_file, sha256_json
from .config import SPLITS, load_config
from .data import verify_data_receipt

FEATURE_SHAPE = (49, 768)


def expected_feature_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    encoder = config["encoder"]
    return {
        "schema_version": 1,
        "model_id": encoder["model_id"],
        "architecture": encoder["architecture"],
        "source_commit": encoder["source_commit"],
        "checkpoint_sha256": encoder["checkpoint_sha256"],
        "checkpoint_key": encoder["checkpoint_key"],
        "model_input_size": encoder["model_input_size"],
        "native_patch_grid": encoder["native_patch_grid"],
        "pool_grid": encoder["pool_grid"],
        "source_image": {"format": "PNG", "mode": "RGB", "size": [896, 896]},
        "preprocessing": {
            "implementation": "torchvision.transforms.Compose",
            "resize": {
                "size": 384,
                "semantics": "shorter_edge",
                "interpolation": "bilinear",
                "antialias": True,
            },
            "center_crop": [384, 384],
            "to_tensor": {
                "layout": "CHW_RGB",
                "input_range": [0, 255],
                "output_range": [0.0, 1.0],
                "dtype": "float32",
            },
            "normalize": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        },
        "encoder_call": {
            "mode": "single_observed_frame",
            "input_shape": ["B", 3, 1, 384, 384],
            "native_output_shape": ["B", 576, 768],
        },
        "pooling": {
            "implementation": "torch.nn.functional.adaptive_avg_pool2d",
            "input_dtype_and_device": "float32_cpu",
            "input_layout": "B_C_24_24",
            "output_grid": [7, 7],
            "flatten_order": "row_major_spatial_then_channel",
            "output_shape": ["B", 49, 768],
        },
        "output_shape": [49, 768],
        "cache_dtype": "float16",
        "cache_cast": "numpy_astype_float16_after_float32_cpu_pooling",
        "compatibility_reference": "switchdoor_j6_direct_observed_latent_sft_v1",
        "frozen": True,
    }


def _referenced_frames(data_dir: Path) -> set[str]:
    frames: set[str] = set()
    for split in SPLITS:
        for name in (f"alignment_{split}", f"rule_{split}"):
            for row in read_jsonl(data_dir / "public" / f"{name}.jsonl"):
                evidence = row.get("evidence") or row.get("history")
                if not isinstance(evidence, Mapping) or not isinstance(
                    evidence.get("frame_ids"), list
                ):
                    raise ContractError("public task has no frame sequence")
                frames.update(str(value) for value in evidence["frame_ids"])
    return frames


def _verify_upstream_binding(upstream_data: Path, receipt: Mapping[str, Any]) -> None:
    upstream = receipt.get("upstream")
    if not isinstance(upstream, Mapping):
        raise ContractError("J6.3 receipt lacks upstream identity")
    files = upstream.get("required_file_sha256")
    if not isinstance(files, Mapping):
        raise ContractError("J6.3 receipt lacks upstream file identities")
    for relative, digest in files.items():
        path = upstream_data / str(relative)
        if not path.is_file() or sha256_file(path) != digest:
            raise ContractError("upstream source changed after J6.3 derivation")


def audit_latent_cache(
    upstream_data: str | Path,
    data_dir: str | Path,
    latent_dir: str | Path,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = load_config() if config is None else dict(config)
    derived = Path(data_dir)
    cache = Path(latent_dir)
    receipt = verify_data_receipt(derived, cfg)
    _verify_upstream_binding(Path(upstream_data), receipt)
    contract = read_json(cache / "FEATURE_CONTRACT.json")
    if contract != expected_feature_contract(cfg):
        raise ContractError("latent feature contract differs")
    index = read_json(cache / "FEATURE_INDEX.json")
    if (
        index.get("schema_version") != 1
        or index.get("feature_shape") != [49, 768]
        or index.get("dtype") != "float16"
        or not isinstance(index.get("frame_feature_sha256"), Mapping)
    ):
        raise ContractError("latent feature index schema differs")
    registered = {
        str(frame_id): str(digest)
        for frame_id, digest in index["frame_feature_sha256"].items()
    }
    required = _referenced_frames(derived)
    if not required <= set(registered):
        raise ContractError("latent cache misses model-visible frames")
    for frame_id in sorted(required):
        path = cache / f"{frame_id}.npy"
        if not path.is_file() or sha256_file(path) != registered[frame_id]:
            raise ContractError("latent file is missing or differs from its index")
        value = np.load(path, allow_pickle=False, mmap_mode="r")
        if value.shape != FEATURE_SHAPE or value.dtype != np.dtype(np.float16):
            raise ContractError("latent shape or dtype differs")
        if not np.isfinite(value).all():
            raise ContractError("latent contains non-finite values")
    return {
        "required_frames": len(required),
        "feature_contract_sha256": sha256_json(contract),
        "feature_index_sha256": sha256_file(cache / "FEATURE_INDEX.json"),
        "complete_required_coverage": True,
    }


class LatentStore:
    def __init__(
        self,
        upstream_data: str | Path,
        data_dir: str | Path,
        latent_dir: str | Path,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.config = load_config() if config is None else dict(config)
        self.root = Path(latent_dir)
        self.audit = audit_latent_cache(
            upstream_data, data_dir, latent_dir, self.config
        )
        index = read_json(self.root / "FEATURE_INDEX.json")
        self.index = {
            str(frame_id): str(digest)
            for frame_id, digest in index["frame_feature_sha256"].items()
        }
        self._values: dict[str, np.ndarray] = {}

    @property
    def identity(self) -> str:
        return sha256_json(self.audit)

    def load(self, frame_id: str) -> np.ndarray:
        if frame_id not in self.index:
            raise ContractError(f"unknown latent frame: {frame_id}")
        if frame_id not in self._values:
            path = self.root / f"{frame_id}.npy"
            if sha256_file(path) != self.index[frame_id]:
                raise ContractError("latent changed after store initialization")
            value = np.load(path, allow_pickle=False)
            if value.shape != FEATURE_SHAPE or value.dtype != np.dtype(np.float16):
                raise ContractError("latent shape or dtype differs")
            if not np.isfinite(value).all():
                raise ContractError("latent contains non-finite values")
            self._values[frame_id] = value
        return self._values[frame_id]
