from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import ContractError, read_json, sha256_file
from .config import load_config

FEATURE_SHAPE = (49, 768)


def _j6_latent_module() -> Any:
    try:
        from j6_direct_latent import latent
        from j6_direct_latent.config import load_config as load_j6_config
    except ImportError as exc:  # pragma: no cover - server integration path
        raise RuntimeError(
            "install the J6 package before loading observed latents"
        ) from exc
    return latent, load_j6_config()


class ObservedLatentStore:
    def __init__(self, data_dir: str | Path, latent_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.latent_dir = Path(latent_dir)
        j6_latent, j6_config = _j6_latent_module()
        registered_encoder = load_config()["upstream"]["encoder_contract"]
        actual_encoder = j6_config.get("encoder")
        if not isinstance(actual_encoder, dict) or any(
            actual_encoder.get(field) != registered_encoder[field]
            for field in (
                "model_id",
                "source_commit",
                "checkpoint_sha256",
                "pool_grid",
                "latent_shape",
                "cache_dtype",
            )
        ):
            raise ContractError("J6 observed latents use the wrong encoder contract")
        self._validator = j6_latent.validate_feature
        self.index = j6_latent.load_feature_registry(
            self.data_dir, self.latent_dir, j6_config
        )
        self.identity = j6_latent.input_artifact_identity(
            self.data_dir, self.latent_dir, j6_config
        )
        self._values: dict[str, Any] = {}

    def load(self, frame_id: str) -> Any:
        if frame_id not in self.index:
            raise ContractError(
                f"frame is absent from the J6 latent registry: {frame_id}"
            )
        if frame_id not in self._values:
            path = self.latent_dir / f"{frame_id}.npy"
            if not path.is_file() or sha256_file(path) != self.index[frame_id]:
                raise ContractError(
                    "observed latent identity differs from its J6 index"
                )
            self._values[frame_id] = self._validator(path)
        return self._values[frame_id]


def load_prediction_bundle(
    bundle_path: str | Path,
    receipt_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("prediction bundles require numpy") from exc
    bundle_source = Path(bundle_path)
    receipt = read_json(receipt_path)
    if receipt.get("bundle_sha256") != sha256_file(bundle_source):
        raise ContractError("prediction bundle differs from its receipt")
    try:
        raw = np.load(bundle_source, allow_pickle=False)
    except Exception as exc:
        raise ContractError("prediction bundle could not be loaded") from exc
    required = {"sample_ids", "q1_open", "q2_open", "q2_teacher"}
    if set(raw.files) != required:
        raise ContractError("prediction bundle arrays differ")
    sample_ids = [str(item) for item in raw["sample_ids"].tolist()]
    arrays = {name: raw[name] for name in ("q1_open", "q2_open", "q2_teacher")}
    if len(set(sample_ids)) != len(sample_ids):
        raise ContractError("prediction bundle sample IDs are duplicated")
    for name, value in arrays.items():
        if value.shape != (len(sample_ids), *FEATURE_SHAPE):
            raise ContractError(f"{name} shape differs")
        if value.dtype != np.dtype(np.float32) or not np.isfinite(value).all():
            raise ContractError(f"{name} must be finite float32")
    return {"sample_ids": sample_ids, **arrays}, receipt
