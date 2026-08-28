"""Balanced V-JEPA state-probe training for Switch-Door J0.5 v2.

The module changes one scientific component relative to J0.5 v1: the probe
training distribution.  It deliberately preserves the frozen V-JEPA encoder,
its final 24x24 patch output, CPU adaptive-average pooling to 7x7, the
``Linear(768, 7)`` readout, joint door decoding, the five-term loss, optimizer
settings, and the three probe seeds.

Information roles are kept separate by construction:

* optimization opens only ``probe_train``;
* checkpoint selection opens only ``probe_selection``;
* ``probe_confirmation`` has separate extraction/evaluation commands that
  require the already-written probe artifact manifest.

Runtime paths, device choice, and extraction batch size are engineering
choices.  Model identity, data roles, training objective, and selection rule
are scientific contracts and are validated here.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence


GRID_SIZE = 7
POOL_GRID = (7, 7)
NATIVE_PATCH_GRID = (24, 24)
FEATURE_DIM = 768
OUTPUT_CHANNELS = 7
EXPECTED_IMAGE_SIZE = (896, 896)
MODEL_INPUT_SIZE = 384
PROBE_SEEDS = (2026072901, 2026072902, 2026072903)
LEGACY_V1_HEAD_SHA256 = {
    2026072901: (
        "ad6a95b341214b5be7f614e5d133797c2475ffa8242eba5e15f2af00ccf5909a"
    ),
    2026072902: (
        "f215f9e049200a62275573daa4ba9a4369a6d88d9fc175414ea2dab2db50500e"
    ),
    2026072903: (
        "9698ffea48227d88c3e4af1bcd75ef7c25dbeedfa9504e8d25609db125f03872"
    ),
}
VJEPA_SOURCE_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
VJEPA_CHECKPOINT_SHA256 = (
    "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
)
VJEPA_CHECKPOINT_KEY = "ema_encoder"
SPLIT_ROLES = ("probe_train", "probe_selection", "probe_confirmation")
PRESELECTION_SPLITS = ("probe_train", "probe_selection")
POSITION_FIELDS = (
    "agent_position",
    "red_switch_position",
    "blue_switch_position",
    "red_door_position",
    "blue_door_position",
)
STATE_FIELDS = ("red_door_state", "blue_door_state")
LABEL_FIELDS = (
    "agent_position",
    "red_switch_position",
    "blue_switch_position",
    "red_door_position",
    "red_door_state",
    "blue_door_position",
    "blue_door_state",
)
METRIC_FIELDS = LABEL_FIELDS + ("state_exact",)
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ProbeContractError(ValueError):
    """A scientific input or probe-training contract was violated."""


class FeatureIdentityError(ProbeContractError):
    """A cached feature was produced by a different feature contract."""


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ProbeContractError(f"{path} must contain one JSON object")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ProbeContractError(f"{path}:{line_number} is blank")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ProbeContractError(
                    f"{path}:{line_number} must contain one JSON object"
                )
            rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def require_scientific_freeze(experiment_root: Path) -> dict[str, Any]:
    """Require and verify the shared J0.5 scientific freeze."""

    from .freeze import verify_scientific_freeze

    path = experiment_root / "artifacts" / "scientific_freeze.json"
    if not path.is_file():
        raise ProbeContractError(
            "probe_confirmation is unavailable before scientific_freeze.json"
        )
    try:
        return verify_scientific_freeze(experiment_root, path)
    except Exception as exc:
        raise ProbeContractError(
            "scientific freeze verification failed"
        ) from exc


def _canonical_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ProbeContractError(f"{label} must be a lower-case SHA-256")
    return value


def _safe_relative_path(value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ProbeContractError(f"{label} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ProbeContractError(f"{label} must be a safe relative path")
    return path


def _training_plan(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("probe_training")
    if not isinstance(value, Mapping):
        raise ProbeContractError("config.probe_training must be an object")
    return value


def _training_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = _training_plan(config).get("probe")
    if not isinstance(value, Mapping):
        raise ProbeContractError("config.probe_training.probe must be an object")
    return value


def _observer_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = config.get("visual_observer")
    if not isinstance(value, Mapping):
        raise ProbeContractError("config.visual_observer must be an object")
    return value


def validate_training_config(config: Mapping[str, Any]) -> None:
    """Validate the fixed scientific comparison against the J0.5 v1 path."""

    if config.get("protocol_id") != (
        "switchdoor-vjepa-oracle-bridge-v2-balanced-probe"
    ):
        raise ProbeContractError("unexpected J0.5 v2 protocol ID")
    observer = _observer_config(config)
    training = _training_config(config)
    encoder = observer.get("encoder")
    if not isinstance(encoder, Mapping):
        raise ProbeContractError("visual_observer.encoder must be an object")
    checks = {
        "visual_observer.visual_condition_id": (
            observer.get("visual_condition_id"),
            "r896__salient__operational",
        ),
        "visual_observer.renderer_id": (
            observer.get("renderer_id"),
            "switchdoor-salient-native-v1",
        ),
        "visual_observer.render_resolution": (
            observer.get("render_resolution"),
            EXPECTED_IMAGE_SIZE[0],
        ),
        "visual_observer.model_input_size": (
            observer.get("model_input_size"),
            MODEL_INPUT_SIZE,
        ),
        "visual_observer.native_patch_grid": (
            tuple(observer.get("native_patch_grid", ())),
            NATIVE_PATCH_GRID,
        ),
        "visual_observer.fixed_pool_grid": (
            tuple(observer.get("fixed_pool_grid", ())),
            POOL_GRID,
        ),
        "visual_observer.pool_device": (observer.get("pool_device"), "cpu"),
        "visual_observer.feature_cache_dtype": (
            observer.get("feature_cache_dtype"),
            "float16",
        ),
        "encoder.source_commit": (
            encoder.get("source_commit"),
            VJEPA_SOURCE_COMMIT,
        ),
        "encoder.checkpoint_sha256": (
            encoder.get("checkpoint_sha256"),
            VJEPA_CHECKPOINT_SHA256,
        ),
        "encoder.checkpoint_key": (
            encoder.get("checkpoint_key"),
            VJEPA_CHECKPOINT_KEY,
        ),
        "encoder.image_temporal_size": (
            encoder.get("image_temporal_size"),
            1,
        ),
        "encoder.frozen": (encoder.get("frozen"), True),
        "encoder.model_id": (
            encoder.get("model_id"),
            "facebookresearch/vjepa2_1_vit_base_384",
        ),
        "encoder.architecture": (
            encoder.get("architecture"),
            "ViT-B/16",
        ),
        "probe_training.type": (
            training.get("type"),
            "shared_spatial_linear",
        ),
        "probe_training.input_dim": (
            training.get("input_dim"),
            FEATURE_DIM,
        ),
        "probe_training.output_channels": (
            training.get("output_channels"),
            OUTPUT_CHANNELS,
        ),
        "probe_training.door_target": (
            training.get("door_target"),
            "joint_position_x_binary_state",
        ),
        "probe_training.optimizer": (training.get("optimizer"), "AdamW"),
        "probe_training.learning_rate": (
            training.get("learning_rate"),
            0.03,
        ),
        "probe_training.weight_decay": (
            training.get("weight_decay"),
            0.0001,
        ),
        "probe_training.steps": (training.get("steps"), 200),
        "probe_training.selection_check_every_steps": (
            training.get("selection_check_every_steps"),
            10,
        ),
        "probe_training.selection_split": (
            training.get("selection_split"),
            "probe_selection",
        ),
        "probe_training.selection_metric": (
            training.get("selection_metric"),
            "group_macro_state_exact",
        ),
        "probe_training.selection_tie_break": (
            training.get("selection_tie_break"),
            "earliest_step",
        ),
        "probe_training.group_equal_weighted_training": (
            training.get("group_equal_weighted_training"),
            True,
        ),
        "probe_training.loss": (
            training.get("loss"),
            "sum_of_agent_switch_position_and_joint_door_cross_entropies",
        ),
        "execution_policy.performance_gate": (
            config.get("execution_policy", {}).get("performance_gate"),
            False,
        ),
    }
    differences = [
        f"{label}: expected {expected!r}, got {actual!r}"
        for label, (actual, expected) in checks.items()
        if actual != expected
    ]
    if differences:
        raise ProbeContractError(
            "probe comparison no longer matches J0.5 v1:\n"
            + "\n".join(differences)
        )
    if tuple(training.get("seeds", ())) != PROBE_SEEDS:
        raise ProbeContractError(f"probe seeds must be exactly {PROBE_SEEDS}")
    plan = _training_plan(config)
    expected_roots = plan.get("expected_root_counts")
    if expected_roots != {
        "probe_train": 512,
        "probe_selection": 128,
        "probe_confirmation": 128,
    }:
        raise ProbeContractError("expected_root_counts differs from protocol")
    expected_images = plan.get("expected_images_per_root")
    if expected_images != {
        "probe_train": 6,
        "probe_selection": 6,
        "probe_confirmation": 8,
    }:
        raise ProbeContractError(
            "expected_images_per_root differs from protocol"
        )
    if plan.get("expected_image_counts") != {
        "probe_train": 3072,
        "probe_selection": 768,
        "probe_confirmation": 1024,
    }:
        raise ProbeContractError("expected_image_counts differs from protocol")
    legacy = plan.get("legacy_paired_control")
    if not isinstance(legacy, Mapping):
        raise ProbeContractError("legacy_paired_control must be an object")
    if legacy.get("may_enter_v2_closed_loop") is not False:
        raise ProbeContractError("legacy v1 heads must not enter the v2 bridge")
    heads = legacy.get("heads")
    if not isinstance(heads, list) or [
        row.get("seed") for row in heads
    ] != list(PROBE_SEEDS):
        raise ProbeContractError("legacy v1 head seed set/order differs")
    for row in heads:
        seed = int(row["seed"])
        legacy_path = row.get("path")
        if (
            not isinstance(legacy_path, str)
            or not legacy_path
            or Path(legacy_path).is_absolute()
        ):
            raise ProbeContractError(
                "legacy head path must be a non-empty relative path"
            )
        if row.get("sha256") != LEGACY_V1_HEAD_SHA256[seed]:
            raise ProbeContractError(
                f"legacy v1 head identity differs for seed {seed}"
            )


def manifest_path(experiment_root: Path, split: str) -> Path:
    if split not in SPLIT_ROLES:
        raise ProbeContractError(f"unknown split role: {split}")
    return experiment_root / "data" / "manifests" / f"{split}.jsonl"


def _validated_label(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProbeContractError(f"{field} must be an integer")
    if field in POSITION_FIELDS and not 0 <= value < GRID_SIZE * GRID_SIZE:
        raise ProbeContractError(f"{field} must lie in 0..48")
    if field in STATE_FIELDS and value not in (0, 1):
        raise ProbeContractError(f"{field} must be 0 or 1")
    return value


def validate_manifest(
    experiment_root: Path,
    split: str,
    *,
    verify_images: bool = True,
) -> list[dict[str, Any]]:
    """Validate one self-contained balanced-probe manifest."""

    path = manifest_path(experiment_root, split)
    rows = _read_jsonl(path)
    if not rows:
        raise ProbeContractError(f"{split} manifest is empty")
    sample_ids: set[str] = set()
    for index, row in enumerate(rows):
        where = f"{path}:{index + 1}"
        required = {
            "sample_id",
            "split",
            "root_id",
            "orbit_hash",
            "context",
            "image_path",
            "labels",
        }
        missing = required - set(row)
        if missing:
            raise ProbeContractError(f"{where} missing fields {sorted(missing)}")
        sample_id = _canonical_sha256(
            row["sample_id"], label=f"{where}.sample_id"
        )
        if sample_id in sample_ids:
            raise ProbeContractError(
                f"{split} contains duplicate PNG/sample {sample_id}"
            )
        sample_ids.add(sample_id)
        if row["split"] != split:
            raise ProbeContractError(f"{where}.split differs from its file")
        for field in ("root_id", "context"):
            if not isinstance(row[field], str) or not row[field]:
                raise ProbeContractError(f"{where}.{field} must be non-empty")
        _canonical_sha256(
            row["orbit_hash"], label=f"{where}.orbit_hash"
        )
        labels = row["labels"]
        if not isinstance(labels, Mapping) or set(labels) != set(LABEL_FIELDS):
            raise ProbeContractError(
                f"{where}.labels must contain exactly {LABEL_FIELDS}"
            )
        for field in LABEL_FIELDS:
            _validated_label(labels[field], field=f"{where}.labels.{field}")
        relative = _safe_relative_path(
            row["image_path"], label=f"{where}.image_path"
        )
        if verify_images:
            image_path = experiment_root / relative
            if not image_path.is_file():
                raise ProbeContractError(f"{where} image is missing")
            payload = image_path.read_bytes()
            if not payload.startswith(_PNG_SIGNATURE):
                raise ProbeContractError(f"{where} image is not PNG")
            if sha256_bytes(payload) != sample_id:
                raise ProbeContractError(
                    f"{where} sample_id differs from PNG SHA-256"
                )
    return rows


def audit_manifests(
    experiment_root: Path,
    splits: Sequence[str],
    *,
    verify_images: bool = True,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate manifests and prohibit sample/root/orbit leakage."""

    if not splits or len(set(splits)) != len(splits):
        raise ProbeContractError("splits must be non-empty and unique")
    unknown = set(splits) - set(SPLIT_ROLES)
    if unknown:
        raise ProbeContractError(f"unknown split roles: {sorted(unknown)}")
    if "probe_confirmation" in splits:
        require_scientific_freeze(experiment_root)
    owners: dict[str, dict[str, str]] = {
        "sample_id": {},
        "root_id": {},
        "orbit_hash": {},
    }
    summary: dict[str, Any] = {}
    for split in splits:
        rows = validate_manifest(
            experiment_root, split, verify_images=verify_images
        )
        summary[split] = {
            "samples": len(rows),
            "roots": len({str(row["root_id"]) for row in rows}),
            "orbits": len({str(row["orbit_hash"]) for row in rows}),
            "contexts": dict(
                sorted(Counter(str(row["context"]) for row in rows).items())
            ),
        }
        if config is not None:
            plan = _training_plan(config)
            expected_roots = int(plan["expected_root_counts"][split])
            expected_per_root = int(
                plan["expected_images_per_root"][split]
            )
            counts = Counter(str(row["root_id"]) for row in rows)
            if len(counts) != expected_roots:
                raise ProbeContractError(
                    f"{split} has {len(counts)} roots, expected {expected_roots}"
                )
            wrong = {
                root: count
                for root, count in counts.items()
                if count != expected_per_root
            }
            if wrong:
                raise ProbeContractError(
                    f"{split} does not contain exactly {expected_per_root} "
                    "images per root"
                )
        for key, per_key_owner in owners.items():
            for value in {str(row[key]) for row in rows}:
                previous = per_key_owner.setdefault(value, split)
                if previous != split:
                    raise ProbeContractError(
                        f"{key} crosses {previous} and {split}: {value}"
                    )
    return {
        "status": "PASS",
        "splits": summary,
        "cross_split_sample_overlap": 0,
        "cross_split_root_overlap": 0,
        "cross_split_orbit_overlap": 0,
        "performance_gate_applied": False,
    }


def feature_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the exact identity of one cached pooled feature."""

    validate_training_config(config)
    observer = _observer_config(config)
    encoder = observer["encoder"]
    return {
        "encoder_model_id": encoder.get("model_id"),
        "encoder_architecture": encoder.get("architecture"),
        "source_commit": encoder["source_commit"],
        "checkpoint_sha256": encoder["checkpoint_sha256"],
        "checkpoint_key": encoder["checkpoint_key"],
        "feature_layer": "final_encoder_patch_output",
        "image_temporal_size": encoder["image_temporal_size"],
        "image_contract": {
            "mode": "RGB",
            "size": list(EXPECTED_IMAGE_SIZE),
            "encoding": "PNG",
        },
        "preprocess": {
            "resize": MODEL_INPUT_SIZE,
            "center_crop": MODEL_INPUT_SIZE,
            "interpolation": "bilinear",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "native_patch_grid": list(NATIVE_PATCH_GRID),
        "pool": "adaptive_average_2d",
        "pool_grid": list(POOL_GRID),
        "pool_device": "cpu",
        "cache_dtype": "float16",
        "feature_shape": [POOL_GRID[0] * POOL_GRID[1], FEATURE_DIM],
    }


def feature_contract_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        feature_contract(config),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256_bytes(payload)


def ensure_feature_cache_contract(
    cache_dir: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Initialize or verify the per-image feature-cache identity."""

    contract = feature_contract(config)
    metadata = {
        "schema_version": 1,
        "feature_contract_sha256": feature_contract_sha256(config),
        "feature_contract": contract,
    }
    path = cache_dir / "FEATURE_CONTRACT.json"
    if path.is_file():
        existing = _read_json(path)
        if existing != metadata:
            raise FeatureIdentityError(
                "feature cache belongs to a different encoder/preprocess/pool "
                "contract; use a separate cache directory"
            )
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _write_json(path, metadata)
    return metadata


def _git_head(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ProbeContractError(
            "could not resolve the V-JEPA source commit"
        ) from exc


def _load_vjepa(
    *,
    source_root: Path,
    checkpoint_path: Path,
    device_name: str,
):
    """Load the same frozen V-JEPA 2.1 encoder path used in J0.5 v1."""

    if _git_head(source_root) != VJEPA_SOURCE_COMMIT:
        raise ProbeContractError("V-JEPA source commit differs from protocol")
    if sha256_file(checkpoint_path) != VJEPA_CHECKPOINT_SHA256:
        raise ProbeContractError("V-JEPA checkpoint SHA-256 differs")
    try:
        import torch
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError(
            "feature extraction requires torch and torchvision"
        ) from exc
    source = str(source_root.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from app.vjepa_2_1.models import vision_transformer as vm

    if source_root.resolve() not in Path(vm.__file__).resolve().parents:
        raise ProbeContractError(
            "imported V-JEPA code lies outside the validated source checkout"
        )
    model = vm.vit_base(
        patch_size=16,
        img_size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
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
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if (
        not isinstance(checkpoint, Mapping)
        or VJEPA_CHECKPOINT_KEY not in checkpoint
    ):
        raise ProbeContractError(
            f"checkpoint lacks {VJEPA_CHECKPOINT_KEY!r}"
        )
    state = {
        key.replace("module.", "").replace("backbone.", ""): value
        for key, value in checkpoint[VJEPA_CHECKPOINT_KEY].items()
    }
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ProbeContractError("V-JEPA checkpoint did not strictly load")
    del state
    del checkpoint
    device = torch.device(device_name)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    transform = transforms.Compose(
        [
            transforms.Resize(
                MODEL_INPUT_SIZE,
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.CenterCrop(MODEL_INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    return torch, model, transform, device


def _load_cached_feature(path: Path):
    import numpy as np

    try:
        value = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise FeatureIdentityError(f"could not load feature {path}") from exc
    if value.shape != (49, FEATURE_DIM):
        raise FeatureIdentityError(
            f"cached feature must have shape (49, {FEATURE_DIM})"
        )
    if value.dtype != np.dtype(np.float16):
        raise FeatureIdentityError("cached feature must use float16")
    if not np.isfinite(value).all():
        raise FeatureIdentityError("cached feature contains non-finite values")
    return value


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
        if temporary_name is not None:
            temporary = Path(temporary_name)
            if temporary.exists():
                temporary.unlink()


def extract_features(
    *,
    config: Mapping[str, Any],
    experiment_root: Path,
    splits: Sequence[str],
    source_root: Path,
    checkpoint_path: Path,
    cache_dir: Path,
    output_dir: Path,
    device_name: str,
    batch_size: int,
) -> dict[str, Any]:
    """Extract exact v1-compatible pooled features for specified split roles."""

    if not splits or len(set(splits)) != len(splits):
        raise ProbeContractError("extraction splits must be non-empty and unique")
    if set(splits) - set(SPLIT_ROLES):
        raise ProbeContractError("extraction contains an unknown split")
    if "probe_confirmation" in splits:
        require_scientific_freeze(experiment_root)
    if batch_size <= 0:
        raise ProbeContractError("batch_size must be positive")
    ensure_feature_cache_contract(cache_dir, config)
    rows_by_split = {
        split: validate_manifest(experiment_root, split) for split in splits
    }
    all_missing = [
        row
        for rows in rows_by_split.values()
        for row in rows
        if not (cache_dir / f"{row['sample_id']}.npy").is_file()
    ]
    torch = model = transform = device = None
    if all_missing:
        torch, model, transform, device = _load_vjepa(
            source_root=source_root,
            checkpoint_path=checkpoint_path,
            device_name=device_name,
        )
    import numpy as np
    from PIL import Image
    import torch.nn.functional as functional

    torch_module = torch
    if all_missing:
        assert torch_module is not None
        torch_module.set_num_threads(min(4, os.cpu_count() or 1))
        with torch_module.inference_mode():
            for start in range(0, len(all_missing), batch_size):
                batch = all_missing[start : start + batch_size]
                images = []
                for row in batch:
                    image_path = experiment_root / row["image_path"]
                    with Image.open(image_path) as image:
                        image.load()
                        if image.format != "PNG":
                            raise ProbeContractError("input image is not PNG")
                        if image.mode != "RGB":
                            raise ProbeContractError("input image is not RGB")
                        if image.size != EXPECTED_IMAGE_SIZE:
                            raise ProbeContractError(
                                "input image must be exactly 896x896"
                            )
                        images.append(image.copy())
                inputs = torch_module.stack(
                    [transform(image) for image in images]
                ).unsqueeze(2).to(device)
                latent = model(inputs)
                if (
                    not isinstance(latent, torch_module.Tensor)
                    or tuple(latent.shape[1:]) != (576, FEATURE_DIM)
                    or not torch_module.isfinite(latent).all()
                ):
                    raise ProbeContractError(
                        "V-JEPA must return finite [batch,576,768] features"
                    )
                spatial = (
                    latent.detach()
                    .float()
                    .cpu()
                    .reshape(
                        -1,
                        NATIVE_PATCH_GRID[0],
                        NATIVE_PATCH_GRID[1],
                        FEATURE_DIM,
                    )
                    .permute(0, 3, 1, 2)
                )
                pooled = functional.adaptive_avg_pool2d(
                    spatial, POOL_GRID
                ).permute(0, 2, 3, 1).reshape(-1, 49, FEATURE_DIM)
                pooled_fp16 = pooled.numpy().astype(np.float16)
                if not np.isfinite(pooled_fp16).all():
                    raise ProbeContractError(
                        "float16 pooled feature contains non-finite values"
                    )
                for row, feature in zip(batch, pooled_fp16, strict=True):
                    _atomic_save_npy(
                        cache_dir / f"{row['sample_id']}.npy", feature
                    )

    summary: dict[str, Any] = {
        "feature_contract_sha256": feature_contract_sha256(config),
        "splits": {},
        "device": device_name,
        "batch_size": batch_size,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        started = time.perf_counter()
        target = np.lib.format.open_memmap(
            output_dir / f"{split}.npy",
            mode="w+",
            dtype=np.float16,
            shape=(len(rows), 49, FEATURE_DIM),
        )
        for index, row in enumerate(rows):
            target[index] = _load_cached_feature(
                cache_dir / f"{row['sample_id']}.npy"
            )
        target.flush()
        del target
        identity = {
            "split": split,
            "sample_ids": [row["sample_id"] for row in rows],
            "feature_contract_sha256": feature_contract_sha256(config),
        }
        _write_json(output_dir / f"{split}.index.json", identity)
        check = np.load(output_dir / f"{split}.npy", mmap_mode="r")
        if (
            check.shape != (len(rows), 49, FEATURE_DIM)
            or check.dtype != np.dtype(np.float16)
            or not np.isfinite(check).all()
        ):
            raise FeatureIdentityError(
                f"assembled {split} feature array failed validation"
            )
        summary["splits"][split] = {
            "samples": len(rows),
            "shape": list(check.shape),
            "seconds_to_assemble": time.perf_counter() - started,
        }
    _write_json(output_dir / "extraction_summary.json", summary)
    return summary


def _load_feature_split(
    *,
    config: Mapping[str, Any],
    experiment_root: Path,
    feature_dir: Path,
    split: str,
):
    import numpy as np
    import torch

    rows = validate_manifest(experiment_root, split, verify_images=False)
    index = _read_json(feature_dir / f"{split}.index.json")
    expected_ids = [row["sample_id"] for row in rows]
    if index.get("split") != split or index.get("sample_ids") != expected_ids:
        raise FeatureIdentityError(
            f"{split} feature index differs from manifest ordering"
        )
    if index.get("feature_contract_sha256") != feature_contract_sha256(config):
        raise FeatureIdentityError(f"{split} feature contract differs")
    array = np.load(feature_dir / f"{split}.npy", mmap_mode="r")
    if (
        array.shape != (len(rows), 49, FEATURE_DIM)
        or array.dtype != np.dtype(np.float16)
        or not np.isfinite(array).all()
    ):
        raise FeatureIdentityError(f"{split} feature array is invalid")
    features = torch.from_numpy(np.asarray(array, dtype=np.float32))
    return features, rows, label_tensors(rows)


def label_tensors(rows: Sequence[Mapping[str, Any]]):
    import torch

    return {
        field: torch.tensor(
            [int(row["labels"][field]) for row in rows],
            dtype=torch.long,
        )
        for field in LABEL_FIELDS
    }


def decode_predictions(logits: Any) -> dict[str, Any]:
    """Decode a ``[N,49,7]`` tensor exactly like the v1 probe."""

    if tuple(logits.shape[1:]) != (49, OUTPUT_CHANNELS):
        raise ProbeContractError("probe logits must have shape [N,49,7]")
    red_joint = logits[:, :, 3:5].reshape(len(logits), 98).argmax(1)
    blue_joint = logits[:, :, 5:7].reshape(len(logits), 98).argmax(1)
    return {
        "agent_position": logits[:, :, 0].argmax(1),
        "red_switch_position": logits[:, :, 1].argmax(1),
        "blue_switch_position": logits[:, :, 2].argmax(1),
        "red_door_position": red_joint // 2,
        "red_door_state": red_joint % 2,
        "blue_door_position": blue_joint // 2,
        "blue_door_state": blue_joint % 2,
    }


def per_sample_correct(
    predictions: Mapping[str, Any],
    labels: Mapping[str, Any],
) -> dict[str, Any]:
    import torch

    correct = {
        field: predictions[field].eq(labels[field])
        for field in LABEL_FIELDS
    }
    correct["state_exact"] = torch.stack(
        [correct[field] for field in LABEL_FIELDS], dim=1
    ).all(1)
    return correct


def group_macro(
    values: Sequence[bool | float],
    roots: Sequence[str],
) -> tuple[float, dict[str, float]]:
    if len(values) != len(roots) or not values:
        raise ProbeContractError("group macro denominator is empty or differs")
    grouped: dict[str, list[float]] = defaultdict(list)
    for value, root in zip(values, roots, strict=True):
        grouped[str(root)].append(float(value))
    by_root = {
        root: sum(items) / len(items) for root, items in grouped.items()
    }
    return sum(by_root.values()) / len(by_root), by_root


def metrics_from_correct(
    correct: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    roots = [str(row["root_id"]) for row in rows]
    metrics: dict[str, Any] = {}
    for field in METRIC_FIELDS:
        values = [bool(value) for value in correct[field].tolist()]
        macro, _ = group_macro(values, roots)
        metrics[field] = {
            "pooled": sum(values) / len(values),
            "group_macro": macro,
            "samples": len(values),
            "roots": len(set(roots)),
        }
    return metrics


def training_loss(
    logits: Any,
    labels: Mapping[str, Any],
    sample_weights: Any,
):
    """The unchanged v1 sum of five root-equal-weighted CE terms."""

    import torch.nn.functional as functional

    red_joint = (
        labels["red_door_position"] * 2 + labels["red_door_state"]
    )
    blue_joint = (
        labels["blue_door_position"] * 2 + labels["blue_door_state"]
    )
    losses = (
        functional.cross_entropy(
            logits[:, :, 0], labels["agent_position"], reduction="none"
        )
        + functional.cross_entropy(
            logits[:, :, 1],
            labels["red_switch_position"],
            reduction="none",
        )
        + functional.cross_entropy(
            logits[:, :, 2],
            labels["blue_switch_position"],
            reduction="none",
        )
        + functional.cross_entropy(
            logits[:, :, 3:5].reshape(len(logits), 98),
            red_joint,
            reduction="none",
        )
        + functional.cross_entropy(
            logits[:, :, 5:7].reshape(len(logits), 98),
            blue_joint,
            reduction="none",
        )
    )
    return (losses * sample_weights).sum() / sample_weights.sum()


def should_replace_selected(score: float, best_score: float) -> bool:
    """Strict improvement implements the predeclared earliest-step tie break."""

    if not math.isfinite(score) or not math.isfinite(best_score):
        if best_score == -math.inf and math.isfinite(score):
            return True
        raise ProbeContractError("selection scores must be finite")
    return score > best_score


def _evaluate_head(head: Any, features: Any, rows: list[dict[str, Any]], labels: Any):
    import torch

    with torch.inference_mode():
        logits = head(features)
        if not torch.isfinite(logits).all():
            raise ProbeContractError("probe produced non-finite logits")
        predictions = decode_predictions(logits)
        correct = per_sample_correct(predictions, labels)
    prediction_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        prediction_rows.append(
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "root_id": row["root_id"],
                "context": row["context"],
                "true": {
                    field: int(labels[field][index]) for field in LABEL_FIELDS
                },
                "predicted": {
                    field: int(predictions[field][index])
                    for field in LABEL_FIELDS
                },
                "correct": {
                    field: bool(correct[field][index])
                    for field in METRIC_FIELDS
                },
            }
        )
    return metrics_from_correct(correct, rows), prediction_rows


def fit_probe_seed(
    *,
    config: Mapping[str, Any],
    experiment_root: Path,
    feature_dir: Path,
    artifact_dir: Path,
    result_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Fit one seed using train and selection only.

    This function intentionally contains no dev/confirmation argument and
    never resolves those paths.
    """

    validate_training_config(config)
    if seed not in PROBE_SEEDS:
        raise ProbeContractError(f"unexpected probe seed: {seed}")
    import numpy as np
    import torch

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    training = _training_config(config)
    train_x, train_rows, train_y = _load_feature_split(
        config=config,
        experiment_root=experiment_root,
        feature_dir=feature_dir,
        split="probe_train",
    )
    selection_x, selection_rows, selection_y = _load_feature_split(
        config=config,
        experiment_root=experiment_root,
        feature_dir=feature_dir,
        split="probe_selection",
    )
    head = torch.nn.Linear(FEATURE_DIM, OUTPUT_CHANNELS)
    if sum(parameter.numel() for parameter in head.parameters()) != 5383:
        raise ProbeContractError("linear probe capacity differs from J0.5 v1")
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    root_counts = Counter(str(row["root_id"]) for row in train_rows)
    sample_weights = torch.tensor(
        [1.0 / root_counts[str(row["root_id"])] for row in train_rows],
        dtype=torch.float32,
    )
    sample_weights *= len(sample_weights) / sample_weights.sum()
    best_state: dict[str, Any] | None = None
    best_step: int | None = None
    best_score = -math.inf
    trace: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step in range(1, int(training["steps"]) + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = head(train_x)
        loss = training_loss(logits, train_y, sample_weights)
        if not torch.isfinite(loss):
            raise ProbeContractError("probe loss is non-finite")
        loss.backward()
        optimizer.step()
        if step % int(training["selection_check_every_steps"]) == 0:
            selection_metrics, _ = _evaluate_head(
                head, selection_x, selection_rows, selection_y
            )
            score = selection_metrics["state_exact"]["group_macro"]
            trace.append(
                {
                    "step": step,
                    "train_loss": float(loss.detach()),
                    "selection_group_macro_state_exact": score,
                }
            )
            if should_replace_selected(score, best_score):
                best_score = score
                best_step = step
                best_state = copy.deepcopy(head.state_dict())
    if best_state is None or best_step is None:
        raise ProbeContractError("no probe checkpoint was selected")
    head.load_state_dict(best_state, strict=True)
    train_metrics, _ = _evaluate_head(head, train_x, train_rows, train_y)
    selection_metrics, selection_predictions = _evaluate_head(
        head, selection_x, selection_rows, selection_y
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    head_path = artifact_dir / f"seed_{seed}.pt"
    torch.save(head.state_dict(), head_path)
    seed_result_dir = result_dir / f"seed_{seed}"
    _write_jsonl(
        seed_result_dir / "selection_predictions.jsonl",
        selection_predictions,
    )
    result = {
        "seed": seed,
        "best_step": best_step,
        "best_selection_group_macro_state_exact": best_score,
        "trainable_parameters": 5383,
        "training_seconds": time.perf_counter() - started,
        "head_path": str(head_path),
        "head_sha256": sha256_file(head_path),
        "information_used_for_optimization": ["probe_train"],
        "information_used_for_selection": ["probe_selection"],
        "information_not_opened": ["probe_confirmation"],
        "trace": trace,
        "train_metrics": train_metrics,
        "selection_metrics": selection_metrics,
    }
    _write_json(seed_result_dir / "training.json", result)
    return result


def train_all_probes(
    *,
    config: Mapping[str, Any],
    experiment_root: Path,
    feature_dir: Path,
    artifact_dir: Path,
    result_dir: Path,
) -> dict[str, Any]:
    """Train all three seeds and write the bridge-loadable artifact manifest."""

    validate_training_config(config)
    # Deliberately audit only information eligible before checkpoint selection.
    preselection_audit = audit_manifests(
        experiment_root,
        PRESELECTION_SPLITS,
        verify_images=False,
        config=config,
    )
    results = [
        fit_probe_seed(
            config=config,
            experiment_root=experiment_root,
            feature_dir=feature_dir,
            artifact_dir=artifact_dir,
            result_dir=result_dir,
            seed=seed,
        )
        for seed in PROBE_SEEDS
    ]
    manifest = {
        "schema_version": 1,
        "artifact_role": "balanced_probe_heads_selected_without_confirmation",
        "feature_contract_sha256": feature_contract_sha256(config),
        "probe_contract": {
            "type": "shared_spatial_linear",
            "input_features": FEATURE_DIM,
            "output_channels": OUTPUT_CHANNELS,
            "trainable_parameters": 5383,
            "door_decode": "joint_position_x_binary_state_argmax",
            "training_loss": "sum_of_five_cross_entropies",
            "selection_metric": "group_macro_state_exact",
            "selection_tie_break": "earliest_step",
        },
        "preselection_audit": preselection_audit,
        "confirmation_used": False,
        "heads": [
            {
                "seed": result["seed"],
                "path": str(
                    Path(result["head_path"]).relative_to(experiment_root)
                ),
                "sha256": result["head_sha256"],
                "best_step": result["best_step"],
            }
            for result in results
        ],
    }
    _write_json(artifact_dir / "probe_artifact_manifest.json", manifest)
    return manifest


def verify_probe_artifacts(
    *,
    experiment_root: Path,
    artifact_dir: Path,
) -> dict[str, Any]:
    manifest = _read_json(artifact_dir / "probe_artifact_manifest.json")
    if manifest.get("confirmation_used") is not False:
        raise ProbeContractError("probe selection was exposed to confirmation")
    heads = manifest.get("heads")
    if not isinstance(heads, list) or [
        row.get("seed") for row in heads
    ] != list(PROBE_SEEDS):
        raise ProbeContractError("probe artifact seed set/order differs")
    for row in heads:
        path = experiment_root / _safe_relative_path(
            row.get("path"), label="probe head path"
        )
        expected = _canonical_sha256(
            row.get("sha256"), label="probe head SHA-256"
        )
        if not path.is_file() or sha256_file(path) != expected:
            raise ProbeContractError(
                f"probe artifact identity differs for seed {row['seed']}"
            )
    return manifest


def _load_linear_head(path: Path, *, expected_sha256: str | None = None):
    import torch

    if not path.is_file():
        raise ProbeContractError(f"probe checkpoint is missing: {path}")
    actual_sha256 = sha256_file(path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ProbeContractError(
            f"probe checkpoint identity differs: expected {expected_sha256}, "
            f"got {actual_sha256}"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or set(state) != {"weight", "bias"}:
        raise ProbeContractError("probe checkpoint fields differ")
    if tuple(state["weight"].shape) != (OUTPUT_CHANNELS, FEATURE_DIM):
        raise ProbeContractError("probe checkpoint weight shape differs")
    if tuple(state["bias"].shape) != (OUTPUT_CHANNELS,):
        raise ProbeContractError("probe checkpoint bias shape differs")
    head = torch.nn.Linear(FEATURE_DIM, OUTPUT_CHANNELS)
    result = head.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ProbeContractError("probe checkpoint strict load failed")
    head.eval()
    for parameter in head.parameters():
        parameter.requires_grad_(False)
    return head, actual_sha256


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    position = quantile * (len(sorted_values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return (
        sorted_values[lower] * (1.0 - weight)
        + sorted_values[upper] * weight
    )


def _bootstrap_root_values(
    values: Mapping[str, float],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    if not values or iterations <= 0:
        raise ProbeContractError("root bootstrap requires data and iterations")
    root_ids = sorted(values)
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(iterations):
        sampled = [rng.choice(root_ids) for _ in root_ids]
        estimates.append(
            sum(values[root_id] for root_id in sampled) / len(sampled)
        )
    estimates.sort()
    return {
        "observed": sum(values.values()) / len(values),
        "lower": _percentile(estimates, 0.025),
        "upper": _percentile(estimates, 0.975),
        "confidence_level": 0.95,
        "iterations": iterations,
        "unit": "root_id",
        "roots": len(root_ids),
    }


def _coarse_context(context: str) -> str:
    lowered = context.lower()
    if "switch" in lowered:
        return "switch"
    if "door" in lowered:
        return "door"
    return "ordinary"


def _context_slices(
    prediction_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    selectors = {
        "ordinary": lambda row: _coarse_context(str(row["context"]))
        == "ordinary",
        "switch": lambda row: _coarse_context(str(row["context"]))
        == "switch",
        "door": lambda row: _coarse_context(str(row["context"])) == "door",
    }
    for context, selected in selectors.items():
        rows = [row for row in prediction_rows if selected(row)]
        if not rows:
            result[context] = {"samples": 0, "roots": 0, "metrics": None}
            continue
        roots = [str(row["root_id"]) for row in rows]
        metrics: dict[str, float] = {}
        for field in METRIC_FIELDS:
            values = [bool(row["correct"][field]) for row in rows]
            metrics[field] = group_macro(values, roots)[0]
        result[context] = {
            "samples": len(rows),
            "roots": len(set(roots)),
            "group_macro": metrics,
        }
    return result


def _paired_summary(
    new_rows: Sequence[Mapping[str, Any]],
    legacy_rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_iterations: int = 10000,
    bootstrap_seed: int = 2026072999,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if [row["sample_id"] for row in new_rows] != [
        row["sample_id"] for row in legacy_rows
    ]:
        raise ProbeContractError("new and legacy prediction denominators differ")
    paired_rows: list[dict[str, Any]] = []
    result: dict[str, Any] = {}
    roots = [str(row["root_id"]) for row in new_rows]
    for new, legacy in zip(new_rows, legacy_rows, strict=True):
        paired_rows.append(
            {
                "sample_id": new["sample_id"],
                "root_id": new["root_id"],
                "context": new["context"],
                "true": new["true"],
                "new_balanced": {
                    "predicted": new["predicted"],
                    "correct": new["correct"],
                },
                "legacy_v1": {
                    "predicted": legacy["predicted"],
                    "correct": legacy["correct"],
                },
            }
        )
    for field_index, field in enumerate(METRIC_FIELDS):
        new_values = [bool(row["correct"][field]) for row in new_rows]
        legacy_values = [
            bool(row["correct"][field]) for row in legacy_rows
        ]
        new_macro, new_by_root = group_macro(new_values, roots)
        legacy_macro, legacy_by_root = group_macro(legacy_values, roots)
        differences = {
            root: new_by_root[root] - legacy_by_root[root]
            for root in new_by_root
        }
        result[field] = {
            "new_group_macro": new_macro,
            "legacy_group_macro": legacy_macro,
            "new_minus_legacy": new_macro - legacy_macro,
            "root_wins": sum(value > 0 for value in differences.values()),
            "root_losses": sum(value < 0 for value in differences.values()),
            "root_ties": sum(value == 0 for value in differences.values()),
            "roots": len(differences),
            "root_bootstrap_95ci": _bootstrap_root_values(
                differences,
                iterations=bootstrap_iterations,
                seed=bootstrap_seed + field_index,
            ),
        }
    return result, paired_rows


def evaluate_postselection_split(
    *,
    config: Mapping[str, Any],
    experiment_root: Path,
    feature_dir: Path,
    artifact_dir: Path,
    result_dir: Path,
    split: str,
    legacy_head_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate frozen heads on confirmation, optionally paired to legacy v1."""

    if split != "probe_confirmation":
        raise ProbeContractError(
            "post-selection split must be probe_confirmation"
        )
    audit_manifests(
        experiment_root,
        SPLIT_ROLES,
        verify_images=False,
        config=config,
    )
    manifest = verify_probe_artifacts(
        experiment_root=experiment_root, artifact_dir=artifact_dir
    )
    features, rows, labels = _load_feature_split(
        config=config,
        experiment_root=experiment_root,
        feature_dir=feature_dir,
        split=split,
    )
    output: dict[str, Any] = {
        "split": split,
        "selection_or_voting_performed": False,
        "seeds_reported_separately": True,
        "systems": {"new_balanced": {"seeds": {}}},
        "legacy_role": (
            "static paired readout control only; legacy heads never enter "
            "the formal v2 closed loop"
        ),
    }
    by_seed = {int(row["seed"]): row for row in manifest["heads"]}
    for seed in PROBE_SEEDS:
        head, new_sha256 = _load_linear_head(
            experiment_root / by_seed[seed]["path"],
            expected_sha256=by_seed[seed]["sha256"],
        )
        metrics, predictions = _evaluate_head(head, features, rows, labels)
        seed_dir = result_dir / split / f"seed_{seed}"
        _write_json(seed_dir / "new_balanced_metrics.json", metrics)
        _write_jsonl(
            seed_dir / "new_balanced_predictions.jsonl", predictions
        )
        output["systems"]["new_balanced"]["seeds"][str(seed)] = {
            "head_sha256": new_sha256,
            "metrics": metrics,
            "context_slices": _context_slices(predictions),
        }
        if legacy_head_dir is not None:
            legacy_path = legacy_head_dir / f"seed_{seed}.pt"
            legacy_head, legacy_sha256 = _load_linear_head(
                legacy_path,
                expected_sha256=LEGACY_V1_HEAD_SHA256[seed],
            )
            legacy_metrics, legacy_predictions = _evaluate_head(
                legacy_head, features, rows, labels
            )
            paired_metrics, paired_predictions = _paired_summary(
                predictions,
                legacy_predictions,
                bootstrap_iterations=int(
                    config["analysis"]["bootstrap_iterations"]
                ),
                bootstrap_seed=int(config["analysis"]["bootstrap_seed"])
                + seed,
            )
            _write_json(
                seed_dir / "legacy_v1_metrics.json", legacy_metrics
            )
            _write_jsonl(
                seed_dir / "legacy_v1_predictions.jsonl",
                legacy_predictions,
            )
            _write_json(seed_dir / "paired_metrics.json", paired_metrics)
            _write_jsonl(
                seed_dir / "paired_predictions.jsonl",
                paired_predictions,
            )
            legacy_system = output["systems"].setdefault(
                "legacy_v1", {"seeds": {}}
            )
            legacy_system["seeds"][str(seed)] = {
                "head_sha256": legacy_sha256,
                "metrics": legacy_metrics,
                "context_slices": _context_slices(legacy_predictions),
            }
            paired_system = output.setdefault("paired_new_minus_legacy", {})
            paired_system[str(seed)] = paired_metrics
    _write_json(result_dir / split / "summary.json", output)
    return output


def _default_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Balanced probe training for Switch-Door J0.5 v2"
    )
    parser.add_argument(
        "command",
        choices=(
            "audit-preselection",
            "extract-preselection",
            "train",
            "audit-confirmation",
            "extract-confirmation",
            "evaluate-confirmation",
            "verify-artifacts",
        ),
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--feature-dir", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument(
        "--legacy-head-dir",
        type=Path,
        help=(
            "optional directory containing the three immutable J0.5 v1 "
            "seed_<seed>.pt heads for paired confirmation comparison"
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = _read_json(args.config)
    validate_training_config(config)
    root = args.experiment_root.resolve()
    feature_dir = (
        args.feature_dir or root / "artifacts" / "probe_features"
    ).resolve()
    artifact_dir = (
        args.artifact_dir or root / "artifacts" / "probe_heads"
    ).resolve()
    result_dir = (
        args.result_dir or root / "results" / "probe_training"
    ).resolve()
    cache_dir = (
        args.cache_dir or root / "cache" / "balanced_probe_features"
    ).resolve()
    device = _default_device() if args.device == "auto" else args.device

    if args.command == "audit-preselection":
        value = audit_manifests(
            root, PRESELECTION_SPLITS, config=config
        )
    elif args.command == "audit-confirmation":
        # Only this post-selection command opens all three split manifests.
        verify_probe_artifacts(
            experiment_root=root, artifact_dir=artifact_dir
        )
        value = audit_manifests(root, SPLIT_ROLES, config=config)
    elif args.command in ("extract-preselection", "extract-confirmation"):
        if args.source_root is None or args.checkpoint is None:
            raise ProbeContractError(
                "feature extraction requires --source-root and --checkpoint"
            )
        splits = (
            PRESELECTION_SPLITS
            if args.command == "extract-preselection"
            else ("probe_confirmation",)
        )
        if args.command == "extract-confirmation":
            verify_probe_artifacts(
                experiment_root=root, artifact_dir=artifact_dir
            )
            audit_manifests(root, SPLIT_ROLES, config=config)
        value = extract_features(
            config=config,
            experiment_root=root,
            splits=splits,
            source_root=args.source_root,
            checkpoint_path=args.checkpoint,
            cache_dir=cache_dir,
            output_dir=feature_dir,
            device_name=device,
            batch_size=args.batch_size,
        )
    elif args.command == "train":
        value = train_all_probes(
            config=config,
            experiment_root=root,
            feature_dir=feature_dir,
            artifact_dir=artifact_dir,
            result_dir=result_dir,
        )
    elif args.command == "evaluate-confirmation":
        legacy_head_dir = args.legacy_head_dir
        if legacy_head_dir is None:
            legacy_rows = _training_plan(config)["legacy_paired_control"][
                "heads"
            ]
            parents = {
                (root / Path(row["path"])).resolve().parent
                for row in legacy_rows
            }
            if len(parents) != 1:
                raise ProbeContractError(
                    "legacy head paths do not share one directory"
                )
            legacy_head_dir = parents.pop()
        value = evaluate_postselection_split(
            config=config,
            experiment_root=root,
            feature_dir=feature_dir,
            artifact_dir=artifact_dir,
            result_dir=result_dir,
            split="probe_confirmation",
            legacy_head_dir=legacy_head_dir,
        )
    else:
        value = verify_probe_artifacts(
            experiment_root=root, artifact_dir=artifact_dir
        )
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
