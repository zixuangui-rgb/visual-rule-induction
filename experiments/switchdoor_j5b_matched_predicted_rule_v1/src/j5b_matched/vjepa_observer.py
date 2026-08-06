"""Frozen V-JEPA 2.1 visual-state observer used by the J0.5 bridge.

The implementation intentionally reproduces the feature and readout path used
by ``jepa_state_probe_v1``:

* one 896x896 RGB PNG rendered with the salient/operational profile;
* the frozen V-JEPA 2.1 ViT-B/16 checkpoint at its frozen source commit;
* the original 384px resize/crop/normalization transform;
* native 24x24 patch tokens pooled on CPU to the fixed 7x7 game grid;
* an on-disk float16 round trip before the float32 linear readout;
* the three frozen probe heads applied to the same encoded feature;
* joint ``position x open/closed`` decoding for each door.

CPU thread count is deliberately left to the runtime environment; it is not a
scientific variable and changing a process-global thread setting is unnecessary
for reproducing the numerical path above.

Heavy model dependencies are imported only when an observer is loaded or an
image is decoded.  Importing this module, validating hashes, and testing the
pure-Python joint decoder therefore do not require torch, numpy, torchvision,
or Pillow.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence


VISUAL_CONDITION_ID = "r896__salient__operational"
EXPECTED_IMAGE_SIZE = (896, 896)
MODEL_INPUT_SIZE = 384
NATIVE_PATCH_GRID = (24, 24)
POOL_GRID = (7, 7)
FEATURE_DIM = 768
OUTPUT_CHANNELS = 7

VJEPA_MODEL_ID = "facebookresearch/vjepa2_1_vit_base_384"
VJEPA_SOURCE_COMMIT = "204698b45b3712590f06245fbfba32d3be539812"
VJEPA_CHECKPOINT_SHA256 = (
    "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
)
VJEPA_CHECKPOINT_KEY = "ema_encoder"

PROBE_SEEDS = (2026072901, 2026072902, 2026072903)

FIELD_NAMES = (
    "agent_position",
    "red_switch_position",
    "blue_switch_position",
    "red_door_position",
    "red_door_state",
    "blue_door_position",
    "blue_door_state",
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
FEATURE_CACHE_CONTRACT_NAME = "FEATURE_CONTRACT.json"


class ObserverContractError(ValueError):
    """The observer's frozen scientific or input contract was violated."""


class ArtifactIdentityError(ObserverContractError):
    """A model source, checkpoint, or probe artifact has the wrong identity."""


class FeatureCacheError(ObserverContractError):
    """A PNG-keyed cached feature is malformed."""


def sha256_bytes(payload: bytes) -> str:
    """Return the lower-case SHA-256 digest for ``payload``."""

    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Stream a file SHA-256 without loading a model checkpoint into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _plain_finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ObserverContractError(f"{label} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ObserverContractError(f"{label} must be finite")
    return result


def _first_argmax(values: Sequence[float]) -> int:
    if not values:
        raise ObserverContractError("cannot decode an empty logit sequence")
    best_index = 0
    best_value = values[0]
    for index, value in enumerate(values[1:], start=1):
        if value > best_value:
            best_index = index
            best_value = value
    return best_index


def decode_probe_logits(
    logits: Sequence[Sequence[float]],
) -> dict[str, int]:
    """Decode one ``[49, 7]`` probe output exactly like the training runner.

    Door position and state are decoded jointly from the flattened
    ``[49, 2]`` logits.  This is important: independently taking a door
    position argmax and a state argmax would be a different trained model.
    Ties use the first flattened index, matching ``torch.argmax``.
    """

    if len(logits) != POOL_GRID[0] * POOL_GRID[1]:
        raise ObserverContractError("probe logits must contain exactly 49 cells")
    rows: list[tuple[float, ...]] = []
    for row_index, row in enumerate(logits):
        if len(row) != OUTPUT_CHANNELS:
            raise ObserverContractError(
                f"probe logit row {row_index} must contain exactly 7 channels"
            )
        rows.append(
            tuple(
                _plain_finite(value, label=f"logits[{row_index}][{channel}]")
                for channel, value in enumerate(row)
            )
        )

    red_joint = _first_argmax(
        [value for row in rows for value in row[3:5]]
    )
    blue_joint = _first_argmax(
        [value for row in rows for value in row[5:7]]
    )
    return {
        "agent_position": _first_argmax([row[0] for row in rows]),
        "red_switch_position": _first_argmax([row[1] for row in rows]),
        "blue_switch_position": _first_argmax([row[2] for row in rows]),
        "red_door_position": red_joint // 2,
        "red_door_state": red_joint % 2,
        "blue_door_position": blue_joint // 2,
        "blue_door_state": blue_joint % 2,
    }


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """Validated image plus the exact PNG identity used by the cache."""

    png_bytes: bytes
    png_sha256: str
    pil_image: Any


class VJEPAProbeObserver:
    """One frozen encoder shared by all three frozen spatial probe heads.

    Runtime paths and the execution device are engineering choices.  The
    expected encoder identity is fixed by the protocol.  Probe paths and
    hashes are supplied from the v2 config and are always checked before model
    loading; this module intentionally contains no legacy v1 probe hashes.

    ``predict(image)`` accepts a PNG path, PNG bytes, or an RGB PIL image and
    returns ``{seed: {seven predicted fields}}``.
    """

    def __init__(
        self,
        *,
        source_root: str | os.PathLike[str],
        checkpoint_path: str | os.PathLike[str],
        cache_dir: str | os.PathLike[str],
        probe_paths: Mapping[int, str | os.PathLike[str]] | None = None,
        expected_source_commit: str = VJEPA_SOURCE_COMMIT,
        expected_checkpoint_sha256: str = VJEPA_CHECKPOINT_SHA256,
        expected_probe_sha256: Mapping[int, str] | None = None,
        device: str = "auto",
    ) -> None:
        self.source_root = Path(source_root)
        self.checkpoint_path = Path(checkpoint_path)
        self.cache_dir = Path(cache_dir)
        if probe_paths is None:
            raise ObserverContractError(
                "probe_paths must be supplied from config.visual_observer.probe.heads"
            )
        supplied_paths = probe_paths
        self.probe_paths = {
            int(seed): Path(path) for seed, path in supplied_paths.items()
        }
        if expected_probe_sha256 is None:
            raise ObserverContractError(
                "expected_probe_sha256 must be supplied from "
                "config.visual_observer.probe.heads"
            )
        supplied_hashes = expected_probe_sha256
        self.expected_probe_sha256 = {
            int(seed): str(value) for seed, value in supplied_hashes.items()
        }
        self.expected_source_commit = str(expected_source_commit)
        self.expected_checkpoint_sha256 = str(expected_checkpoint_sha256)
        self.requested_device = str(device)
        cache_identity = "|".join(
            (
                self.expected_source_commit,
                self.expected_checkpoint_sha256,
                str(MODEL_INPUT_SIZE),
                "bilinear-center-crop-imagenet-normalize-v1",
                f"pool-{POOL_GRID[0]}x{POOL_GRID[1]}-cpu-float16-v1",
            )
        )
        self.cache_namespace = "encoder-" + hashlib.sha256(
            cache_identity.encode("utf-8")
        ).hexdigest()

        if tuple(sorted(self.probe_paths)) != PROBE_SEEDS:
            raise ObserverContractError(
                f"probe_paths must contain exactly seeds {PROBE_SEEDS}"
            )
        if tuple(sorted(self.expected_probe_sha256)) != PROBE_SEEDS:
            raise ObserverContractError(
                f"expected_probe_sha256 must contain exactly seeds {PROBE_SEEDS}"
            )
        self._require_sha256(
            self.expected_checkpoint_sha256,
            label="expected_checkpoint_sha256",
        )
        for seed, digest in self.expected_probe_sha256.items():
            self._require_sha256(digest, label=f"probe hash for seed {seed}")
        if (
            len(self.expected_source_commit) != 40
            or any(
                character not in "0123456789abcdef"
                for character in self.expected_source_commit
            )
        ):
            raise ObserverContractError(
                "expected_source_commit must be a lower-case 40-character hash"
            )
        if not self.requested_device:
            raise ObserverContractError("device must be a non-empty string")

        self._artifacts_validated = False
        self._loaded = False
        self._torch: Any = None
        self._numpy: Any = None
        self._functional: Any = None
        self._device: Any = None
        self._model: Any = None
        self._transform: Any = None
        self._heads: dict[int, Any] = {}

    @staticmethod
    def _require_sha256(value: str, *, label: str) -> None:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ObserverContractError(
                f"{label} must be a lower-case 64-character SHA-256"
            )

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str | None:
        return None if self._device is None else str(self._device)

    def validate_artifacts(self) -> None:
        """Fail closed if any frozen source or model identity differs."""

        if self._artifacts_validated:
            return
        if not self.source_root.is_dir():
            raise ArtifactIdentityError(
                f"V-JEPA source root is missing: {self.source_root}"
            )
        try:
            actual_commit = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(self.source_root),
                    "rev-parse",
                    "HEAD",
                ],
                text=True,
                stderr=subprocess.PIPE,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ArtifactIdentityError(
                "could not resolve the V-JEPA source commit"
            ) from exc
        if actual_commit != self.expected_source_commit:
            raise ArtifactIdentityError(
                "V-JEPA source commit differs from the frozen protocol: "
                f"expected {self.expected_source_commit}, got {actual_commit}"
            )
        if not self.checkpoint_path.is_file():
            raise ArtifactIdentityError(
                f"V-JEPA checkpoint is missing: {self.checkpoint_path}"
            )
        actual_checkpoint_sha = sha256_file(self.checkpoint_path)
        if actual_checkpoint_sha != self.expected_checkpoint_sha256:
            raise ArtifactIdentityError(
                "V-JEPA checkpoint SHA-256 differs from the frozen protocol: "
                f"expected {self.expected_checkpoint_sha256}, "
                f"got {actual_checkpoint_sha}"
            )

        for seed in PROBE_SEEDS:
            path = self.probe_paths[seed]
            if not path.is_file():
                raise ArtifactIdentityError(
                    f"probe checkpoint for seed {seed} is missing: {path}"
                )
            actual_probe_sha = sha256_file(path)
            expected_probe_sha = self.expected_probe_sha256[seed]
            if actual_probe_sha != expected_probe_sha:
                raise ArtifactIdentityError(
                    f"probe checkpoint SHA-256 differs for seed {seed}: "
                    f"expected {expected_probe_sha}, got {actual_probe_sha}"
                )
        self._artifacts_validated = True

    def load(self) -> "VJEPAProbeObserver":
        """Validate identities and load the frozen encoder and three heads."""

        if self._loaded:
            return self
        self.validate_artifacts()
        self._ensure_feature_cache_contract()

        try:
            import numpy as np
            import torch
            import torch.nn.functional as functional
            from torchvision import transforms
        except ImportError as exc:
            raise RuntimeError(
                "V-JEPA observer runtime requires torch, torchvision, numpy, "
                "and Pillow; importing observer.py itself does not"
            ) from exc

        if self.requested_device == "auto":
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        else:
            device = torch.device(self.requested_device)

        source_root = self.source_root.resolve()
        source_text = str(source_root)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)
        try:
            from app.vjepa_2_1.models import vision_transformer as vm
        except ImportError as exc:
            raise RuntimeError(
                "the validated V-JEPA source tree could not be imported"
            ) from exc
        module_path = Path(vm.__file__).resolve()
        if source_root not in module_path.parents:
            raise ArtifactIdentityError(
                "V-JEPA Python module resolved outside the validated source root"
            )
        self._assert_loaded_source_modules_clean(source_root)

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
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if (
            not isinstance(checkpoint, Mapping)
            or VJEPA_CHECKPOINT_KEY not in checkpoint
        ):
            raise ArtifactIdentityError(
                f"V-JEPA checkpoint lacks {VJEPA_CHECKPOINT_KEY!r}"
            )
        encoder_state = {
            key.replace("module.", "").replace("backbone.", ""): value
            for key, value in checkpoint[VJEPA_CHECKPOINT_KEY].items()
        }
        load_result = model.load_state_dict(encoder_state, strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise ArtifactIdentityError(
                "V-JEPA checkpoint did not strictly match the architecture"
            )
        del encoder_state
        del checkpoint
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

        heads: dict[int, Any] = {}
        for seed in PROBE_SEEDS:
            head = torch.nn.Linear(FEATURE_DIM, OUTPUT_CHANNELS)
            state = torch.load(
                self.probe_paths[seed],
                map_location="cpu",
                weights_only=True,
            )
            if not isinstance(state, Mapping) or set(state) != {
                "weight",
                "bias",
            }:
                raise ArtifactIdentityError(
                    f"probe state fields differ for seed {seed}"
                )
            if tuple(state["weight"].shape) != (
                OUTPUT_CHANNELS,
                FEATURE_DIM,
            ) or tuple(state["bias"].shape) != (OUTPUT_CHANNELS,):
                raise ArtifactIdentityError(
                    f"probe tensor shape differs for seed {seed}"
                )
            result = head.load_state_dict(state, strict=True)
            if result.missing_keys or result.unexpected_keys:
                raise ArtifactIdentityError(
                    f"probe strict load failed for seed {seed}"
                )
            head.eval()
            for parameter in head.parameters():
                parameter.requires_grad_(False)
            heads[seed] = head

        self._torch = torch
        self._numpy = np
        self._functional = functional
        self._device = device
        self._model = model
        self._transform = transform
        self._heads = heads
        self._loaded = True
        return self

    def _assert_loaded_source_modules_clean(self, source_root: Path) -> None:
        """Reject local edits to the V-JEPA modules actually imported.

        Checking only ``app/vjepa_2_1`` is insufficient because the model also
        imports tracked helpers below ``src``.  Discovering loaded modules keeps
        this guard aligned with the exact source graph used by the frozen
        commit, without rejecting unrelated files elsewhere in the checkout.
        """

        required_modules = (
            "app.vjepa_2_1.models.vision_transformer",
            "src.masks.utils",
            "src.utils.tensors",
        )
        for module_name in required_modules:
            module = sys.modules.get(module_name)
            raw_path = getattr(module, "__file__", None)
            if not isinstance(raw_path, str) or not raw_path:
                raise ArtifactIdentityError(
                    f"required V-JEPA module was not imported: {module_name}"
                )
            try:
                Path(raw_path).resolve().relative_to(source_root)
            except ValueError as exc:
                raise ArtifactIdentityError(
                    f"V-JEPA dependency resolved outside the validated source: "
                    f"{module_name}"
                ) from exc

        relative_files: set[str] = set()
        for module in tuple(sys.modules.values()):
            raw_path = getattr(module, "__file__", None)
            if not isinstance(raw_path, str) or not raw_path:
                continue
            path = Path(raw_path).resolve()
            try:
                relative = path.relative_to(source_root)
            except ValueError:
                continue
            if "__pycache__" in relative.parts and path.suffix in {".pyc", ".pyo"}:
                source_name = path.name.split(".", 1)[0] + ".py"
                relative = relative.parent.parent / source_name
            if relative.suffix == ".py":
                relative_files.add(str(relative))
        if not relative_files:
            raise ArtifactIdentityError(
                "no imported V-JEPA source modules resolved inside the source root"
            )
        try:
            changes = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(source_root),
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=all",
                    "--",
                    *sorted(relative_files),
                ],
                text=True,
                stderr=subprocess.PIPE,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ArtifactIdentityError(
                "could not verify the imported V-JEPA source modules"
            ) from exc
        if changes:
            raise ArtifactIdentityError(
                "an imported V-JEPA source module differs from the frozen commit"
            )

    def _read_image(self, image: Any) -> ImageRecord:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("image inference requires Pillow") from exc

        if isinstance(image, (str, os.PathLike)):
            path = Path(image)
            if not path.is_file():
                raise ObserverContractError(f"PNG input is missing: {path}")
            payload = path.read_bytes()
        elif isinstance(image, (bytes, bytearray, memoryview)):
            payload = bytes(image)
        elif isinstance(image, Image.Image):
            if image.mode != "RGB":
                raise ObserverContractError("PIL input must already be RGB")
            if image.size != EXPECTED_IMAGE_SIZE:
                raise ObserverContractError(
                    "PIL input must be exactly 896x896 pixels"
                )
            buffer = BytesIO()
            image.save(buffer, format="PNG", compress_level=9)
            payload = buffer.getvalue()
        else:
            raise TypeError(
                "image must be a PNG path, PNG bytes, or an RGB PIL image"
            )

        if not payload.startswith(_PNG_SIGNATURE):
            raise ObserverContractError("visual observation must be PNG bytes")
        try:
            decoded = Image.open(BytesIO(payload))
            decoded.load()
        except Exception as exc:
            raise ObserverContractError(
                "visual observation is not a valid PNG"
            ) from exc
        if decoded.format != "PNG":
            raise ObserverContractError("visual observation must use PNG encoding")
        if decoded.mode != "RGB":
            raise ObserverContractError(
                f"visual observation must be RGB, got {decoded.mode!r}"
            )
        if decoded.size != EXPECTED_IMAGE_SIZE:
            raise ObserverContractError(
                "visual observation must be exactly 896x896 pixels, "
                f"got {decoded.size[0]}x{decoded.size[1]}"
            )
        return ImageRecord(
            png_bytes=payload,
            png_sha256=sha256_bytes(payload),
            pil_image=decoded,
        )

    def _cache_path(self, png_sha256: str) -> Path:
        self._require_sha256(png_sha256, label="png_sha256")
        return self.cache_dir / self.cache_namespace / f"{png_sha256}.npy"

    def feature_cache_contract(self) -> dict[str, Any]:
        """Return the exact encoder/preprocessing identity behind cached features."""

        return {
            "schema_version": 1,
            "cache_namespace": self.cache_namespace,
            "encoder": {
                "model_id": VJEPA_MODEL_ID,
                "source_commit": self.expected_source_commit,
                "checkpoint_sha256": self.expected_checkpoint_sha256,
                "checkpoint_key": VJEPA_CHECKPOINT_KEY,
                "model_input_size": MODEL_INPUT_SIZE,
                "native_patch_grid": list(NATIVE_PATCH_GRID),
                "feature_dim": FEATURE_DIM,
            },
            "preprocessing": {
                "resize_interpolation": "bilinear",
                "center_crop": [MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
                "normalize_mean": [0.485, 0.456, 0.406],
                "normalize_std": [0.229, 0.224, 0.225],
                "pooling_device": "cpu",
                "pooling_operation": "adaptive_avg_pool2d",
                "pool_grid": list(POOL_GRID),
                "cache_dtype": "float16",
                "probe_input_dtype": "float32",
            },
        }

    def _ensure_feature_cache_contract(self) -> None:
        """Create or verify the identity sidecar for this cache namespace.

        A shape-compatible feature from a different encoder or preprocessing
        path must never be silently reused.  The namespace already derives from
        that identity; this sidecar makes the binding inspectable and rejects
        legacy unbound ``.npy`` entries.
        """

        namespace_dir = self.cache_dir / self.cache_namespace
        namespace_dir.mkdir(parents=True, exist_ok=True)
        contract_path = namespace_dir / FEATURE_CACHE_CONTRACT_NAME
        expected = self.feature_cache_contract()
        if contract_path.exists():
            try:
                actual = json.loads(contract_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise FeatureCacheError(
                    f"could not read feature cache contract: {contract_path}"
                ) from exc
            if actual != expected:
                raise FeatureCacheError(
                    "feature cache contract differs from the frozen encoder path"
                )
            return
        if any(namespace_dir.glob("*.npy")):
            raise FeatureCacheError(
                "refusing legacy cached features without an identity contract"
            )
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=f".{FEATURE_CACHE_CONTRACT_NAME}.",
                suffix=".tmp",
                dir=namespace_dir,
                delete=False,
            ) as handle:
                temporary_name = handle.name
                json.dump(expected, handle, ensure_ascii=False, sort_keys=True, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, contract_path)
        finally:
            if temporary_name is not None:
                temporary_path = Path(temporary_name)
                if temporary_path.exists():
                    temporary_path.unlink()

    def _load_cached_feature(self, path: Path) -> Any:
        np = self._numpy
        try:
            feature = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise FeatureCacheError(f"could not load cached feature: {path}") from exc
        expected_shape = (POOL_GRID[0] * POOL_GRID[1], FEATURE_DIM)
        if feature.shape != expected_shape:
            raise FeatureCacheError(
                f"cached feature shape must be {expected_shape}, got {feature.shape}"
            )
        if feature.dtype != np.dtype(np.float16):
            raise FeatureCacheError(
                f"cached feature dtype must be float16, got {feature.dtype}"
            )
        if not np.isfinite(feature).all():
            raise FeatureCacheError("cached feature contains non-finite values")
        # This float16-on-disk -> float32 read is part of the frozen probe path.
        return self._torch.from_numpy(
            np.asarray(feature, dtype=np.float32)
        ).unsqueeze(0)

    def _write_cached_feature(self, path: Path, feature_fp16: Any) -> None:
        np = self._numpy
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
                np.save(handle, feature_fp16, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, path)
        finally:
            if temporary_name is not None:
                temporary_path = Path(temporary_name)
                if temporary_path.exists():
                    temporary_path.unlink()

    def _feature(self, record: ImageRecord) -> tuple[Any, bool]:
        self.load()
        path = self._cache_path(record.png_sha256)
        if path.is_file():
            return self._load_cached_feature(path), True

        torch = self._torch
        inputs = self._transform(record.pil_image)
        inputs = inputs.unsqueeze(0).unsqueeze(2).to(self._device)
        with torch.inference_mode():
            latent = self._model(inputs)
        if (
            not isinstance(latent, torch.Tensor)
            or latent.ndim != 3
            or tuple(latent.shape[1:]) != (
                NATIVE_PATCH_GRID[0] * NATIVE_PATCH_GRID[1],
                FEATURE_DIM,
            )
            or not torch.isfinite(latent).all()
        ):
            shape = getattr(latent, "shape", None)
            raise ObserverContractError(
                "V-JEPA must return finite [1, 576, 768] patch features; "
                f"got {shape}"
            )

        # Pool on CPU even when the encoder runs on CUDA/MPS.  This reproduces
        # the path used for the original MPS probe extraction and avoids a
        # device-specific adaptive-pooling implementation becoming a variable.
        spatial = (
            latent.detach()
            .float()
            .cpu()
            .reshape(
                1,
                NATIVE_PATCH_GRID[0],
                NATIVE_PATCH_GRID[1],
                FEATURE_DIM,
            )
            .permute(0, 3, 1, 2)
        )
        pooled = self._functional.adaptive_avg_pool2d(spatial, POOL_GRID)
        pooled = pooled.permute(0, 2, 3, 1).reshape(
            POOL_GRID[0] * POOL_GRID[1],
            FEATURE_DIM,
        )
        np = self._numpy
        feature_fp16 = pooled.numpy().astype(np.float16)
        if not np.isfinite(feature_fp16).all():
            raise ObserverContractError(
                "float16 feature round trip produced non-finite values"
            )
        self._write_cached_feature(path, feature_fp16)
        return self._load_cached_feature(path), False

    def predict_with_metadata(self, image: Any) -> dict[str, Any]:
        """Predict all seven fields for every frozen seed.

        The returned ``cache_hit`` describes the shared encoder feature.
        Probe inference is always rerun for all three seeds.
        """

        record = self._read_image(image)
        feature, cache_hit = self._feature(record)
        predictions: dict[int, dict[str, int]] = {}
        with self._torch.inference_mode():
            for seed in PROBE_SEEDS:
                logits = self._heads[seed](feature)
                if (
                    tuple(logits.shape)
                    != (1, POOL_GRID[0] * POOL_GRID[1], OUTPUT_CHANNELS)
                    or not self._torch.isfinite(logits).all()
                ):
                    raise ObserverContractError(
                        f"probe seed {seed} produced invalid logits"
                    )
                predictions[seed] = decode_probe_logits(
                    logits[0].detach().cpu().tolist()
                )
        return {
            "png_sha256": record.png_sha256,
            "cache_hit": cache_hit,
            "visual_condition_id": VISUAL_CONDITION_ID,
            "predictions": predictions,
        }

    def feature_with_metadata(self, image: Any) -> dict[str, Any]:
        """Return the frozen pooled latent used by predictor and probe paths.

        The tensor is a CPU float32 ``[1,49,768]`` value obtained after the
        registered float16 cache round trip.  Runtime code may move a copy to
        the predictor device; the cached scientific value is unchanged.
        """

        record = self._read_image(image)
        feature, cache_hit = self._feature(record)
        return {
            "png_sha256": record.png_sha256,
            "cache_hit": cache_hit,
            "visual_condition_id": VISUAL_CONDITION_ID,
            "feature": feature.detach().cpu().float(),
        }

    def decode_feature(self, feature: Any, *, probe_seed: int) -> dict[str, int]:
        """Decode one finite ``[1,49,768]`` latent with one frozen probe."""

        self.load()
        if probe_seed not in PROBE_SEEDS:
            raise ObserverContractError(f"unknown frozen probe seed: {probe_seed}")
        value = feature.detach().cpu().float()
        if tuple(value.shape) != (1, 49, FEATURE_DIM) or not self._torch.isfinite(
            value
        ).all():
            raise ObserverContractError("probe input must be finite [1,49,768]")
        with self._torch.inference_mode():
            logits = self._heads[probe_seed](value)
        if tuple(logits.shape) != (1, 49, OUTPUT_CHANNELS):
            raise ObserverContractError("probe logits shape differs")
        return decode_probe_logits(logits[0].tolist())

    def predict(self, image: Any) -> dict[int, dict[str, int]]:
        """Return ``{seed: seven_field_prediction}`` for one observation."""

        return self.predict_with_metadata(image)["predictions"]
