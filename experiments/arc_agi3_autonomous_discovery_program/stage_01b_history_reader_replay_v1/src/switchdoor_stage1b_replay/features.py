from __future__ import annotations

import hashlib
import importlib
import json
import math
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .models import (
    LATENT_DIM,
    LATENT_TOKENS,
    ContractError,
    V33ReaderBundle,
    canonical_json_sha256,
    file_sha256,
    load_v33_checkpoint_grid,
    state_dict_sha256,
)

NATIVE_TOKENS = 576
MODEL_INPUT_SIZE = 384
POOL_GRID = (7, 7)
MODEL_VISIBLE_EVENT_FIELDS = frozenset(
    {"frame_id", "action_index", "status_index", "event_order"}
)
_IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
_IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)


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


def _load_factory(spec: str, *, source_root: Path) -> Callable[..., Any]:
    if ":" not in spec:
        raise ContractError("V-JEPA factory must be module:function")
    module_name, function_name = spec.split(":", 1)
    source_text = str(source_root.resolve())
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    try:
        factory = getattr(importlib.import_module(module_name), function_name)
    except (ImportError, AttributeError) as error:
        raise ContractError("V-JEPA factory is not importable") from error
    if not callable(factory):
        raise ContractError("V-JEPA factory is not callable")
    return factory


def preprocess_vjepa_image(path: str | Path, *, input_size: int = MODEL_INPUT_SIZE) -> torch.Tensor:
    """Registered short-side resize, center crop, and ImageNet normalization."""

    if int(input_size) != MODEL_INPUT_SIZE:
        raise ContractError("formal V-JEPA input size must be 384")
    with Image.open(path) as source:
        image = source.convert("RGB")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ContractError("empty RGB frame")
        scale = input_size / min(width, height)
        # Match the registered V3.3 torchvision Resize(384, BILINEAR) recipe.
        resized = (
            max(input_size, int(width * scale)),
            max(input_size, int(height * scale)),
        )
        image = image.resize(resized, resample=Image.Resampling.BILINEAR)
        left = (resized[0] - input_size) // 2
        top = (resized[1] - input_size) // 2
        image = image.crop((left, top, left + input_size, top + input_size))
        array = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    if array.shape != (input_size, input_size, 3) or not np.isfinite(array).all():
        raise ContractError("preprocessed RGB frame is malformed")
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return (tensor - _IMAGENET_MEAN) / _IMAGENET_STD


def _native_tokens(value: Any, *, batch: int) -> torch.Tensor:
    if isinstance(value, Mapping):
        present = [
            key for key in ("tokens", "encoder_tokens", "last_hidden_state") if key in value
        ]
        if len(present) != 1:
            raise ContractError("V-JEPA mapping must expose exactly one registered token field")
        value = value[present[0]]
    if not isinstance(value, torch.Tensor):
        raise ContractError("V-JEPA encoder must return a tensor or registered token mapping")
    if tuple(value.shape) != (batch, NATIVE_TOKENS, LATENT_DIM):
        raise ContractError(
            f"V-JEPA native output must be [B,576,768], got {tuple(value.shape)}"
        )
    if not torch.is_floating_point(value) or not bool(torch.isfinite(value).all()):
        raise ContractError("V-JEPA native output must be finite floating point")
    return value.float()


def pool_native_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """Reference deterministic 24x24 to 7x7 spatial average pooling."""

    native = _native_tokens(tokens, batch=tokens.shape[0])
    grid = native.reshape(native.shape[0], 24, 24, LATENT_DIM).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(grid, POOL_GRID)
    result = pooled.permute(0, 2, 3, 1).reshape(native.shape[0], LATENT_TOKENS, LATENT_DIM)
    if tuple(result.shape) != (native.shape[0], LATENT_TOKENS, LATENT_DIM):
        raise ContractError("V-JEPA pooled output must be [B,49,768]")
    if not bool(torch.isfinite(result).all()):
        raise ContractError("V-JEPA pooled output is non-finite")
    return result


class ReferenceVJEPAEncoder:
    """Environment-adaptable real encoder with fixed weights/input/output semantics.

    The reference backend (or a server adapter) accepts the registered one-frame
    video tensor ``[B,3,1,384,384]`` and returns native ``[B,576,768]`` tokens.
    This wrapper owns preprocessing, the singleton temporal dimension, and the
    registered 24x24-to-7x7 pooling.
    """

    source_kind = "real_vjepa"
    is_mock = False

    def __init__(
        self,
        encoder: Callable[[torch.Tensor], Any],
        *,
        device: str | torch.device,
        identity: Mapping[str, Any],
    ) -> None:
        if not callable(encoder):
            raise ContractError("V-JEPA adapter is not callable")
        self.encoder = encoder
        self.device = torch.device(device)
        self.identity = dict(identity)
        if isinstance(encoder, torch.nn.Module):
            encoder.to(self.device).eval().requires_grad_(False)
            if any(parameter.requires_grad for parameter in encoder.parameters()):
                raise ContractError("a V-JEPA parameter remained trainable")

    def encode(self, paths: Sequence[str | Path]) -> torch.Tensor:
        if not paths:
            raise ContractError("V-JEPA encode batch is empty")
        images = torch.stack([preprocess_vjepa_image(path) for path in paths]).to(self.device)
        with torch.inference_mode():
            raw = self.encoder(images.unsqueeze(2))
            native = _native_tokens(raw, batch=len(paths))
            pooled = pool_native_tokens(native)
        return pooled.detach().cpu().float()

    __call__ = encode


def _create_reference_vjepa_model(
    *,
    source_root: Path,
    checkpoint_path: Path,
    checkpoint_key: str,
) -> torch.nn.Module:
    """Exact V3.3 V-JEPA 2.1 ViT-B/16 construction and strict EMA load."""

    source_text = str(source_root.resolve())
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    try:
        from app.vjepa_2_1.models import vision_transformer as vm
    except ImportError as error:
        raise ContractError("registered V-JEPA source module is not importable") from error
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
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping) or checkpoint_key not in checkpoint:
        raise ContractError(f"V-JEPA checkpoint lacks {checkpoint_key!r}")
    raw_state = checkpoint[checkpoint_key]
    if not isinstance(raw_state, Mapping) or not raw_state:
        raise ContractError("V-JEPA checkpoint state is malformed")
    state = {
        str(name).replace("module.", "").replace("backbone.", ""): value
        for name, value in raw_state.items()
    }
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ContractError("V-JEPA checkpoint state contains a non-tensor")
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("V-JEPA weights did not load strictly")
    return model


def load_reference_vjepa_encoder(
    *,
    config: Mapping[str, Any],
    source_root: str | Path,
    checkpoint_path: str | Path,
    factory_spec: str | None = None,
    device: str | torch.device,
) -> ReferenceVJEPAEncoder:
    upstream = config.get("upstream")
    encoder_config = upstream.get("encoder") if isinstance(upstream, Mapping) else None
    if not isinstance(encoder_config, Mapping):
        raise ContractError("encoder registration is missing")
    root = Path(source_root)
    checkpoint = Path(checkpoint_path)
    if _git_head(root) != encoder_config.get("source_commit"):
        raise ContractError("V-JEPA source commit differs")
    if not checkpoint.is_file() or file_sha256(checkpoint) != encoder_config.get(
        "checkpoint_sha256"
    ):
        raise ContractError("V-JEPA checkpoint identity differs")
    if int(encoder_config.get("model_input_size", -1)) != MODEL_INPUT_SIZE:
        raise ContractError("registered V-JEPA input size differs")
    if tuple(encoder_config.get("native_output_shape", ())) != (NATIVE_TOKENS, LATENT_DIM):
        raise ContractError("registered V-JEPA native shape differs")
    if tuple(encoder_config.get("pooled_output_shape", ())) != (LATENT_TOKENS, LATENT_DIM):
        raise ContractError("registered V-JEPA pooled shape differs")
    if factory_spec is None:
        encoder = _create_reference_vjepa_model(
            source_root=root,
            checkpoint_path=checkpoint,
            checkpoint_key=str(encoder_config["checkpoint_key"]),
        )
        factory_identity = "stage1b_reference_vjepa2_vit_base_384"
    else:
        factory = _load_factory(factory_spec, source_root=root)
        encoder = factory(
            config=dict(encoder_config),
            source_root=root,
            checkpoint_path=checkpoint,
            device=str(device),
        )
        factory_identity = factory_spec
    identity = {
        "factory": factory_identity,
        "source_root_commit": str(encoder_config["source_commit"]),
        "checkpoint_sha256": str(encoder_config["checkpoint_sha256"]),
        "checkpoint_key": str(encoder_config["checkpoint_key"]),
        "preprocess": str(encoder_config["preprocess"]),
        "interpolation": "bilinear",
        "native_output_shape": [NATIVE_TOKENS, LATENT_DIM],
        "encoder_input_shape": [3, 1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
        "pool_grid": list(POOL_GRID),
        "pooled_output_shape": [LATENT_TOKENS, LATENT_DIM],
        "source_kind": "real_vjepa",
        "mock": False,
    }
    return ReferenceVJEPAEncoder(encoder, device=device, identity=identity)


class ReaderLogitStore:
    """Per-split SQLite cache for the exact five-seed T7 two-logit grid."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = bool(read_only)
        if read_only:
            if not self.path.is_file():
                raise ContractError(f"missing reader-logit cache: {self.path}")
            uri = f"file:{self.path.resolve()}?mode=ro"
            self.connection = sqlite3.connect(uri, uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=FULL")
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS reader_logits("
                "frame_id TEXT, seed INTEGER, green REAL, blue REAL, "
                "PRIMARY KEY(frame_id,seed))"
            )
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS cache_metadata("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self.connection.commit()
        self._verify_schema()

    def __enter__(self) -> ReaderLogitStore:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def _verify_schema(self) -> None:
        rows = self.connection.execute("PRAGMA table_info(reader_logits)").fetchall()
        observed = [(row[1], str(row[2]).upper(), int(row[5])) for row in rows]
        expected = [
            ("frame_id", "TEXT", 1),
            ("seed", "INTEGER", 2),
            ("green", "REAL", 0),
            ("blue", "REAL", 0),
        ]
        if observed != expected:
            raise ContractError("reader_logits SQLite schema differs")

    def set_metadata(self, key: str, value: Any) -> None:
        if self.read_only:
            raise ContractError("cannot mutate a read-only reader-logit cache")
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        existing = self.connection.execute(
            "SELECT value FROM cache_metadata WHERE key=?", (str(key),)
        ).fetchone()
        if existing is not None and existing[0] != encoded:
            raise ContractError(f"reader-logit metadata collision: {key}")
        self.connection.execute(
            "INSERT OR IGNORE INTO cache_metadata(key,value) VALUES(?,?)", (str(key), encoded)
        )
        self.connection.commit()

    def metadata(self) -> dict[str, Any]:
        try:
            rows = self.connection.execute("SELECT key,value FROM cache_metadata").fetchall()
        except sqlite3.OperationalError:
            return {}
        return {key: json.loads(value) for key, value in rows}

    def put_many(self, rows: Iterable[tuple[str, int, float, float]]) -> None:
        if self.read_only:
            raise ContractError("cannot mutate a read-only reader-logit cache")
        with self.connection:
            for frame_id, seed, green, blue in rows:
                if not isinstance(frame_id, str) or len(frame_id) != 64:
                    raise ContractError("reader-logit frame identity is invalid")
                values = (float(green), float(blue))
                if not all(math.isfinite(value) for value in values):
                    raise ContractError("reader-logit value is non-finite")
                prior = self.connection.execute(
                    "SELECT green,blue FROM reader_logits WHERE frame_id=? AND seed=?",
                    (frame_id, int(seed)),
                ).fetchone()
                if prior is not None:
                    if tuple(float(value) for value in prior) != values:
                        raise ContractError("reader-logit cache collision")
                    continue
                self.connection.execute(
                    "INSERT INTO reader_logits(frame_id,seed,green,blue) VALUES(?,?,?,?)",
                    (frame_id, int(seed), values[0], values[1]),
                )

    def get(self, frame_id: str, seed: int) -> tuple[float, float]:
        row = self.connection.execute(
            "SELECT green,blue FROM reader_logits WHERE frame_id=? AND seed=?",
            (str(frame_id), int(seed)),
        ).fetchone()
        if row is None:
            raise ContractError(f"missing T7 logits for frame={frame_id}, seed={seed}")
        values = (float(row[0]), float(row[1]))
        if not all(math.isfinite(value) for value in values):
            raise ContractError("cached T7 logits are non-finite")
        return values

    def sequence(self, events: Sequence[Mapping[str, Any]], seed: int) -> torch.Tensor:
        if not isinstance(events, Sequence) or not events:
            raise ContractError("reader history must contain at least one event")
        order: list[int] = []
        logits: list[tuple[float, float]] = []
        for event in events:
            if not isinstance(event, Mapping) or set(event) != MODEL_VISIBLE_EVENT_FIELDS:
                raise ContractError("history event contains non-whitelisted model fields")
            frame_id = event.get("frame_id")
            if not isinstance(frame_id, str) or len(frame_id) != 64:
                raise ContractError("history frame_id is invalid")
            action, status, event_order = (
                event.get("action_index"),
                event.get("status_index"),
                event.get("event_order"),
            )
            if (
                isinstance(action, bool)
                or not isinstance(action, int)
                or not 0 <= action < 5
                or isinstance(status, bool)
                or not isinstance(status, int)
                or not 0 <= status < 2
                or isinstance(event_order, bool)
                or not isinstance(event_order, int)
            ):
                raise ContractError("history action/status/order is invalid")
            order.append(event_order)
            logits.append(self.get(frame_id, seed))
        if any(right != left + 1 for left, right in zip(order, order[1:])):
            raise ContractError("history event_order is not contiguous")
        return torch.tensor(logits, dtype=torch.float32)

    def verify_exact_grid(self, frame_ids: Sequence[str], seeds: Sequence[int]) -> None:
        expected = {(frame_id, int(seed)) for frame_id in frame_ids for seed in seeds}
        observed = {
            (str(frame_id), int(seed))
            for frame_id, seed in self.connection.execute(
                "SELECT frame_id,seed FROM reader_logits"
            ).fetchall()
        }
        if observed != expected:
            raise ContractError("reader-logit SQLite row grid is incomplete or contains extras")

    def require_formal(
        self,
        *,
        split: str,
        seeds: Sequence[int],
        config_sha256: str,
    ) -> dict[str, Any]:
        metadata = self.metadata()
        if (
            metadata.get("formal") is not True
            or metadata.get("mock") is not False
            or metadata.get("source_kind") != "real_vjepa"
            or metadata.get("split") != split
            or metadata.get("seeds") != [int(seed) for seed in seeds]
            or metadata.get("config_sha256") != config_sha256
        ):
            raise ContractError("reader-logit cache is not a bound formal real-V-JEPA cache")
        return metadata


def _frame_resolver(
    resolver: Mapping[str, str | Path] | Callable[[str], str | Path],
    frame_id: str,
) -> Path:
    value = resolver(frame_id) if callable(resolver) else resolver.get(frame_id)
    if value is None:
        raise ContractError(f"no PNG path for frame {frame_id}")
    return Path(value)


def _history_frames(histories: Sequence[Mapping[str, Any]], *, split: str) -> list[str]:
    identities: set[str] = set()
    for row in histories:
        if row.get("split") != split:
            raise ContractError("reader-logit cache received a row from another split")
        prefixes = row.get("prefixes")
        if not isinstance(prefixes, Mapping):
            raise ContractError("history row lacks prefixes")
        for prefix_name in ("p2_causal_cut", "p3_l2_start_full"):
            prefix = prefixes.get(prefix_name)
            events = prefix.get("events") if isinstance(prefix, Mapping) else None
            if not isinstance(events, Sequence) or not events:
                raise ContractError(f"history row lacks {prefix_name} events")
            for event in events:
                if not isinstance(event, Mapping) or set(event) != MODEL_VISIBLE_EVENT_FIELDS:
                    raise ContractError("model-visible history contains forbidden fields")
                frame_id = event.get("frame_id")
                if not isinstance(frame_id, str) or len(frame_id) != 64:
                    raise ContractError("history frame identity is invalid")
                identities.add(frame_id)
    if not identities:
        raise ContractError("history split contains no real successor frames")
    return sorted(identities)


def cache_reader_logits(
    config: Mapping[str, Any],
    *,
    split: str,
    histories: Sequence[Mapping[str, Any]],
    logit_db: str | Path,
    v33_dir: str | Path,
    encoder: ReferenceVJEPAEncoder,
    frame_resolver: Mapping[str, str | Path] | Callable[[str], str | Path],
    device: str | torch.device,
    batch_size: int = 64,
    formal: bool = True,
) -> dict[str, Any]:
    """Populate one split-specific real V-JEPA -> five-T7 SQLite cache."""

    if batch_size <= 0:
        raise ContractError("feature batch_size must be positive")
    if formal and (getattr(encoder, "is_mock", True) or encoder.source_kind != "real_vjepa"):
        raise ContractError("formal reader-logit caching rejects mock/non-V-JEPA encoders")
    config_hash = canonical_json_sha256(config)
    bundles = load_v33_checkpoint_grid(v33_dir, config=config, device=device)
    seeds = tuple(sorted(bundles))
    frames = _history_frames(histories, split=split)
    paths = [_frame_resolver(frame_resolver, frame_id) for frame_id in frames]
    if formal:
        for frame_id, path in zip(frames, paths, strict=True):
            if not path.is_file() or file_sha256(path) != frame_id:
                raise ContractError("formal frame_id is not its PNG content SHA-256")
    before = {
        seed: state_dict_sha256(bundle.t7_reader.state_dict())
        for seed, bundle in bundles.items()
    }
    with ReaderLogitStore(logit_db) as store:
        for start in range(0, len(frames), batch_size):
            batch_frames = frames[start : start + batch_size]
            batch_paths = paths[start : start + batch_size]
            latents = encoder.encode(batch_paths)
            if tuple(latents.shape) != (len(batch_frames), LATENT_TOKENS, LATENT_DIM):
                raise ContractError("reference V-JEPA encoder returned the wrong pooled shape")
            rows: list[tuple[str, int, float, float]] = []
            for seed, bundle in bundles.items():
                t7_device = next(bundle.t7_reader.parameters()).device
                with torch.inference_mode():
                    logits = bundle.t7_reader(latents.to(t7_device)).detach().cpu().float()
                if tuple(logits.shape) != (len(batch_frames), 2) or not bool(
                    torch.isfinite(logits).all()
                ):
                    raise ContractError("frozen T7 output is malformed")
                for frame_id, pair in zip(batch_frames, logits.tolist(), strict=True):
                    rows.append((frame_id, seed, float(pair[0]), float(pair[1])))
            store.put_many(rows)
        store.verify_exact_grid(frames, seeds)
        checkpoint_grid = {
            str(seed): {
                "file_sha256": bundle.checkpoint_sha256,
                "t7_state_sha256": bundle.t7_state_sha256,
                "history_state_sha256": bundle.history_state_sha256,
            }
            for seed, bundle in bundles.items()
        }
        metadata = {
            "protocol_id": config.get("protocol_id"),
            "config_sha256": config_hash,
            "split": split,
            "formal": bool(formal),
            "mock": bool(getattr(encoder, "is_mock", True)),
            "source_kind": str(getattr(encoder, "source_kind", "unknown")),
            "seeds": list(seeds),
            "unique_frames": len(frames),
            "frame_set_sha256": hashlib.sha256("\n".join(frames).encode()).hexdigest(),
            "encoder_identity": dict(encoder.identity),
            "upstream_v33_grid": checkpoint_grid,
        }
        for key, value in metadata.items():
            store.set_metadata(key, value)
    after = {
        seed: state_dict_sha256(bundle.t7_reader.state_dict())
        for seed, bundle in bundles.items()
    }
    if before != after:
        raise ContractError("a frozen T7 state changed while caching")
    receipt = {
        **metadata,
        "sqlite_path": str(Path(logit_db).resolve()),
        "sqlite_sha256": file_sha256(logit_db),
        "entries": len(frames) * len(seeds),
    }
    receipt["receipt_sha256"] = canonical_json_sha256(receipt)
    return receipt
