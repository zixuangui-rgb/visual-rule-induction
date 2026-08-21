"""V3.3-compatible 448-RGB adapter for Stage 1A public states.

The symbolic Stage 1A environment remains the source of physics.  Rendering is
delegated to the historical V3.3 renderer after a lossless conversion of the
public layout/state.  PNG names are SHA-256 digests of their bytes, so neither a
target label nor a root/split path can leak through a model-visible frame ID.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

from .bindings import stage1a_modules
from .config import ContractError, file_sha256


RENDER_RESOLUTION = 448
_V33_PACKAGE = "switchdoor_action_jepa_v3_3"
_V33_CACHE: dict[Path, ModuleType] = {}


def _adjacent_v33_root() -> Path:
    return (
        Path(__file__).resolve().parents[4]
        / "switchdoor_action_jepa_v3_3_noisy_history"
    )


def _normalise_v33_root(source_root: str | Path) -> Path:
    root = Path(source_root).expanduser().resolve()
    if root.name == "src" and (root / _V33_PACKAGE).is_dir():
        root = root.parent
    if not (root / "src" / _V33_PACKAGE / "env.py").is_file():
        raise ContractError(f"V3.3 renderer source is missing under: {root}")
    return root


def _belongs_to(module: ModuleType, source: Path) -> bool:
    location = getattr(module, "__file__", None)
    if not location:
        return False
    try:
        Path(location).resolve().relative_to(source.resolve())
    except ValueError:
        return False
    return True


def _import_v33_from_root(root: Path) -> ModuleType:
    cached = _V33_CACHE.get(root)
    if cached is not None:
        return cached
    source = root / "src"
    existing = sys.modules.get(_V33_PACKAGE)
    if existing is not None and not _belongs_to(existing, source):
        raise ContractError(
            "the V3.3 package is already imported from another tree; do not mix renderers"
        )
    source_text = str(source)
    inserted = False
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
        inserted = True
    try:
        importlib.invalidate_caches()
        module = importlib.import_module(f"{_V33_PACKAGE}.env")
    except (ImportError, ModuleNotFoundError) as error:
        raise ContractError(f"cannot import the V3.3 renderer from {root}") from error
    finally:
        if inserted:
            try:
                sys.path.remove(source_text)
            except ValueError:
                pass
    if not _belongs_to(module, source):
        raise ContractError("the V3.3 renderer resolved outside the requested source tree")
    _V33_CACHE[root] = module
    return module


def v33_env(source_root: str | Path | None = None) -> ModuleType:
    """Resolve the historical V3.3 environment module containing ``render_png``."""

    if source_root is not None:
        return _import_v33_from_root(_normalise_v33_root(source_root))
    try:
        return importlib.import_module(f"{_V33_PACKAGE}.env")
    except (ImportError, ModuleNotFoundError):
        adjacent = _adjacent_v33_root().resolve()
        if not (adjacent / "src" / _V33_PACKAGE / "env.py").is_file():
            raise ContractError(
                "the historical V3.3 renderer is neither installed nor adjacent"
            )
        return _import_v33_from_root(adjacent)


def _layout_dict(layout: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(layout, Mapping):
        value = dict(layout)
    else:
        modules = stage1a_modules()
        try:
            value = modules.env.layout_to_dict(layout)
        except (AttributeError, TypeError, ValueError) as error:
            raise ContractError("layout is not a Stage 1A public layout") from error
    required = {"walls", "start", "button", "door", "green_goal", "blue_goal"}
    if not required <= set(value):
        raise ContractError(f"public layout is missing fields: {sorted(required - set(value))}")
    return value


def _state_dict(state: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(state, Mapping):
        value = dict(state)
    else:
        modules = stage1a_modules()
        try:
            value = modules.env.state_to_dict(state)
        except (AttributeError, TypeError, ValueError) as error:
            raise ContractError("state is not a Stage 1A public state") from error
    if set(value) != {"agent", "door_open", "terminated"}:
        raise ContractError("public state must contain exactly agent/door_open/terminated")
    return value


def _v33_objects(
    layout: Mapping[str, Any] | Any,
    state: Mapping[str, Any] | Any,
    *,
    source_root: str | Path | None,
) -> tuple[ModuleType, Any, Any]:
    module = v33_env(source_root)
    layout_value = _layout_dict(layout)
    state_value = _state_dict(state)
    try:
        v33_layout = module.layout_from_dict(layout_value)
        row, col = state_value["agent"]
        v33_state = module.State(
            module.Position(int(row), int(col)),
            bool(state_value["door_open"]),
            bool(state_value["terminated"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("Stage 1A public layout/state cannot be represented by V3.3") from error
    return module, v33_layout, v33_state


def validate_png(png: bytes, *, resolution: int = RENDER_RESOLUTION) -> None:
    """Fail closed unless bytes decode to the registered RGB frame geometry."""

    if resolution != RENDER_RESOLUTION:
        raise ContractError("Stage 1B formal rendering is fixed at 448x448")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(png)) as image:
            image.load()
            valid_image = (
                image.format == "PNG"
                and image.mode == "RGB"
                and image.size == (resolution, resolution)
            )
            if not valid_image:
                raise ContractError("renderer output is not a 448x448 RGB PNG")
    except ImportError as error:
        raise ContractError("Pillow is required to validate V3.3 RGB frames") from error
    except (OSError, ValueError) as error:
        raise ContractError("renderer output is not a valid PNG") from error


def render_png(
    layout: Mapping[str, Any] | Any,
    state: Mapping[str, Any] | Any,
    *,
    resolution: int = RENDER_RESOLUTION,
    source_root: str | Path | None = None,
) -> bytes:
    """Render one public successor state with the exact V3.3 implementation."""

    if resolution != RENDER_RESOLUTION:
        raise ContractError("Stage 1B renderer resolution is registered as 448")
    module, v33_layout, v33_state = _v33_objects(layout, state, source_root=source_root)
    png = module.render_png(v33_layout, v33_state, resolution=resolution)
    if not isinstance(png, bytes):
        raise ContractError("V3.3 render_png did not return bytes")
    validate_png(png, resolution=resolution)
    return png


def frame_content_id(png: bytes) -> str:
    """Return the model-visible, content-only identity for a rendered frame."""

    return hashlib.sha256(png).hexdigest()


def frame_path(frames_directory: str | Path, frame_id: str) -> Path:
    if len(frame_id) != 64 or any(character not in "0123456789abcdef" for character in frame_id):
        raise ContractError("frame_id must be a lowercase SHA-256 digest")
    return Path(frames_directory) / f"{frame_id}.png"


def store_png(frames_directory: str | Path, png: bytes) -> str:
    """Write a PNG once under its content digest and verify all cache hits."""

    validate_png(png)
    identity = frame_content_id(png)
    destination = frame_path(frames_directory, identity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if file_sha256(destination) != identity:
            raise ContractError(f"content-addressed frame changed: {destination.name}")
        return identity
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{identity}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(png)
            handle.flush()
            os.fsync(handle.fileno())
        if file_sha256(temporary) != identity:
            raise ContractError("temporary PNG digest changed while writing")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    if file_sha256(destination) != identity:
        raise ContractError("stored PNG does not match its content address")
    return identity


def render_and_store(
    frames_directory: str | Path,
    layout: Mapping[str, Any] | Any,
    state: Mapping[str, Any] | Any,
    *,
    source_root: str | Path | None = None,
) -> str:
    """Render one real public successor and return its deduplicated content ID."""

    return store_png(
        frames_directory,
        render_png(layout, state, resolution=RENDER_RESOLUTION, source_root=source_root),
    )


def verify_frame(path: str | Path, *, expected_id: str | None = None) -> str:
    """Verify a cached frame's filename, bytes, and registered image geometry."""

    source = Path(path)
    if not source.is_file():
        raise ContractError(f"missing cached frame: {source}")
    identity = file_sha256(source)
    required = source.stem if expected_id is None else expected_id
    if identity != required or source.stem != required:
        raise ContractError(f"frame content/filename identity mismatch: {source.name}")
    validate_png(source.read_bytes())
    return identity


def renderer_identity(source_root: str | Path | None = None) -> dict[str, Any]:
    """Return a receipt for the concrete historical renderer implementation."""

    module = v33_env(source_root)
    location = getattr(module, "__file__", None)
    if not location or not Path(location).is_file():
        raise ContractError("V3.3 renderer source file cannot be identified")
    return {
        "source_protocol_id": "switchdoor-action-jepa-v3-3-noisy-history",
        "module": f"{_V33_PACKAGE}.env",
        "module_sha256": file_sha256(location),
        "resolution": RENDER_RESOLUTION,
        "pixel_mode": "RGB",
        "frame_identity": "sha256_png_content",
    }
