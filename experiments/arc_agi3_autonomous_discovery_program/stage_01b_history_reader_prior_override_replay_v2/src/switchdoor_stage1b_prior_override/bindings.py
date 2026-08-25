"""Audited, read-only bindings to the completed Stage 1B replay-v1 package.

The v2 package deliberately does not copy model, encoder, renderer, or symbolic
replay implementations from v1.  This module resolves one concrete v1 source
tree, rejects mixed imports, and exposes only the modules used by v2.  The
scientific identity returned here is path independent; paths remain runtime
metadata and may be adapted on the server.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

V1_PACKAGE = "switchdoor_stage1b_replay"
V1_PROTOCOL_ID = "arc-agi3-stage01b-history-reader-replay-v1"
_MODULE_NAMES = (
    "config",
    "bindings",
    "models",
    "features",
    "train",
    "render_adapter",
    "replay",
)


class BindingError(RuntimeError):
    """Raised when v1 code resolves to a missing or mixed scientific source."""


@dataclass(frozen=True, slots=True)
class Stage1BV1Modules(Mapping[str, ModuleType]):
    """Attribute- and mapping-style access to the explicitly bound v1 modules."""

    config: ModuleType
    bindings: ModuleType
    models: ModuleType
    features: ModuleType
    train: ModuleType
    render_adapter: ModuleType
    replay: ModuleType

    def __getitem__(self, key: str) -> ModuleType:
        if key not in _MODULE_NAMES:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_MODULE_NAMES)

    def __len__(self) -> int:
        return len(_MODULE_NAMES)


_CACHE: dict[Path, Stage1BV1Modules] = {}


def adjacent_v1_root() -> Path:
    """Return the repository-relative v1 experiment root."""

    return Path(__file__).resolve().parents[3] / "stage_01b_history_reader_replay_v1"


def _normalise_v1_root(base: str | Path) -> Path:
    root = Path(base).expanduser().resolve()
    if root.name == "src" and (root / V1_PACKAGE).is_dir():
        root = root.parent
    package = root / "src" / V1_PACKAGE
    required = (
        package / "config.py",
        package / "models.py",
        package / "features.py",
        package / "train.py",
        root / "config" / "experiment.json",
        root / "EXPERIMENT_PROTOCOL.zh.md",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise BindingError(f"Stage 1B replay-v1 source is incomplete under {root}: {missing}")
    return root


def _module_belongs_to(module: ModuleType, source_root: Path) -> bool:
    location = getattr(module, "__file__", None)
    if not location:
        return False
    try:
        Path(location).resolve().relative_to(source_root.resolve())
    except ValueError:
        return False
    return True


def _import_from_root(root: Path) -> Stage1BV1Modules:
    cached = _CACHE.get(root)
    if cached is not None:
        return cached
    source_root = root / "src"
    existing = sys.modules.get(V1_PACKAGE)
    if existing is not None and not _module_belongs_to(existing, source_root):
        raise BindingError(
            f"{V1_PACKAGE} is already imported from another source tree; "
            "start a fresh process rather than mixing frozen implementations"
        )
    source_text = str(source_root)
    inserted = False
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
        inserted = True
    try:
        importlib.invalidate_caches()
        loaded = {name: importlib.import_module(f"{V1_PACKAGE}.{name}") for name in _MODULE_NAMES}
    except (ImportError, ModuleNotFoundError) as error:
        raise BindingError(f"cannot import Stage 1B replay-v1 from {root}") from error
    finally:
        if inserted:
            try:
                sys.path.remove(source_text)
            except ValueError:
                pass
    if not all(_module_belongs_to(module, source_root) for module in loaded.values()):
        raise BindingError("Stage 1B replay-v1 modules resolved to mixed source trees")
    result = Stage1BV1Modules(**loaded)
    _CACHE[root] = result
    return result


def stage1b_v1_modules(base: str | Path | None = None) -> Stage1BV1Modules:
    """Resolve v1 from an explicit source root or the adjacent repository package.

    An explicit root is recommended in server commands.  The adjacent root is a
    deterministic checkout fallback, not a scientific requirement on an
    absolute path.
    """

    candidate = adjacent_v1_root() if base is None else Path(base)
    return _import_from_root(_normalise_v1_root(candidate))


def stage1b_v1_root(base: str | Path | None = None) -> Path:
    """Return the concrete source root used by :func:`stage1b_v1_modules`."""

    candidate = adjacent_v1_root() if base is None else Path(base)
    return _normalise_v1_root(candidate)


def load_v1_config(base: str | Path | None = None) -> dict[str, Any]:
    """Load v1 through its own formal validator and frozen file digest."""

    root = stage1b_v1_root(base)
    modules = stage1b_v1_modules(root)
    value = modules.config.load_config(root / "config" / "experiment.json")
    if not isinstance(value, dict):
        raise BindingError("Stage 1B replay-v1 config loader returned a non-object")
    if value.get("protocol_id") != V1_PROTOCOL_ID:
        raise BindingError("Stage 1B replay-v1 protocol identity differs")
    return value


def v1_scientific_identity(base: str | Path | None = None) -> dict[str, Any]:
    """Return path-independent v1 code/config/protocol identities."""

    root = stage1b_v1_root(base)
    modules = stage1b_v1_modules(root)
    config = load_v1_config(root)
    return {
        "protocol_id": V1_PROTOCOL_ID,
        "config_sha256": str(modules.config.scientific_config_sha256(config)),
        "config_file_sha256": str(modules.config.file_sha256(root / "config" / "experiment.json")),
        "protocol_file_sha256": str(modules.config.file_sha256(root / "EXPERIMENT_PROTOCOL.zh.md")),
        "scientific_implementation_sha256": str(modules.config.scientific_implementation_sha256()),
    }


def prime_stage1a_binding(
    *,
    v1_base: str | Path | None = None,
    stage1a_base: str | Path | None = None,
) -> Mapping[str, ModuleType]:
    """Prime v1's Stage 1A binding so later shared replay uses one source tree."""

    modules = stage1b_v1_modules(v1_base)
    return modules.bindings.stage1a_modules(stage1a_base)


__all__ = [
    "V1_PACKAGE",
    "V1_PROTOCOL_ID",
    "BindingError",
    "Stage1BV1Modules",
    "adjacent_v1_root",
    "load_v1_config",
    "prime_stage1a_binding",
    "stage1b_v1_modules",
    "stage1b_v1_root",
    "v1_scientific_identity",
]
