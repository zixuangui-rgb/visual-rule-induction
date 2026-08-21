"""Thin, audited bindings to the frozen Stage 1A reference package.

Stage 1B deliberately does not carry a second copy of the symbolic environment,
policy, or runner.  This module resolves the installed ``switchdoor_stage1a``
package (or the source tree in the adjacent Stage 1A experiment), exposes the
five modules used by Stage 1B, and records their scientific identity.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from .config import ContractError, file_sha256


_MODULE_NAMES = ("env", "policies", "runner", "data", "config")


@dataclass(frozen=True, slots=True)
class Stage1AModules(Mapping[str, ModuleType]):
    """Attribute- and mapping-style access to the frozen Stage 1A modules."""

    env: ModuleType
    policies: ModuleType
    runner: ModuleType
    data: ModuleType
    config: ModuleType

    def __getitem__(self, key: str) -> ModuleType:
        if key not in _MODULE_NAMES:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(_MODULE_NAMES)

    def __len__(self) -> int:
        return len(_MODULE_NAMES)


_CACHE: dict[Path, Stage1AModules] = {}


def _adjacent_stage1a_root() -> Path:
    return Path(__file__).resolve().parents[3] / "stage_01_active_goal_discovery_v1"


def _normalise_stage1a_root(base: str | Path | None) -> Path | None:
    if base is None:
        return None
    root = Path(base).expanduser().resolve()
    if root.name == "src" and (root / "switchdoor_stage1a").is_dir():
        root = root.parent
    if not (root / "src" / "switchdoor_stage1a").is_dir():
        raise ContractError(f"Stage 1A source package is missing under: {root}")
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


def _import_from_root(root: Path) -> Stage1AModules:
    cached = _CACHE.get(root)
    if cached is not None:
        return cached
    source_root = root / "src"
    existing = sys.modules.get("switchdoor_stage1a")
    if existing is not None and not _module_belongs_to(existing, source_root):
        raise ContractError(
            "switchdoor_stage1a is already imported from a different source tree; "
            "start a fresh process rather than mixing scientific implementations"
        )
    inserted = False
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
        inserted = True
    try:
        importlib.invalidate_caches()
        loaded = {
            name: importlib.import_module(f"switchdoor_stage1a.{name}")
            for name in _MODULE_NAMES
        }
    except (ImportError, ModuleNotFoundError) as error:
        raise ContractError(f"cannot import Stage 1A reference package from {root}") from error
    finally:
        if inserted:
            try:
                sys.path.remove(source_text)
            except ValueError:
                pass
    if not all(_module_belongs_to(module, source_root) for module in loaded.values()):
        raise ContractError("Stage 1A modules resolved to mixed source trees")
    result = Stage1AModules(**loaded)
    _CACHE[root] = result
    return result

def stage1a_modules(base: str | Path | None = None) -> Stage1AModules:
    """Return Stage 1A env/policies/runner/data/config without copying them.

    With an explicit ``base``, imports are required to resolve below that
    experiment's ``src`` directory.  Without one, an already installed package
    is preferred and the adjacent experiment source tree is the deterministic
    fallback used by the repository checkout.
    """

    explicit = _normalise_stage1a_root(base)
    if explicit is not None:
        return _import_from_root(explicit)
    try:
        loaded = {
            name: importlib.import_module(f"switchdoor_stage1a.{name}")
            for name in _MODULE_NAMES
        }
    except (ImportError, ModuleNotFoundError):
        adjacent = _adjacent_stage1a_root().resolve()
        if not (adjacent / "src" / "switchdoor_stage1a").is_dir():
            raise ContractError(
                "switchdoor_stage1a is neither installed nor present as the adjacent experiment"
            )
        return _import_from_root(adjacent)
    return Stage1AModules(**loaded)


def _resolved_experiment_root(base: str | Path | None, modules: Stage1AModules) -> Path:
    explicit = _normalise_stage1a_root(base)
    return explicit if explicit is not None else Path(modules.config.experiment_root()).resolve()


def load_stage1a_config(base: str | Path | None = None) -> dict[str, Any]:
    """Load and validate Stage 1A's canonical registered configuration."""

    modules = stage1a_modules(base)
    root = _resolved_experiment_root(base, modules)
    value = modules.config.load_config(root / "config" / "experiment.json")
    if not isinstance(value, dict):
        raise ContractError("Stage 1A config loader did not return an object")
    return value


def stage1a_identity(base: str | Path | None = None) -> dict[str, Any]:
    """Return a path-independent scientific identity plus optional data receipt."""

    modules = stage1a_modules(base)
    root = _resolved_experiment_root(base, modules)
    config_path = root / "config" / "experiment.json"
    protocol_path = root / "EXPERIMENT_PROTOCOL.zh.md"
    if not config_path.is_file() or not protocol_path.is_file():
        raise ContractError("Stage 1A config/protocol identity files are incomplete")
    config = load_stage1a_config(root)
    identity: dict[str, Any] = {
        "protocol_id": str(modules.config.PROTOCOL_ID),
        "config_sha256": str(modules.config.scientific_config_sha256(config)),
        "config_file_sha256": file_sha256(config_path),
        "protocol_sha256": file_sha256(protocol_path),
        "scientific_implementation_sha256": str(
            modules.config.scientific_implementation_sha256(config, root=root)
        ),
    }
    manifest = root / "data" / "manifest.json"
    if manifest.is_file():
        identity["data_manifest_sha256"] = file_sha256(manifest)
    return identity


def collect_stage1a_orbits(
    base: str | Path | None,
    *,
    require_audited: bool = True,
) -> set[str]:
    """Collect verified D4 orbit IDs from every retained Stage 1A root bank.

    Formal Stage 1B preparation uses the default ``require_audited=True``.  The
    non-formal option exists only for tiny smoke fixtures and still recomputes
    every orbit from its serialized layout rather than trusting a label.
    """

    modules = stage1a_modules(base)
    root = _resolved_experiment_root(base, modules)
    config = load_stage1a_config(root)
    if require_audited:
        modules.data.verify_manifest(config, base=root, expect_formal=True)
        for split in modules.config.SPLITS:
            for panel in modules.config.PANELS:
                modules.data.verify_partition(
                    config, panel, split, base=root, expect_formal=True
                )

    roots_directory = root / "data" / "roots"
    paths = sorted(roots_directory.glob("*.jsonl")) if roots_directory.is_dir() else []
    if require_audited and not paths:
        raise ContractError("audited Stage 1A root banks are missing")
    result: set[str] = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    import json

                    row = json.loads(line)
                    levels = row["levels"]
                except (KeyError, TypeError, ValueError) as error:
                    raise ContractError(
                        f"invalid Stage 1A root at {path.name}:{line_number}"
                    ) from error
                for level in levels:
                    layout = modules.env.layout_from_dict(level["layout"])
                    observed = str(modules.env.layout_orbit_key(layout))
                    if observed != str(level.get("layout_orbit_id")):
                        raise ContractError(
                            f"Stage 1A orbit label changed at {path.name}:{line_number}"
                        )
                    if observed in result:
                        raise ContractError("a D4 orbit is duplicated across Stage 1A banks")
                    result.add(observed)
    return result
