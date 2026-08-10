from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, load_config


class CoreAdapterError(RuntimeError):
    """The checked-in shared suite core is missing or incompatible."""


def load_contracts(
    method_config_path: str | Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], dict[str, Any]]:
    method = load_config(method_config_path)
    relative = method["shared_suite_contract"]["config_relative_path"]
    suite_path = Path(method_config_path).resolve().parent.parent / relative
    try:
        from switchdoor_j6_method_core import load_suite_config
    except ImportError as exc:  # pragma: no cover - packaging environment dependent
        raise CoreAdapterError(
            "install experiments/_shared/switchdoor_j6_method_core_v1 first"
        ) from exc
    suite = load_suite_config(suite_path.resolve())
    if suite.get("protocol_id") != method["shared_suite_contract"]["protocol_id"]:
        raise CoreAdapterError("method and shared suite protocol IDs differ")
    return method, suite
