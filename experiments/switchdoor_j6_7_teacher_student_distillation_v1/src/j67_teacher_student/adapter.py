from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, load_config


def load_contracts(
    method_config_path: str | Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], dict[str, Any]]:
    method = load_config(method_config_path)
    suite_path = (
        Path(method_config_path).resolve().parent.parent
        / method["shared_suite_contract"]["config_relative_path"]
    )
    try:
        from switchdoor_j6_method_core import load_suite_config
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "install the checked-in switchdoor_j6_method_core package first"
        ) from exc
    suite = load_suite_config(suite_path.resolve())
    if suite.get("protocol_id") != method["shared_suite_contract"]["protocol_id"]:
        raise RuntimeError("method and suite protocol IDs differ")
    return method, suite
