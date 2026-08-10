"""Narrow imports for the shared suite core and its reference runner."""

from __future__ import annotations

import importlib
from typing import Any


class BackendError(RuntimeError):
    pass


def shared_core() -> Any:
    """Load the repository-shared scientific primitives with a clear error."""

    try:
        return importlib.import_module("switchdoor_j6_method_core")
    except ImportError as exc:  # pragma: no cover - installation concern
        raise BackendError(
            "install experiments/_shared/switchdoor_j6_method_core_v1 first"
        ) from exc


def shared_runner() -> Any:
    try:
        return importlib.import_module("switchdoor_j6_method_core.runner")
    except ImportError as exc:  # pragma: no cover - installation concern
        raise BackendError(
            "shared core runner is unavailable; install the registered core package"
        ) from exc
