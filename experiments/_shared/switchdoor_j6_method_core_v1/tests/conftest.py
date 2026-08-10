from __future__ import annotations

from pathlib import Path

import pytest

from switchdoor_j6_method_core import load_suite_config

CORE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def suite_config() -> dict:
    return load_suite_config(CORE_ROOT / "config" / "suite.json")
