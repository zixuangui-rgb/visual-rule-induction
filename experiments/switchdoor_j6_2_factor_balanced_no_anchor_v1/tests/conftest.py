from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SHARED_ROOT = Path(__file__).resolve().parents[3]
for path in (PACKAGE_ROOT / "src", SHARED_ROOT / "src"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)
