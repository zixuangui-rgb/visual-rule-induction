from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]
for path in (REPOSITORY_ROOT / "src", PACKAGE_ROOT / "src"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)
