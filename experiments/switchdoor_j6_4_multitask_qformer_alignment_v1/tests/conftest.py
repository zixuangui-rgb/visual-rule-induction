from __future__ import annotations

import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
EXPERIMENTS = PACKAGE.parent
SHARED = EXPERIMENTS / "_shared" / "switchdoor_j6_method_core_v1" / "src"
for path in (PACKAGE / "src", SHARED):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
