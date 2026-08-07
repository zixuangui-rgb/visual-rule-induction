from __future__ import annotations

from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]
for path in (PACKAGE_ROOT / "src", REPOSITORY_ROOT / "src"):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)
