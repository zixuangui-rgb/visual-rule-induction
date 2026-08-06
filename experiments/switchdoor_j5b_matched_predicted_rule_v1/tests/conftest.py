from __future__ import annotations

import sys
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parents[1]

# Keep the package independently testable without installing it.  The first
# path is the experiment package; the second is the repository's registered
# SwitchDoor environment used by generation and scoring.
for source in (PACKAGE / "src", REPOSITORY / "src"):
    text = str(source)
    if text not in sys.path:
        sys.path.insert(0, text)
