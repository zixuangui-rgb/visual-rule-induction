from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for source in (
    ROOT / "src",
    ROOT / "environment" / "three_level_switchdoor_generator_v1" / "src",
):
    text = str(source)
    if text not in sys.path:
        sys.path.insert(0, text)
