from __future__ import annotations

from pathlib import Path
import tempfile

from switchdoor_state_eval.common import read_jsonl
from switchdoor_state_eval.dataset import prepare_dataset
from switchdoor_state_eval.protocol import load_protocol


_TEMP: tempfile.TemporaryDirectory[str] | None = None
_PREPARED: Path | None = None


def prepared_root() -> Path:
    global _TEMP, _PREPARED
    if _PREPARED is None:
        _TEMP = tempfile.TemporaryDirectory(prefix="switchdoor-tests.")
        _PREPARED = Path(_TEMP.name) / "prepared"
        prepare_dataset(_PREPARED, protocol=load_protocol())
    return _PREPARED


def answer_map() -> dict[str, dict[str, str]]:
    root = prepared_root()
    rows = (
        read_jsonl(root / "private" / "selection_labels.jsonl")
        + read_jsonl(root / "private" / "confirmation_labels.jsonl")
    )
    return {row["scene_id"]: row["target"] for row in rows}
