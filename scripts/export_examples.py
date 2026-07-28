#!/usr/bin/env python3
"""Export non-model-input contact sheets from an audited prepared root."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from switchdoor_state_eval.audit import audit_prepared_dataset  # noqa: E402
from switchdoor_state_eval.common import (  # noqa: E402
    atomic_write_bytes,
    atomic_write_json,
    read_json,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    audit_prepared_dataset(args.prepared)
    source_map = read_json(args.prepared / "audit" / "contact_sheet_map.json")
    destination = ROOT / "examples"
    destination.mkdir(parents=True, exist_ok=True)
    exported = []
    for sheet in source_map["sheets"]:
        source = args.prepared / sheet["path"]
        output = destination / Path(sheet["path"]).name
        atomic_write_bytes(output, source.read_bytes(), overwrite=True)
        exported.append({**sheet, "path": output.relative_to(ROOT).as_posix()})
    atomic_write_json(
        destination / "contact_sheet_map.json",
        {
            "schema_version": 1,
            "formal_model_input": False,
            "note": "Human audit examples only; formal inputs are regenerated under prepared/public.",
            "sheets": exported,
        },
        overwrite=True,
    )
    print("EXAMPLES_EXPORTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
