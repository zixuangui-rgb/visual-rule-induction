from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent

REQUIRED = [
    "README.zh.md",
    "EXTERNAL_DEPENDENCIES.zh.md",
    "PACKAGE_MANIFEST.json",
    "evidence/LLM_REPORTED_RESULTS.zh.md",
    "experiments/switchdoor_vjepa_oracle_bridge_v2_balanced_probe/config/experiment.json",
    "experiments/switchdoor_vjepa_oracle_bridge_v2_balanced_probe/reports/FINAL_RESULTS.zh.md",
    "experiments/switchdoor_vjepa_oracle_bridge_v2_balanced_probe/reports/STRICT_AUDIT.zh.md",
    "experiments/switchdoor_vjepa_oracle_bridge_v2_balanced_probe/results/confirmation.jsonl",
    "experiments/switchdoor_j4c_evidence_path_comparison_v1/config/experiment.json",
    "experiments/switchdoor_j4c_evidence_path_comparison_v1/prompts/rule_contract.txt",
    "experiments/switchdoor_j2b_four_move_counterfactual_v1/config/experiment.json",
    "experiments/switchdoor_j2b_four_move_counterfactual_v1/FINAL_RESULTS.zh.md",
    "experiments/switchdoor_j2b_four_move_counterfactual_v1/results/FINAL_AUDIT.json",
]

FORBIDDEN_PARTS = {".venv", ".pytest_cache", "__pycache__", "cache"}


def parse_json_files() -> tuple[int, int]:
    json_count = 0
    jsonl_rows = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
            json_count += 1
        elif path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        raise ValueError(f"blank JSONL row: {path}:{line_number}")
                    json.loads(line)
                    jsonl_rows += 1
    return json_count, jsonl_rows


def main() -> None:
    missing = [relative for relative in REQUIRED if not (ROOT / relative).is_file()]
    if missing:
        raise SystemExit(f"missing required files: {missing}")

    forbidden = [
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*")
        if FORBIDDEN_PARTS.intersection(path.relative_to(ROOT).parts)
    ]
    if forbidden:
        raise SystemExit(f"forbidden generated paths present: {forbidden[:10]}")

    manifest = json.loads((ROOT / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
    if len(manifest.get("experiments", [])) != 3:
        raise SystemExit("PACKAGE_MANIFEST.json must register exactly three experiments")

    json_count, jsonl_rows = parse_json_files()
    file_count = sum(path.is_file() for path in ROOT.rglob("*"))
    print(
        json.dumps(
            {
                "status": "PACKAGE_OK",
                "experiments": 3,
                "files": file_count,
                "json_files_parsed": json_count,
                "jsonl_rows_parsed": jsonl_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
