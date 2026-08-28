from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest
from PIL import Image
from switchdoor_three_level.render import encode_png

from switchdoor_stage4.contracts import ContractError, bytes_sha256, canonical_json_bytes
from switchdoor_stage4.data import (
    build_causal_cube,
    data_paths,
    model_row,
    prepare_split,
    read_jsonl,
    require_dataset_receipt,
)
from switchdoor_stage4.topology import registry


def test_causal_cube_pairs_and_counterbalanced_decisions() -> None:
    root = registry("confirmation")[0]
    rows = [item.record for item in build_causal_cube(root)]
    assert len(rows) == 60
    pairs: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        pairs[str(row["pair_id"])].append(row)
    assert len(pairs) == 30
    assert sum(bool(pair[0]["informative_rule_twin"]) for pair in pairs.values()) == 4
    for pair in pairs.values():
        assert len(pair) == 2
        assert pair[0]["current_frame_id"] == pair[1]["current_frame_id"]
        assert pair[0]["action"] == pair[1]["action"]
        if pair[0]["informative_rule_twin"]:
            assert pair[0]["next_frame_id"] != pair[1]["next_frame_id"]
        else:
            assert pair[0]["next_frame_id"] == pair[1]["next_frame_id"]

    decision = [row for row in rows if row["decision"]]
    assert len(decision) == 40
    cells: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in decision:
        cells[(int(row["visual_twin"]), str(row["mapping"]), str(row["context_id"]))].append(
            row
        )
    assert len(cells) == 8
    gold = {key: {str(row["gold_action"]) for row in cell}.pop() for key, cell in cells.items()}
    for visual in (0, 1):
        assert (gold[(visual, "same_color", "red_switch_closed")] == "INTERACT")
        assert (gold[(visual, "cross_color", "blue_switch_closed")] == "INTERACT")
        assert (gold[(visual, "cross_color", "red_switch_closed")] != "INTERACT")
        assert (gold[(visual, "same_color", "blue_switch_closed")] != "INTERACT")


def test_model_row_is_a_strict_public_allowlist() -> None:
    row = build_causal_cube(registry("confirmation")[0])[0].record
    payload = model_row(row, "oracle_rule_jepa")
    assert set(payload) == {
        "current_frame_id",
        "candidate_action",
        "typed_rule_condition",
    }
    assert not set(payload) & {
        "root_id",
        "split",
        "gold_action",
        "next_frame_id",
        "current_state",
        "next_state",
    }


def test_registered_manifest_rejects_post_generation_truth_rewrite(tmp_path: Path) -> None:
    prepare_split("reserved_smoke", tmp_path)
    paths = data_paths(tmp_path)
    manifest = paths["transitions"] / "reserved_smoke.jsonl"
    rows = read_jsonl(manifest)
    old_frame_id = str(rows[0]["current_frame_id"])
    old_frame = paths["frames"] / f"{old_frame_id}.png"
    with Image.open(old_frame) as image:
        raw_rgb = image.convert("RGB").tobytes()
    recompressed = encode_png(raw_rgb, 448, 0)
    if bytes_sha256(recompressed) == old_frame_id:
        recompressed = encode_png(raw_rgb, 448, 9)
    new_frame_id = bytes_sha256(recompressed)
    (paths["frames"] / f"{new_frame_id}.png").write_bytes(recompressed)
    for row in rows:
        for key in ("current_frame_id", "next_frame_id"):
            if row[key] == old_frame_id:
                row[key] = new_frame_id
    manifest.write_bytes(b"\n".join(canonical_json_bytes(row) for row in rows) + b"\n")
    receipt_path = paths["audits"] / "dataset_reserved_smoke.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["transition_manifest_sha256"] = bytes_sha256(manifest.read_bytes())
    receipt_path.write_bytes(canonical_json_bytes(receipt) + b"\n")
    require_dataset_receipt("reserved_smoke", tmp_path)

    rows[0]["robust_remaining_distance"] = 0
    manifest.write_bytes(b"\n".join(canonical_json_bytes(row) for row in rows) + b"\n")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["transition_manifest_sha256"] = bytes_sha256(manifest.read_bytes())
    receipt_path.write_bytes(canonical_json_bytes(receipt) + b"\n")
    with pytest.raises(ContractError, match="preregistered identity"):
        require_dataset_receipt("reserved_smoke", tmp_path)
