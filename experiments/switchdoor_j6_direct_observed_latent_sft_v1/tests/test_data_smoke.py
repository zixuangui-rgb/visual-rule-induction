from __future__ import annotations

from collections import Counter

import pytest

from j6_direct_latent.common import (
    ContractError,
    package_root,
    read_jsonl,
    write_jsonl,
)
from j6_direct_latent.config import SPLITS, load_config
from j6_direct_latent.data import audit_prepared, prepare_data


def test_smoke_data_is_solvable_balanced_and_public_input_is_label_free(tmp_path) -> None:
    config = load_config()
    output = tmp_path / "data"
    receipt = prepare_data(
        output,
        source_manifest=package_root() / config["data"]["source_root_manifest"],
        smoke_roots_per_split=1,
    )
    assert receipt["formal"] is False
    audit = audit_prepared(output, formal=False)
    assert audit["split_roots"] == {split: 1 for split in SPLITS}
    assert audit["split_tasks"] == {split: 4 for split in SPLITS}
    for split in SPLITS:
        tasks = read_jsonl(output / "tasks" / f"{split}.jsonl")
        labels = read_jsonl(output / "private" / f"labels_{split}.jsonl")
        assert Counter(row["gold_rule_id"] for row in labels) == Counter(
            {"C0": 1, "C1": 1, "C2": 1, "C3": 1}
        )
        serialized = repr(tasks).lower()
        for forbidden in (
            "gold_rule",
            "switch_mapping",
            "door_response",
            "world_spec",
            "probe",
        ):
            assert forbidden not in serialized
        assert all(row["history"]["actions"] == ["INTERACT", "INTERACT"] for row in tasks)

    train_tasks_path = output / "tasks" / "train.jsonl"
    train_tasks = read_jsonl(train_tasks_path)
    train_tasks[0]["history"] = train_tasks[1]["history"]
    write_jsonl(train_tasks_path, train_tasks)
    with pytest.raises(ContractError, match="task history"):
        audit_prepared(output, formal=False)


def test_identical_public_history_never_maps_to_two_rules(tmp_path) -> None:
    config = load_config()
    output = tmp_path / "data"
    prepare_data(
        output,
        source_manifest=package_root() / config["data"]["source_root_manifest"],
        smoke_roots_per_split=2,
    )
    for split in SPLITS:
        tasks = read_jsonl(output / "tasks" / f"{split}.jsonl")
        labels = {
            row["sample_id"]: row
            for row in read_jsonl(output / "private" / f"labels_{split}.jsonl")
        }
        seen: dict[tuple[str, ...], str] = {}
        for task in tasks:
            signature = tuple(item["frame_id"] for item in task["history"]["frames"])
            rule = labels[task["sample_id"]]["gold_rule_id"]
            assert signature not in seen or seen[signature] == rule
            seen[signature] = rule
