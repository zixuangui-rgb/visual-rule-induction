from __future__ import annotations

import tempfile
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    read_json,
    read_jsonl,
    require_exact_keys,
    sha256_file,
    write_json,
    write_jsonl,
)
from .config import RULE_ORDER, load_config

PANEL_KEYS = {
    "schema_version",
    "sample_id",
    "root_id",
    "split",
    "gold_rule_id",
    "target_text",
    "support_frame_ids",
    "query_frame_ids",
    "actions",
}


def _load_j6_domain() -> Any:
    try:
        from j6_direct_latent import domain
    except ImportError as exc:  # pragma: no cover - server integration path
        raise RuntimeError(
            "install the J6 package and repository root before preparing J7 data"
        ) from exc
    return domain


def _join_j6_tasks(data_root: Path) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    tasks = read_jsonl(data_root / "tasks" / "confirmation.jsonl")
    labels = read_jsonl(data_root / "private" / "labels_confirmation.jsonl")
    by_sample = {str(row.get("sample_id")): row for row in labels}
    if len(by_sample) != len(labels) or {
        str(row.get("sample_id")) for row in tasks
    } != set(by_sample):
        raise ContractError("J6 confirmation task/label identities differ")
    return [(task, by_sample[str(task["sample_id"])]) for task in tasks]


def build_panel(
    j6_data_dir: str | Path,
    output_dir: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the matched J7 panel from the existing J6 confirmation artifacts.

    This writes only identities and labels. RGB and latent arrays remain in the
    upstream J6 artifact directories and never become language-model text.
    """

    config = load_config(config_path)
    source = Path(j6_data_dir)
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise ContractError("refusing to mix a J7 panel into a non-empty directory")
    destination.mkdir(parents=True, exist_ok=True)
    required = (
        source / "frames.jsonl",
        source / "private" / "roots.jsonl",
        source / "tasks" / "confirmation.jsonl",
        source / "private" / "labels_confirmation.jsonl",
        source / "data_receipt.json",
    )
    if any(not path.is_file() for path in required):
        raise ContractError("one or more required J6 data artifacts are missing")

    domain = _load_j6_domain()
    roots = {
        str(row["source_root_id"]): row
        for row in read_jsonl(source / "private" / "roots.jsonl")
        if row.get("j6_split") == "confirmation"
    }
    if len(roots) != int(config["data"]["roots"]):
        raise ContractError("J6 confirmation root denominator differs")

    frame_rows = read_jsonl(source / "frames.jsonl")
    frames_by_id = {str(row["frame_id"]): row for row in frame_rows}
    if len(frames_by_id) != len(frame_rows):
        raise ContractError("J6 frame IDs are duplicated")
    query_lookup: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in frame_rows:
        if row.get("split") != "confirmation" or "query" not in row.get("roles", []):
            continue
        for root_id in row.get("source_root_ids", []):
            if str(root_id) in roots:
                query_lookup[(str(root_id), str(row.get("target_text")))].add(
                    str(row["frame_id"])
                )

    panel: list[dict[str, Any]] = []
    per_root_support_histories: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    per_root_query_histories: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    per_root_q0: dict[str, set[str]] = defaultdict(set)
    for task, label in _join_j6_tasks(source):
        root_id = str(label.get("root_id"))
        rule_id = str(label.get("gold_rule_id"))
        if root_id not in roots or rule_id not in RULE_ORDER:
            raise ContractError("J6 task references an unregistered root or rule")
        history = task.get("history")
        if not isinstance(history, Mapping) or history.get("actions") != [
            "INTERACT",
            "INTERACT",
        ]:
            raise ContractError("J6 support actions differ from the J7 contract")
        support_items = history.get("frames")
        if not isinstance(support_items, list) or len(support_items) != 3:
            raise ContractError("J6 support history must contain H0/H1/H2")
        support_ids = tuple(str(item.get("frame_id")) for item in support_items)
        if any(frame_id not in frames_by_id for frame_id in support_ids):
            raise ContractError("J6 support history references a missing frame")

        source_root = roots[root_id]
        spec = domain.legacy_spec_to_world(source_root["world_spec"])
        root_index = int(source_root["generation_index"])
        support_color = domain.Color.RED if root_index % 2 == 0 else domain.Color.BLUE
        query_color = support_color.other
        rule = domain.rule_from_id(rule_id)
        expected_support = domain.support_states(spec, rule, support_color)
        expected_query = domain.support_states(spec, rule, query_color)
        actual_support_text = tuple(
            str(frames_by_id[frame_id]["target_text"]) for frame_id in support_ids
        )
        if actual_support_text != tuple(
            domain.canonical_state_completion(state, spec) for state in expected_support
        ):
            raise ContractError(
                "J6 support frame order/state differs from its gold rule"
            )
        query_ids: list[str] = []
        for state in expected_query:
            target = domain.canonical_state_completion(state, spec)
            matches = query_lookup.get((root_id, target), set())
            if len(matches) != 1:
                raise ContractError("query state does not map to exactly one J6 frame")
            query_ids.append(next(iter(matches)))
        query_tuple = tuple(query_ids)
        support_switch = frames_by_id[support_ids[0]]["target"]["agent_on_switch"]
        query_switch = frames_by_id[query_tuple[0]]["target"]["agent_on_switch"]
        if support_switch == query_switch:
            raise ContractError("support and query do not use opposite switches")
        per_root_support_histories[root_id].add(support_ids)
        per_root_query_histories[root_id].add(query_tuple)
        per_root_q0[root_id].add(query_tuple[0])
        panel.append(
            {
                "schema_version": 1,
                "sample_id": str(task["sample_id"]),
                "root_id": root_id,
                "split": "confirmation",
                "gold_rule_id": rule_id,
                "target_text": str(label["target_text"]),
                "support_frame_ids": list(support_ids),
                "query_frame_ids": list(query_tuple),
                "actions": ["INTERACT", "INTERACT"],
            }
        )

    if any(len(values) != 4 for values in per_root_support_histories.values()):
        raise ContractError("observed support histories do not uniquely identify C0-C3")
    if any(len(values) != 4 for values in per_root_query_histories.values()):
        raise ContractError("observed query histories do not uniquely identify C0-C3")
    if any(len(values) != 1 for values in per_root_q0.values()):
        raise ContractError("Q0 is not identical across C0-C3 within a root")
    panel.sort(key=lambda row: (row["root_id"], RULE_ORDER.index(row["gold_rule_id"])))
    panel_path = destination / "panel.jsonl"
    write_jsonl(panel_path, panel)
    audit = audit_panel(panel_path, config_path=config_path)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "source_status": config["data"]["panel_status"],
        "panel_sha256": sha256_file(panel_path),
        "j6_data_receipt_sha256": sha256_file(source / "data_receipt.json"),
        "j6_frames_sha256": sha256_file(source / "frames.jsonl"),
        "j6_confirmation_tasks_sha256": sha256_file(
            source / "tasks" / "confirmation.jsonl"
        ),
        "j6_confirmation_labels_sha256": sha256_file(
            source / "private" / "labels_confirmation.jsonl"
        ),
        "audit": audit,
        "performance_gate": None,
    }
    write_json(destination / "panel_receipt.json", receipt)
    return receipt


def audit_panel(
    panel_path: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    rows = read_jsonl(panel_path)
    expected_samples = int(config["data"]["samples"])
    expected_roots = int(config["data"]["roots"])
    if len(rows) != expected_samples:
        raise ContractError(
            f"panel sample count differs: {len(rows)} != {expected_samples}"
        )
    samples: set[str] = set()
    by_root: dict[str, set[str]] = defaultdict(set)
    q0_by_root: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        require_exact_keys(row, PANEL_KEYS, label="J7 panel row")
        sample_id = str(row.get("sample_id"))
        root_id = str(row.get("root_id"))
        rule_id = str(row.get("gold_rule_id"))
        support = row.get("support_frame_ids")
        query = row.get("query_frame_ids")
        if (
            row.get("schema_version") != 1
            or row.get("split") != "confirmation"
            or not sample_id
            or sample_id in samples
            or not root_id
            or rule_id not in RULE_ORDER
            or rule_id in by_root[root_id]
            or not isinstance(support, list)
            or len(support) != 3
            or not isinstance(query, list)
            or len(query) != 3
            or any(not isinstance(item, str) or not item for item in [*support, *query])
            or row.get("actions") != ["INTERACT", "INTERACT"]
            or not isinstance(row.get("target_text"), str)
        ):
            raise ContractError("J7 panel identity, history, or label contract differs")
        samples.add(sample_id)
        by_root[root_id].add(rule_id)
        q0_by_root[root_id].add(str(query[0]))
    if len(by_root) != expected_roots:
        raise ContractError("J7 panel root denominator differs")
    if any(values != set(RULE_ORDER) for values in by_root.values()):
        raise ContractError("every J7 root must contain exactly C0-C3")
    if any(len(values) != 1 for values in q0_by_root.values()):
        raise ContractError("Q0 differs across a root quartet")
    return {
        "roots": len(by_root),
        "samples": len(rows),
        "rule_counts": {
            rule: sum(rule in values for values in by_root.values())
            for rule in RULE_ORDER
        },
        "q0_shared_within_every_root": True,
    }


def audit_panel_against_j6(
    panel_path: str | Path,
    panel_receipt_path: str | Path,
    j6_data_dir: str | Path,
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Rebuild the panel from J6 source artifacts and require an exact match."""

    config = load_config(config_path)
    receipt = read_json(panel_receipt_path)
    structural = audit_panel(panel_path, config_path=config_path)
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("panel_sha256") != sha256_file(panel_path)
        or receipt.get("audit") != structural
        or receipt.get("performance_gate") is not None
    ):
        raise ContractError("panel receipt contract differs")
    with tempfile.TemporaryDirectory(prefix="j7-panel-reaudit-") as temporary:
        regenerated = build_panel(
            j6_data_dir,
            temporary,
            config_path=config_path,
        )
        regenerated_panel = Path(temporary) / "panel.jsonl"
        if (
            sha256_file(regenerated_panel) != sha256_file(panel_path)
            or regenerated["j6_data_receipt_sha256"]
            != receipt.get("j6_data_receipt_sha256")
            or regenerated["j6_frames_sha256"] != receipt.get("j6_frames_sha256")
            or regenerated["j6_confirmation_tasks_sha256"]
            != receipt.get("j6_confirmation_tasks_sha256")
            or regenerated["j6_confirmation_labels_sha256"]
            != receipt.get("j6_confirmation_labels_sha256")
        ):
            raise ContractError(
                "panel is not the deterministic view of current J6 data"
            )
    return structural
