from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    canonical_json,
    read_jsonl,
    refuse_nonempty_directory,
    require_exact_keys,
    sha256_bytes,
    sha256_file,
    sha256_json,
    write_json,
    write_jsonl,
)
from .config import SPLITS, load_config
from .domain import (
    ALL_RULES,
    RULE_ORDER,
    Color,
    canonical_state_completion,
    legacy_spec_to_world,
    observable_state,
    rule_from_id,
    support_states,
)

try:
    from visual_rule_baseline.renderer import audit_rendered_state, render_png
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("visual_rule_baseline must be installed") from exc


SOURCE_KEYS = {
    "schema_version",
    "j6_split",
    "source_split",
    "source_root_id",
    "generation_index",
    "generation_seed",
    "visual_orbit_hash",
    "world_spec",
}

FRAME_KEYS = {
    "schema_version",
    "frame_id",
    "split",
    "image_path",
    "png_sha256",
    "target",
    "target_text",
    "roles",
    "source_root_ids",
}

LABEL_KEYS = {
    "schema_version",
    "sample_id",
    "root_id",
    "split",
    "gold_rule_id",
    "target",
    "target_text",
}


def load_source_roots(
    path: str | Path, config: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    cfg = load_config() if config is None else dict(config)
    rows = read_jsonl(path)
    counts: Counter[str] = Counter()
    root_ids: set[str] = set()
    orbits: set[str] = set()
    per_split_indices: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        require_exact_keys(row, SOURCE_KEYS, label="source root")
        split = row.get("j6_split")
        if row.get("schema_version") != 1 or split not in SPLITS:
            raise ContractError("source root schema or split differs")
        if row.get("source_split") != cfg["data"]["source_split_mapping"][split]:
            raise ContractError("source split role differs from the registered mapping")
        root_id = row.get("source_root_id")
        orbit = row.get("visual_orbit_hash")
        index = row.get("generation_index")
        if (
            not isinstance(root_id, str)
            or not root_id
            or not isinstance(orbit, str)
            or len(orbit) != 64
            or isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
        ):
            raise ContractError("source root identity fields are invalid")
        if root_id in root_ids or orbit in orbits or index in per_split_indices[str(split)]:
            raise ContractError("source roots, visual orbits, or split indices overlap")
        legacy_spec_to_world(row["world_spec"])
        root_ids.add(root_id)
        orbits.add(orbit)
        per_split_indices[str(split)].add(index)
        counts[str(split)] += 1
    expected = Counter(cfg["data"]["source_root_counts"])
    if counts != expected:
        raise ContractError(f"source root counts differ: {dict(counts)} != {dict(expected)}")
    for split in SPLITS:
        if per_split_indices[split] != set(range(expected[split])):
            raise ContractError(f"source generation indices are not contiguous for {split}")
    return sorted(rows, key=lambda row: (SPLITS.index(row["j6_split"]), row["generation_index"]))


def export_source_roots(
    upstream_root: str | Path,
    output_path: str | Path,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export the small deterministic root/spec manifest; never copies PNG or latent files."""

    cfg = load_config() if config is None else dict(config)
    upstream = Path(upstream_root)
    mapping = {
        "train": "train",
        "dev": "dev",
        "confirmation": "final",
    }
    rows: list[dict[str, Any]] = []
    for j6_split, source_split in mapping.items():
        source = upstream / "data" / "scorer" / f"roots_{source_split}.jsonl"
        if not source.is_file():
            raise ContractError(f"upstream source-root file is missing: {source}")
        source_rows = sorted(
            read_jsonl(source), key=lambda row: int(row["generation_index"])
        )
        count = int(cfg["data"]["source_root_counts"][j6_split])
        if len(source_rows) < count:
            raise ContractError(f"upstream has too few roots for {j6_split}")
        for row in source_rows[:count]:
            rows.append(
                {
                    "schema_version": 1,
                    "j6_split": j6_split,
                    "source_split": source_split,
                    "source_root_id": row["root_id"],
                    "generation_index": row["generation_index"],
                    "generation_seed": row["generation_seed"],
                    "visual_orbit_hash": row["visual_orbit_hash"],
                    "world_spec": row["world_spec"],
                }
            )
    write_jsonl(output_path, rows)
    validated = load_source_roots(output_path, cfg)
    return {
        "rows": len(validated),
        "path": str(output_path),
        "sha256": sha256_file(output_path),
        "copied_images": 0,
        "copied_latents": 0,
    }


def _store_frame(
    output: Path,
    *,
    split: str,
    root_id: str,
    spec: Any,
    state: Any,
    role: str,
    renderer: str,
    resolution: int,
    registry: dict[str, dict[str, Any]],
) -> str:
    rgb, png = render_png(spec, state, renderer=renderer, resolution=resolution)
    audit = audit_rendered_state(
        spec, state, rgb, renderer=renderer, resolution=resolution
    )
    if not audit.get("pass"):
        raise ContractError("renderer audit failed")
    frame_id = sha256_bytes(png)
    relative = Path("images") / split / f"{frame_id}.png"
    path = output / relative
    if path.exists():
        if path.read_bytes() != png:
            raise ContractError("content-addressed PNG collision")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
    target = observable_state(state, spec)
    previous = registry.get(frame_id)
    if previous is not None:
        if previous["split"] != split or previous["target"] != target:
            raise ContractError("identical PNG maps to a different split or state target")
        previous["roles"] = sorted(set(previous["roles"]) | {role})
        previous["source_root_ids"] = sorted(
            set(previous["source_root_ids"]) | {root_id}
        )
    else:
        registry[frame_id] = {
            "schema_version": 1,
            "frame_id": frame_id,
            "split": split,
            "image_path": relative.as_posix(),
            "png_sha256": frame_id,
            "target": target,
            "target_text": canonical_state_completion(state, spec),
            "roles": [role],
            "source_root_ids": [root_id],
        }
    return frame_id


def prepare_data(
    output_dir: str | Path,
    *,
    source_manifest: str | Path,
    config: Mapping[str, Any] | None = None,
    smoke_roots_per_split: int | None = None,
) -> dict[str, Any]:
    cfg = load_config() if config is None else dict(config)
    roots = load_source_roots(source_manifest, cfg)
    output = refuse_nonempty_directory(output_dir)
    formal = smoke_roots_per_split is None
    if smoke_roots_per_split is not None:
        if smoke_roots_per_split <= 0:
            raise ContractError("smoke_roots_per_split must be positive")
        roots = [
            row
            for row in roots
            if int(row["generation_index"]) < smoke_roots_per_split
        ]

    frames: dict[str, dict[str, Any]] = {}
    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels: dict[str, list[dict[str, Any]]] = defaultdict(list)
    private_roots: list[dict[str, Any]] = []
    renderer = str(cfg["data"]["renderer"])
    resolution = int(cfg["data"]["render_resolution"])
    selected_counts = cfg["data"]["rule_sft_root_counts"]

    for source in roots:
        split = str(source["j6_split"])
        root_id = str(source["source_root_id"])
        root_index = int(source["generation_index"])
        spec = legacy_spec_to_world(source["world_spec"])
        support_color = Color.RED if root_index % 2 == 0 else Color.BLUE
        query_color = support_color.other
        private_roots.append(dict(source))
        root_task_labels: set[str] = set()
        history_signatures: set[tuple[str, str, str]] = set()
        for rule in ALL_RULES:
            support = support_states(spec, rule, support_color)
            query = support_states(spec, rule, query_color)
            support_ids = tuple(
                _store_frame(
                    output,
                    split=split,
                    root_id=root_id,
                    spec=spec,
                    state=state,
                    role="support",
                    renderer=renderer,
                    resolution=resolution,
                    registry=frames,
                )
                for state in support
            )
            for state in query:
                _store_frame(
                    output,
                    split=split,
                    root_id=root_id,
                    spec=spec,
                    state=state,
                    role="query",
                    renderer=renderer,
                    resolution=resolution,
                    registry=frames,
                )
            history_signatures.add(support_ids)
            if formal:
                selected = root_index < int(selected_counts[split])
            else:
                selected = True
            if not selected:
                continue
            sample_id = "j6_" + sha256_json(
                {"root_id": root_id, "rule": rule.config_id.value}
            )[:24]
            tasks[split].append(
                {
                    "schema_version": 1,
                    "sample_id": sample_id,
                    "split": split,
                    "history": {
                        "frames": [
                            {"t": index, "frame_id": frame_id}
                            for index, frame_id in enumerate(support_ids)
                        ],
                        "actions": ["INTERACT", "INTERACT"],
                    },
                }
            )
            labels[split].append(
                {
                    "schema_version": 1,
                    "sample_id": sample_id,
                    "root_id": root_id,
                    "split": split,
                    "gold_rule_id": rule.config_id.value,
                    "target": rule.public_dict(),
                    "target_text": canonical_json(rule.public_dict()),
                }
            )
            root_task_labels.add(rule.config_id.value)
        if len(history_signatures) != 4:
            raise ContractError("C0-C3 support histories are not visually distinct")
        if root_index < int(selected_counts[split]) or not formal:
            if root_task_labels != set(RULE_ORDER):
                raise ContractError("selected root does not contain exactly C0-C3")

    frame_rows = sorted(frames.values(), key=lambda row: row["frame_id"])
    write_jsonl(output / "frames.jsonl", frame_rows)
    write_jsonl(output / "private" / "roots.jsonl", private_roots)
    for split in SPLITS:
        tasks[split].sort(key=lambda row: row["sample_id"])
        labels[split].sort(key=lambda row: row["sample_id"])
        write_jsonl(output / "tasks" / f"{split}.jsonl", tasks[split])
        write_jsonl(output / "private" / f"labels_{split}.jsonl", labels[split])
        alignment = [row for row in frame_rows if row["split"] == split]
        write_jsonl(output / "alignment" / f"{split}.jsonl", alignment)

    audit = audit_prepared(output, cfg, formal=formal)
    receipt = {
        "schema_version": 1,
        "protocol_id": cfg["protocol_id"],
        "formal": formal,
        "source_manifest_sha256": sha256_file(source_manifest),
        "files": {
            str(path.relative_to(output)): {
                "rows": len(read_jsonl(path)),
                "sha256": sha256_file(path),
            }
            for path in sorted(output.rglob("*.jsonl"))
        },
        "audit": audit,
        "performance_gate": None,
    }
    write_json(output / "data_receipt.json", receipt)
    return receipt


def audit_prepared(
    data_dir: str | Path,
    config: Mapping[str, Any] | None = None,
    *,
    formal: bool = True,
) -> dict[str, Any]:
    cfg = load_config() if config is None else dict(config)
    root = Path(data_dir)
    private_root_rows = read_jsonl(root / "private" / "roots.jsonl")
    private_root_ids: set[str] = set()
    private_orbits: set[str] = set()
    source_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in private_root_rows:
        require_exact_keys(row, SOURCE_KEYS, label="prepared private root")
        split = str(row.get("j6_split"))
        root_id = str(row.get("source_root_id"))
        orbit = str(row.get("visual_orbit_hash"))
        if (
            row.get("schema_version") != 1
            or split not in SPLITS
            or row.get("source_split")
            != cfg["data"]["source_split_mapping"][split]
            or root_id in private_root_ids
            or orbit in private_orbits
        ):
            raise ContractError("prepared source-root identity or split differs")
        legacy_spec_to_world(row["world_spec"])
        private_root_ids.add(root_id)
        private_orbits.add(orbit)
        source_by_split[split].append(row)
    for split in SPLITS:
        source_by_split[split].sort(key=lambda row: int(row["generation_index"]))
        if [int(row["generation_index"]) for row in source_by_split[split]] != list(
            range(len(source_by_split[split]))
        ):
            raise ContractError("prepared source-root indices are not contiguous")
    if formal and {
        split: len(source_by_split[split]) for split in SPLITS
    } != cfg["data"]["source_root_counts"]:
        raise ContractError("formal source-root counts differ")

    source_lookup = {
        str(row["source_root_id"]): row
        for rows in source_by_split.values()
        for row in rows
    }
    expected_role_targets: dict[str, dict[str, set[str]]] = {}
    expected_support_targets: dict[tuple[str, str], tuple[str, ...]] = {}
    for root_id, source in source_lookup.items():
        spec = legacy_spec_to_world(source["world_spec"])
        root_index = int(source["generation_index"])
        support_color = Color.RED if root_index % 2 == 0 else Color.BLUE
        query_color = support_color.other
        role_targets = {"support": set(), "query": set()}
        for rule in ALL_RULES:
            support = support_states(spec, rule, support_color)
            query = support_states(spec, rule, query_color)
            support_text = tuple(
                canonical_state_completion(state, spec) for state in support
            )
            expected_support_targets[(root_id, rule.config_id.value)] = support_text
            role_targets["support"].update(support_text)
            role_targets["query"].update(
                canonical_state_completion(state, spec) for state in query
            )
        expected_role_targets[root_id] = role_targets

    frame_rows = read_jsonl(root / "frames.jsonl")
    frame_by_id = {str(row["frame_id"]): row for row in frame_rows}
    if len(frame_by_id) != len(frame_rows):
        raise ContractError("frame IDs are not unique")
    split_frame_ids: dict[str, set[str]] = defaultdict(set)
    observed_role_targets: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"support": set(), "query": set()}
    )
    for row in frame_rows:
        require_exact_keys(row, FRAME_KEYS, label="frame manifest row")
        split = str(row["split"])
        if row.get("schema_version") != 1 or split not in SPLITS:
            raise ContractError("frame split differs")
        frame_id = str(row["frame_id"])
        path = root / str(row["image_path"])
        if not path.is_file() or sha256_file(path) != frame_id or row["png_sha256"] != frame_id:
            raise ContractError("PNG identity differs from frame manifest")
        target = row.get("target")
        if not isinstance(target, Mapping) or set(target) != {
            "agent_on_switch",
            "red_door",
            "blue_door",
        }:
            raise ContractError("alignment target fields differ")
        expected_target_text = canonical_json(
            {
                "agent_on_switch": target["agent_on_switch"],
                "red_door": target["red_door"],
                "blue_door": target["blue_door"],
            }
        )
        if row.get("target_text") != expected_target_text:
            raise ContractError("alignment target text is not canonical")
        source_root_ids = row.get("source_root_ids")
        roles = row.get("roles")
        if (
            target["agent_on_switch"] not in {"red", "blue"}
            or target["red_door"] not in {"open", "closed"}
            or target["blue_door"] not in {"open", "closed"}
            or not isinstance(source_root_ids, list)
            or not source_root_ids
            or any(not isinstance(item, str) or not item for item in source_root_ids)
            or len(set(source_root_ids)) != len(source_root_ids)
            or not isinstance(roles, list)
            or not roles
            or any(role not in {"support", "query"} for role in roles)
            or len(set(roles)) != len(roles)
        ):
            raise ContractError("alignment target values, roles, or source roots differ")
        for source_root_id in source_root_ids:
            source = source_lookup.get(str(source_root_id))
            if source is None or source["j6_split"] != split:
                raise ContractError("frame references a missing or cross-split source root")
            for role in roles:
                if expected_target_text not in expected_role_targets[str(source_root_id)][role]:
                    raise ContractError("frame target is impossible for its root and role")
                observed_role_targets[str(source_root_id)][role].add(expected_target_text)
        split_frame_ids[split].add(frame_id)
    for root_id, expected in expected_role_targets.items():
        if observed_role_targets[root_id] != expected:
            raise ContractError("prepared frames do not cover the expected root states")
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            if split_frame_ids[left] & split_frame_ids[right]:
                raise ContractError("exact PNG overlap exists across splits")

    result: dict[str, Any] = {
        "formal": formal,
        "unique_frames": len(frame_rows),
        "split_unique_frames": {},
        "split_roots": {},
        "split_tasks": {},
        "rule_counts": {},
        "source_roots": {
            split: len(source_by_split[split]) for split in SPLITS
        },
    }
    for split in SPLITS:
        alignment_rows = read_jsonl(root / "alignment" / f"{split}.jsonl")
        expected_alignment = sorted(
            (row for row in frame_rows if row["split"] == split),
            key=lambda row: row["frame_id"],
        )
        if alignment_rows != expected_alignment:
            raise ContractError("alignment split is not an exact frame-manifest view")
        task_rows = read_jsonl(root / "tasks" / f"{split}.jsonl")
        label_rows = read_jsonl(root / "private" / f"labels_{split}.jsonl")
        labels_by_sample = {str(row["sample_id"]): row for row in label_rows}
        task_sample_ids = [str(row["sample_id"]) for row in task_rows]
        if (
            len(labels_by_sample) != len(label_rows)
            or len(set(task_sample_ids)) != len(task_sample_ids)
            or set(task_sample_ids) != set(labels_by_sample)
        ):
            raise ContractError("task/label join differs")
        roots: dict[str, set[str]] = defaultdict(set)
        rule_counts: Counter[str] = Counter()
        for row in task_rows:
            require_exact_keys(
                row, {"schema_version", "sample_id", "split", "history"}, label="task"
            )
            if row["split"] != split:
                raise ContractError("task split differs")
            history = row["history"]
            if not isinstance(history, Mapping) or history.get("actions") != [
                "INTERACT",
                "INTERACT",
            ]:
                raise ContractError("task action history differs")
            frame_items = history.get("frames")
            if not isinstance(frame_items, list) or len(frame_items) != 3:
                raise ContractError("task must contain H0/H1/H2")
            for index, item in enumerate(frame_items):
                if (
                    not isinstance(item, Mapping)
                    or set(item) != {"t", "frame_id"}
                    or item.get("t") != index
                    or not isinstance(item.get("frame_id"), str)
                ):
                    raise ContractError("task frame ordering or fields differ")
                if str(item["frame_id"]) not in split_frame_ids[split]:
                    raise ContractError("task references a missing or cross-split frame")
            label = labels_by_sample[str(row["sample_id"])]
            require_exact_keys(label, LABEL_KEYS, label="private rule label")
            root_id = str(label["root_id"])
            rule_id = str(label["gold_rule_id"])
            if (
                label.get("schema_version") != 1
                or label.get("split") != split
                or root_id not in source_lookup
                or source_lookup[root_id]["j6_split"] != split
                or rule_id in roots[root_id]
            ):
                raise ContractError("private rule label identity differs")
            expected_rule = rule_from_id(rule_id).public_dict()
            if label.get("target") != expected_rule or label.get(
                "target_text"
            ) != canonical_json(expected_rule):
                raise ContractError("private rule label is not canonical")
            actual_support_targets: list[str] = []
            for item in frame_items:
                frame_row = frame_by_id[str(item["frame_id"])]
                if (
                    root_id not in frame_row["source_root_ids"]
                    or "support" not in frame_row["roles"]
                ):
                    raise ContractError("task frame does not belong to its support root")
                actual_support_targets.append(str(frame_row["target_text"]))
            if tuple(actual_support_targets) != expected_support_targets[(root_id, rule_id)]:
                raise ContractError("task history does not match its registered rule")
            roots[root_id].add(rule_id)
            rule_counts[rule_id] += 1
        if any(values != set(RULE_ORDER) for values in roots.values()):
            raise ContractError("one or more selected roots lack a full C0-C3 quartet")
        if formal:
            selected_count = int(cfg["data"]["rule_sft_root_counts"][split])
            expected_roots = {
                str(row["source_root_id"])
                for row in source_by_split[split]
                if int(row["generation_index"]) < selected_count
            }
        else:
            expected_roots = {
                str(row["source_root_id"]) for row in source_by_split[split]
            }
        if set(roots) != expected_roots:
            raise ContractError("rule tasks do not cover the registered roots")
        result["split_unique_frames"][split] = len(split_frame_ids[split])
        result["split_roots"][split] = len(roots)
        result["split_tasks"][split] = len(task_rows)
        result["rule_counts"][split] = dict(sorted(rule_counts.items()))

    if formal:
        if result["split_unique_frames"] != cfg["data"]["alignment_unique_frame_counts"]:
            raise ContractError("formal alignment unique-frame counts differ")
        if result["split_roots"] != cfg["data"]["rule_sft_root_counts"]:
            raise ContractError("formal rule-SFT root counts differ")
        if result["split_tasks"] != cfg["data"]["rule_sft_episode_counts"]:
            raise ContractError("formal rule-SFT task counts differ")
    return result
