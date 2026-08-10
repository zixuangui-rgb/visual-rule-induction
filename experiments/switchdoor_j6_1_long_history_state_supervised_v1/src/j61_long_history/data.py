"""Materialize paired long histories with a strict public/private boundary."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .config import (
    RULE_IDS,
    SPLITS,
    STATE_TARGET_FIELDS,
    canonical_json,
    confirmation_strata,
    load_config,
    split_root_counts,
)
from .domain import (
    Action,
    Color,
    RootBundle,
    build_roots,
    canonical_rule_completion,
    rule_from_id,
    true_seven_fields,
)

try:
    from visual_rule_baseline.core import execute, spec_from_mapping
    from visual_rule_baseline.renderer import (
        audit_rendered_state,
        render_png,
        switch_visibility_report,
    )
except ImportError as exc:  # pragma: no cover - server packaging concern
    raise RuntimeError("visual_rule_baseline must be installed") from exc


PUBLIC_SCHEMA = "switchdoor-j61-public-latent-history-v1"
PRIVATE_LABEL_SCHEMA = "switchdoor-j61-private-rule-label-v1"
PRIVATE_ROOT_SCHEMA = "switchdoor-j61-private-root-v1"
STATE_SCHEMA = "switchdoor-j61-private-seven-state-v1"
FRAME_SCHEMA = "switchdoor-j61-encoder-frame-v1"


class DataError(ValueError):
    """Prepared data violates a validity-relevant scientific invariant."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise DataError(f"refusing to write an empty manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in materialized:
            handle.write(canonical_json(row))
            handle.write("\n")
    os.replace(temporary, path)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise DataError(f"blank JSONL row: {source}:{line_number}")
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise DataError(f"JSON object required: {source}:{line_number}")
                rows.append(value)
    except OSError as exc:
        raise DataError(f"could not read manifest: {source}") from exc
    if not rows:
        raise DataError(f"manifest is empty: {source}")
    return rows


def _ensure_new_output(path: str | Path) -> Path:
    output = Path(path)
    if output.exists():
        if not output.is_dir():
            raise DataError(f"output path is not a directory: {output}")
        if any(output.iterdir()):
            raise DataError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _register_frame(
    output: Path,
    *,
    root: RootBundle,
    state: Any,
    renderer: str,
    resolution: int,
    frames: dict[str, dict[str, Any]],
    targets: dict[str, dict[str, Any]],
    frame_splits: dict[str, str],
    state_frames: dict[tuple[str, str], str],
) -> str:
    state_key = (root.root_id, canonical_json(state.to_dict()))
    existing = state_frames.get(state_key)
    if existing is not None:
        return existing
    raw_rgb, png = render_png(
        root.spec,
        state,
        renderer=renderer,
        resolution=resolution,
    )
    # Every unique observed state is checked, including the historically
    # fragile case where the agent occludes the switch it stands on.
    report = audit_rendered_state(
        root.spec,
        state,
        raw_rgb,
        renderer=renderer,
        resolution=resolution,
    )
    if report.get("pass") is not True:
        raise DataError("renderer semantic audit failed")

    frame_id = sha256_bytes(png)
    previous_split = frame_splits.setdefault(frame_id, root.split)
    if previous_split != root.split:
        raise DataError("identical PNG bytes cross train/dev/confirmation")
    relative = (
        Path("encoder_only")
        / "images"
        / root.split
        / frame_id[:2]
        / f"{frame_id}.png"
    )
    destination = output / relative
    if destination.exists():
        if destination.read_bytes() != png:
            raise DataError("content-addressed PNG collision")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(png)

    target = true_seven_fields(root.spec, state)
    previous_frame = frames.get(frame_id)
    if previous_frame is None:
        frames[frame_id] = {
            "schema_version": FRAME_SCHEMA,
            "frame_id": frame_id,
            "split": root.split,
            "image_path": relative.as_posix(),
            "png_sha256": frame_id,
        }
        targets[frame_id] = {
            "schema_version": STATE_SCHEMA,
            "frame_id": frame_id,
            "split": root.split,
            "root_ids": [root.root_id],
            "target": target,
            "target_text": _state_target_text(target),
        }
    else:
        if previous_frame["split"] != root.split or targets[frame_id]["target"] != target:
            raise DataError("identical PNG maps to a different split or state target")
        targets[frame_id]["root_ids"] = sorted(
            set(targets[frame_id]["root_ids"]) | {root.root_id}
        )
    state_frames[state_key] = frame_id
    return frame_id


def _public_row(sample_id: str, frame_ids: list[str], actions: tuple[Action, ...]) -> dict[str, Any]:
    row = {
        "schema_version": PUBLIC_SCHEMA,
        "sample_id": sample_id,
        "history": {
            "frame_ids": frame_ids,
            "actions": [action.value for action in actions],
        },
    }
    serialized = canonical_json(row)
    forbidden = (
        "switch_mapping",
        "door_response",
        "gold_rule",
        "world_spec",
        "root_id",
        "stratum",
        "state_target",
        ".png",
        "image_path",
    )
    if any(value in serialized for value in forbidden):
        raise DataError("public latent-history manifest contains private semantics")
    return row


def _state_target_text(target: Mapping[str, Any]) -> str:
    if set(target) != set(STATE_TARGET_FIELDS):
        raise DataError("state target fields differ")
    return json.dumps(
        {field: target[field] for field in STATE_TARGET_FIELDS},
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def _root_row(root: RootBundle, sequences: Mapping[str, list[str]]) -> dict[str, Any]:
    return {
        "schema_version": PRIVATE_ROOT_SCHEMA,
        "root_id": root.root_id,
        "split": root.split,
        "stratum": root.stratum,
        "source_split": root.source_split,
        "generation_index": root.generation_index,
        "generation_seed": root.generation_seed,
        "visual_orbit_hash": root.visual_orbit_hash,
        "layout_sha256": root.shell.layout_sha256,
        "shell_sha256": root.shell.shell_sha256,
        "template_name": root.shell.template_name,
        "world_spec": root.spec.to_dict(),
        "actions": [action.value for action in root.actions],
        "frame_sequences": dict(sequences),
    }


def prepare_data(
    output_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    roots_per_partition: int | None = None,
) -> dict[str, Any]:
    """Create formal data, or a deterministic smoke prefix per partition.

    ``roots_per_partition`` is only a smoke convenience.  Formal preparation
    omits it and therefore uses 1024/128/256 roots exactly.
    """

    cfg = load_config() if config is None else dict(config)
    output = _ensure_new_output(output_dir)
    roots = build_roots(cfg, roots_per_partition=roots_per_partition)
    formal = roots_per_partition is None
    renderer = str(cfg["data"]["renderer"])
    resolution = int(cfg["data"]["render_resolution"])

    public: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels: dict[str, list[dict[str, Any]]] = defaultdict(list)
    private_roots: list[dict[str, Any]] = []
    frames: dict[str, dict[str, Any]] = {}
    state_targets: dict[str, dict[str, Any]] = {}
    frame_splits: dict[str, str] = {}
    state_frames: dict[tuple[str, str], str] = {}
    history_targets: dict[str, str] = {}
    frame_references = 0

    for root in roots:
        sequences: dict[str, list[str]] = {}
        terminal_ids: set[str] = set()
        for color in (Color.RED, Color.BLUE):
            visibility = switch_visibility_report(
                root.spec,
                color=color,
                renderer=renderer,
                resolution=resolution,
            )
            if visibility.get("pass") is not True:
                raise DataError("agent-covered switch is not visibly readable")
        for trace in root.traces:
            frame_ids = [
                _register_frame(
                    output,
                    root=root,
                    state=state,
                    renderer=renderer,
                    resolution=resolution,
                    frames=frames,
                    targets=state_targets,
                    frame_splits=frame_splits,
                    state_frames=state_frames,
                )
                for state in trace.states
            ]
            frame_references += len(frame_ids)
            rule_id = trace.rule.config_id.value
            sequences[rule_id] = frame_ids
            terminal_ids.add(frame_ids[-1])
            sample_id = "j61_" + sha256_json(
                {"root_id": root.root_id, "rule_id": rule_id}
            )[:24]
            public[root.split].append(_public_row(sample_id, frame_ids, root.actions))
            labels[root.split].append(
                {
                    "schema_version": PRIVATE_LABEL_SCHEMA,
                    "sample_id": sample_id,
                    "root_id": root.root_id,
                    "split": root.split,
                    "stratum": root.stratum,
                    "gold_rule_id": rule_id,
                    "target": trace.rule.public_dict(),
                    "target_text": canonical_rule_completion(trace.rule),
                    "frame_ids": frame_ids,
                }
            )
            history_hash = sha256_json(
                {
                    "frame_ids": frame_ids,
                    "actions": [action.value for action in root.actions],
                }
            )
            previous = history_targets.setdefault(history_hash, rule_id)
            if previous != rule_id:
                raise DataError("identical public history has conflicting rule targets")
        if set(sequences) != set(RULE_IDS) or len({tuple(v) for v in sequences.values()}) != 4:
            raise DataError("C0-C3 rendered histories are not uniquely visible")
        if len(terminal_ids) != 1:
            raise DataError("terminal PNG differs across C0-C3")
        private_roots.append(_root_row(root, sequences))

    _write_jsonl(
        output / "encoder_only" / "frames.jsonl",
        sorted(frames.values(), key=lambda row: row["frame_id"]),
    )
    _write_jsonl(
        output / "private" / "state_targets.jsonl",
        sorted(state_targets.values(), key=lambda row: row["frame_id"]),
    )
    _write_jsonl(
        output / "private" / "roots.jsonl",
        sorted(private_roots, key=lambda row: (row["split"], row["root_id"])),
    )
    for split in SPLITS:
        _write_jsonl(
            output / "public" / f"{split}.jsonl",
            sorted(public[split], key=lambda row: row["sample_id"]),
        )
        _write_jsonl(
            output / "private" / f"labels_{split}.jsonl",
            sorted(labels[split], key=lambda row: row["sample_id"]),
        )

    audit = audit_prepared(output, cfg, formal=formal)
    manifest_paths = sorted(
        path for path in output.rglob("*.jsonl") if path.is_file()
    )
    receipt = {
        "schema_version": 1,
        "protocol_id": cfg["protocol_id"],
        "formal": formal,
        "root_counts": audit["root_counts"],
        "episode_counts": audit["episode_counts"],
        "frame_references": frame_references,
        "unique_frames": len(frames),
        "files": {
            path.relative_to(output).as_posix(): {
                "rows": len(read_jsonl(path)),
                "sha256": sha256_file(path),
            }
            for path in manifest_paths
        },
        "audit": audit,
        "performance_gate": None,
    }
    _write_json(output / "data_receipt.json", receipt)
    return receipt


def _validate_state_target(value: Any) -> None:
    if not isinstance(value, Mapping) or set(value) != set(STATE_TARGET_FIELDS):
        raise DataError("state target does not contain the seven fields")
    for field in STATE_TARGET_FIELDS:
        item = value[field]
        if isinstance(item, bool) or not isinstance(item, int):
            raise DataError(f"state target {field} must be a plain integer")
        if field.endswith("_state"):
            if item not in {0, 1}:
                raise DataError(f"state target {field} must be binary")
        elif not 0 <= item < 49:
            raise DataError(f"state target {field} must be a grid index")


def audit_prepared(
    data_dir: str | Path,
    config: Mapping[str, Any] | None = None,
    *,
    formal: bool = True,
) -> dict[str, Any]:
    """Recheck isolation, joins, replay, solvability, and public safety."""

    cfg = load_config() if config is None else dict(config)
    root = Path(data_dir)
    frame_rows = read_jsonl(root / "encoder_only" / "frames.jsonl")
    frame_by_id: dict[str, dict[str, Any]] = {}
    frame_ids_by_split: dict[str, set[str]] = defaultdict(set)
    for row in frame_rows:
        if set(row) != {
            "schema_version",
            "frame_id",
            "split",
            "image_path",
            "png_sha256",
        } or row.get("schema_version") != FRAME_SCHEMA:
            raise DataError("encoder frame manifest fields differ")
        frame_id = row["frame_id"]
        split = row["split"]
        if (
            not isinstance(frame_id, str)
            or len(frame_id) != 64
            or split not in SPLITS
            or frame_id in frame_by_id
        ):
            raise DataError("encoder frame identity is invalid")
        path = root / str(row["image_path"])
        if not path.is_file() or sha256_file(path) != frame_id:
            raise DataError("encoder PNG is missing or has the wrong content identity")
        frame_by_id[frame_id] = row
        frame_ids_by_split[split].add(frame_id)
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            if frame_ids_by_split[left] & frame_ids_by_split[right]:
                raise DataError("PNG identity crosses train/dev/confirmation")

    target_rows = read_jsonl(root / "private" / "state_targets.jsonl")
    targets: dict[str, dict[str, Any]] = {}
    for row in target_rows:
        if set(row) != {
            "schema_version",
            "frame_id",
            "split",
            "root_ids",
            "target",
            "target_text",
        } or row.get("schema_version") != STATE_SCHEMA:
            raise DataError("private state-target fields differ")
        frame_id = str(row["frame_id"])
        if frame_id not in frame_by_id or frame_id in targets:
            raise DataError("state target frame identity is missing or duplicated")
        _validate_state_target(row["target"])
        if row["target_text"] != _state_target_text(row["target"]):
            raise DataError("state target text is not canonical")
        targets[frame_id] = row
    if set(targets) != set(frame_by_id):
        raise DataError("encoder frames and private state targets differ")

    root_rows = read_jsonl(root / "private" / "roots.jsonl")
    roots: dict[str, dict[str, Any]] = {}
    seen_orbits: set[str] = set()
    seen_layouts: set[str] = set()
    root_counts: Counter[str] = Counter()
    confirmation_counts: Counter[str] = Counter()
    for row in root_rows:
        if row.get("schema_version") != PRIVATE_ROOT_SCHEMA:
            raise DataError("private root schema differs")
        root_id = row.get("root_id")
        split = row.get("split")
        orbit = row.get("visual_orbit_hash")
        layout = row.get("layout_sha256")
        if (
            not isinstance(root_id, str)
            or not root_id
            or root_id in roots
            or split not in SPLITS
            or not isinstance(orbit, str)
            or len(orbit) != 64
            or orbit in seen_orbits
            or not isinstance(layout, str)
            or len(layout) != 64
            or layout in seen_layouts
        ):
            raise DataError("root, orbit, or layout isolation failed")
        actions = row.get("actions")
        sequences = row.get("frame_sequences")
        if (
            not isinstance(actions, list)
            or not 7 <= len(actions) <= 10
            or not isinstance(sequences, Mapping)
            or set(sequences) != set(RULE_IDS)
        ):
            raise DataError("root long-history contract differs")
        parsed_actions = tuple(Action(value) for value in actions)
        spec = spec_from_mapping(row["world_spec"])
        terminal_ids: set[str] = set()
        sequence_ids: set[tuple[str, ...]] = set()
        for rule_id in RULE_IDS:
            sequence = sequences[rule_id]
            if not isinstance(sequence, list) or len(sequence) != len(actions) + 1:
                raise DataError("root frame sequence length differs from actions+1")
            if any(frame_id not in frame_by_id for frame_id in sequence):
                raise DataError("root references an unknown frame")
            states = execute(spec, parsed_actions, rule_from_id(rule_id))
            for frame_id, state in zip(sequence, states, strict=True):
                if targets[frame_id]["target"] != true_seven_fields(spec, state):
                    raise DataError("stored seven-field target disagrees with replay")
                if frame_by_id[frame_id]["split"] != split:
                    raise DataError("root references a frame from another split")
            terminal_ids.add(sequence[-1])
            sequence_ids.add(tuple(sequence))
        if len(terminal_ids) != 1 or len(sequence_ids) != 4:
            raise DataError("root lacks equal terminal or distinct rule histories")
        roots[root_id] = row
        seen_orbits.add(orbit)
        seen_layouts.add(layout)
        root_counts[str(split)] += 1
        if split == "confirmation":
            confirmation_counts[str(row.get("stratum"))] += 1

    if formal and dict(root_counts) != split_root_counts(cfg):
        raise DataError("formal root counts differ from the scientific config")
    expected_strata = {
        name: int(item["roots"])
        for name, item in confirmation_strata(cfg).items()
    }
    if formal and dict(confirmation_counts) != expected_strata:
        raise DataError("formal confirmation stratum counts differ")

    episode_counts: dict[str, int] = {}
    global_history_targets: dict[str, str] = {}
    for split in SPLITS:
        public_rows = read_jsonl(root / "public" / f"{split}.jsonl")
        label_rows = read_jsonl(root / "private" / f"labels_{split}.jsonl")
        public_by_id = {str(row.get("sample_id")): row for row in public_rows}
        labels_by_id = {str(row.get("sample_id")): row for row in label_rows}
        if len(public_by_id) != len(public_rows) or len(labels_by_id) != len(label_rows):
            raise DataError("duplicate public or private sample id")
        if set(public_by_id) != set(labels_by_id):
            raise DataError("public tasks and private labels do not join one-to-one")
        rules_by_root: dict[str, set[str]] = defaultdict(set)
        for sample_id, public_row in public_by_id.items():
            if set(public_row) != {"schema_version", "sample_id", "history"}:
                raise DataError("public task fields differ")
            if public_row.get("schema_version") != PUBLIC_SCHEMA:
                raise DataError("public task schema differs")
            history = public_row.get("history")
            if not isinstance(history, Mapping) or set(history) != {"frame_ids", "actions"}:
                raise DataError("public history fields differ")
            frame_ids = history["frame_ids"]
            actions = history["actions"]
            if (
                not isinstance(frame_ids, list)
                or not isinstance(actions, list)
                or len(frame_ids) != len(actions) + 1
                or not 7 <= len(actions) <= 10
                or any(frame_id not in frame_by_id for frame_id in frame_ids)
                or any(frame_by_id[frame_id]["split"] != split for frame_id in frame_ids)
            ):
                raise DataError("public frame/action sequence is invalid")
            for action in actions:
                Action(action)
            serialized = canonical_json(public_row)
            if any(
                token in serialized
                for token in (
                    "switch_mapping",
                    "door_response",
                    "world_spec",
                    "root_id",
                    "stratum",
                    ".png",
                    "image_path",
                )
            ):
                raise DataError("private semantics leaked into a public task")
            label = labels_by_id[sample_id]
            root_id = str(label.get("root_id"))
            rule_id = str(label.get("gold_rule_id"))
            if root_id not in roots or roots[root_id]["split"] != split or rule_id not in RULE_IDS:
                raise DataError("private label root/rule identity is invalid")
            if label.get("target") != rule_from_id(rule_id).public_dict():
                raise DataError("private rule label disagrees with C0-C3")
            if label.get("target_text") != canonical_rule_completion(
                rule_from_id(rule_id)
            ):
                raise DataError("private rule target text is not canonical")
            if label.get("frame_ids") != frame_ids:
                raise DataError("public and private frame sequences differ")
            rules_by_root[root_id].add(rule_id)
            history_hash = sha256_json({"frame_ids": frame_ids, "actions": actions})
            previous = global_history_targets.setdefault(history_hash, rule_id)
            if previous != rule_id:
                raise DataError("identical history has conflicting private targets")
        if any(rule_ids != set(RULE_IDS) for rule_ids in rules_by_root.values()):
            raise DataError("a selected root does not contain C0-C3 exactly")
        if set(rules_by_root) != {
            root_id for root_id, row in roots.items() if row["split"] == split
        }:
            raise DataError("public tasks do not cover every prepared root")
        episode_counts[split] = len(public_rows)

    return {
        "formal": formal,
        "root_counts": dict(root_counts),
        "confirmation_strata": dict(confirmation_counts),
        "episode_counts": episode_counts,
        "unique_frames": len(frame_by_id),
        "visual_orbits": len(seen_orbits),
        "public_private_join_pass": True,
        "root_orbit_png_isolation_pass": True,
        "symbolic_replay_and_seven_field_pass": True,
        "performance_gate": None,
    }


def verify_data_receipt(
    data_dir: str | Path,
    config: Mapping[str, Any] | None = None,
    *,
    formal: bool | None = None,
) -> dict[str, Any]:
    """Bind every JSONL input to a completed preparation audit.

    PNG bytes are checked while features are extracted, and the latent index
    subsequently replaces PNGs as the training input identity.  This receipt
    therefore binds all public/private joins and semantic manifests without
    needlessly re-reading every 896px image before every training stage.
    """

    cfg = load_config() if config is None else dict(config)
    root = Path(data_dir)
    path = root / "data_receipt.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataError(f"could not read valid data receipt: {path}") from exc
    if not isinstance(value, dict):
        raise DataError("data receipt must be one JSON object")
    is_formal = value.get("formal")
    if (
        value.get("schema_version") != 1
        or value.get("protocol_id") != cfg["protocol_id"]
        or not isinstance(is_formal, bool)
        or value.get("performance_gate") is not None
    ):
        raise DataError("data receipt identity or scientific status differs")
    if formal is not None and is_formal is not formal:
        raise DataError(f"data receipt formal={is_formal}, expected {formal}")

    files = value.get("files")
    audit = value.get("audit")
    if not isinstance(files, Mapping) or not files or not isinstance(audit, Mapping):
        raise DataError("data receipt lacks file bindings or audit evidence")
    actual = {
        file.relative_to(root).as_posix()
        for file in root.rglob("*.jsonl")
        if file.is_file()
    }
    if set(files) != actual:
        raise DataError("data receipt does not cover every and only JSONL manifest")
    for name, metadata in files.items():
        relative = Path(str(name))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not isinstance(metadata, Mapping)
        ):
            raise DataError("data receipt contains an unsafe file entry")
        source = root / relative
        rows = read_jsonl(source)
        if (
            metadata.get("rows") != len(rows)
            or metadata.get("sha256") != sha256_file(source)
        ):
            raise DataError("a prepared JSONL differs from its receipt")

    required_audits = (
        "public_private_join_pass",
        "root_orbit_png_isolation_pass",
        "symbolic_replay_and_seven_field_pass",
    )
    if (
        audit.get("formal") is not is_formal
        or any(audit.get(key) is not True for key in required_audits)
        or audit.get("performance_gate") is not None
    ):
        raise DataError("data receipt does not attest the registered validity checks")
    if is_formal:
        expected_roots = split_root_counts(cfg)
        expected_episodes = {
            split: count * len(RULE_IDS)
            for split, count in expected_roots.items()
        }
        if (
            value.get("root_counts") != expected_roots
            or value.get("episode_counts") != expected_episodes
            or audit.get("root_counts") != expected_roots
            or audit.get("episode_counts") != expected_episodes
        ):
            raise DataError("formal data counts differ from the scientific config")
    return value
