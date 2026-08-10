"""Materialize paired long histories with a strict public/private boundary."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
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
    stage_a_neutral_state,
    true_three_fields,
)

try:
    from visual_rule_baseline.core import WorldState, execute, spec_from_mapping
    from visual_rule_baseline.renderer import (
        audit_rendered_state,
        render_png,
        switch_visibility_report,
    )
except ImportError as exc:  # pragma: no cover - server packaging concern
    raise RuntimeError("visual_rule_baseline must be installed") from exc


PUBLIC_SCHEMA = "switchdoor-j62-public-latent-history-v1"
PRIVATE_LABEL_SCHEMA = "switchdoor-j62-private-rule-label-v1"
PRIVATE_ROOT_SCHEMA = "switchdoor-j62-private-root-v1"
STATE_SCHEMA = "switchdoor-j62-private-task-state-v1"
FRAME_SCHEMA = "switchdoor-j62-encoder-frame-v1"


class DataError(ValueError):
    """Prepared data violates a validity-relevant scientific invariant."""


@dataclass(frozen=True, slots=True)
class PriorExclusions:
    protocol_ids: tuple[str, ...]
    root_ids: frozenset[str]
    orbits: frozenset[str]
    layouts: frozenset[str]
    frame_ids: frozenset[str]
    sources: tuple[dict[str, Any], ...]


def _load_prior_exclusions(
    prior_data_dirs: Sequence[str | Path],
    *,
    required_protocol_ids: Sequence[str],
    formal: bool,
) -> PriorExclusions:
    """Load only the prior identities needed to guarantee a fresh panel."""

    required = tuple(sorted(str(item) for item in required_protocol_ids))
    if formal and required and not prior_data_dirs:
        raise DataError("formal data requires the registered prior data directories")
    protocols: set[str] = set()
    root_ids: set[str] = set()
    orbits: set[str] = set()
    layouts: set[str] = set()
    frame_ids: set[str] = set()
    sources: list[dict[str, Any]] = []
    for value in prior_data_dirs:
        root = Path(value)
        receipt_path = root / "data_receipt.json"
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DataError(f"could not read prior data receipt: {receipt_path}") from exc
        protocol_id = receipt.get("protocol_id")
        files = receipt.get("files")
        audit = receipt.get("audit")
        if not isinstance(protocol_id, str) or not isinstance(files, Mapping):
            raise DataError("prior data receipt identity is invalid")
        if formal and (
            receipt.get("schema_version") != 1
            or receipt.get("formal") is not True
            or not isinstance(audit, Mapping)
            or audit.get("formal") is not True
            or audit.get("public_private_join_pass") is not True
            or audit.get("root_orbit_png_isolation_pass") is not True
            or not any(
                key.startswith("symbolic_replay") and value is True
                for key, value in audit.items()
            )
            or audit.get("performance_gate") is not None
        ):
            raise DataError("formal exclusion requires a complete formal prior audit")
        if protocol_id in protocols:
            raise DataError("a prior protocol was supplied more than once")
        roots_name = "private/roots.jsonl"
        frames_name = "encoder_only/frames.jsonl"
        roots_meta = files.get(roots_name)
        frames_meta = files.get(frames_name)
        if not isinstance(roots_meta, Mapping) or not isinstance(frames_meta, Mapping):
            raise DataError("prior receipt lacks root or frame identity")
        roots_path = root / roots_name
        frames_path = root / frames_name
        try:
            roots_sha256 = sha256_file(roots_path)
            frames_sha256 = sha256_file(frames_path)
        except OSError as exc:
            raise DataError("prior root or frame manifest is missing") from exc
        if (
            roots_meta.get("sha256") != roots_sha256
            or frames_meta.get("sha256") != frames_sha256
        ):
            raise DataError("prior root or frame manifest differs from its receipt")
        root_rows = read_jsonl(roots_path)
        frame_rows = read_jsonl(frames_path)
        if roots_meta.get("rows") != len(root_rows) or frames_meta.get("rows") != len(
            frame_rows
        ):
            raise DataError("prior root or frame row count differs from its receipt")
        for row in root_rows:
            root_id = row.get("root_id")
            orbit = row.get("visual_orbit_hash")
            layout = row.get("layout_sha256")
            if not isinstance(root_id, str) or not root_id:
                raise DataError("prior root identity is invalid")
            if not isinstance(orbit, str) or len(orbit) != 64:
                raise DataError("prior visual orbit identity is invalid")
            if not isinstance(layout, str) or len(layout) != 64:
                raise DataError("prior layout identity is invalid")
            orbits.add(orbit)
            layouts.add(layout)
            root_ids.add(root_id)
        for row in frame_rows:
            frame_id = row.get("frame_id")
            if not isinstance(frame_id, str) or len(frame_id) != 64:
                raise DataError("prior frame identity is invalid")
            frame_ids.add(frame_id)
        protocols.add(protocol_id)
        sources.append(
            {
                "protocol_id": protocol_id,
                "formal": receipt.get("formal"),
                "data_receipt_sha256": sha256_file(receipt_path),
                "roots_sha256": roots_meta["sha256"],
                "root_rows": len(root_rows),
                "frames_sha256": frames_meta["sha256"],
                "frame_rows": len(frame_rows),
            }
        )
    if formal and tuple(sorted(protocols)) != required:
        raise DataError("prior protocols differ from the registered exclusion set")
    return PriorExclusions(
        protocol_ids=tuple(sorted(protocols)),
        root_ids=frozenset(root_ids),
        orbits=frozenset(orbits),
        layouts=frozenset(layouts),
        frame_ids=frozenset(frame_ids),
        sources=tuple(sorted(sources, key=lambda item: item["protocol_id"])),
    )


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


def data_contract_sha256(config: Mapping[str, Any]) -> str:
    """Bind only generation semantics, without freezing training/runtime choices."""

    return sha256_json(
        {
            "protocol_id": config["protocol_id"],
            "task": config["task"],
            "data": config["data"],
        }
    )


def _neutral_position_selector(config: Mapping[str, Any], root_id: str) -> int:
    """Choose a neutral floor cell reproducibly without a fixed-location cue."""

    seed = int(config["data"]["seeds"]["state_prealignment_sampling"])
    return int(
        sha256_bytes(f"{seed}|{root_id}|stage_a_neutral_position".encode())[
            :16
        ],
        16,
    )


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
    forbidden_frame_ids: frozenset[str],
    observation_role: str,
) -> str:
    if observation_role not in {"history", "stage_a_neutral"}:
        raise DataError("frame observation role is not registered")
    state_key = (root.root_id, canonical_json(state.to_dict()))
    existing = state_frames.get(state_key)
    if existing is not None:
        role_map = targets[existing]["roles_by_root"]
        role_map[root.root_id] = sorted(
            set(role_map.get(root.root_id, [])) | {observation_role}
        )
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
    if frame_id in forbidden_frame_ids:
        raise DataError("PNG identity overlaps a registered prior experiment")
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

    target = true_three_fields(root.spec, state)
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
            "roles_by_root": {root.root_id: [observation_role]},
            "target": target,
            "target_text": _state_target_text(target),
        }
    else:
        if previous_frame["split"] != root.split or targets[frame_id]["target"] != target:
            raise DataError("identical PNG maps to a different split or state target")
        targets[frame_id]["root_ids"] = sorted(
            set(targets[frame_id]["root_ids"]) | {root.root_id}
        )
        role_map = targets[frame_id]["roles_by_root"]
        role_map[root.root_id] = sorted(
            set(role_map.get(root.root_id, [])) | {observation_role}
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


def _root_row(
    root: RootBundle,
    sequences: Mapping[str, list[str]],
    *,
    stage_a_only_frames: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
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
        "stage_a_only_frames": [dict(item) for item in stage_a_only_frames],
    }


def prepare_data(
    output_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    roots_per_partition: int | None = None,
    prior_data_dirs: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Create formal data, or a deterministic smoke prefix per partition.

    ``roots_per_partition`` is only a smoke convenience.  Formal preparation
    omits it and therefore uses the root counts frozen in the scientific config.
    """

    cfg = load_config() if config is None else dict(config)
    output = _ensure_new_output(output_dir)
    formal = roots_per_partition is None
    prior = _load_prior_exclusions(
        prior_data_dirs,
        required_protocol_ids=cfg["data"].get("required_prior_protocol_ids", []),
        formal=formal,
    )
    roots = build_roots(
        cfg,
        roots_per_partition=roots_per_partition,
        forbidden_orbits=prior.orbits,
        forbidden_layouts=prior.layouts,
    )
    if any(root.root_id in prior.root_ids for root in roots):
        raise DataError("root identity overlaps a registered prior experiment")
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
    stage_a_only_frames = 0
    stage_a_door_codes: Counter[str] = Counter()
    neutral_code_by_root: dict[str, int] = {}
    for split in ("train", "dev"):
        split_roots = sorted(
            (root for root in roots if root.split == split),
            key=lambda item: item.root_id,
        )
        for index, root in enumerate(split_roots):
            neutral_code_by_root[root.root_id] = index % 4

    for root in roots:
        sequences: dict[str, list[str]] = {}
        auxiliary: list[dict[str, Any]] = []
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
                    forbidden_frame_ids=prior.frame_ids,
                    observation_role="history",
                )
                for state in trace.states
            ]
            frame_references += len(frame_ids)
            rule_id = trace.rule.config_id.value
            sequences[rule_id] = frame_ids
            terminal_ids.add(frame_ids[-1])
            sample_id = "j62_" + sha256_json(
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
        if root.split in {"train", "dev"}:
            door_code = neutral_code_by_root[root.root_id]
            neutral_state = stage_a_neutral_state(
                root.spec,
                door_code,
                position_selector=_neutral_position_selector(cfg, root.root_id),
            )
            neutral_frame_id = _register_frame(
                output,
                root=root,
                state=neutral_state,
                renderer=renderer,
                resolution=resolution,
                frames=frames,
                targets=state_targets,
                frame_splits=frame_splits,
                state_frames=state_frames,
                forbidden_frame_ids=prior.frame_ids,
                observation_role="stage_a_neutral",
            )
            auxiliary.append(
                {
                    "frame_id": neutral_frame_id,
                    "state": neutral_state.to_dict(),
                }
            )
            stage_a_only_frames += 1
            stage_a_door_codes[f"{root.split}:{door_code}"] += 1
        private_roots.append(
            _root_row(root, sequences, stage_a_only_frames=auxiliary)
        )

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
        "data_contract_sha256": data_contract_sha256(cfg),
        "formal": formal,
        "root_counts": audit["root_counts"],
        "episode_counts": audit["episode_counts"],
        "frame_references": frame_references,
        "unique_frames": len(frames),
        "stage_a_only_neutral_frames": stage_a_only_frames,
        "stage_a_neutral_door_code_counts": dict(sorted(stage_a_door_codes.items())),
        "prior_exclusion": {
            "required_protocol_ids": sorted(
                str(item)
                for item in cfg["data"].get("required_prior_protocol_ids", [])
            ),
            "observed_protocol_ids": list(prior.protocol_ids),
            "forbidden_roots": len(prior.root_ids),
            "forbidden_orbits": len(prior.orbits),
            "forbidden_layouts": len(prior.layouts),
            "forbidden_frames": len(prior.frame_ids),
            "sources": list(prior.sources),
            "pass": not formal
            or list(prior.protocol_ids)
            == sorted(
                str(item)
                for item in cfg["data"].get("required_prior_protocol_ids", [])
            ),
        },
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
        raise DataError("state target does not contain the task-sufficient fields")
    if value["agent_on_switch"] not in {"red", "blue", "none"}:
        raise DataError("agent_on_switch target is invalid")
    for field in ("red_door", "blue_door"):
        if value[field] not in {"open", "closed"}:
            raise DataError(f"{field} target is invalid")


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
            "roles_by_root",
            "target",
            "target_text",
        } or row.get("schema_version") != STATE_SCHEMA:
            raise DataError("private state-target fields differ")
        frame_id = str(row["frame_id"])
        if frame_id not in frame_by_id or frame_id in targets:
            raise DataError("state target frame identity is missing or duplicated")
        root_ids = row.get("root_ids")
        roles_by_root = row.get("roles_by_root")
        if (
            row.get("split") != frame_by_id[frame_id]["split"]
            or not isinstance(root_ids, list)
            or not root_ids
            or len(set(root_ids)) != len(root_ids)
            or any(not isinstance(root_id, str) or not root_id for root_id in root_ids)
            or not isinstance(roles_by_root, Mapping)
            or set(roles_by_root) != set(root_ids)
        ):
            raise DataError("state target split/root provenance is invalid")
        for roles in roles_by_root.values():
            if (
                not isinstance(roles, list)
                or not roles
                or len(set(roles)) != len(roles)
                or any(role not in {"history", "stage_a_neutral"} for role in roles)
            ):
                raise DataError("state target observation role is invalid")
        _validate_state_target(row["target"])
        if row["target_text"] != _state_target_text(row["target"]):
            raise DataError("state target text is not canonical")
        targets[frame_id] = row
    if set(targets) != set(frame_by_id):
        raise DataError("encoder frames and private state targets differ")

    root_rows = read_jsonl(root / "private" / "roots.jsonl")
    roots: dict[str, dict[str, Any]] = {}
    expected_target_roles: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    seen_orbits: set[str] = set()
    seen_layouts: set[str] = set()
    root_counts: Counter[str] = Counter()
    confirmation_counts: Counter[str] = Counter()
    neutral_door_counts: Counter[str] = Counter()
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
        auxiliary = row.get("stage_a_only_frames")
        if (
            not isinstance(actions, list)
            or not 7 <= len(actions) <= 10
            or not isinstance(sequences, Mapping)
            or set(sequences) != set(RULE_IDS)
            or not isinstance(auxiliary, list)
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
                if targets[frame_id]["target"] != true_three_fields(spec, state):
                    raise DataError("stored task-state target disagrees with replay")
                if frame_by_id[frame_id]["split"] != split:
                    raise DataError("root references a frame from another split")
                expected_target_roles[frame_id][root_id].add("history")
            terminal_ids.add(sequence[-1])
            sequence_ids.add(tuple(sequence))
        if len(terminal_ids) != 1 or len(sequence_ids) != 4:
            raise DataError("root lacks equal terminal or distinct rule histories")
        expected_auxiliary = 1 if split in {"train", "dev"} else 0
        if len(auxiliary) != expected_auxiliary:
            raise DataError("Stage A neutral-observation count differs")
        for item in auxiliary:
            if not isinstance(item, Mapping) or set(item) != {"frame_id", "state"}:
                raise DataError("Stage A neutral-observation entry is invalid")
            frame_id = item["frame_id"]
            if frame_id not in frame_by_id or frame_by_id[frame_id]["split"] != split:
                raise DataError("Stage A neutral frame is missing or crosses split")
            try:
                neutral_state = WorldState.from_mapping(item["state"])
            except (TypeError, ValueError) as exc:
                raise DataError("Stage A neutral state is invalid") from exc
            target = true_three_fields(spec, neutral_state)
            if (
                target["agent_on_switch"] != "none"
                or targets[frame_id]["target"] != target
            ):
                raise DataError("Stage A neutral frame target disagrees")
            code = int(neutral_state.red_door_open) + 2 * int(
                neutral_state.blue_door_open
            )
            expected_neutral_state = stage_a_neutral_state(
                spec,
                code,
                position_selector=_neutral_position_selector(cfg, root_id),
            )
            if neutral_state.to_dict() != expected_neutral_state.to_dict():
                raise DataError(
                    "Stage A neutral position differs from the root-seeded assignment"
                )
            neutral_door_counts[f"{split}:{code}"] += 1
            expected_target_roles[frame_id][root_id].add("stage_a_neutral")
        roots[root_id] = row
        seen_orbits.add(orbit)
        seen_layouts.add(layout)
        root_counts[str(split)] += 1
        if split == "confirmation":
            confirmation_counts[str(row.get("stratum"))] += 1

    if set(expected_target_roles) != set(targets):
        raise DataError("state-target frames differ from registered root observations")
    for frame_id, expected_roles in expected_target_roles.items():
        row = targets[frame_id]
        actual_roles = {
            str(root_id): set(roles)
            for root_id, roles in row["roles_by_root"].items()
        }
        if set(row["root_ids"]) != set(expected_roles) or actual_roles != {
            root_id: set(roles) for root_id, roles in expected_roles.items()
        }:
            raise DataError("state-target root/role provenance differs from root manifests")

    if formal and dict(root_counts) != split_root_counts(cfg):
        raise DataError("formal root counts differ from the scientific config")
    if formal:
        expected_neutral = {
            f"{split}:{code}": int(root_counts[split]) // 4
            for split in ("train", "dev")
            for code in range(4)
        }
        if dict(neutral_door_counts) != expected_neutral:
            raise DataError("Stage A neutral door combinations are not balanced")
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
        "stage_a_only_neutral_frames": sum(neutral_door_counts.values()),
        "stage_a_neutral_door_code_counts": dict(sorted(neutral_door_counts.items())),
        "visual_orbits": len(seen_orbits),
        "public_private_join_pass": True,
        "root_orbit_png_isolation_pass": True,
        "symbolic_replay_and_task_state_pass": True,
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
        or value.get("data_contract_sha256") != data_contract_sha256(cfg)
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
        "symbolic_replay_and_task_state_pass",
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
        expected_neutral_count = expected_roots["train"] + expected_roots["dev"]
        expected_neutral_codes = {
            f"{split}:{code}": expected_roots[split] // 4
            for split in ("train", "dev")
            for code in range(4)
        }
        if (
            value.get("root_counts") != expected_roots
            or value.get("episode_counts") != expected_episodes
            or audit.get("root_counts") != expected_roots
            or audit.get("episode_counts") != expected_episodes
            or value.get("stage_a_only_neutral_frames") != expected_neutral_count
            or audit.get("stage_a_only_neutral_frames") != expected_neutral_count
            or value.get("stage_a_neutral_door_code_counts")
            != expected_neutral_codes
            or audit.get("stage_a_neutral_door_code_counts")
            != expected_neutral_codes
        ):
            raise DataError("formal data counts differ from the scientific config")
        prior = value.get("prior_exclusion")
        expected_prior = sorted(
            str(item)
            for item in cfg["data"].get("required_prior_protocol_ids", [])
        )
        if (
            not isinstance(prior, Mapping)
            or prior.get("pass") is not True
            or prior.get("required_protocol_ids") != expected_prior
            or prior.get("observed_protocol_ids") != expected_prior
        ):
            raise DataError("formal data lacks the registered prior-experiment exclusion")
    return value
