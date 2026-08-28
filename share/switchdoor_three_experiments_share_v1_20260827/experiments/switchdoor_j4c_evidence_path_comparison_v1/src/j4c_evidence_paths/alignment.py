from __future__ import annotations

import copy
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    package_root,
    png_dimensions,
    read_json,
    read_jsonl,
    refuse_nonempty_directory,
    safe_resolve,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import EXPECTED_PATHS, load_config
from .dsl import RULES, rule_for_artifact


PUBLIC_RELATIVE = Path("public/aligned_samples.jsonl")
FRAMES_RELATIVE = Path("public/frames.jsonl")
LABELS_RELATIVE = Path("scorer_only/labels.jsonl")
RECEIPT_RELATIVE = Path("source_receipt.json")

FORBIDDEN_MODEL_KEY_FRAGMENTS = (
    "answer",
    "artifact",
    "condition",
    "gold",
    "label",
    "root_id",
    "rule_id",
    "sample_id",
    "target",
)
FORBIDDEN_MODEL_STRING_VALUES = {
    "C0",
    "C1",
    "C2",
    "C3",
    "same_color",
    "cross_color",
    "open_only",
    "toggle",
    *EXPECTED_PATHS,
}
ALLOWED_LOW_LEVEL_WARNINGS = {
    "agent_switch_relation_unresolved",
    "object_position_collision",
}


def _source_paths(j4a: Path, upstream: Path, split: str) -> dict[str, Path]:
    return {
        "j4a_config": j4a / "config/experiment.json",
        "j4a_tasks": j4a / "data/public/tasks.jsonl",
        "j4a_labels": j4a / "data/scorer_only/labels.jsonl",
        "j4a_receipt": j4a / "data/subset_receipt.json",
        "upstream_config": upstream / "config/experiment.json",
        "upstream_episodes": upstream / f"data/episodes/{split}.jsonl",
        "upstream_frames": upstream / f"data/frames/{split}.jsonl",
        "upstream_labels": upstream / f"data/scorer/labels_{split}.jsonl",
        "upstream_model": upstream / f"artifacts/evidence/model_{split}.jsonl",
        "upstream_oracle": upstream / f"artifacts/evidence/oracle_{split}.jsonl",
    }


def inventory_sources(
    j4a_package: str | Path,
    upstream_package: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(base)
    paths = _source_paths(
        Path(j4a_package).expanduser().resolve(),
        Path(upstream_package).expanduser().resolve(),
        str(config["candidate_data"]["source_split"]),
    )
    files: dict[str, dict[str, Any]] = {}
    for key, path in paths.items():
        exists = path.is_file()
        files[key] = {
            "exists": exists,
            "bytes": path.stat().st_size if exists else None,
            "sha256": sha256_file(path) if exists else None,
        }
    return {
        "protocol_id": config["protocol_id"],
        "all_required_files_exist": all(item["exists"] for item in files.values()),
        "files": files,
    }


def _cell(value: Any, label: str) -> None:
    if value is None:
        return
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
        or any(not 0 <= item < 7 for item in value)
    ):
        raise ContractError(f"invalid 7x7 cell at {label}")


def _validate_observer_bundle(
    bundle: Mapping[str, Any], *, expected_count: int, label: str
) -> None:
    if set(bundle) != {
        "schema_version",
        "source",
        "observer_count",
        "observer_records",
    }:
        raise ContractError(f"observer bundle fields differ: {label}")
    records = bundle.get("observer_records")
    if (
        bundle.get("schema_version") != 1
        or bundle.get("observer_count") != expected_count
        or not isinstance(records, list)
        or len(records) != expected_count
    ):
        raise ContractError(f"observer count or identity differs: {label}")
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != {
            "record_id",
            "actions",
            "low_level_warnings",
            "scene",
            "trajectory",
        }:
            raise ContractError(f"observer record fields differ: {label}[{index}]")
        record_id = record.get("record_id")
        if not isinstance(record_id, str) or not record_id or record_id in seen:
            raise ContractError(f"observer record identity differs: {label}[{index}]")
        seen.add(record_id)
        if record.get("actions") != ["interact", "interact"]:
            raise ContractError(f"observer action sequence differs: {label}[{index}]")
        warnings = record.get("low_level_warnings")
        if (
            not isinstance(warnings, list)
            or any(not isinstance(item, str) for item in warnings)
            or not set(warnings).issubset(ALLOWED_LOW_LEVEL_WARNINGS)
        ):
            raise ContractError(f"observer warning field differs: {label}[{index}]")
        scene = record.get("scene")
        if not isinstance(scene, Mapping) or set(scene) != {
            "red_switch_cell",
            "blue_switch_cell",
            "red_door_cell",
            "blue_door_cell",
        }:
            raise ContractError(f"observer scene differs: {label}[{index}]")
        for key, value in scene.items():
            _cell(value, f"{label}[{index}].scene.{key}")
        trajectory = record.get("trajectory")
        if not isinstance(trajectory, list) or len(trajectory) != 3:
            raise ContractError(f"observer trajectory differs: {label}[{index}]")
        for t, state in enumerate(trajectory):
            if (
                not isinstance(state, Mapping)
                or set(state) != {"t", "agent_cell", "doors"}
                or state.get("t") != t
            ):
                raise ContractError(f"observer state differs: {label}[{index}].t{t}")
            _cell(state.get("agent_cell"), f"{label}[{index}].t{t}.agent_cell")
            doors = state.get("doors")
            if (
                not isinstance(doors, Mapping)
                or set(doors) != {"red", "blue"}
                or any(value not in {"open", "closed", None} for value in doors.values())
            ):
                raise ContractError(f"observer doors differ: {label}[{index}].t{t}")


def _anonymous_bundle(
    bundle: Mapping[str, Any], *, expected_count: int, label: str
) -> dict[str, Any]:
    _validate_observer_bundle(bundle, expected_count=expected_count, label=label)
    value = copy.deepcopy(dict(bundle))
    value["source"] = "anonymous_low_level_readings"
    for index, record in enumerate(value["observer_records"]):
        record["record_id"] = f"reading_{index:02d}"
    _validate_observer_bundle(value, expected_count=expected_count, label=label)
    return value


def _assert_model_payload_safe(
    value: Any,
    *,
    sample_id: str,
    root_id: str,
    path: str = "payload",
) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            if any(fragment in lowered for fragment in FORBIDDEN_MODEL_KEY_FRAGMENTS):
                raise ContractError(f"model payload contains forbidden key: {path}.{key}")
            _assert_model_payload_safe(
                child,
                sample_id=sample_id,
                root_id=root_id,
                path=f"{path}.{key}",
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_model_payload_safe(
                child,
                sample_id=sample_id,
                root_id=root_id,
                path=f"{path}[{index}]",
            )
    elif isinstance(value, str):
        if value in FORBIDDEN_MODEL_STRING_VALUES or value in {sample_id, root_id}:
            raise ContractError(f"model payload contains forbidden value at {path}")


def _load_and_validate_sources(
    j4a_package: str | Path,
    upstream_package: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    config = load_config(base)
    j4a = Path(j4a_package).expanduser().resolve()
    upstream = Path(upstream_package).expanduser().resolve()
    split = str(config["candidate_data"]["source_split"])
    paths = _source_paths(j4a, upstream, split)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ContractError(f"missing required source files: {missing}")

    j4a_config = read_json(paths["j4a_config"])
    upstream_config = read_json(paths["upstream_config"])
    if (
        j4a_config.get("protocol_id") != config["candidate_data"]["j4a_protocol_id"]
        or j4a_config.get("data", {}).get("source_split") != split
        or j4a_config.get("data", {}).get("root_count")
        != config["candidate_data"]["root_count"]
        or j4a_config.get("data", {}).get("task_count")
        != config["candidate_data"]["task_count"]
    ):
        raise ContractError("J4A source config identity differs")
    if (
        upstream_config.get("protocol_id")
        != config["candidate_data"]["upstream_protocol_id"]
        or upstream_config.get("data", {}).get("renderer")
        != config["candidate_data"]["renderer"]
        or upstream_config.get("data", {}).get("render_resolution")
        != config["candidate_data"]["render_resolution"]
    ):
        raise ContractError("upstream source config identity differs")

    receipt = read_json(paths["j4a_receipt"])
    if (
        receipt.get("protocol_id") != config["candidate_data"]["j4a_protocol_id"]
        or receipt.get("source_split") != split
        or receipt.get("counts", {}).get("roots")
        != config["candidate_data"]["root_count"]
        or receipt.get("counts", {}).get("tasks")
        != config["candidate_data"]["task_count"]
    ):
        raise ContractError("J4A subset receipt identity differs")
    for receipt_key, source_key in (
        ("model", "upstream_model"),
        ("oracle", "upstream_oracle"),
        ("labels", "upstream_labels"),
    ):
        if receipt.get("source_files_sha256", {}).get(receipt_key) != sha256_file(
            paths[source_key]
        ):
            raise ContractError(f"J4A source hash differs: {receipt_key}")
    for receipt_key, source_key in (
        ("data/public/tasks.jsonl", "j4a_tasks"),
        ("data/scorer_only/labels.jsonl", "j4a_labels"),
    ):
        if receipt.get("output_files_sha256", {}).get(receipt_key) != sha256_file(
            paths[source_key]
        ):
            raise ContractError(f"J4A bundled hash differs: {receipt_key}")

    tasks = unique_by(read_jsonl(paths["j4a_tasks"]), "sample_id", label="J4A tasks")
    labels = unique_by(
        read_jsonl(paths["j4a_labels"]), "sample_id", label="J4A labels"
    )
    episodes = unique_by(
        read_jsonl(paths["upstream_episodes"]),
        "task_id",
        label="upstream episodes",
    )
    upstream_labels = unique_by(
        read_jsonl(paths["upstream_labels"]),
        "task_id",
        label="upstream labels",
    )
    model = unique_by(
        read_jsonl(paths["upstream_model"]), "task_id", label="upstream model evidence"
    )
    oracle = unique_by(
        read_jsonl(paths["upstream_oracle"]),
        "task_id",
        label="upstream oracle evidence",
    )
    frames = unique_by(
        read_jsonl(paths["upstream_frames"]), "frame_id", label="upstream frames"
    )

    expected_ids = set(tasks)
    if set(labels) != expected_ids:
        raise ContractError("J4A public/private sample IDs differ")
    for name, rows in (
        ("episodes", episodes),
        ("upstream_labels", upstream_labels),
        ("model", model),
        ("oracle", oracle),
    ):
        missing_ids = expected_ids - set(rows)
        if missing_ids:
            raise ContractError(f"{name} is missing selected J4A sample IDs")

    selected_roots = receipt.get("selected_root_ids")
    if (
        not isinstance(selected_roots, list)
        or len(selected_roots) != config["candidate_data"]["root_count"]
        or len(set(selected_roots)) != len(selected_roots)
        or set(selected_roots) != {str(row["root_id"]) for row in tasks.values()}
    ):
        raise ContractError("selected root set differs from the J4A receipt")

    return {
        "config": config,
        "j4a": j4a,
        "upstream": upstream,
        "paths": paths,
        "receipt": receipt,
        "tasks": tasks,
        "labels": labels,
        "episodes": episodes,
        "upstream_labels": upstream_labels,
        "model": model,
        "oracle": oracle,
        "frames": frames,
    }


def _frame_asset(
    frame_id: str,
    *,
    expected_root: str,
    split: str,
    upstream: Path,
    frames: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, str], Path]:
    row = frames.get(frame_id)
    if row is None:
        raise ContractError(f"frame is absent from upstream manifest: {frame_id}")
    if (
        row.get("root_id") != expected_root
        or row.get("split") != split
        or row.get("frame_id") != frame_id
        or row.get("png_sha256") != frame_id
        or row.get("renderer_audit") != {"pass": True}
    ):
        raise ContractError(f"frame provenance differs: {frame_id}")
    source = safe_resolve(upstream, str(row.get("image_path")))
    if not source.is_file() or sha256_file(source) != frame_id:
        raise ContractError(f"frame file identity differs: {frame_id}")
    if png_dimensions(source) != (896, 896):
        raise ContractError(f"frame resolution differs from 896x896: {frame_id}")
    return (
        {
            "frame_id": frame_id,
            "image_path": f"images/{frame_id}.png",
            "png_sha256": frame_id,
        },
        source,
    )


def build_alignment(
    j4a_package: str | Path,
    upstream_package: str | Path,
    output_dir: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    source = _load_and_validate_sources(
        j4a_package, upstream_package, base=base
    )
    config = source["config"]
    split = str(config["candidate_data"]["source_split"])
    output = refuse_nonempty_directory(output_dir)
    public_dir = output / "public"
    image_dir = public_dir / "images"
    scorer_dir = output / "scorer_only"
    image_dir.mkdir(parents=True, exist_ok=True)
    scorer_dir.mkdir(parents=True, exist_ok=True)

    public_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    copied: dict[str, Path] = {}
    frame_roles: dict[str, set[str]] = defaultdict(set)
    frame_roots: dict[str, set[str]] = defaultdict(set)
    roots_to_rules: dict[str, set[str]] = defaultdict(set)

    for sample_id, task in source["tasks"].items():
        label = source["labels"][sample_id]
        episode = source["episodes"][sample_id]
        upstream_label = source["upstream_labels"][sample_id]
        model = source["model"][sample_id]
        oracle = source["oracle"][sample_id]
        root_id = task.get("root_id")
        if not isinstance(root_id, str) or not root_id:
            raise ContractError(f"invalid root_id for {sample_id}")
        if any(
            row.get("root_id") != root_id
            for row in (label, episode, upstream_label, model, oracle)
        ):
            raise ContractError(f"source root join differs for {sample_id}")
        if episode.get("split") != split or upstream_label.get("split") != split:
            raise ContractError(f"source split differs for {sample_id}")

        gold_rule = label.get("gold_rule_id")
        gold_artifact = label.get("gold_artifact")
        if (
            gold_rule not in RULES
            or not isinstance(gold_artifact, Mapping)
            or rule_for_artifact(gold_artifact) != gold_rule
            or upstream_label.get("rule_id_scorer_only") != gold_rule
            or upstream_label.get("gold_artifact") != gold_artifact
        ):
            raise ContractError(f"private label join differs for {sample_id}")
        roots_to_rules[root_id].add(str(gold_rule))

        evidence = task.get("evidence")
        channels = model.get("channels")
        if not isinstance(evidence, Mapping) or not isinstance(channels, Mapping):
            raise ContractError(f"structured evidence is missing for {sample_id}")
        if (
            evidence.get("observed_support") != channels.get("observed_support")
            or evidence.get("predicted_query") != channels.get("predicted_query")
            or oracle.get("channel") != "oracle_query"
            or evidence.get("oracle_query") != oracle.get("evidence")
        ):
            raise ContractError(f"J4A evidence differs from upstream for {sample_id}")

        observed_payload = _anonymous_bundle(
            evidence["observed_support"], expected_count=3, label=f"{sample_id}.observed"
        )
        predicted_payload = _anonymous_bundle(
            evidence["predicted_query"], expected_count=9, label=f"{sample_id}.predicted"
        )
        oracle_payload = _anonymous_bundle(
            evidence["oracle_query"], expected_count=3, label=f"{sample_id}.oracle"
        )

        support = episode.get("support")
        query = episode.get("rule_neutral_query")
        if not isinstance(support, list) or len(support) != 2:
            raise ContractError(f"support history differs for {sample_id}")
        if any(
            not isinstance(item, Mapping) or item.get("action") != "interact"
            for item in support
        ):
            raise ContractError(f"support actions differ for {sample_id}")
        if support[1].get("before_frame_id") != support[0].get("after_frame_id"):
            raise ContractError(f"support transition chain is broken for {sample_id}")
        support_ids = [
            support[0].get("before_frame_id"),
            support[0].get("after_frame_id"),
            support[1].get("after_frame_id"),
        ]
        if any(not isinstance(value, str) or not value for value in support_ids):
            raise ContractError(f"support frame identity differs for {sample_id}")
        if upstream_label.get("support_frame_ids_scorer_only") != support_ids:
            raise ContractError(f"private support frame sequence differs for {sample_id}")
        if not isinstance(query, Mapping) or query.get("action") != "interact":
            raise ContractError(f"query action differs for {sample_id}")
        query_id = query.get("current_frame_id")
        privileged_query_ids = upstream_label.get("privileged_query_frame_ids_scorer_only")
        if (
            not isinstance(query_id, str)
            or not isinstance(privileged_query_ids, list)
            or len(privileged_query_ids) != 3
            or privileged_query_ids[0] != query_id
        ):
            raise ContractError(f"query frame identity differs for {sample_id}")

        support_assets: list[dict[str, str]] = []
        for frame_id in support_ids:
            asset, source_path = _frame_asset(
                frame_id,
                expected_root=root_id,
                split=split,
                upstream=source["upstream"],
                frames=source["frames"],
            )
            support_assets.append(asset)
            copied.setdefault(frame_id, source_path)
            frame_roles[frame_id].add("support_history")
            frame_roots[frame_id].add(root_id)
        query_asset, query_source = _frame_asset(
            query_id,
            expected_root=root_id,
            split=split,
            upstream=source["upstream"],
            frames=source["frames"],
        )
        copied.setdefault(query_id, query_source)
        frame_roles[query_id].add("query_current")
        frame_roots[query_id].add(root_id)

        direct_payload = {
            "schema_version": 1,
            "support_history": {
                "frames": [
                    {"t": index, **asset} for index, asset in enumerate(support_assets)
                ],
                "actions": ["interact", "interact"],
            },
            "query_context": {
                "current_frame": query_asset,
                "actions": ["interact", "interact"],
            },
        }
        paths = {
            "direct_rgb_public_input": {"payload": direct_payload},
            "structured_observed_support": {"payload": observed_payload},
            "structured_predicted_query": {"payload": predicted_payload},
            "privileged_oracle_query_reference": {"payload": oracle_payload},
        }
        for path_id, wrapped in paths.items():
            _assert_model_payload_safe(
                wrapped["payload"], sample_id=sample_id, root_id=root_id, path=path_id
            )
        public_rows.append(
            {
                "schema_version": 1,
                "sample_id": sample_id,
                "root_id": root_id,
                "paths": paths,
                "provenance": {
                    "source_split": split,
                    "query_current_frame_id": query_id,
                },
            }
        )
        label_rows.append(
            {
                "schema_version": 1,
                "sample_id": sample_id,
                "root_id": root_id,
                "gold_rule_id": gold_rule,
                "gold_artifact": dict(gold_artifact),
            }
        )

    expected_rules = set(RULES)
    if (
        len(roots_to_rules) != config["candidate_data"]["root_count"]
        or any(rules != expected_rules for rules in roots_to_rules.values())
        or any(
            sum(row["root_id"] == root for row in public_rows)
            != config["candidate_data"]["tasks_per_root"]
            for root in roots_to_rules
        )
    ):
        raise ContractError("candidate roots are not complete C0-C3 blocks")
    if len(public_rows) != config["candidate_data"]["task_count"]:
        raise ContractError("candidate task count differs")

    for frame_id, source_path in sorted(copied.items()):
        destination = image_dir / f"{frame_id}.png"
        shutil.copyfile(source_path, destination)
        if sha256_file(destination) != frame_id:
            raise ContractError(f"copied image identity differs: {frame_id}")

    frame_rows: list[dict[str, Any]] = []
    for frame_id in sorted(copied):
        roots = frame_roots[frame_id]
        if len(roots) != 1:
            raise ContractError(f"one frame maps to multiple roots: {frame_id}")
        frame_rows.append(
            {
                "schema_version": 1,
                "frame_id": frame_id,
                "png_sha256": frame_id,
                "image_path": f"images/{frame_id}.png",
                "root_id": next(iter(roots)),
                "roles": sorted(frame_roles[frame_id]),
                "width": 896,
                "height": 896,
            }
        )

    write_jsonl(output / PUBLIC_RELATIVE, public_rows)
    write_jsonl(output / FRAMES_RELATIVE, frame_rows)
    write_jsonl(output / LABELS_RELATIVE, label_rows)
    output_hashes = {
        str(PUBLIC_RELATIVE): sha256_file(output / PUBLIC_RELATIVE),
        str(FRAMES_RELATIVE): sha256_file(output / FRAMES_RELATIVE),
        str(LABELS_RELATIVE): sha256_file(output / LABELS_RELATIVE),
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "build_stage": "pre_result_preparation",
        "candidate_data_role": config["candidate_data"]["role"],
        "source_split": split,
        "counts": {
            "roots": len(roots_to_rules),
            "tasks": len(public_rows),
            "paths_per_task": len(EXPECTED_PATHS),
            "unique_images": len(frame_rows),
            "image_bytes": sum((image_dir / f"{row['frame_id']}.png").stat().st_size for row in frame_rows),
            "rule_ids": dict(sorted(Counter(row["gold_rule_id"] for row in label_rows).items())),
        },
        "selected_root_ids": source["receipt"]["selected_root_ids"],
        "source_files_sha256": {
            key: sha256_file(path) for key, path in source["paths"].items()
        },
        "output_files_sha256": output_hashes,
        "formal_requests_built": False,
        "formal_model_bound": False,
        "performance_gate": None,
    }
    write_json(output / RECEIPT_RELATIVE, receipt)
    audit = audit_bundle(output, base=base)
    return {
        "output_dir": str(output),
        "roots": audit["roots"],
        "tasks": audit["tasks"],
        "unique_images": audit["unique_images"],
        "class_counts": audit["class_counts"],
        "data_ready": True,
        "status": config["status"],
    }


def audit_bundle(
    data_dir: str | Path | None = None,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    data = root / "data" if data_dir is None else Path(data_dir)
    required = [
        data / PUBLIC_RELATIVE,
        data / FRAMES_RELATIVE,
        data / LABELS_RELATIVE,
        data / RECEIPT_RELATIVE,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ContractError(f"bundled candidate data is incomplete: {missing}")

    public = unique_by(
        read_jsonl(data / PUBLIC_RELATIVE), "sample_id", label="bundled public rows"
    )
    labels = unique_by(
        read_jsonl(data / LABELS_RELATIVE), "sample_id", label="bundled labels"
    )
    frames = unique_by(
        read_jsonl(data / FRAMES_RELATIVE), "frame_id", label="bundled frame index"
    )
    receipt = read_json(data / RECEIPT_RELATIVE)
    if set(public) != set(labels):
        raise ContractError("bundled public/private sample IDs differ")

    roots_to_rules: dict[str, set[str]] = defaultdict(set)
    image_references: set[str] = set()
    root_h0: dict[str, set[str]] = defaultdict(set)
    root_q0: dict[str, set[str]] = defaultdict(set)
    root_support_sequences: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for sample_id, row in public.items():
        label = labels[sample_id]
        root_id = row.get("root_id")
        if (
            row.get("schema_version") != 1
            or not isinstance(root_id, str)
            or label.get("root_id") != root_id
            or label.get("schema_version") != 1
        ):
            raise ContractError(f"bundled row identity differs for {sample_id}")
        rule_id = label.get("gold_rule_id")
        artifact = label.get("gold_artifact")
        if rule_id not in RULES or not isinstance(artifact, Mapping) or rule_for_artifact(artifact) != rule_id:
            raise ContractError(f"bundled label differs for {sample_id}")
        roots_to_rules[root_id].add(str(rule_id))
        paths = row.get("paths")
        if not isinstance(paths, Mapping) or set(paths) != set(EXPECTED_PATHS):
            raise ContractError(f"bundled path coverage differs for {sample_id}")
        for path_id, wrapped in paths.items():
            if not isinstance(wrapped, Mapping) or set(wrapped) != {"payload"}:
                raise ContractError(f"path wrapper differs for {sample_id}/{path_id}")
            _assert_model_payload_safe(
                wrapped["payload"], sample_id=sample_id, root_id=root_id, path=path_id
            )

        direct = paths["direct_rgb_public_input"]["payload"]
        if not isinstance(direct, Mapping) or set(direct) != {
            "schema_version",
            "support_history",
            "query_context",
        }:
            raise ContractError(f"direct RGB payload differs for {sample_id}")
        support = direct.get("support_history")
        query = direct.get("query_context")
        if (
            direct.get("schema_version") != 1
            or not isinstance(support, Mapping)
            or support.get("actions") != ["interact", "interact"]
            or not isinstance(support.get("frames"), list)
            or len(support["frames"]) != 3
            or not isinstance(query, Mapping)
            or query.get("actions") != ["interact", "interact"]
            or not isinstance(query.get("current_frame"), Mapping)
        ):
            raise ContractError(f"direct RGB sequence differs for {sample_id}")
        assets = list(support["frames"]) + [query["current_frame"]]
        for t, asset in enumerate(support["frames"]):
            if asset.get("t") != t:
                raise ContractError(f"support frame order differs for {sample_id}")
        for asset in assets:
            frame_id = asset.get("frame_id")
            if (
                not isinstance(frame_id, str)
                or asset.get("png_sha256") != frame_id
                or asset.get("image_path") != f"images/{frame_id}.png"
                or frame_id not in frames
                or frames[frame_id].get("root_id") != root_id
            ):
                raise ContractError(f"direct RGB frame reference differs for {sample_id}")
            image_references.add(frame_id)
        h0_id = support["frames"][0].get("frame_id")
        q0_id = query["current_frame"].get("frame_id")
        if not isinstance(h0_id, str) or not isinstance(q0_id, str):
            raise ContractError(f"H0/Q0 identity differs for {sample_id}")
        root_h0[root_id].add(h0_id)
        root_q0[root_id].add(q0_id)
        root_support_sequences[root_id].add(
            tuple(str(asset["frame_id"]) for asset in support["frames"])
        )
        provenance = row.get("provenance")
        if provenance != {
            "source_split": config["candidate_data"]["source_split"],
            "query_current_frame_id": q0_id,
        }:
            raise ContractError(f"catalog provenance differs for {sample_id}")

        _validate_observer_bundle(
            paths["structured_observed_support"]["payload"],
            expected_count=3,
            label=f"{sample_id}.observed",
        )
        _validate_observer_bundle(
            paths["structured_predicted_query"]["payload"],
            expected_count=9,
            label=f"{sample_id}.predicted",
        )
        _validate_observer_bundle(
            paths["privileged_oracle_query_reference"]["payload"],
            expected_count=3,
            label=f"{sample_id}.oracle",
        )
        for path_id in EXPECTED_PATHS[1:]:
            if paths[path_id]["payload"].get("source") != "anonymous_low_level_readings":
                raise ContractError(f"structured condition identity is visible: {sample_id}")

    expected_rules = set(RULES)
    if (
        len(public) != config["candidate_data"]["task_count"]
        or len(roots_to_rules) != config["candidate_data"]["root_count"]
        or any(rules != expected_rules for rules in roots_to_rules.values())
        or any(
            sum(row.get("root_id") == root for row in public.values())
            != config["candidate_data"]["tasks_per_root"]
            for root in roots_to_rules
        )
    ):
        raise ContractError("bundled root/rule balance differs")
    if any(len(values) != 1 for values in root_h0.values()):
        raise ContractError("H0 changes across C0-C3 within a root")
    if any(len(values) != 1 for values in root_q0.values()):
        raise ContractError("rule-neutral Q0 changes across C0-C3 within a root")
    if any(
        len(values) != config["candidate_data"]["tasks_per_root"]
        for values in root_support_sequences.values()
    ):
        raise ContractError("two rules share an identical direct support history")
    if image_references != set(frames):
        raise ContractError("bundled frame index has missing or unreferenced images")

    total_bytes = 0
    for frame_id, row in frames.items():
        if (
            row.get("schema_version") != 1
            or row.get("png_sha256") != frame_id
            or row.get("image_path") != f"images/{frame_id}.png"
            or row.get("width") != 896
            or row.get("height") != 896
            or not isinstance(row.get("roles"), list)
            or not set(row["roles"]).issubset({"support_history", "query_current"})
        ):
            raise ContractError(f"bundled frame manifest differs: {frame_id}")
        image = safe_resolve(data / "public", str(row["image_path"]))
        if not image.is_file() or sha256_file(image) != frame_id:
            raise ContractError(f"bundled image identity differs: {frame_id}")
        if png_dimensions(image) != (896, 896):
            raise ContractError(f"bundled image dimensions differ: {frame_id}")
        total_bytes += image.stat().st_size

    expected_output_hashes = {
        str(PUBLIC_RELATIVE): sha256_file(data / PUBLIC_RELATIVE),
        str(FRAMES_RELATIVE): sha256_file(data / FRAMES_RELATIVE),
        str(LABELS_RELATIVE): sha256_file(data / LABELS_RELATIVE),
    }
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("build_stage") != "pre_result_preparation"
        or receipt.get("candidate_data_role") != config["candidate_data"]["role"]
        or receipt.get("source_split") != config["candidate_data"]["source_split"]
        or receipt.get("output_files_sha256") != expected_output_hashes
        or receipt.get("formal_requests_built") is not False
        or receipt.get("formal_model_bound") is not False
        or receipt.get("performance_gate") is not None
    ):
        raise ContractError("bundled source receipt differs")
    selected_root_ids = receipt.get("selected_root_ids")
    if (
        not isinstance(selected_root_ids, list)
        or len(selected_root_ids) != len(roots_to_rules)
        or len(set(selected_root_ids)) != len(selected_root_ids)
        or set(selected_root_ids) != set(roots_to_rules)
    ):
        raise ContractError("bundled receipt root set differs")
    counts = receipt.get("counts")
    class_counts = dict(sorted(Counter(row["gold_rule_id"] for row in labels.values()).items()))
    if not isinstance(counts, Mapping) or counts != {
        "roots": len(roots_to_rules),
        "tasks": len(public),
        "paths_per_task": len(EXPECTED_PATHS),
        "unique_images": len(frames),
        "image_bytes": total_bytes,
        "rule_ids": class_counts,
    }:
        raise ContractError("bundled receipt counts differ")

    return {
        "protocol_id": config["protocol_id"],
        "status": config["status"],
        "roots": len(roots_to_rules),
        "tasks": len(public),
        "paths_per_task": len(EXPECTED_PATHS),
        "unique_images": len(frames),
        "image_bytes": total_bytes,
        "class_counts": class_counts,
        "data_ready": True,
        "performance_gate": None,
    }
