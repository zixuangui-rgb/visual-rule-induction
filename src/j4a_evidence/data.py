from __future__ import annotations

import copy
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    stable_select,
    unique_by,
    write_json,
    write_jsonl,
)
from .config import load_config
from .dsl import RULE_FIELDS, artifact_for_rule, rule_for_artifact
from .executor import apply_interact


PUBLIC_RELATIVE = Path("data/public/tasks.jsonl")
LABELS_RELATIVE = Path("data/scorer_only/labels.jsonl")
PROBES_RELATIVE = Path("data/scorer_only/probes.jsonl")
RECEIPT_RELATIVE = Path("data/subset_receipt.json")

FORBIDDEN_EVIDENCE_KEY_FRAGMENTS = (
    "answer",
    "artifact",
    "gold",
    "label",
    "rule_id",
    "target",
)
ALLOWED_LOW_LEVEL_WARNINGS = {
    "agent_switch_relation_unresolved",
    "object_position_collision",
}


def _cell(value: Any, *, allow_none: bool = False) -> tuple[int, int] | None:
    if value is None and allow_none:
        return None
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        raise ContractError("cell must be [row, col] or an allowed null")
    cell = int(value[0]), int(value[1])
    if any(not 0 <= item < 7 for item in cell):
        raise ContractError("cell lies outside the 7x7 grid")
    return cell


def _assert_no_answer_keys(value: Any, *, path: str = "evidence") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            if any(
                fragment in lowered for fragment in FORBIDDEN_EVIDENCE_KEY_FRAGMENTS
            ):
                raise ContractError(f"answer-like key in public evidence: {path}.{key}")
            _assert_no_answer_keys(child, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_no_answer_keys(child, path=f"{path}[{index}]")


def validate_observer_bundle(bundle: Mapping[str, Any]) -> None:
    if set(bundle) != {
        "schema_version",
        "source",
        "observer_count",
        "observer_records",
    }:
        raise ContractError("observer bundle fields differ")
    if bundle["schema_version"] != 1 or not isinstance(bundle["source"], str):
        raise ContractError("observer bundle identity differs")
    records = bundle["observer_records"]
    if (
        not isinstance(records, list)
        or not records
        or bundle["observer_count"] != len(records)
    ):
        raise ContractError("observer count differs")
    record_ids: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "record_id",
            "actions",
            "low_level_warnings",
            "scene",
            "trajectory",
        }:
            raise ContractError("observer record fields differ")
        record_id = str(record["record_id"])
        if record_id in record_ids:
            raise ContractError("duplicate observer record ID")
        record_ids.add(record_id)
        if record["actions"] != ["interact", "interact"]:
            raise ContractError("observer action sequence differs")
        warnings = record["low_level_warnings"]
        if (
            not isinstance(warnings, list)
            or any(not isinstance(value, str) for value in warnings)
            or not set(warnings).issubset(ALLOWED_LOW_LEVEL_WARNINGS)
        ):
            raise ContractError(
                "observer warnings differ from the answer-free vocabulary"
            )
        scene = record["scene"]
        if not isinstance(scene, Mapping) or set(scene) != {
            "red_switch_cell",
            "blue_switch_cell",
            "red_door_cell",
            "blue_door_cell",
        }:
            raise ContractError("observer scene fields differ")
        for cell in scene.values():
            _cell(cell)
        trajectory = record["trajectory"]
        if not isinstance(trajectory, list) or len(trajectory) != 3:
            raise ContractError("observer trajectory must contain t0, t1 and t2")
        for expected_t, state in enumerate(trajectory):
            if (
                not isinstance(state, Mapping)
                or set(state) != {"t", "agent_cell", "doors"}
                or state["t"] != expected_t
            ):
                raise ContractError("observer state fields or time differ")
            _cell(state["agent_cell"], allow_none=True)
            doors = state["doors"]
            if (
                not isinstance(doors, Mapping)
                or set(doors) != {"red", "blue"}
                or any(
                    value not in {"closed", "open", None} for value in doors.values()
                )
            ):
                raise ContractError("observer door state differs")
    _assert_no_answer_keys(bundle)


def h2_only(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Delete early decoded state only; this is not the upstream history-mask run."""

    validate_observer_bundle(bundle)
    value = copy.deepcopy(dict(bundle))
    value["source"] = "h2_only"
    for record in value["observer_records"]:
        for step in (0, 1):
            record["trajectory"][step]["agent_cell"] = None
            record["trajectory"][step]["doors"] = {"red": None, "blue": None}
    validate_observer_bundle(value)
    return value


def model_visible_evidence(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Remove condition and member identity without changing evidence values."""

    validate_observer_bundle(bundle)
    value = copy.deepcopy(dict(bundle))
    value["source"] = "anonymous_low_level_readings"
    for index, record in enumerate(value["observer_records"]):
        record["record_id"] = f"reading_{index:02d}"
    validate_observer_bundle(value)
    return value


def _source_paths(source: Path, split: str) -> dict[str, Path]:
    return {
        "method_freeze": source / "METHOD_FREEZE_PRE_V3.json",
        "model_lock": source / f"artifacts/evidence/MODEL_EVIDENCE_LOCK_{split}.json",
        "model": source / f"artifacts/evidence/model_{split}.jsonl",
        "oracle": source / f"artifacts/evidence/oracle_{split}.jsonl",
        "labels": source / f"data/scorer/labels_{split}.jsonl",
        "probes": source / f"data/scorer/probes_{split}.jsonl",
    }


def _probe_from_source(
    row: Mapping[str, Any], scene: Mapping[str, Any]
) -> dict[str, Any]:
    initial = row.get("initial_state")
    next_state = row.get("gold_next_state")
    if not isinstance(initial, Mapping) or not isinstance(next_state, Mapping):
        raise ContractError("source probe state fields differ")
    query = {
        "agent_cell": list(_cell(initial["agent"])),
        "red_switch_cell": list(_cell(scene["red_switch_cell"])),
        "blue_switch_cell": list(_cell(scene["blue_switch_cell"])),
        "doors": {
            "red": "open" if initial["red_door_open"] is True else "closed",
            "blue": "open" if initial["blue_door_open"] is True else "closed",
        },
        "action": str(row["action"]),
    }
    if any(
        value not in {True, False}
        for value in (
            initial.get("red_door_open"),
            initial.get("blue_door_open"),
            next_state.get("red_door_open"),
            next_state.get("blue_door_open"),
        )
    ):
        raise ContractError("source probe door booleans differ")
    return {
        "schema_version": 1,
        "probe_id": str(row["probe_id"]),
        "sample_id": str(row["task_id"]),
        "root_id": str(row["root_id"]),
        "query": query,
        "gold_next_doors": {
            "red": "open" if next_state["red_door_open"] else "closed",
            "blue": "open" if next_state["blue_door_open"] else "closed",
        },
    }


def build_dataset(
    source: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    destination = root
    source_root = Path(source).expanduser().resolve()
    split = str(config["data"]["source_split"])
    source_paths = _source_paths(source_root, split)
    missing = [str(path) for path in source_paths.values() if not path.is_file()]
    if missing:
        raise ContractError(f"missing upstream source files: {missing}")
    method_freeze = read_json(source_paths["method_freeze"])
    if (
        method_freeze.get("protocol_id") != config["data"]["source_protocol_id"]
        or method_freeze.get("prospective_split") != split
        or method_freeze.get("primary_channel") != "predicted_query"
        or method_freeze.get("performance_gate") is not None
    ):
        raise ContractError("upstream prospective method freeze identity differs")
    model_lock = read_json(source_paths["model_lock"])
    expected_j2f = {
        str(seed): str(item["sha256"])
        for seed, item in method_freeze.get("j2f_checkpoints", {}).items()
    }
    expected_probes = {
        str(seed): str(item["sha256"])
        for seed, item in method_freeze.get("probe_heads", {}).items()
    }
    if (
        model_lock.get("schema_version") != 1
        or model_lock.get("protocol_id") != config["data"]["source_protocol_id"]
        or model_lock.get("split") != split
        or model_lock.get("rows") != int(config["data"]["source_root_count"]) * 4
        or model_lock.get("performance_gate") is not None
        or model_lock.get("scorer_or_private_data_loaded") is not False
        or model_lock.get("model_evidence_sha256") != sha256_file(source_paths["model"])
        or model_lock.get("j2f_checkpoint_sha256") != expected_j2f
        or model_lock.get("probe_head_sha256") != expected_probes
    ):
        raise ContractError("upstream model-evidence lock identity differs")
    outputs = {
        "public": destination / PUBLIC_RELATIVE,
        "labels": destination / LABELS_RELATIVE,
        "probes": destination / PROBES_RELATIVE,
        "receipt": destination / RECEIPT_RELATIVE,
    }
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        raise ContractError(f"refusing to overwrite dataset files: {existing}")

    model_rows = unique_by(read_jsonl(source_paths["model"]), "task_id")
    oracle_rows = unique_by(read_jsonl(source_paths["oracle"]), "task_id")
    label_rows = unique_by(read_jsonl(source_paths["labels"]), "task_id")
    source_probes = read_jsonl(source_paths["probes"])
    if set(model_rows) != set(oracle_rows) or set(model_rows) != set(label_rows):
        raise ContractError("upstream model/oracle/label task identities differ")
    roots = {str(row["root_id"]) for row in model_rows.values()}
    if len(roots) != int(config["data"]["source_root_count"]):
        raise ContractError("upstream source root count differs")
    selected_roots = stable_select(
        roots,
        int(config["data"]["root_count"]),
        salt=str(config["data"]["root_selection_salt"]),
    )
    selected_set = set(selected_roots)
    selected_tasks = sorted(
        task_id
        for task_id, row in model_rows.items()
        if str(row["root_id"]) in selected_set
    )
    expected_tasks = int(config["data"]["task_count"])
    if len(selected_tasks) != expected_tasks:
        raise ContractError("selected root set is not four-task complete")

    public_rows: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    scenes: dict[str, Mapping[str, Any]] = {}
    for task_id in selected_tasks:
        model = model_rows[task_id]
        oracle = oracle_rows[task_id]
        label = label_rows[task_id]
        root_id = str(model["root_id"])
        if str(oracle["root_id"]) != root_id or str(label["root_id"]) != root_id:
            raise ContractError("upstream task-to-root join differs")
        channels = model.get("channels")
        if not isinstance(channels, Mapping) or set(channels) != {
            "predicted_query",
            "observed_support",
        }:
            raise ContractError("upstream model evidence channels differ")
        evidence = {
            "predicted_query": copy.deepcopy(channels["predicted_query"]),
            "oracle_query": copy.deepcopy(oracle["evidence"]),
            "observed_support": copy.deepcopy(channels["observed_support"]),
        }
        for channel, bundle in evidence.items():
            validate_observer_bundle(bundle)
            if bundle["source"] != channel:
                raise ContractError("upstream evidence source label differs")
            if (
                bundle["observer_count"]
                != config["data"]["conditions"][channel]["observer_count"]
            ):
                raise ContractError("upstream observer-member count differs")
        oracle_records = evidence["oracle_query"]["observer_records"]
        scenes[task_id] = oracle_records[0]["scene"]
        artifact = dict(label["gold_artifact"])
        gold_rule = str(label["rule_id_scorer_only"])
        if (
            artifact != artifact_for_rule(gold_rule)
            or rule_for_artifact(artifact) != gold_rule
        ):
            raise ContractError("upstream label DSL fields differ")
        public_rows.append(
            {
                "schema_version": 1,
                "sample_id": task_id,
                "root_id": root_id,
                "evidence": evidence,
            }
        )
        labels.append(
            {
                "schema_version": 1,
                "sample_id": task_id,
                "root_id": root_id,
                "gold_rule_id": gold_rule,
                "gold_artifact": artifact,
            }
        )

    selected_task_set = set(selected_tasks)
    probes = [
        _probe_from_source(row, scenes[str(row["task_id"])])
        for row in source_probes
        if str(row["task_id"]) in selected_task_set
    ]
    write_jsonl(outputs["public"], public_rows)
    write_jsonl(outputs["labels"], labels)
    write_jsonl(outputs["probes"], probes)

    h2_roots = stable_select(
        selected_roots,
        int(config["data"]["h2_root_count"]),
        salt=str(config["data"]["h2_root_selection_salt"]),
    )
    thinking_off_roots = stable_select(
        selected_roots,
        int(config["data"]["thinking_off_root_count"]),
        salt=str(config["data"]["thinking_off_root_selection_salt"]),
    )
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "source_protocol_id": config["data"]["source_protocol_id"],
        "source_split": split,
        "selection_method": config["data"]["selection_method"],
        "root_selection_salt": config["data"]["root_selection_salt"],
        "selected_root_ids": selected_roots,
        "h2_root_selection_salt": config["data"]["h2_root_selection_salt"],
        "h2_root_ids": h2_roots,
        "thinking_off_root_selection_salt": config["data"][
            "thinking_off_root_selection_salt"
        ],
        "thinking_off_root_ids": thinking_off_roots,
        "source_files_sha256": {
            key: sha256_file(path) for key, path in sorted(source_paths.items())
        },
        "output_files_sha256": {
            str(PUBLIC_RELATIVE): sha256_file(outputs["public"]),
            str(LABELS_RELATIVE): sha256_file(outputs["labels"]),
            str(PROBES_RELATIVE): sha256_file(outputs["probes"]),
        },
        "counts": {
            "roots": len(selected_roots),
            "tasks": len(public_rows),
            "probes": len(probes),
        },
    }
    write_json(outputs["receipt"], receipt)
    return audit_dataset(destination)


def _expected_h2(original: Mapping[str, Any], derived: Mapping[str, Any]) -> bool:
    return canonical_json(h2_only(original)) == canonical_json(derived)


def audit_dataset(base: str | Path | None = None) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    public_path = root / PUBLIC_RELATIVE
    labels_path = root / LABELS_RELATIVE
    probes_path = root / PROBES_RELATIVE
    receipt_path = root / RECEIPT_RELATIVE
    for path in (public_path, labels_path, probes_path, receipt_path):
        if not path.is_file():
            raise ContractError(f"missing dataset artifact: {path}")
    public = read_jsonl(public_path)
    labels = unique_by(read_jsonl(labels_path), "sample_id")
    probes = read_jsonl(probes_path)
    receipt = read_json(receipt_path)
    tasks = unique_by(public, "sample_id")
    task_count = int(config["data"]["task_count"])
    if len(tasks) != task_count or set(tasks) != set(labels):
        raise ContractError("public and scorer task denominators differ")
    if (
        receipt.get("schema_version") != 1
        or receipt.get("protocol_id") != config["protocol_id"]
    ):
        raise ContractError("dataset receipt protocol differs")
    expected_receipt_identity = {
        "source_protocol_id": config["data"]["source_protocol_id"],
        "source_split": config["data"]["source_split"],
        "selection_method": config["data"]["selection_method"],
        "root_selection_salt": config["data"]["root_selection_salt"],
        "h2_root_selection_salt": config["data"]["h2_root_selection_salt"],
        "thinking_off_root_selection_salt": config["data"][
            "thinking_off_root_selection_salt"
        ],
    }
    if any(
        receipt.get(key) != value for key, value in expected_receipt_identity.items()
    ):
        raise ContractError("dataset receipt source or selection identity differs")
    source_hashes = receipt.get("source_files_sha256")
    expected_source_hash_keys = {
        "method_freeze",
        "model_lock",
        "model",
        "oracle",
        "labels",
        "probes",
    }
    if (
        not isinstance(source_hashes, Mapping)
        or set(source_hashes) != expected_source_hash_keys
        or any(
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in source_hashes.values()
        )
    ):
        raise ContractError("dataset receipt source hashes differ")
    for relative, path in (
        (PUBLIC_RELATIVE, public_path),
        (LABELS_RELATIVE, labels_path),
        (PROBES_RELATIVE, probes_path),
    ):
        if receipt["output_files_sha256"].get(str(relative)) != sha256_file(path):
            raise ContractError(f"dataset artifact differs from receipt: {relative}")

    root_rules: dict[str, set[str]] = defaultdict(set)
    class_counts: Counter[str] = Counter()
    for sample_id, row in tasks.items():
        if set(row) != {"schema_version", "sample_id", "root_id", "evidence"}:
            raise ContractError("public task fields differ")
        if row["schema_version"] != 1 or str(row["sample_id"]) != sample_id:
            raise ContractError("public task identity differs")
        evidence = row["evidence"]
        if not isinstance(evidence, Mapping) or set(evidence) != {
            "predicted_query",
            "oracle_query",
            "observed_support",
        }:
            raise ContractError("public task evidence channels differ")
        _assert_no_answer_keys(evidence)
        for bundle in evidence.values():
            validate_observer_bundle(bundle)
        for channel, bundle in evidence.items():
            if (
                bundle["observer_count"]
                != config["data"]["conditions"][channel]["observer_count"]
            ):
                raise ContractError("bundled observer-member count differs")
        label = labels[sample_id]
        if str(label["root_id"]) != str(row["root_id"]):
            raise ContractError("public/scorer root join differs")
        gold_rule = str(label["gold_rule_id"])
        if dict(label["gold_artifact"]) != artifact_for_rule(gold_rule):
            raise ContractError("scorer label artifact differs")
        root_rules[str(row["root_id"])].add(gold_rule)
        class_counts[gold_rule] += 1
    expected_rules = set(RULE_FIELDS)
    root_count = int(config["data"]["root_count"])
    if (
        len(root_rules) != root_count
        or any(rules != expected_rules for rules in root_rules.values())
        or class_counts != Counter({rule: root_count for rule in RULE_FIELDS})
    ):
        raise ContractError("selected roots are not C0-C3 complete and balanced")
    selected_roots = stable_select(
        root_rules,
        root_count,
        salt=str(config["data"]["root_selection_salt"]),
    )
    if selected_roots != receipt.get("selected_root_ids"):
        raise ContractError("selected root receipt differs")
    h2_roots = stable_select(
        root_rules,
        int(config["data"]["h2_root_count"]),
        salt=str(config["data"]["h2_root_selection_salt"]),
    )
    if h2_roots != receipt.get("h2_root_ids"):
        raise ContractError("h2 root receipt differs")
    off_roots = stable_select(
        root_rules,
        int(config["data"]["thinking_off_root_count"]),
        salt=str(config["data"]["thinking_off_root_selection_salt"]),
    )
    if off_roots != receipt.get("thinking_off_root_ids"):
        raise ContractError("thinking-off root receipt differs")
    expected_counts = {
        "roots": len(root_rules),
        "tasks": len(tasks),
        "probes": len(probes),
    }
    if receipt.get("counts") != expected_counts:
        raise ContractError("dataset receipt counts differ")

    probes_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    probe_ids: set[str] = set()
    for probe in probes:
        probe_id = str(probe["probe_id"])
        if probe_id in probe_ids:
            raise ContractError("duplicate private probe ID")
        probe_ids.add(probe_id)
        sample_id = str(probe["sample_id"])
        if sample_id not in tasks or str(probe["root_id"]) != str(
            tasks[sample_id]["root_id"]
        ):
            raise ContractError("private probe join differs")
        expected = apply_interact(probe["query"], labels[sample_id]["gold_artifact"])
        if expected != probe["gold_next_doors"]:
            raise ContractError("private probe gold transition differs")
        probes_by_sample[sample_id].append(probe)
    if set(probes_by_sample) != set(tasks):
        raise ContractError("private probe sample coverage differs")
    for sample_id, sample_probes in probes_by_sample.items():
        if len(sample_probes) != 8:
            raise ContractError(f"sample {sample_id} does not have eight probes")
        signatures = {
            (
                tuple(probe["query"]["agent_cell"]),
                probe["query"]["doors"]["red"],
                probe["query"]["doors"]["blue"],
            )
            for probe in sample_probes
        }
        if len(signatures) != 8:
            raise ContractError("private probe counterfactual coverage differs")

    from .deterministic import solve_bundle

    oracle_correct = 0
    predicted_correct = 0
    observed_correct = 0
    for sample_id, row in tasks.items():
        gold = str(labels[sample_id]["gold_rule_id"])
        oracle = solve_bundle(row["evidence"]["oracle_query"])
        if oracle != gold:
            raise ContractError("oracle evidence is not uniquely correct")
        oracle_correct += 1
        predicted_correct += int(
            solve_bundle(row["evidence"]["predicted_query"]) == gold
        )
        observed_correct += int(
            solve_bundle(row["evidence"]["observed_support"]) == gold
        )
    return {
        "protocol_id": config["protocol_id"],
        "roots": len(root_rules),
        "tasks": len(tasks),
        "probes": len(probes),
        "class_counts": dict(sorted(class_counts.items())),
        "h2_roots": len(h2_roots),
        "thinking_off_roots": len(off_roots),
        "deterministic_reference": {
            "oracle_query_exact": oracle_correct / task_count,
            "observed_support_exact": observed_correct / task_count,
            "predicted_query_exact": predicted_correct / task_count,
        },
        "public_sha256": sha256_file(public_path),
        "scorer_commitment_sha256": sha256_bytes(
            canonical_json(
                {
                    "labels": sha256_file(labels_path),
                    "probes": sha256_file(probes_path),
                }
            ).encode("utf-8")
        ),
        "performance_gate": None,
    }
