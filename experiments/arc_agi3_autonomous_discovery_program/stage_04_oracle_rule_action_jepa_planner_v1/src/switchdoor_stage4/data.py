"""Build the fixed paired causal cube and materialize content-addressed frames."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    MOVE_DELTAS,
    Action,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    step,
)
from switchdoor_three_level.render import render_png

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, bytes_sha256, canonical_json_bytes, canonical_sha256
from .topology import (
    LevelRoot,
    find_unique_rule_forks,
    materialize_spec,
    optimal_first_actions,
    qualified_off_switch_position,
    qualified_red_door_approach,
    registry,
    robust_remaining_distance,
    shortest_distance,
    transform_action,
    transform_state,
)


@dataclass(frozen=True, slots=True)
class Context:
    context_id: str
    state: WorldState
    actions: tuple[Action, ...]
    role: str
    decision: bool


@dataclass(frozen=True, slots=True)
class CausalTransition:
    record: dict[str, Any]
    current_png: bytes
    next_png: bytes


def data_paths(artifact_root: str | Path) -> dict[str, Path]:
    root = Path(artifact_root)
    return {
        "root": root,
        "roots": root / "roots",
        "transitions": root / "transitions",
        "frames": root / "frames",
        "latents": root / "latents",
        "checkpoints": root / "checkpoints",
        "results": root / "results",
        "audits": root / "audits",
    }


def _state(agent: tuple[int, int], *, red_open: bool = False, blue_open: bool = False) -> WorldState:
    return WorldState(agent=agent, red_door_open=red_open, blue_door_open=blue_open)


def _contexts(root: LevelRoot) -> tuple[Context, ...]:
    spec = root.canonical_spec
    decision_switches = set(root.fork_switches)
    contexts = [
        Context(
            "red_switch_closed",
            _state(spec.red_switch),
            ACTIONS,
            "core",
            "red" in decision_switches,
        ),
        Context(
            "blue_switch_closed",
            _state(spec.blue_switch),
            ACTIONS,
            "core",
            "blue" in decision_switches,
        ),
        Context(
            "off_switch_closed",
            _state(qualified_off_switch_position(spec)),
            (Action.INTERACT,),
            "off_switch_neutral",
            False,
        ),
        Context(
            "red_switch_both_open",
            _state(spec.red_switch, red_open=True, blue_open=True),
            (Action.INTERACT,),
            "already_open_neutral",
            False,
        ),
        Context(
            "blue_switch_both_open",
            _state(spec.blue_switch, red_open=True, blue_open=True),
            (Action.INTERACT,),
            "already_open_neutral",
            False,
        ),
    ]
    approach, action = qualified_red_door_approach(spec)
    contexts.extend(
        (
            Context(
                "red_door_closed_approach",
                approach,
                (action,),
                "door_state",
                False,
            ),
            Context(
                "red_door_open_approach",
                _state(approach.agent, red_open=True),
                (action,),
                "door_state",
                False,
            ),
        )
    )
    return tuple(contexts)


def _transition_kind(spec: WorldSpec, state: WorldState, action: Action, candidate: WorldState) -> str:
    if action is Action.INTERACT:
        if candidate != state:
            return "rule_sensitive_interact"
        if spec.switch_at(state.agent) is None:
            return "off_switch_neutral_interact"
        return "already_open_neutral_interact"
    delta = MOVE_DELTAS[action]
    destination = (state.agent[0] + delta[0], state.agent[1] + delta[1])
    if candidate == state:
        door = spec.door_at(destination) if spec.in_bounds(destination) else None
        return "closed_door_block" if door is not None and not state.door_open(door) else "wall_block"
    return "open_door_pass" if spec.door_at(candidate.agent) is not None else "floor_pass"


def _opened_door(state: WorldState, candidate: WorldState) -> str | None:
    if not state.red_door_open and candidate.red_door_open:
        return "red"
    if not state.blue_door_open and candidate.blue_door_open:
        return "blue"
    return None


def _record_id(record: dict[str, Any]) -> str:
    identity_fields = {
        key: record[key]
        for key in (
            "root_id",
            "visual_twin",
            "context_id",
            "mapping",
            "action",
        )
    }
    return f"row_{canonical_sha256(identity_fields)[:24]}"


def root_record(root: LevelRoot) -> dict[str, Any]:
    """Canonical serialized root entry used by generation and independent digest audit."""

    materialized = []
    for visual_twin in (0, 1):
        transform, spec = materialize_spec(root, visual_twin)
        materialized.append(
            {
                "visual_twin": visual_twin,
                "transform": transform,
                "world_spec": spec.to_dict(),
            }
        )
    return {
        "root_id": root.root_id,
        "split": root.split,
        "level_id": root.level_id,
        "canonical_rows": list(root.canonical_rows),
        "fork_switches": list(root.fork_switches),
        "materialized": materialized,
    }


def transition_semantic_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"current_frame_id", "next_frame_id"}
    }


def transition_semantic_sha256(rows: list[dict[str, Any]]) -> str:
    """Hash scientific row meaning while permitting equivalent PNG compression."""

    digest_rows = [transition_semantic_record(row) for row in rows]
    return bytes_sha256(b"\n".join(canonical_json_bytes(row) for row in digest_rows) + b"\n")


def _audit_frame_rgb_bindings(rows: list[dict[str, Any]], frames: Path) -> int:
    expected: dict[str, str] = {}
    for row in rows:
        for frame_key, rgb_key in (
            ("current_frame_id", "current_rgb_sha256"),
            ("next_frame_id", "next_rgb_sha256"),
        ):
            frame_id = str(row[frame_key])
            rgb_id = str(row[rgb_key])
            prior = expected.setdefault(frame_id, rgb_id)
            if prior != rgb_id:
                raise ContractError("one content-addressed frame has conflicting RGB identities")
    resolution = int(load_config()["environment"]["render_resolution"])
    for frame_id, rgb_id in expected.items():
        path = frames / f"{frame_id}.png"
        try:
            payload = path.read_bytes()
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                if rgb.size != (resolution, resolution):
                    raise ContractError("rendered frame resolution changed")
                raw = rgb.tobytes()
        except OSError as exc:
            raise ContractError("content-addressed PNG frame is missing or unreadable") from exc
        if bytes_sha256(payload) != frame_id or bytes_sha256(raw) != rgb_id:
            raise ContractError("PNG bytes or decoded RGB differ from the manifest binding")
    return len(expected)


def build_causal_cube(root: LevelRoot) -> tuple[CausalTransition, ...]:
    environment = load_environment_config()
    render_config = environment["render"]
    canonical_spec = root.canonical_spec
    canonical_forks = find_unique_rule_forks(canonical_spec)
    rows: list[CausalTransition] = []

    for visual_twin in (0, 1):
        transform, spec = materialize_spec(root, visual_twin)
        for context in _contexts(root):
            state = transform_state(context.state, canonical_spec.grid_size, transform)
            current_rgb, current_png = render_png(spec, state, render_config)
            for mapping in SwitchMapping:
                rule = Rule(mapping)
                gold_action: Action | None = None
                if context.decision:
                    switch_label = "red" if context.context_id.startswith("red_switch") else "blue"
                    if switch_label not in canonical_forks:
                        raise ContractError("decision context lacks a canonical gold action")
                    gold_action = transform_action(
                        canonical_forks[switch_label][mapping], canonical_spec.grid_size, transform
                    )
                    observed = optimal_first_actions(spec, state, rule)
                    if observed != frozenset({gold_action}):
                        raise ContractError("D4 decision state changed its unique gold action")
                for canonical_action in context.actions:
                    action = transform_action(canonical_action, canonical_spec.grid_size, transform)
                    candidate = step(spec, state, action, rule)
                    canonical_candidate = step(
                        canonical_spec,
                        context.state,
                        canonical_action,
                        rule,
                    )
                    if candidate != transform_state(
                        canonical_candidate, canonical_spec.grid_size, transform
                    ):
                        raise ContractError("D4 transform is not equivariant with exact physics")
                    next_rgb, next_png = render_png(spec, candidate, render_config)
                    distance = shortest_distance(spec, candidate, rule)
                    robust_distance = robust_remaining_distance(spec, candidate)
                    if distance is None or robust_distance is None:
                        raise ContractError("causal-cube successor is not goal-reachable")
                    informative = (
                        context.role == "core" and canonical_action is Action.INTERACT
                    )
                    record: dict[str, Any] = {
                        "root_id": root.root_id,
                        "split": root.split,
                        "level_id": root.level_id,
                        "visual_twin": visual_twin,
                        "transform": transform,
                        "context_id": context.context_id,
                        "pair_id": f"{root.root_id}:{visual_twin}:{context.context_id}:{canonical_action.value}",
                        "role": context.role,
                        "informative_rule_twin": informative,
                        "decision": context.decision,
                        "mapping": mapping.value,
                        "typed_rule": {
                            "switch_mapping": mapping.value,
                            "door_response": "open_only",
                        },
                        "action": action.value,
                        "action_index": ACTIONS.index(action),
                        "canonical_action": canonical_action.value,
                        "transition_kind": _transition_kind(spec, state, action, candidate),
                        "current_frame_id": bytes_sha256(current_png),
                        "next_frame_id": bytes_sha256(next_png),
                        "current_rgb_sha256": bytes_sha256(current_rgb),
                        "next_rgb_sha256": bytes_sha256(next_rgb),
                        "current_state": state.to_dict(),
                        "next_state": candidate.to_dict(),
                        "opened_door": _opened_door(state, candidate),
                        "remaining_distance": distance,
                        "robust_remaining_distance": robust_distance,
                        "gold_action": None if gold_action is None else gold_action.value,
                    }
                    record["row_id"] = _record_id(record)
                    rows.append(CausalTransition(record, current_png, next_png))
    audit_causal_cube(root, rows)
    return tuple(rows)


def audit_causal_cube(root: LevelRoot, rows: list[CausalTransition] | tuple[CausalTransition, ...]) -> None:
    if len(rows) != 60:
        raise ContractError(f"causal cube must contain 60 rows, got {len(rows)}")
    records = [row.record for row in rows]
    if len({record["row_id"] for record in records}) != len(records):
        raise ContractError("causal cube contains duplicate row identities")
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        pairs[str(record["pair_id"])].append(record)
    for pair_id, pair in pairs.items():
        if {row["mapping"] for row in pair} != {"same_color", "cross_color"} or len(pair) != 2:
            raise ContractError(f"rule pair is incomplete: {pair_id}")
        same, cross = sorted(pair, key=lambda row: row["mapping"], reverse=True)
        for key in (
            "root_id",
            "visual_twin",
            "context_id",
            "action",
            "current_frame_id",
            "current_rgb_sha256",
            "current_state",
        ):
            if same[key] != cross[key]:
                raise ContractError(f"rule twins differ in {key}: {pair_id}")
        if bool(same["informative_rule_twin"]):
            if same["next_state"] == cross["next_state"] or same["opened_door"] == cross["opened_door"]:
                raise ContractError(f"informative rule twin did not flip its successor: {pair_id}")
        elif same["next_frame_id"] != cross["next_frame_id"]:
            raise ContractError(f"neutral rule twin changed its successor: {pair_id}")

    decision = [row for row in records if row["decision"]]
    expected_decision = 20 * len(root.fork_switches)
    if len(decision) != expected_decision:
        raise ContractError("decision-row denominator changed")
    if decision:
        cells: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in decision:
            cells[
                (
                    int(row["visual_twin"]),
                    str(row["mapping"]),
                    str(row["context_id"]),
                )
            ].append(row)
        if len(cells) != 4 * len(root.fork_switches) or any(
            {row["action"] for row in cell} != {action.value for action in ACTIONS}
            for cell in cells.values()
        ):
            raise ContractError("each decision cell must contain all five registered actions")
        if any(len({row["gold_action"] for row in cell}) != 1 for cell in cells.values()):
            raise ContractError("a decision cell has an inconsistent gold action")


def audit_record_contract(record: dict[str, Any]) -> None:
    mapping = str(record.get("mapping"))
    typed_rule = record.get("typed_rule")
    if typed_rule != {"switch_mapping": mapping, "door_response": "open_only"}:
        raise ContractError("transition typed_rule does not match its mapping")
    try:
        action_index = int(record["action_index"])
        action = ACTIONS[action_index]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ContractError("transition action_index is invalid") from exc
    if action.value != record.get("action"):
        raise ContractError("transition action does not match action_index")
    if mapping not in {item.value for item in SwitchMapping}:
        raise ContractError("transition mapping is invalid")
    for key in ("current_frame_id", "next_frame_id", "current_rgb_sha256", "next_rgb_sha256"):
        value = record.get(key)
        if not isinstance(value, str) or len(value) != 64:
            raise ContractError(f"transition {key} is invalid")
    if isinstance(record.get("robust_remaining_distance"), bool) or not isinstance(
        record.get("robust_remaining_distance"), int
    ):
        raise ContractError("transition robust potential target is invalid")


def model_row(record: dict[str, Any], arm_id: str) -> dict[str, Any]:
    """Return the complete and exclusive predictor-facing row payload."""

    audit_record_contract(record)
    mapping = str(record["mapping"])
    rule_id = 2 if arm_id == "rule_blind_jepa" else {"same_color": 0, "cross_color": 1}.get(mapping)
    if rule_id is None or arm_id not in {"oracle_rule_jepa", "rule_blind_jepa"}:
        raise ContractError("cannot compile model row for unknown arm or mapping")
    return {
        "current_frame_id": str(record["current_frame_id"]),
        "candidate_action": int(record["action_index"]),
        "typed_rule_condition": int(rule_id),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = b"\n".join(canonical_json_bytes(row) for row in rows) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key in evaluation artifact: {key}")
        result[key] = value
    return result


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    try:
        values = [
            json.loads(line, object_pairs_hook=_reject_duplicate_keys)
            for line in source.read_text(encoding="utf-8").splitlines()
            if line
        ]
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSONL: {source}") from exc
    if any(not isinstance(value, dict) for value in values):
        raise ContractError(f"JSONL rows must be objects: {source}")
    return values


def prepare_split(split: str, artifact_root: str | Path, *, confirmation_receipt: str | Path | None = None) -> dict[str, Any]:
    config = load_config()
    if split == "confirmation":
        if confirmation_receipt is None:
            raise ContractError("confirmation generation requires a frozen execution receipt")
        from .freeze import validate_freeze_receipt

        validate_freeze_receipt(
            confirmation_receipt,
            artifact_root=artifact_root,
            require_checkpoints=True,
        )
    roots = registry(split)
    paths = data_paths(artifact_root)
    root_path = paths["roots"] / f"{split}.jsonl"
    transition_path = paths["transitions"] / f"{split}.jsonl"
    if root_path.exists() or transition_path.exists():
        raise ContractError(f"refusing to overwrite an existing {split} dataset")
    root_records: list[dict[str, Any]] = []
    transition_records: list[dict[str, Any]] = []
    frame_ids: set[str] = set()
    rgb_ids: set[str] = set()
    paths["frames"].mkdir(parents=True, exist_ok=True)
    for root in roots:
        root_records.append(root_record(root))
        for transition in build_causal_cube(root):
            transition_records.append(transition.record)
            rgb_ids.update(
                (transition.record["current_rgb_sha256"], transition.record["next_rgb_sha256"])
            )
            for identity, payload in (
                (transition.record["current_frame_id"], transition.current_png),
                (transition.record["next_frame_id"], transition.next_png),
            ):
                if bytes_sha256(payload) != identity:
                    raise ContractError("frame content differs from its identity")
                frame_ids.add(identity)
                destination = paths["frames"] / f"{identity}.png"
                if destination.exists() and bytes_sha256(destination.read_bytes()) != identity:
                    raise ContractError("existing content-addressed frame is corrupt")
                if not destination.exists():
                    destination.write_bytes(payload)
    expected_rows = int(config["fixed_denominator"]["transition_rows"][split])
    if len(transition_records) != expected_rows:
        raise ContractError(f"{split} transition denominator changed")

    for other in (name for name in config["population"]["split_order"] if name != split):
        other_path = paths["transitions"] / f"{other}.jsonl"
        if not other_path.exists():
            continue
        other_rows = read_jsonl(other_path)
        other_roots = {str(row["root_id"]) for row in other_rows}
        if other_roots & {root.root_id for root in roots}:
            raise ContractError(f"canonical root overlaps {split} and {other}")
        other_rgb = {
            str(row[key])
            for row in other_rows
            for key in ("current_rgb_sha256", "next_rgb_sha256")
        }
        if rgb_ids & other_rgb:
            raise ContractError(f"exact RGB overlaps {split} and {other}")
    _write_jsonl(root_path, root_records)
    _write_jsonl(transition_path, transition_records)
    registered = config["population"]["registered_manifest_sha256"][split]
    root_manifest_sha256 = bytes_sha256(root_path.read_bytes())
    transition_manifest_sha256 = bytes_sha256(transition_path.read_bytes())
    transition_semantic = transition_semantic_sha256(transition_records)
    if (
        root_manifest_sha256 != registered["root"]
        or transition_semantic != registered["transition_semantic"]
    ):
        raise ContractError(f"{split} exact manifest differs from its preregistered identity")
    receipt = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "environment_protocol_id": config["environment"]["protocol_id"],
        "environment_config_sha256": canonical_sha256(load_environment_config()),
        "renderer_contract_sha256": canonical_sha256(load_environment_config()["render"]),
        "encoder_preprocess_contract_sha256": canonical_sha256(
            {
                key: config["encoder"][key]
                for key in (
                    "preprocess",
                    "model_input_size",
                    "native_patch_grid",
                    "pool_grid",
                    "pooling",
                    "output_shape",
                )
            }
        ),
        "split": split,
        "roots": len(root_records),
        "transition_rows": len(transition_records),
        "unique_frames": len(frame_ids),
        "root_manifest_sha256": root_manifest_sha256,
        "transition_manifest_sha256": transition_manifest_sha256,
        "transition_semantic_sha256": transition_semantic,
    }
    audit_path = paths["audits"] / f"dataset_{split}.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


def require_dataset_receipt(split: str, artifact_root: str | Path) -> dict[str, Any]:
    paths = data_paths(artifact_root)
    receipt_path = paths["audits"] / f"dataset_{split}.json"
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"missing dataset receipt for {split}") from exc
    config = load_config()
    expected_renderer = canonical_sha256(load_environment_config()["render"])
    expected_preprocess = canonical_sha256(
        {
            key: config["encoder"][key]
            for key in (
                "preprocess",
                "model_input_size",
                "native_patch_grid",
                "pool_grid",
                "pooling",
                "output_shape",
            )
        }
    )
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("environment_protocol_id") != config["environment"]["protocol_id"]
        or receipt.get("environment_config_sha256")
        != config["environment"]["config_sha256"]
        or receipt.get("renderer_contract_sha256") != expected_renderer
        or receipt.get("encoder_preprocess_contract_sha256") != expected_preprocess
        or receipt.get("split") != split
        or receipt.get("roots") != int(config["population"]["root_counts"][split])
        or receipt.get("transition_rows")
        != int(config["fixed_denominator"]["transition_rows"][split])
    ):
        raise ContractError(f"{split} dataset receipt binding changed")
    root_path = paths["roots"] / f"{split}.jsonl"
    transition_path = paths["transitions"] / f"{split}.jsonl"
    registered = config["population"]["registered_manifest_sha256"][split]
    rows = read_jsonl(transition_path)
    for row in rows:
        audit_record_contract(row)
    if (
        receipt.get("root_manifest_sha256") != registered["root"]
        or receipt.get("transition_semantic_sha256") != registered["transition_semantic"]
        or bytes_sha256(root_path.read_bytes()) != registered["root"]
        or bytes_sha256(transition_path.read_bytes())
        != receipt.get("transition_manifest_sha256")
        or transition_semantic_sha256(rows) != registered["transition_semantic"]
    ):
        raise ContractError(f"{split} manifest differs from its preregistered identity")
    if len(rows) != int(config["fixed_denominator"]["transition_rows"][split]):
        raise ContractError(f"{split} row denominator changed")
    if _audit_frame_rgb_bindings(rows, paths["frames"]) != receipt.get("unique_frames"):
        raise ContractError(f"{split} unique-frame denominator changed")
    return receipt


__all__ = [
    "CausalTransition",
    "Context",
    "audit_causal_cube",
    "audit_record_contract",
    "build_causal_cube",
    "data_paths",
    "model_row",
    "prepare_split",
    "read_jsonl",
    "require_dataset_receipt",
    "root_record",
    "transition_semantic_record",
    "transition_semantic_sha256",
]
