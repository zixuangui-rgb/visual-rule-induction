from __future__ import annotations

import copy
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    canonical_json,
    deterministic_rng,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    write_json,
    write_jsonl,
)
from .config import (
    ACTIONS,
    CONFIRMATION_STRATA,
    FAMILIES,
    PROTOCOL_ID,
    RULE_IDS,
    SPLITS,
    load_config,
)

try:
    from visual_rule_baseline.core import (
        ALL_RULES,
        RULE_BY_ID,
        Action,
        Color,
        WorldSpec,
        WorldState,
        canonical_rule_completion,
        execute,
        spec_from_mapping,
    )
except ImportError as exc:  # pragma: no cover - repository installation issue
    raise RuntimeError(
        "install the repository-root visual_rule_baseline package before J6.3"
    ) from exc


ALIGN_PUBLIC_SCHEMA = "switchdoor-j63-public-alignment-pair-v1"
ALIGN_PRIVATE_SCHEMA = "switchdoor-j63-private-alignment-target-v1"
RULE_PUBLIC_SCHEMA = "switchdoor-j63-public-rule-history-v1"
RULE_PRIVATE_SCHEMA = "switchdoor-j63-private-rule-target-v1"
UPSTREAM_PUBLIC_SCHEMA = "switchdoor-j62-public-latent-history-v1"
UPSTREAM_PRIVATE_SCHEMA = "switchdoor-j62-private-rule-label-v1"
UPSTREAM_ROOT_SCHEMA = "switchdoor-j62-private-root-v1"


def _position_index(position: Any) -> int:
    return int(position.row) * 7 + int(position.col)


def _agent_on_switch(spec: WorldSpec, state: WorldState) -> str:
    color = spec.switch_at(state.agent)
    return "none" if color is None else color.value


def _door_states(state: WorldState) -> dict[str, str]:
    return {
        "red": "open" if state.red_door_open else "closed",
        "blue": "open" if state.blue_door_open else "closed",
    }


def _narrow_state(spec: WorldSpec, state: WorldState) -> dict[str, str]:
    return {
        "agent_on_switch": _agent_on_switch(spec, state),
        "red_door": "open" if state.red_door_open else "closed",
        "blue_door": "open" if state.blue_door_open else "closed",
    }


def _narrow_candidates() -> list[str]:
    return [
        canonical_json(
            {
                "agent_on_switch": switch,
                "red_door": red,
                "blue_door": blue,
            }
        )
        for switch in ("none", "red", "blue")
        for red in ("closed", "open")
        for blue in ("closed", "open")
    ]


NARROW_CANDIDATES = tuple(_narrow_candidates())


def _interior_walls(spec: WorldSpec) -> list[int]:
    return sorted(
        _position_index(position)
        for position in spec.walls
        if 0 < position.row < 6 and 0 < position.col < 6
    )


def _scene(spec: WorldSpec, state: WorldState) -> dict[str, Any]:
    return {
        "agent_position": _position_index(state.agent),
        "agent_on_switch": _agent_on_switch(spec, state),
        "red_switch_position": _position_index(spec.switch_map[Color.RED]),
        "blue_switch_position": _position_index(spec.switch_map[Color.BLUE]),
        "red_door": {
            "position": _position_index(spec.door_map[Color.RED]),
            "state": "open" if state.red_door_open else "closed",
        },
        "blue_door": {
            "position": _position_index(spec.door_map[Color.BLUE]),
            "state": "open" if state.blue_door_open else "closed",
        },
        "goal_position": _position_index(spec.goal),
        "interior_wall_positions": _interior_walls(spec),
    }


def _direction(source: Any, target: Any) -> str:
    vertical = (
        "north"
        if target.row < source.row
        else "south"
        if target.row > source.row
        else ""
    )
    horizontal = (
        "west" if target.col < source.col else "east" if target.col > source.col else ""
    )
    if vertical and horizontal:
        return f"{vertical}_{horizontal}"
    return vertical or horizontal or "overlap"


def _distance(source: Any, target: Any) -> int:
    return abs(int(source.row) - int(target.row)) + abs(
        int(source.col) - int(target.col)
    )


def _transition(before: WorldState, after: WorldState, action: str) -> dict[str, Any]:
    return {
        "action": action,
        "agent_moved": before.agent != after.agent,
        "agent_position_before": _position_index(before.agent),
        "agent_position_after": _position_index(after.agent),
        "red_door_change": (
            "none"
            if before.red_door_open == after.red_door_open
            else "opened"
            if after.red_door_open
            else "closed"
        ),
        "blue_door_change": (
            "none"
            if before.blue_door_open == after.blue_door_open
            else "opened"
            if after.blue_door_open
            else "closed"
        ),
    }


def _history_summary(states: Sequence[WorldState]) -> dict[str, Any]:
    return {
        "agent_move_steps": [
            index
            for index, (before, after) in enumerate(pairwise(states))
            if before.agent != after.agent
        ],
        "red_door_change_steps": [
            index
            for index, (before, after) in enumerate(pairwise(states))
            if before.red_door_open != after.red_door_open
        ],
        "blue_door_change_steps": [
            index
            for index, (before, after) in enumerate(pairwise(states))
            if before.blue_door_open != after.blue_door_open
        ],
        "final_agent_position": _position_index(states[-1].agent),
        "final_doors": _door_states(states[-1]),
    }


def _candidate_texts(
    gold: Any,
    alternatives: Sequence[Any],
    *,
    pair_id: str,
) -> list[str]:
    gold_text = canonical_json(gold)
    pool = {canonical_json(item) for item in alternatives}
    pool.add(gold_text)
    if len(pool) < 2:
        raise ContractError("a broad task needs at least two distinct candidates")
    values = sorted(pool)
    deterministic_rng(PROTOCOL_ID, pair_id, "candidate-order").shuffle(values)
    if gold_text not in values:
        raise AssertionError("gold candidate disappeared")
    return values


def _scene_candidates(scene: Mapping[str, Any], pair_id: str) -> list[str]:
    alternatives: list[dict[str, Any]] = [copy.deepcopy(dict(scene))]
    for field in ("red_door", "blue_door"):
        value = copy.deepcopy(dict(scene))
        value[field]["state"] = "closed" if value[field]["state"] == "open" else "open"
        alternatives.append(value)
    value = copy.deepcopy(dict(scene))
    value["red_switch_position"], value["blue_switch_position"] = (
        value["blue_switch_position"],
        value["red_switch_position"],
    )
    alternatives.append(value)
    return _candidate_texts(scene, alternatives, pair_id=pair_id)


def _transition_candidates(target: Mapping[str, Any], pair_id: str) -> list[str]:
    alternatives: list[dict[str, Any]] = [copy.deepcopy(dict(target))]
    moved = copy.deepcopy(dict(target))
    if moved["agent_moved"]:
        moved["agent_moved"] = False
        moved["agent_position_after"] = moved["agent_position_before"]
    else:
        moved["agent_moved"] = True
        moved["agent_position_after"] = (int(moved["agent_position_before"]) + 1) % 49
    alternatives.append(moved)
    for field in ("red_door_change", "blue_door_change"):
        value = copy.deepcopy(dict(target))
        value[field] = "opened" if value[field] == "none" else "none"
        alternatives.append(value)
    return _candidate_texts(target, alternatives, pair_id=pair_id)


def _summary_candidates(target: Mapping[str, Any], pair_id: str) -> list[str]:
    alternatives: list[dict[str, Any]] = [copy.deepcopy(dict(target))]
    for field in ("red_door_change_steps", "blue_door_change_steps"):
        value = copy.deepcopy(dict(target))
        value[field] = [] if value[field] else [0]
        alternatives.append(value)
    value = copy.deepcopy(dict(target))
    value["final_doors"]["red"] = (
        "closed" if value["final_doors"]["red"] == "open" else "open"
    )
    alternatives.append(value)
    return _candidate_texts(target, alternatives, pair_id=pair_id)


def _evidence(
    frame_ids: Sequence[str],
    actions: Sequence[str],
    frame_indices: Sequence[int],
    incoming_actions: Sequence[str],
) -> dict[str, Any]:
    if not frame_ids or len(actions) != len(frame_ids) - 1:
        raise ContractError("evidence must have exactly one fewer action than frames")
    if any(action not in ACTIONS for action in actions):
        raise ContractError("evidence contains an unsupported action")
    if len(frame_indices) != len(frame_ids) or len(incoming_actions) != len(frame_ids):
        raise ContractError("evidence time/action context must align with frames")
    return {
        "frame_ids": list(frame_ids),
        "actions": list(actions),
        "frame_indices": list(frame_indices),
        "incoming_actions": list(incoming_actions),
    }


def _row_pair(
    *,
    root_id: str,
    split: str,
    stratum: str,
    rule_id: str,
    ordinal: int,
    family: str,
    frame_ids: Sequence[str],
    actions: Sequence[str],
    frame_indices: Sequence[int],
    full_actions: Sequence[str],
    broad_question: str,
    broad_target: Any,
    broad_candidates: Sequence[str],
    spec: WorldSpec,
    final_state: WorldState,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pair_id = (
        "j63pair_"
        + sha256_json(
            {
                "root_id": root_id,
                "rule_id": rule_id,
                "family": family,
                "ordinal": ordinal,
            }
        )[:24]
    )
    narrow_target = canonical_json(_narrow_state(spec, final_state))
    public = {
        "schema_version": ALIGN_PUBLIC_SCHEMA,
        "pair_id": pair_id,
        "family": family,
        "evidence": _evidence(
            frame_ids,
            actions,
            frame_indices,
            tuple(
                "START" if index == 0 else full_actions[index - 1]
                for index in frame_indices
            ),
        ),
        "questions": {
            "narrow_continue": (
                "Report agent_on_switch, red_door, and blue_door for the final observation."
            ),
            "broad_alignment": broad_question,
        },
    }
    private = {
        "schema_version": ALIGN_PRIVATE_SCHEMA,
        "pair_id": pair_id,
        "root_id": root_id,
        "split": split,
        "stratum": stratum,
        "gold_rule_id": rule_id,
        "targets": {
            "narrow_continue": narrow_target,
            "broad_alignment": canonical_json(broad_target),
        },
        "candidates": {
            "narrow_continue": list(NARROW_CANDIDATES),
            "broad_alignment": list(broad_candidates),
        },
    }
    if private["targets"]["narrow_continue"] not in NARROW_CANDIDATES:
        raise AssertionError("narrow gold target is absent from candidates")
    if private["targets"]["broad_alignment"] not in broad_candidates:
        raise AssertionError("broad gold target is absent from candidates")
    return public, private


def _episode_pairs(
    *,
    root: Mapping[str, Any],
    rule_id: str,
    frame_ids: Sequence[str],
    states: Sequence[WorldState],
    actions: Sequence[str],
    spec: WorldSpec,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    root_id = str(root["root_id"])
    split = str(root["split"])
    stratum = str(root["stratum"])
    # A root shares the exact same task positions across C0-C3. Otherwise the
    # selected time index itself could become a rule-correlated shortcut.
    rng = deterministic_rng(PROTOCOL_ID, root_id, "example-selection")
    count = len(states)
    if count != len(frame_ids) or count != len(actions) + 1:
        raise ContractError("replayed state, frame, and action lengths differ")

    available = list(range(count))
    rng.shuffle(available)
    selected = (available * 6)[:6]
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []

    scene_index = selected[0]
    scene = _scene(spec, states[scene_index])
    pair_id_hint = f"{root_id}:{rule_id}:scene"
    rows.append(
        _row_pair(
            root_id=root_id,
            split=split,
            stratum=stratum,
            rule_id=rule_id,
            ordinal=0,
            family="scene_description",
            frame_ids=(frame_ids[scene_index],),
            actions=(),
            frame_indices=(scene_index,),
            full_actions=actions,
            broad_question="Describe every registered visible object and current state.",
            broad_target=scene,
            broad_candidates=_scene_candidates(scene, pair_id_hint),
            spec=spec,
            final_state=states[scene_index],
        )
    )

    atomic_specs = (
        (
            "What is the agent grid-cell index?",
            _position_index(states[selected[1]].agent),
            list(range(49)),
        ),
        (
            "Which colored switch is the agent standing on?",
            _agent_on_switch(spec, states[selected[2]]),
            ["none", "red", "blue"],
        ),
        (
            "What are the current red and blue door states?",
            _door_states(states[selected[3]]),
            [
                {"red": red, "blue": blue}
                for red in ("closed", "open")
                for blue in ("closed", "open")
            ],
        ),
    )
    for offset, (question, target, candidates) in enumerate(atomic_specs, 1):
        frame_index = selected[offset]
        rows.append(
            _row_pair(
                root_id=root_id,
                split=split,
                stratum=stratum,
                rule_id=rule_id,
                ordinal=offset,
                family="atomic_state",
                frame_ids=(frame_ids[frame_index],),
                actions=(),
                frame_indices=(frame_index,),
                full_actions=actions,
                broad_question=question,
                broad_target=target,
                broad_candidates=_candidate_texts(
                    target, candidates, pair_id=f"{root_id}:{rule_id}:atomic:{offset}"
                ),
                spec=spec,
                final_state=states[frame_index],
            )
        )

    spatial_specs = (
        (
            selected[4],
            "In which direction is the goal from the agent?",
            _direction(states[selected[4]].agent, spec.goal),
            [
                "north_west",
                "north",
                "north_east",
                "west",
                "overlap",
                "east",
                "south_west",
                "south",
                "south_east",
            ],
        ),
        (
            selected[5],
            "What is the Manhattan distance from the agent to the red switch?",
            _distance(states[selected[5]].agent, spec.switch_map[Color.RED]),
            list(range(13)),
        ),
    )
    for offset, (frame_index, question, target, candidates) in enumerate(
        spatial_specs, 4
    ):
        rows.append(
            _row_pair(
                root_id=root_id,
                split=split,
                stratum=stratum,
                rule_id=rule_id,
                ordinal=offset,
                family="spatial_relation",
                frame_ids=(frame_ids[frame_index],),
                actions=(),
                frame_indices=(frame_index,),
                full_actions=actions,
                broad_question=question,
                broad_target=target,
                broad_candidates=_candidate_texts(
                    target, candidates, pair_id=f"{root_id}:{rule_id}:spatial:{offset}"
                ),
                spec=spec,
                final_state=states[frame_index],
            )
        )

    action_values = tuple(Action(value) for value in actions)
    counterfactuals = [execute(spec, action_values, rule) for rule in ALL_RULES]
    common_changed = [
        index
        for index in range(len(actions))
        if all(trace[index] != trace[index + 1] for trace in counterfactuals)
    ]
    common_noops = [
        index
        for index in range(len(actions))
        if all(trace[index] == trace[index + 1] for trace in counterfactuals)
    ]
    if not common_changed or not common_noops:
        raise ContractError(
            "every root needs a rule-independent changed and no-op transition"
        )
    for offset, step_index in enumerate((common_changed[0], common_noops[0]), 6):
        target = _transition(
            states[step_index], states[step_index + 1], actions[step_index]
        )
        rows.append(
            _row_pair(
                root_id=root_id,
                split=split,
                stratum=stratum,
                rule_id=rule_id,
                ordinal=offset,
                family="transition",
                frame_ids=(frame_ids[step_index], frame_ids[step_index + 1]),
                actions=(actions[step_index],),
                frame_indices=(step_index, step_index + 1),
                full_actions=actions,
                broad_question="Describe exactly what changed across this action.",
                broad_target=target,
                broad_candidates=_transition_candidates(
                    target, f"{root_id}:{rule_id}:transition:{offset}"
                ),
                spec=spec,
                final_state=states[step_index + 1],
            )
        )

    summary = _history_summary(states)
    rows.append(
        _row_pair(
            root_id=root_id,
            split=split,
            stratum=stratum,
            rule_id=rule_id,
            ordinal=8,
            family="history_summary",
            frame_ids=frame_ids,
            actions=actions,
            frame_indices=tuple(range(len(frame_ids))),
            full_actions=actions,
            broad_question="Summarize the visible changes and final observable state.",
            broad_target=summary,
            broad_candidates=_summary_candidates(
                summary, f"{root_id}:{rule_id}:history"
            ),
            spec=spec,
            final_state=states[-1],
        )
    )
    if Counter(public["family"] for public, _ in rows) != Counter(
        {
            "scene_description": 1,
            "atomic_state": 3,
            "spatial_relation": 2,
            "transition": 2,
            "history_summary": 1,
        }
    ):
        raise AssertionError("episode family counts drifted")
    return rows


def _joined_upstream(
    upstream: Path, split: str
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    tasks = read_jsonl(upstream / "public" / f"{split}.jsonl")
    labels = read_jsonl(upstream / "private" / f"labels_{split}.jsonl")
    task_by_id = {str(row.get("sample_id")): row for row in tasks}
    label_by_id = {str(row.get("sample_id")): row for row in labels}
    if len(task_by_id) != len(tasks) or len(label_by_id) != len(labels):
        raise ContractError("upstream contains duplicate sample IDs")
    if set(task_by_id) != set(label_by_id):
        raise ContractError("upstream public/private sample join differs")
    result: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for sample_id in sorted(task_by_id):
        task, label = task_by_id[sample_id], label_by_id[sample_id]
        if task.get("schema_version") != UPSTREAM_PUBLIC_SCHEMA:
            raise ContractError("upstream public schema differs")
        if label.get("schema_version") != UPSTREAM_PRIVATE_SCHEMA:
            raise ContractError("upstream label schema differs")
        result.append((task, label))
    return result


def _verify_upstream(
    upstream: Path, config: Mapping[str, Any], *, formal: bool
) -> dict[str, Any]:
    for relative in config["upstream"]["required_files"]:
        if not (upstream / str(relative)).is_file():
            raise ContractError(f"upstream data file is missing: {relative}")
    receipt_path = upstream / "data_receipt.json"
    receipt = read_json(receipt_path) if receipt_path.is_file() else None
    if (
        receipt is not None
        and receipt.get("protocol_id") != config["upstream"]["data_protocol_id"]
    ):
        raise ContractError("upstream data protocol differs")
    if formal:
        audit = receipt.get("audit") if isinstance(receipt, Mapping) else None
        if (
            not isinstance(receipt, Mapping)
            or receipt.get("formal") is not True
            or not isinstance(audit, Mapping)
            or audit.get("public_private_join_pass") is not True
            or audit.get("root_orbit_png_isolation_pass") is not True
            or audit.get("symbolic_replay_and_task_state_pass") is not True
            or audit.get("performance_gate") is not None
        ):
            raise ContractError("formal J6.3 requires a valid formal upstream audit")
    files = {
        str(relative): sha256_file(upstream / str(relative))
        for relative in config["upstream"]["required_files"]
    }
    receipt_files = receipt.get("files") if isinstance(receipt, Mapping) else None
    if formal and not isinstance(receipt_files, Mapping):
        raise ContractError("formal upstream receipt lacks file identities")
    if isinstance(receipt_files, Mapping):
        for relative, digest in files.items():
            metadata = receipt_files.get(relative)
            if not isinstance(metadata, Mapping) or metadata.get("sha256") != digest:
                raise ContractError("upstream file differs from its formal receipt")
    return {
        "protocol_id": config["upstream"]["data_protocol_id"],
        "data_receipt_sha256": sha256_file(receipt_path)
        if receipt_path.is_file()
        else None,
        "required_file_sha256": files,
    }


def prepare_data(
    upstream_data: str | Path,
    output_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    roots_per_split: int | None = None,
) -> dict[str, Any]:
    cfg = load_config() if config is None else dict(config)
    upstream = Path(upstream_data)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise ContractError("output directory must be absent or empty")
    output.mkdir(parents=True, exist_ok=True)
    formal = roots_per_split is None
    upstream_identity = _verify_upstream(upstream, cfg, formal=formal)
    root_rows = read_jsonl(upstream / "private" / "roots.jsonl")
    root_by_id: dict[str, dict[str, Any]] = {}
    for row in root_rows:
        if row.get("schema_version") != UPSTREAM_ROOT_SCHEMA:
            raise ContractError("upstream private root schema differs")
        root_id = str(row.get("root_id"))
        if not root_id or root_id in root_by_id:
            raise ContractError("upstream root ID is empty or duplicated")
        root_by_id[root_id] = row

    selected_roots: dict[str, set[str]] = {}
    for split in SPLITS:
        available = sorted(
            root_id for root_id, row in root_by_id.items() if row.get("split") == split
        )
        expected = int(cfg["data"]["root_counts"][split])
        if roots_per_split is None:
            if len(available) != expected:
                raise ContractError(
                    f"upstream {split} roots differ: {len(available)} != {expected}"
                )
            selected_roots[split] = set(available)
        else:
            if roots_per_split <= 0 or len(available) < roots_per_split:
                raise ContractError("invalid roots_per_split smoke request")
            selected_roots[split] = set(available[:roots_per_split])

    file_rows: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        align_public: list[dict[str, Any]] = []
        align_private: list[dict[str, Any]] = []
        rule_public: list[dict[str, Any]] = []
        rule_private: list[dict[str, Any]] = []
        for task, label in _joined_upstream(upstream, split):
            root_id = str(label.get("root_id"))
            if root_id not in selected_roots[split]:
                continue
            root = root_by_id[root_id]
            rule_id = str(label.get("gold_rule_id"))
            if rule_id not in RULE_IDS:
                raise ContractError("upstream rule ID differs")
            history = task.get("history")
            if not isinstance(history, Mapping):
                raise ContractError("upstream task lacks a history")
            frame_ids = tuple(str(value) for value in history.get("frame_ids", ()))
            actions = tuple(str(value) for value in history.get("actions", ()))
            sequences = root.get("frame_sequences")
            if (
                not isinstance(sequences, Mapping)
                or sequences.get(rule_id) != list(frame_ids)
                or label.get("frame_ids") != list(frame_ids)
                or root.get("actions") != list(actions)
            ):
                raise ContractError("upstream root/task/label history binding differs")
            spec = spec_from_mapping(root["world_spec"])
            action_values = tuple(Action(action) for action in actions)
            states = execute(spec, action_values, RULE_BY_ID[rule_id])
            pairs = _episode_pairs(
                root=root,
                rule_id=rule_id,
                frame_ids=frame_ids,
                states=states,
                actions=actions,
                spec=spec,
            )
            align_public.extend(public for public, _ in pairs)
            align_private.extend(private for _, private in pairs)
            rule_public.append(
                {
                    "schema_version": RULE_PUBLIC_SCHEMA,
                    "sample_id": task["sample_id"],
                    "history": {"frame_ids": list(frame_ids), "actions": list(actions)},
                }
            )
            rule_private.append(
                {
                    "schema_version": RULE_PRIVATE_SCHEMA,
                    "sample_id": task["sample_id"],
                    "root_id": root_id,
                    "split": split,
                    "stratum": label["stratum"],
                    "gold_rule_id": rule_id,
                    "target_text": canonical_rule_completion(RULE_BY_ID[rule_id]),
                }
            )
        file_rows[f"public/alignment_{split}.jsonl"] = sorted(
            align_public, key=lambda row: row["pair_id"]
        )
        file_rows[f"private/alignment_targets_{split}.jsonl"] = sorted(
            align_private, key=lambda row: row["pair_id"]
        )
        file_rows[f"public/rule_{split}.jsonl"] = sorted(
            rule_public, key=lambda row: row["sample_id"]
        )
        file_rows[f"private/rule_targets_{split}.jsonl"] = sorted(
            rule_private, key=lambda row: row["sample_id"]
        )
    for relative, rows in file_rows.items():
        write_jsonl(output / relative, rows)

    audit = audit_data(output, cfg, formal=formal)
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "formal": formal,
        "scientific_config_sha256": sha256_json(cfg),
        "upstream": upstream_identity,
        "files": {
            relative: {"rows": len(rows), "sha256": sha256_file(output / relative)}
            for relative, rows in sorted(file_rows.items())
        },
        "audit": audit,
        "performance_gate": None,
    }
    write_json(output / "data_receipt.json", receipt)
    return receipt


def audit_data(
    data_dir: str | Path,
    config: Mapping[str, Any] | None = None,
    *,
    formal: bool | None = None,
) -> dict[str, Any]:
    cfg = load_config() if config is None else dict(config)
    root = Path(data_dir)
    if formal is None:
        receipt = (
            read_json(root / "data_receipt.json")
            if (root / "data_receipt.json").is_file()
            else {}
        )
        formal = bool(receipt.get("formal", False))
    split_roots: dict[str, set[str]] = {}
    split_frames: dict[str, set[str]] = {}
    counts: dict[str, Any] = {}
    for split in SPLITS:
        public = read_jsonl(root / "public" / f"alignment_{split}.jsonl")
        private = read_jsonl(root / "private" / f"alignment_targets_{split}.jsonl")
        public_by_id = {str(row.get("pair_id")): row for row in public}
        private_by_id = {str(row.get("pair_id")): row for row in private}
        if (
            len(public_by_id) != len(public)
            or len(private_by_id) != len(private)
            or set(public_by_id) != set(private_by_id)
        ):
            raise ContractError(f"{split} alignment public/private join differs")
        roots: set[str] = set()
        frames: set[str] = set()
        per_root_rule: dict[str, set[str]] = defaultdict(set)
        per_root_stratum: dict[str, set[str]] = defaultdict(set)
        per_episode_family: Counter[tuple[str, str, str]] = Counter()
        evidence_schedule: dict[tuple[str, str, str], list[tuple[Any, ...]]] = (
            defaultdict(list)
        )
        family_counts: Counter[str] = Counter()
        for pair_id in sorted(public_by_id):
            task, target = public_by_id[pair_id], private_by_id[pair_id]
            if task.get("schema_version") != ALIGN_PUBLIC_SCHEMA:
                raise ContractError("alignment public schema differs")
            if target.get("schema_version") != ALIGN_PRIVATE_SCHEMA:
                raise ContractError("alignment private schema differs")
            family = str(task.get("family"))
            if family not in FAMILIES:
                raise ContractError("alignment family differs")
            evidence = task.get("evidence")
            questions = task.get("questions")
            if not isinstance(evidence, Mapping) or not isinstance(questions, Mapping):
                raise ContractError("alignment task structure differs")
            frame_ids = evidence.get("frame_ids")
            actions = evidence.get("actions")
            frame_indices = evidence.get("frame_indices")
            incoming_actions = evidence.get("incoming_actions")
            if (
                not isinstance(frame_ids, list)
                or not frame_ids
                or not isinstance(actions, list)
                or len(actions) != len(frame_ids) - 1
                or not isinstance(frame_indices, list)
                or len(frame_indices) != len(frame_ids)
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not 0 <= value < 11
                    for value in frame_indices
                )
                or not isinstance(incoming_actions, list)
                or len(incoming_actions) != len(frame_ids)
                or any(action not in ACTIONS for action in actions)
                or any(action not in ("START", *ACTIONS) for action in incoming_actions)
                or set(questions) != {"narrow_continue", "broad_alignment"}
            ):
                raise ContractError("alignment visible evidence differs")
            targets = target.get("targets")
            candidates = target.get("candidates")
            if not isinstance(targets, Mapping) or not isinstance(candidates, Mapping):
                raise ContractError("alignment targets/candidates differ")
            for arm in ("narrow_continue", "broad_alignment"):
                values = candidates.get(arm)
                if (
                    not isinstance(targets.get(arm), str)
                    or not isinstance(values, list)
                    or len(values) < 2
                    or len(set(values)) != len(values)
                    or targets[arm] not in values
                ):
                    raise ContractError(
                        "gold alignment target/candidate contract differs"
                    )
            root_id = str(target.get("root_id"))
            rule_id = str(target.get("gold_rule_id"))
            if target.get("split") != split or rule_id not in RULE_IDS or not root_id:
                raise ContractError("private alignment identity differs")
            roots.add(root_id)
            per_root_stratum[root_id].add(str(target.get("stratum")))
            frames.update(str(value) for value in frame_ids)
            per_root_rule[root_id].add(rule_id)
            per_episode_family[(root_id, rule_id, family)] += 1
            evidence_schedule[(root_id, rule_id, family)].append(
                (
                    tuple(frame_indices),
                    tuple(actions),
                    tuple(incoming_actions),
                    str(questions["broad_alignment"]),
                )
            )
            family_counts[family] += 1
        if any(values != set(RULE_IDS) for values in per_root_rule.values()):
            raise ContractError("a root lacks the complete C0-C3 quartet")
        if any(len(values) != 1 for values in per_root_stratum.values()):
            raise ContractError("a root crosses confirmation strata")
        expected_family = cfg["data"]["alignment_examples_per_episode"]
        for root_id in roots:
            for rule_id in RULE_IDS:
                for family in FAMILIES:
                    if per_episode_family[(root_id, rule_id, family)] != int(
                        expected_family[family]
                    ):
                        raise ContractError(
                            "per-episode alignment family counts differ"
                        )
            for family in FAMILIES:
                schedules = {
                    tuple(sorted(evidence_schedule[(root_id, rule_id, family)]))
                    for rule_id in RULE_IDS
                }
                if len(schedules) != 1:
                    raise ContractError(
                        "alignment evidence schedule differs across C0-C3"
                    )
        rule_public = read_jsonl(root / "public" / f"rule_{split}.jsonl")
        rule_private = read_jsonl(root / "private" / f"rule_targets_{split}.jsonl")
        if len(rule_public) != len(roots) * 4 or len(rule_private) != len(rule_public):
            raise ContractError("rule SFT panel count differs")
        rule_by_id_public = {str(row.get("sample_id")): row for row in rule_public}
        rule_by_id_private = {str(row.get("sample_id")): row for row in rule_private}
        rule_ids_public = set(rule_by_id_public)
        rule_ids_private = set(rule_by_id_private)
        if (
            len(rule_ids_public) != len(rule_public)
            or len(rule_ids_private) != len(rule_private)
            or rule_ids_public != rule_ids_private
        ):
            raise ContractError("rule SFT public/private join differs")
        rule_quartets: dict[str, set[str]] = defaultdict(set)
        for sample_id in sorted(rule_ids_public):
            task = rule_by_id_public[sample_id]
            target = rule_by_id_private[sample_id]
            root_id = str(target.get("root_id"))
            rule_id = str(target.get("gold_rule_id"))
            expected_stratum = next(iter(per_root_stratum[root_id]), None)
            if (
                task.get("schema_version") != RULE_PUBLIC_SCHEMA
                or target.get("schema_version") != RULE_PRIVATE_SCHEMA
                or root_id not in roots
                or rule_id not in RULE_IDS
                or target.get("split") != split
                or target.get("stratum") != expected_stratum
                or target.get("target_text")
                != canonical_rule_completion(RULE_BY_ID[rule_id])
            ):
                raise ContractError("rule SFT row identity or target differs")
            history = task.get("history")
            if (
                not isinstance(history, Mapping)
                or not isinstance(history.get("frame_ids"), list)
                or not history["frame_ids"]
                or not isinstance(history.get("actions"), list)
                or len(history["actions"]) != len(history["frame_ids"]) - 1
            ):
                raise ContractError("rule SFT public history differs")
            rule_quartets[root_id].add(rule_id)
        if any(values != set(RULE_IDS) for values in rule_quartets.values()):
            raise ContractError("rule SFT root lacks the C0-C3 quartet")
        stratum_counts = Counter(
            next(iter(per_root_stratum[root_id])) for root_id in roots
        )
        if (
            split == "confirmation"
            and formal
            and dict(stratum_counts)
            != {
                name: int(cfg["data"]["confirmation_strata"][name])
                for name in CONFIRMATION_STRATA
            }
        ):
            raise ContractError("confirmation stratum root counts differ")
        split_roots[split], split_frames[split] = roots, frames
        counts[split] = {
            "roots": len(roots),
            "alignment_pairs": len(public),
            "rule_histories": len(rule_public),
            "family_counts": dict(sorted(family_counts.items())),
            "stratum_root_counts": dict(sorted(stratum_counts.items())),
        }
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            if split_roots[left] & split_roots[right]:
                raise ContractError("root crosses data splits")
            if split_frames[left] & split_frames[right]:
                raise ContractError("rendered frame identity crosses data splits")
    if formal:
        for split in SPLITS:
            expected_roots = int(cfg["data"]["root_counts"][split])
            if counts[split]["roots"] != expected_roots:
                raise ContractError("formal root count differs")
    return {
        "formal": bool(formal),
        "counts": counts,
        "public_private_join_pass": True,
        "root_and_frame_split_isolation_pass": True,
        "paired_visible_evidence_pass": True,
        "gold_candidate_coverage_pass": True,
        "performance_gate": None,
    }


def verify_data_receipt(
    data_dir: str | Path, config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    cfg = load_config() if config is None else dict(config)
    root = Path(data_dir)
    receipt = read_json(root / "data_receipt.json")
    if (
        receipt.get("protocol_id") != PROTOCOL_ID
        or receipt.get("scientific_config_sha256") != sha256_json(cfg)
        or receipt.get("performance_gate") is not None
    ):
        raise ContractError("data receipt identity differs")
    files = receipt.get("files")
    if not isinstance(files, Mapping):
        raise ContractError("data receipt lacks file identities")
    for relative, metadata in files.items():
        if not isinstance(metadata, Mapping):
            raise ContractError("data receipt file metadata differs")
        path = root / str(relative)
        rows = read_jsonl(path)
        if metadata.get("rows") != len(rows) or metadata.get("sha256") != sha256_file(
            path
        ):
            raise ContractError("data artifact differs from receipt")
    audit_data(root, cfg, formal=bool(receipt.get("formal")))
    return receipt
