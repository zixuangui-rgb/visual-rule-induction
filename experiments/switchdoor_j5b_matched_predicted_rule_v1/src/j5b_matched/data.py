from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence

from visual_rule_baseline.core import (
    ALL_RULES,
    RULE_BY_ID,
    Action,
    Color,
    DoorResponse,
    Position,
    RuleConfig,
    WorldSpec,
    WorldState,
    compatible_rules,
    execute,
)
from visual_rule_baseline.renderer import audit_rendered_state, render_png

from .common import (
    ContractError,
    canonical_json,
    package_root,
    read_json,
    read_jsonl,
    refuse_nonempty_directory,
    safe_resolve,
    sha256_bytes,
    sha256_file,
    sha256_json,
    write_json,
    write_jsonl,
)
from .config import load_config, validate_config
from .freshness import (
    load_prior_png_hashes,
    load_prior_registry,
    semantic_orbit_hash,
)
from .planning import (
    TaskSpec,
    TaskState,
    mapping_flip,
    response_flip,
    run_committed_plan,
    shortest_task_plan,
    task_step,
    validate_gold_and_flip,
)


PUBLIC_SCHEMA = 1
PRIVATE_SCHEMA = 1
ROOT_SCHEMA = 1
FRAME_SCHEMA = 1
RECEIPT_SCHEMA = 1
SPLIT_ORDER = ("development", "confirmation")
LAYOUT_ROLES = ("support_evidence", "mapping_rollout", "response_rollout")
PUBLIC_PATH_ID = "latent_source_frames"
SUPPORT_ACTIONS = (Action.INTERACT, Action.INTERACT)
QUERY_ACTIONS = (Action.INTERACT, Action.INTERACT)


def _data_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return only fields that determine generated worlds and their scoring."""

    return {
        "schema_version": config["schema_version"],
        "protocol_id": config["protocol_id"],
        "stage": config["stage"],
        "data": config["data"],
        "tasks": config["tasks"],
    }


@dataclass(frozen=True, slots=True)
class RootBundle:
    root_id: str
    split: str
    root_index: int
    candidate_index: int
    support_switch: Color
    specs: Mapping[str, WorldSpec]
    tasks: Mapping[str, TaskSpec]
    orbit_hashes: Mapping[str, str]
    task_validation: Mapping[str, Mapping[str, Mapping[str, Any]]]


def _border_walls() -> set[Position]:
    return {
        Position(row, col)
        for row in range(7)
        for col in range(7)
        if row in {0, 6} or col in {0, 6}
    }


def _interior() -> list[Position]:
    return [Position(row, col) for row in range(1, 6) for col in range(1, 6)]


def _spec(
    *,
    walls: Iterable[Position],
    red_switch: Position,
    blue_switch: Position,
    red_door: Position,
    blue_door: Position,
    goal: Position,
    agent_start: Position,
) -> WorldSpec:
    return WorldSpec(
        walls=frozenset(walls),
        switches=((Color.RED, red_switch), (Color.BLUE, blue_switch)),
        doors=((Color.RED, red_door), (Color.BLUE, blue_door)),
        goal=goal,
        agent_start=agent_start,
    )


def _support_spec(rng: random.Random, support_switch: Color) -> WorldSpec:
    cells = _interior()
    red_switch, blue_switch, red_door, blue_door, goal = rng.sample(cells, 5)
    occupied = {red_switch, blue_switch, red_door, blue_door, goal}
    wall_candidates = [cell for cell in cells if cell not in occupied]
    internal_walls = set(rng.sample(wall_candidates, rng.randint(0, 4)))
    switches = {Color.RED: red_switch, Color.BLUE: blue_switch}
    return _spec(
        walls=_border_walls() | internal_walls,
        red_switch=red_switch,
        blue_switch=blue_switch,
        red_door=red_door,
        blue_door=blue_door,
        goal=goal,
        agent_start=switches[support_switch],
    )


def _mapping_spec(rng: random.Random, target_color: Color) -> WorldSpec:
    """Sample a two-room map whose only crossing is the target door."""

    horizontal = bool(rng.randrange(2))
    line = rng.choice((2, 3, 4))
    gap = rng.randint(1, 5)
    barrier = {
        Position(line, index) if horizontal else Position(index, line)
        for index in range(1, 6)
        if index != gap
    }
    target_door = Position(line, gap) if horizontal else Position(gap, line)
    side_a = [
        cell
        for cell in _interior()
        if (cell.row < line if horizontal else cell.col < line)
    ]
    side_b = [
        cell
        for cell in _interior()
        if (cell.row > line if horizontal else cell.col > line)
    ]
    if len(side_a) < 4 or len(side_b) < 2:
        raise ValueError("mapping template produced an undersized room")
    start, red_switch, blue_switch, other_door = rng.sample(side_a, 4)
    goal = rng.choice(side_b)
    doors = {
        target_color: target_door,
        target_color.other: other_door,
    }
    return _spec(
        walls=_border_walls() | barrier,
        red_switch=red_switch,
        blue_switch=blue_switch,
        red_door=doors[Color.RED],
        blue_door=doors[Color.BLUE],
        goal=goal,
        agent_start=start,
    )


def _response_spec(rng: random.Random) -> WorldSpec:
    cells = _interior()
    red_switch, blue_switch, red_door, blue_door, goal, start = rng.sample(cells, 6)
    occupied = {red_switch, blue_switch, red_door, blue_door, goal, start}
    wall_candidates = [cell for cell in cells if cell not in occupied]
    internal_walls = set(rng.sample(wall_candidates, rng.randint(0, 2)))
    return _spec(
        walls=_border_walls() | internal_walls,
        red_switch=red_switch,
        blue_switch=blue_switch,
        red_door=red_door,
        blue_door=blue_door,
        goal=goal,
        agent_start=start,
    )


def _task_specs(specs: Mapping[str, WorldSpec]) -> dict[str, TaskSpec]:
    mapping = specs["mapping_rollout"]
    response = specs["response_rollout"]
    return {
        "mapping_critical": TaskSpec(
            role="mapping_critical",
            start=WorldState(agent=mapping.agent_start),
            minimum_red_interactions=0,
            minimum_blue_interactions=0,
            require_red_open=None,
            require_blue_open=None,
        ),
        "response_critical": TaskSpec(
            role="response_critical",
            start=WorldState(agent=response.agent_start),
            minimum_red_interactions=2,
            minimum_blue_interactions=2,
            require_red_open=True,
            require_blue_open=True,
        ),
    }


def _raw_interaction_counts(
    spec: WorldSpec,
    task: TaskSpec,
    rule: RuleConfig,
    actions: Sequence[Action],
) -> dict[str, int]:
    current = TaskState(task.start)
    counts = {Color.RED.value: 0, Color.BLUE.value: 0}
    for action in actions:
        if action is Action.INTERACT:
            color = spec.switch_at(current.world.agent)
            if color is not None:
                counts[color.value] += 1
        current = task_step(spec, current, action, rule, task)
    return counts


def _validate_tasks(
    specs: Mapping[str, WorldSpec],
    tasks: Mapping[str, TaskSpec],
    *,
    safety_cap: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {
        "mapping_critical": {},
        "response_critical": {},
    }
    mapping_spec = specs["mapping_rollout"]
    response_spec = specs["response_rollout"]
    for rule in ALL_RULES:
        mapping = validate_gold_and_flip(
            mapping_spec,
            tasks["mapping_critical"],
            rule,
            safety_cap=safety_cap,
        )
        mapping_actions = tuple(Action(value) for value in mapping["gold_plan"])
        if mapping_actions.count(Action.INTERACT) != 1:
            raise ContractError(
                "mapping-critical gold plan must open its target exactly once"
            )
        if mapping["flip_objective_success"] is not False:
            raise ContractError(
                "mapping-only flip must fail the spatial objective, not only optimality"
            )
        response_neutral = run_committed_plan(
            mapping_spec,
            tasks["mapping_critical"],
            true_rule=rule,
            supplied_rule=response_flip(rule),
            gold_shortest_actions=int(mapping["gold_shortest_actions"]),
            safety_cap=safety_cap,
        )
        if not response_neutral.operational_success:
            raise ContractError("mapping-critical task is not response-neutral")
        mapping["other_field_flip_operational_success"] = True
        result["mapping_critical"][rule.config_id.value] = mapping

        response = validate_gold_and_flip(
            response_spec,
            tasks["response_critical"],
            rule,
            safety_cap=safety_cap,
        )
        response_actions = tuple(Action(value) for value in response["gold_plan"])
        counts = _raw_interaction_counts(
            response_spec,
            tasks["response_critical"],
            rule,
            response_actions,
        )
        expected = 2 if rule.door_response is DoorResponse.OPEN_ONLY else 3
        if counts != {"red": expected, "blue": expected}:
            raise ContractError(
                "response-critical gold plan lacks the intended symmetric interaction count"
            )
        mapping_neutral = run_committed_plan(
            response_spec,
            tasks["response_critical"],
            true_rule=rule,
            supplied_rule=mapping_flip(rule),
            gold_shortest_actions=int(response["gold_shortest_actions"]),
            safety_cap=safety_cap,
        )
        if not mapping_neutral.operational_success:
            raise ContractError("response-critical task is not mapping-neutral")
        response["gold_switch_interactions"] = counts
        response["other_field_flip_operational_success"] = True
        result["response_critical"][rule.config_id.value] = response
    return result


def _candidate_bundle(
    *,
    split: str,
    root_index: int,
    candidate_index: int,
    split_seed: int,
    safety_cap: int,
    seen_orbits: set[str],
) -> RootBundle:
    rng = random.Random(split_seed + candidate_index * 1_000_003)
    support_switch = Color.RED if root_index % 2 == 0 else Color.BLUE
    target_color = Color.RED if rng.randrange(2) == 0 else Color.BLUE
    specs: dict[str, WorldSpec] = {
        "support_evidence": _support_spec(rng, support_switch),
        "mapping_rollout": _mapping_spec(rng, target_color),
        "response_rollout": _response_spec(rng),
    }
    orbit_hashes = {
        role: semantic_orbit_hash(spec) for role, spec in specs.items()
    }
    if len(set(orbit_hashes.values())) != len(LAYOUT_ROLES):
        raise ContractError("candidate root repeats a semantic layout orbit")
    if set(orbit_hashes.values()) & seen_orbits:
        raise ContractError("candidate root overlaps an admitted or prior semantic orbit")
    tasks = _task_specs(specs)
    validation = _validate_tasks(specs, tasks, safety_cap=safety_cap)
    identity = sha256_json(
        {
            "protocol": "J5B",
            "split": split,
            "split_seed": split_seed,
            "root_index": root_index,
            "candidate_index": candidate_index,
            "orbit_hashes": orbit_hashes,
        }
    )
    return RootBundle(
        root_id=f"j5broot_{identity[:24]}",
        split=split,
        root_index=root_index,
        candidate_index=candidate_index,
        support_switch=support_switch,
        specs=specs,
        tasks=tasks,
        orbit_hashes=orbit_hashes,
        task_validation=validation,
    )


def build_root_bundles(
    config: Mapping[str, Any],
    *,
    prior_orbits: Iterable[str] = (),
    split_limits: Mapping[str, int] | None = None,
) -> tuple[RootBundle, ...]:
    """Build deterministic roots without rendering or writing files."""

    validate_config(config)
    requested: dict[str, int] = {}
    for split in SPLIT_ORDER:
        formal_count = int(config["data"]["splits"][split]["root_count"])
        count = formal_count if split_limits is None else int(split_limits.get(split, 0))
        if count < 0 or count > formal_count:
            raise ValueError(f"invalid root limit for {split}")
        requested[split] = count
    seen = set(prior_orbits)
    accepted: list[RootBundle] = []
    safety_cap = int(config["tasks"]["safety_action_cap"])
    for split in SPLIT_ORDER:
        seed = int(config["data"]["splits"][split]["seed"])
        candidate_index = 0
        while sum(bundle.split == split for bundle in accepted) < requested[split]:
            if candidate_index >= max(10_000, requested[split] * 500):
                raise ContractError(f"could not construct enough valid fresh {split} roots")
            root_index = sum(bundle.split == split for bundle in accepted)
            try:
                bundle = _candidate_bundle(
                    split=split,
                    root_index=root_index,
                    candidate_index=candidate_index,
                    split_seed=seed,
                    safety_cap=safety_cap,
                    seen_orbits=seen,
                )
            except (ContractError, ValueError):
                candidate_index += 1
                continue
            accepted.append(bundle)
            seen.update(bundle.orbit_hashes.values())
            candidate_index += 1
    return tuple(accepted)


def _frame_asset(png_hash: str) -> dict[str, str]:
    return {
        "frame_id": png_hash,
        "image_path": f"images/{png_hash}.png",
        "png_sha256": png_hash,
    }


def _store_frame(
    output: Path,
    *,
    spec: WorldSpec,
    state: WorldState,
    renderer: str,
    resolution: int,
    roles: set[str],
    frame_rows: dict[str, dict[str, Any]],
    prior_png_hashes: set[str],
) -> tuple[dict[str, str], dict[str, Any]]:
    rgb, png = render_png(
        spec,
        state,
        renderer=renderer,
        resolution=resolution,
    )
    audit = audit_rendered_state(
        spec,
        state,
        rgb,
        renderer=renderer,
        resolution=resolution,
    )
    png_hash = sha256_bytes(png)
    if png_hash in prior_png_hashes:
        raise ContractError("fresh frame has an exact PNG overlap with prior data")
    relative = Path("images") / f"{png_hash}.png"
    destination = output / "public" / relative
    if destination.exists():
        if destination.read_bytes() != png:
            raise ContractError("content-addressed PNG collision")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(png)
    row = frame_rows.setdefault(
        png_hash,
        {
            "schema_version": FRAME_SCHEMA,
            "frame_id": png_hash,
            "width": resolution,
            "height": resolution,
            "image_path": relative.as_posix(),
            "png_sha256": png_hash,
            "roles": [],
        },
    )
    row["roles"] = sorted(set(row["roles"]) | roles)
    return _frame_asset(png_hash), audit


def _support_material(
    output: Path,
    bundle: RootBundle,
    rule: RuleConfig,
    *,
    renderer: str,
    resolution: int,
    frame_rows: dict[str, dict[str, Any]],
    prior_png_hashes: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = bundle.specs["support_evidence"]
    states = execute(spec, SUPPORT_ACTIONS, rule)
    compatible = compatible_rules(spec, SUPPORT_ACTIONS, states)
    if compatible != (rule,):
        raise ContractError("support trace does not uniquely identify its gold rule")
    query_color = bundle.support_switch.other
    query_state = WorldState(agent=spec.switch_map[query_color])
    query_states = execute(spec, QUERY_ACTIONS, rule, start=query_state)
    query_compatible = compatible_rules(spec, QUERY_ACTIONS, query_states)
    if query_compatible != (rule,):
        raise ContractError("query trace does not uniquely identify its gold rule")
    support_assets: list[dict[str, Any]] = []
    support_audits: list[dict[str, Any]] = []
    for index, state in enumerate(states):
        asset, audit = _store_frame(
            output,
            spec=spec,
            state=state,
            renderer=renderer,
            resolution=resolution,
            roles={"support_history"},
            frame_rows=frame_rows,
            prior_png_hashes=prior_png_hashes,
        )
        support_assets.append({"t": index, **asset})
        support_audits.append(audit)
    query_assets: list[dict[str, Any]] = []
    query_audits: list[dict[str, Any]] = []
    for index, state in enumerate(query_states):
        asset, audit = _store_frame(
            output,
            spec=spec,
            state=state,
            renderer=renderer,
            resolution=resolution,
            roles={"query_trajectory"},
            frame_rows=frame_rows,
            prior_png_hashes=prior_png_hashes,
        )
        query_assets.append({"t": index, **asset})
        query_audits.append(audit)
    source_payload = {
        "schema_version": 1,
        "support_history": {
            "frames": support_assets,
            "actions": ["interact", "interact"],
        },
        "query_context": {
            "frames": query_assets,
            "actions": ["interact", "interact"],
        },
    }
    validation = {
        "world_spec": spec.to_dict(),
        "support_switch_color": bundle.support_switch.value,
        "support_actions": [action.value for action in SUPPORT_ACTIONS],
        "support_states": [state.to_dict() for state in states],
        "query_states": [state.to_dict() for state in query_states],
        "compatible_rule_ids": [item.config_id.value for item in compatible],
        "query_compatible_rule_ids": [
            item.config_id.value for item in query_compatible
        ],
        "support_frame_audits": support_audits,
        "query_frame_audits": query_audits,
        "public_payload_sha256": sha256_json(source_payload),
    }
    return source_payload, validation


def _sample_id(bundle: RootBundle, rule: RuleConfig) -> str:
    return "j5bsample_" + sha256_json(
        {"root_id": bundle.root_id, "rule_id": rule.config_id.value}
    )[:24]


def _assert_public_safe(row: Mapping[str, Any]) -> None:
    if set(row) != {"schema_version", "sample_id", "split", "paths"}:
        raise ContractError("public sample top-level fields differ")
    if (
        row.get("schema_version") != PUBLIC_SCHEMA
        or not isinstance(row.get("sample_id"), str)
        or not row["sample_id"]
        or row.get("split") not in SPLIT_ORDER
    ):
        raise ContractError("public sample identity differs")
    paths = row.get("paths")
    if not isinstance(paths, Mapping) or set(paths) != {PUBLIC_PATH_ID}:
        raise ContractError("public sample path set differs")
    wrapped = paths[PUBLIC_PATH_ID]
    if not isinstance(wrapped, Mapping) or set(wrapped) != {"payload"}:
        raise ContractError("public latent-source wrapper differs")
    payload = wrapped["payload"]
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "support_history",
        "query_context",
    }:
        raise ContractError("public latent-source payload fields differ")
    support = payload["support_history"]
    query = payload["query_context"]
    if (
        payload.get("schema_version") != 1
        or not isinstance(support, Mapping)
        or set(support) != {"frames", "actions"}
        or support.get("actions") != ["interact", "interact"]
        or not isinstance(support.get("frames"), list)
        or len(support["frames"]) != 3
        or not isinstance(query, Mapping)
        or set(query) != {"frames", "actions"}
        or query.get("actions") != ["interact", "interact"]
        or not isinstance(query.get("frames"), list)
        or len(query["frames"]) != 3
    ):
        raise ContractError("public H0/H1/H2 and Q0/Q1/Q2 contract differs")
    expected_asset_keys = {"frame_id", "image_path", "png_sha256"}
    for time_index, frame in enumerate(support["frames"]):
        if (
            not isinstance(frame, Mapping)
            or set(frame) != {"t", *expected_asset_keys}
            or frame.get("t") != time_index
        ):
            raise ContractError("public support frame order or fields differ")
    for time_index, frame in enumerate(query["frames"]):
        if (
            not isinstance(frame, Mapping)
            or set(frame) != {"t", *expected_asset_keys}
            or frame.get("t") != time_index
        ):
            raise ContractError("public query frame order or fields differ")
    for asset in [*support["frames"], *query["frames"]]:
        frame_id = asset.get("frame_id")
        if (
            not isinstance(frame_id, str)
            or len(frame_id) != 64
            or asset.get("png_sha256") != frame_id
            or asset.get("image_path") != f"images/{frame_id}.png"
        ):
            raise ContractError("public frame identity differs")
    serialized = canonical_json(row)
    forbidden = (
        "root_id",
        "gold_rule",
        "gold_artifact",
        "world_spec",
        "task_spec",
        "mapping_critical",
        "response_critical",
        "config_id",
        "switch_mapping",
        "door_response",
    )
    if any(token in serialized for token in forbidden):
        raise ContractError("public evidence contains scorer-only semantics")


def materialize_dataset(
    output_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    prior_registry_path: str | Path | None = None,
    split_limits: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Generate fresh paired evidence and private rollout contracts.

    ``split_limits`` is only an integration-smoke convenience.  A formal data
    receipt is emitted only when it is omitted and the configured 8/64 roots
    are materialized exactly.
    """

    active = dict(config or load_config())
    validate_config(active)
    output = refuse_nonempty_directory(output_dir)
    registry = (
        Path(prior_registry_path)
        if prior_registry_path is not None
        else package_root() / str(active["data"]["prior_orbit_registry"])
    )
    if not registry.is_file():
        raise ContractError(f"prior root registry is missing: {registry}")
    prior_orbits = load_prior_registry(registry)
    prior_pngs = load_prior_png_hashes(registry)
    bundles = build_root_bundles(
        active,
        prior_orbits=prior_orbits,
        split_limits=split_limits,
    )
    renderer = str(active["data"]["renderer"])
    resolution = int(active["data"]["render_resolution"])
    public_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    roots: list[dict[str, Any]] = []
    frame_rows: dict[str, dict[str, Any]] = {}

    for bundle in bundles:
        sample_ids: list[str] = []
        history_hashes: set[str] = set()
        for rule in ALL_RULES:
            source_payload, support_validation = _support_material(
                output,
                bundle,
                rule,
                renderer=renderer,
                resolution=resolution,
                frame_rows=frame_rows,
                prior_png_hashes=prior_pngs,
            )
            history_hash = sha256_json(
                {
                    "frames": [
                        item["png_sha256"]
                        for item in source_payload["support_history"]["frames"]
                    ],
                    "actions": source_payload["support_history"]["actions"],
                }
            )
            if history_hash in history_hashes:
                raise ContractError("C0-C3 rendered support histories are not unique")
            history_hashes.add(history_hash)
            sample_id = _sample_id(bundle, rule)
            sample_ids.append(sample_id)
            public = {
                "schema_version": PUBLIC_SCHEMA,
                "sample_id": sample_id,
                "split": bundle.split,
                "paths": {PUBLIC_PATH_ID: {"payload": source_payload}},
            }
            _assert_public_safe(public)
            label = {
                "schema_version": PRIVATE_SCHEMA,
                "sample_id": sample_id,
                "root_id": bundle.root_id,
                "split": bundle.split,
                "gold_rule_id": rule.config_id.value,
                "gold_artifact": rule.public_dict(),
                "world_specs": {
                    "mapping_critical": bundle.specs["mapping_rollout"].to_dict(),
                    "response_critical": bundle.specs["response_rollout"].to_dict(),
                },
                "task_specs": {
                    role: task.to_dict() for role, task in bundle.tasks.items()
                },
                "validation": {
                    "layout_orbit_hashes": dict(bundle.orbit_hashes),
                    "support": support_validation,
                    "functional_tasks": {
                        role: dict(values[rule.config_id.value])
                        for role, values in bundle.task_validation.items()
                    },
                },
            }
            public_by_split[bundle.split].append(public)
            labels_by_split[bundle.split].append(label)
        if len(history_hashes) != 4:
            raise ContractError("root lacks four visibly distinct rule histories")
        roots.append(
            {
                "schema_version": ROOT_SCHEMA,
                "root_id": bundle.root_id,
                "split": bundle.split,
                "root_index": bundle.root_index,
                "candidate_index": bundle.candidate_index,
                "support_switch_color": bundle.support_switch.value,
                "sample_ids": sample_ids,
                "layout_orbit_hashes": dict(bundle.orbit_hashes),
                "world_specs": {
                    role: bundle.specs[role].to_dict() for role in LAYOUT_ROLES
                },
                "task_specs": {
                    role: task.to_dict() for role, task in bundle.tasks.items()
                },
            }
        )

    for split in SPLIT_ORDER:
        if public_by_split[split]:
            # The generator visits C0-C3 in semantic order. Never expose that
            # order to the structured front end: opaque IDs have no stable
            # rule-position relationship across roots.
            public_rows = sorted(
                public_by_split[split], key=lambda row: str(row["sample_id"])
            )
            write_jsonl(output / "public" / f"{split}_samples.jsonl", public_rows)
            write_jsonl(
                output / "scorer_only" / f"{split}_labels.jsonl",
                labels_by_split[split],
            )
    write_jsonl(output / "public/frames.jsonl", frame_rows.values())
    write_jsonl(output / "scorer_only/roots.jsonl", roots)
    formal = split_limits is None
    root_counts = Counter(bundle.split for bundle in bundles)
    sample_counts = Counter(row["split"] for rows in public_by_split.values() for row in rows)
    receipt = {
        "schema_version": RECEIPT_SCHEMA,
        "protocol_id": active["protocol_id"],
        "formal": formal,
        "data_contract_sha256": sha256_json(_data_contract(active)),
        "prior_registry_sha256": sha256_file(registry),
        "prior_orbit_count": len(prior_orbits),
        "prior_png_count": len(prior_pngs),
        "renderer": renderer,
        "render_resolution": resolution,
        "root_counts": {split: root_counts[split] for split in SPLIT_ORDER},
        "sample_counts": {split: sample_counts[split] for split in SPLIT_ORDER},
        "rules_per_root": 4,
        "unique_layout_orbits": len(bundles) * len(LAYOUT_ROLES),
        "unique_png_files": len(frame_rows),
        "performance_gate": None,
    }
    write_json(output / "receipt.json", receipt)
    audit_dataset(
        output,
        config=active,
        prior_registry_path=registry,
        expect_formal=formal,
    )
    return receipt


def _frame_assets(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    support = payload["support_history"]
    query = payload["query_context"]
    return [*support["frames"], *query["frames"]]


def _audit_label(
    output: Path,
    public: Mapping[str, Any],
    label: Mapping[str, Any],
    *,
    renderer: str,
    resolution: int,
    safety_cap: int,
) -> None:
    if set(label) != {
        "schema_version",
        "sample_id",
        "root_id",
        "split",
        "gold_rule_id",
        "gold_artifact",
        "world_specs",
        "task_specs",
        "validation",
    }:
        raise ContractError("private label top-level fields differ")
    if (
        label.get("schema_version") != PRIVATE_SCHEMA
        or label.get("sample_id") != public.get("sample_id")
        or label.get("split") != public.get("split")
    ):
        raise ContractError("public/private sample identity differs")
    rule_id = label.get("gold_rule_id")
    if rule_id not in RULE_BY_ID:
        raise ContractError("private label has unknown gold rule")
    rule = RULE_BY_ID[rule_id]
    if label.get("gold_artifact") != rule.public_dict():
        raise ContractError("gold rule ID and artifact disagree")
    specs_raw = label.get("world_specs")
    tasks_raw = label.get("task_specs")
    validation = label.get("validation")
    if (
        not isinstance(specs_raw, Mapping)
        or set(specs_raw) != {"mapping_critical", "response_critical"}
        or not isinstance(tasks_raw, Mapping)
        or set(tasks_raw) != {"mapping_critical", "response_critical"}
        or not isinstance(validation, Mapping)
    ):
        raise ContractError("private world/task contract differs")
    specs = {
        "mapping_rollout": WorldSpec.from_mapping(specs_raw["mapping_critical"]),
        "response_rollout": WorldSpec.from_mapping(specs_raw["response_critical"]),
    }
    tasks = {role: TaskSpec.from_mapping(value) for role, value in tasks_raw.items()}
    support_validation = validation.get("support")
    if not isinstance(support_validation, Mapping):
        raise ContractError("private support validation is missing")
    support_spec_raw = support_validation.get("world_spec")
    if not isinstance(support_spec_raw, Mapping):
        raise ContractError("private support world spec is missing")
    specs["support_evidence"] = WorldSpec.from_mapping(support_spec_raw)
    states = tuple(
        WorldState.from_mapping(value)
        for value in support_validation.get("support_states", [])
    )
    if len(states) != 3 or compatible_rules(specs["support_evidence"], SUPPORT_ACTIONS, states) != (rule,):
        raise ContractError("private support trace is not uniquely replayable")
    query_states = tuple(
        WorldState.from_mapping(value)
        for value in support_validation.get("query_states", [])
    )
    if (
        len(query_states) != 3
        or compatible_rules(specs["support_evidence"], QUERY_ACTIONS, query_states)
        != (rule,)
    ):
        raise ContractError("private query trace is not uniquely replayable")
    payload = public["paths"][PUBLIC_PATH_ID]["payload"]
    initial_switch = specs["support_evidence"].switch_at(states[0].agent)
    if (
        initial_switch is None
        or support_validation.get("support_switch_color") != initial_switch.value
        or support_validation.get("support_actions")
        != [action.value for action in SUPPORT_ACTIONS]
        or support_validation.get("compatible_rule_ids") != [rule.config_id.value]
        or support_validation.get("query_compatible_rule_ids")
        != [rule.config_id.value]
        or support_validation.get("public_payload_sha256") != sha256_json(payload)
    ):
        raise ContractError("stored support validation differs from replay")
    support_frame_audits = support_validation.get("support_frame_audits")
    query_frame_audits = support_validation.get("query_frame_audits")
    if not isinstance(support_frame_audits, list) or not isinstance(
        query_frame_audits, list
    ):
        raise ContractError("stored frame audit list differs")
    stored_frame_audits = [*support_frame_audits, *query_frame_audits]
    expected_states = (*states, *query_states)
    assets = _frame_assets(payload)
    if len(assets) != 6 or len(stored_frame_audits) != 6:
        raise ContractError("public source does not reference six frames")
    for state, asset, stored_audit in zip(
        expected_states, assets, stored_frame_audits, strict=True
    ):
        relative = asset.get("image_path")
        png_hash = asset.get("png_sha256")
        if (
            not isinstance(relative, str)
            or not isinstance(png_hash, str)
            or asset.get("frame_id") != png_hash
            or relative != f"images/{png_hash}.png"
        ):
            raise ContractError("public frame reference differs")
        path = safe_resolve(output / "public", relative)
        if not path.is_file() or sha256_file(path) != png_hash:
            raise ContractError("public frame asset is missing or corrupt")
        rgb, expected_png = render_png(
            specs["support_evidence"],
            state,
            renderer=renderer,
            resolution=resolution,
        )
        if sha256_bytes(expected_png) != png_hash or path.read_bytes() != expected_png:
            raise ContractError("PNG differs from the private symbolic state")
        fresh_audit = audit_rendered_state(
            specs["support_evidence"],
            state,
            rgb,
            renderer=renderer,
            resolution=resolution,
        )
        if stored_audit != fresh_audit:
            raise ContractError("stored frame audit differs from rendered state")
    functional = validation.get("functional_tasks")
    if not isinstance(functional, Mapping):
        raise ContractError("private functional validation is missing")
    fresh = _validate_tasks(specs, tasks, safety_cap=safety_cap)
    for role in ("mapping_critical", "response_critical"):
        if functional.get(role) != fresh[role][rule.config_id.value]:
            raise ContractError("stored task validation differs from fixed planner replay")


def audit_dataset(
    output_dir: str | Path,
    *,
    config: Mapping[str, Any] | None = None,
    prior_registry_path: str | Path | None = None,
    expect_formal: bool | None = None,
) -> dict[str, Any]:
    """Re-open and verify isolation, freshness, rendering, and task validity."""

    active = dict(config or load_config())
    validate_config(active)
    output = Path(output_dir)
    receipt = read_json(output / "receipt.json")
    if (
        not isinstance(receipt, Mapping)
        or set(receipt) != {
            "schema_version",
            "protocol_id",
            "data_contract_sha256",
            "renderer",
            "render_resolution",
            "rules_per_root",
            "root_counts",
            "sample_counts",
            "formal",
            "unique_layout_orbits",
            "unique_png_files",
            "prior_registry_sha256",
            "prior_orbit_count",
            "prior_png_count",
            "performance_gate",
        }
        or receipt.get("schema_version") != RECEIPT_SCHEMA
        or receipt.get("protocol_id") != active["protocol_id"]
        or receipt.get("data_contract_sha256")
        != sha256_json(_data_contract(active))
        or receipt.get("renderer") != active["data"]["renderer"]
        or receipt.get("render_resolution") != active["data"]["render_resolution"]
        or receipt.get("rules_per_root") != 4
        or not isinstance(receipt.get("formal"), bool)
        or receipt.get("performance_gate") is not None
    ):
        raise ContractError("dataset receipt differs from the active protocol")
    if expect_formal is not None and receipt.get("formal") is not expect_formal:
        raise ContractError("dataset formal/smoke identity differs")
    registry = (
        Path(prior_registry_path)
        if prior_registry_path is not None
        else package_root() / str(active["data"]["prior_orbit_registry"])
    )
    if receipt.get("prior_registry_sha256") != sha256_file(registry):
        raise ContractError("prior registry receipt differs")
    prior_orbits = load_prior_registry(registry)
    prior_pngs = load_prior_png_hashes(registry)
    if (
        receipt.get("prior_orbit_count") != len(prior_orbits)
        or receipt.get("prior_png_count") != len(prior_pngs)
    ):
        raise ContractError("prior registry counts differ from the receipt")
    frame_rows = read_jsonl(output / "public/frames.jsonl")
    frames = {row.get("frame_id"): row for row in frame_rows}
    if len(frames) != len(frame_rows):
        raise ContractError("duplicate public frame identity")
    for frame_id, row in frames.items():
        if (
            not isinstance(frame_id, str)
            or set(row) != {
                "schema_version",
                "frame_id",
                "width",
                "height",
                "image_path",
                "png_sha256",
                "roles",
            }
            or row.get("schema_version") != FRAME_SCHEMA
            or row.get("width") != active["data"]["render_resolution"]
            or row.get("height") != active["data"]["render_resolution"]
            or row.get("png_sha256") != frame_id
            or row.get("image_path") != f"images/{frame_id}.png"
            or not isinstance(row.get("roles"), list)
            or not row["roles"]
            or not set(row["roles"]).issubset(
                {"support_history", "query_trajectory"}
            )
            or frame_id in prior_pngs
        ):
            raise ContractError("public frame manifest differs")
        path = safe_resolve(output / "public", row["image_path"])
        if not path.is_file() or sha256_file(path) != frame_id:
            raise ContractError("public frame file differs from its manifest")

    roots = read_jsonl(output / "scorer_only/roots.jsonl")
    root_by_id = {row.get("root_id"): row for row in roots}
    if len(root_by_id) != len(roots):
        raise ContractError("duplicate private root identity")
    all_orbits: list[str] = []
    roots_by_split: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in roots:
        root_id = row.get("root_id")
        root_index = row.get("root_index")
        candidate_index = row.get("candidate_index")
        sample_ids = row.get("sample_ids")
        if (
            set(row) != {
                "schema_version",
                "root_id",
                "split",
                "root_index",
                "candidate_index",
                "support_switch_color",
                "sample_ids",
                "layout_orbit_hashes",
                "world_specs",
                "task_specs",
            }
            or row.get("schema_version") != ROOT_SCHEMA
            or row.get("split") not in SPLIT_ORDER
            or not isinstance(root_id, str)
            or not root_id
            or isinstance(root_index, bool)
            or not isinstance(root_index, int)
            or root_index < 0
            or isinstance(candidate_index, bool)
            or not isinstance(candidate_index, int)
            or candidate_index < 0
            or row.get("support_switch_color") not in {"red", "blue"}
            or not isinstance(sample_ids, list)
            or len(sample_ids) != 4
            or len(set(sample_ids)) != 4
            or any(not isinstance(item, str) or not item for item in sample_ids)
        ):
            raise ContractError("private root schema differs")
        roots_by_split[str(row["split"])].append(row)
        specs = row.get("world_specs")
        hashes = row.get("layout_orbit_hashes")
        tasks = row.get("task_specs")
        if (
            not isinstance(specs, Mapping)
            or set(specs) != set(LAYOUT_ROLES)
            or not isinstance(hashes, Mapping)
            or set(hashes) != set(LAYOUT_ROLES)
            or not isinstance(tasks, Mapping)
            or set(tasks) != {"mapping_critical", "response_critical"}
        ):
            raise ContractError("private root layouts differ")
        for role, value in tasks.items():
            TaskSpec.from_mapping(value)
        for role in LAYOUT_ROLES:
            spec = WorldSpec.from_mapping(specs[role])
            actual = semantic_orbit_hash(spec)
            if hashes.get(role) != actual or actual in prior_orbits:
                raise ContractError("fresh root orbit differs or overlaps prior data")
            all_orbits.append(actual)
    for split, split_roots in roots_by_split.items():
        indices = sorted(row.get("root_index") for row in split_roots)
        if indices != list(range(len(split_roots))):
            raise ContractError("private root indices are not a complete split sequence")
        for row in split_roots:
            expected_color = "red" if int(row["root_index"]) % 2 == 0 else "blue"
            if row.get("support_switch_color") != expected_color:
                raise ContractError("support switch schedule differs from root parity")
    if len(set(all_orbits)) != len(all_orbits):
        raise ContractError("semantic layout orbit repeats across J5B splits or roles")

    public_total = 0
    root_rules: dict[str, set[str]] = defaultdict(set)
    samples_by_root: dict[str, set[str]] = defaultdict(set)
    frame_roots: dict[str, set[str]] = defaultdict(set)
    query_q0_by_root: dict[str, set[str]] = defaultdict(set)
    for split in SPLIT_ORDER:
        public_path = output / "public" / f"{split}_samples.jsonl"
        label_path = output / "scorer_only" / f"{split}_labels.jsonl"
        public_rows = read_jsonl(public_path) if public_path.is_file() else []
        label_rows = read_jsonl(label_path) if label_path.is_file() else []
        public_ids = [row.get("sample_id") for row in public_rows]
        if any(not isinstance(item, str) for item in public_ids) or public_ids != sorted(
            public_ids
        ):
            raise ContractError("public sample order is not the opaque-ID order")
        public_by_id = {row.get("sample_id"): row for row in public_rows}
        labels_by_id = {row.get("sample_id"): row for row in label_rows}
        if (
            len(public_by_id) != len(public_rows)
            or len(labels_by_id) != len(label_rows)
            or set(public_by_id) != set(labels_by_id)
        ):
            raise ContractError("public/private split denominator differs")
        for sample_id, public in public_by_id.items():
            _assert_public_safe(public)
            label = labels_by_id[sample_id]
            if public.get("split") != split or label.get("split") != split:
                raise ContractError("sample split differs from its file")
            root_id = label.get("root_id")
            if root_id not in root_by_id or root_by_id[root_id].get("split") != split:
                raise ContractError("sample points to an unknown or cross-split root")
            root = root_by_id[root_id]
            root_specs = root["world_specs"]
            if label.get("world_specs") != {
                "mapping_critical": root_specs["mapping_rollout"],
                "response_critical": root_specs["response_rollout"],
            }:
                raise ContractError("label functional worlds differ from its root")
            if label.get("task_specs") != root.get("task_specs"):
                raise ContractError("label task specs differ from its root")
            validation = label.get("validation")
            support = validation.get("support") if isinstance(validation, Mapping) else None
            if (
                not isinstance(support, Mapping)
                or support.get("world_spec") != root_specs["support_evidence"]
                or validation.get("layout_orbit_hashes")
                != root.get("layout_orbit_hashes")
            ):
                raise ContractError("label support evidence differs from its root")
            _audit_label(
                output,
                public,
                label,
                renderer=str(active["data"]["renderer"]),
                resolution=int(active["data"]["render_resolution"]),
                safety_cap=int(active["tasks"]["safety_action_cap"]),
            )
            payload = public["paths"][PUBLIC_PATH_ID]["payload"]
            query_q0_by_root[str(root_id)].add(
                str(payload["query_context"]["frames"][0]["png_sha256"])
            )
            for asset in _frame_assets(payload):
                frame_roots[str(asset["png_sha256"])].add(str(root_id))
            root_rules[str(root_id)].add(str(label["gold_rule_id"]))
            samples_by_root[str(root_id)].add(str(sample_id))
        public_total += len(public_rows)
    expected_rules = set(RULE_BY_ID)
    for root_id, row in root_by_id.items():
        if (
            root_rules.get(str(root_id)) != expected_rules
            or samples_by_root.get(str(root_id)) != set(row["sample_ids"])
            or len(query_q0_by_root.get(str(root_id), set())) != 1
        ):
            raise ContractError(
                "root lacks one paired C0-C3 set with a shared rule-neutral Q0"
            )
    if public_total != len(roots) * 4:
        raise ContractError("J5B sample count is not four per root")
    if set(frame_roots) != set(frames) or any(
        len(owners) != 1 for owners in frame_roots.values()
    ):
        raise ContractError("exact PNG identity is missing or shared across roots")
    if receipt.get("formal") is True:
        expected_formal_roots = {
            split: int(active["data"]["splits"][split]["root_count"])
            for split in SPLIT_ORDER
        }
        actual_roots = {
            split: len(roots_by_split.get(split, [])) for split in SPLIT_ORDER
        }
        if actual_roots != expected_formal_roots:
            raise ContractError("formal J5B dataset does not contain the frozen 8/64 roots")
    if receipt.get("unique_layout_orbits") != len(all_orbits):
        raise ContractError("receipt layout count differs")
    if receipt.get("unique_png_files") != len(frames):
        raise ContractError("receipt PNG count differs")
    if receipt.get("sample_counts") != {
        split: sum(1 for root in roots if root["split"] == split) * 4
        for split in SPLIT_ORDER
    }:
        raise ContractError("receipt sample denominator differs")
    if receipt.get("root_counts") != {
        split: sum(1 for root in roots if root["split"] == split)
        for split in SPLIT_ORDER
    }:
        raise ContractError("receipt root denominator differs")
    return {
        "roots": len(roots),
        "samples": public_total,
        "unique_layout_orbits": len(all_orbits),
        "unique_png_files": len(frames),
        "formal": receipt["formal"],
        "performance_gate": None,
    }
