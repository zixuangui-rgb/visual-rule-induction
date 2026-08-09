from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from visual_rule_baseline.renderer import (
    agent_position_report,
    audit_rendered_state,
    render_png,
)

from . import PROTOCOL_ID
from .common import (
    ContractError,
    read_json,
    read_jsonl,
    refuse_nonempty_directory,
    sha256_bytes,
    sha256_file,
    sha256_json,
    write_bytes,
    write_json,
    write_jsonl,
)
from .config import load_config
from .domain import (
    ACTION_ORDER,
    ALL_RULES,
    Action,
    Color,
    Position,
    WorldSpec,
    WorldState,
    parse_action,
    parse_spec,
    parse_state,
    root_orbit_hash,
    rule_from_id,
    semantic_orbit_hash,
    state_identity,
    support_history,
    transformed_spec,
)
from .planning import (
    MOVE_ACTIONS,
    TaskSpec,
    factor_discriminative_probe,
    factor_transfer_audit,
    optimal_first_action_set,
    replay_task,
    task_success,
    validate_task_for_rule,
)

SPLIT_ORDER = ("preflight", "train", "dev", "confirmation")
DEFAULT_SPLIT_COUNTS = {
    "preflight": 16,
    "train": 1024,
    "dev": 128,
    "confirmation": 256,
}
ROLE_ORDER = ("mapping_critical", "response_critical")
DECISION_ORDER = ("move", "interact")
MIN_PLAN_ACTIONS = 4
MAX_PLAN_ACTIONS = 16
RENDERER = "salient"
RESOLUTION = 896


@dataclass(frozen=True, slots=True)
class RootBundle:
    root_id: str
    split: str
    root_index: int
    candidate_index: int
    support_switch: Color
    specs: Mapping[str, WorldSpec]
    d4_transforms: Mapping[str, int]
    tasks: Mapping[str, TaskSpec]
    layout_orbits: Mapping[str, str]
    combined_orbit: str
    validation: Mapping[str, Any]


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


def _mapping_spec(rng: random.Random, target_color: Color) -> WorldSpec:
    horizontal = bool(rng.randrange(2))
    line = rng.choice((2, 3, 4))
    gap = rng.randint(1, 5)
    barrier = {
        Position(line, value) if horizontal else Position(value, line)
        for value in range(1, 6)
        if value != gap
    }
    target_door = Position(line, gap) if horizontal else Position(gap, line)
    near = [
        cell for cell in _interior() if (cell.row < line if horizontal else cell.col < line)
    ]
    far = [cell for cell in _interior() if (cell.row > line if horizontal else cell.col > line)]
    if len(near) < 4 or not far:
        raise ContractError("mapping layout has undersized rooms")
    start, red_switch, blue_switch, other_door = rng.sample(near, 4)
    goal = rng.choice(far)
    doors = {target_color: target_door, target_color.other: other_door}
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
    candidates = [cell for cell in cells if cell not in occupied]
    internal_walls = set(rng.sample(candidates, rng.randint(0, 2)))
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
    return {
        "mapping_critical": TaskSpec(
            role="mapping_critical",
            start=WorldState(agent=specs["mapping_critical"].agent_start),
        ),
        "response_critical": TaskSpec(
            role="response_critical",
            start=WorldState(agent=specs["response_critical"].agent_start),
            minimum_red_interactions=2,
            minimum_blue_interactions=2,
            require_red_open=True,
            require_blue_open=True,
        ),
    }


def _candidate_bundle(
    *,
    split: str,
    root_index: int,
    candidate_index: int,
    split_seed: int,
    seen_layout_orbits: set[str],
    seen_root_orbits: set[str],
) -> RootBundle:
    rng = random.Random(split_seed + candidate_index * 1_000_003)
    support_switch = Color.RED if root_index % 2 == 0 else Color.BLUE
    target_color = Color.RED if rng.randrange(2) == 0 else Color.BLUE
    raw_specs = {
        "mapping_critical": _mapping_spec(rng, target_color),
        "response_critical": _response_spec(rng),
    }
    d4_transforms = {role: rng.randrange(8) for role in ROLE_ORDER}
    specs = {
        role: transformed_spec(
            raw_specs[role], transform=d4_transforms[role], swap_colors=False
        )
        for role in ROLE_ORDER
    }
    layout_orbits = {role: semantic_orbit_hash(spec) for role, spec in specs.items()}
    combined_orbit = root_orbit_hash(specs)
    if len(set(layout_orbits.values())) != 2:
        raise ContractError("two task layouts share one D4/color orbit")
    if set(layout_orbits.values()) & seen_layout_orbits:
        raise ContractError("candidate overlaps a prior/admitted layout orbit")
    if combined_orbit in seen_root_orbits:
        raise ContractError("candidate overlaps a prior/admitted root orbit")
    tasks = _task_specs(specs)
    validation: dict[str, Any] = {}
    for role in ROLE_ORDER:
        per_rule: dict[str, Any] = {}
        for rule in ALL_RULES:
            support_history(specs[role], rule, support_switch)
            per_rule[rule.config_id.value] = validate_task_for_rule(
                specs[role],
                tasks[role],
                rule,
                min_actions=MIN_PLAN_ACTIONS,
                max_actions=MAX_PLAN_ACTIONS,
            )
        validation[role] = {
            "rules": per_rule,
            "factor_probe": factor_discriminative_probe(
                specs[role], tasks[role], max_actions=MAX_PLAN_ACTIONS
            ),
            "factor_transfer": factor_transfer_audit(
                specs[role], tasks[role], max_actions=MAX_PLAN_ACTIONS
            ),
        }
    identity = sha256_json(
        {
            "protocol_id": PROTOCOL_ID,
            "split": split,
            "split_seed": split_seed,
            "root_index": root_index,
            "candidate_index": candidate_index,
            "layout_orbits": layout_orbits,
            "combined_orbit": combined_orbit,
        }
    )
    return RootBundle(
        root_id=f"j8r_{identity[:24]}",
        split=split,
        root_index=root_index,
        candidate_index=candidate_index,
        support_switch=support_switch,
        specs=specs,
        d4_transforms=d4_transforms,
        tasks=tasks,
        layout_orbits=layout_orbits,
        combined_orbit=combined_orbit,
        validation=validation,
    )


def _hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


def load_prior_orbits(path: str | Path | None) -> set[str]:
    if path is None:
        return set()
    source = Path(path)
    if not source.is_file():
        raise ContractError(f"prior orbit registry is missing: {source}")
    if source.suffix == ".jsonl":
        payload: Any = read_jsonl(source)
    else:
        payload = read_json(source)
    result: set[str] = set()

    def visit(value: Any, key: str | None = None) -> None:
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                visit(child, str(child_key))
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif key is not None and "orbit" in key.lower() and _hex64(value):
            result.add(str(value).lower())

    visit(payload)
    if not result:
        raise ContractError("prior registry contains no explicit orbit hashes")
    return result


def build_root_bundles(
    *,
    split_counts: Mapping[str, int] | None = None,
    split_seeds: Mapping[str, int],
    prior_orbits: Iterable[str] = (),
) -> tuple[RootBundle, ...]:
    counts = dict(DEFAULT_SPLIT_COUNTS if split_counts is None else split_counts)
    seeds = dict(split_seeds)
    if set(counts) - set(SPLIT_ORDER) or set(counts) != set(seeds):
        raise ContractError("split counts/seeds differ")
    if any(isinstance(value, bool) or int(value) < 0 for value in counts.values()):
        raise ContractError("split root counts must be non-negative integers")
    seen_layout = {str(value).lower() for value in prior_orbits}
    if any(not _hex64(value) for value in seen_layout):
        raise ContractError("prior orbit registry contains an invalid hash")
    seen_root: set[str] = set(seen_layout)
    accepted: list[RootBundle] = []
    for split in SPLIT_ORDER:
        if split not in counts:
            continue
        candidate_index = 0
        while sum(bundle.split == split for bundle in accepted) < int(counts[split]):
            root_index = sum(bundle.split == split for bundle in accepted)
            if candidate_index >= max(20_000, int(counts[split]) * 2_000):
                raise ContractError(f"could not construct enough valid roots for {split}")
            try:
                bundle = _candidate_bundle(
                    split=split,
                    root_index=root_index,
                    candidate_index=candidate_index,
                    split_seed=int(seeds[split]),
                    seen_layout_orbits=seen_layout,
                    seen_root_orbits=seen_root,
                )
            except (ContractError, ValueError):
                candidate_index += 1
                continue
            accepted.append(bundle)
            seen_layout.update(bundle.layout_orbits.values())
            seen_root.add(bundle.combined_orbit)
            candidate_index += 1
    return tuple(accepted)


class _FrameStore:
    def __init__(self, output: Path) -> None:
        self.output = output
        self.rows: dict[str, dict[str, Any]] = {}

    def add(
        self,
        spec: WorldSpec,
        state: WorldState,
        *,
        split: str,
        usage: Mapping[str, Any],
    ) -> str:
        identity = state_identity(spec, state)
        frame_id = f"j8f_{identity[:32]}"
        if frame_id in self.rows:
            existing = self.rows[frame_id]
            if (
                existing["world_spec"] != spec.to_dict()
                or existing["state"] != state.to_dict()
                or existing["split"] != split
            ):
                raise ContractError("one frame identity maps to different semantics")
            existing["usages"].append(dict(usage))
            return frame_id
        rgb, png = render_png(spec, state, renderer=RENDERER, resolution=RESOLUTION)
        visual_audit = _visual_audit(spec, state, rgb)
        if visual_audit.get("pass") is not True:
            raise ContractError("renderer audit did not pass")
        png_sha = sha256_bytes(png)
        path = self.output / "images" / f"{png_sha}.png"
        if not path.exists():
            write_bytes(path, png)
        elif sha256_file(path) != png_sha:
            raise ContractError("existing frame asset hash differs")
        row = {
            "schema_version": 1,
            "frame_id": frame_id,
            "split": split,
            "image_path": f"images/{png_sha}.png",
            "png_sha256": png_sha,
            "pixel_sha256": sha256_bytes(rgb),
            "renderer": RENDERER,
            "resolution": RESOLUTION,
            "visual_audit": visual_audit,
            "world_spec": spec.to_dict(),
            "state": state.to_dict(),
            "usages": [dict(usage)],
        }
        self.rows[frame_id] = row
        return frame_id


def _visual_audit(spec: WorldSpec, state: WorldState, rgb: bytes) -> dict[str, Any]:
    """Handle the unavoidable, explicit occlusion when the agent crosses a door."""

    try:
        return audit_rendered_state(
            spec,
            state,
            rgb,
            renderer=RENDERER,
            resolution=RESOLUTION,
        )
    except ValueError:
        occupied_door = spec.door_at(state.agent)
        if occupied_door is None or not state.door_open(occupied_door):
            raise
        agent = agent_position_report(rgb, resolution=RESOLUTION)
        if agent["position"] != state.agent:
            raise ContractError("door-occluded frame has the wrong agent position")
        blocked = (
            set(spec.walls)
            | set(spec.switch_map.values())
            | set(spec.door_map.values())
            | {spec.goal}
        )
        proxy_position = next(
            (position for position in _interior() if position not in blocked), None
        )
        if proxy_position is None:
            raise ContractError("no free cell exists for the door occlusion audit")
        proxy = state.with_agent(proxy_position, terminated=False)
        proxy_rgb, _ = render_png(spec, proxy, renderer=RENDERER, resolution=RESOLUTION)
        proxy_audit = audit_rendered_state(
            spec,
            proxy,
            proxy_rgb,
            renderer=RENDERER,
            resolution=RESOLUTION,
        )
        if proxy_audit.get("pass") is not True:
            raise ContractError("door occlusion proxy audit did not pass")
        return {
            "pass": True,
            "agent_position": state.agent.to_dict(),
            "occupied_open_door": occupied_door.value,
            "occupied_door_state_static_recoverable": False,
            "unoccluded_proxy_audit": proxy_audit,
        }


def _opaque_id(prefix: str, value: Mapping[str, Any]) -> str:
    return f"{prefix}_{sha256_json(value)[:24]}"


def _root_material(
    bundle: RootBundle, store: _FrameStore
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    public_rows: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    role_payload: dict[str, Any] = {}
    for role in ROLE_ORDER:
        spec, task = bundle.specs[role], bundle.tasks[role]
        rules_payload: dict[str, Any] = {}
        for rule in ALL_RULES:
            rule_id = rule.config_id.value
            task_id = _opaque_id(
                "j8t",
                {"root_id": bundle.root_id, "role": role, "rule_id": rule_id},
            )
            support_states = support_history(spec, rule, bundle.support_switch)
            support_ids = [
                store.add(
                    spec,
                    state,
                    split=bundle.split,
                    usage={
                        "root_id": bundle.root_id,
                        "task_id": task_id,
                        "role": role,
                        "rule_id": rule_id,
                        "sequence": "support",
                        "index": index,
                    },
                )
                for index, state in enumerate(support_states)
            ]
            validation = bundle.validation[role]["rules"][rule_id]
            plan = tuple(parse_action(value) for value in validation["gold_plan"])
            query_states = replay_task(spec, task, rule, plan)
            if not task_success(query_states[-1], task):
                raise ContractError("stored gold query path does not finish")
            query_ids = [
                store.add(
                    spec,
                    state.world,
                    split=bundle.split,
                    usage={
                        "root_id": bundle.root_id,
                        "task_id": task_id,
                        "role": role,
                        "rule_id": rule_id,
                        "sequence": "query",
                        "index": index,
                    },
                )
                for index, state in enumerate(query_states)
            ]
            decisions: dict[str, Any] = {}
            for decision_type in DECISION_ORDER:
                index = int(validation["decision_indices"][decision_type])
                if not 0 <= index < len(plan):
                    raise ContractError("decision index lies outside gold path")
                sample_id = _opaque_id(
                    "j8d",
                    {
                        "task_id": task_id,
                        "decision_type": decision_type,
                        "decision_index": index,
                    },
                )
                public = {
                    "schema_version": 1,
                    "sample_id": sample_id,
                    "task_id": task_id,
                    "split": bundle.split,
                    "support": {
                        "frame_ids": support_ids,
                        "actions": [Action.INTERACT.value, Action.INTERACT.value],
                    },
                    "query": {
                        "frame_ids": query_ids[: index + 1],
                        "actions_so_far": [value.value for value in plan[:index]],
                    },
                    "objective": task.public_objective(),
                    "candidate_actions": [value.value for value in ACTION_ORDER],
                }
                private = {
                    "schema_version": 1,
                    "sample_id": sample_id,
                    "task_id": task_id,
                    "root_id": bundle.root_id,
                    "split": bundle.split,
                    "role": role,
                    "gold_rule_id": rule_id,
                    "decision_type": decision_type,
                    "decision_index": index,
                    "gold_action": plan[index].value,
                }
                public_rows.append(public)
                private_rows.append(private)
                decisions[decision_type] = {
                    "sample_id": sample_id,
                    "decision_index": index,
                    "gold_action": plan[index].value,
                }
            rules_payload[rule_id] = {
                "task_id": task_id,
                "support_frame_ids": support_ids,
                "support_actions": [Action.INTERACT.value, Action.INTERACT.value],
                "query_frame_ids": query_ids,
                **validation,
                "decisions": decisions,
            }
        role_payload[role] = {
            "world_spec": spec.to_dict(),
            "task_spec": task.to_dict(),
            "d4_transform": int(bundle.d4_transforms[role]),
            "layout_orbit_hash": bundle.layout_orbits[role],
            "factor_probe": bundle.validation[role]["factor_probe"],
            "factor_transfer": bundle.validation[role]["factor_transfer"],
            "rules": rules_payload,
        }
    root_row = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "root_id": bundle.root_id,
        "split": bundle.split,
        "root_index": bundle.root_index,
        "candidate_index": bundle.candidate_index,
        "support_switch": bundle.support_switch.value,
        "combined_root_orbit_hash": bundle.combined_orbit,
        "roles": role_payload,
    }
    return root_row, public_rows, private_rows


def _assert_public_safe(row: Mapping[str, Any]) -> None:
    forbidden_keys = {
        "root_id",
        "role",
        "rule_id",
        "gold_rule_id",
        "gold_action",
        "target_action",
        "decision_type",
        "decision_index",
        "task_state",
        "red_interactions",
        "blue_interactions",
    }

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            if set(value) & forbidden_keys:
                raise ContractError("public task contains a private field")
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str) and value in {"C0", "C1", "C2", "C3"}:
            raise ContractError("public task contains a rule class label")

    visit(row)


def prepare_data(
    output_dir: str | Path,
    *,
    prior_registry: str | Path | None = None,
    split_counts: Mapping[str, int] | None = None,
    split_seeds: Mapping[str, int] | None = None,
    experiment_config: str | Path | None = None,
) -> dict[str, Any]:
    output = refuse_nonempty_directory(output_dir)
    loaded_config: Mapping[str, Any] | None = None
    if experiment_config is not None or split_counts is None or split_seeds is None:
        config_path = (
            Path(experiment_config)
            if experiment_config is not None
            else Path(__file__).resolve().parents[2] / "config" / "experiment.json"
        )
        loaded_config = load_config(config_path)
        data_config = loaded_config.get("data")
        if not isinstance(data_config, Mapping):
            raise ContractError("generation config lacks data settings")
        registered_counts = data_config.get("root_counts")
        registered_seeds = data_config.get("split_seeds")
        if split_counts is not None and dict(split_counts) != registered_counts:
            raise ContractError("explicit root counts differ from the registered config")
        if split_seeds is not None and dict(split_seeds) != registered_seeds:
            raise ContractError("explicit split seeds differ from the registered config")
        split_counts = registered_counts
        split_seeds = registered_seeds
    if not isinstance(split_counts, Mapping) or not isinstance(split_seeds, Mapping):
        raise ContractError(
            "root counts and split seeds must be supplied by the experiment config"
        )
    counts = {str(key): int(value) for key, value in split_counts.items()}
    seeds = {str(key): int(value) for key, value in split_seeds.items()}
    if set(counts) <= set(seeds):
        seeds = {split: seeds[split] for split in counts}
    if counts == DEFAULT_SPLIT_COUNTS:
        if loaded_config is None:
            loaded_config = load_config(
                Path(__file__).resolve().parents[2] / "config" / "experiment.json"
            )
        prior_contract = loaded_config["data"]["prior_semantic_orbit_registry"]
        registered_prior = Path(__file__).resolve().parents[2] / str(prior_contract["file"])
        if prior_registry is None:
            prior_registry = registered_prior
        if (
            sha256_file(prior_registry) != prior_contract["sha256"]
            or len(load_prior_orbits(prior_registry)) != prior_contract["unique_orbit_count"]
        ):
            raise ContractError("formal J8 prior semantic-orbit registry differs")
    prior = load_prior_orbits(prior_registry)
    bundles = build_root_bundles(
        split_counts=counts,
        split_seeds=seeds,
        prior_orbits=prior,
    )
    store = _FrameStore(output)
    roots_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tasks_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    private_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for bundle in bundles:
        root, tasks, private = _root_material(bundle, store)
        roots_by_split[bundle.split].append(root)
        tasks_by_split[bundle.split].extend(tasks)
        private_by_split[bundle.split].extend(private)
    files: dict[str, str] = {}
    for split in SPLIT_ORDER:
        if split not in counts:
            continue
        roots = sorted(roots_by_split[split], key=lambda row: int(row["root_index"]))
        tasks = sorted(tasks_by_split[split], key=lambda row: str(row["sample_id"]))
        private = sorted(private_by_split[split], key=lambda row: str(row["sample_id"]))
        for row in tasks:
            _assert_public_safe(row)
        frames = sorted(
            (row for row in store.rows.values() if row["split"] == split),
            key=lambda row: str(row["frame_id"]),
        )
        paths = {
            "roots": output / "roots" / f"{split}.jsonl",
            "tasks": output / "tasks" / f"{split}.jsonl",
            "private": output / "private" / f"{split}.jsonl",
            "frames": output / "frames" / f"{split}.jsonl",
        }
        write_jsonl(paths["roots"], roots)
        write_jsonl(paths["tasks"], tasks)
        write_jsonl(paths["private"], private)
        write_jsonl(paths["frames"], frames)
        files.update(
            {f"{kind}_{split}_sha256": sha256_file(path) for kind, path in paths.items()}
        )
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split_root_counts": {key: int(value) for key, value in counts.items()},
        "split_seeds": {key: int(value) for key, value in seeds.items()},
        "roots": len(bundles),
        "public_decisions": sum(len(rows) for rows in tasks_by_split.values()),
        "decisions_per_root": 16,
        "roles_per_root": 2,
        "rules_per_role": 4,
        "decisions_per_task": 2,
        "renderer": RENDERER,
        "resolution": RESOLUTION,
        "prior_registry_sha256": (
            sha256_file(prior_registry) if prior_registry is not None else None
        ),
        "prior_orbit_count": len(prior),
        "manifest_sha256": dict(sorted(files.items())),
        "performance_gate": None,
    }
    write_json(output / "receipt.json", receipt)
    audit = audit_data(output, prior_registry=prior_registry)
    write_json(output / "audit.json", audit)
    write_json(
        output / "validation_receipt.json",
        {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "data_receipt_sha256": sha256_file(output / "receipt.json"),
            "audit_sha256": sha256_file(output / "audit.json"),
            "audit_status": audit.get("status"),
            "performance_gate": None,
        },
    )
    return receipt


def _task_instruction(objective: Mapping[str, Any]) -> str:
    interactions = objective.get("minimum_switch_interactions")
    doors = objective.get("required_final_doors")
    if (
        objective.get("must_reach_goal") is not True
        or not isinstance(interactions, Mapping)
        or set(interactions) != {"red", "blue"}
        or not isinstance(doors, Mapping)
        or set(doors) != {"red", "blue"}
    ):
        raise ContractError("public objective differs from the registered task schema")
    red_count, blue_count = interactions["red"], interactions["blue"]
    if (red_count, blue_count, doors["red"], doors["blue"]) == (0, 0, None, None):
        return "Reach the visible goal."
    if (red_count, blue_count, doors["red"], doors["blue"]) == (2, 2, True, True):
        return (
            "Interact with each colored switch at least twice, leave both colored "
            "doors open, and then reach the visible goal."
        )
    raise ContractError("public objective is outside the two registered task roles")


def _training_record_rows(
    data_dir: str | Path, splits: Sequence[str] | None
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    root = Path(data_dir)
    receipt = read_json(root / "receipt.json")
    if receipt.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("data receipt protocol differs")
    available = tuple(str(value) for value in receipt["split_root_counts"])
    requested = tuple(available if splits is None else splits)
    if not requested or len(set(requested)) != len(requested):
        raise ContractError("training record splits are empty or duplicated")
    if set(requested) - set(available):
        raise ContractError("training record request names an unavailable split")
    result: list[dict[str, Any]] = []
    for split in requested:
        task_path = root / "tasks" / f"{split}.jsonl"
        private_path = root / "private" / f"{split}.jsonl"
        hashes = receipt.get("manifest_sha256")
        if (
            not isinstance(hashes, Mapping)
            or hashes.get(f"tasks_{split}_sha256") != sha256_file(task_path)
            or hashes.get(f"private_{split}_sha256") != sha256_file(private_path)
        ):
            raise ContractError("record source differs from the data receipt")
        public = read_jsonl(task_path)
        private = read_jsonl(private_path)
        public_by_id = {str(row["sample_id"]): row for row in public}
        private_by_id = {str(row["sample_id"]): row for row in private}
        if (
            len(public_by_id) != len(public)
            or len(private_by_id) != len(private)
            or set(public_by_id) != set(private_by_id)
        ):
            raise ContractError("public/private join identity differs")
        for sample_id in sorted(public_by_id):
            task_row = public_by_id[sample_id]
            label = private_by_id[sample_id]
            if task_row["task_id"] != label["task_id"] or task_row["split"] != split:
                raise ContractError("public/private task identity differs")
            query = task_row["query"]
            support = task_row["support"]
            if int(label["decision_index"]) != len(query["actions_so_far"]):
                raise ContractError("joined decision index differs from query prefix")
            result.append(
                {
                    "sample_id": sample_id,
                    "root_id": str(label["root_id"]),
                    "scenario_id": str(label["task_id"]),
                    "split": split,
                    "decision_index": int(label["decision_index"]),
                    "support_frame_ids": list(support["frame_ids"]),
                    "support_actions": list(support["actions"]),
                    "query_frame_ids": list(query["frame_ids"]),
                    "query_actions": list(query["actions_so_far"]),
                    "task_instruction": _task_instruction(task_row["objective"]),
                    "target_action": str(label["gold_action"]),
                }
            )
    if len({row["sample_id"] for row in result}) != len(result):
        raise ContractError("joined training records contain duplicate sample IDs")
    return result, requested


def prepare_training_records(
    data_dir: str | Path,
    output_path: str | Path,
    *,
    splits: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Join routing labels only at the loader boundary.

    The resulting records match :class:`datasets.DecisionRecord`.  Its renderer
    exposes only the instruction and latent/action histories; ``root_id``,
    ``scenario_id`` and ``target_action`` remain pairing/loss metadata.
    """

    result, requested = _training_record_rows(data_dir, splits)
    write_jsonl(output_path, result)
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "records": len(result),
        "splits": list(requested),
        "records_sha256": sha256_file(output_path),
        "model_visible_private_fields": [],
    }


def audit_training_records(
    data_dir: str | Path,
    records_path: str | Path,
    *,
    split: str,
) -> dict[str, Any]:
    """Prove that a split-specific record file is the deterministic official join."""

    expected, requested = _training_record_rows(data_dir, [split])
    observed = read_jsonl(records_path)
    if observed != expected:
        raise ContractError("decision records are not the official deterministic data join")
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split": requested[0],
        "records": len(observed),
        "records_sha256": sha256_file(records_path),
        "data_receipt_sha256": sha256_file(Path(data_dir) / "receipt.json"),
        "valid": True,
    }


def _rollout_scenario_rows(data_dir: str | Path, split: str) -> list[dict[str, Any]]:
    root = Path(data_dir)
    receipt = read_json(root / "receipt.json")
    if receipt.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("rollout data receipt protocol differs")
    counts = receipt.get("split_root_counts", {})
    if not isinstance(counts, Mapping) or split not in counts:
        raise ContractError("rollout split is unavailable")
    roots_path = root / "roots" / f"{split}.jsonl"
    hashes = receipt.get("manifest_sha256")
    if not isinstance(hashes, Mapping) or hashes.get(f"roots_{split}_sha256") != sha256_file(
        roots_path
    ):
        raise ContractError("rollout root source differs from the data receipt")
    rows: list[dict[str, Any]] = []
    for root_row in read_jsonl(roots_path):
        for role in ROLE_ORDER:
            role_payload = root_row["roles"][role]
            objective = TaskSpec.from_mapping(role_payload["task_spec"]).public_objective()
            for rule in ALL_RULES:
                rule_id = rule.config_id.value
                rule_payload = role_payload["rules"][rule_id]
                rows.append(
                    {
                        "schema_version": 1,
                        "protocol_id": PROTOCOL_ID,
                        "split": split,
                        "task_id": str(rule_payload["task_id"]),
                        "scenario_id": str(rule_payload["task_id"]),
                        "root_id": str(root_row["root_id"]),
                        "role": role,
                        "rule_id": rule_id,
                        "world_spec": role_payload["world_spec"],
                        "task_spec": role_payload["task_spec"],
                        "public_task_instruction": _task_instruction(objective),
                        "support_frame_ids": list(rule_payload["support_frame_ids"]),
                        "support_actions": list(rule_payload["support_actions"]),
                        "initial_query_frame_id": str(rule_payload["query_frame_ids"][0]),
                        "action_cap": int(rule_payload["gold_shortest_actions"]) + 8,
                    }
                )
    expected = int(counts[split]) * len(ROLE_ORDER) * len(ALL_RULES)
    if len(rows) != expected or len({row["task_id"] for row in rows}) != expected:
        raise ContractError("rollout scenario denominator differs")
    return rows


def prepare_rollout_scenarios(
    data_dir: str | Path,
    split: str,
    output_path: str | Path,
) -> dict[str, Any]:
    """Export the private environment panel without exposing it to the policy."""

    rows = _rollout_scenario_rows(data_dir, split)
    write_jsonl(output_path, rows)
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "scenarios": len(rows),
        "roots": len({str(row["root_id"]) for row in rows}),
        "scenarios_sha256": sha256_file(output_path),
        "private_environment_only": True,
        "performance_gate": None,
    }


def audit_rollout_scenarios(
    data_dir: str | Path,
    split: str,
    scenarios_path: str | Path,
) -> dict[str, Any]:
    """Verify a rollout panel is the exact deterministic export from J8 data."""

    expected = _rollout_scenario_rows(data_dir, split)
    observed = read_jsonl(scenarios_path)
    if observed != expected:
        raise ContractError("rollout scenarios are not the official deterministic export")
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "split": split,
        "scenarios": len(observed),
        "roots": len({str(row["root_id"]) for row in observed}),
        "scenarios_sha256": sha256_file(scenarios_path),
        "data_receipt_sha256": sha256_file(Path(data_dir) / "receipt.json"),
        "valid": True,
    }


def _frame_index(data_root: Path, split: str) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(data_root / "frames" / f"{split}.jsonl")
    result = {str(row["frame_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ContractError("frame manifest contains duplicate frame IDs")
    return result


def _audit_frame(data_root: Path, row: Mapping[str, Any]) -> None:
    spec = parse_spec(row["world_spec"])
    state = parse_state(row["state"])
    path = data_root / str(row["image_path"])
    if not path.is_file() or sha256_file(path) != row["png_sha256"]:
        raise ContractError("rendered PNG is missing or changed")
    rgb, png = render_png(spec, state, renderer=RENDERER, resolution=RESOLUTION)
    if sha256_bytes(png) != row["png_sha256"] or sha256_bytes(rgb) != row["pixel_sha256"]:
        raise ContractError("frame cannot be deterministically rerendered")
    visual_audit = _visual_audit(spec, state, rgb)
    if visual_audit.get("pass") is not True or visual_audit != row.get("visual_audit"):
        raise ContractError("rerendered frame fails visual semantics")


def audit_data(
    data_dir: str | Path,
    *,
    prior_registry: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(data_dir)
    receipt = read_json(root / "receipt.json")
    if receipt.get("protocol_id") != PROTOCOL_ID:
        raise ContractError("data receipt protocol differs")
    counts = {str(key): int(value) for key, value in receipt["split_root_counts"].items()}
    prior = load_prior_orbits(prior_registry)
    if len(prior) != int(receipt["prior_orbit_count"]):
        raise ContractError("prior orbit registry count differs")
    expected_prior_hash = receipt.get("prior_registry_sha256")
    observed_prior_hash = sha256_file(prior_registry) if prior_registry is not None else None
    if expected_prior_hash != observed_prior_hash:
        raise ContractError("prior orbit registry content differs")
    seen_layout = set(prior)
    seen_root: set[str] = set(prior)
    total_tasks = 0
    total_frames = 0
    split_root_ids: dict[str, set[str]] = {}
    png_splits: dict[str, set[str]] = defaultdict(set)
    move_target_distribution: dict[str, Counter[str]] = defaultdict(Counter)
    d4_transform_distribution: dict[str, dict[str, Counter[int]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for split in SPLIT_ORDER:
        if split not in counts:
            continue
        roots = read_jsonl(root / "roots" / f"{split}.jsonl")
        tasks = read_jsonl(root / "tasks" / f"{split}.jsonl")
        private = read_jsonl(root / "private" / f"{split}.jsonl")
        frames = _frame_index(root, split)
        if len(roots) != counts[split] or len(tasks) != counts[split] * 16:
            raise ContractError("split root or fixed decision denominator differs")
        if len(private) != len(tasks):
            raise ContractError("public/private decision denominators differ")
        root_ids = {str(row["root_id"]) for row in roots}
        if len(root_ids) != len(roots):
            raise ContractError("duplicate root IDs")
        split_root_ids[split] = root_ids
        task_by_sample = {str(row["sample_id"]): row for row in tasks}
        private_by_sample = {str(row["sample_id"]): row for row in private}
        if len(task_by_sample) != len(tasks) or set(task_by_sample) != set(private_by_sample):
            raise ContractError("decision sample identity differs")
        for row in tasks:
            _assert_public_safe(row)
        for frame in frames.values():
            if frame.get("split") != split:
                raise ContractError("frame split differs")
            _audit_frame(root, frame)
            png_splits[str(frame["png_sha256"])].add(split)
        for root_row in roots:
            if root_row.get("protocol_id") != PROTOCOL_ID or root_row.get("split") != split:
                raise ContractError("root identity differs")
            if set(root_row.get("roles", {})) != set(ROLE_ORDER):
                raise ContractError("root role set differs")
            specs = {
                role: parse_spec(root_row["roles"][role]["world_spec"]) for role in ROLE_ORDER
            }
            layout = {role: semantic_orbit_hash(specs[role]) for role in ROLE_ORDER}
            combined = root_orbit_hash(specs)
            if (
                layout
                != {role: root_row["roles"][role]["layout_orbit_hash"] for role in ROLE_ORDER}
                or combined != root_row["combined_root_orbit_hash"]
            ):
                raise ContractError("stored root orbit cannot be recomputed")
            if set(layout.values()) & seen_layout or combined in seen_root:
                raise ContractError("D4/color orbit overlaps a prior or another split")
            seen_layout.update(layout.values())
            seen_root.add(combined)
            support_color = Color(str(root_row["support_switch"]))
            root_private = [row for row in private if row["root_id"] == root_row["root_id"]]
            if len(root_private) != 16:
                raise ContractError("root does not contain the fixed 16 decisions")
            for role in ROLE_ORDER:
                payload = root_row["roles"][role]
                transform = payload.get("d4_transform")
                if (
                    isinstance(transform, bool)
                    or not isinstance(transform, int)
                    or not 0 <= transform < 8
                ):
                    raise ContractError("stored D4 orientation differs")
                d4_transform_distribution[split][role][transform] += 1
                spec = specs[role]
                task = TaskSpec.from_mapping(payload["task_spec"])
                if payload["factor_probe"] != factor_discriminative_probe(
                    spec, task, max_actions=MAX_PLAN_ACTIONS
                ):
                    raise ContractError("factor-discriminative quartet audit differs")
                if payload["factor_transfer"] != factor_transfer_audit(
                    spec, task, max_actions=MAX_PLAN_ACTIONS
                ):
                    raise ContractError("factor gold-plan transfer audit differs")
                if set(payload["rules"]) != {rule.config_id.value for rule in ALL_RULES}:
                    raise ContractError("root rule quartet differs")
                for rule_id, rule_payload in payload["rules"].items():
                    rule = rule_from_id(rule_id)
                    validation = validate_task_for_rule(
                        spec,
                        task,
                        rule,
                        min_actions=MIN_PLAN_ACTIONS,
                        max_actions=MAX_PLAN_ACTIONS,
                    )
                    for key in (
                        "gold_plan",
                        "gold_shortest_actions",
                        "factor_flip_rule_id",
                        "factor_flip_plan",
                        "factor_flip_objective_success",
                        "other_field_flip_rule_id",
                        "other_field_flip_plan",
                        "other_field_flip_operational_success",
                        "decision_indices",
                    ):
                        if validation[key] != rule_payload[key]:
                            raise ContractError("stored task validation differs from replay")
                    support = support_history(spec, rule, support_color)
                    support_rows = [
                        frames[str(value)] for value in rule_payload["support_frame_ids"]
                    ]
                    if [parse_state(value["state"]) for value in support_rows] != list(support):
                        raise ContractError("support frame sequence differs from replay")
                    plan = tuple(parse_action(value) for value in rule_payload["gold_plan"])
                    query_states = replay_task(spec, task, rule, plan)
                    query_rows = [
                        frames[str(value)] for value in rule_payload["query_frame_ids"]
                    ]
                    if [parse_state(value["state"]) for value in query_rows] != [
                        state.world for state in query_states
                    ]:
                        raise ContractError("query frames differ from full TaskState replay")
                    task_id = str(rule_payload["task_id"])
                    selected = [row for row in root_private if row["task_id"] == task_id]
                    if {row["decision_type"] for row in selected} != set(DECISION_ORDER):
                        raise ContractError("task lacks canonical MOVE/INTERACT decisions")
                    for label in selected:
                        public = task_by_sample[str(label["sample_id"])]
                        index = int(label["decision_index"])
                        if (
                            label["gold_action"] != plan[index].value
                            or public["support"]["frame_ids"]
                            != rule_payload["support_frame_ids"]
                            or public["query"]["frame_ids"]
                            != rule_payload["query_frame_ids"][: index + 1]
                            or public["query"]["actions_so_far"]
                            != [value.value for value in plan[:index]]
                        ):
                            raise ContractError("decision prefix/target differs from replay")
                        optimal = optimal_first_action_set(
                            spec,
                            task,
                            rule,
                            start=query_states[index],
                            max_actions=MAX_PLAN_ACTIONS,
                        )
                        if optimal != (plan[index],):
                            raise ContractError(
                                "registered decision does not have one unique gold action"
                            )
                        if label["decision_type"] == "move":
                            if plan[index] not in MOVE_ACTIONS:
                                raise ContractError("MOVE decision target is not a movement")
                            move_target_distribution[split][plan[index].value] += 1
                        # This is the critical response-count check: the private
                        # TaskState counters are reconstructed only from the full
                        # observed action prefix, never supplied as model text.
                        prefix_states = replay_task(spec, task, rule, plan[:index])
                        if prefix_states[-1] != query_states[index]:
                            raise ContractError("query prefix cannot recover TaskState")
        total_tasks += len(tasks)
        total_frames += len(frames)
        if sum(move_target_distribution[split].values()) != counts[split] * 8:
            raise ContractError("MOVE target distribution denominator differs")
    split_names = list(split_root_ids)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            if split_root_ids[left] & split_root_ids[right]:
                raise ContractError("root IDs overlap across splits")
    reused_pngs = {
        digest: sorted(splits) for digest, splits in png_splits.items() if len(splits) > 1
    }
    if reused_pngs:
        raise ContractError(
            f"exact rendered PNGs overlap across splits: {len(reused_pngs)} hashes"
        )
    expected_manifest = receipt.get("manifest_sha256", {})
    for split in SPLIT_ORDER:
        if split not in counts:
            continue
        for kind in ("roots", "tasks", "private", "frames"):
            path = root / kind / f"{split}.jsonl"
            if expected_manifest.get(f"{kind}_{split}_sha256") != sha256_file(path):
                raise ContractError("manifest hash differs from receipt")
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "status": "pass",
        "roots": sum(counts.values()),
        "public_decisions": total_tasks,
        "unique_frames": total_frames,
        "split_root_counts": counts,
        "d4_and_color_orbit_disjoint": True,
        "exact_rendered_images_disjoint_across_splits": True,
        "support_unique_rule_replay": True,
        "query_task_state_prefix_replay": True,
        "mapping_factor_has_matched_state_optimal_action_difference": True,
        "response_factor_probe_mode": "matched_initial_state_fallback",
        "factor_gold_plan_transfer_has_failure_per_edge": True,
        "registered_decisions_have_unique_gold_action": True,
        "move_target_distribution": {
            split: dict(sorted(move_target_distribution[split].items())) for split in counts
        },
        "d4_transform_distribution": {
            split: {
                role: {
                    str(transform): count
                    for transform, count in sorted(
                        d4_transform_distribution[split][role].items()
                    )
                }
                for role in ROLE_ORDER
            }
            for split in counts
        },
        "public_label_leakage": False,
        "performance_gate": None,
    }
