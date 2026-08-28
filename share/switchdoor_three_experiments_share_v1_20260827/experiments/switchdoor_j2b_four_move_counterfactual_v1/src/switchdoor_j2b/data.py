from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from .common import (
    ContractError,
    experiment_root,
    load_config,
    paths,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .dependency import (
    bootstrap_j1,
    prior_data_roots,
    verify_dependencies,
)


MOVE_ACTIONS = ("move_up", "move_down", "move_left", "move_right")
MOVE_DELTAS = {
    "move_up": (-1, 0),
    "move_down": (1, 0),
    "move_left": (0, -1),
    "move_right": (0, 1),
}


def assigned_cell(index: int) -> tuple[str, str]:
    """Frozen 2x4 factorial schedule, assigned before layout sampling."""
    direction = ("red_to_blue", "blue_to_red")[index % 2]
    rule = ("C0", "C1", "C2", "C3")[(index // 2) % 4]
    return direction, rule


def _visible_orbits(path: Path, j1_data: Any) -> set[str]:
    result: set[str] = set()
    for row in read_jsonl(path):
        explicit = row.get("visible_orbit_hash")
        if isinstance(explicit, str):
            result.add(explicit)
            continue
        payload = row.get("world_spec")
        if not isinstance(payload, Mapping):
            continue
        spec = j1_data.world_spec_from_dict(payload)
        spec.validate()
        result.add(j1_data.visual_orbit_hash(spec))
    return result


def prior_orbits(base: Path, j1_data: Any) -> set[str]:
    result: set[str] = set()
    files: list[Path] = []
    for dependency in prior_data_roots(base):
        files.extend(sorted((dependency / "data/roots").glob("*.jsonl")))
        files.extend(sorted((dependency / "data/layouts").glob("*.jsonl")))
    if not files:
        raise ContractError("no prior root/layout manifests found")
    for path in files:
        result.update(_visible_orbits(path, j1_data))
    return result


def prior_frame_ids(base: Path) -> set[str]:
    """Collect exact PNG identities where prior experiments expose them."""
    result: set[str] = set()
    for dependency in prior_data_roots(base):
        for path in sorted((dependency / "data/frames").glob("*.jsonl")):
            for row in read_jsonl(path):
                for key in ("frame_id", "png_sha256"):
                    value = row.get(key)
                    if isinstance(value, str):
                        result.add(value)
    return result


def _four_destinations(spec: Any, position: tuple[int, int]):
    forbidden = set(spec.walls) | {
        spec.red_switch,
        spec.blue_switch,
        spec.red_door,
        spec.blue_door,
        spec.goal,
        spec.agent_start,
    }
    result: dict[str, tuple[int, int]] = {}
    for action, (dr, dc) in MOVE_DELTAS.items():
        destination = position[0] + dr, position[1] + dc
        if not spec.in_bounds(destination) or destination in forbidden:
            return None
        result[action] = destination
    if len(set(result.values())) != 4:
        raise ContractError("four geometric destinations are not distinct")
    return result


def generate_roots(*, base: Path | None = None) -> list[dict[str, Any]]:
    root = experiment_root() if base is None else base
    from .freeze import verify_freeze

    verify_freeze(root)
    config = load_config(root)
    j1_data, _, _ = bootstrap_j1(root)
    count = int(config["data"]["root_count"])
    seed = int(config["data"]["generation_seed"])
    rng = random.Random(seed)
    forbidden = prior_orbits(root, j1_data)
    records: list[dict[str, Any]] = []
    attempts = 0
    while len(records) < count:
        attempts += 1
        if attempts > count * 5000:
            raise ContractError("could not sample enough eligible J2b roots")
        index = len(records)
        direction, rule_id = assigned_cell(index)
        spec = j1_data._sample_spec(rng, int(config["data"]["grid_size"]))
        try:
            spec.validate()
        except ValueError:
            continue
        red_path = j1_data._movement_path(spec, spec.red_switch)
        blue_path = j1_data._movement_path(spec, spec.blue_switch)
        if red_path is None or blue_path is None:
            continue
        query = (
            spec.blue_switch
            if direction == "red_to_blue"
            else spec.red_switch
        )
        destinations = _four_destinations(spec, query)
        if destinations is None:
            continue
        orbit = j1_data.visual_orbit_hash(spec)
        if orbit in forbidden:
            continue
        forbidden.add(orbit)
        records.append(
            {
                "schema_version": 1,
                "split": "confirmation",
                "root_id": f"j2b_confirmation_{index:04d}_{orbit[:12]}",
                "generation_index": index,
                "generation_seed": seed,
                "sampling_attempt_when_accepted": attempts,
                "visible_orbit_hash": orbit,
                "assigned_direction": direction,
                "assigned_rule_id": rule_id,
                "world_spec": j1_data.world_spec_to_dict(spec),
                "movement_only_paths": {
                    "red_switch": list(red_path),
                    "blue_switch": list(blue_path),
                },
                "query_move_destinations": {
                    key: list(value)
                    for key, value in sorted(destinations.items())
                },
            }
        )
    write_jsonl(paths(root)["roots"] / "confirmation.jsonl", records)
    return records


def _compatible_rules(
    j1_data: Any,
    spec: Any,
    states: Sequence[Any],
) -> list[str]:
    result: list[str] = []
    for rule in j1_data.RULES:
        current = states[0]
        valid = True
        for observed in states[1:]:
            current = j1_data.step(
                spec, current, j1_data.Action.INTERACT, rule
            )
            if current != observed:
                valid = False
                break
        if valid:
            result.append(rule.rule_id)
    return result


def build_confirmation(*, base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root)
    j1_data, _, _ = bootstrap_j1(root)
    roots = generate_roots(base=root)
    expected = int(config["data"]["root_count"])
    if len(roots) != expected:
        raise ContractError("confirmation root denominator differs")
    frame_rows: dict[str, dict[str, Any]] = {}
    state_cache: dict[tuple[str, Any, bool, bool, bool], str] = {}
    episode_rows: list[dict[str, Any]] = []
    rendered = 0
    full_audits: set[tuple[str, bool, bool]] = set()

    def ensure_frame(spec: Any, state: Any, root_id: str) -> str:
        nonlocal rendered
        j1_data.validate_state(spec, state)
        key = (
            root_id,
            state.agent,
            state.red_door_open,
            state.blue_door_open,
            state.terminated,
        )
        cached = state_cache.get(key)
        if cached is not None:
            return cached
        observation = j1_data.render_true_observation(
            spec,
            state,
            renderer=str(config["data"]["renderer"]),
            resolution=int(config["data"]["render_resolution"]),
        )
        resolution = int(config["data"]["render_resolution"])
        j1_data._fast_pixel_audit(
            spec, state, observation.raw_rgb, resolution=resolution
        )
        location = (
            "red_switch"
            if state.agent == spec.red_switch
            else "blue_switch"
            if state.agent == spec.blue_switch
            else "floor"
        )
        semantic_type = (
            location,
            state.red_door_open,
            state.blue_door_open,
        )
        if semantic_type not in full_audits:
            j1_data.audit_rendered_state(
                j1_data.oracle_spec_to_render_spec(spec),
                j1_data.oracle_state_to_render_state(state),
                observation.raw_rgb,
                renderer=str(config["data"]["renderer"]),
                resolution=resolution,
            )
            full_audits.add(semantic_type)
        png_sha = j1_data.sha256_bytes(observation.png)
        frame_id = png_sha
        relative = (
            Path("data/images/confirmation") / f"{frame_id}.png"
        )
        destination = root / relative
        if destination.exists():
            raise ContractError("unexpected pre-existing confirmation PNG")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".png.tmp")
        temporary.write_bytes(observation.png)
        temporary.replace(destination)
        rendered += 1
        fields = j1_data.true_seven_fields(spec, state)
        row = {
            "schema_version": 1,
            "split": "confirmation",
            "frame_id": frame_id,
            "root_id": root_id,
            "png_sha256": png_sha,
            "image_path": str(relative),
            "state": j1_data.state_to_dict(state),
            "seven_fields": fields,
        }
        previous = frame_rows.get(frame_id)
        if previous is not None:
            raise ContractError("duplicate PNG across fresh J2b roots")
        frame_rows[frame_id] = row
        state_cache[key] = frame_id
        return frame_id

    for root_row in roots:
        spec = j1_data.world_spec_from_dict(root_row["world_spec"])
        spec.validate()
        root_id = str(root_row["root_id"])
        direction = str(root_row["assigned_direction"])
        rule_id = str(root_row["assigned_rule_id"])
        rule = next(
            (value for value in j1_data.RULES if value.rule_id == rule_id),
            None,
        )
        if rule is None:
            raise ContractError("assigned rule does not exist")
        support_position = (
            spec.red_switch
            if direction == "red_to_blue"
            else spec.blue_switch
        )
        query_position = (
            spec.blue_switch
            if direction == "red_to_blue"
            else spec.red_switch
        )
        h0 = j1_data.WorldState(agent=support_position)
        h1 = j1_data.step(spec, h0, j1_data.Action.INTERACT, rule)
        h2 = j1_data.step(spec, h1, j1_data.Action.INTERACT, rule)
        compatible = _compatible_rules(j1_data, spec, (h0, h1, h2))
        if compatible != [rule_id]:
            raise ContractError("support history does not uniquely identify rule")
        q0 = j1_data.WorldState(agent=query_position)
        if q0.red_door_open or q0.blue_door_open or q0.terminated:
            raise ContractError("q0 is not the declared closed-door state")
        support_ids = [
            ensure_frame(spec, state, root_id) for state in (h0, h1, h2)
        ]
        current_id = ensure_frame(spec, q0, root_id)
        target_ids: dict[str, str] = {}
        target_states: dict[str, Any] = {}
        declared = {
            key: tuple(value)
            for key, value in root_row["query_move_destinations"].items()
        }
        for action_name in MOVE_ACTIONS:
            target = j1_data.step(
                spec, q0, j1_data.Action(action_name), rule
            )
            expected_position = declared[action_name]
            if target.agent != expected_position:
                raise ContractError("oracle MOVE did not reach declared neighbor")
            if (
                abs(target.agent[0] - q0.agent[0])
                + abs(target.agent[1] - q0.agent[1])
                != 1
            ):
                raise ContractError("MOVE did not travel exactly one cell")
            if (
                target.red_door_open != q0.red_door_open
                or target.blue_door_open != q0.blue_door_open
                or target.terminated
            ):
                raise ContractError("MOVE changed a door or terminated")
            target_states[action_name] = target
            target_ids[action_name] = ensure_frame(spec, target, root_id)
        if len({value.agent for value in target_states.values()}) != 4:
            raise ContractError("four oracle MOVE targets are not distinct")
        if len(set(target_ids.values())) != 4:
            raise ContractError("four MOVE target frames are not distinct")
        episode_rows.append(
            {
                "schema_version": 1,
                "split": "confirmation",
                "episode_id": f"{root_id}__{direction}__{rule_id}",
                "root_id": root_id,
                "direction": direction,
                "rule_id_scorer_only": rule_id,
                "reset_between_support_and_query": True,
                "support": [
                    {
                        "before_frame_id": support_ids[0],
                        "action": "interact",
                        "after_frame_id": support_ids[1],
                    },
                    {
                        "before_frame_id": support_ids[1],
                        "action": "interact",
                        "after_frame_id": support_ids[2],
                    },
                ],
                "query": {
                    "phase": 0,
                    "current_frame_id": current_id,
                    "move_target_frame_ids_by_action": dict(
                        sorted(target_ids.items())
                    ),
                },
                "compatible_rule_ids_scorer_only": compatible,
            }
        )
    if len(episode_rows) != expected:
        raise ContractError("confirmation episode denominator differs")
    schedule = Counter(
        (row["direction"], row["rule_id_scorer_only"])
        for row in episode_rows
    )
    quota = int(config["data"]["roots_per_direction_x_rule_cell"])
    expected_schedule = Counter(
        {
            (direction, rule): quota
            for direction in config["data"]["query_directions"]
            for rule in config["data"]["rule_ids"]
        }
    )
    if schedule != expected_schedule:
        raise ContractError("direction x rule schedule differs")
    write_jsonl(
        paths(root)["frames"] / "confirmation.jsonl",
        sorted(frame_rows.values(), key=lambda row: row["frame_id"]),
    )
    write_jsonl(
        paths(root)["episodes"] / "confirmation.jsonl",
        sorted(episode_rows, key=lambda row: row["episode_id"]),
    )
    summary = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "roots": expected,
        "episodes": expected,
        "action_quartets": expected,
        "real_move_rows": expected * 4,
        "unique_frames": len(frame_rows),
        "new_png_files_written": rendered,
        "direction_x_rule_counts": {
            f"{direction}__{rule}": schedule[(direction, rule)]
            for direction in config["data"]["query_directions"]
            for rule in config["data"]["rule_ids"]
        },
        "support_singleton_identification": True,
        "all_four_branches_share_support_and_current": True,
        "all_targets_generated_by_oracle_step": True,
        "all_moves_succeeded_and_targets_are_distinct": True,
        "renderer_pixel_audit": "pass_every_unique_frame",
        "performance_gate": None,
    }
    write_json(root / "data/audits/confirmation.json", summary)
    return summary


def prepare_confirmation(base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    from .freeze import verify_freeze

    verify_freeze(root)
    forbidden = [
        paths(root)["roots"] / "confirmation.jsonl",
        paths(root)["frames"] / "confirmation.jsonl",
        paths(root)["episodes"] / "confirmation.jsonl",
        paths(root)["evidence"],
    ]
    if any(path.exists() for path in forbidden) or paths(root)["images"].exists():
        raise ContractError("confirmation evidence already exists")
    result = build_confirmation(base=root)
    result["prior_orbit_overlap"] = verify_prior_isolation(root)
    return result


def verify_prior_isolation(base: Path | None = None) -> dict[str, int]:
    root = experiment_root() if base is None else base
    j1_data, _, _ = bootstrap_j1(root)
    current = {
        str(row["visible_orbit_hash"])
        for row in read_jsonl(paths(root)["roots"] / "confirmation.jsonl")
    }
    prior = prior_orbits(root, j1_data)
    overlap = current & prior
    if overlap:
        raise ContractError(f"J2b prior-orbit overlap: {len(overlap)}")
    current_frames = {
        str(row["frame_id"])
        for row in read_jsonl(paths(root)["frames"] / "confirmation.jsonl")
    }
    prior_frames = prior_frame_ids(root)
    frame_overlap = current_frames & prior_frames
    if frame_overlap:
        raise ContractError(
            f"J2b exact prior-PNG overlap: {len(frame_overlap)}"
        )
    return {
        "j2b_roots": len(current),
        "prior_unique_orbits": len(prior),
        "overlap": 0,
        "j2b_unique_frames": len(current_frames),
        "prior_exact_frame_ids": len(prior_frames),
        "exact_png_overlap": 0,
    }


def _feature_evidence(base: Path) -> dict[str, Any]:
    files: dict[str, str] = {}
    for role in ("roots", "frames", "episodes"):
        path = base / "data" / role / "confirmation.jsonl"
        if not path.is_file():
            raise ContractError(f"confirmation manifest missing: {path}")
        files[str(path.relative_to(base))] = sha256_file(path)
    feature_index = paths(base)["features"] / "FEATURE_INDEX.json"
    if not feature_index.is_file():
        raise ContractError("feature index missing")
    files[str(feature_index.relative_to(base))] = sha256_file(feature_index)
    frame_rows = read_jsonl(paths(base)["frames"] / "confirmation.jsonl")
    for row in frame_rows:
        image = base / str(row["image_path"])
        feature = paths(base)["features"] / f"{row['frame_id']}.npy"
        if not image.is_file() or not feature.is_file():
            raise ContractError("confirmation image/feature missing")
        files[str(image.relative_to(base))] = sha256_file(image)
        files[str(feature.relative_to(base))] = sha256_file(feature)
    return {
        "schema_version": 1,
        "protocol_id": load_config(base)["protocol_id"],
        "split": "confirmation",
        "unique_frame_ids": len(frame_rows),
        "file_sha256": dict(sorted(files.items())),
    }


def seal_evidence(base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    expected = _feature_evidence(root)
    path = paths(root)["evidence"]
    if path.is_file():
        observed = json.loads(path.read_text(encoding="utf-8"))
        if observed != expected:
            raise ContractError("confirmation evidence seal changed")
    else:
        write_json(path, expected)
    return expected


def verify_evidence(base: Path | None = None) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    if not paths(root)["evidence"].is_file():
        raise ContractError("confirmation evidence seal missing")
    return seal_evidence(root)


def extract_features(
    *,
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str,
    batch_size: int,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    from .freeze import verify_freeze

    verify_freeze(root)
    _, j1_features, _ = bootstrap_j1(root)
    result = j1_features.extract_features(
        ("confirmation",),
        source_root=source_root,
        checkpoint_path=checkpoint_path,
        device=device,
        batch_size=batch_size,
        base=root,
    )
    result["confirmation_evidence"] = seal_evidence(root)
    return result
