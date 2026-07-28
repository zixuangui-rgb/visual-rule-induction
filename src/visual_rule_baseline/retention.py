"""Small held-out static-state panel for checking LoRA regression."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import selected_visual_profile
from .core import Color, Position, WorldSpec, WorldState, spec_from_mapping
from .dataset import public_input_sha256, read_jsonl
from .renderer import render_png


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")


def _neutral_position(spec: WorldSpec) -> Position:
    for row in range(1, 6):
        for col in range(1, 6):
            position = Position(row, col)
            if (
                position not in spec.walls
                and spec.switch_at(position) is None
                and spec.door_at(position) is None
                and position != spec.goal
            ):
                return position
    raise ValueError("layout has no neutral floor position")


def materialize_static_retention(
    config: Mapping[str, Any],
    dataset_dir: str | Path,
) -> dict[str, Any]:
    root = Path(dataset_dir)
    profile = selected_visual_profile(config)
    groups = read_jsonl(
        root / "scorer_only" / "groups" / "calibration.jsonl"
    )
    scorer = read_jsonl(root / "scorer_only" / "calibration.jsonl")
    by_group: dict[str, Mapping[str, Any]] = {}
    for row in scorer:
        by_group.setdefault(row["scenario_group_id"], row)
    layout_count = int(config["data"]["static_retention"]["layouts"])
    selected_groups = groups[:layout_count]
    if len(selected_groups) != layout_count:
        raise ValueError("calibration split lacks retention layouts")

    public_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    for layout_index, group in enumerate(selected_groups):
        source = by_group[group["scenario_group_id"]]
        spec = spec_from_mapping(source["world_spec"])
        agent_positions = {
            "red": spec.switch_map[Color.RED],
            "blue": spec.switch_map[Color.BLUE],
            "none": _neutral_position(spec),
        }
        for agent_label, agent in agent_positions.items():
            for red_open, blue_open in (
                (False, False),
                (False, True),
                (True, False),
                (True, True),
            ):
                state = WorldState(
                    agent=agent,
                    red_door_open=red_open,
                    blue_door_open=blue_open,
                )
                _, png = render_png(
                    spec,
                    state,
                    renderer=profile["renderer"],
                    resolution=profile["resolution"],
                )
                png_hash = hashlib.sha256(png).hexdigest()
                relative = f"images/{png_hash}.png"
                destination = root / relative
                if destination.exists() and destination.read_bytes() != png:
                    raise ValueError("retention image hash collision")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(png)
                scene_id = (
                    f"ret_l{layout_index}_{agent_label}_"
                    f"r{int(red_open)}b{int(blue_open)}"
                )
                public_record = {
                    "scene_id": scene_id,
                    "input_type": "static_state",
                    "frame_path": relative,
                }
                public_rows.append(public_record)
                label_rows.append(
                    {
                        "scene_id": scene_id,
                        "input_sha256": public_input_sha256(public_record),
                        "target": {
                            "agent_on_switch": agent_label,
                            "red_door": "open" if red_open else "closed",
                            "blue_door": "open" if blue_open else "closed",
                        },
                    }
                )
    expected = int(config["data"]["static_retention"]["scenes"])
    if len(public_rows) != expected:
        raise ValueError("static retention scene count differs from config")
    _write_jsonl(root / "static_retention" / "public.jsonl", public_rows)
    _write_jsonl(
        root / "static_retention" / "scorer_only.jsonl",
        label_rows,
    )
    result = {
        "layouts": layout_count,
        "states_per_layout": 12,
        "scenes": len(public_rows),
        "selected_visual_profile": profile,
    }
    (root / "static_retention" / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def _strict_object(raw_text: Any) -> dict[str, Any]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("empty_or_non_text")

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate_key")
            result[key] = value
        return result

    try:
        value = json.loads(
            raw_text.strip(),
            object_pairs_hook=hook,
            parse_constant=lambda _: (_ for _ in ()).throw(
                ValueError("non_finite")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ValueError("invalid_json") from exc
    if not isinstance(value, dict):
        raise ValueError("not_object")
    return value


def parse_state_completion(raw_text: Any) -> dict[str, str]:
    value = _strict_object(raw_text)
    fields = {"agent_on_switch", "red_door", "blue_door"}
    if set(value) != fields:
        raise ValueError("fields_differ")
    if value["agent_on_switch"] not in {"red", "blue", "none"}:
        raise ValueError("invalid_agent_on_switch")
    if value["red_door"] not in {"open", "closed"}:
        raise ValueError("invalid_red_door")
    if value["blue_door"] not in {"open", "closed"}:
        raise ValueError("invalid_blue_door")
    return {key: str(value[key]) for key in sorted(fields)}


def score_static_retention(
    prediction_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    labels = {row["scene_id"]: row for row in label_rows}
    if len(labels) != len(label_rows):
        raise ValueError("retention labels contain duplicate scene ids")
    predictions: dict[str, Mapping[str, Any]] = {}
    for row in prediction_rows:
        scene_id = row.get("scene_id")
        if not isinstance(scene_id, str) or scene_id in predictions:
            raise ValueError("invalid or duplicate retention prediction")
        predictions[scene_id] = row
    extras = set(predictions) - set(labels)
    if extras:
        raise ValueError("retention predictions contain unregistered scenes")
    fields = ("agent_on_switch", "red_door", "blue_door")
    correct = Counter({field: 0 for field in fields})
    exact = 0
    parse = 0
    errors: Counter[str] = Counter()
    for scene_id, label in labels.items():
        target = label["target"]
        row = predictions.get(scene_id)
        if row is None:
            errors["missing_prediction"] += 1
            continue
        if row.get("input_sha256") != label.get("input_sha256"):
            raise ValueError(
                f"retention prediction input fingerprint differs: {scene_id}"
            )
        try:
            parsed = parse_state_completion(
                row.get("answer_text", row.get("raw_text"))
            )
        except ValueError as exc:
            errors[str(exc)] += 1
            continue
        parse += 1
        matches = [field for field in fields if parsed[field] == target[field]]
        for field in matches:
            correct[field] += 1
        exact += int(len(matches) == len(fields))
    denominator = len(labels)
    return {
        "denominator": denominator,
        "parse_count": parse,
        "parse_rate": parse / denominator,
        "field_accuracy": {
            field: correct[field] / denominator for field in fields
        },
        "full_state_exact_count": exact,
        "full_state_exact": exact / denominator,
        "parser_errors": dict(sorted(errors.items())),
    }
