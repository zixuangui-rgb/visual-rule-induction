"""Deterministic paired dataset construction and run-order generation."""

from __future__ import annotations

from collections import Counter
from itertools import combinations, product
import hashlib
import os
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any, Mapping, Sequence

from .common import (
    atomic_write_json,
    canonical_json_bytes,
    experiment_root,
    sha256_bytes,
    sha256_file,
    write_jsonl,
)
from .contracts import (
    AGENT_STATES,
    DOOR_STATES,
    Condition,
    Layout,
    Position,
    Scene,
    all_conditions,
    all_joint_targets,
    border_walls,
    target_key,
)
from .protocol import load_protocol, scientific_input_hashes
from .renderer import (
    cell_box,
    changed_pixel_positions,
    contact_sheet_rgb,
    encode_png_rgb,
    exact_color_count_in_cell,
    image_oracle,
    load_renderer_config,
    png_chunks,
    positions_within_cell,
    render_png,
)


PUBLIC_SCHEMA = "switchdoor-state-public-v1"
PRIVATE_SCHEMA = "switchdoor-state-private-v1"
SCHEDULE_SCHEMA = "switchdoor-state-schedule-v1"


def _opaque_id(prefix: str, seed: int, payload: Any) -> str:
    digest = hashlib.sha256(
        f"{seed}|".encode("utf-8") + canonical_json_bytes(payload)
    ).hexdigest()
    return f"{prefix}_{digest[:20]}"


def _layout_candidate(
    *,
    split: str,
    candidate_index: int,
    candidate_seed: int,
    opaque_seed: int,
) -> Layout:
    rng = random.Random(candidate_seed + candidate_index * 1_000_003)
    interior = [Position(row, col) for row in range(1, 6) for col in range(1, 6)]
    rng.shuffle(interior)
    red_switch, blue_switch, red_door, blue_door, goal, neutral = interior[:6]
    remaining = interior[6:]
    wall_count = 4 + rng.randrange(3)
    walls = border_walls() | frozenset(remaining[:wall_count])
    geometry = {
        "walls": [position.to_dict() for position in sorted(walls)],
        "switches": {
            "red": red_switch.to_dict(),
            "blue": blue_switch.to_dict(),
        },
        "doors": {
            "red": red_door.to_dict(),
            "blue": blue_door.to_dict(),
        },
        "goal": goal.to_dict(),
        "neutral_agent": neutral.to_dict(),
    }
    layout_id = _opaque_id(
        "lay",
        opaque_seed,
        {"split": split, "geometry": geometry},
    )
    return Layout(
        layout_id=layout_id,
        split=split,
        walls=walls,
        red_switch=red_switch,
        blue_switch=blue_switch,
        red_door=red_door,
        blue_door=blue_door,
        goal=goal,
        neutral_agent=neutral,
        candidate_index=candidate_index,
    )


def _direction_sign(first: Position, second: Position) -> int:
    if first.col < second.col:
        return -1
    if first.col > second.col:
        return 1
    return 0


def _select_layout_triple(candidates: Sequence[Layout]) -> tuple[Layout, Layout, Layout]:
    for triple in combinations(candidates, 3):
        door_signs = {
            _direction_sign(layout.red_door, layout.blue_door) for layout in triple
        }
        switch_signs = {
            _direction_sign(layout.red_switch, layout.blue_switch) for layout in triple
        }
        red_door_rows = {layout.red_door.row for layout in triple}
        blue_door_rows = {layout.blue_door.row for layout in triple}
        if (
            {-1, 1} <= door_signs
            and {-1, 1} <= switch_signs
            and len(red_door_rows) >= 2
            and len(blue_door_rows) >= 2
        ):
            return triple
    raise RuntimeError("could not find a direction-balanced layout triple")


def generate_layouts(protocol: Mapping[str, Any]) -> dict[str, tuple[Layout, ...]]:
    candidate_seed = int(protocol["data"]["layout_candidate_seed"])
    opaque_seed = int(protocol["data"]["opaque_id_seed"])
    result: dict[str, tuple[Layout, ...]] = {}
    seen_hashes: set[str] = set()
    for split_index, split in enumerate(("selection", "confirmation")):
        offset = split_index * 10_000
        candidates = tuple(
            _layout_candidate(
                split=split,
                candidate_index=offset + index,
                candidate_seed=candidate_seed,
                opaque_seed=opaque_seed,
            )
            for index in range(64)
        )
        unique = tuple(
            layout for layout in candidates if layout.layout_sha256 not in seen_hashes
        )
        selected = _select_layout_triple(unique)
        if len({layout.layout_sha256 for layout in selected}) != 3:
            raise AssertionError("layout triple is not unique")
        result[split] = selected
        seen_hashes.update(layout.layout_sha256 for layout in selected)
    if set(result) != {"selection", "confirmation"}:
        raise AssertionError("both data splits were not generated")
    if {
        layout.layout_sha256 for layout in result["selection"]
    } & {
        layout.layout_sha256 for layout in result["confirmation"]
    }:
        raise AssertionError("selection and confirmation layouts overlap")
    return result


def generate_scenes(
    layouts: Sequence[Layout],
    *,
    opaque_seed: int,
) -> tuple[Scene, ...]:
    result: list[Scene] = []
    for layout in layouts:
        for agent in AGENT_STATES:
            for red, blue in product(DOOR_STATES, DOOR_STATES):
                scene_id = _opaque_id(
                    "scn",
                    opaque_seed,
                    {
                        "layout_sha256": layout.layout_sha256,
                        "agent": agent,
                        "red": red,
                        "blue": blue,
                    },
                )
                result.append(
                    Scene(
                        scene_id=scene_id,
                        split=layout.split,
                        layout_id=layout.layout_id,
                        agent_on_switch=agent,
                        red_door=red,
                        blue_door=blue,
                    )
                )
    return tuple(result)


def _profile_conditions() -> tuple[tuple[int, str, str], ...]:
    return tuple(
        (resolution, renderer, f"r{resolution}__{renderer}")
        for resolution, renderer in product((448, 896), ("legacy", "salient"))
    )


def _prompt_sha256(prompt_id: str) -> str:
    return sha256_file(experiment_root() / "prompts" / f"{prompt_id}.txt")


def _condition_input_hash(
    *,
    scene_id: str,
    image_sha256: str,
    condition: Condition,
    protocol: Mapping[str, Any],
) -> str:
    payload = {
        "protocol_id": protocol["protocol_id"],
        "model": protocol["model"],
        "generation": protocol["generation"],
        "scene_id": scene_id,
        "condition": condition.to_dict(),
        "image_sha256": image_sha256,
        "prompt_sha256": _prompt_sha256(condition.prompt),
    }
    return sha256_bytes(canonical_json_bytes(payload))


def build_schedule(
    *,
    public_rows: Sequence[Mapping[str, Any]],
    conditions: Sequence[Condition],
    protocol: Mapping[str, Any],
    split: str,
) -> list[dict[str, Any]]:
    if split not in {"selection", "confirmation"}:
        raise ValueError("invalid schedule split")
    if not public_rows or not conditions:
        raise ValueError("schedule inputs cannot be empty")
    if len({condition.condition_id for condition in conditions}) != len(conditions):
        raise ValueError("schedule conditions are duplicated")
    seed = int(
        protocol["data"][
            "selection_schedule_seed"
            if split == "selection"
            else "confirmation_schedule_seed"
        ]
    )
    rng = random.Random(seed)
    scene_blocks = [dict(row) for row in public_rows]
    rng.shuffle(scene_blocks)
    base_conditions = sorted(conditions)
    rng.shuffle(base_conditions)
    rows: list[dict[str, Any]] = []
    for block_index, public in enumerate(scene_blocks):
        images = {
            item["profile_id"]: item
            for item in public["images"]
        }
        rotation = block_index % len(base_conditions)
        ordered = base_conditions[rotation:] + base_conditions[:rotation]
        for within_position, condition in enumerate(ordered):
            image = images.get(condition.image_profile_id)
            if image is None:
                raise ValueError("public scene is missing an image profile")
            input_sha256 = _condition_input_hash(
                scene_id=public["scene_id"],
                image_sha256=image["png_sha256"],
                condition=condition,
                protocol=protocol,
            )
            request_id = _opaque_id(
                "req",
                int(protocol["data"]["opaque_id_seed"]),
                {
                    "split": split,
                    "scene_id": public["scene_id"],
                    "condition_id": condition.condition_id,
                    "input_sha256": input_sha256,
                },
            )
            rows.append(
                {
                    "schema_version": SCHEDULE_SCHEMA,
                    "request_id": request_id,
                    "split": split,
                    "execution_index": len(rows),
                    "block_index": block_index,
                    "within_block_position": within_position,
                    "scene_id": public["scene_id"],
                    "layout_id": public["layout_id"],
                    "condition_id": condition.condition_id,
                    "image_profile_id": condition.image_profile_id,
                    "image_path": image["path"],
                    "image_png_sha256": image["png_sha256"],
                    "prompt_id": condition.prompt,
                    "prompt_sha256": _prompt_sha256(condition.prompt),
                    "request_input_sha256": input_sha256,
                }
            )
    return rows


def _assert_schedule_balance(
    rows: Sequence[Mapping[str, Any]],
    *,
    scene_count: int,
    condition_count: int,
) -> dict[str, Any]:
    if len(rows) != scene_count * condition_count:
        raise ValueError("schedule denominator differs")
    request_ids = [row["request_id"] for row in rows]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("schedule request IDs are duplicated")
    by_scene = Counter(row["scene_id"] for row in rows)
    if set(by_scene.values()) != {condition_count}:
        raise ValueError("every scene must receive every condition")
    expected_condition_ids = {row["condition_id"] for row in rows}
    if len(expected_condition_ids) != condition_count:
        raise ValueError("schedule global condition set differs")
    scene_rows: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        scene_rows.setdefault(row["scene_id"], []).append(row)
    block_indices: set[int] = set()
    for scene_id, block in scene_rows.items():
        if {row["condition_id"] for row in block} != expected_condition_ids:
            raise ValueError(f"scene does not cover every condition once: {scene_id}")
        if {int(row["within_block_position"]) for row in block} != set(
            range(condition_count)
        ):
            raise ValueError(f"scene block positions differ: {scene_id}")
        indices = {int(row["block_index"]) for row in block}
        if len(indices) != 1:
            raise ValueError(f"scene spans multiple block indices: {scene_id}")
        block_indices.update(indices)
    if block_indices != set(range(scene_count)):
        raise ValueError("schedule block indices are not contiguous")
    positions: dict[str, Counter[int]] = {}
    for row in rows:
        positions.setdefault(row["condition_id"], Counter())[
            int(row["within_block_position"])
        ] += 1
    for condition_id, counts in positions.items():
        if set(counts) != set(range(condition_count)):
            raise ValueError(f"condition misses schedule positions: {condition_id}")
        if max(counts.values()) - min(counts.values()) > 1:
            raise ValueError(f"condition position imbalance exceeds one: {condition_id}")
    return {
        "request_count": len(rows),
        "scene_count": len(by_scene),
        "condition_count": len(positions),
        "position_counts": {
            condition: {
                str(position): count for position, count in sorted(counts.items())
            }
            for condition, counts in sorted(positions.items())
        },
    }


def _changed_cells_allowed(
    changed: frozenset[tuple[int, int]],
    *,
    positions: Sequence[Position],
    resolution: int,
) -> bool:
    allowed: set[tuple[int, int]] = set()
    for position in positions:
        x0, y0, x1, y1 = cell_box(position, resolution)
        allowed.update(
            (row, col)
            for row in range(y0, y1 + 1)
            for col in range(x0, x1 + 1)
        )
    return bool(changed) and changed <= allowed


def _render_one_layout(
    *,
    staging: Path,
    layout: Layout,
    scenes: Sequence[Scene],
    renderer_config: Mapping[str, Any],
    contact_sheet_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if len(scenes) != 12:
        raise ValueError("one layout must have exactly 12 scenes")
    public_rows: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    rgb_by_profile: dict[str, dict[str, bytes]] = {}
    public_by_scene: dict[str, dict[str, Any]] = {}
    oracle_passes = 0

    for scene in scenes:
        image_records: list[dict[str, Any]] = []
        for resolution, renderer, profile_id in _profile_conditions():
            rgb, png = render_png(
                layout,
                scene,
                renderer=renderer,
                resolution=resolution,
                config=renderer_config,
            )
            if png_chunks(png) != ("IHDR", "IDAT", "IEND"):
                raise ValueError("generated PNG contains metadata or unexpected chunks")
            oracle = image_oracle(
                layout,
                rgb,
                renderer=renderer,
                resolution=resolution,
                config=renderer_config,
            )
            if oracle != scene.target:
                raise ValueError("pixel oracle disagrees with symbolic label")
            oracle_passes += 1
            image_id = _opaque_id(
                "img",
                734_991,
                {
                    "scene_id": scene.scene_id,
                    "profile_id": profile_id,
                },
            )
            relative = (
                Path("images")
                / layout.split
                / profile_id
                / f"{image_id}.png"
            )
            destination = staging / "public" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(png)
            record = {
                "profile_id": profile_id,
                "path": relative.as_posix(),
                "width": resolution,
                "height": resolution,
                "native_symbolic_render": True,
                "pixel_sha256": hashlib.sha256(rgb).hexdigest(),
                "png_sha256": hashlib.sha256(png).hexdigest(),
            }
            image_records.append(record)
            rgb_by_profile.setdefault(profile_id, {})[scene.state_key] = rgb
        public = {
            "schema_version": PUBLIC_SCHEMA,
            "scene_id": scene.scene_id,
            "layout_id": scene.layout_id,
            "images": sorted(image_records, key=lambda item: item["profile_id"]),
        }
        public_rows.append(public)
        public_by_scene[scene.scene_id] = public
        private_rows.append(
            {
                "schema_version": PRIVATE_SCHEMA,
                "scene_id": scene.scene_id,
                "layout_id": scene.layout_id,
                "split": scene.split,
                "state_key": scene.state_key,
                "symbolic_state": {
                    "agent_position": scene.agent_position(layout).to_dict(),
                    "agent_on_switch": scene.agent_on_switch,
                    "doors": {
                        "red": scene.red_door,
                        "blue": scene.blue_door,
                    },
                },
                "target": scene.target,
            }
        )

    flip_checks = 0
    renderer_locality_checks = 0
    switch_visibility_checks = 0
    palette = {
        name: tuple(value)
        for name, value in renderer_config["palette"].items()
    }
    for resolution, renderer, profile_id in _profile_conditions():
        state_map = rgb_by_profile[profile_id]
        for agent in AGENT_STATES:
            for other in DOOR_STATES:
                red_closed = state_map[
                    f"agent={agent};red=closed;blue={other}"
                ]
                red_open = state_map[
                    f"agent={agent};red=open;blue={other}"
                ]
                changed = changed_pixel_positions(
                    red_closed,
                    red_open,
                    resolution=resolution,
                )
                if not positions_within_cell(
                    changed,
                    cell=layout.red_door,
                    resolution=resolution,
                ):
                    raise ValueError("red-door flip changed pixels outside red door")
                blue_closed = state_map[
                    f"agent={agent};red={other};blue=closed"
                ]
                blue_open = state_map[
                    f"agent={agent};red={other};blue=open"
                ]
                changed = changed_pixel_positions(
                    blue_closed,
                    blue_open,
                    resolution=resolution,
                )
                if not positions_within_cell(
                    changed,
                    cell=layout.blue_door,
                    resolution=resolution,
                ):
                    raise ValueError("blue-door flip changed pixels outside blue door")
                flip_checks += 2
        none_rgb = state_map["agent=none;red=closed;blue=closed"]
        for color, position in (
            ("red", layout.red_switch),
            ("blue", layout.blue_switch),
        ):
            occupied_rgb = state_map[
                f"agent={color};red=closed;blue=closed"
            ]
            unoccupied_count = exact_color_count_in_cell(
                none_rgb,
                position=position,
                resolution=resolution,
                color=palette[color],
            )
            occupied_count = exact_color_count_in_cell(
                occupied_rgb,
                position=position,
                resolution=resolution,
                color=palette[color],
            )
            if (
                unoccupied_count <= 0
                or occupied_count < 1000 * (resolution // 448) ** 2
                or occupied_count / unoccupied_count < 0.55
            ):
                raise ValueError("occupied switch color is not sufficiently visible")
            switch_visibility_checks += 1
    for resolution in (448, 896):
        for scene in scenes:
            legacy = rgb_by_profile[f"r{resolution}__legacy"][scene.state_key]
            salient = rgb_by_profile[f"r{resolution}__salient"][scene.state_key]
            changed = changed_pixel_positions(
                legacy,
                salient,
                resolution=resolution,
            )
            if not _changed_cells_allowed(
                changed,
                positions=(layout.red_door, layout.blue_door),
                resolution=resolution,
            ):
                raise ValueError("renderer factor changed pixels outside door cells")
            renderer_locality_checks += 1

    if not contact_sheet_records:
        for renderer in ("legacy", "salient"):
            profile_id = f"r448__{renderer}"
            ordered = sorted(
                scenes,
                key=lambda scene: (
                    AGENT_STATES.index(scene.agent_on_switch),
                    DOOR_STATES.index(scene.red_door) * 2
                    + DOOR_STATES.index(scene.blue_door),
                ),
            )
            sheet_rgb, width, height = contact_sheet_rgb(
                [rgb_by_profile[profile_id][scene.state_key] for scene in ordered],
                image_size=448,
                columns=4,
            )
            sheet_png = encode_png_rgb(
                sheet_rgb,
                width,
                height,
                compression_level=int(renderer_config["png_compression_level"]),
            )
            relative = Path("audit") / f"contact_sheet_{renderer}_448.png"
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(sheet_png)
            contact_sheet_records.append(
                {
                    "renderer": renderer,
                    "resolution": 448,
                    "layout_id": layout.layout_id,
                    "path": relative.as_posix(),
                    "png_sha256": hashlib.sha256(sheet_png).hexdigest(),
                    "panels": [
                        {
                            "row": index // 4,
                            "column": index % 4,
                            "scene_id": scene.scene_id,
                            "state_key": scene.state_key,
                        }
                        for index, scene in enumerate(ordered)
                    ],
                }
            )

    return (
        public_rows,
        private_rows,
        {
            "layout_id": layout.layout_id,
            "rendered_images": len(scenes) * 4,
            "pixel_oracle_passes": oracle_passes,
            "door_flip_locality_checks": flip_checks,
            "renderer_locality_checks": renderer_locality_checks,
            "switch_visibility_checks": switch_visibility_checks,
        },
    )


def _semantic_payload(
    *,
    layouts: Mapping[str, Sequence[Layout]],
    private_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    scientific_hashes: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "scientific_input_hashes": dict(sorted(scientific_hashes.items())),
        "layouts": [
            layout.private_dict()
            for split in ("selection", "confirmation")
            for layout in layouts[split]
        ],
        "labels": [
            dict(row)
            for split in ("selection", "confirmation")
            for row in private_rows[split]
        ],
    }


def _artifact_manifest(staging: Path) -> dict[str, Any]:
    records = []
    for path in sorted(staging.rglob("*")):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue
        records.append(
            {
                "path": path.relative_to(staging).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "schema_version": 1,
        "file_count": len(records),
        "total_size_bytes": sum(item["size_bytes"] for item in records),
        "files": records,
    }


def prepare_dataset(
    output_root: Path,
    *,
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    active = dict(protocol or load_protocol())
    destination = output_root.resolve()
    if destination.exists():
        raise FileExistsError(f"prepared root already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.staging.",
            dir=destination.parent,
        )
    )
    try:
        layouts = generate_layouts(active)
        renderer_config = load_renderer_config()
        public_rows: dict[str, list[dict[str, Any]]] = {
            "selection": [],
            "confirmation": [],
        }
        private_rows: dict[str, list[dict[str, Any]]] = {
            "selection": [],
            "confirmation": [],
        }
        render_audits: list[dict[str, Any]] = []
        contact_sheets: list[dict[str, Any]] = []
        opaque_seed = int(active["data"]["opaque_id_seed"])

        for split in ("selection", "confirmation"):
            scenes = generate_scenes(layouts[split], opaque_seed=opaque_seed)
            scenes_by_layout = {
                layout.layout_id: [
                    scene for scene in scenes if scene.layout_id == layout.layout_id
                ]
                for layout in layouts[split]
            }
            for layout in layouts[split]:
                public, private, render_audit = _render_one_layout(
                    staging=staging,
                    layout=layout,
                    scenes=scenes_by_layout[layout.layout_id],
                    renderer_config=renderer_config,
                    contact_sheet_records=contact_sheets,
                )
                public_rows[split].extend(public)
                private_rows[split].extend(private)
                render_audits.append(render_audit)
            write_jsonl(
                staging / "public" / f"{split}.jsonl",
                public_rows[split],
            )
            write_jsonl(
                staging / "private" / f"{split}_labels.jsonl",
                private_rows[split],
            )

        write_jsonl(
            staging / "private" / "layouts.jsonl",
            [
                layout.private_dict()
                for split in ("selection", "confirmation")
                for layout in layouts[split]
            ],
        )
        selection_schedule = build_schedule(
            public_rows=public_rows["selection"],
            conditions=all_conditions(),
            protocol=active,
            split="selection",
        )
        schedule_audit = _assert_schedule_balance(
            selection_schedule,
            scene_count=36,
            condition_count=8,
        )
        write_jsonl(
            staging / "schedules" / "selection.jsonl",
            selection_schedule,
        )
        atomic_write_json(
            staging / "audit" / "contact_sheet_map.json",
            {
                "schema_version": 1,
                "note": "Panels are ordered by agent red/blue/none and then door states CC/CO/OC/OO.",
                "sheets": contact_sheets,
            },
        )

        joint_counts = {
            split: Counter(target_key(row["target"]) for row in private_rows[split])
            for split in ("selection", "confirmation")
        }
        expected_targets = {target_key(target) for target in all_joint_targets()}
        for split, counts in joint_counts.items():
            if set(counts) != expected_targets or set(counts.values()) != {3}:
                raise ValueError(f"{split} joint targets are not exactly balanced")
        semantic_payload = _semantic_payload(
            layouts=layouts,
            private_rows=private_rows,
            scientific_hashes=scientific_input_hashes(),
        )
        semantic_sha256 = sha256_bytes(canonical_json_bytes(semantic_payload))
        dataset_id = f"sdstate_{semantic_sha256[:20]}"
        audit_report = {
            "schema_version": 1,
            "protocol_id": active["protocol_id"],
            "dataset_id": dataset_id,
            "semantic_sha256": semantic_sha256,
            "split_counts": {
                split: {
                    "layouts": len(layouts[split]),
                    "scenes": len(public_rows[split]),
                    "image_files": sum(
                        len(row["images"]) for row in public_rows[split]
                    ),
                    "joint_target_counts": dict(sorted(joint_counts[split].items())),
                }
                for split in ("selection", "confirmation")
            },
            "layout_hashes": {
                split: [layout.layout_sha256 for layout in layouts[split]]
                for split in ("selection", "confirmation")
            },
            "selection_confirmation_layout_overlap": [],
            "selection_schedule": schedule_audit,
            "render_audits": render_audits,
            "contact_sheets": contact_sheets,
            "model_calls_performed": 0,
        }
        atomic_write_json(staging / "audit" / "data_audit.json", audit_report)
        dataset_manifest = {
            "schema_version": 1,
            "protocol_id": active["protocol_id"],
            "dataset_id": dataset_id,
            "semantic_sha256": semantic_sha256,
            "scientific_input_hashes": scientific_input_hashes(),
            "selection_public_manifest": "public/selection.jsonl",
            "confirmation_public_manifest": "public/confirmation.jsonl",
            "selection_private_labels": "private/selection_labels.jsonl",
            "confirmation_private_labels": "private/confirmation_labels.jsonl",
            "layouts_manifest": "private/layouts.jsonl",
            "selection_schedule": "schedules/selection.jsonl",
            "confirmation_generated_before_selection": True,
            "formal_model_calls_performed": 0,
        }
        atomic_write_json(staging / "dataset_manifest.json", dataset_manifest)
        artifacts = _artifact_manifest(staging)
        atomic_write_json(staging / "artifact_manifest.json", artifacts)
        os.replace(staging, destination)
        return {
            "prepared_root": str(destination),
            "dataset_id": dataset_id,
            "semantic_sha256": semantic_sha256,
            "artifact_manifest_sha256": sha256_file(
                destination / "artifact_manifest.json"
            ),
            "selection_schedule_sha256": sha256_file(
                destination / "schedules" / "selection.jsonl"
            ),
            "audit": audit_report,
        }
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
