"""Independent validation of a prepared, label-balanced experiment release."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from .common import (
    canonical_json_bytes,
    experiment_root,
    read_json,
    read_jsonl,
    resolve_under,
    sha256_bytes,
    sha256_file,
)
from .contracts import (
    AGENT_STATES,
    DOOR_STATES,
    Layout,
    Position,
    Scene,
    all_conditions,
    all_joint_targets,
    condition_by_id,
    target_key,
)
from .dataset import (
    PRIVATE_SCHEMA,
    PUBLIC_SCHEMA,
    SCHEDULE_SCHEMA,
    _assert_schedule_balance,
    build_schedule,
    _condition_input_hash,
    _opaque_id,
    _prompt_sha256,
    _semantic_payload,
)
from .protocol import (
    BASELINE_CONDITION_ID,
    load_protocol,
    scientific_input_hashes,
)
from .renderer import (
    cell_box,
    changed_pixel_positions,
    decode_own_png_rgb,
    door_region_report,
    exact_color_count_in_cell,
    image_oracle,
    load_renderer_config,
    png_chunks,
    positions_within_cell,
    render_rgb,
)


def _load_layouts(path: Path) -> dict[str, Layout]:
    layouts: dict[str, Layout] = {}
    for row in read_jsonl(path):
        layout = Layout.from_private_mapping(row)
        if layout.layout_id in layouts:
            raise ValueError("duplicate layout ID")
        layouts[layout.layout_id] = layout
    if len(layouts) != 6:
        raise ValueError("prepared release must contain exactly six layouts")
    return layouts


def _assert_no_public_label_leak(row: Mapping[str, Any]) -> None:
    forbidden_keys = {
        "target",
        "symbolic_state",
        "state_key",
        "agent_on_switch",
        "red_door",
        "blue_door",
        "candidate_index",
        "layout_sha256",
    }

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            overlap = forbidden_keys & set(value)
            if overlap:
                raise ValueError(f"public manifest leaks private keys: {sorted(overlap)}")
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str):
            lowered = value.lower()
            if any(
                marker in lowered
                for marker in (
                    "agent=red",
                    "agent=blue",
                    "agent=none",
                    "red=open",
                    "red=closed",
                    "blue=open",
                    "blue=closed",
                )
            ):
                raise ValueError("public manifest leaks a state label in text")

    visit(row)


def _validate_public_rows(
    *,
    prepared_root: Path,
    rows: Sequence[Mapping[str, Any]],
    split: str,
    expected_scene_count: int,
) -> tuple[dict[str, Mapping[str, Any]], dict[tuple[str, str], bytes]]:
    if len(rows) != expected_scene_count:
        raise ValueError(f"{split} public scene count differs")
    result: dict[str, Mapping[str, Any]] = {}
    decoded: dict[tuple[str, str], bytes] = {}
    expected_profiles = {
        condition.image_profile_id for condition in all_conditions()
    }
    for row in rows:
        if set(row) != {"schema_version", "scene_id", "layout_id", "images"}:
            raise ValueError(f"{split} public row fields differ")
        if row["schema_version"] != PUBLIC_SCHEMA:
            raise ValueError(f"{split} public schema differs")
        _assert_no_public_label_leak(row)
        scene_id = row["scene_id"]
        if (
            not isinstance(scene_id, str)
            or re.fullmatch(r"scn_[0-9a-f]{20}", scene_id) is None
        ):
            raise ValueError("public scene ID is not opaque")
        if (
            not isinstance(row["layout_id"], str)
            or re.fullmatch(r"lay_[0-9a-f]{20}", row["layout_id"]) is None
        ):
            raise ValueError("public layout ID is not opaque")
        if scene_id in result:
            raise ValueError("duplicate public scene")
        images = row["images"]
        if not isinstance(images, list) or len(images) != 4:
            raise ValueError("public scene must contain four image profiles")
        profiles = {item["profile_id"] for item in images}
        if profiles != expected_profiles:
            raise ValueError("public image profiles differ")
        for image in images:
            if set(image) != {
                "profile_id",
                "path",
                "width",
                "height",
                "native_symbolic_render",
                "pixel_sha256",
                "png_sha256",
            }:
                raise ValueError("public image record fields differ")
            profile = image["profile_id"]
            resolution_text, renderer = profile.split("__", maxsplit=1)
            resolution = int(resolution_text.removeprefix("r"))
            if (
                resolution not in {448, 896}
                or renderer not in {"legacy", "salient"}
                or image["width"] != resolution
                or image["height"] != resolution
                or image["native_symbolic_render"] is not True
            ):
                raise ValueError("public image factor metadata differs")
            expected_path = re.compile(
                rf"^images/{split}/{re.escape(profile)}/img_[0-9a-f]{{20}}\.png$"
            )
            if (
                not isinstance(image["path"], str)
                or expected_path.fullmatch(image["path"]) is None
            ):
                raise ValueError("public image path is not opaque/canonical")
            path = resolve_under(
                prepared_root / "public",
                image["path"],
                must_exist=True,
            )
            payload = path.read_bytes()
            if (
                sha256_file(path) != image["png_sha256"]
                or png_chunks(payload) != ("IHDR", "IDAT", "IEND")
            ):
                raise ValueError("public PNG integrity differs")
            rgb, width, height = decode_own_png_rgb(payload)
            if (
                (width, height) != (resolution, resolution)
                or hashlib.sha256(rgb).hexdigest() != image["pixel_sha256"]
            ):
                raise ValueError("public decoded pixel integrity differs")
            decoded[(scene_id, profile)] = rgb
        result[scene_id] = row
    return result, decoded


def _validate_private_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    layouts: Mapping[str, Layout],
    public: Mapping[str, Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    if len(rows) != 36:
        raise ValueError(f"{split} private label count differs")
    result: dict[str, Mapping[str, Any]] = {}
    expected_targets = {target_key(target) for target in all_joint_targets()}
    by_layout: dict[str, Counter[str]] = {}
    for row in rows:
        if set(row) != {
            "schema_version",
            "scene_id",
            "layout_id",
            "split",
            "state_key",
            "symbolic_state",
            "target",
        }:
            raise ValueError(f"{split} private row fields differ")
        if row["schema_version"] != PRIVATE_SCHEMA or row["split"] != split:
            raise ValueError(f"{split} private schema or split differs")
        scene_id = row["scene_id"]
        if scene_id in result or scene_id not in public:
            raise ValueError("private/public scene identity differs")
        layout_id = row["layout_id"]
        if layout_id != public[scene_id]["layout_id"] or layout_id not in layouts:
            raise ValueError("private/public layout identity differs")
        layout = layouts[layout_id]
        if layout.split != split:
            raise ValueError("private row uses a layout from the wrong split")
        target = row["target"]
        key = target_key(target)
        expected_state_key = (
            f"agent={target['agent_on_switch']};red={target['red_door']};"
            f"blue={target['blue_door']}"
        )
        if row["state_key"] != expected_state_key:
            raise ValueError("state key and target differ")
        symbolic = row["symbolic_state"]
        if symbolic["agent_on_switch"] != target["agent_on_switch"]:
            raise ValueError("symbolic agent label differs")
        if symbolic["doors"] != {
            "red": target["red_door"],
            "blue": target["blue_door"],
        }:
            raise ValueError("symbolic doors differ from target")
        expected_agent = {
            "red": layout.red_switch,
            "blue": layout.blue_switch,
            "none": layout.neutral_agent,
        }[target["agent_on_switch"]]
        if Position.from_mapping(symbolic["agent_position"]) != expected_agent:
            raise ValueError("symbolic agent coordinate differs")
        result[scene_id] = row
        by_layout.setdefault(layout_id, Counter())[key] += 1
    if set(result) != set(public):
        raise ValueError("private/public denominators differ")
    if len(by_layout) != 3:
        raise ValueError(f"{split} must contain three layout families")
    for layout_id, counts in by_layout.items():
        if set(counts) != expected_targets or set(counts.values()) != {1}:
            raise ValueError(f"layout {layout_id} lacks the full 12-state product")
    overall = Counter(
        target_key(row["target"]) for row in result.values()
    )
    if set(overall) != expected_targets or set(overall.values()) != {3}:
        raise ValueError(f"{split} joint labels are not exactly balanced")
    return result


def _validate_pixel_semantics(
    *,
    split: str,
    private: Mapping[str, Mapping[str, Any]],
    layouts: Mapping[str, Layout],
    decoded: Mapping[tuple[str, str], bytes],
) -> dict[str, int]:
    renderer_config = load_renderer_config()
    oracle_passes = 0
    flip_checks = 0
    renderer_checks = 0
    switch_visibility_checks = 0
    door_region_checks = 0
    exact_rerender_checks = 0
    by_layout: dict[str, list[Mapping[str, Any]]] = {}
    for row in private.values():
        by_layout.setdefault(row["layout_id"], []).append(row)
    for layout_id, rows in by_layout.items():
        layout = layouts[layout_id]
        state_to_scene = {row["state_key"]: row["scene_id"] for row in rows}
        palette = {
            name: tuple(value)
            for name, value in renderer_config["palette"].items()
        }
        for profile in (
            "r448__legacy",
            "r448__salient",
            "r896__legacy",
            "r896__salient",
        ):
            resolution_text, renderer = profile.split("__", maxsplit=1)
            resolution = int(resolution_text.removeprefix("r"))
            for row in rows:
                target = row["target"]
                scene = Scene(
                    scene_id=row["scene_id"],
                    split=split,
                    layout_id=layout.layout_id,
                    agent_on_switch=target["agent_on_switch"],
                    red_door=target["red_door"],
                    blue_door=target["blue_door"],
                )
                expected_rgb = render_rgb(
                    layout,
                    scene,
                    renderer=renderer,
                    resolution=resolution,
                    config=renderer_config,
                )
                if decoded[(row["scene_id"], profile)] != expected_rgb:
                    raise ValueError(
                        "decoded pixels differ from the frozen symbolic renderer"
                    )
                exact_rerender_checks += 1
                oracle = image_oracle(
                    layout,
                    decoded[(row["scene_id"], profile)],
                    renderer=renderer,
                    resolution=resolution,
                    config=renderer_config,
                )
                if oracle != row["target"]:
                    raise ValueError("decoded image oracle disagrees with target")
                oracle_passes += 1
                for color, position, target_field in (
                    ("red", layout.red_door, "red_door"),
                    ("blue", layout.blue_door, "blue_door"),
                ):
                    region = door_region_report(
                        decoded[(row["scene_id"], profile)],
                        position=position,
                        color=color,
                        renderer=renderer,
                        resolution=resolution,
                        config=renderer_config,
                    )
                    if region["state"] != row["target"][target_field]:
                        raise ValueError("decoded door-region evidence differs")
                    door_region_checks += 1
            scale = resolution // 448
            for color, position in (
                ("red", layout.red_switch),
                ("blue", layout.blue_switch),
            ):
                for red_state in DOOR_STATES:
                    for blue_state in DOOR_STATES:
                        none_scene = state_to_scene[
                            f"agent=none;red={red_state};blue={blue_state}"
                        ]
                        occupied_scene = state_to_scene[
                            f"agent={color};red={red_state};blue={blue_state}"
                        ]
                        unoccupied_count = exact_color_count_in_cell(
                            decoded[(none_scene, profile)],
                            position=position,
                            resolution=resolution,
                            color=palette[color],
                        )
                        occupied_count = exact_color_count_in_cell(
                            decoded[(occupied_scene, profile)],
                            position=position,
                            resolution=resolution,
                            color=palette[color],
                        )
                        if (
                            unoccupied_count <= 0
                            or occupied_count < 1000 * scale**2
                            or occupied_count / unoccupied_count < 0.55
                        ):
                            raise ValueError(
                                "decoded occupied switch halo is not visibly recoverable"
                            )
                        switch_visibility_checks += 1
            for agent in AGENT_STATES:
                for other in DOOR_STATES:
                    red_first = decoded[
                        (
                            state_to_scene[
                                f"agent={agent};red=closed;blue={other}"
                            ],
                            profile,
                        )
                    ]
                    red_second = decoded[
                        (
                            state_to_scene[
                                f"agent={agent};red=open;blue={other}"
                            ],
                            profile,
                        )
                    ]
                    red_changed = changed_pixel_positions(
                        red_first,
                        red_second,
                        resolution=resolution,
                    )
                    if not positions_within_cell(
                        red_changed,
                        cell=layout.red_door,
                        resolution=resolution,
                    ):
                        raise ValueError("decoded red-door flip locality differs")
                    blue_first = decoded[
                        (
                            state_to_scene[
                                f"agent={agent};red={other};blue=closed"
                            ],
                            profile,
                        )
                    ]
                    blue_second = decoded[
                        (
                            state_to_scene[
                                f"agent={agent};red={other};blue=open"
                            ],
                            profile,
                        )
                    ]
                    blue_changed = changed_pixel_positions(
                        blue_first,
                        blue_second,
                        resolution=resolution,
                    )
                    if not positions_within_cell(
                        blue_changed,
                        cell=layout.blue_door,
                        resolution=resolution,
                    ):
                        raise ValueError("decoded blue-door flip locality differs")
                    flip_checks += 2
        for resolution in (448, 896):
            allowed: set[tuple[int, int]] = set()
            for position in (layout.red_door, layout.blue_door):
                x0, y0, x1, y1 = cell_box(position, resolution)
                allowed.update(
                    (row, col)
                    for row in range(y0, y1 + 1)
                    for col in range(x0, x1 + 1)
                )
            for row in rows:
                legacy = decoded[(row["scene_id"], f"r{resolution}__legacy")]
                salient = decoded[(row["scene_id"], f"r{resolution}__salient")]
                changed = changed_pixel_positions(
                    legacy,
                    salient,
                    resolution=resolution,
                )
                if not changed or not changed <= allowed:
                    raise ValueError("decoded renderer locality differs")
                renderer_checks += 1
    return {
        "pixel_oracle_passes": oracle_passes,
        "door_flip_locality_checks": flip_checks,
        "renderer_locality_checks": renderer_checks,
        "switch_visibility_checks": switch_visibility_checks,
        "door_region_checks": door_region_checks,
        "exact_rerender_checks": exact_rerender_checks,
    }


def _validate_schedule(
    *,
    rows: Sequence[Mapping[str, Any]],
    public: Mapping[str, Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    for expected_index, row in enumerate(rows):
        if set(row) != {
            "schema_version",
            "request_id",
            "split",
            "execution_index",
            "block_index",
            "within_block_position",
            "scene_id",
            "layout_id",
            "condition_id",
            "image_profile_id",
            "image_path",
            "image_png_sha256",
            "prompt_id",
            "prompt_sha256",
            "request_input_sha256",
        }:
            raise ValueError("selection schedule fields differ")
        if (
            row["schema_version"] != SCHEDULE_SCHEMA
            or row["split"] != "selection"
            or row["execution_index"] != expected_index
            or row["block_index"] != expected_index // 8
            or row["within_block_position"] != expected_index % 8
        ):
            raise ValueError("selection schedule identity/order differs")
        scene = public.get(row["scene_id"])
        if scene is None or scene["layout_id"] != row["layout_id"]:
            raise ValueError("selection schedule scene binding differs")
        condition = condition_by_id(row["condition_id"])
        if (
            condition.image_profile_id != row["image_profile_id"]
            or condition.prompt != row["prompt_id"]
        ):
            raise ValueError("selection schedule condition binding differs")
        image_matches = [
            image
            for image in scene["images"]
            if image["profile_id"] == row["image_profile_id"]
        ]
        if len(image_matches) != 1:
            raise ValueError("selection schedule image profile is ambiguous")
        image = image_matches[0]
        if (
            image["path"] != row["image_path"]
            or image["png_sha256"] != row["image_png_sha256"]
        ):
            raise ValueError("selection schedule image binding differs")
        if row["prompt_sha256"] != _prompt_sha256(condition.prompt):
            raise ValueError("selection schedule prompt hash differs")
        input_sha256 = _condition_input_hash(
            scene_id=row["scene_id"],
            image_sha256=row["image_png_sha256"],
            condition=condition,
            protocol=protocol,
        )
        if row["request_input_sha256"] != input_sha256:
            raise ValueError("selection schedule input hash differs")
        expected_request_id = _opaque_id(
            "req",
            int(protocol["data"]["opaque_id_seed"]),
            {
                "split": "selection",
                "scene_id": row["scene_id"],
                "condition_id": condition.condition_id,
                "input_sha256": input_sha256,
            },
        )
        if row["request_id"] != expected_request_id:
            raise ValueError("selection schedule request ID differs")
    result = _assert_schedule_balance(
        rows,
        scene_count=36,
        condition_count=8,
    )
    if BASELINE_CONDITION_ID not in result["position_counts"]:
        raise ValueError("selection schedule lacks frozen baseline")
    return result


def _verify_artifact_manifest(prepared_root: Path) -> dict[str, Any]:
    manifest = read_json(prepared_root / "artifact_manifest.json")
    if set(manifest) != {
        "schema_version",
        "file_count",
        "total_size_bytes",
        "files",
    }:
        raise ValueError("artifact manifest fields differ")
    expected_paths = {
        path.relative_to(prepared_root).as_posix()
        for path in prepared_root.rglob("*")
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    records = manifest["files"]
    if not isinstance(records, list) or any(
        not isinstance(row, Mapping)
        or set(row) != {"path", "size_bytes", "sha256"}
        or not isinstance(row["path"], str)
        or not row["path"]
        or isinstance(row["size_bytes"], bool)
        or not isinstance(row["size_bytes"], int)
        or row["size_bytes"] < 0
        or not isinstance(row["sha256"], str)
        or len(row["sha256"]) != 64
        for row in records
    ):
        raise ValueError("artifact manifest record schema differs")
    actual_paths = {row["path"] for row in records}
    if actual_paths != expected_paths or len(records) != len(actual_paths):
        raise ValueError("artifact manifest coverage differs")
    for row in records:
        path = resolve_under(prepared_root, row["path"], must_exist=True)
        if (
            path.stat().st_size != row["size_bytes"]
            or sha256_file(path) != row["sha256"]
        ):
            raise ValueError("prepared artifact hash differs")
    if (
        manifest["file_count"] != len(records)
        or manifest["total_size_bytes"]
        != sum(row["size_bytes"] for row in records)
    ):
        raise ValueError("artifact manifest totals differ")
    return manifest


def audit_prepared_dataset(
    prepared_root: Path,
    *,
    protocol: Mapping[str, Any] | None = None,
    enforce_delivery_lock: bool = True,
) -> dict[str, Any]:
    active = dict(protocol or load_protocol())
    if prepared_root.is_symlink():
        raise ValueError("prepared root must not be a symlink")
    root = prepared_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("prepared root must be a regular directory")
    manifest = read_json(root / "dataset_manifest.json")
    if not isinstance(manifest, Mapping) or set(manifest) != {
        "schema_version",
        "protocol_id",
        "dataset_id",
        "semantic_sha256",
        "scientific_input_hashes",
        "selection_public_manifest",
        "confirmation_public_manifest",
        "selection_private_labels",
        "confirmation_private_labels",
        "layouts_manifest",
        "selection_schedule",
        "confirmation_generated_before_selection",
        "formal_model_calls_performed",
    }:
        raise ValueError("prepared dataset manifest schema differs")
    if manifest["schema_version"] != 1:
        raise ValueError("prepared dataset manifest version differs")
    canonical_manifest_paths = {
        "selection_public_manifest": "public/selection.jsonl",
        "confirmation_public_manifest": "public/confirmation.jsonl",
        "selection_private_labels": "private/selection_labels.jsonl",
        "confirmation_private_labels": "private/confirmation_labels.jsonl",
        "layouts_manifest": "private/layouts.jsonl",
        "selection_schedule": "schedules/selection.jsonl",
    }
    if any(
        manifest[field] != path
        for field, path in canonical_manifest_paths.items()
    ):
        raise ValueError("prepared dataset manifest paths are not canonical")
    if manifest["protocol_id"] != active["protocol_id"]:
        raise ValueError("prepared protocol identity differs")
    if manifest["scientific_input_hashes"] != scientific_input_hashes():
        raise ValueError("prepared scientific input hashes differ")
    if manifest["confirmation_generated_before_selection"] is not True:
        raise ValueError("confirmation was not frozen before selection")
    if manifest["formal_model_calls_performed"] != 0:
        raise ValueError("prepared data improperly records model calls")
    layouts = _load_layouts(
        resolve_under(root, manifest["layouts_manifest"], must_exist=True)
    )
    by_split_layouts = {
        split: {
            layout_id: layout
            for layout_id, layout in layouts.items()
            if layout.split == split
        }
        for split in ("selection", "confirmation")
    }
    if any(len(value) != 3 for value in by_split_layouts.values()):
        raise ValueError("split layout counts differ")
    selection_hashes = {
        layout.layout_sha256 for layout in by_split_layouts["selection"].values()
    }
    confirmation_hashes = {
        layout.layout_sha256 for layout in by_split_layouts["confirmation"].values()
    }
    if selection_hashes & confirmation_hashes:
        raise ValueError("selection and confirmation layouts overlap")
    for split, split_layouts in by_split_layouts.items():
        door_signs = {
            -1
            if layout.red_door.col < layout.blue_door.col
            else 1
            if layout.red_door.col > layout.blue_door.col
            else 0
            for layout in split_layouts.values()
        }
        switch_signs = {
            -1
            if layout.red_switch.col < layout.blue_switch.col
            else 1
            if layout.red_switch.col > layout.blue_switch.col
            else 0
            for layout in split_layouts.values()
        }
        if not ({-1, 1} <= door_signs and {-1, 1} <= switch_signs):
            raise ValueError(f"{split} has a fixed color-direction shortcut")

    public_by_split: dict[str, dict[str, Mapping[str, Any]]] = {}
    private_by_split: dict[str, dict[str, Mapping[str, Any]]] = {}
    decoded_by_split: dict[str, dict[tuple[str, str], bytes]] = {}
    pixel_audits: dict[str, dict[str, int]] = {}
    for split in ("selection", "confirmation"):
        public_rows = read_jsonl(
            resolve_under(
                root,
                manifest[f"{split}_public_manifest"],
                must_exist=True,
            )
        )
        public, decoded = _validate_public_rows(
            prepared_root=root,
            rows=public_rows,
            split=split,
            expected_scene_count=36,
        )
        private_rows = read_jsonl(
            resolve_under(
                root,
                manifest[f"{split}_private_labels"],
                must_exist=True,
            )
        )
        private = _validate_private_rows(
            private_rows,
            split=split,
            layouts=layouts,
            public=public,
        )
        public_by_split[split] = public
        private_by_split[split] = private
        decoded_by_split[split] = decoded
        pixel_audits[split] = _validate_pixel_semantics(
            split=split,
            private=private,
            layouts=layouts,
            decoded=decoded,
        )

    semantic_payload = _semantic_payload(
        layouts={
            split: tuple(by_split_layouts[split].values())
            for split in ("selection", "confirmation")
        },
        private_rows={
            split: list(private_by_split[split].values())
            for split in ("selection", "confirmation")
        },
        scientific_hashes=scientific_input_hashes(),
    )
    semantic_sha256 = sha256_bytes(canonical_json_bytes(semantic_payload))
    if (
        manifest["semantic_sha256"] != semantic_sha256
        or manifest["dataset_id"] != f"sdstate_{semantic_sha256[:20]}"
    ):
        raise ValueError("prepared semantic identity differs")
    if enforce_delivery_lock:
        lock_path = experiment_root() / "config" / "protocol.lock.json"
        if not lock_path.is_file() or lock_path.is_symlink():
            raise ValueError("delivery protocol lock is missing")
        lock = read_json(lock_path)
        if (
            not isinstance(lock, Mapping)
            or lock.get("protocol_id") != active["protocol_id"]
            or lock.get("expected_dataset_id") != manifest["dataset_id"]
            or lock.get("expected_dataset_semantic_sha256") != semantic_sha256
            or lock.get("scientific_input_hashes") != scientific_input_hashes()
            or lock.get("accuracy_gate_count") != 0
        ):
            raise ValueError("prepared dataset differs from delivery protocol lock")
    schedule_rows = read_jsonl(
        resolve_under(root, manifest["selection_schedule"], must_exist=True)
    )
    canonical_selection_public = [
        public_by_split["selection"][scene_id]
        for scene_id in private_by_split["selection"]
    ]
    expected_schedule = build_schedule(
        public_rows=canonical_selection_public,
        conditions=all_conditions(),
        protocol=active,
        split="selection",
    )
    if schedule_rows != expected_schedule:
        raise ValueError("selection schedule differs from the frozen algorithm/seed")
    schedule_audit = _validate_schedule(
        rows=schedule_rows,
        public=public_by_split["selection"],
        protocol=active,
    )
    artifact_manifest = _verify_artifact_manifest(root)
    return {
        "status": "PASS",
        "protocol_id": active["protocol_id"],
        "dataset_id": manifest["dataset_id"],
        "semantic_sha256": semantic_sha256,
        "artifact_manifest_sha256": sha256_file(
            root / "artifact_manifest.json"
        ),
        "artifact_file_count": artifact_manifest["file_count"],
        "split_scene_counts": {
            split: len(public_by_split[split])
            for split in ("selection", "confirmation")
        },
        "split_layout_counts": {
            split: len(by_split_layouts[split])
            for split in ("selection", "confirmation")
        },
        "pixel_audits": pixel_audits,
        "selection_schedule": schedule_audit,
        "accuracy_thresholds_evaluated": 0,
        "model_calls_performed": 0,
        "delivery_lock_enforced": enforce_delivery_lock,
    }
