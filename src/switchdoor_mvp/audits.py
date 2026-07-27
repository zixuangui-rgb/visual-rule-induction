"""Fail-closed audits for generated scenarios and prepared data releases."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .artifacts import read_jsonl
from .contracts import (
    ALL_RULES,
    ORACLE_SCHEMA_VERSION,
    PERCEPTION_SCHEMA_VERSION,
    PUBLIC_RGB_SCHEMA_VERSION,
    RULE_BY_ID,
    TEMPORAL_SCHEMA_VERSION,
    TRANSITION_INPUT_SCHEMA_VERSION,
    Action,
    Color,
    Episode,
    Position,
    WorldSpec,
    WorldState,
    position_from_mapping,
    rule_from_mapping,
    spec_from_mapping,
    state_from_mapping,
)
from .generator import (
    ScenarioGroup,
    SPLIT_ORDER,
    build_formal_groups,
    iter_episodes,
)
from .probes import (
    PrivateProbe,
    build_private_probes,
    probe_set_sha256,
    probes_pairwise_distinguish_all_rules,
    transition_input_signature,
)
from .protocol import canonical_json_bytes, sha256_file
from .renderer import (
    encode_png_rgb,
    load_renderer_config,
    render_png_bytes,
    render_rgb,
    switch_visibility_report,
)
from .scientific_inputs import validate_prepared_scientific_inputs
from .world import compatible_rules, execute, reachable_states, step


PUBLIC_FORBIDDEN_KEYS = {
    "target",
    "label",
    "rule",
    "rule_config_id",
    "ground_truth_rule",
    "scenario_group_id",
    "split",
    "world_spec",
    "symbolic_state_trace",
    "private_probes",
}


def _interaction_colors(episode: Episode) -> tuple[str | None, ...]:
    return tuple(
        (
            episode.spec.switch_at(episode.states[index].agent).value
            if episode.spec.switch_at(episode.states[index].agent) is not None
            else None
        )
        for index, action in enumerate(episode.actions)
        if action is Action.INTERACT
    )


def audit_scenario_groups(
    groups: Sequence[ScenarioGroup],
    protocol: Mapping[str, Any],
    *,
    require_formal_counts: bool = True,
) -> dict[str, Any]:
    """Validate the causal structure before any files are exposed to a model."""

    if not groups:
        raise ValueError("scenario group collection is empty")
    renderer_config = load_renderer_config()
    episodes = tuple(iter_episodes(groups))
    group_ids = [group.shell.scenario_group_id for group in groups]
    episode_ids = [episode.episode_id for episode in episodes]
    if len(group_ids) != len(set(group_ids)):
        raise ValueError("scenario_group_id collision")
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("episode_id collision")

    split_group_counts = Counter(group.shell.split for group in groups)
    split_episode_counts = Counter(episode.split for episode in episodes)
    if require_formal_counts:
        expected = protocol["data"]["splits"]
        for split in SPLIT_ORDER:
            if split_group_counts[split] != int(expected[split]["groups"]):
                raise ValueError(f"formal group count mismatch for {split}")
            if split_episode_counts[split] != int(expected[split]["episodes"]):
                raise ValueError(f"formal episode count mismatch for {split}")

    disjoint_keys = tuple(protocol["data"]["cross_split_disjoint_keys"])
    values_by_split: dict[str, dict[str, set[str]]] = {
        split: {key: set() for key in disjoint_keys} for split in SPLIT_ORDER
    }
    nuisance_rule_counts: dict[str, Counter[tuple[object, ...]]] = {
        split: Counter() for split in SPLIT_ORDER
    }
    nuisance_keys = tuple(protocol["data"]["repeated_nuisance_balance_keys"])
    nuisance_levels = {
        key: {
            canonical_json_bytes(group.shell.private_dict()[key])
            for group in groups
        }
        for key in nuisance_keys
    }
    nuisance_marginals: dict[str, dict[str, Counter[bytes]]] = {
        split: {key: Counter() for key in nuisance_keys}
        for split in SPLIT_ORDER
    }
    terminal_png_hashes: dict[str, str] = {}
    total_probes = 0
    symbolic_unique = 0
    rendered_unique = 0
    mapping_witnesses = 0
    response_witnesses = 0
    public_signatures: dict[str, str] = {}
    minimum_visible_pixels: int | None = None
    minimum_visible_fraction: float | None = None

    for group in groups:
        shell = group.shell
        split = shell.split
        shell_values = shell.private_dict()
        for key in disjoint_keys:
            raw_value = shell_values.get(key)
            if not isinstance(raw_value, str):
                raise ValueError(f"disjoint shell key is not text: {key}")
            values_by_split[split][key].add(raw_value)
        for key in nuisance_keys:
            nuisance_marginals[split][key][
                canonical_json_bytes(shell_values[key])
            ] += 1

        for color in (Color.RED, Color.BLUE):
            visibility = switch_visibility_report(
                shell.spec,
                color,
                renderer_config,
            )
            pixels = int(visibility["occupied_color_pixels"])
            fraction = float(visibility["occupied_visible_fraction"])
            minimum_visible_pixels = (
                pixels
                if minimum_visible_pixels is None
                else min(minimum_visible_pixels, pixels)
            )
            minimum_visible_fraction = (
                fraction
                if minimum_visible_fraction is None
                else min(minimum_visible_fraction, fraction)
            )
            if (
                pixels
                < int(
                    protocol["renderer"][
                        "minimum_occupied_switch_visible_color_pixels"
                    ]
                )
                or fraction
                < float(
                    protocol["renderer"][
                        "minimum_occupied_switch_visible_color_fraction"
                    ]
                )
            ):
                raise ValueError("occupied switch color visibility is below protocol")

        base_positions = tuple(state.agent for state in group.episodes[0].states)
        base_terminated = tuple(state.terminated for state in group.episodes[0].states)
        base_interactions = _interaction_colors(group.episodes[0])
        rendered_histories = {
            rule: tuple(
                render_rgb(shell.spec, state, renderer_config)
                for state in execute(shell.spec, shell.actions, rule)
            )
            for rule in ALL_RULES
        }
        terminal_states = set()
        terminal_pngs = set()
        for episode in group.episodes:
            if tuple(state.agent for state in episode.states) != base_positions:
                raise ValueError("agent path varies across rules inside a group")
            if tuple(state.terminated for state in episode.states) != base_terminated:
                raise ValueError("termination trace varies across rules inside a group")
            if any(state.terminated for state in episode.states):
                raise ValueError("diagnostic history terminates before inference")
            if _interaction_colors(episode) != base_interactions:
                raise ValueError("INTERACT switch identity varies across rules")
            if any(color is None for color in base_interactions):
                raise ValueError("planned INTERACT did not occur on a switch")
            compatible = compatible_rules(
                episode.spec,
                episode.actions,
                episode.states,
            )
            if compatible != (episode.rule,):
                raise ValueError(
                    f"history is not uniquely identifiable: {episode.episode_id}"
                )
            symbolic_unique += 1
            gold_frames = rendered_histories[episode.rule]
            visible_compatible = tuple(
                candidate
                for candidate in ALL_RULES
                if rendered_histories[candidate] == gold_frames
            )
            if visible_compatible != (episode.rule,):
                raise ValueError(
                    "rendered RGB history is not uniquely identifiable: "
                    f"{episode.episode_id}"
                )
            rendered_unique += 1
            wrong_mapping = next(
                candidate
                for candidate in ALL_RULES
                if candidate.switch_mapping != episode.rule.switch_mapping
                and candidate.door_response == episode.rule.door_response
            )
            wrong_response = next(
                candidate
                for candidate in ALL_RULES
                if candidate.switch_mapping == episode.rule.switch_mapping
                and candidate.door_response != episode.rule.door_response
            )
            counterfactual_mapping_frames = rendered_histories[wrong_mapping]
            counterfactual_response_frames = rendered_histories[wrong_response]
            mapping_witnesses += int(counterfactual_mapping_frames != gold_frames)
            response_witnesses += int(counterfactual_response_frames != gold_frames)
            signature = hashlib.sha256(
                canonical_json_bytes(
                    {
                        "actions": [
                            action.value for action in episode.actions
                        ],
                        "frame_pixel_sha256": [
                            hashlib.sha256(frame).hexdigest()
                            for frame in gold_frames
                        ],
                    }
                )
            ).hexdigest()
            previous_target = public_signatures.setdefault(
                signature,
                episode.rule.config_id,
            )
            if previous_target != episode.rule.config_id:
                raise ValueError(
                    "identical public RGB history/actions have conflicting labels"
                )
            terminal_states.add(canonical_json_bytes(episode.states[-1].to_dict()))
            terminal_pngs.add(
                encode_png_rgb(
                    gold_frames[-1],
                    int(renderer_config["width"]),
                    int(renderer_config["height"]),
                    compression_level=int(
                        renderer_config["png_compression_level"]
                    ),
                )
            )
            probes = build_private_probes(episode, protocol)
            total_probes += len(probes)
            nuisance = (
                shell.template_name,
                shell.movement_delta,
                shell.first_switch_color.value,
                shell.action_trace_sha256,
                episode.rule.config_id,
            )
            nuisance_rule_counts[split][nuisance] += 1
        if len(terminal_states) != 1:
            raise ValueError("final full public state differs across rules")
        if len(terminal_pngs) != 1:
            raise ValueError("final PNG differs across rules")
        terminal_png_hashes[shell.scenario_group_id] = __import__(
            "hashlib"
        ).sha256(next(iter(terminal_pngs))).hexdigest()

    for key in disjoint_keys:
        for left_index, left in enumerate(SPLIT_ORDER):
            for right in SPLIT_ORDER[left_index + 1 :]:
                overlap = values_by_split[left][key] & values_by_split[right][key]
                if overlap:
                    raise ValueError(
                        f"cross-split overlap for {key}: {sorted(overlap)[:3]}"
                    )

    nuisance_ranges: dict[str, dict[str, int]] = {}
    for split in SPLIT_ORDER:
        nuisance_ranges[split] = {}
        for key in nuisance_keys:
            counts = nuisance_marginals[split][key]
            values = [counts[level] for level in nuisance_levels[key]]
            value_range = max(values) - min(values)
            nuisance_ranges[split][key] = value_range
            if value_range > 1:
                raise ValueError(
                    f"split marginal imbalance exceeds one for {split}.{key}"
                )

    # Nuisances may repeat, but every scenario block contains all four rules.
    # Consequently every nuisance bucket must have identical C0-C3 counts.
    for split in SPLIT_ORDER:
        by_nuisance: dict[tuple[object, ...], Counter[str]] = defaultdict(Counter)
        for key_with_rule, count in nuisance_rule_counts[split].items():
            by_nuisance[key_with_rule[:-1]][str(key_with_rule[-1])] += count
        for nuisance, counts in by_nuisance.items():
            if set(counts) != {rule.config_id for rule in ALL_RULES}:
                raise ValueError(f"rule missing from nuisance bucket {nuisance!r}")
            if len(set(counts.values())) != 1:
                raise ValueError(f"rule imbalance in nuisance bucket {nuisance!r}")

    return {
        "status": "PASS",
        "scenario_groups": len(groups),
        "episodes": len(episodes),
        "split_group_counts": dict(sorted(split_group_counts.items())),
        "split_episode_counts": dict(sorted(split_episode_counts.items())),
        "private_probes": total_probes,
        "symbolically_unique_histories": symbolic_unique,
        "rendered_unique_histories": rendered_unique,
        "mapping_visual_witnesses": mapping_witnesses,
        "response_visual_witnesses": response_witnesses,
        "cross_label_public_input_collisions": 0,
        "minimum_occupied_switch_visible_color_pixels": minimum_visible_pixels,
        "minimum_occupied_switch_visible_color_fraction": minimum_visible_fraction,
        "split_nuisance_marginal_ranges": nuisance_ranges,
        "terminal_png_hashes": terminal_png_hashes,
        "checked": [
            "four_complete_rules_per_group",
            "unique_episode_and_group_ids",
            "cross_split_shell_disjointness",
            "nuisance_rule_balance",
            "agent_and_termination_trace_alignment",
            "interaction_switch_alignment",
            "no_early_termination",
            "unique_rule_identifiability",
            "unique_rendered_history_identifiability",
            "zero_cross_label_public_input_collisions",
            "mapping_and_response_visual_witnesses",
            "occupied_switch_visibility",
            "split_marginal_nuisance_balance",
            "full_terminal_state_equality",
            "terminal_png_equality",
            "private_probe_distinguishability",
            "private_probe_history_disjointness",
        ],
    }


def _walk_keys(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def audit_public_manifest(path: Path, *, expected_count: int | None = None) -> int:
    """Check that a normal-RGB manifest exposes only the narrow public schema."""

    count = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid public JSONL at {path}:{line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError("public manifest row must be an object")
        if set(row) != {"schema_version", "episode_id", "input"}:
            raise ValueError("public manifest exposes unsupported top-level fields")
        if row["schema_version"] != PUBLIC_RGB_SCHEMA_VERSION:
            raise ValueError("public manifest schema version differs")
        if set(_walk_keys(row)) & PUBLIC_FORBIDDEN_KEYS:
            raise ValueError("public manifest contains a private or label key")
        inputs = row.get("input")
        if not isinstance(inputs, dict) or set(inputs) != {"frame_paths", "actions"}:
            raise ValueError("public input contract changed")
        if len(inputs["frame_paths"]) != len(inputs["actions"]) + 1:
            raise ValueError("public frame/action alignment is invalid")
        count += 1
    if expected_count is not None and count != expected_count:
        raise ValueError(f"public denominator mismatch: {count} != {expected_count}")
    return count


def _position_from_mapping(value: Mapping[str, Any]) -> Position:
    return position_from_mapping(value)


def _state_from_mapping(value: Mapping[str, Any]) -> WorldState:
    return state_from_mapping(value)


def _spec_from_mapping(value: Mapping[str, Any]) -> WorldSpec:
    return spec_from_mapping(value)


def _safe_prepared_file(
    prepared_root: Path,
    relative: str,
) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts or not candidate.parts:
        raise ValueError(f"unsafe prepared relative path: {relative}")
    path = prepared_root / candidate
    if path.is_symlink():
        raise ValueError(f"prepared artifacts may not be symlinks: {relative}")
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(prepared_root.resolve(strict=True))
    except ValueError as exc:
        raise ValueError(f"prepared path escapes release root: {relative}") from exc
    if not resolved.is_file():
        raise ValueError(f"prepared path is not a regular file: {relative}")
    return resolved


def audit_on_disk_semantic_binding(
    prepared_root: Path,
    protocol: Mapping[str, Any],
    *,
    expected_groups: Sequence[ScenarioGroup],
) -> dict[str, Any]:
    """Bind every persisted model input to live regenerated protocol truth."""

    expected_episodes = {
        episode.episode_id: episode
        for episode in iter_episodes(expected_groups)
    }
    if not expected_episodes:
        raise ValueError("semantic disk audit requires expected episodes")
    renderer_path = prepared_root / "locks" / "config" / "renderer.json"
    renderer_config = load_renderer_config(renderer_path)
    frame_rows = read_jsonl(
        prepared_root / "scorer_only" / "frame_integrity.jsonl"
    )
    frame_by_id: dict[str, Mapping[str, Any]] = {}
    for row in frame_rows:
        if set(row) != {"schema_version", "episode_id", "frames"}:
            raise ValueError("frame-integrity row fields differ")
        if row["schema_version"] != "switchdoor-frame-integrity-v2":
            raise ValueError("frame-integrity schema version differs")
        episode_id = row["episode_id"]
        if not isinstance(episode_id, str) or episode_id in frame_by_id:
            raise ValueError("frame-integrity episode ID is invalid or duplicated")
        frame_by_id[episode_id] = row
    if set(frame_by_id) != set(expected_episodes):
        raise ValueError("frame-integrity episode set differs from regenerated data")

    expected_public_frame_paths: set[str] = set()
    checked_frames = 0
    checked_episodes = 0
    oracle_rows_checked = 0
    for split in SPLIT_ORDER:
        expected_split = {
            episode_id: episode
            for episode_id, episode in expected_episodes.items()
            if episode.split == split
        }
        public_rows = read_jsonl(
            prepared_root / "public" / "manifests" / f"{split}.jsonl"
        )
        scorer_rows = read_jsonl(
            prepared_root / "scorer_only" / "episodes" / f"{split}.jsonl"
        )
        oracle_rows = read_jsonl(
            prepared_root / "controls" / "oracle" / f"{split}.jsonl"
        )
        public_by_id = {
            str(row.get("episode_id")): row for row in public_rows
        }
        scorer_by_id = {
            str(row.get("episode_id")): row for row in scorer_rows
        }
        oracle_by_id = {
            str(row.get("episode_id")): row for row in oracle_rows
        }
        expected_ids = set(expected_split)
        if (
            set(public_by_id) != expected_ids
            or set(scorer_by_id) != expected_ids
            or set(oracle_by_id) != expected_ids
            or len(public_by_id) != len(public_rows)
            or len(scorer_by_id) != len(scorer_rows)
            or len(oracle_by_id) != len(oracle_rows)
        ):
            raise ValueError(
                f"public/scorer/oracle episode binding differs for {split}"
            )
        for episode_id, episode in expected_split.items():
            if scorer_by_id[episode_id] != episode.private_dict():
                raise ValueError(
                    f"persisted scorer episode differs from regeneration: {episode_id}"
                )
            public = public_by_id[episode_id]
            inputs = public.get("input")
            if (
                public.get("schema_version") != PUBLIC_RGB_SCHEMA_VERSION
                or not isinstance(inputs, Mapping)
                or inputs.get("actions")
                != [action.value for action in episode.actions]
            ):
                raise ValueError(
                    f"public action/schema binding differs: {episode_id}"
                )
            frame_paths = inputs.get("frame_paths")
            expected_paths = [
                (
                    Path("frames")
                    / episode_id
                    / f"frame_{index:03d}.png"
                ).as_posix()
                for index in range(len(episode.states))
            ]
            if frame_paths != expected_paths:
                raise ValueError(
                    f"public frame order/path binding differs: {episode_id}"
                )
            integrity = frame_by_id[episode_id].get("frames")
            if not isinstance(integrity, list) or len(integrity) != len(expected_paths):
                raise ValueError("frame-integrity denominator differs")
            for frame_index, (relative, state, stored) in enumerate(
                zip(expected_paths, episode.states, integrity, strict=True)
            ):
                if not isinstance(stored, Mapping) or set(stored) != {
                    "frame_index",
                    "relative_path",
                    "pixel_sha256",
                    "png_sha256",
                }:
                    raise ValueError("frame-integrity item fields differ")
                if (
                    stored["frame_index"] != frame_index
                    or stored["relative_path"] != relative
                ):
                    raise ValueError("frame-integrity index/path differs")
                path = _safe_prepared_file(
                    prepared_root,
                    (Path("public") / relative).as_posix(),
                )
                expected_rgb = render_rgb(episode.spec, state, renderer_config)
                expected_png = render_png_bytes(
                    episode.spec,
                    state,
                    renderer_config,
                )
                actual_png = path.read_bytes()
                pixel_sha = hashlib.sha256(expected_rgb).hexdigest()
                png_sha = hashlib.sha256(expected_png).hexdigest()
                if (
                    actual_png != expected_png
                    or stored["pixel_sha256"] != pixel_sha
                    or stored["png_sha256"] != png_sha
                ):
                    raise ValueError(
                        f"persisted PNG/state/hash binding differs: "
                        f"{episode_id} frame {frame_index}"
                    )
                expected_public_frame_paths.add(relative)
                checked_frames += 1

            oracle = oracle_by_id[episode_id]
            expected_oracle = {
                "schema_version": ORACLE_SCHEMA_VERSION,
                "episode_id": episode_id,
                "input": {
                    "world_spec": episode.spec.to_dict(),
                    "states": [state.to_dict() for state in episode.states],
                    "actions": [action.value for action in episode.actions],
                },
            }
            if oracle != expected_oracle:
                raise ValueError(
                    f"oracle input differs from regenerated truth: {episode_id}"
                )
            oracle_input = oracle["input"]
            parsed_spec = spec_from_mapping(oracle_input["world_spec"])
            parsed_states = tuple(
                state_from_mapping(state) for state in oracle_input["states"]
            )
            parsed_actions = tuple(Action(action) for action in oracle_input["actions"])
            if compatible_rules(
                parsed_spec,
                parsed_actions,
                parsed_states,
            ) != (episode.rule,):
                raise ValueError(f"oracle input is not uniquely solvable: {episode_id}")
            checked_episodes += 1
            oracle_rows_checked += 1

    actual_frame_paths = {
        path.relative_to(prepared_root / "public").as_posix()
        for path in (prepared_root / "public" / "frames").rglob("*")
        if path.is_file()
    }
    if actual_frame_paths != expected_public_frame_paths:
        raise ValueError("public frame tree has missing or orphan PNG files")

    perception_public = read_jsonl(
        prepared_root / "public" / "manifests" / "perception.jsonl"
    )
    perception_labels = read_jsonl(
        prepared_root / "scorer_only" / "labels" / "perception.jsonl"
    )
    public_by_fixture = {
        str(row.get("fixture_id")): row for row in perception_public
    }
    label_by_fixture = {
        str(row.get("fixture_id")): row for row in perception_labels
    }
    if (
        not public_by_fixture
        or set(public_by_fixture) != set(label_by_fixture)
        or len(public_by_fixture) != len(perception_public)
        or len(label_by_fixture) != len(perception_labels)
    ):
        raise ValueError("perception public/private fixture binding differs")
    perception_layouts: set[str] = set()
    perception_pngs: set[str] = set()
    expected_perception_paths: set[str] = set()
    perception_target_counts: Counter[tuple[str, str, str]] = Counter()
    formal_layouts = {group.shell.layout_sha256 for group in expected_groups}
    for fixture_id, public in public_by_fixture.items():
        if (
            set(public) != {"schema_version", "fixture_id", "image_path"}
            or public["schema_version"] != PERCEPTION_SCHEMA_VERSION
        ):
            raise ValueError("perception public schema differs")
        label = label_by_fixture[fixture_id]
        if set(label) != {
            "schema_version",
            "fixture_id",
            "world_spec",
            "state",
            "target",
            "layout_sha256",
            "image_integrity",
        } or label["schema_version"] != "switchdoor-perception-label-v2":
            raise ValueError("perception private schema differs")
        spec = spec_from_mapping(label["world_spec"])
        state = state_from_mapping(label["state"])
        layout_sha = hashlib.sha256(
            canonical_json_bytes(spec.to_dict())
        ).hexdigest()
        if (
            label["layout_sha256"] != layout_sha
            or layout_sha in formal_layouts
            or layout_sha in perception_layouts
        ):
            raise ValueError("perception layout is duplicated or leaks a formal layout")
        perception_layouts.add(layout_sha)
        occupied = spec.switch_at(state.agent)
        if occupied is None:
            raise ValueError("perception fixture does not place the agent on a switch")
        expected_target = {
            "agent_on_switch": occupied.value,
            "red_door": "open" if state.red_door_open else "closed",
            "blue_door": "open" if state.blue_door_open else "closed",
        }
        if label["target"] != expected_target:
            raise ValueError("perception target differs from rendered symbolic state")
        expected_relative = (Path("perception") / f"{fixture_id}.png").as_posix()
        if public["image_path"] != expected_relative:
            raise ValueError("perception image path differs from fixture ID")
        expected_perception_paths.add(expected_relative)
        path = _safe_prepared_file(
            prepared_root,
            (Path("public") / expected_relative).as_posix(),
        )
        expected_rgb = render_rgb(spec, state, renderer_config)
        expected_png = render_png_bytes(spec, state, renderer_config)
        integrity = label["image_integrity"]
        if (
            not isinstance(integrity, Mapping)
            or integrity.get("pixel_sha256")
            != hashlib.sha256(expected_rgb).hexdigest()
            or integrity.get("png_sha256")
            != hashlib.sha256(expected_png).hexdigest()
            or path.read_bytes() != expected_png
        ):
            raise ValueError("perception image/state/hash binding differs")
        perception_pngs.add(hashlib.sha256(expected_png).hexdigest())
        perception_target_counts[
            (
                expected_target["agent_on_switch"],
                expected_target["red_door"],
                expected_target["blue_door"],
            )
        ] += 1
    expected_perception = int(protocol["data"]["perception_fixture_count"])
    if (
        len(perception_layouts) != expected_perception
        or len(perception_pngs) != expected_perception
    ):
        raise ValueError("perception fixtures are not independent and unique")
    expected_perception_cell = expected_perception // 8
    expected_perception_cells = {
        (switch, red, blue)
        for switch in ("red", "blue")
        for red in ("open", "closed")
        for blue in ("open", "closed")
    }
    if (
        expected_perception % 8
        or set(perception_target_counts) != expected_perception_cells
        or set(perception_target_counts.values()) != {expected_perception_cell}
    ):
        raise ValueError("perception fixtures are not exactly balanced by target cell")
    actual_perception_paths = {
        path.relative_to(prepared_root / "public").as_posix()
        for path in (prepared_root / "public" / "perception").rglob("*")
        if path.is_file()
    }
    if actual_perception_paths != expected_perception_paths:
        raise ValueError("perception tree has missing or orphan PNG files")

    temporal_public = read_jsonl(
        prepared_root / "public" / "manifests" / "temporal.jsonl"
    )
    temporal_labels = read_jsonl(
        prepared_root / "scorer_only" / "labels" / "temporal.jsonl"
    )
    temporal_public_by_id = {
        str(row.get("fixture_id")): row for row in temporal_public
    }
    temporal_label_by_id = {
        str(row.get("fixture_id")): row for row in temporal_labels
    }
    if (
        not temporal_public_by_id
        or set(temporal_public_by_id) != set(temporal_label_by_id)
        or len(temporal_public_by_id) != len(temporal_public)
        or len(temporal_label_by_id) != len(temporal_labels)
    ):
        raise ValueError("temporal public/private fixture binding differs")

    temporal_layouts: set[str] = set()
    temporal_pngs: set[str] = set()
    expected_temporal_paths: set[str] = set()
    temporal_rule_counts: Counter[str] = Counter()
    temporal_order_counts: Counter[str] = Counter()
    for fixture_id, public in temporal_public_by_id.items():
        if (
            set(public) != {"schema_version", "fixture_id", "input"}
            or public["schema_version"] != TEMPORAL_SCHEMA_VERSION
        ):
            raise ValueError("temporal public schema differs")
        public_input = public["input"]
        if (
            not isinstance(public_input, Mapping)
            or set(public_input) != {"frame_paths", "actions"}
            or not isinstance(public_input["frame_paths"], list)
            or not isinstance(public_input["actions"], list)
        ):
            raise ValueError("temporal public input schema differs")
        label = temporal_label_by_id[fixture_id]
        if (
            set(label)
            != {
                "schema_version",
                "fixture_id",
                "layout_sha256",
                "world_spec",
                "rule_config_id",
                "states",
                "actions",
                "target",
                "frame_integrity",
            }
            or label["schema_version"] != "switchdoor-temporal-label-v2"
        ):
            raise ValueError("temporal private schema differs")
        spec = spec_from_mapping(label["world_spec"])
        layout_sha = hashlib.sha256(
            canonical_json_bytes(spec.to_dict())
        ).hexdigest()
        if (
            label["layout_sha256"] != layout_sha
            or layout_sha in formal_layouts
            or layout_sha in perception_layouts
            or layout_sha in temporal_layouts
        ):
            raise ValueError("temporal layout is duplicated or leaks another panel")
        temporal_layouts.add(layout_sha)
        rule_id = label["rule_config_id"]
        if not isinstance(rule_id, str) or rule_id not in RULE_BY_ID:
            raise ValueError("temporal rule_config_id is invalid")
        temporal_rule_counts[rule_id] += 1
        raw_states = label["states"]
        raw_actions = label["actions"]
        if (
            not isinstance(raw_states, list)
            or not isinstance(raw_actions, list)
            or len(raw_states) != 3
            or len(raw_actions) != 2
        ):
            raise ValueError("temporal history length differs")
        states = tuple(state_from_mapping(value) for value in raw_states)
        actions = tuple(Action(value) for value in raw_actions)
        replayed = execute(spec, actions, RULE_BY_ID[rule_id])
        if replayed != states:
            raise ValueError("temporal symbolic history differs from executor replay")
        transitions: list[dict[str, object]] = []
        for before, after in zip(states[:-1], states[1:], strict=True):
            transitions.append(
                {
                    "agent_moved": before.agent != after.agent,
                    "red_door_change": (
                        "no_change"
                        if before.red_door_open == after.red_door_open
                        else (
                            "closed_to_open"
                            if after.red_door_open
                            else "open_to_closed"
                        )
                    ),
                    "blue_door_change": (
                        "no_change"
                        if before.blue_door_open == after.blue_door_open
                        else (
                            "closed_to_open"
                            if after.blue_door_open
                            else "open_to_closed"
                        )
                    ),
                }
            )
        if label["target"] != {"transitions": transitions}:
            raise ValueError("temporal target differs from replayed transitions")
        if (
            public_input["actions"] != raw_actions
            or sum(bool(item["agent_moved"]) for item in transitions) != 1
            or sum(
                item["red_door_change"] != "no_change"
                or item["blue_door_change"] != "no_change"
                for item in transitions
            )
            != 1
        ):
            raise ValueError("temporal actions/events do not satisfy the calibration design")
        event_kinds = tuple(
            "move"
            if bool(item["agent_moved"])
            else "door_change"
            for item in transitions
        )
        if event_kinds == ("move", "door_change"):
            temporal_order_counts["move_then_interact"] += 1
        elif event_kinds == ("door_change", "move"):
            temporal_order_counts["interact_then_move"] += 1
        else:
            raise ValueError("temporal fixture has an invalid event order")
        expected_paths = [
            (
                Path("temporal")
                / fixture_id
                / f"frame_{index:03d}.png"
            ).as_posix()
            for index in range(3)
        ]
        if public_input["frame_paths"] != expected_paths:
            raise ValueError("temporal frame order/path binding differs")
        integrity_rows = label["frame_integrity"]
        if not isinstance(integrity_rows, list) or len(integrity_rows) != 3:
            raise ValueError("temporal frame-integrity denominator differs")
        for frame_index, (relative, state, integrity) in enumerate(
            zip(expected_paths, states, integrity_rows, strict=True)
        ):
            if (
                not isinstance(integrity, Mapping)
                or set(integrity)
                != {
                    "frame_index",
                    "relative_path",
                    "pixel_sha256",
                    "png_sha256",
                }
                or integrity["frame_index"] != frame_index
                or integrity["relative_path"] != relative
            ):
                raise ValueError("temporal frame-integrity schema/order differs")
            path = _safe_prepared_file(
                prepared_root,
                (Path("public") / relative).as_posix(),
            )
            expected_rgb = render_rgb(spec, state, renderer_config)
            expected_png = render_png_bytes(spec, state, renderer_config)
            png_sha = hashlib.sha256(expected_png).hexdigest()
            if (
                path.read_bytes() != expected_png
                or integrity["pixel_sha256"]
                != hashlib.sha256(expected_rgb).hexdigest()
                or integrity["png_sha256"] != png_sha
            ):
                raise ValueError("temporal image/state/hash binding differs")
            expected_temporal_paths.add(relative)
            temporal_pngs.add(png_sha)
    expected_temporal = int(protocol["data"]["temporal_fixture_count"])
    if (
        len(temporal_layouts) != expected_temporal
        or len(temporal_pngs) != expected_temporal * 3
    ):
        raise ValueError("temporal fixtures are not independent and visually unique")
    if (
        expected_temporal % len(ALL_RULES)
        or set(temporal_rule_counts) != {rule.config_id for rule in ALL_RULES}
        or set(temporal_rule_counts.values())
        != {expected_temporal // len(ALL_RULES)}
        or expected_temporal % 2
        or temporal_order_counts
        != Counter(
            {
                "move_then_interact": expected_temporal // 2,
                "interact_then_move": expected_temporal // 2,
            }
        )
    ):
        raise ValueError("temporal fixtures are not balanced by rule and event order")
    actual_temporal_paths = {
        path.relative_to(prepared_root / "public").as_posix()
        for path in (prepared_root / "public" / "temporal").rglob("*")
        if path.is_file()
    }
    if actual_temporal_paths != expected_temporal_paths:
        raise ValueError("temporal tree has missing or orphan PNG files")

    return {
        "status": "PASS",
        "episodes_checked": checked_episodes,
        "frames_checked": checked_frames,
        "oracle_rows_checked": oracle_rows_checked,
        "perception_fixtures_checked": len(perception_layouts),
        "temporal_fixtures_checked": len(temporal_layouts),
        "temporal_frames_checked": len(expected_temporal_paths),
        "orphan_public_frames": 0,
    }


def audit_on_disk_probe_novelty(
    prepared_root: Path,
    protocol: Mapping[str, Any],
    *,
    require_formal_counts: bool,
) -> dict[str, Any]:
    """Recompute held-out transition inputs from persisted scorer artifacts."""

    expected_per_episode = int(protocol["probes"]["private_probes_per_episode"])
    episode_records: dict[str, tuple[WorldSpec, Any, frozenset[str], str]] = {}
    private_probe_episodes = 0
    private_probe_count = 0
    private_probe_overlap_count = 0
    private_probe_duplicate_signature_count = 0
    private_probe_unreachable_count = 0
    private_probe_rule_insensitive_count = 0

    for split in SPLIT_ORDER:
        scorer_rows = read_jsonl(
            prepared_root / "scorer_only" / "episodes" / f"{split}.jsonl"
        )
        expected_split = (
            int(protocol["data"]["splits"][split]["episodes"])
            if require_formal_counts
            else len(scorer_rows)
        )
        if len(scorer_rows) != expected_split:
            raise ValueError(f"scorer episode denominator mismatch for {split}")
        for row in scorer_rows:
            episode_id = row.get("episode_id")
            if not isinstance(episode_id, str) or episode_id in episode_records:
                raise ValueError("scorer episode ID is missing or duplicated")
            raw_spec = row.get("world_spec")
            raw_states = row.get("symbolic_state_trace")
            raw_actions = row.get("actions")
            if (
                not isinstance(raw_spec, Mapping)
                or not isinstance(raw_states, list)
                or not isinstance(raw_actions, list)
                or len(raw_states) != len(raw_actions) + 1
            ):
                raise ValueError("scorer episode history is malformed")
            spec = _spec_from_mapping(raw_spec)
            states = tuple(
                _state_from_mapping(item)
                for item in raw_states
                if isinstance(item, Mapping)
            )
            actions = tuple(Action(item) for item in raw_actions)
            if len(states) != len(raw_states):
                raise ValueError("scorer episode contains a non-object state")
            visible = frozenset(
                transition_input_signature(spec, before, action)
                for before, action in zip(states[:-1], actions)
            )
            split_value = row.get("split")
            if split_value != split:
                raise ValueError("scorer episode split differs from file location")
            episode_records[episode_id] = (
                spec,
                rule_from_mapping(row["ground_truth_rule"]),
                visible,
                split,
            )

        probe_rows = read_jsonl(
            prepared_root / "scorer_only" / "private_probes" / f"{split}.jsonl"
        )
        if len(probe_rows) != expected_split:
            raise ValueError(f"private-probe denominator mismatch for {split}")
        seen_episode_ids: set[str] = set()
        for row in probe_rows:
            if set(row) != {"episode_id", "probe_set_sha256", "probes"}:
                raise ValueError("private-probe row fields differ")
            episode_id = row["episode_id"]
            if (
                not isinstance(episode_id, str)
                or episode_id in seen_episode_ids
                or episode_id not in episode_records
                or episode_records[episode_id][3] != split
            ):
                raise ValueError("private-probe episode identity is invalid")
            seen_episode_ids.add(episode_id)
            raw_probes = row["probes"]
            if (
                not isinstance(raw_probes, list)
                or len(raw_probes) != expected_per_episode
            ):
                raise ValueError("private-probe count differs from protocol")
            spec, gold_rule, visible, _ = episode_records[episode_id]
            reachable = reachable_states(spec, gold_rule)
            probes: list[PrivateProbe] = []
            signatures: list[str] = []
            for item in raw_probes:
                if not isinstance(item, Mapping) or set(item) != {
                    "probe_id",
                    "transition_input_signature",
                    "before_state",
                    "action",
                    "expected_next_state",
                    "diagnoses",
                }:
                    raise ValueError("private-probe item fields differ")
                before = _state_from_mapping(item["before_state"])
                action = Action(item["action"])
                expected_after = _state_from_mapping(item["expected_next_state"])
                signature = transition_input_signature(spec, before, action)
                if item["transition_input_signature"] != signature:
                    raise ValueError("private-probe transition signature differs")
                if step(spec, before, action, gold_rule) != expected_after:
                    raise ValueError("private-probe gold executor output differs")
                if (
                    before not in reachable
                    or before.terminated
                    or before.agent == spec.goal
                    or action is not Action.INTERACT
                    or spec.switch_at(before.agent) is None
                ):
                    private_probe_unreachable_count += 1
                    raise ValueError(
                        "private probe is not a reachable, live on-switch interaction"
                    )
                outputs = {
                    step(spec, before, action, candidate)
                    for candidate in ALL_RULES
                }
                if len(outputs) <= 1:
                    private_probe_rule_insensitive_count += 1
                    raise ValueError("private probe is not rule-sensitive")
                signatures.append(signature)
                private_probe_overlap_count += int(signature in visible)
                diagnoses = item["diagnoses"]
                if (
                    not isinstance(diagnoses, list)
                    or not diagnoses
                    or any(not isinstance(value, str) for value in diagnoses)
                ):
                    raise ValueError("private-probe diagnoses are invalid")
                probes.append(
                    PrivateProbe(
                        probe_id=item["probe_id"],
                        transition_input_signature=signature,
                        before=before,
                        action=action,
                        expected_after=expected_after,
                        diagnoses=tuple(diagnoses),
                    )
                )
            duplicate_count = len(signatures) - len(set(signatures))
            private_probe_duplicate_signature_count += duplicate_count
            if duplicate_count:
                raise ValueError("private-probe transition inputs are duplicated")
            if any(signature in visible for signature in signatures):
                raise ValueError("private probes overlap the visible history")
            if not probes_pairwise_distinguish_all_rules(spec, probes):
                raise ValueError("private probes do not pairwise distinguish all rules")
            minimum_separation = int(
                protocol["probes"]["minimum_pairwise_rule_separation"]
            )
            for left_index, left in enumerate(ALL_RULES):
                for right in ALL_RULES[left_index + 1 :]:
                    separation = sum(
                        step(spec, probe.before, probe.action, left)
                        != step(spec, probe.before, probe.action, right)
                        for probe in probes
                    )
                    if separation < minimum_separation:
                        raise ValueError(
                            "private probes violate the pairwise separation minimum"
                        )
            maximum_wrong_correct = int(
                protocol["probes"]["maximum_wrong_rule_correct"]
            )
            for candidate in ALL_RULES:
                if candidate == gold_rule:
                    continue
                wrong_correct = sum(
                    step(spec, probe.before, probe.action, candidate)
                    == probe.expected_after
                    for probe in probes
                )
                if wrong_correct > maximum_wrong_correct:
                    raise ValueError(
                        "private probes let a wrong rule pass too many transitions"
                    )
            if row["probe_set_sha256"] != probe_set_sha256(probes):
                raise ValueError("private-probe set digest differs")
            private_probe_episodes += 1
            private_probe_count += len(probes)
        if seen_episode_ids != {
            episode_id
            for episode_id, (_, _, _, episode_split) in episode_records.items()
            if episode_split == split
        }:
            raise ValueError("private-probe/scorer episode IDs differ")

    rule_use_rows = read_jsonl(
        prepared_root / "controls" / "rule_use_subset.jsonl"
    )
    expected_rule_use = (
        int(protocol["probes"]["rule_use_subset_episodes"])
        if require_formal_counts
        else len(rule_use_rows)
    )
    if len(rule_use_rows) != expected_rule_use:
        raise ValueError("rule-use denominator differs from protocol")
    rule_use_overlap_count = 0
    rule_use_groups: set[str] = set()
    rule_use_config_counts: Counter[str] = Counter()
    for row in rule_use_rows:
        episode_id = row.get("episode_id")
        if (
            not isinstance(episode_id, str)
            or episode_id not in episode_records
            or episode_records[episode_id][3] != "final"
        ):
            raise ValueError("rule-use episode identity is invalid")
        spec, gold_rule, visible, _ = episode_records[episode_id]
        if row.get("world_spec") != spec.to_dict():
            raise ValueError("rule-use world specification differs")
        before = _state_from_mapping(row["before_state"])
        action = Action(row["action"])
        signature = transition_input_signature(spec, before, action)
        if (
            row.get("transition_input_signature") != signature
            or row.get("history_disjoint") is not True
        ):
            raise ValueError("rule-use transition novelty fields differ")
        rule_use_overlap_count += int(signature in visible)
        if signature in visible:
            raise ValueError("rule-use transition overlaps the visible history")
        supplied_gold = rule_from_mapping(row["oracle_rule"])
        wrong_rule = rule_from_mapping(row["wrong_one_field_rule"])
        if supplied_gold != gold_rule:
            raise ValueError("rule-use oracle rule differs from scorer truth")
        changed = sum(
            getattr(supplied_gold, field) != getattr(wrong_rule, field)
            for field in ("switch_mapping", "door_response")
        )
        if changed != 1:
            raise ValueError("rule-use counterfactual must change exactly one field")
        gold_after = step(spec, before, action, supplied_gold)
        wrong_after = step(spec, before, action, wrong_rule)
        if (
            gold_after.to_dict() != row.get("gold_next_state")
            or wrong_after.to_dict() != row.get("wrong_rule_next_state")
            or gold_after == wrong_after
        ):
            raise ValueError("rule-use counterfactual executor outputs differ")
        group_id = row.get("scenario_group_id")
        if not isinstance(group_id, str) or group_id in rule_use_groups:
            raise ValueError("rule-use scenario groups are not distinct")
        rule_use_groups.add(group_id)
        rule_use_config_counts[gold_rule.config_id] += 1
    if expected_rule_use and set(rule_use_config_counts.values()) != {
        expected_rule_use // len(ALL_RULES)
    }:
        raise ValueError("rule-use subset is not balanced across rules")

    return {
        "status": "PASS",
        "transition_input_signature_version": TRANSITION_INPUT_SCHEMA_VERSION,
        "private_probe_episodes_checked": private_probe_episodes,
        "private_probe_count": private_probe_count,
        "private_probe_history_overlap_count": private_probe_overlap_count,
        "private_probe_duplicate_signature_count": (
            private_probe_duplicate_signature_count
        ),
        "private_probe_unreachable_count": private_probe_unreachable_count,
        "private_probe_rule_insensitive_count": (
            private_probe_rule_insensitive_count
        ),
        "rule_use_rows_checked": len(rule_use_rows),
        "rule_use_history_overlap_count": rule_use_overlap_count,
    }


def audit_prepared_tree(
    prepared_root: Path,
    protocol: Mapping[str, Any],
    *,
    require_formal_counts: bool = True,
    expected_groups: Sequence[ScenarioGroup] | None = None,
) -> dict[str, Any]:
    """Audit the on-disk public/private boundary and manifest hashes."""

    scientific_inputs = validate_prepared_scientific_inputs(prepared_root)
    public_root = prepared_root / "public"
    if not public_root.is_dir():
        raise FileNotFoundError(public_root)
    counts: dict[str, int] = {}
    for split in SPLIT_ORDER:
        expected = (
            int(protocol["data"]["splits"][split]["episodes"])
            if require_formal_counts
            else None
        )
        counts[split] = audit_public_manifest(
            public_root / "manifests" / f"{split}.jsonl",
            expected_count=expected,
        )
    inventory_path = prepared_root / "manifests" / "artifact_manifest.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if not isinstance(inventory, dict) or set(inventory) != {
        "schema_version",
        "files",
    }:
        raise ValueError("artifact manifest schema changed")
    files = inventory["files"]
    if not isinstance(files, dict):
        raise ValueError("artifact manifest files must be an object")
    for relative, expected_hash in files.items():
        path = prepared_root / relative
        if path == inventory_path:
            raise ValueError("artifact manifest cannot recursively hash itself")
        if sha256_file(path) != expected_hash:
            raise ValueError(f"prepared artifact hash mismatch: {relative}")
    probe_novelty = audit_on_disk_probe_novelty(
        prepared_root,
        protocol,
        require_formal_counts=require_formal_counts,
    )
    if expected_groups is None:
        if not require_formal_counts:
            raise ValueError(
                "non-formal prepared audit requires explicit expected_groups"
            )
        expected_groups = build_formal_groups(protocol)
    semantic_binding = audit_on_disk_semantic_binding(
        prepared_root,
        protocol,
        expected_groups=expected_groups,
    )
    return {
        "status": "PASS",
        "public_episode_counts": counts,
        "artifact_count": len(files),
        "public_private_boundary": "PASS",
        "scientific_inputs": scientific_inputs,
        "probe_novelty": probe_novelty,
        "semantic_binding": semantic_binding,
    }
