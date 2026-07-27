"""Prepare a deterministic, auditable public/trainer/scorer data release."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence

from .artifacts import atomic_write_json, read_jsonl, write_jsonl
from .audits import audit_prepared_tree, audit_scenario_groups
from .contracts import (
    ALL_RULES,
    ORACLE_SCHEMA_VERSION,
    PERCEPTION_SCHEMA_VERSION,
    PUBLIC_RGB_SCHEMA_VERSION,
    TEMPORAL_SCHEMA_VERSION,
    Action,
    Color,
    Episode,
    WorldSpec,
    WorldState,
)
from .controls import build_final_control_records
from .generator import (
    ScenarioGroup,
    build_candidate_shell,
    build_formal_groups,
    iter_episodes,
)
from .probes import (
    build_private_probes,
    probe_set_sha256,
    visible_transition_input_signatures,
)
from .protocol import (
    canonical_json_bytes,
    experiment_root,
    load_protocol,
    sha256_file,
)
from .renderer import blank_png_bytes, load_renderer_config, write_png
from .scientific_inputs import current_scientific_input_payloads
from .world import execute, step


@dataclass(frozen=True, slots=True)
class PreparationResult:
    prepared_root: Path
    dataset_id: str
    semantic_sha256: str
    protocol_sha256: str
    artifact_manifest_sha256: str
    audit_report: dict[str, Any]


def _final_group_block_order(
    episodes: Sequence[Episode],
    *,
    seed: int,
) -> tuple[Episode, ...]:
    """Freeze a label-balanced, scenario-group-blocked final request order.

    Group order is shuffled once with the protocol seed.  Within successive
    groups C0-C3 are deterministically rotated, so each rule occupies each of
    the four temporal slots equally often when the formal 32-group panel is
    used.  The public manifest exposes only opaque episode IDs.
    """

    by_group: dict[str, dict[str, Episode]] = {}
    for episode in episodes:
        group = by_group.setdefault(episode.scenario_group_id, {})
        if episode.rule.config_id in group:
            raise ValueError("duplicate rule inside final scenario group")
        group[episode.rule.config_id] = episode
    expected_rules = ("C0", "C1", "C2", "C3")
    if not by_group or any(
        set(group) != set(expected_rules) for group in by_group.values()
    ):
        raise ValueError("final run order requires complete C0-C3 scenario groups")
    group_ids = sorted(by_group)
    random.Random(seed).shuffle(group_ids)
    ordered: list[Episode] = []
    for group_index, group_id in enumerate(group_ids):
        rotation = group_index % len(expected_rules)
        rule_order = expected_rules[rotation:] + expected_rules[:rotation]
        ordered.extend(by_group[group_id][rule_id] for rule_id in rule_order)
    return tuple(ordered)


def _reorder_rows_by_episode(
    rows: Sequence[dict[str, object]],
    episode_ids: Sequence[str],
) -> list[dict[str, object]]:
    by_id: dict[str, dict[str, object]] = {}
    for row in rows:
        episode_id = row.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("episode-indexed row has an invalid episode_id")
        if episode_id in by_id:
            raise ValueError(f"duplicate episode-indexed row: {episode_id}")
        by_id[episode_id] = row
    if set(by_id) != set(episode_ids):
        raise ValueError("episode-indexed row denominator differs from run order")
    return [by_id[episode_id] for episode_id in episode_ids]


def _semantic_hash(
    scientific_input_payloads: Mapping[str, bytes],
    groups: Sequence[ScenarioGroup],
) -> str:
    if not scientific_input_payloads:
        raise ValueError("scientific input payload set cannot be empty")
    payload = {
        "scientific_input_hashes": {
            relative: hashlib.sha256(value).hexdigest()
            for relative, value in sorted(scientific_input_payloads.items())
        },
        "groups": [
            {
                "shell": group.shell.private_dict(),
                "episodes": [episode.private_dict() for episode in group.episodes],
            }
            for group in sorted(
                groups,
                key=lambda item: item.shell.scenario_group_id,
            )
        ],
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _write_bytes_once(path: Path, payload: bytes) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite prepared artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _oracle_row(episode: Episode) -> dict[str, object]:
    return {
        "schema_version": ORACLE_SCHEMA_VERSION,
        "episode_id": episode.episode_id,
        "input": {
            "world_spec": episode.spec.to_dict(),
            "states": [state.to_dict() for state in episode.states],
            "actions": [action.value for action in episode.actions],
        },
    }


def _perception_label(
    *,
    fixture_id: str,
    spec: WorldSpec,
    state: WorldState,
) -> dict[str, object]:
    occupied = spec.switch_at(state.agent)
    return {
        "schema_version": "switchdoor-perception-label-v2",
        "fixture_id": fixture_id,
        "world_spec": spec.to_dict(),
        "state": state.to_dict(),
        "target": {
            "agent_on_switch": occupied.value if occupied is not None else "none",
            "red_door": "open" if state.red_door_open else "closed",
            "blue_door": "open" if state.blue_door_open else "closed",
        },
    }


def _prepare_perception_fixtures(
    *,
    prepared_root: Path,
    groups: Sequence[ScenarioGroup],
    protocol: Mapping[str, Any],
    renderer_config: Mapping[str, object],
    expected_count: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if expected_count <= 0:
        raise ValueError("perception fixture count must be positive")
    forbidden_layouts = {group.shell.layout_sha256 for group in groups}
    candidates: list[tuple[WorldSpec, WorldState, str]] = []
    candidate_index = int(protocol["data"]["perception_candidate_start"])
    seen_layouts: set[str] = set()
    max_candidates = candidate_index + expected_count * 100
    while len(candidates) < expected_count and candidate_index < max_candidates:
        shell = build_candidate_shell(protocol, candidate_index)
        candidate_index += 1
        if (
            shell.layout_sha256 in forbidden_layouts
            or shell.layout_sha256 in seen_layouts
        ):
            continue
        fixture_index = len(candidates)
        occupied_color = Color.RED if fixture_index % 2 == 0 else Color.BLUE
        red_open, blue_open = (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        )[(fixture_index // 2) % 4]
        candidates.append(
            (
                shell.spec,
                WorldState(
                    agent=shell.spec.switch_map[occupied_color],
                    red_door_open=red_open,
                    blue_door_open=blue_open,
                ),
                shell.layout_sha256,
            )
        )
        seen_layouts.add(shell.layout_sha256)
    if len(candidates) != expected_count:
        raise ValueError("could not build the independent perception fixture panel")
    public_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    seen_pngs: set[str] = set()
    for spec, state, layout_sha256 in candidates:
        if len(public_rows) == expected_count:
            break
        identity_payload = {
            "world": spec.to_dict(),
            "state": state.to_dict(),
        }
        fixture_id = "fx_" + hashlib.sha256(
            canonical_json_bytes(identity_payload)
        ).hexdigest()[:16]
        relative = Path("perception") / f"{fixture_id}.png"
        hashes = write_png(
            prepared_root / "public" / relative,
            spec,
            state,
            renderer_config,
        )
        if hashes["png_sha256"] in seen_pngs:
            (prepared_root / "public" / relative).unlink()
            continue
        seen_pngs.add(hashes["png_sha256"])
        public_rows.append(
            {
                "schema_version": PERCEPTION_SCHEMA_VERSION,
                "fixture_id": fixture_id,
                "image_path": relative.as_posix(),
            }
        )
        label = _perception_label(
            fixture_id=fixture_id,
            spec=spec,
            state=state,
        )
        label["layout_sha256"] = layout_sha256
        label["image_integrity"] = hashes
        label_rows.append(label)
    if len(public_rows) != expected_count:
        raise ValueError("perception fixture panel did not reach its frozen denominator")
    return public_rows, label_rows


def _door_change(before: bool, after: bool) -> str:
    if before == after:
        return "no_change"
    return "closed_to_open" if after else "open_to_closed"


def _temporal_target(states: Sequence[WorldState]) -> dict[str, object]:
    if len(states) != 3:
        raise ValueError("temporal fixture must contain exactly three states")
    transitions: list[dict[str, object]] = []
    for before, after in zip(states[:-1], states[1:], strict=True):
        transitions.append(
            {
                "agent_moved": before.agent != after.agent,
                "red_door_change": _door_change(
                    before.red_door_open,
                    after.red_door_open,
                ),
                "blue_door_change": _door_change(
                    before.blue_door_open,
                    after.blue_door_open,
                ),
            }
        )
    return {"transitions": transitions}


def _prepare_temporal_fixtures(
    *,
    prepared_root: Path,
    groups: Sequence[ScenarioGroup],
    perception_labels: Sequence[Mapping[str, object]],
    protocol: Mapping[str, Any],
    renderer_config: Mapping[str, object],
    expected_count: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Create independent three-frame fixtures for order/transition calibration."""

    if expected_count <= 0:
        raise ValueError("temporal fixture count must be positive")
    forbidden_layouts = {
        group.shell.layout_sha256 for group in groups
    } | {
        str(label["layout_sha256"]) for label in perception_labels
    }
    public_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    seen_layouts: set[str] = set()
    candidate_index = int(protocol["data"]["temporal_candidate_start"])
    max_candidates = candidate_index + expected_count * 100
    while len(public_rows) < expected_count and candidate_index < max_candidates:
        shell = build_candidate_shell(protocol, candidate_index)
        candidate_index += 1
        if (
            shell.layout_sha256 in forbidden_layouts
            or shell.layout_sha256 in seen_layouts
        ):
            continue
        fixture_index = len(public_rows)
        movement = next(
            action for action in shell.actions if action is not Action.INTERACT
        )
        actions = (
            (Action.INTERACT, movement)
            if fixture_index % 2 == 0
            else (movement, Action.INTERACT)
        )
        rule = ALL_RULES[fixture_index % len(ALL_RULES)]
        states = execute(shell.spec, actions, rule)
        target = _temporal_target(states)
        transitions = target["transitions"]
        if (
            not isinstance(transitions, list)
            or sum(bool(item["agent_moved"]) for item in transitions) != 1
            or sum(
                item["red_door_change"] != "no_change"
                or item["blue_door_change"] != "no_change"
                for item in transitions
            )
            != 1
        ):
            raise ValueError("temporal fixture lacks one movement and one door event")
        identity_payload = {
            "world_spec": shell.spec.to_dict(),
            "actions": [action.value for action in actions],
            "states": [state.to_dict() for state in states],
        }
        fixture_id = "tx_" + hashlib.sha256(
            canonical_json_bytes(identity_payload)
        ).hexdigest()[:16]
        relative_frames: list[str] = []
        frame_integrity: list[dict[str, object]] = []
        for frame_index, state in enumerate(states):
            relative = (
                Path("temporal")
                / fixture_id
                / f"frame_{frame_index:03d}.png"
            )
            integrity = write_png(
                prepared_root / "public" / relative,
                shell.spec,
                state,
                renderer_config,
            )
            relative_frames.append(relative.as_posix())
            frame_integrity.append(
                {
                    "frame_index": frame_index,
                    "relative_path": relative.as_posix(),
                    **integrity,
                }
            )
        public_rows.append(
            {
                "schema_version": TEMPORAL_SCHEMA_VERSION,
                "fixture_id": fixture_id,
                "input": {
                    "frame_paths": relative_frames,
                    "actions": [action.value for action in actions],
                },
            }
        )
        label_rows.append(
            {
                "schema_version": "switchdoor-temporal-label-v2",
                "fixture_id": fixture_id,
                "layout_sha256": shell.layout_sha256,
                "world_spec": shell.spec.to_dict(),
                "rule_config_id": rule.config_id,
                "states": [state.to_dict() for state in states],
                "actions": [action.value for action in actions],
                "target": target,
                "frame_integrity": frame_integrity,
            }
        )
        seen_layouts.add(shell.layout_sha256)
    if len(public_rows) != expected_count:
        raise ValueError("could not build independent temporal fixture panel")
    return public_rows, label_rows


def _copy_scientific_inputs(
    prepared_root: Path,
    *,
    payloads: Mapping[str, bytes],
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative, payload in sorted(payloads.items()):
        destination = prepared_root / "locks" / relative
        _write_bytes_once(destination, payload)
        hashes[relative] = hashlib.sha256(payload).hexdigest()
    return hashes


def _artifact_inventory(prepared_root: Path) -> dict[str, str]:
    inventory: dict[str, str] = {}
    manifest_path = prepared_root / "manifests" / "artifact_manifest.json"
    for path in sorted(prepared_root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"prepared releases may not contain symlinks: {path}")
        if path.is_file() and path != manifest_path:
            inventory[path.relative_to(prepared_root).as_posix()] = sha256_file(path)
    return inventory


def _build_rule_use_subset(
    *,
    groups: Sequence[ScenarioGroup],
    protocol: Mapping[str, Any],
    expected_count: int | None = None,
) -> tuple[dict[str, object], ...]:
    """Freeze 16 distinct-group counterfactual rule-use probes.

    This is not the fixed-executor score.  It supplies Qwen with an explicit
    rule (gold, predicted later, or one-field-wrong) and asks Qwen itself for
    the next symbolic state.
    """

    expected = (
        int(expected_count)
        if expected_count is not None
        else int(protocol["probes"]["rule_use_subset_episodes"])
    )
    if expected <= 0 or expected % len(ALL_RULES):
        raise ValueError("rule-use subset size must be a positive multiple of four")
    final_groups = sorted(
        (group for group in groups if group.shell.split == "final"),
        key=lambda item: item.shell.scenario_group_id,
    )
    if len(final_groups) < expected:
        raise ValueError("not enough distinct final groups for rule-use subset")
    rows: list[dict[str, object]] = []
    for index, group in enumerate(final_groups[:expected]):
        desired_rule_id = f"C{index % 4}"
        episode = next(
            item for item in group.episodes if item.rule.config_id == desired_rule_id
        )
        desired_wrong_field = (
            "switch_mapping" if (index // 4) % 2 == 0 else "door_response"
        )
        wrong_candidates = [
            rule
            for rule in ALL_RULES
            if (
                (
                    rule.switch_mapping != episode.rule.switch_mapping
                    and rule.door_response == episode.rule.door_response
                    and desired_wrong_field == "switch_mapping"
                )
                or (
                    rule.switch_mapping == episode.rule.switch_mapping
                    and rule.door_response != episode.rule.door_response
                    and desired_wrong_field == "door_response"
                )
            )
        ]
        if len(wrong_candidates) != 1:
            raise AssertionError("one-field counterfactual rule is not unique")
        wrong_rule = wrong_candidates[0]
        probes = build_private_probes(episode, protocol)
        diagnostic = next(
            (
                probe
                for probe in probes
                if step(
                    episode.spec,
                    probe.before,
                    probe.action,
                    wrong_rule,
                )
                != probe.expected_after
            ),
            None,
        )
        if diagnostic is None:
            raise ValueError("one-field wrong rule does not change the selected probe")
        if (
            diagnostic.transition_input_signature
            in visible_transition_input_signatures(episode)
        ):
            raise AssertionError("rule-use transition overlaps the visible history")
        rows.append(
            {
                "schema_version": "switchdoor-rule-use-v1",
                "subset_index": index,
                "episode_id": episode.episode_id,
                "scenario_group_id": episode.scenario_group_id,
                "gold_config_id": episode.rule.config_id,
                "oracle_rule": episode.rule.public_rule(),
                "wrong_one_field_rule": wrong_rule.public_rule(),
                "wrong_field": desired_wrong_field,
                "transition_input_signature": diagnostic.transition_input_signature,
                "history_disjoint": True,
                "world_spec": episode.spec.to_dict(),
                "before_state": diagnostic.before.to_dict(),
                "action": diagnostic.action.value,
                "gold_next_state": diagnostic.expected_after.to_dict(),
                "wrong_rule_next_state": step(
                    episode.spec,
                    diagnostic.before,
                    diagnostic.action,
                    wrong_rule,
                ).to_dict(),
                "conditions": [
                    "oracle_rule",
                    "predicted_rule",
                    "wrong_one_field_rule",
                    "no_rule",
                ],
            }
        )
    if len({row["scenario_group_id"] for row in rows}) != expected:
        raise AssertionError("rule-use subset groups are not distinct")
    counts = {
        rule.config_id: sum(row["gold_config_id"] == rule.config_id for row in rows)
        for rule in ALL_RULES
    }
    if set(counts.values()) != {expected // len(ALL_RULES)}:
        raise AssertionError("rule-use subset is not balanced across C0-C3")
    return tuple(rows)


def prepare_dataset(
    output_parent: Path,
    *,
    protocol_path: Path | None = None,
    group_counts: Mapping[str, int] | None = None,
    require_formal_counts: bool = True,
) -> PreparationResult:
    """Generate one immutable release; fail rather than overwrite any prior one."""

    source_protocol = protocol_path or experiment_root() / "config" / "protocol.json"
    protocol = load_protocol(source_protocol)
    source_renderer = experiment_root() / "config" / "renderer.json"
    renderer_config = load_renderer_config(source_renderer)
    groups = build_formal_groups(protocol, group_counts=group_counts)
    generation_audit = audit_scenario_groups(
        groups,
        protocol,
        require_formal_counts=require_formal_counts,
    )
    scientific_payloads = current_scientific_input_payloads()
    if (
        scientific_payloads.get("config/protocol.json")
        != source_protocol.read_bytes()
        or scientific_payloads.get("config/renderer.json")
        != source_renderer.read_bytes()
    ):
        raise ValueError(
            "prepared scientific input snapshot differs from loaded protocol/renderer"
        )
    semantic_sha256 = _semantic_hash(scientific_payloads, groups)
    dataset_id = f"switchdoor-v2-{semantic_sha256[:16]}"
    prepared_root = output_parent / dataset_id
    if prepared_root.exists():
        raise FileExistsError(
            f"prepared release already exists; never overwrite it: {prepared_root}"
        )
    prepared_root.mkdir(parents=True)

    input_hashes = _copy_scientific_inputs(
        prepared_root,
        payloads=scientific_payloads,
    )
    by_split: dict[str, list[Episode]] = {
        split: [] for split in ("calibration", "train", "dev", "final")
    }
    frame_integrity_rows: list[dict[str, object]] = []
    scorer_rows: dict[str, list[dict[str, object]]] = {
        split: [] for split in by_split
    }
    probe_rows: dict[str, list[dict[str, object]]] = {
        split: [] for split in by_split
    }
    public_rows: dict[str, list[dict[str, object]]] = {
        split: [] for split in by_split
    }
    label_rows: dict[str, list[dict[str, object]]] = {
        split: [] for split in by_split
    }
    oracle_rows: dict[str, list[dict[str, object]]] = {
        split: [] for split in by_split
    }

    for episode in sorted(iter_episodes(groups), key=lambda item: item.episode_id):
        by_split[episode.split].append(episode)
        relative_frames: list[str] = []
        hashes: list[dict[str, str]] = []
        for frame_index, state in enumerate(episode.states):
            relative = (
                Path("frames")
                / episode.episode_id
                / f"frame_{frame_index:03d}.png"
            )
            integrity = write_png(
                prepared_root / "public" / relative,
                episode.spec,
                state,
                renderer_config,
            )
            relative_frames.append(relative.as_posix())
            hashes.append(integrity)
        public_rows[episode.split].append(episode.public_dict(relative_frames))
        label_rows[episode.split].append(episode.label_dict())
        scorer_rows[episode.split].append(episode.private_dict())
        oracle_rows[episode.split].append(_oracle_row(episode))
        probes = build_private_probes(episode, protocol)
        probe_rows[episode.split].append(
            {
                "episode_id": episode.episode_id,
                "probe_set_sha256": probe_set_sha256(probes),
                "probes": [probe.private_dict() for probe in probes],
            }
        )
        frame_integrity_rows.append(
            {
                "schema_version": "switchdoor-frame-integrity-v2",
                "episode_id": episode.episode_id,
                "frames": [
                    {
                        "frame_index": index,
                        "relative_path": relative_frames[index],
                        **integrity,
                    }
                    for index, integrity in enumerate(hashes)
                ],
            }
        )

    final_order = _final_group_block_order(
        by_split["final"],
        seed=int(protocol["data"]["seeds"]["run_order"]),
    )
    final_episode_ids = [episode.episode_id for episode in final_order]
    by_split["final"] = list(final_order)
    for row_collection in (
        public_rows,
        label_rows,
        scorer_rows,
        oracle_rows,
        probe_rows,
    ):
        row_collection["final"] = _reorder_rows_by_episode(
            row_collection["final"],
            final_episode_ids,
        )
    run_order_payload = {
        "schema_version": 1,
        "seed": int(protocol["data"]["seeds"]["run_order"]),
        "unit": "scenario_group_block",
        "within_group_policy": "deterministic_c0_c3_rotation",
        "episode_ids": final_episode_ids,
        "episode_order_sha256": hashlib.sha256(
            canonical_json_bytes(final_episode_ids)
        ).hexdigest(),
    }
    atomic_write_json(
        prepared_root / "manifests" / "final_run_order.json",
        run_order_payload,
    )

    for split in by_split:
        write_jsonl(
            prepared_root / "public" / "manifests" / f"{split}.jsonl",
            public_rows[split],
        )
        write_jsonl(
            prepared_root / "scorer_only" / "labels" / f"{split}.jsonl",
            label_rows[split],
        )
        write_jsonl(
            prepared_root / "scorer_only" / "episodes" / f"{split}.jsonl",
            scorer_rows[split],
        )
        write_jsonl(
            prepared_root / "scorer_only" / "private_probes" / f"{split}.jsonl",
            probe_rows[split],
        )
        write_jsonl(
            prepared_root / "controls" / "oracle" / f"{split}.jsonl",
            oracle_rows[split],
        )

    # The trainer gets only train targets and dev targets required for selection.
    for split in ("train", "dev"):
        write_jsonl(
            prepared_root / "trainer_only" / "labels" / f"{split}.jsonl",
            label_rows[split],
        )
        split_groups = sorted(
            (group for group in groups if group.shell.split == split),
            key=lambda item: item.shell.scenario_group_id,
        )
        write_jsonl(
            prepared_root
            / "trainer_only"
            / "group_membership"
            / f"{split}.jsonl",
            (
                {
                    "scenario_group_id": group.shell.scenario_group_id,
                    "episode_ids": [
                        episode.episode_id
                        for episode in sorted(
                            group.episodes,
                            key=lambda item: item.rule.config_id,
                        )
                    ],
                }
                for group in split_groups
            ),
        )

    train_groups = sorted(
        (group for group in groups if group.shell.split == "train"),
        key=lambda item: item.shell.scenario_group_id,
    )
    if len(train_groups) < 4:
        raise ValueError("G5 requires four complete training scenario groups")
    tiny_ids = [
        episode.episode_id
        for group in train_groups[:4]
        for episode in sorted(group.episodes, key=lambda item: item.rule.config_id)
    ]
    tiny_labels = [
        row
        for row in label_rows["train"]
        if row["episode_id"] in set(tiny_ids)
    ]
    write_jsonl(
        prepared_root / "trainer_only" / "g5_tiny_labels.jsonl",
        sorted(tiny_labels, key=lambda row: tiny_ids.index(str(row["episode_id"]))),
    )
    atomic_write_json(
        prepared_root / "trainer_only" / "g5_tiny_selection.json",
        {
            "selection_unit": "four_complete_scenario_groups",
            "scenario_group_ids": [
                group.shell.scenario_group_id for group in train_groups[:4]
            ],
            "episode_ids": tiny_ids,
        },
    )

    blank_relative = Path("control_assets") / "blank.png"
    _write_bytes_once(
        prepared_root / "public" / blank_relative,
        blank_png_bytes(renderer_config),
    )
    final_controls = build_final_control_records(
        by_split["final"],
        seed=int(protocol["data"]["seeds"]["controls"]),
    )
    write_jsonl(
        prepared_root / "controls" / "final_control_plan.jsonl",
        final_controls,
    )
    write_jsonl(
        prepared_root / "controls" / "rule_use_subset.jsonl",
        _build_rule_use_subset(
            groups=groups,
            protocol=protocol,
            expected_count=(
                int(protocol["probes"]["rule_use_subset_episodes"])
                if require_formal_counts
                else max(
                    len(ALL_RULES),
                    (
                        len(
                            [
                                group
                                for group in groups
                                if group.shell.split == "final"
                            ]
                        )
                        // len(ALL_RULES)
                    )
                    * len(ALL_RULES),
                )
            ),
        ),
    )
    write_jsonl(
        prepared_root / "scorer_only" / "frame_integrity.jsonl",
        frame_integrity_rows,
    )

    perception_public, perception_labels = _prepare_perception_fixtures(
        prepared_root=prepared_root,
        groups=groups,
        protocol=protocol,
        renderer_config=renderer_config,
        expected_count=int(protocol["data"]["perception_fixture_count"]),
    )
    write_jsonl(
        prepared_root / "public" / "manifests" / "perception.jsonl",
        perception_public,
    )
    write_jsonl(
        prepared_root / "scorer_only" / "labels" / "perception.jsonl",
        perception_labels,
    )
    temporal_public, temporal_labels = _prepare_temporal_fixtures(
        prepared_root=prepared_root,
        groups=groups,
        perception_labels=perception_labels,
        protocol=protocol,
        renderer_config=renderer_config,
        expected_count=int(protocol["data"]["temporal_fixture_count"]),
    )
    write_jsonl(
        prepared_root / "public" / "manifests" / "temporal.jsonl",
        temporal_public,
    )
    write_jsonl(
        prepared_root / "scorer_only" / "labels" / "temporal.jsonl",
        temporal_labels,
    )

    split_summary = {
        split: {
            "groups": len(
                {
                    episode.scenario_group_id
                    for episode in by_split[split]
                }
            ),
            "episodes": len(by_split[split]),
            "rule_counts": {
                rule_id: sum(
                    episode.rule.config_id == rule_id for episode in by_split[split]
                )
                for rule_id in ("C0", "C1", "C2", "C3")
            },
        }
        for split in by_split
    }
    atomic_write_json(
        prepared_root / "manifests" / "dataset_manifest.json",
        {
            "schema_version": 2,
            "dataset_id": dataset_id,
            "semantic_sha256": semantic_sha256,
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256_file(source_protocol),
            "renderer_sha256": sha256_file(source_renderer),
            "scientific_input_hashes": input_hashes,
            "split_summary": split_summary,
            "perception_fixtures": len(perception_public),
            "temporal_fixtures": len(temporal_public),
            "final_run_order": {
                "seed": run_order_payload["seed"],
                "unit": run_order_payload["unit"],
                "within_group_policy": run_order_payload["within_group_policy"],
                "episode_order_sha256": run_order_payload[
                    "episode_order_sha256"
                ],
            },
            "public_normal_rgb_contains_labels": False,
            "generation_audit": generation_audit,
        },
    )
    atomic_write_json(
        prepared_root / "audits" / "generation_report.json",
        generation_audit,
    )
    inventory = _artifact_inventory(prepared_root)
    atomic_write_json(
        prepared_root / "manifests" / "artifact_manifest.json",
        {"schema_version": 1, "files": inventory},
    )
    disk_audit = audit_prepared_tree(
        prepared_root,
        protocol,
        require_formal_counts=require_formal_counts,
        expected_groups=groups,
    )
    atomic_write_json(
        prepared_root / "audits" / "prepared_tree_report.json",
        disk_audit,
    )
    # The new audit file was created after the first inventory; regenerate once.
    # The artifact manifest itself remains excluded to avoid a recursive hash.
    inventory = _artifact_inventory(prepared_root)
    atomic_write_json(
        prepared_root / "manifests" / "artifact_manifest.json",
        {"schema_version": 1, "files": inventory},
    )
    final_disk_audit = audit_prepared_tree(
        prepared_root,
        protocol,
        require_formal_counts=require_formal_counts,
        expected_groups=groups,
    )
    artifact_manifest = prepared_root / "manifests" / "artifact_manifest.json"
    return PreparationResult(
        prepared_root=prepared_root,
        dataset_id=dataset_id,
        semantic_sha256=semantic_sha256,
        protocol_sha256=sha256_file(source_protocol),
        artifact_manifest_sha256=sha256_file(artifact_manifest),
        audit_report={
            "generation": generation_audit,
            "prepared_tree": final_disk_audit,
        },
    )


def materialize_final_condition(
    prepared_root: Path,
    *,
    condition: str,
    output_path: Path,
) -> tuple[dict[str, Any], ...]:
    """Create one label-free final manifest from the scorer-side frozen plan."""

    allowed = {
        "normal_rgb",
        "blank_image",
        "final_frame_only",
        "action_shuffle",
        "cross_episode",
    }
    if condition not in allowed:
        raise ValueError(f"condition is not an RGB control: {condition}")
    if output_path.exists():
        raise FileExistsError(output_path)
    normal = {
        row["episode_id"]: row
        for row in read_jsonl(
            prepared_root / "public" / "manifests" / "final.jsonl"
        )
    }
    plans = [
        row
        for row in read_jsonl(prepared_root / "controls" / "final_control_plan.jsonl")
        if row["condition"] == condition
    ]
    materialized: list[dict[str, Any]] = []
    for plan in plans:
        recipient = normal[plan["episode_id"]]
        source_id = plan["source_episode_id"]
        if source_id == "__blank__":
            source_paths = ["control_assets/blank.png"] * len(
                recipient["input"]["frame_paths"]
            )
        else:
            source_paths = normal[source_id]["input"]["frame_paths"]
        frame_paths = [source_paths[index] for index in plan["frame_indices"]]
        materialized.append(
            {
                "schema_version": PUBLIC_RGB_SCHEMA_VERSION,
                "episode_id": plan["episode_id"],
                "input": {
                    "frame_paths": frame_paths,
                    "actions": plan["actions"],
                },
            }
        )
    if len(materialized) != len(normal):
        raise ValueError("materialized control changed the final denominator")
    write_jsonl(output_path, materialized)
    return tuple(materialized)
