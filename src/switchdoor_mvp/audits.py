"""Fail-closed audits for generated scenarios and prepared data releases."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .artifacts import read_jsonl
from .contracts import (
    ALL_RULES,
    Action,
    Color,
    Episode,
    Position,
    WorldSpec,
    WorldState,
    rule_from_mapping,
)
from .generator import ScenarioGroup, SPLIT_ORDER, iter_episodes
from .probes import (
    PrivateProbe,
    build_private_probes,
    probe_set_sha256,
    probes_pairwise_distinguish_all_rules,
    transition_input_signature,
)
from .protocol import canonical_json_bytes, sha256_file
from .renderer import load_renderer_config, render_png_bytes
from .world import compatible_rules, step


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
    terminal_png_hashes: dict[str, str] = {}
    total_probes = 0

    for group in groups:
        shell = group.shell
        split = shell.split
        shell_values = shell.private_dict()
        for key in disjoint_keys:
            raw_value = shell_values.get(key)
            if not isinstance(raw_value, str):
                raise ValueError(f"disjoint shell key is not text: {key}")
            values_by_split[split][key].add(raw_value)

        base_positions = tuple(state.agent for state in group.episodes[0].states)
        base_terminated = tuple(state.terminated for state in group.episodes[0].states)
        base_interactions = _interaction_colors(group.episodes[0])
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
            terminal_states.add(canonical_json_bytes(episode.states[-1].to_dict()))
            terminal_pngs.add(
                render_png_bytes(episode.spec, episode.states[-1], renderer_config)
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
    if set(value) != {"row", "col"}:
        raise ValueError("serialized position fields differ")
    return Position(row=value["row"], col=value["col"])


def _state_from_mapping(value: Mapping[str, Any]) -> WorldState:
    if set(value) != {"agent", "doors", "terminated"}:
        raise ValueError("serialized state fields differ")
    doors = value["doors"]
    if not isinstance(doors, Mapping) or set(doors) != {"red", "blue"}:
        raise ValueError("serialized door-state fields differ")
    if doors["red"] not in {"open", "closed"} or doors["blue"] not in {
        "open",
        "closed",
    }:
        raise ValueError("serialized door state is invalid")
    if not isinstance(value["agent"], Mapping):
        raise ValueError("serialized agent position is invalid")
    return WorldState(
        agent=_position_from_mapping(value["agent"]),
        red_door_open=doors["red"] == "open",
        blue_door_open=doors["blue"] == "open",
        terminated=value["terminated"],
    )


def _spec_from_mapping(value: Mapping[str, Any]) -> WorldSpec:
    if set(value) != {
        "grid_size",
        "walls",
        "switches",
        "doors",
        "goal",
        "agent_start",
    }:
        raise ValueError("serialized world-spec fields differ")
    if value["grid_size"] != 7:
        raise ValueError("serialized world-spec grid size differs")
    switches = value["switches"]
    doors = value["doors"]
    if (
        not isinstance(switches, Mapping)
        or set(switches) != {"red", "blue"}
        or not isinstance(doors, Mapping)
        or set(doors) != {"red", "blue"}
        or not isinstance(value["walls"], list)
    ):
        raise ValueError("serialized world-spec layout is invalid")
    return WorldSpec(
        walls=frozenset(
            _position_from_mapping(item)
            for item in value["walls"]
            if isinstance(item, Mapping)
        ),
        switches=tuple(
            (color, _position_from_mapping(switches[color.value]))
            for color in (Color.RED, Color.BLUE)
        ),
        doors=tuple(
            (color, _position_from_mapping(doors[color.value]))
            for color in (Color.RED, Color.BLUE)
        ),
        goal=_position_from_mapping(value["goal"]),
        agent_start=_position_from_mapping(value["agent_start"]),
    )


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
        "transition_input_signature_version": "switchdoor-transition-input-v1",
        "private_probe_episodes_checked": private_probe_episodes,
        "private_probe_count": private_probe_count,
        "private_probe_history_overlap_count": private_probe_overlap_count,
        "private_probe_duplicate_signature_count": (
            private_probe_duplicate_signature_count
        ),
        "rule_use_rows_checked": len(rule_use_rows),
        "rule_use_history_overlap_count": rule_use_overlap_count,
    }


def audit_prepared_tree(
    prepared_root: Path,
    protocol: Mapping[str, Any],
    *,
    require_formal_counts: bool = True,
) -> dict[str, Any]:
    """Audit the on-disk public/private boundary and manifest hashes."""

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
    return {
        "status": "PASS",
        "public_episode_counts": counts,
        "artifact_count": len(files),
        "public_private_boundary": "PASS",
        "probe_novelty": probe_novelty,
    }
