"""Switch-Door domain bridge for the J6.2 long-history experiment.

The transition system and shell sampler are imported from the repository's
formal RGB baseline.  J6.2 only changes how the resulting observed frames are
encoded and consumed; it must not fork the game rules or trajectory grammar.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .config import (
    RULE_IDS,
    STATE_TARGET_FIELDS,
    canonical_json,
    confirmation_strata,
    split_root_counts,
)

try:
    from visual_rule_baseline.core import (
        ALL_RULES,
        RULE_BY_ID,
        Action,
        Color,
        Position,
        RuleConfig,
        WorldSpec,
        WorldState,
        canonical_rule_completion,
        compatible_rules,
        execute,
    )
    from visual_rule_baseline.dataset import ScenarioShell, build_shell
except ImportError as exc:  # pragma: no cover - server packaging concern
    raise RuntimeError(
        "install the repository-root visual_rule_baseline package before J6.2"
    ) from exc


class DomainError(ValueError):
    """A generated root violates the frozen Switch-Door contract."""


@dataclass(frozen=True, slots=True)
class RuleTrace:
    rule: RuleConfig
    states: tuple[WorldState, ...]


@dataclass(frozen=True, slots=True)
class RootBundle:
    split: str
    stratum: str
    source_split: str
    root_id: str
    generation_index: int
    generation_seed: int
    visual_orbit_hash: str
    shell: ScenarioShell
    traces: tuple[RuleTrace, RuleTrace, RuleTrace, RuleTrace]

    @property
    def actions(self) -> tuple[Action, ...]:
        return self.shell.actions

    @property
    def spec(self) -> WorldSpec:
        return self.shell.spec


def true_three_fields(spec: WorldSpec, state: WorldState) -> dict[str, str]:
    """Derive the task-sufficient observable state used for pre-alignment."""

    red_switch = spec.switch_map[Color.RED]
    blue_switch = spec.switch_map[Color.BLUE]
    if state.agent == red_switch:
        agent_on_switch = "red"
    elif state.agent == blue_switch:
        agent_on_switch = "blue"
    else:
        agent_on_switch = "none"
    result = {
        "agent_on_switch": agent_on_switch,
        "red_door": "open" if state.red_door_open else "closed",
        "blue_door": "open" if state.blue_door_open else "closed",
    }
    if tuple(result) != STATE_TARGET_FIELDS:
        raise AssertionError("three-field state order drifted")
    return result


def canonical_state_completion(spec: WorldSpec, state: WorldState) -> str:
    return json.dumps(
        true_three_fields(spec, state),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def stage_a_neutral_state(
    spec: WorldSpec,
    door_code: int,
    *,
    position_selector: int,
) -> WorldState:
    """Build one auditable off-switch observation used only for Stage A.

    Train/dev long histories in the near-layout family never place the agent on
    neutral floor.  Without this small augmentation the registered ``none``
    state value would first appear in layout-OOD confirmation.  The four door
    codes are assigned equally across roots by :func:`prepare_data`.
    """

    if (
        isinstance(door_code, bool)
        or not isinstance(door_code, int)
        or not 0 <= door_code < 4
    ):
        raise ValueError("door_code must be a plain integer in [0, 3]")
    if isinstance(position_selector, bool) or not isinstance(position_selector, int):
        raise TypeError("position_selector must be a plain integer")
    excluded = {
        *spec.walls,
        *spec.switch_map.values(),
        *spec.door_map.values(),
        spec.goal,
    }
    candidates: list[Position] = []
    for row in range(7):
        for col in range(7):
            candidate = Position(row, col)
            if candidate not in excluded:
                candidates.append(candidate)
    if not candidates:
        raise DomainError("world has no neutral floor cell for Stage A")
    neutral = candidates[position_selector % len(candidates)]
    return WorldState(
        agent=neutral,
        red_door_open=bool(door_code & 1),
        blue_door_open=bool(door_code & 2),
    )


def _transform_position(row: int, col: int, transform: int) -> tuple[int, int]:
    if not 0 <= transform < 8:
        raise ValueError("D4 transform must lie in [0, 7]")
    last = 6
    if transform >= 4:
        col = last - col
        transform -= 4
    for _ in range(transform):
        row, col = col, last - row
    return row, col


def visual_orbit_payload(spec: WorldSpec) -> str:
    """Canonical visible layout under D4 and a global red/blue exchange.

    The agent start is deliberately excluded, matching the established visual
    probe orbit: it is not a static rendered object once an explicit state is
    supplied to the renderer.
    """

    candidates: list[str] = []
    for transform in range(8):
        def convert(
            position: Any, transform_id: int = transform
        ) -> tuple[int, int]:
            return _transform_position(position.row, position.col, transform_id)

        walls = sorted(convert(position) for position in spec.walls)
        for exchange in (False, True):
            red_switch = spec.switch_map[Color.RED]
            blue_switch = spec.switch_map[Color.BLUE]
            red_door = spec.door_map[Color.RED]
            blue_door = spec.door_map[Color.BLUE]
            if exchange:
                red_switch, blue_switch = blue_switch, red_switch
                red_door, blue_door = blue_door, red_door
            payload = {
                "grid_size": 7,
                "walls": [list(value) for value in walls],
                "red_switch": list(convert(red_switch)),
                "blue_switch": list(convert(blue_switch)),
                "red_door": list(convert(red_door)),
                "blue_door": list(convert(blue_door)),
                "goal": list(convert(spec.goal)),
            }
            candidates.append(
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
            )
    return min(candidates)


def visual_orbit_hash(spec: WorldSpec) -> str:
    return hashlib.sha256(visual_orbit_payload(spec).encode("utf-8")).hexdigest()


def _opaque(prefix: str, seed: int, payload: str) -> str:
    digest = hashlib.sha256(f"{seed}|{payload}".encode()).hexdigest()
    return f"{prefix}_{digest[:24]}"


def _profile(
    item: Mapping[str, Any],
    *,
    source_split: str,
) -> tuple[str, str]:
    layout = item.get("layout_family")
    action = item.get("action_family")
    if not isinstance(layout, str) or not isinstance(action, str):
        raise DomainError(f"generator profile is incomplete for {source_split}")
    return layout, action


def _compat_generator_config(
    config: Mapping[str, Any],
    *,
    source_split: str,
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Translate J6.2's config into the formal RGB shell-generator contract."""

    data = config["data"]
    layout, action = _profile(profile, source_split=source_split)
    history = dict(data["history_contract"])
    # The upstream generator consumes these names.  Their semantics are the
    # same J6.2 invariants; no second scientific source is introduced.
    history.setdefault("one_blocked_move_noop_at_each_switch", True)
    history.setdefault("mapping_and_response_witness_required", True)
    history.setdefault("all_declared_frames_must_reach_processor", True)
    history.setdefault("terminal_state_and_png_equal_across_rules", True)
    return {
        "data": {
            "splits": {
                source_split: {
                    "layout_family": layout,
                    "action_family": action,
                }
            },
            "layout_families": data["layout_families"],
            "action_families": data["action_families"],
            "history_contract": history,
            "seeds": {
                source_split: int(data["seeds"][source_split]),
                "opaque_ids": int(data["seeds"]["opaque_ids"]),
            },
        }
    }


def _audit_root(root: RootBundle, *, minimum_actions: int, maximum_actions: int) -> None:
    if len(root.actions) < minimum_actions or len(root.actions) > maximum_actions:
        raise DomainError("history action count violates the registered range")
    if tuple(trace.rule.config_id.value for trace in root.traces) != RULE_IDS:
        raise DomainError("root must contain C0-C3 in canonical order")
    first_interactions = 0
    while (
        first_interactions < len(root.actions)
        and root.actions[first_interactions] is Action.INTERACT
    ):
        first_interactions += 1
    if (
        first_interactions == 0
        or first_interactions >= len(root.actions)
        or root.actions[-1] is Action.INTERACT
    ):
        raise DomainError("history does not expose both registered blocked moves")
    final_states: set[str] = set()
    for trace in root.traces:
        if len(trace.states) != len(root.actions) + 1:
            raise DomainError("a trace does not have actions+1 observed states")
        if any(state.terminated for state in trace.states):
            raise DomainError("diagnostic long history must not reach the goal")
        if execute(root.spec, root.actions, trace.rule) != trace.states:
            raise DomainError("trace disagrees with the shared executor")
        if compatible_rules(root.spec, root.actions, trace.states) != (trace.rule,):
            raise DomainError("history does not uniquely identify its rule")
        if (
            trace.states[first_interactions]
            != trace.states[first_interactions + 1]
            or trace.states[-2] != trace.states[-1]
        ):
            raise DomainError("a registered blocked move is not a state no-op")
        final_states.add(canonical_json(trace.states[-1].to_dict()))
        for state in trace.states:
            true_three_fields(root.spec, state)
    if len(final_states) != 1:
        raise DomainError("terminal symbolic state differs across C0-C3")
    final = root.traces[0].states[-1]
    if not final.red_door_open or not final.blue_door_open:
        raise DomainError("formal history must end with both doors open")


def _partitions(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    data = config["data"]
    counts = split_root_counts(config)
    result: list[dict[str, Any]] = []
    for split in ("train", "dev"):
        profile = {
            "source_split": data["generator_source_split_mapping"][split],
            **dict(data["train_dev_conditions"]),
        }
        result.append(
            {
                "partition_id": split,
                "split": split,
                "stratum": "iid",
                "roots": counts[split],
                **profile,
            }
        )
    for stratum, item in confirmation_strata(config).items():
        result.append(
            {
                "partition_id": f"confirmation:{stratum}",
                "split": "confirmation",
                "stratum": stratum,
                **item,
            }
        )
    return result


def build_roots(
    config: Mapping[str, Any],
    *,
    roots_per_partition: int | None = None,
    forbidden_orbits: frozenset[str] = frozenset(),
    forbidden_layouts: frozenset[str] = frozenset(),
) -> tuple[RootBundle, ...]:
    """Generate formal roots, or a deterministic smoke prefix per partition."""

    if roots_per_partition is not None and roots_per_partition <= 0:
        raise ValueError("roots_per_partition must be positive")
    data = config["data"]
    minimum = int(data["history_contract"]["minimum_actions"])
    maximum = int(data["history_contract"]["maximum_actions"])
    opaque_seed = int(data["seeds"]["opaque_ids"])
    seen_orbits: set[str] = set(forbidden_orbits)
    seen_layouts: set[str] = set(forbidden_layouts)
    roots: list[RootBundle] = []
    for partition in _partitions(config):
        requested = int(partition["roots"])
        if roots_per_partition is not None:
            requested = min(requested, roots_per_partition)
        source_split = str(partition["source_split"])
        compat = _compat_generator_config(
            config,
            source_split=source_split,
            profile=partition,
        )
        accepted = 0
        candidate_index = 0
        while accepted < requested:
            if candidate_index > max(10_000, requested * 100):
                raise RuntimeError(
                    f"could not generate isolated roots for {partition['partition_id']}"
                )
            shell = build_shell(compat, source_split, candidate_index)
            generation_index = candidate_index
            candidate_index += 1
            orbit = visual_orbit_hash(shell.spec)
            if orbit in seen_orbits or shell.layout_sha256 in seen_layouts:
                continue
            root_id = _opaque(
                "j62root",
                opaque_seed,
                (
                    f"{config['protocol_id']}|{partition['partition_id']}|"
                    f"{generation_index}|{shell.shell_sha256}"
                ),
            )
            traces = tuple(
                RuleTrace(rule=rule, states=execute(shell.spec, shell.actions, rule))
                for rule in ALL_RULES
            )
            root = RootBundle(
                split=str(partition["split"]),
                stratum=str(partition["stratum"]),
                source_split=source_split,
                root_id=root_id,
                generation_index=generation_index,
                generation_seed=int(data["seeds"][source_split]),
                visual_orbit_hash=orbit,
                shell=shell,
                traces=traces,  # type: ignore[arg-type]
            )
            _audit_root(root, minimum_actions=minimum, maximum_actions=maximum)
            roots.append(root)
            seen_orbits.add(orbit)
            seen_layouts.add(shell.layout_sha256)
            accepted += 1
    return tuple(roots)


def rule_from_id(rule_id: str) -> RuleConfig:
    try:
        return RULE_BY_ID[rule_id]
    except KeyError as exc:
        raise DomainError(f"unsupported rule id: {rule_id}") from exc


RULE_CANDIDATES = tuple(canonical_rule_completion(rule) for rule in ALL_RULES)
