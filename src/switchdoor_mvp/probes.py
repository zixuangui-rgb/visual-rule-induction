"""Private executor probes and rule-behavior validation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from itertools import combinations
from typing import Iterable, Mapping

from .contracts import (
    ACTION_DELTA,
    ALL_RULES,
    Action,
    Color,
    Episode,
    Position,
    RuleConfig,
    WorldSpec,
    WorldState,
)
from .protocol import canonical_json_bytes
from .world import state_signature, step


@dataclass(frozen=True, slots=True)
class PrivateProbe:
    probe_id: str
    transition_input_signature: str
    before: WorldState
    action: Action
    expected_after: WorldState
    diagnoses: tuple[str, ...]

    def private_dict(self) -> dict[str, object]:
        return {
            "probe_id": self.probe_id,
            "transition_input_signature": self.transition_input_signature,
            "before_state": self.before.to_dict(),
            "action": self.action.value,
            "expected_next_state": self.expected_after.to_dict(),
            "diagnoses": list(self.diagnoses),
        }


def _probe_id(
    episode_id: str,
    index: int,
    seed: int,
) -> str:
    digest = hashlib.sha256(
        f"{seed}|{episode_id}|{index}".encode("utf-8")
    ).hexdigest()
    return f"prb_{digest[:16]}"


def _interaction_before_states(spec: WorldSpec) -> list[WorldState]:
    states: list[WorldState] = []
    for switch_color in (Color.RED, Color.BLUE):
        position = spec.switch_map[switch_color]
        for red_open, blue_open in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            states.append(
                WorldState(
                    agent=position,
                    red_door_open=red_open,
                    blue_door_open=blue_open,
                )
            )
    return states


def transition_input_signature(
    spec: WorldSpec,
    before: WorldState,
    action: Action,
) -> str:
    """Identify only the executor input, never the rule or expected output."""

    return hashlib.sha256(
        canonical_json_bytes(
            {
                "schema_version": "switchdoor-transition-input-v1",
                "world_spec": spec.to_dict(),
                "before_state": before.to_dict(),
                "action": action.value,
            }
        )
    ).hexdigest()


def visible_transition_input_signatures(episode: Episode) -> frozenset[str]:
    """Return the exact state-action inputs shown in one public history."""

    if len(episode.states) != len(episode.actions) + 1:
        raise ValueError("episode history is not state/action aligned")
    return frozenset(
        transition_input_signature(episode.spec, before, action)
        for before, action in zip(episode.states[:-1], episode.actions)
    )


def _movement_before_actions(
    spec: WorldSpec,
    *,
    seed: int,
) -> list[tuple[WorldState, Action]]:
    candidates: list[tuple[WorldState, Action]] = []
    for row in range(1, 6):
        for col in range(1, 6):
            position = Position(row, col)
            if position in spec.walls or spec.door_at(position) is not None:
                continue
            for action in ACTION_DELTA:
                candidates.append(
                    (
                        WorldState(
                            agent=position,
                            red_door_open=True,
                            blue_door_open=True,
                        ),
                        action,
                    )
                )
    random.Random(seed).shuffle(candidates)
    unique: list[tuple[WorldState, Action]] = []
    seen: set[tuple[object, ...]] = set()
    for before, action in candidates:
        key = (*state_signature(before), action.value)
        if key in seen:
            continue
        seen.add(key)
        unique.append((before, action))
    return unique


def build_private_probes(
    episode: Episode,
    protocol: Mapping[str, object],
) -> tuple[PrivateProbe, ...]:
    probe_settings = protocol["probes"]
    data_settings = protocol["data"]
    if not isinstance(probe_settings, dict) or not isinstance(data_settings, dict):
        raise TypeError("protocol probes and data fields must be objects")
    seeds = data_settings["seeds"]
    if not isinstance(seeds, dict):
        raise TypeError("data.seeds must be an object")
    seed = int(seeds["private_probes"])
    spec = episode.spec
    rule = episode.rule
    episode_id = episode.episode_id
    visible = visible_transition_input_signatures(episode)
    expected_count = int(probe_settings["private_probes_per_episode"])
    raw: list[tuple[WorldState, Action, tuple[str, ...]]] = []
    seen: set[str] = set()
    interaction_candidates = (
        (
            before,
            Action.INTERACT,
            ("switch_mapping", "door_response"),
        )
        for before in _interaction_before_states(spec)
    )
    movement_candidates = (
        (before, action, ("executor_movement",))
        for before, action in _movement_before_actions(
            spec,
            seed=seed + int(episode_id[-8:], 16),
        )
    )
    for before, action, diagnoses in (*interaction_candidates, *movement_candidates):
        signature = transition_input_signature(spec, before, action)
        if signature in visible or signature in seen:
            continue
        seen.add(signature)
        raw.append((before, action, diagnoses))
        if len(raw) == expected_count:
            break
    if len(raw) != expected_count:
        raise AssertionError(
            "novel probe generator produced "
            f"{len(raw)}, expected {expected_count}"
        )
    probes = tuple(
        PrivateProbe(
            probe_id=_probe_id(episode_id, index, seed),
            transition_input_signature=transition_input_signature(
                spec,
                before,
                action,
            ),
            before=before,
            action=action,
            expected_after=step(spec, before, action, rule),
            diagnoses=diagnoses,
        )
        for index, (before, action, diagnoses) in enumerate(raw)
    )
    signatures = tuple(probe.transition_input_signature for probe in probes)
    if len(set(signatures)) != expected_count:
        raise AssertionError("private probes contain duplicate transition inputs")
    if set(signatures) & visible:
        raise AssertionError("private probes overlap the visible episode history")
    for probe in probes:
        if step(spec, probe.before, probe.action, rule) != probe.expected_after:
            raise AssertionError("private probe gold executor output is inconsistent")
    if not probes_detect_every_wrong_rule(spec, rule, probes):
        raise AssertionError("private probes do not reject every wrong rule")
    if not probes_pairwise_distinguish_all_rules(spec, probes):
        raise AssertionError("private probes do not pairwise distinguish all rules")
    interaction_probes = tuple(
        probe
        for probe in probes
        if "switch_mapping" in probe.diagnoses
    )
    for wrong_rule in ALL_RULES:
        if wrong_rule == rule:
            continue
        if not any(
            step(spec, probe.before, probe.action, wrong_rule)
            != probe.expected_after
            for probe in interaction_probes
        ):
            raise AssertionError(
                "novel interaction probes do not reject every wrong rule"
            )
    return probes


def probes_detect_every_wrong_rule(
    spec: WorldSpec,
    gold_rule: RuleConfig,
    probes: Iterable[PrivateProbe],
) -> bool:
    frozen = tuple(probes)
    for candidate in ALL_RULES:
        if candidate == gold_rule:
            continue
        if all(
            step(spec, probe.before, probe.action, candidate)
            == probe.expected_after
            for probe in frozen
        ):
            return False
    return True


def probes_pairwise_distinguish_all_rules(
    spec: WorldSpec,
    probes: Iterable[PrivateProbe],
) -> bool:
    frozen = tuple(probes)
    return all(
        any(
            step(spec, probe.before, probe.action, left)
            != step(spec, probe.before, probe.action, right)
            for probe in frozen
        )
        for left, right in combinations(ALL_RULES, 2)
    )


def probe_score(
    spec: WorldSpec,
    predicted_rule: RuleConfig,
    probes: Iterable[PrivateProbe],
) -> tuple[int, int]:
    frozen = tuple(probes)
    correct = sum(
        step(spec, probe.before, probe.action, predicted_rule)
        == probe.expected_after
        for probe in frozen
    )
    return correct, len(frozen)


def probe_set_sha256(probes: Iterable[PrivateProbe]) -> str:
    return hashlib.sha256(
        canonical_json_bytes([probe.private_dict() for probe in probes])
    ).hexdigest()
