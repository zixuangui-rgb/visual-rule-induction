"""Private executor probes and rule-behavior validation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
from typing import Iterable, Mapping

from .contracts import (
    ALL_RULES,
    TRANSITION_INPUT_SCHEMA_VERSION,
    Action,
    Color,
    Episode,
    RuleConfig,
    WorldSpec,
    WorldState,
)
from .protocol import canonical_json_bytes
from .world import reachable_states, step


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
                "schema_version": TRANSITION_INPUT_SCHEMA_VERSION,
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
    if expected_count != 4:
        raise ValueError("v2 private rule probe panel must contain exactly four probes")
    reachable = reachable_states(spec, rule)
    candidates: list[tuple[WorldState, Action, tuple[str, ...]]] = []
    seen: set[str] = set()
    for before in _interaction_before_states(spec):
        action = Action.INTERACT
        signature = transition_input_signature(spec, before, action)
        outputs = {step(spec, before, action, candidate) for candidate in ALL_RULES}
        if (
            before not in reachable
            or before.terminated
            or before.agent == spec.goal
            or spec.switch_at(before.agent) is None
            or len(outputs) <= 1
            or signature in visible
            or signature in seen
        ):
            continue
        seen.add(signature)
        candidates.append(
            (before, action, ("switch_mapping", "door_response"))
        )
    if len(candidates) < expected_count:
        raise AssertionError(
            "reachable rule-sensitive probe generator produced "
            f"{len(candidates)}, expected at least {expected_count}"
        )

    minimum_separation = int(probe_settings["minimum_pairwise_rule_separation"])
    maximum_wrong_correct = int(probe_settings["maximum_wrong_rule_correct"])

    def subset_quality(
        subset: tuple[tuple[WorldState, Action, tuple[str, ...]], ...],
    ) -> tuple[int, int, int, tuple[str, ...]]:
        pairwise = [
            sum(
                step(spec, before, action, left)
                != step(spec, before, action, right)
                for before, action, _ in subset
            )
            for left, right in combinations(ALL_RULES, 2)
        ]
        wrong_correct = [
            sum(
                step(spec, before, action, candidate)
                == step(spec, before, action, rule)
                for before, action, _ in subset
            )
            for candidate in ALL_RULES
            if candidate != rule
        ]
        signatures = tuple(
            sorted(
                transition_input_signature(spec, before, action)
                for before, action, _ in subset
            )
        )
        return (
            min(pairwise),
            -max(wrong_correct),
            sum(pairwise),
            tuple(reversed(signatures)),
        )

    raw = max(combinations(candidates, expected_count), key=subset_quality)
    quality = subset_quality(raw)
    if quality[0] < minimum_separation or -quality[1] > maximum_wrong_correct:
        raise AssertionError("no private-probe subset satisfies the v2 separation gate")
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
        if probe.before not in reachable:
            raise AssertionError("private probe before-state is not reachable")
        if probe.action is not Action.INTERACT:
            raise AssertionError("private rule probe must use INTERACT")
        if spec.switch_at(probe.before.agent) is None:
            raise AssertionError("private rule probe is not on a switch")
        if len(
            {
                step(spec, probe.before, probe.action, candidate)
                for candidate in ALL_RULES
            }
        ) <= 1:
            raise AssertionError("private probe transition is rule-insensitive")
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
        correct = sum(
            step(spec, probe.before, probe.action, wrong_rule)
            == probe.expected_after
            for probe in probes
        )
        if correct > maximum_wrong_correct:
            raise AssertionError("wrong rule scores above the v2 private-probe ceiling")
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
