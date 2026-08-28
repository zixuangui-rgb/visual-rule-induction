from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .model import (
    ACTIONS,
    Action,
    Rule,
    WorldSpec,
    WorldState,
    execute,
    state_signature,
    step,
)


class UnidentifiableRule(RuntimeError):
    pass


class InconsistentObservation(RuntimeError):
    pass


@dataclass(frozen=True)
class ExperimentChoice:
    actions: tuple[Action, ...]
    worst_case_remaining: int
    distinct_outcomes: int
    outcome_groups: tuple[tuple[str, ...], ...]


def update_candidates(
    spec: WorldSpec,
    before: WorldState,
    action: Action,
    observed_after: WorldState,
    candidates: tuple[Rule, ...],
) -> tuple[Rule, ...]:
    compatible = tuple(
        rule
        for rule in candidates
        if step(spec, before, action, rule) == observed_after
    )
    if not compatible:
        raise InconsistentObservation(
            "no candidate rule predicts the exact observed transition"
        )
    return compatible


def choose_informative_plan(
    spec: WorldSpec,
    state: WorldState,
    candidates: tuple[Rule, ...],
    horizon: int,
) -> ExperimentChoice:
    """Choose a short sequence whose observation history separates candidates.

    Candidate rules are partitioned by the full predicted state trajectory,
    not merely the last frame. The returned sequence is a plan; the closed-loop
    agent executes only its first action and replans after observing reality.
    """

    if len(candidates) < 2:
        raise ValueError("informative planning requires at least two candidates")
    if horizon < 1:
        raise ValueError("horizon must be positive")

    best: ExperimentChoice | None = None
    best_key: tuple[int, int, int, tuple[int, ...]] | None = None
    action_rank = {action: index for index, action in enumerate(ACTIONS)}

    for length in range(1, horizon + 1):
        for action_sequence in product(ACTIONS, repeat=length):
            partitions: dict[
                tuple[tuple[object, ...], ...],
                list[str],
            ] = {}
            valid_experiment = True
            for rule in candidates:
                predicted_states = execute(spec, state, action_sequence, rule)
                if any(predicted.terminated for predicted in predicted_states):
                    valid_experiment = False
                    break
                trajectory = tuple(
                    state_signature(predicted) for predicted in predicted_states
                )
                partitions.setdefault(trajectory, []).append(rule.rule_id)

            if not valid_experiment or len(partitions) <= 1:
                continue

            groups = tuple(
                sorted(
                    (tuple(sorted(rule_ids)) for rule_ids in partitions.values()),
                    key=lambda group: group,
                )
            )
            worst_case = max(len(group) for group in groups)
            choice = ExperimentChoice(
                actions=tuple(action_sequence),
                worst_case_remaining=worst_case,
                distinct_outcomes=len(groups),
                outcome_groups=groups,
            )
            key = (
                worst_case,
                -len(groups),
                length,
                tuple(action_rank[action] for action in action_sequence),
            )
            if best_key is None or key < best_key:
                best = choice
                best_key = key

            # Lengths are enumerated shortest first. A worst-case bucket of one
            # is information-theoretically optimal, so the first such sequence
            # is also the deterministic shortest/lexicographic choice.
            if worst_case == 1:
                return choice

    if best is None:
        raise UnidentifiableRule(
            f"no informative non-terminal experiment within horizon {horizon}"
        )
    return best

