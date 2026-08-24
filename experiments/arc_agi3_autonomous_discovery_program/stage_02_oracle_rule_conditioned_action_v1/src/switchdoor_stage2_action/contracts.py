"""Strict public contracts for Stage 2.

The transition rule and task goal are deliberately separate.  Rule IDs,
symbolic world state, teacher labels, and dataset identities never enter a
model input.  Physics remains owned by :mod:`visual_rule_baseline.core`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from visual_rule_baseline.core import ACTION_DELTA, Action, RuleConfig

ACTION_ORDER: tuple[Action, ...] = (
    Action.MOVE_UP,
    Action.MOVE_DOWN,
    Action.MOVE_LEFT,
    Action.MOVE_RIGHT,
    Action.INTERACT,
)
CANONICAL_ACTIONS: tuple[str, ...] = tuple(action.value for action in ACTION_ORDER)
STATUS_VALUES = frozenset({"active", "terminated"})


class ContractError(ValueError):
    """Raised when a scientific input/output contract is violated."""


class ModelOutputError(ContractError):
    """A well-formed request produced malformed or non-finite action scores."""


def require_exact_keys(value: Mapping[str, Any], expected: set[str], *, label: str) -> None:
    if set(value) != expected:
        missing = sorted(expected - set(value))
        extra = sorted(set(value) - expected)
        raise ContractError(f"{label} fields differ; missing={missing}, extra={extra}")


def _plain_nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{label} must be a non-negative integer")
    return value


def _optional_bool(value: Any, *, label: str) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise ContractError(f"{label} must be boolean or null")
    return value


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def loads_json(text: str, *, label: str) -> Any:
    if not isinstance(text, str):
        raise ContractError(f"{label} must be text")
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_pairs)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ContractError(f"{label} is not valid JSON") from exc


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def rule_payload(rule: RuleConfig) -> dict[str, str]:
    """Return the model-visible factorized rule, never the private C0--C3 ID."""

    if not isinstance(rule, RuleConfig):
        raise ContractError("rule must be a RuleConfig")
    return rule.public_dict()


def parse_rule_payload(value: Mapping[str, Any]) -> RuleConfig:
    require_exact_keys(
        value,
        {"switch_mapping", "door_response"},
        label="transition rule",
    )
    try:
        return RuleConfig.from_public_mapping(
            {
                "switch_mapping": value["switch_mapping"],
                "door_response": value["door_response"],
            }
        )
    except (TypeError, ValueError) as exc:
        raise ContractError("transition rule contains an unsupported value") from exc


def serialize_rule(rule: RuleConfig) -> str:
    return canonical_json(rule_payload(rule))


def parse_rule(text: str) -> RuleConfig:
    value = loads_json(text, label="transition rule")
    if not isinstance(value, Mapping):
        raise ContractError("transition rule must be one JSON object")
    return parse_rule_payload(value)


@dataclass(frozen=True, slots=True)
class GoalSpec:
    """A public objective; observed progress is reconstructed from history.

    ``exact_total_switch_interactions`` is used only by the direct response
    probe.  Natural response episodes instead use per-colour minima.
    """

    minimum_red_interactions: int = 0
    minimum_blue_interactions: int = 0
    exact_total_switch_interactions: int | None = None
    require_red_open: bool | None = None
    require_blue_open: bool | None = None
    must_reach_goal: bool = True

    def __post_init__(self) -> None:
        red = _plain_nonnegative_int(
            self.minimum_red_interactions,
            label="minimum_red_interactions",
        )
        blue = _plain_nonnegative_int(
            self.minimum_blue_interactions,
            label="minimum_blue_interactions",
        )
        exact = self.exact_total_switch_interactions
        if exact is not None:
            exact = _plain_nonnegative_int(
                exact,
                label="exact_total_switch_interactions",
            )
            if red + blue > exact:
                raise ContractError("per-colour interaction minima exceed the exact total")
        _optional_bool(self.require_red_open, label="require_red_open")
        _optional_bool(self.require_blue_open, label="require_blue_open")
        if self.must_reach_goal is not True:
            raise ContractError("Stage 2 goals must require reaching the spatial goal")

    def to_payload(self) -> dict[str, Any]:
        return {
            "must_reach_goal": True,
            "minimum_switch_interactions": {
                "red": self.minimum_red_interactions,
                "blue": self.minimum_blue_interactions,
            },
            "exact_total_switch_interactions": self.exact_total_switch_interactions,
            "required_final_doors": {
                "red": self.require_red_open,
                "blue": self.require_blue_open,
            },
        }

    @classmethod
    def from_payload(cls, value: Mapping[str, Any]) -> GoalSpec:
        require_exact_keys(
            value,
            {
                "must_reach_goal",
                "minimum_switch_interactions",
                "exact_total_switch_interactions",
                "required_final_doors",
            },
            label="goal",
        )
        if value["must_reach_goal"] is not True:
            raise ContractError("goal spatial objective differs")
        interactions = value["minimum_switch_interactions"]
        doors = value["required_final_doors"]
        if not isinstance(interactions, Mapping) or not isinstance(doors, Mapping):
            raise ContractError("goal contains an invalid nested value")
        require_exact_keys(interactions, {"red", "blue"}, label="interaction minima")
        require_exact_keys(doors, {"red", "blue"}, label="required door states")
        exact = value["exact_total_switch_interactions"]
        if exact is not None:
            exact = _plain_nonnegative_int(exact, label="exact total interactions")
        return cls(
            minimum_red_interactions=_plain_nonnegative_int(
                interactions["red"], label="minimum red interactions"
            ),
            minimum_blue_interactions=_plain_nonnegative_int(
                interactions["blue"], label="minimum blue interactions"
            ),
            exact_total_switch_interactions=exact,
            require_red_open=_optional_bool(doors["red"], label="red door state"),
            require_blue_open=_optional_bool(doors["blue"], label="blue door state"),
        )


@dataclass(frozen=True, slots=True)
class ModelInput:
    """The complete and only payload presented to an action model."""

    frame_ids: tuple[str, ...]
    actions: tuple[Action, ...]
    statuses_after: tuple[str, ...]
    rule: RuleConfig
    goal: GoalSpec

    def __post_init__(self) -> None:
        if not self.frame_ids or len(self.frame_ids) != len(self.actions) + 1:
            raise ContractError("frame history must contain one more item than actions")
        if len(self.statuses_after) != len(self.actions):
            raise ContractError("one public status is required after every action")
        if any(
            not isinstance(frame_id, str)
            or not frame_id
            or any(character.isspace() for character in frame_id)
            for frame_id in self.frame_ids
        ):
            raise ContractError("frame IDs must be non-empty opaque tokens")
        if any(not isinstance(action, Action) for action in self.actions):
            raise ContractError("history actions must be Action values")
        if any(status not in STATUS_VALUES for status in self.statuses_after):
            raise ContractError("history contains an unsupported public status")
        if not isinstance(self.rule, RuleConfig) or not isinstance(self.goal, GoalSpec):
            raise ContractError("model input rule or goal has the wrong type")

    def to_payload(self) -> dict[str, Any]:
        history = [
            {
                # These are visual-tensor registry references, not text tokens.
                "frame": self.frame_ids[index],
                "executed_action": action.value,
                "factual_status": self.statuses_after[index],
                "event_order": index,
            }
            for index, action in enumerate(self.actions)
        ]
        payload = {
            "history": history,
            "current_frame": self.frame_ids[-1],
            "transition_rule": rule_payload(self.rule),
            "goal": self.goal.to_payload(),
            "candidate_actions": list(CANONICAL_ACTIONS),
        }
        audit_public_payload(payload)
        return payload


_FORBIDDEN_PUBLIC_KEYS = frozenset(
    {
        "root_id",
        "record_id",
        "split",
        "root_index",
        "candidate_index",
        "panel",
        "pair_id",
        "endpoint",
        "rule_id",
        "config_id",
        "world_spec",
        "world_state",
        "symbolic_state",
        "task_state",
        "agent",
        "position",
        "coordinates",
        "walls",
        "switches",
        "gold_action",
        "gold",
        "answer",
        "optimal_action_set",
        "optimal_actions",
        "action_regret",
        "red_interactions",
        "blue_interactions",
        "private_interaction_counter",
        "oracle_plan",
        "oracle_cost",
        "future_observation",
        "future_frame",
        "scorer_metadata",
    }
)


def audit_public_payload(value: Any) -> None:
    """Validate one of the few registered public payload shapes.

    This is a whitelist, not merely a forbidden-word scan.  The empty object
    and one-field status object are used only by the compact diagnostic's
    stable public buckets; all full model inputs use the exact top-level and
    event schemas below.
    """

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, nested in item.items():
                if key in _FORBIDDEN_PUBLIC_KEYS or key in {"C0", "C1", "C2", "C3"}:
                    raise ContractError(f"private field leaked to model input: {key}")
                walk(nested)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            for nested in item:
                walk(nested)
        elif isinstance(item, str) and item in {"C0", "C1", "C2", "C3"}:
            raise ContractError("private rule-class ID leaked to model input")

    walk(value)
    if not isinstance(value, Mapping):
        raise ContractError("public payload must be one JSON object")
    keys = set(value)
    if not keys:
        return
    if keys == {"status"}:
        if value["status"] not in STATUS_VALUES:
            raise ContractError("public status payload contains an unsupported value")
        return
    if keys == {"switch_mapping", "door_response"}:
        mapping = value["switch_mapping"]
        response = value["door_response"]
        if mapping not in {"same_color", "cross_color", "unknown"} or response not in {
            "open_only",
            "toggle",
            "unknown",
        }:
            raise ContractError("public TransitionRule contains an unsupported value")
        if (mapping == "unknown") != (response == "unknown"):
            raise ContractError("rule-blind input must mask both factors")
        return
    goal_keys = {
        "must_reach_goal",
        "minimum_switch_interactions",
        "exact_total_switch_interactions",
        "required_final_doors",
    }
    if keys == goal_keys:
        GoalSpec.from_payload(value)
        return
    model_keys = {
        "history",
        "current_frame",
        "transition_rule",
        "goal",
        "candidate_actions",
    }
    if keys != model_keys:
        raise ContractError(f"public payload fields are not registered: {sorted(keys)}")
    history = value["history"]
    current_frame = value["current_frame"]
    rule = value["transition_rule"]
    goal = value["goal"]
    candidates = value["candidate_actions"]
    if not isinstance(history, list):
        raise ContractError("model history must be a list")
    if (
        not isinstance(current_frame, str)
        or not current_frame
        or any(character.isspace() for character in current_frame)
    ):
        raise ContractError("current frame reference must be one opaque token")
    if not isinstance(rule, Mapping) or not isinstance(goal, Mapping):
        raise ContractError("model rule and goal must be public objects")
    audit_public_payload(rule)
    audit_public_payload(goal)
    if candidates != list(CANONICAL_ACTIONS):
        raise ContractError("model candidate action list differs")
    event_keys = {"frame", "executed_action", "factual_status", "event_order"}
    for index, event in enumerate(history):
        if not isinstance(event, Mapping):
            raise ContractError("model history event must be an object")
        require_exact_keys(event, event_keys, label="model history event")
        frame = event["frame"]
        if (
            not isinstance(frame, str)
            or not frame
            or any(character.isspace() for character in frame)
        ):
            raise ContractError("history frame reference must be one opaque token")
        if event["executed_action"] not in CANONICAL_ACTIONS:
            raise ContractError("history event action is not canonical")
        if event["factual_status"] not in STATUS_VALUES:
            raise ContractError("history event status is not canonical")
        order = event["event_order"]
        if isinstance(order, bool) or not isinstance(order, int) or order != index:
            raise ContractError("history event order is not contiguous from zero")


def validate_action_order() -> None:
    if set(ACTION_ORDER[:-1]) != set(ACTION_DELTA) or ACTION_ORDER[-1] is not Action.INTERACT:
        raise ContractError("canonical action order differs from the physics source")


validate_action_order()


__all__ = [
    "ACTION_ORDER",
    "CANONICAL_ACTIONS",
    "ContractError",
    "GoalSpec",
    "ModelInput",
    "ModelOutputError",
    "audit_public_payload",
    "canonical_json",
    "parse_rule",
    "parse_rule_payload",
    "rule_payload",
    "serialize_rule",
]
