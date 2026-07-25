"""Strict host-private scoring and scenario-group statistics."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

from .contracts import ALL_RULES, RuleConfig, rule_from_mapping
from .artifacts import canonical_json_text, sha256_bytes


class RuleParseError(ValueError):
    """The model completion did not satisfy the exact two-field contract."""


class PerceptionParseError(ValueError):
    """A single-frame completion violated the exact perception schema."""


class NextStateParseError(ValueError):
    """A rule-use completion violated the exact next-state schema."""


class _StrictJSONError(ValueError):
    pass


def _strict_json_value(raw_text: str) -> Any:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise _StrictJSONError("completion is empty or non-text")

    def object_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, child in pairs:
            if key in value:
                raise _StrictJSONError(f"duplicate JSON key: {key}")
            value[key] = child
        return value

    def reject_constant(value: str) -> None:
        raise _StrictJSONError(f"non-finite JSON constant: {value}")

    try:
        return json.loads(
            raw_text.strip(),
            object_pairs_hook=object_hook,
            parse_constant=reject_constant,
        )
    except json.JSONDecodeError as exc:
        raise _StrictJSONError("completion is not exactly one JSON value") from exc


@dataclass(frozen=True, slots=True)
class ParsedRule:
    valid: bool
    rule: RuleConfig | None
    error: str | None


def parse_rule_completion(raw_text: str) -> RuleConfig:
    """Parse exactly one JSON object, with no repair or surrounding prose."""

    if not isinstance(raw_text, str):
        raise RuleParseError("completion is not text")
    stripped = raw_text.strip()
    if not stripped:
        raise RuleParseError("completion is empty")
    try:
        value = _strict_json_value(stripped)
    except _StrictJSONError as exc:
        raise RuleParseError(str(exc)) from exc
    if not isinstance(value, dict):
        raise RuleParseError("completion must be a JSON object")
    try:
        return rule_from_mapping(value)
    except (TypeError, ValueError) as exc:
        raise RuleParseError(str(exc)) from exc


def try_parse_rule(raw_text: str) -> ParsedRule:
    try:
        return ParsedRule(True, parse_rule_completion(raw_text), None)
    except RuleParseError as exc:
        return ParsedRule(False, None, str(exc))


def parse_perception_completion(raw_text: str) -> dict[str, Any]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise PerceptionParseError("completion is empty or non-text")
    try:
        value = _strict_json_value(raw_text)
    except _StrictJSONError as exc:
        raise PerceptionParseError(str(exc)) from exc
    fields = {"agent", "red_switch", "blue_switch", "red_door", "blue_door"}
    if not isinstance(value, dict) or set(value) != fields:
        raise PerceptionParseError("perception object fields differ")
    for field in ("agent", "red_switch", "blue_switch"):
        position = value[field]
        if not isinstance(position, dict) or set(position) != {"row", "col"}:
            raise PerceptionParseError(f"{field} position schema differs")
        for coordinate in ("row", "col"):
            number = position[coordinate]
            if (
                isinstance(number, bool)
                or not isinstance(number, int)
                or not 0 <= number <= 6
            ):
                raise PerceptionParseError(f"{field}.{coordinate} is invalid")
    for field in ("red_door", "blue_door"):
        door = value[field]
        if not isinstance(door, dict) or set(door) != {"row", "col", "state"}:
            raise PerceptionParseError(f"{field} schema differs")
        for coordinate in ("row", "col"):
            number = door[coordinate]
            if (
                isinstance(number, bool)
                or not isinstance(number, int)
                or not 0 <= number <= 6
            ):
                raise PerceptionParseError(f"{field}.{coordinate} is invalid")
        if door["state"] not in {"open", "closed"}:
            raise PerceptionParseError(f"{field}.state is invalid")
    return value


@dataclass(frozen=True, slots=True)
class PerceptionScore:
    total: int
    parse_count: int
    field_correct: dict[str, int]
    exact_count: int
    parser_errors: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "denominator": self.total,
            "parse_count": self.parse_count,
            "parse_rate": self.parse_count / self.total,
            "field_correct": self.field_correct,
            "field_accuracy": {
                field: count / self.total
                for field, count in self.field_correct.items()
            },
            "exact_count": self.exact_count,
            "exact_match": self.exact_count / self.total,
            "parser_errors": self.parser_errors,
        }


def score_perception_predictions(
    *,
    prediction_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
) -> PerceptionScore:
    predictions: dict[str, Mapping[str, Any]] = {}
    for row in prediction_rows:
        fixture_id = row.get("fixture_id")
        if not isinstance(fixture_id, str) or not fixture_id:
            raise ValueError("perception prediction has invalid fixture_id")
        if fixture_id in predictions:
            raise ValueError(f"duplicate perception prediction: {fixture_id}")
        predictions[fixture_id] = row
    labels: dict[str, Mapping[str, Any]] = {}
    for row in label_rows:
        fixture_id = row.get("fixture_id")
        if not isinstance(fixture_id, str) or not fixture_id:
            raise ValueError("perception label has invalid fixture_id")
        if fixture_id in labels:
            raise ValueError(f"duplicate perception label: {fixture_id}")
        labels[fixture_id] = row
    if not labels or set(labels) != set(predictions):
        raise ValueError("perception prediction denominator differs from labels")
    fields = (
        "agent_pos",
        "red_switch_pos",
        "blue_switch_pos",
        "red_door_pos",
        "red_door_state",
        "blue_door_pos",
        "blue_door_state",
    )
    correct = Counter({field: 0 for field in fields})
    errors: Counter[str] = Counter()
    parse_count = 0
    exact_count = 0
    for fixture_id in sorted(labels):
        raw_text = predictions[fixture_id].get("raw_text")
        target = labels[fixture_id].get("target")
        if not isinstance(raw_text, str) or not isinstance(target, dict):
            raise ValueError("perception prediction/label record is invalid")
        try:
            parsed = parse_perception_completion(raw_text)
        except PerceptionParseError as exc:
            errors[str(exc)] += 1
            continue
        parse_count += 1
        predicted_fields = {
            "agent_pos": parsed["agent"],
            "red_switch_pos": parsed["red_switch"],
            "blue_switch_pos": parsed["blue_switch"],
            "red_door_pos": {
                "row": parsed["red_door"]["row"],
                "col": parsed["red_door"]["col"],
            },
            "red_door_state": parsed["red_door"]["state"],
            "blue_door_pos": {
                "row": parsed["blue_door"]["row"],
                "col": parsed["blue_door"]["col"],
            },
            "blue_door_state": parsed["blue_door"]["state"],
        }
        target_fields = {
            "agent_pos": target.get("agent"),
            "red_switch_pos": target.get("red_switch"),
            "blue_switch_pos": target.get("blue_switch"),
            "red_door_pos": (
                {
                    "row": target["red_door"]["row"],
                    "col": target["red_door"]["col"],
                }
                if isinstance(target.get("red_door"), dict)
                else None
            ),
            "red_door_state": (
                target["red_door"].get("state")
                if isinstance(target.get("red_door"), dict)
                else None
            ),
            "blue_door_pos": (
                {
                    "row": target["blue_door"]["row"],
                    "col": target["blue_door"]["col"],
                }
                if isinstance(target.get("blue_door"), dict)
                else None
            ),
            "blue_door_state": (
                target["blue_door"].get("state")
                if isinstance(target.get("blue_door"), dict)
                else None
            ),
        }
        matches = [
            field
            for field in fields
            if predicted_fields[field] == target_fields[field]
        ]
        for field in matches:
            correct[field] += 1
        exact_count += int(len(matches) == len(fields))
    return PerceptionScore(
        total=len(labels),
        parse_count=parse_count,
        field_correct={field: correct[field] for field in fields},
        exact_count=exact_count,
        parser_errors=dict(sorted(errors.items())),
    )


def parse_next_state_completion(raw_text: str) -> dict[str, Any]:
    try:
        value = _strict_json_value(raw_text)
    except _StrictJSONError as exc:
        raise NextStateParseError(str(exc)) from exc
    expected = {"agent", "red_door", "blue_door", "terminated"}
    if not isinstance(value, dict) or set(value) != expected:
        raise NextStateParseError("next-state object fields differ")
    agent = value["agent"]
    if not isinstance(agent, dict) or set(agent) != {"row", "col"}:
        raise NextStateParseError("agent position schema differs")
    for coordinate in ("row", "col"):
        number = agent[coordinate]
        if (
            isinstance(number, bool)
            or not isinstance(number, int)
            or not 0 <= number <= 6
        ):
            raise NextStateParseError(f"agent.{coordinate} is invalid")
    for door in ("red_door", "blue_door"):
        if value[door] not in {"open", "closed"}:
            raise NextStateParseError(f"{door} is invalid")
    if not isinstance(value["terminated"], bool):
        raise NextStateParseError("terminated must be boolean")
    return value


@dataclass(frozen=True, slots=True)
class RuleUseConditionScore:
    condition: str
    total: int
    parse_count: int
    exact_count: int
    skipped_main_parse_failures: int
    parser_errors: dict[str, int]

    @property
    def exact_match(self) -> float:
        return self.exact_count / self.total

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "denominator": self.total,
            "parse_count": self.parse_count,
            "parse_rate": self.parse_count / self.total,
            "exact_count": self.exact_count,
            "exact_match": self.exact_match,
            "skipped_main_parse_failures": self.skipped_main_parse_failures,
            "parser_errors": self.parser_errors,
        }


def _flat_next_state(value: Mapping[str, Any]) -> dict[str, Any]:
    doors = value.get("doors")
    agent = value.get("agent")
    if (
        not isinstance(doors, dict)
        or set(doors) != {"red", "blue"}
        or not isinstance(agent, dict)
    ):
        raise ValueError("private next state schema changed")
    flattened = {
        "agent": dict(agent),
        "red_door": doors["red"],
        "blue_door": doors["blue"],
        "terminated": value.get("terminated"),
    }
    # Reuse the public-output validator on trusted serialized gold.
    return parse_next_state_completion(
        json.dumps(flattened, ensure_ascii=False, separators=(",", ":"))
    )


def score_rule_use_predictions(
    *,
    prediction_rows: Sequence[Mapping[str, Any]],
    subset_rows: Sequence[Mapping[str, Any]],
    expected_conditions: Sequence[str],
) -> dict[str, RuleUseConditionScore]:
    """Score four diagnostic conditions at the fixed episode denominator."""

    conditions = tuple(expected_conditions)
    if set(conditions) != {
        "oracle_rule",
        "predicted_rule",
        "wrong_one_field_rule",
        "no_rule",
    }:
        raise ValueError("rule-use condition set changed")
    subset_by_id = _unique_by_id(subset_rows, label="rule-use subset")
    if len({row.get("scenario_group_id") for row in subset_rows}) != len(
        subset_rows
    ):
        raise ValueError("rule-use subset must contain distinct scenario groups")
    predictions: dict[tuple[str, str], Mapping[str, Any]] = {}
    for row in prediction_rows:
        episode_id = row.get("episode_id")
        condition = row.get("condition")
        if episode_id not in subset_by_id or condition not in conditions:
            raise ValueError("rule-use prediction has unexpected episode/condition")
        key = (str(episode_id), str(condition))
        if key in predictions:
            raise ValueError(f"duplicate rule-use prediction: {key}")
        predictions[key] = row
    expected_keys = {
        (episode_id, condition)
        for episode_id in subset_by_id
        for condition in conditions
    }
    if set(predictions) != expected_keys:
        raise ValueError("rule-use prediction denominator changed")

    result: dict[str, RuleUseConditionScore] = {}
    for condition in conditions:
        parse_count = 0
        exact_count = 0
        skipped = 0
        errors: Counter[str] = Counter()
        for episode_id, subset in sorted(subset_by_id.items()):
            gold = _flat_next_state(subset["gold_next_state"])
            if condition == "wrong_one_field_rule":
                wrong = _flat_next_state(subset["wrong_rule_next_state"])
                if wrong == gold:
                    raise ValueError("wrong-rule diagnostic does not change next state")
            prediction = predictions[(episode_id, condition)]
            generation = prediction.get("generation")
            if (
                condition == "predicted_rule"
                and isinstance(generation, dict)
                and generation.get("skipped_reason") == "main_rule_parse_failed"
            ):
                skipped += 1
                errors["main_rule_parse_failed"] += 1
                continue
            raw_text = prediction.get("raw_text")
            if not isinstance(raw_text, str):
                errors["completion_is_not_text"] += 1
                continue
            try:
                parsed = parse_next_state_completion(raw_text)
            except NextStateParseError as exc:
                errors[str(exc)] += 1
                continue
            parse_count += 1
            exact_count += int(parsed == gold)
        result[condition] = RuleUseConditionScore(
            condition=condition,
            total=len(subset_by_id),
            parse_count=parse_count,
            exact_count=exact_count,
            skipped_main_parse_failures=skipped,
            parser_errors=dict(sorted(errors.items())),
        )
    return result


@dataclass(frozen=True, slots=True)
class RulePrediction:
    episode_id: str
    raw_text: str
    condition: str
    seed: int | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RulePrediction":
        allowed = {
            "schema_version",
            "episode_id",
            "condition",
            "seed",
            "raw_text",
            "request",
            "request_sha256",
            "completion_sha256",
            "generation",
        }
        extra = set(value) - allowed
        if extra:
            raise ValueError(f"prediction contains unsupported fields: {sorted(extra)}")
        episode_id = value.get("episode_id")
        raw_text = value.get("raw_text")
        condition = value.get("condition")
        seed = value.get("seed")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("prediction episode_id must be non-empty text")
        if not isinstance(raw_text, str):
            raise ValueError("prediction raw_text must be text")
        if not isinstance(condition, str) or not condition:
            raise ValueError("prediction condition must be non-empty text")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("prediction seed must be an integer or null")
        request = value.get("request")
        request_sha256 = value.get("request_sha256")
        if request is not None:
            if not isinstance(request, dict):
                raise ValueError("prediction request payload must be an object")
            actual_request_sha256 = sha256_bytes(
                canonical_json_text(request).encode("utf-8")
            )
            if request_sha256 != actual_request_sha256:
                raise ValueError("prediction request payload/hash mismatch")
        return cls(episode_id, raw_text, condition, seed)


ProbeEvaluator = Callable[[RuleConfig | None, Mapping[str, Any]], tuple[int, int]]


@dataclass(frozen=True, slots=True)
class EpisodeRuleScore:
    episode_id: str
    scenario_group_id: str
    gold_config_id: str
    predicted_config_id: str | None
    parse_valid: bool
    exact: bool
    switch_mapping_correct: bool
    door_response_correct: bool
    private_probe_correct: int
    private_probe_total: int
    private_probe_episode_success: bool
    parse_error: str | None


@dataclass(frozen=True, slots=True)
class RuleScore:
    condition: str
    seed: int | None
    total: int
    parse_count: int
    exact_count: int
    switch_mapping_correct: int
    door_response_correct: int
    private_probe_correct: int
    private_probe_total: int
    private_probe_episode_success_count: int
    confusion: dict[str, dict[str, int]]
    parser_errors: dict[str, int]
    per_episode: tuple[EpisodeRuleScore, ...]

    @property
    def parse_rate(self) -> float:
        return self.parse_count / self.total

    @property
    def exact_match(self) -> float:
        return self.exact_count / self.total

    @property
    def switch_mapping_accuracy(self) -> float:
        return self.switch_mapping_correct / self.total

    @property
    def door_response_accuracy(self) -> float:
        return self.door_response_correct / self.total

    @property
    def private_probe_accuracy(self) -> float:
        if not self.private_probe_total:
            return 0.0
        return self.private_probe_correct / self.private_probe_total

    @property
    def private_probe_episode_success(self) -> float:
        return self.private_probe_episode_success_count / self.total

    def to_dict(self, *, include_per_episode: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "condition": self.condition,
            "seed": self.seed,
            "denominator": self.total,
            "parse_count": self.parse_count,
            "parse_rate": self.parse_rate,
            "exact_count": self.exact_count,
            "rule_exact_match": self.exact_match,
            "switch_mapping_correct": self.switch_mapping_correct,
            "switch_mapping_accuracy": self.switch_mapping_accuracy,
            "door_response_correct": self.door_response_correct,
            "door_response_accuracy": self.door_response_accuracy,
            "private_probe_correct": self.private_probe_correct,
            "private_probe_total": self.private_probe_total,
            "private_probe_accuracy": self.private_probe_accuracy,
            "private_probe_episode_success_count": (
                self.private_probe_episode_success_count
            ),
            "private_probe_episode_success": self.private_probe_episode_success,
            "confusion": self.confusion,
            "parser_errors": self.parser_errors,
        }
        if include_per_episode:
            payload["per_episode"] = [asdict(row) for row in self.per_episode]
        return payload


def _unique_by_id(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        episode_id = row.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError(f"{label} row has invalid episode_id")
        if episode_id in result:
            raise ValueError(f"duplicate {label} episode_id: {episode_id}")
        result[episode_id] = row
    return result


def score_rule_predictions(
    *,
    prediction_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
    scorer_rows: Sequence[Mapping[str, Any]],
    expected_condition: str,
    expected_seed: int | None,
    probe_evaluator: ProbeEvaluator | None = None,
) -> RuleScore:
    """Score a complete, fixed-denominator panel.

    ``label_rows`` and ``scorer_rows`` are deliberately separate inputs.  A
    model runner has no reason to receive either one; only this host-private
    scoring function joins them after generation has finished.
    """

    prediction_by_id = _unique_by_id(prediction_rows, label="prediction")
    label_by_id = _unique_by_id(label_rows, label="label")
    scorer_by_id = _unique_by_id(scorer_rows, label="scorer")
    if set(prediction_by_id) != set(label_by_id):
        missing = sorted(set(label_by_id) - set(prediction_by_id))
        extra = sorted(set(prediction_by_id) - set(label_by_id))
        raise ValueError(f"prediction denominator mismatch: missing={missing}, extra={extra}")
    if set(scorer_by_id) != set(label_by_id):
        raise ValueError("scorer denominator does not match labels")
    if not label_by_id:
        raise ValueError("cannot score an empty panel")

    condition_values = {row.get("condition") for row in prediction_rows}
    seed_values = {row.get("seed") for row in prediction_rows}
    if condition_values != {expected_condition}:
        raise ValueError("prediction condition differs from requested condition")
    if seed_values != {expected_seed}:
        raise ValueError("prediction seed differs from requested seed")

    episodes: list[EpisodeRuleScore] = []
    parser_errors: Counter[str] = Counter()
    confusion: dict[str, dict[str, int]] = {
        gold: {predicted: 0 for predicted in ("C0", "C1", "C2", "C3", "INVALID")}
        for gold in ("C0", "C1", "C2", "C3")
    }
    for episode_id in sorted(label_by_id):
        label = label_by_id[episode_id]
        scorer = scorer_by_id[episode_id]
        target = label.get("target")
        if not isinstance(target, dict):
            raise ValueError(f"label target must be an object: {episode_id}")
        gold = rule_from_mapping(target)
        scorer_gold = scorer.get("ground_truth_rule")
        if scorer_gold is not None and (
            not isinstance(scorer_gold, dict)
            or rule_from_mapping(scorer_gold) != gold
        ):
            raise ValueError(f"label/scorer disagreement: {episode_id}")
        group_id = scorer.get("scenario_group_id")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"missing scenario_group_id: {episode_id}")

        prediction = RulePrediction.from_mapping(prediction_by_id[episode_id])
        parsed = try_parse_rule(prediction.raw_text)
        predicted = parsed.rule
        exact = predicted == gold
        mapping_correct = (
            predicted is not None
            and predicted.switch_mapping is gold.switch_mapping
        )
        response_correct = (
            predicted is not None
            and predicted.door_response is gold.door_response
        )
        predicted_id = predicted.config_id if predicted else None
        confusion[gold.config_id][predicted_id or "INVALID"] += 1
        if parsed.error is not None:
            parser_errors[parsed.error] += 1

        probe_correct = 0
        probe_total = 0
        if probe_evaluator is not None:
            probe_correct, probe_total = probe_evaluator(predicted, scorer)
            if (
                isinstance(probe_correct, bool)
                or not isinstance(probe_correct, int)
                or isinstance(probe_total, bool)
                or not isinstance(probe_total, int)
                or probe_total < 0
                or not 0 <= probe_correct <= probe_total
            ):
                raise ValueError("probe evaluator returned invalid counts")
        episodes.append(
            EpisodeRuleScore(
                episode_id=episode_id,
                scenario_group_id=group_id,
                gold_config_id=gold.config_id,
                predicted_config_id=predicted_id,
                parse_valid=parsed.valid,
                exact=exact,
                switch_mapping_correct=mapping_correct,
                door_response_correct=response_correct,
                private_probe_correct=probe_correct,
                private_probe_total=probe_total,
                private_probe_episode_success=(
                    probe_total > 0 and probe_correct == probe_total
                ),
                parse_error=parsed.error,
            )
        )

    return RuleScore(
        condition=expected_condition,
        seed=expected_seed,
        total=len(episodes),
        parse_count=sum(row.parse_valid for row in episodes),
        exact_count=sum(row.exact for row in episodes),
        switch_mapping_correct=sum(row.switch_mapping_correct for row in episodes),
        door_response_correct=sum(row.door_response_correct for row in episodes),
        private_probe_correct=sum(row.private_probe_correct for row in episodes),
        private_probe_total=sum(row.private_probe_total for row in episodes),
        private_probe_episode_success_count=sum(
            row.private_probe_episode_success for row in episodes
        ),
        confusion=confusion,
        parser_errors=dict(sorted(parser_errors.items())),
        per_episode=tuple(episodes),
    )


@dataclass(frozen=True, slots=True)
class PairedBootstrap:
    observed_difference: float
    lower: float
    upper: float
    confidence_level: float
    replicates: int
    seed: int
    groups: int

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(value)
            for value in (self.observed_difference, self.lower, self.upper)
        ):
            raise ValueError("bootstrap estimates must be finite")
        if self.lower > self.upper:
            raise ValueError("bootstrap interval bounds are reversed")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("bootstrap confidence level is invalid")
        if self.replicates <= 0 or self.groups <= 0:
            raise ValueError("bootstrap replicate/group counts must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("bootstrap seed must be an integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("quantile requires values")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    index = probability * (len(sorted_values) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return sorted_values[lower]
    fraction = index - lower
    return (
        sorted_values[lower] * (1.0 - fraction)
        + sorted_values[upper] * fraction
    )


def paired_group_bootstrap(
    *,
    baseline: Mapping[str, float | bool | int],
    candidate: Mapping[str, float | bool | int],
    episode_to_group: Mapping[str, str],
    replicates: int,
    seed: int,
    confidence_level: float,
) -> PairedBootstrap:
    """Paired percentile bootstrap with ``scenario_group`` as the only draw."""

    if set(baseline) != set(candidate) or set(baseline) != set(episode_to_group):
        raise ValueError("paired bootstrap inputs must contain identical episodes")
    if not baseline:
        raise ValueError("paired bootstrap cannot use an empty panel")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates <= 0:
        raise ValueError("replicates must be a positive integer")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")

    by_group: dict[str, list[str]] = {}
    for episode_id, group_id in episode_to_group.items():
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("scenario group IDs must be non-empty")
        by_group.setdefault(group_id, []).append(episode_id)
    group_ids = sorted(by_group)
    group_differences: list[float] = []
    for group_id in group_ids:
        episode_ids = by_group[group_id]
        differences = [
            float(candidate[episode_id]) - float(baseline[episode_id])
            for episode_id in episode_ids
        ]
        group_differences.append(sum(differences) / len(differences))
    observed = sum(group_differences) / len(group_differences)

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(replicates):
        draw = [
            group_differences[rng.randrange(len(group_differences))]
            for _ in group_differences
        ]
        draws.append(sum(draw) / len(draw))
    draws.sort()
    alpha = 1.0 - confidence_level
    return PairedBootstrap(
        observed_difference=observed,
        lower=_quantile(draws, alpha / 2.0),
        upper=_quantile(draws, 1.0 - alpha / 2.0),
        confidence_level=confidence_level,
        replicates=replicates,
        seed=seed,
        groups=len(group_ids),
    )


def paired_group_bootstrap_mean_candidate(
    *,
    baseline: Mapping[str, float | bool | int],
    candidates: Sequence[Mapping[str, float | bool | int]],
    episode_to_group: Mapping[str, str],
    replicates: int,
    seed: int,
    confidence_level: float,
) -> PairedBootstrap:
    """Bootstrap mean-over-seeds candidate correctness minus frozen correctness."""

    if not candidates:
        raise ValueError("at least one candidate seed is required")
    if any(set(candidate) != set(baseline) for candidate in candidates):
        raise ValueError("every candidate seed must use the fixed baseline denominator")
    mean_candidate = {
        episode_id: sum(float(seed_rows[episode_id]) for seed_rows in candidates)
        / len(candidates)
        for episode_id in baseline
    }
    return paired_group_bootstrap(
        baseline=baseline,
        candidate=mean_candidate,
        episode_to_group=episode_to_group,
        replicates=replicates,
        seed=seed,
        confidence_level=confidence_level,
    )


@dataclass(frozen=True, slots=True)
class CheckpointMetrics:
    path: str
    step: int
    dev_rule_exact_match: float
    dev_private_probe_accuracy: float
    dev_completion_loss: float

    def __post_init__(self) -> None:
        if not self.path or self.step <= 0:
            raise ValueError("checkpoint identity is invalid")
        if (
            not math.isfinite(self.dev_rule_exact_match)
            or not 0.0 <= self.dev_rule_exact_match <= 1.0
            or not math.isfinite(self.dev_private_probe_accuracy)
            or not 0.0 <= self.dev_private_probe_accuracy <= 1.0
            or not math.isfinite(self.dev_completion_loss)
            or self.dev_completion_loss < 0.0
        ):
            raise ValueError("checkpoint metrics must be finite and in range")


def select_checkpoint(rows: Sequence[CheckpointMetrics]) -> CheckpointMetrics:
    """Apply the protocol's frozen primary metric and tie breakers."""

    if not rows:
        raise ValueError("cannot select from an empty checkpoint set")
    if len({row.step for row in rows}) != len(rows):
        raise ValueError("checkpoint steps must be unique")
    return max(
        rows,
        key=lambda row: (
            row.dev_rule_exact_match,
            row.dev_private_probe_accuracy,
            -row.dev_completion_loss,
            -row.step,
        ),
    )


def strongest_negative_control(
    scores: Mapping[str, RuleScore],
    *,
    eligible: Sequence[str] = (
        "blank_image",
        "final_frame_only",
        "cross_episode",
    ),
) -> tuple[str, float]:
    candidates = {
        condition: score.exact_match
        for condition, score in scores.items()
        if condition in set(eligible)
    }
    if not candidates:
        raise ValueError(
            "none of blank_image/final_frame_only/cross_episode were supplied"
        )
    return max(candidates.items(), key=lambda item: (item[1], item[0]))


def classify_results(
    *,
    protocol: Mapping[str, Any],
    frozen: RuleScore,
    frozen_controls: Mapping[str, RuleScore],
    lora_scores: Sequence[RuleScore],
    lora_controls: Sequence[Mapping[str, RuleScore]],
    mean_exact_bootstrap: PairedBootstrap,
    per_seed_exact_bootstraps: Sequence[PairedBootstrap] = (),
) -> dict[str, Any]:
    """Apply only the predeclared evidence thresholds from ``protocol.json``."""

    metrics = protocol["metrics"]
    expected_total = int(metrics["fixed_final_denominator"])
    if expected_total != 128:
        raise ValueError("this classifier implements the frozen 128-episode final panel")
    expected_probe_total = expected_total * 20

    def validate_panel(
        score: RuleScore,
        *,
        expected_condition: str,
        expected_seed: int | None,
        reference: tuple[tuple[str, str, str], ...] | None,
    ) -> tuple[tuple[str, str, str], ...]:
        if score.condition != expected_condition or score.seed != expected_seed:
            raise ValueError("score condition/seed differs from its registered panel")
        if score.total != expected_total or len(score.per_episode) != expected_total:
            raise ValueError("score does not use the frozen 128-episode denominator")
        if score.private_probe_total != expected_probe_total:
            raise ValueError("score does not use exactly 20 private probes per episode")
        identity = tuple(
            (
                row.episode_id,
                row.scenario_group_id,
                row.gold_config_id,
            )
            for row in score.per_episode
        )
        if len({row[0] for row in identity}) != expected_total:
            raise ValueError("score contains duplicate final episode IDs")
        groups: dict[str, list[str]] = {}
        for _, group_id, config_id in identity:
            groups.setdefault(group_id, []).append(config_id)
        if len(groups) != 32 or any(
            sorted(configs) != ["C0", "C1", "C2", "C3"]
            for configs in groups.values()
        ):
            raise ValueError(
                "final score must contain 32 complete four-rule scenario groups"
            )
        if any(row.private_probe_total != 20 for row in score.per_episode):
            raise ValueError("each final episode must carry exactly 20 private probes")
        aggregate = {
            "parse_count": sum(row.parse_valid for row in score.per_episode),
            "exact_count": sum(row.exact for row in score.per_episode),
            "switch_mapping_correct": sum(
                row.switch_mapping_correct for row in score.per_episode
            ),
            "door_response_correct": sum(
                row.door_response_correct for row in score.per_episode
            ),
            "private_probe_correct": sum(
                row.private_probe_correct for row in score.per_episode
            ),
            "private_probe_total": sum(
                row.private_probe_total for row in score.per_episode
            ),
            "private_probe_episode_success_count": sum(
                row.private_probe_episode_success for row in score.per_episode
            ),
        }
        supplied = {
            key: getattr(score, key)
            for key in aggregate
        }
        if supplied != aggregate:
            raise ValueError("RuleScore aggregate counts differ from per-episode rows")
        expected_confusion = {
            gold: {
                predicted: 0
                for predicted in ("C0", "C1", "C2", "C3", "INVALID")
            }
            for gold in ("C0", "C1", "C2", "C3")
        }
        expected_errors: Counter[str] = Counter()
        rules = {rule.config_id: rule for rule in ALL_RULES}
        for row in score.per_episode:
            if row.gold_config_id not in expected_confusion:
                raise ValueError("per-episode gold config is invalid")
            predicted = row.predicted_config_id or "INVALID"
            if predicted not in expected_confusion[row.gold_config_id]:
                raise ValueError("per-episode predicted config is invalid")
            valid_prediction = row.predicted_config_id in rules
            if row.parse_valid != valid_prediction:
                raise ValueError("per-episode parse validity/config disagree")
            if row.parse_valid == (row.parse_error is not None):
                raise ValueError("per-episode parse validity/error disagree")
            if row.exact != (row.predicted_config_id == row.gold_config_id):
                raise ValueError("per-episode exact flag/config IDs disagree")
            if valid_prediction:
                predicted_rule = rules[str(row.predicted_config_id)]
                gold_rule = rules[row.gold_config_id]
                if row.switch_mapping_correct != (
                    predicted_rule.switch_mapping is gold_rule.switch_mapping
                ) or row.door_response_correct != (
                    predicted_rule.door_response is gold_rule.door_response
                ):
                    raise ValueError(
                        "per-episode component correctness/config IDs disagree"
                    )
            elif row.switch_mapping_correct or row.door_response_correct:
                raise ValueError("invalid prediction cannot have correct rule fields")
            if (
                not 0 <= row.private_probe_correct <= row.private_probe_total
                or row.private_probe_episode_success
                != (
                    row.private_probe_total > 0
                    and row.private_probe_correct == row.private_probe_total
                )
            ):
                raise ValueError("per-episode private probe fields disagree")
            expected_confusion[row.gold_config_id][predicted] += 1
            if row.parse_error is not None:
                expected_errors[row.parse_error] += 1
        if score.confusion != expected_confusion:
            raise ValueError("RuleScore confusion differs from per-episode rows")
        if score.parser_errors != dict(sorted(expected_errors.items())):
            raise ValueError("RuleScore parser errors differ from per-episode rows")
        if reference is not None and identity != reference:
            raise ValueError("score episode/group/order denominator differs from normal RGB")
        return identity

    frozen_identity = validate_panel(
        frozen,
        expected_condition="normal_rgb",
        expected_seed=None,
        reference=None,
    )
    causal_controls = protocol["controls"][
        "causal_negative_controls_for_signal_gate"
    ]
    required_auxiliary_conditions = set(protocol["controls"]["conditions"]) - {
        "normal_rgb"
    }
    if set(frozen_controls) != required_auxiliary_conditions:
        raise ValueError(
            "frozen result classification requires every registered auxiliary "
            "condition exactly once"
        )
    if frozen.seed is not None or any(
        control.seed is not None for control in frozen_controls.values()
    ):
        raise ValueError("frozen and frozen-control scores must use seed=null")
    frozen_rule = metrics["frozen_signal"]
    for name, control in frozen_controls.items():
        validate_panel(
            control,
            expected_condition=name,
            expected_seed=None,
            reference=frozen_identity,
        )
    frozen_negative_name, frozen_negative = strongest_negative_control(
        frozen_controls,
        eligible=causal_controls,
    )
    frozen_signal = (
        frozen.exact_match >= float(frozen_rule["minimum_exact_match"])
        and frozen.exact_match - frozen_negative
        >= float(
            frozen_rule["minimum_margin_over_strongest_causal_negative_control"]
        )
    )
    ceiling_effect = frozen.exact_match >= float(
        metrics["ceiling_effect_threshold"]
    )

    if len(lora_scores) != len(lora_controls):
        raise ValueError("LoRA scores and controls must align by seed")
    if per_seed_exact_bootstraps and len(per_seed_exact_bootstraps) != len(
        lora_scores
    ):
        raise ValueError("optional per-seed bootstraps must align by seed")
    if not lora_scores:
        raise ValueError("three LoRA seed results are required")
    expected_seeds = tuple(int(seed) for seed in protocol["lora"]["seeds"])
    if len(expected_seeds) != len(set(expected_seeds)):
        raise ValueError("protocol LoRA seeds must be unique")
    observed_seeds = tuple(score.seed for score in lora_scores)
    if observed_seeds != expected_seeds:
        raise ValueError(
            "LoRA score order/seeds differ from the frozen protocol: "
            f"expected={expected_seeds}, observed={observed_seeds}"
        )
    for score, controls in zip(lora_scores, lora_controls, strict=True):
        validate_panel(
            score,
            expected_condition="normal_rgb",
            expected_seed=score.seed,
            reference=frozen_identity,
        )
        if any(control.seed != score.seed for control in controls.values()):
            raise ValueError("LoRA control scores are not aligned to their seed")
        missing_controls = set(causal_controls) - set(controls)
        if missing_controls:
            raise ValueError(
                f"LoRA seed {score.seed} misses controls: {sorted(missing_controls)}"
            )
        if set(controls) != required_auxiliary_conditions:
            raise ValueError(
                f"LoRA seed {score.seed} does not contain every registered "
                "auxiliary condition exactly once"
            )
        for name, control in controls.items():
            validate_panel(
                control,
                expected_condition=name,
                expected_seed=score.seed,
                reference=frozen_identity,
            )
    statistics = protocol["statistics"]
    expected_bootstrap = {
        "groups": 32,
        "replicates": int(statistics["bootstrap_replicates"]),
        "seed": int(statistics["bootstrap_seed"]),
        "confidence_level": float(statistics["confidence_level"]),
    }
    actual_bootstrap = {
        "groups": mean_exact_bootstrap.groups,
        "replicates": mean_exact_bootstrap.replicates,
        "seed": mean_exact_bootstrap.seed,
        "confidence_level": mean_exact_bootstrap.confidence_level,
    }
    if actual_bootstrap != expected_bootstrap:
        raise ValueError(
            "mean-over-seeds bootstrap differs from the frozen statistical contract"
        )
    baseline_exact = {
        row.episode_id: row.exact for row in frozen.per_episode
    }
    candidate_exact = [
        {row.episode_id: row.exact for row in score.per_episode}
        for score in lora_scores
    ]
    episode_to_group = {
        row.episode_id: row.scenario_group_id for row in frozen.per_episode
    }
    recomputed_mean_bootstrap = paired_group_bootstrap_mean_candidate(
        baseline=baseline_exact,
        candidates=candidate_exact,
        episode_to_group=episode_to_group,
        replicates=expected_bootstrap["replicates"],
        seed=expected_bootstrap["seed"],
        confidence_level=expected_bootstrap["confidence_level"],
    )
    if recomputed_mean_bootstrap != mean_exact_bootstrap:
        raise ValueError(
            "supplied mean-over-seeds bootstrap differs from deterministic recomputation"
        )
    if per_seed_exact_bootstraps:
        for score, supplied in zip(
            lora_scores,
            per_seed_exact_bootstraps,
            strict=True,
        ):
            recomputed = paired_group_bootstrap(
                baseline=baseline_exact,
                candidate={
                    row.episode_id: row.exact for row in score.per_episode
                },
                episode_to_group=episode_to_group,
                replicates=expected_bootstrap["replicates"],
                seed=expected_bootstrap["seed"],
                confidence_level=expected_bootstrap["confidence_level"],
            )
            if supplied != recomputed:
                raise ValueError(
                    f"seed {score.seed} diagnostic bootstrap differs from recomputation"
                )
    gains = [score.exact_match - frozen.exact_match for score in lora_scores]
    probe_gains = [
        score.private_probe_accuracy - frozen.private_probe_accuracy
        for score in lora_scores
    ]
    mean_lora_exact = sum(score.exact_match for score in lora_scores) / len(
        lora_scores
    )
    mean_control_scores = {
        condition: sum(
            controls[condition].exact_match for controls in lora_controls
        )
        / len(lora_controls)
        for condition in causal_controls
    }
    strongest_mean_control_name, strongest_mean_control = max(
        mean_control_scores.items(),
        key=lambda item: (item[1], item[0]),
    )
    mean_control_margin = mean_lora_exact - strongest_mean_control

    lora_rule = metrics["lora_gain"]
    lora_signal = (
        sum(gain > 0.0 for gain in gains)
        >= int(lora_rule["minimum_seeds_improving"])
        and sum(gains) / len(gains)
        >= float(lora_rule["minimum_mean_exact_gain"])
        and mean_exact_bootstrap.lower
        > float(lora_rule["paired_bootstrap_lower_bound_must_exceed"])
        and mean_control_margin
        >= float(
            lora_rule[
                "minimum_margin_over_strongest_causal_negative_control"
            ]
        )
        and sum(probe_gains) / len(probe_gains)
        >= float(lora_rule["minimum_private_probe_episode_gain"])
    )
    return {
        "frozen_signal": frozen_signal,
        "ceiling_effect": ceiling_effect,
        "lora_signal": lora_signal,
        "frozen": {
            "exact_match": frozen.exact_match,
            "strongest_negative_control": frozen_negative_name,
            "strongest_negative_control_exact_match": frozen_negative,
            "margin": frozen.exact_match - frozen_negative,
        },
        "lora": {
            "exact_gains_by_seed": gains,
            "mean_exact_gain": sum(gains) / len(gains),
            "private_probe_fraction_gains_by_seed": probe_gains,
            "mean_private_probe_fraction_gain": sum(probe_gains) / len(probe_gains),
            "mean_causal_control_scores": mean_control_scores,
            "strongest_mean_causal_control": strongest_mean_control_name,
            "strongest_mean_causal_control_exact_match": strongest_mean_control,
            "mean_control_margin": mean_control_margin,
            "mean_seed_paired_bootstrap": mean_exact_bootstrap.to_dict(),
            "diagnostic_per_seed_paired_bootstraps": [
                row.to_dict() for row in per_seed_exact_bootstraps
            ],
        },
        "claim_boundary": protocol["claim_boundary"],
    }
