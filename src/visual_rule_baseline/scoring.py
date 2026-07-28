"""Strict, fixed-denominator scoring for dynamic visual rule induction.

The public functions in this module consume already-loaded JSONL rows.  Model
outputs are never repaired: an output is valid only when it is exactly one JSON
object with the two registered rule fields.  Missing or invalid model outputs
stay in the label-defined denominator and receive zero credit.

The primary statistical comparison is paired on the same episodes and
clustered by ``root_family_id``.  The three registered LoRA runs are averaged
inside each episode before scenario-family aggregation; seeds, rules, controls,
frames, and probes are therefore never treated as independent test samples.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence


RULE_FIELDS = ("switch_mapping", "door_response")
SWITCH_MAPPINGS = ("same_color", "cross_color")
DOOR_RESPONSES = ("open_only", "toggle")
CONFIG_IDS = ("C0", "C1", "C2", "C3")
INVALID_CONFIG_ID = "INVALID"
DEFAULT_BOOTSTRAP_ITERATIONS = 10_000
DEFAULT_CONFIDENCE_LEVEL = 0.95

RULE_CONFIGS: dict[str, dict[str, str]] = {
    "C0": {
        "switch_mapping": "same_color",
        "door_response": "open_only",
    },
    "C1": {
        "switch_mapping": "same_color",
        "door_response": "toggle",
    },
    "C2": {
        "switch_mapping": "cross_color",
        "door_response": "open_only",
    },
    "C3": {
        "switch_mapping": "cross_color",
        "door_response": "toggle",
    },
}
_RULE_TO_CONFIG = {
    (rule["switch_mapping"], rule["door_response"]): config_id
    for config_id, rule in RULE_CONFIGS.items()
}


class ScoringError(ValueError):
    """A dataset, pairing, or scoring contract was violated."""


class PredictionParseError(ValueError):
    """A model completion is not one canonical two-field rule object."""


@dataclass(frozen=True, slots=True)
class ParsedRule:
    valid: bool
    rule: dict[str, str] | None
    config_id: str | None
    error: str | None


@dataclass(frozen=True, slots=True)
class FunctionalEvaluation:
    """Private executor result for one episode.

    ``correct`` and ``total`` count private probes.  ``exact`` is intentionally
    episode-level: it is true only when every registered probe is correct.
    """

    correct: int
    total: int
    exact: bool

    def __post_init__(self) -> None:
        if (
            isinstance(self.correct, bool)
            or not isinstance(self.correct, int)
            or isinstance(self.total, bool)
            or not isinstance(self.total, int)
            or self.total <= 0
            or not 0 <= self.correct <= self.total
        ):
            raise ScoringError("private executor returned invalid probe counts")
        if self.exact != (self.correct == self.total):
            raise ScoringError(
                "functional exact must mean all private probes are correct"
            )


# A server implementation may execute any private probe representation it
# chooses.  The callback receives the parsed rule and the complete scorer-only
# row, and returns either a FunctionalEvaluation, (correct, total), a matching
# mapping, or an episode-level boolean.
PrivateEvaluator = Callable[
    [Mapping[str, str], Mapping[str, Any]],
    FunctionalEvaluation | tuple[int, int] | Mapping[str, Any] | bool,
]


@dataclass(frozen=True, slots=True)
class EpisodeRuleScore:
    episode_id: str
    scenario_group_id: str
    root_family_id: str
    gold_config_id: str
    predicted_config_id: str | None
    parse_valid: bool
    exact: bool
    switch_mapping_correct: bool
    door_response_correct: bool
    parse_error: str | None
    donor_config_id: str | None = None
    donor_agreement: bool | None = None
    private_probe_correct: int | None = None
    private_probe_total: int | None = None
    private_functional_exact: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RulePanelScore:
    """Fixed-denominator metrics for one prediction set."""

    denominator: int
    condition: Any | None
    seed: Any | None
    parse_count: int
    exact_count: int
    switch_mapping_correct: int
    door_response_correct: int
    confusion_matrix: dict[str, dict[str, int]]
    field_confusion: dict[str, dict[str, dict[str, int]]]
    prediction_distribution: dict[str, int]
    parser_errors: dict[str, int]
    per_episode: tuple[EpisodeRuleScore, ...]
    donor_agreement_count: int | None = None
    private_probe_correct: int | None = None
    private_probe_total: int | None = None
    private_functional_exact_count: int | None = None

    @property
    def parse_rate(self) -> float:
        return self.parse_count / self.denominator

    @property
    def rule_exact(self) -> float:
        return self.exact_count / self.denominator

    @property
    def switch_mapping_accuracy(self) -> float:
        return self.switch_mapping_correct / self.denominator

    @property
    def door_response_accuracy(self) -> float:
        return self.door_response_correct / self.denominator

    @property
    def donor_agreement(self) -> float | None:
        if self.donor_agreement_count is None:
            return None
        return self.donor_agreement_count / self.denominator

    @property
    def private_probe_accuracy(self) -> float | None:
        if self.private_probe_total is None:
            return None
        return self.private_probe_correct / self.private_probe_total

    @property
    def private_functional_exact(self) -> float | None:
        if self.private_functional_exact_count is None:
            return None
        return self.private_functional_exact_count / self.denominator

    def to_dict(self, *, include_per_episode: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "denominator": self.denominator,
            "condition": self.condition,
            "seed": self.seed,
            "parse_count": self.parse_count,
            "parse_rate": self.parse_rate,
            "rule_exact_count": self.exact_count,
            "rule_exact": self.rule_exact,
            "switch_mapping_correct": self.switch_mapping_correct,
            "switch_mapping_accuracy": self.switch_mapping_accuracy,
            "door_response_correct": self.door_response_correct,
            "door_response_accuracy": self.door_response_accuracy,
            "confusion_matrix": self.confusion_matrix,
            "field_confusion": self.field_confusion,
            "prediction_distribution": self.prediction_distribution,
            "parser_errors": self.parser_errors,
        }
        if self.donor_agreement_count is not None:
            payload["cross_episode"] = {
                "recipient_ground_truth_exact_count": self.exact_count,
                "recipient_ground_truth_accuracy": self.rule_exact,
                "donor_ground_truth_agreement_count": self.donor_agreement_count,
                "donor_ground_truth_agreement": self.donor_agreement,
            }
        if self.private_probe_total is not None:
            payload["private_executor"] = {
                "probe_correct": self.private_probe_correct,
                "probe_total": self.private_probe_total,
                "probe_accuracy": self.private_probe_accuracy,
                "functional_exact_count": self.private_functional_exact_count,
                "functional_exact": self.private_functional_exact,
                "episode_denominator": self.denominator,
            }
        if include_per_episode:
            payload["per_episode"] = [row.to_dict() for row in self.per_episode]
        return payload


@dataclass(frozen=True, slots=True)
class PairedBootstrapResult:
    observed_delta: float
    lower: float
    upper: float
    confidence_level: float
    iterations: int
    seed: int
    cluster_key: str
    clusters: int
    denominator: int

    def __post_init__(self) -> None:
        for value in (self.observed_delta, self.lower, self.upper):
            if not math.isfinite(value):
                raise ScoringError("bootstrap estimates must be finite")
        if self.lower > self.upper:
            raise ScoringError("bootstrap interval bounds are reversed")
        if not 0.0 < self.confidence_level < 1.0:
            raise ScoringError("confidence_level must be in (0, 1)")
        if self.iterations <= 0 or self.clusters <= 0 or self.denominator <= 0:
            raise ScoringError("bootstrap counts must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strict_json_value(raw_text: str, *, error_type: type[ValueError]) -> Any:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise error_type("empty_or_non_text")

    def object_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise error_type("duplicate_json_key")
            result[key] = value
        return result

    def reject_constant(_value: str) -> None:
        raise error_type("non_finite_json_constant")

    try:
        return json.loads(
            raw_text.strip(),
            object_pairs_hook=object_hook,
            parse_constant=reject_constant,
        )
    except error_type:
        raise
    except (json.JSONDecodeError, TypeError) as exc:
        raise error_type("not_exactly_one_json_value") from exc


def validate_rule(
    value: Mapping[str, Any],
    *,
    error_type: type[ValueError] = ScoringError,
) -> dict[str, str]:
    """Validate and canonicalize a trusted or predicted rule mapping."""

    if not isinstance(value, Mapping):
        raise error_type("not_json_object")
    if set(value) != set(RULE_FIELDS):
        raise error_type("fields_differ")
    switch_mapping = value["switch_mapping"]
    door_response = value["door_response"]
    if switch_mapping not in SWITCH_MAPPINGS:
        raise error_type("switch_mapping_invalid")
    if door_response not in DOOR_RESPONSES:
        raise error_type("door_response_invalid")
    return {
        "switch_mapping": str(switch_mapping),
        "door_response": str(door_response),
    }


def rule_config_id(rule: Mapping[str, Any]) -> str:
    canonical = validate_rule(rule)
    return _RULE_TO_CONFIG[
        (canonical["switch_mapping"], canonical["door_response"])
    ]


def parse_rule_completion(raw_text: str) -> dict[str, str]:
    """Parse exactly one two-field JSON object, without fences or repair."""

    value = _strict_json_value(raw_text, error_type=PredictionParseError)
    return validate_rule(value, error_type=PredictionParseError)


def try_parse_rule(raw_text: Any) -> ParsedRule:
    if not isinstance(raw_text, str):
        return ParsedRule(False, None, None, "empty_or_non_text")
    try:
        rule = parse_rule_completion(raw_text)
    except PredictionParseError as exc:
        return ParsedRule(False, None, None, str(exc))
    return ParsedRule(True, rule, rule_config_id(rule), None)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read strict object-only JSONL, rejecting blank lines and duplicate keys."""

    result: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = _strict_json_value(line, error_type=ScoringError)
            except ScoringError as exc:
                raise ScoringError(
                    f"invalid JSONL row at line {line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ScoringError(
                    f"JSONL row at line {line_number} is not an object"
                )
            result.append(value)
    return result


def _require_identifier(row: Mapping[str, Any], key: str, *, label: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ScoringError(f"{label} has invalid {key}")
    return value


def _index_unique_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    key: str = "episode_id",
) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ScoringError(f"{label} row is not an object")
        identifier = _require_identifier(row, key, label=label)
        if identifier in result:
            raise ScoringError(f"duplicate {label} {key}: {identifier}")
        result[identifier] = row
    return result


def _index_labels(
    label_rows: Sequence[Mapping[str, Any]],
    *,
    expected_denominator: int | None,
    require_complete_groups: bool,
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[str, dict[str, str]],
    dict[str, str],
    dict[str, str],
]:
    labels = _index_unique_rows(label_rows, label="label")
    if not labels:
        raise ScoringError("cannot score an empty label panel")
    if expected_denominator is not None:
        if (
            isinstance(expected_denominator, bool)
            or not isinstance(expected_denominator, int)
            or expected_denominator <= 0
        ):
            raise ScoringError("expected_denominator must be a positive integer")
        if len(labels) != expected_denominator:
            raise ScoringError(
                "label panel differs from the registered fixed denominator"
            )

    targets: dict[str, dict[str, str]] = {}
    scenario_groups: dict[str, str] = {}
    root_families: dict[str, str] = {}
    group_members: dict[str, list[str]] = {}
    group_roots: dict[str, set[str]] = {}
    for episode_id, row in labels.items():
        target = row.get("target")
        if not isinstance(target, Mapping):
            raise ScoringError(f"label target is invalid: {episode_id}")
        canonical = validate_rule(target)
        target_config = rule_config_id(canonical)
        declared_values = [
            row[key]
            for key in ("config_id", "rule_config_id")
            if key in row and row[key] is not None
        ]
        if any(value != target_config for value in declared_values):
            raise ScoringError(f"label config_id disagrees with target: {episode_id}")
        scenario_group_id = _require_identifier(
            row,
            "scenario_group_id",
            label="label",
        )
        root_family_id = _require_identifier(
            row,
            "root_family_id",
            label="label",
        )
        targets[episode_id] = canonical
        scenario_groups[episode_id] = scenario_group_id
        root_families[episode_id] = root_family_id
        group_members.setdefault(scenario_group_id, []).append(target_config)
        group_roots.setdefault(scenario_group_id, set()).add(root_family_id)

    if any(len(roots) != 1 for roots in group_roots.values()):
        raise ScoringError("one scenario_group_id spans multiple root_family_id values")
    if require_complete_groups:
        expected = set(CONFIG_IDS)
        for group_id, configs in group_members.items():
            if len(configs) != 4 or set(configs) != expected:
                raise ScoringError(
                    f"scenario group {group_id!r} is not exactly C0-C3"
                )
    return labels, targets, scenario_groups, root_families


def _optional_set_metadata(
    rows: Sequence[Mapping[str, Any]],
    key: str,
) -> Any | None:
    present = [row[key] for row in rows if key in row and row[key] is not None]
    if not present:
        return None
    first = present[0]
    if any(value != first for value in present[1:]):
        raise ScoringError(f"one prediction set contains multiple {key} values")
    return first


def _extract_donor_targets(
    donor_label_rows: Sequence[Mapping[str, Any]],
    *,
    expected_episode_ids: set[str],
) -> dict[str, dict[str, str]]:
    by_recipient: dict[str, Mapping[str, Any]] = {}
    for row in donor_label_rows:
        if not isinstance(row, Mapping):
            raise ScoringError("donor label row is not an object")
        recipient_id = row.get("recipient_episode_id", row.get("episode_id"))
        if not isinstance(recipient_id, str) or not recipient_id:
            raise ScoringError("donor label has invalid recipient episode id")
        if recipient_id in by_recipient:
            raise ScoringError(f"duplicate donor label: {recipient_id}")
        by_recipient[recipient_id] = row
    if set(by_recipient) != expected_episode_ids:
        raise ScoringError("donor labels differ from the fixed recipient denominator")

    result: dict[str, dict[str, str]] = {}
    for episode_id, row in by_recipient.items():
        target = row.get("donor_target", row.get("target"))
        if not isinstance(target, Mapping):
            raise ScoringError(f"donor target is invalid: {episode_id}")
        result[episode_id] = validate_rule(target)
    return result


def _private_probe_total(private_row: Mapping[str, Any]) -> int | None:
    declared = private_row.get("private_probe_count")
    probes = private_row.get("private_probes")
    inferred: int | None = None
    if probes is not None:
        if (
            not isinstance(probes, Sequence)
            or isinstance(probes, (str, bytes, bytearray))
            or not probes
        ):
            raise ScoringError("private_probes must be a non-empty sequence")
        inferred = len(probes)
    if declared is not None:
        if (
            isinstance(declared, bool)
            or not isinstance(declared, int)
            or declared <= 0
        ):
            raise ScoringError("private_probe_count must be a positive integer")
        if inferred is not None and inferred != declared:
            raise ScoringError(
                "private_probe_count disagrees with private_probes length"
            )
        inferred = declared
    return inferred


def _normalize_functional_result(
    value: FunctionalEvaluation | tuple[int, int] | Mapping[str, Any] | bool,
    *,
    expected_total: int | None,
) -> FunctionalEvaluation:
    if isinstance(value, FunctionalEvaluation):
        result = value
    elif isinstance(value, bool):
        total = expected_total if expected_total is not None else 1
        result = FunctionalEvaluation(
            correct=total if value else 0,
            total=total,
            exact=value,
        )
    elif isinstance(value, tuple) and len(value) == 2:
        correct, total = value
        result = FunctionalEvaluation(
            correct=correct,
            total=total,
            exact=(correct == total and total > 0),
        )
    elif isinstance(value, Mapping):
        correct = value.get("correct")
        total = value.get("total")
        exact = value.get("exact", correct == total)
        if not isinstance(exact, bool):
            raise ScoringError("private executor exact flag is not boolean")
        result = FunctionalEvaluation(
            correct=correct,
            total=total,
            exact=exact,
        )
    else:
        raise ScoringError("private executor returned an unsupported result")
    if expected_total is not None and result.total != expected_total:
        raise ScoringError(
            "private executor changed the registered probe denominator"
        )
    return result


def score_rule_panel(
    *,
    prediction_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
    expected_denominator: int | None = None,
    require_complete_groups: bool = True,
    donor_label_rows: Sequence[Mapping[str, Any]] | None = None,
    private_rows: Sequence[Mapping[str, Any]] | None = None,
    private_evaluator: PrivateEvaluator | None = None,
) -> RulePanelScore:
    """Score one bare or one-seed LoRA prediction set.

    Labels define the denominator.  Prediction rows may be missing; every
    missing row is retained as ``INVALID`` and receives zero credit.  Extra or
    duplicate prediction IDs are protocol errors because they cannot belong to
    the registered panel.

    ``condition`` and ``seed`` are optional prediction metadata.  When present,
    each must be constant within this one prediction set.
    """

    labels, targets, scenario_groups, root_families = _index_labels(
        label_rows,
        expected_denominator=expected_denominator,
        require_complete_groups=require_complete_groups,
    )
    predictions = _index_unique_rows(prediction_rows, label="prediction")
    extras = set(predictions) - set(labels)
    if extras:
        raise ScoringError(
            f"prediction set contains unregistered episode IDs: {sorted(extras)[:3]}"
        )
    for episode_id, prediction in predictions.items():
        expected_input_sha = labels[episode_id].get("input_sha256")
        if expected_input_sha is not None:
            if (
                not isinstance(expected_input_sha, str)
                or prediction.get("input_sha256") != expected_input_sha
            ):
                raise ScoringError(
                    f"prediction input fingerprint differs from label: {episode_id}"
                )
        expected_condition = labels[episode_id].get("condition")
        if (
            expected_condition is not None
            and prediction.get("input_condition") != expected_condition
        ):
            raise ScoringError(
                f"prediction input condition differs from label: {episode_id}"
            )

    condition = _optional_set_metadata(prediction_rows, "condition")
    condition_id = _optional_set_metadata(prediction_rows, "condition_id")
    if (
        condition is not None
        and condition_id is not None
        and condition != condition_id
    ):
        raise ScoringError(
            "prediction condition and condition_id metadata disagree"
        )
    if condition is None:
        condition = condition_id
    seed = _optional_set_metadata(prediction_rows, "seed")

    donor_targets: dict[str, dict[str, str]] | None = None
    if donor_label_rows is None:
        has_inline_donor = [
            isinstance(row.get("donor_target"), Mapping)
            for row in labels.values()
        ]
        if any(has_inline_donor) and not all(has_inline_donor):
            raise ScoringError("only part of the panel has donor targets")
        if all(has_inline_donor):
            donor_label_rows = list(labels.values())
    if donor_label_rows is not None:
        donor_targets = _extract_donor_targets(
            donor_label_rows,
            expected_episode_ids=set(labels),
        )
        for episode_id, donor in donor_targets.items():
            if donor == targets[episode_id]:
                raise ScoringError(
                    f"cross-episode donor rule equals recipient rule: {episode_id}"
                )

    if (private_rows is None) != (private_evaluator is None):
        raise ScoringError(
            "private_rows and private_evaluator must be supplied together"
        )
    private_by_id: dict[str, Mapping[str, Any]] | None = None
    if private_rows is not None:
        private_by_id = _index_unique_rows(private_rows, label="private scorer")
        if set(private_by_id) != set(labels):
            raise ScoringError(
                "private scorer rows differ from the fixed label denominator"
            )
        for episode_id, private_row in private_by_id.items():
            if private_row.get("target") != targets[episode_id]:
                raise ScoringError(
                    f"private scorer target differs from label: {episode_id}"
                )

    confusion = {
        gold: {
            predicted: 0
            for predicted in (*CONFIG_IDS, INVALID_CONFIG_ID)
        }
        for gold in CONFIG_IDS
    }
    field_values = {
        "switch_mapping": SWITCH_MAPPINGS,
        "door_response": DOOR_RESPONSES,
    }
    field_confusion = {
        field: {
            gold: {
                predicted: 0
                for predicted in (*values, INVALID_CONFIG_ID)
            }
            for gold in values
        }
        for field, values in field_values.items()
    }
    distribution = Counter(
        {config_id: 0 for config_id in (*CONFIG_IDS, INVALID_CONFIG_ID)}
    )
    parser_errors: Counter[str] = Counter()
    episodes: list[EpisodeRuleScore] = []

    for episode_id in sorted(labels):
        target = targets[episode_id]
        gold_config_id = rule_config_id(target)
        prediction = predictions.get(episode_id)
        if prediction is None:
            parsed = ParsedRule(False, None, None, "missing_prediction")
        else:
            parsed = try_parse_rule(
                prediction.get("answer_text", prediction.get("raw_text"))
            )

        predicted = parsed.rule
        predicted_config_id = parsed.config_id
        exact = predicted == target
        switch_correct = (
            predicted is not None
            and predicted["switch_mapping"] == target["switch_mapping"]
        )
        response_correct = (
            predicted is not None
            and predicted["door_response"] == target["door_response"]
        )
        predicted_bucket = predicted_config_id or INVALID_CONFIG_ID
        confusion[gold_config_id][predicted_bucket] += 1
        distribution[predicted_bucket] += 1
        for field in RULE_FIELDS:
            predicted_value = (
                predicted[field] if predicted is not None else INVALID_CONFIG_ID
            )
            field_confusion[field][target[field]][predicted_value] += 1
        if parsed.error is not None:
            parser_errors[parsed.error] += 1

        donor_config_id: str | None = None
        donor_agreement: bool | None = None
        if donor_targets is not None:
            donor = donor_targets[episode_id]
            donor_config_id = rule_config_id(donor)
            donor_agreement = predicted == donor

        probe_correct: int | None = None
        probe_total: int | None = None
        functional_exact: bool | None = None
        if private_by_id is not None and private_evaluator is not None:
            private_row = private_by_id[episode_id]
            expected_total = _private_probe_total(private_row)
            if expected_total is None:
                raise ScoringError(
                    "private scorer row must declare private_probe_count or "
                    "a non-empty private_probes sequence"
                )
            if predicted is None:
                probe_total = expected_total
                probe_correct = 0
                functional_exact = False
            else:
                result = _normalize_functional_result(
                    private_evaluator(predicted, private_row),
                    expected_total=expected_total,
                )
                probe_correct = result.correct
                probe_total = result.total
                functional_exact = result.exact

        episodes.append(
            EpisodeRuleScore(
                episode_id=episode_id,
                scenario_group_id=scenario_groups[episode_id],
                root_family_id=root_families[episode_id],
                gold_config_id=gold_config_id,
                predicted_config_id=predicted_config_id,
                parse_valid=parsed.valid,
                exact=exact,
                switch_mapping_correct=switch_correct,
                door_response_correct=response_correct,
                parse_error=parsed.error,
                donor_config_id=donor_config_id,
                donor_agreement=donor_agreement,
                private_probe_correct=probe_correct,
                private_probe_total=probe_total,
                private_functional_exact=functional_exact,
            )
        )

    donor_count = (
        sum(row.donor_agreement is True for row in episodes)
        if donor_targets is not None
        else None
    )
    private_probe_correct = (
        sum(int(row.private_probe_correct or 0) for row in episodes)
        if private_by_id is not None
        else None
    )
    private_probe_total = (
        sum(int(row.private_probe_total or 0) for row in episodes)
        if private_by_id is not None
        else None
    )
    private_exact_count = (
        sum(row.private_functional_exact is True for row in episodes)
        if private_by_id is not None
        else None
    )
    return RulePanelScore(
        denominator=len(labels),
        condition=condition,
        seed=seed,
        parse_count=sum(row.parse_valid for row in episodes),
        exact_count=sum(row.exact for row in episodes),
        switch_mapping_correct=sum(
            row.switch_mapping_correct for row in episodes
        ),
        door_response_correct=sum(
            row.door_response_correct for row in episodes
        ),
        confusion_matrix=confusion,
        field_confusion=field_confusion,
        prediction_distribution={
            key: distribution[key]
            for key in (*CONFIG_IDS, INVALID_CONFIG_ID)
        },
        parser_errors=dict(sorted(parser_errors.items())),
        per_episode=tuple(episodes),
        donor_agreement_count=donor_count,
        private_probe_correct=private_probe_correct,
        private_probe_total=private_probe_total,
        private_functional_exact_count=private_exact_count,
    )


def score_cross_episode_panel(
    *,
    prediction_rows: Sequence[Mapping[str, Any]],
    recipient_label_rows: Sequence[Mapping[str, Any]],
    donor_label_rows: Sequence[Mapping[str, Any]],
    expected_denominator: int | None = None,
    require_complete_groups: bool = True,
) -> RulePanelScore:
    """Score recipient accuracy and donor-rule following on one fixed panel."""

    return score_rule_panel(
        prediction_rows=prediction_rows,
        label_rows=recipient_label_rows,
        donor_label_rows=donor_label_rows,
        expected_denominator=expected_denominator,
        require_complete_groups=require_complete_groups,
    )


def _episode_values(
    score: RulePanelScore,
    *,
    metric: str,
) -> dict[str, float]:
    if metric == "rule_exact":
        return {row.episode_id: float(row.exact) for row in score.per_episode}
    if metric == "private_functional_exact":
        if score.private_functional_exact_count is None:
            raise ScoringError("private functional equivalence was not evaluated")
        return {
            row.episode_id: float(row.private_functional_exact is True)
            for row in score.per_episode
        }
    if metric == "donor_agreement":
        if score.donor_agreement_count is None:
            raise ScoringError("cross-episode donor agreement was not evaluated")
        return {
            row.episode_id: float(row.donor_agreement is True)
            for row in score.per_episode
        }
    raise ScoringError(f"unsupported episode metric: {metric}")


def _quantile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ScoringError("quantile requires at least one value")
    if not 0.0 <= probability <= 1.0:
        raise ScoringError("quantile probability must be in [0, 1]")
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


def _cluster_differences(
    *,
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    episode_to_cluster: Mapping[str, str],
) -> dict[str, float]:
    if set(baseline) != set(candidate) or set(baseline) != set(episode_to_cluster):
        raise ScoringError(
            "paired inputs must contain the identical fixed episode denominator"
        )
    if not baseline:
        raise ScoringError("paired comparison cannot use an empty panel")
    members: dict[str, list[str]] = {}
    for episode_id, cluster_id in episode_to_cluster.items():
        if not isinstance(cluster_id, str) or not cluster_id:
            raise ScoringError("cluster IDs must be non-empty strings")
        members.setdefault(cluster_id, []).append(episode_id)
    result: dict[str, float] = {}
    for cluster_id, episode_ids in members.items():
        differences: list[float] = []
        for episode_id in episode_ids:
            base_value = baseline[episode_id]
            candidate_value = candidate[episode_id]
            for label, value in (
                ("baseline", base_value),
                ("candidate", candidate_value),
            ):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or not 0.0 <= float(value) <= 1.0
                ):
                    raise ScoringError(
                        f"{label} episode metric must be finite and in [0, 1]"
                    )
            differences.append(float(candidate_value) - float(base_value))
        result[cluster_id] = sum(differences) / len(differences)
    return result


def paired_cluster_bootstrap(
    *,
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    episode_to_cluster: Mapping[str, str],
    seed: int,
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    cluster_key: str = "root_family_id",
) -> PairedBootstrapResult:
    """Paired percentile bootstrap over maximal independent scenario families."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ScoringError("bootstrap seed must be an integer")
    if (
        isinstance(iterations, bool)
        or not isinstance(iterations, int)
        or iterations <= 0
    ):
        raise ScoringError("bootstrap iterations must be a positive integer")
    if not 0.0 < confidence_level < 1.0:
        raise ScoringError("confidence_level must be in (0, 1)")
    if not isinstance(cluster_key, str) or not cluster_key:
        raise ScoringError("cluster_key must be a non-empty string")

    differences = _cluster_differences(
        baseline=baseline,
        candidate=candidate,
        episode_to_cluster=episode_to_cluster,
    )
    cluster_ids = sorted(differences)
    values = [differences[cluster_id] for cluster_id in cluster_ids]
    observed = sum(values) / len(values)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(iterations):
        draw_total = 0.0
        for _cluster in cluster_ids:
            draw_total += values[rng.randrange(len(values))]
        draws.append(draw_total / len(values))
    draws.sort()
    alpha = 1.0 - confidence_level
    return PairedBootstrapResult(
        observed_delta=observed,
        lower=_quantile(draws, alpha / 2.0),
        upper=_quantile(draws, 1.0 - alpha / 2.0),
        confidence_level=confidence_level,
        iterations=iterations,
        seed=seed,
        cluster_key=cluster_key,
        clusters=len(cluster_ids),
        denominator=len(baseline),
    )


def _cluster_macro_mean(
    values: Mapping[str, float],
    episode_to_cluster: Mapping[str, str],
) -> float:
    zeros = {episode_id: 0.0 for episode_id in values}
    cluster_values = _cluster_differences(
        baseline=zeros,
        candidate=values,
        episode_to_cluster=episode_to_cluster,
    )
    return sum(cluster_values.values()) / len(cluster_values)


def _validate_seed_metadata(
    score: RulePanelScore,
    registered_seed: Any,
) -> None:
    if score.seed is not None and str(score.seed) != str(registered_seed):
        raise ScoringError(
            "prediction seed metadata disagrees with its registered LoRA panel"
        )


def score_primary_contrast(
    *,
    bare_rows: Sequence[Mapping[str, Any]],
    lora_rows_by_seed: Mapping[Any, Sequence[Mapping[str, Any]]],
    label_rows: Sequence[Mapping[str, Any]],
    bootstrap_seed: int,
    iterations: int = DEFAULT_BOOTSTRAP_ITERATIONS,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    expected_denominator: int | None = None,
    private_rows: Sequence[Mapping[str, Any]] | None = None,
    private_evaluator: PrivateEvaluator | None = None,
) -> dict[str, Any]:
    """Score bare versus the mean of exactly three thinking-off LoRA seeds.

    The same labels define every panel.  ``root_family_id`` is mandatory and is
    the only resampling unit; absence is a protocol error rather than a reason
    to fall back to episodes or frames.
    """

    if len(lora_rows_by_seed) != 3:
        raise ScoringError("the primary contrast requires exactly three LoRA seeds")
    labels, _targets, _groups, root_families = _index_labels(
        label_rows,
        expected_denominator=expected_denominator,
        require_complete_groups=True,
    )
    # _index_labels already rejects a missing root_family_id.  Keep this
    # explicit in the result contract rather than silently using group IDs.
    episode_to_cluster = {
        episode_id: root_families[episode_id] for episode_id in labels
    }

    bare_score = score_rule_panel(
        prediction_rows=bare_rows,
        label_rows=label_rows,
        expected_denominator=expected_denominator,
        private_rows=private_rows,
        private_evaluator=private_evaluator,
    )
    bare_values = _episode_values(bare_score, metric="rule_exact")

    lora_scores: dict[Any, RulePanelScore] = {}
    lora_values: dict[Any, dict[str, float]] = {}
    for registered_seed, rows in lora_rows_by_seed.items():
        score = score_rule_panel(
            prediction_rows=rows,
            label_rows=label_rows,
            expected_denominator=expected_denominator,
            private_rows=private_rows,
            private_evaluator=private_evaluator,
        )
        _validate_seed_metadata(score, registered_seed)
        lora_scores[registered_seed] = score
        lora_values[registered_seed] = _episode_values(
            score,
            metric="rule_exact",
        )

    ordered_seeds = sorted(lora_scores, key=lambda value: str(value))
    mean_lora = {
        episode_id: sum(
            lora_values[registered_seed][episode_id]
            for registered_seed in ordered_seeds
        )
        / len(ordered_seeds)
        for episode_id in bare_values
    }
    bootstrap = paired_cluster_bootstrap(
        baseline=bare_values,
        candidate=mean_lora,
        episode_to_cluster=episode_to_cluster,
        seed=bootstrap_seed,
        iterations=iterations,
        confidence_level=confidence_level,
        cluster_key="root_family_id",
    )

    bare_cluster_mean = _cluster_macro_mean(
        bare_values,
        episode_to_cluster,
    )
    per_seed: dict[str, dict[str, float]] = {}
    for registered_seed in ordered_seeds:
        candidate_cluster_mean = _cluster_macro_mean(
            lora_values[registered_seed],
            episode_to_cluster,
        )
        per_seed[str(registered_seed)] = {
            "bare_cluster_macro_rule_exact": bare_cluster_mean,
            "lora_cluster_macro_rule_exact": candidate_cluster_mean,
            "delta": candidate_cluster_mean - bare_cluster_mean,
        }

    payload: dict[str, Any] = {
        "contrast": "mean_three_lora_seeds_minus_bare_thinking_off",
        "endpoint": "rule_exact",
        "fixed_denominator": len(labels),
        "cluster_key": "root_family_id",
        "clusters": len(set(episode_to_cluster.values())),
        "lora_seeds": [str(seed) for seed in ordered_seeds],
        "bare": bare_score.to_dict(include_per_episode=False),
        "lora_by_seed": {
            str(seed): lora_scores[seed].to_dict(include_per_episode=False)
            for seed in ordered_seeds
        },
        "bare_cluster_macro_rule_exact": bare_cluster_mean,
        "mean_lora_cluster_macro_rule_exact": _cluster_macro_mean(
            mean_lora,
            episode_to_cluster,
        ),
        "per_seed": per_seed,
        "paired_bootstrap": bootstrap.to_dict(),
    }

    if private_rows is not None:
        bare_functional = _episode_values(
            bare_score,
            metric="private_functional_exact",
        )
        functional_per_seed: dict[str, dict[str, float]] = {}
        for registered_seed in ordered_seeds:
            candidate = _episode_values(
                lora_scores[registered_seed],
                metric="private_functional_exact",
            )
            bare_functional_mean = _cluster_macro_mean(
                bare_functional,
                episode_to_cluster,
            )
            candidate_mean = _cluster_macro_mean(
                candidate,
                episode_to_cluster,
            )
            functional_per_seed[str(registered_seed)] = {
                "bare_cluster_macro_functional_exact": bare_functional_mean,
                "lora_cluster_macro_functional_exact": candidate_mean,
                "delta": candidate_mean - bare_functional_mean,
            }
        payload["private_functional_equivalence"] = {
            "per_seed": functional_per_seed,
            "note": (
                "Scorer-only fixed-executor diagnostic; it is not an "
                "auxiliary model-training task."
            ),
        }
    return payload


# Descriptive alias for callers that prefer the statistical operation in the
# function name.
paired_bootstrap_bare_vs_lora = score_primary_contrast


__all__ = [
    "CONFIG_IDS",
    "DEFAULT_BOOTSTRAP_ITERATIONS",
    "DOOR_RESPONSES",
    "EpisodeRuleScore",
    "FunctionalEvaluation",
    "INVALID_CONFIG_ID",
    "PairedBootstrapResult",
    "ParsedRule",
    "PredictionParseError",
    "PrivateEvaluator",
    "RULE_CONFIGS",
    "RULE_FIELDS",
    "RulePanelScore",
    "SWITCH_MAPPINGS",
    "ScoringError",
    "paired_bootstrap_bare_vs_lora",
    "paired_cluster_bootstrap",
    "parse_rule_completion",
    "read_jsonl",
    "rule_config_id",
    "score_cross_episode_panel",
    "score_primary_contrast",
    "score_rule_panel",
    "try_parse_rule",
    "validate_rule",
]
