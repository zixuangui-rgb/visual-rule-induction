"""Generic planner-only search over an opaque frozen P0/V-cost evaluator.

This module intentionally does not import the environment, solver, scorer, RGB
renderer, or any exact-label helper.  A planner may request only one action
prefix at a time through :class:`BudgetedEvaluator`.
"""

from __future__ import annotations

import heapq
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Protocol

from .config import PROTOCOL_ID, method_specs
from .contracts import ContractError, canonical_sha256

ACTION_COUNT = 5
FALLBACK_ACTION = 0


class ModelOutputError(RuntimeError):
    """A bounded model-output failure that remains in the fixed denominator."""


class NodeBudgetExceeded(ContractError):
    """A planner implementation tried to bypass its registered logical budget."""


@dataclass(frozen=True, slots=True)
class NodeValue:
    sequence: tuple[int, ...]
    member_costs: tuple[float, float, float, float]


class NodeProvider(Protocol):
    def __call__(self, sequence: tuple[int, ...]) -> NodeValue: ...


def _validate_sequence(sequence: tuple[int, ...]) -> None:
    if not sequence or any(
        not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < ACTION_COUNT
        for action in sequence
    ):
        raise ContractError("planner action sequence is malformed")


def _validate_node(value: NodeValue, sequence: tuple[int, ...]) -> NodeValue:
    if not isinstance(value, NodeValue) or value.sequence != sequence:
        raise ModelOutputError("P0/V-cost evaluator returned the wrong node identity")
    if len(value.member_costs) != 4 or any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(float(item))
        for item in value.member_costs
    ):
        raise ModelOutputError("P0/V-cost evaluator returned malformed member costs")
    return NodeValue(sequence, tuple(float(item) for item in value.member_costs))  # type: ignore[arg-type]


class SharedNodeCache:
    """Physical execution cache; keys cannot be enumerated by a planner."""

    def __init__(self, provider: NodeProvider):
        self.__provider = provider
        self.__values: dict[tuple[int, ...], NodeValue] = {}
        self.__model_errors: dict[tuple[int, ...], str] = {}
        self.physical_misses = 0

    def get(self, sequence: tuple[int, ...]) -> NodeValue:
        _validate_sequence(sequence)
        if sequence in self.__model_errors:
            raise ModelOutputError(self.__model_errors[sequence])
        if sequence not in self.__values:
            self.physical_misses += 1
            try:
                self.__values[sequence] = _validate_node(self.__provider(sequence), sequence)
            except ModelOutputError as exc:
                # A frozen stack must not get another chance to turn the same
                # malformed prefix into a method-specific success. Infrastructure
                # errors remain uncached and fail the execution instead.
                reason = str(exc)[:240]
                self.__model_errors[sequence] = reason
                raise ModelOutputError(reason) from exc
        return self.__values[sequence]


class BudgetedEvaluator:
    """Method-local gateway; every newly requested logical prefix consumes one node."""

    def __init__(self, cache: SharedNodeCache, max_nodes: int):
        if not isinstance(max_nodes, int) or isinstance(max_nodes, bool) or max_nodes <= 0:
            raise ContractError("planner node budget must be a positive integer")
        self.__cache = cache
        self.max_nodes = max_nodes
        self.__values: dict[tuple[int, ...], NodeValue] = {}
        self.query_trace: list[tuple[int, ...]] = []

    @property
    def logical_node_count(self) -> int:
        return len(self.__values)

    @property
    def values(self) -> tuple[NodeValue, ...]:
        return tuple(self.__values[sequence] for sequence in self.query_trace)

    def evaluate(self, sequence: tuple[int, ...]) -> NodeValue:
        _validate_sequence(sequence)
        if sequence in self.__values:
            return self.__values[sequence]
        if len(self.__values) >= self.max_nodes:
            raise NodeBudgetExceeded(
                f"planner attempted node {len(self.__values) + 1} beyond budget {self.max_nodes}"
            )
        value = self.__cache.get(sequence)
        self.__values[sequence] = value
        self.query_trace.append(sequence)
        return value

    def evaluate_prefixes(self, sequence: tuple[int, ...]) -> NodeValue | None:
        result: NodeValue | None = None
        for depth in range(1, len(sequence) + 1):
            prefix = sequence[:depth]
            if prefix not in self.__values and self.logical_node_count >= self.max_nodes:
                return None
            result = self.evaluate(prefix)
        return result


@dataclass(frozen=True, slots=True)
class PlanResult:
    method_id: str
    selected_action: int
    ranked_actions: tuple[int, int, int, int, int]
    first_action_scores: tuple[float, float, float, float, float]
    selected_sequence: tuple[int, ...]
    logical_node_count: int
    query_trace_sha256: str
    model_output_failure: bool
    fallback_action_used: bool
    failure_reason: str | None

    def to_receipt(self) -> dict[str, Any]:
        return {
            "schema": "switchdoor-stage7p-planner-diagnostic-receipt-v1",
            "protocol_id": PROTOCOL_ID,
            "method_id": self.method_id,
            "selected_action": self.selected_action,
            "ranked_actions": list(self.ranked_actions),
            "first_action_scores": [
                value if math.isfinite(value) else None for value in self.first_action_scores
            ],
            "selected_sequence": list(self.selected_sequence),
            "logical_node_count": self.logical_node_count,
            "query_trace_sha256": self.query_trace_sha256,
            "model_output_failure": self.model_output_failure,
            "fallback_action_used": self.fallback_action_used,
            "failure_reason": self.failure_reason,
        }


def _mean(node: NodeValue) -> float:
    return statistics.fmean(node.member_costs)


def _risk(node: NodeValue, risk_lambda: float) -> float:
    return _mean(node) + risk_lambda * statistics.pstdev(node.member_costs)


def _objective(node: NodeValue, aggregate: Callable[[NodeValue], float] = _mean) -> float:
    return len(node.sequence) + aggregate(node)


def _all_depth(evaluator: BudgetedEvaluator, depth: int) -> None:
    for sequence in product(range(ACTION_COUNT), repeat=depth):
        evaluator.evaluate(tuple(sequence))


def _exhaustive(evaluator: BudgetedEvaluator, max_depth: int) -> None:
    for depth in range(1, max_depth + 1):
        _all_depth(evaluator, depth)


def _beam(evaluator: BudgetedEvaluator, *, max_depth: int, width: int) -> None:
    frontier: list[NodeValue] = []
    for action in range(ACTION_COUNT):
        frontier.append(evaluator.evaluate((action,)))
    frontier = sorted(frontier, key=lambda node: (_objective(node), node.sequence))[:width]
    for _depth in range(2, max_depth + 1):
        children: list[NodeValue] = []
        for parent in frontier:
            for action in range(ACTION_COUNT):
                if evaluator.logical_node_count >= evaluator.max_nodes:
                    return
                children.append(evaluator.evaluate((*parent.sequence, action)))
        if not children:
            return
        frontier = sorted(children, key=lambda node: (_objective(node), node.sequence))[:width]


def _best_first(evaluator: BudgetedEvaluator, *, max_depth: int) -> None:
    heap: list[tuple[float, tuple[int, ...]]] = []
    for action in range(ACTION_COUNT):
        node = evaluator.evaluate((action,))
        heapq.heappush(heap, (_objective(node), node.sequence))
    while heap and evaluator.logical_node_count < evaluator.max_nodes:
        _score, sequence = heapq.heappop(heap)
        if len(sequence) >= max_depth:
            continue
        for action in range(ACTION_COUNT):
            if evaluator.logical_node_count >= evaluator.max_nodes:
                return
            child = evaluator.evaluate((*sequence, action))
            heapq.heappush(heap, (_objective(child), child.sequence))


@dataclass(slots=True)
class _TreeNode:
    sequence: tuple[int, ...]
    value: float
    visits: int = 0
    total_reward: float = 0.0
    untried: list[int] = field(default_factory=lambda: list(range(ACTION_COUNT)))
    children: dict[int, _TreeNode] = field(default_factory=dict)


def _uct(evaluator: BudgetedEvaluator, *, max_depth: int, seed: int, exploration: float) -> None:
    def expandable(node: _TreeNode) -> bool:
        if len(node.sequence) >= max_depth:
            return False
        return bool(node.untried) or any(expandable(child) for child in node.children.values())

    def ucb(parent: _TreeNode, child: _TreeNode) -> tuple[float, tuple[int, ...]]:
        value = child.total_reward / max(child.visits, 1) + exploration * math.sqrt(
            math.log(max(parent.visits, 1) + 1) / max(child.visits, 1)
        )
        return value, tuple(-item for item in child.sequence)

    rng = random.Random(seed)
    root = _TreeNode((), 0.0, untried=[])
    for action in range(ACTION_COUNT):
        node = evaluator.evaluate((action,))
        root.children[action] = _TreeNode(node.sequence, _objective(node))
    while evaluator.logical_node_count < evaluator.max_nodes:
        candidates = [child for child in root.children.values() if expandable(child)]
        if not candidates:
            return
        path = [root]
        current = (
            min(candidates, key=lambda child: child.sequence)
            if root.visits == 0
            else max(candidates, key=lambda child: ucb(root, child))
        )
        path.append(current)
        while not current.untried:
            children = [child for child in current.children.values() if expandable(child)]
            if not children:
                return
            parent = current
            current = max(children, key=lambda child: ucb(parent, child))
            path.append(current)
        if len(current.sequence) < max_depth and current.untried:
            action = current.untried.pop(rng.randrange(len(current.untried)))
            child_value = evaluator.evaluate((*current.sequence, action))
            current = _TreeNode(child_value.sequence, _objective(child_value))
            path[-1].children[action] = current
            path.append(current)
        reward = -current.value
        for node in path:
            node.visits += 1
            node.total_reward += reward


def _random_shooting(evaluator: BudgetedEvaluator, *, max_depth: int, seed: int) -> None:
    rng = random.Random(seed)
    for action in range(ACTION_COUNT):
        evaluator.evaluate((action,))
    attempt = 0
    while evaluator.logical_node_count < evaluator.max_nodes and attempt < evaluator.max_nodes * 20:
        first = attempt % ACTION_COUNT
        sequence = (first, *(rng.randrange(ACTION_COUNT) for _ in range(max_depth - 1)))
        evaluator.evaluate_prefixes(sequence)
        attempt += 1


def _weighted_choice(rng: random.Random, probabilities: Sequence[float]) -> int:
    point = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if point <= cumulative:
            return index
    return len(probabilities) - 1


def _cem(
    evaluator: BudgetedEvaluator,
    *,
    max_depth: int,
    seed: int,
    iterations: int,
    population: int,
    elite_count: int,
    smoothing: float,
    probability_floor: float,
) -> None:
    rng = random.Random(seed)
    probabilities = [[1.0 / ACTION_COUNT] * ACTION_COUNT for _ in range(max_depth)]
    for action in range(ACTION_COUNT):
        evaluator.evaluate((action,))
    for _iteration in range(iterations):
        evaluated: list[tuple[float, tuple[int, ...]]] = []
        for sample_index in range(population):
            sequence = tuple(
                sample_index % ACTION_COUNT
                if depth == 0
                else _weighted_choice(rng, probabilities[depth])
                for depth in range(max_depth)
            )
            node = evaluator.evaluate_prefixes(sequence)
            if node is None or len(node.sequence) != max_depth:
                break
            evaluated.append((_objective(node), sequence))
        if len(evaluated) < elite_count:
            return
        elites = [sequence for _score, sequence in sorted(evaluated)[:elite_count]]
        for depth in range(max_depth):
            frequencies = [
                sum(sequence[depth] == action for sequence in elites) / len(elites)
                for action in range(ACTION_COUNT)
            ]
            updated = [
                smoothing * probabilities[depth][action] + (1.0 - smoothing) * frequencies[action]
                for action in range(ACTION_COUNT)
            ]
            floored = [max(probability_floor, value) for value in updated]
            total = sum(floored)
            probabilities[depth] = [value / total for value in floored]


def _first_action_summary(
    values: Sequence[NodeValue], *, aggregate: Callable[[NodeValue], float] = _mean
) -> tuple[tuple[float, ...], dict[int, tuple[int, ...]]]:
    grouped: dict[int, list[NodeValue]] = defaultdict(list)
    for node in values:
        grouped[node.sequence[0]].append(node)
    if set(grouped) != set(range(ACTION_COUNT)):
        raise ContractError("planner did not evaluate all five first actions")
    scores = []
    best_sequences = {}
    for action in range(ACTION_COUNT):
        best = min(grouped[action], key=lambda node: (_objective(node, aggregate), node.sequence))
        scores.append(_objective(best, aggregate))
        best_sequences[action] = best.sequence
    return tuple(scores), best_sequences


def _cross_eval_summary(
    values: Sequence[NodeValue],
) -> tuple[tuple[float, ...], dict[int, tuple[int, ...]]]:
    grouped: dict[int, list[NodeValue]] = defaultdict(list)
    for node in values:
        grouped[node.sequence[0]].append(node)
    scores = []
    representatives: dict[int, tuple[int, ...]] = {}
    for action in range(ACTION_COUNT):
        estimates: list[float] = []
        selected: list[tuple[int, ...]] = []
        for selector in range(4):
            best = min(
                grouped[action],
                key=lambda node: (len(node.sequence) + node.member_costs[selector], node.sequence),
            )
            evaluators = [best.member_costs[index] for index in range(4) if index != selector]
            estimates.append(len(best.sequence) + statistics.fmean(evaluators))
            selected.append(best.sequence)
        scores.append(statistics.fmean(estimates))
        representatives[action] = min(selected)
    return tuple(scores), representatives


def _failure_result(method_id: str, reason: str) -> PlanResult:
    return PlanResult(
        method_id=method_id,
        selected_action=FALLBACK_ACTION,
        ranked_actions=(0, 1, 2, 3, 4),
        first_action_scores=(math.inf,) * ACTION_COUNT,
        selected_sequence=(FALLBACK_ACTION,),
        logical_node_count=0,
        query_trace_sha256=canonical_sha256([]),
        model_output_failure=True,
        fallback_action_used=True,
        failure_reason=reason[:240],
    )


def plan_action(method_id: str, provider: NodeProvider, *, seed: int = 0) -> PlanResult:
    """Run one registered offline/finalist method behind the uniform budget gateway."""

    specs = method_specs()
    if method_id not in specs:
        raise ContractError(f"unregistered planner method: {method_id}")
    spec = specs[method_id]
    cache = SharedNodeCache(provider)
    evaluator = BudgetedEvaluator(cache, int(spec["max_nodes"]))
    aggregate: Callable[[NodeValue], float] = _mean
    try:
        if method_id == "legacy_d2_mean4":
            _exhaustive(evaluator, 2)
        elif method_id == "exhaustive_h3_mean4":
            _exhaustive(evaluator, 3)
        elif method_id == "risk_h3":
            risk_lambda = float(spec["risk_lambda"])

            def aggregate(node: NodeValue) -> float:
                return _risk(node, risk_lambda)

            _exhaustive(evaluator, 3)
        elif method_id == "cross_eval_h3":
            _exhaustive(evaluator, 3)
        elif method_id == "beam_h6_b160":
            _beam(evaluator, max_depth=int(spec["max_depth"]), width=int(spec["beam_width"]))
        elif method_id == "best_first_h12_b160":
            _best_first(evaluator, max_depth=int(spec["max_depth"]))
        elif method_id == "uct_h12_b160":
            _uct(
                evaluator,
                max_depth=int(spec["max_depth"]),
                seed=seed,
                exploration=float(spec["exploration_constant"]),
            )
        elif method_id == "random_shooting_h5_b160":
            _random_shooting(evaluator, max_depth=int(spec["max_depth"]), seed=seed)
        elif method_id == "categorical_cem_h5_b160":
            _cem(
                evaluator,
                max_depth=int(spec["max_depth"]),
                seed=seed,
                iterations=int(spec["iterations"]),
                population=int(spec["population"]),
                elite_count=int(spec["elite"]),
                smoothing=float(spec["smoothing"]),
                probability_floor=float(spec["probability_floor"]),
            )
        else:  # pragma: no cover - guarded by the frozen method config
            raise ContractError("registered planner method has no implementation")
        if method_id == "cross_eval_h3":
            scores, best_sequences = _cross_eval_summary(evaluator.values)
        else:
            scores, best_sequences = _first_action_summary(evaluator.values, aggregate=aggregate)
    except ModelOutputError as exc:
        return PlanResult(
            method_id=method_id,
            selected_action=FALLBACK_ACTION,
            ranked_actions=(0, 1, 2, 3, 4),
            first_action_scores=(math.inf,) * ACTION_COUNT,
            selected_sequence=(FALLBACK_ACTION,),
            logical_node_count=evaluator.logical_node_count,
            query_trace_sha256=canonical_sha256([list(row) for row in evaluator.query_trace]),
            model_output_failure=True,
            fallback_action_used=True,
            failure_reason=str(exc)[:240],
        )
    ranking = tuple(sorted(range(ACTION_COUNT), key=lambda action: (scores[action], action)))
    selected = ranking[0]
    return PlanResult(
        method_id=method_id,
        selected_action=selected,
        ranked_actions=ranking,  # type: ignore[arg-type]
        first_action_scores=scores,  # type: ignore[arg-type]
        selected_sequence=best_sequences[selected],
        logical_node_count=evaluator.logical_node_count,
        query_trace_sha256=canonical_sha256([list(row) for row in evaluator.query_trace]),
        model_output_failure=False,
        fallback_action_used=False,
        failure_reason=None,
    )


def deterministic_seed(*parts: str | int) -> int:
    digest = canonical_sha256({"protocol_id": PROTOCOL_ID, "rng_domain": list(parts)})
    return int(digest[:16], 16)


def plan_exhaustive_mean4(provider: NodeProvider, *, horizon: int, method_id: str) -> PlanResult:
    """Reference H1/H3 decision used by the two registered online methods."""

    if horizon not in {1, 3}:
        raise ContractError("online exhaustive horizon must be one or three")
    evaluator = BudgetedEvaluator(SharedNodeCache(provider), 5 if horizon == 1 else 155)
    try:
        _exhaustive(evaluator, horizon)
        scores, best_sequences = _first_action_summary(evaluator.values)
    except ModelOutputError as exc:
        return PlanResult(
            method_id=method_id,
            selected_action=0,
            ranked_actions=(0, 1, 2, 3, 4),
            first_action_scores=(math.inf,) * 5,
            selected_sequence=(0,),
            logical_node_count=evaluator.logical_node_count,
            query_trace_sha256=canonical_sha256([list(row) for row in evaluator.query_trace]),
            model_output_failure=True,
            fallback_action_used=True,
            failure_reason=str(exc)[:240],
        )
    ranking = tuple(sorted(range(5), key=lambda action: (scores[action], action)))
    selected = ranking[0]
    return PlanResult(
        method_id=method_id,
        selected_action=selected,
        ranked_actions=ranking,  # type: ignore[arg-type]
        first_action_scores=scores,  # type: ignore[arg-type]
        selected_sequence=best_sequences[selected],
        logical_node_count=evaluator.logical_node_count,
        query_trace_sha256=canonical_sha256([list(row) for row in evaluator.query_trace]),
        model_output_failure=False,
        fallback_action_used=False,
        failure_reason=None,
    )


def apply_registered_guard(
    plan: PlanResult,
    *,
    hard_masked_actions: Sequence[int] = (),
    soft_penalties: Mapping[int, float] | None = None,
) -> PlanResult:
    """Apply real-history-only first-action constraints after all five actions are ranked."""

    if plan.model_output_failure:
        return plan
    hard = set(hard_masked_actions)
    if any(
        not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < 5
        for action in hard
    ):
        raise ContractError("guard hard mask is malformed")
    penalties = dict(soft_penalties or {})
    if any(
        action not in range(5)
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value < 0
        for action, value in penalties.items()
    ):
        raise ContractError("guard soft penalties are malformed")
    allowed = [action for action in range(5) if action not in hard]
    if not allowed:
        allowed = list(range(5))
        hard.clear()
    adjusted = tuple(
        plan.first_action_scores[action] + float(penalties.get(action, 0.0)) for action in range(5)
    )
    ranking = tuple(sorted(allowed, key=lambda action: (adjusted[action], action))) + tuple(
        sorted(hard, key=lambda action: (adjusted[action], action))
    )
    selected = ranking[0]
    return PlanResult(
        method_id=plan.method_id,
        selected_action=selected,
        ranked_actions=ranking,  # type: ignore[arg-type]
        first_action_scores=adjusted,  # type: ignore[arg-type]
        selected_sequence=(selected,),
        logical_node_count=plan.logical_node_count,
        query_trace_sha256=plan.query_trace_sha256,
        model_output_failure=False,
        fallback_action_used=False,
        failure_reason=None,
    )
