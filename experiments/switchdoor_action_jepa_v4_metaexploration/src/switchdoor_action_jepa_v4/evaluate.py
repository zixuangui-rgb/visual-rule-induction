from __future__ import annotations

import gzip
import hashlib
import json
import math
import tempfile
import time
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import CONDITION_IDS, ContractError, scientific_config_sha256
from .data import (
    TensorTrajectoryDataset,
    action_event,
    composition_triples,
    context_prior,
    level_start_event,
    rollout_public_policy,
    same_target_donor_map,
    target_weight,
)
from .encoder import (
    FrameSpec,
    FrozenSourceBundle,
    LazyFeatureCache,
    file_sha256,
    shared_encoder_identity,
)
from .env import (
    INTENT_INDEX,
    Layout,
    ProbeCostType,
    State,
    TargetColor,
    clairvoyant_plan,
    classify_probe_cost,
    frame_id,
    initial_state,
    layout_from_dict,
    normalize_color,
    opposite_color,
    plan_to_intent,
    prior_relation,
    reached_goal,
    state_from_dict,
    state_to_dict,
    step,
    teacher_intent_q,
)
from .models import (
    ACTION_COUNT,
    CycleAwareController,
    ExplorerState,
    MetaExplorer,
    candidate_successors,
    dual_target_action_values,
    state_dict_sha256,
    weighted_action_scores,
)

BASELINES = ("random", "nearest", "count_novelty", "try_both")
LEARNED = (
    "carry_all",
    "context_blind",
    "memoryless_public_state",
    "no_predictor",
    "level_reset",
    "same_target_donor",
    "history_masked",
    "opposite_history",
)


def _condition_levels(config: Mapping[str, Any], condition: str) -> tuple[int, ...]:
    scope = config["evaluation"]["condition_level_scope"]
    values = scope.get(condition, scope["default"])
    levels = tuple(int(value) for value in values)
    if not levels or levels != tuple(range(levels[0], levels[-1] + 1)):
        raise ContractError("evaluation condition level scope must be nonempty and contiguous")
    if levels[0] < 1 or levels[-1] > 5:
        raise ContractError("evaluation condition level scope lies outside the five-level root")
    return levels


def _root_stratum(root: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    factors = root["factor_triple"]
    return (
        str(root["composition_cell"]),
        str(factors["topology"]),
        str(factors["probe_cost_direction"]),
        str(factors["button_position"]),
        str(root["context_motif"]),
    )


def _neutralize_predictor_features(
    candidates: torch.Tensor, indices: Sequence[int]
) -> torch.Tensor:
    result = candidates.clone()
    registered = tuple(int(value) for value in indices)
    if not registered or any(value < 0 or value >= result.shape[-1] for value in registered):
        raise ContractError("no_predictor candidate intervention is not registered")
    result[..., list(registered)] = 0.0
    return result


@dataclass(frozen=True)
class CandidateBundle:
    features: torch.Tensor
    target_values: torch.Tensor
    frame_identity: str
    counts: tuple[int, ...]
    predictor_rollouts: int


@dataclass
class RootRun:
    rows: list[dict[str, Any]]
    boundary_states: dict[int, ExplorerState]
    boundary_available: dict[int, bool]
    event_audit: list[dict[str, Any]]
    predicted_candidates_never_write_history: bool
    raw_events: list[dict[str, Any]]


class FrozenScoreCache:
    """In-process provenance for scores produced by the frozen source chain."""

    def __init__(self) -> None:
        self._scores: dict[str, tuple[float, ...]] = {}
        self._provenance: dict[str, dict[str, Any]] = {}

    @staticmethod
    def key(
        *,
        training_seed: int,
        source: FrozenSourceBundle,
        successor_mode: str,
        frame_id: str,
        intent: int,
    ) -> str:
        payload = json.dumps(
            {
                "training_seed": training_seed,
                "source_seed": source.seed,
                "source_checkpoint": source.identity["checkpoint_file_sha256"],
                "successor_mode": successor_mode,
                "frame_id": frame_id,
                "intent": intent,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def record(
        self,
        *,
        training_seed: int,
        source: FrozenSourceBundle,
        successor_mode: str,
        frame_id: str,
        intent: int,
        scores: torch.Tensor,
    ) -> str:
        key = self.key(
            training_seed=training_seed,
            source=source,
            successor_mode=successor_mode,
            frame_id=frame_id,
            intent=intent,
        )
        values = tuple(float(value) for value in scores.detach().float().cpu())
        if len(values) != ACTION_COUNT or any(not math.isfinite(value) for value in values):
            raise ContractError("frozen score cache received an invalid action vector")
        previous = self._scores.setdefault(key, values)
        if previous != values:
            raise ContractError("same frozen score identity produced different values")
        provenance = {
            "key": key,
            "training_seed": int(training_seed),
            "source_seed": int(source.seed),
            "source_checkpoint": str(source.identity["checkpoint_file_sha256"]),
            "successor_mode": successor_mode,
            "frame_id": frame_id,
            "intent": int(intent),
            "scores": list(values),
        }
        if self._provenance.setdefault(key, provenance) != provenance:
            raise ContractError("same frozen score key changed provenance")
        return key

    def lookup(self, key: str) -> tuple[float, ...]:
        try:
            return self._scores[key]
        except KeyError as error:
            raise ContractError("action trace references an unknown frozen score") from error

    def receipt(self) -> dict[str, Any]:
        payload = json.dumps(
            self.export_rows(),
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return {
            "entries": len(self._scores),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "key_contract": "training/source/checkpoint/mode/real-frame/one-hot-intent",
        }

    def export_rows(self) -> list[dict[str, Any]]:
        return [dict(self._provenance[key]) for key in sorted(self._provenance)]

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]]) -> FrozenScoreCache:
        result = cls()
        for row in rows:
            provenance = {
                "key": str(row["key"]),
                "training_seed": int(row["training_seed"]),
                "source_seed": int(row["source_seed"]),
                "source_checkpoint": str(row["source_checkpoint"]),
                "successor_mode": str(row["successor_mode"]),
                "frame_id": str(row["frame_id"]),
                "intent": int(row["intent"]),
                "scores": [float(value) for value in row["scores"]],
            }
            payload = json.dumps(
                {
                    "training_seed": provenance["training_seed"],
                    "source_seed": provenance["source_seed"],
                    "source_checkpoint": provenance["source_checkpoint"],
                    "successor_mode": provenance["successor_mode"],
                    "frame_id": provenance["frame_id"],
                    "intent": provenance["intent"],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            if hashlib.sha256(payload).hexdigest() != provenance["key"]:
                raise ContractError("persisted frozen-score key does not recompute")
            values = tuple(provenance["scores"])
            if len(values) != ACTION_COUNT or any(not math.isfinite(value) for value in values):
                raise ContractError("persisted frozen-score vector is invalid")
            key = provenance["key"]
            if key in result._scores:
                raise ContractError("persisted frozen-score artifact contains a duplicate key")
            result._scores[key] = values
            result._provenance[key] = provenance
        if not result._scores:
            raise ContractError("persisted frozen-score artifact is empty")
        return result


def write_score_cache_artifact(cache: FrozenScoreCache, path: str | Path) -> dict[str, Any]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(destination, "wt", encoding="utf-8") as handle:
        for row in cache.export_rows():
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False))
            handle.write("\n")
    loaded = load_score_cache_artifact(destination)
    if loaded.receipt() != cache.receipt():
        raise ContractError("persisted frozen-score artifact differs after reload")
    return {
        "path": str(destination.resolve()),
        "sha256": file_sha256(destination),
        **cache.receipt(),
    }


def load_score_cache_artifact(path: str | Path) -> FrozenScoreCache:
    source = Path(path)
    if not source.is_file():
        raise ContractError("persisted frozen-score artifact is missing")
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        return FrozenScoreCache.from_rows(json.loads(line) for line in handle if line.strip())


def _clone_state(state: ExplorerState) -> ExplorerState:
    return ExplorerState(
        memory=state.memory.detach().clone(),
        real_observation_count=state.real_observation_count.detach().clone(),
    )


def _average_states(left: ExplorerState, right: ExplorerState) -> ExplorerState:
    """Average hidden memory while retaining the left/query legality counter."""

    return ExplorerState(
        memory=(left.memory.detach() + right.memory.detach()) / 2.0,
        real_observation_count=left.real_observation_count.detach().clone(),
    )


def _source_spec(layout: Layout, state: State, view: str) -> FrameSpec:
    return FrameSpec(layout, state, view, None)


def _candidate_bundle(
    layout: Layout,
    state: State,
    *,
    view: str,
    successor_mode: str,
    source: FrozenSourceBundle,
    cache: LazyFeatureCache,
    controller: CycleAwareController,
    intent_visits: Sequence[int],
) -> CandidateBundle:
    if successor_mode not in {"predicted", "real"}:
        raise ContractError("successor_mode must be predicted or real")
    current_spec = _source_spec(layout, state, view)
    cache.ensure((current_spec,), chunk_size=1)
    predictor_rollouts = 0
    identity = cache.frame_identity(current_spec)

    def compute_values() -> torch.Tensor:
        if successor_mode == "predicted":
            successors = candidate_successors(
                source.predictor,
                cache.latent(current_spec)[None],
                residual_scale=source.residual_scale,
            )
        else:
            specs = [
                _source_spec(layout, step(layout, state, action, None), view)
                for action in range(ACTION_COUNT)
            ]
            cache.ensure(specs, chunk_size=ACTION_COUNT)
            successors = torch.stack([cache.latent(spec) for spec in specs])[None]
        return dual_target_action_values(source.dual_value, successors)[0]

    target_values = cache.candidate_target_values(identity, successor_mode, compute_values)
    if successor_mode == "predicted":
        predictor_rollouts = ACTION_COUNT
    counts = controller.counts(identity)
    features: list[list[float]] = []
    for intent in range(2):
        values = target_values[:, intent]
        sorted_values = torch.sort(values, descending=True).values
        selected = controller.select(identity, values)
        features.append(
            [
                float(values.max()),
                float(values.mean()),
                float(values.std(unbiased=False)),
                float(sorted_values[0] - sorted_values[1]),
                float(counts[selected]),
                float(min(counts)),
                float(intent_visits[intent]),
                float(max(counts) - min(counts)),
            ]
        )
    tensor = torch.tensor(features, dtype=torch.float32, device=target_values.device).detach()
    return CandidateBundle(
        features=tensor,
        target_values=target_values.detach(),
        frame_identity=identity,
        counts=counts,
        predictor_rollouts=predictor_rollouts,
    )


def _stable_tie(
    seed: int,
    domain: str,
    root_id: str,
    level: int,
    step_index: int,
    choices: Sequence[int],
) -> int:
    if not choices:
        raise ContractError("intent tie has no candidates")
    payload = f"switchdoor-v4:{domain}:{seed}:{root_id}:{level}:{step_index}".encode()
    value = int(hashlib.sha256(payload).hexdigest()[:16], 16)
    return int(choices[value % len(choices)])


def _baseline_intent(
    condition: str,
    *,
    root_id: str,
    repetition: int,
    level: int,
    layout: Layout,
    state: State,
    posterior: Sequence[float],
    visits: Sequence[int],
    tie_seed: int,
    random_seed: int,
) -> int:
    if posterior[0] >= 1.0 - 1e-9:
        return 0
    if posterior[1] >= 1.0 - 1e-9:
        return 1
    if condition == "random":
        return _stable_tie(
            random_seed,
            "random-first-probe",
            root_id,
            level,
            repetition,
            (0, 1),
        )
    if condition == "try_both":
        return _stable_tie(tie_seed, "try-both-first", root_id, level, 0, (0, 1))
    costs = [len(plan_to_intent(layout, state, color)) for color in TargetColor]
    choices = [0, 1]
    if condition == "count_novelty":
        least = min(visits)
        choices = [index for index, value in enumerate(visits) if value == least]
    best = min(costs[index] for index in choices)
    choices = [index for index in choices if costs[index] == best]
    return _stable_tie(tie_seed, "baseline-intent-tie", root_id, level, 0, choices)


def _model_update(
    model: MetaExplorer,
    state: ExplorerState,
    event: Mapping[str, Any],
    *,
    cache: LazyFeatureCache,
    memoryless: bool,
) -> tuple[ExplorerState, torch.Tensor, torch.Tensor, str]:
    feature = cache.event_feature(event, metaexplorer_view=True)[None]
    fresh: ExplorerState | None = None
    if memoryless:
        fresh = model.initial_state(1, device=feature.device)
        # The memoryless condition sees only the current real RGB, not a forged
        # transition. Re-express the current frame as a real LEVEL_START token.
        current = state_from_dict(event["after_state"])
        pseudo = dict(event)
        pseudo.update(
            {
                "action": 5,
                "status_index": 0,
                "level_boundary": 1,
                "before_state": state_to_dict(current),
                "after_state": state_to_dict(current),
            }
        )
        feature = cache.event_feature(pseudo, metaexplorer_view=True)[None]
    feature_sha256 = hashlib.sha256(
        feature.detach().float().cpu().numpy().tobytes(order="C")
    ).hexdigest()
    if memoryless:
        assert fresh is not None
        output = model.observe_initial(feature, fresh)
    elif int(event["action"]) == 5:
        output = model.observe_initial(feature, state)
    else:
        output = model.step_real_event(
            feature,
            torch.tensor([int(event["action"])], device=feature.device),
            torch.tensor([int(event["status_index"])], device=feature.device),
            torch.tensor([0], device=feature.device),
            state,
        )
    return output.state, output.belief_logits, output.event_logits, feature_sha256


def run_root(
    root: Mapping[str, Any],
    target: TargetColor | str | int,
    *,
    condition: str,
    training_seed: int,
    source_seed: int,
    source: FrozenSourceBundle,
    cache: LazyFeatureCache,
    successor_mode: str,
    view: str,
    repetition: int = 0,
    model: MetaExplorer | None = None,
    injected_boundaries: Mapping[int, ExplorerState | None] | None = None,
    tie_seed: int,
    random_seed: int,
    intent_tie_tolerance: float,
    score_cache: FrozenScoreCache,
    start_level: int = 1,
    end_level: int | None = None,
    initial_explorer_state: ExplorerState | None = None,
    initial_posterior: Sequence[float] | None = None,
    no_predictor_neutralized_indices: Sequence[int] = (),
) -> RootRun:
    if condition not in CONDITION_IDS:
        raise ContractError(f"unregistered evaluation condition: {condition}")
    if condition in LEARNED and model is None:
        raise ContractError("learned condition requires a frozen MetaExplorer")
    if source.seed != int(source_seed):
        raise ContractError("run source_seed differs from the frozen source bundle")
    target = normalize_color(target)
    model_context_blind = condition == "context_blind"
    posterior: tuple[float, float] = (
        (float(initial_posterior[0]), float(initial_posterior[1]))
        if initial_posterior is not None
        else (0.5, 0.5)
        if model_context_blind
        else context_prior(str(root["context_motif"]))
    )
    device = next(model.parameters()).device if model is not None else cache.device
    if not 1 <= start_level <= 5 or (end_level is not None and not start_level <= end_level <= 5):
        raise ContractError("run level window lies outside the five-level root")
    explorer_state = (
        _clone_state(initial_explorer_state)
        if initial_explorer_state is not None
        else model.initial_state(1, device=device)
        if model is not None
        else None
    )
    if model is not None and start_level > 1 and initial_explorer_state is None:
        raise ContractError("continued learned run lacks carried real-history state")
    rows: list[dict[str, Any]] = []
    event_audit: list[dict[str, Any]] = []
    raw_events: list[dict[str, Any]] = []
    boundary_states: dict[int, ExplorerState] = {}
    boundary_available: dict[int, bool] = {}
    cap = int(root["action_cap_per_level"])
    episode_reachable = True
    for level_index, level in enumerate(root["levels"], 1):
        if level_index < start_level:
            continue
        if end_level is not None and level_index > end_level:
            break
        layout = layout_from_dict(level["layout"])
        if not episode_reachable:
            oracle_steps = len(clairvoyant_plan(layout, initial_state(layout), target))
            rows.append(
                _level_row(
                    root,
                    target,
                    training_seed=training_seed,
                    source_seed=source_seed,
                    condition=condition,
                    successor_mode=successor_mode,
                    view=view,
                    level_index=level_index,
                    success=False,
                    steps=cap,
                    cap=cap,
                    oracle_steps=oracle_steps,
                    first_feedback_step=cap,
                    first_reached_color=None,
                    repetition=repetition,
                    trace=[],
                    failure_reason="prior_level_not_won",
                )
            )
            boundary_available[level_index + 1] = False
            continue
        if condition == "clairvoyant_oracle":
            actions = clairvoyant_plan(layout, initial_state(layout), target)
            if len(actions) > cap:
                raise ContractError("exact clairvoyant plan exceeds the registered root cap")
            oracle_state = initial_state(layout)
            oracle_trace: list[dict[str, Any]] = []
            first_feedback, first_color = None, None
            for primitive_step, action in enumerate(actions, 1):
                before = oracle_state
                oracle_state = step(layout, oracle_state, action, target)
                observed = reached_goal(layout, before, oracle_state)
                if observed is not None and first_feedback is None:
                    first_feedback, first_color = primitive_step, observed.value
                oracle_trace.append(
                    {
                        "step": primitive_step,
                        "before_state": state_to_dict(before),
                        "after_state": state_to_dict(oracle_state),
                        "action": int(action),
                        "status": "WIN" if oracle_state.terminated else "CONTINUE",
                        "reached_goal": None if observed is None else observed.value,
                        "oracle_exact": True,
                    }
                )
            if not oracle_state.terminated:
                raise ContractError("exact clairvoyant plan did not factually terminate")
            steps = len(actions)
            rows.append(
                _level_row(
                    root,
                    target,
                    training_seed=training_seed,
                    source_seed=source_seed,
                    condition=condition,
                    successor_mode=successor_mode,
                    view=view,
                    level_index=level_index,
                    success=True,
                    steps=steps,
                    cap=cap,
                    oracle_steps=steps,
                    first_feedback_step=steps if first_feedback is None else first_feedback,
                    first_reached_color=first_color,
                    repetition=repetition,
                    trace=oracle_trace,
                )
            )
            continue
        unavailable = False
        if (
            level_index > 1
            and injected_boundaries is not None
            and level_index in injected_boundaries
        ):
            injected = injected_boundaries.get(level_index)
            if injected is None:
                unavailable = True
            else:
                explorer_state = _clone_state(injected)
        if unavailable:
            rows.append(
                _level_row(
                    root,
                    target,
                    training_seed=training_seed,
                    source_seed=source_seed,
                    condition=condition,
                    successor_mode=successor_mode,
                    view=view,
                    level_index=level_index,
                    success=False,
                    steps=cap,
                    cap=cap,
                    oracle_steps=len(clairvoyant_plan(layout, initial_state(layout), target)),
                    first_feedback_step=cap,
                    first_reached_color=None,
                    repetition=repetition,
                    trace=[],
                    failure_reason="source_history_unavailable",
                    donor_unavailable=condition == "same_target_donor",
                )
            )
            boundary_available[level_index + 1] = False
            episode_reachable = False
            continue
        if model is not None and condition == "level_reset":
            explorer_state = model.initial_state(1, device=device)
        state = initial_state(layout)
        controller = CycleAwareController()
        visits = [0, 0]
        committed: int | None = None
        initial = level_start_event(
            root,
            level_index=level_index,
            posterior=posterior,
            target=target,
            visual_variant=view,
            metaexplorer_context_blind=model_context_blind,
        )
        raw_events.append(initial)
        belief_logits: torch.Tensor | None = None
        if model is not None:
            assert explorer_state is not None
            explorer_state, belief_logits, event_logits, feature_sha256 = _model_update(
                model,
                explorer_state,
                initial,
                cache=cache,
                memoryless=condition == "memoryless_public_state",
            )
            event_audit.append(
                _event_audit_row(
                    initial,
                    training_seed=training_seed,
                    source_seed=source_seed,
                    condition=condition,
                    successor_mode=successor_mode,
                    view=view,
                    primitive_step=0,
                    belief_logits=belief_logits,
                    event_logits=event_logits,
                    feature_sha256=feature_sha256,
                    write_type="real_level_start",
                )
            )
        trace: list[dict[str, Any]] = []
        first_feedback: int | None = None
        first_color: str | None = None
        predictor_rollouts = 0
        start_time = time.perf_counter()
        for primitive_step in range(1, cap + 1):
            bundle = _candidate_bundle(
                layout,
                state,
                view=view,
                successor_mode=successor_mode,
                source=source,
                cache=cache,
                controller=controller,
                intent_visits=visits,
            )
            predictor_rollouts += bundle.predictor_rollouts
            if condition in BASELINES:
                if committed is None:
                    committed = _baseline_intent(
                        condition,
                        root_id=str(root["root_id"]),
                        repetition=repetition,
                        level=level_index,
                        layout=layout,
                        state=state,
                        posterior=posterior,
                        visits=visits,
                        tie_seed=tie_seed,
                        random_seed=random_seed,
                    )
                intent = committed
                selector_q = None
            elif condition == "bayes_teacher":
                q = teacher_intent_q(layout, state, posterior)
                best = max(q)
                choices = [index for index, value in enumerate(q) if abs(value - best) <= 1e-9]
                intent = _stable_tie(
                    tie_seed,
                    "teacher-intent-tie",
                    str(root["root_id"]),
                    level_index,
                    primitive_step,
                    choices,
                )
                selector_q = list(q)
            elif condition in {"oracle_intent", "oracle_opposite_intent"}:
                intent_color = target if condition == "oracle_intent" else opposite_color(target)
                intent = INTENT_INDEX[intent_color]
                selector_q = None
            else:
                assert (
                    model is not None and explorer_state is not None and belief_logits is not None
                )
                candidates = bundle.features.clone()
                if condition == "no_predictor":
                    candidates = _neutralize_predictor_features(
                        candidates, no_predictor_neutralized_indices
                    )
                memory_before = explorer_state.memory.detach().clone()
                count_before = explorer_state.real_observation_count.detach().clone()
                selector = model.select_intent(explorer_state, belief_logits, candidates[None])[0]
                if not torch.equal(memory_before, explorer_state.memory) or not torch.equal(
                    count_before, explorer_state.real_observation_count
                ):
                    raise ContractError("predicted candidate selection wrote real history")
                best = float(selector.max())
                choices = [
                    index
                    for index, value in enumerate(selector.detach().cpu())
                    if best - float(value) <= intent_tie_tolerance
                ]
                intent = _stable_tie(
                    tie_seed,
                    "student-intent-tie",
                    str(root["root_id"]),
                    level_index,
                    primitive_step,
                    choices,
                )
                selector_q = [float(value) for value in selector.detach().cpu()]
            belief = torch.zeros(1, 2, device=bundle.target_values.device)
            belief[0, intent] = 1.0
            scores = weighted_action_scores(bundle.target_values[None], belief)[0]
            candidate_payload = np.concatenate(
                (
                    bundle.features.detach().float().cpu().numpy().reshape(-1),
                    bundle.target_values.detach().float().cpu().numpy().reshape(-1),
                )
            ).astype("<f4")
            all_intent_scores = []
            for audit_intent in range(2):
                audit_belief = torch.zeros(1, 2, device=bundle.target_values.device)
                audit_belief[0, audit_intent] = 1.0
                all_intent_scores.extend(
                    weighted_action_scores(bundle.target_values[None], audit_belief)[0]
                    .detach()
                    .float()
                    .cpu()
                    .tolist()
                )
            score_key = score_cache.record(
                training_seed=training_seed,
                source=source,
                successor_mode=successor_mode,
                frame_id=bundle.frame_identity,
                intent=intent,
                scores=scores,
            )
            action = controller.select(bundle.frame_identity, scores)
            counts_before = controller.counts(bundle.frame_identity)
            before = state
            event, state, posterior = action_event(
                root,
                level_index=level_index,
                state=state,
                action=action,
                posterior=posterior,
                target=target,
                visual_variant=view,
                metaexplorer_context_blind=model_context_blind,
            )
            raw_events.append(event)
            controller.record_executed(bundle.frame_identity, action)
            observed = event["reached_goal"]
            if observed is not None:
                visits[INTENT_INDEX[TargetColor(observed)]] += 1
                if first_feedback is None:
                    first_feedback, first_color = primitive_step, str(observed)
                if event["status"] == "CONTINUE" and condition in BASELINES:
                    committed = 1 - INTENT_INDEX[TargetColor(observed)]
            trace.append(
                {
                    "step": primitive_step,
                    "before_state": state_to_dict(before),
                    "after_state": state_to_dict(state),
                    "frame_id": bundle.frame_identity,
                    "intent": intent,
                    "selector_q": selector_q,
                    "score_key": score_key,
                    "source_candidate_sha256": hashlib.sha256(
                        candidate_payload.tobytes(order="C")
                    ).hexdigest(),
                    "source_action_scores_by_intent_sha256": hashlib.sha256(
                        np.asarray(all_intent_scores, dtype="<f4").tobytes()
                    ).hexdigest(),
                    "counts_before": list(counts_before),
                    "action": action,
                    "counts_after": list(controller.counts(bundle.frame_identity)),
                    "status": event["status"],
                    "reached_goal": observed,
                }
            )
            if model is not None:
                assert explorer_state is not None
                explorer_state, belief_logits, event_logits, feature_sha256 = _model_update(
                    model,
                    explorer_state,
                    event,
                    cache=cache,
                    memoryless=condition == "memoryless_public_state",
                )
                event_audit.append(
                    _event_audit_row(
                        event,
                        training_seed=training_seed,
                        source_seed=source_seed,
                        condition=condition,
                        successor_mode=successor_mode,
                        view=view,
                        primitive_step=primitive_step,
                        belief_logits=belief_logits,
                        event_logits=event_logits,
                        feature_sha256=feature_sha256,
                        write_type="executed_real_transition",
                    )
                )
            if condition in {"oracle_intent", "oracle_opposite_intent"}:
                supplied = target if condition == "oracle_intent" else opposite_color(target)
                if observed == supplied.value:
                    break
            if state.terminated:
                break
        success = state.terminated
        steps = len(trace) if success else cap
        oracle_steps = len(clairvoyant_plan(layout, initial_state(layout), target))
        rows.append(
            _level_row(
                root,
                target,
                training_seed=training_seed,
                source_seed=source_seed,
                condition=condition,
                successor_mode=successor_mode,
                view=view,
                level_index=level_index,
                success=success,
                steps=steps,
                cap=cap,
                oracle_steps=oracle_steps,
                first_feedback_step=cap if first_feedback is None else first_feedback,
                first_reached_color=first_color,
                repetition=repetition,
                trace=trace,
                predictor_rollouts=predictor_rollouts,
                wall_time_seconds=time.perf_counter() - start_time,
                routing_reached_supplied_target=(
                    condition in {"oracle_intent", "oracle_opposite_intent"}
                    and any(
                        item.get("reached_goal")
                        == (
                            target.value
                            if condition == "oracle_intent"
                            else opposite_color(target).value
                        )
                        for item in trace
                    )
                ),
                fixed_query_no_l1_prerequisite=(
                    start_level == end_level == level_index
                    and start_level > 1
                    and initial_explorer_state is None
                ),
            )
        )
        boundary_available[level_index + 1] = bool(success and explorer_state is not None)
        if success and explorer_state is not None:
            boundary_states[level_index + 1] = _clone_state(explorer_state)
        if not success and condition not in {"oracle_intent", "oracle_opposite_intent"}:
            episode_reachable = False
    source.assert_runtime_frozen()
    return RootRun(
        rows=rows,
        boundary_states=boundary_states,
        boundary_available=boundary_available,
        event_audit=event_audit,
        predicted_candidates_never_write_history=True,
        raw_events=raw_events,
    )


def _event_audit_row(
    event: Mapping[str, Any],
    *,
    training_seed: int,
    source_seed: int,
    condition: str,
    successor_mode: str,
    view: str,
    primitive_step: int,
    belief_logits: torch.Tensor,
    event_logits: torch.Tensor,
    feature_sha256: str,
    write_type: str,
) -> dict[str, Any]:
    belief = belief_logits.detach().float().softmax(dim=-1)[0].cpu().tolist()
    return {
        "root_id": str(event["root_id"]),
        "split": str(event["split"]),
        "composition_cell": str(event["composition_cell"]),
        "target_index": int(event["target_index"]),
        "target_weight": float(event["target_weight"]),
        "training_seed": int(training_seed),
        "source_seed": int(source_seed),
        "condition": condition,
        "successor_mode": successor_mode,
        "view": view,
        "level_index": int(event["level_index"]),
        "primitive_step": int(primitive_step),
        "action": int(event["action"]),
        "status_index": int(event["status_index"]),
        "level_boundary": int(event["level_boundary"]),
        "pre_evidence_mask": bool(event["pre_evidence_mask"]),
        "event_target": int(event["event_target"]),
        "event_supervision_mask": bool(event["event_supervision_mask"]),
        "teacher_posterior": list(event["teacher_posterior"]),
        "teacher_q": list(event["teacher_q"]),
        "teacher_optimal_mask": list(event["teacher_optimal_mask"]),
        "belief_logits": belief_logits.detach().float()[0].cpu().tolist(),
        "belief_probability": belief,
        "event_logits": event_logits.detach().float()[0].cpu().tolist(),
        "real_event_feature_sha256": feature_sha256,
        "memory_write_type": write_type,
    }


def _level_row(
    root: Mapping[str, Any],
    target: TargetColor,
    *,
    training_seed: int,
    source_seed: int,
    condition: str,
    successor_mode: str,
    view: str,
    level_index: int,
    success: bool,
    steps: int,
    cap: int,
    oracle_steps: int,
    first_feedback_step: int,
    first_reached_color: str | None,
    repetition: int,
    trace: Sequence[Mapping[str, Any]],
    predictor_rollouts: int = 0,
    wall_time_seconds: float = 0.0,
    failure_reason: str | None = None,
    donor_unavailable: bool = False,
    routing_reached_supplied_target: bool = False,
    fixed_query_no_l1_prerequisite: bool = False,
) -> dict[str, Any]:
    efficiency = (oracle_steps / steps) ** 2 if success and steps > 0 else 0.0
    discovery = (cap - steps + 1) / cap if level_index == 1 and success else 0.0
    return {
        "root_id": str(root["root_id"]),
        "split": str(root["split"]),
        "composition_cell": str(root["composition_cell"]),
        "factor_triple": dict(root["factor_triple"]),
        "context_motif": str(root["context_motif"]),
        "context_p_green": float(root["context_p_green"]),
        "target_color": target.value,
        "target_index": INTENT_INDEX[target],
        "target_weight": target_weight(str(root["context_motif"]), target),
        "training_seed": int(training_seed),
        "source_seed": int(source_seed),
        "repetition": int(repetition),
        "condition": condition,
        "successor_mode": successor_mode,
        "view": view,
        "level_index": level_index,
        "success": bool(success),
        "steps": int(steps),
        "action_cap": int(cap),
        "oracle_steps": int(oracle_steps),
        "level_efficiency": float(efficiency),
        "l1_discovery_auc": float(discovery),
        "first_discriminating_feedback_steps": int(first_feedback_step),
        "first_reached_color": first_reached_color,
        "predictor_rollouts": int(predictor_rollouts),
        "wall_time_seconds": float(wall_time_seconds),
        "failure_reason": failure_reason,
        "donor_unavailable": bool(donor_unavailable),
        "routing_reached_supplied_target": bool(routing_reached_supplied_target),
        "fixed_query_no_l1_prerequisite": bool(fixed_query_no_l1_prerequisite),
        "trace": [dict(item) for item in trace],
    }


def replay_trace(
    root: Mapping[str, Any], row: Mapping[str, Any], *, score_cache: FrozenScoreCache
) -> None:
    """Fail closed if a scored action trace is not the recorded real trajectory."""

    level_index = int(row["level_index"])
    layout = layout_from_dict(root["levels"][level_index - 1]["layout"])
    target = TargetColor(str(row["target_color"]))
    state = initial_state(layout)
    trace = _row_trace(row)
    if row["condition"] == "clairvoyant_oracle":
        registered = tuple(int(action) for action in clairvoyant_plan(layout, state, target))
        recorded = tuple(int(item["action"]) for item in trace)
        if recorded != registered:
            raise ContractError("clairvoyant trace differs from the exact legal plan")
        for expected_step, item in enumerate(trace, 1):
            if int(item["step"]) != expected_step or state_to_dict(state) != item["before_state"]:
                raise ContractError("clairvoyant action trace provenance differs")
            state = step(layout, state, int(item["action"]), target)
            if state_to_dict(state) != item["after_state"]:
                raise ContractError("clairvoyant real transition replay differs")
        if not state.terminated or not row["success"]:
            raise ContractError("clairvoyant solvability row is not a factual WIN")
        return
    controller = CycleAwareController()
    for expected_step, item in enumerate(trace, 1):
        if int(item["step"]) != expected_step or state_to_dict(state) != item["before_state"]:
            raise ContractError("action trace state/step provenance differs")
        identity, _ = frame_id(layout, state, resolution=448, visual_variant=str(row["view"]))
        if item["frame_id"] != identity or tuple(item["counts_before"]) != controller.counts(
            identity
        ):
            raise ContractError("action trace frame/controller provenance differs")
        scores = score_cache.lookup(str(item["score_key"]))
        action = controller.select(identity, scores)
        if action != int(item["action"]):
            raise ContractError("recorded action was not selected from recorded scores")
        controller.record_executed(identity, action)
        state = step(layout, state, action, target)
        if state_to_dict(state) != item["after_state"]:
            raise ContractError("recorded real successor differs from environment replay")
        if tuple(item["counts_after"]) != controller.counts(identity):
            raise ContractError("controller count update provenance differs")
    if bool(row["success"]) != state.terminated:
        raise ContractError("scored success differs from replayed terminal state")


def score_event_audit(rows: Iterable[Mapping[str, Any]], *, tolerance: float) -> dict[str, Any]:
    """Stream belief/event diagnostics without retaining primitive-event rows."""

    if tolerance < 0:
        raise ContractError("event audit has invalid tolerance")
    episode_sums: dict[tuple[str, int, str, str, str, int], dict[str, float]] = {}
    prefixes: dict[tuple[str, int, str, str], dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen_post_evidence: set[tuple[str, int, str, str, str, int]] = set()
    all_row_count = 0
    formal_row_count = 0
    payload_hash = hashlib.sha256()
    for row in rows:
        all_row_count += 1
        if not (
            row["split"] == "confirmation"
            and row["composition_cell"] == "C-Compose"
            and row["successor_mode"] == "predicted"
            and row["view"] == "canonical"
            and row.get("panel") == "formal_confirmation"
        ):
            continue
        formal_row_count += 1
        payload_hash.update(
            json.dumps(dict(row), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        )
        payload_hash.update(b"\n")
        key = (
            str(row["root_id"]),
            int(row["training_seed"]),
            str(row["condition"]),
            str(row["successor_mode"]),
            str(row["view"]),
            int(row["target_index"]),
        )
        probability = np.asarray(row["belief_probability"], dtype=np.float64)
        teacher = np.asarray(row["teacher_posterior"], dtype=np.float64)
        if probability.shape != (3,) or teacher.shape != (3,):
            raise ContractError("belief audit vectors must have three entries")
        current_ce = float(-(teacher * np.log(np.clip(probability, 1e-12, 1.0))).sum())
        current_brier = float(np.square(probability - teacher).sum())
        stats = episode_sums.setdefault(
            key,
            {
                "weight": float(row["target_weight"]),
                "ce": 0.0,
                "brier": 0.0,
                "rows": 0.0,
                "pre_brier": 0.0,
                "pre_rows": 0.0,
                "post_brier": 0.0,
                "post_rows": 0.0,
                "event_correct": 0.0,
                "event_rows": 0.0,
            },
        )
        if not math.isclose(
            stats["weight"], float(row["target_weight"]), rel_tol=0.0, abs_tol=1e-12
        ):
            raise ContractError("event audit target weight changed within one episode")
        stats["ce"] += current_ce
        stats["brier"] += current_brier
        stats["rows"] += 1.0
        evidence_prefix = bool(row["pre_evidence_mask"])
        if evidence_prefix:
            if key in seen_post_evidence:
                raise ContractError("pre-evidence event mask became true after factual evidence")
            stats["pre_brier"] += current_brier
            stats["pre_rows"] += 1.0
        else:
            seen_post_evidence.add(key)
            stats["post_brier"] += current_brier
            stats["post_rows"] += 1.0
        if row["event_supervision_mask"]:
            stats["event_correct"] += float(
                int(np.argmax(row["event_logits"])) == int(row["event_target"])
            )
            stats["event_rows"] += 1.0
        if row["condition"] == "carry_all" and evidence_prefix:
            prefixes[
                (
                    str(row["root_id"]),
                    int(row["training_seed"]),
                    str(row["successor_mode"]),
                    str(row["view"]),
                )
            ][int(row["target_index"])].append(dict(row))
    if formal_row_count <= 0:
        raise ContractError("formal event audit panel is empty")
    compared = 0
    for twins in prefixes.values():
        if set(twins) != {0, 1} or not twins[0] or len(twins[0]) != len(twins[1]):
            raise ContractError("pre-evidence target-twin ordered prefixes differ in length")
        for left, right in zip(twins[0], twins[1], strict=True):
            for scalar in (
                "level_index",
                "primitive_step",
                "action",
                "status_index",
                "level_boundary",
                "real_event_feature_sha256",
            ):
                if left[scalar] != right[scalar]:
                    raise ContractError(f"pre-evidence target twins differ in {scalar}")
            for vector in (
                "teacher_posterior",
                "teacher_q",
                "teacher_optimal_mask",
                "belief_logits",
                "event_logits",
            ):
                if not np.allclose(left[vector], right[vector], rtol=0.0, atol=tolerance):
                    raise ContractError(f"pre-evidence target twins differ in {vector}")
            compared += 1
    if compared <= 0:
        raise ContractError("no paired pre-evidence MetaExplorer outputs were audited")
    episode_metrics: dict[tuple[str, int, str, str, str, int], dict[str, float]] = {}
    for key, stats in episode_sums.items():
        episode_metrics[key] = {
            "belief_cross_entropy": stats["ce"] / stats["rows"],
            "belief_brier": stats["brier"] / stats["rows"],
            "pre_evidence_brier": (
                stats["pre_brier"] / stats["pre_rows"] if stats["pre_rows"] else 0.0
            ),
            "post_evidence_brier": (
                stats["post_brier"] / stats["post_rows"] if stats["post_rows"] else 0.0
            ),
            "event_accuracy": (
                stats["event_correct"] / stats["event_rows"] if stats["event_rows"] else 0.0
            ),
        }
    by_root_seed_condition: dict[
        tuple[str, int, str, str, str], dict[int, tuple[float, dict[str, float]]]
    ] = defaultdict(dict)
    for (
        root,
        training_seed,
        condition,
        mode,
        view,
        target_index,
    ), metrics in episode_metrics.items():
        by_root_seed_condition[(root, training_seed, condition, mode, view)][target_index] = (
            episode_sums[(root, training_seed, condition, mode, view, target_index)]["weight"],
            metrics,
        )
    condition_root_metrics: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for (root, _training_seed, condition, _mode, _view), twins in by_root_seed_condition.items():
        if set(twins) != {0, 1} or not math.isclose(twins[0][0] + twins[1][0], 1.0, abs_tol=1e-9):
            raise ContractError("event diagnostics lack the weighted target-twin pair")
        for name in next(iter(twins.values()))[1]:
            condition_root_metrics[condition][root][name].append(
                sum(weight * metrics[name] for weight, metrics in twins.values())
            )
    by_condition: dict[str, Any] = {}
    for condition, root_metrics in sorted(condition_root_metrics.items()):
        metric_names = tuple(next(iter(root_metrics.values())))
        by_condition[condition] = {
            "root_count": len(root_metrics),
            "metrics": {
                name: float(
                    np.mean([np.mean(per_seed[name]) for per_seed in root_metrics.values()])
                )
                for name in metric_names
            },
        }
    if "carry_all" not in by_condition:
        raise ContractError("formal event audit lacks the registered carry_all diagnostic")
    return {
        "rows": formal_row_count,
        "all_panel_rows": all_row_count,
        "qualification_panel": "confirmation/C-Compose/canonical/predicted",
        "paired_pre_evidence_events": compared,
        "pre_evidence_invariance": True,
        "primary_condition": "carry_all",
        "by_condition": by_condition,
        "cross_condition_pooling": False,
        "aggregation": "event_to_episode_then_context_weighted_twins_then_seed_then_root",
        "sha256": payload_hash.hexdigest(),
    }


def context_blind_pairing_receipt(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check the paired initial query where only MetaExplorer's visual feature may differ."""

    indexed = {
        (
            str(row["root_id"]),
            int(row["training_seed"]),
            int(row["target_index"]),
            str(row["successor_mode"]),
            str(row["view"]),
            str(row["condition"]),
        ): row
        for row in rows
        if row["condition"] in {"carry_all", "context_blind"} and int(row["level_index"]) == 1
    }
    identities = {key[:-1] for key in indexed}
    paired = 0
    for identity in identities:
        carry = indexed.get((*identity, "carry_all"))
        blind = indexed.get((*identity, "context_blind"))
        if carry is None or blind is None:
            raise ContractError("context-blind initial-query pair is incomplete")
        carry_trace, blind_trace = _row_trace(carry), _row_trace(blind)
        if not carry_trace or not blind_trace:
            raise ContractError("context-blind initial-query pair lacks a real action")
        first, second = carry_trace[0], blind_trace[0]
        for key in (
            "before_state",
            "frame_id",
            "source_candidate_sha256",
            "source_action_scores_by_intent_sha256",
            "counts_before",
        ):
            if first[key] != second[key]:
                raise ContractError(f"context-blind intervention changed low-level {key}")
        for key in ("action_cap", "target_weight", "oracle_steps"):
            if carry[key] != blind[key]:
                raise ContractError(f"context-blind intervention changed paired {key}")
        paired += 1
    if paired <= 0:
        raise ContractError("no context-blind low-level pairs were audited")
    return {
        "passed": True,
        "paired_initial_queries": paired,
        "only_metaexplorer_visual_feature_intervened": True,
    }


def _artifact_sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def _write_dagger_shard(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = _artifact_sidecar(path)
    if path.is_file() or sidecar.is_file():
        existing = _load_dagger_shard(path)
        if existing.get("trajectory_sha256") != payload.get("trajectory_sha256"):
            raise ContractError("same DAgger shard identity produced different trajectories")
        return sidecar.read_text(encoding="utf-8").strip()
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as handle:
        temporary = Path(handle.name)
    torch.save(dict(payload), temporary)
    digest = file_sha256(temporary)
    temporary.replace(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        suffix=".sha256",
        mode="w",
        encoding="utf-8",
        delete=False,
    ) as handle:
        temporary_sidecar = Path(handle.name)
        handle.write(digest)
    temporary_sidecar.replace(sidecar)
    return digest


def _load_dagger_shard(path: Path) -> Mapping[str, Any]:
    sidecar = _artifact_sidecar(path)
    if not path.is_file() or not sidecar.is_file():
        raise ContractError("DAgger shard or content digest is missing")
    digest = sidecar.read_text(encoding="utf-8").strip()
    if len(digest) != 64 or file_sha256(path) != digest:
        raise ContractError("DAgger shard content digest differs")
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, Mapping) or not isinstance(value.get("trajectories"), Mapping):
        raise ContractError("DAgger shard schema is invalid")
    return value


class _ArtifactShardStore:
    """Bounded writer for large trace/event payloads with content receipts."""

    def __init__(self, root: Path, *, prefix: str, records_per_shard: int) -> None:
        self.root = root
        self.prefix = prefix
        self.records_per_shard = int(records_per_shard)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pending: dict[str, Any] = {}
        self.paths: list[Path] = []
        self.record_count = 0

    def add(self, key: str, value: Any) -> dict[str, str]:
        if key in self.pending:
            raise ContractError("artifact shard received a duplicate record key")
        path = self.root / f"{self.prefix}_{len(self.paths):05d}.pt"
        self.pending[key] = value
        self.record_count += 1
        reference = {"path": str(path.resolve()), "key": key}
        if len(self.pending) >= self.records_per_shard:
            self.flush()
        return reference

    def flush(self) -> None:
        if not self.pending:
            return
        path = self.root / f"{self.prefix}_{len(self.paths):05d}.pt"
        content_sha256 = hashlib.sha256(
            json.dumps(
                self.pending,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
        _write_dagger_shard(
            path,
            {
                "schema": "switchdoor-v4-audit-shard-v1",
                "trajectory_sha256": content_sha256,
                "trajectories": self.pending,
            },
        )
        self.paths.append(path)
        self.pending = {}

    def iter_records(self) -> Iterable[Any]:
        self.flush()
        for path in self.paths:
            shard = _load_dagger_shard(path)
            yield from shard["trajectories"].values()

    def receipt(self) -> dict[str, Any]:
        self.flush()
        entries = [(str(path.relative_to(self.root)), file_sha256(path)) for path in self.paths]
        return {
            "root": str(self.root.resolve()),
            "shards": len(entries),
            "records": self.record_count,
            "records_per_shard": self.records_per_shard,
            "artifact_index_sha256": hashlib.sha256(
                json.dumps(entries, separators=(",", ":")).encode()
            ).hexdigest(),
        }


@lru_cache(maxsize=4)
def _cached_artifact_records(path: str) -> Mapping[str, Any]:
    return _load_dagger_shard(Path(path))["trajectories"]


def _row_trace(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    inline = row.get("trace")
    if isinstance(inline, list):
        return inline
    reference = row.get("trace_artifact")
    if not isinstance(reference, Mapping):
        raise ContractError("evaluation row lacks inline or persisted trace")
    if "panel" in row and reference.get("panel") != row.get("panel"):
        raise ContractError("persisted trace reference belongs to another panel")
    value = _cached_artifact_records(str(reference["path"])).get(str(reference["key"]))
    if not isinstance(value, list):
        raise ContractError("persisted trace reference is missing")
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if (
        len(value) != int(row["trace_length"])
        or hashlib.sha256(payload).hexdigest() != row["trace_sha256"]
    ):
        raise ContractError("persisted trace content differs from its row receipt")
    return value


def row_has_trace(row: Mapping[str, Any]) -> bool:
    return bool(_row_trace(row))


class ReferenceTrainingDataProvider:
    """Lazy, auditable static/DAgger adapter used by the reference CLI."""

    def __init__(
        self,
        *,
        config: Mapping[str, Any],
        roots: Sequence[Mapping[str, Any]],
        source_grid: Mapping[int, FrozenSourceBundle],
        cache_grid: Mapping[int, LazyFeatureCache],
    ) -> None:
        self.config = config
        self.roots = list(roots)
        self.root_index = {str(root["root_id"]): root for root in roots}
        if len(self.root_index) != len(self.roots):
            raise ContractError("training provider received duplicate roots")
        self.source_grid = dict(source_grid)
        self.cache_grid = dict(cache_grid)
        expected = set(map(int, config["training"]["seeds"]))
        if set(self.source_grid) != expected or set(self.cache_grid) != expected:
            raise ContractError("training provider lacks the five seed-matched frozen sources")
        shared_encoder_identity(self.source_grid)
        self._trajectory_cache: OrderedDict[tuple[str, int, str, int], list[dict[str, Any]]] = (
            OrderedDict()
        )
        self._trajectory_cache_limit = 4
        self._tensor_trajectory_cache: OrderedDict[tuple[str, int, str, int], Mapping[str, Any]] = (
            OrderedDict()
        )
        self._tensor_trajectory_cache_limit = 4
        self._static_streams: dict[tuple[str, int, str, int], tuple[int, str]] = {}
        self._dagger_artifacts: dict[int, set[Path]] = defaultdict(set)
        self._dagger_score_artifacts: dict[int, set[Path]] = defaultdict(set)
        self._finalized_cache_receipts: dict[int, Mapping[str, Any]] = {}
        bases = {cache.base.resolve() for cache in self.cache_grid.values()}
        if len(bases) != 1:
            raise ContractError("training caches do not share one artifact base")
        identity = {
            "scientific_config_sha256": scientific_config_sha256(config),
            "source_checkpoints": {
                str(seed): source.identity["checkpoint_file_sha256"]
                for seed, source in sorted(self.source_grid.items())
            },
        }
        namespace = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self._dagger_root = (
            next(iter(bases)) / "data" / "trajectories" / "dagger_shards" / namespace
        )
        self._dagger_root.mkdir(parents=True, exist_ok=True)

    def _metadata_rows(self, *, stage: str, seed: int) -> list[dict[str, Any]]:
        sources = self.config["training"]["stages"][stage]["trajectory_sources"]
        rows: list[dict[str, Any]] = []
        for root in self.roots:
            for source_policy in sources:
                for level_index in range(1, 6):
                    group = (str(root["root_id"]), str(source_policy), level_index)
                    for target_index, target in enumerate(TargetColor):
                        rows.append(
                            {
                                "group_id": group,
                                "root_id": str(root["root_id"]),
                                "stratum": _root_stratum(root),
                                "target_index": target_index,
                                "target_weight": target_weight(str(root["context_motif"]), target),
                                "context_p_green": float(root["context_p_green"]),
                                "level_index": level_index,
                                "trajectory_source": str(source_policy),
                                "training_seed": int(seed),
                                "complete_factual_five_level_trajectory": True,
                            }
                        )
        return rows

    def static_dataset(self, stage: str, seed: int) -> TensorTrajectoryDataset:
        if seed not in self.source_grid:
            raise ContractError("static dataset requested an unregistered training seed")
        if stage not in {"event_belief_pretraining", "teacher_imitation"}:
            raise ContractError("unknown static training stage")
        return TensorTrajectoryDataset(
            self._metadata_rows(stage=stage, seed=seed),
            self._build_static_sample,
        )

    def final_cache_receipts(self) -> dict[int, Mapping[str, Any]]:
        # Training asks for this mapping once after each seed.  Finalize only
        # caches that have actually been exercised so later seeds are neither
        # rehashed nor prematurely frozen with an empty receipt.
        for seed, cache in sorted(self.cache_grid.items()):
            if seed in self._finalized_cache_receipts:
                continue
            if cache.visited_frame_ids and cache.visited_candidate_keys:
                self._finalized_cache_receipts[seed] = cache.receipt()
        return dict(self._finalized_cache_receipts)

    def storage_receipt(self, training_seed: int) -> Mapping[str, Any]:
        seed = int(training_seed)
        if seed not in self.source_grid:
            raise ContractError("storage receipt requested an unregistered training seed")
        static_entries = sorted(
            (str(key), count, digest)
            for key, (count, digest) in self._static_streams.items()
            if key[3] == seed
        )
        dagger_entries = []
        dagger_trajectories = 0
        for path in sorted(self._dagger_artifacts.get(seed, set())):
            shard = _load_dagger_shard(path)
            dagger_trajectories += len(shard["trajectories"])
            dagger_entries.append(("trajectory", str(path.resolve()), file_sha256(path)))
        score_entries = [
            ("frozen_scores", str(path.resolve()), file_sha256(path))
            for path in sorted(self._dagger_score_artifacts.get(seed, set()))
        ]
        artifact_index = {
            "static_streams": static_entries,
            "dagger_shards": dagger_entries,
            "dagger_score_artifacts": score_entries,
        }
        return {
            "backend": "bounded deterministic static replay plus content-digested DAgger shards",
            "training_seed": seed,
            "artifact_count": len(dagger_entries) + len(score_entries),
            "artifact_index_sha256": hashlib.sha256(
                json.dumps(artifact_index, separators=(",", ":")).encode()
            ).hexdigest(),
            "static_trajectory_count": len(static_entries),
            "dagger_trajectory_count": dagger_trajectories,
            "tensorized_trajectory_count": 0,
            "bounded_memory": True,
            "static_event_lru_limit": self._trajectory_cache_limit,
            "dagger_shard_lru_limit": 2,
        }

    def _build_static_sample(self, metadata: Mapping[str, Any]) -> Mapping[str, Any]:
        root = self.root_index[str(metadata["root_id"])]
        target = TargetColor.GREEN if int(metadata["target_index"]) == 0 else TargetColor.BLUE
        key = (
            str(root["root_id"]),
            int(metadata["target_index"]),
            str(metadata["trajectory_source"]),
            int(metadata["training_seed"]),
        )
        events = self._trajectory_cache.get(key)
        if events is None:
            events = rollout_public_policy(
                root,
                target,
                policy=str(metadata["trajectory_source"]),
                config=self.config,
                repetition=0,
            )
            starts = {int(event["level_index"]) for event in events if int(event["action"]) == 5}
            wins = {int(event["level_index"]) for event in events if event["status"] == "WIN"}
            if starts != set(range(1, 6)) or wins != set(range(1, 6)):
                raise ContractError("static public source did not factually WIN all five levels")
            payload = json.dumps(
                events, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
            stream_identity = (len(events), hashlib.sha256(payload).hexdigest())
            previous = self._static_streams.setdefault(key, stream_identity)
            if previous != stream_identity:
                raise ContractError("deterministic static trajectory replay changed")
            self._trajectory_cache[key] = events
            self._trajectory_cache.move_to_end(key)
            while len(self._trajectory_cache) > self._trajectory_cache_limit:
                self._trajectory_cache.popitem(last=False)
        else:
            self._trajectory_cache.move_to_end(key)
        tensorized = self._tensor_trajectory_cache.get(key)
        if tensorized is None:
            tensorized = self._tensorize_events(metadata, root=root, events=events)
            self._tensor_trajectory_cache[key] = tensorized
            self._tensor_trajectory_cache.move_to_end(key)
            while len(self._tensor_trajectory_cache) > self._tensor_trajectory_cache_limit:
                self._tensor_trajectory_cache.popitem(last=False)
        else:
            self._tensor_trajectory_cache.move_to_end(key)
        prefix_length = sum(
            int(event["level_index"]) <= int(metadata["level_index"]) for event in events
        )
        return self._slice_tensorized(metadata, tensorized, prefix_length=prefix_length)

    @staticmethod
    def _slice_tensorized(
        metadata: Mapping[str, Any],
        tensorized: Mapping[str, Any],
        *,
        prefix_length: int,
    ) -> Mapping[str, Any]:
        total = int(tensorized["length"])
        if not 1 <= prefix_length <= total:
            raise ContractError("training trajectory tensor prefix lies outside its real events")
        result: dict[str, Any] = {**dict(metadata), "length": prefix_length}
        for key, value in tensorized.items():
            if isinstance(value, torch.Tensor):
                if value.shape[0] != total:
                    raise ContractError("trajectory tensor does not share the event dimension")
                result[key] = value[:prefix_length]
        result["candidate_successor_mode"] = "predicted"
        result["real_event_source"] = "executed real observations only"
        return result

    def _tensorize_events(
        self,
        metadata: Mapping[str, Any],
        *,
        root: Mapping[str, Any],
        events: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        if not events:
            raise ContractError("training trajectory prefix is empty")
        training_seed = int(metadata["training_seed"])
        source = self.source_grid[training_seed]
        cache = self.cache_grid[training_seed]
        features, candidates = [], []
        controller = CycleAwareController()
        visits = [0, 0]
        current_level = 0
        for event in events:
            level_index = int(event["level_index"])
            layout = layout_from_dict(event["layout"])
            if level_index != current_level:
                controller = CycleAwareController()
                visits = [0, 0]
                current_level = level_index
            if int(event["action"]) != 5:
                before = state_from_dict(event["before_state"])
                identity = cache.frame_identity(_source_spec(layout, before, "canonical"))
                controller.record_executed(identity, int(event["action"]))
                observed = event.get("reached_goal")
                if observed is not None:
                    visits[INTENT_INDEX[TargetColor(str(observed))]] += 1
            current = state_from_dict(event["after_state"])
            bundle = _candidate_bundle(
                layout,
                current,
                view="canonical",
                successor_mode="predicted",
                source=source,
                cache=cache,
                controller=controller,
                intent_visits=visits,
            )
            features.append(cache.event_feature(event, metaexplorer_view=True))
            candidates.append(bundle.features)
        return {
            **dict(metadata),
            "length": len(events),
            "real_event_features": torch.stack(features).detach().float().cpu(),
            "primitive_actions": torch.tensor([int(event["action"]) for event in events]),
            "statuses": torch.tensor([int(event["status_index"]) for event in events]),
            "level_boundaries": torch.tensor([int(event["level_boundary"]) for event in events]),
            "candidate_features": torch.stack(candidates).detach().float().cpu(),
            "event_targets": torch.tensor([int(event["event_target"]) for event in events]),
            "event_supervision_mask": torch.tensor(
                [bool(event["event_supervision_mask"]) for event in events]
            ),
            "belief_targets": torch.tensor(
                [event["teacher_posterior"] for event in events], dtype=torch.float32
            ),
            "teacher_q": torch.tensor(
                [event["teacher_q"] for event in events], dtype=torch.float32
            ),
            "teacher_optimal_mask": torch.tensor(
                [event["teacher_optimal_mask"] for event in events], dtype=torch.bool
            ),
            "decision_mask": torch.tensor([bool(event["decision_mask"]) for event in events]),
            "pre_evidence_mask": torch.tensor(
                [bool(event["pre_evidence_mask"]) for event in events]
            ),
            "candidate_successor_mode": "predicted",
            "real_event_source": "executed real observations only",
        }

    def collect_dagger(
        self,
        model: MetaExplorer,
        seed: int,
        round_index: int,
        device: torch.device,
    ) -> tuple[TensorTrajectoryDataset, Mapping[str, Any]]:
        if seed not in self.source_grid or next(model.parameters()).device != device:
            raise ContractError("DAgger model/source/device binding differs")
        source = self.source_grid[seed]
        cache = self.cache_grid[seed]
        score_cache = FrozenScoreCache()
        rows: list[dict[str, Any]] = []
        level_reach_counts: Counter[int] = Counter()
        failed_level_counts: Counter[int] = Counter()
        student_state_sha256 = state_dict_sha256(model.state_dict())
        round_dir = (
            self._dagger_root / f"seed_{seed}" / f"round_{round_index}_{student_state_sha256[:16]}"
        )
        shard_size_roots = 32
        shard_trajectories: dict[str, dict[str, list[dict[str, Any]]]] = {}
        artifact_paths: list[Path] = []
        shard_lru: OrderedDict[Path, Mapping[str, Any]] = OrderedDict()
        tensor_lru: OrderedDict[str, Mapping[str, Any]] = OrderedDict()
        for root_position, root in enumerate(self.roots):
            event_banks = {
                target_index: {"events": [], "event_audit": [], "level_rows": []}
                for target_index in range(2)
            }
            shard_path = round_dir / f"shard_{root_position // shard_size_roots:04d}.pt"
            carried: dict[int, ExplorerState | None] = {0: None, 1: None}
            paired_levels: list[tuple[int, bool]] = []
            for level_index in range(1, 6):
                level_runs: dict[int, RootRun] = {}
                for target_index, target in enumerate(TargetColor):
                    posterior = (
                        context_prior(str(root["context_motif"]))
                        if level_index == 1
                        else (1.0, 0.0)
                        if target_index == 0
                        else (0.0, 1.0)
                    )
                    run = run_root(
                        root,
                        target,
                        condition="carry_all",
                        training_seed=seed,
                        source_seed=source.seed,
                        source=source,
                        cache=cache,
                        successor_mode="predicted",
                        view="canonical",
                        model=model,
                        tie_seed=int(self.config["metaexplorer"]["intent_tie_break_seed"]),
                        random_seed=int(self.config["evaluation"]["random_repetition_seed"]),
                        intent_tie_tolerance=float(
                            self.config["metaexplorer"]["intent_tie_tolerance"]
                        ),
                        score_cache=score_cache,
                        start_level=level_index,
                        end_level=level_index,
                        initial_explorer_state=carried[target_index],
                        initial_posterior=posterior,
                    )
                    if len(run.rows) != 1 or int(run.rows[0]["level_index"]) != level_index:
                        raise ContractError(
                            "DAgger one-level paired runner changed its denominator"
                        )
                    level_runs[target_index] = run
                    event_banks[target_index]["events"].extend(run.raw_events)
                    event_banks[target_index]["event_audit"].extend(run.event_audit)
                    event_banks[target_index]["level_rows"].extend(run.rows)
                joint_success = all(bool(run.rows[0]["success"]) for run in level_runs.values())
                paired_levels.append((level_index, joint_success))
                level_reach_counts[level_index] += 1
                for target_index, target in enumerate(TargetColor):
                    rows.append(
                        {
                            "group_id": (round_index, str(root["root_id"]), level_index),
                            "root_id": str(root["root_id"]),
                            "stratum": _root_stratum(root),
                            "target_index": target_index,
                            "target_weight": target_weight(str(root["context_motif"]), target),
                            "context_p_green": float(root["context_p_green"]),
                            "level_index": level_index,
                            "trajectory_source": "student",
                            "training_seed": seed,
                            "joint_level_success": joint_success,
                            "trajectory_artifact": str(shard_path.resolve()),
                            "trajectory_key": f"{root['root_id']}:{target_index}",
                        }
                    )
                if not joint_success:
                    failed_level_counts[level_index] += 1
                    break
                for target_index, run in level_runs.items():
                    carried[target_index] = run.boundary_states.get(level_index + 1)
                    if carried[target_index] is None:
                        raise ContractError("successful paired level lacks carried real history")
            if not paired_levels or [level for level, _ in paired_levels] != list(
                range(1, len(paired_levels) + 1)
            ):
                raise ContractError("DAgger paired progression is not a nonempty fail-stop prefix")
            for target_index in range(2):
                shard_trajectories[f"{root['root_id']}:{target_index}"] = event_banks[target_index]
            should_flush = (root_position + 1) % shard_size_roots == 0 or root_position + 1 == len(
                self.roots
            )
            if should_flush:
                trajectory_sha256 = hashlib.sha256(
                    json.dumps(
                        shard_trajectories,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode()
                ).hexdigest()
                _write_dagger_shard(
                    shard_path,
                    {
                        "schema": "switchdoor-v4-dagger-symbolic-shard-v2",
                        "training_seed": seed,
                        "round": round_index,
                        "student_state_sha256": student_state_sha256,
                        "trajectory_sha256": trajectory_sha256,
                        "trajectories": shard_trajectories,
                    },
                )
                artifact_paths.append(shard_path)
                self._dagger_artifacts[seed].add(shard_path)
                shard_trajectories = {}

        def builder(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
            root = self.root_index[str(metadata["root_id"])]
            path = Path(str(metadata["trajectory_artifact"]))
            shard = shard_lru.get(path)
            if shard is None:
                shard = _load_dagger_shard(path)
                shard_lru[path] = shard
                shard_lru.move_to_end(path)
                while len(shard_lru) > 2:
                    shard_lru.popitem(last=False)
            else:
                shard_lru.move_to_end(path)
            if (
                int(shard["training_seed"]) != seed
                or int(shard["round"]) != round_index
                or str(shard["student_state_sha256"]) != student_state_sha256
            ):
                raise ContractError("DAgger shard is not bound to this pre-update student")
            bank = shard["trajectories"].get(str(metadata["trajectory_key"]))
            if not isinstance(bank, Mapping):
                raise ContractError("DAgger shard lacks the registered trajectory")
            events = bank.get("events")
            audit = bank.get("event_audit")
            level_rows = bank.get("level_rows")
            if (
                not isinstance(events, list)
                or not events
                or not isinstance(audit, list)
                or not audit
                or not isinstance(level_rows, list)
                or not level_rows
            ):
                raise ContractError("DAgger shard lacks its student-policy audit payload")
            trajectory_key = str(metadata["trajectory_key"])
            tensor_key = f"{path.resolve()}:{trajectory_key}"
            tensorized = tensor_lru.get(tensor_key)
            if tensorized is None:
                tensorized = self._tensorize_events(metadata, root=root, events=events)
                tensor_lru[tensor_key] = tensorized
                tensor_lru.move_to_end(tensor_key)
                while len(tensor_lru) > shard_size_roots * 2:
                    tensor_lru.popitem(last=False)
            else:
                tensor_lru.move_to_end(tensor_key)
            prefix_length = sum(
                int(event["level_index"]) <= int(metadata["level_index"]) for event in events
            )
            return self._slice_tensorized(metadata, tensorized, prefix_length=prefix_length)

        dataset = TensorTrajectoryDataset(rows, builder)
        encoder_identity, encoder_identity_sha256 = shared_encoder_identity(self.source_grid)
        source.guard.assert_unchanged()
        artifact_index = [
            ("trajectory", str(path.resolve()), file_sha256(path))
            for path in sorted(artifact_paths)
        ]
        score_artifact = write_score_cache_artifact(
            score_cache, round_dir / "frozen_score_cache.jsonl.gz"
        )
        score_path = Path(str(score_artifact["path"]))
        self._dagger_score_artifacts[seed].add(score_path)
        artifact_index.append(("frozen_scores", str(score_path.resolve()), file_sha256(score_path)))
        artifact_index_sha256 = hashlib.sha256(
            json.dumps(artifact_index, separators=(",", ":")).encode()
        ).hexdigest()
        return dataset, {
            "round": round_index,
            "complete_rollouts": True,
            "root_count": len(self.roots),
            "attempted_root_count": len(self.roots),
            "attempted_target_twin_games": len(self.roots) * 2,
            "target_twins_per_root": 2,
            "levels_per_rollout": 5,
            "paired_reachable_level_groups": len(rows) // 2,
            "level_reach_counts": {str(level): level_reach_counts[level] for level in range(1, 6)},
            "failed_level_counts": {
                str(level): failed_level_counts[level] for level in range(1, 6)
            },
            "win_advances_and_first_failure_stops": True,
            "level_progression": self.config["training"]["stages"]["dagger"]["level_progression"],
            "unreached_levels_materialized": False,
            "teacher_queried_on_every_student_state": True,
            "teacher_q_semantics": "negative_expected_remaining_real_primitive_actions",
            "teacher_direction": "argmax",
            "candidate_successor_mode": "predicted",
            "real_event_source": "executed real observations only",
            "test_time_parameter_updates": False,
            "frozen_score_cache": score_cache.receipt(),
            "shared_encoder_identity": encoder_identity,
            "shared_encoder_identity_sha256": encoder_identity_sha256,
            "source_runtime_receipts": {
                str(training_seed): dict(source.runtime_receipt)
                for training_seed, source in self.source_grid.items()
            },
            "storage": "disk-backed symbolic DAgger shards with bounded two-shard lazy LRU",
            "storage_receipt": {
                "backend": "content-digested torch symbolic shards",
                "shard_count": len(artifact_paths),
                "artifact_index_sha256": artifact_index_sha256,
                "rows": len(rows),
                "student_state_sha256": student_state_sha256,
                "shard_size_roots": shard_size_roots,
                "in_memory_event_roots_upper_bound": shard_size_roots,
                "artifacts": [
                    {"kind": kind, "path": path, "sha256": digest}
                    for kind, path, digest in artifact_index
                ],
                "audit_payload": [
                    "raw_events_with_teacher_posterior_q_optimal",
                    "student_event_and_belief_logits",
                    "selector_q_and_selected_intent",
                    "executed_action_trace_and_frozen_score_key",
                ],
                "frozen_score_artifact": score_artifact,
            },
        }


def evaluate_registered_panels(
    *,
    config: Mapping[str, Any],
    roots: Sequence[Mapping[str, Any]],
    panel_names: Sequence[str],
    selected_baseline: str | None,
    source_grid: Mapping[int, FrozenSourceBundle],
    cache_grid: Mapping[int, LazyFeatureCache],
    model_grid: Mapping[int, MetaExplorer] | None,
    artifact_dir: str | Path,
) -> dict[str, Any]:
    """Execute only named registered panels and return raw rows plus audit receipts."""

    panels = config["evaluation"]["registered_panels"]
    if not panel_names or any(name not in panels for name in panel_names):
        raise ContractError("requested evaluation panel is not registered")
    training_seeds = tuple(map(int, config["training"]["seeds"]))
    if set(source_grid) != set(training_seeds) or set(cache_grid) != set(training_seeds):
        raise ContractError("evaluation lacks the five seed-matched source/cache bundles")
    if model_grid is not None and set(model_grid) != set(training_seeds):
        raise ContractError("evaluation MetaExplorer grid differs from the five registered seeds")
    encoder_identity, encoder_identity_sha256 = shared_encoder_identity(source_grid)
    root_index = {str(root["root_id"]): root for root in roots}
    manifests: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for root in roots:
        manifests[(str(root["split"]), str(root["composition_cell"]))].append(root)
    score_cache = FrozenScoreCache()
    output_rows: list[dict[str, Any]] = []
    audit_root = Path(artifact_dir) / "audit_shards"
    trace_store = _ArtifactShardStore(audit_root / "traces", prefix="trace", records_per_shard=256)
    event_store = _ArtifactShardStore(audit_root / "events", prefix="event", records_per_shard=2048)
    carry_bank: dict[tuple[str, str, str, int, int], RootRun] = {}
    tie_seed = int(config["metaexplorer"]["intent_tie_break_seed"])
    random_seed = int(config["evaluation"]["random_repetition_seed"])
    tie_tolerance = float(config["metaexplorer"]["intent_tie_tolerance"])

    def persist_run(run: RootRun, *, panel_name: str, include_rows: bool) -> None:
        if include_rows:
            for raw in run.rows:
                row = dict(raw)
                row["panel"] = panel_name
                trace = list(row.pop("trace"))
                payload = json.dumps(
                    trace,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
                trace_key = hashlib.sha256(
                    json.dumps(
                        [
                            panel_name,
                            row["root_id"],
                            row["training_seed"],
                            row["target_index"],
                            row["condition"],
                            row["successor_mode"],
                            row["view"],
                            row["repetition"],
                            row["level_index"],
                        ],
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest()
                reference = trace_store.add(trace_key, trace)
                reference["panel"] = panel_name
                row["trace_artifact"] = reference
                row["trace_length"] = len(trace)
                row["trace_sha256"] = hashlib.sha256(payload).hexdigest()
                output_rows.append(row)
        for raw in run.event_audit:
            event = dict(raw)
            event["panel"] = panel_name
            event_key = hashlib.sha256(
                json.dumps(
                    [
                        panel_name,
                        event["root_id"],
                        event["training_seed"],
                        event["target_index"],
                        event["condition"],
                        event["level_index"],
                        event["primitive_step"],
                    ],
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            event_store.add(event_key, event)
        run.rows.clear()
        run.event_audit.clear()
        run.raw_events.clear()

    def registered_conditions(panel: Mapping[str, Any]) -> list[str]:
        values = panel["conditions"]
        if values == "all registered evaluation.conditions":
            values = config["evaluation"]["conditions"]
        result = []
        for value in values:
            if value == "selected_non_learning_baseline":
                if selected_baseline is None:
                    raise ContractError("diagnostic panel needs the frozen selection winner")
                value = selected_baseline
            result.append(str(value))
        return result

    for panel_name in panel_names:
        panel = panels[panel_name]
        panel_roots = manifests[(str(panel["split"]), str(panel["cell"]))]
        expected = int(
            config["data"]["splits"][str(panel["split"])]["composition_cells"][str(panel["cell"])]
        )
        if len(panel_roots) != expected:
            raise ContractError(f"{panel_name} manifest lacks its fixed root denominator")
        conditions = registered_conditions(panel)
        learned_needed = any(condition in LEARNED for condition in conditions)
        if learned_needed and model_grid is None:
            raise ContractError("registered learned panel requires the frozen V4 model grid")

        if learned_needed:
            for root in panel_roots:
                for training_seed in training_seeds:
                    source = source_grid[training_seed]
                    model = model_grid[training_seed]  # type: ignore[index]
                    model.eval().requires_grad_(False)
                    for target_index, target in enumerate(TargetColor):
                        key = (
                            panel_name,
                            str(root["root_id"]),
                            str(panel["successor_mode"]),
                            training_seed,
                            target_index,
                        )
                        run = run_root(
                            root,
                            target,
                            condition="carry_all",
                            training_seed=training_seed,
                            source_seed=source.seed,
                            source=source,
                            cache=cache_grid[training_seed],
                            successor_mode=str(panel["successor_mode"]),
                            view=str(panel["view"]),
                            model=model,
                            tie_seed=tie_seed,
                            random_seed=random_seed,
                            intent_tie_tolerance=tie_tolerance,
                            score_cache=score_cache,
                        )
                        carry_bank[key] = run
                        persist_run(
                            run,
                            panel_name=panel_name,
                            include_rows="carry_all" in conditions,
                        )
        donor_map = same_target_donor_map(panel_roots) if "same_target_donor" in conditions else {}
        for condition in conditions:
            if condition == "carry_all":
                continue
            repetitions = (
                range(int(config["evaluation"]["evaluation_repetitions"]["random"]))
                if condition == "random"
                else range(1)
            )
            for root in panel_roots:
                for training_seed in training_seeds:
                    source = source_grid[training_seed]
                    model = (
                        model_grid[training_seed]  # type: ignore[index]
                        if model_grid is not None and condition in LEARNED
                        else None
                    )
                    for target_index, target in enumerate(TargetColor):
                        injections: dict[int, ExplorerState | None] | None = None
                        if condition in {"same_target_donor", "opposite_history", "history_masked"}:
                            own_key = (
                                panel_name,
                                str(root["root_id"]),
                                str(panel["successor_mode"]),
                                training_seed,
                                target_index,
                            )
                            own = carry_bank[own_key]
                            if condition == "same_target_donor":
                                donor_key = (
                                    panel_name,
                                    donor_map[str(root["root_id"])],
                                    str(panel["successor_mode"]),
                                    training_seed,
                                    target_index,
                                )
                                donor = carry_bank[donor_key]
                                injections = {
                                    level: donor.boundary_states.get(level) for level in range(2, 6)
                                }
                            else:
                                opposite_key = (
                                    panel_name,
                                    str(root["root_id"]),
                                    str(panel["successor_mode"]),
                                    training_seed,
                                    1 - target_index,
                                )
                                opposite = carry_bank[opposite_key]
                                if condition == "opposite_history":
                                    injections = {2: opposite.boundary_states.get(2)}
                                else:
                                    injections = {}
                                    for level in range(2, 6):
                                        left = own.boundary_states.get(level)
                                        right = opposite.boundary_states.get(level)
                                        injections[level] = (
                                            None
                                            if left is None or right is None
                                            else _average_states(left, right)
                                        )
                        for repetition in repetitions:
                            level_scope = _condition_levels(config, condition)
                            run = run_root(
                                root,
                                target,
                                condition=condition,
                                training_seed=training_seed,
                                source_seed=source.seed,
                                source=source,
                                cache=cache_grid[training_seed],
                                successor_mode=str(panel["successor_mode"]),
                                view=str(panel["view"]),
                                repetition=repetition,
                                model=model,
                                injected_boundaries=injections,
                                tie_seed=tie_seed,
                                random_seed=random_seed,
                                intent_tie_tolerance=tie_tolerance,
                                score_cache=score_cache,
                                start_level=level_scope[0],
                                end_level=level_scope[-1],
                                no_predictor_neutralized_indices=config["evaluation"][
                                    "no_predictor_neutralized_candidate_indices"
                                ],
                            )
                            persist_run(run, panel_name=panel_name, include_rows=True)
    trace_store.flush()
    event_store.flush()
    exact_replay_count = 0
    for row in output_rows:
        if not row_has_trace(row):
            continue
        replay_trace(root_index[str(row["root_id"])], row, score_cache=score_cache)
        exact_replay_count += 1
    source_hashes = {
        str(training_seed): source.guard.assert_unchanged()
        for training_seed, source in source_grid.items()
    }
    score_artifact = write_score_cache_artifact(
        score_cache, Path(artifact_dir) / "frozen_score_cache.jsonl.gz"
    )
    persisted_score_cache = load_score_cache_artifact(score_artifact["path"])
    persisted_replay_count = 0
    for row in output_rows:
        if row_has_trace(row):
            replay_trace(
                root_index[str(row["root_id"])],
                row,
                score_cache=persisted_score_cache,
            )
            persisted_replay_count += 1
    event_receipt = (
        score_event_audit(event_store.iter_records(), tolerance=tie_tolerance)
        if event_store.record_count
        else None
    )
    context_receipt = (
        context_blind_pairing_receipt(output_rows)
        if {"carry_all", "context_blind"}.issubset({str(row["condition"]) for row in output_rows})
        else None
    )
    return {
        "rows": output_rows,
        "event_audit": [],
        "receipts": {
            "panels": list(panel_names),
            "frozen_score_cache": score_cache.receipt(),
            "frozen_score_artifact": score_artifact,
            "persisted_score_action_replay_rows": persisted_replay_count,
            "trace_artifacts": trace_store.receipt(),
            "event_audit_artifacts": event_store.receipt(),
            "exact_action_replay_rows": exact_replay_count,
            "expected_nonempty_trace_rows": sum(row_has_trace(row) for row in output_rows),
            "predicted_candidates_never_write_history": True,
            "source_state_sha256_after": source_hashes,
            "shared_encoder_identity": encoder_identity,
            "shared_encoder_identity_sha256": encoder_identity_sha256,
            "source_runtime_receipts": {
                str(training_seed): dict(source.runtime_receipt)
                for training_seed, source in source_grid.items()
            },
            "feature_cache_receipts": {
                str(training_seed): cache.receipt() for training_seed, cache in cache_grid.items()
            },
            "event_audit": event_receipt,
            "context_blind_pairing": context_receipt,
            "test_time_parameter_updates": False,
        },
    }


def select_baseline(rows: Sequence[Mapping[str, Any]], tie_order: Sequence[str]) -> dict[str, Any]:
    filtered = [
        row
        for row in rows
        if row["condition"] in BASELINES
        and row["split"] == "selection"
        and row["composition_cell"] == "C-Compose"
        and row["successor_mode"] == "predicted"
        and row["view"] == "canonical"
        and int(row["level_index"]) == 1
    ]
    means = _condition_root_means(filtered, "l1_discovery_auc")
    if set(means) != set(BASELINES):
        raise ContractError("selection panel does not cover all four non-learning baselines")
    best = max(means.values())
    tied = {condition for condition, value in means.items() if value == best}
    winner = next(condition for condition in tie_order if condition in tied)
    return {
        "winner": winner,
        "selection_metric": "root_mean_l1_discovery_auc",
        "root_means": means,
        "tie_order": list(tie_order),
        "confirmation_reselection": False,
    }


def _condition_root_means(rows: Sequence[Mapping[str, Any]], metric: str) -> dict[str, float]:
    grouped: dict[tuple[str, str, int, int], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["condition"]),
                str(row["root_id"]),
                int(row["training_seed"]),
                int(row["target_index"]),
            )
        ].append((float(row["target_weight"]), float(row[metric])))
    by_seed: dict[tuple[str, str, int], dict[int, tuple[float, float]]] = defaultdict(dict)
    for (condition, root, training_seed, target_index), values in grouped.items():
        weights = {weight for weight, _ in values}
        if len(weights) != 1:
            raise ContractError("a target twin changed registered weight across repeats")
        by_seed[(condition, root, training_seed)][target_index] = (
            next(iter(weights)),
            float(np.mean([value for _, value in values])),
        )
    by_root: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (condition, root, _training_seed), twins in by_seed.items():
        if set(twins) != {0, 1} or not math.isclose(twins[0][0] + twins[1][0], 1.0, abs_tol=1e-9):
            raise ContractError("root aggregation lacks the registered green/blue weighted pair")
        by_root[(condition, root)].append(sum(weight * value for weight, value in twins.values()))
    conditions: dict[str, list[float]] = defaultdict(list)
    for (condition, _root), values in by_root.items():
        conditions[condition].append(float(np.mean(values)))
    return {condition: float(np.mean(values)) for condition, values in conditions.items()}


def _root_metric(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition: str,
    metric: str,
    levels: set[int],
    omit_seed: int | None = None,
) -> dict[str, float]:
    grouped: dict[tuple[str, int, int], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row["condition"] != condition or int(row["level_index"]) not in levels:
            continue
        if omit_seed is not None and int(row["training_seed"]) == omit_seed:
            continue
        grouped[(str(row["root_id"]), int(row["training_seed"]), int(row["target_index"]))].append(
            (float(row["target_weight"]), float(row[metric]))
        )
    by_seed: dict[tuple[str, int], dict[int, tuple[float, float]]] = defaultdict(dict)
    for (root, training_seed, target_index), values in grouped.items():
        weights = {weight for weight, _ in values}
        if len(weights) != 1:
            raise ContractError("target weight changed within a root/seed/twin")
        by_seed[(root, training_seed)][target_index] = (
            next(iter(weights)),
            float(np.mean([value for _, value in values])),
        )
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, _training_seed), twins in by_seed.items():
        if set(twins) != {0, 1} or not math.isclose(twins[0][0] + twins[1][0], 1.0, abs_tol=1e-9):
            raise ContractError("root/seed does not contain exactly two weighted target twins")
        by_root[root].append(sum(weight * value for weight, value in twins.values()))
    return {root: float(np.mean(values)) for root, values in by_root.items()}


def paired_root_bootstrap(
    left: Mapping[str, float],
    right: Mapping[str, float],
    strata: Mapping[str, str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    if set(left) != set(right) or set(left) != set(strata):
        raise ContractError("paired root bootstrap inputs do not share a fixed denominator")
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for root, stratum in strata.items():
        by_stratum[stratum].append(root)
    differences = {root: float(left[root]) - float(right[root]) for root in left}
    point = float(np.mean(list(differences.values())))
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        values: list[float] = []
        for roots in by_stratum.values():
            sampled = rng.choice(roots, size=len(roots), replace=True)
            values.extend(differences[str(root)] for root in sampled)
        draws[index] = np.mean(values)
    low, high = np.quantile(draws, (0.025, 0.975))
    return {"estimate": point, "ci95": [float(low), float(high)], "roots": len(left)}


def donor_dyad_bootstrap(
    differences: Mapping[str, float],
    donor_map: Mapping[str, str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    if set(differences) != set(donor_map):
        raise ContractError("donor bootstrap must retain every query root")
    dyads: list[tuple[str, str]] = []
    seen: set[str] = set()
    for root in sorted(donor_map):
        if root in seen:
            continue
        mate = donor_map[root]
        if donor_map.get(mate) != root or mate == root:
            raise ContractError("donor bootstrap mapping is not bidirectional")
        dyads.append((root, mate))
        seen.update((root, mate))
    values = np.array(
        [(differences[left] + differences[right]) / 2.0 for left, right in dyads],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = np.array(
        [np.mean(rng.choice(values, size=len(values), replace=True)) for _ in range(resamples)]
    )
    low, high = np.quantile(draws, (0.025, 0.975))
    return {
        "estimate": float(np.mean(values)),
        "ci95": [float(low), float(high)],
        "dyads": len(dyads),
    }


def _validate_panel_keys(
    rows: Sequence[Mapping[str, Any]],
    *,
    roots: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    selected_baseline: str,
    panel_names: Sequence[str] | None = None,
) -> dict[str, int]:
    """Build the exact expected episode keys from the registered root manifest."""

    all_panels = config["evaluation"]["registered_panels"]
    selected_names = tuple(all_panels) if panel_names is None else tuple(panel_names)
    if not selected_names or any(name not in all_panels for name in selected_names):
        raise ContractError("panel-grid validator received an unregistered panel")
    panels = {name: all_panels[name] for name in selected_names}
    manifests: dict[tuple[str, str], set[str]] = defaultdict(set)
    for root in roots:
        key = (str(root["split"]), str(root["composition_cell"]))
        root_id = str(root["root_id"])
        if root_id in manifests[key]:
            raise ContractError("registered root manifest contains duplicate root_id")
        manifests[key].add(root_id)
    training_seeds = tuple(map(int, config["training"]["seeds"]))
    source_map = {
        int(training): int(source)
        for training, source in config["source_bindings"]["v3_3"]["v4_seed_to_source_seed"].items()
    }
    random_repetitions = int(config["evaluation"]["evaluation_repetitions"]["random"])

    def condition_list(panel: Mapping[str, Any]) -> list[str]:
        conditions = panel["conditions"]
        if conditions == "all registered evaluation.conditions":
            conditions = config["evaluation"]["conditions"]
        return [
            selected_baseline if item == "selected_non_learning_baseline" else str(item)
            for item in conditions
        ]

    # panel, split, cell, root, target, level, training, source, repetition,
    # condition, successor, view. Every exact key occurs once.
    expected: set[tuple[Any, ...]] = set()
    panel_counts: Counter[str] = Counter()
    for panel_name, panel in panels.items():
        manifest_key = (str(panel["split"]), str(panel["cell"]))
        root_ids = manifests.get(manifest_key, set())
        expected_root_count = int(
            config["data"]["splits"][manifest_key[0]]["composition_cells"][manifest_key[1]]
        )
        if len(root_ids) != expected_root_count:
            raise ContractError(f"{panel_name} root manifest differs from registered denominator")
        for root_id in root_ids:
            for condition in condition_list(panel):
                repetitions = range(random_repetitions) if condition == "random" else range(1)
                levels = _condition_levels(config, condition)
                for target_index in range(2):
                    for level_index in levels:
                        for training_seed in training_seeds:
                            for repetition in repetitions:
                                key = (
                                    panel_name,
                                    manifest_key[0],
                                    manifest_key[1],
                                    root_id,
                                    target_index,
                                    level_index,
                                    training_seed,
                                    source_map[training_seed],
                                    repetition,
                                    condition,
                                    str(panel["successor_mode"]),
                                    str(panel["view"]),
                                )
                                if key in expected:
                                    raise ContractError(
                                        "registered panel constructed a duplicate exact key"
                                    )
                                expected.add(key)
                                panel_counts[panel_name] += 1
    actual: Counter[tuple[Any, ...]] = Counter()
    for row in rows:
        matches = []
        for panel_name, panel in panels.items():
            if (
                row["split"] == panel["split"]
                and row["composition_cell"] == panel["cell"]
                and row["successor_mode"] == panel["successor_mode"]
                and row["view"] == panel["view"]
                and row["condition"] in condition_list(panel)
            ):
                matches.append(panel_name)
        if len(matches) != 1:
            raise ContractError("raw evaluation row belongs to zero or multiple registered panels")
        if row.get("panel") != matches[0]:
            raise ContractError("raw evaluation row panel provenance differs")
        training_seed = int(row["training_seed"])
        source_seed = int(row["source_seed"])
        if source_map.get(training_seed) != source_seed:
            raise ContractError("evaluation row breaks training-seed/source-seed binding")
        actual[
            (
                matches[0],
                str(row["split"]),
                str(row["composition_cell"]),
                str(row["root_id"]),
                int(row["target_index"]),
                int(row["level_index"]),
                training_seed,
                source_seed,
                int(row["repetition"]),
                str(row["condition"]),
                str(row["successor_mode"]),
                str(row["view"]),
            )
        ] += 1
    actual_keys = set(actual)
    duplicates = [key for key, count in actual.items() if count != 1]
    if duplicates or actual_keys != expected:
        missing = list(expected - actual_keys)[:5]
        extra = list(actual_keys - expected)[:5]
        raise ContractError(
            f"registered sparse panel exact denominator differs; "
            f"missing={missing}, extra={extra}, duplicate={duplicates[:5]}"
        )
    return dict(panel_counts)


def _validate_scored_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    roots: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> None:
    root_index = {
        (str(root["split"]), str(root["composition_cell"]), str(root["root_id"])): root
        for root in roots
    }
    if len(root_index) != len(roots):
        raise ContractError("scored root manifest contains duplicate identities")
    for row in rows:
        identity = (
            str(row["split"]),
            str(row["composition_cell"]),
            str(row["root_id"]),
        )
        root = root_index.get(identity)
        if root is None:
            raise ContractError("evaluation row is absent from the registered root manifest")
        target_index = int(row["target_index"])
        if target_index not in (0, 1):
            raise ContractError("evaluation row has an invalid target index")
        target = tuple(TargetColor)[target_index]
        motif = str(root["context_motif"])
        expected_weight = target_weight(motif, target)
        if (
            str(row["target_color"]) != target.value
            or str(row["context_motif"]) != motif
            or not math.isclose(
                float(row["context_p_green"]),
                context_prior(motif)[0],
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or not math.isclose(
                float(row["target_weight"]),
                expected_weight,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or dict(row["factor_triple"]) != dict(root["factor_triple"])
        ):
            raise ContractError("evaluation row target/context/root provenance differs")
        level_index = int(row["level_index"])
        layout = layout_from_dict(root["levels"][level_index - 1]["layout"])
        cap = int(root["action_cap_per_level"])
        oracle_steps = len(clairvoyant_plan(layout, initial_state(layout), target))
        trace = _row_trace(row)
        success = bool(row["success"])
        expected_steps = len(trace) if success else cap
        feedback = next(
            (item for item in trace if item.get("reached_goal") is not None),
            None,
        )
        expected_feedback_step = cap if feedback is None else int(feedback["step"])
        expected_feedback_color = None if feedback is None else str(feedback["reached_goal"])
        expected_auc = (cap - expected_steps + 1) / cap if level_index == 1 and success else 0.0
        expected_efficiency = (
            (oracle_steps / expected_steps) ** 2 if success and expected_steps > 0 else 0.0
        )
        condition = str(row["condition"])
        levels = _condition_levels(config, condition)
        expected_fixed_query = bool(
            len(levels) == 1 and levels[0] > 1 and condition != "clairvoyant_oracle"
        )
        expected_predictor_rollouts = (
            len(trace) * ACTION_COUNT
            if row["successor_mode"] == "predicted" and condition != "clairvoyant_oracle"
            else 0
        )
        checks = (
            int(row["action_cap"]) == cap,
            int(row["oracle_steps"]) == oracle_steps,
            int(row["steps"]) == expected_steps,
            int(row["first_discriminating_feedback_steps"]) == expected_feedback_step,
            row["first_reached_color"] == expected_feedback_color,
            math.isclose(float(row["l1_discovery_auc"]), expected_auc, rel_tol=0.0, abs_tol=1e-12),
            math.isclose(
                float(row["level_efficiency"]),
                expected_efficiency,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
            int(row["predictor_rollouts"]) == expected_predictor_rollouts,
            math.isfinite(float(row["wall_time_seconds"])),
            float(row["wall_time_seconds"]) >= 0.0,
            bool(row.get("fixed_query_no_l1_prerequisite", False)) == expected_fixed_query,
        )
        if not all(checks):
            raise ContractError("evaluation raw metric/provenance recomputation failed")
        if condition in {"oracle_intent", "oracle_opposite_intent"}:
            supplied = target if condition == "oracle_intent" else opposite_color(target)
            routed = any(item.get("reached_goal") == supplied.value for item in trace)
            if bool(row.get("routing_reached_supplied_target", False)) != routed:
                raise ContractError("oracle routing reach differs from factual trace")


def validate_panel_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    roots: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    selected_baseline: str,
    panel_names: Sequence[str] | None = None,
) -> dict[str, int]:
    """Validate exact registered keys and recompute every scored raw metric."""

    panel_counts = _validate_panel_keys(
        rows,
        roots=roots,
        config=config,
        selected_baseline=selected_baseline,
        panel_names=panel_names,
    )
    _validate_scored_rows(rows, roots=roots, config=config)
    return panel_counts


def _formal_descriptive_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate regret and environment-dependent resources at the root unit."""

    teacher: dict[tuple[str, int, int, int], Mapping[str, Any]] = {}
    for row in rows:
        if row["condition"] != "bayes_teacher":
            continue
        key = (
            str(row["root_id"]),
            int(row["training_seed"]),
            int(row["target_index"]),
            int(row["level_index"]),
        )
        if key in teacher:
            raise ContractError("Bayes-teacher regret reference contains a duplicate row")
        teacher[key] = row

    exact: dict[tuple[str, str, int, int, int], list[tuple[float, float, float]]] = defaultdict(
        list
    )
    for row in rows:
        condition = str(row["condition"])
        if condition in {"oracle_intent", "oracle_opposite_intent"}:
            continue
        key = (
            str(row["root_id"]),
            int(row["training_seed"]),
            int(row["target_index"]),
            int(row["level_index"]),
        )
        reference = teacher.get(key)
        if reference is None or int(reference["source_seed"]) != int(row["source_seed"]):
            raise ContractError("exploration regret lacks a matched Bayes-teacher row")
        real_actions = max(1, len(_row_trace(row)))
        exact[(condition, key[0], key[1], key[2], key[3])].append(
            (
                float(row["steps"]) - float(reference["steps"]),
                float(row.get("predictor_rollouts", 0)) / real_actions,
                float(row.get("wall_time_seconds", 0.0)) / real_actions,
            )
        )

    paired: dict[tuple[str, str, int, int], dict[int, tuple[float, tuple[float, ...]]]] = (
        defaultdict(dict)
    )
    for (condition, root, training_seed, target_index, level_index), values in exact.items():
        rows_for_exact = np.asarray(values, dtype=np.float64)
        matching = [
            row
            for row in rows
            if str(row["condition"]) == condition
            and str(row["root_id"]) == root
            and int(row["training_seed"]) == training_seed
            and int(row["target_index"]) == target_index
            and int(row["level_index"]) == level_index
        ]
        weights = {float(row["target_weight"]) for row in matching}
        if len(weights) != 1:
            raise ContractError("descriptive metric target weight changed across repetitions")
        paired[(condition, root, training_seed, level_index)][target_index] = (
            next(iter(weights)),
            tuple(float(value) for value in rows_for_exact.mean(axis=0)),
        )

    root_seed: dict[tuple[str, str, int], list[tuple[float, ...]]] = defaultdict(list)
    for (condition, root, training_seed, _level), twins in paired.items():
        if set(twins) != {0, 1} or not math.isclose(
            twins[0][0] + twins[1][0], 1.0, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ContractError("descriptive metrics lack a weighted target-twin pair")
        root_seed[(condition, root, training_seed)].append(
            tuple(
                sum(weight * metrics[index] for weight, metrics in twins.values())
                for index in range(3)
            )
        )
    root_values: dict[tuple[str, str], list[tuple[float, ...]]] = defaultdict(list)
    for (condition, root, _seed), levels in root_seed.items():
        root_values[(condition, root)].append(
            tuple(float(value) for value in np.asarray(levels).mean(axis=0))
        )
    names = (
        "exploration_regret_actions",
        "predictor_rollouts_per_real_action",
        "wall_time_seconds_per_real_action",
    )
    by_condition: dict[str, Any] = {}
    conditions = sorted({condition for condition, _root in root_values})
    for condition in conditions:
        roots = {
            root: tuple(float(value) for value in np.asarray(seed_values).mean(axis=0))
            for (candidate, root), seed_values in root_values.items()
            if candidate == condition
        }
        by_condition[condition] = {
            "root_count": len(roots),
            "root_mean": {
                name: float(np.mean([value[index] for value in roots.values()]))
                for index, name in enumerate(names)
            },
        }
    return {
        "by_condition": by_condition,
        "aggregation": "repetition_then_context_weighted_twins_then_levels_then_seeds_then_roots",
        "resource_interpretation": "descriptive and environment-dependent; never a qualification gate",
        "oracle_routing_probes_excluded": True,
    }


def _registered_panel_descriptives(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    selected_baseline: str,
) -> dict[str, Any]:
    """Localize failures using the same estimand as each registered gate."""

    metric_specs = {
        "l1_discovery_auc": ("l1_discovery_auc", {1}),
        "l2_l5_efficiency": ("level_efficiency", {2, 3, 4, 5}),
        "l2_l5_success": ("success", {2, 3, 4, 5}),
    }
    summaries: dict[str, Any] = {}
    root_values: dict[tuple[str, str, str], dict[str, float]] = {}
    panel_rows_by_name: dict[str, list[Mapping[str, Any]]] = {}
    for panel in sorted({str(row["panel"]) for row in rows}):
        panel_rows = [row for row in rows if str(row["panel"]) == panel]
        panel_rows_by_name[panel] = panel_rows
        by_condition: dict[str, Any] = {}
        for condition in sorted({str(row["condition"]) for row in panel_rows}):
            condition_rows = [row for row in panel_rows if str(row["condition"]) == condition]
            metrics: dict[str, Any] = {}
            for label, (field, levels) in metric_specs.items():
                available = [row for row in condition_rows if int(row["level_index"]) in levels]
                if not available:
                    continue
                values = _root_metric(
                    available,
                    condition=condition,
                    metric=field,
                    levels=levels,
                )
                if not values:
                    continue
                root_values[(panel, condition, label)] = values
                metrics[label] = {
                    "estimate": float(np.mean(list(values.values()))),
                    "roots": len(values),
                }
            by_condition[condition] = metrics
        summaries[panel] = {"by_condition": by_condition}

    gate_specs = {
        "l1_exploration": ("carry_all", selected_baseline, "l1_discovery_auc"),
        "context_prior": ("carry_all", "context_blind", "l1_discovery_auc"),
        "cross_level_carry": ("carry_all", "level_reset", "l2_l5_efficiency"),
        "cross_layout_history": (
            "same_target_donor",
            "level_reset",
            "l2_l5_efficiency",
        ),
    }
    gate_values: dict[tuple[str, str], dict[str, float]] = {}
    for panel in panel_rows_by_name:
        for gate, (left_condition, right_condition, metric) in gate_specs.items():
            left = root_values.get((panel, left_condition, metric))
            right = root_values.get((panel, right_condition, metric))
            if left is None or right is None:
                continue
            if set(left) != set(right):
                raise ContractError("one diagnostic panel changed a gate root denominator")
            gate_values[(panel, gate)] = {root: left[root] - right[root] for root in left}

    def opposite_gate(panel_rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        relevant = [
            row
            for row in panel_rows
            if row["condition"] in {"carry_all", "opposite_history"}
            and int(row["level_index"]) == 2
        ]
        if not relevant or {str(row["condition"]) for row in relevant} != {
            "carry_all",
            "opposite_history",
        }:
            return {}
        indexed: dict[tuple[str, int, int, str], Mapping[str, Any]] = {}
        for row in relevant:
            key = (
                str(row["root_id"]),
                int(row["training_seed"]),
                int(row["target_index"]),
                str(row["condition"]),
            )
            if key in indexed:
                raise ContractError("diagnostic opposite estimand contains a duplicate row")
            indexed[key] = row
        by_seed: dict[tuple[str, int], dict[int, tuple[float, float]]] = defaultdict(dict)
        identities = {(root, seed, target) for root, seed, target, _ in indexed}
        for root, seed, target_index in identities:
            carry = indexed.get((root, seed, target_index, "carry_all"))
            opposite = indexed.get((root, seed, target_index, "opposite_history"))
            if carry is None or opposite is None:
                raise ContractError("diagnostic opposite estimand lacks its exact pair")
            target = TargetColor(str(carry["target_color"]))
            value = float(
                carry.get("first_reached_color") == target.value
                and opposite.get("first_reached_color") == opposite_color(target).value
            )
            by_seed[(root, seed)][target_index] = (
                float(carry["target_weight"]),
                value,
            )
        by_root: dict[str, list[float]] = defaultdict(list)
        for (root, _seed), twins in by_seed.items():
            if set(twins) != {0, 1} or not math.isclose(
                sum(weight for weight, _ in twins.values()), 1.0, abs_tol=1e-9
            ):
                raise ContractError("diagnostic opposite estimand lacks weighted twins")
            by_root[root].append(sum(weight * value for weight, value in twins.values()))
        return {root: float(np.mean(values)) for root, values in by_root.items()}

    for panel, panel_rows in panel_rows_by_name.items():
        values = opposite_gate(panel_rows)
        if values:
            gate_values[(panel, "opposite_direction")] = values
        summaries[panel]["gate_estimands"] = {
            gate: {
                "estimate": float(np.mean(list(root_metric.values()))),
                "roots": len(root_metric),
            }
            for (candidate, gate), root_metric in gate_values.items()
            if candidate == panel
        }

    resamples = int(config["statistics"]["bootstrap_resamples"])
    bootstrap_seed = int(config["statistics"]["bootstrap_seed"])

    def contrast(
        left: str,
        right: str,
        *,
        seed_offset: int,
        paired: bool,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for metric_offset, gate in enumerate(gate_specs | {"opposite_direction": ()}):
            left_values = gate_values.get((left, gate), {})
            right_values = gate_values.get((right, gate), {})
            if not left_values or not right_values:
                continue
            if paired:
                if set(left_values) != set(right_values):
                    raise ContractError("paired localization panels changed the root denominator")
                values = np.asarray(
                    [left_values[root] - right_values[root] for root in sorted(left_values)],
                    dtype=np.float64,
                )
                estimate = float(values.mean())
                rng = np.random.default_rng(bootstrap_seed + seed_offset + metric_offset)
                draws = np.asarray(
                    [
                        rng.choice(values, size=len(values), replace=True).mean()
                        for _ in range(resamples)
                    ],
                    dtype=np.float64,
                )
            else:
                estimate = float(
                    np.mean(list(left_values.values())) - np.mean(list(right_values.values()))
                )
                left_array = np.asarray(list(left_values.values()), dtype=np.float64)
                right_array = np.asarray(list(right_values.values()), dtype=np.float64)
                rng = np.random.default_rng(bootstrap_seed + seed_offset + metric_offset)
                draws = np.asarray(
                    [
                        rng.choice(left_array, size=len(left_array), replace=True).mean()
                        - rng.choice(right_array, size=len(right_array), replace=True).mean()
                        for _ in range(resamples)
                    ],
                    dtype=np.float64,
                )
            if abs(estimate) < 1e-15:
                estimate = 0.0
            draws[np.abs(draws) < 1e-15] = 0.0
            low, high = np.quantile(draws, (0.025, 0.975))
            result[gate] = {
                "estimate": estimate,
                "ci95": [float(low), float(high)],
                "left_roots": len(left_values),
                "right_roots": len(right_values),
                "paired": paired,
            }
        return result

    return {
        "by_panel": summaries,
        "contrasts": {
            "real_minus_predicted": contrast(
                "real_next_localization",
                "formal_confirmation",
                seed_offset=100,
                paired=True,
            ),
            "c_id_minus_c_compose": contrast(
                "c_id_diagnostic",
                "formal_confirmation",
                seed_offset=200,
                paired=False,
            ),
        },
        "aggregation": "gate contrast within root after repetition/context-twin/seed aggregation",
        "contrast_definition": "difference_in_same_registered_gate_estimand",
        "qualification_role": "descriptive_only",
    }


def _directional_indicator(row: Mapping[str, Any], *, opposite: bool) -> float:
    target = TargetColor(str(row["target_color"]))
    wanted = opposite_color(target) if opposite else target
    return float(row.get("first_reached_color") == wanted.value)


def _derived_reversal_coverage(
    roots: Sequence[Mapping[str, Any]], *, config: Mapping[str, Any]
) -> bool:
    relations: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for root in roots:
        triple = tuple(
            str(root["factor_triple"][key])
            for key in ("topology", "probe_cost_direction", "button_position")
        )
        posterior = context_prior(str(root["context_motif"]))
        for level in root["levels"]:
            layout = layout_from_dict(level["layout"])
            relation = prior_relation(layout, posterior)
            if relation == "prior_reversal":
                direction = classify_probe_cost(layout)
                if direction is ProbeCostType.SYMMETRIC:
                    return False
                nearest = 0 if direction is ProbeCostType.GREEN_CHEAPER else 1
                q = teacher_intent_q(layout, initial_state(layout), posterior)
                if abs(q[0] - q[1]) <= 1e-9 or int(q[1] > q[0]) == nearest:
                    return False
            relations[triple][relation] += 1
    expected = set(composition_triples(config, "C-Compose"))
    if set(relations) != expected:
        return False
    for triple, counts in relations.items():
        if ProbeCostType(triple[1]) is not ProbeCostType.SYMMETRIC and (
            counts["prior_aligned"] <= 0 or counts["prior_reversal"] <= 0
        ):
            return False
    return bool(relations)


def score_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    roots: Sequence[Mapping[str, Any]],
    selected_baseline: str,
    config: Mapping[str, Any],
    source_qualified: bool,
    positive_control_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    if selected_baseline not in BASELINES:
        raise ContractError("confirmation requires the frozen selection baseline")
    validate_panel_grid(
        rows,
        roots=roots,
        config=config,
        selected_baseline=selected_baseline,
    )
    formal = [
        row
        for row in rows
        if row["split"] == "confirmation"
        and row["composition_cell"] == "C-Compose"
        and row["successor_mode"] == "predicted"
        and row["view"] == "canonical"
    ]
    formal_roots = [
        root
        for root in roots
        if root["split"] == "confirmation" and root["composition_cell"] == "C-Compose"
    ]
    root_ids = {str(root["root_id"]) for root in formal_roots}
    expected_formal_roots = int(
        config["data"]["splits"]["confirmation"]["composition_cells"]["C-Compose"]
    )
    if len(root_ids) != expected_formal_roots:
        raise ContractError(
            "formal score manifest does not contain the fixed confirmation denominator"
        )
    formal_descriptive = _formal_descriptive_metrics(formal)
    panel_descriptive = _registered_panel_descriptives(
        rows, config=config, selected_baseline=selected_baseline
    )
    strata = {root: "C-Compose" for root in root_ids}
    seed = int(config["statistics"]["bootstrap_seed"])
    resamples = int(config["statistics"]["bootstrap_resamples"])

    def metric(
        condition: str, name: str, levels: set[int], omit: int | None = None
    ) -> dict[str, float]:
        value = _root_metric(
            formal, condition=condition, metric=name, levels=levels, omit_seed=omit
        )
        if set(value) != root_ids:
            raise ContractError(f"{condition}/{name} does not retain the formal root denominator")
        return value

    comparisons = {
        "l1_exploration": paired_root_bootstrap(
            metric("carry_all", "l1_discovery_auc", {1}),
            metric(selected_baseline, "l1_discovery_auc", {1}),
            strata,
            resamples=resamples,
            seed=seed + 1,
        ),
        "context_prior": paired_root_bootstrap(
            metric("carry_all", "l1_discovery_auc", {1}),
            metric("context_blind", "l1_discovery_auc", {1}),
            strata,
            resamples=resamples,
            seed=seed + 2,
        ),
        "cross_level_carry": paired_root_bootstrap(
            metric("carry_all", "level_efficiency", {2, 3, 4, 5}),
            metric("level_reset", "level_efficiency", {2, 3, 4, 5}),
            strata,
            resamples=resamples,
            seed=seed + 3,
        ),
    }
    donor = metric("same_target_donor", "level_efficiency", {2, 3, 4, 5})
    reset = metric("level_reset", "level_efficiency", {2, 3, 4, 5})
    donor_map = same_target_donor_map(formal_roots)
    comparisons["cross_layout_history"] = donor_dyad_bootstrap(
        {root: donor[root] - reset[root] for root in root_ids},
        donor_map,
        resamples=resamples,
        seed=seed + 4,
    )
    opposite_rows = [
        row
        for row in formal
        if row["condition"] == "opposite_history" and int(row["level_index"]) == 2
    ]
    oracle_scope = _condition_levels(config, "oracle_intent")
    if (
        oracle_scope != _condition_levels(config, "oracle_opposite_intent")
        or len(oracle_scope) != 1
    ):
        raise ContractError("oracle intent controls must share one fixed registered level")
    oracle_level = oracle_scope[0]
    oracle_rows = [
        row
        for row in formal
        if row["condition"] in {"oracle_intent", "oracle_opposite_intent"}
        and int(row["level_index"]) == oracle_level
    ]
    expected_oracle_rows = len(root_ids) * 2 * len(config["training"]["seeds"]) * 2
    oracle_fixed_l2 = bool(
        len(oracle_rows) == expected_oracle_rows
        and all(
            int(row["level_index"]) == oracle_level
            and row.get("fixed_query_no_l1_prerequisite") is True
            for row in oracle_rows
        )
    )

    def paired_joint_root(
        first_condition: str,
        second_condition: str,
        *,
        first_opposite: bool,
        second_opposite: bool,
        require_any_reach: bool = False,
        omit_training_seed: int | None = None,
        level_index: int = 2,
    ) -> dict[str, float]:
        indexed: dict[tuple[str, int, int, str], Mapping[str, Any]] = {}
        for row in formal:
            if (
                row["condition"] not in {first_condition, second_condition}
                or int(row["level_index"]) != level_index
                or (
                    omit_training_seed is not None
                    and int(row["training_seed"]) == omit_training_seed
                )
            ):
                continue
            key = (
                str(row["root_id"]),
                int(row["training_seed"]),
                int(row["target_index"]),
                str(row["condition"]),
            )
            if key in indexed:
                raise ContractError("directional pair contains duplicate exact rows")
            indexed[key] = row
        by_root_seed: dict[tuple[str, int], dict[int, tuple[float, float]]] = defaultdict(dict)

        def reached(row: Mapping[str, Any], opposite: bool) -> bool:
            target_color = TargetColor(str(row["target_color"]))
            wanted = opposite_color(target_color) if opposite else target_color
            if require_any_reach:
                return any(item.get("reached_goal") == wanted.value for item in _row_trace(row))
            return row.get("first_reached_color") == wanted.value

        identities = {(root, seed, target) for root, seed, target, _ in indexed}
        for root, training_seed, target_index in identities:
            first = indexed.get((root, training_seed, target_index, first_condition))
            second = indexed.get((root, training_seed, target_index, second_condition))
            if first is None or second is None:
                raise ContractError("directional positive/control pair is incomplete")
            if int(first["source_seed"]) != int(second["source_seed"]):
                raise ContractError("directional pair is not source-seed matched")
            value = float(reached(first, first_opposite) and reached(second, second_opposite))
            by_root_seed[(root, training_seed)][target_index] = (
                float(first["target_weight"]),
                value,
            )
        result: dict[str, list[float]] = defaultdict(list)
        for (root, _training_seed), twins in by_root_seed.items():
            if set(twins) != {0, 1} or not math.isclose(
                sum(weight for weight, _ in twins.values()), 1.0, abs_tol=1e-9
            ):
                raise ContractError("directional pair lacks weighted target twins")
            result[root].append(sum(weight * value for weight, value in twins.values()))
        return {root: float(np.mean(values)) for root, values in result.items()}

    opposite_point = paired_joint_root(
        "carry_all",
        "opposite_history",
        first_opposite=False,
        second_opposite=True,
    )
    zero = {root: 0.0 for root in root_ids}
    comparisons["opposite_direction"] = paired_root_bootstrap(
        opposite_point,
        zero,
        strata,
        resamples=resamples,
        seed=seed + 5,
    )
    oracle_flip = paired_joint_root(
        "oracle_intent",
        "oracle_opposite_intent",
        first_opposite=False,
        second_opposite=True,
        level_index=oracle_level,
    )
    oracle_reach = paired_joint_root(
        "oracle_intent",
        "oracle_opposite_intent",
        first_opposite=False,
        second_opposite=True,
        require_any_reach=True,
        level_index=oracle_level,
    )
    required_receipt = {
        "pre_evidence_invariance",
        "frozen_source_before_after",
        "predicted_candidates_never_write_history",
        "exact_action_replay",
        "frozen_score_provenance",
        "context_blind_low_level_pairing",
    }
    if set(positive_control_receipt) < required_receipt:
        raise ContractError("positive-control receipt is incomplete")
    receipt_pass = {
        key: positive_control_receipt.get(key) is True for key in sorted(required_receipt)
    }
    reversal_ok = _derived_reversal_coverage(
        [
            root
            for root in roots
            if root["split"] == "confirmation" and root["composition_cell"] == "C-Compose"
        ],
        config=config,
    )
    thresholds = config["qualification"]["thresholds"]
    if thresholds["comparison"] != "strictly_greater_than":
        raise ContractError("qualification comparison direction changed")
    positive_thresholds = thresholds["positive_control_ci_lower"]
    gate_thresholds = thresholds["gate_ci_lower"]
    loso_thresholds = thresholds["leave_one_seed_out_point"]
    positive = {
        "source": bool(source_qualified),
        "solvability": all(
            bool(row["success"]) for row in formal if row["condition"] == "clairvoyant_oracle"
        ),
        "teacher_headroom": paired_root_bootstrap(
            metric("bayes_teacher", "l1_discovery_auc", {1}),
            metric(selected_baseline, "l1_discovery_auc", {1}),
            strata,
            resamples=resamples,
            seed=seed + 6,
        ),
        "oracle_intent_directional_flip_ceiling": paired_root_bootstrap(
            oracle_flip,
            zero,
            strata,
            resamples=resamples,
            seed=seed + 7,
        ),
        "oracle_intent_pair_routing_reach": paired_root_bootstrap(
            oracle_reach,
            zero,
            strata,
            resamples=resamples,
            seed=seed + 8,
        ),
        "oracle_fixed_l2_no_l1_prerequisite": oracle_fixed_l2,
        "pre_evidence_invariance": receipt_pass["pre_evidence_invariance"],
        "derived_reversal_coverage": reversal_ok,
        "frozen_source": receipt_pass["frozen_source_before_after"],
        "predicted_candidates_never_write_history": receipt_pass[
            "predicted_candidates_never_write_history"
        ],
        "exact_action_replay": receipt_pass["exact_action_replay"],
        "frozen_score_provenance": receipt_pass["frozen_score_provenance"],
        "context_blind_low_level_pairing": receipt_pass["context_blind_low_level_pairing"],
    }
    positive_checks = {
        "source": bool(positive["source"]),
        "solvability": bool(positive["solvability"]),
        "teacher_headroom": positive["teacher_headroom"]["ci95"][0]
        > float(positive_thresholds["teacher_headroom"]),
        "oracle_intent_directional_flip_ceiling": positive[
            "oracle_intent_directional_flip_ceiling"
        ]["ci95"][0]
        > float(positive_thresholds["oracle_intent_directional_flip_ceiling"]),
        "oracle_intent_pair_routing_reach": positive["oracle_intent_pair_routing_reach"]["ci95"][0]
        > float(positive_thresholds["oracle_intent_pair_routing_reach"]),
        "oracle_fixed_l2_no_l1_prerequisite": bool(positive["oracle_fixed_l2_no_l1_prerequisite"]),
        "derived_reversal_coverage": bool(reversal_ok),
        **receipt_pass,
    }
    positive_pass = all(positive_checks.values())
    gates = {
        name: comparisons[name]["ci95"][0] > float(gate_thresholds[name])
        for name in gate_thresholds
    }
    loso: dict[str, Any] = {}
    trained_seeds = [int(value) for value in config["training"]["seeds"]]
    for omitted in trained_seeds:
        points = {
            "l1_exploration": float(
                np.mean(list(metric("carry_all", "l1_discovery_auc", {1}, omitted).values()))
            )
            - float(
                np.mean(list(metric(selected_baseline, "l1_discovery_auc", {1}, omitted).values()))
            ),
            "context_prior": float(
                np.mean(list(metric("carry_all", "l1_discovery_auc", {1}, omitted).values()))
            )
            - float(
                np.mean(list(metric("context_blind", "l1_discovery_auc", {1}, omitted).values()))
            ),
            "cross_level_carry": float(
                np.mean(
                    list(metric("carry_all", "level_efficiency", {2, 3, 4, 5}, omitted).values())
                )
            )
            - float(
                np.mean(
                    list(metric("level_reset", "level_efficiency", {2, 3, 4, 5}, omitted).values())
                )
            ),
        }
        # Donor and opposite conditions are recomputed with the same omitted seed.
        donor_o = metric("same_target_donor", "level_efficiency", {2, 3, 4, 5}, omitted)
        reset_o = metric("level_reset", "level_efficiency", {2, 3, 4, 5}, omitted)
        points["cross_layout_history"] = float(
            np.mean([donor_o[root] - reset_o[root] for root in root_ids])
        )
        # Direction LOSO is represented in raw source-seed rows; recompute directly.
        opp_loso = paired_joint_root(
            "carry_all",
            "opposite_history",
            first_opposite=False,
            second_opposite=True,
            omit_training_seed=omitted,
        )
        points["opposite_direction"] = float(np.mean(list(opp_loso.values())))
        passes = {key: value > float(loso_thresholds[key]) for key, value in points.items()}
        loso[str(omitted)] = {
            "estimates": points,
            "passes": passes,
            "all_pass": all(passes.values()),
        }
    loso_pass = all(value["all_pass"] for value in loso.values())
    if not source_qualified or not receipt_pass["frozen_source_before_after"]:
        status = "source_not_qualified"
    elif not positive_pass:
        status = "exploration_assay_indeterminate"
    elif not all(gates.values()) or not loso_pass:
        status = "metaexploration_not_qualified"
    else:
        status = "metaexploration_qualified_for_v5"
    return {
        "fixed_denominator": {
            "formal_roots": len(root_ids),
            "target_twins_per_root": 2,
            "levels_per_root": 5,
            "trained_seeds": 5,
            "all_missing_failed_rows_retained": True,
        },
        "selected_non_learning_baseline": selected_baseline,
        "comparisons": comparisons,
        "positive_controls": positive,
        "positive_control_passes": positive_checks,
        "positive_controls_passed": positive_pass,
        "gates": gates,
        "leave_one_seed_out": loso,
        "leave_one_seed_out_passed": loso_pass,
        "qualified": status == "metaexploration_qualified_for_v5",
        "status": status,
        "descriptive": {
            "opposite_rows": len(opposite_rows),
            "oracle_intent_rows": len(oracle_rows),
            "regret_and_resources": formal_descriptive,
            "registered_panel_localization": panel_descriptive,
        },
    }
