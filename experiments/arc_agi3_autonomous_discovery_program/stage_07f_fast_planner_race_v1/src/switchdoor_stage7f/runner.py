"""Lightweight prefix-trie execution for F0/F1/F2.

The core owns planning and environment actions.  The server adapter owns only
the frozen stack operations.  Predicted latents stay opaque/on-device and are
not copied to CPU or hashed per node.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from switchdoor_stage7.controller import RealHistoryGuard, RealTransition
from switchdoor_stage7p.model_manifest import mean4_stack_sha256, validate_model_manifest
from switchdoor_stage7p.online import (
    AspirationHistoryState,
    OnlineErrorGateState,
    RealActionObservation,
)
from switchdoor_stage7p.planner import (
    ModelOutputError,
    NodeValue,
    PlanResult,
    apply_registered_guard,
    plan_action,
    plan_exhaustive_mean4,
)
from switchdoor_stage7p.runner import LoadedStackIdentity, validate_loaded_stack_identity
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb
from switchdoor_three_level.solver import shortest_plan

from .config import PROTOCOL_ID
from .contracts import ContractError, InfrastructureError, canonical_sha256
from .design import validate_roster
from .population import (
    validate_exclusion_union,
    validate_population_commitment,
    validate_root_plan,
    validate_snapshot_manifest,
)
from .screening import run_snapshot_methods

TRACE_SCHEMA = "switchdoor-stage7f-light-episode-trace-v1"
DECISION_SCHEMA = "switchdoor-stage7f-light-decision-v1"


def _fail(message: str) -> None:
    raise ContractError(message)


@dataclass(frozen=True, slots=True)
class FastLatent:
    """Opaque device handle; only fresh real encodings expose a CPU audit view."""

    handle: Any
    real_audit_array: np.ndarray | None = None


class FastFrozenStack(Protocol):
    """Minimal server implementation; every ``advance`` is exactly one P0 edge."""

    @property
    def identity(self) -> LoadedStackIdentity | Mapping[str, Any]: ...

    def encode_rgb(self, rgb: bytes) -> FastLatent: ...

    def advance(self, parent_latent: FastLatent, action: int, typed_rule: int) -> FastLatent: ...

    def readout_members(
        self, latent: FastLatent, typed_rule: int
    ) -> tuple[float, float, float, float]: ...

    def normalized_rms_error(self, predicted: FastLatent, observed: FastLatent) -> float: ...


class FastRuntimeAdapter(Protocol):
    def load_frozen_mean4_stack(self, base_family_id: str) -> FastFrozenStack: ...


def _real_latent(value: Any, *, label: str) -> FastLatent:
    if not isinstance(value, FastLatent) or not isinstance(value.real_audit_array, np.ndarray):
        raise ModelOutputError(f"{label} is not a FastLatent with a NumPy real audit view")
    array = value.real_audit_array
    if array.size == 0 or array.dtype.kind not in {"f", "i", "u"}:
        raise ModelOutputError(f"{label} audit view is empty or non-numeric")
    try:
        finite = bool(np.isfinite(array).all())
    except (TypeError, ValueError) as exc:
        raise ModelOutputError(f"{label} audit view cannot be validated") from exc
    if not finite:
        raise ModelOutputError(f"{label} audit view is non-finite")
    return value


def _member_costs(value: Sequence[float]) -> tuple[float, float, float, float]:
    if isinstance(value, (str, bytes)) or len(value) != 4:
        raise ModelOutputError("frozen readout did not return four costs")
    costs = tuple(float(item) for item in value)
    if any(not math.isfinite(item) for item in costs):
        raise ModelOutputError("frozen readout returned a non-finite cost")
    return costs  # type: ignore[return-value]


def reference_normalized_rms_error(
    predicted_array: np.ndarray, observed_array: np.ndarray
) -> float:
    """Exact Stage 7P online-gate formula for adapter conformance tests only."""

    if not isinstance(predicted_array, np.ndarray) or not isinstance(observed_array, np.ndarray):
        raise ModelOutputError("normalized RMS reference inputs must be NumPy arrays")
    if predicted_array.shape != observed_array.shape or predicted_array.size == 0:
        raise ModelOutputError("normalized RMS reference inputs have different/empty shapes")
    try:
        predicted = predicted_array.astype(np.float64)
        observed = observed_array.astype(np.float64)
        if not np.isfinite(predicted).all() or not np.isfinite(observed).all():
            raise ModelOutputError("normalized RMS reference input is non-finite")
        numerator = float(np.sqrt(np.mean(np.square(predicted - observed))))
        denominator = max(float(np.sqrt(np.mean(np.square(observed)))), 1e-6)
        value = numerator / denominator
    except (FloatingPointError, TypeError, ValueError) as exc:
        raise ModelOutputError("normalized RMS reference calculation failed") from exc
    if not math.isfinite(value) or value < 0:
        raise ModelOutputError("normalized RMS reference result is invalid")
    return value


class PrefixTrieProvider:
    """Non-enumerable one-edge physical cache under one current real latent."""

    def __init__(self, stack: FastFrozenStack, current: FastLatent, typed_rule: int):
        self._stack = stack
        self._typed_rule = typed_rule
        self._latents: dict[tuple[int, ...], FastLatent] = {(): current}
        self._values: dict[tuple[int, ...], NodeValue] = {}
        self._model_errors: dict[tuple[int, ...], str] = {}
        self.physical_edge_count = 0
        self.readout_count = 0

    def __call__(self, sequence: tuple[int, ...]) -> NodeValue:
        if not sequence or any(
            not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < 5
            for action in sequence
        ):
            _fail("planner requested a malformed action prefix")
        if sequence in self._model_errors:
            raise ModelOutputError(self._model_errors[sequence])
        if sequence in self._values:
            return self._values[sequence]
        parent = sequence[:-1]
        if parent not in self._latents:
            _fail("inherited planner violated prefix-closed evaluation")
        try:
            self.physical_edge_count += 1
            child = self._stack.advance(self._latents[parent], sequence[-1], self._typed_rule)
            if not isinstance(child, FastLatent):
                raise ModelOutputError("P0 advance returned a malformed latent handle")
            self.readout_count += 1
            costs = _member_costs(self._stack.readout_members(child, self._typed_rule))
        except InfrastructureError:
            raise
        except ModelOutputError as exc:
            reason = str(exc)[:240]
            self._model_errors[sequence] = reason
            raise ModelOutputError(reason) from exc
        except (FloatingPointError, TypeError, ValueError) as exc:
            reason = "server adapter returned a malformed predicted node"
            self._model_errors[sequence] = reason
            raise ModelOutputError(reason) from exc
        self._latents[sequence] = child
        value = NodeValue(sequence, costs)
        self._values[sequence] = value
        return value

    def predicted_latent(self, sequence: tuple[int, ...]) -> FastLatent | None:
        return self._latents.get(sequence)


def _failure_plan(method_id: str, reason: str) -> PlanResult:
    return PlanResult(
        method_id=method_id,
        selected_action=0,
        ranked_actions=(0, 1, 2, 3, 4),
        first_action_scores=(math.inf,) * 5,
        selected_sequence=(0,),
        logical_node_count=0,
        query_trace_sha256=canonical_sha256([]),
        model_output_failure=True,
        fallback_action_used=True,
        failure_reason=reason[:240],
    )


def _plan(
    method_id: str,
    provider: PrefixTrieProvider,
    *,
    planner_seed: int,
    error_state: OnlineErrorGateState,
    aspiration_state: AspirationHistoryState,
    current_rgb_sha256: str,
) -> PlanResult:
    if method_id == "online_error_gate_h1_h3":
        return plan_exhaustive_mean4(
            provider,
            horizon=error_state.horizon(threshold=0.20, window=4),
            method_id=method_id,
        )
    if method_id == "aspiration_history_h3":
        plan = plan_exhaustive_mean4(provider, horizon=3, method_id=method_id)
        hard, soft = aspiration_state.constraints(current_rgb_sha256)
        return apply_registered_guard(plan, hard_masked_actions=hard, soft_penalties=soft)
    return plan_action(method_id, provider, seed=planner_seed)


def _guard_payload(value: Any) -> dict[str, Any]:
    return {
        "native_selected_action": value.ranked_actions[0],
        "selected_action": value.selected_action,
        "masked_actions": list(value.masked_actions),
        "relaxation": value.relaxation,
    }


def _world_state(value: Mapping[str, Any]) -> WorldState:
    if set(value) != {"agent", "doors", "terminated"}:
        _fail("private snapshot world state is malformed")
    agent = value.get("agent")
    doors = value.get("doors")
    if (
        not isinstance(agent, list)
        or len(agent) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) for item in agent)
        or not isinstance(doors, Mapping)
        or set(doors) != {"red", "blue"}
        or any(doors[color] not in {"open", "closed"} for color in doors)
        or not isinstance(value.get("terminated"), bool)
    ):
        _fail("private snapshot world-state fields are invalid")
    return WorldState(
        agent=(agent[0], agent[1]),
        red_door_open=doors["red"] == "open",
        blue_door_open=doors["blue"] == "open",
        terminated=value["terminated"],
    )


@dataclass(frozen=True, slots=True)
class F0Batch:
    rows: tuple[dict[str, Any], ...]
    compute: dict[str, Any]


class FastScreenRunner:
    """Run one atomic F0 snapshot and return nine rows plus lightweight compute."""

    def __init__(
        self,
        *,
        snapshot_manifest: Mapping[str, Any],
        root_plan: Mapping[str, Any],
        exclusion_union: Mapping[str, Any],
        population_commitment: Mapping[str, Any],
        model_manifest: Mapping[str, Any],
        runtime: FastRuntimeAdapter,
    ) -> None:
        self.model = validate_model_manifest(model_manifest)
        self.union = validate_exclusion_union(exclusion_union)
        self.plan = validate_root_plan(root_plan, exclusion_union=self.union)
        self.snapshots = validate_snapshot_manifest(
            snapshot_manifest, root_plan=self.plan, exclusion_union=self.union
        )
        validate_population_commitment(
            population_commitment,
            root_plan=self.plan,
            snapshot_manifest=self.snapshots,
            exclusion_union=self.union,
            model_manifest=self.model,
        )
        self.runtime = runtime
        self._roots = {row["root_id"]: row for row in self.plan["development_roots"]}
        self._snapshots = {row["snapshot_id"]: row for row in self.snapshots["snapshots"]}
        self._stack: FastFrozenStack | None = None

    def _loaded_stack(self) -> FastFrozenStack:
        if self._stack is None:
            stack = self.runtime.load_frozen_mean4_stack("c0")
            validate_loaded_stack_identity(
                stack.identity, model_manifest=self.model, base_family_id="c0"
            )
            self._stack = stack
        return self._stack

    def run_snapshot(self, snapshot_id: str) -> F0Batch:
        if snapshot_id not in self._snapshots:
            _fail("requested F0 snapshot is not registered")
        snapshot = self._snapshots[snapshot_id]
        root = self._roots[snapshot["root_id"]]
        spec = WorldSpec.from_grid(root[f"{snapshot['level_id'].lower()}_materialized_rows"])
        state = _world_state(snapshot["world_state"])
        rgb = render_rgb(spec, state, load_environment_config()["render"])
        stack = self._loaded_stack()
        mapping = SwitchMapping(snapshot["mapping"])
        typed_rule = 0 if mapping is SwitchMapping.SAME_COLOR else 1
        started = time.monotonic()
        encoder_failure = False
        try:
            current = _real_latent(stack.encode_rgb(rgb), label="F0 real latent")
            trie = PrefixTrieProvider(stack, current, typed_rule)
            provider = trie
        except InfrastructureError:
            raise
        except (ModelOutputError, FloatingPointError, TypeError, ValueError) as exc:
            encoder_failure = True

            def failed_provider(_sequence: tuple[int, ...], reason: str = str(exc)) -> NodeValue:
                raise ModelOutputError(f"F0 encoder output invalid: {reason}")

            trie = None
            provider = failed_provider  # type: ignore[assignment]
        public = {
            key: snapshot[key] for key in ("snapshot_id", "root_id", "mapping", "level_id", "rank")
        }
        rows = run_snapshot_methods(
            snapshot_identity=public,
            exact_action_costs=snapshot["exact_action_costs"],
            provider=provider,
            model_manifest=self.model,
        )
        return F0Batch(
            rows=tuple(rows),
            compute={
                "schema": "switchdoor-stage7f-f0-compute-row-v1",
                "snapshot_id": snapshot_id,
                "encoder_call_count": 1,
                "encoder_model_output_failure": encoder_failure,
                "physical_predictor_edge_count": trie.physical_edge_count if trie else 0,
                "physical_readout_count": trie.readout_count if trie else 0,
                "wall_time_seconds": time.monotonic() - started,
            },
        )

    def iter_registered_batches(self):
        for snapshot in self.snapshots["snapshots"]:
            yield self.run_snapshot(snapshot["snapshot_id"])


class EpisodeRunner:
    """Run the prebuilt F1 or F2 roster with lightweight replayable traces."""

    def __init__(
        self,
        *,
        phase: str,
        roster: Mapping[str, Any],
        root_plan: Mapping[str, Any],
        population_commitment: Mapping[str, Any],
        model_manifest: Mapping[str, Any],
        family_lock: Mapping[str, Any],
        top2_lock: Mapping[str, Any] | None = None,
        runtime: FastRuntimeAdapter,
    ) -> None:
        self.phase = phase
        self.roster = validate_roster(
            roster,
            phase=phase,
            root_plan=root_plan,
            population_commitment=population_commitment,
            model_manifest=model_manifest,
            family_lock=family_lock,
            top2_lock=top2_lock,
        )
        self.model = validate_model_manifest(model_manifest)
        if (
            self.roster["model_manifest_sha256"] != self.model["model_manifest_sha256"]
            or self.roster["population_commitment_sha256"]
            != population_commitment.get("population_commitment_sha256")
            or root_plan.get("root_plan_sha256") != population_commitment.get("root_plan_sha256")
        ):
            _fail("episode runner artifacts do not cross-bind")
        split = "development_roots" if phase == "f1" else "confirmation_roots"
        roots = root_plan.get(split)
        if not isinstance(roots, list):
            _fail("episode runner root split is malformed")
        self._roots = {row["root_id"]: row for row in roots}
        if set(self._roots) != {row["root_id"] for row in self.roster["rows"]}:
            _fail("episode roster and precommitted root split differ")
        self.runtime = runtime
        self._rows = {row["row_id"]: row for row in self.roster["rows"]}
        self._stack: FastFrozenStack | None = None

    def _loaded_stack(self) -> FastFrozenStack:
        if self._stack is None:
            stack = self.runtime.load_frozen_mean4_stack("c0")
            validate_loaded_stack_identity(
                stack.identity, model_manifest=self.model, base_family_id="c0"
            )
            self._stack = stack
        return self._stack

    def run_row(self, row_id: str) -> dict[str, Any]:
        if row_id not in self._rows:
            _fail("requested episode row is not registered")
        row = self._rows[row_id]
        root = self._roots[row["root_id"]]
        stack = self._loaded_stack()
        if row["execution_stack_sha256"] != mean4_stack_sha256(self.model, "c0"):
            _fail("roster execution stack differs from the frozen model manifest")
        mapping = SwitchMapping(row["mapping"])
        rule = Rule(mapping)
        typed_rule = 0 if mapping is SwitchMapping.SAME_COLOR else 1
        render_config = load_environment_config()["render"]
        started = time.monotonic()
        levels = []
        for level_id in ("L2", "L3"):
            spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
            oracle = shortest_plan(spec, rule)
            if oracle is None or not oracle:
                _fail("precommitted episode root is not solvable")
            cap = 3 * len(oracle)
            state = initial_state(spec)
            rgb = render_rgb(spec, state, render_config)
            rgb_sha = hashlib.sha256(rgb).hexdigest()
            guard = RealHistoryGuard()
            error_state = OnlineErrorGateState()
            aspiration_state = AspirationHistoryState()
            decisions: list[dict[str, Any]] = []
            try:
                current: FastLatent | None = _real_latent(
                    stack.encode_rgb(rgb), label="fresh real latent"
                )
                encoder_error: str | None = None
            except InfrastructureError:
                raise
            except (ModelOutputError, FloatingPointError, TypeError, ValueError) as exc:
                current = None
                encoder_error = f"ENCODER_OUTPUT_INVALID: {exc}"[:240]
            for decision_index in range(cap):
                trie: PrefixTrieProvider | None = None
                if current is None:
                    plan = _failure_plan(row["method_id"], encoder_error or "encoder error")
                else:
                    trie = PrefixTrieProvider(stack, current, typed_rule)
                    plan = _plan(
                        row["method_id"],
                        trie,
                        planner_seed=row["planner_seed"],
                        error_state=error_state,
                        aspiration_state=aspiration_state,
                        current_rgb_sha256=rgb_sha,
                    )
                if plan.model_output_failure:
                    selected_action = 0
                    guard_payload = None
                else:
                    guarded = guard.choose(
                        level_id=level_id,
                        current_rgb_sha256=rgb_sha,
                        ranked_actions=plan.ranked_actions,
                    )
                    selected_action = guarded.selected_action
                    guard_payload = _guard_payload(guarded)
                before_sha = rgb_sha
                next_state = step(spec, state, ACTIONS[selected_action], rule)
                next_rgb = render_rgb(spec, next_state, render_config)
                after_sha = hashlib.sha256(next_rgb).hexdigest()
                try:
                    next_latent: FastLatent | None = _real_latent(
                        stack.encode_rgb(next_rgb), label="fresh real-next latent"
                    )
                    next_encoder_error: str | None = None
                except InfrastructureError:
                    raise
                except (ModelOutputError, FloatingPointError, TypeError, ValueError) as exc:
                    next_latent = None
                    next_encoder_error = f"ENCODER_OUTPUT_INVALID: {exc}"[:240]
                feedback_updated = False
                feedback_readout_count = 0
                feedback_output_failure = False
                feedback_failure_reason: str | None = None
                if row["method_id"] == "online_error_gate_h1_h3":
                    predicted = trie.predicted_latent((selected_action,)) if trie else None
                    if not plan.model_output_failure and predicted is None:
                        _fail("successful online-gate plan lacks its selected one-step latent")
                    if not plan.model_output_failure and next_latent is None:
                        feedback_output_failure = True
                        feedback_failure_reason = (
                            next_encoder_error or "NEXT_ENCODER_OUTPUT_INVALID"
                        )
                    elif predicted is not None and next_latent is not None:
                        try:
                            error = float(stack.normalized_rms_error(predicted, next_latent))
                            if not math.isfinite(error) or error < 0:
                                raise ModelOutputError(
                                    "server adapter returned an invalid normalized error"
                                )
                            error_state.observe_real_transition(error)
                            feedback_updated = True
                        except InfrastructureError:
                            raise
                        except (
                            ContractError,
                            ModelOutputError,
                            FloatingPointError,
                            TypeError,
                            ValueError,
                        ) as exc:
                            feedback_output_failure = True
                            feedback_failure_reason = f"ONLINE_ERROR_OUTPUT_INVALID: {exc}"[:240]
                elif row["method_id"] == "aspiration_history_h3":
                    if next_latent is None:
                        feedback_output_failure = True
                        feedback_failure_reason = (
                            next_encoder_error or "NEXT_ENCODER_OUTPUT_INVALID"
                        )
                    else:
                        feedback_readout_count = 1
                        try:
                            observed_cost = statistics_fmean(
                                _member_costs(stack.readout_members(next_latent, typed_rule))
                            )
                            aspiration_state.observe_real_transition(
                                RealActionObservation(
                                    before_observation_sha256=before_sha,
                                    action=selected_action,
                                    after_observation_sha256=after_sha,
                                    observed_cost_proxy=observed_cost,
                                )
                            )
                            feedback_updated = True
                        except InfrastructureError:
                            raise
                        except (
                            ContractError,
                            ModelOutputError,
                            FloatingPointError,
                            TypeError,
                            ValueError,
                        ) as exc:
                            feedback_output_failure = True
                            feedback_failure_reason = f"ASPIRATION_OUTPUT_INVALID: {exc}"[:240]
                decisions.append(
                    {
                        "schema": DECISION_SCHEMA,
                        "decision_index": decision_index,
                        "before_rgb_sha256": before_sha,
                        "native_selected_action": plan.selected_action,
                        "executed_action": selected_action,
                        "after_rgb_sha256": after_sha,
                        "terminated": next_state.terminated,
                        "logical_node_count": plan.logical_node_count,
                        "physical_predictor_edge_count": trie.physical_edge_count if trie else 0,
                        "query_trace_sha256": plan.query_trace_sha256,
                        "model_output_failure": plan.model_output_failure,
                        "failure_reason": (
                            (plan.failure_reason or "MODEL_OUTPUT_INVALID")[:240]
                            if plan.model_output_failure
                            else None
                        ),
                        "guard": guard_payload,
                        "feedback_updated": feedback_updated,
                        "feedback_readout_count": feedback_readout_count,
                        "feedback_output_failure": feedback_output_failure,
                        "feedback_failure_reason": feedback_failure_reason,
                    }
                )
                guard.record(
                    RealTransition(
                        level_id=level_id,
                        before_rgb_sha256=before_sha,
                        action_index=selected_action,
                        after_rgb_sha256=after_sha,
                    )
                )
                state = next_state
                rgb = next_rgb
                rgb_sha = after_sha
                current = next_latent
                encoder_error = next_encoder_error
                if state.terminated:
                    break
            levels.append(
                {
                    "level_id": level_id,
                    "oracle_shortest_length": len(oracle),
                    "action_cap": cap,
                    "completed": state.terminated,
                    "decisions": decisions,
                }
            )
        return {
            "schema": TRACE_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "phase": self.phase,
            "row_id": row_id,
            "root_id": row["root_id"],
            "mapping": row["mapping"],
            "base_family_id": "c0",
            "method_id": row["method_id"],
            "method_config_sha256": row["method_config_sha256"],
            "execution_stack_sha256": row["execution_stack_sha256"],
            "model_manifest_sha256": self.model["model_manifest_sha256"],
            "roster_sha256": self.roster["roster_sha256"],
            "wall_time_seconds": time.monotonic() - started,
            "levels": levels,
        }

    def iter_registered_traces(self):
        # self._roots preserves the precommitted JSON order.
        root_order = {root_id: index for index, root_id in enumerate(self._roots)}
        mapping_order = {"same_color": 0, "cross_color": 1}
        ordered = sorted(
            self.roster["rows"],
            key=lambda row: (
                root_order[row["root_id"]],
                mapping_order[row["mapping"]],
                row["order_within_block"],
            ),
        )
        for row in ordered:
            yield self.run_row(row["row_id"])


def statistics_fmean(values: Sequence[float]) -> float:
    if not values:
        _fail("cannot average an empty cost ensemble")
    return float(sum(values) / len(values))


__all__ = [
    "EpisodeRunner",
    "F0Batch",
    "FastFrozenStack",
    "FastLatent",
    "FastRuntimeAdapter",
    "FastScreenRunner",
    "PrefixTrieProvider",
    "reference_normalized_rms_error",
]
