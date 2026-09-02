"""Core-owned live execution over a server-supplied frozen-model adapter.

The adapter may load and batch the frozen modules, but it never receives a
planner method and never chooses an action.  Environment state, planner search,
the common real-history guard, action execution, and receipt construction stay
inside this module.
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

from .config import PROTOCOL_ID, load_config
from .contracts import ContractError, InfrastructureError, canonical_sha256, require_sha256
from .design import validate_roster
from .model_manifest import family_by_id, mean4_stack_sha256, validate_model_manifest
from .online import AspirationHistoryState, OnlineErrorGateState, RealActionObservation
from .planner import (
    ModelOutputError,
    NodeValue,
    PlanResult,
    apply_registered_guard,
    plan_action,
    plan_exhaustive_mean4,
)
from .population import validate_root_manifest, validate_snapshot_manifest
from .screening import build_screen_receipt, run_snapshot_methods

TRACE_SCHEMA = "switchdoor-stage7p-raw-episode-trace-v1"
DECISION_SCHEMA = "switchdoor-stage7p-planner-decision-v2"
STACK_IDENTITY_SCHEMA = "switchdoor-stage7p-loaded-mean4-stack-identity-v1"
NODE_FIELDS = {"sequence", "latent_sha256", "member_costs"}


def _fail(message: str) -> None:
    raise ContractError(message)


@dataclass(frozen=True, slots=True)
class RuntimeLatent:
    """Opaque accelerator handle plus a CPU audit view of the same latent."""

    handle: Any
    audit_array: np.ndarray


@dataclass(frozen=True, slots=True)
class RuntimeNode:
    latent: RuntimeLatent
    member_costs: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class OfflineScreenBatch:
    """One atomic S0 snapshot execution: 15 rows plus one private receipt."""

    screen_rows: tuple[dict[str, Any], ...]
    screen_receipt: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LoadedStackIdentity:
    """Identities must be measured from the actually loaded frozen tensors."""

    source_revision: str
    encoder_checkpoint_sha256: str
    p0_model_state_sha256: str
    predictor_residual_scale: float
    vcost_model_state_sha256_by_slot: Mapping[str, str]
    eval_mode: bool
    gradients_disabled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": STACK_IDENTITY_SCHEMA,
            "source_revision": self.source_revision,
            "encoder_checkpoint_sha256": self.encoder_checkpoint_sha256,
            "p0_model_state_sha256": self.p0_model_state_sha256,
            "predictor_residual_scale": self.predictor_residual_scale,
            "vcost_model_state_sha256_by_slot": dict(self.vcost_model_state_sha256_by_slot),
            "eval_mode": self.eval_mode,
            "gradients_disabled": self.gradients_disabled,
        }


class FrozenMean4Stack(Protocol):
    """Model-only surface implemented by the server runtime adapter."""

    @property
    def identity(self) -> LoadedStackIdentity: ...

    def encode_rgb(self, rgb: bytes) -> RuntimeLatent: ...

    def evaluate_prefix(
        self, current_real_latent: RuntimeLatent, sequence: tuple[int, ...], typed_rule: int
    ) -> RuntimeNode: ...

    def readout_members(
        self, real_latent: RuntimeLatent, typed_rule: int
    ) -> tuple[float, float, float, float]: ...


class RuntimeAdapter(Protocol):
    def load_frozen_mean4_stack(self, base_family_id: str) -> FrozenMean4Stack: ...


def _latent_array(value: RuntimeLatent, *, label: str) -> np.ndarray:
    if not isinstance(value, RuntimeLatent) or not isinstance(value.audit_array, np.ndarray):
        raise ModelOutputError(f"{label} is not a RuntimeLatent with a NumPy audit view")
    array = value.audit_array
    if array.size == 0 or array.dtype.kind not in {"f", "i", "u"}:
        raise ModelOutputError(f"{label} audit view is empty or non-numeric")
    try:
        finite = bool(np.isfinite(array).all())
    except (TypeError, ValueError) as exc:
        raise ModelOutputError(f"{label} audit view cannot be validated") from exc
    if not finite:
        raise ModelOutputError(f"{label} audit view is non-finite")
    return np.ascontiguousarray(array)


def latent_sha256(value: RuntimeLatent, *, label: str = "latent") -> str:
    array = _latent_array(value, label=label)
    header = canonical_sha256({"dtype": str(array.dtype), "shape": list(array.shape)})
    digest = hashlib.sha256()
    digest.update(header.encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def normalized_latent_rms_error(predicted: RuntimeLatent, observed: RuntimeLatent) -> float:
    left = _latent_array(predicted, label="predicted one-step latent").astype(np.float64)
    right = _latent_array(observed, label="freshly encoded real-next latent").astype(np.float64)
    if left.shape != right.shape:
        raise ModelOutputError("predicted and real-next latent shapes differ")
    error = float(np.sqrt(np.mean(np.square(left - right))))
    denominator = max(float(np.sqrt(np.mean(np.square(right)))), 1e-6)
    value = error / denominator
    if not math.isfinite(value) or value < 0:
        raise ModelOutputError("normalized real-transition latent error is invalid")
    return value


def _member_costs(value: Sequence[float], *, label: str) -> tuple[float, float, float, float]:
    if isinstance(value, (str, bytes)) or len(value) != 4:
        raise ModelOutputError(f"{label} does not contain four V-cost members")
    normalized = tuple(float(item) for item in value)
    if any(not math.isfinite(item) for item in normalized):
        raise ModelOutputError(f"{label} contains a non-finite V-cost")
    return normalized  # type: ignore[return-value]


def validate_loaded_stack_identity(
    identity: LoadedStackIdentity | Mapping[str, Any],
    *,
    model_manifest: Mapping[str, Any],
    base_family_id: str,
) -> dict[str, Any]:
    observed = identity.to_dict() if isinstance(identity, LoadedStackIdentity) else dict(identity)
    expected_fields = {
        "schema",
        "source_revision",
        "encoder_checkpoint_sha256",
        "p0_model_state_sha256",
        "predictor_residual_scale",
        "vcost_model_state_sha256_by_slot",
        "eval_mode",
        "gradients_disabled",
    }
    if set(observed) != expected_fields or observed.get("schema") != STACK_IDENTITY_SCHEMA:
        _fail("loaded stack identity is malformed")
    manifest = validate_model_manifest(model_manifest)
    family = family_by_id(manifest, base_family_id)
    for field in ("encoder_checkpoint_sha256", "p0_model_state_sha256"):
        require_sha256(observed.get(field), label=f"loaded stack {field}")
    slots = observed.get("vcost_model_state_sha256_by_slot")
    if not isinstance(slots, Mapping) or set(slots) != {"s0", "s1", "s2", "s3"}:
        _fail("loaded stack lacks the exact four V-cost slots")
    for slot, digest in slots.items():
        require_sha256(digest, label=f"loaded stack V-cost {slot}")
    scale = observed.get("predictor_residual_scale")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(float(scale))
        or float(scale) <= 0
    ):
        _fail("loaded predictor residual scale is invalid")
    if (
        observed.get("source_revision") != manifest["source_revision"]
        or observed.get("encoder_checkpoint_sha256") != family["vjepa_encoder_checkpoint_sha256"]
        or observed.get("p0_model_state_sha256") != family["p0_model_state_sha256"]
        or float(scale) != float(family["predictor_residual_scale"])
        or dict(slots) != family["vcost_model_state_sha256_by_slot"]
        or observed.get("eval_mode") is not True
        or observed.get("gradients_disabled") is not True
    ):
        _fail("actually loaded stack differs from the frozen model manifest")
    return observed


def _guard_dict(value: Any) -> dict[str, Any]:
    return {
        "selected_action": value.selected_action,
        "ranked_actions": list(value.ranked_actions),
        "masked_actions": list(value.masked_actions),
        "self_loop_masked_actions": list(value.self_loop_masked_actions),
        "cycle_masked_actions": list(value.cycle_masked_actions),
        "relaxation": value.relaxation,
        "all_actions_were_masked": value.all_actions_were_masked,
    }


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


class _RecordingProvider:
    def __init__(self, stack: FrozenMean4Stack, current: RuntimeLatent, typed_rule: int):
        self.stack = stack
        self.current = current
        self.typed_rule = typed_rule
        self.rows: list[dict[str, Any]] = []
        self.latents: dict[tuple[int, ...], RuntimeLatent] = {}

    def __call__(self, sequence: tuple[int, ...]) -> NodeValue:
        try:
            value = self.stack.evaluate_prefix(self.current, sequence, self.typed_rule)
        except InfrastructureError:
            raise
        except ModelOutputError:
            raise
        except (FloatingPointError, TypeError, ValueError) as exc:
            raise ModelOutputError("server adapter returned a malformed model node") from exc
        if not isinstance(value, RuntimeNode):
            raise ModelOutputError("server adapter returned a non-RuntimeNode value")
        digest = latent_sha256(value.latent, label="predicted node latent")
        costs = _member_costs(value.member_costs, label="predicted node")
        self.rows.append(
            {"sequence": list(sequence), "latent_sha256": digest, "member_costs": list(costs)}
        )
        self.latents[sequence] = value.latent
        return NodeValue(sequence, costs)


def method_state_receipt(
    method_id: str,
    *,
    error_state: OnlineErrorGateState,
    aspiration_state: AspirationHistoryState,
    current_rgb_sha256: str,
) -> dict[str, Any]:
    if method_id == "online_error_gate_h1_h3":
        recent = list(error_state.real_transition_errors[-4:])
        result = {
            "kind": "online_error_gate_h1_h3",
            "real_transition_error_count": len(error_state.real_transition_errors),
            "recent_normalized_errors": recent,
            "rolling_window": 4,
            "fixed_threshold": 0.20,
            "planning_horizon": error_state.horizon(threshold=0.20, window=4),
        }
    elif method_id == "aspiration_history_h3":
        hard, soft = aspiration_state.constraints(current_rgb_sha256)
        history = [
            {
                "before": row.before_observation_sha256,
                "action": row.action,
                "after": row.after_observation_sha256,
                "cost": row.observed_cost_proxy,
            }
            for row in aspiration_state.transitions
        ]
        result = {
            "kind": "aspiration_history_h3",
            "transition_count": len(history),
            "history_sha256": canonical_sha256(history),
            "hard_masked_actions": list(hard),
            "soft_penalties": {str(key): value for key, value in sorted(soft.items())},
            "planning_horizon": 3,
        }
    else:
        result = {"kind": "stateless"}
    result["state_sha256"] = canonical_sha256(result)
    return result


def _plan(
    method_id: str,
    provider: _RecordingProvider,
    *,
    planner_seed: int,
    method_state: Mapping[str, Any],
) -> PlanResult:
    if method_id == "online_error_gate_h1_h3":
        return plan_exhaustive_mean4(
            provider,
            horizon=int(method_state["planning_horizon"]),
            method_id=method_id,
        )
    if method_id == "aspiration_history_h3":
        plan = plan_exhaustive_mean4(provider, horizon=3, method_id=method_id)
        hard = tuple(int(item) for item in method_state["hard_masked_actions"])
        soft = {int(key): float(value) for key, value in method_state["soft_penalties"].items()}
        return apply_registered_guard(plan, hard_masked_actions=hard, soft_penalties=soft)
    return plan_action(method_id, provider, seed=planner_seed)


def _reconstruct_plan_from_nodes(
    *,
    method_id: str,
    node_rows: Sequence[Mapping[str, Any]],
    planner_seed: int,
    method_state: Mapping[str, Any],
    expect_failure: bool,
) -> PlanResult:
    """Rerun a registered planner from its ordered finite node prefix."""

    normalized: list[dict[str, Any]] = []
    values: dict[tuple[int, ...], NodeValue] = {}
    for row in node_rows:
        if not isinstance(row, Mapping) or set(row) != NODE_FIELDS:
            _fail("planner node receipt is malformed")
        raw_sequence = row.get("sequence")
        if (
            not isinstance(raw_sequence, list)
            or not raw_sequence
            or any(
                not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < 5
                for action in raw_sequence
            )
        ):
            _fail("planner node sequence is malformed")
        sequence = tuple(raw_sequence)
        if sequence in values:
            _fail("planner node receipt repeats a logical prefix")
        digest = require_sha256(row.get("latent_sha256"), label="predicted node latent")
        costs = _member_costs(row.get("member_costs"), label="planner node receipt")
        values[sequence] = NodeValue(sequence, costs)
        normalized.append(
            {"sequence": list(sequence), "latent_sha256": digest, "member_costs": list(costs)}
        )
    requested: list[tuple[int, ...]] = []

    def provider(sequence: tuple[int, ...]) -> NodeValue:
        if sequence not in values:
            if expect_failure:
                raise ModelOutputError("receipt-recorded model-output failure")
            _fail("planner receipt omits a prefix requested by the registered algorithm")
        requested.append(sequence)
        return values[sequence]

    result = _plan(
        method_id,
        provider,  # type: ignore[arg-type]
        planner_seed=planner_seed,
        method_state=method_state,
    )
    if result.model_output_failure is not expect_failure:
        state = "failure" if expect_failure else "success"
        _fail(f"finite planner receipt does not reconstruct the registered {state}")
    if requested != [tuple(row["sequence"]) for row in normalized] or len(requested) != len(values):
        _fail("planner receipt contains omitted, extra, or reordered logical nodes")
    return result


def reconstruct_successful_plan(
    *,
    method_id: str,
    node_rows: Sequence[Mapping[str, Any]],
    planner_seed: int,
    method_state: Mapping[str, Any],
) -> PlanResult:
    """Rerun a successful registered planner from all finite receipt nodes."""

    return _reconstruct_plan_from_nodes(
        method_id=method_id,
        node_rows=node_rows,
        planner_seed=planner_seed,
        method_state=method_state,
        expect_failure=False,
    )


def reconstruct_failed_plan(
    *,
    method_id: str,
    node_rows: Sequence[Mapping[str, Any]],
    planner_seed: int,
    method_state: Mapping[str, Any],
) -> PlanResult:
    """Rebuild the exact finite prefix preceding a registered model failure."""

    return _reconstruct_plan_from_nodes(
        method_id=method_id,
        node_rows=node_rows,
        planner_seed=planner_seed,
        method_state=method_state,
        expect_failure=True,
    )


class EpisodeRunner:
    """Prevalidated core executor; use one instance for a complete roster."""

    def __init__(
        self,
        *,
        roster: Mapping[str, Any],
        root_manifest: Mapping[str, Any],
        exclusion_union: Mapping[str, Any],
        model_manifest: Mapping[str, Any],
        runtime: RuntimeAdapter,
        phase: str,
        shortlist_lock: Mapping[str, Any] | None = None,
        selection_lock: Mapping[str, Any] | None = None,
        selection_exclusion_union: Mapping[str, Any] | None = None,
        selection_root_manifest: Mapping[str, Any] | None = None,
    ) -> None:
        self.phase = phase
        self.model = validate_model_manifest(model_manifest)
        self.roster = validate_roster(
            roster,
            phase=phase,
            shortlist_lock=shortlist_lock,
            selection_lock=selection_lock if phase == "confirmation" else None,
        )
        self.roots = validate_root_manifest(
            root_manifest,
            exclusion_union=exclusion_union,
            phase=phase,
            selection_lock=selection_lock,
            selection_exclusion_union=selection_exclusion_union,
            selection_root_manifest=selection_root_manifest,
            shortlist_lock=shortlist_lock,
        )
        if (
            self.roster["model_manifest_sha256"] != self.model["model_manifest_sha256"]
            or self.roster["root_manifest_sha256"] != self.roots["root_manifest_sha256"]
        ):
            _fail("runner artifacts do not cross-bind")
        self.runtime = runtime
        self._stacks: dict[str, FrozenMean4Stack] = {}
        self._stack_identities: dict[str, dict[str, Any]] = {}
        self._rows = {row["row_id"]: row for row in self.roster["rows"]}
        self._roots = {row["root_id"]: row for row in self.roots["roots"]}

    def _stack(self, base_family_id: str) -> FrozenMean4Stack:
        if base_family_id not in self._stacks:
            stack = self.runtime.load_frozen_mean4_stack(base_family_id)
            identity = validate_loaded_stack_identity(
                stack.identity,
                model_manifest=self.model,
                base_family_id=base_family_id,
            )
            self._stacks[base_family_id] = stack
            self._stack_identities[base_family_id] = identity
        return self._stacks[base_family_id]

    def run_row(self, row_id: str) -> dict[str, Any]:
        if row_id not in self._rows:
            _fail("requested episode row is not registered")
        row = self._rows[row_id]
        root = self._roots[row["root_id"]]
        base = row["base_family_id"]
        stack = self._stack(base)
        identity = self._stack_identities[base]
        if row["execution_stack_sha256"] != mean4_stack_sha256(self.model, base):
            _fail("roster execution stack differs from the frozen manifest")
        mapping = SwitchMapping(row["mapping"])
        rule = Rule(mapping)
        typed_rule = 0 if mapping is SwitchMapping.SAME_COLOR else 1
        started = time.monotonic()
        levels = []
        render_config = load_environment_config()["render"]
        for level_id in ("L2", "L3"):
            spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
            oracle = shortest_plan(spec, rule)
            if oracle is None or not oracle:
                _fail("formal root is not solvable")
            cap = 3 * len(oracle)
            state = initial_state(spec)
            rgb = render_rgb(spec, state, render_config)
            rgb_sha = hashlib.sha256(rgb).hexdigest()
            initial_sha = rgb_sha
            guard = RealHistoryGuard()
            error_state = OnlineErrorGateState()
            aspiration_state = AspirationHistoryState()
            decisions = []
            try:
                current_latent: RuntimeLatent | None = stack.encode_rgb(rgb)
                current_latent_sha: str | None = latent_sha256(
                    current_latent, label="freshly encoded current real latent"
                )
                current_encoder_error: str | None = None
            except InfrastructureError:
                raise
            except (ModelOutputError, FloatingPointError, TypeError, ValueError) as exc:
                current_latent = None
                current_latent_sha = None
                current_encoder_error = f"ENCODER_OUTPUT_INVALID: {exc}"[:240]
            for decision_index in range(cap):
                method_state = method_state_receipt(
                    row["method_id"],
                    error_state=error_state,
                    aspiration_state=aspiration_state,
                    current_rgb_sha256=rgb_sha,
                )
                provider: _RecordingProvider | None = None
                if current_latent is None:
                    plan = _failure_plan(row["method_id"], current_encoder_error or "encoder error")
                else:
                    provider = _RecordingProvider(stack, current_latent, typed_rule)
                    plan = _plan(
                        row["method_id"],
                        provider,
                        planner_seed=row["planner_seed"],
                        method_state=method_state,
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
                    guard_payload = _guard_dict(guarded)
                before_sha = rgb_sha
                next_state = step(spec, state, ACTIONS[selected_action], rule)
                next_rgb = render_rgb(spec, next_state, render_config)
                after_sha = hashlib.sha256(next_rgb).hexdigest()
                try:
                    next_latent: RuntimeLatent | None = stack.encode_rgb(next_rgb)
                    next_latent_sha: str | None = latent_sha256(
                        next_latent, label="freshly encoded real-next latent"
                    )
                    next_encoder_error: str | None = None
                except InfrastructureError:
                    raise
                except (ModelOutputError, FloatingPointError, TypeError, ValueError) as exc:
                    next_latent = None
                    next_latent_sha = None
                    next_encoder_error = f"ENCODER_OUTPUT_INVALID: {exc}"[:240]
                feedback: dict[str, Any] | None = None
                feedback_readout_nodes = 0
                if row["method_id"] == "online_error_gate_h1_h3":
                    one_step = provider.latents.get((selected_action,)) if provider else None
                    if one_step is not None and next_latent is not None:
                        try:
                            error = normalized_latent_rms_error(one_step, next_latent)
                        except ModelOutputError:
                            error = None
                        if error is not None:
                            error_state.observe_real_transition(error)
                    else:
                        error = None
                    feedback = {
                        "kind": "online_error_gate_h1_h3",
                        "normalized_latent_rms_error": error,
                        "state_updated": error is not None,
                    }
                elif row["method_id"] == "aspiration_history_h3":
                    try:
                        costs = (
                            _member_costs(
                                stack.readout_members(next_latent, typed_rule),
                                label="real-next aspiration feedback",
                            )
                            if next_latent is not None
                            else None
                        )
                    except InfrastructureError:
                        raise
                    except (ModelOutputError, FloatingPointError, TypeError, ValueError):
                        costs = None
                    if costs is not None:
                        observed_cost = float(sum(costs) / 4)
                        aspiration_state.observe_real_transition(
                            RealActionObservation(
                                before_observation_sha256=before_sha,
                                action=selected_action,
                                after_observation_sha256=after_sha,
                                observed_cost_proxy=observed_cost,
                            )
                        )
                        feedback_readout_nodes = 1
                    else:
                        observed_cost = None
                    feedback = {
                        "kind": "aspiration_history_h3",
                        "observed_real_next_cost_proxy": observed_cost,
                        "state_updated": observed_cost is not None,
                    }
                # Preserve finite nodes completed before a model-output failure:
                # replay reconstructs this exact registered prefix and injects
                # failure only at the next missing request.  This retains the
                # true logical compute denominator without trusting arbitrary
                # rehashed node arrays.
                node_rows = provider.rows if provider else []
                failure_reason = (
                    (plan.failure_reason or "MODEL_OUTPUT_INVALID")[:240]
                    if plan.model_output_failure
                    else None
                )
                receipt = {
                    "schema": DECISION_SCHEMA,
                    "protocol_id": PROTOCOL_ID,
                    "row_id": row_id,
                    "method_id": row["method_id"],
                    "method_config_sha256": row["method_config_sha256"],
                    "execution_stack_sha256": row["execution_stack_sha256"],
                    "planner_seed": row["planner_seed"],
                    "level_id": level_id,
                    "decision_index": decision_index,
                    "current_real_rgb_sha256": before_sha,
                    "current_real_latent_sha256": current_latent_sha,
                    "native_selected_action": plan.selected_action,
                    "selected_action": selected_action,
                    "ranked_actions": list(plan.ranked_actions),
                    "first_action_scores": [
                        value if math.isfinite(value) else None
                        for value in plan.first_action_scores
                    ],
                    "selected_sequence": list(plan.selected_sequence),
                    "logical_node_count": plan.logical_node_count,
                    "query_trace_sha256": plan.query_trace_sha256,
                    "node_values": node_rows,
                    "node_values_sha256": canonical_sha256(node_rows),
                    "model_output_failure": plan.model_output_failure,
                    "fallback_action_used": plan.fallback_action_used,
                    "failure_reason": failure_reason,
                    "guard": guard_payload,
                    "method_state_before": method_state,
                    "feedback": feedback,
                    "feedback_readout_node_count": feedback_readout_nodes,
                    "real_next_rgb_sha256": after_sha,
                    "real_next_latent_sha256": next_latent_sha,
                }
                decisions.append(
                    {
                        "decision_index": decision_index,
                        "before_rgb_sha256": before_sha,
                        "executed_action": selected_action,
                        "after_rgb_sha256": after_sha,
                        "terminated": next_state.terminated,
                        "planner_receipt": receipt,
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
                current_latent = next_latent
                current_latent_sha = next_latent_sha
                current_encoder_error = next_encoder_error
                if state.terminated:
                    break
            levels.append(
                {"level_id": level_id, "initial_rgb_sha256": initial_sha, "decisions": decisions}
            )
        return {
            "schema": TRACE_SCHEMA,
            "protocol_id": PROTOCOL_ID,
            "row_id": row_id,
            "root_id": row["root_id"],
            "mapping": row["mapping"],
            "base_family_id": base,
            "method_id": row["method_id"],
            "method_config_sha256": row["method_config_sha256"],
            "execution_stack_sha256": row["execution_stack_sha256"],
            "loaded_stack_identity": identity,
            "model_manifest_sha256": self.model["model_manifest_sha256"],
            "roster_sha256": self.roster["roster_sha256"],
            "wall_time_seconds": time.monotonic() - started,
            "levels": levels,
        }

    def iter_registered_traces(self):
        """Yield the complete fixed roster in its registered within-block order."""

        root_order = {row["root_id"]: index for index, row in enumerate(self.roots["roots"])}
        mappings = list(load_config()["population"][self.phase]["mappings"])
        bases = ["c0"] if self.phase == "selection" else ["c0", "c1", "c2"]
        ordered = sorted(
            self.roster["rows"],
            key=lambda row: (
                root_order[row["root_id"]],
                mappings.index(row["mapping"]),
                bases.index(row["base_family_id"]),
                row["order_within_block"],
            ),
        )
        for row in ordered:
            yield self.run_row(row["row_id"])


def _snapshot_world_state(value: Mapping[str, Any]) -> WorldState:
    if set(value) != {"agent", "doors", "terminated"}:
        _fail("private snapshot world state is malformed")
    agent = value.get("agent")
    doors = value.get("doors")
    terminated = value.get("terminated")
    if (
        not isinstance(agent, list)
        or len(agent) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) for item in agent)
        or not isinstance(doors, Mapping)
        or set(doors) != {"red", "blue"}
        or any(doors[color] not in {"open", "closed"} for color in doors)
        or not isinstance(terminated, bool)
    ):
        _fail("private snapshot world state fields are invalid")
    return WorldState(
        agent=(agent[0], agent[1]),
        red_door_open=doors["red"] == "open",
        blue_door_open=doors["blue"] == "open",
        terminated=terminated,
    )


class OfflineScreenRunner:
    """Core-owned 2,048-snapshot screen; exact labels never reach a planner."""

    def __init__(
        self,
        *,
        snapshot_manifest: Mapping[str, Any],
        root_manifest: Mapping[str, Any],
        selection_exclusion_union: Mapping[str, Any],
        model_manifest: Mapping[str, Any],
        runtime: RuntimeAdapter,
    ) -> None:
        self.model = validate_model_manifest(model_manifest)
        self.roots = validate_root_manifest(
            root_manifest,
            exclusion_union=selection_exclusion_union,
            phase="selection",
        )
        if self.roots["model_manifest_sha256"] != self.model["model_manifest_sha256"]:
            _fail("offline screen roots and supplied frozen model manifest do not cross-bind")
        self.snapshots = validate_snapshot_manifest(snapshot_manifest, root_manifest=self.roots)
        self.runtime = runtime
        self._root_by_id = {row["root_id"]: row for row in self.roots["roots"]}
        self._stack: FrozenMean4Stack | None = None

    def _loaded_stack(self) -> FrozenMean4Stack:
        if self._stack is None:
            stack = self.runtime.load_frozen_mean4_stack("c0")
            validate_loaded_stack_identity(
                stack.identity,
                model_manifest=self.model,
                base_family_id="c0",
            )
            self._stack = stack
        return self._stack

    def run_snapshot_batch(self, snapshot_id: str) -> OfflineScreenBatch:
        """Execute a registered snapshot exactly once and retain its replay receipt."""

        matches = [row for row in self.snapshots["snapshots"] if row["snapshot_id"] == snapshot_id]
        if len(matches) != 1:
            _fail("requested offline snapshot is not registered exactly once")
        snapshot = matches[0]
        root = self._root_by_id[snapshot["root_id"]]
        level_id = snapshot["level_id"]
        spec = WorldSpec.from_grid(root[f"{level_id.lower()}_materialized_rows"])
        state = _snapshot_world_state(snapshot["world_state"])
        rgb = render_rgb(spec, state, load_environment_config()["render"])
        stack = self._loaded_stack()
        current_digest: str | None = None
        encoder_failure = False
        node_registry: list[dict[str, Any]] = []
        try:
            current = stack.encode_rgb(rgb)
            current_digest = latent_sha256(current, label="offline snapshot real latent")
        except InfrastructureError:
            raise
        except (ModelOutputError, FloatingPointError, TypeError, ValueError) as exc:
            # Encoder-output faults are model failures, not missing observations.
            # Keep every registered planner arm in the fixed denominator by
            # routing the common failure through each planner's fallback path.
            failure_reason = f"offline snapshot encoder output is invalid: {exc}"

            def failed_provider(
                _sequence: tuple[int, ...], reason: str = failure_reason
            ) -> NodeValue:
                raise ModelOutputError(reason)

            provider = failed_provider
            encoder_failure = True
        else:
            mapping = SwitchMapping(snapshot["mapping"])
            typed_rule = 0 if mapping is SwitchMapping.SAME_COLOR else 1
            recording_provider = _RecordingProvider(stack, current, typed_rule)
            provider = recording_provider
        public_identity = {
            key: snapshot[key] for key in ("snapshot_id", "root_id", "mapping", "level_id")
        }
        rows = run_snapshot_methods(
            snapshot_identity=public_identity,
            exact_action_costs=snapshot["exact_action_costs"],
            provider_factory=lambda _method, _seed: provider,
            model_manifest=self.model,
        )
        if not encoder_failure:
            node_registry = list(recording_provider.rows)
        receipt = build_screen_receipt(
            snapshot_identity=public_identity,
            model_manifest=self.model,
            loaded_stack_identity=stack.identity.to_dict(),
            current_real_latent_sha256=current_digest,
            encoder_model_output_failure=encoder_failure,
            node_registry=node_registry,
        )
        return OfflineScreenBatch(tuple(rows), receipt)

    def run_snapshot(self, snapshot_id: str) -> list[dict[str, Any]]:
        """Diagnostic rows-only compatibility API; formal S0 uses batches."""

        return list(self.run_snapshot_batch(snapshot_id).screen_rows)

    def iter_registered_batches(self):
        """Yield each snapshot's rows and receipt from the same single execution."""

        for snapshot in self.snapshots["snapshots"]:
            yield self.run_snapshot_batch(snapshot["snapshot_id"])

    def iter_registered_rows(self):
        """Diagnostic compatibility iterator; it intentionally discards receipts."""

        for snapshot in self.snapshots["snapshots"]:
            yield from self.run_snapshot(snapshot["snapshot_id"])


__all__ = [
    "DECISION_SCHEMA",
    "EpisodeRunner",
    "FrozenMean4Stack",
    "LoadedStackIdentity",
    "OfflineScreenBatch",
    "OfflineScreenRunner",
    "RuntimeAdapter",
    "RuntimeLatent",
    "RuntimeNode",
    "TRACE_SCHEMA",
    "latent_sha256",
    "method_state_receipt",
    "normalized_latent_rms_error",
    "reconstruct_failed_plan",
    "reconstruct_successful_plan",
    "validate_loaded_stack_identity",
]
