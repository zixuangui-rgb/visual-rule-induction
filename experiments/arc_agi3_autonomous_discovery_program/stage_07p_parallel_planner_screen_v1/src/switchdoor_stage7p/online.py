"""Two small real-feedback planner policies; neither can see scorer-private state."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from .contracts import ContractError
from .planner import NodeProvider, PlanResult, apply_registered_guard, plan_exhaustive_mean4


@dataclass(slots=True)
class OnlineErrorGateState:
    """Rolling errors are appended only after an executed real transition."""

    real_transition_errors: list[float] = field(default_factory=list)
    executed_decisions: int = 0

    def observe_real_transition(self, normalized_latent_rms_error: float) -> None:
        if (
            isinstance(normalized_latent_rms_error, bool)
            or not isinstance(normalized_latent_rms_error, (int, float))
            or not math.isfinite(float(normalized_latent_rms_error))
            or normalized_latent_rms_error < 0
        ):
            raise ContractError("online gate received a malformed real-transition error")
        self.real_transition_errors.append(float(normalized_latent_rms_error))
        self.executed_decisions += 1

    def horizon(self, *, threshold: float = 0.20, window: int = 4) -> int:
        if not self.real_transition_errors:
            return 1
        recent = self.real_transition_errors[-window:]
        return 3 if statistics.fmean(recent) > threshold else 1


def decide_online_error_gate(provider: NodeProvider, state: OnlineErrorGateState) -> PlanResult:
    return plan_exhaustive_mean4(
        provider, horizon=state.horizon(), method_id="online_error_gate_h1_h3"
    )


@dataclass(frozen=True, slots=True)
class RealActionObservation:
    before_observation_sha256: str
    action: int
    after_observation_sha256: str
    observed_cost_proxy: float


@dataclass(slots=True)
class AspirationHistoryState:
    """Only hashes and values from executed real transitions enter this state."""

    transitions: list[RealActionObservation] = field(default_factory=list)

    def observe_real_transition(self, observation: RealActionObservation) -> None:
        if (
            not isinstance(observation.before_observation_sha256, str)
            or len(observation.before_observation_sha256) != 64
            or not isinstance(observation.after_observation_sha256, str)
            or len(observation.after_observation_sha256) != 64
            or not isinstance(observation.action, int)
            or isinstance(observation.action, bool)
            or not 0 <= observation.action < 5
            or isinstance(observation.observed_cost_proxy, bool)
            or not isinstance(observation.observed_cost_proxy, (int, float))
            or not math.isfinite(float(observation.observed_cost_proxy))
        ):
            raise ContractError("aspiration history received a malformed real transition")
        self.transitions.append(observation)

    def constraints(
        self, current_observation_sha256: str
    ) -> tuple[tuple[int, ...], dict[int, float]]:
        if not isinstance(current_observation_sha256, str) or len(current_observation_sha256) != 64:
            raise ContractError("current real observation identity is malformed")
        hard: set[int] = set()
        soft: dict[int, float] = {}
        recent = {row.after_observation_sha256 for row in self.transitions[-2:]}
        best = min((row.observed_cost_proxy for row in self.transitions), default=math.inf)
        for row in self.transitions:
            if row.before_observation_sha256 != current_observation_sha256:
                continue
            if row.after_observation_sha256 == current_observation_sha256:
                hard.add(row.action)
            if row.after_observation_sha256 in recent or row.observed_cost_proxy >= best:
                soft[row.action] = 1.0
        return tuple(sorted(hard)), soft


def decide_aspiration_history(
    provider: NodeProvider,
    state: AspirationHistoryState,
    *,
    current_observation_sha256: str,
    common_guard_mask: Sequence[int] = (),
) -> PlanResult:
    plan = plan_exhaustive_mean4(provider, horizon=3, method_id="aspiration_history_h3")
    hard, soft = state.constraints(current_observation_sha256)
    return apply_registered_guard(
        plan,
        hard_masked_actions=tuple(sorted(set(hard) | set(common_guard_mask))),
        soft_penalties=soft,
    )
