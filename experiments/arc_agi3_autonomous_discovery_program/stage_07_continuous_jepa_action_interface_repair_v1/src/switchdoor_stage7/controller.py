"""Real-history guard for the registered Stage 7 guarded controller."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .contracts import ContractError


@dataclass(frozen=True)
class RealTransition:
    level_id: str
    before_rgb_sha256: str
    action_index: int
    after_rgb_sha256: str

    def validate(self) -> None:
        if not self.level_id:
            raise ContractError("real transition lacks a level identity")
        for label, value in (
            ("before RGB", self.before_rgb_sha256),
            ("after RGB", self.after_rgb_sha256),
        ):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ContractError(f"{label} identity must be one SHA-256")
        if isinstance(self.action_index, bool) or not 0 <= self.action_index < 5:
            raise ContractError("real transition action must be in [0, 4]")


@dataclass(frozen=True)
class GuardDecision:
    selected_action: int
    ranked_actions: tuple[int, ...]
    masked_actions: tuple[int, ...]
    self_loop_masked_actions: tuple[int, ...]
    cycle_masked_actions: tuple[int, ...]
    relaxation: str
    all_actions_were_masked: bool


class RealHistoryGuard:
    """Mask only failures demonstrated by public real interaction history.

    The guard learns no model and receives no private state, solver path, future
    latent or predicted transition.  History resets at a level boundary.
    """

    def __init__(self) -> None:
        self._transitions: dict[str, list[RealTransition]] = defaultdict(list)

    def record(self, transition: RealTransition) -> None:
        transition.validate()
        history = self._transitions[transition.level_id]
        if history and history[-1].after_rgb_sha256 != transition.before_rgb_sha256:
            raise ContractError("real-history ledger is not contiguous within the level")
        history.append(transition)

    def clear_level(self, level_id: str) -> None:
        self._transitions.pop(level_id, None)

    def _mask_sets(self, level_id: str, current_rgb_sha256: str) -> tuple[set[int], set[int]]:
        history = self._transitions.get(level_id, ())
        self_loops: set[int] = set()
        recent_state_keys: set[str] = set()
        if history:
            state_sequence = [history[0].before_rgb_sha256]
            state_sequence.extend(row.after_rgb_sha256 for row in history)
            recent_state_keys = set(state_sequence[-2:])
        cycles: set[int] = set()
        for row in history:
            if row.before_rgb_sha256 != current_rgb_sha256:
                continue
            if row.after_rgb_sha256 == current_rgb_sha256:
                self_loops.add(row.action_index)
            elif row.after_rgb_sha256 in recent_state_keys:
                cycles.add(row.action_index)
        return self_loops, cycles

    def choose(
        self,
        *,
        level_id: str,
        current_rgb_sha256: str,
        ranked_actions: tuple[int, ...],
    ) -> GuardDecision:
        if (
            not level_id
            or not isinstance(current_rgb_sha256, str)
            or len(current_rgb_sha256) != 64
            or any(character not in "0123456789abcdef" for character in current_rgb_sha256)
        ):
            raise ContractError("guard decision lacks public level/RGB identity")
        if sorted(ranked_actions) != list(range(5)):
            raise ContractError("ranked actions must be one permutation of [0, 4]")
        self_loops, cycles = self._mask_sets(level_id, current_rgb_sha256)
        primary_mask = self_loops | cycles
        selected = next((action for action in ranked_actions if action not in primary_mask), None)
        all_masked = selected is None
        relaxation = "none"
        effective_mask = primary_mask
        if selected is None:
            relaxation = "cycle_mask_relaxed"
            effective_mask = self_loops
            selected = next((action for action in ranked_actions if action not in self_loops), None)
        if selected is None:
            # Fixed deterministic fallback preserves the denominator and never
            # consults hidden state.  It is explicitly marked in the trajectory.
            relaxation = "all_masks_relaxed"
            effective_mask = set()
            selected = ranked_actions[0]
        return GuardDecision(
            selected_action=selected,
            ranked_actions=ranked_actions,
            masked_actions=tuple(action for action in ranked_actions if action in effective_mask),
            self_loop_masked_actions=tuple(
                action for action in ranked_actions if action in self_loops
            ),
            cycle_masked_actions=tuple(action for action in ranked_actions if action in cycles),
            relaxation=relaxation,
            all_actions_were_masked=all_masked,
        )


__all__ = ["GuardDecision", "RealHistoryGuard", "RealTransition"]
