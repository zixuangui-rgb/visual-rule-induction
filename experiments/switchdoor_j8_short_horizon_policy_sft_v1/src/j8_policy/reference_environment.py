"""Minimal private SwitchDoor environment for J8 closed-loop evaluation.

The policy runner owns all public instructions and latent construction.  This
adapter receives one audited private rollout scenario, advances the canonical
SwitchDoor state machine, and exposes only rendered-RGB provenance plus episode
termination.  It deliberately never returns a rule, symbolic state, latent,
prompt, gold action, or plan.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from visual_rule_baseline.renderer import render_png

from . import PROTOCOL_ID
from .common import ContractError, require_exact_keys, sha256_bytes, sha256_file, write_bytes
from .data import RENDERER, RESOLUTION
from .domain import RuleConfig, WorldSpec, parse_action, parse_spec, rule_from_id
from .planning import (
    TaskSpec,
    TaskState,
    initial_task_state,
    task_step,
    task_success,
)

_SCENARIO_KEYS = {
    "schema_version",
    "protocol_id",
    "split",
    "task_id",
    "scenario_id",
    "root_id",
    "role",
    "rule_id",
    "world_spec",
    "task_spec",
    "public_task_instruction",
    "support_frame_ids",
    "support_actions",
    "initial_query_frame_id",
    "action_cap",
}


class ReferenceSwitchDoorEnvironment:
    """Canonical J8 environment with a deliberately narrow observation API."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        if output_dir is None:
            self._temporary = tempfile.TemporaryDirectory(prefix="j8-switchdoor-")
            output_dir = self._temporary.name
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._episode_index = 0
        self._frame_index = 0
        self._task_id: str | None = None
        self._spec: WorldSpec | None = None
        self._task: TaskSpec | None = None
        self._rule: RuleConfig | None = None
        self._state: TaskState | None = None

    def close(self) -> None:
        """Release automatically allocated temporary observations."""

        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        """Reset to the scenario's registered Q0 state and render that state."""

        if not isinstance(scenario, Mapping):
            raise ContractError("reference environment scenario must be a mapping")
        require_exact_keys(scenario, _SCENARIO_KEYS, label="rollout scenario")
        if scenario["schema_version"] != 1 or scenario["protocol_id"] != PROTOCOL_ID:
            raise ContractError("rollout scenario identity differs from J8")
        task_id = scenario["task_id"]
        if not isinstance(task_id, str) or not task_id:
            raise ContractError("rollout task_id must be non-empty text")
        if scenario["scenario_id"] != task_id:
            raise ContractError("rollout scenario_id must equal task_id")
        if not isinstance(scenario["world_spec"], Mapping) or not isinstance(
            scenario["task_spec"], Mapping
        ):
            raise ContractError("rollout world/task specifications must be mappings")
        action_cap = scenario["action_cap"]
        if isinstance(action_cap, bool) or not isinstance(action_cap, int) or action_cap <= 0:
            raise ContractError("rollout action_cap must be a positive integer")

        spec = parse_spec(scenario["world_spec"])
        task = TaskSpec.from_mapping(scenario["task_spec"])
        if scenario["role"] != task.role:
            raise ContractError("rollout role differs from its task specification")
        rule = rule_from_id(str(scenario["rule_id"]))
        state = initial_task_state(task)
        if state.world.agent != spec.agent_start:
            raise ContractError("registered Q0 differs from world agent_start")
        if state.world.terminated:
            raise ContractError("registered Q0 cannot already be terminal")

        self._episode_index += 1
        self._frame_index = 0
        self._task_id = task_id
        self._spec = spec
        self._task = task
        self._rule = rule
        self._state = state
        path, digest = self._render(state)
        return {
            "task_id": task_id,
            "initial_query_image_path": str(path),
            "initial_query_png_sha256": digest,
        }

    def step(self, action: str) -> dict[str, Any]:
        """Apply one canonical action and return only RGB provenance and outcome."""

        if any(
            value is None
            for value in (self._task_id, self._spec, self._task, self._rule, self._state)
        ):
            raise ContractError("reference environment must be reset before step")
        assert self._spec is not None
        assert self._task is not None
        assert self._rule is not None
        assert self._state is not None
        if self._state.world.terminated:
            raise ContractError("cannot step a terminated reference environment")

        self._state = task_step(
            self._spec,
            self._state,
            parse_action(action),
            self._rule,
            self._task,
        )
        self._frame_index += 1
        path, digest = self._render(self._state)
        return {
            "query_image_path": str(path),
            "query_png_sha256": digest,
            "terminated": self._state.world.terminated,
            "success": task_success(self._state, self._task),
        }

    def _render(self, state: TaskState) -> tuple[Path, str]:
        assert self._spec is not None
        _, png = render_png(
            self._spec,
            state.world,
            renderer=RENDERER,
            resolution=RESOLUTION,
        )
        digest = sha256_bytes(png)
        path = self._output_dir / (
            f"episode-{self._episode_index:04d}-frame-{self._frame_index:03d}-{digest}.png"
        )
        if path.exists():
            if sha256_file(path) != digest:
                raise ContractError("existing runtime observation has different bytes")
        else:
            write_bytes(path, png)
        return path, digest


def create_reference_environment() -> ReferenceSwitchDoorEnvironment:
    """Zero-argument factory accepted by ``load_environment_factory``."""

    return ReferenceSwitchDoorEnvironment()


__all__ = ["ReferenceSwitchDoorEnvironment", "create_reference_environment"]
