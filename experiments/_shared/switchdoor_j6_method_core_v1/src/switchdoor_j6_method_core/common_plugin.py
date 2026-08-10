from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .projector import build_global16_projector
from .runner import (
    MethodRuntimeSpec,
    load_tensor_backend,
    run_candidate_evaluation,
    run_two_stage_training,
)


class CommonGlobal16Plugin:
    """The single shared control used by all five pre-registered comparisons."""

    recipe_id = "common.global16_reference"

    @staticmethod
    def build_projector(
        *, llm_hidden_size: int, suite_config: Mapping[str, Any]
    ) -> Any:
        return build_global16_projector(llm_hidden_size, suite_config)

    def _method(self) -> MethodRuntimeSpec:
        return MethodRuntimeSpec(recipe_id=self.recipe_id, method_hooks=self)

    def train(self, request: Any) -> Mapping[str, Any]:
        method = self._method()
        backend = load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        return run_two_stage_training(request, backend=backend, method=method)

    def evaluate(self, request: Any) -> Sequence[Mapping[str, Any]]:
        method = self._method()
        backend = load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        return run_candidate_evaluation(request, backend=backend, method=method)


def build_plugin() -> CommonGlobal16Plugin:
    return CommonGlobal16Plugin()
