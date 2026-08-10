from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from .adapter import build_paired_projectors
from .config import load_config
from .method import trainable_parameter_signature


class LocalityProjectorPlugin:
    """Method-only hooks for the core-owned local16 treatment."""

    recipe_id = "j68.local16_soft_grid"

    def __init__(self) -> None:
        config = load_config()
        self.method_config = {
            "protocol_id": config["protocol_id"],
            "locality_projector": deepcopy(config["locality_projector"]),
        }

    def runtime_spec(self) -> Any:
        from switchdoor_j6_method_core.runner import MethodRuntimeSpec

        return MethodRuntimeSpec(
            recipe_id=self.recipe_id,
            method_hooks=self,
            method_config=self.method_config,
        )

    @staticmethod
    def build_projector(
        *, llm_hidden_size: int, suite_config: dict[str, Any]
    ) -> tuple[Any, dict[str, Any]]:
        global16, local16 = build_paired_projectors(
            llm_hidden_size=llm_hidden_size, suite_config=suite_config
        )
        global_signature = trainable_parameter_signature(global16)
        local_signature = trainable_parameter_signature(local16)
        if global_signature != local_signature:
            raise RuntimeError("local16 is not parameter-matched to global16")
        global_count = sum(
            parameter.numel()
            for parameter in global16.parameters()
            if parameter.requires_grad
        )
        local_count = sum(
            parameter.numel()
            for parameter in local16.parameters()
            if parameter.requires_grad
        )
        global_buffers = dict(global16.named_buffers())
        local_buffers = dict(local16.named_buffers())
        if set(local_buffers) - set(global_buffers) != {"locality_bias"}:
            raise RuntimeError("local16 added an unregistered non-trainable buffer")
        receipt = {
            "parameter_signature": {
                name: list(shape) for name, shape in local_signature.items()
            },
            "reference_trainable_parameter_count": global_count,
            "treatment_trainable_parameter_count": local_count,
            "trainable_parameter_count_equal": global_count == local_count,
            "paired_initialization_equal": all(
                left.equal(right)
                for left, right in zip(
                    global16.parameters(), local16.parameters(), strict=True
                )
            ),
            "shared_nontrainable_buffers_equal": all(
                global_buffers[name].equal(local_buffers[name])
                for name in global_buffers
            ),
            "treatment_only_buffer": "locality_bias",
        }
        if (
            receipt["trainable_parameter_count_equal"] is not True
            or receipt["paired_initialization_equal"] is not True
            or receipt["shared_nontrainable_buffers_equal"] is not True
        ):
            raise RuntimeError("paired global16/local16 initialization differs")
        return local16, receipt

    def train(self, request: Any) -> Mapping[str, Any]:
        from switchdoor_j6_method_core.runner import (
            load_tensor_backend,
            run_two_stage_training,
        )

        method = self.runtime_spec()
        backend = load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        return run_two_stage_training(request, backend=backend, method=method)

    def evaluate(self, request: Any) -> Sequence[Mapping[str, Any]]:
        from switchdoor_j6_method_core.runner import (
            load_tensor_backend,
            run_candidate_evaluation,
        )

        method = self.runtime_spec()
        backend = load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        return run_candidate_evaluation(request, backend=backend, method=method)


def build_plugin() -> LocalityProjectorPlugin:
    return LocalityProjectorPlugin()
