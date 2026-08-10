from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from .config import load_config
from .method import (
    Direct49Projector,
    observable_candidate_kl_loss,
    observable_value_hidden_loss,
    student_alignment_objective,
)


class _BasePlugin:
    """Method hooks only; the shared core owns both training stages."""

    recipe_id: str

    def __init__(self) -> None:
        config = load_config()
        self.method_config = {
            "protocol_id": config["protocol_id"],
            "teacher": deepcopy(config["teacher"]),
            "distillation": deepcopy(config["distillation"]),
        }

    def runtime_spec(self, *, lineage: Mapping[str, Any] | None = None) -> Any:
        from switchdoor_j6_method_core.runner import MethodRuntimeSpec

        return MethodRuntimeSpec(
            recipe_id=self.recipe_id,
            method_hooks=self,
            method_config=self.method_config,
            lineage=lineage,
        )

    def _run_training(
        self,
        request: Any,
        *,
        lineage: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        from switchdoor_j6_method_core.runner import (
            load_tensor_backend,
            run_two_stage_training,
        )

        method = self.runtime_spec(lineage=lineage)
        backend = load_tensor_backend(
            request.runtime,
            suite_config=request.suite_config,
            method=method,
        )
        return run_two_stage_training(request, backend=backend, method=method)

    def evaluate(self, request: Any) -> Sequence[Mapping[str, Any]]:
        from switchdoor_j6_method_core.runner import (
            load_tensor_backend,
            run_candidate_evaluation,
        )

        method = self.runtime_spec()
        backend = load_tensor_backend(
            request.runtime,
            suite_config=request.suite_config,
            method=method,
        )
        return run_candidate_evaluation(request, backend=backend, method=method)


class Direct49TeacherPlugin(_BasePlugin):
    recipe_id = "j67.direct49_teacher"

    @staticmethod
    def build_projector(
        *, llm_hidden_size: int, suite_config: Mapping[str, Any]
    ) -> Any:
        projector = suite_config["global16_reference"]
        latent_shape = suite_config["encoder"]["latent_shape"]
        return Direct49Projector(
            latent_dim=int(latent_shape[1]),
            llm_hidden_size=llm_hidden_size,
            mlp_width=int(projector["mlp_width"]),
            patch_count=int(latent_shape[0]),
            max_history_frames=int(
                suite_config["data"]["history_contract"]["maximum_frames"]
            ),
        )

    def train(self, request: Any) -> Mapping[str, Any]:
        return self._run_training(request)


class DistilledStudentPlugin(_BasePlugin):
    recipe_id = "j67.global16_distilled_student"

    @staticmethod
    def build_projector(
        *, llm_hidden_size: int, suite_config: Mapping[str, Any]
    ) -> Any:
        from switchdoor_j6_method_core import build_global16_projector

        return build_global16_projector(llm_hidden_size, suite_config)

    @staticmethod
    def candidate_kl(
        student_logits: Any,
        teacher_logits: Any,
        candidate_mask: Any | None = None,
        sample_weights: Any | None = None,
    ) -> Any:
        return observable_candidate_kl_loss(
            student_logits,
            teacher_logits,
            candidate_mask=candidate_mask,
            sample_weights=sample_weights,
        )

    @staticmethod
    def value_hidden_loss(
        student: Any,
        teacher: Any,
        span_weights: Any | None = None,
    ) -> Any:
        return observable_value_hidden_loss(
            student,
            teacher,
            span_weights=span_weights,
        )

    @staticmethod
    def combine_alignment_loss(
        observable_alignment_loss: Any,
        candidate_kl: Any,
        hidden_loss: Any,
    ) -> Any:
        return student_alignment_objective(
            observable_alignment_loss,
            candidate_kl,
            hidden_loss,
        )

    @staticmethod
    def _teacher_lineage(request: Any) -> dict[str, str]:
        """Extract the teacher artifact locator from a same-seed core receipt.

        The receipt is only a locator.  The shared runner reopens and hashes the
        alignment artifact, then verifies its recipe, seed and scientific bindings
        against the live student request before any distillation step is executed.
        """

        registered = request.runtime.get("teacher_training_receipts")
        receipt_path = (
            registered.get(str(request.seed))
            if isinstance(registered, Mapping)
            else None
        )
        if not isinstance(receipt_path, str) or not receipt_path:
            raise RuntimeError(
                "student requires the same-seed teacher training receipt"
            )
        try:
            receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("could not read the teacher training receipt") from exc
        if not isinstance(receipt, Mapping):
            raise TypeError("teacher training receipt must be one JSON object")
        if (
            receipt.get("recipe_id") != Direct49TeacherPlugin.recipe_id
            or receipt.get("training_seed") != request.seed
        ):
            raise RuntimeError("teacher receipt recipe or seed differs")
        checkpoint_path = receipt.get("alignment_checkpoint_path")
        checkpoint_identity = receipt.get("alignment_checkpoint_identity")
        if (
            not isinstance(checkpoint_path, str)
            or not checkpoint_path
            or not isinstance(checkpoint_identity, str)
            or len(checkpoint_identity) != 64
            or any(
                character not in "0123456789abcdef" for character in checkpoint_identity
            )
        ):
            raise RuntimeError(
                "teacher receipt lacks a valid alignment artifact locator"
            )
        return {
            "teacher_alignment_checkpoint_path": checkpoint_path,
            "teacher_alignment_checkpoint_identity": checkpoint_identity,
        }

    @staticmethod
    def _validate_teacher_disconnected(checkpoint_path: Any) -> None:
        if not isinstance(checkpoint_path, str) or not checkpoint_path:
            raise RuntimeError("student final checkpoint path is missing")
        try:
            metadata = json.loads(
                (Path(checkpoint_path) / "training_meta.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("could not read student final metadata") from exc
        runner_audit = (
            metadata.get("runner_audit") if isinstance(metadata, Mapping) else None
        )
        method_metadata = (
            runner_audit.get("method_metadata")
            if isinstance(runner_audit, Mapping)
            else None
        )
        if (
            not isinstance(method_metadata, Mapping)
            or method_metadata.get(
                "teacher_connection_exported_or_active_during_rule_sft_or_inference"
            )
            is not False
        ):
            raise RuntimeError("student final metadata does not prove teacher removal")

    def train(self, request: Any) -> Mapping[str, Any]:
        receipt = self._run_training(
            request,
            lineage=self._teacher_lineage(request),
        )
        self._validate_teacher_disconnected(receipt.get("checkpoint_path"))
        return receipt

    def evaluate(self, request: Any) -> Sequence[Mapping[str, Any]]:
        self._validate_teacher_disconnected(
            request.checkpoint_receipt.get("checkpoint_path")
        )
        return super().evaluate(request)


def build_teacher_plugin() -> Direct49TeacherPlugin:
    return Direct49TeacherPlugin()


def build_student_plugin() -> DistilledStudentPlugin:
    return DistilledStudentPlugin()
