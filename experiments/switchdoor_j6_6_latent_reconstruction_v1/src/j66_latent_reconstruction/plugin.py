from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from .config import load_config
from .method import (
    LatentReconstructionDecoder,
    alignment_objective,
    normalized_latent_reconstruction_loss,
)


class LatentReconstructionPlugin:
    """Method-only hooks for the core-owned J6 two-stage runner."""

    recipe_id = "j66.latent_reconstruction"

    def __init__(self) -> None:
        config = load_config()
        self.method_config = {
            "protocol_id": config["protocol_id"],
            "reconstruction": deepcopy(config["reconstruction"]),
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
        *, llm_hidden_size: int, suite_config: Mapping[str, Any]
    ) -> Any:
        """Build the registered global16 bridge without shadowing suite facts."""

        from switchdoor_j6_method_core import build_global16_projector

        return build_global16_projector(llm_hidden_size, suite_config)

    def build_decoder(
        self, *, llm_hidden_size: int, suite_config: Mapping[str, Any]
    ) -> LatentReconstructionDecoder:
        config = self.method_config["reconstruction"]
        latent_shape = suite_config["encoder"]["latent_shape"]
        input_tokens = suite_config["global16_reference"]["soft_tokens_per_frame"]
        return LatentReconstructionDecoder(
            llm_hidden_size=llm_hidden_size,
            latent_dim=int(latent_shape[1]),
            input_tokens=int(input_tokens),
            output_tokens=int(latent_shape[0]),
            attention_heads=int(config["decoder_attention_heads"]),
            mlp_width=int(config["decoder_mlp_width"]),
        )

    @staticmethod
    def reconstruction_loss(
        prediction: Any,
        target: Any,
        frame_weights: Any | None = None,
    ) -> Any:
        return normalized_latent_reconstruction_loss(
            prediction,
            target,
            frame_weights=frame_weights,
        )

    @staticmethod
    def combine_alignment_loss(alignment_loss: Any, reconstruction_loss: Any) -> Any:
        return alignment_objective(alignment_loss, reconstruction_loss)

    @staticmethod
    def checkpoint_metadata_contract(stage: str) -> dict[str, Any]:
        """Describe the method-specific component manifest required from a backend."""

        if stage == "alignment":
            roles = ("projector", "reconstruction_decoder")
        elif stage == "final":
            roles = ("projector", "rank16_lora")
        else:
            raise ValueError("checkpoint stage must be alignment or final")
        return {
            "reconstruction_decoder_exported_for_rule_sft_or_inference": False,
            "required_exported_component_roles": roles,
        }

    @classmethod
    def _validate_component_manifest(cls, checkpoint_path: Any, *, stage: str) -> None:
        if not isinstance(checkpoint_path, str) or not checkpoint_path:
            raise RuntimeError(f"{stage} checkpoint path is missing")
        metadata_name = (
            "alignment_meta.json" if stage == "alignment" else "training_meta.json"
        )
        try:
            metadata = json.loads(
                (Path(checkpoint_path) / metadata_name).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"could not read {stage} checkpoint metadata") from exc
        if not isinstance(metadata, Mapping):
            raise TypeError(f"{stage} checkpoint metadata must be one JSON object")
        method_metadata = (
            metadata.get("method_metadata")
            if stage == "alignment"
            else (
                metadata.get("runner_audit", {}).get("method_metadata")
                if isinstance(metadata.get("runner_audit"), Mapping)
                else None
            )
        )
        weight_files = metadata.get("weight_files")
        if not isinstance(method_metadata, Mapping) or not isinstance(
            weight_files, list
        ):
            raise TypeError(f"{stage} component manifest is missing")
        roles_by_file = method_metadata.get("weight_file_roles")
        contract = cls.checkpoint_metadata_contract(stage)
        if (
            method_metadata.get(
                "reconstruction_decoder_exported_for_rule_sft_or_inference"
            )
            is not False
            or not isinstance(roles_by_file, Mapping)
            or set(roles_by_file) != set(weight_files)
        ):
            raise RuntimeError(f"{stage} component manifest differs")
        observed_roles: set[str] = set()
        allowed_roles = set(contract["required_exported_component_roles"])
        for roles in roles_by_file.values():
            if (
                not isinstance(roles, list)
                or not roles
                or len(set(roles)) != len(roles)
                or not set(roles) <= allowed_roles
            ):
                raise RuntimeError(f"{stage} weight roles differ")
            observed_roles.update(roles)
        if observed_roles != allowed_roles:
            raise RuntimeError(f"{stage} checkpoint component coverage differs")
        if stage == "alignment":
            sidecar = method_metadata.get("method_diagnostics_sidecar")
            summary = method_metadata.get("method_diagnostics")
            if (
                not isinstance(sidecar, Mapping)
                or set(sidecar) != {"path", "sha256"}
                or sidecar.get("path") != "method_diagnostics.json"
                or not isinstance(summary, Mapping)
            ):
                raise RuntimeError("alignment diagnostic sidecar receipt differs")
            diagnostic_path = Path(checkpoint_path) / "method_diagnostics.json"
            try:
                raw = diagnostic_path.read_bytes()
                diagnostic = json.loads(raw)
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError("could not read alignment diagnostics") from exc
            if (
                hashlib.sha256(raw).hexdigest() != sidecar.get("sha256")
                or diagnostic != summary
            ):
                raise RuntimeError("alignment diagnostics differ from their receipt")

    def train(self, request: Any) -> Mapping[str, Any]:
        from switchdoor_j6_method_core.runner import (
            load_tensor_backend,
            run_two_stage_training,
        )

        method = self.runtime_spec()
        backend = load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        receipt = run_two_stage_training(request, backend=backend, method=method)
        self._validate_component_manifest(
            receipt.get("alignment_checkpoint_path"),
            stage="alignment",
        )
        self._validate_component_manifest(
            receipt.get("checkpoint_path"),
            stage="final",
        )
        return receipt

    def evaluate(self, request: Any) -> Sequence[Mapping[str, Any]]:
        from switchdoor_j6_method_core.runner import (
            load_tensor_backend,
            run_candidate_evaluation,
        )

        method = self.runtime_spec()
        self._validate_component_manifest(
            request.checkpoint_receipt.get("checkpoint_path"),
            stage="final",
        )
        backend = load_tensor_backend(
            request.runtime, suite_config=request.suite_config, method=method
        )
        return run_candidate_evaluation(request, backend=backend, method=method)


def build_plugin() -> LatentReconstructionPlugin:
    return LatentReconstructionPlugin()
