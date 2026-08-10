"""Deterministic no-model backend used only to test the shared scientific runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .domain import RULE_ORDER, RULE_VALUE_WEIGHTS


class SmokeTensorBackend:
    def __init__(self, runtime: dict[str, Any]) -> None:
        if runtime.get("smoke_backend_only") is not True:
            raise RuntimeError("smoke backend requires smoke_backend_only=true")
        self.runtime = runtime
        self.context: dict[str, Any] = {}

    def execution_attestation(self) -> dict[str, Any]:
        return dict(self.runtime["execution_attestation"])

    def begin_alignment(
        self, *, context: dict[str, Any], method: Any
    ) -> dict[str, Any]:
        self.context = dict(context)
        return {
            "trainable_scope": list(
                context["recipe_contract"]["alignment_trainable_scope"]
            ),
            "encoder_frozen": True,
            "language_model_frozen": True,
            "raw_initialization_identity": context["scientific_bindings"][
                "raw_initialization_identity"
            ],
        }

    def alignment_step(self, batch: Any) -> dict[str, Any]:
        return {
            "contract_identity": batch.contract_identity,
            "loss": 1.0,
            "optimizer_step": True,
        }

    def save_alignment_checkpoint(
        self, *, context: dict[str, Any], method: Any
    ) -> dict[str, Any]:
        root = Path(context["output_dir"]) / "alignment_checkpoint"
        root.mkdir(parents=True, exist_ok=True)
        (root / "alignment_weights.bin").write_bytes(b"smoke-alignment-v1")
        return {
            "checkpoint_path": str(root),
            "weight_files": ["alignment_weights.bin"],
            "method_metadata": {"smoke": True},
        }

    def begin_rule_sft(self, *, context: dict[str, Any], method: Any) -> dict[str, Any]:
        return {
            "trainable_scope": list(context["recipe_contract"]["rule_trainable_scope"]),
            "projector_frozen": True,
            "lora_rank": 16,
            "lora_initialization_identity": context["scientific_bindings"][
                "lora_initialization_identity"
            ],
            "paired_stochastic_stream_identity": context["scientific_bindings"][
                "paired_stochastic_stream_identity"
            ],
        }

    def rule_step(self, batch: Any) -> dict[str, Any]:
        return {
            "contract_identity": batch.contract_identity,
            "loss": 0.5,
            "optimizer_step": True,
        }

    def save_checkpoint(
        self, *, context: dict[str, Any], method: Any
    ) -> dict[str, Any]:
        root = Path(context["output_dir"]) / "final_checkpoint"
        root.mkdir(parents=True, exist_ok=True)
        (root / "trainable_weights.bin").write_bytes(b"smoke-final-v1")
        return {
            "checkpoint_path": str(root),
            "weight_files": ["trainable_weights.bin"],
            "method_metadata": {"smoke": True},
        }

    def load_checkpoint(self, *, context: dict[str, Any]) -> dict[str, Any]:
        return {"checkpoint_identity": context["checkpoint_identity"]}

    def candidate_token_log_likelihoods(
        self, *, examples: Any, context: dict[str, Any]
    ) -> list[dict[str, Any]]:
        return [
            {
                "record_key": example.record_key,
                "candidate_token_log_likelihoods": {
                    rule_id: {field: [0.0] for field in RULE_VALUE_WEIGHTS}
                    for rule_id in RULE_ORDER
                },
            }
            for example in examples
        ]


def build_backend(
    *, runtime: dict[str, Any], suite_config: Any, method: Any
) -> SmokeTensorBackend:
    return SmokeTensorBackend(runtime)
