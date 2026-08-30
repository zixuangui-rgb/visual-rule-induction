"""Registered Stage 7 trainable model factories.

The visual encoder is never constructed here: it remains the frozen upstream
V-JEPA encoder.  P-cont and V-cost deliberately reuse the already qualified
Stage 4B predictor/readout architectures so that this stage changes training
coverage and targets, not network capacity.
"""

from __future__ import annotations

import math
import random
import threading
from collections.abc import Mapping
from typing import Any

import torch
from switchdoor_stage4.model import StateAdapter
from switchdoor_stage4b.config import load_config as load_stage4b_config
from switchdoor_stage4b.model import build_predictor, build_readout, state_dict_sha256
from torch import nn

from .contracts import ContractError, canonical_sha256

P0_CANDIDATE_ID = "P0_stage4_broadcast_weighted_mse"
_FACTORY_RNG_LOCK = threading.Lock()


def model_state_schema_sha256(state: Mapping[str, Any]) -> str:
    """Hash the exact device-neutral tensor schema omitted by the upstream value hash."""

    if not state or any(
        not isinstance(name, str) or not isinstance(tensor, torch.Tensor)
        for name, tensor in state.items()
    ):
        raise ContractError("model state schema is empty or malformed")
    return canonical_sha256(
        {
            name: {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "layout": str(tensor.layout),
            }
            for name, tensor in sorted(state.items())
        }
    )


def _require_exact_state_schema(
    state: Mapping[str, Any], reference: Mapping[str, torch.Tensor], *, label: str
) -> None:
    if set(state) != set(reference):
        raise ContractError(f"{label} parameter roster differs from the registered architecture")
    for name, expected in reference.items():
        observed = state[name]
        if (
            not isinstance(observed, torch.Tensor)
            or observed.shape != expected.shape
            or observed.dtype != expected.dtype
            or observed.layout != expected.layout
        ):
            raise ContractError(f"{label} tensor schema differs from the registered architecture")


def _registered_seed(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError("registered job RNG seed must be a non-negative integer")
    return value


def seed_isolated_training_process(job_rng_seed: int) -> int:
    """Seed every RNG used by this reference implementation at job entry.

    This intentionally mutates process-global RNG state.  The protocol therefore
    requires one registered training job per worker process; parallel jobs use
    separate processes, never threads in one stochastic training process.
    """

    seed = _registered_seed(job_rng_seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def build_pcont(job_rng_seed: int) -> torch.nn.Module:
    """Build P-cont deterministically without mutating the caller's RNG state."""

    upstream = load_stage4b_config()
    with _FACTORY_RNG_LOCK, torch.random.fork_rng(devices=[]):
        # Parameters are constructed on CPU.  Seeding the CPU generator
        # directly avoids torch.manual_seed's process-global CUDA/MPS side effect.
        torch.random.default_generator.manual_seed(_registered_seed(job_rng_seed))
        return build_predictor(P0_CANDIDATE_ID, upstream["predictor_model"])


class RuleConditionedCostReadout(nn.Module):
    """V2-compatible state/value trunk with the minimum identifiable rule input."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        rule_dim = 32
        self.state = StateAdapter(config)
        # Stage 7 receives only the two evaluator-supplied oracle identities;
        # allocating an unused UNKNOWN embedding would add an unidentifiable parameter.
        self.rule = nn.Embedding(2, rule_dim)
        self.condition = nn.Sequential(
            nn.Linear(rule_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.output = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    def forward(
        self, successor_vjepa_latent: torch.Tensor, typed_rule_condition: torch.Tensor
    ) -> torch.Tensor:
        if (
            typed_rule_condition.ndim != 1
            or typed_rule_condition.shape[0] != successor_vjepa_latent.shape[0]
            or torch.is_floating_point(typed_rule_condition)
            or bool(((typed_rule_condition < 0) | (typed_rule_condition >= 2)).any())
        ):
            raise ContractError("V-cost typed rule must have shape [B] with a registered identity")
        condition = self.condition(self.rule(typed_rule_condition.long()))
        hidden = self.state(successor_vjepa_latent, condition).mean(dim=1)
        return self.output(hidden).squeeze(-1)


def build_vcost(job_rng_seed: int) -> RuleConditionedCostReadout:
    """Build V-cost deterministically without mutating the caller's RNG state."""

    upstream = load_stage4b_config()
    with _FACTORY_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_registered_seed(job_rng_seed))
        return RuleConditionedCostReadout(upstream["readout_model"])


def strict_warm_start(model: torch.nn.Module, checkpoint: Mapping[str, Any]) -> str:
    """Load an upstream state dict without silently accepting architecture drift.

    Server wrappers may use a different checkpoint container.  They must project
    it to ``{"model_state": state_dict, "model_state_sha256": ...}`` first.
    The declared digest is checked by the server binding layer; this function
    enforces tensor-key/shape compatibility and returns that declared identity.
    """

    state = checkpoint.get("model_state")
    digest = checkpoint.get("model_state_sha256")
    if not isinstance(state, Mapping) or not isinstance(digest, str) or len(digest) != 64:
        raise ContractError("warm-start checkpoint lacks a bound model state")
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ContractError("warm-start state contains a non-tensor value")
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ContractError("warm-start state contains a non-finite tensor")
    if state_dict_sha256(state) != digest:
        raise ContractError("warm-start state differs from its declared identity")
    _require_exact_state_schema(state, model.state_dict(), label="warm-start state")
    try:
        model.load_state_dict(dict(state), strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ContractError("warm-start state does not fit the registered architecture") from exc
    if state_dict_sha256(model.state_dict()) != digest:
        raise ContractError("loaded warm-start state differs from the checkpoint tensors")
    return digest


def strict_v2_warm_start(model: RuleConditionedCostReadout, checkpoint: Mapping[str, Any]) -> str:
    """Load the exact V2 state/value parameters while preserving the new zero rule branch."""

    state = checkpoint.get("model_state")
    digest = checkpoint.get("model_state_sha256")
    if not isinstance(state, Mapping) or not isinstance(digest, str) or len(digest) != 64:
        raise ContractError("V2 warm-start checkpoint lacks a bound model state")
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ContractError("V2 warm-start state contains a non-tensor value")
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ContractError("V2 warm-start state contains a non-finite tensor")
    if state_dict_sha256(state) != digest:
        raise ContractError("V2 warm-start state differs from its declared identity")
    # The reference is fully overwritten by the bound V2 state.  Preserve the
    # caller's registered job RNG stream while constructing it.
    with _FACTORY_RNG_LOCK, torch.random.fork_rng(devices=[]):
        reference = build_readout(load_stage4b_config()["readout_model"])
    _require_exact_state_schema(state, reference.state_dict(), label="V2 warm-start state")
    try:
        reference.load_state_dict(dict(state), strict=True)
        model.state.load_state_dict(reference.state.state_dict(), strict=True)
        model.output.load_state_dict(reference.output.state_dict(), strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ContractError("V2 state does not fit the registered V-cost warm start") from exc
    if state_dict_sha256(reference.state_dict()) != digest:
        raise ContractError("loaded V2 state differs from the checkpoint tensors")
    probe = torch.tensor([0, 1], dtype=torch.long, device=model.rule.weight.device)
    with torch.inference_mode():
        effect = model.condition(model.rule(probe))
        if not torch.equal(effect, torch.zeros_like(effect)):
            raise ContractError("V-cost rule branch is not zero-effect at warm start")
    return digest


def prepare_registered_initial_model(
    *,
    component: str,
    job_rng_seed: int,
    model: torch.nn.Module,
    upstream_checkpoint: Mapping[str, Any],
) -> dict[str, Any]:
    """Strictly warm-start and verify the exact trainable Stage 7 architecture."""

    def state_schema(module: torch.nn.Module) -> dict[str, tuple[int, ...]]:
        return {name: tuple(tensor.shape) for name, tensor in module.state_dict().items()}

    def trainable_names(module: torch.nn.Module) -> tuple[str, ...]:
        return tuple(
            name for name, parameter in module.named_parameters() if parameter.requires_grad
        )

    if component == "p_cont":
        registered = build_pcont(job_rng_seed)
        if type(model) is not type(registered) or state_schema(model) != state_schema(registered):
            raise ContractError("P-cont model is not the registered predictor architecture")
        upstream = strict_warm_start(model, upstream_checkpoint)
        residual_scale = upstream_checkpoint.get("residual_scale")
        if (
            isinstance(residual_scale, bool)
            or not isinstance(residual_scale, (int, float))
            or not math.isfinite(float(residual_scale))
            or float(residual_scale) <= 0
        ):
            raise ContractError("P0 checkpoint lacks its finite positive residual scale")
        predictor_residual_scale: float | None = float(residual_scale)
        warm_start_contract = "complete_p0_state_strict_load"
    elif component == "v_cost":
        registered = build_vcost(job_rng_seed)
        if (
            type(model) is not RuleConditionedCostReadout
            or type(model) is not type(registered)
            or state_schema(model) != state_schema(registered)
        ):
            raise ContractError("V-cost model is not the registered rule-conditioned readout")
        upstream = strict_v2_warm_start(model, upstream_checkpoint)
        strict_v2_warm_start(registered, upstream_checkpoint)
        if state_dict_sha256(model.state_dict()) != state_dict_sha256(registered.state_dict()):
            raise ContractError(
                "V-cost new rule branch differs from the registered seeded initialization"
            )
        predictor_residual_scale = None
        warm_start_contract = "v2_state_output_strict_load_plus_zero_effect_rule_branch"
    else:
        raise ContractError("unknown training component")
    if trainable_names(model) != trainable_names(registered):
        raise ContractError("trainable parameter roster differs from the registered architecture")
    state = model.state_dict()
    if not state or any(not torch.isfinite(tensor).all() for tensor in state.values()):
        raise ContractError("initial model state is empty or non-finite")
    initial = state_dict_sha256(state)
    if component == "p_cont" and initial != upstream:
        raise ContractError("P-cont strict warm start differs from its complete P0 state")
    return {
        "upstream_base_model_state_sha256": upstream,
        "initial_model_state_sha256": initial,
        "predictor_residual_scale": predictor_residual_scale,
        "warm_start_contract": warm_start_contract,
        "trainable_parameter_names": list(trainable_names(model)),
    }


def validate_registered_final_model_state(
    *, component: str, job_rng_seed: int, model_state: Mapping[str, Any]
) -> str:
    """Validate a saved final state against the registered architecture and hash it."""

    if not model_state or any(
        not isinstance(name, str) or not isinstance(tensor, torch.Tensor)
        for name, tensor in model_state.items()
    ):
        raise ContractError("final checkpoint model state is empty or malformed")
    if any(not torch.isfinite(tensor).all() for tensor in model_state.values()):
        raise ContractError("final checkpoint model state contains a non-finite tensor")
    if component == "p_cont":
        registered: torch.nn.Module = build_pcont(job_rng_seed)
    elif component == "v_cost":
        registered = build_vcost(job_rng_seed)
    else:
        raise ContractError("unknown training component")
    _require_exact_state_schema(
        model_state, registered.state_dict(), label="final checkpoint state"
    )
    input_digest = state_dict_sha256(model_state)
    try:
        registered.load_state_dict(dict(model_state), strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ContractError(
            "final checkpoint state does not fit the registered architecture"
        ) from exc
    if state_dict_sha256(registered.state_dict()) != input_digest:
        raise ContractError("loaded final state differs from the checkpoint tensors")
    return input_digest


__all__ = [
    "P0_CANDIDATE_ID",
    "RuleConditionedCostReadout",
    "build_pcont",
    "build_vcost",
    "model_state_schema_sha256",
    "prepare_registered_initial_model",
    "seed_isolated_training_process",
    "strict_v2_warm_start",
    "strict_warm_start",
    "validate_registered_final_model_state",
]
