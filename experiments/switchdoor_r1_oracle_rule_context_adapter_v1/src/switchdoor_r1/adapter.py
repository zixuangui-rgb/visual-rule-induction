"""The sole trainable module in R1: rule code to J2f history context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .vendor.j2_predictor import CONTEXT_DIM, LATENT_DIM, LATENT_TOKENS

RULE_CODE_DIM = 4
ADAPTER_HIDDEN_DIM = 32
ADAPTER_OUTPUT_DIM = CONTEXT_DIM
EXPECTED_ADAPTER_PARAMETERS = 4_384
INTERACT_ACTION = 4
BLIND_RULE_CODE = (0.5, -0.5, 0.5, -0.5)


class AdapterContractError(ValueError):
    """The registered R1 adapter tensor contract was violated."""


@dataclass(frozen=True)
class RuleConditionedPrediction:
    normalized_delta: torch.Tensor
    next_latent: torch.Tensor


class RuleContextAdapter(nn.Module):
    """Map a deterministic two-field code to an additive context residual."""

    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(RULE_CODE_DIM, ADAPTER_HIDDEN_DIM)
        self.activation = nn.GELU()
        self.output = nn.Linear(ADAPTER_HIDDEN_DIM, ADAPTER_OUTPUT_DIM)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        count = adapter_parameter_count(self)
        if count != EXPECTED_ADAPTER_PARAMETERS:
            raise AdapterContractError(
                f"adapter parameter count differs: {count} != {EXPECTED_ADAPTER_PARAMETERS}"
            )

    def forward(self, rule_code: torch.Tensor) -> torch.Tensor:
        if rule_code.ndim != 2 or rule_code.shape[1] != RULE_CODE_DIM:
            raise AdapterContractError("rule code must have shape [B,4]")
        if not rule_code.is_floating_point():
            rule_code = rule_code.float()
        if not bool(torch.isfinite(rule_code).all()):
            raise AdapterContractError("active rule code is non-finite")
        return self.output(self.activation(self.input(rule_code)))


def adapter_parameter_count(adapter: nn.Module) -> int:
    return sum(parameter.numel() for parameter in adapter.parameters())


def assert_zero_output_projection(adapter: RuleContextAdapter) -> None:
    if not torch.count_nonzero(adapter.output.weight).item() == 0:
        raise AdapterContractError("adapter output weight is not zero initialized")
    if not torch.count_nonzero(adapter.output.bias).item() == 0:
        raise AdapterContractError("adapter output bias is not zero initialized")


def build_adapter(
    seed: int,
    *,
    device: str | torch.device = "cpu",
) -> RuleContextAdapter:
    """Build a reproducible adapter without retaining a global RNG mutation."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise AdapterContractError("adapter seed must be a non-negative integer")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        adapter = RuleContextAdapter()
    adapter.to(device)
    assert_zero_output_projection(adapter)
    return adapter


def _validate_batch_contract(
    h_null: torch.Tensor,
    rule_code: torch.Tensor,
    action: torch.Tensor,
    valid_rule: torch.Tensor,
) -> None:
    if h_null.ndim != 2 or h_null.shape[1] != CONTEXT_DIM:
        raise AdapterContractError("h_null must have shape [B,128]")
    batch = h_null.shape[0]
    if tuple(rule_code.shape) != (batch, RULE_CODE_DIM):
        raise AdapterContractError("rule_code must have shape [B,4]")
    if tuple(action.shape) != (batch,):
        raise AdapterContractError("action must have shape [B]")
    if tuple(valid_rule.shape) != (batch,) or valid_rule.dtype != torch.bool:
        raise AdapterContractError("valid_rule must be bool [B]")
    if action.dtype == torch.bool or action.is_floating_point():
        raise AdapterContractError("action must use an integer dtype")
    if bool(((action < 0) | (action > INTERACT_ACTION)).any()):
        raise AdapterContractError("action is outside the five-action vocabulary")
    if h_null.device != rule_code.device or h_null.device != action.device:
        raise AdapterContractError("adapter inputs are on different devices")
    if h_null.device != valid_rule.device:
        raise AdapterContractError("valid_rule is on a different device")
    if not bool(torch.isfinite(h_null).all()):
        raise AdapterContractError("h_null is non-finite")


def _validate_valid_codes(
    rule_code: torch.Tensor,
    valid_rule: torch.Tensor,
    *,
    allow_blind_code: bool,
) -> None:
    rows = torch.nonzero(valid_rule, as_tuple=False).flatten()
    if rows.numel() == 0:
        return
    code = rule_code.index_select(0, rows)
    if not code.is_floating_point():
        code = code.float()
    if not bool(torch.isfinite(code).all()):
        raise AdapterContractError("valid rule rows contain a non-finite code")
    binary = ((code == 0) | (code == 1)).all(dim=1)
    semantic = binary & (code[:, :2].sum(dim=1) == 1) & (code[:, 2:].sum(dim=1) == 1)
    blind = torch.zeros_like(semantic)
    if allow_blind_code:
        blind = code.eq(torch.tensor(BLIND_RULE_CODE, dtype=code.dtype, device=code.device)).all(
            dim=1
        )
    if not bool((semantic | blind).all()):
        raise AdapterContractError(
            "valid rule code must be a factorized two-hot code or the registered "
            "blind-control sentinel"
        )


def condition_history_context(
    adapter: RuleContextAdapter,
    h_null: torch.Tensor,
    rule_code: torch.Tensor,
    action: torch.Tensor,
    valid_rule: torch.Tensor,
    *,
    allow_blind_code: bool = False,
) -> torch.Tensor:
    """Inject rules while exactly bypassing null rows and all MOVE actions."""

    _validate_batch_contract(h_null, rule_code, action, valid_rule)
    _validate_valid_codes(
        rule_code,
        valid_rule,
        allow_blind_code=allow_blind_code,
    )
    active = valid_rule & action.eq(INTERACT_ACTION)
    active_rows = torch.nonzero(active, as_tuple=False).flatten()
    if active_rows.numel() == 0:
        return h_null
    active_code = rule_code.index_select(0, active_rows).to(dtype=adapter.input.weight.dtype)
    context_delta = adapter(active_code).to(dtype=h_null.dtype)
    active_context = h_null.index_select(0, active_rows) + context_delta
    return h_null.index_copy(0, active_rows, active_context)


def predict_rule_conditioned_delta(
    predictor: Any,
    adapter: RuleContextAdapter,
    *,
    h_null: torch.Tensor,
    current: torch.Tensor,
    action: torch.Tensor,
    rule_code: torch.Tensor,
    valid_rule: torch.Tensor,
    allow_blind_code: bool = False,
) -> torch.Tensor:
    if current.ndim != 3 or tuple(current.shape[1:]) != (
        LATENT_TOKENS,
        LATENT_DIM,
    ):
        raise AdapterContractError("current latent must have shape [B,49,768]")
    if current.shape[0] != h_null.shape[0]:
        raise AdapterContractError("current and h_null batch sizes differ")
    context = condition_history_context(
        adapter,
        h_null,
        rule_code,
        action,
        valid_rule,
        allow_blind_code=allow_blind_code,
    )
    predicted = predictor.predict_normalized_delta(context, current, action)
    if tuple(predicted.shape) != tuple(current.shape):
        raise AdapterContractError("Predictor normalized delta shape differs")
    if not bool(torch.isfinite(predicted).all()):
        raise AdapterContractError("Predictor normalized delta is non-finite")
    return predicted


def predict_rule_conditioned(
    predictor: Any,
    adapter: RuleContextAdapter,
    *,
    h_null: torch.Tensor,
    current: torch.Tensor,
    action: torch.Tensor,
    rule_code: torch.Tensor,
    valid_rule: torch.Tensor,
    residual_scale: float,
    allow_blind_code: bool = False,
) -> RuleConditionedPrediction:
    if not isinstance(residual_scale, (int, float)) or residual_scale <= 0:
        raise AdapterContractError("residual_scale must be positive")
    normalized_delta = predict_rule_conditioned_delta(
        predictor,
        adapter,
        h_null=h_null,
        current=current,
        action=action,
        rule_code=rule_code,
        valid_rule=valid_rule,
        allow_blind_code=allow_blind_code,
    )
    next_latent = current.float() + normalized_delta * float(residual_scale)
    if not bool(torch.isfinite(next_latent).all()):
        raise AdapterContractError("rule-conditioned next latent is non-finite")
    return RuleConditionedPrediction(
        normalized_delta=normalized_delta,
        next_latent=next_latent,
    )


def assert_exact_bypass(
    predictor: Any,
    adapter: RuleContextAdapter,
    *,
    h_null: torch.Tensor,
    current: torch.Tensor,
    action: torch.Tensor,
    rule_code: torch.Tensor,
    valid_rule: torch.Tensor,
    allow_blind_code: bool = False,
) -> None:
    """Fail closed unless null/MOVE rows reproduce frozen P0 bitwise."""

    inactive = ~(valid_rule & action.eq(INTERACT_ACTION))
    if not bool(inactive.any()):
        raise AdapterContractError("exact-bypass audit has no inactive rows")
    # Both calls must use the same inference kernel.  Mixing a grad-enabled
    # baseline with a no-grad null branch can select different Transformer
    # fast paths and create harmless round-off that looks like a bypass error.
    with torch.no_grad():
        conditioned = predict_rule_conditioned_delta(
            predictor,
            adapter,
            h_null=h_null,
            current=current,
            action=action,
            rule_code=rule_code,
            valid_rule=valid_rule,
            allow_blind_code=allow_blind_code,
        )
        baseline = predictor.predict_normalized_delta(
            h_null.detach(),
            current,
            action,
        ).detach()
    rows = torch.nonzero(inactive, as_tuple=False).flatten()
    if not torch.equal(
        conditioned.index_select(0, rows),
        baseline.index_select(0, rows),
    ):
        raise AdapterContractError("null/MOVE branch does not exactly reproduce P0")
