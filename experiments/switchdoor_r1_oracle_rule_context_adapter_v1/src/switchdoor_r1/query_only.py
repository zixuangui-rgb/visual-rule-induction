"""Construction and audit of the frozen J2f masked-history context."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from .sources import SourceBindingError, assert_frozen
from .vendor.j2_predictor import CONTEXT_DIM, LATENT_DIM, LATENT_TOKENS

SUPPORT_TRANSITIONS = 2
INTERACT_ACTION = 4


@dataclass(frozen=True)
class QueryOnlyReceipt:
    batch_size: int
    context_shape: tuple[int, int]
    context_sha256: str
    zero_vs_nonzero_placeholder_exact: bool
    all_history_valid_false: bool
    support_transition_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise SourceBindingError("Predictor has no parameters") from exc


def _placeholder(
    batch_size: int,
    *,
    device: torch.device,
    nonzero: bool,
) -> torch.Tensor:
    shape = (batch_size, SUPPORT_TRANSITIONS, LATENT_TOKENS, LATENT_DIM)
    if not nonzero:
        return torch.zeros(shape, dtype=torch.float32, device=device)
    count = SUPPORT_TRANSITIONS * LATENT_TOKENS * LATENT_DIM
    values = torch.linspace(-1.0, 1.0, count, dtype=torch.float32, device=device)
    return values.reshape(1, SUPPORT_TRANSITIONS, LATENT_TOKENS, LATENT_DIM).expand(
        batch_size,
        -1,
        -1,
        -1,
    )


def _masked_context(
    predictor: nn.Module,
    *,
    batch_size: int,
    nonzero_placeholder: bool,
) -> torch.Tensor:
    if batch_size <= 0:
        raise SourceBindingError("query-only context batch size must be positive")
    device = _model_device(predictor)
    before = _placeholder(
        batch_size,
        device=device,
        nonzero=nonzero_placeholder,
    )
    after = before.flip(-2) if nonzero_placeholder else before.clone()
    action = torch.full(
        (batch_size, SUPPORT_TRANSITIONS),
        INTERACT_ACTION,
        dtype=torch.long,
        device=device,
    )
    valid = torch.zeros(
        (batch_size, SUPPORT_TRANSITIONS),
        dtype=torch.bool,
        device=device,
    )
    with torch.no_grad():
        context = predictor.encode_history(before, action, after, valid).detach()
    if tuple(context.shape) != (batch_size, CONTEXT_DIM):
        raise SourceBindingError("masked-history context must have shape [B,128]")
    if not bool(torch.isfinite(context).all()):
        raise SourceBindingError("masked-history context is non-finite")
    return context


def _tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def prepare_query_only_context(
    predictor: nn.Module,
    *,
    batch_size: int = 1,
) -> tuple[torch.Tensor, QueryOnlyReceipt]:
    """Return lineage-specific ``h_null`` after exact placeholder invariance.

    Both support transitions are present in the tensor contract and both have
    ``history_valid=False``. Placeholder content is deliberately varied and the
    resulting contexts must be bitwise identical before R1 may train.
    """

    assert_frozen(predictor)
    zero = _masked_context(
        predictor,
        batch_size=batch_size,
        nonzero_placeholder=False,
    )
    nonzero = _masked_context(
        predictor,
        batch_size=batch_size,
        nonzero_placeholder=True,
    )
    exact = torch.equal(zero, nonzero)
    if not exact:
        maximum = float((zero - nonzero).abs().max().item())
        raise SourceBindingError(
            f"masked history depends on placeholder content; maximum absolute difference={maximum}"
        )
    receipt = QueryOnlyReceipt(
        batch_size=batch_size,
        context_shape=(batch_size, CONTEXT_DIM),
        context_sha256=_tensor_sha256(zero),
        zero_vs_nonzero_placeholder_exact=True,
        all_history_valid_false=True,
        support_transition_count=SUPPORT_TRANSITIONS,
    )
    return zero, receipt


def expand_query_only_context(context: torch.Tensor, batch_size: int) -> torch.Tensor:
    if context.ndim != 2 or context.shape[1] != CONTEXT_DIM:
        raise SourceBindingError("query-only context must end in dimension 128")
    if batch_size <= 0:
        raise SourceBindingError("expanded query-only batch size must be positive")
    if context.shape[0] == batch_size:
        return context
    if context.shape[0] != 1:
        raise SourceBindingError("query-only context can only be expanded from a singleton batch")
    return context.expand(batch_size, -1)
