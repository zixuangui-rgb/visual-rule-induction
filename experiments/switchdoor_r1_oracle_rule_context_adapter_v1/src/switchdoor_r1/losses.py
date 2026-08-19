"""Root-first normalized-delta objectives for R1."""

from __future__ import annotations

from dataclasses import dataclass

import torch

ZERO_ENERGY_EPSILON = 1.0e-8
NEUTRAL_WEIGHT = 0.25
NEUTRAL_PAIR_WEIGHT = 0.5
NEUTRAL_BASE_WEIGHT = 0.5
MAPPING_FACTOR = 0
RESPONSE_FACTOR = 1
NEUTRAL_FACTOR = 2


class LossContractError(ValueError):
    """A registered loss denominator or pairing contract was violated."""


@dataclass(frozen=True)
class R1LossTerms:
    total: torch.Tensor
    absolute: torch.Tensor
    counterfactual: torch.Tensor
    neutral_pair: torch.Tensor
    neutral_base: torch.Tensor

    def detached(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach().cpu().item()),
            "absolute": float(self.absolute.detach().cpu().item()),
            "counterfactual": float(self.counterfactual.detach().cpu().item()),
            "neutral_pair": float(self.neutral_pair.detach().cpu().item()),
            "neutral_base": float(self.neutral_base.detach().cpu().item()),
        }


def _validate_row_tensors(
    predicted: torch.Tensor,
    target: torch.Tensor,
    root_index: torch.Tensor,
) -> None:
    if predicted.shape != target.shape or predicted.ndim < 2:
        raise LossContractError("predicted and target tensors must share [N,...]")
    if tuple(root_index.shape) != (predicted.shape[0],):
        raise LossContractError("root_index must have shape [N]")
    if root_index.dtype == torch.bool or root_index.is_floating_point():
        raise LossContractError("root_index must use an integer dtype")
    if predicted.device != target.device or predicted.device != root_index.device:
        raise LossContractError("loss tensors are on different devices")
    if not bool(torch.isfinite(predicted).all()):
        raise LossContractError("predicted normalized delta is non-finite")
    if not bool(torch.isfinite(target).all()):
        raise LossContractError("target normalized delta is non-finite")


def _mean_features(value: torch.Tensor) -> torch.Tensor:
    dimensions = tuple(range(1, value.ndim))
    return value.mean(dim=dimensions)


def relative_mse_rows(
    predicted: torch.Tensor,
    target: torch.Tensor,
    *,
    zero_energy_epsilon: float = ZERO_ENERGY_EPSILON,
) -> torch.Tensor:
    """Per-row relative MSE, using raw MSE for near-zero target energy."""

    if predicted.shape != target.shape or predicted.ndim < 2:
        raise LossContractError("relative MSE tensors must share [N,...]")
    if zero_energy_epsilon <= 0:
        raise LossContractError("zero-energy epsilon must be positive")
    error = _mean_features((predicted - target).square())
    energy = _mean_features(target.square())
    return torch.where(
        energy > zero_energy_epsilon,
        error / energy.clamp_min(zero_energy_epsilon),
        error,
    )


def _root_first_mean(
    values: torch.Tensor,
    row_roots: torch.Tensor,
    *,
    all_roots: torch.Tensor,
    label: str,
) -> torch.Tensor:
    if values.ndim != 1 or tuple(row_roots.shape) != tuple(values.shape):
        raise LossContractError(f"{label} values/root shapes differ")
    if values.numel() == 0:
        raise LossContractError(f"{label} has an empty denominator")
    roots = torch.unique(all_roots, sorted=True)
    present = torch.unique(row_roots, sorted=True)
    if not torch.equal(roots, present):
        raise LossContractError(f"{label} does not cover every root")
    per_root: list[torch.Tensor] = []
    for root in roots:
        selected = values[row_roots == root]
        if selected.numel() == 0:
            raise LossContractError(f"{label} root denominator is empty")
        per_root.append(selected.mean())
    return torch.stack(per_root).mean()


def _root_factor_equal_mean(
    values: torch.Tensor,
    row_roots: torch.Tensor,
    factors: torch.Tensor,
    *,
    all_roots: torch.Tensor,
    required_factors: tuple[int, ...],
    label: str,
) -> torch.Tensor:
    if tuple(factors.shape) != tuple(values.shape):
        raise LossContractError(f"{label} factor shape differs")
    if factors.dtype == torch.bool or factors.is_floating_point():
        raise LossContractError(f"{label} factors must use an integer dtype")
    roots = torch.unique(all_roots, sorted=True)
    present = torch.unique(row_roots, sorted=True)
    if not torch.equal(roots, present):
        raise LossContractError(f"{label} does not cover every root")
    per_root: list[torch.Tensor] = []
    for root in roots:
        factor_means: list[torch.Tensor] = []
        for factor in required_factors:
            selected = values[(row_roots == root) & (factors == factor)]
            if selected.numel() == 0:
                raise LossContractError(f"{label} root lacks registered factor {factor}")
            factor_means.append(selected.mean())
        per_root.append(torch.stack(factor_means).mean())
    return torch.stack(per_root).mean()


def _validate_pairs(
    pairs: torch.Tensor,
    root_index: torch.Tensor,
    *,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if pairs.ndim != 2 or tuple(pairs.shape[1:]) != (2,):
        raise LossContractError(f"{label} pairs must have shape [P,2]")
    if pairs.dtype == torch.bool or pairs.is_floating_point():
        raise LossContractError(f"{label} pairs must use an integer dtype")
    if pairs.device != root_index.device:
        raise LossContractError(f"{label} pairs are on a different device")
    if pairs.numel() == 0:
        raise LossContractError(f"{label} pair denominator is empty")
    if bool(((pairs < 0) | (pairs >= root_index.shape[0])).any()):
        raise LossContractError(f"{label} pair index is outside the batch")
    left = pairs[:, 0].long()
    right = pairs[:, 1].long()
    if bool((left == right).any()):
        raise LossContractError(f"{label} contains a self-pair")
    left_roots = root_index.index_select(0, left)
    right_roots = root_index.index_select(0, right)
    if not torch.equal(left_roots, right_roots):
        raise LossContractError(f"{label} pair crosses roots")
    return left, right, left_roots


def compute_r1_loss(
    predicted_delta: torch.Tensor,
    target_delta: torch.Tensor,
    base_delta: torch.Tensor,
    *,
    root_index: torch.Tensor,
    row_factor: torch.Tensor,
    counterfactual_pairs: torch.Tensor,
    counterfactual_pair_factor: torch.Tensor,
    neutral_pairs: torch.Tensor,
    neutral_mask: torch.Tensor,
    absolute_mask: torch.Tensor | None = None,
    zero_energy_epsilon: float = ZERO_ENERGY_EPSILON,
) -> R1LossTerms:
    """Compute ``L_abs + L_cf + .25*(.5*L_pair + .5*L_base)``.

    Every term is reduced within root before roots are averaged. Missing a term
    for any root is a contract failure rather than a silently changed estimand.
    """

    _validate_row_tensors(predicted_delta, target_delta, root_index)
    if base_delta.shape != predicted_delta.shape:
        raise LossContractError("base normalized delta shape differs")
    if not bool(torch.isfinite(base_delta).all()):
        raise LossContractError("base normalized delta is non-finite")
    rows = predicted_delta.shape[0]
    if tuple(neutral_mask.shape) != (rows,) or neutral_mask.dtype != torch.bool:
        raise LossContractError("neutral_mask must be bool [N]")
    if tuple(row_factor.shape) != (rows,):
        raise LossContractError("row_factor must have shape [N]")
    if row_factor.device != root_index.device:
        raise LossContractError("row_factor is on a different device")
    if row_factor.dtype == torch.bool or row_factor.is_floating_point():
        raise LossContractError("row_factor must use an integer dtype")
    if bool(((row_factor < MAPPING_FACTOR) | (row_factor > NEUTRAL_FACTOR)).any()):
        raise LossContractError("row_factor is outside mapping/response/neutral")
    if not torch.equal(neutral_mask, row_factor.eq(NEUTRAL_FACTOR)):
        raise LossContractError("neutral_mask and row_factor disagree")
    if absolute_mask is None:
        absolute_mask = torch.ones(rows, dtype=torch.bool, device=root_index.device)
    if tuple(absolute_mask.shape) != (rows,) or absolute_mask.dtype != torch.bool:
        raise LossContractError("absolute_mask must be bool [N]")
    all_roots = root_index

    per_row_absolute = relative_mse_rows(
        predicted_delta,
        target_delta,
        zero_energy_epsilon=zero_energy_epsilon,
    )
    absolute = _root_factor_equal_mean(
        per_row_absolute[absolute_mask],
        root_index[absolute_mask],
        row_factor[absolute_mask],
        all_roots=all_roots,
        required_factors=(MAPPING_FACTOR, RESPONSE_FACTOR, NEUTRAL_FACTOR),
        label="absolute",
    )

    cf_left, cf_right, cf_roots = _validate_pairs(
        counterfactual_pairs,
        root_index,
        label="counterfactual",
    )
    if tuple(counterfactual_pair_factor.shape) != (counterfactual_pairs.shape[0],):
        raise LossContractError("counterfactual_pair_factor shape differs")
    if counterfactual_pair_factor.device != root_index.device:
        raise LossContractError("counterfactual_pair_factor is on a different device")
    if (
        counterfactual_pair_factor.dtype == torch.bool
        or counterfactual_pair_factor.is_floating_point()
        or bool(
            (
                (counterfactual_pair_factor < MAPPING_FACTOR)
                | (counterfactual_pair_factor > RESPONSE_FACTOR)
            ).any()
        )
    ):
        raise LossContractError("counterfactual_pair_factor must encode mapping/response")
    if not torch.equal(
        row_factor.index_select(0, cf_left),
        counterfactual_pair_factor,
    ) or not torch.equal(
        row_factor.index_select(0, cf_right),
        counterfactual_pair_factor,
    ):
        raise LossContractError("counterfactual pair/factor metadata disagree")
    predicted_difference = predicted_delta.index_select(
        0,
        cf_left,
    ) - predicted_delta.index_select(0, cf_right)
    target_difference = target_delta.index_select(
        0,
        cf_left,
    ) - target_delta.index_select(0, cf_right)
    counterfactual = _root_factor_equal_mean(
        relative_mse_rows(
            predicted_difference,
            target_difference,
            zero_energy_epsilon=zero_energy_epsilon,
        ),
        cf_roots,
        counterfactual_pair_factor,
        all_roots=all_roots,
        required_factors=(MAPPING_FACTOR, RESPONSE_FACTOR),
        label="counterfactual",
    )

    neutral_left, neutral_right, neutral_roots = _validate_pairs(
        neutral_pairs,
        root_index,
        label="neutral",
    )
    if not bool(
        (
            row_factor.index_select(0, neutral_left).eq(NEUTRAL_FACTOR)
            & row_factor.index_select(0, neutral_right).eq(NEUTRAL_FACTOR)
        ).all()
    ):
        raise LossContractError("neutral pair contains a non-neutral row")
    neutral_pair_rows = _mean_features(
        (
            predicted_delta.index_select(0, neutral_left)
            - predicted_delta.index_select(0, neutral_right)
        ).square()
    )
    neutral_pair = _root_first_mean(
        neutral_pair_rows,
        neutral_roots,
        all_roots=all_roots,
        label="neutral_pair",
    )

    neutral_base_rows = _mean_features((predicted_delta - base_delta.detach()).square())
    neutral_base = _root_first_mean(
        neutral_base_rows[neutral_mask],
        root_index[neutral_mask],
        all_roots=all_roots,
        label="neutral_base",
    )
    total = (
        absolute
        + counterfactual
        + NEUTRAL_WEIGHT * (NEUTRAL_PAIR_WEIGHT * neutral_pair + NEUTRAL_BASE_WEIGHT * neutral_base)
    )
    if not bool(torch.isfinite(total)):
        raise LossContractError("R1 total loss is non-finite")
    return R1LossTerms(
        total=total,
        absolute=absolute,
        counterfactual=counterfactual,
        neutral_pair=neutral_pair,
        neutral_base=neutral_base,
    )
