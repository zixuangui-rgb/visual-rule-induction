from __future__ import annotations

import pytest

from j6_direct_latent.scoring import (
    paired_root_bootstrap_difference,
    score_rule_predictions,
)


def _rows(prediction: str | None = None):
    return [
        {
            "sample_id": f"{root}_{rule}",
            "root_id": root,
            "gold_rule_id": rule,
            "predicted_rule_id": rule if prediction is None else prediction,
        }
        for root in ("r0", "r1")
        for rule in ("C0", "C1", "C2", "C3")
    ]


def test_perfect_and_constant_baselines() -> None:
    perfect = score_rule_predictions(_rows())
    constant = score_rule_predictions(_rows("C0"))
    assert perfect["root_macro_single_factor_edge_exact"] == 1.0
    assert perfect["root_macro_full_rule_exact"] == 1.0
    assert constant["root_macro_full_rule_exact"] == 0.25
    assert constant["root_macro_single_factor_edge_exact"] == 0.0
    assert constant["prediction_distribution"] == {"C0": 8}


def test_paired_bootstrap_uses_roots_not_rows() -> None:
    perfect = score_rule_predictions(_rows())
    constant = score_rule_predictions(_rows("C0"))
    contrast = paired_root_bootstrap_difference(
        perfect,
        constant,
        metric="full_rule_exact",
        resamples=100,
        seed=7,
    )
    assert contrast["difference"] == pytest.approx(0.75)
    assert contrast["ci95_low"] == pytest.approx(0.75)
    assert contrast["ci95_high"] == pytest.approx(0.75)
