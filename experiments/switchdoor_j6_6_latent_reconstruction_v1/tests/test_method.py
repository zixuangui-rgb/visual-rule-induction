from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from j66_latent_reconstruction.method import (
    LatentReconstructionDecoder,
    aggregate_reconstruction_statistics,
    alignment_objective,
    normalized_latent_reconstruction_loss,
)


def test_decoder_uses_only_base_token_argument_and_has_registered_shape() -> None:
    decoder = LatentReconstructionDecoder(
        llm_hidden_size=64, latent_dim=32, attention_heads=4, mlp_width=48
    )
    base = torch.randn(2, 16, 64, requires_grad=True)
    prediction = decoder(base)
    assert prediction.shape == (2, 49, 32)
    prediction.sum().backward()
    assert base.grad is not None
    with pytest.raises(ValueError):
        decoder(torch.randn(2, 15, 64))


def test_reconstruction_target_is_stop_gradient() -> None:
    prediction = torch.randn(2, 49, 32, requires_grad=True)
    target = torch.randn(2, 49, 32, requires_grad=True)
    loss, metrics = normalized_latent_reconstruction_loss(prediction, target)
    loss.backward()
    assert prediction.grad is not None
    assert target.grad is None
    assert set(metrics) == {
        "normalized_mse",
        "mean_patch_cosine",
        "squared_error_sum",
        "target_sum",
        "target_squared_sum",
        "element_count",
    }


def test_identical_reconstruction_is_near_zero() -> None:
    target = torch.randn(2, 49, 32)
    loss, metrics = normalized_latent_reconstruction_loss(target.clone(), target)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)
    assert float(metrics["mean_patch_cosine"]) == pytest.approx(1.0, abs=1e-6)


def test_reconstruction_loss_is_stably_computed_in_fp32() -> None:
    prediction = torch.randn(2, 49, 32, dtype=torch.float16, requires_grad=True)
    target = torch.randn(2, 49, 32, dtype=torch.float16)
    loss, _ = normalized_latent_reconstruction_loss(prediction, target)
    assert loss.dtype == torch.float32
    loss.backward()
    assert prediction.grad is not None


def test_reconstruction_loss_supports_core_derived_frame_weights() -> None:
    prediction = torch.randn(2, 49, 32)
    target = torch.randn(2, 49, 32)
    first, _ = normalized_latent_reconstruction_loss(prediction[:1], target[:1])
    second, _ = normalized_latent_reconstruction_loss(prediction[1:], target[1:])
    weighted, _ = normalized_latent_reconstruction_loss(
        prediction,
        target,
        frame_weights=torch.tensor([0.75, 0.25]),
    )
    assert float(weighted) == pytest.approx(float(0.75 * first + 0.25 * second))


def test_alignment_weight_is_frozen() -> None:
    assert float(
        alignment_objective(torch.tensor(2.0), torch.tensor(3.0))
    ) == pytest.approx(2.3)
    with pytest.raises(ValueError):
        alignment_objective(torch.tensor(2.0), torch.tensor(3.0), weight=0.2)


def test_dataset_r2_aggregates_additive_statistics() -> None:
    target = torch.randn(4, 49, 32)
    rows = []
    for chunk in target.chunk(2):
        _, receipt = normalized_latent_reconstruction_loss(chunk.clone(), chunk)
        rows.append(receipt)
    aggregate = aggregate_reconstruction_statistics(rows)
    assert aggregate["dataset_aggregated_variance_normalized_r2"] == pytest.approx(1.0)
