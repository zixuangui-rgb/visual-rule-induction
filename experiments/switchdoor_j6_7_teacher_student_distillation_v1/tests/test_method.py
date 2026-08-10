from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from j67_teacher_student.method import (
    Direct49Projector,
    observable_candidate_kl_loss,
    observable_value_hidden_loss,
    student_alignment_objective,
)


def test_direct49_preserves_all_patch_tokens_and_adds_context() -> None:
    model = Direct49Projector(latent_dim=32, llm_hidden_size=48, mlp_width=64)
    frames = torch.randn(3, 49, 32)
    conditioned, base = model(
        frames,
        frame_indices=[0, 1, 2],
        incoming_actions=["START", "MOVE_UP", "INTERACT"],
        return_base=True,
    )
    assert base.shape == conditioned.shape == (3, 49, 48)
    assert not torch.equal(base, conditioned)


def test_candidate_kl_is_zero_for_identical_logits_and_teacher_is_detached() -> None:
    student = torch.randn(4, 3, requires_grad=True)
    teacher = student.detach().clone().requires_grad_()
    loss = observable_candidate_kl_loss(student, teacher)
    assert float(loss.detach()) == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert teacher.grad is None


def test_candidate_kl_masks_padding_for_variable_candidate_counts() -> None:
    student = torch.tensor([[1.0, 0.0, 99.0], [0.0, 1.0, 2.0]], requires_grad=True)
    teacher = torch.tensor([[1.0, 0.0, -99.0], [0.0, 1.0, 2.0]])
    mask = torch.tensor([[True, True, False], [True, True, True]])
    loss = observable_candidate_kl_loss(student, teacher, candidate_mask=mask)
    assert float(loss.detach()) == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert float(student.grad[0, 2]) == 0.0


def test_candidate_kl_rejects_rows_with_fewer_than_two_candidates() -> None:
    values = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        observable_candidate_kl_loss(
            values,
            values,
            candidate_mask=torch.tensor([[True, False, False], [True, True, False]]),
        )


def test_candidate_kl_uses_core_sample_weights_instead_of_raw_batch_mean() -> None:
    student = torch.tensor([[0.0, 0.0], [3.0, -3.0]])
    teacher = torch.zeros_like(student)
    first = observable_candidate_kl_loss(student[:1], teacher[:1])
    second = observable_candidate_kl_loss(student[1:], teacher[1:])
    weighted = observable_candidate_kl_loss(
        student,
        teacher,
        sample_weights=torch.tensor([0.75, 0.25]),
    )
    assert float(weighted) == pytest.approx(float(0.75 * first + 0.25 * second))


def test_hidden_loss_covers_paired_observable_value_spans_and_detaches_teacher() -> (
    None
):
    student = torch.randn(6, 16, requires_grad=True)
    teacher = student.detach().clone().requires_grad_()
    loss = observable_value_hidden_loss(student, teacher)
    assert float(loss.detach()) == pytest.approx(0.0, abs=1e-6)
    loss.backward()
    assert teacher.grad is None


def test_hidden_loss_supports_record_derived_span_weights() -> None:
    student = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    teacher = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    loss = observable_value_hidden_loss(
        student,
        teacher,
        span_weights=torch.tensor([0.75, 0.25]),
    )
    assert float(loss) == pytest.approx(0.5)


def test_student_alignment_objective_uses_registered_weights() -> None:
    value = student_alignment_objective(
        torch.tensor(2.0), torch.tensor(3.0), torch.tensor(4.0)
    )
    assert float(value) == pytest.approx(5.4)
