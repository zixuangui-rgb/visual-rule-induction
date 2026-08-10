from __future__ import annotations

from j67_teacher_student.cli import main


def test_confirmation_cli_forwards_all_three_registry_paths(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr(
        "switchdoor_j6_method_core.run_plugin_evaluation",
        lambda **kwargs: captured.update(kwargs),
    )
    assert (
        main(
            [
                "evaluate",
                "--recipe",
                "student",
                "--runtime",
                "runtime.json",
                "--data-dir",
                "data",
                "--latent-dir",
                "latents",
                "--output-dir",
                "output",
                "--split",
                "confirmation",
                "--checkpoint-receipt",
                "checkpoint.json",
                "--confirmation-authorization",
                "authorization.json",
                "--checkpoint-registry",
                "checkpoints.json",
                "--confirmation-registry",
                "confirmation.json",
            ]
        )
        == 0
    )
    assert str(captured["confirmation_authorization_path"]) == "authorization.json"
    assert str(captured["checkpoint_registry_path"]) == "checkpoints.json"
    assert str(captured["confirmation_registry_path"]) == "confirmation.json"
