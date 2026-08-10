from types import SimpleNamespace

from j64_multitask_alignment import cli


def test_confirmation_cli_forwards_authorization_and_both_registries(
    monkeypatch,
) -> None:
    captured = {}

    def evaluate(**kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        cli,
        "shared_core",
        lambda: SimpleNamespace(run_plugin_evaluation=evaluate),
    )
    arguments = cli.build_parser().parse_args(
        [
            "evaluate",
            "--runtime",
            "runtime.json",
            "--data-dir",
            "data",
            "--latent-dir",
            "latents",
            "--output-dir",
            "out",
            "--split",
            "confirmation",
            "--checkpoint-receipt",
            "receipt.json",
            "--confirmation-authorization",
            "authorization.json",
            "--checkpoint-registry",
            "checkpoints.json",
            "--confirmation-registry",
            "confirmation.json",
        ]
    )
    assert cli.run(arguments) == {"ok": True}
    assert captured["plugin_path"] == cli.PLUGIN_PATH
    assert captured["confirmation_authorization_path"] == "authorization.json"
    assert captured["checkpoint_registry_path"] == "checkpoints.json"
    assert captured["confirmation_registry_path"] == "confirmation.json"
    assert captured["formal"] is True


def test_plugin_info_does_not_require_a_runtime_or_method_config() -> None:
    result = cli.run(cli.build_parser().parse_args(["plugin-info"]))
    assert result["control_is_reused_not_retrained"] is True
