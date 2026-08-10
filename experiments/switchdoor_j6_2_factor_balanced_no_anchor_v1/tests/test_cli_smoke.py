from __future__ import annotations

from pathlib import Path

import pytest

from j62_factor_balanced.cli import build_parser, dispatch

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "experiment.json"


def test_cli_validate_config_smoke_without_model_dependencies() -> None:
    result = dispatch(
        build_parser().parse_args(["validate-config", "--config", str(CONFIG)])
    )
    assert result == {
        "protocol_id": "switchdoor-j6-2-factor-balanced-no-anchor-v1",
        "valid": True,
    }


def test_prepare_data_forwards_every_prior_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from j62_factor_balanced import data

    captured = {}

    def fake_prepare(output_dir, **kwargs):
        captured.update({"output_dir": output_dir, **kwargs})
        return {"ok": True}

    monkeypatch.setattr(data, "prepare_data", fake_prepare)
    result = dispatch(
        build_parser().parse_args(
            [
                "prepare-data",
                "--config",
                str(CONFIG),
                "--output-dir",
                "fresh-data",
                "--prior-data-dir",
                "j61-data",
                "--prior-data-dir",
                "another-prior-index",
            ]
        )
    )
    assert result == {"ok": True}
    assert captured["output_dir"] == "fresh-data"
    assert captured["roots_per_partition"] is None
    assert captured["prior_data_dirs"] == ["j61-data", "another-prior-index"]


def test_cli_exposes_only_registered_rule_conditions() -> None:
    parser = build_parser()
    base = [
        "evaluate-rule",
        "--config",
        str(CONFIG),
        "--data-dir",
        "data",
        "--latent-dir",
        "latent",
        "--runtime",
        "runtime.json",
        "--checkpoint-dir",
        "checkpoint",
        "--arm",
        "direct_projector_only",
        "--split",
        "dev",
        "--output-dir",
        "out",
    ]
    for condition in ("normal", "history_masked", "cross_root_swap"):
        assert parser.parse_args([*base, "--condition", condition]).condition == condition
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--condition", "short_history"])


def test_selection_and_aggregation_cli_forward_registered_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from j62_factor_balanced import evaluation, selection

    parser = build_parser()
    monkeypatch.setattr(
        selection,
        "select_development_files",
        lambda reports, **kwargs: {"reports": reports, **kwargs},
    )
    selected = dispatch(
        parser.parse_args(
            [
                "select-dev",
                "--config",
                str(CONFIG),
                "--reports",
                "a.json",
                "b.json",
                "--output",
                "selection.json",
            ]
        )
    )
    assert selected["reports"] == ["a.json", "b.json"]

    monkeypatch.setattr(
        evaluation,
        "aggregate_seed_report_files",
        lambda reports, **kwargs: {"reports": reports, **kwargs},
    )
    aggregated = dispatch(
        parser.parse_args(
            [
                "aggregate-seeds",
                "--config",
                str(CONFIG),
                "--reports",
                "s1.json",
                "s2.json",
                "s3.json",
                    "--selection",
                    "selection.json",
                    "--final-bundle",
                    "bundle.json",
                    "--output",
                "final.json",
            ]
        )
    )
    assert aggregated["selection_path"] == "selection.json"
    assert aggregated["final_bundle_path"] == "bundle.json"


def test_final_bundle_cli_forwards_three_checkpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    from j62_factor_balanced import training

    monkeypatch.setattr(
        training,
        "freeze_final_bundle",
        lambda checkpoints, **kwargs: {"checkpoints": checkpoints, **kwargs},
    )
    result = dispatch(
        build_parser().parse_args(
            [
                "freeze-final-bundle",
                "--config",
                str(CONFIG),
                "--checkpoint-dir",
                "seed1",
                "seed2",
                "seed3",
                "--selection",
                "selection.json",
                "--output",
                "bundle.json",
            ]
        )
    )
    assert result["checkpoints"] == ["seed1", "seed2", "seed3"]
    assert result["selection_path"] == "selection.json"
    assert result["output_path"] == "bundle.json"


def test_evaluate_rule_cli_accepts_final_bundle() -> None:
    args = build_parser().parse_args(
        [
            "evaluate-rule",
            "--config",
            str(CONFIG),
            "--data-dir",
            "data",
            "--latent-dir",
            "latent",
            "--runtime",
            "runtime.json",
            "--checkpoint-dir",
            "checkpoint",
            "--arm",
            "direct_projector_only",
            "--split",
            "confirmation",
            "--output-dir",
            "out",
            "--selection",
            "selection.json",
            "--final-bundle",
            "bundle.json",
        ]
    )
    assert args.final_bundle == "bundle.json"
