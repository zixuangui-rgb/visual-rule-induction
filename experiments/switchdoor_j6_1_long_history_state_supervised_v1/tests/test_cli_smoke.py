from __future__ import annotations

from pathlib import Path

import pytest

from j61_long_history.cli import build_parser, dispatch

ROOT = Path(__file__).resolve().parents[1]


def test_cli_validate_config_smoke_without_model_dependencies() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["validate-config", "--config", str(ROOT / "config" / "experiment.json")]
    )
    result = dispatch(args)
    assert result["valid"] is True
    assert result["protocol_id"].startswith("switchdoor-j6-1")


def test_selection_and_aggregation_cli_forward_their_registered_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from j61_long_history import evaluation, selection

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
                str(ROOT / "config" / "experiment.json"),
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
                str(ROOT / "config" / "experiment.json"),
                "--reports",
                "s1.json",
                "s2.json",
                "s3.json",
                "--selection",
                "selection.json",
                "--output",
                "final.json",
            ]
        )
    )
    assert aggregated["selection_path"] == "selection.json"
