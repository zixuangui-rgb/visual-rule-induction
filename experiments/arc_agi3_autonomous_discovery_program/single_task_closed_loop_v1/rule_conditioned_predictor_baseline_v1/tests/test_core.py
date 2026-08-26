from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import fmean
from typing import Any

import pytest

import switchdoor_predictor_baselines.cli as cli
from switchdoor_predictor_baselines.contracts import (
    OUTPUT_FIELDS,
    PROTOCOL_ID,
    ContractError,
    load_config,
    validate_config,
)
from switchdoor_predictor_baselines.measurement import aggregate_measurements
from switchdoor_predictor_baselines.report import render_markdown


ROOT_COUNT = 128
J2B_ROOTS = [f"synthetic-j2b-root-{index:03d}" for index in range(ROOT_COUNT)]
J2H_ROOTS = [f"synthetic-j2h-root-{index:03d}" for index in range(ROOT_COUNT)]
SOURCE_RECEIPT_FIELDS = (
    "protocol_id",
    "config_sha256",
    "scientific_freeze_sha256",
    "confirmation_roots_sha256",
    "confirmation_frames_sha256",
    "confirmation_episodes_sha256",
    "feature_index_sha256",
)


def _root_values(pattern: tuple[float, ...], shift: int) -> list[float]:
    return [pattern[(index + shift) % len(pattern)] for index in range(ROOT_COUNT)]


def _evidence(
    config: dict[str, Any],
    source: str,
    *,
    container: str = "records",
) -> dict[str, Any]:
    if source == "j2b":
        spec = config["baselines"]["single_step"]
        identities = spec["seeds"]
        checkpoints = spec["checkpoint_sha256_by_seed"]
        roots = J2B_ROOTS
        patterns = (
            (0.125, 0.375, 0.625, 0.875),
            (0.375, 0.625, 0.875, 0.875),
            (0.125, 0.500, 0.750, 1.000),
        )
    elif source == "j2h":
        spec = config["baselines"]["two_step"]
        identities = spec["lineages"]
        checkpoints = spec["checkpoint_sha256_by_lineage"]
        roots = J2H_ROOTS
        patterns = (
            (0.125, 0.375, 0.500, 0.875),
            (0.375, 0.500, 0.625, 0.875),
            (0.125, 0.625, 0.875, 1.000),
        )
    else:
        raise AssertionError(source)

    records = [
        {
            "identity": int(identity),
            "root_order": list(roots),
            "root_values": _root_values(patterns[index], index),
            "checkpoint_sha256": checkpoints[str(identity)],
        }
        for index, identity in enumerate(identities)
    ]
    expected_source = config["sources"][source]
    return {
        "source_receipt": {
            field: expected_source[field] for field in SOURCE_RECEIPT_FIELDS
        },
        "historical_results_used": False,
        "parameter_updates": 0,
        container: records,
    }


def _records(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    value = evidence.get("records", evidence.get("repeats"))
    assert isinstance(value, list)
    return value


def _root_first(records: list[dict[str, Any]]) -> float:
    return fmean(
        fmean(float(record["root_values"][root]) for record in records)
        for root in range(ROOT_COUNT)
    )


def test_config_is_fresh_measurement_contract() -> None:
    config = load_config()
    validate_config(config)

    assert config["schema_version"] == 3
    assert config["protocol_id"] == PROTOCOL_ID
    assert config["protocol_status"] == "FRESH_FORWARD_MEASUREMENT"
    assert tuple(config["return"]["fields_in_order"]) == OUTPUT_FIELDS
    assert config["execution"]["parameter_updates"] == 0
    assert config["execution"]["historical_evaluation_json_allowed"] is False
    assert config["execution"]["historical_summary_allowed"] is False
    assert config["execution"]["historical_reported_score_allowed"] is False
    assert config["baselines"]["two_step"]["step1_history"] is False
    assert config["baselines"]["two_step"]["step2_history"] is False
    assert (
        config["baselines"]["two_step"]["step2_current_input"]
        == "actual_masked_step1_prediction_tensor"
    )

    serialized = json.dumps(config, sort_keys=True)
    assert "summary_sha256" not in serialized
    assert "published_score" not in serialized
    assert "SOURCE_EVALUATION_REPLAY_ONLY" not in serialized


@pytest.mark.parametrize(
    ("field", "invalid"),
    (
        ("historical_evaluation_json_allowed", True),
        ("historical_summary_allowed", True),
        ("historical_reported_score_allowed", True),
        ("parameter_updates", 1),
    ),
)
def test_config_rejects_historical_inputs_or_parameter_updates(
    field: str, invalid: object
) -> None:
    config = deepcopy(load_config())
    config["execution"][field] = invalid
    with pytest.raises(ContractError):
        validate_config(config)


@pytest.mark.parametrize("container", ("records", "repeats"))
def test_dynamic_root_first_aggregation_returns_two_measurements(
    container: str,
) -> None:
    config = load_config()
    j2b = _evidence(config, "j2b", container=container)
    j2h = _evidence(config, "j2h", container=container)

    result = aggregate_measurements(j2b, j2h, config)

    assert result["single_step_baseline_accuracy"] == pytest.approx(
        _root_first(_records(j2b))
    )
    assert result["two_step_baseline_accuracy"] == pytest.approx(
        _root_first(_records(j2h))
    )
    assert result["historical_results_used"] is False
    assert result["parameter_updates"] == 0
    assert result["aggregation_receipt"]["single_step"]["root_count"] == ROOT_COUNT
    assert result["aggregation_receipt"]["two_step"]["root_count"] == ROOT_COUNT


def test_source_receipt_must_match_registered_source() -> None:
    config = load_config()
    j2b = _evidence(config, "j2b")
    j2h = _evidence(config, "j2h")
    j2h["source_receipt"]["confirmation_roots_sha256"] = "e" * 64

    with pytest.raises(ContractError, match="source identity changed"):
        aggregate_measurements(j2b, j2h, config)


def test_root_order_mismatch_fails_closed() -> None:
    config = load_config()
    j2b = _evidence(config, "j2b")
    j2h = _evidence(config, "j2h")
    _records(j2h)[1]["root_order"] = list(reversed(J2H_ROOTS))

    with pytest.raises(ContractError, match="root order differs"):
        aggregate_measurements(j2b, j2h, config)


@pytest.mark.parametrize("corruption", ("missing_repeat", "duplicate", "missing_identity"))
def test_missing_duplicate_or_unidentified_repeat_fails_closed(
    corruption: str,
) -> None:
    config = load_config()
    j2b = _evidence(config, "j2b")
    j2h = _evidence(config, "j2h")
    records = _records(j2b)
    if corruption == "missing_repeat":
        records.pop()
    elif corruption == "duplicate":
        records[1]["identity"] = records[0]["identity"]
    elif corruption == "missing_identity":
        records[1].pop("identity")
    else:
        raise AssertionError(corruption)

    with pytest.raises(ContractError):
        aggregate_measurements(j2b, j2h, config)


@pytest.mark.parametrize("source", ("j2b", "j2h"))
def test_checkpoint_hash_mismatch_fails_closed(source: str) -> None:
    config = load_config()
    j2b = _evidence(config, "j2b")
    j2h = _evidence(config, "j2h")
    selected = j2b if source == "j2b" else j2h
    _records(selected)[0]["checkpoint_sha256"] = "f" * 64

    with pytest.raises(ContractError, match="checkpoint identity changed"):
        aggregate_measurements(j2b, j2h, config)


@pytest.mark.parametrize(
    ("source", "field", "invalid"),
    (
        ("j2b", "historical_results_used", True),
        ("j2h", "historical_results_used", True),
        ("j2b", "parameter_updates", 1),
        ("j2h", "parameter_updates", 1),
        ("j2b", "historical_results_used", None),
        ("j2h", "parameter_updates", None),
    ),
)
def test_backend_evidence_must_be_fresh_and_frozen(
    source: str, field: str, invalid: object
) -> None:
    config = load_config()
    j2b = _evidence(config, "j2b")
    j2h = _evidence(config, "j2h")
    selected = j2b if source == "j2b" else j2h
    if invalid is None:
        selected.pop(field)
    else:
        selected[field] = invalid

    with pytest.raises(ContractError):
        aggregate_measurements(j2b, j2h, config)


def test_report_contains_exactly_the_two_registered_lines() -> None:
    config = load_config()
    result = aggregate_measurements(
        _evidence(config, "j2b"), _evidence(config, "j2h"), config
    )

    rendered = render_markdown(result)
    expected = "".join(
        f"{field}: {float(result[field]) * 100.0:.4f}%\n" for field in OUTPUT_FIELDS
    )
    assert rendered == expected
    assert len(rendered.splitlines()) == 2


def _subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    action = next(
        item
        for item in parser._actions
        if isinstance(item, argparse._SubParsersAction)
    )
    return dict(action.choices)


def test_cli_exposes_measure_without_historical_result_inputs() -> None:
    commands = _subcommands(cli.build_parser())
    assert set(commands) == {"validate-config", "measure"}

    options = {
        option
        for action in commands["measure"]._actions
        for option in action.option_strings
    }
    assert {"--j2b-root", "--j2h-root", "--result-json", "--output"}.issubset(
        options
    )
    assert "--j2b-result" not in options
    assert "--j2h-result" not in options
    assert "--j2b-summary" not in options
    assert "--j2h-summary" not in options


def test_cli_measure_uses_backend_and_writes_only_fresh_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config()
    j2b = _evidence(config, "j2b")
    j2h = _evidence(config, "j2h")
    expected = aggregate_measurements(j2b, j2h, config)
    observed: dict[str, Any] = {}

    def fake_measure_baselines(
        j2b_root: Path,
        j2h_root: Path,
        *,
        device: str,
        batch_size: int,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        observed.update(
            j2b_root=Path(j2b_root),
            j2h_root=Path(j2h_root),
            device=device,
            batch_size=batch_size,
        )
        return aggregate_measurements(j2b, j2h, config)

    monkeypatch.setattr(cli, "measure_baselines", fake_measure_baselines)
    j2b_root = tmp_path / "synthetic-j2b-source"
    j2h_root = tmp_path / "synthetic-j2h-source"
    j2b_root.mkdir()
    j2h_root.mkdir()
    result_json = tmp_path / "measurement.json"
    output = tmp_path / "measurement.md"

    cli.main(
        [
            "measure",
            "--j2b-root",
            str(j2b_root),
            "--j2h-root",
            str(j2h_root),
            "--device",
            "synthetic-device",
            "--batch-size",
            "17",
            "--result-json",
            str(result_json),
            "--output",
            str(output),
        ]
    )

    assert observed == {
        "j2b_root": j2b_root,
        "j2h_root": j2h_root,
        "device": "synthetic-device",
        "batch_size": 17,
    }
    assert json.loads(result_json.read_text(encoding="utf-8")) == expected
    assert output.read_text(encoding="utf-8") == render_markdown(expected)


def test_failed_cli_measure_removes_stale_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_measurement(*_args: object, **_kwargs: object) -> dict[str, Any]:
        raise ContractError("synthetic backend failure")

    monkeypatch.setattr(cli, "measure_baselines", fail_measurement)
    j2b_root = tmp_path / "synthetic-j2b-source"
    j2h_root = tmp_path / "synthetic-j2h-source"
    j2b_root.mkdir()
    j2h_root.mkdir()
    result_json = tmp_path / "stale.json"
    output = tmp_path / "stale.md"
    result_json.write_text("stale receipt\n", encoding="utf-8")
    output.write_text("stale score\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="CONTRACT_INVALID"):
        cli.main(
            [
                "measure",
                "--j2b-root",
                str(j2b_root),
                "--j2h-root",
                str(j2h_root),
                "--result-json",
                str(result_json),
                "--output",
                str(output),
            ]
        )

    assert not result_json.exists()
    assert not output.exists()
