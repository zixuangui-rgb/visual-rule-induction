from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import switchdoor_stage7b.cli as cli_module
from switchdoor_stage7b.capsule import build_result_capsule, validate_capsule
from switchdoor_stage7b.cli import _write_jsonl_new, main
from switchdoor_stage7b.config import ARM_ROWS, PROTOCOL_ID, scientific_config_sha256
from switchdoor_stage7b.contracts import ContractError, InfrastructureError, canonical_sha256
from switchdoor_stage7b.diagnostic import incomplete_diagnostic_summary
from switchdoor_stage7b.formal_receipt import build_formal_run_receipt
from switchdoor_stage7b.replay import INCIDENT_FIELDS
from switchdoor_stage7b.scoring import METRICS


def _cell(completion: float, cost: float) -> dict[str, float | int]:
    result: dict[str, float | int] = {"independent_roots_n": 128}
    for metric in METRICS:
        result[metric] = 0.0
    result.update(
        {
            "completion": completion,
            "completed_levels": 1.0 + completion,
            "cost": cost,
            "l2_cap": 0.0,
            "l3_cap": 1.0 - completion,
            "wall_time_seconds": 1.0,
        }
    )
    return result


def _contrast(estimate: float, ci: list[float], *, mechanism: bool = False) -> dict[str, Any]:
    return {
        "estimate": estimate,
        "confidence_level": 0.9833333333333333 if mechanism else 0.95,
        "ci": ci,
        "independent_roots_n": 128,
        "bootstrap_draws": 10_000,
        "bootstrap_seed": 2026090303,
    }


def valid_score() -> dict[str, Any]:
    result = {
        "schema": "switchdoor-stage7b-confirmation-score-v1",
        "protocol_id": PROTOCOL_ID,
        "formal_model_result": True,
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_freeze_sha256": "5" * 64,
        "source_revision": "deadbeef",
        "core_source_manifest_sha256": "0" * 64,
        "model_roster_lock_sha256": "1" * 64,
        "exclusion_union_sha256": "6" * 64,
        "confirmation_root_manifest_sha256": "2" * 64,
        "confirmation_roster_sha256": "3" * 64,
        "first_final_claim_set_sha256": "9" * 64,
        "finalization_receipt_set_sha256": "a" * 64,
        "claim_ledger_snapshot_sha256": "b" * 64,
        "raw_trace_set_sha256": "7" * 64,
        "replayed_episode_set_sha256": "4" * 64,
        "execution_audit_sha256": "8" * 64,
        "fixed_denominator": {
            "independent_roots_expected_observed": [128, 128],
            "blocks_expected_observed": [768, 768],
            "episode_rows_expected_observed": [8_448, 8_448],
            "arm_rows": dict(ARM_ROWS),
            "complete": True,
        },
        "cell_aggregates": {
            "single_h1_true": _cell(0.1, 60.0),
            "mean4_h1_true": _cell(0.2, 58.0),
            "single_d2_true": _cell(0.3, 55.0),
            "mean4_d2_true": _cell(0.5, 48.0),
            "mean4_d2_wrong": _cell(0.1, 63.0),
        },
        "contrasts": {
            "primary_completion": _contrast(0.4, [0.3, 0.5]),
            "cost_saving": _contrast(12.0, [10.0, 14.0]),
            "rule_completion": _contrast(0.4, [0.3, 0.5]),
            "rule_cost": _contrast(15.0, [13.0, 17.0]),
            "aggregation_main_effect": _contrast(0.15, [0.1, 0.2], mechanism=True),
            "horizon_main_effect": _contrast(0.25, [0.2, 0.3], mechanism=True),
            "interaction": _contrast(0.1, [0.05, 0.15], mechanism=True),
        },
        "factor_attribution": {
            "aggregation_main_effect_positive_supported": True,
            "horizon_main_effect_positive_supported": True,
            "interaction_positive_supported": True,
        },
        "distributed_success": {
            "cell_order": [
                "base0_mapping0",
                "base0_mapping1",
                "base1_mapping0",
                "base1_mapping1",
                "base2_mapping0",
                "base2_mapping1",
            ],
            "distinct_success_roots_by_cell": [10, 10, 10, 10, 10, 10],
            "minimum_required_per_cell": 2,
            "all_six_cells_meet_minimum": True,
            "distinct_success_roots_any_cell": 20,
        },
        "anonymous_single_head_dispersion": {
            "anonymous_single_head_cells_n": 12,
            "h1_completion": {"min": 0.0, "median": 0.1, "max": 0.2, "population_std": 0.05},
            "d2_completion": {"min": 0.1, "median": 0.3, "max": 0.5, "population_std": 0.1},
            "h1_cost": {"min": 55.0, "median": 60.0, "max": 65.0, "population_std": 2.0},
            "d2_cost": {"min": 45.0, "median": 50.0, "max": 58.0, "population_std": 3.0},
            "positive_horizon_completion_cell_count": 10,
            "positive_horizon_cost_saving_cell_count": 9,
        },
        "incidents_and_deviations": {
            "scientific_deviation_count": 0,
            "resolved_infrastructure_incident_count": 0,
            "unresolved_validity_threat_count": 0,
            "unresolved_nonvalidity_incident_count": 0,
        },
        "result_state": "QUALIFIED_JEPA_COMPLETION_ROBUSTNESS",
    }
    result["score_sha256"] = canonical_sha256(result)
    return result


def _formal_receipt(score: dict[str, Any], diagnostic: dict[str, Any]) -> dict[str, Any]:
    return build_formal_run_receipt(
        core_source_manifest_sha256=score["core_source_manifest_sha256"],
        runtime_materialization_sha256="e" * 64,
        execution_audit_sha256=score["execution_audit_sha256"],
        formal_score_sha256=score["score_sha256"],
        diagnostic_summary_sha256=diagnostic["diagnostic_summary_sha256"],
        diagnostic_status=diagnostic["diagnostic_status"],
    )


def test_capsule_is_exact_bounded_and_rejects_raw_identity() -> None:
    score = valid_score()
    diagnostic = incomplete_diagnostic_summary(
        formal_score_sha256=score["score_sha256"],
        raw_trace_set_sha256=score["raw_trace_set_sha256"],
        reason_code="DIAGNOSTIC_NOT_RUN",
    )
    capsule = build_result_capsule(
        score=score,
        diagnostic_summary=diagnostic,
        formal_run_receipt=_formal_receipt(score, diagnostic),
    )
    assert capsule["provenance"]["scientific_freeze_sha256"] == "5" * 64
    assert capsule["provenance"]["source_revision"] == "deadbeef"
    assert (
        capsule["provenance"]["runtime_materialization_sha256"]
        == capsule["formal_run_receipt"]["runtime_materialization_sha256"]
    )
    assert (
        capsule["provenance"]["formal_run_receipt_sha256"]
        == capsule["formal_run_receipt"]["formal_run_receipt_sha256"]
    )
    validate_capsule(capsule)
    altered = copy.deepcopy(capsule)
    altered["root_ids"] = ["forbidden"]
    altered.pop("capsule_sha256")
    altered["capsule_sha256"] = canonical_sha256(altered)
    with pytest.raises(ContractError, match="missing or extra"):
        validate_capsule(altered)


def test_capsule_rejects_rehashed_aggregate_without_matching_formal_score_digest() -> None:
    score = valid_score()
    diagnostic = incomplete_diagnostic_summary(
        formal_score_sha256=score["score_sha256"],
        raw_trace_set_sha256=score["raw_trace_set_sha256"],
        reason_code="DIAGNOSTIC_NOT_RUN",
    )
    capsule = build_result_capsule(
        score=score,
        diagnostic_summary=diagnostic,
        formal_run_receipt=_formal_receipt(score, diagnostic),
    )
    altered = copy.deepcopy(capsule)
    altered["cell_aggregates"]["mean4_d2_true"]["cost"] += 1.0
    altered.pop("capsule_sha256")
    altered["capsule_sha256"] = canonical_sha256(altered)
    with pytest.raises(ContractError, match="formal score digest"):
        validate_capsule(altered)


@pytest.mark.parametrize(
    ("field", "mutated_value"),
    [
        ("core_source_manifest_sha256", "c" * 64),
        ("runtime_materialization_sha256", "d" * 64),
        ("execution_audit_sha256", "c" * 64),
        ("formal_score_sha256", "c" * 64),
        ("diagnostic_summary_sha256", "d" * 64),
        ("diagnostic_status", "COMPLETE"),
    ],
)
def test_capsule_rejects_rehashed_receipt_artifact_mismatch(field: str, mutated_value: str) -> None:
    score = valid_score()
    diagnostic = incomplete_diagnostic_summary(
        formal_score_sha256=score["score_sha256"],
        raw_trace_set_sha256=score["raw_trace_set_sha256"],
        reason_code="DIAGNOSTIC_NOT_RUN",
    )
    capsule = build_result_capsule(
        score=score,
        diagnostic_summary=diagnostic,
        formal_run_receipt=_formal_receipt(score, diagnostic),
    )
    altered = copy.deepcopy(capsule)
    receipt = altered["formal_run_receipt"]
    receipt[field] = mutated_value
    receipt.pop("formal_run_receipt_sha256")
    receipt["formal_run_receipt_sha256"] = canonical_sha256(receipt)
    altered.pop("capsule_sha256")
    altered["capsule_sha256"] = canonical_sha256(altered)
    with pytest.raises(ContractError, match="receipt and embedded artifacts"):
        validate_capsule(altered)


@pytest.mark.parametrize(
    "field",
    ["formal_run_receipt_sha256", "runtime_materialization_sha256"],
)
def test_capsule_rejects_rehashed_receipt_provenance_mismatch(field: str) -> None:
    score = valid_score()
    diagnostic = incomplete_diagnostic_summary(
        formal_score_sha256=score["score_sha256"],
        raw_trace_set_sha256=score["raw_trace_set_sha256"],
        reason_code="DIAGNOSTIC_NOT_RUN",
    )
    capsule = build_result_capsule(
        score=score,
        diagnostic_summary=diagnostic,
        formal_run_receipt=_formal_receipt(score, diagnostic),
    )
    altered = copy.deepcopy(capsule)
    altered["provenance"][field] = "c" * 64
    altered.pop("capsule_sha256")
    altered["capsule_sha256"] = canonical_sha256(altered)
    with pytest.raises(ContractError, match="receipt and embedded artifacts"):
        validate_capsule(altered)


def test_capsule_runs_full_embedded_receipt_validation() -> None:
    score = valid_score()
    diagnostic = incomplete_diagnostic_summary(
        formal_score_sha256=score["score_sha256"],
        raw_trace_set_sha256=score["raw_trace_set_sha256"],
        reason_code="DIAGNOSTIC_NOT_RUN",
    )
    capsule = build_result_capsule(
        score=score,
        diagnostic_summary=diagnostic,
        formal_run_receipt=_formal_receipt(score, diagnostic),
    )
    altered = copy.deepcopy(capsule)
    receipt = altered["formal_run_receipt"]
    receipt["formal_run_status"] = "INCOMPLETE"
    receipt.pop("formal_run_receipt_sha256")
    receipt["formal_run_receipt_sha256"] = canonical_sha256(receipt)
    altered.pop("capsule_sha256")
    altered["capsule_sha256"] = canonical_sha256(altered)
    with pytest.raises(ContractError, match="formal run receipt identity"):
        validate_capsule(altered)


def test_capsule_rejects_branch_and_raw_trace_mismatches() -> None:
    score = valid_score()
    diagnostic = incomplete_diagnostic_summary(
        formal_score_sha256=score["score_sha256"],
        raw_trace_set_sha256="9" * 64,
        reason_code="DIAGNOSTIC_NOT_RUN",
    )
    with pytest.raises(ContractError, match="raw-trace census"):
        build_result_capsule(
            score=score,
            diagnostic_summary=diagnostic,
            formal_run_receipt=_formal_receipt(score, diagnostic),
        )
    qualified_false = {
        "schema": "switchdoor-stage7b-result-capsule-v1",
        "protocol_id": PROTOCOL_ID,
        "formal_model_result": False,
        "result_state": "QUALIFIED_JEPA_COMPLETION_ROBUSTNESS",
        "factor_attribution": {
            "aggregation_main_effect_positive_supported": True,
            "horizon_main_effect_positive_supported": True,
            "interaction_positive_supported": False,
        },
        "diagnostic_status": "NOT_INTERPRETABLE",
        "available_provenance": {},
        "reason_codes": ["SERVER_EXECUTION_INTERRUPTED"],
        "incidents_and_deviations": score["incidents_and_deviations"],
    }
    qualified_false["capsule_sha256"] = canonical_sha256(qualified_false)
    with pytest.raises(ContractError, match="branch metadata"):
        validate_capsule(qualified_false)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _invalid_report() -> dict[str, Any]:
    return {
        "available_provenance": {
            "scientific_config_sha256": scientific_config_sha256(),
            "source_revision": "deadbeef",
        },
        "reason_codes": ["RAW_TRACE_REPLAY_FAILURE"],
        "incidents_and_deviations": {field: 0 for field in INCIDENT_FIELDS},
    }


def test_cli_outputs_are_create_once(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "training-roster.json"
    assert main(["training-roster", "--output", str(output)]) == 0
    first_final = output.read_bytes()
    assert main(["training-roster", "--output", str(output)]) == 2
    assert output.read_bytes() == first_final
    assert "refusing to overwrite" in capsys.readouterr().err


def test_runtime_factory_execution_failure_is_classified_as_infrastructure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime = tmp_path / "runtime.json"
    _write_json(runtime, {})

    def fail_factory(_config: dict[str, Any]) -> None:
        raise RuntimeError("CUDA initialization failed")

    monkeypatch.setattr(
        cli_module.importlib,
        "import_module",
        lambda _name: SimpleNamespace(make_runtime=fail_factory),
    )
    with pytest.raises(InfrastructureError, match="construct the server runtime adapter"):
        cli_module._runtime_adapter("server_runtime:make_runtime", runtime)


@pytest.mark.parametrize("error", [KeyError("missing"), ValueError("invalid")])
def test_runtime_factory_configuration_failures_are_infrastructure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error: Exception,
) -> None:
    runtime = tmp_path / "runtime.json"
    _write_json(runtime, {})

    def fail_factory(_config: dict[str, Any]) -> None:
        raise error

    monkeypatch.setattr(
        cli_module.importlib,
        "import_module",
        lambda _name: SimpleNamespace(make_runtime=fail_factory),
    )
    with pytest.raises(InfrastructureError, match="construct the server runtime adapter"):
        cli_module._runtime_adapter("server_runtime:make_runtime", runtime)


def test_first_final_claim_set_cli_is_create_once_before_execution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    roster = tmp_path / "roster.json"
    output = tmp_path / "first-final-claims.json"
    _write_json(roster, {"frozen": "roster"})
    monkeypatch.setattr(
        cli_module,
        "build_first_final_claim_set",
        lambda *, roster: {"deterministic_claims_for": roster["frozen"]},
    )
    command = ["first-final-claims", "--roster", str(roster), "--output", str(output)]
    assert main(command) == 0
    assert json.loads(output.read_text(encoding="utf-8")) == {"deterministic_claims_for": "roster"}
    first_bytes = output.read_bytes()
    assert main(command) == 2
    assert output.read_bytes() == first_bytes
    assert "refusing to overwrite" in capsys.readouterr().err


def test_upstream_binding_cli_requires_and_forwards_all_actual_stage7_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    def build(**sources: Any) -> dict[str, Any]:
        captured.update(sources)
        return {"validated_actual_stage7_sources": sorted(sources)}

    monkeypatch.setattr(cli_module, "build_upstream_binding", build)
    monkeypatch.setattr(cli_module, "read_json", lambda path: {"source_path": path})
    output = tmp_path / "upstream.json"
    command = ["upstream-binding"]
    for name in (
        "scientific-config",
        "scientific-freeze",
        "formal-score",
        "result-capsule",
        "execution-source-receipt",
        "confirmation-manifest",
        "checkpoint-registry",
        "historical-union",
        "selection-lock",
    ):
        command.extend((f"--stage7-{name}", f"{name}.json"))
    command.extend(("--output", str(output)))
    assert main(command) == 0
    assert len(captured) == 9
    assert "stage7_execution_source_receipt" in captured
    assert json.loads(output.read_text(encoding="utf-8"))[
        "validated_actual_stage7_sources"
    ] == sorted(captured)


def test_cli_generates_exact_post_lock_roots_once(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exclusion_union: dict[str, Any],
    model_lock: dict[str, Any],
) -> None:
    exclusions = tmp_path / "exclusions.json"
    lock = tmp_path / "model-lock.json"
    output = tmp_path / "roots.json"
    _write_json(exclusions, exclusion_union)
    _write_json(lock, model_lock)
    command = [
        "generate-roots",
        "--exclusions",
        str(exclusions),
        "--model-lock",
        str(lock),
        "--output",
        str(output),
    ]
    assert main(command) == 0
    generated = json.loads(output.read_text(encoding="utf-8"))
    assert generated["model_roster_lock_sha256"] == model_lock["model_roster_lock_sha256"]
    assert generated["generation_receipt"]["root_count"] == 128
    first_final = output.read_bytes()
    assert main(command) == 2
    assert output.read_bytes() == first_final
    assert "refusing to overwrite" in capsys.readouterr().err


def test_cli_jsonl_output_is_canonical_and_create_once(tmp_path: Path) -> None:
    output = tmp_path / "rows.jsonl"
    _write_jsonl_new(output, [{"z": 1, "a": 2}, {"unicode": "规则"}])
    first_final = output.read_bytes()
    assert first_final == b'{"a":2,"z":1}\n{"unicode":"\\u89c4\\u5219"}\n'
    with pytest.raises(ContractError, match="refusing to overwrite"):
        _write_jsonl_new(output, [{"different": True}])
    assert output.read_bytes() == first_final


def _formal_evaluate_command(output_dir: Path) -> list[str]:
    command = ["formal-evaluate"]
    for argument in (
        "raw-traces",
        "first-final-claims",
        "finalization-receipts",
        "claim-ledger-snapshot",
        "roster",
        "roots",
        "exclusions",
        "model-lock",
        "upstream",
        "training-receipts",
        "stage7-scientific-config",
        "stage7-checkpoint-registry",
        "stage7-scientific-freeze",
        "stage7-formal-score",
        "stage7-result-capsule",
        "stage7-execution-source-receipt",
        "stage7-historical-union",
        "stage7-confirmation-manifest",
        "stage7-selection-lock",
        "core-source-manifest",
        "runtime-config",
        "incidents",
    ):
        command.extend((f"--{argument}", f"unused-{argument}.json"))
    command.extend(("--runtime-adapter", "server_runtime:factory"))
    command.extend(("--output-dir", str(output_dir)))
    return command


def test_formal_evaluate_preflights_output_before_reading_any_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "formal"
    output.mkdir()
    monkeypatch.setattr(
        cli_module,
        "read_json",
        lambda _path: (_ for _ in ()).throw(AssertionError("input must not be read")),
    )
    monkeypatch.setattr(
        cli_module,
        "read_jsonl",
        lambda _path: (_ for _ in ()).throw(AssertionError("input must not be read")),
    )
    assert main(_formal_evaluate_command(output)) == 2
    assert "already exists" in capsys.readouterr().err


def test_formal_evaluate_is_the_only_normal_producer_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(cli_module, "read_json", lambda path: {"path": str(path)})
    monkeypatch.setattr(cli_module, "read_jsonl", lambda path: [{"path": str(path)}])
    monkeypatch.setattr(cli_module, "_receipt_rows", lambda path: [{"path": str(path)}])

    def run(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace(
            receipt={"formal_run_receipt_sha256": "1" * 64},
            capsule={"capsule_sha256": "2" * 64},
            score={"result_state": "VALID_COMBINED_COMPLETION_GAIN_UNCONFIRMED"},
        )

    monkeypatch.setattr(cli_module, "run_formal_evaluation", run)
    output = tmp_path / "formal"
    assert main(_formal_evaluate_command(output)) == 0
    assert captured["runtime_adapter_spec"] == "server_runtime:factory"
    assert captured["output_dir"] == str(output)
    for removed in ("score", "capsule", "execution-audit", "diagnose"):
        with pytest.raises(SystemExit):
            cli_module._parser().parse_args([removed])


def test_cli_invalid_capsule_is_exact_validatable_and_create_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "invalid-report.json"
    output = tmp_path / "invalid-capsule.json"
    _write_json(report, _invalid_report())
    command = ["invalid-capsule", "--invalid-report", str(report), "--output", str(output)]
    assert main(command) == 0
    capsule = json.loads(output.read_text(encoding="utf-8"))
    validate_capsule(capsule)
    assert capsule["formal_model_result"] is False
    assert capsule["result_state"] == "INVALID_EXECUTION_CONTRACT"
    assert capsule["factor_attribution"] is None
    assert capsule["diagnostic_status"] == "NOT_INTERPRETABLE"
    assert main(["validate-capsule", "--capsule", str(output)]) == 0

    first_final = output.read_bytes()
    assert main(command) == 2
    assert output.read_bytes() == first_final
    assert "refusing to overwrite" in capsys.readouterr().err


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.update({"unregistered": True}),
        lambda value: value["incidents_and_deviations"].update({"unknown_count": 0}),
        lambda value: value.update({"reason_codes": ["free text /server/root"]}),
    ],
)
def test_cli_invalid_report_schema_fails_closed_without_output(
    mutation: Any, tmp_path: Path
) -> None:
    report_value = _invalid_report()
    mutation(report_value)
    report = tmp_path / "bad-invalid-report.json"
    output = tmp_path / "must-not-exist.json"
    _write_json(report, report_value)
    assert main(["invalid-capsule", "--invalid-report", str(report), "--output", str(output)]) == 2
    assert not output.exists()


def test_invalid_capsule_rejects_rehashed_extra_result_payload() -> None:
    report = _invalid_report()
    from switchdoor_stage7b.capsule import build_invalid_capsule

    capsule = build_invalid_capsule(
        available_provenance=report["available_provenance"],
        reason_codes=report["reason_codes"],
        incidents=report["incidents_and_deviations"],
    )
    capsule["contrasts"] = {"fabricated": True}
    capsule.pop("capsule_sha256")
    capsule["capsule_sha256"] = canonical_sha256(capsule)
    with pytest.raises(ContractError, match="missing or extra"):
        validate_capsule(capsule)


def test_cli_model_free_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["smoke"]) == 0
    output = capsys.readouterr().out
    assert "MODEL_FREE_REFERENCE_SMOKE_VALID" in output
    assert '"formal_model_result": false' in output
