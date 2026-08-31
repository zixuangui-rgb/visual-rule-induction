from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import switchdoor_stage7b.formal as formal_module
from switchdoor_stage7b.contracts import ContractError, InfrastructureError
from switchdoor_stage7b.formal import preflight_formal_output_dir, run_formal_evaluation


def _sha(character: str) -> str:
    return character * 64


def _arguments(tmp_path: Path, output: Path) -> dict[str, Any]:
    return {
        "raw_traces": [],
        "first_final_claims": {},
        "finalization_receipts": [],
        "claim_ledger_snapshot": {},
        "roster": {},
        "root_manifest": {},
        "exclusion_union": {},
        "model_roster_lock": {},
        "upstream_binding": {},
        "new_training_receipts": [],
        "stage7_scientific_config": {},
        "stage7_checkpoint_registry": {},
        "stage7_scientific_freeze": {},
        "stage7_formal_score": {},
        "stage7_result_capsule": {},
        "stage7_execution_source_receipt": {},
        "stage7_historical_union": {},
        "stage7_confirmation_manifest": {},
        "stage7_selection_lock": {},
        "core_source_manifest": {},
        "runtime_adapter_spec": "server_runtime:factory",
        "runtime_config": tmp_path / "runtime.json",
        "incidents_and_deviations": {},
        "output_dir": output,
    }


def _patch_happy_core(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], dict[str, Any]]:
    calls: list[str] = []
    source = {
        "source_revision": _sha("1"),
        "core_source_manifest_sha256": _sha("2"),
    }
    lock = {
        "source_revision": source["source_revision"],
        "core_source_manifest_sha256": source["core_source_manifest_sha256"],
    }
    materialization = {"runtime_materialization_sha256": _sha("3")}
    audit = {"execution_audit_sha256": _sha("4")}
    score = {
        "score_sha256": _sha("5"),
        "raw_trace_set_sha256": _sha("6"),
        "execution_audit_sha256": audit["execution_audit_sha256"],
        "core_source_manifest_sha256": source["core_source_manifest_sha256"],
    }
    diagnostic = {
        "diagnostic_status": "COMPLETE",
        "diagnostic_summary_sha256": _sha("7"),
        "formal_score_sha256": score["score_sha256"],
        "raw_trace_set_sha256": score["raw_trace_set_sha256"],
    }

    monkeypatch.setattr(formal_module, "validate_core_source_manifest", lambda _value: source)
    monkeypatch.setattr(formal_module, "validate_model_roster_lock", lambda _value: lock)

    def materialize(**_kwargs: Any) -> dict[str, Any]:
        calls.append("materialize")
        return materialization

    def load(**_kwargs: Any) -> object:
        calls.append("load")
        return object()

    def audit_core(**_kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        calls.append("audit")
        return ([{"row_id": "row-0"}], audit)

    def score_core(**_kwargs: Any) -> dict[str, Any]:
        calls.append("score")
        return score

    def diagnostic_core(**_kwargs: Any) -> Any:
        calls.append("diagnostic")
        return SimpleNamespace(
            rows=[{"aggregate_private_row": 1}],
            receipt={"runner_receipt": "bound"},
            summary=diagnostic,
        )

    real_receipt_builder = formal_module.build_formal_run_receipt

    def receipt_core(**kwargs: Any) -> dict[str, Any]:
        calls.append("receipt")
        return real_receipt_builder(**kwargs)

    def capsule_core(**kwargs: Any) -> dict[str, Any]:
        calls.append("capsule")
        assert kwargs["score"] is score
        assert kwargs["diagnostic_summary"]["diagnostic_status"] in {"COMPLETE", "INCOMPLETE"}
        assert kwargs["formal_run_receipt"]["formal_run_status"] == "COMPLETE"
        return {"capsule_sha256": _sha("8")}

    monkeypatch.setattr(formal_module, "materialize_runtime_subprocess", materialize)
    monkeypatch.setattr(formal_module, "load_materialized_model_pool", load)
    monkeypatch.setattr(formal_module, "build_execution_audit", audit_core)
    monkeypatch.setattr(formal_module, "score_confirmation", score_core)
    monkeypatch.setattr(formal_module, "validate_score", lambda value: value)
    monkeypatch.setattr(formal_module, "run_private_diagnostic_core", diagnostic_core)
    monkeypatch.setattr(formal_module, "validate_diagnostic_summary", lambda value: value)
    monkeypatch.setattr(formal_module, "build_formal_run_receipt", receipt_core)
    monkeypatch.setattr(formal_module, "build_result_capsule", capsule_core)
    monkeypatch.setattr(formal_module, "validate_capsule", lambda value: value)
    monkeypatch.setattr(
        formal_module,
        "validate_runtime_materialization",
        lambda value, _root: calls.append("validate_materialization") or value,
    )
    return calls, {
        "source": source,
        "lock": lock,
        "materialization": materialization,
        "audit": audit,
        "score": score,
        "diagnostic": diagnostic,
    }


def test_formal_evaluation_runs_one_trusted_chain_and_publishes_atomically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls, values = _patch_happy_core(monkeypatch)
    output = tmp_path / "formal"
    real_replace = os.replace

    def checked_replace(source: str | Path, destination: str | Path) -> None:
        temporary = Path(source)
        assert Path(destination) == output
        assert not output.exists()
        assert not (temporary / "_runtime_bundle").exists()
        assert (temporary / "formal_score.json").is_file()
        assert (temporary / "result_capsule.json").is_file()
        calls.append("publish")
        real_replace(source, destination)

    monkeypatch.setattr(formal_module.os, "replace", checked_replace)
    result = run_formal_evaluation(**_arguments(tmp_path, output))

    assert calls == [
        "materialize",
        "load",
        "audit",
        "score",
        "diagnostic",
        "receipt",
        "capsule",
        "validate_materialization",
        "publish",
    ]
    assert result.output_dir == output
    assert result.score is values["score"]
    assert set(path.name for path in output.iterdir()) == {
        "replayed_episodes.jsonl",
        "execution_audit.json",
        "formal_score.json",
        "diagnostic_summary.json",
        "diagnostic_rows.jsonl",
        "diagnostic_runner_receipt.json",
        "core_source_manifest.json",
        "formal_run_receipt.json",
        "result_capsule.json",
    }


def test_diagnostic_infrastructure_failure_publishes_bounded_incomplete_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls, values = _patch_happy_core(monkeypatch)

    def fail_diagnostic(**_kwargs: Any) -> Any:
        calls.append("diagnostic")
        raise InfrastructureError("accelerator unavailable")

    monkeypatch.setattr(formal_module, "run_private_diagnostic_core", fail_diagnostic)
    monkeypatch.setattr(
        formal_module,
        "incomplete_diagnostic_summary",
        lambda **_kwargs: {
            **values["diagnostic"],
            "diagnostic_status": "INCOMPLETE",
        },
    )
    output = tmp_path / "formal"
    result = run_formal_evaluation(**_arguments(tmp_path, output))
    assert result.receipt["diagnostic_status"] == "INCOMPLETE"
    assert (output / "diagnostic_summary.json").is_file()
    assert not (output / "diagnostic_rows.jsonl").exists()
    assert not (output / "diagnostic_runner_receipt.json").exists()


@pytest.mark.parametrize("failure_stage", ["audit", "score", "diagnostic"])
def test_contract_failure_at_any_formal_stage_publishes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure_stage: str
) -> None:
    calls, _values = _patch_happy_core(monkeypatch)

    def fail(**_kwargs: Any) -> Any:
        calls.append(f"fatal-{failure_stage}")
        raise ContractError(f"{failure_stage} validity failure")

    target = {
        "audit": "build_execution_audit",
        "score": "score_confirmation",
        "diagnostic": "run_private_diagnostic_core",
    }[failure_stage]
    monkeypatch.setattr(formal_module, target, fail)
    output = tmp_path / "formal"
    with pytest.raises(ContractError, match="validity failure"):
        run_formal_evaluation(**_arguments(tmp_path, output))
    assert not output.exists()
    assert not tuple(tmp_path.glob(".formal.tmp-*"))
    assert calls.count("materialize") == 1


def test_partial_temporary_writes_are_removed_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_happy_core(monkeypatch)
    real_write = formal_module.write_json_new

    def fail_after_partial_writes(path: str | Path, value: Any) -> None:
        if Path(path).name == "result_capsule.json":
            raise InfrastructureError("simulated disk failure")
        real_write(path, value)

    monkeypatch.setattr(formal_module, "write_json_new", fail_after_partial_writes)
    output = tmp_path / "formal"
    with pytest.raises(InfrastructureError, match="simulated disk failure"):
        run_formal_evaluation(**_arguments(tmp_path, output))
    assert not output.exists()
    assert not tuple(tmp_path.glob(".formal.tmp-*"))


def test_existing_formal_output_is_rejected_before_materialization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "formal"
    output.mkdir()
    monkeypatch.setattr(
        formal_module,
        "materialize_runtime_subprocess",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("must not run")),
    )
    with pytest.raises(ContractError, match="already exists"):
        preflight_formal_output_dir(output)
    with pytest.raises(ContractError, match="already exists"):
        run_formal_evaluation(**_arguments(tmp_path, output))
