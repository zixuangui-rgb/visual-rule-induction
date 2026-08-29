from __future__ import annotations

import copy

import pytest
from switchdoor_stage5.capsule import SOURCE_RECEIPT_KEYS, VALIDITY_CHECK_KEYS
from switchdoor_stage5.cli import _stage5_source_sha256 as stage5_reference_source_sha256

from switchdoor_stage6 import binding
from switchdoor_stage6.contracts import (
    ContractError,
    InfrastructureError,
    read_json,
    reject_outputs_within_directory,
)
from switchdoor_stage6.design import registered_primary_lineages


def test_stage5_source_receipt_exactly_reproduces_stage5_builder() -> None:
    assert binding._stage5_source_sha256() == stage5_reference_source_sha256()


def test_json_corruption_and_missing_file_have_distinct_failure_classes(tmp_path) -> None:
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    with pytest.raises(ContractError, match="invalid JSON"):
        read_json(malformed)
    with pytest.raises(InfrastructureError, match="cannot read JSON"):
        read_json(tmp_path / "missing.json")


def test_command_outputs_cannot_mutate_the_durable_state_tree(tmp_path) -> None:
    state_root = tmp_path / "state"
    with pytest.raises(ContractError, match="cannot contain an output"):
        reject_outputs_within_directory(
            [state_root / "reader-query-journal" / "score.json"],
            state_root,
            label="durable state_root",
        )
    reject_outputs_within_directory(
        [tmp_path / "artifacts" / "score.json"], state_root, label="durable state_root"
    )


def test_validate_upstream_binds_qualified_capsule_to_reused_components(monkeypatch) -> None:
    stage5_sha = "1" * 64
    stage4b_sha = "2" * 64
    reused = {"stage5_source": "3" * 64, "reader_adapter_set": "4" * 64}
    receipts = {key: "5" * 64 for key in SOURCE_RECEIPT_KEYS}
    receipts.update(reused)
    stage5 = {
        "schema": "switchdoor-stage5-result-capsule-v1",
        "protocol_id": "stage5-protocol",
        "scientific_config_sha256": "6" * 64,
        "result_state": "QUALIFIED_VERIFIED_READER_JEPA_ONLINE_BRIDGE",
        "raw_artifacts_remain_server_internal": True,
        "claim_boundary": {"scope": "registered"},
        "validity_checks": {key: True for key in VALIDITY_CHECK_KEYS},
        "qualification_checks": {
            "execution_contract_valid": True,
            "structural_headroom_all_roots": True,
            "exact_headroom_estimate_positive": True,
            "exact_headroom_ci_lower_positive": True,
            "primary_estimate_positive": True,
            "primary_ci_lower_positive": True,
            "all_six_stack_directions_positive": True,
            "qualified": True,
        },
        "source_receipt_sha256": receipts,
    }
    stage4b = {
        "schema": "switchdoor-stage4b-confirmation-capsule-v1",
        "result_state": "QUALIFIED_STABLE_RULE_JEPA_PIPELINE",
    }
    reader = {
        "base_model_identity": "Qwen/Qwen3.5-9B@" + "a" * 40,
        "reader_prompt_sha256": "7" * 64,
        "adapters": {seed: {"tree_sha256": f"{seed + 8:x}" * 64} for seed in range(3)},
        "protocol_c_binding_id": "8" * 64,
        "protocol_c_confirmation_run_id": "run",
    }
    stacks = {lineage.lineage_id: "b" * 64 for lineage in registered_primary_lineages()}
    runtime = {"stage4b": {"confirmation_capsule": {"sha256": stage4b_sha}}}

    monkeypatch.setattr(
        binding,
        "_bound_json",
        lambda _runtime, key: (
            (stage5, stage5_sha) if key == "stage5_qualified_capsule" else (stage4b, stage4b_sha)
        ),
    )
    monkeypatch.setattr(
        binding,
        "load_stage5_config",
        lambda: {"protocol_id": "stage5-protocol", "claim_boundary": {"scope": "registered"}},
    )
    monkeypatch.setattr(binding, "stage5_config_sha256", lambda: "6" * 64)
    monkeypatch.setattr(binding, "validate_reader_source", lambda _runtime: reader)
    monkeypatch.setattr(binding, "validated_checkpoint_binding_identities", lambda _runtime: stacks)
    monkeypatch.setattr(
        binding,
        "_expected_stage5_component_receipts",
        lambda _runtime, _reader, _stacks: reused,
    )

    validated = binding.validate_upstream(runtime)
    assert validated["stage5_reused_component_receipts_sha256"] == binding.canonical_sha256(reused)

    changed = copy.deepcopy(stage5)
    changed["source_receipt_sha256"]["reader_adapter_set"] = "f" * 64
    monkeypatch.setattr(
        binding,
        "_bound_json",
        lambda _runtime, key: (
            (changed, stage5_sha) if key == "stage5_qualified_capsule" else (stage4b, stage4b_sha)
        ),
    )
    with pytest.raises(ContractError, match="reused component differs"):
        binding.validate_upstream(runtime)
