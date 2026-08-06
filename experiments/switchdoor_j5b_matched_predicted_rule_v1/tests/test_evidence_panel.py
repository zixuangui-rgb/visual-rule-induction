from __future__ import annotations

import copy
from collections import defaultdict
from pathlib import Path

import pytest

from j5b_matched.common import (
    ContractError,
    canonical_json,
    read_jsonl,
    unique_by,
    write_jsonl,
)
from j5b_matched.config import CONDITIONS, load_config
from j5b_matched.evidence import (
    OBSERVED,
    PREDICTED,
    assert_model_payload_safe,
    audit_evidence,
    load_evidence,
    validate_bundle,
)
from j5b_matched.panel import expected_panel
from j5b_matched.solver import artifact_for_rule, solve_bundle

from .helpers import PACKAGE, bundle_for_rule, write_synthetic_evidence


@pytest.mark.parametrize("rule_id", ("C0", "C1", "C2", "C3"))
def test_schema_faithful_bundle_is_strict_and_fixed_solver_recovers_rule(
    rule_id: str,
) -> None:
    bundle = bundle_for_rule(rule_id)
    assert validate_bundle(bundle) == bundle
    assert_model_payload_safe(bundle)
    assert bundle["observer_count"] == 3
    assert [row["record_id"] for row in bundle["observer_records"]] == [
        "reading_00",
        "reading_01",
        "reading_02",
    ]
    assert all(
        row["actions"] == ["interact", "interact"]
        for row in bundle["observer_records"]
    )
    assert all(len(row["trajectory"]) == 3 for row in bundle["observer_records"])
    solved = solve_bundle(bundle)
    assert solved["valid"] is True
    assert solved["rule_id"] == rule_id
    assert solved["artifact"] == artifact_for_rule(rule_id)


def test_bundle_and_model_payload_reject_schema_or_answer_leakage() -> None:
    bundle = bundle_for_rule("C3")
    malformed = copy.deepcopy(bundle)
    malformed["observer_records"][0]["actions"] = ["interact"]
    with pytest.raises(ContractError, match="action sequence"):
        validate_bundle(malformed)

    leaked_key = copy.deepcopy(bundle)
    leaked_key["observer_records"][0]["gold_rule"] = "C3"
    with pytest.raises(ContractError):
        assert_model_payload_safe(leaked_key)

    with pytest.raises(ContractError, match="forbidden answer value"):
        assert_model_payload_safe({"note": "cross_color"})


def test_synthetic_evidence_audit_enforces_pairing_provenance_and_history_mask(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    write_synthetic_evidence(evidence_dir, data_dir=data_dir)
    result = audit_evidence(
        evidence_dir=evidence_dir,
        data_dir=data_dir,
        split="development",
        base=PACKAGE,
        check_history_mask=True,
    )
    assert result == {
        "samples": 4,
        "evidence_rows": 8,
        "records_per_condition": 3,
        "history_mask_identical_within_root": True,
        "performance_gate": None,
        "valid": True,
    }

    samples = unique_by(
        read_jsonl(data_dir / "public/development_samples.jsonl"),
        "sample_id",
        label="test samples",
    )
    evidence = load_evidence(
        evidence_dir,
        expected_samples=samples,
        config=load_config(PACKAGE),
    )
    assert set(evidence) == {
        (sample_id, condition)
        for sample_id in samples
        for condition in CONDITIONS
    }
    for sample_id in samples:
        assert len(evidence[(sample_id, PREDICTED)]["source_frame_sha256"]) == 4
        assert len(evidence[(sample_id, OBSERVED)]["source_frame_sha256"]) == 3

    evidence_rows = read_jsonl(evidence_dir / "evidence.jsonl")
    corrupted = copy.deepcopy(evidence_rows)
    corrupted[0]["source_frame_sha256"][0] = "0" * 64
    write_jsonl(evidence_dir / "evidence.jsonl", corrupted)
    with pytest.raises(ContractError, match="registered source frames"):
        load_evidence(
            evidence_dir,
            expected_samples=samples,
            config=load_config(PACKAGE),
        )
    write_jsonl(evidence_dir / "evidence.jsonl", evidence_rows)

    diagnostics = read_jsonl(evidence_dir / "diagnostics.jsonl")
    wrong_q0 = copy.deepcopy(diagnostics)
    wrong_q0[0]["q0_sha256"] = "0" * 64
    write_jsonl(evidence_dir / "diagnostics.jsonl", wrong_q0)
    with pytest.raises(ContractError, match="diagnostic identity"):
        audit_evidence(
            evidence_dir=evidence_dir,
            data_dir=data_dir,
            split="development",
            base=PACKAGE,
            check_history_mask=True,
        )

    broken_lattice = copy.deepcopy(diagnostics)
    broken_lattice[0]["full_3x3_records"][0]["predictor_seed"] = 2026073102
    write_jsonl(evidence_dir / "diagnostics.jsonl", broken_lattice)
    with pytest.raises(ContractError, match="lattice"):
        audit_evidence(
            evidence_dir=evidence_dir,
            data_dir=data_dir,
            split="development",
            base=PACKAGE,
            check_history_mask=True,
        )

    changed = copy.deepcopy(diagnostics)
    changed[0]["history_mask_payload"]["observer_records"][0]["trajectory"][1][
        "doors"
    ]["red"] = "closed"
    write_jsonl(evidence_dir / "diagnostics.jsonl", changed)
    with pytest.raises(ContractError, match="history-mask"):
        audit_evidence(
            evidence_dir=evidence_dir,
            data_dir=data_dir,
            split="development",
            base=PACKAGE,
            check_history_mask=True,
        )


def test_expected_panel_is_opaque_and_fairly_paired(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    write_synthetic_evidence(
        evidence_dir,
        data_dir=data_dir,
        different_conditions=True,
    )
    requests, index = expected_panel(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        split="development",
        base=PACKAGE,
    )
    assert len(requests) == len(index) == 8
    request_by_id = {row["request_id"]: row for row in requests}
    assert len(request_by_id) == 8

    by_sample: dict[str, list[dict]] = defaultdict(list)
    for private in index:
        by_sample[private["sample_id"]].append(private)
    assert set(by_sample) == {
        "synthetic_c0",
        "synthetic_c1",
        "synthetic_c2",
        "synthetic_c3",
    }
    for sample_id, pair in by_sample.items():
        assert len(pair) == 2
        assert {row["condition"] for row in pair} == set(CONDITIONS)
        assert len({row["request_seed"] for row in pair}) == 1
        public_pair = [request_by_id[row["request_id"]] for row in pair]
        assert len({row["model_input"]["system_text"] for row in public_pair}) == 1
        assert all(
            row["model_input"]["ordered_image_assets"] == [] for row in public_pair
        )
        # C0 was left identical as a positive fingerprint check; the other
        # synthetic conditions intentionally differ only in evidence content.
        if sample_id == "synthetic_c0":
            assert len({row["input_sha256"] for row in public_pair}) == 1
        else:
            assert len({row["input_sha256"] for row in public_pair}) == 2

    visible = canonical_json(requests)
    for forbidden in (*CONDITIONS, "sample_id", "root_id", "gold_rule"):
        assert forbidden not in visible
    assert all(
        set(row)
        == {
            "schema_version",
            "request_id",
            "input_sha256",
            "request_seed",
            "model_input",
        }
        for row in requests
    )
