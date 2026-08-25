from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from switchdoor_stage1b_prior_override.cli import _lineage_payload, _real_protocol_deviation
from switchdoor_stage1b_prior_override.config import (
    FORMAL_CONFIG_FILE_SHA256,
    MODEL_SEEDS,
    PROTOCOL_ID,
    ContractError,
    condition_role,
    factor_cells,
    file_sha256,
    load_config,
    natural_condition_weight,
    replay_arms,
    scientific_config_sha256,
    scientific_implementation_sha256,
    value_sha256,
)
from switchdoor_stage1b_prior_override.data import (
    data_paths,
    generate_root_bank,
    histories_path,
    load_histories,
    load_roots,
    materialize_histories,
    roots_path,
    verify_data,
    verify_root_bank,
)
from switchdoor_stage1b_prior_override.features import (
    FeatureCacheError,
    cache_v2_reader_logits,
)
from switchdoor_stage1b_prior_override.lineage import (
    EXPECTED_V1_CONFIRMATION_ROWS,
    EXPECTED_V1_FINAL_STATE,
)
from switchdoor_stage1b_prior_override.preflight import (
    _atomic_jsonl,
    _verify_branch_evidence,
    evaluate_model_free_roots,
    score_preflight,
)
from switchdoor_stage1b_prior_override.reader import (
    FrozenAdaptedReader,
    ModelOutputFailure,
    ReaderError,
    ReaderPrediction,
    infer_belief_rows,
    verify_belief_cache,
    verify_formal_confirmation_evidence,
    write_belief_cache,
)
from switchdoor_stage1b_prior_override.replay import (
    iter_registered_rows,
    verify_replay_rows,
)
from switchdoor_stage1b_prior_override.report import canonical_report, render_report
from switchdoor_stage1b_prior_override.scoring import (
    _parent_core_verified,
    _reader_lineage_verified,
    _select_valid_terminal_state,
)
from switchdoor_stage1b_prior_override.stats import stratified_root_bootstrap

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
STAGE1A_ROOT = PACKAGE_ROOT.parent / "stage_01_active_goal_discovery_v1"


class ExactProvider:
    def _prediction(self, history):
        belief = (1.0, 0.0) if history["target"] == "green" else (0.0, 1.0)
        return ReaderPrediction(belief, {seed: belief for seed in MODEL_SEEDS})

    def predict(self, history, **_kwargs):
        return self._prediction(history)

    def last_win(self, history):
        return self._prediction(history)


class FailingProvider:
    def predict(self, *_args, **_kwargs):
        raise ModelOutputFailure("registered legal-input model failure")

    def last_win(self, *_args, **_kwargs):
        raise ModelOutputFailure("registered legal-input model failure")


class InfrastructureFailureProvider:
    def predict(self, *_args, **_kwargs):
        raise RuntimeError("simulated infrastructure failure")

    def last_win(self, *_args, **_kwargs):
        raise RuntimeError("simulated infrastructure failure")


class MalformedOutputProvider:
    def predict(self, *_args, **_kwargs):
        return {"malformed": ["not", "a", "probability", "pair"]}

    def last_win(self, *_args, **_kwargs):
        return {"malformed": True}


@pytest.fixture(scope="module")
def tiny_bank(tmp_path_factory):
    base = tmp_path_factory.mktemp("stage1b_v2")
    config = load_config()
    generate_root_bank(
        config,
        "dry_run",
        stage1a_base=STAGE1A_ROOT,
        v1_data_base=None,
        base=base,
        formal=False,
        roots_per_cell_override=1,
        factor_cells_override=factor_cells(config)[:1],
    )
    assert (
        verify_root_bank(
            config,
            "dry_run",
            stage1a_base=STAGE1A_ROOT,
            v1_data_base=None,
            base=base,
            formal=False,
        )["status"]
        == "PASS"
    )
    materialize_histories(
        config,
        "dry_run",
        stage1a_base=STAGE1A_ROOT,
        base=base,
        formal=False,
    )
    audit = verify_data(
        config,
        "dry_run",
        stage1a_base=STAGE1A_ROOT,
        v1_data_base=None,
        base=base,
        formal=False,
    )
    assert audit["status"] == "PASS"
    repeated = verify_data(
        config,
        "dry_run",
        stage1a_base=STAGE1A_ROOT,
        v1_data_base=None,
        base=base,
        formal=False,
    )
    assert repeated["audit_sha256"] == audit["audit_sha256"]
    return base


def test_registered_config_and_views_are_exact():
    config = load_config()
    assert config["protocol_id"] == PROTOCOL_ID
    assert len(factor_cells(config)) == 36
    assert len(replay_arms(config)) == 9
    assert condition_role(0.1, "green") == "prior_conflict"
    assert condition_role(0.9, "green") == "prior_consistent"
    weights = {
        (prior, target): natural_condition_weight(config, prior, target)
        for prior in (0.1, 0.9)
        for target in ("green", "blue")
    }
    assert weights == {
        (0.1, "green"): 0.05,
        (0.1, "blue"): 0.45,
        (0.9, "green"): 0.45,
        (0.9, "blue"): 0.05,
    }


def test_model_visible_example_contains_only_registered_fields():
    value = json.loads((PACKAGE_ROOT / "examples" / "model_visible_history.json").read_text())
    assert set(value) == {"example_only", "reader_input"}
    reader_input = value["reader_input"]
    assert reader_input["length"] == len(reader_input["events"])
    for order, event in enumerate(reader_input["events"]):
        assert set(event) == {"frame_id", "action_index", "status_index", "event_order"}
        assert event["event_order"] == order


def test_stratified_bootstrap_keeps_complete_root_as_unit():
    values = [
        (("a", "x", "u"), 0.0),
        (("a", "x", "u"), 1.0),
        (("b", "y", "v"), 0.5),
        (("b", "y", "v"), 0.5),
    ]
    summary = stratified_root_bootstrap(
        values,
        replicates=200,
        seed=7,
        confidence_level=0.95,
    )
    assert summary["estimate"] == pytest.approx(0.5)
    assert summary["independent_roots"] == 4
    assert summary["factor_cells"] == 2
    assert summary["roots_per_factor_cell"] == 2


def test_tiny_fixed_generator_history_and_model_free_assay(tiny_bank):
    config = copy.deepcopy(load_config())
    config["statistics"]["bootstrap"]["replicates"] = 100
    roots = load_roots("dry_run", base=tiny_bank)
    histories = load_histories("dry_run", base=tiny_bank)
    assert len(roots) == 1
    assert len(histories) == 4
    assert {history["condition_role"] for history in histories} == {
        "prior_conflict",
        "prior_consistent",
    }
    rows = evaluate_model_free_roots(
        config,
        roots,
        stage1a_base=STAGE1A_ROOT,
    )
    assert len(rows) == 4
    assert all(row["exact_replay_match"] for row in rows)
    _, gates = score_preflight(config, rows)
    assert {gate["status"] for gate in gates} == {"PASS"}


def test_replay_closes_nine_arm_grid_and_recomputes_every_branch(tiny_bank):
    config = load_config()
    histories = load_histories("dry_run", base=tiny_bank)
    beliefs = infer_belief_rows(config, histories, ExactProvider())
    rows = list(iter_registered_rows(config, histories, beliefs))
    assert len(rows) == len(histories) * len(replay_arms(config)) == 36
    assert verify_replay_rows(config, histories, beliefs, rows)["status"] == "PASS"
    for history in histories:
        selected = [row for row in rows if row["history_id"] == history["history_id"]]
        reset = next(row for row in selected if row["arm"] == "level_reset_prior_only")
        blocked = next(row for row in selected if row["arm"] == "reader_computed_but_blocked")
        assert blocked["trace"] == reset["trace"]
        assert blocked["initial_belief"] == reset["initial_belief"]


def test_legal_input_model_failure_stays_in_fixed_denominator(tiny_bank):
    config = load_config()
    histories = load_histories("dry_run", base=tiny_bank)
    beliefs = infer_belief_rows(config, histories, FailingProvider())
    assert all(row["status"] == "MODEL_FAILURE" for row in beliefs)
    rows = list(iter_registered_rows(config, histories, beliefs))
    failures = [row for row in rows if row["status"] == "MODEL_FAILURE"]
    assert len(failures) == len(histories) * 5
    assert all(
        row["l2_efficiency"] == 0.0
        and row["l2_capped_cost"] == row["shared_l2_action_cap"]
        and row["first_intent"] is None
        for row in failures
    )
    blocked = [row for row in rows if row["arm"] == "reader_computed_but_blocked"]
    assert all(row["status"] == "OK" and not row["model_output_failure"] for row in blocked)
    assert all(row["diagnostics"]["computed_reader_model_failure"] for row in blocked)
    assert verify_replay_rows(config, histories, beliefs, rows)["status"] == "PASS"


def test_infrastructure_failure_is_not_downgraded_to_model_output(tiny_bank):
    config = load_config()
    histories = load_histories("dry_run", base=tiny_bank)
    with pytest.raises(RuntimeError, match="infrastructure"):
        infer_belief_rows(config, histories, InfrastructureFailureProvider())


def test_malformed_return_is_retained_with_bounded_raw_preview(tiny_bank):
    config = load_config()
    histories = load_histories("dry_run", base=tiny_bank)
    rows = infer_belief_rows(config, histories, MalformedOutputProvider())
    assert all(row["status"] == "MODEL_FAILURE" for row in rows)
    for row in rows:
        failure = row["failure"]
        assert failure["category"] == "MODEL_OUTPUT_FAILURE"
        assert failure["raw_output_available"] is True
        assert failure["raw_output_preview"]["python_type"].endswith(".dict")
        assert len(json.dumps(failure["raw_output_preview"], ensure_ascii=False)) < 8192


def test_report_protocol_deviation_forces_contract_invalid():
    score = {
        "protocol_id": PROTOCOL_ID,
        "identity": {"protocol_id": PROTOCOL_ID},
        "headline": "placeholder",
        "state": {"final_run_state": "QUALIFIED_STAGE1B_REPLAY_V2", "reasons": []},
        "claim_boundary": {"supported": ["narrow claim"]},
    }
    runtime = {
        "engineering_adaptations": [{"adaptation_id": "NONE"}],
        "protocol_deviations": [{"deviation_id": "D-1", "description": "changed split"}],
        "incidents": [{"incident_id": "NONE"}],
    }
    report = canonical_report(score, runtime_metadata=runtime)
    assert report["state"]["final_run_state"] == "CONTRACT_INVALID"
    assert report["claim_boundary"]["supported"] == []
    markdown = render_report(score, runtime_metadata=runtime)
    assert "`CONTRACT_INVALID`" in markdown
    appendix = json.loads(markdown.rsplit("```json\n", 1)[1].split("\n```", 1)[0])
    assert appendix["state"]["final_run_state"] == "CONTRACT_INVALID"


def test_none_protocol_deviation_is_a_strict_single_sentinel():
    canonical = [
        {
            "deviation_id": "NONE",
            "description": "No protocol deviation recorded.",
        }
    ]
    disguised = [
        {
            "deviation_id": "NONE",
            "description": "Changed confirmation split after seeing results.",
        }
    ]
    assert _real_protocol_deviation({"protocol_deviations": canonical}) is False
    assert _real_protocol_deviation({"protocol_deviations": disguised}) is True
    score = {
        "protocol_id": PROTOCOL_ID,
        "identity": {"protocol_id": PROTOCOL_ID},
        "headline": "placeholder",
        "state": {"final_run_state": "QUALIFIED_STAGE1B_REPLAY_V2", "reasons": []},
        "claim_boundary": {"supported": ["narrow claim"]},
    }
    runtime = {
        "engineering_adaptations": [{"adaptation_id": "NONE"}],
        "protocol_deviations": disguised,
        "incidents": [{"incident_id": "NONE"}],
    }
    report = canonical_report(score, runtime_metadata=runtime)
    assert report["state"]["final_run_state"] == "CONTRACT_INVALID"


def test_formal_config_file_identity_is_frozen():
    assert FORMAL_CONFIG_FILE_SHA256 != "TO_BE_FROZEN"
    assert FORMAL_CONFIG_FILE_SHA256 == file_sha256(PACKAGE_ROOT / "config" / "experiment.json")


def _passing_confirmation_assay(config):
    roots = int(config["design"]["splits"]["confirmation"]["independent_root_dyad_count"])
    per_cell = int(
        config["design"]["splits"]["confirmation"]["independent_root_dyads_per_factor_cell"]
    )
    bootstrap = config["statistics"]["bootstrap"]
    metric_order = (
        "exact_minus_reset_conflict_efficiency",
        "exact_reset_conflict_disagreement",
        "exact_flipped_conflict_disagreement",
        "exact_reset_consistent_agreement",
        "conflict_first_feedback_continue",
        "consistent_first_feedback_win",
        "exact_replay_match",
    )
    metrics = {
        name: {
            "estimate": 1.0,
            "ci_lower": 1.0,
            "ci_upper": 1.0,
            "root_sd": 0.0,
            "independent_roots": roots,
            "factor_cells": 36,
            "roots_per_factor_cell": per_cell,
            "bootstrap_replicates": int(bootstrap["replicates"]),
            "bootstrap_seed": int(bootstrap["seed"]) + index,
            "confidence_level": float(bootstrap["confidence_level"]),
        }
        for index, name in enumerate(metric_order)
    }
    decision = config["decision"]["confirmation_assay"]
    specifications = {
        "exact_minus_reset_conflict_efficiency": (
            float(decision["exact_minus_reset_conflict_efficiency_point_min"]),
            float(decision["exact_minus_reset_conflict_efficiency_ci_lower_strictly_above"]),
            True,
        ),
        "exact_reset_conflict_disagreement": (
            float(decision["exact_reset_conflict_first_intent_disagreement_point_min"]),
            float(decision["exact_reset_conflict_first_intent_disagreement_ci_lower_min"]),
            False,
        ),
        "exact_flipped_conflict_disagreement": (
            float(decision["exact_flipped_first_intent_disagreement_point_min"]),
            float(decision["exact_flipped_first_intent_disagreement_ci_lower_min"]),
            False,
        ),
        "exact_reset_consistent_agreement": (
            float(decision["consistent_exact_reset_first_intent_agreement_point_min"]),
            float(decision["consistent_exact_reset_first_intent_agreement_ci_lower_min"]),
            False,
        ),
        "exact_replay_match": (1.0, 1.0, False),
    }
    gates = []
    for name, (point_min, ci_lower, strict) in specifications.items():
        gates.append(
            {
                "gate_id": name,
                "view": (
                    "all_registered_cells"
                    if name == "exact_replay_match"
                    else "consistent_equal"
                    if "consistent" in name
                    else "conflict_equal"
                ),
                **metrics[name],
                "threshold": {
                    "point_min": point_min,
                    "ci_lower": ci_lower,
                    "ci_strict": strict,
                },
                "status": "PASS",
            }
        )
    certificate = {
        "receipt_schema": "stage01b-prior-override-confirmation-assay-v2",
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": {"fixture": "frozen-stage1a"},
        "root_audit_sha256": "1" * 64,
        "status": "PASS",
        "terminal_state": None,
        "split": "confirmation",
        "formal": True,
        "independent_roots": roots,
        "branch_rows": roots * 4,
        "root_bank_sha256": "2" * 64,
        "branch_rows_sha256": "3" * 64,
        "confirmation_exposure_sha256": "4" * 64,
        "metrics": metrics,
        "gates": gates,
        "model_artifacts_read": [],
        "learned_model_calls": 0,
        "selection_uses_model_outputs": False,
        "per_root_assay_filtering": False,
        "redraw_or_replenishment": False,
        "pre_history_frame_ids": [],
        "pre_history_frame_count": 0,
        "pre_history_frame_set_sha256": value_sha256([]),
        "generated_at_utc": "2026-08-25T00:00:00+00:00",
    }
    certificate["confirmation_assay_certificate_sha256"] = value_sha256(certificate)
    return certificate


def test_formal_confirmation_evidence_binds_history_and_pass_assay(tmp_path):
    config = load_config()
    history_sha = "5" * 64
    assay = _passing_confirmation_assay(config)
    assay_path = tmp_path / "assay.json"
    assay_path.write_text(json.dumps(assay, sort_keys=True), encoding="utf-8")
    roots = int(config["design"]["splits"]["confirmation"]["independent_root_dyad_count"])
    history_receipt = {
        "receipt_schema": "stage01b-prior-override-history-bank-receipt-v2",
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": assay["stage1a_identity"],
        "panel": config["design"]["panel"]["name"],
        "split": "confirmation",
        "formal": True,
        "generation_started_at_utc": "2026-08-25T00:00:01+00:00",
        "generated_at_utc": "2026-08-25T00:00:02+00:00",
        "root_dyads": roots,
        "histories": roots * 4,
        "histories_per_root": 4,
        "history_bank": "relocatable/path/history.jsonl",
        "history_bank_sha256": history_sha,
        "root_bank_sha256": assay["root_bank_sha256"],
        "unique_frames": 1,
        "reader_or_encoder_called": False,
        "confirmation_exposure_sha256": assay["confirmation_exposure_sha256"],
        "confirmation_assay_certificate_sha256": assay["confirmation_assay_certificate_sha256"],
        "confirmation_assay_certificate_file_sha256": file_sha256(assay_path),
        "confirmation_pre_history_frame_set_sha256": assay["pre_history_frame_set_sha256"],
    }
    history_receipt["receipt_sha256"] = value_sha256(history_receipt)
    history_path = tmp_path / "history-receipt.json"
    history_path.write_text(json.dumps(history_receipt, sort_keys=True), encoding="utf-8")

    evidence = verify_formal_confirmation_evidence(
        config,
        history_bank_sha256=history_sha,
        history_receipt=history_path,
        confirmation_assay_certificate=assay_path,
    )
    assert evidence["history_receipt_sha256"] == history_receipt["receipt_sha256"]
    assert evidence["history_receipt_file_sha256"] == file_sha256(history_path)
    assert (
        evidence["confirmation_assay_certificate_sha256"]
        == assay["confirmation_assay_certificate_sha256"]
    )
    assert evidence["confirmation_assay_certificate_file_sha256"] == file_sha256(assay_path)


def test_formal_learned_producers_reject_missing_confirmation_evidence(tmp_path):
    config = load_config()
    history_sha = "5" * 64
    with pytest.raises(FeatureCacheError, match="history receipt and PASS assay"):
        cache_v2_reader_logits(
            config,
            split="confirmation",
            histories=[],
            history_bank_sha256=history_sha,
            logit_db=tmp_path / "logits.sqlite",
            adoption_receipt=tmp_path / "adoption.json",
            v33_dir=tmp_path / "v33",
            encoder=object(),
            frame_resolver={},
            formal=True,
        )
    with pytest.raises(ReaderError, match="history receipt and PASS assay"):
        FrozenAdaptedReader(
            config,
            adoption_receipt=tmp_path / "adoption.json",
            logit_db=tmp_path / "logits.sqlite",
            expected_history_bank_sha256=history_sha,
            split="confirmation",
            formal=True,
        )
    confirmation_stub = [{"split": "confirmation"}]
    with pytest.raises(ReaderError, match="history receipt and PASS assay"):
        write_belief_cache(
            config,
            confirmation_stub,
            cache_path=tmp_path / "beliefs.jsonl",
            history_bank_sha256=history_sha,
            logit_db=tmp_path / "logits.sqlite",
            adoption_receipt=tmp_path / "adoption.json",
        )
    with pytest.raises(ReaderError, match="history receipt and PASS assay"):
        verify_belief_cache(
            config,
            confirmation_stub,
            cache_path=tmp_path / "beliefs.jsonl",
            receipt_path=tmp_path / "beliefs.receipt.json",
            history_bank_sha256=history_sha,
            logit_db=tmp_path / "logits.sqlite",
            adoption_receipt=tmp_path / "adoption.json",
        )


def test_confirmation_inference_rejects_unbound_history_bank(tiny_bank):
    config = load_config()
    histories = copy.deepcopy(load_histories("dry_run", base=tiny_bank))
    for history in histories:
        history["split"] = "confirmation"
    with pytest.raises(ReaderError, match="requires history-bank identity"):
        infer_belief_rows(config, histories, ExactProvider())


def test_data_audit_reconstructs_history_from_frozen_source(tmp_path):
    config = load_config()
    generate_root_bank(
        config,
        "dry_run",
        stage1a_base=STAGE1A_ROOT,
        v1_data_base=None,
        base=tmp_path,
        formal=False,
        roots_per_cell_override=1,
        factor_cells_override=factor_cells(config)[:1],
    )
    materialize_histories(
        config,
        "dry_run",
        stage1a_base=STAGE1A_ROOT,
        base=tmp_path,
        formal=False,
    )
    verify_data(
        config,
        "dry_run",
        stage1a_base=STAGE1A_ROOT,
        v1_data_base=None,
        base=tmp_path,
        formal=False,
    )
    histories = load_histories("dry_run", base=tmp_path)
    for history in histories:
        event = history["prefixes"]["p3_l2_start_full"]["events"][0]
        event["action_index"] = (int(event["action_index"]) + 1) % 5
        if history["prefixes"]["p2_causal_cut"]["events"]:
            history["prefixes"]["p2_causal_cut"]["events"][0]["action_index"] = event[
                "action_index"
            ]
    bank_path = histories_path("dry_run", base=tmp_path)
    bank_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            for row in histories
        ),
        encoding="utf-8",
    )
    receipt_path = data_paths(tmp_path)["receipts"] / "dry_run_histories.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["history_bank_sha256"] = file_sha256(bank_path)
    receipt.pop("receipt_sha256")
    receipt["receipt_sha256"] = value_sha256(receipt)
    receipt_path.write_text(json.dumps(receipt, sort_keys=True), encoding="utf-8")
    with pytest.raises(ContractError, match="frozen Stage 1A trace"):
        verify_data(
            config,
            "dry_run",
            stage1a_base=STAGE1A_ROOT,
            v1_data_base=None,
            base=tmp_path,
            formal=False,
        )


def test_assay_raw_rows_must_equal_frozen_symbolic_replay(tmp_path):
    config = load_config()
    generate_root_bank(
        config,
        "preflight",
        stage1a_base=STAGE1A_ROOT,
        v1_data_base=None,
        base=tmp_path,
        formal=False,
        roots_per_cell_override=1,
        factor_cells_override=factor_cells(config)[:1],
    )
    roots = load_roots("preflight", base=tmp_path)
    rows = evaluate_model_free_roots(config, roots, stage1a_base=STAGE1A_ROOT)
    rows[0]["exact"]["efficiency"] = float(rows[0]["reset"]["efficiency"])
    branch_path = data_paths(tmp_path)["data"] / "preflight_branches.jsonl"
    _atomic_jsonl(branch_path, rows)
    metrics, gates = score_preflight(config, rows)
    certificate = {
        "root_bank_sha256": file_sha256(roots_path("preflight", base=tmp_path)),
        "root_audit_sha256": "1" * 64,
        "branch_rows_sha256": file_sha256(branch_path),
        "branch_rows": len(rows),
        "metrics": metrics,
        "gates": gates,
        "preflight_certificate_sha256": "2" * 64,
    }
    certificate_path = tmp_path / "certificate.json"
    certificate_path.write_text(json.dumps(certificate), encoding="utf-8")
    with pytest.raises(ContractError, match="frozen Stage 1A replay"):
        _verify_branch_evidence(
            config,
            certificate,
            split="preflight",
            base=tmp_path,
            stage1a_base=STAGE1A_ROOT,
            v1_base=None,
            certificate_path=certificate_path,
            expected_root_audit_sha256="1" * 64,
        )


def test_lineage_payload_cannot_promote_unreverified_parent_core():
    adoption = {
        "reader": {"family": "adapted"},
        "v1_core_evidence": {
            "available": True,
            "validity_status": "PASS",
            "core_uniform_status": "PASS",
            "core_uniform_gate_pass_count": 11,
            "core_uniform_gate_total": 11,
        },
    }
    lineage = _lineage_payload(adoption)
    assert lineage["parent_core_verified"] is False
    assert lineage["v1_core_evidence"]["available"] is False
    assert lineage["adoption"]["v1_core_evidence"]["available"] is False
    assert _parent_core_verified(lineage) is False


def test_nested_parent_core_self_report_cannot_promote_direct_scorer():
    lineage = {
        "status": "PASS",
        "adoption": {
            "v1_core_evidence": {
                "available": True,
                "validity_status": "PASS",
                "core_uniform_status": "PASS",
                "core_uniform_gate_pass_count": 11,
                "core_uniform_gate_total": 11,
            }
        },
    }
    assert _parent_core_verified(lineage) is False


def test_reader_lineage_self_report_cannot_promote_direct_scorer():
    lineage = {
        "reader_adoption_verified": True,
        "reader": {
            "family": "adapted",
            "seeds": list(MODEL_SEEDS),
            "no_parameter_or_temperature_mutation": True,
        },
    }
    assert _reader_lineage_verified(lineage) is False


def test_only_final_reverified_adoption_can_promote_scorer():
    reader = {
        "family": "adapted",
        "seeds": list(MODEL_SEEDS),
        "no_parameter_or_temperature_mutation": True,
    }
    adoption = {
        "reader": reader,
        "adoption_receipt_sha256": "3" * 64,
        "v1_core_evidence": {"available": False},
    }
    lineage = _lineage_payload(
        adoption,
        adoption_receipt_file_sha256="4" * 64,
    )
    assert _reader_lineage_verified(lineage) is True


def test_only_final_reverified_parent_core_can_promote_scorer():
    core = {
        "available": True,
        "server_return_file_sha256": "1" * 64,
        "canonical_json_sha256": "2" * 64,
        "validity_status": "PASS",
        "core_uniform_status": "PASS",
        "core_uniform_gate_pass_count": 11,
        "core_uniform_gate_total": 11,
        "confirmation_rows": EXPECTED_V1_CONFIRMATION_ROWS,
        "final_run_state": EXPECTED_V1_FINAL_STATE,
    }
    lineage = _lineage_payload(
        {"reader": {"family": "adapted"}, "v1_core_evidence": core},
        verified_parent_core=core,
    )
    assert _parent_core_verified(lineage) is True


def test_terminal_state_does_not_call_non_main_failure_a_main_negative():
    common = {
        "upstream_evaluable": False,
        "upstream_ok": False,
        "main_ok": False,
        "causal_ok": False,
        "specificity_ok": False,
        "clearly_negative_main_gate_ids": {"conflict_reader_minus_exact_noninferiority"},
        "failed_main_gate_ids": {"conflict_reader_minus_exact_noninferiority"},
        "parent_core_ok": True,
        "unattributable_upstream_state": "VALID_INCONCLUSIVE",
        "non_main_failure_state": "VALID_INCONCLUSIVE",
    }
    assert _select_valid_terminal_state(main_evaluable=False, **common) == "VALID_INCONCLUSIVE"
    assert (
        _select_valid_terminal_state(main_evaluable=True, **common)
        == "VALID_NEGATIVE_FROZEN_READER"
    )


def test_terminal_state_keeps_loso_outside_qualification_gate():
    assert (
        _select_valid_terminal_state(
            upstream_evaluable=True,
            upstream_ok=True,
            main_evaluable=True,
            main_ok=True,
            causal_ok=True,
            specificity_ok=True,
            clearly_negative_main_gate_ids=set(),
            failed_main_gate_ids=set(),
            parent_core_ok=True,
            unattributable_upstream_state="VALID_INCONCLUSIVE",
            non_main_failure_state="VALID_INCONCLUSIVE",
        )
        == "QUALIFIED_STAGE1B_REPLAY_V2"
    )
