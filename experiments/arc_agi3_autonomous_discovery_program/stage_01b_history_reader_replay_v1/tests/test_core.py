from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import switchdoor_stage1b_replay.models as model_module
import switchdoor_stage1b_replay.cli as cli_module
from switchdoor_stage1b_replay.cli import (
    _SyntheticProvider,
    _verify_logit_cache_receipt,
    main,
)
from switchdoor_stage1b_replay.config import (
    PANELS,
    ContractError,
    factor_cells,
    file_sha256,
    load_config,
    model_seeds,
    replay_arms,
    scientific_config_sha256,
    scientific_implementation_sha256,
    split_root_count,
    split_roots_per_cell,
    value_sha256,
)
from switchdoor_stage1b_replay.data import (
    _validate_freeze_receipt,
    generate_data,
    load_histories,
    model_visible_prefix,
)
from switchdoor_stage1b_replay.features import ReaderLogitStore
from switchdoor_stage1b_replay.models import (
    ContractError as ModelContractError,
    HistoryBeliefHead,
    canonical_json_sha256,
)
from switchdoor_stage1b_replay.replay import iter_registered_rows, verify_saved_rows
from switchdoor_stage1b_replay.report import normalise_server_return, render_server_return
from switchdoor_stage1b_replay.scoring import (
    _select_final_state,
    score_rows,
    validate_row_grid,
)
from switchdoor_stage1b_replay.train import (
    FREEZE_RECEIPT_SCHEMA,
    open_confirmation,
    verify_freeze_receipt,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
STAGE1A_ROOT = PACKAGE_ROOT.parent / "stage_01_active_goal_discovery_v1"


@pytest.fixture(scope="session")
def config() -> dict[str, Any]:
    return load_config()


@pytest.fixture(scope="session")
def tiny_replay(
    tmp_path_factory: pytest.TempPathFactory,
    config: dict[str, Any],
) -> dict[str, Any]:
    base = tmp_path_factory.mktemp("stage01b-tiny-replay")
    generate_data(
        config,
        stage1a_base=STAGE1A_ROOT,
        base=base,
        panels=("core_uniform",),
        splits=("confirmation",),
        roots_per_cell_override=2,
    )
    histories = load_histories("core_uniform", "confirmation", base=base)
    first_cell = histories[0]["factor_cell"]
    fixture = [row for row in histories if row["factor_cell"] == first_cell]
    provider = _SyntheticProvider(fixture, model_seeds(config))
    rows = list(iter_registered_rows(config, fixture, provider=provider))
    return {
        "base": base,
        "histories": fixture,
        "provider": provider,
        "rows": rows,
    }


def test_registered_config_rejects_semantic_and_file_mutation(
    tmp_path: Path,
    config: dict[str, Any],
) -> None:
    assert scientific_config_sha256(config) == canonical_json_sha256(config)

    changed_recipe = copy.deepcopy(config)
    changed_recipe["training"]["epochs"] = 19
    recipe_path = tmp_path / "changed_recipe.json"
    recipe_path.write_text(json.dumps(changed_recipe), encoding="utf-8")
    with pytest.raises(ContractError, match="training recipe"):
        load_config(recipe_path, require_formal=False)

    changed_prose = copy.deepcopy(config)
    changed_prose["question"] += " mutated"
    prose_path = tmp_path / "changed_prose.json"
    prose_path.write_text(json.dumps(changed_prose), encoding="utf-8")
    with pytest.raises(ContractError, match="formal config digest changed"):
        load_config(prose_path, require_formal=True)


def test_registered_factor_grid_and_formal_scale(config: dict[str, Any]) -> None:
    cells = factor_cells(config)
    assert len(cells) == len(set(cells)) == 36
    expected = {
        "train": (2304, 64),
        "selection": (576, 16),
        "confirmation": (2304, 64),
    }
    for split, (roots, per_cell) in expected.items():
        assert split_root_count(config, split) == roots
        assert split_roots_per_cell(config, split) == per_cell
        assert roots == 36 * per_cell

    confirmation_roots = split_root_count(config, "confirmation")
    histories = confirmation_roots * (1 * 2 + 2 * 2)
    assert histories == 13_824
    assert histories * len(replay_arms(config)) == 179_712
    assert len(PANELS) == 2
    assert len(model_seeds(config)) == 5
    assert len(replay_arms(config)) == 13


def test_model_visible_whitelist_is_fail_closed(tiny_replay: dict[str, Any]) -> None:
    history = tiny_replay["histories"][0]
    visible = model_visible_prefix(history, "p3_l2_start_full")
    assert set(visible) == {"events", "length"}
    assert visible["length"] == len(visible["events"])
    assert all(
        set(event) == {"frame_id", "action_index", "status_index", "event_order"}
        for event in visible["events"]
    )
    serialized = json.dumps(visible, sort_keys=True)
    for forbidden in (
        "target",
        "exact_belief",
        "root_id",
        "factor_cell",
        "layout",
        "audit_events",
    ):
        assert forbidden not in serialized

    mutated = copy.deepcopy(history)
    mutated["prefixes"]["p3_l2_start_full"]["events"][0]["target"] = "green"
    with pytest.raises(ContractError, match="registered whitelist"):
        model_visible_prefix(mutated, "p3_l2_start_full")

    assert not hasattr(model_module, "ActionPredictor")
    assert not hasattr(model_module, "DualTargetValue")
    assert not hasattr(model_module, "Controller")


def test_reader_logit_store_rejects_schema_and_value_mutation(tmp_path: Path) -> None:
    database = tmp_path / "reader_logits.sqlite"
    frame = "a" * 64
    extra = "b" * 64
    seed = 2026081431
    event = {
        "frame_id": frame,
        "action_index": 4,
        "status_index": 1,
        "event_order": 0,
    }
    with ReaderLogitStore(database) as store:
        store.put_many([(frame, seed, 1.25, -0.75)])
        assert store.get(frame, seed) == (1.25, -0.75)
        assert tuple(store.sequence([event], seed).shape) == (1, 2)
        schema = store.connection.execute("PRAGMA table_info(reader_logits)").fetchall()
        assert [(row[1], row[2], row[5]) for row in schema] == [
            ("frame_id", "TEXT", 1),
            ("seed", "INTEGER", 2),
            ("green", "REAL", 0),
            ("blue", "REAL", 0),
        ]
        with pytest.raises(ModelContractError, match="collision"):
            store.put_many([(frame, seed, 1.5, -0.75)])
        forbidden = {**event, "target": "green"}
        with pytest.raises(ModelContractError, match="non-whitelisted"):
            store.sequence([forbidden], seed)
        store.put_many([(extra, seed, 0.0, 0.0)])
        with pytest.raises(ModelContractError, match="incomplete or contains extras"):
            store.verify_exact_grid([frame], [seed])
        with pytest.raises(ModelContractError, match="formal real-V-JEPA"):
            store.require_formal(
                split="confirmation",
                seeds=[seed],
                config_sha256="0" * 64,
            )


def test_cache_receipt_binds_sqlite_bytes(
    tmp_path: Path,
    config: dict[str, Any],
) -> None:
    artifacts = tmp_path / "artifacts"
    database = artifacts / "reader_logits" / "confirmation.sqlite"
    with ReaderLogitStore(database) as store:
        store.put_many([("a" * 64, model_seeds(config)[0], 1.0, -1.0)])
    receipt = {
        "protocol_id": config["protocol_id"],
        "config_sha256": scientific_config_sha256(config),
        "split": "confirmation",
        "formal": True,
        "mock": False,
        "source_kind": "real_vjepa",
        "sqlite_sha256": file_sha256(database),
    }
    receipt["receipt_sha256"] = value_sha256(receipt)
    receipt_path = artifacts / "receipts" / "reader_logits_confirmation.json"
    receipt_path.parent.mkdir(parents=True)
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    assert _verify_logit_cache_receipt(
        config,
        artifacts=artifacts,
        split="confirmation",
        database=database,
    )["sqlite_sha256"] == file_sha256(database)

    with ReaderLogitStore(database) as store:
        store.connection.execute(
            "UPDATE reader_logits SET green=99.0 WHERE frame_id=?",
            ("a" * 64,),
        )
        store.connection.commit()
    with pytest.raises(ContractError, match="receipt/artifact identity"):
        _verify_logit_cache_receipt(
            config,
            artifacts=artifacts,
            split="confirmation",
            database=database,
        )


def test_history_gru_shapes_direction_mask_and_detached_reader(config: dict[str, Any]) -> None:
    torch.manual_seed(20260821)
    head = HistoryBeliefHead(config["reader"]["history_architecture"]).eval()
    reader = torch.tensor(
        [
            [[2.0, -1.0], [0.5, 1.5], [-2.0, 3.0]],
            [[-1.0, 2.0], [4.0, 0.0], [1.0, 1.0]],
        ],
        requires_grad=True,
    )
    action = torch.tensor([[0, 1, 4], [3, 2, 0]])
    status = torch.tensor([[0, 0, 1], [0, 1, 0]])
    lengths = torch.tensor([3, 2])
    mask = torch.tensor([[False, True, False], [True, False, False]])

    explicit = reader.detach().clone()
    means = explicit.mean(dim=-1, keepdim=True).expand_as(explicit)
    explicit = torch.where(mask.unsqueeze(-1), means, explicit)
    actual_events = head.encode_events(reader, action, status, evidence_mask=mask)
    expected_events = head.encode_events(explicit, action, status)
    assert tuple(actual_events.shape) == (2, 3, 128)
    assert torch.equal(actual_events, expected_events)

    output = head(reader, action, status, lengths, evidence_mask=mask)
    assert tuple(output.shape) == (2, 2)
    assert bool(torch.isfinite(output).all())
    output.sum().backward()
    assert reader.grad is None
    assert any(parameter.grad is not None for parameter in head.parameters())

    with pytest.raises(ModelContractError, match="reader_logits"):
        head(reader[..., :1], action, status, lengths)
    with pytest.raises(ModelContractError, match="evidence_mask"):
        head(reader, action, status, lengths, evidence_mask=mask.float())


def test_tiny_nonformal_data_closes_all_thirteen_arms(
    config: dict[str, Any],
    tiny_replay: dict[str, Any],
) -> None:
    histories = tiny_replay["histories"]
    rows = tiny_replay["rows"]
    assert len(histories) == 4
    assert len(rows) == len(histories) * 13 == 52
    assert {row["arm"] for row in rows} == set(replay_arms(config))
    assert {row["panel"] for row in rows} == {"core_uniform"}
    audit = validate_row_grid(config, histories, rows)
    assert audit == {
        "status": "PASS",
        "split": "confirmation",
        "histories": 4,
        "expected_rows": 52,
        "observed_rows": 52,
        "missing_rows": 0,
        "duplicate_rows": 0,
        "invalid_rows": 0,
        "rows_by_panel": {"core_uniform": 52},
    }


def test_formal_confirmation_requires_both_panels_before_opening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened = False

    def fake_open(*_args: object, **_kwargs: object) -> None:
        nonlocal opened
        opened = True

    monkeypatch.setattr(cli_module, "open_confirmation", fake_open)
    args = SimpleNamespace(
        config=None,
        split=["confirmation"],
        panel=["core_uniform"],
        freeze_receipt=tmp_path / "freeze.json",
        roots_per_cell=None,
        stage1a_base=STAGE1A_ROOT,
        data_base=tmp_path,
        force=False,
        v33_source_root=None,
    )
    with pytest.raises(ContractError, match="both registered panels"):
        cli_module.command_prepare(args)
    assert opened is False


def test_formal_scorer_rejects_missing_validity_and_tiny_denominator(
    config: dict[str, Any],
    tiny_replay: dict[str, Any],
) -> None:
    histories = tiny_replay["histories"]
    rows = tiny_replay["rows"]
    with pytest.raises(ContractError, match="explicit validity ledger"):
        score_rows(config, histories, rows, validity=None)  # type: ignore[arg-type]

    check_ids = (
        "orbit_exclusion",
        "denominator_exact_once",
        "prefix_pairing",
        "forbidden_field_exposure",
        "no_reader_writeback",
        "frozen_components",
        "exact_replay_match",
        "freeze_freshness",
        "finite_root_first",
        "protocol_deviation_free",
    )
    validity = {
        "status": "PASS",
        "checks": [{"check_id": check_id, "status": "PASS"} for check_id in check_ids],
    }
    with pytest.raises(ContractError, match="both registered panels"):
        score_rows(config, histories, rows, validity=validity)

    incomplete_histories = [history for history in histories if history["target"] == "green"]
    incomplete_rows = [row for row in rows if row["target"] == "green"]
    with pytest.raises(ContractError, match="prior/target grid is incomplete"):
        validate_row_grid(config, incomplete_histories, incomplete_rows)


def test_registered_final_state_priority() -> None:
    panels = {"core_uniform": False, "prior_conditioned_goal_ordering": False}
    clear = {panel: False for panel in panels}
    assert _select_final_state(
        validity_ok=False,
        assay_t7_fail=True,
        assay_headroom_fail=True,
        shortcut=clear,
        panel_inconclusive=clear,
        panel_pass=panels,
    ) == "CONTRACT_INVALID"
    assert _select_final_state(
        validity_ok=True,
        assay_t7_fail=False,
        assay_headroom_fail=False,
        shortcut=clear,
        panel_inconclusive={**clear, "core_uniform": True},
        panel_pass={"core_uniform": True, "prior_conditioned_goal_ordering": False},
    ) == "VALID_INCONCLUSIVE"
    assert _select_final_state(
        validity_ok=True,
        assay_t7_fail=False,
        assay_headroom_fail=False,
        shortcut=clear,
        panel_inconclusive=clear,
        panel_pass={"core_uniform": True, "prior_conditioned_goal_ordering": False},
    ) == "VALID_CORE_ONLY_ORDERING_TRANSFER_FAILURE"
    assert _select_final_state(
        validity_ok=True,
        assay_t7_fail=False,
        assay_headroom_fail=False,
        shortcut=clear,
        panel_inconclusive=clear,
        panel_pass={"core_uniform": True, "prior_conditioned_goal_ordering": True},
    ) == "QUALIFIED_STAGE1B_REPLAY"


def test_exact_replay_matches_frozen_stage1a_branch(tiny_replay: dict[str, Any]) -> None:
    histories = {row["history_id"]: row for row in tiny_replay["histories"]}
    exact_rows = [
        row for row in tiny_replay["rows"] if row["arm"] == "exact_belief_replay"
    ]
    assert len(exact_rows) == len(histories) == 4
    for row in exact_rows:
        history = histories[row["history_id"]]
        reference = history["l2_snapshot"]["stage1a_reference"]
        assert row["diagnostics"]["stage1a_exact_replay_match"] is True
        assert row["l2_success"] is bool(reference["success"])
        assert row["l2_capped_cost"] == int(reference["capped_cost"])
        assert row["first_intent"] == reference["first_intent"]
        assert row["initial_belief"] == history["prefixes"][
            "p3_l2_start_full"
        ]["exact_belief"]


def test_saved_row_summary_and_trace_mutations_are_rejected(
    config: dict[str, Any],
    tiny_replay: dict[str, Any],
) -> None:
    histories = tiny_replay["histories"]
    provider = tiny_replay["provider"]
    rows = tiny_replay["rows"]
    audit = verify_saved_rows(config, histories, rows, provider=provider)
    assert audit["status"] == "PASS"
    assert audit["rows_recomputed"] == 52

    changed_summary = copy.deepcopy(rows)
    changed_summary[0]["l2_efficiency"] += 0.01
    with pytest.raises(ContractError, match="efficiency"):
        validate_row_grid(config, histories, changed_summary)

    changed_trace = copy.deepcopy(rows)
    changed_trace[0]["trace"][0]["reader_history_writeback"] = True
    with pytest.raises(ContractError, match="trace violates"):
        validate_row_grid(config, histories, changed_trace)

    changed_diagnostic = copy.deepcopy(rows)
    changed_diagnostic[0]["diagnostics"]["belief_source"] = "mutated"
    with pytest.raises(ContractError, match="replay artifact value differs"):
        verify_saved_rows(config, histories, changed_diagnostic, provider=provider)


def test_freeze_receipt_confirmation_open_is_one_shot(
    tmp_path: Path,
    config: dict[str, Any],
) -> None:
    receipt: dict[str, Any] = {
        "receipt_schema": FREEZE_RECEIPT_SCHEMA,
        "protocol_id": config["protocol_id"],
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "frozen_at_utc": "2026-08-20T00:00:00+00:00",
        "upstream_v33_grid": {},
        "reader_checkpoint_grid": {},
        "training_receipts": {},
        "calibration_receipts": {},
        "selection_split_rows_sha256": "0" * 64,
        "confirmation_generated_or_read": False,
    }
    receipt["freeze_receipt_sha256"] = value_sha256(receipt)
    path = tmp_path / "reader_freeze.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")

    assert verify_freeze_receipt(config, path)["confirmation_generated_or_read"] is False
    opened = open_confirmation(config, path)
    assert opened["confirmation_generated_or_read"] is True
    assert isinstance(opened["confirmation_opened_at_utc"], str)
    payload = {key: value for key, value in opened.items() if key != "freeze_receipt_sha256"}
    assert opened["freeze_receipt_sha256"] == value_sha256(payload)
    assert _validate_freeze_receipt(path, config)["confirmation_generated_or_read"] is True
    with pytest.raises(ModelContractError, match="already been opened"):
        open_confirmation(config, path)


def test_real_protocol_deviation_invalidates_claims_and_embedded_json() -> None:
    payload = {
        "protocol_id": "arc-agi3-stage01b-history-reader-replay-v1",
        "final_run_state": "QUALIFIED_STAGE1B_REPLAY",
        "overall_status": "PASS",
        "headline": "qualified before runtime-ledger adjudication",
        "panels": {
            "core_uniform": {"status": "PASS"},
            "prior_conditioned_goal_ordering": {"status": "PASS"},
        },
        "claim_boundary": {
            "supported": ["bounded frozen-history replay claim"],
            "not_supported": ["live collection claim"],
        },
    }
    runtime = {
        "engineering_adaptations": [{"adaptation_id": "none"}],
        "protocol_deviations": [
            {"deviation_id": "DEV-1", "description": "confirmation split was changed"}
        ],
        "incidents": [{"incident_id": "none"}],
    }
    report = normalise_server_return(payload, [], runtime)
    assert report["identity"]["final_run_state"] == "CONTRACT_INVALID"
    assert report["states"]["final_run_state"] == "CONTRACT_INVALID"
    assert report["claim_boundary"]["supported"] == []
    assert "do not advance" in str(report["next_step"]).lower()

    markdown = render_server_return(payload, [], runtime)
    assert markdown.count("## 15. 同源机器可读 JSON") == 1
    json_text = markdown.rsplit("```json\n", 1)[1].rsplit("\n```", 1)[0]
    assert json.loads(json_text) == report
    assert render_server_return(payload, [], runtime) == markdown


def test_report_preserves_structured_oracle_metric_alias() -> None:
    panel = {
        "status": "PASS",
        "metrics": {
            "structured_oracle_exact_match": {
                "estimate": 1.0,
                "ci_lower": 1.0,
                "ci_upper": 1.0,
            }
        },
        "gates": {"structured_history_oracle": True},
    }
    report = normalise_server_return(
        {
            "protocol_id": "arc-agi3-stage01b-history-reader-replay-v1",
            "final_run_state": "VALID_NEGATIVE_READER",
            "overall_status": "VALID_NEGATIVE_READER",
            "panels": {name: panel for name in PANELS},
        },
        [],
        {
            "engineering_adaptations": [{"adaptation_id": "NONE"}],
            "protocol_deviations": [{"deviation_id": "NONE"}],
            "incidents": [{"incident_id": "NONE"}],
        },
    )
    for name in PANELS:
        controls = report["panels"][name]["controls"]
        row = next(
            item
            for item in controls
            if item["control_id"] == "structured_history_oracle_exact_match"
        )
        assert row["estimate"] == 1.0


def test_cli_validate_and_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate-config"]) == 0
    validate_output = json.loads(capsys.readouterr().out)
    assert validate_output["status"] == "PASS"
    assert validate_output["protocol_id"] == "arc-agi3-stage01b-history-reader-replay-v1"

    assert main(["smoke", "--stage1a-base", str(STAGE1A_ROOT)]) == 0
    smoke_output = json.loads(capsys.readouterr().out)
    assert smoke_output == {
        "status": "PASS",
        "formal": False,
        "synthetic_reader_logits": True,
        "histories_exercised": 4,
        "rows_exercised": 52,
        "formal_scorer_eligible": False,
    }
