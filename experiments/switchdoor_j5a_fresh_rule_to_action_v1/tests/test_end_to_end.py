from __future__ import annotations

import copy
from pathlib import Path
import shutil

import pytest

from visual_rule_baseline.core import Color, Position, WorldSpec

from j5_rule_to_action.common import (
    ContractError,
    read_json,
    read_jsonl,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from j5_rule_to_action.config import (
    OBSERVED_FRONTEND_BINDING_PREFIX,
    load_config,
    observed_frontend_spec_sha256,
)
from j5_rule_to_action.data import materialize_dataset
from j5_rule_to_action.evidence import validate_observer_bundle
from j5_rule_to_action.freshness import build_prior_registry
from j5_rule_to_action.panel import (
    PANEL_MANIFEST,
    PRIVATE_INDEX,
    PUBLIC_REQUESTS,
    build_panel,
)
from j5_rule_to_action.scoring import score_experiment


PACKAGE = Path(__file__).resolve().parents[1]


def _prior_source(path: Path) -> None:
    spec = WorldSpec(
        walls=frozenset({Position(0, 0)}),
        switches=((Color.RED, Position(1, 1)), (Color.BLUE, Position(1, 2))),
        doors=((Color.RED, Position(2, 1)), (Color.BLUE, Position(2, 2))),
        goal=Position(5, 5),
        agent_start=Position(4, 4),
    )
    write_json(path, {"world_spec": spec.to_dict()})


def _frozen_base(tmp_path: Path) -> Path:
    base = tmp_path / "package"
    (base / "config").mkdir(parents=True)
    shutil.copytree(PACKAGE / "prompts", base / "prompts")
    config = copy.deepcopy(read_json(PACKAGE / "config/experiment.json"))
    config["status"] = "frozen_for_formal_run"
    config["j4c_selection"]["selected_structured_path"] = (
        "structured_observed_support"
    )
    config["j4c_selection"]["source_result_receipt"] = {
        "schema_version": 1,
        "protocol_id": "switchdoor-j4c-evidence-path-comparison-v1",
        "report_sha256": "0" * 64,
        "selection_metric": "root_macro_full_rule_exact",
        "candidate_point_estimates": {
            "structured_observed_support": 227 / 256,
            "structured_predicted_query": 211 / 256,
        },
        "selection_rule": "higher_candidate_point_estimate_else_registered_exact_tie_fallback",
        "selected_structured_path": "structured_observed_support",
    }
    frontend_spec_sha256 = observed_frontend_spec_sha256(config["j4c_selection"])
    assert frontend_spec_sha256 is not None
    config["j4c_selection"]["structured_frontend_binding"] = {
        "schema_version": 1,
        "path_id": "structured_observed_support",
        "binding_id": OBSERVED_FRONTEND_BINDING_PREFIX + frontend_spec_sha256,
        "spec_sha256": frontend_spec_sha256,
        "source_j4c_report_sha256": "0" * 64,
    }
    config["model_run"]["activation_status"] = "frozen_for_formal_run"
    config["data"]["splits"]["development"]["root_count"] = 1
    config["data"]["splits"]["confirmation"]["root_count"] = 1
    write_json(base / "config/experiment.json", config)
    load_config(base)
    return base


def _observer_bundle(label: dict, *, observer_count: int) -> dict:
    support = label["validation"]["support"]
    spec = support["world_spec"]
    switches = spec["switches"]
    doors = spec["doors"]
    states = support["support_states"]
    records = []
    for index in range(observer_count):
        records.append(
            {
                "record_id": f"server_record_{index}",
                "actions": ["interact", "interact"],
                "low_level_warnings": [],
                "scene": {
                    "red_switch_cell": [switches["red"]["row"], switches["red"]["col"]],
                    "blue_switch_cell": [switches["blue"]["row"], switches["blue"]["col"]],
                    "red_door_cell": [doors["red"]["row"], doors["red"]["col"]],
                    "blue_door_cell": [doors["blue"]["row"], doors["blue"]["col"]],
                },
                "trajectory": [
                    {
                        "t": t,
                        "agent_cell": [state["agent"]["row"], state["agent"]["col"]],
                        "doors": dict(state["doors"]),
                    }
                    for t, state in enumerate(states)
                ],
            }
        )
    return {
        "schema_version": 1,
        "source": "test_observer",
        "observer_count": observer_count,
        "observer_records": records,
    }


def _evidence_row(
    label: dict, sample_id: str, *, frontend_binding_id: str
) -> dict:
    bundle = _observer_bundle(label, observer_count=3)
    validate_observer_bundle(bundle, path_id="structured_observed_support")
    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "path_id": "structured_observed_support",
        "frontend_binding_id": frontend_binding_id,
        "source_frame_sha256": [],
        "payload": bundle,
    }


def _write_split_evidence(
    data_dir: Path,
    split: str,
    output: Path,
    *,
    frontend_binding_id: str,
) -> dict[str, dict]:
    labels = unique_by(
        read_jsonl(data_dir / "scorer_only" / f"{split}_labels.jsonl"),
        "sample_id",
        label=f"test {split} labels",
    )
    public_samples = unique_by(
        read_jsonl(data_dir / "public" / f"{split}_samples.jsonl"),
        "sample_id",
        label=f"test {split} public samples",
    )
    rows = []
    for sample_id, label in labels.items():
        row = _evidence_row(
            label, sample_id, frontend_binding_id=frontend_binding_id
        )
        direct = public_samples[sample_id]["paths"]["direct_rgb_public_input"][
            "payload"
        ]
        row["source_frame_sha256"] = [
            frame["png_sha256"]
            for frame in direct["support_history"]["frames"]
        ]
        rows.append(row)
    write_jsonl(output, rows)
    return labels


def test_intermediate_selection_rejects_formal_panel(tmp_path: Path) -> None:
    config = copy.deepcopy(load_config(PACKAGE))
    config["status"] = "selected_observed_awaiting_j4c_report_binding"
    selection = config["j4c_selection"]
    selection["selected_structured_path"] = "structured_observed_support"
    selection["source_result_receipt"] = None
    selection["structured_frontend_binding"] = None
    config["model_run"]["activation_status"] = (
        "pending_j4c_report_and_frontend_binding"
    )
    with pytest.raises(ContractError, match="not fully frozen"):
        from j5_rule_to_action.config import validate_config

        validate_config(config, require_frozen=True)


def test_predicted_schema_remains_supported() -> None:
    label = {
        "validation": {
            "support": {
                "world_spec": {
                    "switches": {
                        "red": {"row": 1, "col": 1},
                        "blue": {"row": 1, "col": 2},
                    },
                    "doors": {
                        "red": {"row": 2, "col": 1},
                        "blue": {"row": 2, "col": 2},
                    },
                },
                "support_states": [
                    {
                        "agent": {"row": 1, "col": 1},
                        "doors": {"red": "closed", "blue": "closed"},
                    },
                    {
                        "agent": {"row": 1, "col": 1},
                        "doors": {"red": "open", "blue": "closed"},
                    },
                    {
                        "agent": {"row": 1, "col": 2},
                        "doors": {"red": "open", "blue": "open"},
                    },
                ],
            }
        }
    }
    bundle = _observer_bundle(label, observer_count=9)
    validated = validate_observer_bundle(
        bundle, path_id="structured_predicted_query"
    )
    assert validated["observer_count"] == 9


@pytest.mark.parametrize(
    ("section", "field", "replacement"),
    (
        ("model_binding", "revision", "different-revision"),
        ("generation_profile", "temperature", 0.2),
    ),
)
def test_inherited_j4c_model_and_generation_reject_drift(
    section: str, field: str, replacement: object
) -> None:
    from j5_rule_to_action.config import validate_config

    config = copy.deepcopy(load_config(PACKAGE))
    config["model_run"][section][field] = replacement
    with pytest.raises(ContractError, match="inherited J4C"):
        validate_config(config)


def test_one_root_gold_end_to_end_scoring(tmp_path: Path) -> None:
    frozen = _frozen_base(tmp_path)
    prior_source = tmp_path / "prior.json"
    prior_registry = frozen / "upstream/prior_root_fingerprints.json"
    _prior_source(prior_source)
    build_prior_registry([prior_source], prior_registry)
    data_dir = tmp_path / "data"
    materialize_dataset(
        data_dir,
        config=load_config(frozen),
        prior_registry_path=prior_registry,
    )
    evidence_path = tmp_path / "evidence.jsonl"
    frozen_config = read_json(frozen / "config/experiment.json")
    frontend_binding_id = frozen_config["j4c_selection"][
        "structured_frontend_binding"
    ]["binding_id"]
    labels = _write_split_evidence(
        data_dir,
        "confirmation",
        evidence_path,
        frontend_binding_id=frontend_binding_id,
    )

    development_evidence = tmp_path / "development_evidence.jsonl"
    _write_split_evidence(
        data_dir,
        "development",
        development_evidence,
        frontend_binding_id=frontend_binding_id,
    )
    development_panel = tmp_path / "development_panel"
    development_result = build_panel(
        development_panel,
        data_dir=data_dir,
        evidence_path=development_evidence,
        base=frozen,
        split="development",
    )
    assert development_result["requests"] == 8
    development_manifest = read_json(development_panel / PANEL_MANIFEST)
    assert development_manifest["data_split"] == "development"
    assert development_manifest["formal_confirmation"] is False

    panel = tmp_path / "panel"
    result = build_panel(
        panel, data_dir=data_dir, evidence_path=evidence_path, base=frozen
    )
    assert result["requests"] == 8

    index = unique_by(
        read_jsonl(panel / PRIVATE_INDEX), "request_id", label="test index"
    )
    direct_sample_ids = sorted(
        row["sample_id"]
        for row in index.values()
        if row["path_id"] == "direct_rgb_rule"
    )
    direct_case = {
        direct_sample_ids[0]: "valid",
        direct_sample_ids[1]: "truncated",
        direct_sample_ids[2]: "empty",
        direct_sample_ids[3]: "json_or_schema_invalid",
    }
    responses = []
    for request in read_jsonl(panel / PUBLIC_REQUESTS):
        private = index[request["request_id"]]
        sample_id = private["sample_id"]
        answer = labels[sample_id]["gold_artifact"]
        from j5_rule_to_action.common import canonical_json

        text = canonical_json(answer)
        raw_text = "private reasoning</think>" + text
        answer_text = text
        truncated = False
        output_tokens = 20
        if private["path_id"] == "direct_rgb_rule":
            case = direct_case[sample_id]
            if case == "truncated":
                truncated = True
                output_tokens = 8192
            elif case == "empty":
                raw_text = ""
                answer_text = ""
                output_tokens = 0
            elif case == "json_or_schema_invalid":
                raw_text = "private reasoning</think>not-json"
                answer_text = "not-json"
                output_tokens = 1
        responses.append(
            {
                "schema_version": 1,
                "request_id": request["request_id"],
                "input_sha256": request["input_sha256"],
                "request_seed": request["request_seed"],
                "raw_text": raw_text,
                "answer_text": answer_text,
                "truncated": truncated,
                "output_tokens": output_tokens,
                "request_seed_applied": True,
                "runtime_error": None,
                "usage": {},
                "backend_metadata": {},
            }
        )
    responses_path = tmp_path / "responses.jsonl"
    write_jsonl(responses_path, responses)
    config = read_json(frozen / "config/experiment.json")
    run_meta_path = tmp_path / "run_meta.json"
    write_json(
        run_meta_path,
        {
            "schema_version": 1,
            "protocol_id": config["protocol_id"],
            "data_split": "confirmation",
            "formal_confirmation": True,
            "backend_id": "test-backend",
            "model_binding": config["model_run"]["model_binding"],
            "generation_profile": config["model_run"]["generation_profile"],
            "request_seed_applied": True,
            "mock": False,
            "runtime_errors": 0,
            "config_sha256": sha256_file(frozen / "config/experiment.json"),
            "panel_manifest_sha256": sha256_file(panel / PANEL_MANIFEST),
            "requests_sha256": sha256_file(panel / PUBLIC_REQUESTS),
            "responses_sha256": sha256_file(responses_path),
            "performance_gate": None,
        },
    )
    report = score_experiment(
        data_dir=data_dir,
        panel_dir=panel,
        evidence_path=evidence_path,
        responses_path=responses_path,
        run_meta_path=run_meta_path,
        output_dir=tmp_path / "report",
        base=frozen,
    )
    assert report["roots"] == 1
    assert (
        report["conditions"]["direct_rgb_rule"][
            "sample_full_rule_gold_optimal_operational_success"
        ]
        == 0.25
    )
    assert (
        report["conditions"]["selected_structured_rule"][
            "sample_full_rule_gold_optimal_operational_success"
        ]
        == 1.0
    )
    assert (
        report["conditions"]["gold_rule_oracle"][
            "sample_full_rule_gold_optimal_operational_success"
        ]
        == 1.0
    )
    assert (
        report["conditions"]["gold_single_factor_flipped"][
            "sample_full_rule_gold_optimal_operational_success"
        ]
        == 0.0
    )
    assert (
        report["conditions"]["constant_rule_c0_baseline"][
            "sample_full_rule_gold_optimal_operational_success"
        ]
        == 0.25
    )
    direct_report = report["conditions"]["direct_rgb_rule"]
    selected_report = report["conditions"]["selected_structured_rule"]
    assert direct_report["parse_rate"] == 0.25
    assert direct_report["truncation_rate"] == 0.25
    assert direct_report["nontruncated_parse_failure_rate"] == 0.5
    assert direct_report["exact_given_parsed"] == 1.0
    assert direct_report["invalid_output_reason_counts"] == {
        "empty": 1,
        "json_or_schema_invalid": 1,
        "truncated": 1,
    }
    assert selected_report["parse_rate"] == 1.0
    assert selected_report["nontruncated_parse_failure_rate"] == 0.0
    assert selected_report["exact_given_parsed"] == 1.0
    assert selected_report["invalid_output_reason_counts"] == {}
    assert report["primary_contrast"]["estimate"] == 0.75
