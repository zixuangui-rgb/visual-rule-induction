from __future__ import annotations

import copy
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from j4a_evidence.common import (
    ContractError,
    canonical_json,
    read_json,
    read_jsonl,
    sha256_file,
    unique_by,
    write_json,
    write_jsonl,
)
from j4a_evidence.config import load_config
from j4a_evidence.data import (
    PUBLIC_RELATIVE,
    audit_dataset,
    h2_only,
    validate_observer_bundle,
)
from j4a_evidence.dsl import artifact_for_rule, parse_rule, rule_for_artifact
from j4a_evidence.executor import apply_interact
from j4a_evidence.inference import (
    ANSWER_EXTRACTION_ID,
    REQUEST_CONTEXT_MANAGEMENT_ID,
    SEMANTIC_POSTPROCESSING_ID,
    _validate_runtime,
    response_meta_path,
    run_reference_hf,
)
from j4a_evidence.requests import audit_requests, build_requests, expected_requests
from j4a_evidence.scoring import score


ROOT = Path(__file__).resolve().parents[1]


def test_config_and_bundled_dataset_contract() -> None:
    config = load_config(ROOT)
    audit = audit_dataset(ROOT)
    assert config["model"]["model_id"] == "Qwen/Qwen3.5-9B"
    assert config["model"]["adapter"] is None
    assert config["model"]["new_training"] is False
    assert config["evaluation"]["performance_gate"] is None
    assert audit["roots"] == config["data"]["root_count"]
    assert audit["tasks"] == config["data"]["task_count"]
    assert audit["class_counts"] == {"C0": 64, "C1": 64, "C2": 64, "C3": 64}
    assert audit["deterministic_reference"]["oracle_query_exact"] == 1.0


def test_h2_only_changes_only_registered_early_fields() -> None:
    task = read_jsonl(ROOT / PUBLIC_RELATIVE)[0]
    original = task["evidence"]["predicted_query"]
    untouched = copy.deepcopy(original)
    derived = h2_only(original)
    assert original == untouched
    assert derived["source"] == "h2_only"
    assert len(derived["observer_records"]) == len(original["observer_records"])
    for before, after in zip(
        original["observer_records"], derived["observer_records"], strict=True
    ):
        assert after["record_id"] == before["record_id"]
        assert after["actions"] == before["actions"]
        assert after["low_level_warnings"] == before["low_level_warnings"]
        assert after["scene"] == before["scene"]
        assert after["trajectory"][2] == before["trajectory"][2]
        for step in (0, 1):
            assert after["trajectory"][step]["t"] == step
            assert after["trajectory"][step]["agent_cell"] is None
            assert after["trajectory"][step]["doors"] == {
                "red": None,
                "blue": None,
            }


def test_dsl_and_executor_are_strict() -> None:
    artifact = parse_rule('{"switch_mapping":"cross_color","door_response":"toggle"}')
    assert rule_for_artifact(artifact) == "C3"
    with pytest.raises(ContractError):
        parse_rule(
            'Reasoning complete. {"switch_mapping":"cross_color",'
            '"door_response":"toggle"}'
        )
    with pytest.raises(ContractError):
        parse_rule(
            '{"switch_mapping":"cross_color","door_response":"toggle","confidence":1}'
        )
    query = {
        "agent_cell": [1, 1],
        "red_switch_cell": [1, 1],
        "blue_switch_cell": [5, 5],
        "doors": {"red": "open", "blue": "open"},
        "action": "interact",
    }
    assert apply_interact(query, artifact) == {"red": "open", "blue": "closed"}


def test_request_panels_are_exact_and_hide_metadata(tmp_path: Path) -> None:
    output = tmp_path / "requests"
    result = build_requests(output, base=ROOT)
    config = load_config(ROOT)
    assert result["profiles"] == {
        "thinking_on": config["request_counts"]["thinking_on"],
        "thinking_off": config["request_counts"]["thinking_off"],
    }
    assert result["total"] == config["request_counts"]["total"]
    assert audit_requests(output, base=ROOT)["total"] == result["total"]
    panels = expected_requests(ROOT)
    for rows in panels.values():
        for row in rows:
            visible = canonical_json(row["messages"])
            assert row["condition"] not in visible
            assert row["sample_id"] not in visible
            assert row["root_id"] not in visible
            assert "anonymous_low_level_readings" in visible
    on_by_sample: dict[str, set[int]] = {}
    for row in panels["thinking_on"]:
        on_by_sample.setdefault(row["sample_id"], set()).add(row["request_seed"])
    assert all(len(seeds) == 1 for seeds in on_by_sample.values())


def test_runtime_binding_allows_environment_but_not_identity_overrides() -> None:
    config = load_config(ROOT)
    runtime = read_json(ROOT / "config/runtime.example.json")
    _validate_runtime(runtime, config)
    for key, value in (
        ("state_dict", {}),
        ("key_mapping", {}),
        ("generation_config", {}),
        ("eos_token_id", 42),
    ):
        changed = copy.deepcopy(runtime)
        changed["model_load_kwargs"][key] = value
        with pytest.raises(ContractError):
            _validate_runtime(changed, config)
    changed = copy.deepcopy(runtime)
    changed["precision"] = "float16"
    with pytest.raises(ContractError):
        _validate_runtime(changed, config)
    changed = copy.deepcopy(runtime)
    changed["processor_load_kwargs"]["eos_token"] = "}"
    with pytest.raises(ContractError):
        _validate_runtime(changed, config)


def test_warning_vocabulary_cannot_hide_answer_text() -> None:
    task = read_jsonl(ROOT / PUBLIC_RELATIVE)[0]
    bundle = copy.deepcopy(task["evidence"]["predicted_query"])
    bundle["observer_records"][0]["low_level_warnings"].append("gold_rule_C3")
    with pytest.raises(ContractError):
        validate_observer_bundle(bundle)


def _write_perfect_responses(request_dir: Path, response_dir: Path) -> None:
    config = load_config(ROOT)
    labels = unique_by(read_jsonl(ROOT / "data/scorer_only/labels.jsonl"), "sample_id")
    for profile in ("thinking_on", "thinking_off"):
        request_path = request_dir / f"{profile}.jsonl"
        response_path = response_dir / f"{profile}.jsonl"
        requests = read_jsonl(request_path)
        responses = []
        for request in requests:
            artifact = artifact_for_rule(labels[request["sample_id"]]["gold_rule_id"])
            answer = canonical_json(artifact)
            responses.append(
                {
                    "schema_version": 1,
                    "request_id": request["request_id"],
                    "sample_id": request["sample_id"],
                    "root_id": request["root_id"],
                    "profile": request["profile"],
                    "condition": request["condition"],
                    "messages_sha256": request["messages_sha256"],
                    "request_seed": request["request_seed"],
                    "raw_text": answer,
                    "answer_text": answer,
                    "runtime_error": None,
                    "truncated": False,
                }
            )
        write_jsonl(response_path, responses)
        write_json(
            response_meta_path(response_path),
            {
                "schema_version": 1,
                "protocol_id": config["protocol_id"],
                "backend_id": "test_fake_backend",
                "model_id": config["model"]["model_id"],
                "model_revision": config["model"]["revision"],
                "adapter_path": None,
                "new_training": False,
                "precision": config["model"]["precision"],
                "quantization": config["model"]["quantization"],
                "profile": profile,
                "generation_profile": config["generation_profiles"][profile],
                "config_sha256": sha256_file(ROOT / "config/experiment.json"),
                "requests_sha256": sha256_file(request_path),
                "responses_sha256": sha256_file(response_path),
                "rows": len(responses),
                "runtime_errors": 0,
                "answer_extraction": ANSWER_EXTRACTION_ID,
                "semantic_postprocessing": SEMANTIC_POSTPROCESSING_ID,
                "request_context_management": REQUEST_CONTEXT_MANAGEMENT_ID,
                "runtime": {
                    "model_id": config["model"]["model_id"],
                    "revision": config["model"]["revision"],
                    "adapter_path": None,
                    "precision": config["model"]["precision"],
                    "quantization": config["model"]["quantization"],
                    "backend_id": "test_fake_backend",
                    "answer_extraction": ANSWER_EXTRACTION_ID,
                    "semantic_postprocessing": SEMANTIC_POSTPROCESSING_ID,
                    "request_context_management": REQUEST_CONTEXT_MANAGEMENT_ID,
                    "test_only": True,
                },
            },
        )


def test_fake_backend_end_to_end_score(tmp_path: Path) -> None:
    request_dir = tmp_path / "requests"
    response_dir = tmp_path / "responses"
    result_dir = tmp_path / "results"
    build_requests(request_dir, base=ROOT)
    _write_perfect_responses(request_dir, response_dir)
    report = score(request_dir, response_dir, result_dir, base=ROOT)
    assert report["primary"]["root_macro_full_rule_exact"] == 1.0
    assert report["primary"]["behavioral_all8_exact"] == 1.0
    assert report["performance_gate"] is None
    assert (result_dir / "report.json").is_file()
    assert (result_dir / "report.zh.md").is_file()
    assert len(read_jsonl(result_dir / "records.jsonl")) == 1024
    assert (
        read_json(result_dir / "report.json")["primary"]["root_macro_full_rule_exact"]
        == 1.0
    )


def _rewrite_response_panel(
    response_path: Path,
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    rows = read_jsonl(response_path)
    mutate(rows[0])
    write_jsonl(response_path, rows)
    meta_path = response_meta_path(response_path)
    meta = read_json(meta_path)
    meta["responses_sha256"] = sha256_file(response_path)
    meta["runtime_errors"] = sum(row["runtime_error"] is not None for row in rows)
    write_json(meta_path, meta)


def test_scorer_rejects_raw_answer_mismatch(tmp_path: Path) -> None:
    request_dir = tmp_path / "requests"
    response_dir = tmp_path / "responses"
    build_requests(request_dir, base=ROOT)
    _write_perfect_responses(request_dir, response_dir)
    path = response_dir / "thinking_on.jsonl"
    _rewrite_response_panel(path, lambda row: row.update(answer_text="{}"))
    with pytest.raises(ContractError, match="answer_text"):
        score(request_dir, response_dir, tmp_path / "results", base=ROOT)


def test_scorer_requires_infrastructure_completion(tmp_path: Path) -> None:
    request_dir = tmp_path / "requests"
    response_dir = tmp_path / "responses"
    build_requests(request_dir, base=ROOT)
    _write_perfect_responses(request_dir, response_dir)
    path = response_dir / "thinking_on.jsonl"

    def mark_runtime_error(row: dict[str, Any]) -> None:
        row["runtime_error"] = "simulated OOM"
        row["raw_text"] = ""
        row["answer_text"] = ""

    _rewrite_response_panel(path, mark_runtime_error)
    with pytest.raises(ContractError, match="infrastructure runtime errors"):
        score(request_dir, response_dir, tmp_path / "results", base=ROOT)


def test_scorer_rejects_inconsistent_recorded_runtime(tmp_path: Path) -> None:
    request_dir = tmp_path / "requests"
    response_dir = tmp_path / "responses"
    build_requests(request_dir, base=ROOT)
    _write_perfect_responses(request_dir, response_dir)
    meta_path = response_meta_path(response_dir / "thinking_on.jsonl")
    meta = read_json(meta_path)
    meta["runtime"]["model_id"] = "wrong/model"
    write_json(meta_path, meta)
    with pytest.raises(ContractError, match="bound bare Qwen3.5-9B"):
        score(request_dir, response_dir, tmp_path / "results", base=ROOT)


def test_scorer_rejects_recorded_generation_override(tmp_path: Path) -> None:
    request_dir = tmp_path / "requests"
    response_dir = tmp_path / "responses"
    build_requests(request_dir, base=ROOT)
    _write_perfect_responses(request_dir, response_dir)
    meta_path = response_meta_path(response_dir / "thinking_on.jsonl")
    meta = read_json(meta_path)
    meta["runtime"]["model_load_kwargs"] = {"generation_config": {}}
    write_json(meta_path, meta)
    with pytest.raises(ContractError, match="load kwargs"):
        score(request_dir, response_dir, tmp_path / "results", base=ROOT)


def test_reference_runner_contract_with_fake_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request_dir = tmp_path / "requests"
    response_path = tmp_path / "responses/thinking_on.jsonl"
    runtime_path = tmp_path / "runtime.json"
    build_requests(request_dir, base=ROOT)
    write_json(runtime_path, read_json(ROOT / "config/runtime.example.json"))

    class FakeInput:
        shape = (1, 7)

    class FakeSuffix:
        shape = (5,)

    class FakeGenerated:
        def __getitem__(self, key: object) -> FakeSuffix:
            return FakeSuffix()

    class FakeBatch(dict[str, Any]):
        def to(self, _device: object) -> "FakeBatch":
            return self

    class FakeProcessor:
        def apply_chat_template(self, *_args: object, **_kwargs: object) -> FakeBatch:
            return FakeBatch(input_ids=FakeInput())

        def decode(self, *_args: object, **_kwargs: object) -> str:
            return (
                "brief reasoning</think>"
                '{"switch_mapping":"same_color","door_response":"open_only"}'
            )

    class FakeModel:
        device = SimpleNamespace(type="cpu")

        def generate(self, **_kwargs: object) -> FakeGenerated:
            return FakeGenerated()

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    fake_torch = SimpleNamespace(
        manual_seed=lambda _seed: None,
        cuda=FakeCuda(),
        inference_mode=nullcontext,
    )
    import j4a_evidence.inference as inference

    monkeypatch.setattr(
        inference,
        "_load_reference",
        lambda *_args: (
            fake_torch,
            FakeModel(),
            FakeProcessor(),
            load_config(ROOT)["model"]["revision"],
        ),
    )
    monkeypatch.setattr(inference, "_presence_penalty_list", lambda **_kwargs: [])
    result = run_reference_hf(
        request_dir / "thinking_on.jsonl",
        response_path,
        runtime_path,
        base=ROOT,
    )
    assert result["responses"] == 896
    responses = read_jsonl(response_path)
    assert len(responses) == 896
    assert responses[0]["answer_text"].startswith('{"switch_mapping"')
    meta = read_json(response_meta_path(response_path))
    assert meta["precision"] == "bfloat16"
    assert meta["quantization"] == "none"
