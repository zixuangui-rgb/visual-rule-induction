from __future__ import annotations

import copy
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest
from switchdoor_ab.reader import GroundTruthScriptedReader

import switchdoor_stage5.runtime as runtime_module
from switchdoor_stage5.config import load_config, scientific_config_sha256
from switchdoor_stage5.contracts import (
    ContractError,
    InfrastructureError,
    canonical_json_bytes,
    read_json,
    read_jsonl,
    write_new_json,
    write_new_jsonl,
)
from switchdoor_stage5.execution_audit import (
    execution_is_scientifically_valid,
    validate_execution_audit,
)
from switchdoor_stage5.experiment import run_bridge_acquisitions
from switchdoor_stage5.history import BRIDGE_TEMPLATE, build_diagnostic_history
from switchdoor_stage5.reader_execution import (
    AttestedReader,
    build_reader_execution_receipt,
    registered_reader_query_id,
    validate_reader_execution_receipt,
)
from switchdoor_stage5.runtime import (
    FrozenPngEncoder,
    _consensus_token_count,
    _resolve_device,
    _stage4b_quantized_latent,
    _validate_vjepa_source_tree,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _reader_source() -> dict:
    return {
        "base_model_identity": "Qwen/Qwen3.5-9B@" + _sha("base")[:40],
        "reader_prompt_sha256": _sha("prompt"),
        "adapters": {seed: {"tree_sha256": _sha(f"adapter-{seed}")} for seed in range(3)},
    }


def test_all_json_artifact_loaders_reject_duplicate_object_keys(tmp_path: Path) -> None:
    document = tmp_path / "duplicate.json"
    document.write_text('{"key":1,"key":2}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate JSON key"):
        read_json(document)
    with pytest.raises(ContractError, match="duplicate JSON key"):
        runtime_module.load_runtime(document)

    rows = tmp_path / "duplicate.jsonl"
    rows.write_text('{"key":1,"key":2}\n', encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate JSON key"):
        read_jsonl(rows)


def test_artifact_writer_atomically_creates_once_without_temp_residue(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "artifact.json"
    write_new_json(destination, {"value": 1})
    assert destination.read_bytes() == b'{"value":1}\n'
    assert not tuple(destination.parent.glob(f".{destination.name}.*.tmp"))
    with pytest.raises(ContractError, match="refusing to overwrite"):
        write_new_json(destination, {"value": 2})


def _protocol_c_confirmation_fixture() -> tuple[dict, dict, dict, str, str]:
    binding_id = _sha("protocol-c-binding")
    run_id = "protocol-c-run-001"
    freeze_sha256 = _sha("protocol-c-freeze")
    score_sha256 = _sha("protocol-c-score")
    root_manifest_sha256 = _sha("protocol-c-roots")
    acquisitions_sha256 = _sha("protocol-c-acquisitions")
    trajectories_sha256 = _sha("protocol-c-trajectories")
    freeze = {
        "c_binding_id": binding_id,
        "bindings": {"root_manifest_sha256": root_manifest_sha256},
    }
    score = {
        "c_binding_id": binding_id,
        "confirmation_run_id": run_id,
        "acquisitions_sha256": acquisitions_sha256,
        "trajectories_sha256": trajectories_sha256,
    }
    receipt = {
        "schema": runtime_module.CONFIRMATION_SCHEMA,
        "status": "PROTOCOL_C_CONFIRMATION_COMPLETE",
        "c_binding_id": binding_id,
        "confirmation_run_id": run_id,
        "freeze_sha256": freeze_sha256,
        "root_manifest_sha256": root_manifest_sha256,
        "consumption_sha256": _sha("protocol-c-consumption"),
        "execution_receipt_sha256": _sha("protocol-c-execution"),
        "phase_journal_tree_sha256": _sha("protocol-c-phases"),
        "acquisition_receipts": 384,
        "trajectory_rows": 768,
        "l2_l3_level_rows": 1536,
        "acquisitions_sha256": acquisitions_sha256,
        "trajectories_sha256": trajectories_sha256,
        "score_sha256": score_sha256,
        "scientific_config_sha256": runtime_module.protocol_c_config_sha256(),
        "scientific_implementation_sha256": runtime_module.protocol_c_implementation_sha256(),
        "incidents_recorded": 0,
        "incidents_tree_sha256": None,
        "completed_at_utc": "2026-08-29T00:00:00+00:00",
    }
    assert set(receipt) == set(runtime_module.CONFIRMATION_RECEIPT_FIELDS)
    return receipt, freeze, score, freeze_sha256, score_sha256


def test_protocol_c_qualified_score_requires_completed_confirmation_receipt() -> None:
    receipt, freeze, score, freeze_sha256, score_sha256 = _protocol_c_confirmation_fixture()
    runtime_module._validate_protocol_c_confirmation(
        receipt,
        freeze=freeze,
        score=score,
        freeze_sha256=freeze_sha256,
        score_sha256=score_sha256,
    )

    changed = copy.deepcopy(receipt)
    changed["score_sha256"] = _sha("handwritten-positive-score")
    with pytest.raises(ContractError, match="does not bind"):
        runtime_module._validate_protocol_c_confirmation(
            changed,
            freeze=freeze,
            score=score,
            freeze_sha256=freeze_sha256,
            score_sha256=score_sha256,
        )

    extra = copy.deepcopy(receipt)
    extra["operator_note"] = "unregistered"
    with pytest.raises(ContractError, match="does not bind"):
        runtime_module._validate_protocol_c_confirmation(
            extra,
            freeze=freeze,
            score=score,
            freeze_sha256=freeze_sha256,
            score_sha256=score_sha256,
        )


def _load_receipt(seed: int, source: dict) -> dict:
    return {
        "base_model_identity": source["base_model_identity"],
        "base_model_verified_identity": source["base_model_identity"],
        "reader_adapter_tree_sha256": source["adapters"][seed]["tree_sha256"],
        "reader_prompt_sha256": source["reader_prompt_sha256"],
        "training_mode": False,
        "requires_grad_parameter_count": 0,
        "optimizer_steps": 0,
        "device": "cuda:0",
        "parameter_dtypes": ["torch.bfloat16"],
    }


class _LoadedScriptedReader:
    def __init__(self, receipt: dict, *, reload_each_call: bool = False) -> None:
        self.load_receipts: list[dict] = []
        self._receipt = receipt
        self._reload_each_call = reload_each_call
        self._delegate = GroundTruthScriptedReader()
        self.generate_count = 0
        reader_config = load_config()["reader"]
        self.generation_contract = {
            "max_new_tokens": reader_config["max_new_tokens"],
            "hard_timeout_seconds": float(reader_config["wall_clock_timeout_seconds"]),
            "temperature": 0,
            "do_sample": False,
            "semantic_retries": 0,
        }

    def generate_with_claim(self, events: list, before_send: object) -> str:
        if self._reload_each_call or not self.load_receipts:
            self.load_receipts.append(self._receipt)
        assert callable(before_send)
        before_send()
        self.generate_count += 1
        return self._delegate.generate(events)

    def close(self) -> None:
        return None


class _IgnoredClaimReader(_LoadedScriptedReader):
    def generate_with_claim(self, events: list, _before_send: object) -> str:
        self.load_receipts.append(self._receipt)
        self.generate_count += 1
        return self._delegate.generate(events)


class _RepeatedClaimReader(_LoadedScriptedReader):
    def generate_with_claim(self, events: list, before_send: object) -> str:
        self.load_receipts.append(self._receipt)
        assert callable(before_send)
        before_send()
        before_send()
        self.generate_count += 1
        return self._delegate.generate(events)


def _bridge_rows_and_readers(
    source: dict, query_journal: Path
) -> tuple[list[dict], dict[int, AttestedReader]]:
    readers = {
        seed: AttestedReader(
            _LoadedScriptedReader(_load_receipt(seed, source)),
            reader_seed=seed,
            panel="bridge",
            query_journal=query_journal,
        )
        for seed in range(3)
    }
    rows = run_bridge_acquisitions(
        readers=readers,
        token_counter=lambda _events: 1,
    )
    return rows, readers


def test_reader_execution_receipt_binds_bytes_and_frozen_loads(tmp_path: Path) -> None:
    source = _reader_source()
    journal = tmp_path / "query-journal"
    rows, readers = _bridge_rows_and_readers(source, journal)
    rows = list(reversed(rows))
    receipt = build_reader_execution_receipt(panel="bridge", rows=rows, readers=readers)
    acquisitions_path = tmp_path / "bridge.jsonl"
    receipt_path = tmp_path / "reader-execution.json"
    write_new_jsonl(acquisitions_path, rows)
    write_new_json(receipt_path, receipt)

    digest = validate_reader_execution_receipt(
        receipt_path,
        panel="bridge",
        acquisitions_path=acquisitions_path,
        reader_source=source,
        journal_root=journal,
    )
    assert len(digest) == 64

    with pytest.raises(InfrastructureError, match="cannot read JSON artifact"):
        validate_reader_execution_receipt(
            receipt_path,
            panel="bridge",
            acquisitions_path=acquisitions_path,
            reader_source=source,
            journal_root=tmp_path / "missing-query-journal",
        )

    acquisitions_path.write_bytes(acquisitions_path.read_bytes() + b"\n")
    with pytest.raises(ContractError, match="does not bind"):
        validate_reader_execution_receipt(
            receipt_path,
            panel="bridge",
            acquisitions_path=acquisitions_path,
            reader_source=source,
            journal_root=journal,
        )


def test_reader_execution_receipt_rejects_train_mode(tmp_path: Path) -> None:
    source = _reader_source()
    journal = tmp_path / "query-journal"
    rows, readers = _bridge_rows_and_readers(source, journal)
    receipt = build_reader_execution_receipt(panel="bridge", rows=rows, readers=readers)
    receipt["unique_worker_load_receipts_by_seed"]["1"][0]["training_mode"] = True
    acquisitions_path = tmp_path / "bridge.jsonl"
    receipt_path = tmp_path / "reader-execution.json"
    write_new_jsonl(acquisitions_path, rows)
    write_new_json(receipt_path, receipt)

    with pytest.raises(ContractError, match="not the frozen seed model"):
        validate_reader_execution_receipt(
            receipt_path,
            panel="bridge",
            acquisitions_path=acquisitions_path,
            reader_source=source,
            journal_root=journal,
        )


def test_reader_execution_receipt_cannot_be_built_from_load_only(tmp_path: Path) -> None:
    source = _reader_source()
    rows, readers = _bridge_rows_and_readers(source, tmp_path / "query-journal")
    readers[0].call_attestations.clear()
    with pytest.raises(ContractError, match="attest every registered call"):
        build_reader_execution_receipt(panel="bridge", rows=rows, readers=readers)


def test_reader_query_journal_reuses_finalized_bytes_without_resampling(tmp_path: Path) -> None:
    source = _reader_source()
    journal = tmp_path / "query-journal"
    first_rows, _first_readers = _bridge_rows_and_readers(source, journal)
    second_rows, second_readers = _bridge_rows_and_readers(source, journal)
    assert second_rows == first_rows
    assert all(reader._reader.generate_count == 0 for reader in second_readers.values())
    build_reader_execution_receipt(
        panel="bridge",
        rows=second_rows,
        readers=second_readers,
    )


def test_reader_journal_recovery_is_keyed_not_load_order_dependent(tmp_path: Path) -> None:
    source = _reader_source()
    journal = tmp_path / "query-journal"
    first_readers = {
        seed: AttestedReader(
            _LoadedScriptedReader(
                _load_receipt(seed, source),
                reload_each_call=True,
            ),
            reader_seed=seed,
            panel="bridge",
            query_journal=journal,
        )
        for seed in range(3)
    }
    rows = run_bridge_acquisitions(
        readers=first_readers,
        token_counter=lambda _events: 1,
    )
    assert {
        item["worker_load_count_after_query"] for item in first_readers[0].call_attestations
    } == {1, 2}

    recovered: dict[int, AttestedReader] = {}
    for seed in range(3):
        reader = AttestedReader(
            _LoadedScriptedReader(_load_receipt(seed, source)),
            reader_seed=seed,
            panel="bridge",
            query_journal=journal,
        )
        for mapping in ("cross_color", "same_color"):
            row = next(
                value
                for value in rows
                if value["reader_seed"] == seed and value["mapping"] == mapping
            )
            events = build_diagnostic_history(BRIDGE_TEMPLATE, mapping).post_events
            reader.generate_attested(
                events,
                query_point="bridge_post",
                query_id=registered_reader_query_id(
                    panel="bridge",
                    root_id=row["root_id"],
                    mapping=mapping,
                    reader_seed=seed,
                    query_point="bridge_post",
                ),
            )
        assert [item["worker_load_count_after_query"] for item in reader.call_attestations] == [
            2,
            1,
        ]
        recovered[seed] = reader

    receipt = build_reader_execution_receipt(
        panel="bridge",
        rows=list(reversed(rows)),
        readers=recovered,
    )
    acquisitions_path = tmp_path / "bridge.jsonl"
    receipt_path = tmp_path / "reader-execution.json"
    write_new_jsonl(acquisitions_path, list(reversed(rows)))
    write_new_json(receipt_path, receipt)
    validate_reader_execution_receipt(
        receipt_path,
        panel="bridge",
        acquisitions_path=acquisitions_path,
        reader_source=source,
        journal_root=journal,
    )


def test_reader_query_journal_never_resamples_an_unresolved_claim(tmp_path: Path) -> None:
    source = _reader_source()
    journal = tmp_path / "query-journal"
    rows, _readers = _bridge_rows_and_readers(source, journal)
    query_id = registered_reader_query_id(
        panel="bridge",
        root_id=rows[0]["root_id"],
        mapping="same_color",
        reader_seed=0,
        query_point="bridge_post",
    )
    final = journal / "bridge" / "seed-0" / f"{query_id}.final.json"
    final.unlink()
    reader = AttestedReader(
        _LoadedScriptedReader(_load_receipt(0, source)),
        reader_seed=0,
        panel="bridge",
        query_journal=journal,
    )
    events = build_diagnostic_history(BRIDGE_TEMPLATE, "same_color").post_events
    with pytest.raises(InfrastructureError, match="resampling is forbidden"):
        reader.generate_attested(
            events,
            query_point="bridge_post",
            query_id=query_id,
        )


def test_reader_backend_with_sampling_is_rejected_before_any_query(tmp_path: Path) -> None:
    source = _reader_source()
    backend = _LoadedScriptedReader(_load_receipt(0, source))
    backend.generation_contract["do_sample"] = True
    with pytest.raises(ContractError, match="generation contract"):
        AttestedReader(
            backend,
            reader_seed=0,
            panel="bridge",
            query_journal=tmp_path / "query-journal",
        )
    assert backend.generate_count == 0


@pytest.mark.parametrize("backend_type", [_IgnoredClaimReader, _RepeatedClaimReader])
def test_reader_backend_must_persist_exactly_one_pre_send_claim(
    tmp_path: Path, backend_type: type[_LoadedScriptedReader]
) -> None:
    source = _reader_source()
    journal = tmp_path / "query-journal"
    reader = AttestedReader(
        backend_type(_load_receipt(0, source)),
        reader_seed=0,
        panel="bridge",
        query_journal=journal,
    )
    events = build_diagnostic_history(BRIDGE_TEMPLATE, "same_color").post_events
    query_id = _sha(backend_type.__name__)
    with pytest.raises(ContractError, match="claim"):
        reader.generate_attested(
            events,
            query_point="bridge_post",
            query_id=query_id,
        )
    claim = journal / "bridge" / "seed-0" / f"{query_id}.claim.json"
    final = journal / "bridge" / "seed-0" / f"{query_id}.final.json"
    assert claim.is_file()
    assert not final.exists()
    with pytest.raises(InfrastructureError, match="resampling is forbidden"):
        reader.generate_attested(
            events,
            query_point="bridge_post",
            query_id=query_id,
        )


def test_execution_audit_allows_resolved_infrastructure_only(tmp_path: Path) -> None:
    value = {
        "schema": "switchdoor-stage5-execution-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_deviation_count": 0,
        "resolved_infrastructure_incident_count": 2,
        "unresolved_infrastructure_incident_count": 0,
    }
    path = tmp_path / "execution-audit.json"
    write_new_json(path, value)
    counts, digest = validate_execution_audit(path)
    assert execution_is_scientifically_valid(counts) is True
    assert counts["resolved_infrastructure_incident_count"] == 2
    assert len(digest) == 64

    invalid = copy.deepcopy(value)
    invalid["scientific_deviation_count"] = 1
    invalid_path = tmp_path / "invalid-execution-audit.json"
    invalid_path.write_bytes(canonical_json_bytes(invalid) + b"\n")
    invalid_counts, _ = validate_execution_audit(invalid_path)
    assert execution_is_scientifically_valid(invalid_counts) is False


def test_stage4b_interface_round_trips_through_float16() -> None:
    original = np.full((1, 49, 768), 1.0003, dtype=np.float32)
    actual = _stage4b_quantized_latent(original).numpy()
    expected = original.astype(np.float16).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32
    assert not np.array_equal(actual, original)


def test_encoder_factory_failure_cleans_temporary_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "vjepa-source"
    source.mkdir()
    checkpoint = tmp_path / "vjepa.pt"
    checkpoint.write_bytes(b"checkpoint")
    temporary = tmp_path / "encoder-temp"

    def fake_mkdtemp(**_kwargs: object) -> str:
        temporary.mkdir()
        return str(temporary)

    monkeypatch.setattr(runtime_module.tempfile, "mkdtemp", fake_mkdtemp)
    monkeypatch.setattr(runtime_module, "file_sha256", lambda _path: _sha("vjepa-checkpoint"))
    monkeypatch.setattr(
        runtime_module,
        "load_stage4_config",
        lambda: {
            "encoder": {
                "checkpoint_sha256": _sha("vjepa-checkpoint"),
                "source_commit": "commit",
                "source_model_tree_must_match_commit": False,
            }
        },
    )
    monkeypatch.setattr(runtime_module, "_validate_vjepa_source_tree", lambda *_a, **_k: None)

    def fail_factory(**_kwargs: object) -> object:
        raise InfrastructureError("factory failed")

    monkeypatch.setattr(runtime_module, "create_vjepa_encoder", fail_factory)
    with pytest.raises(InfrastructureError, match="factory failed"):
        FrozenPngEncoder(
            {
                "device": "cpu",
                "stage4b": {
                    "vjepa_source_root": str(source),
                    "vjepa_checkpoint_path": str(checkpoint),
                },
            }
        )
    assert not temporary.exists()


class _Tokenizer:
    def __init__(self, token_ids: list[int]) -> None:
        self.token_ids = token_ids

    def __call__(self, *_args: object, **_kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": list(self.token_ids)}


def test_token_budget_uses_consensus_of_all_actual_adapter_tokenizers() -> None:
    events = build_diagnostic_history(BRIDGE_TEMPLATE, "same_color").post_events
    assert _consensus_token_count([_Tokenizer([1, 2, 3])] * 3, events) == 3
    with pytest.raises(ContractError, match="disagree"):
        _consensus_token_count(
            [_Tokenizer([1, 2, 3]), _Tokenizer([1, 4, 3]), _Tokenizer([1, 2, 3])],
            events,
        )


def test_auto_and_null_device_resolve_once_for_all_runtime_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime_module.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runtime_module.torch.backends.mps, "is_available", lambda: False)
    assert _resolve_device({"device": "auto"}) == "cpu"
    assert _resolve_device({"device": None}) == "cpu"
    assert _resolve_device({"device": "cuda:7"}) == "cuda:7"
    with pytest.raises(ContractError, match="runtime.device"):
        _resolve_device({"device": ["cuda:0"]})


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_vjepa_source_check_scopes_cleanliness_to_model_tree(tmp_path: Path) -> None:
    source = tmp_path / "vjepa"
    model_dir = source / "app" / "vjepa_2_1" / "models"
    model_dir.mkdir(parents=True)
    (model_dir / "encoder.py").write_text("MODEL = 1\n", encoding="utf-8")
    (source / "README.md").write_text("source\n", encoding="utf-8")
    _git(source, "init", "-q")
    _git(source, "-c", "user.name=Stage5", "-c", "user.email=stage5@example.invalid", "add", ".")
    _git(
        source,
        "-c",
        "user.name=Stage5",
        "-c",
        "user.email=stage5@example.invalid",
        "commit",
        "-qm",
        "fixture",
    )
    commit = _git(source, "rev-parse", "HEAD")

    (source / "README.md").write_text("unrelated runtime note\n", encoding="utf-8")
    _validate_vjepa_source_tree(
        source,
        expected_commit=commit,
        require_tracked_tree_match=True,
    )

    (model_dir / "encoder.py").write_text("MODEL = 2\n", encoding="utf-8")
    with pytest.raises(ContractError, match="model source tree"):
        _validate_vjepa_source_tree(
            source,
            expected_commit=commit,
            require_tracked_tree_match=True,
        )
