from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from switchdoor_j6_method_core import (
    BroadAlignmentRecord,
    BroadAlignmentSource,
    ContractError,
    EligibleMutation,
    SemanticAtom,
    audit_alignment_sources_against_data,
    derive_alignment_sources_from_j62,
    generate_broad_alignment_records,
    load_alignment_sources,
    observable_candidate_annotations,
    sanitize_alignment_records,
    validate_suite_config,
)
from switchdoor_j6_method_core.alignment import AlignmentTarget, _render_target
from switchdoor_j6_method_core.io import (
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)


def make_record(
    record_id: str, root_id: str, family: str = "atomic"
) -> BroadAlignmentRecord:
    atom = SemanticAtom(
        fact_path="frame[5].red_door",
        field="red_door",
        value="closed",
        allowed_values=("closed", "open"),
        evidence_frame_indices=(0,),
    )
    mutation = EligibleMutation(
        fact_path=atom.fact_path,
        field=atom.field,
        original_value="closed",
        alternative_value="open",
    )
    return BroadAlignmentRecord(
        record_id=record_id,
        family=family,
        root_id=root_id,
        rule_id="C0",
        split="train",
        frame_ids=(f"{record_id}-private-frame-hash",),
        actions=(),
        question="Report the red door state.",
        target_text="The red door is closed.",
        candidate_texts=("The red door is closed.", "The red door is open."),
        verbalization_template="atomic.red_door.v1",
        semantic_atoms=(atom,),
        witnessed_fact_paths=(atom.fact_path,),
        eligible_mutations=(mutation,),
        evidence_frame_indices=(0,),
        source_history_indices=(5,),
    )


def test_suite_config_is_single_frozen_contract(suite_config: dict) -> None:
    validate_suite_config(suite_config)
    assert suite_config["training"]["alignment_global_effective_batch"] == 72
    mutated = {**suite_config, "performance_gate": 0.8}
    with pytest.raises(ContractError):
        validate_suite_config(mutated)
    wrong_start = deepcopy(suite_config)
    wrong_start["language_model"]["start_from_original_pretrained_checkpoint"] = False
    with pytest.raises(ContractError, match="language-model"):
        validate_suite_config(wrong_start)


def test_alignment_payload_keeps_host_ids_and_labels_out_of_model_input() -> None:
    record = make_record("r0", "root-secret")
    payload = record.model_input_payload()
    assert payload == {
        "frame_indices": (0,),
        "incoming_actions": ("START",),
        "question": "Report the red door state.",
    }
    serialized = repr(payload)
    assert "private-frame-hash" not in serialized
    assert "closed" not in serialized
    assert record.latent_lookup_payload() == {"frame_ids": ("r0-private-frame-hash",)}
    sanitized, _ = sanitize_alignment_records([record])
    assert "root-secret" not in repr(sanitized[0])
    assert "private-frame-hash" not in repr(sanitized[0].model_input_payload())


def test_observable_candidate_spans_are_exact_and_mutations_are_natural() -> None:
    record = make_record("r1", "root")
    candidates = observable_candidate_annotations(record)
    assert [item.text for item in candidates] == list(record.candidate_texts)
    for candidate in candidates:
        begin, end = candidate.value_spans_by_fact_path["frame[5].red_door"]
        assert (
            candidate.text[begin:end]
            == candidate.values_by_fact_path["frame[5].red_door"]
        )


def test_repeated_surface_values_get_distinct_fact_spans() -> None:
    red = SemanticAtom(
        "frame[0].red_door", "red_door", "closed", ("closed", "open"), (0,)
    )
    blue = SemanticAtom(
        "frame[0].blue_door", "blue_door", "closed", ("closed", "open"), (0,)
    )
    base = make_record("scene", "root", "scene")
    record = replace(
        base,
        target_text="The agent is on neither switch. The red door is closed. The blue door is closed.",
        candidate_texts=(
            "The agent is on neither switch. The red door is closed. The blue door is closed.",
            "The agent is on neither switch. The red door is open. The blue door is closed.",
            "The agent is on neither switch. The red door is closed. The blue door is open.",
        ),
        verbalization_template="scene.three_state.v1",
        semantic_atoms=(
            SemanticAtom(
                "frame[0].agent_on_switch",
                "agent_on_switch",
                "neither switch",
                ("red switch", "blue switch", "neither switch"),
                (0,),
            ),
            red,
            blue,
        ),
        eligible_mutations=(
            EligibleMutation(red.fact_path, red.field, "closed", "open"),
            EligibleMutation(blue.fact_path, blue.field, "closed", "open"),
        ),
    )
    record = replace(
        record,
        candidate_texts=(
            record.candidate_texts[0],
            "The agent is on red switch. The red door is closed. The blue door is closed.",
            "The agent is on blue switch. The red door is closed. The blue door is closed.",
            record.candidate_texts[1],
            record.candidate_texts[2],
        ),
        eligible_mutations=(
            EligibleMutation(
                "frame[0].agent_on_switch",
                "agent_on_switch",
                "neither switch",
                "red switch",
            ),
            EligibleMutation(
                "frame[0].agent_on_switch",
                "agent_on_switch",
                "neither switch",
                "blue switch",
            ),
            *record.eligible_mutations,
        ),
    )
    gold = observable_candidate_annotations(record)[0]
    red_span = gold.value_spans_by_fact_path[red.fact_path]
    blue_span = gold.value_spans_by_fact_path[blue.fact_path]
    assert red_span != blue_span
    assert gold.text[slice(*red_span)] == "closed"
    assert gold.text[slice(*blue_span)] == "closed"


def test_nonzero_source_indices_are_remapped_to_local_record_indices() -> None:
    def atomic(index: int) -> AlignmentTarget:
        atom = SemanticAtom(
            f"frame[{index}].red_door",
            "red_door",
            "closed",
            ("closed", "open"),
            (index,),
        )
        return AlignmentTarget(
            _render_target("atomic.red_door.v1", (atom,)),
            "Report the red door state.",
            "atomic.red_door.v1",
            (index,),
            (atom,),
        )

    def transition(index: int, kind: str) -> AlignmentTarget:
        atoms = (
            SemanticAtom(
                "w.switch",
                "interacted_switch",
                "red switch",
                ("red switch", "blue switch"),
                (index, index + 1),
            ),
            SemanticAtom(
                "w.door",
                "affected_door",
                "red door",
                ("red door", "blue door"),
                (index, index + 1),
            ),
            SemanticAtom(
                "w.before", "before_state", "closed", ("closed", "open"), (index,)
            ),
            SemanticAtom(
                "w.after", "after_state", "open", ("closed", "open"), (index + 1,)
            ),
        )
        template = f"transition.{kind}.v1"
        return AlignmentTarget(
            _render_target(template, atoms),
            "Describe the visible result.",
            template,
            (index, index + 1),
            atoms,
            action_index=index,
            witness_kind=kind,
        )

    history_atom = SemanticAtom(
        "history.red_door", "red_door", "closed", ("closed", "open"), (5,)
    )
    history = AlignmentTarget(
        _render_target("atomic.red_door.v1", (history_atom,)),
        "Summarize.",
        "atomic.red_door.v1",
        tuple(range(8)),
        (history_atom,),
    )
    source = BroadAlignmentSource(
        sample_id="sample",
        root_id="root",
        rule_id="C0",
        split="train",
        frame_ids=tuple(f"f{index}" for index in range(8)),
        actions=("MOVE_UP",) * 5 + ("INTERACT", "INTERACT"),
        scene=atomic(0),
        atomic=(atomic(5), atomic(6), atomic(7)),
        spatial=(atomic(1), atomic(2)),
        mapping_transition=transition(5, "mapping_witness"),
        response_transition=transition(6, "response_witness"),
        history=history,
    )
    records = generate_broad_alignment_records([source])
    nonzero_atomic = next(
        record for record in records if record.record_id == "sample:atomic:0"
    )
    mapping = next(
        record for record in records if record.witness_kind == "mapping_witness"
    )
    assert nonzero_atomic.source_history_indices == (5,)
    assert nonzero_atomic.semantic_atoms[0].evidence_frame_indices == (0,)
    assert mapping.source_history_indices == (5, 6)
    assert mapping.semantic_atoms[0].evidence_frame_indices == (0, 1)


def _tiny_alignment_derivation_data(root: Path, config: dict) -> None:
    (root / "private").mkdir(parents=True)
    frame_ids = tuple(f"frame-{index}" for index in range(8))
    states = (
        {"agent_on_switch": "red", "red_door": "closed", "blue_door": "closed"},
        {"agent_on_switch": "red", "red_door": "open", "blue_door": "closed"},
        {"agent_on_switch": "red", "red_door": "open", "blue_door": "closed"},
        {"agent_on_switch": "red", "red_door": "open", "blue_door": "closed"},
        {"agent_on_switch": "red", "red_door": "open", "blue_door": "closed"},
        {"agent_on_switch": "red", "red_door": "open", "blue_door": "closed"},
        {"agent_on_switch": "red", "red_door": "open", "blue_door": "closed"},
        {"agent_on_switch": "red", "red_door": "open", "blue_door": "closed"},
    )
    labels = [
        {
            "sample_id": f"sample-{rule_id}",
            "root_id": "root-one",
            "gold_rule_id": rule_id,
            "frame_ids": list(frame_ids),
        }
        for rule_id in ("C0", "C1", "C2", "C3")
    ]
    rows_by_file = {
        "private/labels_train.jsonl": labels,
        "private/roots.jsonl": [
            {
                "root_id": "root-one",
                "split": "train",
                "actions": [
                    "INTERACT",
                    "MOVE_UP",
                    "INTERACT",
                    "MOVE_UP",
                    "MOVE_UP",
                    "MOVE_UP",
                    "MOVE_UP",
                ],
                "frame_sequences": {
                    rule_id: list(frame_ids) for rule_id in ("C0", "C1", "C2", "C3")
                },
                "world_spec": {
                    "switches": {
                        "red": {"row": 0, "col": 1},
                        "blue": {"row": 6, "col": 5},
                    }
                },
            }
        ],
        "private/state_targets.jsonl": [
            {"frame_id": frame_id, "target": state}
            for frame_id, state in zip(frame_ids, states, strict=True)
        ],
    }
    receipt_files = {}
    for relative, rows in rows_by_file.items():
        path = root / relative
        write_jsonl(path, rows)
        receipt_files[relative] = {
            "rows": len(rows),
            "sha256": sha256_file(path),
        }
    write_json(
        root / "data_receipt.json",
        {
            "schema_version": 1,
            "protocol_id": config["data"]["source_protocol_ids"][0],
            "data_contract_sha256": config["data"]["source_data_contract_sha256"],
            "formal": False,
            "performance_gate": None,
            "files": receipt_files,
            "audit": {
                "public_private_join_pass": True,
                "root_orbit_png_isolation_pass": True,
                "symbolic_replay_and_task_state_pass": True,
            },
        },
    )


def test_alignment_audit_rejects_coherent_but_wrong_observable_target(
    tmp_path: Path, suite_config: dict
) -> None:
    data = tmp_path / "data"
    _tiny_alignment_derivation_data(data, suite_config)
    sources_path = tmp_path / "alignment_sources.jsonl"
    derive_alignment_sources_from_j62(
        data,
        sources_path,
        suite_config,
        splits=("train",),
        formal=False,
    )
    audit = audit_alignment_sources_against_data(
        sources_path,
        data,
        suite_config,
        splits=("train",),
        formal=False,
    )
    assert audit["canonical_match"] is True

    rows = read_jsonl(sources_path)
    red_door = next(
        target
        for target in rows[0]["targets"]["atomic"]
        if target["template_id"] == "atomic.red_door.v1"
    )
    atom = red_door["semantic_atoms"][0]
    wrong = "open" if atom["value"] == "closed" else "closed"
    atom["value"] = wrong
    red_door["text"] = f"The red door is {wrong}."
    write_jsonl(sources_path, rows)

    # The tampered file remains structurally valid; only the live-data audit
    # closes this stale/wrong-supervision failure mode.
    assert len(load_alignment_sources(sources_path)) == 4
    with pytest.raises(ContractError, match="deterministic current J6.2"):
        audit_alignment_sources_against_data(
            sources_path,
            data,
            suite_config,
            splits=("train",),
            formal=False,
        )


def test_formal_training_calls_live_alignment_audit_before_building_batches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from switchdoor_j6_method_core import plugin as plugin_module

    config = {"training": {"training_seeds": [7]}}
    monkeypatch.setattr(plugin_module, "load_suite_config", lambda path: config)
    monkeypatch.setattr(
        plugin_module,
        "read_json",
        lambda path: {"backend_factory": "server_backend:build"},
    )
    monkeypatch.setattr(
        plugin_module,
        "load_plugin",
        lambda path: SimpleNamespace(recipe_id="common.global16_reference"),
    )
    monkeypatch.setattr(plugin_module, "load_rule_examples", lambda *args, **kwargs: [])
    called = {}

    def reject(*args, **kwargs):
        called["formal"] = kwargs["formal"]
        called["splits"] = kwargs["splits"]
        raise ContractError("live alignment audit sentinel")

    monkeypatch.setattr(plugin_module, "audit_alignment_sources_against_data", reject)
    with pytest.raises(ContractError, match="live alignment audit sentinel"):
        plugin_module.run_plugin_training(
            plugin_path="method:build",
            config_path="suite.json",
            runtime_path="runtime.json",
            data_dir=tmp_path / "data",
            latent_dir=tmp_path / "latents",
            alignment_sources_path=tmp_path / "alignment.jsonl",
            seed=7,
            output_dir=tmp_path / "out",
            formal=True,
        )
    assert called == {"formal": True, "splits": ("train",)}
