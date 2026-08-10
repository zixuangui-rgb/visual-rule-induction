from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from switchdoor_j6_method_core import (
    OBSERVABLE_ATOM_FIELDS,
    BroadAlignmentRecord,
    PublicRuleInput,
    RuleTrainingInput,
    canonical_rule_target,
    load_suite_config,
    sanitize_alignment_records,
)
from switchdoor_j6_method_core.alignment import EligibleMutation, SemanticAtom

from j65_semantic_alignment.config import load_config
from j65_semantic_alignment.plugin import (
    J65Plugin,
    PluginError,
    _annotations,
    _verify_train_only_head_discarded,
)

PACKAGE = Path(__file__).resolve().parents[1]
SUITE = (
    PACKAGE.parent
    / "_shared"
    / "switchdoor_j6_method_core_v1"
    / "config"
    / "suite.json"
)


def _attestation(suite: dict) -> dict:
    llm, encoder = suite["language_model"], suite["encoder"]
    return {
        "model_id": llm["model_id"],
        "model_revision": llm["revision"],
        "tokenizer_id": llm["tokenizer_id"],
        "tokenizer_revision": llm["tokenizer_revision"],
        "thinking": False,
        "start_from_original_pretrained_checkpoint": True,
        "base_weights_frozen": True,
        "token_embeddings_frozen": True,
        "lm_head_frozen": True,
        "encoder_model_id": encoder["model_id"],
        "encoder_source_commit": encoder["source_commit"],
        "encoder_checkpoint_sha256": encoder["checkpoint_sha256"],
        "encoder_frozen": True,
        "verification_basis": "programmatically_verified",
    }


class _SpyBackend:
    def __init__(self, *, runtime, suite, method, checkpoint) -> None:
        self.runtime = runtime
        self.suite = suite
        self.method = method
        self.checkpoint = checkpoint

    def execution_attestation(self):
        return self.runtime["execution_attestation"]

    def begin_alignment(self, *, context, method):
        assert callable(method.method_hooks.build_projector)
        assert callable(method.method_hooks.build_alignment_objective)
        return {
            "trainable_scope": self.suite["recipe_contracts"][method.recipe_id][
                "alignment_trainable_scope"
            ],
            "encoder_frozen": True,
            "language_model_frozen": True,
            "raw_initialization_identity": context["scientific_bindings"][
                "raw_initialization_identity"
            ],
        }

    def alignment_step(self, batch):
        assert len(batch.items) == 72
        assert batch.objectives == ("broad_generation", "semantic_embedding")
        assert batch.prompt["version"] == "switchdoor-j6-method-prompts-v1"
        assert sum(item.loss_weight for item in batch.items) == pytest.approx(1.0)
        for family in {item.family for item in batch.items}:
            assert sum(
                item.loss_weight for item in batch.items if item.family == family
            ) == pytest.approx(0.2)
        for item in batch.items:
            assert set(item.model_input) == {
                "frame_indices",
                "incoming_actions",
                "question",
            }
            visible = repr(item.model_input)
            assert "opaque_frame_" not in visible
            assert "alignment_" not in visible
            assert "root_block_" not in visible
            annotations = self.method.method_hooks.alignment_annotations(
                item.record_key
            )
            annotation = annotations[0]
            assert annotation["model_input_payload"] == item.model_input
            assert set(annotation["latent_lookup_payload"]) == {"frame_ids"}
            start, end = annotation["supervision"]["value_character_span"]
            assert annotation["supervision"]["target_prompt"][start:end] == "open"
        return {
            "contract_identity": batch.contract_identity,
            "loss": 1.0,
            "optimizer_step": True,
        }

    def begin_rule_sft(self, *, context, method):
        return {
            "trainable_scope": self.suite["recipe_contracts"][method.recipe_id][
                "rule_trainable_scope"
            ],
            "projector_frozen": True,
            "lora_rank": 16,
            "lora_initialization_identity": context["scientific_bindings"][
                "lora_initialization_identity"
            ],
            "paired_stochastic_stream_identity": context["scientific_bindings"][
                "paired_stochastic_stream_identity"
            ],
        }

    def rule_step(self, batch):
        return {
            "contract_identity": batch.contract_identity,
            "loss": 0.5,
            "optimizer_step": True,
        }

    def save_alignment_checkpoint(self, *, context, method):
        root = self.checkpoint.parent / "alignment_checkpoint"
        root.mkdir(parents=True)
        (root / "projector.bin").write_bytes(b"j65-alignment-test-weight")
        return {
            "checkpoint_path": str(root),
            "weight_files": ["projector.bin"],
            "method_metadata": {"train_only_heads_exported": False},
        }

    def save_checkpoint(self, *, context, method):
        self.checkpoint.mkdir(parents=True)
        (self.checkpoint / "adapter.bin").write_bytes(b"j65-test-weight")
        return {
            "checkpoint_path": str(self.checkpoint),
            "weight_files": ["adapter.bin"],
            "method_metadata": {"train_only_heads_exported": False},
        }

    def load_checkpoint(self, *, context):  # pragma: no cover - train-only spy
        return {"checkpoint_identity": context["checkpoint_identity"]}

    def candidate_token_log_likelihoods(self, *, examples, context):  # pragma: no cover
        return []


def _record(*, root_index: int = 0, item_index: int = 0, family: str = "atomic"):
    atom = SemanticAtom(
        fact_path="frame[0].red_door",
        field="red_door",
        value="open",
        allowed_values=("closed", "open"),
        evidence_frame_indices=(0,),
    )
    private = BroadAlignmentRecord(
        record_id=f"sample:{root_index}:{item_index}",
        family=family,
        root_id=f"private-example-root-{root_index}",
        rule_id="C0",
        split="train",
        frame_ids=(f"opaque_frame_{root_index}_{item_index}",),
        actions=(),
        question="Report the red door state.",
        target_text="The red door is open.",
        candidate_texts=("The red door is open.", "The red door is closed."),
        verbalization_template="atomic.red_door.v1",
        semantic_atoms=(atom,),
        witnessed_fact_paths=(atom.fact_path,),
        eligible_mutations=(
            EligibleMutation(
                fact_path=atom.fact_path,
                field=atom.field,
                original_value="open",
                alternative_value="closed",
            ),
        ),
        evidence_frame_indices=(0,),
        source_history_indices=(0,),
        witness_kind=None,
    )
    return private


def _records():
    family_counts = {
        "scene": 4,
        "atomic": 12,
        "spatial": 8,
        "transition": 8,
        "history": 4,
    }
    private = []
    for root_index in range(2):
        item_index = 0
        for family, count in family_counts.items():
            for _ in range(count):
                private.append(
                    _record(
                        root_index=root_index,
                        item_index=item_index,
                        family=family,
                    )
                )
                item_index += 1
    return sanitize_alignment_records(private)[0]


def _request(tmp_path, suite, records, runtime):
    order = tuple(record.record_key for record in records)
    alignment_schedule = SimpleNamespace(epochs=(order, order), identity="d" * 64)
    rule_examples = [
        RuleTrainingInput(
            public=PublicRuleInput(
                record_key=f"rule_{index}",
                frame_ids=("unused",),
                actions=(),
                latent_dir=tmp_path,
                feature_hashes={},
            ),
            supervision_target=canonical_rule_target(f"C{index}"),
        )
        for index in range(4)
    ]
    rule_order = tuple(item.public.record_key for item in rule_examples)
    rule_schedule = SimpleNamespace(epochs=(rule_order,) * 5, identity="e" * 64)
    binding_names = (
        "suite_config_identity",
        "recipe_contract_identity",
        "input_artifact_identity",
        "alignment_source_identity",
        "encoder_contract_identity",
        "language_model_identity",
        "prompt_contract_identity",
        "alignment_data_order_identity",
        "rule_data_order_identity",
        "execution_attestation_identity",
        "raw_initialization_identity",
        "lora_initialization_identity",
        "paired_stochastic_stream_identity",
    )
    return SimpleNamespace(
        suite_config=suite,
        runtime=runtime,
        seed=2026081601,
        alignment_records=records,
        rule_training_examples=rule_examples,
        alignment_schedule=alignment_schedule,
        rule_schedule=rule_schedule,
        alignment_family_weights=suite["data"]["broad_alignment"][
            "family_loss_weights"
        ],
        scientific_bindings={
            key: f"{index:x}" * 64 for index, key in enumerate(binding_names, start=1)
        },
        latent_dir=tmp_path,
        output_dir=tmp_path,
    )


def test_core_runner_spy_keeps_host_ids_out_of_model_input_and_writes_receipt(
    monkeypatch, tmp_path
) -> None:
    suite = load_suite_config(SUITE)
    runtime = {
        "backend_factory": "dummy_j65_backend:create_backend",
        "execution_attestation": _attestation(suite),
        "raw_projector_initialization": "paired-seed",
        "lora_initialization": "paired-seed",
        "paired_stochastic_stream": True,
    }
    module = types.ModuleType("dummy_j65_backend")
    module.create_backend = lambda **kwargs: _SpyBackend(
        runtime=kwargs["runtime"],
        suite=kwargs["suite_config"],
        method=kwargs["method"],
        checkpoint=tmp_path / "checkpoint",
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    receipt = J65Plugin().train(_request(tmp_path, suite, _records(), runtime))
    assert receipt["recipe_id"] == "j65.semantic_embedding"
    assert receipt["alignment_epochs"] == 2
    assert receipt["rule_sft_epochs"] == 5
    assert receipt["performance_gate"] is None
    assert (tmp_path / "checkpoint" / "training_meta.json").is_file()


def test_method_field_vocabulary_is_exactly_the_core_schema() -> None:
    assert load_config()["semantic_annotations"]["field_schema_source"] == (
        "switchdoor_j6_method_core.OBSERVABLE_ATOM_FIELDS"
    )
    assert "red_door" in OBSERVABLE_ATOM_FIELDS


def test_private_rule_id_in_any_registered_candidate_fails() -> None:
    record = sanitize_alignment_records([_record()])[0][0]
    atom = SemanticAtom(
        fact_path="frame[0].red_door",
        field="red_door",
        value="open",
        allowed_values=("open", "C2"),
        evidence_frame_indices=(0,),
    )
    record = SimpleNamespace(
        **{
            name: getattr(record, name)
            for name in (
                "record_key",
                "balance_root_key",
                "family",
                "frame_ids",
                "actions",
                "question",
                "target_text",
                "eligible_mutations",
                "verbalization_template",
                "model_input_payload",
                "latent_lookup_payload",
            )
        },
        candidate_texts=("The red door is open.", "The red door is C2."),
        semantic_atoms=(atom,),
    )
    with pytest.raises(PluginError, match="candidate set"):
        _annotations(
            SimpleNamespace(alignment_records=[record]),
            load_config(),
        )


def test_exported_semantic_head_receipt_fails(tmp_path) -> None:
    alignment = tmp_path / "alignment"
    alignment.mkdir()
    (alignment / "alignment_meta.json").write_text(
        '{"method_metadata":{"train_only_heads_exported":false}}',
        encoding="utf-8",
    )
    with pytest.raises(PluginError, match="reached an exported checkpoint"):
        _verify_train_only_head_discarded(
            {
                "alignment_checkpoint_path": str(alignment),
                "runner_audit": {
                    "method_metadata": {"train_only_heads_exported": True}
                },
            }
        )
