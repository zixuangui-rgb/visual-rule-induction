from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
METHOD_SOURCES = (
    ROOT / "switchdoor_j6_4_multitask_qformer_alignment_v1" / "src",
    ROOT / "switchdoor_j6_5_semantic_embedding_alignment_v1" / "src",
    ROOT / "switchdoor_j6_6_latent_reconstruction_v1" / "src",
    ROOT / "switchdoor_j6_7_teacher_student_distillation_v1" / "src",
    ROOT / "switchdoor_j6_8_locality_projector_v1" / "src",
)
for source in METHOD_SOURCES:
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from j64_multitask_alignment.plugin import J64Plugin
from j65_semantic_alignment.plugin import J65Plugin
from j66_latent_reconstruction.plugin import LatentReconstructionPlugin
from j67_teacher_student.plugin import Direct49TeacherPlugin, DistilledStudentPlugin
from j68_locality_projector.plugin import LocalityProjectorPlugin

from switchdoor_j6_method_core.adapters import PublicRuleInput
from switchdoor_j6_method_core.alignment import ObservableCandidateAnnotation
from switchdoor_j6_method_core.artifacts import (
    checkpoint_artifact_identity,
    write_training_meta,
)
from switchdoor_j6_method_core.common_plugin import CommonGlobal16Plugin
from switchdoor_j6_method_core.contract import load_suite_config
from switchdoor_j6_method_core.domain import (
    RULE_FIELDS,
    RULE_VALUE_WEIGHTS,
    canonical_rule_target,
)
from switchdoor_j6_method_core.io import sha256_file
from switchdoor_j6_method_core.prompts import prompt_contract
from switchdoor_j6_method_core.reference_backend import ReferenceTensorBackend
from switchdoor_j6_method_core.reference_initialization import (
    bind_student_teacher_runtime,
    materialize_reference_initializations,
)
from switchdoor_j6_method_core.runner import (
    AlignmentBatch,
    AlignmentBatchItem,
    MethodRuntimeSpec,
    RuleBatch,
    RuleBatchItem,
)
from switchdoor_j6_method_core.semantic import value_character_spans


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __init__(self) -> None:
        self.placeholder = ""
        self.placeholder_id = 1

    def add_special_tokens(self, value):
        self.placeholder = value["additional_special_tokens"][0]
        return 1

    def convert_tokens_to_ids(self, value):
        return self.placeholder_id if value == self.placeholder else -1

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt,
        enable_thinking,
    ):
        assert tokenize is False and add_generation_prompt and enable_thinking is False
        return "\n".join(f"{item['role']}:{item['content']}" for item in messages)

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        assert add_special_tokens is False
        ids = []
        offsets = []
        index = 0
        while index < len(text):
            if self.placeholder and text.startswith(self.placeholder, index):
                ids.append(self.placeholder_id)
                offsets.append((index, index + len(self.placeholder)))
                index += len(self.placeholder)
            else:
                ids.append(3 + ord(text[index]) % 120)
                offsets.append((index, index + 1))
                index += 1
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


class TinyCausalLM(nn.Module):
    def __init__(self, hidden: int = 16, vocab: int = 128) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden)
        self.core = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lora_A = nn.Parameter(torch.zeros(4, hidden), requires_grad=False)
        self.lora_B = nn.Parameter(torch.zeros(hidden, 4), requires_grad=False)
        self.lora_dropout = nn.Dropout(0.05)
        self.config = SimpleNamespace(_commit_hash="test")

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self,
        *,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    ):
        del position_ids, use_cache, return_dict
        values = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        causal = values.cumsum(dim=1) / torch.arange(
            1, values.shape[1] + 1, device=values.device
        ).view(1, -1, 1)
        hidden = torch.tanh(self.core(values + causal))
        hidden = (
            hidden + (self.lora_dropout(hidden) @ self.lora_A.t()) @ self.lora_B.t()
        )
        if attention_mask is not None:
            hidden = hidden * attention_mask.unsqueeze(-1)
        logits = self.lm_head(hidden)
        return SimpleNamespace(
            logits=logits,
            hidden_states=(values, hidden * 0.5, hidden),
        )

    def save_pretrained(self, directory, safe_serialization=True):
        del safe_serialization
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"lora_A": self.lora_A.detach(), "lora_B": self.lora_B.detach()},
            root / "adapter_model.pt",
        )
        (root / "adapter_config.json").write_text("{}\n", encoding="utf-8")


def inject_fake_lora(model, suite):
    del suite
    nn.init.normal_(model.lora_A, std=0.02)
    nn.init.normal_(model.lora_B, std=0.02)
    model.lora_A.requires_grad_(True)
    model.lora_B.requires_grad_(True)
    return model


def load_fake_lora(model, directory, trainable):
    state = torch.load(Path(directory) / "adapter_model.pt", weights_only=True)
    with torch.no_grad():
        model.lora_A.copy_(state["lora_A"])
        model.lora_B.copy_(state["lora_B"])
    model.lora_A.requires_grad_(trainable)
    model.lora_B.requires_grad_(trainable)
    return model


@pytest.fixture()
def suite():
    path = ROOT / "_shared" / "switchdoor_j6_method_core_v1" / "config" / "suite.json"
    return load_suite_config(path)


def _runtime() -> dict:
    return {
        "execution_attestation": {
            "model_id": "Qwen/Qwen3.5-9B",
            "model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "tokenizer_id": "Qwen/Qwen3.5-9B",
            "tokenizer_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "thinking": False,
            "start_from_original_pretrained_checkpoint": True,
            "base_weights_frozen": True,
            "token_embeddings_frozen": True,
            "lm_head_frozen": True,
            "encoder_model_id": "facebookresearch/vjepa2_1_vit_base_384",
            "encoder_source_commit": "204698b45b3712590f06245fbfba32d3be539812",
            "encoder_checkpoint_sha256": "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d",
            "encoder_frozen": True,
            "verification_basis": "programmatically_verified",
        },
        "alignment_micro_batch_size": 1,
        "rule_micro_batch_size": 1,
    }


def _components():
    return {
        "torch": torch,
        "model": TinyCausalLM(),
        "tokenizer": TinyTokenizer(),
        "inject_lora": inject_fake_lora,
        "load_lora": load_fake_lora,
    }


def _method(plugin, recipe, lineage=None):
    if hasattr(plugin, "runtime_spec"):
        return (
            plugin.runtime_spec(lineage=lineage)
            if lineage is not None
            else plugin.runtime_spec()
        )
    if hasattr(plugin, "_runtime_spec"):
        from j64_multitask_alignment.config import load_config as load_j64
        from j65_semantic_alignment.config import load_config as load_j65

        config = load_j64() if recipe.startswith("j64") else load_j65()
        return plugin._runtime_spec(config)
    return MethodRuntimeSpec(recipe_id=recipe, method_hooks=plugin)


def _context(tmp_path, suite, recipe, projector_artifact, *, lineage=None):
    zeros = {
        key: "0" * 64
        for key in (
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
    }
    lora_path = tmp_path / f"{recipe.replace('.', '_')}_lora.pt"
    torch.save(
        {
            "lora_A": torch.zeros(4, 16),
            "lora_B": torch.zeros(16, 4),
        },
        lora_path,
    )
    return {
        "protocol_id": suite["protocol_id"],
        "recipe_id": recipe,
        "seed": 7,
        "recipe_contract": suite["recipe_contracts"][recipe],
        "scientific_bindings": zeros,
        "raw_projector_initialization": {"artifact_path": str(projector_artifact)},
        "lora_initialization": {"artifact_path": str(lora_path)},
        "paired_stochastic_stream": {
            "alignment_stream_seed": 11,
            "rule_stream_seed": 12,
        },
        "lineage": dict(lineage or {}),
        "latent_dir": str(tmp_path / "latents"),
        "output_dir": str(tmp_path / recipe.replace(".", "_")),
    }


def _projector_artifact(tmp_path, suite, plugin, recipe):
    torch.manual_seed(5)
    if recipe == "j68.local16_soft_grid":
        module = CommonGlobal16Plugin.build_projector(
            llm_hidden_size=16, suite_config=suite
        )
    else:
        module = plugin.build_projector(llm_hidden_size=16, suite_config=suite)
        if isinstance(module, tuple):
            module = module[0]
    path = tmp_path / f"{recipe.replace('.', '_')}_raw.pt"
    torch.save(module.state_dict(), path)
    return path


def _alignment_batch(target="The red door is open."):
    begin = target.index("open")
    candidate_a = ObservableCandidateAnnotation(
        text=target,
        value_spans_by_fact_path={"red_door": (begin, begin + 4)},
        values_by_fact_path={"red_door": "open"},
    )
    closed = "The red door is closed."
    closed_begin = closed.index("closed")
    candidate_b = ObservableCandidateAnnotation(
        text=closed,
        value_spans_by_fact_path={"red_door": (closed_begin, closed_begin + 6)},
        values_by_fact_path={"red_door": "closed"},
    )
    item = AlignmentBatchItem(
        record_key="record",
        latent_frame_ids=("frame",),
        model_input={
            "frame_indices": (0,),
            "incoming_actions": ("START",),
            "question": "What is the red door state?",
        },
        family="atomic",
        target_text=target,
        target_value_spans={"red_door": (begin, begin + 4)},
        observable_candidates=(candidate_a, candidate_b),
        semantic_atoms=(),
        eligible_mutations=(),
        loss_weight=1.0,
    )
    optimizer = {
        "name": "adamw",
        "learning_rate": 1e-3,
        "scheduler": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "total_updates": 2,
    }
    return AlignmentBatch(
        epoch_index=0,
        update_index=0,
        items=(item,),
        objectives=(),
        optimizer=optimizer,
        prompt=prompt_contract(),
        loss_reduction="test",
        contract_identity="a" * 64,
    )


def _prepare_plugin(plugin, recipe):
    if recipe == "j64.multitask_qformer":
        plugin._alignment_annotations = {
            "record": {
                "supervision": {
                    "positive_text": "The red door is open.",
                    "negative_text": "The red door is closed.",
                    "semantic_key": "open-red-door",
                }
            }
        }
    if recipe == "j65.semantic_embedding":
        text = "The observable field red_door has value open."
        begin = text.index("open")
        plugin._alignment_annotations = {
            "record": (
                {
                    "supervision": {
                        "field": "red_door",
                        "evidence_frame_indices": [0],
                        "target_prompt": text,
                        "value_character_span": [begin, begin + 4],
                    }
                },
            )
        }


@pytest.mark.parametrize(
    ("recipe", "factory"),
    [
        ("common.global16_reference", CommonGlobal16Plugin),
        ("j64.multitask_qformer", J64Plugin),
        ("j65.semantic_embedding", J65Plugin),
        ("j66.latent_reconstruction", LatentReconstructionPlugin),
        ("j67.direct49_teacher", Direct49TeacherPlugin),
        ("j68.local16_soft_grid", LocalityProjectorPlugin),
    ],
)
def test_reference_alignment_executes_registered_method(
    tmp_path, suite, recipe, factory
):
    plugin = factory()
    _prepare_plugin(plugin, recipe)
    method = _method(plugin, recipe)
    raw = _projector_artifact(tmp_path, suite, plugin, recipe)
    context = _context(tmp_path, suite, recipe, raw)
    latent_dir = Path(context["latent_dir"])
    latent_dir.mkdir()
    np.save(latent_dir / "frame.npy", np.ones((49, 768), dtype=np.float16))
    backend = ReferenceTensorBackend(
        runtime=_runtime(), suite_config=suite, method=method, components=_components()
    )
    backend.begin_alignment(context=context, method=method)
    batch = _alignment_batch()
    batch = AlignmentBatch(
        **{
            **{name: getattr(batch, name) for name in batch.__dataclass_fields__},
            "objectives": tuple(
                suite["recipe_contracts"][recipe]["alignment_objectives"]
            ),
        }
    )
    auxiliary = backend.alignment_objective or backend.decoder
    before = (
        [value.detach().clone() for value in auxiliary.parameters()]
        if auxiliary is not None
        else []
    )
    receipt = backend.alignment_step(batch)
    assert receipt["optimizer_step"] is True and receipt["loss"] > 0
    if before:
        after = list(auxiliary.parameters())
        assert any(
            not torch.equal(left, right)
            for left, right in zip(before, after, strict=True)
        )
    if recipe == "j68.local16_soft_grid":
        assert hasattr(backend.projector, "locality_bias")
    alignment_saved = backend.save_alignment_checkpoint(context=context, method=method)
    assert "projector.pt" in alignment_saved["weight_files"]
    assert "method_diagnostics.json" not in alignment_saved["weight_files"]
    diagnostics = json.loads(
        (
            Path(alignment_saved["checkpoint_path"]) / "method_diagnostics.json"
        ).read_text(encoding="utf-8")
    )
    assert diagnostics["enters_loss_or_selection"] is False
    assert alignment_saved["method_metadata"]["method_diagnostics"] == diagnostics
    assert alignment_saved["method_metadata"]["method_diagnostics_sidecar"] == {
        "path": "method_diagnostics.json",
        "sha256": sha256_file(
            Path(alignment_saved["checkpoint_path"]) / "method_diagnostics.json"
        ),
    }
    expected_diagnostics = {
        "j64.multitask_qformer": {
            "itc_retrieval_recall_at_1",
            "itm_balanced_accuracy",
            "hard_negative_accuracy",
        },
        "j65.semantic_embedding": {
            "semantic_atom_cosine_macro",
            "semantic_atom_cosine_by_field",
            "semantic_prediction_variance_by_field",
        },
        "j66.latent_reconstruction": {
            "normalized_mse",
            "mean_patch_cosine",
            "dataset_aggregated_variance_normalized_r2",
        },
        "j68.local16_soft_grid": {
            "attention_locality_mass",
            "soft_token_pairwise_cosine",
        },
    }.get(recipe, set())
    assert set(diagnostics["metrics"]) == expected_diagnostics
    component_initialization = alignment_saved["method_metadata"][
        "method_component_initialization"
    ]
    expected_component = {
        "j64.multitask_qformer": {"alignment_objective"},
        "j65.semantic_embedding": {"alignment_objective"},
        "j66.latent_reconstruction": {"reconstruction_decoder"},
    }.get(recipe, set())
    assert set(component_initialization) == expected_component
    for receipt in component_initialization.values():
        assert isinstance(receipt["seed"], int)
        assert len(receipt["initial_state_identity"]) == 64
    if recipe in {"j64.multitask_qformer", "j65.semantic_embedding"}:
        assert alignment_saved["method_metadata"]["train_only_heads_exported"] is False
        assert all("head" not in value for value in alignment_saved["weight_files"])
    if recipe == "j66.latent_reconstruction":
        assert "reconstruction_decoder.pt" in alignment_saved["weight_files"]
        assert (
            alignment_saved["method_metadata"][
                "reconstruction_decoder_exported_for_rule_sft_or_inference"
            ]
            is False
        )
    backend.begin_rule_sft(context=context, method=method)
    assert backend.alignment_objective is None
    assert backend.decoder is None
    assert backend.teacher_projector is None
    final_saved = backend.save_checkpoint(context=context, method=method)
    assert all(
        "decoder" not in value and "head" not in value and "teacher" not in value
        for value in final_saved["weight_files"]
    )


def test_train_only_component_initialization_is_seed_bound_and_rng_independent(
    tmp_path, suite
):
    plugin = LatentReconstructionPlugin()
    recipe = "j66.latent_reconstruction"
    method = _method(plugin, recipe)
    raw = _projector_artifact(tmp_path, suite, plugin, recipe)

    def initialize(*, noise_seed, training_seed):
        torch.manual_seed(noise_seed)
        torch.rand(37)
        context = _context(tmp_path, suite, recipe, raw)
        context["seed"] = training_seed
        backend = ReferenceTensorBackend(
            runtime=_runtime(),
            suite_config=suite,
            method=method,
            components=_components(),
        )
        backend.begin_alignment(context=context, method=method)
        return dict(backend.method_component_initialization)

    first = initialize(noise_seed=101, training_seed=7)
    disturbed = initialize(noise_seed=909, training_seed=7)
    different_seed = initialize(noise_seed=101, training_seed=8)
    assert first == disturbed
    assert (
        first["reconstruction_decoder"]["seed"]
        != different_seed["reconstruction_decoder"]["seed"]
    )
    assert (
        first["reconstruction_decoder"]["initial_state_identity"]
        != different_seed["reconstruction_decoder"]["initial_state_identity"]
    )


def test_student_calls_distillation_and_keeps_teacher_frozen(tmp_path, suite):
    teacher_plugin = Direct49TeacherPlugin()
    teacher_raw = _projector_artifact(
        tmp_path, suite, teacher_plugin, "j67.direct49_teacher"
    )
    teacher_dir = tmp_path / "teacher_alignment"
    teacher_dir.mkdir()
    teacher_state = torch.load(teacher_raw, weights_only=True)
    torch.save(teacher_state, teacher_dir / "projector.pt")
    student = DistilledStudentPlugin()
    called = {"combine": 0}
    original = student.combine_alignment_loss

    def combine(*args):
        called["combine"] += 1
        return original(*args)

    student.combine_alignment_loss = combine
    lineage = {"teacher_alignment_checkpoint_path": str(teacher_dir)}
    method = _method(student, "j67.global16_distilled_student", lineage=lineage)
    raw = _projector_artifact(
        tmp_path, suite, student, "j67.global16_distilled_student"
    )
    context = _context(
        tmp_path,
        suite,
        "j67.global16_distilled_student",
        raw,
        lineage=lineage,
    )
    latent_dir = Path(context["latent_dir"])
    latent_dir.mkdir()
    np.save(latent_dir / "frame.npy", np.ones((49, 768), dtype=np.float16))
    backend = ReferenceTensorBackend(
        runtime=_runtime(), suite_config=suite, method=method, components=_components()
    )
    backend.begin_alignment(context=context, method=method)
    batch = _alignment_batch()
    batch = AlignmentBatch(
        **{
            **{name: getattr(batch, name) for name in batch.__dataclass_fields__},
            "objectives": tuple(
                suite["recipe_contracts"]["j67.global16_distilled_student"][
                    "alignment_objectives"
                ]
            ),
        }
    )
    backend.alignment_step(batch)
    assert called["combine"] == 1
    assert all(
        not value.requires_grad for value in backend.teacher_projector.parameters()
    )
    backend.save_alignment_checkpoint(context=context, method=method)
    backend.begin_rule_sft(context=context, method=method)
    assert backend.teacher_projector is None and backend.teacher_interface is None
    final = backend.save_checkpoint(context=context, method=method)
    assert (
        final["method_metadata"][
            "teacher_connection_exported_or_active_during_rule_sft_or_inference"
        ]
        is False
    )


def test_rule_save_load_and_candidate_scoring(tmp_path, suite):
    recipe = "common.global16_reference"
    plugin = CommonGlobal16Plugin()
    method = _method(plugin, recipe)
    raw = _projector_artifact(tmp_path, suite, plugin, recipe)
    context = _context(tmp_path, suite, recipe, raw)
    latent_dir = Path(context["latent_dir"])
    latent_dir.mkdir()
    frame_path = latent_dir / "frame.npy"
    np.save(frame_path, np.ones((49, 768), dtype=np.float16))
    backend = ReferenceTensorBackend(
        runtime=_runtime(), suite_config=suite, method=method, components=_components()
    )
    backend.begin_alignment(context=context, method=method)
    batch = _alignment_batch()
    batch = AlignmentBatch(
        **{
            **{name: getattr(batch, name) for name in batch.__dataclass_fields__},
            "objectives": ("broad_generation",),
        }
    )
    backend.alignment_step(batch)
    backend.save_alignment_checkpoint(context=context, method=method)
    backend.begin_rule_sft(context=context, method=method)
    assert backend.base_model.training is False
    assert backend.base_model.lora_dropout.training is True
    assert backend.active_lora_dropout_modules == ["lora_dropout"]
    assert all(
        parameter.requires_grad == ("lora_" in name.lower())
        for name, parameter in backend.base_model.named_parameters()
    )
    assert all(
        not parameter.requires_grad for parameter in backend.projector.parameters()
    )
    target = canonical_rule_target("C0")
    public = PublicRuleInput(
        record_key="rule",
        frame_ids=("frame",) * 8,
        actions=("MOVE_UP",) * 7,
        latent_dir=latent_dir,
        feature_hashes={"frame": sha256_file(frame_path)},
    )
    rule_batch = RuleBatch(
        epoch_index=0,
        update_index=0,
        items=(
            RuleBatchItem(
                record_key="rule",
                public_input=public,
                target_text=target,
                target_value_spans=value_character_spans(
                    target, tuple(RULE_VALUE_WEIGHTS)
                ),
                loss_weight=1.0,
            ),
        ),
        field_weights=RULE_VALUE_WEIGHTS,
        optimizer={
            "name": "adamw",
            "learning_rate": 1e-3,
            "scheduler": "cosine",
            "warmup_ratio": 0.03,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "total_updates": 2,
        },
        prompt=prompt_contract(),
        loss_reduction="test",
        contract_identity="b" * 64,
    )
    assert backend.rule_step(rule_batch)["optimizer_step"] is True
    saved = backend.save_checkpoint(context=context, method=method)
    bindings = context["scientific_bindings"]
    write_training_meta(
        saved["checkpoint_path"],
        protocol_id=suite["protocol_id"],
        recipe_id=recipe,
        training_seed=7,
        alignment_epochs=2,
        rule_sft_epochs=5,
        bindings=bindings,
        trainable_scope=["alignment:projector", "rule_sft:rank16_lora"],
        weight_files=saved["weight_files"],
        extra={"runner_audit": {"method_metadata": saved["method_metadata"]}},
    )
    identity = checkpoint_artifact_identity(saved["checkpoint_path"])
    evaluator = ReferenceTensorBackend(
        runtime=_runtime(), suite_config=suite, method=method, components=_components()
    )
    evaluator.load_checkpoint(
        context={
            "checkpoint_path": saved["checkpoint_path"],
            "checkpoint_identity": identity,
        }
    )
    rows = evaluator.candidate_token_log_likelihoods(
        examples=[public],
        context={
            "candidates": tuple(
                canonical_rule_target(rule) for rule in ("C0", "C1", "C2", "C3")
            ),
            "rule_fields": RULE_FIELDS,
            "prompt": prompt_contract(),
        },
    )
    assert len(rows) == 1
    assert set(rows[0]["candidate_token_log_likelihoods"]) == {"C0", "C1", "C2", "C3"}
    for fields in rows[0]["candidate_token_log_likelihoods"].values():
        assert set(fields) == set(RULE_VALUE_WEIGHTS)
        assert all(fields[field] for field in fields)


def test_span_hidden_uses_causal_pre_token_position():
    from switchdoor_j6_method_core.soft_prefix import ForwardResult, span_hidden_means

    hidden = torch.arange(5, dtype=torch.float32).view(1, 5, 1)
    labels = torch.tensor([[-100, -100, 4, 5, -100]])
    result = ForwardResult(
        logits=torch.zeros(1, 5, 8),
        hidden_states=(hidden, hidden),
        labels_by_span={"value": labels},
        target_mask=labels != -100,
        projected_by_sample=(),
        base_by_sample=(),
    )
    pooled = span_hidden_means(result, [("value",)])
    assert pooled[0].item() == pytest.approx(1.5)


def test_local_snapshot_cannot_self_certify_programmatic_identity(
    tmp_path, suite, monkeypatch
):
    from switchdoor_j6_method_core import model_io

    runtime = _runtime()
    runtime["model_path_or_id"] = str(tmp_path)
    runtime["local_model_revision"] = suite["language_model"]["revision"]
    with pytest.raises(Exception, match="cannot self-certify"):
        model_io.load_registered_base_model(runtime, suite)


def test_reference_initialization_materializes_states_and_runtimes(tmp_path, suite):
    config_path = (
        ROOT / "_shared" / "switchdoor_j6_method_core_v1" / "config" / "suite.json"
    )
    runtime_path = tmp_path / "base_runtime.json"
    runtime_path.write_text(json.dumps(_runtime()), encoding="utf-8")
    destination = tmp_path / "init"
    bundle = materialize_reference_initializations(
        config_path=config_path,
        runtime_path=runtime_path,
        seed=2026081601,
        output_dir=destination,
        components={
            "torch": torch,
            "model": TinyCausalLM(),
            "tokenizer": TinyTokenizer(),
            "inject_lora": inject_fake_lora,
        },
    )
    assert set(bundle["receipts"]) == {
        "global16_raw",
        "direct49_raw",
        "rank16_lora_raw",
    }
    for name in (
        "global16_raw.pt",
        "direct49_raw.pt",
        "rank16_lora_raw.pt",
        "global16_runtime.json",
        "direct49_runtime.json",
        "initialization_bundle.json",
    ):
        assert (destination / name).is_file()
    global_runtime = json.loads(
        (destination / "global16_runtime.json").read_text(encoding="utf-8")
    )
    assert global_runtime["backend_factory"].endswith("reference_backend:build_backend")
    assert global_runtime["paired_stochastic_stream"]["training_seed"] == 2026081601

    teacher_receipt = tmp_path / "teacher_receipt.json"
    teacher_receipt.write_text(
        json.dumps(
            {
                "recipe_id": "j67.direct49_teacher",
                "training_seed": 2026081601,
                "completed": True,
                "alignment_checkpoint_path": "/server/teacher/alignment_checkpoint",
                "alignment_checkpoint_identity": "a" * 64,
            }
        ),
        encoding="utf-8",
    )
    student_path = tmp_path / "student_runtime.json"
    student_runtime = bind_student_teacher_runtime(
        runtime_path=destination / "global16_runtime.json",
        teacher_receipt_path=teacher_receipt,
        seed=2026081601,
        output_path=student_path,
    )
    assert student_runtime["teacher_training_receipts"] == {
        "2026081601": str(teacher_receipt.resolve())
    }


def test_reference_cli_exposes_complete_handoff_dag():
    from switchdoor_j6_method_core.cli import build_parser

    parser = build_parser()
    materialize = parser.parse_args(
        [
            "materialize-reference-init",
            "--config",
            "suite.json",
            "--runtime",
            "runtime.json",
            "--seed",
            "2026081601",
            "--output-dir",
            "init",
        ]
    )
    assert materialize.command == "materialize-reference-init"
    panel = parser.parse_args(
        [
            "make-confirmation-registry",
            "--config",
            "suite.json",
            "--data-dir",
            "data",
            "--latent-dir",
            "latent",
            "--panel-status",
            "suite_train_selection_isolated",
            "--output",
            "panel.json",
        ]
    )
    assert panel.command == "make-confirmation-registry"
    assert panel.panel_status == "suite_train_selection_isolated"
    freeze = parser.parse_args(
        [
            "freeze-suite",
            "--config",
            "suite.json",
            "--receipt-files",
            "one.json",
            "two.json",
            "--output",
            "registry.json",
        ]
    )
    assert freeze.receipt_files == ["one.json", "two.json"]
    aggregate = parser.parse_args(
        [
            "aggregate-suite",
            "--config",
            "suite.json",
            "--checkpoint-registry",
            "checkpoints.json",
            "--confirmation-registry",
            "panel.json",
            "--confirmation-authorization",
            "authorization.json",
            "--report-files",
            "one.json",
            "two.json",
            "--output",
            "report.json",
        ]
    )
    assert aggregate.report_files == ["one.json", "two.json"]
