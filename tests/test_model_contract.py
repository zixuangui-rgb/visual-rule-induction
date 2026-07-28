"""Fast tests for model-facing identity and decoding contracts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import hashlib
from pathlib import Path
import shutil
import sys

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PACKAGE_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from visual_rule_baseline.cli import (  # noqa: E402
    _adapter_training_identity,
    _attest_adapter_checkpoint,
    _checkpoint_records,
    _require_audited_formal_dataset,
    _require_canonical_labels,
    _require_complete_attempt_rows,
    _require_derived_receipt,
    _require_fresh_training_output,
    _validate_registered_retention_labels,
    _validate_registered_rule_labels,
    _validate_registered_rule_use_labels,
    _validate_answer_binding,
    _validate_generation_accounting,
    _validate_reference_training_load_kwargs,
    _verified_frame_hashes,
    _validate_inference_mode,
    _write_derived_receipt,
)
from visual_rule_baseline.config import (  # noqa: E402
    canonical_json,
    ConfigError,
    load_config,
    selected_visual_profile,
    validate_config,
)
from visual_rule_baseline.modeling import (  # noqa: E402
    ModelAdapterError,
    adapter_artifact_sha256,
    episode_sampling_seed,
    final_answer_text,
    processor_interface_sha256,
    validate_environment_loader_kwargs,
)
from visual_rule_baseline.dataset import registered_manifest_paths  # noqa: E402
from visual_rule_baseline.prompts import (  # noqa: E402
    prompt_bundle_sha256,
    rule_prompt_text,
    symbolic_history_text,
)
from visual_rule_baseline.training import (  # noqa: E402
    _build_sft_config,
    TrainingCompatibilityError,
    TrainingRecipe,
    audit_accelerator_config,
    audit_deepspeed_config,
    audit_first_training_batch,
    audit_resolved_trainer_args,
    audit_runtime_effective_batch,
    seed_training_initialization,
)
import visual_rule_baseline.training as training_module  # noqa: E402
import visual_rule_baseline.config as config_module  # noqa: E402


def _config() -> dict:
    return load_config(require_resolved_profile=True)


def _valid_recipe() -> TrainingRecipe:
    return TrainingRecipe(
        output_dir="/tmp/adapter",
        rank=16,
        alpha=32,
        dropout=0.05,
        learning_rate=5e-5,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        data_parallel_replicas=4,
        expected_effective_batch_episodes=64,
        seed=1,
        data_seed=1,
        optimizer="adamw_torch",
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        scheduler="cosine",
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        gradient_checkpointing=False,
        logging_steps=10,
    )


def test_visual_profile_is_preselected_and_auditable() -> None:
    config = load_config(require_resolved_profile=True)
    visual = config["visual_profile_selection"]
    assert selected_visual_profile(config) == {
        "condition_id": "r896__salient__operational",
        "resolution": 896,
        "renderer": "salient",
        "prompt": "operational",
    }
    assert visual["reported_upstream_result"] == {
        "condition_id": "r896__salient__operational",
        "task": "static_single_frame_state_readout",
        "metric": "full_exact",
        "percent": 88.9,
        "precision": "one_decimal_percentage_point",
        "reported_as_best_among_compared_conditions": True,
        "statistical_significance_claim": False,
        "source_artifact_in_package": False,
        "local_reverification_status": (
            "not_recomputed_without_the_upstream_result_artifact"
        ),
    }


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("selected_condition_id", "r448__legacy__legacy", "frozen visual"),
        ("selection_basis", "manual", "selection basis"),
        ("reselection_within_protocol_allowed", True, "provenance"),
    ],
)
def test_visual_profile_decision_cannot_be_reselected(
    field: str,
    value: object,
    error: str,
) -> None:
    config = load_config()
    config["visual_profile_selection"][field] = value
    with pytest.raises(ConfigError, match=error):
        validate_config(config, require_resolved_profile=True)


def test_reported_visual_result_cannot_be_silently_rewritten() -> None:
    config = load_config()
    config["visual_profile_selection"]["reported_upstream_result"][
        "percent"
    ] = 89.0
    with pytest.raises(ConfigError, match="reported upstream"):
        validate_config(config, require_resolved_profile=True)


def test_thinking_answer_is_not_repaired() -> None:
    raw = 'reasoning\n</think>\n{"switch_mapping":"same_color","door_response":"toggle"}'
    assert final_answer_text(raw, thinking=True) == (
        '{"switch_mapping":"same_color","door_response":"toggle"}'
    )
    assert final_answer_text("unfinished reasoning", thinking=True) == ""
    assert final_answer_text(" raw ", thinking=False) == " raw "


def test_scored_answer_is_bound_to_raw_generation() -> None:
    valid = (
        '{"switch_mapping":"same_color","door_response":"toggle"}'
    )
    _validate_answer_binding(
        {
            "raw_text": valid,
            "answer_text": valid,
            "thinking": False,
        },
        label="thinking-off",
    )
    with pytest.raises(ValueError, match="frozen extraction"):
        _validate_answer_binding(
            {
                "raw_text": "not-json",
                "answer_text": valid,
                "thinking": False,
            },
            label="thinking-off",
        )

    reasoning = f"private reasoning\n</think>\n{valid}"
    _validate_answer_binding(
        {
            "raw_text": reasoning,
            "answer_text": valid,
            "thinking": True,
        },
        label="thinking-on",
    )
    with pytest.raises(ValueError, match="frozen extraction"):
        _validate_answer_binding(
            {
                "raw_text": reasoning,
                "answer_text": "not-json",
                "thinking": True,
            },
            label="thinking-on",
        )


def test_generation_accounting_is_bound_to_registered_input_and_budget() -> None:
    config = _config()
    greedy = {
        "episode_id": "ep-1",
        "frame_content_sha256": ["a" * 64, "b" * 64],
        "expected_image_count": 2,
        "processor_image_count": 2,
        "prompt_token_count": 100,
        "generated_token_count": 64,
        "thinking": False,
        "seed": config["bare_evaluation"]["matched_primary"]["seed"],
        "effective_sampling_seed": None,
    }
    _validate_generation_accounting(greedy, config=config, label="greedy")
    missing_image = dict(greedy, processor_image_count=1)
    with pytest.raises(ValueError, match="image accounting"):
        _validate_generation_accounting(
            missing_image,
            config=config,
            label="greedy",
        )

    thinking_seed = config["bare_evaluation"]["native_thinking_reference"][
        "seeds"
    ][0]
    sampled = dict(
        greedy,
        thinking=True,
        seed=thinking_seed,
        generated_token_count=2112,
        effective_sampling_seed=episode_sampling_seed(
            thinking_seed,
            "ep-1",
        ),
    )
    _validate_generation_accounting(sampled, config=config, label="sampled")
    over_budget = dict(sampled, generated_token_count=2113)
    with pytest.raises(ValueError, match="generation budget"):
        _validate_generation_accounting(
            over_budget,
            config=config,
            label="sampled",
        )


def test_per_episode_sampling_seed_is_repeatable_and_sharding_invariant() -> None:
    assert episode_sampling_seed(7, "ep-a") == episode_sampling_seed(7, "ep-a")
    assert episode_sampling_seed(7, "ep-a") != episode_sampling_seed(7, "ep-b")
    assert episode_sampling_seed(7, "ep-a") != episode_sampling_seed(8, "ep-a")


def test_adapter_fingerprint_covers_only_identity_files(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"weights-v1")
    first = adapter_artifact_sha256(tmp_path)
    (tmp_path / "optimizer.pt").write_bytes(b"ignored")
    assert adapter_artifact_sha256(tmp_path) == first
    weights.write_bytes(b"weights-v2")
    assert adapter_artifact_sha256(tmp_path) != first


def test_inference_mode_cannot_silently_swap_base_and_adapter() -> None:
    config = _config()
    final_seed = int(config["lora"]["final_training_seeds"][0])
    _validate_inference_mode(
        config,
        mode="lora-off",
        adapter_path="/registered/adapter",
        seed=final_seed,
    )
    with pytest.raises(ValueError, match="requires --adapter-path"):
        _validate_inference_mode(
            config,
            mode="lora-off",
            adapter_path=None,
            seed=final_seed,
        )
    with pytest.raises(ValueError, match="without an adapter"):
        _validate_inference_mode(
            config,
            mode="bare-off",
            adapter_path="/wrong/adapter",
            seed=None,
        )
    with pytest.raises(ValueError, match="registered thinking seeds"):
        _validate_inference_mode(
            config,
            mode="bare-on",
            adapter_path=None,
            seed=123,
        )


def test_adapter_training_identity_distinguishes_final_and_epoch_snapshot(
    tmp_path: Path,
) -> None:
    setup = {
        "recipe": {
            "seed": 11,
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "learning_rate": 5e-5,
            "num_train_epochs": 3,
        },
        "experiment_training_mode": "tuning",
        "protocol_id": "protocol",
        "model_id": "model",
        "revision": "revision",
        "visual_condition_id": "visual",
        "resolved_config_sha256": "a" * 64,
        "selection_record_sha256": None,
    }
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "training_setup.json").write_text(
        json.dumps(setup),
        encoding="utf-8",
    )
    final_identity = _adapter_training_identity(run_dir)
    assert final_identity["epoch"] == 3
    assert final_identity["training_mode"] == "tuning"

    checkpoint = run_dir / "checkpoint-10"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"epoch": 1.0}),
        encoding="utf-8",
    )
    snapshot_identity = _adapter_training_identity(checkpoint)
    assert snapshot_identity["epoch"] == 1
    assert snapshot_identity["schedule_horizon_epochs"] == 3
    assert (
        snapshot_identity["training_setup_sha256"]
        == final_identity["training_setup_sha256"]
    )

    incomplete = run_dir / "checkpoint-20"
    incomplete.mkdir()
    with pytest.raises(ValueError, match="trainer_state.json"):
        _adapter_training_identity(incomplete)


def test_epoch_checkpoints_are_complete_and_output_directory_is_fresh(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    output.mkdir()
    _require_fresh_training_output(output)
    setup = {
        "recipe": {
            "seed": 11,
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "learning_rate": 5e-5,
            "num_train_epochs": 3,
        },
        "experiment_training_mode": "tuning",
        "prompt_bundle_sha256": prompt_bundle_sha256(),
    }
    (output / "training_setup.json").write_text(
        json.dumps(setup),
        encoding="utf-8",
    )
    for epoch in (1, 2, 3):
        checkpoint = output / f"checkpoint-{epoch * 10}"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text(
            json.dumps({"epoch": float(epoch)}),
            encoding="utf-8",
        )
        (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
        (checkpoint / "adapter_model.safetensors").write_bytes(
            f"epoch-{epoch}".encode("utf-8")
        )
    records = _checkpoint_records(output, expected_epochs=[1, 2, 3])
    assert set(records) == {"1", "2", "3"}
    assert records["2"]["training_identity"]["epoch"] == 2
    (output / "epoch_checkpoints.json").write_text(
        json.dumps(
            {
                "schedule_horizon_epochs": 3,
                "checkpoints": records,
            }
        ),
        encoding="utf-8",
    )
    checkpoint_identity = _adapter_training_identity(
        output / "checkpoint-20"
    )
    assert len(
        _attest_adapter_checkpoint(
            output / "checkpoint-20",
            training_identity=checkpoint_identity,
        )
    ) == 64
    (output / "checkpoint-20" / "adapter_model.safetensors").write_bytes(
        b"tampered"
    )
    with pytest.raises(ValueError, match="checkpoint record"):
        _attest_adapter_checkpoint(
            output / "checkpoint-20",
            training_identity=checkpoint_identity,
        )
    with pytest.raises(ValueError, match="not empty"):
        _require_fresh_training_output(output)


def test_rgb_and_oracle_share_one_rule_semantics_block() -> None:
    config = _config()
    shared = (PACKAGE_ROOT / "prompts" / "rule_task.txt").read_text(
        encoding="utf-8"
    ).strip()
    rgb = rule_prompt_text(config)
    oracle = symbolic_history_text(
        {
            "world_spec": {},
            "states": [{}],
            "actions": [],
        }
    )
    assert shared in rgb
    assert shared in oracle
    assert len(prompt_bundle_sha256()) == 64
    legacy = (PACKAGE_ROOT / "prompts" / "visual_legacy.txt").read_text(
        encoding="utf-8"
    )
    operational = (
        PACKAGE_ROOT / "prompts" / "visual_operational.txt"
    ).read_text(encoding="utf-8")
    assert rgb.startswith(operational.strip())
    assert not rgb.startswith(legacy.strip())
    assert "A solid colored door tile is closed" in legacy
    assert "dark vertical bars" not in legacy
    assert "dark\n  vertical bars" in operational


def test_config_locks_the_complete_prompt_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied_root = tmp_path / "package"
    shutil.copytree(PACKAGE_ROOT / "prompts", copied_root / "prompts")
    monkeypatch.setattr(config_module, "PACKAGE_ROOT", copied_root)
    config = _config()
    validate_config(config, require_resolved_profile=True)

    rule_prompt = copied_root / "prompts" / "rule_task.txt"
    rule_prompt.write_text(
        rule_prompt.read_text(encoding="utf-8") + "\nUnregistered hint.\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="prompt/output"):
        validate_config(config, require_resolved_profile=True)


def test_visible_image_is_reverified_from_bytes_before_model_use(
    tmp_path: Path,
) -> None:
    image_bytes = b"synthetic-png-for-identity-test"
    digest = hashlib.sha256(image_bytes).hexdigest()
    images = tmp_path / "images"
    images.mkdir()
    image_path = images / f"{digest}.png"
    image_path.write_bytes(image_bytes)
    record = {
        "input": {
            "frame_paths": [f"images/{digest}.png"],
            "actions": [],
        }
    }
    assert _verified_frame_hashes(record, tmp_path) == [digest]
    image_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="content address"):
        _verified_frame_hashes(record, tmp_path)


def test_formal_artifact_requires_one_attempt_row_per_request() -> None:
    labels = [{"episode_id": "a"}, {"episode_id": "b"}]
    _require_complete_attempt_rows(
        [{"episode_id": "a"}, {"episode_id": "b"}],
        labels,
        label="panel",
    )
    with pytest.raises(ValueError, match="incomplete execution artifact"):
        _require_complete_attempt_rows(
            [{"episode_id": "a"}],
            labels,
            label="panel",
        )


def test_derived_receipt_binds_its_source_prediction_artifact(
    tmp_path: Path,
) -> None:
    config = _config()
    artifact = tmp_path / "derived.jsonl"
    artifact.write_text("{}\n", encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    audit_identity = {"audit_report_sha256": "c" * 64}
    source = {"main_prediction_rows": "a" * 64}
    _write_derived_receipt(
        receipt,
        root=tmp_path,
        relative_paths=("derived.jsonl",),
        config=config,
        dataset_audit_identity=audit_identity,
        source_artifact_sha256=source,
    )
    assert len(
        _require_derived_receipt(
            receipt,
            root=tmp_path,
            relative_paths=("derived.jsonl",),
            config=config,
            dataset_audit_identity=audit_identity,
            source_artifact_sha256=source,
        )
    ) == 64
    with pytest.raises(ValueError, match="receipt"):
        _require_derived_receipt(
            receipt,
            root=tmp_path,
            relative_paths=("derived.jsonl",),
            config=config,
            dataset_audit_identity=audit_identity,
            source_artifact_sha256={"main_prediction_rows": "b" * 64},
        )


def test_lora_initialization_seed_reaches_all_available_rngs(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []

    class FakeNumpy:
        class random:
            @staticmethod
            def seed(value: int) -> None:
                calls.append(("numpy", value))

    class FakeCuda:
        @staticmethod
        def manual_seed_all(value: int) -> None:
            calls.append(("cuda", value))

    class FakeTorch:
        cuda = FakeCuda()

        @staticmethod
        def manual_seed(value: int) -> None:
            calls.append(("torch", value))

    class FakeTransformers:
        @staticmethod
        def set_seed(value: int) -> None:
            calls.append(("transformers", value))

    modules = {
        "numpy": FakeNumpy(),
        "torch": FakeTorch(),
        "transformers": FakeTransformers(),
    }
    monkeypatch.setattr(
        training_module.importlib,
        "import_module",
        lambda name: modules[name],
    )
    audit = seed_training_initialization(17)
    assert audit == {
        "seed": 17,
        "python_random": True,
        "numpy": True,
        "torch_cpu": True,
        "torch_cuda_all": True,
        "transformers_set_seed": True,
    }
    assert calls == [
        ("numpy", 17),
        ("torch", 17),
        ("cuda", 17),
        ("transformers", 17),
    ]


def test_formal_config_rejects_silent_sample_size_change() -> None:
    config = _config()
    changed = deepcopy(config)
    changed["data"]["splits"]["train"]["groups"] -= 1
    changed["data"]["splits"]["train"]["episodes"] -= 4
    with pytest.raises(ConfigError, match="formal split contract"):
        validate_config(changed)


def test_formal_config_rejects_silent_seed_or_decoding_change() -> None:
    config = _config()
    changed_seed = deepcopy(config)
    changed_seed["data"]["seeds"]["train"] += 1
    with pytest.raises(ConfigError, match="seeds changed"):
        validate_config(changed_seed)

    changed_decoding = deepcopy(config)
    changed_decoding["bare_evaluation"]["matched_primary"]["do_sample"] = True
    with pytest.raises(ConfigError, match="bare decoding"):
        validate_config(changed_decoding)


def test_formal_config_rejects_environment_generator_divergence() -> None:
    config = _config()
    changed_grid = deepcopy(config)
    changed_grid["task"]["grid_size"] = 8
    with pytest.raises(ConfigError, match="environment contract"):
        validate_config(changed_grid)

    changed_actions = deepcopy(config)
    changed_actions["task"]["actions"] = ["INTERACT"]
    with pytest.raises(ConfigError, match="environment contract"):
        validate_config(changed_actions)


def test_protocol_lock_rejects_unchecked_metadata_drift() -> None:
    config = _config()
    changed = deepcopy(config)
    changed["research_question"] = "A different experiment."
    with pytest.raises(ConfigError, match="protocol lock"):
        validate_config(changed)


def test_effective_batch_is_topology_neutral_but_exact() -> None:
    recipe = _valid_recipe()
    recipe.validate()
    invalid = replace(recipe, data_parallel_replicas=3)
    with pytest.raises(TrainingCompatibilityError, match="effective batch"):
        invalid.validate()

    class Accelerator:
        num_processes = 4
        dataloader_config = type(
            "DataloaderConfig",
            (),
            {"split_batches": False},
        )()

    trainer = type("Trainer", (), {"accelerator": Accelerator()})()
    audit = audit_runtime_effective_batch(trainer, recipe)
    assert audit["global_effective_batch_episodes"] == 64
    Accelerator.num_processes = 1
    with pytest.raises(TrainingCompatibilityError, match="launched Trainer"):
        audit_runtime_effective_batch(trainer, recipe)


def test_environment_kwargs_cannot_change_scientific_training_fields() -> None:
    class FakeTRL:
        class SFTConfig:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

    recipe = _valid_recipe()
    config = _build_sft_config(
        trl=FakeTRL(),
        recipe=recipe,
        environment_sft_kwargs={"dataloader_num_workers": 4},
    )
    assert config.kwargs["dataloader_num_workers"] == 4
    assert config.kwargs["max_steps"] == -1
    assert config.kwargs["completion_only_loss"] is True
    assert audit_resolved_trainer_args(config, recipe)["status"] == "PASS"
    with pytest.raises(
        TrainingCompatibilityError,
        match="non-environment field",
    ):
        _build_sft_config(
            trl=FakeTRL(),
            recipe=recipe,
            environment_sft_kwargs={"max_steps": 1},
        )
    assert audit_deepspeed_config(
        {
            "train_batch_size": "auto",
            "gradient_accumulation_steps": "auto",
            "bf16": {"enabled": "auto"},
            "fp16": {"enabled": False},
        }
    )["enabled"] is True
    with pytest.raises(TrainingCompatibilityError, match="redefine"):
        audit_deepspeed_config({"optimizer": {"type": "AdamW"}})
    with pytest.raises(TrainingCompatibilityError, match="must be omitted"):
        audit_deepspeed_config({"train_batch_size": 128})
    assert audit_accelerator_config({"split_batches": False})["enabled"] is True
    with pytest.raises(TrainingCompatibilityError, match="split_batches"):
        audit_accelerator_config({"split_batches": True})
    with pytest.raises(TrainingCompatibilityError, match="gradient accumulation"):
        audit_accelerator_config(
            {"gradient_accumulation_kwargs": {"num_steps": 2}}
        )
    _validate_reference_training_load_kwargs({"device_map": "auto"})
    with pytest.raises(ValueError, match="true data-parallel group"):
        _validate_reference_training_load_kwargs({"tp_plan": "auto"})


def test_loader_kwargs_and_full_processor_interface_are_frozen() -> None:
    validate_environment_loader_kwargs(
        load_kwargs={"device_map": "auto"},
        processor_kwargs={"local_files_only": True},
    )
    with pytest.raises(ModelAdapterError, match="non-environment"):
        validate_environment_loader_kwargs(
            load_kwargs={"subfolder": "other-checkpoint"},
            processor_kwargs={},
        )
    with pytest.raises(ModelAdapterError, match="visual preprocessing"):
        validate_environment_loader_kwargs(
            load_kwargs={},
            processor_kwargs={"size": {"longest_edge": 224}},
        )

    class ImageProcessor:
        def to_dict(self):
            return {"size": {"longest_edge": 448}, "do_resize": True}

    class Tokenizer:
        chat_template = "template-a"
        special_tokens_map = {"eos_token": "<eos>"}
        all_special_ids = [2]
        model_input_names = ["input_ids", "attention_mask"]
        padding_side = "left"
        truncation_side = "right"
        model_max_length = 4096

        def __len__(self):
            return 3

        @staticmethod
        def get_vocab():
            return {"a": 0, "b": 1, "<eos>": 2}

        @staticmethod
        def get_added_vocab():
            return {}

    class Processor:
        image_processor = ImageProcessor()
        tokenizer = Tokenizer()
        chat_template = "processor-template"

    first = processor_interface_sha256(Processor())
    Processor.tokenizer.chat_template = "template-b"
    second = processor_interface_sha256(Processor())
    assert first != second


def test_formal_dataset_receipt_and_canonical_labels_are_exact(
    tmp_path: Path,
) -> None:
    config = _config()
    for relative in registered_manifest_paths():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    summary = {
        "protocol_id": config["protocol_id"],
        "resolved_config_sha256": hashlib.sha256(
            canonical_json(config).encode("utf-8")
        ).hexdigest(),
        "formal": True,
        "selected_visual_profile": selected_visual_profile(config),
    }
    (tmp_path / "dataset_summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )
    report = {
        "status": "PASS",
        "formal": True,
        "protocol_id": config["protocol_id"],
        "resolved_config_sha256": summary["resolved_config_sha256"],
        "selected_visual_profile": summary["selected_visual_profile"],
        "dataset_summary_sha256": hashlib.sha256(
            canonical_json(summary).encode("utf-8")
        ).hexdigest(),
        "registered_manifest_sha256": {
            relative: hashlib.sha256((tmp_path / relative).read_bytes()).hexdigest()
            for relative in registered_manifest_paths()
        },
    }
    (tmp_path / "audit_report.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )
    identity = _require_audited_formal_dataset(tmp_path, config=config)
    assert len(identity["audit_report_sha256"]) == 64
    canonical_path = tmp_path / "scorer_only" / "dev.jsonl"
    _require_canonical_labels(
        [{}],
        canonical_path=canonical_path,
        label="dev",
    )
    with pytest.raises(ValueError, match="canonical manifest"):
        _require_canonical_labels(
            [{"changed": True}],
            canonical_path=canonical_path,
            label="dev",
        )
    canonical_path.write_text('{"changed":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="changed after"):
        _require_audited_formal_dataset(tmp_path, config=config)


def test_formal_label_denominators_cannot_be_truncated() -> None:
    config = _config()
    targets = list(config["task"]["rule_configs"].values())
    labels = [
        {
            "episode_id": f"ep-{group}-{rule}",
            "scenario_group_id": f"group-{group}",
            "root_family_id": f"root-{group}",
            "split": "calibration",
            "input_sha256": "a" * 64,
            "target": target,
        }
        for group in range(config["data"]["splits"]["calibration"]["groups"])
        for rule, target in enumerate(targets)
    ]
    _validate_registered_rule_labels(
        labels,
        config=config,
        cross_episode=False,
    )
    invalid_sha = deepcopy(labels)
    invalid_sha[0]["input_sha256"] = "z" * 64
    with pytest.raises(ValueError, match="input fingerprint"):
        _validate_registered_rule_labels(
            invalid_sha,
            config=config,
            cross_episode=False,
        )
    with pytest.raises(ValueError, match="denominator"):
        _validate_registered_rule_labels(
            labels[:-4],
            config=config,
            cross_episode=False,
        )

    contexts = config["diagnostics"]["rule_use"]["contexts"]
    rule_use_labels = [
        {
            "request_id": f"r-{group}-{episode}-{probe}-{context}",
            "scenario_group_id": f"group-{group}",
            "root_family_id": f"root-{group}",
            "episode_id": f"ep-{group}-{episode}",
            "context": context,
            "input_sha256": "b" * 64,
            "source_prediction_rows_sha256": "d" * 64,
            "expected_model_identity": {"seed": 1},
        }
        for group in range(config["diagnostics"]["rule_use"]["groups"])
        for episode in range(4)
        for probe in range(config["diagnostics"]["rule_use"]["probes_per_episode"])
        for context in contexts
    ]
    _validate_registered_rule_use_labels(rule_use_labels, config=config)
    with pytest.raises(ValueError, match="denominator"):
        _validate_registered_rule_use_labels(
            rule_use_labels[:-1],
            config=config,
        )

    retention_labels = [
        {
            "scene_id": f"scene-{layout}-{agent}-{red}-{blue}",
            "target": {
                "agent_on_switch": agent,
                "red_door": red,
                "blue_door": blue,
            },
            "input_sha256": "c" * 64,
        }
        for layout in range(config["data"]["static_retention"]["layouts"])
        for agent in ("red", "blue", "none")
        for red in ("open", "closed")
        for blue in ("open", "closed")
    ]
    _validate_registered_retention_labels(retention_labels, config=config)
    with pytest.raises(ValueError, match="denominator"):
        _validate_registered_retention_labels(
            retention_labels[:-1],
            config=config,
        )


def test_actual_training_collator_preflight_checks_images_and_mask(
    monkeypatch,
) -> None:
    class FakeTensor:
        def __init__(self, value) -> None:
            self.value = value

        def tolist(self):
            return self.value

    class FakeDataset:
        def __getitem__(self, index: int):
            assert index == 0
            return {"row": "first"}

    class FakeTrainer:
        train_dataset = FakeDataset()

        @staticmethod
        def data_collator(rows):
            assert rows == [{"row": "first"}]
            return {
                "labels": FakeTensor([[-100, -100, 10, 11]]),
                "input_ids": FakeTensor([[1, 2, 10, 11]]),
                "image_grid_thw": FakeTensor([[1, 2, 3], [1, 2, 3]]),
                "pixel_values": FakeTensor([[0.1], [0.2]]),
            }

    class FakeTorch:
        @staticmethod
        def equal(left, right):
            return left.tolist() == right.tolist()

    monkeypatch.setattr(
        training_module.importlib,
        "import_module",
        lambda name: FakeTorch() if name == "torch" else None,
    )
    expected_prefix = {
        "input_ids": FakeTensor([[1, 2]]),
        "image_grid_thw": FakeTensor([[1, 2, 3], [1, 2, 3]]),
        "pixel_values": FakeTensor([[0.1], [0.2]]),
    }
    expected_full = {
        "input_ids": FakeTensor([[1, 2, 10, 11]]),
        "image_grid_thw": FakeTensor([[1, 2, 3], [1, 2, 3]]),
        "pixel_values": FakeTensor([[0.1], [0.2]]),
    }
    audit = audit_first_training_batch(
        trainer=FakeTrainer(),
        expected_prefix=expected_prefix,
        expected_full=expected_full,
        expected_image_count=2,
    )
    assert audit["observed_image_count"] == 2
    assert audit["masked_inference_prefix_token_count"] == 2
    with pytest.raises(TrainingCompatibilityError, match="image count"):
        audit_first_training_batch(
            trainer=FakeTrainer(),
            expected_prefix=expected_prefix,
            expected_full=expected_full,
            expected_image_count=3,
        )
