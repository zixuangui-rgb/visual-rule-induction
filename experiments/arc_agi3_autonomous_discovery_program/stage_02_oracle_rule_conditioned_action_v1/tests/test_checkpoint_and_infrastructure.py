from __future__ import annotations

import copy
import sys
import tomllib
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from switchdoor_stage2_action.config import ContractError, canonical_config_path, load_config
from switchdoor_stage2_action.data import build_dataset
from switchdoor_stage2_action.evaluation import (
    InfrastructureEvaluationError,
    evaluate_decisions,
)
from switchdoor_stage2_action.latent_cache import verify_encoder_checkpoint
from switchdoor_stage2_action.models import (
    _is_registered_remote_source,
    _verified_local_snapshot_revision,
    build_compact_policy_from_config,
    build_qwen_policy_from_config,
)
from switchdoor_stage2_action.projector import LatentResamplerProjector
from switchdoor_stage2_action.registry import (
    _validate_compact_checkpoint_state,
    _validate_model_identity,
    _validate_qwen_checkpoint_state,
    build_implementation_identity,
)
from switchdoor_stage2_action.soft_prefix import SoftPrefixPolicyLM


class _ZeroLatents:
    def get_many(self, refs: tuple[str, ...]) -> np.ndarray:
        return np.zeros((len(refs), 49, 768), dtype=np.float32)


class _FailingPolicy:
    def eval(self) -> None:
        return None

    def score_candidates(self, _sample: object) -> dict[str, float]:
        raise RuntimeError("CUDA illegal memory access")


class _MalformedOutputPolicy:
    def eval(self) -> None:
        return None

    def score_candidates(self, _sample: object) -> dict[str, object]:
        return {
            "MOVE_UP": 0.0,
            "MOVE_DOWN": 0.0,
            "MOVE_LEFT": 0.0,
            "MOVE_RIGHT": 0.0,
            "INTERACT": None,
        }


class _ContractFailingPolicy:
    def eval(self) -> None:
        return None

    def score_candidates(self, _sample: object) -> dict[str, float]:
        raise ContractError("chat adapter is incompatible")


class _OldTokenizer:
    def apply_chat_template(self, *args, **kwargs):
        raise TypeError("enable_thinking is unsupported")


class _ChatTemplateHarness:
    tokenizer = _OldTokenizer()
    placeholder_id = 0
    _token_ids = SoftPrefixPolicyLM._token_ids
    _prefix_ids = SoftPrefixPolicyLM._prefix_ids


class _ChatTemplateFailingPolicy:
    def eval(self) -> None:
        return None

    def score_candidates(self, sample: object) -> dict[str, float]:
        _ChatTemplateHarness()._prefix_ids(sample)
        raise AssertionError("unreachable")


def _execution_identity() -> dict[str, str]:
    return {
        "checkpoint_sha256": "a" * 64,
        "prompt_sha256": "b" * 64,
        "implementation_identity_sha256": "c" * 64,
        "latent_manifest_sha256": "d" * 64,
    }


def test_backend_exception_aborts_evaluation_but_model_contract_failure_stays_in_denominator(
    tmp_path,
) -> None:
    config = load_config()
    record = build_dataset(
        config,
        split_limits={"preflight": 1, "train": 0, "dev": 0, "confirmation": 0},
    ).decisions[0]
    output = tmp_path / "results.jsonl"
    kwargs = {
        "records": (record,),
        "latents": _ZeroLatents(),
        "system_prompt": "Select one action.",
        "recipe_name": "qwen_full",
        "seed": int(config["training"]["seeds"][0]),
        "shuffle_seed": int(config["design"]["randomization"]["rule_shuffle_seed"]),
        "execution_identity": _execution_identity(),
        "output_path": output,
    }

    with pytest.raises(InfrastructureEvaluationError, match="unscorable"):
        evaluate_decisions(_FailingPolicy(), **kwargs)
    assert not output.exists()

    with pytest.raises(InfrastructureEvaluationError, match="unscorable"):
        evaluate_decisions(_ContractFailingPolicy(), **kwargs)
    assert not output.exists()

    with pytest.raises(InfrastructureEvaluationError, match="unscorable"):
        evaluate_decisions(_ChatTemplateFailingPolicy(), **kwargs)
    assert not output.exists()

    rows = evaluate_decisions(_MalformedOutputPolicy(), **kwargs)
    assert len(rows) == 1
    assert rows[0]["status"] == "MODEL_FAILURE"
    assert rows[0]["failure_type"] == "ModelOutputError"
    assert output.is_file()


def test_runtime_dependency_floor_and_local_model_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )
    runtime = set(metadata["project"]["optional-dependencies"]["runtime"])
    assert "transformers>=5.2" in runtime
    assert "peft>=0.18" in runtime

    config = load_config()
    model_id = config["language_model"]["model_id"]
    revision = config["language_model"]["revision"]
    snapshot = tmp_path / "models--Qwen--Qwen3.5-9B" / "snapshots" / revision
    snapshot.mkdir(parents=True)

    def resolve_snapshot(*, repo_id: str, revision: str, local_files_only: bool) -> str:
        assert repo_id == model_id
        assert revision == config["language_model"]["revision"]
        assert local_files_only is True
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=resolve_snapshot),
    )
    assert _verified_local_snapshot_revision(str(snapshot), model_id, revision) == revision
    arbitrary = tmp_path / "operator-attested-copy"
    arbitrary.mkdir()
    with pytest.raises(ContractError, match="registered repo/revision"):
        _verified_local_snapshot_revision(str(arbitrary), model_id, revision)

    monkeypatch.chdir(tmp_path)
    assert _is_registered_remote_source(model_id, model_id)
    repo_shaped_local = tmp_path / model_id
    repo_shaped_local.mkdir(parents=True)
    assert not _is_registered_remote_source(model_id, model_id)


def test_qwen_loader_rejects_identity_changing_runtime_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config()
    monkeypatch.chdir(tmp_path)
    runtime = {
        "language_model": {
            "path_or_id": config["language_model"]["model_id"],
            "dtype": "bfloat16",
            "load_kwargs": {
                "config": str(tmp_path / "forged-config"),
                "ignore_mismatched_sizes": True,
            },
        }
    }
    with pytest.raises(ContractError, match="unsupported identity-sensitive keys"):
        build_qwen_policy_from_config(
            runtime=runtime,
            config=config,
            initialization_seed=int(config["training"]["seeds"][0]),
        )


def test_formal_training_rejects_inputs_changed_during_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import switchdoor_stage2_action.cli as cli_module
    import switchdoor_stage2_action.evaluation as evaluation_module
    import switchdoor_stage2_action.identity as identity_module
    import switchdoor_stage2_action.training as training_module

    config = load_config()
    records_path = tmp_path / "train.jsonl"
    prompt_path = tmp_path / "prompt.txt"
    implementation_path = tmp_path / "server_adapter.py"
    records_path.write_text("{}\n", encoding="utf-8")
    prompt_path.write_text("Choose one action.", encoding="utf-8")
    implementation_path.write_text("# stable adapter\n", encoding="utf-8")
    record = types.SimpleNamespace(root_id="root", split="train", panel="mapping_direct")
    latent_adapter = types.SimpleNamespace(identity={"manifest_sha256": "d" * 64})

    monkeypatch.setattr(cli_module, "_records", lambda *args, **kwargs: [record])
    monkeypatch.setattr(cli_module, "_latent_adapter", lambda *args, **kwargs: latent_adapter)
    monkeypatch.setattr(cli_module, "_runtime", lambda *args, **kwargs: {})
    monkeypatch.setattr(cli_module, "_build_model", lambda *args, **kwargs: (object(), {}))
    monkeypatch.setattr(evaluation_module, "decision_samples", lambda *args, **kwargs: [])
    monkeypatch.setattr(identity_module, "trainable_state_sha256", lambda *args: "a" * 64)
    monkeypatch.setattr(
        training_module,
        "validate_formal_training_records",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(training_module, "build_optimizer", lambda *args, **kwargs: object())

    def mutate_inputs(**kwargs):
        records_path.write_text('{"changed":true}\n', encoding="utf-8")
        return {}

    monkeypatch.setattr(training_module, "train_reference", mutate_inputs)
    monkeypatch.setattr(
        training_module,
        "save_trainable_checkpoint",
        lambda **kwargs: pytest.fail("a changed-input checkpoint must not be saved"),
    )
    args = types.SimpleNamespace(
        records=str(records_path),
        prompt=str(prompt_path),
        implementation_files=[str(implementation_path)],
        latent_manifest="unused.json",
        runtime="unused.json",
        recipe="qwen_full",
        seed=int(config["training"]["seeds"][0]),
        micro_batch_size=1,
        output_dir=str(tmp_path / "checkpoint"),
    )
    with pytest.raises(ContractError, match="input bytes changed during execution"):
        cli_module._command_train(args, config)


def test_encoder_checkpoint_identity_is_recomputed_from_bytes(tmp_path: Path) -> None:
    config = copy.deepcopy(load_config())
    checkpoint = tmp_path / "vjepa.pt"
    checkpoint.write_bytes(b"registered encoder checkpoint")
    from switchdoor_stage2_action.config import sha256_file

    config["encoder"]["checkpoint_sha256"] = sha256_file(checkpoint)
    receipt = verify_encoder_checkpoint({"checkpoint": str(checkpoint)}, config)
    assert receipt["sha256"] == config["encoder"]["checkpoint_sha256"]
    checkpoint.write_bytes(b"different encoder checkpoint")
    with pytest.raises(ContractError, match="checkpoint bytes differ"):
        verify_encoder_checkpoint({"checkpoint": str(checkpoint)}, config)


def test_compact_checkpoint_must_strict_load_into_registered_config_builder() -> None:
    config = load_config()
    seed = int(config["training"]["seeds"][0])
    model = build_compact_policy_from_config(config, initialization_seed=seed)
    _validate_compact_checkpoint_state(model.state_dict(), seed=seed, config=config)

    with pytest.raises(ContractError, match="registered builder"):
        _validate_compact_checkpoint_state(
            {"not_a_registered_parameter": torch.zeros(1)},
            seed=seed,
            config=config,
        )


def _qwen_state_and_identity(
    config: dict[str, object],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, object]]:
    projector_config = config["projector"]
    assert isinstance(projector_config, dict)
    hidden_size = 32
    projector = LatentResamplerProjector(
        llm_hidden_size=hidden_size,
        latent_dim=int(projector_config["latent_dim"]),
        patch_count=int(projector_config["patch_count"]),
        soft_tokens_per_frame=int(projector_config["soft_tokens_per_frame"]),
        attention_heads=int(projector_config["attention_heads"]),
        mlp_width=int(projector_config["mlp_width"]),
        dropout=float(projector_config["dropout"]),
    )
    projector_state = dict(projector.state_dict())
    target = "model.layers.0.self_attn.q_proj"
    lora_state = {
        f"{target}.lora_A.default.weight": torch.zeros(16, hidden_size),
        f"{target}.lora_B.default.weight": torch.zeros(hidden_size, 16),
    }
    projector_names = sorted(f"projector.{name}" for name in projector_state)
    lora_names = sorted(f"base_model.{name}" for name in lora_state)
    language = config["language_model"]
    training = config["training"]
    assert isinstance(language, dict) and isinstance(training, dict)
    identity: dict[str, object] = {
        "registered_model_id": language["model_id"],
        "registered_revision": language["revision"],
        "initialization_seed": int(training["seeds"][0]),
        "scientific_state": ("frozen_base_embedding_lm_head_plus_projector_rank16_language_lora"),
        "runtime_source_mode": "registered_remote",
        "dtype": "bfloat16",
        "llm_hidden_size": hidden_size,
        "projector_contract": {
            field: projector_config[field]
            for field in (
                "latent_dim",
                "patch_count",
                "soft_tokens_per_frame",
                "attention_heads",
                "mlp_width",
                "dropout",
            )
        },
        "lora_targets": [target],
        "trainable_scope": {
            "lora_rank": 16,
            "projector_parameter_count": sum(
                parameter.numel() for parameter in projector.parameters()
            ),
            "lora_parameter_count": sum(tensor.numel() for tensor in lora_state.values()),
            "projector_parameter_names": projector_names,
            "lora_parameter_names": lora_names,
            "trainable_parameter_names": sorted(projector_names + lora_names),
        },
    }
    return projector_state, lora_state, identity


def test_qwen_checkpoint_names_shapes_and_counts_close_against_model_identity() -> None:
    config = load_config()
    projector_state, lora_state, identity = _qwen_state_and_identity(config)
    language = config["language_model"]
    full_attention_layers = set(language["full_attention_layers"])
    formal_targets = []
    for layer in range(int(language["num_hidden_layers"])):
        suffixes = ["gate_proj", "up_proj", "down_proj"]
        if layer in full_attention_layers:
            suffixes.extend(("q_proj", "k_proj", "v_proj", "o_proj"))
        formal_targets.extend(f"model.layers.{layer}.{suffix}" for suffix in suffixes)
    false_width_identity = copy.deepcopy(identity)
    false_width_identity["num_hidden_layers"] = int(language["num_hidden_layers"])
    false_width_identity["lora_targets"] = formal_targets
    with pytest.raises(ContractError, match="model/revision/trainable-scope"):
        _validate_model_identity(
            false_width_identity,
            family="qwen",
            seed=int(config["training"]["seeds"][0]),
            config=config,
        )
    _validate_qwen_checkpoint_state(
        projector_state=projector_state,
        lora_state=lora_state,
        identity=identity,
        config=config,
    )

    false_scope = copy.deepcopy(identity)
    false_scope["trainable_scope"]["lora_parameter_count"] += 1
    with pytest.raises(ContractError, match="trainable scope"):
        _validate_qwen_checkpoint_state(
            projector_state=projector_state,
            lora_state=lora_state,
            identity=false_scope,
            config=config,
        )

    truncated_projector = dict(projector_state)
    truncated_projector.pop(next(iter(truncated_projector)))
    with pytest.raises(ContractError, match="registered builder"):
        _validate_qwen_checkpoint_state(
            projector_state=truncated_projector,
            lora_state=lora_state,
            identity=identity,
            config=config,
        )


def test_implementation_identity_includes_shared_physics_and_ignores_paths(tmp_path) -> None:
    from visual_rule_baseline import core, renderer

    prompt = canonical_config_path().parent.parent / "prompts" / "action_policy.txt"
    identity = build_implementation_identity(prompt)
    paths = {row["path"] for row in identity["implementation_files"]}
    assert str(Path(core.__file__).resolve()) in paths
    assert str(Path(renderer.__file__).resolve()) in paths
    relocated_prompt = tmp_path / "relocated_prompt.txt"
    relocated_prompt.write_bytes(prompt.read_bytes())
    relocated = build_implementation_identity(relocated_prompt)
    assert relocated["prompt"]["path"] != identity["prompt"]["path"]
    assert relocated["aggregate_sha256"] == identity["aggregate_sha256"]
