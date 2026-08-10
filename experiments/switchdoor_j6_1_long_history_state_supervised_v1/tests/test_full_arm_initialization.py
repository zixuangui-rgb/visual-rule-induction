from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from j61_long_history import training
from j61_long_history.common import ContractError
from j61_long_history.config import load_config

ROOT = Path(__file__).resolve().parents[1]


class _Tokenizer:
    def add_special_tokens(self, _: object) -> int:
        return 1

    def convert_tokens_to_ids(self, _: str) -> int:
        return 7


class _Base(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 24)

    def get_input_embeddings(self):
        return self.embedding


def test_full_recipes_start_from_identical_bridge_and_state_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(ROOT / "config" / "experiment.json")

    def load_base(_runtime, _config):
        return torch, object(), _Base(), _Tokenizer()

    def inject_lora(model, **_kwargs):
        # Deliberately consume RNG after bridge/head initialization.
        model.register_parameter("lora_mock", torch.nn.Parameter(torch.randn(5)))
        return model

    monkeypatch.setattr(training, "load_base_model", load_base)
    monkeypatch.setattr(
        training,
        "discover_language_linear_targets",
        lambda _model: {"language_root": "fake", "target_modules": ["fake.linear"]},
    )
    monkeypatch.setattr(training, "inject_lora", inject_lora)
    monkeypatch.setattr(
        training,
        "model_source_identity",
        lambda _runtime, _config: {"mode": "test", "revision": "test"},
    )

    states = []
    for arm in ("full_projector_only", "full_projector_plus_lora"):
        training.set_seed(91, torch)
        model, _ = training.build_soft_model(
            {}, config, arm=arm, stage="b", trainable=True
        )
        states.append(
            (
                {key: value.detach().clone() for key, value in model.projector.state_dict().items()},
                {key: value.detach().clone() for key, value in model.state_head.state_dict().items()},
            )
        )
    assert states[0][0].keys() == states[1][0].keys()
    assert states[0][1].keys() == states[1][1].keys()
    for left, right in zip(states[0][0].values(), states[1][0].values(), strict=True):
        assert torch.equal(left, right)
    for left, right in zip(states[0][1].values(), states[1][1].values(), strict=True):
        assert torch.equal(left, right)


def test_checkpoint_weight_manifest_detects_tampering(tmp_path: Path) -> None:
    (tmp_path / "projector.pt").write_bytes(b"projector-v1")
    manifest = training._weight_artifact_manifest(tmp_path)
    (tmp_path / "training_meta.json").write_text(
        json.dumps({"checkpoint_artifacts": manifest}),
        encoding="utf-8",
    )
    assert training.verify_checkpoint_artifacts(tmp_path) == manifest
    (tmp_path / "projector.pt").write_bytes(b"projector-v2")
    with pytest.raises(ContractError):
        training.verify_checkpoint_artifacts(tmp_path)


def test_frozen_lora_evaluation_rejects_missing_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_config(ROOT / "config" / "experiment.json")

    monkeypatch.setattr(
        training,
        "load_base_model",
        lambda _runtime, _config: (torch, object(), _Base(), _Tokenizer()),
    )
    monkeypatch.setattr(
        training,
        "discover_language_linear_targets",
        lambda _model: {"language_root": "fake", "target_modules": ["fake.linear"]},
    )
    with pytest.raises(ContractError, match="missing its trained LoRA"):
        training.build_soft_model(
            {},
            config,
            arm="full_projector_plus_lora",
            stage="b",
            trainable=False,
        )
