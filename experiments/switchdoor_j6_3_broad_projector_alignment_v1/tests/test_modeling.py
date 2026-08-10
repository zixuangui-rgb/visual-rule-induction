from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from torch import nn

from j63_broad_alignment.modeling import (
    FRAME_PLACEHOLDER,
    PrefixSample,
    SoftPrefixCausalLM,
)
from j63_broad_alignment.projector import LatentResamplerProjector
from j63_broad_alignment.training import _batches


class FakeTokenizer:
    eos_token_id = 1

    def add_special_tokens(self, _: dict) -> int:
        return 1

    def convert_tokens_to_ids(self, token: str) -> int:
        assert token == FRAME_PLACEHOLDER
        return 250

    def apply_chat_template(self, messages, **_: object) -> str:
        return "\n".join(str(message["content"]) for message in messages)

    def __call__(self, text: str, **kwargs: object) -> dict:
        ids = []
        offsets = []
        cursor = 0
        while cursor < len(text):
            if text.startswith(FRAME_PLACEHOLDER, cursor):
                ids.append(250)
                offsets.append((cursor, cursor + len(FRAME_PLACEHOLDER)))
                cursor += len(FRAME_PLACEHOLDER)
            else:
                ids.append(ord(text[cursor]) % 200 + 2)
                offsets.append((cursor, cursor + 1))
                cursor += 1
        result = {"input_ids": ids}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = offsets
        return result


class FakeLM(nn.Module):
    def __init__(self, hidden: int = 12) -> None:
        super().__init__()
        self.embedding = nn.Embedding(256, hidden)
        self.head = nn.Linear(hidden, 256)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, inputs_embeds, attention_mask):
        del attention_mask
        return SimpleNamespace(logits=self.head(inputs_embeds))


def _model() -> SoftPrefixCausalLM:
    base = FakeLM()
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    projector = LatentResamplerProjector(
        latent_dim=8,
        llm_hidden_size=12,
        soft_tokens_per_frame=4,
        attention_heads=2,
        mlp_width=16,
        patch_count=49,
        max_history_frames=3,
    )
    return SoftPrefixCausalLM(
        base_model=base,
        tokenizer=FakeTokenizer(),
        projector=projector,
    )


def test_alignment_loss_updates_projector_but_not_frozen_lm() -> None:
    model = _model()
    sample = PrefixSample(
        sample_id="x",
        system_prompt="system",
        question="what changed?",
        frames=(torch.randn(49, 8), torch.randn(49, 8)),
        actions=("INTERACT",),
        target_text='{"answer":"open"}',
    )
    loss = model.per_example_nll((sample,))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in model.projector.parameters())
    assert all(parameter.grad is None for parameter in model.base_model.parameters())


def test_rule_loss_weights_only_two_semantic_values() -> None:
    model = _model()
    text = '{"switch_mapping":"same_color","door_response":"toggle"}'
    ids, weights = model._semantic_rule_ids_and_weights(text)
    assert len(ids) == len(weights)
    assert sum(weights) == pytest.approx(1.0)
    assert weights[-1] == 0.0


def test_paired_schedule_depends_on_ids_not_arm_targets() -> None:
    def samples(target: str):
        return [
            PrefixSample(
                sample_id=f"p{index}",
                system_prompt="s",
                question="q",
                frames=(torch.zeros(49, 8),),
                actions=(),
                target_text=target,
            )
            for index in range(12)
        ]

    _, narrow_hash = _batches(samples('"narrow"'), micro_batch_size=4, seed=7, epochs=2)
    _, broad_hash = _batches(samples('"broad"'), micro_batch_size=4, seed=7, epochs=2)
    assert narrow_hash == broad_hash
