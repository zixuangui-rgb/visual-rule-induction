from __future__ import annotations

import pytest

from j62_factor_balanced.common import ContractError

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional

from j62_factor_balanced.soft_prefix import PrefixSample, SoftPrefixCausalLM
from j62_factor_balanced.training import scheduler_total_steps


def test_semantic_loss_first_equalizes_tokens_inside_each_sample() -> None:
    logits = torch.tensor(
        [
            [[0.0, -4.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
            [[-4.0, 0.0], [-4.0, 0.0], [-4.0, 0.0], [0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    labels = torch.tensor(
        [
            [-100, 1, -100, -100],
            [-100, 1, 1, 1],
        ]
    )
    actual = SoftPrefixCausalLM._field_losses(logits, {"value": labels})["value"]
    shifted = labels[:, 1:]
    mask = shifted != -100
    safe = shifted.masked_fill(~mask, 0)
    per_token = functional.cross_entropy(
        logits[:, :-1].transpose(1, 2), safe, reduction="none"
    )
    expected = ((per_token * mask).sum(1) / mask.sum(1)).mean()
    token_weighted = per_token[mask].mean()
    assert actual == pytest.approx(float(expected))
    assert not torch.isclose(actual, token_weighted)


class _CrossingTokenizer:
    placeholder_id = 7

    def add_special_tokens(self, _value):
        return 1

    def convert_tokens_to_ids(self, _value):
        return self.placeholder_id

    def apply_chat_template(self, *_args, **_kwargs):
        return "<|j62_latent_frame|>"

    def __call__(self, text, *, return_offsets_mapping=False, **_kwargs):
        if not return_offsets_mapping:
            return {"input_ids": [self.placeholder_id]}
        # One token intentionally spans the opening quote and the first value
        # characters.  Such a token would mix JSON syntax into semantic loss.
        begin = text.index("same_color")
        response = text.index("open_only")
        return {
            "input_ids": [1, 2, 3],
            "offset_mapping": [
                (begin - 1, begin + 4),
                (begin + 4, begin + len("same_color")),
                (response, response + len("open_only")),
            ],
        }


class _EmbeddingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, 4)

    def get_input_embeddings(self):
        return self.embedding


class _NoExplicitThinkingTokenizer(_CrossingTokenizer):
    def apply_chat_template(
        self, _messages, *, tokenize, add_generation_prompt
    ):
        return "default-template-may-think"


def test_semantic_mask_rejects_token_crossing_json_value_boundary() -> None:
    model = SoftPrefixCausalLM(
        base_model=_EmbeddingModel(),
        tokenizer=_CrossingTokenizer(),
        projector=nn.Identity(),
    )
    sample = PrefixSample(
        sample_id="s0",
        system_prompt="system",
        user_content="<|j62_latent_frame|>",
        frames=(torch.zeros(1),),
        target_text=(
            '{"switch_mapping":"same_color","door_response":"open_only"}'
        ),
    )
    with pytest.raises(ContractError, match="crosses the switch_mapping value boundary"):
        model._assemble_from_projected(
            [sample],
            [[torch.zeros(1, 4)]],
            include_targets=True,
            semantic_fields=("switch_mapping", "door_response"),
        )


def test_chat_template_must_explicitly_bind_thinking_off() -> None:
    model = SoftPrefixCausalLM(
        base_model=_EmbeddingModel(),
        tokenizer=_NoExplicitThinkingTokenizer(),
        projector=nn.Identity(),
        enable_thinking=False,
    )
    with pytest.raises(ContractError, match="explicit enable_thinking"):
        model._prefix_ids("system", "user")


def test_stage_b_scheduler_keeps_five_epoch_horizon_after_early_selection() -> None:
    per_epoch = 9_216
    assert scheduler_total_steps(
        examples_per_epoch=per_epoch,
        global_effective_batch=32,
        horizon_epochs=5,
    ) == 1_440
