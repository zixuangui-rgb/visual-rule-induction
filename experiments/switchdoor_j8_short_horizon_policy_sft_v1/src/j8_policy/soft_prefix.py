"""Assemble leak-free JEPA soft-prefix policy inputs for a causal LLM."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    import torch
    from torch import nn
    from torch.nn import functional
except ImportError as exc:  # pragma: no cover - installed on the execution server
    raise RuntimeError("J8 soft-prefix assembly requires PyTorch") from exc

from . import CANONICAL_ACTIONS, ContractError, require_canonical_actions
from .projector import LatentResamplerProjector

FRAME_PLACEHOLDER = "<|j8_latent_frame|>"


@dataclass(frozen=True)
class PolicyPrefixSample:
    """Exactly the information exposed to the policy interface.

    ``sample_id`` is retained for artifact pairing but is never rendered.  The
    target is appended only as assistant labels during SFT and is never part of
    the prompt.  Query frames are the complete *observed* trajectory
    ``Q0,a0,...,Qt`` shared by both arms.
    """

    sample_id: str
    system_prompt: str
    task_instruction: str
    support_frames: tuple[Any, Any, Any]
    support_actions: tuple[str, str]
    query_frames: tuple[Any, ...]
    query_actions: tuple[str, ...]
    branch_frames: Mapping[str, Any]
    target_action: str | None = None

    def validate(self) -> None:
        if not self.sample_id:
            raise ContractError("sample_id is empty")
        if not self.system_prompt.strip() or not self.task_instruction.strip():
            raise ContractError("public prompts must be non-empty")
        if len(self.support_frames) != 3 or len(self.support_actions) != 2:
            raise ContractError("support must be H0,a0,H1,a1,H2")
        require_canonical_actions(self.support_actions, label="support_actions")
        if self.support_actions != ("INTERACT", "INTERACT"):
            raise ContractError("registered support actions must be INTERACT, INTERACT")
        if not self.query_frames or len(self.query_actions) + 1 != len(self.query_frames):
            raise ContractError("query must be the full Q0,a0,...,Qt history")
        require_canonical_actions(self.query_actions, label="query_actions")
        if tuple(self.branch_frames) != CANONICAL_ACTIONS:
            raise ContractError("branch frames must use canonical action order")
        if self.target_action is not None and self.target_action not in CANONICAL_ACTIONS:
            raise ContractError("target action is not canonical")

    @property
    def frames_in_render_order(self) -> tuple[Any, ...]:
        self.validate()
        return (
            *self.support_frames,
            *self.query_frames,
            *(self.branch_frames[action] for action in CANONICAL_ACTIONS),
        )


def policy_user_content(sample: PolicyPrefixSample) -> str:
    """Render public text plus placeholders, never internal labels or IDs."""

    sample.validate()
    lines = [
        "Support latent trajectory:",
        f"H0:\n{FRAME_PLACEHOLDER}",
        f"Observed action H0->H1: {sample.support_actions[0]}",
        f"H1:\n{FRAME_PLACEHOLDER}",
        f"Observed action H1->H2: {sample.support_actions[1]}",
        f"H2:\n{FRAME_PLACEHOLDER}",
        "",
        "Current observed query trajectory:",
        f"Q0:\n{FRAME_PLACEHOLDER}",
    ]
    for index, action in enumerate(sample.query_actions):
        lines.extend(
            (
                f"Observed action Q{index}->Q{index + 1}: {action}",
                f"Q{index + 1}:\n{FRAME_PLACEHOLDER}",
            )
        )
    lines.extend(("", "One-step latent branch for each possible next action:"))
    for action in CANONICAL_ACTIONS:
        lines.append(f"If next action is {action}:\n{FRAME_PLACEHOLDER}")
    lines.extend(
        (
            "",
            "Public task instruction:",
            sample.task_instruction.strip(),
            "",
            "Choose exactly one next action from: " + ", ".join(CANONICAL_ACTIONS),
            "Answer with only the canonical action string.",
        )
    )
    rendered = "\n".join(lines)
    if rendered.count(FRAME_PLACEHOLDER) != len(sample.frames_in_render_order):
        raise ContractError("rendered placeholder count differs from frame count")
    return rendered


class SoftPrefixPolicyLM(nn.Module):
    """Insert projected JEPA frames at placeholders in a normal chat prefix."""

    def __init__(
        self,
        *,
        base_model: Any,
        tokenizer: Any,
        projector: LatentResamplerProjector,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.projector = projector
        tokenizer.add_special_tokens({"additional_special_tokens": [FRAME_PLACEHOLDER]})
        placeholder_id = tokenizer.convert_tokens_to_ids(FRAME_PLACEHOLDER)
        if not isinstance(placeholder_id, int) or placeholder_id < 0:
            raise ContractError("tokenizer could not register latent placeholder")
        self.placeholder_id = placeholder_id

    @property
    def input_embeddings(self) -> Any:
        embeddings = self.base_model.get_input_embeddings()
        if embeddings is None:
            raise ContractError("base model does not expose input embeddings")
        return embeddings

    def _token_ids(self, text: str) -> list[int]:
        encoded = self.tokenizer(text, add_special_tokens=False)
        ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        if not isinstance(ids, list) or any(not isinstance(item, int) for item in ids):
            raise ContractError("tokenizer returned an unsupported representation")
        return ids

    def _prefix_ids(self, sample: PolicyPrefixSample) -> list[int]:
        messages = [
            {"role": "system", "content": sample.system_prompt},
            {"role": "user", "content": policy_user_content(sample)},
        ]
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError as exc:
            raise ContractError(
                "runtime chat template must explicitly preserve enable_thinking=False; "
                "adapt the server wrapper instead of silently changing the prompt"
            ) from exc
        return self._token_ids(rendered)

    def _target_ids(self, action: str) -> list[int]:
        if action not in CANONICAL_ACTIONS:
            raise ContractError("target/candidate action is not canonical")
        ids = self._token_ids(action)
        if not ids:
            raise ContractError("action tokenization is empty")
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and ids[-1] != eos:
            ids.append(eos)
        return ids

    def _replace_placeholders(
        self,
        prefix_ids: Sequence[int],
        projected_frames: Sequence[Any],
    ) -> Any:
        if sum(token_id == self.placeholder_id for token_id in prefix_ids) != len(
            projected_frames
        ):
            raise ContractError("placeholder/frame count differs")
        embeddings = self.input_embeddings
        embedding_parameter = next(embeddings.parameters())
        device = embedding_parameter.device
        pieces: list[Any] = []
        buffered_ids: list[int] = []

        def flush() -> None:
            if buffered_ids:
                ids = torch.tensor(buffered_ids, dtype=torch.long, device=device)
                pieces.append(embeddings(ids))
                buffered_ids.clear()

        frame_index = 0
        for token_id in prefix_ids:
            if token_id == self.placeholder_id:
                flush()
                pieces.append(
                    projected_frames[frame_index].to(
                        device=device,
                        dtype=embedding_parameter.dtype,
                    )
                )
                frame_index += 1
            else:
                buffered_ids.append(token_id)
        flush()
        if not pieces:
            raise ContractError("assembled prefix is empty")
        return torch.cat(pieces, dim=0)

    def assemble_batch(
        self,
        samples: Sequence[PolicyPrefixSample],
        *,
        include_targets: bool,
    ) -> dict[str, Any]:
        if not samples:
            raise ContractError("cannot assemble an empty batch")
        flat_frames: list[Any] = []
        frame_counts: list[int] = []
        for sample in samples:
            frames = sample.frames_in_render_order
            frame_counts.append(len(frames))
            flat_frames.extend(frames)
        projector_device = next(self.projector.parameters()).device
        frame_tensor = torch.stack([torch.as_tensor(frame) for frame in flat_frames], dim=0).to(
            device=projector_device
        )
        projected = self.projector(frame_tensor)
        frame_groups: list[list[Any]] = []
        cursor = 0
        for count in frame_counts:
            frame_groups.append(list(projected[cursor : cursor + count]))
            cursor += count

        embeddings = self.input_embeddings
        device = next(embeddings.parameters()).device
        sequences: list[Any] = []
        labels: list[Any] = []
        for sample, frame_group in zip(samples, frame_groups, strict=True):
            prefix = self._replace_placeholders(self._prefix_ids(sample), frame_group)
            if include_targets:
                if sample.target_action is None:
                    raise ContractError("training sample lacks target_action")
                target_ids = torch.tensor(
                    self._target_ids(sample.target_action),
                    dtype=torch.long,
                    device=device,
                )
                sequence = torch.cat((prefix, embeddings(target_ids)), dim=0)
                label = torch.cat(
                    (
                        torch.full((prefix.shape[0],), -100, dtype=torch.long, device=device),
                        target_ids,
                    )
                )
            else:
                sequence = prefix
                label = torch.full((prefix.shape[0],), -100, dtype=torch.long, device=device)
            sequences.append(sequence)
            labels.append(label)

        max_length = max(int(sequence.shape[0]) for sequence in sequences)
        hidden = int(sequences[0].shape[-1])
        batch_embeddings = torch.zeros(
            len(sequences),
            max_length,
            hidden,
            dtype=sequences[0].dtype,
            device=device,
        )
        attention_mask = torch.zeros(
            len(sequences), max_length, dtype=torch.long, device=device
        )
        batch_labels = torch.full(
            (len(sequences), max_length), -100, dtype=torch.long, device=device
        )
        for index, (sequence, label) in enumerate(zip(sequences, labels, strict=True)):
            length = int(sequence.shape[0])
            batch_embeddings[index, :length] = sequence
            attention_mask[index, :length] = 1
            batch_labels[index, :length] = label
        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        return {
            "inputs_embeds": batch_embeddings,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "labels": batch_labels,
        }

    def loss(
        self,
        samples: Sequence[PolicyPrefixSample],
        *,
        sample_weights: Sequence[float] | None = None,
    ) -> Any:
        batch = self.assemble_batch(samples, include_targets=True)
        labels = batch.pop("labels")
        outputs = self.base_model(**batch, use_cache=False, return_dict=True)
        shifted_logits = outputs.logits[:, :-1, :].float()
        shifted_labels = labels[:, 1:]
        mask = shifted_labels != -100
        if (mask.sum(dim=1) <= 0).any():
            raise ContractError("one or more training samples have no target tokens")
        safe_labels = shifted_labels.masked_fill(~mask, 0)
        token_loss = functional.cross_entropy(
            shifted_logits.reshape(-1, shifted_logits.shape[-1]),
            safe_labels.reshape(-1),
            reduction="none",
        ).reshape_as(safe_labels)
        per_sample = (token_loss * mask).sum(dim=1) / mask.sum(dim=1)
        if sample_weights is None:
            loss = per_sample.mean()
        else:
            if len(sample_weights) != len(samples):
                raise ContractError("sample weight count differs from batch")
            weights = torch.tensor(
                list(sample_weights), dtype=per_sample.dtype, device=per_sample.device
            )
            if not torch.isfinite(weights).all() or (weights <= 0).any():
                raise ContractError("sample weights must be finite and positive")
            # Callers provide epoch-normalized weights with global mean one.
            # Using the batch mean preserves root weighting across batches;
            # re-normalizing within each batch would silently change it.
            loss = (per_sample * weights).mean()
        if not torch.isfinite(loss):
            raise ContractError("base model returned a missing or non-finite loss")
        return loss

    def score_candidates(
        self,
        sample: PolicyPrefixSample,
        candidates: Sequence[str] = CANONICAL_ACTIONS,
    ) -> list[float]:
        if tuple(candidates) != CANONICAL_ACTIONS:
            raise ContractError("J8 evaluation requires all five canonical actions")
        sample.validate()
        clean = PolicyPrefixSample(
            sample_id=sample.sample_id,
            system_prompt=sample.system_prompt,
            task_instruction=sample.task_instruction,
            support_frames=sample.support_frames,
            support_actions=sample.support_actions,
            query_frames=sample.query_frames,
            query_actions=sample.query_actions,
            branch_frames=sample.branch_frames,
            target_action=None,
        )
        candidate_samples = [
            PolicyPrefixSample(**{**clean.__dict__, "target_action": action})
            for action in candidates
        ]
        self.eval()
        with torch.inference_mode():
            batch = self.assemble_batch(candidate_samples, include_targets=True)
            labels = batch.pop("labels")
            outputs = self.base_model(**batch, use_cache=False, return_dict=True)
            shifted_logits = outputs.logits[:, :-1, :]
            shifted_labels = labels[:, 1:]
            mask = shifted_labels != -100
            if (mask.sum(dim=1) <= 0).any():
                raise ContractError("candidate has no scored action tokens")
            token_log_probs = functional.log_softmax(shifted_logits.float(), dim=-1)
            safe_labels = shifted_labels.masked_fill(~mask, 0)
            gathered = token_log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
            scores = (gathered * mask).sum(dim=1) / mask.sum(dim=1)
            if not torch.isfinite(scores).all():
                raise ContractError("candidate score is non-finite")
        return [float(value) for value in scores.tolist()]


__all__ = [
    "FRAME_PLACEHOLDER",
    "PolicyPrefixSample",
    "SoftPrefixPolicyLM",
    "policy_user_content",
]
