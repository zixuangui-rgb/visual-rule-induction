from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    import torch
    from torch import nn
    from torch.nn import functional
except ImportError as exc:  # pragma: no cover - installed on the execution server
    raise RuntimeError("soft-prefix assembly requires PyTorch") from exc

from .common import ContractError
from .projector import LatentResamplerProjector, ObservableStateHead

FRAME_PLACEHOLDER = "<|j61_latent_frame|>"


def state_user_content() -> str:
    return f"Latent observation:\n{FRAME_PLACEHOLDER}\nAnswer:"


def rule_user_content(actions: Sequence[str], frame_count: int) -> str:
    """Serialize an arbitrary registered history without exposing symbolic state."""

    if frame_count < 2 or len(actions) != frame_count - 1:
        raise ContractError("a rule history must have exactly one fewer action than frames")
    lines = ["Ordered latent history:"]
    for frame_index in range(frame_count):
        lines.extend((f"H{frame_index}:", FRAME_PLACEHOLDER))
        if frame_index < len(actions):
            lines.append(
                f"Action H{frame_index}->H{frame_index + 1}: {actions[frame_index]}"
            )
    lines.append("Answer:")
    return "\n".join(lines)


@dataclass(frozen=True)
class PrefixSample:
    sample_id: str
    system_prompt: str
    user_content: str
    frames: tuple[Any, ...]
    target_text: str | None = None
    actions: tuple[str, ...] = ()
    frame_state_targets: tuple[Mapping[str, Any], ...] = ()

    def validate(self) -> None:
        if not self.sample_id or not self.frames:
            raise ContractError("every sample needs an ID and at least one latent frame")
        if len(self.actions) != len(self.frames) - 1:
            raise ContractError("sample actions must have length frames-1")
        if self.frame_state_targets and len(self.frame_state_targets) != len(
            self.frames
        ):
            raise ContractError("state targets must align one-to-one with frames")


class SoftPrefixCausalLM(nn.Module):
    """Insert projected frame blocks at placeholders inside a normal chat prefix."""

    def __init__(
        self,
        *,
        base_model: Any,
        tokenizer: Any,
        projector: LatentResamplerProjector,
        state_head: ObservableStateHead | None,
        enable_thinking: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.projector = projector
        self.state_head = state_head
        self.enable_thinking = bool(enable_thinking)
        added = tokenizer.add_special_tokens(
            {"additional_special_tokens": [FRAME_PLACEHOLDER]}
        )
        placeholder_id = tokenizer.convert_tokens_to_ids(FRAME_PLACEHOLDER)
        if not isinstance(placeholder_id, int) or placeholder_id < 0:
            raise ContractError("tokenizer could not register the latent placeholder")
        self.placeholder_id = placeholder_id
        self.placeholder_was_added = bool(added)

    @property
    def input_embeddings(self) -> Any:
        embeddings = self.base_model.get_input_embeddings()
        if embeddings is None:
            raise ContractError("base model does not expose input embeddings")
        return embeddings

    def _prefix_ids(self, system_prompt: str, user_content: str) -> list[int]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        encoded = self.tokenizer(rendered, add_special_tokens=False)
        ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        if not isinstance(ids, list) or any(not isinstance(item, int) for item in ids):
            raise ContractError("tokenizer returned an unsupported prefix representation")
        return ids

    def _target_ids(self, text: str) -> list[int]:
        encoded = self.tokenizer(text, add_special_tokens=False)
        ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        if not isinstance(ids, list) or not ids:
            raise ContractError("target tokenization is empty or unsupported")
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and ids[-1] != eos:
            ids = [*ids, eos]
        return ids

    def _replace_placeholders(
        self, prefix_ids: Sequence[int], projected_frames: Sequence[Any]
    ) -> Any:
        count = sum(token_id == self.placeholder_id for token_id in prefix_ids)
        if count != len(projected_frames):
            raise ContractError(
                f"placeholder/frame count differs: {count} != {len(projected_frames)}"
            )
        pieces: list[Any] = []
        text_buffer: list[int] = []
        embeddings = self.input_embeddings
        device = next(embeddings.parameters()).device
        embedding_dtype = next(embeddings.parameters()).dtype

        def flush() -> None:
            if text_buffer:
                ids = torch.tensor(text_buffer, dtype=torch.long, device=device)
                pieces.append(embeddings(ids))
                text_buffer.clear()

        frame_index = 0
        for token_id in prefix_ids:
            if token_id == self.placeholder_id:
                flush()
                pieces.append(
                    projected_frames[frame_index].to(
                        device=device, dtype=embedding_dtype
                    )
                )
                frame_index += 1
            else:
                text_buffer.append(token_id)
        flush()
        if not pieces:
            raise ContractError("assembled prefix is empty")
        return torch.cat(pieces, dim=0)

    def _project_samples(
        self, samples: Sequence[PrefixSample]
    ) -> tuple[list[list[Any]], Any, tuple[Mapping[str, Any], ...]]:
        if not samples:
            raise ContractError("cannot project an empty batch")
        flat_frames: list[Any] = []
        frame_indices: list[int] = []
        incoming_actions: list[str] = []
        counts: list[int] = []
        flat_targets: list[Mapping[str, Any]] = []
        any_targets = False
        all_targets = True
        for sample in samples:
            sample.validate()
            count = len(sample.frames)
            counts.append(count)
            flat_frames.extend(sample.frames)
            frame_indices.extend(range(count))
            incoming_actions.extend(("START", *sample.actions))
            any_targets = any_targets or bool(sample.frame_state_targets)
            all_targets = all_targets and bool(sample.frame_state_targets)
            flat_targets.extend(sample.frame_state_targets)
        if any_targets and not all_targets:
            raise ContractError("a state-supervised batch cannot mix labeled/unlabeled samples")
        projector_device = next(self.projector.parameters()).device
        frame_tensor = torch.stack(
            [torch.as_tensor(frame) for frame in flat_frames], dim=0
        ).to(device=projector_device)
        conditioned, base = self.projector(
            frame_tensor,
            frame_indices=frame_indices,
            incoming_actions=incoming_actions,
            return_base=True,
        )
        per_sample_frames: list[list[Any]] = []
        cursor = 0
        for count in counts:
            per_sample_frames.append(
                [conditioned[index] for index in range(cursor, cursor + count)]
            )
            cursor += count
        return per_sample_frames, base, tuple(flat_targets)

    def _assemble_from_projected(
        self,
        samples: Sequence[PrefixSample],
        per_sample_frames: Sequence[Sequence[Any]],
        *,
        include_targets: bool,
    ) -> dict[str, Any]:
        sequences: list[Any] = []
        labels: list[Any] = []
        embeddings = self.input_embeddings
        device = next(embeddings.parameters()).device
        for sample, frame_tokens in zip(samples, per_sample_frames, strict=True):
            prefix_ids = self._prefix_ids(sample.system_prompt, sample.user_content)
            prefix = self._replace_placeholders(prefix_ids, frame_tokens)
            if include_targets:
                if sample.target_text is None:
                    raise ContractError("training sample lacks target_text")
                target_ids = self._target_ids(sample.target_text)
                target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)
                target_embeddings = embeddings(target_tensor)
                sequence = torch.cat((prefix, target_embeddings), dim=0)
                label = torch.cat(
                    (
                        torch.full(
                            (prefix.shape[0],), -100, dtype=torch.long, device=device
                        ),
                        target_tensor,
                    )
                )
            else:
                sequence = prefix
                label = torch.full(
                    (prefix.shape[0],), -100, dtype=torch.long, device=device
                )
            sequences.append(sequence)
            labels.append(label)

        max_length = max(int(sequence.shape[0]) for sequence in sequences)
        hidden = int(sequences[0].shape[-1])
        dtype = sequences[0].dtype
        batch_embeddings = torch.zeros(
            len(sequences), max_length, hidden, dtype=dtype, device=device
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

    def assemble_batch(
        self,
        samples: Sequence[PrefixSample],
        *,
        include_targets: bool,
    ) -> dict[str, Any]:
        projected, _, _ = self._project_samples(samples)
        return self._assemble_from_projected(
            samples, projected, include_targets=include_targets
        )

    def direct_state_loss(
        self, samples: Sequence[PrefixSample]
    ) -> tuple[Any, dict[str, Any]]:
        if self.state_head is None:
            raise ContractError("this model variant has no direct seven-field state head")
        _, base, targets = self._project_samples(samples)
        if not targets:
            raise ContractError("direct state training requires per-frame state targets")
        return self.state_head.loss(self.state_head(base), targets)

    def loss_components(
        self,
        samples: Sequence[PrefixSample],
        *,
        language_weight: float = 1.0,
        state_weight: float = 0.0,
    ) -> dict[str, Any]:
        if language_weight < 0.0 or state_weight < 0.0:
            raise ContractError("loss weights must be non-negative")
        if language_weight == 0.0 and state_weight == 0.0:
            raise ContractError("at least one loss component must be active")
        projected, base, targets = self._project_samples(samples)
        components: dict[str, Any] = {}
        total: Any | None = None
        if language_weight:
            batch = self._assemble_from_projected(
                samples, projected, include_targets=True
            )
            outputs = self.base_model(**batch, use_cache=False, return_dict=True)
            language_loss = getattr(outputs, "loss", None)
            if language_loss is None or not torch.isfinite(language_loss):
                raise ContractError("base model returned a missing/non-finite loss")
            components["language"] = language_loss
            total = language_weight * language_loss
        if state_weight:
            if self.state_head is None or not targets:
                raise ContractError("active state anchor requires state head and targets")
            state_loss, state_parts = self.state_head.loss(
                self.state_head(base), targets
            )
            components["state"] = state_loss
            components["state_fields"] = state_parts
            weighted = state_weight * state_loss
            total = weighted if total is None else total + weighted
        if total is None or not torch.isfinite(total):
            raise ContractError("joint loss is missing or non-finite")
        components["total"] = total
        return components

    def loss(self, samples: Sequence[PrefixSample]) -> Any:
        return self.loss_components(samples, language_weight=1.0)["total"]

    def state_logits(
        self, samples: Sequence[PrefixSample]
    ) -> tuple[dict[str, Any], tuple[Mapping[str, Any], ...]]:
        if self.state_head is None:
            raise ContractError("this model variant has no direct state head")
        _, base, targets = self._project_samples(samples)
        return self.state_head(base), targets

    def score_candidates(
        self, sample: PrefixSample, candidates: Sequence[str]
    ) -> list[float]:
        if not candidates:
            raise ContractError("candidate set is empty")
        sample.validate()
        self.eval()
        with torch.inference_mode():
            neutral = PrefixSample(
                sample_id=sample.sample_id,
                system_prompt=sample.system_prompt,
                user_content=sample.user_content,
                frames=sample.frames,
                actions=sample.actions,
                frame_state_targets=(),
                target_text=None,
            )
            candidate_samples = [
                PrefixSample(
                    sample_id=neutral.sample_id,
                    system_prompt=neutral.system_prompt,
                    user_content=neutral.user_content,
                    frames=neutral.frames,
                    actions=neutral.actions,
                    target_text=candidate,
                )
                for candidate in candidates
            ]
            batch = self.assemble_batch(candidate_samples, include_targets=True)
            labels = batch.pop("labels")
            outputs = self.base_model(**batch, use_cache=False, return_dict=True)
            shifted_logits = outputs.logits[:, :-1, :]
            shifted_labels = labels[:, 1:]
            mask = shifted_labels != -100
            if (mask.sum(dim=1) <= 0).any():
                raise ContractError("one or more candidates have no scored target tokens")
            token_log_probs = functional.log_softmax(shifted_logits.float(), dim=-1)
            safe_labels = shifted_labels.masked_fill(~mask, 0)
            gathered = token_log_probs.gather(
                -1, safe_labels.unsqueeze(-1)
            ).squeeze(-1)
            totals = (gathered * mask).sum(dim=1)
            scores = totals / mask.sum(dim=1)
            if not torch.isfinite(scores).all():
                raise ContractError("candidate score is non-finite")
            return [float(value) for value in scores.tolist()]
