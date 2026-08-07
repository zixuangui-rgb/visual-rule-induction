from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

try:
    import torch
    from torch import nn
    import torch.nn.functional as functional
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("soft-prefix assembly requires PyTorch") from exc

from .common import ContractError
from .projector import LatentResamplerProjector


FRAME_PLACEHOLDER = "<|j6_latent_frame|>"


def state_user_content() -> str:
    return f"Latent observation:\n{FRAME_PLACEHOLDER}\nAnswer:"


def rule_user_content(actions: Sequence[str], frame_count: int) -> str:
    if frame_count != 3 or list(actions) != ["INTERACT", "INTERACT"]:
        raise ContractError("J6 rule input must be H0-INTERACT-H1-INTERACT-H2")
    return (
        "Ordered latent history:\n"
        f"H0:\n{FRAME_PLACEHOLDER}\n"
        "Action H0->H1: INTERACT\n"
        f"H1:\n{FRAME_PLACEHOLDER}\n"
        "Action H1->H2: INTERACT\n"
        f"H2:\n{FRAME_PLACEHOLDER}\n"
        "Answer:"
    )


@dataclass(frozen=True)
class PrefixSample:
    sample_id: str
    system_prompt: str
    user_content: str
    frames: tuple[Any, ...]
    target_text: str | None = None


class SoftPrefixCausalLM(nn.Module):
    """Insert projected frame tokens at placeholders inside a normal chat prefix."""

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
                enable_thinking=False,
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
        if isinstance(eos, int) and (not ids or ids[-1] != eos):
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

    def assemble_batch(
        self,
        samples: Sequence[PrefixSample],
        *,
        include_targets: bool,
    ) -> dict[str, Any]:
        if not samples:
            raise ContractError("cannot assemble an empty batch")
        flat_frames: list[Any] = []
        counts: list[int] = []
        for sample in samples:
            if not sample.frames:
                raise ContractError("every sample needs at least one latent frame")
            counts.append(len(sample.frames))
            flat_frames.extend(sample.frames)
        projector_device = next(self.projector.parameters()).device
        frame_tensor = torch.stack(
            [torch.as_tensor(frame) for frame in flat_frames], dim=0
        ).to(device=projector_device)
        projected = self.projector(frame_tensor)
        per_sample_frames: list[list[Any]] = []
        cursor = 0
        for count in counts:
            per_sample_frames.append([projected[index] for index in range(cursor, cursor + count)])
            cursor += count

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

    def loss(self, samples: Sequence[PrefixSample]) -> Any:
        batch = self.assemble_batch(samples, include_targets=True)
        outputs = self.base_model(**batch, use_cache=False, return_dict=True)
        loss = getattr(outputs, "loss", None)
        if loss is None or not torch.isfinite(loss):
            raise ContractError("base model returned a missing or non-finite loss")
        return loss

    def score_candidates(
        self, sample: PrefixSample, candidates: Sequence[str]
    ) -> list[float]:
        if sample.target_text is not None:
            sample = PrefixSample(
                sample_id=sample.sample_id,
                system_prompt=sample.system_prompt,
                user_content=sample.user_content,
                frames=sample.frames,
                target_text=None,
            )
        if not candidates:
            raise ContractError("candidate set is empty")
        self.eval()
        with torch.inference_mode():
            candidate_samples = [
                PrefixSample(
                    sample_id=sample.sample_id,
                    system_prompt=sample.system_prompt,
                    user_content=sample.user_content,
                    frames=sample.frames,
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
            results = [float(value) for value in scores.tolist()]
        return results
