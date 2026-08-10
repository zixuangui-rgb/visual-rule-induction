from __future__ import annotations

import json
import math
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
from .projector import LatentResamplerProjector

FRAME_PLACEHOLDER = "<|j62_latent_frame|>"


def state_user_content() -> str:
    return f"Latent observation:\n{FRAME_PLACEHOLDER}\nAnswer:"


def rule_user_content(actions: Sequence[str], frame_count: int) -> str:
    """Serialize the full ordered latent/action history without private state."""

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
    # Private scheduling metadata.  These values never enter user_content.
    private_root_id: str | None = None
    private_rule_id: str | None = None

    def validate(self) -> None:
        if not self.sample_id or not self.frames:
            raise ContractError("every sample needs an ID and at least one latent frame")
        if len(self.actions) != len(self.frames) - 1:
            raise ContractError("sample actions must have length frames-1")
        if self.private_rule_id is not None and self.private_root_id is None:
            raise ContractError("a private rule ID requires a private root ID")


def _plain_json_string_object(text: str) -> dict[str, str]:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ContractError("semantic target must be a JSON object") from exc
    if (
        not isinstance(value, dict)
        or not value
        or any(not isinstance(key, str) or not isinstance(item, str) for key, item in value.items())
    ):
        raise ContractError("semantic target fields and values must be strings")
    return value


def _value_character_spans(text: str, fields: Sequence[str]) -> dict[str, tuple[int, int]]:
    """Locate unescaped semantic values inside a canonical JSON target."""

    parsed = _plain_json_string_object(text)
    if set(parsed) != set(fields):
        raise ContractError("semantic fields differ from the target JSON keys")
    spans: dict[str, tuple[int, int]] = {}
    for field in fields:
        key_literal = json.dumps(field, ensure_ascii=False, separators=(",", ":"))
        value = parsed[field]
        value_literal = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        if not (value_literal.startswith('"') and value_literal.endswith('"')):
            raise ContractError("semantic values must use JSON string literals")
        # Registered values contain only ASCII letters and underscores.  Reject
        # escaping rather than silently assigning a partly escaped token span.
        if value_literal[1:-1] != value:
            raise ContractError("escaped semantic values are unsupported")
        needle = f"{key_literal}:{value_literal}"
        start = text.find(needle)
        if start < 0 or text.find(needle, start + 1) >= 0:
            raise ContractError("target must contain each semantic field exactly once")
        value_start = start + len(key_literal) + 2  # colon plus opening quote
        spans[field] = (value_start, value_start + len(value))
    return spans


def _normalize_field_weights(field_weights: Mapping[str, float]) -> dict[str, float]:
    if not field_weights:
        raise ContractError("semantic field weights are empty")
    values = {str(key): float(value) for key, value in field_weights.items()}
    if any(not math.isfinite(value) or value <= 0.0 for value in values.values()):
        raise ContractError("semantic field weights must be finite and positive")
    total = sum(values.values())
    return {key: value / total for key, value in values.items()}


def exact_value_token_mask(
    offsets: Sequence[tuple[int, int]],
    span: tuple[int, int],
    *,
    field: str,
) -> list[bool]:
    """Select nonempty tokens fully contained in one semantic value span."""

    begin, end = span
    overlaps = [left < end and right > begin for left, right in offsets]
    mask = [
        overlap and begin <= left < right <= end
        for overlap, (left, right) in zip(overlaps, offsets, strict=True)
    ]
    if any(
        overlap and not active
        for overlap, active in zip(overlaps, mask, strict=True)
    ):
        raise ContractError(
            f"a tokenizer token crosses the {field} value boundary; "
            "the server must provide an equivalent exact-span adapter"
        )
    if not any(mask):
        raise ContractError(f"tokenizer produced no token for semantic field {field}")
    return mask


class SoftPrefixCausalLM(nn.Module):
    """Insert projected frames into a chat prefix and supervise semantic values."""

    def __init__(
        self,
        *,
        base_model: Any,
        tokenizer: Any,
        projector: LatentResamplerProjector,
        enable_thinking: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.projector = projector
        self.enable_thinking = bool(enable_thinking)
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [FRAME_PLACEHOLDER]}
        )
        placeholder_id = tokenizer.convert_tokens_to_ids(FRAME_PLACEHOLDER)
        if not isinstance(placeholder_id, int) or placeholder_id < 0:
            raise ContractError("tokenizer could not register the latent placeholder")
        self.placeholder_id = placeholder_id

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
        except TypeError as exc:
            raise ContractError(
                "the tokenizer must support an explicit enable_thinking flag; "
                "the server may provide an equivalent adapter that proves thinking-off"
            ) from exc
        encoded = self.tokenizer(rendered, add_special_tokens=False)
        ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        if not isinstance(ids, list) or any(not isinstance(item, int) for item in ids):
            raise ContractError("tokenizer returned an unsupported prefix representation")
        return ids

    def _target_encoding(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Tokenize once and retain exact offsets for semantic-value masking."""

        try:
            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
        except (TypeError, NotImplementedError) as exc:
            raise ContractError(
                "semantic-value loss requires a tokenizer with offset mappings; "
                "the server may provide an equivalent exact span adapter"
            ) from exc
        ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        offsets = (
            encoded["offset_mapping"]
            if isinstance(encoded, Mapping)
            else encoded.offset_mapping
        )
        if (
            not isinstance(ids, list)
            or not ids
            or not isinstance(offsets, list)
            or len(ids) != len(offsets)
        ):
            raise ContractError("target tokenization lacks aligned offset mappings")
        normalized: list[tuple[int, int]] = []
        for item in offsets:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in item)
                or item[0] < 0
                or item[1] < item[0]
                or item[1] > len(text)
            ):
                raise ContractError("tokenizer returned an invalid character offset")
            normalized.append((int(item[0]), int(item[1])))
        return ids, normalized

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

    def _project_samples(self, samples: Sequence[PrefixSample]) -> list[list[Any]]:
        if not samples:
            raise ContractError("cannot project an empty batch")
        flat_frames: list[Any] = []
        frame_indices: list[int] = []
        incoming_actions: list[str] = []
        counts: list[int] = []
        for sample in samples:
            sample.validate()
            count = len(sample.frames)
            counts.append(count)
            flat_frames.extend(sample.frames)
            frame_indices.extend(range(count))
            incoming_actions.extend(("START", *sample.actions))
        projector_device = next(self.projector.parameters()).device
        frame_tensor = torch.stack(
            [torch.as_tensor(frame) for frame in flat_frames], dim=0
        ).to(device=projector_device)
        conditioned = self.projector(
            frame_tensor,
            frame_indices=frame_indices,
            incoming_actions=incoming_actions,
        )
        per_sample_frames: list[list[Any]] = []
        cursor = 0
        for count in counts:
            per_sample_frames.append(
                [conditioned[index] for index in range(cursor, cursor + count)]
            )
            cursor += count
        return per_sample_frames

    def _assemble_from_projected(
        self,
        samples: Sequence[PrefixSample],
        per_sample_frames: Sequence[Sequence[Any]],
        *,
        include_targets: bool,
        semantic_fields: Sequence[str] = (),
    ) -> dict[str, Any]:
        sequences: list[Any] = []
        ordinary_labels: list[Any] = []
        field_labels: dict[str, list[Any]] = {field: [] for field in semantic_fields}
        embeddings = self.input_embeddings
        device = next(embeddings.parameters()).device
        for sample, frame_tokens in zip(samples, per_sample_frames, strict=True):
            prefix_ids = self._prefix_ids(sample.system_prompt, sample.user_content)
            prefix = self._replace_placeholders(prefix_ids, frame_tokens)
            prefix_ignore = torch.full(
                (prefix.shape[0],), -100, dtype=torch.long, device=device
            )
            if include_targets:
                if sample.target_text is None:
                    raise ContractError("training sample lacks target_text")
                target_ids, offsets = self._target_encoding(sample.target_text)
                target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)
                sequence = torch.cat((prefix, embeddings(target_tensor)), dim=0)
                ordinary = torch.cat((prefix_ignore, target_tensor))
                spans = _value_character_spans(sample.target_text, semantic_fields)
                for field in semantic_fields:
                    mask = exact_value_token_mask(
                        offsets, spans[field], field=field
                    )
                    semantic_target = torch.full_like(target_tensor, -100)
                    for index, active in enumerate(mask):
                        if active:
                            semantic_target[index] = target_tensor[index]
                    field_labels[field].append(
                        torch.cat((prefix_ignore, semantic_target))
                    )
            else:
                sequence = prefix
                ordinary = prefix_ignore
            sequences.append(sequence)
            ordinary_labels.append(ordinary)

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
        batch_field_labels = {
            field: torch.full(
                (len(sequences), max_length), -100, dtype=torch.long, device=device
            )
            for field in semantic_fields
        }
        for index, (sequence, label) in enumerate(
            zip(sequences, ordinary_labels, strict=True)
        ):
            length = int(sequence.shape[0])
            batch_embeddings[index, :length] = sequence
            attention_mask[index, :length] = 1
            batch_labels[index, :length] = label
            for field in semantic_fields:
                batch_field_labels[field][index, :length] = field_labels[field][index]
        position_ids = attention_mask.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        return {
            "inputs_embeds": batch_embeddings,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "labels": batch_labels,
            "semantic_labels": batch_field_labels,
        }

    def assemble_batch(
        self,
        samples: Sequence[PrefixSample],
        *,
        include_targets: bool,
        semantic_fields: Sequence[str] = (),
    ) -> dict[str, Any]:
        projected = self._project_samples(samples)
        return self._assemble_from_projected(
            samples,
            projected,
            include_targets=include_targets,
            semantic_fields=semantic_fields,
        )

    @staticmethod
    def _field_losses(
        logits: Any, semantic_labels: Mapping[str, Any]
    ) -> dict[str, Any]:
        shifted_logits = logits[:, :-1, :].float()
        result: dict[str, Any] = {}
        for field, labels in semantic_labels.items():
            shifted_labels = labels[:, 1:]
            mask = shifted_labels != -100
            if (mask.sum(dim=1) <= 0).any():
                raise ContractError(f"a sample has no scored tokens for {field}")
            safe_labels = shifted_labels.masked_fill(~mask, 0)
            per_token = functional.cross_entropy(
                shifted_logits.transpose(1, 2), safe_labels, reduction="none"
            )
            # Every sample first receives one equal-weight mean over its own
            # value tokens; only then are samples averaged.  This prevents BPE
            # token count from changing the statistical weight of an example.
            per_sample = (per_token * mask).sum(dim=1) / mask.sum(dim=1)
            loss = per_sample.mean()
            if not torch.isfinite(loss):
                raise ContractError(f"semantic loss is non-finite for {field}")
            result[field] = loss
        return result

    def semantic_value_loss(
        self,
        samples: Sequence[PrefixSample],
        *,
        field_weights: Mapping[str, float],
    ) -> dict[str, Any]:
        """Compute a normalized loss for each value span, then combine by field."""

        weights = _normalize_field_weights(field_weights)
        batch = self.assemble_batch(
            samples,
            include_targets=True,
            semantic_fields=tuple(weights),
        )
        semantic_labels = batch.pop("semantic_labels")
        batch.pop("labels")
        outputs = self.base_model(**batch, use_cache=False, return_dict=True)
        logits = getattr(outputs, "logits", None)
        if logits is None or not torch.isfinite(logits).all():
            raise ContractError("base model returned missing/non-finite logits")
        fields = self._field_losses(logits, semantic_labels)
        total = sum(weights[field] * fields[field] for field in weights)
        if not torch.isfinite(total):
            raise ContractError("factor-balanced semantic loss is non-finite")
        return {"total": total, "semantic_fields": fields, "field_weights": weights}

    def loss(self, samples: Sequence[PrefixSample]) -> Any:
        """Ordinary whole-target loss retained only for non-formal smoke adapters."""

        batch = self.assemble_batch(samples, include_targets=True)
        batch.pop("semantic_labels")
        outputs = self.base_model(**batch, use_cache=False, return_dict=True)
        loss = getattr(outputs, "loss", None)
        if loss is None or not torch.isfinite(loss):
            raise ContractError("base model returned a missing/non-finite loss")
        return loss

    def score_candidates(
        self,
        sample: PrefixSample,
        candidates: Sequence[str],
        *,
        field_weights: Mapping[str, float] | None = None,
    ) -> list[float]:
        """Score each candidate by the weighted mean log-likelihood of values only."""

        if not candidates:
            raise ContractError("candidate set is empty")
        parsed = [_plain_json_string_object(candidate) for candidate in candidates]
        key_set = set(parsed[0])
        if any(set(value) != key_set for value in parsed):
            raise ContractError("candidate JSON objects do not share one field set")
        weights = _normalize_field_weights(
            field_weights or {field: 1.0 for field in sorted(key_set)}
        )
        if set(weights) != key_set:
            raise ContractError("candidate field weights differ from JSON keys")
        sample.validate()
        self.eval()
        with torch.inference_mode():
            candidate_samples = [
                PrefixSample(
                    sample_id=sample.sample_id,
                    system_prompt=sample.system_prompt,
                    user_content=sample.user_content,
                    frames=sample.frames,
                    actions=sample.actions,
                    target_text=candidate,
                )
                for candidate in candidates
            ]
            batch = self.assemble_batch(
                candidate_samples,
                include_targets=True,
                semantic_fields=tuple(weights),
            )
            semantic_labels = batch.pop("semantic_labels")
            batch.pop("labels")
            outputs = self.base_model(**batch, use_cache=False, return_dict=True)
            logits = outputs.logits[:, :-1, :].float()
            token_log_probs = functional.log_softmax(logits, dim=-1)
            scores = torch.zeros(len(candidates), dtype=torch.float32, device=logits.device)
            for field, weight in weights.items():
                labels = semantic_labels[field][:, 1:]
                mask = labels != -100
                if (mask.sum(dim=1) <= 0).any():
                    raise ContractError(f"one candidate has no {field} value tokens")
                safe_labels = labels.masked_fill(~mask, 0)
                gathered = token_log_probs.gather(
                    -1, safe_labels.unsqueeze(-1)
                ).squeeze(-1)
                field_scores = (gathered * mask).sum(dim=1) / mask.sum(dim=1)
                scores = scores + float(weight) * field_scores
            if not torch.isfinite(scores).all():
                raise ContractError("candidate score is non-finite")
            return [float(value) for value in scores.tolist()]
