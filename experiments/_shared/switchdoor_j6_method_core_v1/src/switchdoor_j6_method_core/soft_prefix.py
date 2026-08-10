"""Self-contained soft-prefix assembly and semantic token losses.

Frame identifiers are intentionally absent from every public function here.
Callers pass already-loaded observed latents plus local time/action values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:  # Keep config-only installation usable without torch.
    import torch
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - minimal environment
    torch = None
    F = None

from .errors import ContractError
from .semantic import exact_value_token_mask

FRAME_PLACEHOLDER = "<|j6_observed_latent_frame|>"


def _require_torch() -> None:
    if torch is None or F is None:
        raise RuntimeError("soft-prefix execution requires PyTorch")


def alignment_user_text(
    *, frame_indices: Sequence[int], incoming_actions: Sequence[str], question: str
) -> str:
    if tuple(frame_indices) != tuple(range(len(frame_indices))):
        raise ContractError("alignment frame indices must be local and consecutive")
    if len(incoming_actions) != len(frame_indices) or not frame_indices:
        raise ContractError("one incoming action is required for every frame")
    if incoming_actions[0] != "START" or not isinstance(question, str) or not question:
        raise ContractError("alignment model input is incomplete")
    lines = ["Ordered observed latent history:"]
    for index, action in zip(frame_indices, incoming_actions, strict=True):
        lines.extend((f"H{index} (incoming action: {action}):", FRAME_PLACEHOLDER))
    lines.extend((f"Question: {question}", "Answer:"))
    return "\n".join(lines)


def rule_user_text(
    *, frame_indices: Sequence[int], incoming_actions: Sequence[str]
) -> str:
    if tuple(frame_indices) != tuple(range(len(frame_indices))):
        raise ContractError("rule frame indices must be local and consecutive")
    if len(incoming_actions) != len(frame_indices) or not frame_indices:
        raise ContractError("one incoming action is required for every frame")
    if incoming_actions[0] != "START":
        raise ContractError("first incoming action must be START")
    lines = ["Ordered observed latent history:"]
    for index, action in zip(frame_indices, incoming_actions, strict=True):
        lines.extend((f"H{index} (incoming action: {action}):", FRAME_PLACEHOLDER))
    lines.append("Answer:")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class PrefixSample:
    record_key: str
    system_prompt: str
    user_text: str
    frames: Any
    frame_indices: tuple[int, ...]
    incoming_actions: tuple[str, ...]
    target_text: str | None = None
    target_spans: Mapping[str, tuple[int, int]] | None = None


@dataclass(frozen=True, slots=True)
class ForwardResult:
    logits: Any
    hidden_states: tuple[Any, ...]
    labels_by_span: Mapping[str, Any]
    target_mask: Any
    projected_by_sample: tuple[Any, ...]
    base_by_sample: tuple[Any, ...]


class SoftPrefixInterface:
    """Join a registered projector to a frozen causal language model."""

    def __init__(
        self,
        *,
        base_model: Any,
        tokenizer: Any,
        projector: Any,
        enable_thinking: bool = False,
    ) -> None:
        _require_torch()
        if enable_thinking:
            raise ContractError("the J6 suite requires thinking disabled")
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.projector = projector
        self.enable_thinking = False
        tokenizer.add_special_tokens({"additional_special_tokens": [FRAME_PLACEHOLDER]})
        placeholder_id = tokenizer.convert_tokens_to_ids(FRAME_PLACEHOLDER)
        if not isinstance(placeholder_id, int) or placeholder_id < 0:
            raise ContractError("tokenizer could not register the latent placeholder")
        self.placeholder_id = placeholder_id

    @property
    def input_embeddings(self) -> Any:
        result = self.base_model.get_input_embeddings()
        if result is None:
            raise ContractError("language model does not expose input embeddings")
        return result

    @property
    def device(self) -> Any:
        try:
            return next(self.input_embeddings.parameters()).device
        except StopIteration as exc:
            raise ContractError("input embeddings have no parameters") from exc

    def _prefix_ids(self, system_prompt: str, user_text: str) -> list[int]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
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
                "tokenizer must support explicit enable_thinking=False; a server "
                "adapter may supply an equivalent proven thinking-off renderer"
            ) from exc
        encoded = self.tokenizer(rendered, add_special_tokens=False)
        ids = (
            encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        )
        if not isinstance(ids, list) or any(
            not isinstance(value, int) for value in ids
        ):
            raise ContractError("tokenizer returned unsupported prefix IDs")
        return ids

    def target_encoding(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        try:
            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
        except (TypeError, NotImplementedError) as exc:
            raise ContractError(
                "semantic losses require tokenizer character offsets; a server "
                "adapter may provide an equivalent exact-span implementation"
            ) from exc
        ids = (
            encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        )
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
            raise ContractError("target tokenization lacks aligned offsets")
        normalized: list[tuple[int, int]] = []
        for offset in offsets:
            if (
                not isinstance(offset, (tuple, list))
                or len(offset) != 2
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in offset
                )
                or not 0 <= offset[0] <= offset[1] <= len(text)
            ):
                raise ContractError("tokenizer returned an invalid target offset")
            normalized.append((int(offset[0]), int(offset[1])))
        return ids, normalized

    def project_sample(
        self, sample: PrefixSample, *, return_base: bool = True
    ) -> tuple[Any, Any]:
        frames = torch.as_tensor(sample.frames)
        if frames.ndim != 3:
            raise ContractError("one history latent must have shape [F,49,768]")
        try:
            projector_parameter = next(self.projector.parameters())
        except StopIteration as exc:
            raise ContractError("projector has no parameters") from exc
        frames = frames.to(
            device=projector_parameter.device, dtype=projector_parameter.dtype
        )
        output = self.projector(
            frames,
            frame_indices=sample.frame_indices,
            incoming_actions=sample.incoming_actions,
            return_base=return_base,
        )
        if return_base:
            conditioned, base = output
        else:
            conditioned, base = output, output
        if conditioned.ndim != 3 or conditioned.shape[0] != frames.shape[0]:
            raise ContractError("projector returned an invalid history tensor")
        return conditioned, base

    def _replace_placeholders(self, prefix_ids: Sequence[int], frames: Any) -> Any:
        if sum(value == self.placeholder_id for value in prefix_ids) != frames.shape[0]:
            raise ContractError("latent placeholder count differs from frame count")
        embedding = self.input_embeddings
        dtype = next(embedding.parameters()).dtype
        device = self.device
        pieces: list[Any] = []
        buffer: list[int] = []

        def flush() -> None:
            if buffer:
                ids = torch.tensor(buffer, dtype=torch.long, device=device)
                pieces.append(embedding(ids))
                buffer.clear()

        frame_index = 0
        for token_id in prefix_ids:
            if token_id == self.placeholder_id:
                flush()
                pieces.append(frames[frame_index].to(device=device, dtype=dtype))
                frame_index += 1
            else:
                buffer.append(token_id)
        flush()
        if not pieces:
            raise ContractError("assembled soft prefix is empty")
        return torch.cat(pieces, dim=0)

    def forward(self, samples: Sequence[PrefixSample]) -> ForwardResult:
        if not samples:
            raise ContractError("cannot execute an empty soft-prefix batch")
        projected: list[Any] = []
        bases: list[Any] = []
        sequences: list[Any] = []
        labels_by_sample: list[dict[str, Any]] = []
        target_masks: list[Any] = []
        for sample in samples:
            if sample.target_text is None or not sample.target_spans:
                raise ContractError(
                    "training/scoring sample lacks semantic target spans"
                )
            conditioned, base = self.project_sample(sample)
            projected.append(conditioned)
            bases.append(base)
            prefix = self._replace_placeholders(
                self._prefix_ids(sample.system_prompt, sample.user_text), conditioned
            )
            target_ids, offsets = self.target_encoding(sample.target_text)
            target = torch.tensor(target_ids, dtype=torch.long, device=self.device)
            sequences.append(torch.cat((prefix, self.input_embeddings(target)), dim=0))
            prefix_ignore = torch.full(
                (prefix.shape[0],), -100, dtype=torch.long, device=self.device
            )
            sample_labels: dict[str, Any] = {}
            combined = torch.zeros(
                len(target_ids), dtype=torch.bool, device=self.device
            )
            for name, span in sample.target_spans.items():
                mask = exact_value_token_mask(offsets, span, field=name)
                active = torch.tensor(mask, dtype=torch.bool, device=self.device)
                combined |= active
                values = torch.full_like(target, -100)
                values[active] = target[active]
                sample_labels[name] = torch.cat((prefix_ignore, values))
            labels_by_sample.append(sample_labels)
            target_mask = torch.cat(
                (
                    torch.zeros(prefix.shape[0], dtype=torch.bool, device=self.device),
                    combined,
                )
            )
            target_masks.append(target_mask)

        max_length = max(int(value.shape[0]) for value in sequences)
        hidden = int(sequences[0].shape[-1])
        dtype = sequences[0].dtype
        embeddings = torch.zeros(
            len(samples), max_length, hidden, device=self.device, dtype=dtype
        )
        attention = torch.zeros(
            len(samples), max_length, device=self.device, dtype=torch.long
        )
        target_mask = torch.zeros(
            len(samples), max_length, device=self.device, dtype=torch.bool
        )
        span_names = sorted({name for value in labels_by_sample for name in value})
        labels = {
            name: torch.full(
                (len(samples), max_length), -100, device=self.device, dtype=torch.long
            )
            for name in span_names
        }
        for index, sequence in enumerate(sequences):
            length = int(sequence.shape[0])
            embeddings[index, :length] = sequence
            attention[index, :length] = 1
            target_mask[index, :length] = target_masks[index]
            for name, value in labels_by_sample[index].items():
                labels[name][index, :length] = value
        position_ids = attention.cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention == 0, 0)
        output = self.base_model(
            inputs_embeds=embeddings,
            attention_mask=attention,
            position_ids=position_ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        logits = getattr(output, "logits", None)
        hidden_states = getattr(output, "hidden_states", None)
        if (
            logits is None
            or not torch.isfinite(logits).all()
            or not isinstance(hidden_states, (tuple, list))
            or len(hidden_states) < 2
        ):
            raise ContractError("language model returned invalid logits/hidden states")
        return ForwardResult(
            logits=logits,
            hidden_states=tuple(hidden_states),
            labels_by_span=labels,
            target_mask=target_mask,
            projected_by_sample=tuple(projected),
            base_by_sample=tuple(bases),
        )

    def encode_frozen_text(
        self,
        texts: Sequence[str],
        spans: Sequence[tuple[int, int]],
        *,
        layer: int = -2,
        overlap_spans: bool = False,
    ) -> Any:
        """Encode text-only semantic targets with the frozen registered LLM."""

        if len(texts) != len(spans) or not texts:
            raise ContractError("text target batch and spans differ")
        ids_rows: list[list[int]] = []
        masks: list[list[bool]] = []
        for index, (text, span) in enumerate(zip(texts, spans, strict=True)):
            ids, offsets = self.target_encoding(text)
            ids_rows.append(ids)
            if overlap_spans:
                begin, end = span
                mask = [
                    left < end and right > begin and right > left
                    for left, right in offsets
                ]
                selected = [
                    offset
                    for offset, active in zip(offsets, mask, strict=True)
                    if active
                ]
                if (
                    not selected
                    or min(left for left, _ in selected) > begin
                    or max(right for _, right in selected) < end
                ):
                    raise ContractError("semantic text span has no overlapping token")
                masks.append(mask)
            else:
                masks.append(
                    exact_value_token_mask(offsets, span, field=f"target_{index}")
                )
        max_length = max(map(len, ids_rows))
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0)
        input_ids = torch.full(
            (len(texts), max_length), int(pad_id), dtype=torch.long, device=self.device
        )
        attention = torch.zeros_like(input_ids)
        span_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for index, (ids, mask) in enumerate(zip(ids_rows, masks, strict=True)):
            input_ids[index, : len(ids)] = torch.tensor(ids, device=self.device)
            attention[index, : len(ids)] = 1
            span_mask[index, : len(ids)] = torch.tensor(mask, device=self.device)
        with torch.no_grad():
            output = self.base_model(
                input_ids=input_ids,
                attention_mask=attention,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            hidden_states = output.hidden_states
            if layer != -2 or len(hidden_states) < 3:
                raise ContractError("semantic text target requires hidden_states[-2]")
            values = hidden_states[layer]
            weights = span_mask.to(values.dtype).unsqueeze(-1)
            pooled = (values * weights).sum(dim=1) / weights.sum(dim=1)
        return F.normalize(pooled.float(), dim=-1).detach()


def per_sample_span_losses(
    result: ForwardResult, span_groups: Sequence[Sequence[str]]
) -> Any:
    """Mean token CE per span, then equal mean of spans inside each sample."""

    _require_torch()
    logits = result.logits[:, :-1, :].float()
    rows: list[Any] = []
    for sample_index, names in enumerate(span_groups):
        if not names:
            raise ContractError("one sample has no registered semantic spans")
        parts: list[Any] = []
        for name in names:
            labels = result.labels_by_span[name][sample_index, 1:]
            mask = labels != -100
            if not bool(mask.any()):
                raise ContractError(f"sample has no value tokens for {name}")
            safe = labels.masked_fill(~mask, 0)
            token_loss = F.cross_entropy(logits[sample_index], safe, reduction="none")
            parts.append((token_loss * mask).sum() / mask.sum())
        rows.append(torch.stack(parts).mean())
    return torch.stack(rows)


def per_sample_weighted_span_losses(
    result: ForwardResult,
    span_groups: Sequence[Sequence[str]],
    span_weights: Mapping[str, float],
) -> Any:
    """Mean tokens per span, then combine spans by the supplied core weights."""

    _require_torch()
    if not span_weights or any(float(value) <= 0 for value in span_weights.values()):
        raise ContractError("semantic span weights must be positive")
    total_weight = sum(float(value) for value in span_weights.values())
    normalized = {
        name: float(value) / total_weight for name, value in span_weights.items()
    }
    logits = result.logits[:, :-1, :].float()
    rows: list[Any] = []
    for sample_index, names in enumerate(span_groups):
        if set(names) != set(normalized):
            raise ContractError("sample semantic spans differ from core field weights")
        value = logits.new_zeros(())
        for name in names:
            labels = result.labels_by_span[name][sample_index, 1:]
            mask = labels != -100
            if not bool(mask.any()):
                raise ContractError(f"sample has no value tokens for {name}")
            safe = labels.masked_fill(~mask, 0)
            token_loss = F.cross_entropy(logits[sample_index], safe, reduction="none")
            value = value + normalized[name] * (token_loss * mask).sum() / mask.sum()
        rows.append(value)
    return torch.stack(rows)


def weighted_sample_loss(per_sample: Any, weights: Sequence[float]) -> Any:
    _require_torch()
    value = torch.as_tensor(weights, dtype=torch.float32, device=per_sample.device)
    if (
        per_sample.ndim != 1
        or value.shape != per_sample.shape
        or not bool(torch.isfinite(value).all())
        or bool((value < 0).any())
        or not bool(value.sum() > 0)
    ):
        raise ContractError("sample loss weights are invalid")
    return (per_sample * value).sum()


def span_hidden_means(
    result: ForwardResult, span_groups: Sequence[Sequence[str]]
) -> list[Any]:
    """Return causal pre-token hidden means for each gold value span.

    Labels at position ``t`` are predicted from hidden state ``t-1``.  Pooling
    hidden state ``t`` would expose the teacher-forced gold embedding itself and
    create a distillation shortcut, so the span mask is shifted here exactly as
    it is for next-token likelihood.
    """

    hidden = result.hidden_states[-1]
    rows: list[Any] = []
    for sample_index, names in enumerate(span_groups):
        for name in names:
            labels = result.labels_by_span[name][sample_index, 1:]
            mask = labels != -100
            rows.append(hidden[sample_index, :-1][mask].float().mean(dim=0))
    return rows


def candidate_field_token_log_likelihoods(
    result: ForwardResult, *, sample_index: int, field_names: Sequence[str]
) -> dict[str, list[float]]:
    _require_torch()
    log_probs = F.log_softmax(result.logits[sample_index, :-1].float(), dim=-1)
    values: dict[str, list[float]] = {}
    for field in field_names:
        labels = result.labels_by_span[field][sample_index, 1:]
        mask = labels != -100
        if not bool(mask.any()):
            raise ContractError(f"candidate contains no value token for {field}")
        safe = labels.masked_fill(~mask, 0)
        selected = log_probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1)[mask]
        values[field] = [float(value) for value in selected.detach().cpu().tolist()]
    return values
