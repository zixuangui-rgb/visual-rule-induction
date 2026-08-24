"""Leak-free causal-history soft-prefix policy for Stage 2."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .contracts import STATUS_VALUES, GoalSpec, ModelOutputError
from .models import (
    CANONICAL_ACTIONS,
    LATENT_SHAPE,
    ContractError,
    canonical_public_json,
    coerce_goal_spec,
    coerce_transition_rule,
    require_canonical_actions,
)
from .projector import LatentResamplerProjector

try:  # Optional locally; required for model execution on the server.
    import torch
    from torch import nn
    from torch.nn import functional
except ImportError:  # pragma: no cover - dependency-light contract tests
    torch = None
    nn = None
    functional = None


FRAME_PLACEHOLDER = "<|stage2_jepa_frame|>"
_ModuleBase = nn.Module if nn is not None else object


@dataclass(frozen=True)
class PolicyPrefixSample:
    """Exactly the model-visible Stage 2 input plus non-rendered supervision.

    The history is the complete real trajectory ``O0,a0,status0,...,Ot`` at the
    decision point.  ``sample_id`` and ``optimal_actions`` are retained for
    pairing/scoring but are never rendered.  No support trajectory, imagined
    successor branch, private counter, coordinate or teacher plan is accepted.
    """

    sample_id: str
    system_prompt: str
    history_latents: tuple[Any, ...]
    history_actions: tuple[str, ...]
    history_statuses: tuple[str, ...]
    transition_rule: Any
    goal_spec: GoalSpec | Mapping[str, Any]
    optimal_actions: tuple[str, ...] = ()

    def validate(self, *, require_labels: bool = False) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ContractError("sample_id is empty")
        if not isinstance(self.system_prompt, str) or not self.system_prompt.strip():
            raise ContractError("system prompt is empty")
        if FRAME_PLACEHOLDER in self.system_prompt:
            raise ContractError("system prompt contains the reserved frame placeholder")
        if not self.history_latents:
            raise ContractError("causal history must contain at least the current frame")
        if len(self.history_actions) + 1 != len(self.history_latents):
            raise ContractError("history must be O0,a0,...,Ot")
        if len(self.history_statuses) != len(self.history_actions):
            raise ContractError("every observed action must have one public status")
        require_canonical_actions(self.history_actions)
        for frame in self.history_latents:
            shape = getattr(frame, "shape", None)
            if shape is not None and tuple(shape) != LATENT_SHAPE:
                raise ContractError(f"history latent shape {tuple(shape)} != {LATENT_SHAPE}")
        if any(status not in STATUS_VALUES for status in self.history_statuses):
            raise ContractError("history contains an unsupported factual status")
        rule = coerce_transition_rule(self.transition_rule, allow_blind=True)
        rule.canonical_json(allow_blind=True)
        goal = canonical_public_json(coerce_goal_spec(self.goal_spec), label="goal_spec")
        if FRAME_PLACEHOLDER in goal:
            raise ContractError("GoalSpec contains the reserved placeholder")
        labels = require_canonical_actions(self.optimal_actions)
        if len(set(labels)) != len(labels):
            raise ContractError("optimal action set contains duplicates")
        if require_labels and not labels:
            raise ContractError("training sample has an empty optimal action set")

    @property
    def frames_in_render_order(self) -> tuple[Any, ...]:
        self.validate()
        return self.history_latents

    def without_labels(self) -> PolicyPrefixSample:
        return replace(self, optimal_actions=())


def policy_user_content(sample: PolicyPrefixSample) -> str:
    """Render only public causal evidence, the supplied rule, goal and choices."""

    sample.validate()
    lines = ["Complete causal history before the current observation:"]
    if len(sample.history_latents) == 1:
        lines.append("(no earlier event in this episode)")
    for index, (action, status) in enumerate(
        zip(sample.history_actions, sample.history_statuses, strict=True)
    ):
        lines.extend(
            (
                f"Historical O{index}:\n{FRAME_PLACEHOLDER}",
                f"Observed action O{index}->O{index + 1}: {action}",
                f"Public status O{index}->O{index + 1}: {status}",
            )
        )
    current_index = len(sample.history_latents) - 1
    lines.extend(
        (
            "",
            f"Current observed frame O{current_index}:\n{FRAME_PLACEHOLDER}",
        )
    )
    rule = coerce_transition_rule(sample.transition_rule, allow_blind=True)
    lines.extend(
        (
            "",
            "Supplied typed TransitionRule:",
            rule.canonical_json(allow_blind=True),
            "",
            "Public GoalSpec:",
            canonical_public_json(coerce_goal_spec(sample.goal_spec), label="goal_spec"),
            "",
            "Choose exactly one next real action from: " + ", ".join(CANONICAL_ACTIONS),
            "Answer with only the canonical action string.",
        )
    )
    rendered = "\n".join(lines)
    if rendered.count(FRAME_PLACEHOLDER) != len(sample.history_latents):
        raise ContractError("rendered placeholder count differs from observed frame count")
    return rendered


class SoftPrefixPolicyLM(_ModuleBase):
    """Insert projected frozen JEPA frames into a causal Qwen chat prefix."""

    def __init__(
        self,
        *,
        base_model: Any,
        tokenizer: Any,
        projector: LatentResamplerProjector,
    ) -> None:
        if torch is None or nn is None or functional is None:
            raise RuntimeError("soft-prefix model execution requires PyTorch")
        super().__init__()
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.projector = projector
        tokenizer.add_special_tokens({"additional_special_tokens": [FRAME_PLACEHOLDER]})
        placeholder_id = tokenizer.convert_tokens_to_ids(FRAME_PLACEHOLDER)
        if not isinstance(placeholder_id, int) or placeholder_id < 0:
            raise ContractError("tokenizer could not register the frame placeholder")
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
        if not isinstance(ids, list) or any(not isinstance(value, int) for value in ids):
            raise ContractError("tokenizer returned unsupported input_ids")
        return ids

    def _prefix_ids(self, sample: PolicyPrefixSample) -> list[int]:
        messages = [
            {"role": "system", "content": sample.system_prompt.strip()},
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
                "server chat-template adapter must explicitly preserve thinking-disabled "
                "prompt semantics"
            ) from exc
        ids = self._token_ids(rendered)
        if ids.count(self.placeholder_id) != len(sample.history_latents):
            raise ContractError("tokenized placeholder count differs from history frames")
        return ids

    def _candidate_ids(self, action: str) -> list[int]:
        require_canonical_actions((action,), allow_empty=False)
        ids = self._token_ids(action)
        if not ids:
            raise ContractError("canonical action tokenization is empty")
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and ids[-1] != eos:
            ids.append(eos)
        return ids

    def _replace_placeholders(
        self,
        prefix_ids: Sequence[int],
        projected_frames: Sequence[Any],
    ) -> Any:
        if sum(value == self.placeholder_id for value in prefix_ids) != len(projected_frames):
            raise ContractError("placeholder/frame count differs")
        embeddings = self.input_embeddings
        parameter = next(embeddings.parameters())
        device = parameter.device
        pieces: list[Any] = []
        buffered: list[int] = []

        def flush() -> None:
            if buffered:
                ids = torch.tensor(buffered, dtype=torch.long, device=device)
                pieces.append(embeddings(ids))
                buffered.clear()

        frame_index = 0
        for token_id in prefix_ids:
            if token_id == self.placeholder_id:
                flush()
                pieces.append(
                    projected_frames[frame_index].to(device=device, dtype=parameter.dtype)
                )
                frame_index += 1
            else:
                buffered.append(token_id)
        flush()
        if not pieces:
            raise ContractError("assembled policy prefix is empty")
        return torch.cat(pieces, dim=0)

    def _project_prefixes(self, samples: Sequence[PolicyPrefixSample]) -> list[Any]:
        if not samples:
            raise ContractError("policy batch is empty")
        flat_frames: list[Any] = []
        frame_counts: list[int] = []
        for sample in samples:
            sample.validate()
            frame_counts.append(len(sample.history_latents))
            flat_frames.extend(sample.history_latents)
        projector_device = next(self.projector.parameters()).device
        frame_tensor = torch.stack([torch.as_tensor(frame) for frame in flat_frames], dim=0).to(
            projector_device
        )
        projected = self.projector(frame_tensor)
        prefixes: list[Any] = []
        cursor = 0
        for sample, count in zip(samples, frame_counts, strict=True):
            group = projected[cursor : cursor + count]
            prefixes.append(self._replace_placeholders(self._prefix_ids(sample), group))
            cursor += count
        if cursor != int(projected.shape[0]):
            raise ContractError("projected frame accounting differs")
        return prefixes

    def _candidate_batch(
        self,
        samples: Sequence[PolicyPrefixSample],
    ) -> tuple[dict[str, Any], Any]:
        prefixes = self._project_prefixes(samples)
        embeddings = self.input_embeddings
        parameter = next(embeddings.parameters())
        device = parameter.device
        sequences: list[Any] = []
        labels: list[Any] = []
        for prefix in prefixes:
            for action in CANONICAL_ACTIONS:
                target_ids = torch.tensor(
                    self._candidate_ids(action), dtype=torch.long, device=device
                )
                target_embeddings = embeddings(target_ids)
                sequence = torch.cat((prefix, target_embeddings), dim=0)
                label = torch.cat(
                    (
                        torch.full((prefix.shape[0],), -100, dtype=torch.long, device=device),
                        target_ids,
                    )
                )
                sequences.append(sequence)
                labels.append(label)
        max_length = max(int(sequence.shape[0]) for sequence in sequences)
        hidden_size = int(sequences[0].shape[-1])
        batch_embeddings = torch.zeros(
            len(sequences),
            max_length,
            hidden_size,
            device=device,
            dtype=sequences[0].dtype,
        )
        attention_mask = torch.zeros(len(sequences), max_length, dtype=torch.long, device=device)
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
        }, batch_labels

    def candidate_log_scores(
        self,
        samples: Sequence[PolicyPrefixSample],
        *,
        normalize_across_actions: bool = True,
    ) -> Any:
        """Return ``[B,5]`` length-normalized canonical-action log likelihoods."""

        batch, labels = self._candidate_batch(samples)
        outputs = self.base_model(**batch, use_cache=False, return_dict=True)
        shifted_logits = outputs.logits[:, :-1, :].float()
        shifted_labels = labels[:, 1:]
        mask = shifted_labels != -100
        if (mask.sum(dim=1) <= 0).any():
            raise ContractError("one or more candidates have no scored tokens")
        safe_labels = shifted_labels.masked_fill(~mask, 0)
        token_log_prob = (
            functional.log_softmax(shifted_logits, dim=-1)
            .gather(-1, safe_labels.unsqueeze(-1))
            .squeeze(-1)
        )
        raw = (token_log_prob * mask).sum(dim=1) / mask.sum(dim=1)
        raw = raw.reshape(len(samples), len(CANONICAL_ACTIONS))
        scores = functional.log_softmax(raw, dim=-1) if normalize_across_actions else raw
        if not torch.isfinite(scores).all():
            raise ModelOutputError("candidate scores are non-finite")
        return scores

    def optimal_set_marginal_loss(
        self,
        samples: Sequence[PolicyPrefixSample],
        *,
        sample_weights: Sequence[float] | None = None,
    ) -> Any:
        """Marginalize probability over every exact-planner optimal first action."""

        for sample in samples:
            sample.validate(require_labels=True)
        log_scores = self.candidate_log_scores(samples)
        optimal_mask = torch.zeros_like(log_scores, dtype=torch.bool)
        for row, sample in enumerate(samples):
            for action in sample.optimal_actions:
                optimal_mask[row, CANONICAL_ACTIONS.index(action)] = True
        losses = -torch.logsumexp(log_scores.masked_fill(~optimal_mask, float("-inf")), dim=-1)
        if sample_weights is None:
            result = losses.mean()
        else:
            if len(sample_weights) != len(samples):
                raise ContractError("sample weight count differs from batch")
            weights = torch.as_tensor(sample_weights, dtype=losses.dtype, device=losses.device)
            if not torch.isfinite(weights).all() or (weights <= 0).any():
                raise ContractError("sample weights must be finite and positive")
            # Weights are globally root-normalized; do not renormalize a microbatch.
            result = (losses * weights).mean()
        if not torch.isfinite(result):
            raise ContractError("optimal-set marginal loss is non-finite")
        return result

    # A common training-loop spelling while keeping the objective explicit.
    loss = optimal_set_marginal_loss

    def score_candidates(self, sample: PolicyPrefixSample) -> dict[str, float]:
        clean = sample.without_labels()
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                values = self.candidate_log_scores((clean,))[0].cpu().tolist()
        finally:
            self.train(was_training)
        return dict(zip(CANONICAL_ACTIONS, (float(value) for value in values), strict=True))

    def predict_action(self, sample: PolicyPrefixSample) -> str:
        scores = self.score_candidates(sample)
        return max(CANONICAL_ACTIONS, key=lambda action: scores[action])


__all__ = [
    "FRAME_PLACEHOLDER",
    "PolicyPrefixSample",
    "SoftPrefixPolicyLM",
    "policy_user_content",
]
