from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
    from torch import nn
    from torch.nn import functional
except ImportError as exc:  # pragma: no cover - server dependency
    raise RuntimeError("modeling requires PyTorch") from exc

from .common import ContractError
from .projector import LatentResamplerProjector

FRAME_PLACEHOLDER = "<|j63_latent_frame|>"


@dataclass(frozen=True)
class PrefixSample:
    sample_id: str
    system_prompt: str
    question: str
    frames: tuple[Any, ...]
    actions: tuple[str, ...]
    frame_indices: tuple[int, ...] = ()
    incoming_actions: tuple[str, ...] = ()
    target_text: str | None = None
    example_weight: float = 1.0

    def validate(self) -> None:
        if not self.sample_id or not self.frames:
            raise ContractError("sample requires an ID and latent frames")
        if len(self.actions) != len(self.frames) - 1:
            raise ContractError("sample action count must equal frames-1")
        if self.frame_indices and len(self.frame_indices) != len(self.frames):
            raise ContractError("sample frame indices must align with frames")
        if self.incoming_actions and len(self.incoming_actions) != len(self.frames):
            raise ContractError("sample incoming actions must align with frames")
        if self.example_weight <= 0:
            raise ContractError("sample weight must be positive")


def history_user_content(
    question: str,
    actions: Sequence[str],
    frame_count: int,
    frame_indices: Sequence[int],
    incoming_actions: Sequence[str],
) -> str:
    if frame_count <= 0 or len(actions) != frame_count - 1:
        raise ContractError("history text requires frames=actions+1")
    if len(frame_indices) != frame_count or len(incoming_actions) != frame_count:
        raise ContractError("time/action context must align with frames")
    lines = ["Ordered latent observations:"]
    for index in range(frame_count):
        header = f"H{index} (time={frame_indices[index]}, incoming_action={incoming_actions[index]}):"
        lines.extend(
            (
                header,
                FRAME_PLACEHOLDER,
            )
        )
        if index < len(actions):
            lines.append(f"Action H{index}->H{index + 1}: {actions[index]}")
    lines.extend((f"Question: {question}", "Answer:"))
    return "\n".join(lines)


class SoftPrefixCausalLM(nn.Module):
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
        self.enable_thinking = enable_thinking
        tokenizer.add_special_tokens({"additional_special_tokens": [FRAME_PLACEHOLDER]})
        token_id = tokenizer.convert_tokens_to_ids(FRAME_PLACEHOLDER)
        if not isinstance(token_id, int) or token_id < 0:
            raise ContractError("tokenizer could not register latent placeholder")
        self.placeholder_id = token_id

    @property
    def input_embeddings(self) -> Any:
        value = self.base_model.get_input_embeddings()
        if value is None:
            raise ContractError("base model has no input embeddings")
        return value

    def _tokenize(self, text: str) -> list[int]:
        encoded = self.tokenizer(text, add_special_tokens=False)
        ids = (
            encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        )
        if not isinstance(ids, list) or any(not isinstance(item, int) for item in ids):
            raise ContractError("tokenizer returned an unsupported representation")
        return ids

    def _prefix_ids(self, sample: PrefixSample) -> list[int]:
        messages = [
            {"role": "system", "content": sample.system_prompt},
            {
                "role": "user",
                "content": history_user_content(
                    sample.question,
                    sample.actions,
                    len(sample.frames),
                    sample.frame_indices or tuple(range(len(sample.frames))),
                    sample.incoming_actions or ("START", *sample.actions),
                ),
            },
        ]
        kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": self.enable_thinking,
        }
        try:
            rendered = self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking")
            rendered = self.tokenizer.apply_chat_template(messages, **kwargs)
        return self._tokenize(rendered)

    def _replace_placeholders(
        self, prefix_ids: Sequence[int], projected: Sequence[Any]
    ) -> Any:
        if sum(value == self.placeholder_id for value in prefix_ids) != len(projected):
            raise ContractError("placeholder count differs from projected frames")
        embeddings = self.input_embeddings
        parameter = next(embeddings.parameters())
        pieces: list[Any] = []
        buffered: list[int] = []

        def flush() -> None:
            if buffered:
                ids = torch.tensor(buffered, dtype=torch.long, device=parameter.device)
                pieces.append(embeddings(ids))
                buffered.clear()

        cursor = 0
        for token_id in prefix_ids:
            if token_id == self.placeholder_id:
                flush()
                pieces.append(
                    projected[cursor].to(device=parameter.device, dtype=parameter.dtype)
                )
                cursor += 1
            else:
                buffered.append(token_id)
        flush()
        return torch.cat(pieces, dim=0)

    def project_samples(self, samples: Sequence[PrefixSample]) -> list[list[Any]]:
        if not samples:
            raise ContractError("cannot project an empty batch")
        flat: list[Any] = []
        indices: list[int] = []
        incoming: list[str] = []
        counts: list[int] = []
        for sample in samples:
            sample.validate()
            counts.append(len(sample.frames))
            flat.extend(sample.frames)
            indices.extend(sample.frame_indices or range(len(sample.frames)))
            incoming.extend(sample.incoming_actions or ("START", *sample.actions))
        device = next(self.projector.parameters()).device
        tensor = torch.stack([torch.as_tensor(value) for value in flat]).to(device)
        projected = self.projector(
            tensor, frame_indices=indices, incoming_actions=incoming
        )
        result: list[list[Any]] = []
        cursor = 0
        for count in counts:
            result.append([projected[index] for index in range(cursor, cursor + count)])
            cursor += count
        return result

    def _target_ids(self, text: str) -> list[int]:
        ids = self._tokenize(text)
        if not ids:
            raise ContractError("target tokenization is empty")
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and ids[-1] != eos:
            ids.append(eos)
        return ids

    def per_example_nll(self, samples: Sequence[PrefixSample]) -> Any:
        projected = self.project_samples(samples)
        embeddings = self.input_embeddings
        parameter = next(embeddings.parameters())
        losses: list[Any] = []
        for sample, frames in zip(samples, projected, strict=True):
            if sample.target_text is None:
                raise ContractError("training sample lacks target_text")
            prefix = self._replace_placeholders(self._prefix_ids(sample), frames)
            target_ids = self._target_ids(sample.target_text)
            target = torch.tensor(target_ids, dtype=torch.long, device=parameter.device)
            sequence = torch.cat((prefix, embeddings(target)), dim=0).unsqueeze(0)
            mask = torch.ones(
                sequence.shape[:2], dtype=torch.long, device=sequence.device
            )
            output = self.base_model(inputs_embeds=sequence, attention_mask=mask)
            logits = output.logits[0, prefix.shape[0] - 1 : -1]
            token_loss = functional.cross_entropy(
                logits.float(), target, reduction="none"
            )
            losses.append(token_loss.mean() * float(sample.example_weight))
        # Weights are pre-normalized to mean one over every nine-example
        # episode. Dividing by batch size preserves the registered global
        # family objective instead of renormalizing away batch composition.
        result = torch.stack(losses).sum() / len(samples)
        if not torch.isfinite(result):
            raise ContractError("language loss is non-finite")
        return result

    def _semantic_rule_ids_and_weights(
        self, text: str
    ) -> tuple[list[int], list[float]]:
        try:
            import json

            value = json.loads(text)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ContractError("rule target is not valid JSON") from exc
        if not isinstance(value, Mapping) or set(value) != {
            "switch_mapping",
            "door_response",
        }:
            raise ContractError("rule target must contain exactly two fields")
        spans: list[tuple[int, int]] = []
        cursor = 0
        for field in ("switch_mapping", "door_response"):
            literal = str(value[field])
            start = text.find(literal, cursor)
            if start < 0:
                raise ContractError("could not locate semantic rule value in target")
            spans.append((start, start + len(literal)))
            cursor = start + len(literal)
        try:
            encoded = self.tokenizer(
                text, add_special_tokens=False, return_offsets_mapping=True
            )
        except (TypeError, NotImplementedError) as exc:
            raise ContractError(
                "rule SFT requires a fast tokenizer with offset mappings"
            ) from exc
        ids = encoded["input_ids"]
        offsets = encoded.get("offset_mapping")
        if (
            not isinstance(ids, list)
            or not isinstance(offsets, list)
            or len(ids) != len(offsets)
        ):
            raise ContractError("tokenizer offset mapping is unsupported")
        weights = [0.0] * len(ids)
        for span_start, span_end in spans:
            selected = [
                index
                for index, offset in enumerate(offsets)
                if isinstance(offset, (tuple, list))
                and len(offset) == 2
                and int(offset[0]) < span_end
                and int(offset[1]) > span_start
            ]
            if not selected:
                raise ContractError("a semantic rule field has no target tokens")
            for index in selected:
                weights[index] += 0.5 / len(selected)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and ids[-1] != eos:
            ids = [*ids, eos]
            weights.append(0.0)
        return ids, weights

    def semantic_rule_nll(self, samples: Sequence[PrefixSample]) -> Any:
        """Balance the two rule values and ignore the fixed JSON shell."""

        projected = self.project_samples(samples)
        embeddings = self.input_embeddings
        parameter = next(embeddings.parameters())
        losses: list[Any] = []
        for sample, frames in zip(samples, projected, strict=True):
            if sample.target_text is None:
                raise ContractError("rule sample lacks target_text")
            prefix = self._replace_placeholders(self._prefix_ids(sample), frames)
            ids, weights = self._semantic_rule_ids_and_weights(sample.target_text)
            target = torch.tensor(ids, dtype=torch.long, device=parameter.device)
            token_weights = torch.tensor(
                weights, dtype=torch.float32, device=parameter.device
            )
            sequence = torch.cat((prefix, embeddings(target)), dim=0).unsqueeze(0)
            mask = torch.ones(
                sequence.shape[:2], dtype=torch.long, device=sequence.device
            )
            output = self.base_model(inputs_embeds=sequence, attention_mask=mask)
            logits = output.logits[0, prefix.shape[0] - 1 : -1]
            token_loss = functional.cross_entropy(
                logits.float(), target, reduction="none"
            )
            losses.append((token_loss * token_weights).sum())
        result = torch.stack(losses).mean()
        if not torch.isfinite(result):
            raise ContractError("semantic rule loss is non-finite")
        return result

    @torch.no_grad()
    def candidate_scores(
        self, sample: PrefixSample, candidates: Sequence[str]
    ) -> dict[str, float]:
        if len(candidates) < 2 or len(set(candidates)) != len(candidates):
            raise ContractError("candidate set must contain distinct alternatives")
        frames = self.project_samples((sample,))[0]
        prefix = self._replace_placeholders(self._prefix_ids(sample), frames)
        embeddings = self.input_embeddings
        parameter = next(embeddings.parameters())
        result: dict[str, float] = {}
        for candidate in candidates:
            ids = self._target_ids(candidate)
            target = torch.tensor(ids, dtype=torch.long, device=parameter.device)
            sequence = torch.cat((prefix, embeddings(target)), dim=0).unsqueeze(0)
            mask = torch.ones(
                sequence.shape[:2], dtype=torch.long, device=sequence.device
            )
            output = self.base_model(inputs_embeds=sequence, attention_mask=mask)
            logits = output.logits[0, prefix.shape[0] - 1 : -1]
            score = -functional.cross_entropy(
                logits.float(), target, reduction="mean"
            ).item()
            if not math_is_finite(score):
                raise ContractError("candidate score is non-finite")
            result[candidate] = float(score)
        return result


def math_is_finite(value: float) -> bool:
    return math.isfinite(value)


def _imports() -> tuple[Any, Any]:
    try:
        transformers = importlib.import_module("transformers")
        peft = importlib.import_module("peft")
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("training requires transformers and peft") from exc
    return transformers, peft


def _model_class(transformers: Any) -> Any:
    for name in (
        "Qwen3_5ForConditionalGeneration",
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
    ):
        value = getattr(transformers, name, None)
        if value is not None:
            return value
    raise ContractError("Transformers has no compatible model loader")


def load_base_model(
    config: Mapping[str, Any], runtime: Mapping[str, Any]
) -> tuple[Any, Any]:
    transformers, _ = _imports()
    registered = config["language_model"]
    source = str(runtime.get("model_path_or_id") or registered["model_id"])
    is_hub = source == registered["model_id"]
    if not is_hub and runtime.get("local_model_revision") != registered["revision"]:
        raise ContractError("local model requires registered revision attestation")
    source_kwargs = {"revision": registered["revision"]} if is_hub else {}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        source,
        **source_kwargs,
        **dict(runtime.get("tokenizer_load_kwargs", {})),
    )
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(str(runtime.get("dtype", "bfloat16")))
    if dtype is None:
        raise ContractError("runtime dtype must be bfloat16, float16, or float32")
    kwargs = dict(runtime.get("model_load_kwargs", {}))
    forbidden = {"revision", "torch_dtype", "dtype", "load_in_4bit", "load_in_8bit"}
    if forbidden & set(kwargs):
        raise ContractError("runtime model kwargs override scientific model state")
    kwargs["torch_dtype"] = dtype
    model = _model_class(transformers).from_pretrained(
        source, **source_kwargs, **kwargs
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def language_hidden_size(model: Any) -> int:
    embeddings = model.get_input_embeddings()
    if embeddings is None or not hasattr(embeddings, "weight"):
        raise ContractError("model has no input embedding weight")
    return int(embeddings.weight.shape[1])


def language_input_device(model: Any) -> Any:
    embeddings = model.get_input_embeddings()
    weight = getattr(embeddings, "weight", None)
    if weight is not None and weight.device.type != "meta":
        return weight.device
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise ContractError("model has no concrete input device")


def discover_lora_targets(model: Any) -> list[str]:
    excluded = ("vision", "visual", "projector", "merger", "embed", "lm_head")
    result = [
        name
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and not any(value in name.lower() for value in excluded)
        and any(
            value in name.lower()
            for value in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "up_proj",
                "down_proj",
                "gate_proj",
            )
        )
    ]
    if not result:
        raise ContractError("no language LoRA target modules were found")
    return sorted(result)


def inject_lora(model: Any, config: Mapping[str, Any]) -> Any:
    _, peft = _imports()
    item = config["rule_sft"]["lora"]
    return peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=int(item["rank"]),
            lora_alpha=int(item["alpha"]),
            lora_dropout=float(item["dropout"]),
            bias="none",
            target_modules=discover_lora_targets(model),
            task_type="CAUSAL_LM",
            inference_mode=False,
        ),
    )


def load_prompt(path: str | Path) -> str:
    try:
        value = Path(path).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ContractError(f"could not read prompt: {path}") from exc
    if not value:
        raise ContractError("prompt is empty")
    return value
