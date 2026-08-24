"""Model contracts and environment-adaptable Stage 2 builders.

This module deliberately separates the scientific model state from server
loading details.  The formal Qwen policy freezes the base model, its input
embeddings and its LM head; only the JEPA projector and rank-16 language LoRA
parameters are trainable.  A small three-stream policy is provided as a
diagnostic reference, not as a substitute for the Qwen primary arm.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from visual_rule_baseline.core import RuleConfig

from .contracts import (
    CANONICAL_ACTIONS,
    ContractError,
    GoalSpec,
    ModelOutputError,
    audit_public_payload,
    canonical_json,
)

LORA_RANK = 16
LATENT_SHAPE = (49, 768)

_MAPPINGS = ("same_color", "cross_color")
_RESPONSES = ("open_only", "toggle")
_BLIND_VALUE = "unknown"
_ALLOWED_QWEN_MODEL_LOAD_KWARGS = {
    "attn_implementation",
    "cache_dir",
    "device_map",
    "device_mesh",
    "force_download",
    "local_files_only",
    "low_cpu_mem_usage",
    "max_memory",
    "offload_folder",
    "offload_state_dict",
    "proxies",
    "resume_download",
    "token",
    "tp_plan",
    "use_safetensors",
}
_FORBIDDEN_PUBLIC_KEYS = {
    "id",
    "root",
    "root_id",
    "sample",
    "sample_id",
    "episode_id",
    "pair_id",
    "rule_id",
    "private",
    "private_state",
    "counter",
    "counters",
    "coordinates",
    "coordinate",
    "position",
    "teacher",
    "teacher_action",
    "target_action",
    "optimal_action",
    "optimal_actions",
    "gold",
    "gold_action",
    "label",
    "labels",
}


def _verified_local_snapshot_revision(
    model_source: str,
    registered_model_id: str,
    registered_revision: str,
) -> str:
    """Resolve the registered repo/revision through the local Hugging Face cache."""

    resolved = Path(model_source).resolve()
    if not resolved.is_dir():
        raise ContractError("local Qwen snapshot directory does not exist")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - installed with the runtime extra
        raise RuntimeError("local Qwen verification requires huggingface_hub") from exc
    try:
        canonical = Path(
            snapshot_download(
                repo_id=registered_model_id,
                revision=registered_revision,
                local_files_only=True,
            )
        ).resolve()
    except Exception as exc:
        raise ContractError(
            "registered Qwen repo/revision is not available in the local Hugging Face cache"
        ) from exc
    if resolved != canonical:
        raise ContractError("local Qwen source is not the registered repo/revision cache snapshot")
    return registered_revision


def _is_registered_remote_source(source: str, registered_model_id: str) -> bool:
    """A repo-id-shaped local path must never bypass local snapshot verification."""

    return source == registered_model_id and not Path(source).exists()


def require_canonical_actions(
    actions: Sequence[str], *, allow_empty: bool = True
) -> tuple[str, ...]:
    """Validate action strings without silently normalizing model-facing text."""

    values = tuple(actions)
    if not values and not allow_empty:
        raise ContractError("at least one canonical action is required")
    if any(action not in CANONICAL_ACTIONS for action in values):
        raise ContractError("action sequence contains a non-canonical action")
    return values


def _validate_public_value(value: Any, *, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(f"{path} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str) or not key:
                raise ContractError(f"{path} contains a non-string or empty key")
            normalized = key.lower()
            if normalized in _FORBIDDEN_PUBLIC_KEYS or normalized.endswith("_id"):
                raise ContractError(f"{path} exposes forbidden field {key!r}")
            _validate_public_value(nested, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _validate_public_value(nested, path=f"{path}[{index}]")
        return
    raise ContractError(f"{path} contains unsupported public JSON type {type(value).__name__}")


def canonical_public_json(
    value: Mapping[str, Any] | GoalSpec,
    *,
    label: str,
    allow_empty: bool = False,
) -> str:
    """Serialize public typed data canonically after blocking private scaffolding."""

    if isinstance(value, GoalSpec):
        value = value.to_payload()
    if not isinstance(value, Mapping) or (not value and not allow_empty):
        raise ContractError(f"{label} must be a non-empty public JSON object")
    _validate_public_value(value, path=label)
    audit_public_payload(value)
    return canonical_json(value)


@dataclass(frozen=True)
class TransitionRule:
    """The only transition-mechanism fields exposed to the policy."""

    switch_mapping: str
    door_response: str

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        allow_blind: bool = False,
    ) -> TransitionRule:
        if not isinstance(value, Mapping) or set(value) != {
            "switch_mapping",
            "door_response",
        }:
            raise ContractError(
                "TransitionRule must contain exactly switch_mapping and door_response"
            )
        raw_mapping = value["switch_mapping"]
        raw_response = value["door_response"]
        mapping = str(getattr(raw_mapping, "value", raw_mapping))
        response = str(getattr(raw_response, "value", raw_response))
        allowed_mappings = set(_MAPPINGS)
        allowed_responses = set(_RESPONSES)
        if allow_blind:
            allowed_mappings.add(_BLIND_VALUE)
            allowed_responses.add(_BLIND_VALUE)
        if mapping not in allowed_mappings or response not in allowed_responses:
            raise ContractError("TransitionRule contains an unsupported factor value")
        if (mapping == _BLIND_VALUE) != (response == _BLIND_VALUE):
            raise ContractError("rule-blind input must mask both rule factors")
        return cls(mapping, response)

    @classmethod
    def blind(cls) -> TransitionRule:
        return cls(_BLIND_VALUE, _BLIND_VALUE)

    def as_dict(self) -> dict[str, str]:
        return {
            "switch_mapping": self.switch_mapping,
            "door_response": self.door_response,
        }

    def canonical_json(self, *, allow_blind: bool = False) -> str:
        checked = TransitionRule.from_mapping(self.as_dict(), allow_blind=allow_blind)
        return canonical_json(checked.as_dict())

    @property
    def is_blind(self) -> bool:
        return self.switch_mapping == _BLIND_VALUE

    @property
    def is_c3(self) -> bool:
        return self.switch_mapping == "cross_color" and self.door_response == "toggle"


def coerce_transition_rule(
    value: TransitionRule | RuleConfig | Mapping[str, Any],
    *,
    allow_blind: bool = False,
) -> TransitionRule:
    if isinstance(value, RuleConfig):
        value = value.public_dict()
    if isinstance(value, TransitionRule):
        return TransitionRule.from_mapping(value.as_dict(), allow_blind=allow_blind)
    return TransitionRule.from_mapping(value, allow_blind=allow_blind)


def coerce_goal_spec(value: GoalSpec | Mapping[str, Any]) -> GoalSpec:
    """Require the one public GoalSpec schema owned by ``contracts.py``."""

    if isinstance(value, GoalSpec):
        return value
    if not isinstance(value, Mapping):
        raise ContractError("GoalSpec must be a GoalSpec or its exact public payload")
    return GoalSpec.from_payload(value)


def stable_public_bucket(value: Mapping[str, Any] | GoalSpec, *, label: str, buckets: int) -> int:
    """Map public typed metadata to a stable diagnostic embedding bucket."""

    if buckets <= 0:
        raise ContractError("bucket count must be positive")
    payload = canonical_public_json(value, label=label, allow_empty=True).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % buckets


try:  # Optional locally; required only on the execution server.
    import torch
    from torch import nn
    from torch.nn import functional
except ImportError:  # pragma: no cover - exercised by dependency-light contract tests
    torch = None
    nn = None
    functional = None


_ModuleBase = nn.Module if nn is not None else object


def _require_torch() -> tuple[Any, Any, Any]:
    if torch is None or nn is None or functional is None:
        raise RuntimeError("model execution requires PyTorch on the server")
    return torch, nn, functional


class CompactThreeStreamActionScorer(_ModuleBase):
    """Small visual/history/rule-goal policy used only as a learnability diagnostic.

    The visual stream attends over the current 49 JEPA patches.  The history
    stream consumes every observed frame together with the preceding action and
    public status.  The typed stream embeds the two rule factors and public goal.
    Public status and goal objects use stable hash buckets; this compact model is
    therefore a diagnostic, not the final open-vocabulary interface.
    """

    def __init__(
        self,
        *,
        latent_dim: int = LATENT_SHAPE[1],
        hidden_size: int = 256,
        attention_heads: int = 4,
        status_buckets: int = 257,
        goal_buckets: int = 257,
        dropout: float = 0.1,
    ) -> None:
        _torch, _nn, _functional = _require_torch()
        super().__init__()
        if min(latent_dim, hidden_size, attention_heads, status_buckets, goal_buckets) <= 0:
            raise ContractError("compact model dimensions must be positive")
        if hidden_size % attention_heads:
            raise ContractError("compact hidden_size must be divisible by attention_heads")
        self.latent_dim = int(latent_dim)
        self.hidden_size = int(hidden_size)
        self.status_buckets = int(status_buckets)
        self.goal_buckets = int(goal_buckets)
        self.frame_projection = _nn.Linear(latent_dim, hidden_size)
        self.frame_norm = _nn.LayerNorm(hidden_size)
        self.current_query = _nn.Parameter(_torch.empty(1, 1, hidden_size))
        self.current_attention = _nn.MultiheadAttention(
            hidden_size, attention_heads, dropout=float(dropout), batch_first=True
        )
        # +1 reserves index zero for the start of history.
        self.action_embedding = _nn.Embedding(len(CANONICAL_ACTIONS) + 1, hidden_size)
        self.status_embedding = _nn.Embedding(status_buckets, hidden_size)
        self.history_gru = _nn.GRU(hidden_size, hidden_size, batch_first=True)
        # Third entries represent the explicit rule-blind sentinel for diagnostic use.
        self.mapping_embedding = _nn.Embedding(3, hidden_size)
        self.response_embedding = _nn.Embedding(3, hidden_size)
        self.goal_embedding = _nn.Embedding(goal_buckets, hidden_size)
        self.fusion = _nn.Sequential(
            _nn.LayerNorm(hidden_size * 5),
            _nn.Linear(hidden_size * 5, hidden_size * 2),
            _nn.GELU(),
            _nn.Dropout(float(dropout)),
            _nn.Linear(hidden_size * 2, len(CANONICAL_ACTIONS)),
        )
        _nn.init.normal_(self.current_query, mean=0.0, std=0.02)

    @property
    def device(self) -> Any:
        return next(self.parameters()).device

    def _frame_tensor(self, frame: Any) -> Any:
        tensor = torch.as_tensor(frame, device=self.device)
        if tensor.ndim != 2 or tuple(tensor.shape) != LATENT_SHAPE:
            raise ContractError(f"JEPA frame must have shape {LATENT_SHAPE}")
        if not torch.isfinite(tensor).all():
            raise ContractError("JEPA frame contains non-finite values")
        return tensor.to(dtype=self.frame_projection.weight.dtype)

    def _encode_one(self, sample: Any) -> Any:
        sample.validate()
        frames = [self._frame_tensor(frame) for frame in sample.history_latents]
        projected = [self.frame_norm(self.frame_projection(frame)) for frame in frames]

        query = self.current_query.to(dtype=projected[-1].dtype)
        current, _ = self.current_attention(
            query, projected[-1].unsqueeze(0), projected[-1].unsqueeze(0), need_weights=False
        )
        current = current[:, 0, :]

        history_steps: list[Any] = []
        for index, frame in enumerate(projected):
            pooled = frame.mean(dim=0)
            if index == 0:
                action_index = 0
                status_index = stable_public_bucket(
                    {}, label="history_status", buckets=self.status_buckets
                )
            else:
                action_index = CANONICAL_ACTIONS.index(sample.history_actions[index - 1]) + 1
                status_index = stable_public_bucket(
                    {"status": sample.history_statuses[index - 1]},
                    label="history_status",
                    buckets=self.status_buckets,
                )
            pooled = (
                pooled
                + self.action_embedding(torch.tensor(action_index, device=self.device))
                + self.status_embedding(torch.tensor(status_index, device=self.device))
            )
            history_steps.append(pooled)
        _, history_hidden = self.history_gru(torch.stack(history_steps).unsqueeze(0))
        history = history_hidden[-1]

        rule = coerce_transition_rule(sample.transition_rule, allow_blind=True)
        mapping_index = {
            "same_color": 0,
            "cross_color": 1,
            _BLIND_VALUE: 2,
        }[rule.switch_mapping]
        response_index = {"open_only": 0, "toggle": 1, _BLIND_VALUE: 2}[rule.door_response]
        mapping = self.mapping_embedding(torch.tensor([mapping_index], device=self.device))
        response = self.response_embedding(torch.tensor([response_index], device=self.device))
        goal_index = stable_public_bucket(
            coerce_goal_spec(sample.goal_spec),
            label="goal_spec",
            buckets=self.goal_buckets,
        )
        goal = self.goal_embedding(torch.tensor([goal_index], device=self.device))
        return torch.cat((current, history, mapping, response, goal), dim=-1)

    def forward(self, samples: Sequence[Any]) -> Any:
        if not samples:
            raise ContractError("compact policy batch is empty")
        fused = torch.cat([self._encode_one(sample) for sample in samples], dim=0)
        logits = self.fusion(fused)
        if not torch.isfinite(logits).all():
            raise ModelOutputError("compact policy produced non-finite logits")
        return logits

    def candidate_log_scores(self, samples: Sequence[Any]) -> Any:
        return functional.log_softmax(self.forward(samples).float(), dim=-1)

    def optimal_set_marginal_loss(
        self,
        samples: Sequence[Any],
        *,
        sample_weights: Sequence[float] | None = None,
    ) -> Any:
        scores = self.candidate_log_scores(samples)
        mask = torch.zeros_like(scores, dtype=torch.bool)
        for row, sample in enumerate(samples):
            actions = require_canonical_actions(sample.optimal_actions, allow_empty=False)
            for action in set(actions):
                mask[row, CANONICAL_ACTIONS.index(action)] = True
        losses = -torch.logsumexp(scores.masked_fill(~mask, float("-inf")), dim=-1)
        return _weighted_mean(losses, sample_weights)

    def score_candidates(self, sample: Any) -> dict[str, float]:
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                values = self.candidate_log_scores((sample,))[0].cpu().tolist()
        finally:
            self.train(was_training)
        return dict(zip(CANONICAL_ACTIONS, (float(value) for value in values), strict=True))


def _weighted_mean(values: Any, weights: Sequence[float] | None) -> Any:
    if weights is None:
        result = values.mean()
    else:
        if len(weights) != int(values.shape[0]):
            raise ContractError("sample weight count differs from batch")
        tensor = torch.as_tensor(weights, dtype=values.dtype, device=values.device)
        if not torch.isfinite(tensor).all() or (tensor <= 0).any():
            raise ContractError("sample weights must be finite and positive")
        # Weights are globally normalized by root.  Re-normalizing within a
        # microbatch would change the registered root-macro estimand.
        result = (values * tensor).mean()
    if not torch.isfinite(result):
        raise ContractError("loss is non-finite")
    return result


def discover_language_lora_targets(model: Any) -> list[str]:
    """Resolve language-only linear projections and exclude all visual modules."""

    _torch, _nn, _functional = _require_torch()
    suffixes = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    excluded = ("vision", "visual", "merger", "connector", "projector", "lm_head")
    candidates = [
        name
        for name, module in model.named_modules()
        if isinstance(module, _nn.Linear)
        and name.split(".")[-1] in suffixes
        and not any(marker in name.lower() for marker in excluded)
    ]
    language_candidates = [
        name
        for name in candidates
        if any(marker in name.lower() for marker in ("language", "text", "model.layers"))
    ]
    targets = sorted(set(language_candidates or candidates))
    if not targets:
        raise ContractError("no language projection modules were found for LoRA")
    return targets


def validate_language_lora_target_coverage(
    targets: Sequence[str],
    *,
    num_hidden_layers: int,
    full_attention_layers: Sequence[int],
) -> tuple[str, ...]:
    """Require every registered MLP/full-attention projection exactly once per layer."""

    if isinstance(targets, (str, bytes)) or not targets:
        raise ContractError("language LoRA target set is empty or malformed")
    layer_count = int(num_hidden_layers)
    attention_layers = tuple(int(layer) for layer in full_attention_layers)
    if (
        layer_count <= 0
        or len(set(attention_layers)) != len(attention_layers)
        or any(layer < 0 or layer >= layer_count for layer in attention_layers)
    ):
        raise ContractError("registered language layer topology is malformed")
    mlp_suffixes = {"gate_proj", "up_proj", "down_proj"}
    attention_suffixes = {"q_proj", "k_proj", "v_proj", "o_proj"}
    expected = {(layer, suffix) for layer in range(layer_count) for suffix in mlp_suffixes} | {
        (layer, suffix) for layer in attention_layers for suffix in attention_suffixes
    }
    observed: list[tuple[int, str]] = []
    normalized: list[str] = []
    for raw_name in targets:
        if not isinstance(raw_name, str) or not raw_name:
            raise ContractError("language LoRA target name is malformed")
        parts = raw_name.split(".")
        layer_positions = [
            index
            for index, part in enumerate(parts[:-1])
            if part == "layers" and index + 1 < len(parts) and parts[index + 1].isdigit()
        ]
        if len(layer_positions) != 1:
            raise ContractError("language LoRA target lacks one resolved layer index")
        layer = int(parts[layer_positions[0] + 1])
        suffix = parts[-1]
        if (layer, suffix) not in expected:
            raise ContractError("language LoRA target lies outside the registered architecture")
        observed.append((layer, suffix))
        normalized.append(raw_name)
    if len(observed) != len(expected) or set(observed) != expected:
        raise ContractError("language LoRA targets do not cover the registered architecture")
    return tuple(sorted(normalized))


def audit_qwen_trainable_scope(policy: Any) -> dict[str, Any]:
    """Fail closed if anything beyond projector and language LoRA can train."""

    projector_names = [
        f"projector.{name}"
        for name, parameter in policy.projector.named_parameters()
        if parameter.requires_grad
    ]
    if not projector_names:
        raise ContractError("the JEPA projector has no trainable parameters")
    lora_names: list[str] = []
    forbidden: list[str] = []
    for name, parameter in policy.base_model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "lora_" in name.lower():
            lora_names.append(f"base_model.{name}")
        else:
            forbidden.append(f"base_model.{name}")
    if not lora_names:
        raise ContractError("the Qwen policy has no trainable LoRA parameters")
    if forbidden:
        raise ContractError(f"forbidden trainable base parameters: {forbidden[:8]}")
    return {
        "lora_rank": LORA_RANK,
        "projector_parameter_count": sum(
            parameter.numel()
            for parameter in policy.projector.parameters()
            if parameter.requires_grad
        ),
        "lora_parameter_count": sum(
            parameter.numel()
            for parameter in policy.base_model.parameters()
            if parameter.requires_grad
        ),
        "projector_parameter_names": sorted(projector_names),
        "lora_parameter_names": sorted(lora_names),
        "trainable_parameter_names": sorted(projector_names + lora_names),
    }


def build_qwen_soft_prefix_policy(
    *,
    model_source: str,
    model_revision: str | None,
    projector_kwargs: Mapping[str, Any],
    model_load_kwargs: Mapping[str, Any] | None = None,
    tokenizer_load_kwargs: Mapping[str, Any] | None = None,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    initialization_seed: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Reference Qwen loader; server code may replace loading, never model scope."""

    _torch, _nn, _functional = _require_torch()
    try:
        import peft
        import transformers
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("Qwen policy loading requires transformers and peft") from exc
    if not model_source:
        raise ContractError("model_source is empty")
    revision_kwargs = {"revision": model_revision} if model_revision else {}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_source,
        **revision_kwargs,
        **dict(tokenizer_load_kwargs or {}),
    )
    loader = None
    for loader_name in (
        "Qwen3_5ForConditionalGeneration",
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
    ):
        loader = getattr(transformers, loader_name, None)
        if loader is not None:
            break
    if loader is None:
        raise ContractError("Transformers lacks a compatible Qwen causal loader")
    base_model = loader.from_pretrained(
        model_source,
        **revision_kwargs,
        **dict(model_load_kwargs or {}),
    )
    observed_revision = getattr(getattr(base_model, "config", None), "_commit_hash", None)
    if (
        model_revision
        and observed_revision is not None
        and str(observed_revision) != model_revision
    ):
        raise ContractError("loaded Qwen revision differs from the registered revision")
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)
    targets = discover_language_lora_targets(base_model)
    if initialization_seed is not None:
        random.seed(int(initialization_seed))
        _torch.manual_seed(int(initialization_seed))
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(int(initialization_seed))
    lora_config = peft.LoraConfig(
        r=LORA_RANK,
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        bias="none",
        task_type=peft.TaskType.CAUSAL_LM,
        target_modules=targets,
    )
    base_model = peft.get_peft_model(base_model, lora_config)
    # PEFT versions differ in defaults; make the intended state explicit.
    for name, parameter in base_model.named_parameters():
        parameter.requires_grad_("lora_" in name.lower())
    embeddings = base_model.get_input_embeddings()
    if embeddings is None:
        raise ContractError("base model does not expose input embeddings")
    for parameter in embeddings.parameters():
        parameter.requires_grad_(False)
    output_embeddings = base_model.get_output_embeddings()
    if output_embeddings is not None:
        for parameter in output_embeddings.parameters():
            parameter.requires_grad_(False)

    from .projector import LatentResamplerProjector
    from .soft_prefix import SoftPrefixPolicyLM

    model_config = base_model.config
    text_config = getattr(model_config, "text_config", None)
    hidden_size = int(
        getattr(text_config, "hidden_size", 0) or getattr(model_config, "hidden_size", 0)
    )
    if hidden_size <= 0:
        raise ContractError("could not resolve Qwen language hidden size")
    num_hidden_layers = int(
        getattr(text_config, "num_hidden_layers", 0)
        or getattr(model_config, "num_hidden_layers", 0)
    )
    if num_hidden_layers <= 0:
        raise ContractError("could not resolve Qwen language layer count")
    projector_config = dict(projector_kwargs)
    supplied_hidden = projector_config.pop("llm_hidden_size", hidden_size)
    if int(supplied_hidden) != hidden_size:
        raise ContractError("projector LLM width differs from the loaded language model")
    projector = LatentResamplerProjector(
        llm_hidden_size=hidden_size,
        **projector_config,
    )
    policy = SoftPrefixPolicyLM(base_model=base_model, tokenizer=tokenizer, projector=projector)
    scope = audit_qwen_trainable_scope(policy)
    return policy, {
        "model_source": model_source,
        "model_revision": model_revision,
        "initialization_seed": initialization_seed,
        "llm_hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "projector_contract": {
            "latent_dim": projector.latent_dim,
            "patch_count": projector.patch_count,
            "soft_tokens_per_frame": projector.soft_tokens_per_frame,
            "attention_heads": int(projector.attention.num_heads),
            "mlp_width": int(projector.mlp[0].out_features),
            "dropout": float(projector.attention.dropout),
        },
        "lora_targets": targets,
        "trainable_scope": scope,
        "scientific_state": "frozen_base_embedding_lm_head_plus_projector_rank16_language_lora",
    }


def build_qwen_policy_from_config(
    *,
    runtime: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    initialization_seed: int,
) -> tuple[Any, dict[str, Any]]:
    """Bind the adaptable loader to the canonical model/projector/LoRA state."""

    from .config import load_config, validate_config

    experiment = load_config() if config is None else dict(config)
    validate_config(experiment)
    language = experiment.get("language_model")
    projector = experiment.get("projector")
    training = experiment.get("training")
    runtime_language = runtime.get("language_model")
    if not all(
        isinstance(value, Mapping) for value in (language, projector, training, runtime_language)
    ):
        raise ContractError("config/runtime lacks a language, projector or training object")
    registered_seeds = tuple(training.get("seeds", ()))
    if int(initialization_seed) not in registered_seeds:
        raise ContractError("Qwen initialization seed is not registered")
    lora = training.get("lora")
    if not isinstance(lora, Mapping) or int(lora.get("rank", -1)) != LORA_RANK:
        raise ContractError("formal Qwen LoRA rank differs from 16")
    registered_source = str(language.get("model_id", ""))
    source = str(runtime_language.get("path_or_id") or registered_source)
    registered_revision = str(language.get("revision", ""))
    if not source or not registered_revision:
        raise ContractError("canonical language model identity is incomplete")
    is_registered_remote = _is_registered_remote_source(source, registered_source)
    local_snapshot_revision = None
    if not is_registered_remote:
        local_snapshot_revision = _verified_local_snapshot_revision(
            source,
            registered_source,
            registered_revision,
        )
    dtype_name = str(runtime_language.get("dtype", "bfloat16"))
    dtype_by_name = {
        "bfloat16": _require_torch()[0].bfloat16,
        "float32": _require_torch()[0].float32,
    }
    if dtype_name not in dtype_by_name:
        raise ContractError("reference Qwen loader supports bfloat16 or float32")
    load_kwargs = dict(runtime_language.get("load_kwargs", {}))
    unsupported_load_kwargs = sorted(set(load_kwargs) - _ALLOWED_QWEN_MODEL_LOAD_KWARGS)
    if unsupported_load_kwargs:
        raise ContractError(
            "runtime load_kwargs contains unsupported identity-sensitive keys: "
            + ", ".join(unsupported_load_kwargs)
        )
    load_kwargs["torch_dtype"] = dtype_by_name[dtype_name]
    result, identity = build_qwen_soft_prefix_policy(
        model_source=source,
        model_revision=registered_revision if is_registered_remote else None,
        projector_kwargs={
            "llm_hidden_size": int(language["text_hidden_size"]),
            "latent_dim": int(projector["latent_dim"]),
            "patch_count": int(projector["patch_count"]),
            "soft_tokens_per_frame": int(projector["soft_tokens_per_frame"]),
            "attention_heads": int(projector["attention_heads"]),
            "mlp_width": int(projector["mlp_width"]),
            "dropout": float(projector["dropout"]),
        },
        model_load_kwargs=load_kwargs,
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        initialization_seed=int(initialization_seed),
    )
    if identity.get("llm_hidden_size") != int(language["text_hidden_size"]) or identity.get(
        "num_hidden_layers"
    ) != int(language["num_hidden_layers"]):
        raise ContractError("loaded Qwen language layer count differs from the registered model")
    validate_language_lora_target_coverage(
        identity["lora_targets"],
        num_hidden_layers=int(language["num_hidden_layers"]),
        full_attention_layers=language["full_attention_layers"],
    )
    identity.update(
        {
            "registered_model_id": registered_source,
            "registered_revision": registered_revision,
            "runtime_source_mode": (
                "registered_remote" if is_registered_remote else "verified_local_snapshot"
            ),
            "resolved_local_snapshot_revision": local_snapshot_revision,
            "dtype": dtype_name,
        }
    )
    return result, identity


def build_compact_policy_from_config(
    config: Mapping[str, Any] | None = None,
    *,
    initialization_seed: int,
) -> CompactThreeStreamActionScorer:
    from .config import load_config, validate_config

    experiment = load_config() if config is None else dict(config)
    validate_config(experiment)
    compact = experiment.get("compact_model")
    if not isinstance(compact, Mapping):
        raise ContractError("config lacks compact_model")
    seeds = tuple(int(value) for value in experiment["training"]["seeds"])
    if int(initialization_seed) not in seeds:
        raise ContractError("compact initialization seed is not registered")
    random.seed(int(initialization_seed))
    server_torch = _require_torch()[0]
    server_torch.manual_seed(int(initialization_seed))
    if server_torch.cuda.is_available():
        server_torch.cuda.manual_seed_all(int(initialization_seed))
    return CompactThreeStreamActionScorer(
        latent_dim=LATENT_SHAPE[1],
        hidden_size=int(compact["hidden_dim"]),
        attention_heads=int(compact["attention_heads"]),
        dropout=float(compact["dropout"]),
    )


__all__ = [
    "CANONICAL_ACTIONS",
    "LATENT_SHAPE",
    "LORA_RANK",
    "CompactThreeStreamActionScorer",
    "ContractError",
    "TransitionRule",
    "audit_qwen_trainable_scope",
    "build_compact_policy_from_config",
    "build_qwen_policy_from_config",
    "build_qwen_soft_prefix_policy",
    "canonical_public_json",
    "coerce_goal_spec",
    "coerce_transition_rule",
    "discover_language_lora_targets",
    "require_canonical_actions",
    "stable_public_bucket",
    "validate_language_lora_target_coverage",
]
