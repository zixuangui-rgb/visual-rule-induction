"""Matched Stage 2 recipes and a minimal root-blocked reference trainer."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import PROTOCOL_ID
from .config import load_config, sha256_file, sha256_value, validate_config
from .models import (
    LATENT_SHAPE,
    ContractError,
    TransitionRule,
    audit_qwen_trainable_scope,
    coerce_transition_rule,
)
from .soft_prefix import PolicyPrefixSample


@dataclass(frozen=True)
class RecipeSpec:
    name: str
    model_family: str
    expose_rule: bool
    shuffle_rule: bool
    expose_history: bool
    expose_visual: bool
    exclude_c3_from_training: bool = False


_IMPLEMENTED_RECIPES: dict[str, RecipeSpec] = {
    "qwen_full": RecipeSpec("qwen_full", "qwen", True, False, True, True),
    "qwen_rule_blind": RecipeSpec("qwen_rule_blind", "qwen", False, False, True, True),
    "qwen_rule_shuffled": RecipeSpec("qwen_rule_shuffled", "qwen", True, True, True, True),
    "qwen_history_blind": RecipeSpec("qwen_history_blind", "qwen", True, False, False, True),
    "qwen_visual_blind": RecipeSpec("qwen_visual_blind", "qwen", True, False, True, False),
    "qwen_c3_composition": RecipeSpec("qwen_c3_composition", "qwen", True, False, True, True, True),
    "compact_full": RecipeSpec("compact_full", "compact", True, False, True, True),
}


def _recipes_from_config() -> dict[str, RecipeSpec]:
    """Bind executable recipe behavior to the canonical machine contract."""

    registered = load_config().get("recipes", {})
    if not isinstance(registered, Mapping) or set(registered) != set(_IMPLEMENTED_RECIPES):
        raise ContractError("implemented recipe keys differ from config/experiment.json")
    for name, recipe in _IMPLEMENTED_RECIPES.items():
        entry = registered.get(name)
        if not isinstance(entry, Mapping) or entry.get("family") != recipe.model_family:
            raise ContractError(f"implemented family differs for registered recipe {name}")
    return dict(_IMPLEMENTED_RECIPES)


RECIPES = _recipes_from_config()


def require_recipe(name: str) -> RecipeSpec:
    try:
        return RECIPES[str(name)]
    except KeyError as exc:
        raise ContractError(f"unsupported Stage 2 training recipe: {name!r}") from exc


def _blank_latent_like(frame: Any) -> Any:
    shape = getattr(frame, "shape", None)
    if shape is not None and tuple(shape) != LATENT_SHAPE:
        raise ContractError(f"visual-blind source latent shape differs from {LATENT_SHAPE}")
    new_zeros = getattr(frame, "new_zeros", None)
    if callable(new_zeros):
        return new_zeros(LATENT_SHAPE)
    try:
        value = frame * 0
    except (TypeError, ValueError, RuntimeError):
        value = None
    if getattr(value, "shape", None) is not None and tuple(value.shape) == LATENT_SHAPE:
        return value
    return tuple(tuple(0.0 for _ in range(LATENT_SHAPE[1])) for _ in range(LATENT_SHAPE[0]))


def build_rule_derangement(
    rules: Sequence[TransitionRule | Mapping[str, Any]],
    *,
    seed: int,
) -> tuple[TransitionRule, ...]:
    """Preserve the joint rule multiset while assigning every row a wrong rule."""

    original = tuple(coerce_transition_rule(rule) for rule in rules)
    unique = sorted(set(original), key=lambda rule: (rule.switch_mapping, rule.door_response))
    if len(unique) < 2:
        raise ContractError("rule-shuffled control requires at least two rule values")
    candidates = list(itertools.permutations(unique))
    random.Random(int(seed)).shuffle(candidates)
    source_counts = Counter(original)
    for candidate in candidates:
        mapping = dict(zip(unique, candidate, strict=True))
        if any(mapping[rule] == rule for rule in unique):
            continue
        result = tuple(mapping[rule] for rule in original)
        if Counter(result) == source_counts:
            return result
    raise ContractError(
        "registered rules cannot be deranged while preserving their joint distribution"
    )


def apply_recipe(
    sample: PolicyPrefixSample,
    recipe_name: str,
    *,
    shuffled_rule: TransitionRule | Mapping[str, Any] | None = None,
    blank_latent_factory: Callable[[Any], Any] | None = None,
) -> PolicyPrefixSample:
    """Apply exactly one registered information ablation to a policy sample."""

    sample.validate(require_labels=True)
    recipe = require_recipe(recipe_name)
    if recipe.shuffle_rule:
        if shuffled_rule is None:
            raise ContractError("rule_shuffled recipe requires a registered derangement")
        replacement_rule = coerce_transition_rule(shuffled_rule)
        if replacement_rule == coerce_transition_rule(sample.transition_rule):
            raise ContractError("rule_shuffled recipe assigned the correct rule")
    elif recipe.expose_rule:
        replacement_rule = coerce_transition_rule(sample.transition_rule)
    else:
        replacement_rule = TransitionRule.blind()

    frames = sample.history_latents
    actions = sample.history_actions
    statuses = sample.history_statuses
    make_blank = blank_latent_factory or _blank_latent_like
    if not recipe.expose_history:
        # Retain only the actually observed current frame.  Keeping masked slots
        # would leak the number of preceding events, which is itself the causal
        # signal in history_direct.
        frames = (frames[-1],)
        actions = ()
        statuses = ()
    if not recipe.expose_visual:
        blank = make_blank(frames[0])
        frames = tuple(blank for _ in frames)
    transformed = replace(
        sample,
        history_latents=tuple(frames),
        history_actions=tuple(actions),
        history_statuses=tuple(statuses),
        transition_rule=replacement_rule,
    )
    transformed.validate(require_labels=True)
    return transformed


def prepare_recipe_samples(
    samples: Sequence[PolicyPrefixSample],
    recipe_name: str,
    *,
    rule_shuffle_seed: int | None = None,
    shuffle_group_ids: Sequence[str] | None = None,
    blank_latent_factory: Callable[[Any], Any] | None = None,
) -> tuple[PolicyPrefixSample, ...]:
    """Freeze recipe transformations once, before any epoch-level shuffling."""

    recipe = require_recipe(recipe_name)
    canonical_shuffle_seed = int(load_config()["design"]["randomization"]["rule_shuffle_seed"])
    resolved_shuffle_seed = (
        canonical_shuffle_seed if rule_shuffle_seed is None else int(rule_shuffle_seed)
    )
    if resolved_shuffle_seed != canonical_shuffle_seed:
        raise ContractError("rule-shuffle seed differs from config/experiment.json")
    values = tuple(samples)
    if not values:
        raise ContractError("training sample collection is empty")
    for sample in values:
        sample.validate(require_labels=True)
    if recipe.exclude_c3_from_training:
        values = tuple(
            sample for sample in values if not coerce_transition_rule(sample.transition_rule).is_c3
        )
        if not values:
            raise ContractError("C3-composition training has no non-C3 samples")
    if recipe.shuffle_rule:
        if shuffle_group_ids is None or len(shuffle_group_ids) != len(samples):
            raise ContractError(
                "qwen_rule_shuffled requires one split-and-panel group ID per sample"
            )
        groups = tuple(shuffle_group_ids)
        if recipe.exclude_c3_from_training:
            groups = tuple(
                group
                for sample, group in zip(samples, groups, strict=True)
                if not coerce_transition_rule(sample.transition_rule).is_c3
            )
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, group in enumerate(groups):
            if not isinstance(group, str) or not group:
                raise ContractError("rule-shuffle group IDs must be non-empty strings")
            grouped[group].append(index)
        assignments: list[TransitionRule | None] = [None] * len(values)
        for group in sorted(grouped):
            indices = grouped[group]
            group_seed = int.from_bytes(
                hashlib.sha256(f"{resolved_shuffle_seed}:{group}".encode()).digest()[:8],
                "big",
            )
            group_rules = build_rule_derangement(
                [values[index].transition_rule for index in indices], seed=group_seed
            )
            for index, assigned in zip(indices, group_rules, strict=True):
                assignments[index] = assigned
        if any(value is None for value in assignments):
            raise ContractError("rule-shuffle assignments are incomplete")
        shuffled = tuple(assignments)
    else:
        shuffled = (None,) * len(values)
    return tuple(
        apply_recipe(
            sample,
            recipe_name,
            shuffled_rule=assigned,
            blank_latent_factory=blank_latent_factory,
        )
        for sample, assigned in zip(values, shuffled, strict=True)
    )


def root_blocked_schedule(
    root_ids: Sequence[str],
    *,
    seed: int,
    epochs: int,
) -> tuple[tuple[int, ...], ...]:
    """Use root blocks so repeated decisions never masquerade as independent rows."""

    if epochs <= 0 or not root_ids:
        raise ContractError("root-blocked schedule requires roots and positive epochs")
    by_root: dict[str, list[int]] = defaultdict(list)
    for index, root_id in enumerate(root_ids):
        if not isinstance(root_id, str) or not root_id:
            raise ContractError("root_ids contain an empty identifier")
        by_root[root_id].append(index)
    schedules: list[tuple[int, ...]] = []
    expected = list(range(len(root_ids)))
    for epoch in range(int(epochs)):
        rng = random.Random(int(seed) + epoch)
        roots = sorted(by_root)
        rng.shuffle(roots)
        indices: list[int] = []
        for root_id in roots:
            within = list(by_root[root_id])
            rng.shuffle(within)
            indices.extend(within)
        if sorted(indices) != expected:
            raise ContractError("training schedule omitted or duplicated records")
        schedules.append(tuple(indices))
    return tuple(schedules)


def root_macro_weights(root_ids: Sequence[str]) -> tuple[float, ...]:
    """Return globally mean-one weights giving every root equal total mass."""

    counts = Counter(root_ids)
    if not counts or "" in counts:
        raise ContractError("root weights require non-empty root identifiers")
    normalizer = len(root_ids) / len(counts)
    weights = tuple(normalizer / counts[root_id] for root_id in root_ids)
    if not math.isclose(sum(weights) / len(weights), 1.0, rel_tol=1e-10):
        raise ContractError("root weights do not have global mean one")
    return weights


def schedule_sha256(schedule: Sequence[Sequence[int]]) -> str:
    payload = json.dumps(schedule, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_formal_training_records(
    records: Sequence[Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    """Require the complete registered train split before a formal checkpoint."""

    validate_config(config)
    expected_roots = int(config["design"]["splits"]["train"]["roots"])
    expected_per_root = int(config["design"]["decisions_per_root"])
    if len(records) != expected_roots * expected_per_root:
        raise ContractError("formal training decision denominator differs")
    by_root: dict[str, list[Any]] = defaultdict(list)
    rule_counts: Counter[str] = Counter()
    expected_panels = {
        panel: int(spec["records_per_root"])
        for panel, spec in config["design"]["decision_panels"].items()
    }
    for record in records:
        if getattr(record, "split", None) != "train":
            raise ContractError("formal training accepts the train split only")
        root_id = getattr(record, "root_id", None)
        panel = getattr(record, "panel", None)
        rule = getattr(record, "rule", None)
        if not isinstance(root_id, str) or panel not in expected_panels or rule is None:
            raise ContractError("formal training record identity is malformed")
        by_root[root_id].append(record)
        rule_counts[str(rule.config_id.value)] += 1
    if len(by_root) != expected_roots:
        raise ContractError("formal training root denominator differs")
    for root_records in by_root.values():
        panel_counts = Counter(str(record.panel) for record in root_records)
        if len(root_records) != expected_per_root or dict(panel_counts) != expected_panels:
            raise ContractError("formal training root/panel composition differs")
    expected_rules = {
        rule: int(count) * expected_roots
        for rule, count in config["training"]["expected_rule_records_per_root"].items()
    }
    if dict(sorted(rule_counts.items())) != expected_rules:
        raise ContractError("formal training rule-record composition differs")
    return {
        "input_split": "train",
        "input_records": len(records),
        "input_roots": len(by_root),
        "input_rule_class_counts": expected_rules,
    }


def validate_formal_training_summary(
    summary: Mapping[str, Any],
    *,
    recipe_name: str,
    seed: int,
    config: Mapping[str, Any],
) -> None:
    """Validate the receipt fields that distinguish formal training from smoke work."""

    validate_config(config)
    recipe = require_recipe(recipe_name)
    expected_roots = int(config["design"]["splits"]["train"]["roots"])
    expected_rules = {
        rule: int(count) * expected_roots
        for rule, count in config["training"]["expected_rule_records_per_root"].items()
    }
    expected_input_records = expected_roots * int(config["design"]["decisions_per_root"])
    expected_processed = sum(
        count
        for rule, count in expected_rules.items()
        if rule in set(config["recipes"][recipe_name]["train_rules"])
    )
    exact = {
        "recipe": recipe_name,
        "seed": int(seed),
        "family": recipe.model_family,
        "epochs": int(config["training"]["epochs"]),
        "records": expected_processed,
        "roots": expected_roots,
        "global_batch_size": int(config["training"]["global_effective_batch_size"]),
        "input_split": "train",
        "input_records": expected_input_records,
        "input_roots": expected_roots,
        "input_rule_class_counts": expected_rules,
        "performance_gate": None,
    }
    if any(summary.get(key) != value for key, value in exact.items()):
        raise ContractError("formal training summary identity or denominator differs")
    expected_steps = int(config["training"]["epochs"]) * math.ceil(
        expected_processed / int(config["training"]["global_effective_batch_size"])
    )
    if summary.get("optimizer_steps") != expected_steps:
        raise ContractError("formal training optimizer-step count differs")
    for field in (
        "schedule_sha256",
        "initial_trainable_state_sha256",
        "training_records_sha256",
        "training_latent_manifest_sha256",
        "training_implementation_identity_sha256",
        "prompt_sha256",
    ):
        if not _is_sha256(summary.get(field)):
            raise ContractError(f"formal training summary lacks {field}")
    if not isinstance(summary.get("training_records_path"), str) or not isinstance(
        summary.get("prompt_path"), str
    ):
        raise ContractError("formal training source paths are missing")
    for field in ("micro_batch_size",):
        value = summary.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ContractError(f"formal training summary has invalid {field}")
    loss = summary.get("final_epoch_mean_loss")
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
        raise ContractError("formal training summary has invalid final loss")


def build_optimizer(
    model: Any,
    recipe_name: str,
    *,
    config: Mapping[str, Any] | None = None,
    projector_learning_rate: float | None = None,
    lora_learning_rate: float | None = None,
    compact_learning_rate: float | None = None,
    weight_decay: float | None = None,
) -> Any:
    """Build matched parameter groups while preserving the registered scope."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("training requires PyTorch") from exc
    recipe = require_recipe(recipe_name)
    experiment = load_config() if config is None else dict(config)
    validate_config(experiment)
    registered = experiment.get("training")
    if not isinstance(registered, Mapping):
        raise ContractError("config lacks the registered training object")
    resolved_projector_lr = float(
        registered["projector_learning_rate"]
        if projector_learning_rate is None
        else projector_learning_rate
    )
    resolved_lora_lr = float(
        registered["lora_learning_rate"] if lora_learning_rate is None else lora_learning_rate
    )
    resolved_compact_lr = float(
        registered["compact_learning_rate"]
        if compact_learning_rate is None
        else compact_learning_rate
    )
    resolved_weight_decay = float(
        registered["weight_decay"] if weight_decay is None else weight_decay
    )
    expected_values = {
        "projector_learning_rate": resolved_projector_lr,
        "lora_learning_rate": resolved_lora_lr,
        "compact_learning_rate": resolved_compact_lr,
        "weight_decay": resolved_weight_decay,
    }
    for key, observed in expected_values.items():
        if not math.isclose(observed, float(registered[key]), rel_tol=0.0, abs_tol=0.0):
            raise ContractError(f"optimizer override changes registered {key}")
    if recipe.model_family == "compact":
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ContractError("compact diagnostic has no trainable parameters")
        groups = [{"params": parameters, "lr": resolved_compact_lr}]
    else:
        audit_qwen_trainable_scope(model)
        projector = [
            parameter for parameter in model.projector.parameters() if parameter.requires_grad
        ]
        lora = [
            parameter
            for name, parameter in model.base_model.named_parameters()
            if parameter.requires_grad and "lora_" in name.lower()
        ]
        if not projector or not lora:
            raise ContractError("Qwen training requires projector and language LoRA groups")
        groups = [
            {"params": projector, "lr": resolved_projector_lr},
            {"params": lora, "lr": resolved_lora_lr},
        ]
    rates = [group["lr"] for group in groups]
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise ContractError("learning rates must be finite and positive")
    return torch.optim.AdamW(
        groups,
        weight_decay=resolved_weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def train_reference(
    *,
    model: Any,
    samples: Sequence[PolicyPrefixSample],
    root_ids: Sequence[str],
    recipe_name: str,
    seed: int,
    epochs: int,
    global_batch_size: int,
    optimizer: Any,
    micro_batch_size: int | None = None,
    max_grad_norm: float | None = None,
    config: Mapping[str, Any] | None = None,
    shuffle_group_ids: Sequence[str] | None = None,
    blank_latent_factory: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Minimal one-process trainer; servers may adapt parallelism and accumulation.

    The replacement must preserve the transformed samples, root weights,
    root-blocked order, global batch, epoch count, objective and optimizer-step
    count.  No development or confirmation score is consulted here.
    """

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("training requires PyTorch") from exc
    experiment = load_config() if config is None else dict(config)
    validate_config(experiment)
    registered_training = experiment.get("training")
    if not isinstance(registered_training, Mapping):
        raise ContractError("config lacks the registered training object")
    registered_seeds = tuple(int(value) for value in registered_training.get("seeds", ()))
    if int(seed) not in registered_seeds:
        raise ContractError("training seed is not registered")
    if int(epochs) != int(registered_training["epochs"]):
        raise ContractError("epoch count differs from the registered budget")
    if int(global_batch_size) != int(registered_training["global_effective_batch_size"]):
        raise ContractError("global effective batch differs from the registered budget")
    resolved_max_grad_norm = float(
        registered_training["gradient_clip_norm"] if max_grad_norm is None else max_grad_norm
    )
    if not math.isclose(
        resolved_max_grad_norm,
        float(registered_training["gradient_clip_norm"]),
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        raise ContractError("gradient clipping differs from the registered budget")
    if len(samples) != len(root_ids):
        raise ContractError("sample and root-id counts differ")
    resolved_micro_batch = (
        int(global_batch_size) if micro_batch_size is None else int(micro_batch_size)
    )
    if (
        global_batch_size <= 0
        or resolved_micro_batch <= 0
        or resolved_micro_batch > global_batch_size
        or resolved_max_grad_norm <= 0
    ):
        raise ContractError("global batch and gradient norm must be positive")
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    original = tuple(samples)
    prepared = prepare_recipe_samples(
        original,
        recipe_name,
        rule_shuffle_seed=int(experiment["design"]["randomization"]["rule_shuffle_seed"]),
        shuffle_group_ids=shuffle_group_ids,
        blank_latent_factory=blank_latent_factory,
    )
    recipe = require_recipe(recipe_name)
    prepared_roots = (
        tuple(
            root_id
            for sample, root_id in zip(original, root_ids, strict=True)
            if not coerce_transition_rule(sample.transition_rule).is_c3
        )
        if recipe.exclude_c3_from_training
        else tuple(root_ids)
    )
    if len(prepared_roots) != len(prepared):
        raise ContractError("recipe filtering changed sample/root alignment")
    schedule = root_blocked_schedule(
        prepared_roots,
        seed=int(experiment["design"]["randomization"]["root_order_seed"]),
        epochs=int(epochs),
    )
    weights = root_macro_weights(prepared_roots)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    optimizer_steps = 0
    for epoch_indices in schedule:
        for start in range(0, len(epoch_indices), int(global_batch_size)):
            global_indices = epoch_indices[start : start + int(global_batch_size)]
            optimizer.zero_grad(set_to_none=True)
            global_loss = 0.0
            for micro_start in range(0, len(global_indices), resolved_micro_batch):
                indices = global_indices[micro_start : micro_start + resolved_micro_batch]
                batch_samples = tuple(prepared[index] for index in indices)
                batch_weights = tuple(weights[index] for index in indices)
                loss = model.optimal_set_marginal_loss(batch_samples, sample_weights=batch_weights)
                if not torch.isfinite(loss):
                    raise ContractError("training loss is non-finite")
                scale = len(indices) / len(global_indices)
                (loss * scale).backward()
                global_loss += float(loss.detach().float().cpu()) * scale
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                resolved_max_grad_norm,
            )
            optimizer.step()
            losses.append(global_loss)
            optimizer_steps += 1
    expected_steps = int(epochs) * math.ceil(len(prepared) / int(global_batch_size))
    if optimizer_steps != expected_steps:
        raise ContractError("optimizer-step count differs from the reference budget")
    return {
        "recipe": recipe_name,
        "seed": int(seed),
        "epochs": int(epochs),
        "records": len(prepared),
        "roots": len(set(prepared_roots)),
        "global_batch_size": int(global_batch_size),
        "micro_batch_size": resolved_micro_batch,
        "optimizer_steps": optimizer_steps,
        "schedule_sha256": schedule_sha256(schedule),
        "final_epoch_mean_loss": sum(losses[-math.ceil(len(prepared) / global_batch_size) :])
        / math.ceil(len(prepared) / global_batch_size),
        "performance_gate": None,
    }


def _json_safe_mapping(value: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    try:
        payload = json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{label} is not JSON serializable") from exc
    parsed = json.loads(payload)
    if not isinstance(parsed, dict):
        raise ContractError(f"{label} must be one JSON object")
    return parsed


def trainable_state_schema(sections: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("checkpoint schema requires PyTorch") from exc
    result: dict[str, Any] = {}
    for section, values in sections.items():
        if not isinstance(values, Mapping) or not values:
            raise ContractError(f"checkpoint state section is empty: {section}")
        rows: dict[str, Any] = {}
        for name, tensor in sorted(values.items()):
            if not isinstance(name, str) or not name or not isinstance(tensor, torch.Tensor):
                raise ContractError("checkpoint state contains a non-tensor or unnamed entry")
            if not torch.isfinite(tensor.detach()).all():
                raise ContractError(f"checkpoint state tensor is non-finite: {section}/{name}")
            rows[name] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        result[section] = rows
    return {"sections": result, "schema_sha256": sha256_value(result)}


def save_trainable_checkpoint(
    *,
    model: Any,
    recipe_name: str,
    seed: int,
    output_dir: str | Path,
    training_summary: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    model_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save one content-bound checkpoint containing trainable state only."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("checkpoint saving requires PyTorch") from exc
    experiment = load_config() if config is None else dict(config)
    validate_config(experiment)
    recipe = require_recipe(recipe_name)
    registered = experiment["training"]
    if int(seed) not in tuple(int(value) for value in registered["seeds"]):
        raise ContractError("checkpoint seed is not registered")
    summary = _json_safe_mapping(training_summary, label="training_summary")
    if summary.get("recipe") != recipe_name or int(summary.get("seed", -1)) != int(seed):
        raise ContractError("training summary recipe/seed differs from checkpoint")
    final_epoch = int(summary.get("epochs", -1))
    if final_epoch != int(registered["epochs"]):
        raise ContractError("checkpoint is not from the fixed final epoch")
    validate_formal_training_summary(
        summary,
        recipe_name=recipe_name,
        seed=seed,
        config=experiment,
    )
    config_identity = sha256_value(experiment)
    header = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "recipe": recipe_name,
        "seed": int(seed),
        "final_epoch": final_epoch,
        "config_sha256": config_identity,
        "model_family": recipe.model_family,
    }
    if recipe.model_family == "qwen":
        audit_qwen_trainable_scope(model)
        projector_state = {
            name: tensor.detach().cpu() for name, tensor in model.projector.state_dict().items()
        }
        lora_state = {
            name: parameter.detach().cpu()
            for name, parameter in model.base_model.named_parameters()
            if parameter.requires_grad and "lora_" in name.lower()
        }
        if not projector_state or not lora_state:
            raise ContractError("Qwen checkpoint lacks projector or LoRA state")
        state = {**header, "projector_state": projector_state, "lora_state": lora_state}
        state_schema = trainable_state_schema(
            {"projector_state": projector_state, "lora_state": lora_state}
        )
    else:
        compact_state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
        if not compact_state:
            raise ContractError("compact checkpoint state is empty")
        state = {**header, "compact_state": compact_state}
        state_schema = trainable_state_schema({"compact_state": compact_state})

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / "checkpoint.pt"
    receipt_path = destination / "training_receipt.json"
    if checkpoint_path.exists() or receipt_path.exists():
        raise ContractError("checkpoint output directory already contains a formal artifact")
    temporary = destination / ".checkpoint.pt.tmp"
    try:
        torch.save(state, temporary)
        temporary.replace(checkpoint_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    checkpoint_sha256 = sha256_file(checkpoint_path)
    receipt = {
        **header,
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_sha256": checkpoint_sha256,
        "training_summary": summary,
        "model_identity": _json_safe_mapping(model_identity or {}, label="model_identity"),
        "trainable_state_schema": state_schema,
    }
    receipt_text = (
        json.dumps(
            receipt,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    temporary_receipt = destination / ".training_receipt.json.tmp"
    temporary_receipt.write_text(receipt_text, encoding="utf-8")
    temporary_receipt.replace(receipt_path)
    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "training_receipt_path": str(receipt_path),
        "training_receipt_sha256": sha256_file(receipt_path),
    }


def load_trainable_checkpoint(
    *,
    model: Any,
    checkpoint_dir: str | Path,
    expected_recipe: str,
    expected_seed: int,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify receipt/config/final epoch, then strictly restore trainable state."""

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("checkpoint loading requires PyTorch") from exc
    experiment = load_config() if config is None else dict(config)
    validate_config(experiment)
    recipe = require_recipe(expected_recipe)
    if int(expected_seed) not in tuple(int(value) for value in experiment["training"]["seeds"]):
        raise ContractError("expected checkpoint seed is not registered")
    root = Path(checkpoint_dir)
    checkpoint_path = root / "checkpoint.pt"
    receipt_path = root / "training_receipt.json"
    if not checkpoint_path.is_file() or not receipt_path.is_file():
        raise ContractError("checkpoint or training receipt is missing")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError("training receipt is unreadable") from exc
    if not isinstance(receipt, Mapping):
        raise ContractError("training receipt must be one JSON object")
    expected_header = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "recipe": expected_recipe,
        "seed": int(expected_seed),
        "final_epoch": int(experiment["training"]["epochs"]),
        "config_sha256": sha256_value(experiment),
        "model_family": recipe.model_family,
    }
    for key, expected in expected_header.items():
        if receipt.get(key) != expected:
            raise ContractError(f"training receipt differs at {key}")
    if receipt.get("checkpoint_file") != checkpoint_path.name:
        raise ContractError("training receipt names a different checkpoint")
    observed_digest = sha256_file(checkpoint_path)
    if receipt.get("checkpoint_sha256") != observed_digest:
        raise ContractError("checkpoint digest differs from its training receipt")
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:  # Compatible server PyTorch may predate weights_only.
        state = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(state, Mapping):
        raise ContractError("checkpoint payload must be one mapping")
    for key, expected in expected_header.items():
        if state.get(key) != expected:
            raise ContractError(f"checkpoint header differs at {key}")
    if recipe.model_family == "qwen":
        if set(state) != {*expected_header, "projector_state", "lora_state"}:
            raise ContractError("Qwen checkpoint contains an unexpected state section")
        audit_qwen_trainable_scope(model)
        projector_state = state.get("projector_state")
        lora_state = state.get("lora_state")
        if not isinstance(projector_state, Mapping) or not isinstance(lora_state, Mapping):
            raise ContractError("Qwen checkpoint lacks projector or LoRA state")
        observed_schema = trainable_state_schema(
            {"projector_state": projector_state, "lora_state": lora_state}
        )
        loaded = model.projector.load_state_dict(dict(projector_state), strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise ContractError("projector state did not restore strictly")
        expected_lora = {
            name: parameter
            for name, parameter in model.base_model.named_parameters()
            if parameter.requires_grad and "lora_" in name.lower()
        }
        if set(expected_lora) != set(lora_state):
            raise ContractError("LoRA parameter names differ from checkpoint")
        with torch.no_grad():
            for name, parameter in expected_lora.items():
                value = lora_state[name]
                if tuple(value.shape) != tuple(parameter.shape):
                    raise ContractError(f"LoRA tensor shape differs for {name}")
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
    else:
        if set(state) != {*expected_header, "compact_state"}:
            raise ContractError("compact checkpoint contains an unexpected state section")
        compact_state = state.get("compact_state")
        if not isinstance(compact_state, Mapping):
            raise ContractError("compact checkpoint lacks model state")
        observed_schema = trainable_state_schema({"compact_state": compact_state})
        loaded = model.load_state_dict(dict(compact_state), strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise ContractError("compact state did not restore strictly")
    if receipt.get("trainable_state_schema") != observed_schema:
        raise ContractError("checkpoint trainable-state schema differs from its receipt")
    return {
        "recipe": expected_recipe,
        "seed": int(expected_seed),
        "final_epoch": expected_header["final_epoch"],
        "checkpoint_sha256": observed_digest,
        "training_receipt_sha256": sha256_file(receipt_path),
        "training_summary": receipt.get("training_summary"),
        "model_identity": receipt.get("model_identity"),
    }


__all__ = [
    "RECIPES",
    "RecipeSpec",
    "apply_recipe",
    "build_optimizer",
    "build_rule_derangement",
    "load_trainable_checkpoint",
    "prepare_recipe_samples",
    "require_recipe",
    "root_blocked_schedule",
    "root_macro_weights",
    "save_trainable_checkpoint",
    "schedule_sha256",
    "train_reference",
    "trainable_state_schema",
    "validate_formal_training_records",
    "validate_formal_training_summary",
]
