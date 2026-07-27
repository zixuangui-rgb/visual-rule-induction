"""Language-side LoRA training with an assistant-target-only loss.

The implementation is intentionally single-process and single-GPU per seed.
Different seeds may be launched as separate jobs by the server scheduler, but
world-size changes are rejected because they would change the effective batch
and data order.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import random
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .artifacts import (
    atomic_write_json,
    canonical_json_text,
    read_json,
    read_jsonl,
    sha256_bytes,
)
from .contracts import canonical_rule_completion, rule_from_mapping
from .evaluation import build_rgb_messages, load_public_manifest
from .model_backend import (
    BackendError,
    LoadedModel,
    assert_clean_base_model,
    assert_only_locked_lora_trainable,
    assert_visual_tensor_mapping,
    freeze_all_parameters,
    validate_locked_lora_trainable_contract,
    validate_lora_target_lock,
)
from .scoring import CheckpointMetrics, select_checkpoint


ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPS = 1.0e-8
SCHEDULER_NAME = "linear_with_warmup"


@dataclass(frozen=True, slots=True)
class SFTExample:
    episode_id: str
    scenario_group_id: str
    config_id: str
    user_messages: tuple[dict[str, Any], ...]
    target_text: str


@dataclass(frozen=True, slots=True)
class ValidationSnapshot:
    checkpoint_path: str
    step: int
    parse_count: int
    exact_count: int
    total: int
    private_probe_accuracy: float
    completion_loss: float

    def __post_init__(self) -> None:
        if not self.checkpoint_path or self.step <= 0 or self.total <= 0:
            raise ValueError("validation snapshot identity/counts are invalid")
        if not 0 <= self.exact_count <= self.parse_count <= self.total:
            raise ValueError("validation snapshot parse/exact counts are invalid")
        if (
            not math.isfinite(self.private_probe_accuracy)
            or not 0.0 <= self.private_probe_accuracy <= 1.0
        ):
            raise ValueError("validation snapshot probe accuracy is invalid")
        if not math.isfinite(self.completion_loss) or self.completion_loss < 0.0:
            raise ValueError("validation snapshot completion loss is invalid")

    @property
    def exact_match(self) -> float:
        return self.exact_count / self.total

    def checkpoint_metrics(self) -> CheckpointMetrics:
        return CheckpointMetrics(
            path=self.checkpoint_path,
            step=self.step,
            dev_rule_exact_match=self.exact_match,
            dev_private_probe_accuracy=self.private_probe_accuracy,
            dev_completion_loss=self.completion_loss,
        )


@dataclass(frozen=True, slots=True)
class TrainingResult:
    seed: int
    optimizer_steps: int
    best_checkpoint: str
    best_step: int
    best_dev_rule_exact_match: float
    evaluations: tuple[ValidationSnapshot, ...]
    data_order_sha256: str
    trainable_contract: dict[str, Any]
    optimizer_contract: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["evaluations"] = [asdict(row) for row in self.evaluations]
        return value


def validate_training_result_against_protocol(
    *,
    result: TrainingResult,
    protocol: Mapping[str, Any],
    target_lock: Mapping[str, Any],
    train_examples: Sequence[SFTExample],
    output_root: Path,
    seed: int,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    gradient_checkpointing: bool,
    allow_test_contract: bool = False,
) -> dict[str, Any]:
    """Independently recompute the complete training-result contract."""

    if not isinstance(result, TrainingResult):
        raise BackendError("runtime did not return a TrainingResult")
    if not output_root.is_absolute() or not output_root.is_dir():
        raise BackendError("training result output root is not an absolute directory")
    lora = protocol["lora"]
    tiny_seed = int(protocol["gates"]["G5"]["seed"])
    is_tiny = seed == tiny_seed
    if seed not in {tiny_seed, *(int(value) for value in lora["seeds"])}:
        raise BackendError("training result seed is outside the protocol")
    total_steps = int(
        protocol["gates"]["G5"]["max_optimizer_steps"]
        if is_tiny
        else lora["max_training_steps"]
    )
    interval = int(
        protocol["gates"]["G5"]["eval_interval_steps"]
        if is_tiny
        else lora["eval_interval_steps"]
    )
    expected_total = 16 if is_tiny else 64
    expected_steps = tuple(range(interval, total_steps + 1, interval))
    if result.seed != seed or result.optimizer_steps != total_steps:
        raise BackendError("training result seed/optimizer steps differ from protocol")
    if tuple(snapshot.step for snapshot in result.evaluations) != expected_steps:
        raise BackendError("training result evaluation step schedule differs")
    for snapshot in result.evaluations:
        expected_checkpoint = (
            output_root / f"checkpoint-step-{snapshot.step:06d}"
        ).resolve(strict=True)
        supplied_checkpoint = Path(snapshot.checkpoint_path).resolve(strict=True)
        if supplied_checkpoint != expected_checkpoint:
            raise BackendError("training snapshot checkpoint path differs")
        if snapshot.total != expected_total:
            raise BackendError("training snapshot denominator differs")

    order = build_group_block_data_order(
        examples=train_examples,
        optimizer_steps=total_steps,
        accumulation_steps=gradient_accumulation_steps,
        seed=seed,
        within_group_rule_order=lora["within_group_rule_order"],
    )
    order_sha256 = sha256_bytes(canonical_json_text(order).encode("utf-8"))
    if result.data_order_sha256 != order_sha256:
        raise BackendError("training result data-order digest differs")
    expected_order_record = {
        "schema_version": 1,
        "seed": seed,
        "episode_ids": [train_examples[index].episode_id for index in order],
        "sha256": order_sha256,
    }
    if read_json(output_root / "data_order.json") != expected_order_record:
        raise BackendError("training data_order.json differs from recomputation")

    warmup_steps = math.ceil(total_steps * float(lora["warmup_ratio"]))
    expected_optimizer = {
        "name": "torch.optim.AdamW",
        "learning_rate": float(lora["learning_rate"]),
        "betas": [float(value) for value in lora["optimizer_betas"]],
        "eps": float(lora["optimizer_epsilon"]),
        "weight_decay": float(lora["weight_decay"]),
        "scheduler": str(lora["lr_scheduler"]),
        "warmup_steps": warmup_steps,
        "gradient_clipping": float(lora["gradient_clipping"]),
        "micro_batch_size": micro_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "world_size": 1,
        "effective_batch_size": (
            micro_batch_size * gradient_accumulation_steps
        ),
        "gradient_checkpointing": gradient_checkpointing,
        "packing": False,
        "truncation": False,
        "data_order_sha256": order_sha256,
    }
    if expected_optimizer["effective_batch_size"] != int(
        lora["effective_batch_size"]
    ):
        raise BackendError("runtime effective batch size differs from protocol")
    if result.optimizer_contract != expected_optimizer:
        raise BackendError("training optimizer contract differs from protocol")
    if read_json(output_root / "optimizer_contract.json") != expected_optimizer:
        raise BackendError("optimizer_contract.json differs from recomputation")
    for snapshot in result.evaluations:
        state = read_json(
            Path(snapshot.checkpoint_path) / "training_state.json"
        )
        if state != {
            "schema_version": 1,
            "seed": seed,
            "step": snapshot.step,
            "data_order_sha256": order_sha256,
            "optimizer_contract": expected_optimizer,
        }:
            raise BackendError("checkpoint training_state.json differs")

    trainable = result.trainable_contract
    if allow_test_contract and trainable == {
        "test_only": True,
        "production_claims_forbidden": True,
    }:
        pass
    else:
        identity_keys = {"language_root", "target_structural_sha256"}
        base_contract = {
            key: value for key, value in trainable.items() if key not in identity_keys
        }
        if (
            set(trainable) != set(base_contract) | identity_keys
            or trainable.get("language_root") != target_lock["language_root"]
            or trainable.get("target_structural_sha256")
            != target_lock["structural_sha256"]
        ):
            raise BackendError("training trainable-parameter identity differs")
        validate_locked_lora_trainable_contract(
            base_contract,
            [str(row["name"]) for row in target_lock["target_modules"]],
        )

    selected = select_checkpoint(
        [snapshot.checkpoint_metrics() for snapshot in result.evaluations]
    )
    if (
        result.best_checkpoint != selected.path
        or result.best_step != selected.step
        or result.best_dev_rule_exact_match != selected.dev_rule_exact_match
    ):
        raise BackendError("training best checkpoint fields differ from recomputation")
    if read_json(output_root / "training_result.json") != result.to_dict():
        raise BackendError("serialized training_result.json differs from runtime result")
    return {
        "status": "PASS",
        "seed": seed,
        "optimizer_steps": total_steps,
        "evaluation_steps": list(expected_steps),
        "evaluation_denominator": expected_total,
        "selected_step": selected.step,
        "data_order_sha256": order_sha256,
        "test_contract": bool(allow_test_contract),
    }


def _compact_target(target: Mapping[str, Any]) -> str:
    rule = rule_from_mapping(target)
    return canonical_rule_completion(rule)


def load_sft_examples(
    *,
    public_manifest_path: Path,
    public_root: Path,
    label_path: Path,
    group_membership_path: Path,
    prompt_path: Path,
    selection_path: Path | None = None,
) -> tuple[SFTExample, ...]:
    """Join public RGB inputs and train/dev labels by opaque episode ID."""

    public_rows = load_public_manifest(
        public_manifest_path,
        public_root=public_root,
    )
    selected_ids: set[str] | None = None
    if selection_path is not None:
        from .artifacts import read_json

        selection = read_json(selection_path)
        raw_ids = selection.get("episode_ids")
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or any(not isinstance(item, str) or not item for item in raw_ids)
            or len(set(raw_ids)) != len(raw_ids)
        ):
            raise ValueError("training selection has invalid episode_ids")
        selected_ids = set(raw_ids)
        public_rows = tuple(
            row for row in public_rows if row["episode_id"] in selected_ids
        )
        if {str(row["episode_id"]) for row in public_rows} != selected_ids:
            raise ValueError("training selection is not a subset of public inputs")
    labels = read_jsonl(label_path)
    if selected_ids is not None:
        labels = [
            row for row in labels if row.get("episode_id") in selected_ids
        ]
    label_by_id: dict[str, Mapping[str, Any]] = {}
    for label in labels:
        if set(label) != {"episode_id", "target"}:
            raise ValueError("training label must contain only episode_id and target")
        episode_id = label["episode_id"]
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("training label has invalid episode_id")
        if episode_id in label_by_id:
            raise ValueError(f"duplicate training label: {episode_id}")
        target = label["target"]
        if not isinstance(target, dict):
            raise ValueError("training target must be a JSON object")
        rule_from_mapping(target)
        label_by_id[episode_id] = label
    public_ids = {str(row["episode_id"]) for row in public_rows}
    if public_ids != set(label_by_id):
        raise ValueError("public/label episode denominators differ")
    membership_rows = read_jsonl(group_membership_path)
    episode_to_group: dict[str, str] = {}
    for membership in membership_rows:
        if set(membership) != {"scenario_group_id", "episode_ids"}:
            raise ValueError(
                "trainer group membership must contain group ID and episode IDs"
            )
        group_id = membership["scenario_group_id"]
        episode_ids = membership["episode_ids"]
        if (
            not isinstance(group_id, str)
            or not group_id
            or not isinstance(episode_ids, list)
            or len(episode_ids) != 4
            or len(set(episode_ids)) != 4
            or any(not isinstance(item, str) or not item for item in episode_ids)
        ):
            raise ValueError("trainer group membership row is invalid")
        for episode_id in episode_ids:
            if episode_id in episode_to_group:
                raise ValueError(f"episode appears in two groups: {episode_id}")
            episode_to_group[episode_id] = group_id
    if selected_ids is not None:
        episode_to_group = {
            episode_id: group_id
            for episode_id, group_id in episode_to_group.items()
            if episode_id in selected_ids
        }
    if set(episode_to_group) != public_ids:
        raise ValueError("trainer group membership denominator differs from inputs")
    prompt_text = prompt_path.read_text(encoding="utf-8")
    examples: list[SFTExample] = []
    for row in public_rows:
        episode_id = str(row["episode_id"])
        inputs = row["input"]
        target_rule = rule_from_mapping(label_by_id[episode_id]["target"])
        examples.append(
            SFTExample(
                episode_id=episode_id,
                scenario_group_id=episode_to_group[episode_id],
                config_id=target_rule.config_id,
                user_messages=build_rgb_messages(
                    prompt_text=prompt_text,
                    frame_paths=inputs["frame_paths"],
                    actions=inputs["actions"],
                ),
                target_text=_compact_target(label_by_id[episode_id]["target"]),
            )
        )
    return tuple(examples)


def _processor_call(
    processor: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
) -> Mapping[str, Any]:
    try:
        encoded = processor.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            truncation=False,
            padding="longest",
        )
    except TypeError as exc:
        raise BackendError(
            "processor cannot implement the frozen no-truncation chat contract"
        ) from exc
    if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
        raise BackendError("processor did not return input_ids")
    image_count = sum(
        1
        for message in messages
        for block in (
            message.get("content")
            if isinstance(message.get("content"), Sequence)
            and not isinstance(message.get("content"), (str, bytes))
            else ()
        )
        if isinstance(block, Mapping) and block.get("type") == "image"
    )
    if image_count <= 0:
        raise BackendError("formal SFT example contains no image blocks")
    assert_visual_tensor_mapping(
        encoded,
        expected_image_count=image_count,
    )
    return encoded


def encode_sft_example(
    *,
    processor: Any,
    example: SFTExample,
    device: str,
    maximum_sequence_length: int,
) -> dict[str, Any]:
    """Mask every token except the assistant's target JSON and end marker."""

    assistant = {"role": "assistant", "content": example.target_text}
    prompt_encoded = _processor_call(
        processor,
        example.user_messages,
        add_generation_prompt=True,
    )
    full_encoded = _processor_call(
        processor,
        (*example.user_messages, assistant),
        add_generation_prompt=False,
    )
    prompt_ids = prompt_encoded["input_ids"]
    full_ids = full_encoded["input_ids"]
    if prompt_ids.ndim != 2 or full_ids.ndim != 2:
        raise BackendError("formal encoding requires batched rank-2 input IDs")
    prompt_length = int(prompt_ids.shape[-1])
    full_length = int(full_ids.shape[-1])
    if full_length <= prompt_length:
        raise BackendError("assistant target produced no supervised tokens")
    if full_length > maximum_sequence_length:
        raise BackendError(
            f"example {example.episode_id} exceeds frozen sequence limit "
            f"({full_length}>{maximum_sequence_length}); truncation is forbidden"
        )
    if not bool((full_ids[:, :prompt_length] == prompt_ids).all()):
        raise BackendError(
            "full conversation is not prefixed by the generation prompt; "
            "chat-template masking would be unsafe"
        )
    labels = full_ids.clone()
    labels[:, :prompt_length] = -100
    attention_mask = full_encoded.get("attention_mask")
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask == 0, -100)
    batch: dict[str, Any] = {}
    for key, value in full_encoded.items():
        batch[key] = value.to(device) if hasattr(value, "to") else value
    batch["labels"] = labels.to(device)
    return batch


def _world_size() -> int:
    raw = os.environ.get("WORLD_SIZE", "1")
    try:
        value = int(raw)
    except ValueError as exc:
        raise BackendError(f"invalid WORLD_SIZE={raw!r}") from exc
    if value != 1:
        raise BackendError(
            "each formal LoRA seed requires world_size=1; run seeds as separate jobs"
        )
    return value


def inject_locked_lora(
    *,
    loaded: LoadedModel,
    protocol: Mapping[str, Any],
    target_lock: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Inject PEFT only into the exact full-name allowlist."""

    _world_size()
    try:
        peft = importlib.import_module("peft")
    except ImportError as exc:
        raise BackendError("PEFT is not installed") from exc
    base_model = loaded.model
    freeze_all_parameters(base_model)
    allowed_names = validate_lora_target_lock(
        model=base_model,
        protocol=protocol,
        lock=target_lock,
    )
    lora = protocol["lora"]
    config = peft.LoraConfig(
        r=int(lora["rank"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        bias="none",
        target_modules=list(allowed_names),
        task_type="CAUSAL_LM",
        inference_mode=False,
    )
    model = peft.get_peft_model(
        base_model,
        config,
        autocast_adapter_dtype=False,
    )
    contract = assert_only_locked_lora_trainable(model, allowed_names)
    contract.update(
        {
            "language_root": target_lock["language_root"],
            "target_structural_sha256": target_lock["structural_sha256"],
        }
    )
    return model, contract


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch = importlib.import_module("torch")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def _enable_gradient_checkpointing_with_input_grads(model: Any) -> None:
    """Enable checkpointing without disconnecting frozen input embeddings."""

    enable_checkpointing = getattr(
        model,
        "gradient_checkpointing_enable",
        None,
    )
    if not callable(enable_checkpointing):
        raise BackendError(
            "server requested gradient checkpointing but model lacks support"
        )
    enable_input_grads = getattr(model, "enable_input_require_grads", None)
    if not callable(enable_input_grads):
        raise BackendError(
            "gradient checkpointing requires enable_input_require_grads; "
            "refusing a potentially disconnected LoRA backward graph"
        )
    enable_checkpointing()
    enable_input_grads()
    if hasattr(model, "config"):
        model.config.use_cache = False


def _assert_trainable_lora_gradients_finite(
    *,
    torch: Any,
    trainable_named_parameters: Sequence[tuple[str, Any]],
    stage: str,
) -> None:
    """Fail closed unless every trainable LoRA tensor has a finite gradient."""

    if not trainable_named_parameters:
        raise BackendError(f"{stage}: no trainable LoRA parameters were found")
    missing: list[str] = []
    non_finite: list[str] = []
    for name, parameter in trainable_named_parameters:
        gradient = getattr(parameter, "grad", None)
        if gradient is None:
            missing.append(name)
            continue
        try:
            is_finite = bool(torch.isfinite(gradient).all().item())
        except Exception as exc:
            raise BackendError(
                f"{stage}: could not validate gradient for {name}"
            ) from exc
        if not is_finite:
            non_finite.append(name)
    if missing or non_finite:
        details: list[str] = []
        if missing:
            details.append(
                "missing=" + ",".join(missing[:8])
                + (f",...(+{len(missing) - 8})" if len(missing) > 8 else "")
            )
        if non_finite:
            details.append(
                "non_finite=" + ",".join(non_finite[:8])
                + (
                    f",...(+{len(non_finite) - 8})"
                    if len(non_finite) > 8
                    else ""
                )
            )
        raise BackendError(
            f"{stage}: invalid LoRA gradients ({'; '.join(details)})"
        )


def _optimizer_step_with_gradient_contract(
    *,
    torch: Any,
    optimizer: Any,
    scheduler: Any,
    trainable_named_parameters: Sequence[tuple[str, Any]],
    max_grad_norm: float,
    step: int,
) -> None:
    """Apply one optimizer step with checks immediately before and after it."""

    trainable_parameters = [
        parameter for _, parameter in trainable_named_parameters
    ]
    _assert_trainable_lora_gradients_finite(
        torch=torch,
        trainable_named_parameters=trainable_named_parameters,
        stage=f"optimizer step {step} before gradient clipping",
    )
    torch.nn.utils.clip_grad_norm_(
        trainable_parameters,
        max_norm=max_grad_norm,
    )
    _assert_trainable_lora_gradients_finite(
        torch=torch,
        trainable_named_parameters=trainable_named_parameters,
        stage=f"optimizer step {step} before optimizer.step",
    )
    optimizer.step()
    _assert_trainable_lora_gradients_finite(
        torch=torch,
        trainable_named_parameters=trainable_named_parameters,
        stage=f"optimizer step {step} after optimizer.step",
    )
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def build_data_order(
    *,
    example_count: int,
    optimizer_steps: int,
    accumulation_steps: int,
    seed: int,
) -> tuple[int, ...]:
    """Precompute and lock the exact example schedule for one seed."""

    if example_count <= 0 or optimizer_steps <= 0 or accumulation_steps <= 0:
        raise ValueError("data-order dimensions must be positive")
    required = optimizer_steps * accumulation_steps
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < required:
        epoch = list(range(example_count))
        rng.shuffle(epoch)
        order.extend(epoch)
    return tuple(order[:required])


def build_group_block_data_order(
    *,
    examples: Sequence[SFTExample],
    optimizer_steps: int,
    accumulation_steps: int,
    seed: int,
    within_group_rule_order: Sequence[str],
) -> tuple[int, ...]:
    """Shuffle complete groups while keeping the frozen C0-C3 inner order."""

    expected_order = tuple(within_group_rule_order)
    if expected_order != ("C0", "C1", "C2", "C3"):
        raise BackendError("formal within-group rule order must be C0,C1,C2,C3")
    by_group: dict[str, dict[str, int]] = {}
    for index, example in enumerate(examples):
        rules = by_group.setdefault(example.scenario_group_id, {})
        if example.config_id in rules:
            raise ValueError(
                f"duplicate {example.config_id} in group {example.scenario_group_id}"
            )
        rules[example.config_id] = index
    if not by_group:
        raise ValueError("no scenario groups were supplied")
    for group_id, rules in by_group.items():
        if tuple(sorted(rules)) != expected_order:
            raise ValueError(f"group is not a complete C0-C3 block: {group_id}")
    required = optimizer_steps * accumulation_steps
    if required % len(expected_order):
        raise BackendError(
            "optimizer schedule would truncate a scenario-group block"
        )
    rng = random.Random(seed)
    groups = sorted(by_group)
    order: list[int] = []
    while len(order) < required:
        epoch_groups = groups.copy()
        rng.shuffle(epoch_groups)
        for group_id in epoch_groups:
            order.extend(
                by_group[group_id][config_id] for config_id in expected_order
            )
    return tuple(order[:required])


def _schedule_multiplier(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    remaining = max(total_steps - (step + 1), 0)
    decay_steps = max(total_steps - warmup_steps, 1)
    return float(remaining) / float(decay_steps)


def _save_adapter_checkpoint(
    *,
    model: Any,
    output_root: Path,
    step: int,
    state: Mapping[str, Any],
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    final_path = output_root / f"checkpoint-step-{step:06d}"
    if final_path.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {final_path}")
    temporary = Path(
        tempfile.mkdtemp(prefix=f".checkpoint-{step:06d}.", dir=output_root)
    )
    try:
        model.save_pretrained(temporary, safe_serialization=True)
        atomic_write_json(temporary / "training_state.json", dict(state))
        os.replace(temporary, final_path)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    # Persist one canonical spelling everywhere. On macOS, for example, /var
    # and /private/var can name the same inode; mixing those spellings makes an
    # otherwise valid checkpoint appear to have changed between selection and
    # release verification.
    return final_path.resolve(strict=True)


EvaluationCallback = Callable[
    [Any, Any, int, Path],
    ValidationSnapshot,
]


def mean_completion_loss(
    *,
    model: Any,
    processor: Any,
    examples: Sequence[SFTExample],
    device: str,
    maximum_sequence_length: int,
) -> float:
    if not examples:
        raise ValueError("completion-loss panel must not be empty")
    torch = importlib.import_module("torch")
    was_training = bool(model.training)
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for example in examples:
            batch = encode_sft_example(
                processor=processor,
                example=example,
                device=device,
                maximum_sequence_length=maximum_sequence_length,
            )
            output = model(**batch)
            losses.append(float(output.loss.detach().cpu()))
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def run_lora_training(
    *,
    loaded: LoadedModel,
    protocol: Mapping[str, Any],
    target_lock: Mapping[str, Any],
    train_examples: Sequence[SFTExample],
    output_root: Path,
    seed: int,
    micro_batch_size: int,
    gradient_accumulation_steps: int,
    gradient_checkpointing: bool,
    evaluation_callback: EvaluationCallback,
    max_optimizer_steps: int | None = None,
    eval_interval_steps: int | None = None,
) -> TrainingResult:
    """Train one seed and select a checkpoint by the frozen dev ordering."""

    if not train_examples:
        raise ValueError("training set must not be empty")
    if not output_root.is_absolute():
        raise BackendError("training output_root must be absolute")
    if output_root.exists():
        if not output_root.is_dir() or any(output_root.iterdir()):
            raise FileExistsError(
                "training output_root must be absent or empty; seed reuse is forbidden"
            )
    # Each seed and G5 must begin from an independently reloaded clean base.
    # Reusing a PEFT-wrapped object would contaminate later seeds even if all
    # adapter parameters happened to be frozen.
    assert_clean_base_model(loaded)
    if micro_batch_size != 1:
        raise BackendError(
            "this audited multimodal collator supports micro_batch_size=1 only"
        )
    _world_size()
    lora = protocol["lora"]
    if lora.get("optimizer") != "adamw_torch":
        raise BackendError("formal optimizer must be adamw_torch")
    betas = tuple(float(value) for value in lora["optimizer_betas"])
    epsilon = float(lora["optimizer_epsilon"])
    scheduler_name = str(lora["lr_scheduler"])
    if betas != ADAMW_BETAS or epsilon != ADAMW_EPS:
        raise BackendError("unsupported optimizer betas/epsilon contract")
    if scheduler_name != SCHEDULER_NAME.removesuffix("_with_warmup"):
        raise BackendError("formal scheduler must be linear")
    if int(lora.get("world_size_per_seed", -1)) != 1:
        raise BackendError("formal world_size_per_seed must be one")
    effective_batch = (
        micro_batch_size * gradient_accumulation_steps * _world_size()
    )
    if effective_batch != int(lora["effective_batch_size"]):
        raise BackendError("runtime settings changed the frozen effective batch size")
    formal_seeds = {int(item) for item in lora["seeds"]}
    tiny_seed = int(protocol["gates"]["G5"]["seed"])
    if seed not in formal_seeds | {tiny_seed}:
        raise ValueError("training seed is outside the frozen protocol")
    expected_examples = 16 if seed == tiny_seed else 256
    expected_groups = 4 if seed == tiny_seed else 64
    if len(train_examples) != expected_examples:
        raise BackendError(
            f"{'G5' if seed == tiny_seed else 'formal'} training requires exactly "
            f"{expected_examples} examples"
        )
    group_configs: dict[str, list[str]] = {}
    episode_ids: set[str] = set()
    for example in train_examples:
        if example.episode_id in episode_ids:
            raise BackendError("training examples contain duplicate episode IDs")
        episode_ids.add(example.episode_id)
        group_configs.setdefault(example.scenario_group_id, []).append(
            example.config_id
        )
    if len(group_configs) != expected_groups or any(
        sorted(configs) != ["C0", "C1", "C2", "C3"]
        for configs in group_configs.values()
    ):
        raise BackendError(
            f"{'G5' if seed == tiny_seed else 'formal'} training requires "
            f"{expected_groups} complete four-rule scenario groups"
        )
    if seed == tiny_seed:
        frozen_total_steps = int(protocol["gates"]["G5"]["max_optimizer_steps"])
        frozen_interval = int(protocol["gates"]["G5"]["eval_interval_steps"])
    else:
        frozen_total_steps = int(lora["max_training_steps"])
        frozen_interval = int(lora["eval_interval_steps"])
    total_steps = int(
        frozen_total_steps if max_optimizer_steps is None else max_optimizer_steps
    )
    interval = int(
        frozen_interval if eval_interval_steps is None else eval_interval_steps
    )
    if total_steps != frozen_total_steps or interval != frozen_interval:
        raise BackendError(
            "runtime optimizer steps/eval interval differ from the frozen "
            f"{'G5' if seed == tiny_seed else 'formal'} recipe"
        )
    if total_steps <= 0 or interval <= 0 or total_steps % interval != 0:
        raise ValueError("evaluation interval must divide optimizer steps")

    torch = importlib.import_module("torch")
    _seed_everything(seed)
    model, trainable_contract = inject_locked_lora(
        loaded=loaded,
        protocol=protocol,
        target_lock=target_lock,
    )
    if gradient_checkpointing:
        _enable_gradient_checkpointing_with_input_grads(model)
    model.train()
    trainable_named_parameters = tuple(
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    trainable_parameters = [
        parameter for _, parameter in trainable_named_parameters
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(lora["learning_rate"]),
        betas=betas,
        eps=epsilon,
        weight_decay=float(lora["weight_decay"]),
    )
    warmup_steps = math.ceil(total_steps * float(lora["warmup_ratio"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda current: _schedule_multiplier(
            current,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
        ),
    )
    if lora.get("shuffle_unit") != "scenario_group_block":
        raise BackendError("formal shuffle unit must be scenario_group_block")
    order = build_group_block_data_order(
        examples=train_examples,
        optimizer_steps=total_steps,
        accumulation_steps=gradient_accumulation_steps,
        seed=seed,
        within_group_rule_order=lora["within_group_rule_order"],
    )
    from .artifacts import canonical_json_text, sha256_bytes

    order_sha256 = sha256_bytes(canonical_json_text(order).encode("utf-8"))
    maximum_sequence_length = int(
        getattr(getattr(model, "config", None), "max_position_embeddings", 131072)
    )
    optimizer_contract = {
        "name": "torch.optim.AdamW",
        "learning_rate": float(lora["learning_rate"]),
        "betas": list(betas),
        "eps": epsilon,
        "weight_decay": float(lora["weight_decay"]),
        "scheduler": scheduler_name,
        "warmup_steps": warmup_steps,
        "gradient_clipping": float(lora["gradient_clipping"]),
        "micro_batch_size": micro_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "world_size": 1,
        "effective_batch_size": effective_batch,
        "gradient_checkpointing": gradient_checkpointing,
        "packing": False,
        "truncation": False,
        "data_order_sha256": order_sha256,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_root / "optimizer_contract.json", optimizer_contract)
    atomic_write_json(
        output_root / "data_order.json",
        {
            "schema_version": 1,
            "seed": seed,
            "episode_ids": [
                train_examples[index].episode_id for index in order
            ],
            "sha256": order_sha256,
        },
    )

    optimizer.zero_grad(set_to_none=True)
    snapshots: list[ValidationSnapshot] = []
    micro_index = 0
    for step in range(1, total_steps + 1):
        for _ in range(gradient_accumulation_steps):
            example = train_examples[order[micro_index]]
            micro_index += 1
            batch = encode_sft_example(
                processor=loaded.processor,
                example=example,
                device=loaded.device,
                maximum_sequence_length=maximum_sequence_length,
            )
            output = model(**batch)
            loss = output.loss / gradient_accumulation_steps
            loss.backward()
        _optimizer_step_with_gradient_contract(
            torch=torch,
            optimizer=optimizer,
            scheduler=scheduler,
            trainable_named_parameters=trainable_named_parameters,
            max_grad_norm=float(lora["gradient_clipping"]),
            step=step,
        )

        if step % interval == 0:
            checkpoint = _save_adapter_checkpoint(
                model=model,
                output_root=output_root,
                step=step,
                state={
                    "schema_version": 1,
                    "seed": seed,
                    "step": step,
                    "data_order_sha256": order_sha256,
                    "optimizer_contract": optimizer_contract,
                },
            )
            model.eval()
            snapshot = evaluation_callback(
                model,
                loaded.processor,
                step,
                checkpoint,
            )
            model.train()
            if snapshot.step != step or snapshot.checkpoint_path != str(checkpoint):
                raise BackendError("evaluation callback returned mismatched checkpoint")
            expected_eval_total = 16 if seed == tiny_seed else 64
            if snapshot.total != expected_eval_total:
                raise BackendError(
                    "evaluation callback denominator differs from the frozen "
                    f"{'G5 tiny panel' if seed == tiny_seed else 'dev split'}"
                )
            if not 0 <= snapshot.parse_count <= snapshot.total:
                raise BackendError("evaluation callback returned invalid denominator")
            if not 0 <= snapshot.exact_count <= snapshot.parse_count:
                raise BackendError("evaluation callback returned invalid exact count")
            snapshots.append(snapshot)

    best_metrics = select_checkpoint(
        [snapshot.checkpoint_metrics() for snapshot in snapshots]
    )
    best = next(row for row in snapshots if row.step == best_metrics.step)
    result = TrainingResult(
        seed=seed,
        optimizer_steps=total_steps,
        best_checkpoint=best.checkpoint_path,
        best_step=best.step,
        best_dev_rule_exact_match=best.exact_match,
        evaluations=tuple(snapshots),
        data_order_sha256=order_sha256,
        trainable_contract=trainable_contract,
        optimizer_contract=optimizer_contract,
    )
    atomic_write_json(output_root / "training_result.json", result.to_dict())
    return result


ReloadEvaluationCallback = Callable[[Path], ValidationSnapshot]


def verify_tiny_overfit(
    *,
    protocol: Mapping[str, Any],
    training_result: TrainingResult,
    reloaded_evaluation: ReloadEvaluationCallback,
) -> dict[str, Any]:
    """Apply G5 to both the in-memory and clean-reload checkpoints."""

    gate = protocol["gates"]["G5"]
    eligible = [
        row
        for row in training_result.evaluations
        if row.total == int(gate["examples"])
        and row.parse_count == int(gate["required_parse"])
        and row.exact_count == int(gate["required_exact_in_memory"])
    ]
    if not eligible:
        return {
            "status": "BLOCKED",
            "reason": "tiny overfit did not reach the frozen in-memory criterion",
            "training_result": training_result.to_dict(),
        }
    selected = min(eligible, key=lambda row: row.step)
    reload_result = reloaded_evaluation(Path(selected.checkpoint_path))
    if (
        reload_result.step != selected.step
        or reload_result.checkpoint_path != selected.checkpoint_path
    ):
        return {
            "status": "BLOCKED",
            "selected_step": selected.step,
            "selected_checkpoint": selected.checkpoint_path,
            "in_memory": asdict(selected),
            "after_reload": asdict(reload_result),
            "reason": (
                "clean-reload callback evaluated a different checkpoint or step"
            ),
        }
    passed = (
        reload_result.total == int(gate["examples"])
        and reload_result.parse_count == int(gate["required_parse"])
        and reload_result.exact_count == int(gate["required_exact_after_reload"])
    )
    return {
        "status": "COMPLETED" if passed else "BLOCKED",
        "selected_step": selected.step,
        "selected_checkpoint": selected.checkpoint_path,
        "in_memory": asdict(selected),
        "after_reload": asdict(reload_result),
        "reason": (
            "G5 passed"
            if passed
            else "clean adapter reload did not reproduce the frozen criterion"
        ),
    }
