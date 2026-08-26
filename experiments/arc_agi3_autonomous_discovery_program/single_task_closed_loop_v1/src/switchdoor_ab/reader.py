"""Strict Reader I/O plus a minimal Qwen LoRA training and inference path."""

from __future__ import annotations

import hashlib
import json
import random
import sysconfig
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .contracts import (
    ContractError,
    DoorEffect,
    Event,
    ReaderProposal,
    TypedRule,
    require_exact_fields,
)

PROPOSAL_FIELDS = {
    "mapping",
    "supporting_event_ids",
    "contradicting_event_ids",
}


def package_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _prompt_path() -> Path:
    source = package_root() / "prompts" / "rule_reader_system.txt"
    if source.is_file():
        return source
    return (
        Path(sysconfig.get_path("data"))
        / "share"
        / "switchdoor-single-task-ab"
        / "prompts"
        / "rule_reader_system.txt"
    )


def system_prompt() -> str:
    try:
        return _prompt_path().read_text(encoding="utf-8").strip()
    except OSError as error:
        raise ContractError("cannot load the registered Reader system prompt") from error


def reader_prompt(events: Sequence[Event]) -> str:
    payload = [event.to_model_dict() for event in events]
    return (
        f"{system_prompt()}\n\n"
        "FACTUAL_EVENTS_JSON:\n"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\nOUTPUT_JSON:\n"
    )


def parse_reader_output(raw: str) -> ReaderProposal:
    """Parse once and fail closed; no repair or semantic retry is allowed."""

    if not isinstance(raw, str) or not raw.strip():
        raise ContractError("Reader output is empty")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ContractError("Reader output is not one JSON object") from error
    if not isinstance(value, Mapping):
        raise ContractError("Reader output must be a JSON object")
    require_exact_fields(value, PROPOSAL_FIELDS, label="Reader output")
    try:
        mapping = TypedRule(value["mapping"])
    except (TypeError, ValueError) as error:
        raise ContractError("Reader mapping is not a registered typed rule") from error

    def ids(field: str) -> tuple[str, ...]:
        raw_ids = value[field]
        if not isinstance(raw_ids, list) or any(not isinstance(item, str) for item in raw_ids):
            raise ContractError(f"Reader {field} must be a string list")
        return tuple(raw_ids)

    return ReaderProposal(mapping, ids("supporting_event_ids"), ids("contradicting_event_ids"))


class Reader(Protocol):
    def generate(self, events: Sequence[Event]) -> str: ...


class FunctionReader:
    """Adapter for tests and server-side model factories."""

    def __init__(self, function: Callable[[Sequence[Event]], str]):
        self._function = function

    def generate(self, events: Sequence[Event]) -> str:
        return self._function(events)


class GroundTruthScriptedReader:
    """Non-learned integration control; never a formal learned-model result."""

    def generate(self, events: Sequence[Event]) -> str:
        informative = [event for event in events if event.informative]
        if not informative:
            proposal = ReaderProposal(TypedRule.UNKNOWN, (), ())
        else:
            latest = informative[-1]
            implied = latest.implied_rule()
            assert implied is not None
            proposal = ReaderProposal(implied, (latest.event_id,), ())
        return json.dumps(proposal.to_dict(), sort_keys=True)


@dataclass(frozen=True, slots=True)
class ReaderExample:
    root_id: str
    split: str
    view_id: str
    events: tuple[Event, ...]
    target: ReaderProposal

    def to_json(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "split": self.split,
            "view_id": self.view_id,
            "events": [event.to_model_dict() for event in self.events],
            "target": self.target.to_dict(),
        }


def write_reader_jsonl(path: str | Path, examples: Sequence[ReaderExample]) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        json.dumps(example.to_json(), ensure_ascii=False, sort_keys=True) for example in examples
    ]
    payload = ("\n".join(rows) + "\n").encode("utf-8")
    destination.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def _event_from_json(value: Mapping[str, Any]) -> Event:
    require_exact_fields(
        value,
        {
            "event_id",
            "action",
            "agent_on_switch",
            "observed_door_change",
            "status",
            "movement_changed",
        },
        label="reader event",
    )
    try:
        effect = DoorEffect(value["observed_door_change"])
    except (TypeError, ValueError) as error:
        raise ContractError("reader event has an invalid door effect") from error
    return Event(
        event_id=value["event_id"],
        action=value["action"],
        agent_on_switch=value["agent_on_switch"],
        observed_door_change=effect,
        status=value["status"],
        movement_changed=value["movement_changed"],
    )


def load_reader_jsonl(
    path: str | Path, *, expected_split: str | None = None
) -> list[ReaderExample]:
    source = Path(path)
    examples: list[ReaderExample] = []
    seen: set[tuple[str, str]] = set()
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ContractError(f"invalid reader JSONL line {line_number}") from error
        if not isinstance(value, Mapping):
            raise ContractError("reader JSONL rows must be objects")
        require_exact_fields(
            value,
            {"root_id", "split", "view_id", "events", "target"},
            label="reader row",
        )
        split = value["split"]
        root_id = value["root_id"]
        view_id = value["view_id"]
        if not all(isinstance(item, str) and item for item in (split, root_id, view_id)):
            raise ContractError("reader split, root_id, and view_id must be non-empty strings")
        if expected_split is not None and split != expected_split:
            raise ContractError("reader row belongs to another split")
        if not isinstance(value["events"], list) or not isinstance(value["target"], Mapping):
            raise ContractError("reader row events/target are malformed")
        events = tuple(_event_from_json(event) for event in value["events"])
        target_raw = value["target"]
        target = parse_reader_output(json.dumps(target_raw))
        identity = (root_id, view_id)
        if identity in seen:
            raise ContractError("reader dataset duplicates a root/label cell")
        seen.add(identity)
        examples.append(ReaderExample(root_id, split, view_id, events, target))
    if not examples:
        raise ContractError("reader dataset is empty")
    return examples


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_transformer_base(model_name: str, kwargs: dict[str, Any]) -> Any:
    try:
        import transformers
    except ImportError as error:
        raise RuntimeError("Qwen Reader requires transformers") from error
    errors: list[str] = []
    for class_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        loader = getattr(transformers, class_name, None)
        if loader is None:
            continue
        try:
            return loader.from_pretrained(model_name, **kwargs)
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"{class_name}:{error}")
    raise RuntimeError("no compatible Transformers Qwen loader succeeded: " + " | ".join(errors))


def train_qwen_lora(
    *,
    train_examples: Sequence[ReaderExample],
    output_dir: str | Path,
    model_name: str,
    seed: int,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    epochs: int = 3,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 16,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.0,
    gradient_clip: float = 1.0,
    max_length: int = 1024,
    device: str | None = None,
) -> dict[str, Any]:
    """Run one fixed final-checkpoint LoRA recipe; no best-seed selection."""

    if (
        not train_examples
        or lora_rank <= 0
        or epochs <= 0
        or batch_size <= 0
        or gradient_accumulation_steps <= 0
        or learning_rate <= 0
        or weight_decay < 0
        or gradient_clip <= 0
        or max_length <= 0
    ):
        raise ContractError("invalid or empty Reader training request")
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError("Reader training requires torch, transformers, and peft") from error

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if selected_device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = _load_transformer_base(
        model_name,
        {"trust_remote_code": True, "torch_dtype": dtype},
    )
    model = get_peft_model(
        base,
        LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.to(selected_device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if hasattr(model, "config"):
        model.config.use_cache = False
    unexpected = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if unexpected or not trainable:
        raise ContractError(f"only non-empty LoRA parameters may train; unexpected={unexpected}")
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    resolved_lora_module_names = sorted(
        {name.split(".lora_", maxsplit=1)[0] for name in trainable if ".lora_" in name}
    )
    if trainable_parameter_count <= 0 or not resolved_lora_module_names:
        raise ContractError("resolved LoRA trainable scope is empty")

    class TokenDataset(Dataset):
        def __len__(self) -> int:
            return len(train_examples)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            example = train_examples[index]
            prompt = reader_prompt(example.events)
            target = json.dumps(example.target.to_dict(), sort_keys=True, separators=(",", ":"))
            prompt_ids = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
            target_ids = tokenizer(
                target + (tokenizer.eos_token or ""),
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
            full_ids = prompt_ids + target_ids
            if not target_ids or len(full_ids) > max_length:
                raise ContractError(
                    "Reader example exceeds max_sequence_length; targets may not be truncated"
                )
            return {
                "input_ids": full_ids,
                "labels": [-100] * len(prompt_ids) + target_ids,
            }

    def collate(rows: Sequence[Mapping[str, list[int]]]) -> dict[str, Any]:
        width = max(len(row["input_ids"]) for row in rows)
        input_ids: list[list[int]] = []
        attention: list[list[int]] = []
        labels: list[list[int]] = []
        for row in rows:
            padding = width - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [tokenizer.pad_token_id] * padding)
            attention.append([1] * len(row["input_ids"]) + [0] * padding)
            labels.append(row["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TokenDataset(),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses: list[float] = []
    updates = 0
    for _epoch in range(epochs):
        for batch_index, batch in enumerate(loader, start=1):
            batch = {name: value.to(selected_device) for name, value in batch.items()}
            output = model(**batch)
            loss = output.loss / gradient_accumulation_steps
            if not bool(torch.isfinite(loss)):
                raise ContractError("Reader training produced a non-finite loss")
            loss.backward()
            losses.append(float(loss.detach().cpu()) * gradient_accumulation_steps)
            if batch_index % gradient_accumulation_steps == 0 or batch_index == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    gradient_clip,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination, safe_serialization=True)
    tokenizer.save_pretrained(destination)
    files = {path.name: _sha256(path) for path in sorted(destination.iterdir()) if path.is_file()}
    receipt = {
        "schema": "switchdoor-ab-reader-lora-v1",
        "model_name": model_name,
        "seed": seed,
        "train_roots": len({example.root_id for example in train_examples}),
        "train_examples": len(train_examples),
        "epochs": epochs,
        "micro_batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "optimizer": "AdamW",
        "weight_decay": weight_decay,
        "lr_scheduler": "constant",
        "gradient_clip": gradient_clip,
        "max_sequence_length": max_length,
        "trainable_parameter_count": trainable_parameter_count,
        "resolved_lora_module_names": resolved_lora_module_names,
        "optimizer_updates": updates,
        "final_stream_loss": losses[-1],
        "lora": {
            "rank": lora_rank,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
            "target_modules": list(target_modules),
        },
        "files_sha256": files,
    }
    (destination / "training_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


class QwenLoRAReader:
    """Frozen adapter inference with temperature zero and no output repair."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str,
        max_new_tokens: int = 128,
        wall_clock_timeout_seconds: float = 120.0,
    ):
        if max_new_tokens < 1 or wall_clock_timeout_seconds <= 0:
            raise ContractError("Reader decoding limits must be positive")
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.wall_clock_timeout_seconds = float(wall_clock_timeout_seconds)

    @classmethod
    def load(
        cls,
        *,
        model_name: str,
        adapter_dir: str | Path,
        device: str | None = None,
        max_new_tokens: int = 128,
        wall_clock_timeout_seconds: float = 120.0,
    ) -> QwenLoRAReader:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Reader inference requires torch, transformers, and peft") from error
        selected = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if selected.startswith("cuda") else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
        base = _load_transformer_base(
            model_name,
            {"trust_remote_code": True, "torch_dtype": dtype},
        )
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
        model.to(selected).eval()
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ContractError("Reader inference loaded trainable parameters")
        return cls(
            model,
            tokenizer,
            device=selected,
            max_new_tokens=max_new_tokens,
            wall_clock_timeout_seconds=wall_clock_timeout_seconds,
        )

    def generate(self, events: Sequence[Event]) -> str:
        import torch

        encoded = self.tokenizer(reader_prompt(events), return_tensors="pt")
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        started = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                max_time=self.wall_clock_timeout_seconds,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        elapsed = time.monotonic() - started
        continuation = output[0, encoded["input_ids"].shape[1] :]
        eos = self.tokenizer.eos_token_id
        ended = bool(continuation.numel()) and (
            int(continuation[-1].item()) == eos
            if isinstance(eos, int)
            else int(continuation[-1].item()) in set(eos or [])
        )
        if elapsed >= self.wall_clock_timeout_seconds and not ended:
            raise ReaderTimeoutError("Reader generation exceeded the registered wall-clock limit")
        return self.tokenizer.decode(continuation, skip_special_tokens=True).strip()


class ReaderTimeoutError(ContractError):
    """Registered model-query timeout retained in the scoring denominator."""
