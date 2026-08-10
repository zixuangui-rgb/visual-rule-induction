"""Materialize the three paired initialization artifacts used by the suite."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .contract import load_suite_config
from .errors import ContractError
from .initialization import make_initialization_receipt, paired_stream_contract
from .io import read_json, sha256_json, write_json
from .model_io import (
    discover_language_linear_targets,
    hidden_size,
    inject_registered_lora,
    load_registered_base_model,
)
from .projector import build_global16_projector
from .runner import validate_execution_attestation


def _seed(torch: Any, suite_seed: int, component: str) -> int:
    value = int(sha256_json([suite_seed, component])[:15], 16)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    return value


def _save_state(
    torch: Any, module: Any, path: Path, *, names: set[str] | None = None
) -> None:
    state = {
        name: value.detach().cpu().contiguous()
        for name, value in module.named_parameters()
        if names is None or name in names
    }
    if names is None:
        for name, value in module.named_buffers():
            state[name] = value.detach().cpu().contiguous()
    if not state or (names is not None and set(state) != names):
        raise ContractError("reference initialization state keys differ")
    torch.save(state, path)


def materialize_reference_initializations(
    *,
    config_path: str | Path,
    runtime_path: str | Path,
    seed: int,
    output_dir: str | Path,
    components: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create global16, direct49 and rank-16 LoRA raw states from one seed.

    The output also contains complete global16/direct49 runtime JSON files, so
    a server does not need to hand-author initialization keys or RNG streams.
    """

    config = load_suite_config(config_path)
    if seed not in config["training"]["training_seeds"]:
        raise ContractError("initialization seed is not registered")
    runtime = read_json(runtime_path)
    validate_execution_attestation(runtime.get("execution_attestation", {}), config)
    destination = Path(output_dir)
    if destination.exists():
        raise ContractError("refusing to overwrite reference initialization output")
    destination.mkdir(parents=True)
    injected = dict(components or {})
    if injected:
        torch = injected["torch"]
        model = injected["model"]
        tokenizer = injected["tokenizer"]
        del tokenizer
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    else:
        torch, _, model, _ = load_registered_base_model(runtime, config)
    width = hidden_size(model)

    _seed(torch, seed, "global16_raw")
    global16 = build_global16_projector(width, config)
    global_path = destination / "global16_raw.pt"
    _save_state(torch, global16, global_path)

    _seed(torch, seed, "direct49_raw")
    try:
        direct_type = importlib.import_module(
            "j67_teacher_student.method"
        ).Direct49Projector
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "materializing direct49 requires the checked-in J6.7 package"
        ) from exc
    reference = config["global16_reference"]
    latent_shape = config["encoder"]["latent_shape"]
    direct49 = direct_type(
        latent_dim=int(latent_shape[1]),
        llm_hidden_size=width,
        mlp_width=int(reference["mlp_width"]),
        patch_count=int(latent_shape[0]),
        max_history_frames=int(config["data"]["history_contract"]["maximum_frames"]),
    )
    direct_path = destination / "direct49_raw.pt"
    _save_state(torch, direct49, direct_path)

    _seed(torch, seed, "rank16_lora_raw")
    callback = injected.get("inject_lora")
    if callback is not None:
        model = callback(model, config)
    else:
        targets = discover_language_linear_targets(model)
        model = inject_registered_lora(
            model,
            target_modules=targets["target_modules"],
            suite_config=config,
        )
    lora_names = {
        name for name, _ in model.named_parameters() if "lora_" in name.lower()
    }
    if not lora_names:
        raise ContractError("rank-16 LoRA injection produced no trainable tensors")
    lora_path = destination / "rank16_lora_raw.pt"
    _save_state(torch, model, lora_path, names=lora_names)

    receipts = {
        "global16_raw": make_initialization_receipt(
            global_path, kind="global16_raw", training_seed=seed
        ),
        "direct49_raw": make_initialization_receipt(
            direct_path, kind="direct49_raw", training_seed=seed
        ),
        "rank16_lora_raw": make_initialization_receipt(
            lora_path, kind="rank16_lora_raw", training_seed=seed
        ),
    }
    stream = paired_stream_contract(seed)
    component_seeds = {
        name: int(sha256_json([seed, name])[:15], 16) for name in receipts
    }
    base_runtime = dict(runtime)
    base_runtime["backend_factory"] = (
        "switchdoor_j6_method_core.reference_backend:build_backend"
    )
    for key in (
        "raw_projector_initialization",
        "lora_initialization",
        "paired_stochastic_stream",
    ):
        base_runtime.pop(key, None)
    global_runtime = {
        **base_runtime,
        "raw_projector_initialization": receipts["global16_raw"],
        "lora_initialization": receipts["rank16_lora_raw"],
        "paired_stochastic_stream": stream,
    }
    direct_runtime = {
        **base_runtime,
        "raw_projector_initialization": receipts["direct49_raw"],
        "lora_initialization": receipts["rank16_lora_raw"],
        "paired_stochastic_stream": stream,
    }
    write_json(destination / "global16_runtime.json", global_runtime)
    write_json(destination / "direct49_runtime.json", direct_runtime)
    bundle = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "training_seed": seed,
        "component_initialization_seeds": component_seeds,
        "receipts": receipts,
        "paired_stochastic_stream": stream,
        "runtime_files": {
            "global16": "global16_runtime.json",
            "direct49": "direct49_runtime.json",
        },
    }
    write_json(destination / "initialization_bundle.json", bundle)
    return bundle


def bind_student_teacher_runtime(
    *,
    runtime_path: str | Path,
    teacher_receipt_path: str | Path,
    seed: int,
    output_path: str | Path,
) -> dict[str, Any]:
    """Add one live same-seed teacher receipt locator to a global16 runtime."""

    runtime = read_json(runtime_path)
    receipt = read_json(teacher_receipt_path)
    if (
        receipt.get("recipe_id") != "j67.direct49_teacher"
        or receipt.get("training_seed") != seed
        or receipt.get("completed") is not True
        or not isinstance(receipt.get("alignment_checkpoint_path"), str)
        or not isinstance(receipt.get("alignment_checkpoint_identity"), str)
    ):
        raise ContractError("teacher training receipt recipe/seed/status differs")
    result = dict(runtime)
    result["teacher_training_receipts"] = {
        str(seed): str(Path(teacher_receipt_path).resolve())
    }
    write_json(output_path, result)
    return result
