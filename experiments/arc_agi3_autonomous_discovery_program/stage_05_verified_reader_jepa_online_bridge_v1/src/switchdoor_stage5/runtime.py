"""Reference server adapters; paths/devices remain environment-owned."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
from switchdoor_ab.cli import _prompt_sha256 as ab_prompt_sha256
from switchdoor_ab.cli import (
    _scientific_implementation_sha256 as ab_implementation_sha256,
)
from switchdoor_ab.config import scientific_config_sha256 as ab_config_sha256
from switchdoor_ab.contracts import Event
from switchdoor_ab.reader import reader_prompt
from switchdoor_c.binding import parse_base_model_identity, protocol_c_implementation_sha256
from switchdoor_c.binding import tree_sha256 as protocol_c_tree_sha256
from switchdoor_c.cli import CONFIRMATION_RECEIPT_FIELDS, CONFIRMATION_SCHEMA
from switchdoor_c.config import scientific_config_sha256 as protocol_c_config_sha256
from switchdoor_c.reader_process import HardTimeoutQwenReader
from switchdoor_stage4.config import load_config as load_stage4_config
from switchdoor_stage4.encoder import create_vjepa_encoder, validate_latents

from .binding import (
    FrozenStackBinding,
    instantiate_frozen_stack,
    validate_stage4b_binding,
    validate_stage4b_binding_metadata,
)
from .bridge import FrozenJepaDecisionBridge
from .config import load_config
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    file_sha256,
    read_json,
    reject_duplicate_json_keys,
    require_sha256,
)
from .reader_execution import AttestedReader


def _resolve_device(runtime: Mapping[str, Any]) -> str:
    value = runtime.get("device")
    if value is None or value == "auto":
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    if not isinstance(value, str) or not value:
        raise ContractError("runtime.device must be a non-empty string, auto, or null")
    return value


def load_runtime(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise InfrastructureError(f"cannot load runtime config: {path}") from exc
    if not isinstance(value, dict):
        raise ContractError("runtime config must be one JSON object")
    return value


def _bound_json(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"runtime {label} must be an object")
    path = value.get("path")
    expected = require_sha256(value.get("sha256"), label=f"runtime {label}")
    if not isinstance(path, str) or not path:
        raise ContractError(f"runtime {label}.path is missing")
    if not Path(path).is_file():
        raise InfrastructureError(f"runtime {label} is unavailable")
    if file_sha256(path) != expected:
        raise ContractError(f"runtime {label} content changed")
    return read_json(path)


def _validate_protocol_c_confirmation(
    receipt: Mapping[str, Any],
    *,
    freeze: Mapping[str, Any],
    score: Mapping[str, Any],
    freeze_sha256: str,
    score_sha256: str,
) -> None:
    """Bind the qualified score to Protocol C's completed raw-execution receipt."""

    bindings = freeze.get("bindings")
    run_id = receipt.get("confirmation_run_id")
    incidents = receipt.get("incidents_recorded")
    incident_tree = receipt.get("incidents_tree_sha256")
    if (
        set(receipt) != set(CONFIRMATION_RECEIPT_FIELDS)
        or receipt.get("schema") != CONFIRMATION_SCHEMA
        or receipt.get("status") != "PROTOCOL_C_CONFIRMATION_COMPLETE"
        or not isinstance(bindings, Mapping)
        or not isinstance(run_id, str)
        or not run_id
        or receipt.get("c_binding_id") != freeze.get("c_binding_id")
        or receipt.get("c_binding_id") != score.get("c_binding_id")
        or score.get("confirmation_run_id") != run_id
        or receipt.get("freeze_sha256") != freeze_sha256
        or receipt.get("score_sha256") != score_sha256
        or receipt.get("root_manifest_sha256") != bindings.get("root_manifest_sha256")
        or receipt.get("scientific_config_sha256") != protocol_c_config_sha256()
        or receipt.get("scientific_implementation_sha256") != protocol_c_implementation_sha256()
        or receipt.get("acquisition_receipts") != 384
        or receipt.get("trajectory_rows") != 768
        or receipt.get("l2_l3_level_rows") != 1536
        or receipt.get("acquisitions_sha256") != score.get("acquisitions_sha256")
        or receipt.get("trajectories_sha256") != score.get("trajectories_sha256")
        or not isinstance(incidents, int)
        or isinstance(incidents, bool)
        or incidents < 0
        or not isinstance(receipt.get("completed_at_utc"), str)
        or not receipt.get("completed_at_utc")
    ):
        raise ContractError("Protocol C confirmation receipt does not bind the qualified run")
    for field in (
        "freeze_sha256",
        "root_manifest_sha256",
        "consumption_sha256",
        "execution_receipt_sha256",
        "phase_journal_tree_sha256",
        "acquisitions_sha256",
        "trajectories_sha256",
        "score_sha256",
        "scientific_config_sha256",
        "scientific_implementation_sha256",
    ):
        require_sha256(receipt.get(field), label=f"Protocol C confirmation {field}")
    if incidents == 0:
        if incident_tree is not None:
            raise ContractError("Protocol C zero-incident confirmation has an incident tree")
    else:
        require_sha256(incident_tree, label="Protocol C confirmation incident tree")


def validate_reader_source(runtime: Mapping[str, Any]) -> dict[str, Any]:
    """Bind only the Reader-relevant Protocol C identities, not old absolute paths."""

    freeze = _bound_json(runtime.get("protocol_c_freeze"), label="protocol_c_freeze")
    score = _bound_json(runtime.get("protocol_c_score"), label="protocol_c_score")
    confirmation = _bound_json(
        runtime.get("protocol_c_confirmation_receipt"),
        label="protocol_c_confirmation_receipt",
    )
    bindings = freeze.get("bindings")
    upstream = bindings.get("upstream") if isinstance(bindings, Mapping) else None
    denominator = score.get("fixed_denominator")
    decision = score.get("decision")
    if (
        freeze.get("schema") != "switchdoor-protocol-c-freeze-v1"
        or freeze.get("status") != "PROTOCOL_C_FROZEN_NOT_YET_CONSUMED"
        or not isinstance(bindings, Mapping)
        or bindings.get("scientific_config_sha256") != protocol_c_config_sha256()
        or bindings.get("scientific_implementation_sha256") != protocol_c_implementation_sha256()
        or not isinstance(upstream, Mapping)
        or upstream.get("ab_scientific_config_sha256") != ab_config_sha256()
        or upstream.get("ab_scientific_implementation_sha256") != ab_implementation_sha256()
        or freeze.get("c_binding_id") != canonical_sha256(bindings)
        or score.get("schema") != "switchdoor-c-score-v1"
        or score.get("status") != load_config()["reader"]["required_composition_score_status"]
        or score.get("c_binding_id") != freeze.get("c_binding_id")
        or not isinstance(denominator, Mapping)
        or dict(denominator)
        != {
            "canonical_roots": 64,
            "acquisition_receipts": 384,
            "trajectory_rows": 768,
            "l2_l3_level_rows": 1536,
            "mapping_twins_per_root": 2,
            "paired_model_seeds_per_root": 3,
            "arms_per_acquisition": 2,
            "closed": True,
        }
        or not isinstance(decision, Mapping)
        or decision.get("ci_lower_bound_greater_than_zero") is not True
        or decision.get("each_mapping_seed_has_full_carry_predictor_request") is not True
        or decision.get("primary_support_rule_satisfied") is not True
        or decision.get("performance_is_not_a_validity_or_run_stopping_gate") is not True
        or decision.get("interpretation")
        != load_config()["reader"]["required_composition_interpretation"]
    ):
        raise ContractError("Protocol C does not bind the required prior Reader result")
    freeze_spec = runtime.get("protocol_c_freeze")
    score_spec = runtime.get("protocol_c_score")
    if not isinstance(freeze_spec, Mapping) or not isinstance(score_spec, Mapping):
        raise ContractError("Protocol C runtime bindings are malformed")
    _validate_protocol_c_confirmation(
        confirmation,
        freeze=freeze,
        score=score,
        freeze_sha256=require_sha256(
            freeze_spec.get("sha256"), label="Protocol C freeze runtime digest"
        ),
        score_sha256=require_sha256(
            score_spec.get("sha256"), label="Protocol C score runtime digest"
        ),
    )
    model_name = runtime.get("qwen_base_model_path_or_id")
    base_identity = runtime.get("qwen_base_model_identity")
    prompt_sha = require_sha256(runtime.get("reader_prompt_sha256"), label="Reader prompt")
    if not isinstance(model_name, str) or not model_name or not isinstance(base_identity, str):
        raise ContractError("runtime lacks immutable Qwen base-model identity")
    parse_base_model_identity(base_identity, model_name)
    if (
        bindings.get("base_model_identity") != base_identity
        or bindings.get("reader_prompt_sha256") != prompt_sha
        or prompt_sha != ab_prompt_sha256()
    ):
        raise ContractError("runtime Qwen identity differs from Protocol C")
    raw_adapters = runtime.get("reader_adapters")
    frozen_adapters = bindings.get("reader_adapter_tree_sha256_by_seed")
    if not isinstance(raw_adapters, Mapping) or not isinstance(frozen_adapters, Mapping):
        raise ContractError("Reader adapter roster is missing")
    adapters: dict[int, dict[str, str]] = {}
    for seed in range(3):
        current = raw_adapters.get(str(seed))
        expected = frozen_adapters.get(str(seed))
        if not isinstance(current, Mapping) or not isinstance(expected, str):
            raise ContractError("Reader adapter seed roster changed")
        path = current.get("path")
        digest = require_sha256(current.get("tree_sha256"), label=f"Reader adapter {seed}")
        if not isinstance(path, str) or not path:
            raise ContractError("Reader adapter path is missing")
        if digest != expected:
            raise ContractError("Reader adapter differs from Protocol C")
        if protocol_c_tree_sha256(path) != digest:
            raise ContractError("Reader adapter content changed")
        adapters[seed] = {"path": path, "tree_sha256": digest}
    return {
        "model_name": model_name,
        "base_model_identity": base_identity,
        "reader_prompt_sha256": prompt_sha,
        "adapters": adapters,
        "protocol_c_binding_id": str(freeze["c_binding_id"]),
        "protocol_c_confirmation_run_id": str(confirmation["confirmation_run_id"]),
    }


def build_readers(
    runtime: Mapping[str, Any], *, panel: str, query_journal: str | Path
) -> dict[int, AttestedReader]:
    source = validate_reader_source(runtime)
    reader_config = load_config()["reader"]
    process = runtime.get("reader_process", {})
    if not isinstance(process, Mapping):
        raise ContractError("runtime.reader_process must be an object")
    device = _resolve_device(runtime)
    cache_value = process.get("cache_dir")
    cache_dir = str(cache_value) if isinstance(cache_value, str) and cache_value else None
    result: dict[int, AttestedReader] = {}
    for seed in range(3):
        backend = HardTimeoutQwenReader(
            model_name=str(source["model_name"]),
            base_model_identity=str(source["base_model_identity"]),
            adapter_dir=source["adapters"][seed]["path"],
            expected_adapter_tree_sha256=source["adapters"][seed]["tree_sha256"],
            expected_reader_prompt_sha256=str(source["reader_prompt_sha256"]),
            device=device,
            max_new_tokens=int(reader_config["max_new_tokens"]),
            timeout_seconds=float(reader_config["wall_clock_timeout_seconds"]),
            cache_dir=cache_dir,
        )
        backend.generation_contract = {
            "max_new_tokens": int(backend._worker_kwargs["max_new_tokens"]),
            "hard_timeout_seconds": float(backend.timeout_seconds),
            "temperature": 0,
            "do_sample": False,
            "semantic_retries": 0,
        }
        result[seed] = AttestedReader(
            backend,
            reader_seed=seed,
            panel=panel,
            query_journal=query_journal,
        )
    return result


def build_token_counter(runtime: Mapping[str, Any]) -> Callable[[Sequence[Event]], int]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise InfrastructureError("Reader token counting requires transformers") from exc
    source = validate_reader_source(runtime)
    process = runtime.get("reader_process", {})
    if not isinstance(process, Mapping):
        raise ContractError("runtime.reader_process must be an object")
    kwargs: dict[str, Any] = {"trust_remote_code": True}
    cache_dir = process.get("cache_dir")
    if isinstance(cache_dir, str) and cache_dir:
        kwargs["cache_dir"] = cache_dir
    tokenizers = tuple(
        AutoTokenizer.from_pretrained(source["adapters"][seed]["path"], **kwargs)
        for seed in range(3)
    )

    def count(events: Sequence[Event]) -> int:
        return _consensus_token_count(tokenizers, events)

    return count


def _consensus_token_count(tokenizers: Sequence[Any], events: Sequence[Event]) -> int:
    if len(tokenizers) != 3:
        raise ContractError("token budget requires all three actual adapter tokenizers")
    prompt = reader_prompt(events)
    encoded: list[list[int]] = []
    for tokenizer in tokenizers:
        value = tokenizer(prompt, add_special_tokens=True, truncation=False)
        token_ids = value.get("input_ids") if isinstance(value, Mapping) else None
        if not isinstance(token_ids, list) or any(
            not isinstance(token_id, int) or isinstance(token_id, bool) for token_id in token_ids
        ):
            raise ContractError("adapter tokenizer returned malformed input IDs")
        encoded.append(token_ids)
    if encoded[1:] != encoded[:1] * 2:
        raise ContractError("the three actual adapter tokenizers disagree on a Reader prompt")
    result = len(encoded[0])
    if not 1 <= result <= int(load_config()["reader"]["max_input_tokens"]):
        raise ContractError("registered Reader prompt exceeds its input-token budget")
    return result


def _binding_identity(binding: FrozenStackBinding) -> str:
    return canonical_sha256(
        {
            "stack_id": binding.stack.stack_id,
            "oracle": binding.oracle_predictor.checkpoint_sha256,
            "blind": binding.blind_predictor.checkpoint_sha256,
            "readout": binding.readout.checkpoint_sha256,
        }
    )


def build_bridges(
    runtime: Mapping[str, Any],
) -> tuple[dict[str, FrozenJepaDecisionBridge], dict[str, str]]:
    bindings = validate_stage4b_binding(runtime)
    device = _resolve_device(runtime)
    bridges: dict[str, FrozenJepaDecisionBridge] = {}
    identities: dict[str, str] = {}
    for binding in bindings:
        oracle, oracle_scale, blind, blind_scale, readout = instantiate_frozen_stack(
            binding, device=device
        )
        stack_id = binding.stack.stack_id
        bridges[stack_id] = FrozenJepaDecisionBridge(
            stack_id=stack_id,
            oracle_predictor=oracle,
            oracle_residual_scale=oracle_scale,
            blind_predictor=blind,
            blind_residual_scale=blind_scale,
            readout=readout,
        )
        identities[stack_id] = _binding_identity(binding)
    return bridges, identities


def validated_checkpoint_binding_identities(runtime: Mapping[str, Any]) -> dict[str, str]:
    """Rehash the six external stacks for scorer replay without loading model tensors."""

    return {
        binding.stack.stack_id: _binding_identity(binding)
        for binding in validate_stage4b_binding_metadata(runtime)
    }


def _validate_vjepa_source_tree(
    source_path: Path, *, expected_commit: str, require_tracked_tree_match: bool
) -> None:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=source_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        model_tree_changes = subprocess.run(
            [
                "git",
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
                "--",
                "app/vjepa_2_1/models",
            ],
            cwd=source_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise InfrastructureError("cannot identify the V-JEPA source tree") from exc
    if commit != expected_commit:
        raise ContractError("V-JEPA source commit differs from Stage 4")
    if require_tracked_tree_match and model_tree_changes:
        raise ContractError("V-JEPA model source tree differs from its bound commit")


def _stage4b_quantized_latent(value: Any) -> torch.Tensor:
    array = validate_latents(value, batch=1).astype(np.float16)
    if not np.isfinite(array).all():
        raise ContractError("frozen V-JEPA float16 interface overflowed")
    return torch.from_numpy(array).float()


class FrozenPngEncoder:
    """Reference bytes-to-latent adapter around the frozen Stage 4 encoder."""

    def __init__(self, runtime: Mapping[str, Any]) -> None:
        stage4b = runtime.get("stage4b")
        if not isinstance(stage4b, Mapping):
            raise ContractError("runtime.stage4b must be an object")
        source = stage4b.get("vjepa_source_root")
        checkpoint = stage4b.get("vjepa_checkpoint_path")
        if not isinstance(source, str) or not isinstance(checkpoint, str):
            raise ContractError("runtime lacks V-JEPA source/checkpoint paths")
        source_path, checkpoint_path = Path(source), Path(checkpoint)
        if not source_path.is_dir() or not checkpoint_path.is_file():
            raise InfrastructureError("V-JEPA source or checkpoint is unavailable")
        encoder_config = load_stage4_config()["encoder"]
        if file_sha256(checkpoint_path) != encoder_config["checkpoint_sha256"]:
            raise ContractError("V-JEPA checkpoint differs from Stage 4")
        _validate_vjepa_source_tree(
            source_path,
            expected_commit=str(encoder_config["source_commit"]),
            require_tracked_tree_match=bool(encoder_config["source_model_tree_must_match_commit"]),
        )
        self._temp_root = Path(tempfile.mkdtemp(prefix="switchdoor-stage5-encoder-"))
        try:
            self._encode = create_vjepa_encoder(
                config=encoder_config,
                source_root=source_path,
                checkpoint_path=checkpoint_path,
                device=_resolve_device(runtime),
            )
        except BaseException:
            shutil.rmtree(self._temp_root, ignore_errors=True)
            raise

    def __call__(self, png: bytes) -> torch.Tensor:
        import hashlib

        identity = hashlib.sha256(png).hexdigest()
        path = self._temp_root / f"{identity}.png"
        if not path.exists():
            path.write_bytes(png)
        return _stage4b_quantized_latent(self._encode([path]))

    def close(self) -> None:
        if self._temp_root.exists():
            shutil.rmtree(self._temp_root)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "FrozenPngEncoder",
    "build_bridges",
    "build_readers",
    "build_token_counter",
    "load_runtime",
    "validate_reader_source",
    "validated_checkpoint_binding_identities",
]
