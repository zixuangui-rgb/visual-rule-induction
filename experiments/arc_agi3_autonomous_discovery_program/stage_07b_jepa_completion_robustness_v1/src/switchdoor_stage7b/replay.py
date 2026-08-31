"""Independent locked-model rerun and exact raw-action replay for Stage 7B."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.modules.module as torch_module
from PIL import Image
from switchdoor_stage4.config import load_config as load_stage4_config
from switchdoor_stage4.model import state_dict_sha256
from switchdoor_stage7.controller import RealHistoryGuard, RealTransition
from switchdoor_stage7.model import model_state_schema_sha256
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import (
    ACTIONS,
    Rule,
    SwitchMapping,
    WorldSpec,
    WorldState,
    initial_state,
    step,
)
from switchdoor_three_level.render import render_rgb
from switchdoor_three_level.solver import shortest_plan
from torch.nn import functional
from torchvision import transforms

from .claims import validate_finalization_chain
from .config import PROTOCOL_ID, scientific_config_sha256
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    file_sha256,
    require_exact_fields,
    require_sha256,
)
from .design import (
    ROOT_FIELDS,
    validate_confirmation_roster,
    validate_exclusion_union,
    validate_root_manifest,
)
from .ledger import validate_claim_ledger_snapshot
from .locking import (
    expected_model_stack_sha256,
    validate_model_roster_lock,
    validate_upstream_binding,
)
from .planner import encoder_output_failure_result, plan_action, tensor_sha256
from .runtime_materialization import load_materialized_state, validate_runtime_materialization

DECISION_SCHEMA = "switchdoor-stage7b-planner-decision-receipt-v1"
TRACE_SCHEMA = "switchdoor-stage7b-raw-episode-trace-v1"
EPISODE_SCHEMA = "switchdoor-stage7b-replayed-episode-v1"
AUDIT_SCHEMA = "switchdoor-stage7b-execution-audit-v1"

TRACE_ROW_FIELDS = {
    "row_id",
    "root_id",
    "mapping",
    "base_family_id",
    "arm_id",
    "head_or_ensemble_id",
    "readout_aggregation",
    "planning_horizon",
    "typed_rule_condition",
    "ensemble_head_slots",
    "execution_stack_sha256",
}
TRACE_FIELDS = {
    "schema",
    "protocol_id",
    *TRACE_ROW_FIELDS,
    "model_roster_lock_sha256",
    "encoder_checkpoint_sha256",
    "predictor_residual_scale",
    "wall_time_seconds",
    "levels",
}
LEVEL_FIELDS = {"level_id", "initial_rgb_sha256", "decisions"}
RAW_DECISION_FIELDS = {
    "before_rgb_sha256",
    "executed_action",
    "after_rgb_sha256",
    "terminated",
    "planner_receipt",
}
DECISION_FIELDS = {
    "schema",
    "protocol_id",
    "model_stack_sha256",
    "encoder_checkpoint_sha256",
    "base_family_id",
    "head_or_ensemble_id",
    "predictor_residual_scale",
    "inference_eval_mode",
    "planning_horizon",
    "readout_aggregation",
    "readout_head_count",
    "typed_rule",
    "current_real_rgb_sha256",
    "current_real_latent_sha256",
    "node_latent_sha256",
    "node_member_costs",
    "node_aggregate_costs",
    "first_action_scores",
    "best_sequence_by_first_action",
    "ranked_actions",
    "native_selected_action",
    "selected_action",
    "selected_sequence",
    "guard",
    "predictor_node_count",
    "predictor_batch_call_count",
    "readout_node_count",
    "readout_call_count",
    "model_output_failure",
    "fallback_action_used",
    "model_output_failure_stage",
    "failure_reason",
}
DERIVED_CHECKS = {
    "registered_trace_roster_replayed",
    "all_8448_first_final_claims_rebuilt",
    "claim_receipt_trace_chain_replayed",
    "claim_ledger_state_transitions_replayed",
    "fresh_root_and_post_lock_contract_replayed",
    "locked_stack_identity_replayed",
    "true_wrong_stack_equality_replayed",
    "single_mean4_membership_replayed",
    "current_real_rgb_reencoded_each_decision",
    "exact_manifest_boards_replayed_by_core",
    "planner_receipts_rerun_from_locked_modules",
    "real_history_guard_replayed",
    "exact_environment_transitions_replayed",
    "same_root_initial_rgb_across_all_conditions_replayed",
    "predicted_latents_excluded_from_real_history",
    "private_diagnostics_excluded_from_control",
    "fixed_denominator_complete",
}
INCIDENT_FIELDS = {
    "scientific_deviation_count",
    "resolved_infrastructure_incident_count",
    "unresolved_validity_threat_count",
    "unresolved_nonvalidity_incident_count",
}
AUDIT_FIELDS = {
    "schema",
    "protocol_id",
    "scientific_config_sha256",
    "scientific_freeze_sha256",
    "source_revision",
    "core_source_manifest_sha256",
    "model_roster_lock_sha256",
    "exclusion_union_sha256",
    "confirmation_root_manifest_sha256",
    "confirmation_roster_sha256",
    "first_final_claim_set_sha256",
    "finalization_receipt_set_sha256",
    "claim_ledger_snapshot_sha256",
    "raw_trace_set_sha256",
    "replayed_episode_set_sha256",
    "episode_rows_expected_observed",
    "derived_checks",
    "incidents_and_deviations",
    "execution_audit_sha256",
}


@dataclass(frozen=True)
class LoadedEncoder:
    """Actual loaded V-JEPA module and the two artifacts core uses to verify it."""

    module: torch.nn.Module
    checkpoint_path: str | Path
    source_root: str | Path


@dataclass(frozen=True)
class LoadedModelStack:
    """Actual loaded modules; core derives every identity from their tensors."""

    encoder: LoadedEncoder
    predictor: torch.nn.Module
    readouts: Sequence[torch.nn.Module]


@dataclass(frozen=True)
class _LoadedModelPool:
    """Core-reconstructed modules plus their immutable pre-execution architectures."""

    encoder: LoadedEncoder
    predictors: Mapping[str, torch.nn.Module]
    readouts: Mapping[str, Mapping[str, torch.nn.Module]]
    encoder_architecture_sha256: str
    predictor_architecture_sha256: Mapping[str, str]
    readout_architecture_sha256: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class _CanonicalModelStack:
    """One core-reconstructed stack and its pre-execution architecture identities."""

    stack: LoadedModelStack
    encoder_architecture_sha256: str
    predictor_architecture_sha256: str
    readout_architecture_sha256: tuple[str, ...]


class Stage7BRuntimeAdapter(Protocol):
    """Model-backend surface; environment construction and replay stay in core."""

    def load_model_stack(
        self,
        base_family_id: str,
        head_or_ensemble_id: str,
        readout_aggregation: str,
    ) -> LoadedModelStack: ...


class EncoderOutputError(ValueError):
    """The bound encoder ran but did not produce one valid registered latent."""


def _fail(message: str) -> None:
    raise ContractError(message)


def _source_revision(value: Any) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or "/" in value or "\\" in value:
        _fail("execution audit source revision must be one bounded non-path identity")
    return value


def _git_text(source_root: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=source_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError("loaded V-JEPA source root is not an auditable Git checkout") from exc


def _freeze_module(module: torch.nn.Module, *, label: str) -> None:
    if not isinstance(module, torch.nn.Module):
        _fail(f"loaded {label} is not a torch module")
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    if module.training or any(parameter.requires_grad for parameter in module.parameters()):
        _fail(f"loaded {label} could not be frozen in evaluation mode")


_ARCHITECTURE_PRIVATE_ATTRIBUTES = frozenset({"_qkv_same_embed_dim"})
_ARCHITECTURE_INTERNAL_ATTRIBUTES = frozenset(
    {
        "_parameters",
        "_buffers",
        "_modules",
        "_non_persistent_buffers_set",
        "training",
    }
)
_FORWARD_HOOK_ATTRIBUTES = (
    "_forward_pre_hooks",
    "_forward_hooks",
    "_forward_hooks_always_called",
    "_forward_hooks_with_kwargs",
    "_forward_pre_hooks_with_kwargs",
)
_VJEPA_LOCAL_TOP_LEVEL_PACKAGES = frozenset({"app", "src"})
_UNREPRESENTABLE = object()
_GLOBAL_HOOK_REGISTRIES = (
    "_global_buffer_registration_hooks",
    "_global_module_registration_hooks",
    "_global_parameter_registration_hooks",
    "_global_forward_pre_hooks",
    "_global_forward_hooks",
    "_global_forward_hooks_always_called",
    "_global_forward_hooks_with_kwargs",
    "_global_backward_pre_hooks",
    "_global_backward_hooks",
)


def _require_clean_inference_process_state() -> None:
    """Reject process-global behavior that is not represented by model state."""

    for name in _GLOBAL_HOOK_REGISTRIES:
        registry = getattr(torch_module, name, None)
        if isinstance(registry, Mapping) and registry:
            _fail("formal core process contains an unregistered global torch module hook")
    for device_type in ("cpu", "cuda", "mps", "xpu"):
        try:
            enabled = torch.is_autocast_enabled(device_type)
        except (RuntimeError, TypeError):
            continue
        if enabled:
            _fail("formal core process has global autocast enabled")


def _callable_identity(value: Any) -> dict[str, str]:
    return {
        "module": str(getattr(value, "__module__", type(value).__module__)),
        "qualname": str(getattr(value, "__qualname__", type(value).__qualname__)),
    }


def _architecture_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Enum):
        return {
            "enum_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "name": value.name,
        }
    if isinstance(value, torch.Tensor):
        if value.device.type == "meta":
            return {
                "tensor_shape": list(value.shape),
                "tensor_dtype": str(value.dtype),
                "tensor_layout": str(value.layout),
                "tensor_meta": True,
            }
        return {
            "tensor_shape": list(value.shape),
            "tensor_dtype": str(value.dtype),
            "tensor_layout": str(value.layout),
            "tensor_sha256": tensor_sha256(value),
        }
    if isinstance(value, torch.dtype):
        return str(value)
    if callable(value):
        return {"callable": _callable_identity(value)}
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            return _UNREPRESENTABLE
        result: dict[str, Any] = {}
        for key, item in sorted(value.items()):
            normalized = _architecture_value(item)
            if normalized is _UNREPRESENTABLE:
                return _UNREPRESENTABLE
            result[key] = normalized
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            normalized = _architecture_value(item)
            if normalized is _UNREPRESENTABLE:
                return _UNREPRESENTABLE
            result.append(normalized)
        return result
    if isinstance(value, (set, frozenset)):
        result = []
        for item in value:
            normalized = _architecture_value(item)
            if normalized is _UNREPRESENTABLE:
                return _UNREPRESENTABLE
            result.append(normalized)
        return sorted(result, key=lambda item: canonical_sha256(item))
    return _UNREPRESENTABLE


def _module_architecture_sha256(module: torch.nn.Module) -> str:
    """Hash forward-relevant structure omitted from ``state_dict``.

    Runtime modules are never executed directly, but this identity is stored on
    each core-reconstructed module and checked again after the complete replay.
    """

    rows: list[dict[str, Any]] = []
    for name, child in module.named_modules(remove_duplicate=False):
        attributes: dict[str, Any] = {}
        for key, item in sorted(vars(child).items()):
            if key in _ARCHITECTURE_INTERNAL_ATTRIBUTES:
                continue
            if key.startswith("_") and key not in _ARCHITECTURE_PRIVATE_ATTRIBUTES:
                continue
            normalized = _architecture_value(item)
            if normalized is not _UNREPRESENTABLE:
                attributes[key] = normalized
        hooks = {
            key: [_callable_identity(hook) for hook in getattr(child, key, {}).values()]
            for key in _FORWARD_HOOK_ATTRIBUTES
            if isinstance(getattr(child, key, None), Mapping)
        }
        nonpersistent_buffers = {}
        for buffer_name in sorted(getattr(child, "_non_persistent_buffers_set", set())):
            normalized = _architecture_value(getattr(child, "_buffers", {}).get(buffer_name))
            if normalized is _UNREPRESENTABLE:
                _fail("core model contains an unidentifiable non-persistent buffer")
            nonpersistent_buffers[buffer_name] = normalized
        rows.append(
            {
                "path": name,
                "type": f"{type(child).__module__}.{type(child).__qualname__}",
                "extra_repr": child.extra_repr(),
                "attributes": attributes,
                "forward_hooks": hooks,
                "nonpersistent_buffers": nonpersistent_buffers,
            }
        )
    return canonical_sha256(rows)


def _module_execution_device(module: torch.nn.Module, *, label: str) -> torch.device:
    parameters = tuple(module.parameters())
    if not parameters or parameters[0].device.type == "meta":
        raise InfrastructureError(f"server runtime {label} has no executable device")
    return parameters[0].device


def _checkpoint_encoder_state(
    checkpoint_path: Path, encoder_config: Mapping[str, Any]
) -> dict[str, torch.Tensor]:
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, TypeError, ValueError) as exc:
        raise ContractError("loaded V-JEPA checkpoint cannot be inspected by core") from exc
    checkpoint_key = str(encoder_config["checkpoint_key"])
    raw_state = payload.get(checkpoint_key) if isinstance(payload, Mapping) else None
    if not isinstance(raw_state, Mapping) or not raw_state:
        _fail("loaded V-JEPA checkpoint lacks its registered encoder state")
    checkpoint_state: dict[str, torch.Tensor] = {}
    for name, tensor in raw_state.items():
        normalized = str(name).replace("module.", "").replace("backbone.", "")
        if normalized in checkpoint_state:
            _fail("loaded V-JEPA checkpoint has colliding normalized tensor names")
        if not isinstance(tensor, torch.Tensor) or not bool(torch.isfinite(tensor).all()):
            _fail("loaded V-JEPA checkpoint state is malformed or non-finite")
        checkpoint_state[normalized] = tensor
    return checkpoint_state


def _validate_loaded_encoder_state(
    value: LoadedEncoder,
    expected_checkpoint_sha256: str,
) -> str:
    """Derive loaded V-JEPA identity from checkpoint bytes, source, and actual tensors."""

    if not isinstance(value, LoadedEncoder) or not isinstance(value.module, torch.nn.Module):
        _fail("runtime adapter did not expose an actual loaded V-JEPA module")
    module = value.module
    _freeze_module(module, label="V-JEPA encoder")
    checkpoint_path = Path(value.checkpoint_path).resolve()
    source_root = Path(value.source_root).resolve()
    expected_checkpoint = require_sha256(
        expected_checkpoint_sha256, label="registered V-JEPA checkpoint"
    )
    if not checkpoint_path.is_file() or file_sha256(checkpoint_path) != expected_checkpoint:
        _fail("loaded V-JEPA checkpoint bytes differ from the model roster lock")
    encoder_config = load_stage4_config()["encoder"]
    if _git_text(source_root, "rev-parse", "HEAD") != encoder_config["source_commit"]:
        _fail("loaded V-JEPA source commit differs from the registered encoder")
    if encoder_config["source_model_tree_must_match_commit"] and _git_text(
        source_root,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "app/vjepa_2_1/models",
    ):
        _fail("loaded V-JEPA model source tree differs from its registered commit")
    source_file = inspect.getsourcefile(type(module))
    model_root = source_root / "app" / "vjepa_2_1" / "models"
    if source_file is None or not Path(source_file).resolve().is_relative_to(model_root):
        _fail("loaded V-JEPA module was constructed from an unregistered source tree")
    checkpoint_state = _checkpoint_encoder_state(checkpoint_path, encoder_config)
    loaded_state = module.state_dict()
    if state_dict_sha256(checkpoint_state) != state_dict_sha256(
        loaded_state
    ) or model_state_schema_sha256(checkpoint_state) != model_state_schema_sha256(loaded_state):
        _fail("actual loaded V-JEPA tensors differ from the bound checkpoint")
    return expected_checkpoint


def _validate_loaded_encoder(value: LoadedEncoder, *, expected_checkpoint_sha256: str) -> str:
    return _validate_loaded_encoder_state(
        value,
        expected_checkpoint_sha256,
    )


def _require_tracked_clean_source_file(source_root: Path, path: Path) -> None:
    try:
        relative = path.resolve().relative_to(source_root).as_posix()
    except ValueError as exc:
        raise ContractError(
            "V-JEPA imported code resolved outside its registered checkout"
        ) from exc
    try:
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", relative],
            cwd=source_root,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError("V-JEPA imported an untracked source file") from exc
    if _git_text(
        source_root,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        relative,
    ):
        _fail("V-JEPA imported source differs from the registered commit")


def _require_vjepa_imports_from_source(source_root: Path) -> None:
    for name, imported in tuple(sys.modules.items()):
        local_dependency = name.split(".", 1)[0] in _VJEPA_LOCAL_TOP_LEVEL_PACKAGES
        source = getattr(imported, "__file__", None)
        if source is None:
            namespace_paths = getattr(imported, "__path__", None)
            if local_dependency and (
                namespace_paths is None
                or any(
                    not Path(path).resolve().is_relative_to(source_root) for path in namespace_paths
                )
            ):
                _fail("cached V-JEPA namespace dependency resolved outside its checkout")
            continue
        path = Path(source).resolve()
        if path.is_relative_to(source_root):
            _require_tracked_clean_source_file(source_root, path)
        elif local_dependency:
            _fail("cached V-JEPA local dependency resolved from a different checkout")


def _build_registered_vjepa_module(
    *,
    source_root: Path,
    checkpoint_state: Mapping[str, torch.Tensor],
    target_device: torch.device,
) -> torch.nn.Module:
    """Construct the only encoder core may execute from the frozen factory contract."""

    _require_clean_inference_process_state()
    source = str(source_root)
    if source in sys.path:
        sys.path.remove(source)
    sys.path.insert(0, source)
    importlib.invalidate_caches()
    _require_vjepa_imports_from_source(source_root)
    try:
        vision_transformer = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
        factory = vision_transformer.vit_base
    except (ImportError, AttributeError, TypeError) as exc:
        raise ContractError("registered V-JEPA factory cannot be imported by core") from exc
    module_source = getattr(vision_transformer, "__file__", None)
    factory_source = inspect.getsourcefile(factory)
    model_root = source_root / "app" / "vjepa_2_1" / "models"
    if (
        module_source is None
        or factory_source is None
        or not Path(module_source).resolve().is_relative_to(model_root)
        or not Path(factory_source).resolve().is_relative_to(model_root)
    ):
        _fail("registered V-JEPA factory resolved outside the model source tree")
    _require_vjepa_imports_from_source(source_root)
    encoder_config = load_stage4_config()["encoder"]
    factory_kwargs = dict(encoder_config["model_factory_kwargs"])
    factory_kwargs["img_size"] = tuple(factory_kwargs["img_size"])
    try:
        with torch.random.fork_rng(devices=[]):
            module = factory(**factory_kwargs)
    except torch.cuda.OutOfMemoryError as exc:
        raise InfrastructureError("core could not construct the registered V-JEPA encoder") from exc
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ContractError("registered V-JEPA factory rejected its frozen kwargs") from exc
    if not isinstance(module, torch.nn.Module):
        _fail("registered V-JEPA factory did not return a torch module")
    _require_vjepa_imports_from_source(source_root)
    try:
        loaded = module.load_state_dict(dict(checkpoint_state), strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            _fail("registered V-JEPA factory does not fit the bound checkpoint")
        module.to(target_device)
    except torch.cuda.OutOfMemoryError as exc:
        raise InfrastructureError(
            "registered V-JEPA encoder does not fit the execution device"
        ) from exc
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ContractError("registered V-JEPA factory does not fit the bound checkpoint") from exc
    _freeze_module(module, label="core-reconstructed V-JEPA encoder")
    _require_clean_inference_process_state()
    return module


def _canonicalize_loaded_encoder(
    value: LoadedEncoder, *, expected_checkpoint_sha256: str
) -> LoadedEncoder:
    _require_clean_inference_process_state()
    _validate_loaded_encoder(value, expected_checkpoint_sha256=expected_checkpoint_sha256)
    source_root = Path(value.source_root).resolve()
    checkpoint_path = Path(value.checkpoint_path).resolve()
    state = _checkpoint_encoder_state(checkpoint_path, load_stage4_config()["encoder"])
    module = _build_registered_vjepa_module(
        source_root=source_root,
        checkpoint_state=state,
        target_device=_module_execution_device(value.module, label="V-JEPA encoder"),
    )
    canonical = LoadedEncoder(module, checkpoint_path, source_root)
    _validate_loaded_encoder(canonical, expected_checkpoint_sha256=expected_checkpoint_sha256)
    _require_clean_inference_process_state()
    return canonical


def _build_registered_component(component: str) -> torch.nn.Module:
    from switchdoor_stage7.model import build_pcont, build_vcost

    if component == "P0 predictor":
        return build_pcont(0)
    if component == "V-cost readout":
        return build_vcost(0)
    _fail("loaded model component is not registered")


@lru_cache(maxsize=2)
def _registered_component_schema(component: str) -> str:
    return model_state_schema_sha256(_build_registered_component(component).state_dict())


def _validate_loaded_module_state(
    module: torch.nn.Module,
    expected_state_sha256: str,
    component: str,
) -> str:
    _freeze_module(module, label=component)
    state = module.state_dict()
    if not state or any(
        not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all()
        for tensor in state.values()
    ):
        _fail(f"loaded {component} state is empty, malformed, or non-finite")
    expected = require_sha256(expected_state_sha256, label=f"registered {component} state")
    if state_dict_sha256(state) != expected:
        _fail(f"actual loaded {component} tensors differ from the model roster lock")
    if model_state_schema_sha256(state) != _registered_component_schema(component):
        _fail(f"actual loaded {component} architecture differs from the Stage 7 contract")
    return expected


def _canonicalize_loaded_module(
    module: torch.nn.Module,
    expected_state_sha256: str,
    component: str,
) -> torch.nn.Module:
    """Strict-load runtime tensors into the only registered executable factory."""

    _require_clean_inference_process_state()
    _validate_loaded_module_state(module, expected_state_sha256, component)
    canonical = _build_registered_component(component)
    try:
        loaded = canonical.load_state_dict(dict(module.state_dict()), strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            _fail(f"loaded {component} state does not fit the registered factory")
        canonical.to(_module_execution_device(module, label=component))
    except torch.cuda.OutOfMemoryError as exc:
        raise InfrastructureError(
            f"registered {component} does not fit the execution device"
        ) from exc
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ContractError(
            f"loaded {component} state does not fit the registered factory"
        ) from exc
    _freeze_module(canonical, label=f"core-reconstructed {component}")
    _validate_loaded_module_state(canonical, expected_state_sha256, component)
    _require_clean_inference_process_state()
    return canonical


def _loaded_readout_slots(head_or_ensemble_id: str, aggregation: str) -> tuple[str, ...]:
    if aggregation == "single" and head_or_ensemble_id in {"s0", "s1", "s2", "s3"}:
        return (head_or_ensemble_id,)
    if aggregation == "mean4" and head_or_ensemble_id == "mean4":
        return ("s0", "s1", "s2", "s3")
    _fail("loaded model stack has an unregistered head/aggregation identity")


def _validate_loaded_model_stack(
    stack: LoadedModelStack,
    *,
    family: Mapping[str, Any],
    head_or_ensemble_id: str,
    readout_aggregation: str,
) -> _CanonicalModelStack:
    """Validate runtime artifacts, then replace all executable behavior in core."""

    if not isinstance(stack, LoadedModelStack):
        _fail("runtime adapter returned a malformed loaded model stack")
    encoder = _canonicalize_loaded_encoder(
        stack.encoder,
        expected_checkpoint_sha256=str(family["vjepa_encoder_checkpoint_sha256"]),
    )
    predictor = _canonicalize_loaded_module(
        stack.predictor,
        str(family["p0_model_state_sha256"]),
        "P0 predictor",
    )
    slots = _loaded_readout_slots(head_or_ensemble_id, readout_aggregation)
    if not isinstance(stack.readouts, Sequence) or isinstance(stack.readouts, (str, bytes)):
        _fail("runtime adapter did not expose loaded V-cost modules")
    if len(stack.readouts) != len(slots):
        _fail("runtime loaded the wrong number of V-cost readout modules")
    readouts = []
    for slot, readout in zip(slots, stack.readouts, strict=True):
        readouts.append(
            _canonicalize_loaded_module(
                readout,
                str(family["vcost_model_state_sha256_by_slot"][slot]),
                "V-cost readout",
            )
        )
    canonical = LoadedModelStack(encoder, predictor, tuple(readouts))
    result = _CanonicalModelStack(
        stack=canonical,
        encoder_architecture_sha256=_module_architecture_sha256(encoder.module),
        predictor_architecture_sha256=_module_architecture_sha256(predictor),
        readout_architecture_sha256=tuple(
            _module_architecture_sha256(readout) for readout in readouts
        ),
    )
    _validate_canonical_model_stack(
        result,
        family=family,
        head_or_ensemble_id=head_or_ensemble_id,
        readout_aggregation=readout_aggregation,
    )
    return result


def _validate_canonical_model_stack(
    value: _CanonicalModelStack,
    *,
    family: Mapping[str, Any],
    head_or_ensemble_id: str,
    readout_aggregation: str,
) -> None:
    _require_clean_inference_process_state()
    stack = value.stack
    _validate_loaded_encoder(
        stack.encoder,
        expected_checkpoint_sha256=str(family["vjepa_encoder_checkpoint_sha256"]),
    )
    _validate_loaded_module_state(
        stack.predictor,
        str(family["p0_model_state_sha256"]),
        "P0 predictor",
    )
    slots = _loaded_readout_slots(head_or_ensemble_id, readout_aggregation)
    if len(stack.readouts) != len(slots) or len(value.readout_architecture_sha256) != len(slots):
        _fail("core-reconstructed stack has the wrong readout count")
    for slot, readout in zip(slots, stack.readouts, strict=True):
        _validate_loaded_module_state(
            readout,
            str(family["vcost_model_state_sha256_by_slot"][slot]),
            "V-cost readout",
        )
    if (
        _module_architecture_sha256(stack.encoder.module) != value.encoder_architecture_sha256
        or _module_architecture_sha256(stack.predictor) != value.predictor_architecture_sha256
        or tuple(_module_architecture_sha256(readout) for readout in stack.readouts)
        != value.readout_architecture_sha256
    ):
        _fail("core-reconstructed model architecture changed during execution")


def _preload_locked_model_pool(
    runtime: Stage7BRuntimeAdapter,
    model_lock: Mapping[str, Any],
) -> _LoadedModelPool:
    """Load each registered component once; core assembles every evaluated stack."""

    predictors: dict[str, torch.nn.Module] = {}
    readouts: dict[str, dict[str, torch.nn.Module]] = {}
    predictor_architectures: dict[str, str] = {}
    readout_architectures: dict[str, dict[str, str]] = {}
    encoder: LoadedEncoder | None = None
    encoder_architecture: str | None = None
    for family in model_lock["base_families"]:
        family_id = str(family["base_family_id"])
        family_readouts: dict[str, torch.nn.Module] = {}
        family_readout_architectures: dict[str, str] = {}
        for slot in ("s0", "s1", "s2", "s3"):
            stack = runtime.load_model_stack(family_id, slot, "single")
            if not isinstance(stack, LoadedModelStack):
                _fail("runtime adapter returned a malformed loaded model stack")
            if (
                not isinstance(stack.encoder, LoadedEncoder)
                or not isinstance(stack.predictor, torch.nn.Module)
                or not isinstance(stack.readouts, Sequence)
                or isinstance(stack.readouts, (str, bytes))
                or len(stack.readouts) != 1
                or not isinstance(stack.readouts[0], torch.nn.Module)
            ):
                _fail("runtime adapter did not expose the requested actual model components")
            if encoder is None:
                encoder = _canonicalize_loaded_encoder(
                    stack.encoder,
                    expected_checkpoint_sha256=str(family["vjepa_encoder_checkpoint_sha256"]),
                )
                encoder_architecture = _module_architecture_sha256(encoder.module)
            if family_id not in predictors:
                predictor = _canonicalize_loaded_module(
                    stack.predictor,
                    str(family["p0_model_state_sha256"]),
                    "P0 predictor",
                )
                predictors[family_id] = predictor
                predictor_architectures[family_id] = _module_architecture_sha256(predictor)
            readout = _canonicalize_loaded_module(
                stack.readouts[0],
                str(family["vcost_model_state_sha256_by_slot"][slot]),
                "V-cost readout",
            )
            family_readouts[slot] = readout
            family_readout_architectures[slot] = _module_architecture_sha256(readout)
        readouts[family_id] = family_readouts
        readout_architectures[family_id] = family_readout_architectures
    if encoder is None or encoder_architecture is None:
        _fail("runtime adapter did not expose the registered V-JEPA encoder")
    pool = _LoadedModelPool(
        encoder=encoder,
        predictors=predictors,
        readouts=readouts,
        encoder_architecture_sha256=encoder_architecture,
        predictor_architecture_sha256=predictor_architectures,
        readout_architecture_sha256=readout_architectures,
    )
    _validate_loaded_model_pool(pool, model_lock)
    return pool


def load_materialized_model_pool(
    *,
    materialization: Mapping[str, Any],
    bundle_root: str | Path,
    model_roster_lock: Mapping[str, Any],
) -> _LoadedModelPool:
    """Construct the formal pool from data emitted by the isolated adapter child."""

    _require_clean_inference_process_state()
    root = Path(bundle_root).resolve()
    bundle = validate_runtime_materialization(materialization, root)
    lock = validate_model_roster_lock(model_roster_lock)
    try:
        device = torch.device(str(bundle["execution_device"]))
        if device.type == "cuda" and (
            not torch.cuda.is_available()
            or (device.index is not None and device.index >= torch.cuda.device_count())
        ):
            raise InfrastructureError("formal core CUDA device is unavailable")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise InfrastructureError("formal core MPS device is unavailable")
    except InfrastructureError:
        raise
    except (AssertionError, RuntimeError, TypeError, ValueError) as exc:
        raise InfrastructureError("formal core execution device is unavailable") from exc
    encoder_row = bundle["encoder"]
    encoder_state = load_materialized_state(
        {key: encoder_row[key] for key in ("state_file", "state_file_sha256")},
        root,
        label="materialized encoder",
    )
    checkpoint_path = Path(str(encoder_row["checkpoint_path"])).resolve()
    source_root = Path(str(encoder_row["source_root"])).resolve()
    encoder_config = load_stage4_config()["encoder"]
    checkpoint_state = _checkpoint_encoder_state(checkpoint_path, encoder_config)
    if state_dict_sha256(encoder_state) != state_dict_sha256(
        checkpoint_state
    ) or model_state_schema_sha256(encoder_state) != model_state_schema_sha256(checkpoint_state):
        _fail("materialized encoder tensors differ from its bound checkpoint")
    encoder_module = _build_registered_vjepa_module(
        source_root=source_root,
        checkpoint_state=checkpoint_state,
        target_device=device,
    )
    encoder = LoadedEncoder(encoder_module, checkpoint_path, source_root)
    first_family = lock["base_families"][0]
    _validate_loaded_encoder(
        encoder,
        expected_checkpoint_sha256=str(first_family["vjepa_encoder_checkpoint_sha256"]),
    )
    predictors: dict[str, torch.nn.Module] = {}
    readouts: dict[str, dict[str, torch.nn.Module]] = {}
    predictor_architectures: dict[str, str] = {}
    readout_architectures: dict[str, dict[str, str]] = {}
    for family in lock["base_families"]:
        family_id = str(family["base_family_id"])
        predictor_state = load_materialized_state(
            bundle["predictors"][family_id],
            root,
            label=f"materialized predictor {family_id}",
        )
        predictor = _build_registered_component("P0 predictor")
        try:
            predictor.load_state_dict(predictor_state, strict=True)
            predictor.to(device)
        except torch.cuda.OutOfMemoryError as exc:
            raise InfrastructureError("formal P0 predictor does not fit its device") from exc
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ContractError(
                "materialized P0 state does not fit the registered factory"
            ) from exc
        _freeze_module(predictor, label="core materialized P0 predictor")
        _validate_loaded_module_state(
            predictor,
            str(family["p0_model_state_sha256"]),
            "P0 predictor",
        )
        predictors[family_id] = predictor
        predictor_architectures[family_id] = _module_architecture_sha256(predictor)
        family_readouts: dict[str, torch.nn.Module] = {}
        family_architectures: dict[str, str] = {}
        for slot in ("s0", "s1", "s2", "s3"):
            readout_state = load_materialized_state(
                bundle["readouts"][family_id][slot],
                root,
                label=f"materialized readout {family_id}.{slot}",
            )
            readout = _build_registered_component("V-cost readout")
            try:
                readout.load_state_dict(readout_state, strict=True)
                readout.to(device)
            except torch.cuda.OutOfMemoryError as exc:
                raise InfrastructureError("formal V-cost readout does not fit its device") from exc
            except (RuntimeError, TypeError, ValueError) as exc:
                raise ContractError(
                    "materialized V-cost state does not fit the registered factory"
                ) from exc
            _freeze_module(readout, label="core materialized V-cost readout")
            _validate_loaded_module_state(
                readout,
                str(family["vcost_model_state_sha256_by_slot"][slot]),
                "V-cost readout",
            )
            family_readouts[slot] = readout
            family_architectures[slot] = _module_architecture_sha256(readout)
        readouts[family_id] = family_readouts
        readout_architectures[family_id] = family_architectures
    pool = _LoadedModelPool(
        encoder=encoder,
        predictors=predictors,
        readouts=readouts,
        encoder_architecture_sha256=_module_architecture_sha256(encoder.module),
        predictor_architecture_sha256=predictor_architectures,
        readout_architecture_sha256=readout_architectures,
    )
    _validate_loaded_model_pool(pool, lock)
    return pool


def _stack_from_pool(
    pool: _LoadedModelPool,
    *,
    base_family_id: str,
    head_or_ensemble_id: str,
    readout_aggregation: str,
) -> LoadedModelStack:
    slots = _loaded_readout_slots(head_or_ensemble_id, readout_aggregation)
    try:
        predictor = pool.predictors[base_family_id]
        family_readouts = pool.readouts[base_family_id]
        selected = tuple(family_readouts[slot] for slot in slots)
    except KeyError as exc:
        raise ContractError("preloaded model pool lacks a registered component") from exc
    return LoadedModelStack(encoder=pool.encoder, predictor=predictor, readouts=selected)


def _validate_loaded_model_pool(
    pool: _LoadedModelPool,
    model_lock: Mapping[str, Any],
) -> None:
    """Recompute all identities; called before and after the complete audit."""

    _require_clean_inference_process_state()
    locked = validate_model_roster_lock(model_lock)
    families = {str(row["base_family_id"]): row for row in locked["base_families"]}
    if set(families) != {"c0", "c1", "c2"}:
        _fail("model roster lock lacks the exact three base families")
    first_family = families["c0"]
    _validate_loaded_encoder(
        pool.encoder,
        expected_checkpoint_sha256=str(first_family["vjepa_encoder_checkpoint_sha256"]),
    )
    if (
        set(pool.predictors) != set(families)
        or set(pool.readouts) != set(families)
        or set(pool.predictor_architecture_sha256) != set(families)
        or set(pool.readout_architecture_sha256) != set(families)
    ):
        _fail("preloaded model pool differs from the exact family roster")
    for family_id in ("c0", "c1", "c2"):
        family = families[family_id]
        if (
            family["vjepa_encoder_checkpoint_sha256"]
            != first_family["vjepa_encoder_checkpoint_sha256"]
        ):
            _fail("base families do not share the one registered V-JEPA encoder")
        _validate_loaded_module_state(
            pool.predictors[family_id],
            str(family["p0_model_state_sha256"]),
            "P0 predictor",
        )
        family_readouts = pool.readouts[family_id]
        family_architectures = pool.readout_architecture_sha256[family_id]
        if set(family_readouts) != {"s0", "s1", "s2", "s3"} or set(family_architectures) != {
            "s0",
            "s1",
            "s2",
            "s3",
        }:
            _fail("preloaded model pool differs from the exact readout-slot roster")
        for slot in ("s0", "s1", "s2", "s3"):
            _validate_loaded_module_state(
                family_readouts[slot],
                str(family["vcost_model_state_sha256_by_slot"][slot]),
                "V-cost readout",
            )
    if (
        _module_architecture_sha256(pool.encoder.module) != pool.encoder_architecture_sha256
        or any(
            _module_architecture_sha256(pool.predictors[family_id])
            != pool.predictor_architecture_sha256[family_id]
            for family_id in families
        )
        or any(
            _module_architecture_sha256(pool.readouts[family_id][slot])
            != pool.readout_architecture_sha256[family_id][slot]
            for family_id in families
            for slot in ("s0", "s1", "s2", "s3")
        )
    ):
        _fail("core-reconstructed model architecture changed during execution")


def _encode_loaded_vjepa(value: LoadedEncoder, rgb: bytes) -> torch.Tensor:
    """Run the frozen registered preprocessing and actual verified module in core."""

    if not isinstance(rgb, bytes):
        _fail("core V-JEPA input must be raw RGB bytes")
    encoder_config = load_stage4_config()["encoder"]
    preprocess = encoder_config["preprocess"]
    resolution = int(load_environment_config()["render"]["resolution"])
    if len(rgb) != resolution * resolution * 3:
        _fail("core V-JEPA input has the wrong raw RGB byte count")
    if preprocess["resize_interpolation"] != "bilinear":
        _fail("registered V-JEPA resize interpolation is unsupported")
    image = Image.frombytes("RGB", (resolution, resolution), rgb)
    transform = transforms.Compose(
        [
            transforms.Resize(
                int(preprocess["resize_short_side"]),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.CenterCrop(tuple(preprocess["center_crop"])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=tuple(preprocess["normalize_mean"]),
                std=tuple(preprocess["normalize_std"]),
            ),
        ]
    )
    parameters = tuple(value.module.parameters())
    if not parameters:
        _fail("loaded V-JEPA module has no parameters")
    inputs = transform(image.convert(str(preprocess["convert_mode"]))).unsqueeze(0).unsqueeze(2)
    try:
        with (
            torch.inference_mode(),
            torch.autocast(device_type=parameters[0].device.type, enabled=False),
        ):
            latent = value.module(inputs.to(parameters[0].device))
    except torch.cuda.OutOfMemoryError as exc:
        raise InfrastructureError("Stage 7B V-JEPA encoder exhausted accelerator memory") from exc
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise InfrastructureError("Stage 7B V-JEPA encoder execution failed") from exc
    if (
        not isinstance(latent, torch.Tensor)
        or tuple(latent.shape) != (1, 576, 768)
        or not torch.is_floating_point(latent)
        or not bool(torch.isfinite(latent).all())
    ):
        raise EncoderOutputError("actual V-JEPA module output is malformed or non-finite")
    spatial = latent.float().reshape(1, 24, 24, 768).permute(0, 3, 1, 2)
    pooled = functional.adaptive_avg_pool2d(spatial, (7, 7))
    result = pooled.permute(0, 2, 3, 1).reshape(1, 49, 768)
    if not bool(torch.isfinite(result).all()):
        raise EncoderOutputError("actual V-JEPA pooled output is non-finite")
    return result


def _finite(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        _fail(f"{label} must be finite")
    return result


def _positive_float(value: Any, *, label: str) -> float:
    result = _finite(value, label=label)
    if result <= 0:
        _fail(f"{label} must be positive")
    return result


def _nonnegative_int(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return value


@lru_cache(maxsize=1)
def _environment_config() -> dict[str, Any]:
    return load_environment_config()


@lru_cache(maxsize=256)
def _world_spec_from_rows(rows: tuple[str, ...]) -> WorldSpec:
    return WorldSpec.from_grid(list(rows))


def _core_world_spec(root: Mapping[str, Any], level_id: str) -> WorldSpec:
    """Construct the exact formal world only from the bound private manifest rows."""

    require_exact_fields(root, ROOT_FIELDS, label="bound confirmation root record")
    if level_id not in {"L2", "L3"}:
        _fail("core replay level must be L2 or L3")
    rows = root.get(f"{level_id.lower()}_materialized_rows")
    if not isinstance(rows, list) or not rows or any(not isinstance(row, str) for row in rows):
        _fail("bound confirmation root lacks exact materialized rows")
    try:
        return _world_spec_from_rows(tuple(rows))
    except (TypeError, ValueError) as exc:
        raise ContractError("bound materialized board cannot construct the core world") from exc


def _core_rule(mapping: str) -> Rule:
    try:
        return Rule(SwitchMapping(mapping))
    except ValueError as exc:
        raise ContractError("trace physical mapping is invalid") from exc


def _core_rgb(spec: WorldSpec, state: WorldState) -> tuple[bytes, str]:
    try:
        rgb = render_rgb(spec, state, _environment_config()["render"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError("core renderer could not materialize the exact RGB frame") from exc
    if not isinstance(rgb, bytes) or not rgb:
        _fail("core renderer returned a malformed RGB frame")
    return rgb, hashlib.sha256(rgb).hexdigest()


@lru_cache(maxsize=512)
def _core_shortest_length(spec: WorldSpec, rule: Rule) -> int:
    plan = shortest_plan(spec, rule)
    if plan is None or len(plan) <= 0:
        _fail("manifest materialized level is not solvable under its physical mapping")
    return len(plan)


def _validate_action_order() -> None:
    environment_actions = _environment_config()["task"]["actions"]
    if [action.value for action in ACTIONS] != environment_actions or len(ACTIONS) != 5:
        _fail("core environment action order differs from the registered five actions")


def _validate_same_root_initial_rgb(
    traces: Sequence[Mapping[str, Any]], roots_by_id: Mapping[str, Mapping[str, Any]]
) -> None:
    """Bind every paired condition to the same core-rendered initial frame per root/level."""

    expected: dict[tuple[str, str], str] = {}
    for root_id, root in roots_by_id.items():
        for level_id in ("L2", "L3"):
            spec = _core_world_spec(root, level_id)
            _rgb, digest = _core_rgb(spec, initial_state(spec))
            expected[(root_id, level_id)] = digest
    observed: dict[tuple[str, str], set[str]] = {key: set() for key in expected}
    for trace in traces:
        root_id = trace.get("root_id")
        levels = trace.get("levels")
        if root_id not in roots_by_id or not isinstance(levels, list) or len(levels) != 2:
            _fail("raw trace cannot be paired to its bound root and two levels")
        if any(not isinstance(level, Mapping) for level in levels) or [
            level.get("level_id") for level in levels
        ] != ["L2", "L3"]:
            _fail("raw trace initial-state pairing requires exactly L2 then L3")
        for level in levels:
            level_id = str(level["level_id"])
            digest = level.get("initial_rgb_sha256")
            require_sha256(digest, label="paired initial RGB")
            key = (str(root_id), level_id)
            if digest != expected[key]:
                _fail("a same-root condition did not start from the exact manifest RGB")
            observed[key].add(str(digest))
    if set(observed) != set(expected) or any(len(values) != 1 for values in observed.values()):
        _fail("same-root conditions do not share one exact initial RGB per level")


def _best_sequences_from_nodes(
    node_means: Mapping[str, Any], horizon: str
) -> tuple[list[float], list[list[int]]]:
    scores: list[float] = []
    sequences: list[list[int]] = []
    for a1 in range(5):
        candidates: list[tuple[float, int, int, int, list[int]]] = [
            (1.0 + _finite(node_means[str(a1)], label="H1 node cost"), a1, 1, -1, [a1])
        ]
        if horizon == "depth_le_2":
            for a2 in range(5):
                candidates.append(
                    (
                        2.0 + _finite(node_means[f"{a1},{a2}"], label="depth-2 node cost"),
                        a1,
                        2,
                        a2,
                        [a1, a2],
                    )
                )
        best = min(candidates, key=lambda item: item[:4])
        scores.append(best[0])
        sequences.append(best[4])
    return scores, sequences


def validate_planner_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    require_exact_fields(value, DECISION_FIELDS, label="planner decision receipt")
    if value.get("schema") != DECISION_SCHEMA or value.get("protocol_id") != PROTOCOL_ID:
        _fail("wrong planner receipt schema or protocol")
    require_sha256(value.get("model_stack_sha256"), label="planner model stack")
    require_sha256(value.get("encoder_checkpoint_sha256"), label="planner encoder checkpoint")
    require_sha256(value.get("current_real_rgb_sha256"), label="current real RGB")
    if value.get("inference_eval_mode") is not True:
        _fail("planner modules were not in frozen eval mode")
    if value.get("base_family_id") not in {"c0", "c1", "c2"}:
        _fail("planner base family is invalid")
    horizon = value.get("planning_horizon")
    aggregation = value.get("readout_aggregation")
    expected_heads = 1 if aggregation == "single" else 4 if aggregation == "mean4" else None
    head_id = value.get("head_or_ensemble_id")
    if horizon not in {"h1", "depth_le_2"} or expected_heads is None:
        _fail("planner factor labels are invalid")
    if (aggregation == "single" and head_id not in {"s0", "s1", "s2", "s3"}) or (
        aggregation == "mean4" and head_id != "mean4"
    ):
        _fail("planner head identity differs from aggregation")
    _positive_float(value.get("predictor_residual_scale"), label="predictor residual scale")
    if value.get("readout_head_count") != expected_heads:
        _fail("planner receipt head count differs from aggregation factor")
    if value.get("typed_rule") not in {0, 1} or isinstance(value.get("typed_rule"), bool):
        _fail("planner typed rule is invalid")
    failure = value.get("model_output_failure")
    fallback = value.get("fallback_action_used")
    failure_stage = value.get("model_output_failure_stage")
    if not isinstance(failure, bool) or not isinstance(fallback, bool):
        _fail("planner failure flags must be booleans")
    if failure:
        if (
            not fallback
            or value.get("selected_action") != 0
            or value.get("native_selected_action") != 0
            or value.get("selected_sequence") != [0]
            or value.get("ranked_actions") != [0, 1, 2, 3, 4]
            or value.get("first_action_scores") != [0.0] * 5
            or value.get("best_sequence_by_first_action") != [[a] for a in range(5)]
            or value.get("guard") is not None
            or any(
                value.get(key) != {}
                for key in ("node_latent_sha256", "node_member_costs", "node_aggregate_costs")
            )
            or any(
                value.get(key) != 0
                for key in (
                    "predictor_node_count",
                    "predictor_batch_call_count",
                    "readout_node_count",
                    "readout_call_count",
                )
            )
        ):
            _fail("model-output failure did not use the complete fixed action-zero fallback")
        if failure_stage == "encoder":
            if (
                value.get("current_real_latent_sha256") is not None
                or value.get("failure_reason") != "ENCODER_OUTPUT_MALFORMED_OR_NONFINITE"
            ):
                _fail("encoder-output fallback receipt is malformed")
        elif failure_stage == "predictor_or_readout":
            require_sha256(value.get("current_real_latent_sha256"), label="current real latent")
            if value.get("failure_reason") != "MODEL_OUTPUT_MALFORMED_OR_NONFINITE":
                _fail("predictor/readout-output fallback receipt is malformed")
        else:
            _fail("model-output failure stage is invalid")
        return dict(value)
    if fallback or failure_stage is not None or value.get("failure_reason") is not None:
        _fail("successful planner receipt carries failure metadata")
    require_sha256(value.get("current_real_latent_sha256"), label="current real latent")
    expected_nodes = 5 if horizon == "h1" else 30
    expected_calls = 1 if horizon == "h1" else 2
    node_keys = {str(a1) for a1 in range(5)}
    if horizon == "depth_le_2":
        node_keys |= {f"{a1},{a2}" for a1 in range(5) for a2 in range(5)}
    latent_digests = value.get("node_latent_sha256")
    member_costs = value.get("node_member_costs")
    node_means = value.get("node_aggregate_costs")
    if not all(
        isinstance(item, Mapping) and set(item) == node_keys
        for item in (latent_digests, member_costs, node_means)
    ):
        _fail("planner node roster is incomplete or contains extras")
    for key in sorted(node_keys):
        require_sha256(latent_digests[key], label=f"predicted node {key}")
        members = member_costs[key]
        if not isinstance(members, list) or len(members) != expected_heads:
            _fail("node member cost count differs from aggregation factor")
        numeric = [_finite(item, label=f"node {key} member cost") for item in members]
        observed_mean = _finite(node_means[key], label=f"node {key} aggregate cost")
        if not math.isclose(observed_mean, sum(numeric) / len(numeric), rel_tol=0, abs_tol=1e-12):
            _fail("node aggregate is not the arithmetic mean before depth minimization")
    expected_scores, expected_sequences = _best_sequences_from_nodes(node_means, horizon)
    observed_scores = value.get("first_action_scores")
    if not isinstance(observed_scores, list) or len(observed_scores) != 5:
        _fail("first-action score vector is malformed")
    if any(
        not math.isclose(
            _finite(observed_scores[index], label="first-action score"),
            expected_scores[index],
            rel_tol=0,
            abs_tol=1e-12,
        )
        for index in range(5)
    ):
        _fail("first-action scores do not replay from node-level costs")
    if value.get("best_sequence_by_first_action") != expected_sequences:
        _fail("best sequences do not obey the frozen depth/tie rule")
    ranked = sorted(range(5), key=lambda action: (expected_scores[action], action))
    if value.get("ranked_actions") != ranked or value.get("native_selected_action") != ranked[0]:
        _fail("native first-action ranking does not replay")
    selected = value.get("selected_action")
    if not isinstance(selected, int) or isinstance(selected, bool) or not 0 <= selected < 5:
        _fail("selected action is invalid")
    guard = value.get("guard")
    if not isinstance(guard, Mapping):
        _fail("successful formal decision requires a real-history guard receipt")
    expected_guard_fields = {
        "selected_action",
        "ranked_actions",
        "masked_actions",
        "self_loop_masked_actions",
        "cycle_masked_actions",
        "relaxation",
        "all_actions_were_masked",
    }
    require_exact_fields(guard, expected_guard_fields, label="guard receipt")
    if guard.get("ranked_actions") != ranked or guard.get("selected_action") != selected:
        _fail("guard receipt differs from the planner ranking/selection")
    for key in ("masked_actions", "self_loop_masked_actions", "cycle_masked_actions"):
        actions = guard.get(key)
        if (
            not isinstance(actions, list)
            or len(set(actions)) != len(actions)
            or any(not isinstance(a, int) or isinstance(a, bool) or not 0 <= a < 5 for a in actions)
        ):
            _fail("guard masked-action list is malformed")
    if not isinstance(guard.get("relaxation"), str) or not isinstance(
        guard.get("all_actions_were_masked"), bool
    ):
        _fail("guard relaxation metadata is malformed")
    if value.get("selected_sequence") != expected_sequences[selected]:
        _fail("selected sequence does not begin with the executed first action")
    expected_counts = {
        "predictor_node_count": expected_nodes,
        "predictor_batch_call_count": expected_calls,
        "readout_node_count": expected_nodes * expected_heads,
        "readout_call_count": expected_calls * expected_heads,
    }
    if any(value.get(key) != count for key, count in expected_counts.items()):
        _fail("planner compute receipt differs from the registered enumeration")
    return dict(value)


def _expected_typed_rule(mapping: str, condition: str) -> int:
    if mapping not in {"same_color", "cross_color"}:
        _fail("trace mapping is invalid")
    true_rule = 0 if mapping == "same_color" else 1
    if condition == "true":
        return true_rule
    if condition == "deterministic_complement":
        return 1 - true_rule
    _fail("trace typed-rule condition is invalid")


def _family_binding(model_lock: Mapping[str, Any], base_family_id: str) -> Mapping[str, Any]:
    for row in model_lock["base_families"]:
        if row["base_family_id"] == base_family_id:
            return row
    _fail("model lock lacks the trace base family")


def _validate_trace_identity(
    trace: Mapping[str, Any],
    *,
    expected_row: Mapping[str, Any],
    model_lock: Mapping[str, Any],
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    require_exact_fields(trace, TRACE_FIELDS, label="raw episode trace")
    if trace.get("schema") != TRACE_SCHEMA or trace.get("protocol_id") != PROTOCOL_ID:
        _fail("raw episode trace metadata is invalid")
    if any(trace.get(field) != expected_row.get(field) for field in TRACE_ROW_FIELDS):
        _fail("raw episode trace identity differs from the frozen roster row")
    lock = validate_model_roster_lock(model_lock)
    if trace.get("model_roster_lock_sha256") != lock["model_roster_lock_sha256"]:
        _fail("raw episode trace binds the wrong model roster lock")
    expected_stack = expected_model_stack_sha256(
        lock,
        base_family_id=str(trace["base_family_id"]),
        head_or_ensemble_id=str(trace["head_or_ensemble_id"]),
        readout_aggregation=str(trace["readout_aggregation"]),
    )
    if trace.get("execution_stack_sha256") != expected_stack:
        _fail("raw episode trace does not bind its registered execution stack")
    family = _family_binding(lock, str(trace["base_family_id"]))
    if (
        trace.get("encoder_checkpoint_sha256") != family["vjepa_encoder_checkpoint_sha256"]
        or _positive_float(
            trace.get("predictor_residual_scale"), label="trace predictor residual scale"
        )
        != family["predictor_residual_scale"]
    ):
        _fail("raw episode trace changed the encoder or P0 residual scale")
    return lock, family


def replay_episode_trace(
    trace: Mapping[str, Any],
    *,
    expected_row: Mapping[str, Any],
    expected_root: Mapping[str, Any],
    model_roster_lock: Mapping[str, Any],
    runtime: Stage7BRuntimeAdapter,
    _preloaded_stack: LoadedModelStack | None = None,
) -> dict[str, Any]:
    """Rerun locked modules and core physics from the exact bound manifest boards."""

    _lock, family = _validate_trace_identity(
        trace, expected_row=expected_row, model_lock=model_roster_lock
    )
    require_exact_fields(expected_root, ROOT_FIELDS, label="bound confirmation root record")
    if expected_root.get("root_id") != trace.get("root_id"):
        _fail("raw episode trace binds a different confirmation root record")
    _validate_action_order()
    stack = _preloaded_stack
    canonical_binding: _CanonicalModelStack | None = None
    if stack is None:
        loaded_stack = runtime.load_model_stack(
            str(trace["base_family_id"]),
            str(trace["head_or_ensemble_id"]),
            str(trace["readout_aggregation"]),
        )
        canonical_binding = _validate_loaded_model_stack(
            loaded_stack,
            family=family,
            head_or_ensemble_id=str(trace["head_or_ensemble_id"]),
            readout_aggregation=str(trace["readout_aggregation"]),
        )
        stack = canonical_binding.stack
    expected_stack_sha256 = str(trace["execution_stack_sha256"])
    expected_encoder_sha256 = str(family["vjepa_encoder_checkpoint_sha256"])
    residual_scale = _positive_float(
        family["predictor_residual_scale"], label="locked predictor residual scale"
    )
    expected_rule = _expected_typed_rule(str(trace["mapping"]), str(trace["typed_rule_condition"]))
    levels = trace.get("levels")
    if not isinstance(levels, list) or len(levels) != 2:
        _fail("raw episode trace must contain exactly L2 then L3")
    if any(not isinstance(row, Mapping) for row in levels) or [
        row.get("level_id") for row in levels
    ] != ["L2", "L3"]:
        _fail("raw episode trace must contain L2 then L3")
    completed_levels = 0
    level_caps: dict[str, bool] = {}
    episode_cost = 0
    totals = {
        "decision_count": 0,
        "model_output_failure_count": 0,
        "fallback_action_count": 0,
        "guard_intervention_count": 0,
        "self_loop_count": 0,
        "short_cycle_count": 0,
        "predictor_node_count": 0,
        "predictor_batch_call_count": 0,
        "readout_node_count": 0,
        "readout_call_count": 0,
    }
    for level in levels:
        require_exact_fields(level, LEVEL_FIELDS, label="raw level trace")
        level_id = str(level["level_id"])
        spec = _core_world_spec(expected_root, level_id)
        physical_rule = _core_rule(str(trace["mapping"]))
        shortest = _core_shortest_length(spec, physical_rule)
        cap = 3 * shortest
        current_state = initial_state(spec)
        current_rgb_bytes, current_rgb = _core_rgb(spec, current_state)
        if current_rgb != level["initial_rgb_sha256"]:
            _fail("trace initial RGB differs from the exact manifest world")
        decisions = level["decisions"]
        if not isinstance(decisions, list) or len(decisions) > cap:
            _fail("level trace exceeds its registered action cap")
        guard = RealHistoryGuard()
        recent_states = [current_rgb]
        terminal = False
        for decision in decisions:
            if not isinstance(decision, Mapping):
                _fail("raw decision must be an object")
            require_exact_fields(decision, RAW_DECISION_FIELDS, label="raw decision")
            if terminal:
                _fail("trace contains actions after exact termination")
            if decision["before_rgb_sha256"] != current_rgb:
                _fail("trace before-RGB is not the current exact observation")
            try:
                latent = _encode_loaded_vjepa(stack.encoder, current_rgb_bytes)
            except EncoderOutputError:
                latent = None
                reconstructed = encoder_output_failure_result(
                    planning_horizon=str(trace["planning_horizon"]),  # type: ignore[arg-type]
                    readout_aggregation=str(trace["readout_aggregation"]),  # type: ignore[arg-type]
                    readout_head_count=len(stack.readouts),
                    typed_rule=expected_rule,
                    current_rgb_sha256=current_rgb,
                    model_stack_sha256=expected_stack_sha256,
                    encoder_checkpoint_sha256=expected_encoder_sha256,
                    base_family_id=str(trace["base_family_id"]),
                    head_or_ensemble_id=str(trace["head_or_ensemble_id"]),
                    predictor_residual_scale=residual_scale,
                )
            else:
                reconstructed = plan_action(
                    predictor=stack.predictor,
                    readouts=stack.readouts,
                    current_vjepa_latent=latent,
                    typed_rule=expected_rule,
                    residual_scale=residual_scale,
                    model_stack_sha256=expected_stack_sha256,
                    encoder_checkpoint_sha256=expected_encoder_sha256,
                    base_family_id=str(trace["base_family_id"]),
                    head_or_ensemble_id=str(trace["head_or_ensemble_id"]),
                    planning_horizon=str(trace["planning_horizon"]),  # type: ignore[arg-type]
                    readout_aggregation=str(trace["readout_aggregation"]),  # type: ignore[arg-type]
                    guard=guard,
                    level_id=level_id,
                    current_rgb_sha256=current_rgb,
                )
            receipt = validate_planner_receipt(decision["planner_receipt"])
            if receipt != reconstructed.receipt:
                _fail("planner receipt does not rerun exactly from locked modules and current RGB")
            if latent is not None and receipt["current_real_latent_sha256"] != tensor_sha256(
                latent
            ):
                _fail("planner receipt did not bind the freshly re-encoded real observation")
            action = decision["executed_action"]
            if (
                not isinstance(action, int)
                or isinstance(action, bool)
                or action != reconstructed.selected_action
            ):
                _fail("executed action differs from the rerun planner first action")
            next_state = step(spec, current_state, ACTIONS[action], physical_rule)
            exact_terminal = next_state.terminated
            next_rgb_bytes, after_rgb = _core_rgb(spec, next_state)
            if not isinstance(decision["terminated"], bool):
                _fail("trace termination flag must be boolean")
            if (
                after_rgb != decision["after_rgb_sha256"]
                or exact_terminal != decision["terminated"]
            ):
                _fail("raw action transition differs from the exact manifest world")
            self_loop = after_rgb == current_rgb
            short_cycle = not self_loop and after_rgb in set(recent_states[-2:])
            guard.record(
                RealTransition(
                    level_id=level_id,
                    before_rgb_sha256=current_rgb,
                    action_index=action,
                    after_rgb_sha256=after_rgb,
                )
            )
            recent_states.append(after_rgb)
            current_state = next_state
            current_rgb_bytes = next_rgb_bytes
            current_rgb = after_rgb
            terminal = exact_terminal
            totals["decision_count"] += 1
            totals["model_output_failure_count"] += int(receipt["model_output_failure"])
            totals["fallback_action_count"] += int(receipt["fallback_action_used"])
            totals["guard_intervention_count"] += int(
                receipt["guard"] is not None and bool(receipt["guard"]["masked_actions"])
            )
            totals["self_loop_count"] += int(self_loop)
            totals["short_cycle_count"] += int(short_cycle)
            for key in (
                "predictor_node_count",
                "predictor_batch_call_count",
                "readout_node_count",
                "readout_call_count",
            ):
                totals[key] += receipt[key]
        if terminal:
            completed_levels += 1
            level_caps[level_id] = False
            episode_cost += len(decisions)
        else:
            if len(decisions) != cap:
                _fail("non-terminal level trace ended before the registered cap")
            level_caps[level_id] = True
            episode_cost += cap
    wall_time = _finite(trace["wall_time_seconds"], label="wall time")
    if wall_time < 0:
        _fail("wall time must be non-negative")
    result = {
        "schema": EPISODE_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        **{field: trace[field] for field in TRACE_ROW_FIELDS},
        "completed_levels": completed_levels,
        "l2_action_cap_hit": level_caps["L2"],
        "l3_action_cap_hit": level_caps["L3"],
        "episode_penalized_primitive_action_cost": episode_cost,
        "full_two_level_completion": completed_levels == 2,
        **totals,
        "wall_time_seconds": wall_time,
    }
    if canonical_binding is not None:
        _validate_canonical_model_stack(
            canonical_binding,
            family=family,
            head_or_ensemble_id=str(trace["head_or_ensemble_id"]),
            readout_aggregation=str(trace["readout_aggregation"]),
        )
    return result


def _validate_incidents(value: Mapping[str, Any]) -> dict[str, int]:
    require_exact_fields(value, INCIDENT_FIELDS, label="execution incident counts")
    result = {key: _nonnegative_int(value.get(key), label=key) for key in INCIDENT_FIELDS}
    if result["scientific_deviation_count"] or result["unresolved_validity_threat_count"]:
        _fail("formal replay has a scientific deviation or unresolved validity threat")
    return result


def build_execution_audit(
    *,
    raw_traces: Sequence[Mapping[str, Any]],
    first_final_claims: Mapping[str, Any],
    finalization_receipts: Sequence[Mapping[str, Any]],
    claim_ledger_snapshot: Mapping[str, Any],
    roster: Mapping[str, Any],
    root_manifest: Mapping[str, Any],
    exclusion_union: Mapping[str, Any],
    model_roster_lock: Mapping[str, Any],
    upstream_binding: Mapping[str, Any],
    new_training_receipts: Sequence[Mapping[str, Any]],
    stage7_scientific_config: Mapping[str, Any],
    stage7_checkpoint_registry: Mapping[str, Any],
    stage7_scientific_freeze: Mapping[str, Any],
    stage7_formal_score: Mapping[str, Any],
    stage7_result_capsule: Mapping[str, Any],
    stage7_execution_source_receipt: Mapping[str, Any],
    stage7_historical_union: Mapping[str, Any],
    stage7_confirmation_manifest: Mapping[str, Any],
    stage7_selection_lock: Mapping[str, Any],
    runtime: Stage7BRuntimeAdapter | None,
    incidents_and_deviations: Mapping[str, Any],
    _preloaded_pool: _LoadedModelPool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Close all 8448 formal keys by locked-model rerun and exact environment replay."""

    binding = validate_upstream_binding(
        upstream_binding,
        stage7_scientific_config=stage7_scientific_config,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_formal_score=stage7_formal_score,
        stage7_result_capsule=stage7_result_capsule,
        stage7_execution_source_receipt=stage7_execution_source_receipt,
        stage7_confirmation_manifest=stage7_confirmation_manifest,
        stage7_historical_union=stage7_historical_union,
        stage7_selection_lock=stage7_selection_lock,
    )
    lock = validate_model_roster_lock(
        model_roster_lock,
        upstream=binding,
        new_training_receipts=new_training_receipts,
        stage7_scientific_config=stage7_scientific_config,
        stage7_checkpoint_registry=stage7_checkpoint_registry,
        stage7_scientific_freeze=stage7_scientific_freeze,
        stage7_formal_score=stage7_formal_score,
        stage7_result_capsule=stage7_result_capsule,
        stage7_execution_source_receipt=stage7_execution_source_receipt,
        stage7_confirmation_manifest=stage7_confirmation_manifest,
        stage7_historical_union=stage7_historical_union,
        stage7_selection_lock=stage7_selection_lock,
    )
    union = validate_exclusion_union(
        exclusion_union,
        stage7_historical_union=stage7_historical_union,
        stage7_confirmation_manifest=stage7_confirmation_manifest,
        stage7_selection_lock=stage7_selection_lock,
    )
    upstream_digests = binding["stage7_artifact_digests"]
    if (
        union["source_digests"]["stage7_historical_exclusion_union"]
        != upstream_digests["stage7_historical_exclusion_union"]
        or union["source_digests"]["stage7_confirmation_root_manifest"]
        != upstream_digests["stage7_confirmation_root_manifest"]
        or canonical_sha256(stage7_selection_lock) != upstream_digests["stage7_selection_lock"]
    ):
        _fail("exclusion sources do not cross-bind the frozen Stage 7 upstream artifacts")
    roots = validate_root_manifest(
        root_manifest,
        exclusion_union=union,
        model_roster_lock=lock,
    )
    frozen_roster = validate_confirmation_roster(
        roster,
        root_manifest=roots,
        model_roster_lock=lock,
    )
    incidents = _validate_incidents(incidents_and_deviations)
    finalization_chain = validate_finalization_chain(
        first_final_claims=first_final_claims,
        roster=frozen_roster,
        finalization_receipts=finalization_receipts,
        raw_traces=raw_traces,
    )
    frozen_ledger_snapshot = validate_claim_ledger_snapshot(
        claim_ledger_snapshot,
        first_final_claims=first_final_claims,
        roster=frozen_roster,
        finalization_receipts=finalization_receipts,
        raw_traces=raw_traces,
    )
    expected = {row["row_id"]: row for row in frozen_roster["rows"]}
    ordered_traces = list(finalization_chain.ordered_traces)
    roots_by_id = {str(root["root_id"]): root for root in roots["roots"]}
    if len(roots_by_id) != 128:
        _fail("validated root manifest did not yield 128 unique core worlds")
    _validate_same_root_initial_rgb(ordered_traces, roots_by_id)
    if _preloaded_pool is None:
        if runtime is None:
            _fail("formal replay requires a core-preloaded model pool")
        pool = _preload_locked_model_pool(runtime, lock)
    else:
        pool = _preloaded_pool
        _validate_loaded_model_pool(pool, lock)
    episodes = []
    for trace in ordered_traces:
        expected_row = expected[str(trace["row_id"])]
        stack = _stack_from_pool(
            pool,
            base_family_id=str(expected_row["base_family_id"]),
            head_or_ensemble_id=str(expected_row["head_or_ensemble_id"]),
            readout_aggregation=str(expected_row["readout_aggregation"]),
        )
        episodes.append(
            replay_episode_trace(
                trace,
                expected_row=expected_row,
                expected_root=roots_by_id[str(trace["root_id"])],
                model_roster_lock=lock,
                runtime=runtime,
                _preloaded_stack=stack,
            )
        )
    _validate_loaded_model_pool(pool, lock)
    checks = {key: True for key in sorted(DERIVED_CHECKS)}
    result = {
        "schema": AUDIT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "scientific_config_sha256": scientific_config_sha256(),
        "scientific_freeze_sha256": upstream_digests["stage7_scientific_freeze"],
        "source_revision": lock["source_revision"],
        "core_source_manifest_sha256": lock["core_source_manifest_sha256"],
        "model_roster_lock_sha256": lock["model_roster_lock_sha256"],
        "exclusion_union_sha256": canonical_sha256(union),
        "confirmation_root_manifest_sha256": canonical_sha256(roots),
        "confirmation_roster_sha256": frozen_roster["confirmation_roster_sha256"],
        "first_final_claim_set_sha256": (finalization_chain.first_final_claim_set_sha256),
        "finalization_receipt_set_sha256": (finalization_chain.finalization_receipt_set_sha256),
        "claim_ledger_snapshot_sha256": frozen_ledger_snapshot["ledger_snapshot_sha256"],
        "raw_trace_set_sha256": finalization_chain.raw_trace_set_sha256,
        "replayed_episode_set_sha256": canonical_sha256(episodes),
        "episode_rows_expected_observed": [8_448, len(episodes)],
        "derived_checks": checks,
        "incidents_and_deviations": incidents,
    }
    result["execution_audit_sha256"] = canonical_sha256(result)
    return episodes, result


def validate_execution_audit(
    value: Mapping[str, Any],
    *,
    roster: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    require_exact_fields(value, AUDIT_FIELDS, label="execution audit")
    digest = value.get("execution_audit_sha256")
    require_sha256(digest, label="execution audit")
    unsigned = dict(value)
    unsigned.pop("execution_audit_sha256", None)
    if canonical_sha256(unsigned) != digest:
        _fail("execution audit digest does not match its content")
    if (
        value.get("schema") != AUDIT_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("model_roster_lock_sha256") != roster["model_roster_lock_sha256"]
        or value.get("confirmation_root_manifest_sha256") != roster["root_manifest_sha256"]
        or value.get("confirmation_roster_sha256") != roster["confirmation_roster_sha256"]
        or value.get("replayed_episode_set_sha256") != canonical_sha256(list(episodes))
        or value.get("episode_rows_expected_observed") != [8_448, 8_448]
    ):
        _fail("execution audit identity or denominator is invalid")
    require_sha256(value.get("scientific_freeze_sha256"), label="execution audit scientific freeze")
    _source_revision(value.get("source_revision"))
    for key in (
        "model_roster_lock_sha256",
        "core_source_manifest_sha256",
        "exclusion_union_sha256",
        "confirmation_root_manifest_sha256",
        "confirmation_roster_sha256",
        "first_final_claim_set_sha256",
        "finalization_receipt_set_sha256",
        "claim_ledger_snapshot_sha256",
        "raw_trace_set_sha256",
        "replayed_episode_set_sha256",
    ):
        require_sha256(value.get(key), label=f"execution audit {key}")
    checks = value.get("derived_checks")
    if not isinstance(checks, Mapping):
        _fail("execution audit derived checks are missing")
    require_exact_fields(checks, DERIVED_CHECKS, label="execution audit derived checks")
    if any(checks.get(key) is not True for key in DERIVED_CHECKS):
        _fail("execution audit reports an exact-rerun validity failure")
    incidents = value.get("incidents_and_deviations")
    if not isinstance(incidents, Mapping):
        _fail("execution audit incident counts are missing")
    _validate_incidents(incidents)
    return dict(value)


__all__ = [
    "AUDIT_FIELDS",
    "AUDIT_SCHEMA",
    "DECISION_SCHEMA",
    "EPISODE_SCHEMA",
    "INCIDENT_FIELDS",
    "LoadedEncoder",
    "LoadedModelStack",
    "Stage7BRuntimeAdapter",
    "TRACE_SCHEMA",
    "build_execution_audit",
    "replay_episode_trace",
    "validate_execution_audit",
    "validate_planner_receipt",
]
