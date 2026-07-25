"""Audited single-process reference adapter for all twelve protocol stages.

This module deliberately keeps the scientific route in the repository.  A
server operator may choose paths, a compatible CUDA/PyTorch environment, and
an outer scheduler, but may not replace the gates, scorer, checkpoint
selection, or decision rule.

The default runtime executes one seed on one GPU.  Tests can inject a
``RuntimeHooks`` implementation to exercise the route without importing Torch
or loading Qwen.  Runtime hooks expose only environment/model kernels; all
dataset selection, denominators, scoring, and decisions stay below.
"""

from __future__ import annotations

import gc
import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .artifacts import (
    RunArtifacts,
    StageReceipt,
    atomic_write_json,
    read_json,
    read_jsonl,
    sha256_file,
    write_jsonl,
)
from .audits import audit_prepared_tree
from .contracts import Action, Color, Position, RuleConfig, WorldSpec, WorldState
from .dataset import materialize_final_condition, prepare_dataset
from .evaluation import (
    build_rgb_messages,
    evaluate_oracle_manifest,
    evaluate_perception_manifest,
    evaluate_public_manifest,
    evaluate_rule_use_subset,
)
from .gate_validation import write_gate_attestation
from .model_backend import (
    BackendError,
    HuggingFaceQwenBackend,
    LoadedModel,
    ModelBackend,
    GenerationRequest,
    assert_clean_base_model,
    cuda_probe,
    dependency_probe,
    load_huggingface_model,
    probe_processor_multimodal_contract,
    selected_adapter_path,
    validate_model_asset_manifest,
    validate_processor_interface_lock,
    validate_selected_checkpoints_manifest,
    write_lora_target_lock,
    write_model_asset_manifest,
    write_processor_interface_lock,
    write_selected_checkpoints_manifest,
)
from .orchestrator import (
    OrchestrationError,
    StageBlocked,
    StageContext,
    StageHandler,
    StageOutcome,
    assert_handler_coverage,
    create_release_lock,
    split_formal_order,
    validate_prepared_artifact_inventory,
)
from .probes import PrivateProbe, probe_score
from .protocol import sha256_file as protocol_sha256_file
from .protocol import validate_protocol, validate_server_config
from .reporting import write_results_report
from .scoring import (
    PairedBootstrap,
    RuleScore,
    classify_results,
    paired_group_bootstrap,
    paired_group_bootstrap_mean_candidate,
    score_rule_predictions,
    score_rule_use_predictions,
)
from .training import (
    SFTExample,
    TrainingResult,
    ValidationSnapshot,
    inject_locked_lora,
    load_sft_examples,
    mean_completion_loss,
    run_lora_training,
    validate_training_result_against_protocol,
    verify_tiny_overfit,
)


STAGES = (
    "STATIC_CHECKS",
    "SERVER_PREFLIGHT",
    "MODEL_COMPATIBILITY",
    "PREPARE_DATA",
    "G0_G2",
    "G3_G4",
    "FREEZE_RELEASE",
    "STAGE_A_FROZEN",
    "G5",
    "STAGE_B_LORA",
    "FINAL_EVALUATION",
    "REPORT",
)

# This is a human- and test-readable typed artifact contract.  A handler may
# add diagnostic files inside its attempt directory, but these named products
# are always present on successful completion.
STAGE_ARTIFACT_CONTRACTS: Mapping[str, tuple[str, ...]] = {
    "STATIC_CHECKS": ("static_checks",),
    "SERVER_PREFLIGHT": ("server_preflight", "environment_lock"),
    "MODEL_COMPATIBILITY": ("model_locks",),
    "PREPARE_DATA": ("prepare_data",),
    "G0_G2": ("g0_g2_audit",),
    "G3_G4": ("g0_g4_attestation",),
    "FREEZE_RELEASE": ("release_lock",),
    "STAGE_A_FROZEN": ("stage_a_artifacts",),
    "G5": ("g5_artifacts",),
    "STAGE_B_LORA": ("stage_b_artifacts",),
    "FINAL_EVALUATION": ("final_artifacts",),
    "REPORT": ("report_artifacts",),
}


class RuntimeHooks(Protocol):
    """Environment kernels that a deterministic fake may replace in tests."""

    def static_checks(self, *, project_root: Path) -> Mapping[str, Any]: ...

    def preflight(
        self, *, protocol: Mapping[str, Any], server: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    def capture_environment(
        self, *, protocol: Mapping[str, Any], server: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    def build_model_locks(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
        output_dir: Path,
    ) -> Mapping[str, Any]: ...

    def load_backend(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
        adapter_path: Path | None,
    ) -> ModelBackend: ...

    def validate_backend(
        self,
        *,
        backend: ModelBackend,
        protocol: Mapping[str, Any],
        processor_lock_path: Path,
        visual_probe_path: Path,
        adapter_path: Path | None,
    ) -> Mapping[str, Any]: ...

    def validate_model_assets(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
        manifest_path: Path,
    ) -> Mapping[str, Any]: ...

    def validate_clean_training_model(
        self,
        *,
        loaded: LoadedModel,
        protocol: Mapping[str, Any],
        processor_lock_path: Path,
        model_asset_manifest_path: Path,
        visual_probe_path: Path,
        server: Mapping[str, Any],
    ) -> Mapping[str, Any]: ...

    def load_clean_training_model(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
    ) -> LoadedModel: ...

    def backend_from_training_model(
        self,
        *,
        loaded: LoadedModel,
        model: Any,
        processor: Any,
        protocol: Mapping[str, Any],
        checkpoint_path: Path,
    ) -> ModelBackend: ...

    def train_seed(
        self,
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
        evaluation_callback: Any,
    ) -> TrainingResult: ...

    def cleanup(self) -> None: ...


def _stable_environment_lock(
    *,
    protocol: Mapping[str, Any],
    server: Mapping[str, Any],
    dependencies: Mapping[str, Any],
    cuda: Mapping[str, Any],
) -> dict[str, Any]:
    """Remove node identity/dynamic counters while preserving compute semantics."""

    gpu_profiles = sorted(
        (
            {
                "name": str(device["name"]),
                "total_memory_bytes": int(device["total_memory_bytes"]),
                "capability": list(device["capability"]),
            }
            for device in cuda["devices"]
        ),
        key=lambda row: (
            row["name"],
            row["total_memory_bytes"],
            row["capability"],
        ),
    )
    smi = cuda.get("nvidia_smi")
    driver_versions: list[str] = []
    if isinstance(smi, Mapping) and smi.get("status") == "PASS":
        driver_versions = sorted(
            {
                str(device["driver_version"])
                for device in smi.get("devices", ())
                if isinstance(device, Mapping)
            }
        )
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "model": {
            "model_id": protocol["model"]["model_id"],
            "revision": protocol["model"]["revision"],
        },
        "dependencies": dict(dependencies),
        "cuda": {
            "torch": cuda["torch"],
            "cuda_available": cuda["cuda_available"],
            "torch_cuda_version": cuda["torch_cuda_version"],
            "cuda_driver_api_version": cuda["cuda_driver_api_version"],
            "cudnn_version": cuda["cudnn_version"],
            "bf16_supported": cuda["bf16_supported"],
            "gpu_count": len(gpu_profiles),
            "gpu_profiles": gpu_profiles,
            "nvidia_driver_versions": driver_versions,
            "nvidia_smi_status": (
                smi.get("status") if isinstance(smi, Mapping) else "UNAVAILABLE"
            ),
        },
        "runtime_config": dict(server["runtime"]),
        "formal_offline": bool(server["network"]["offline_during_formal_run"]),
    }


def _device(server: Mapping[str, Any]) -> str:
    runtime = server["runtime"]
    if runtime["device_map_strategy"] != "single_gpu":
        raise StageBlocked(
            "the reference adapter supports device_map_strategy=single_gpu only"
        )
    return f"cuda:{int(runtime['evaluation_gpu_id'])}"


class DefaultRuntime:
    """Real local runtime; Slurm remains an explicit outer launch concern."""

    def static_checks(self, *, project_root: Path) -> Mapping[str, Any]:
        commands = (
            (
                sys.executable,
                "-m",
                "compileall",
                "-q",
                str(project_root / "src"),
                str(project_root / "tests"),
            ),
            (
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(project_root / "tests"),
            ),
        )
        results: list[dict[str, Any]] = []
        for command in commands:
            completed = subprocess.run(
                command,
                cwd=project_root,
                text=True,
                capture_output=True,
                check=False,
            )
            results.append(
                {
                    "argv": list(command),
                    "returncode": completed.returncode,
                    "stdout_tail": completed.stdout[-12000:],
                    "stderr_tail": completed.stderr[-12000:],
                }
            )
            if completed.returncode:
                raise StageBlocked(
                    f"deterministic static command failed: {' '.join(command)}"
                )
        shell_checks: list[dict[str, Any]] = []
        for script in sorted((project_root / "scripts").glob("*.sh")):
            completed = subprocess.run(
                ("bash", "-n", str(script)),
                cwd=project_root,
                text=True,
                capture_output=True,
                check=False,
            )
            shell_checks.append(
                {
                    "path": str(script),
                    "returncode": completed.returncode,
                    "stderr": completed.stderr,
                }
            )
            if completed.returncode:
                raise StageBlocked(f"shell syntax check failed: {script}")
        return {
            "status": "PASS",
            "commands": results,
            "shell_syntax": shell_checks,
        }

    def preflight(
        self, *, protocol: Mapping[str, Any], server: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        runtime = server["runtime"]
        dependencies = dependency_probe()
        cuda = cuda_probe(
            require_bfloat16=bool(runtime["require_bfloat16"])
        )
        environment = _stable_environment_lock(
            protocol=protocol,
            server=server,
            dependencies=dependencies,
            cuda=cuda,
        )
        paths: dict[str, Any] = {}
        for key in ("model_cache_dir", "prepared_root", "runs_root"):
            path = Path(str(server[key]))
            existing = path if path.exists() else _existing_ancestor(path)
            stats = os.statvfs(existing)
            paths[key] = {
                "configured": str(path),
                "checked": str(existing.resolve(strict=True)),
                "free_bytes": int(stats.f_frsize * stats.f_bavail),
                "writable": os.access(existing, os.W_OK),
            }
            if key == "model_cache_dir" and not path.is_dir():
                raise StageBlocked("model_cache_dir must already exist")
            if key != "model_cache_dir" and not paths[key]["writable"]:
                raise StageBlocked(f"{key} has no writable existing ancestor")
        return {
            "status": "PASS",
            "dependencies": dependencies,
            "cuda": cuda,
            "environment_lock": environment,
            "paths": paths,
            "formal_offline": server["network"]["offline_during_formal_run"],
            "scheduler": server["scheduler"],
        }

    def capture_environment(
        self, *, protocol: Mapping[str, Any], server: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        """Capture only stable, formal-runtime-relevant environment facts."""

        runtime = server["runtime"]
        dependencies = dependency_probe()
        cuda = cuda_probe(
                require_bfloat16=bool(runtime["require_bfloat16"])
        )
        return _stable_environment_lock(
            protocol=protocol,
            server=server,
            dependencies=dependencies,
            cuda=cuda,
        )

    def build_model_locks(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
        output_dir: Path,
    ) -> Mapping[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=False)
        runtime = server["runtime"]
        local_only = not bool(server["network"]["allow_download_during_preparation"])
        cache = Path(str(server["model_cache_dir"]))
        cuda = cuda_probe(require_bfloat16=bool(runtime["require_bfloat16"]))
        loaded = load_huggingface_model(
            protocol=protocol,
            cache_dir=cache,
            local_files_only=local_only,
            device=_device(server),
            attention_implementation=str(runtime["attention_implementation"]),
        )
        clean = assert_clean_base_model(loaded)
        probe_path = output_dir / "processor_probe.png"
        from .renderer import blank_png_bytes

        probe_path.write_bytes(blank_png_bytes())
        visual = probe_processor_multimodal_contract(
            processor=loaded.processor,
            image_path=probe_path,
        )
        target_path = output_dir / "lora_target_lock.json"
        processor_path = output_dir / "processor_interface_lock.json"
        asset_path = output_dir / "model_asset_manifest.json"
        target = write_lora_target_lock(
            target_path, model=loaded.model, protocol=protocol
        )
        processor = write_processor_interface_lock(
            processor_path,
            processor=loaded.processor,
            protocol=protocol,
            visual_probe=visual,
        )
        assets = write_model_asset_manifest(
            asset_path,
            protocol=protocol,
            cache_dir=cache,
            local_files_only=local_only,
        )
        compatibility_backend = HuggingFaceQwenBackend(
            loaded,
            protocol=protocol,
            require_frozen=True,
        )
        maximum_actions = int(
            protocol["task"]["history_constraints"]["max_actions"]
        )
        maximum_frames = maximum_actions + 1
        generation = compatibility_backend.generate(
            GenerationRequest(
                request_id="model_compatibility.maximum_history_bf16",
                messages=build_rgb_messages(
                    prompt_text=(
                        "This is an interface smoke only. Return one short JSON "
                        "object; semantic correctness is not scored."
                    ),
                    frame_paths=tuple(
                        str(probe_path) for _ in range(maximum_frames)
                    ),
                    actions=tuple(
                        "INTERACT" for _ in range(maximum_actions)
                    ),
                ),
                max_new_tokens=8,
                do_sample=False,
                num_beams=1,
            )
        )
        forward_report = {
            "request_sha256": generation.request_sha256,
            "completion_sha256": generation.completion_sha256,
            "prompt_tokens": generation.prompt_tokens,
            "completion_tokens": generation.completion_tokens,
            "backend": generation.backend,
            "metadata": generation.metadata,
            "maximum_formal_action_count": maximum_actions,
            "maximum_formal_frame_count": maximum_frames,
        }
        # Destroy the lock-building model before the adapter smoke.  The smoke
        # itself runs in a child interpreter so no PEFT mutation can survive
        # into later preparation or Stage A.
        del compatibility_backend
        del loaded
        self.cleanup()
        injection_request = output_dir / "injection_smoke_request.json"
        injection_output = output_dir / "injection_smoke_result.json"
        atomic_write_json(
            injection_request,
            {
                "schema_version": 1,
                "protocol": dict(protocol),
                "server": dict(server),
                "target_lock_path": str(target_path.resolve(strict=True)),
            },
        )
        child = subprocess.run(
            (
                sys.executable,
                "-m",
                "switchdoor_mvp.reference_adapter",
                "--injection-smoke-request",
                str(injection_request),
                "--output",
                str(injection_output),
            ),
            text=True,
            capture_output=True,
            check=False,
        )
        if child.returncode != 0 or not injection_output.is_file():
            raise StageBlocked(
                "one-use LoRA injection subprocess failed: "
                + child.stderr[-4000:]
            )
        injection = read_json(injection_output)
        if (
            injection.get("status") != "PASS"
            or injection.get("optimizer_created") is not False
            or injection.get("child_pid") == os.getpid()
        ):
            raise StageBlocked("one-use LoRA injection subprocess did not pass")
        report = {
            "status": "PASS",
            "cuda": cuda,
            "clean_base": clean,
            "processor_probe": visual,
            "target_structural_sha256": target["structural_sha256"],
            "processor_interface_sha256": processor["interface_sha256"],
            "model_asset_file_set_sha256": assets["file_set_sha256"],
            "multi_image_bf16_generation": forward_report,
            "one_use_lora_injection": injection,
            "injection_subprocess": {
                "returncode": child.returncode,
                "stdout_tail": child.stdout[-4000:],
                "stderr_tail": child.stderr[-4000:],
                "separate_interpreter": True,
            },
            "optimizer_created": False,
        }
        atomic_write_json(output_dir / "compatibility_report.json", report)
        return report

    def load_backend(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
        adapter_path: Path | None,
    ) -> ModelBackend:
        return HuggingFaceQwenBackend.load(
            protocol=protocol,
            cache_dir=Path(str(server["model_cache_dir"])),
            local_files_only=True,
            device=_device(server),
            attention_implementation=str(
                server["runtime"]["attention_implementation"]
            ),
            adapter_path=adapter_path,
        )

    def validate_backend(
        self,
        *,
        backend: ModelBackend,
        protocol: Mapping[str, Any],
        processor_lock_path: Path,
        visual_probe_path: Path,
        adapter_path: Path | None,
    ) -> Mapping[str, Any]:
        if not isinstance(backend, HuggingFaceQwenBackend):
            raise BackendError("formal default runtime requires HuggingFaceQwenBackend")
        validate_processor_interface_lock(
            processor_lock_path,
            processor=backend.loaded.processor,
            protocol=protocol,
            visual_probe_path=visual_probe_path,
        )
        report = dict(backend.environment_report)
        if report.get("formal_model") is not True:
            raise BackendError("formal backend did not attest a real local model")
        if (
            report.get("model_id") != protocol["model"]["model_id"]
            or report.get("revision") != protocol["model"]["revision"]
        ):
            raise BackendError("backend model ID/revision differs from protocol")
        if report.get("adapter_path") != (
            str(adapter_path) if adapter_path is not None else None
        ):
            raise BackendError("backend adapter identity differs")
        return report

    def validate_model_assets(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
        manifest_path: Path,
    ) -> Mapping[str, Any]:
        return validate_model_asset_manifest(
            manifest_path,
            cache_dir=Path(str(server["model_cache_dir"])),
            protocol=protocol,
        )

    def validate_clean_training_model(
        self,
        *,
        loaded: LoadedModel,
        protocol: Mapping[str, Any],
        processor_lock_path: Path,
        model_asset_manifest_path: Path,
        visual_probe_path: Path,
        server: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        self.validate_model_assets(
            protocol=protocol,
            server=server,
            manifest_path=model_asset_manifest_path,
        )
        clean = assert_clean_base_model(loaded)
        validate_processor_interface_lock(
            processor_lock_path,
            processor=loaded.processor,
            protocol=protocol,
            visual_probe_path=visual_probe_path,
        )
        return clean

    def load_clean_training_model(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
    ) -> LoadedModel:
        loaded = load_huggingface_model(
            protocol=protocol,
            cache_dir=Path(str(server["model_cache_dir"])),
            local_files_only=True,
            device=_device(server),
            attention_implementation=str(
                server["runtime"]["attention_implementation"]
            ),
        )
        assert_clean_base_model(loaded)
        return loaded

    def backend_from_training_model(
        self,
        *,
        loaded: LoadedModel,
        model: Any,
        processor: Any,
        protocol: Mapping[str, Any],
        checkpoint_path: Path,
    ) -> ModelBackend:
        in_memory = LoadedModel(
            model=model,
            processor=processor,
            device=loaded.device,
            model_id=loaded.model_id,
            revision=loaded.revision,
            adapter_path=str(checkpoint_path),
        )
        return HuggingFaceQwenBackend(
            in_memory,
            protocol=protocol,
            require_frozen=False,
        )

    def train_seed(self, **kwargs: Any) -> TrainingResult:
        return run_lora_training(**kwargs)

    def cleanup(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists():
        if current.parent == current:
            raise StageBlocked(f"path has no existing ancestor: {path}")
        current = current.parent
    return current


def _attempt_dir(context: StageContext, stage: str) -> Path:
    root = context.phase_root / "stage_outputs" / stage
    root.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        int(path.name.split("-", 1)[1])
        for path in root.glob("attempt-*")
        if path.is_dir()
        and path.name.split("-", 1)[1].isdigit()
    )
    number = (existing[-1] + 1) if existing else 1
    path = root / f"attempt-{number:04d}"
    path.mkdir()
    return path


def _write_report(path: Path, value: Mapping[str, Any]) -> Path:
    if path.exists():
        raise FileExistsError(path)
    atomic_write_json(path, dict(value))
    return path


def _input_hashes(context: StageContext, **extra: Path) -> dict[str, str]:
    hashes = {"protocol": protocol_sha256_file(context.protocol_path)}
    for label, path in sorted(extra.items()):
        hashes[label] = sha256_file(path)
    release = context.shared.get("release")
    if isinstance(release, Mapping):
        hashes["release_signature"] = str(release["release_signature"])
    return hashes


def _prepared(context: StageContext) -> Path:
    raw = context.shared.get("prepared_root")
    if raw is None:
        release = context.shared.get("release")
        if not isinstance(release, Mapping):
            raise OrchestrationError("prepared release is not available")
        raw = str(Path(str(release["prepared_manifest"]["path"])).parent.parent)
    path = Path(str(raw)).resolve(strict=True)
    if not path.is_dir():
        raise OrchestrationError("prepared release is not a directory")
    return path


def _model_lock_dir(context: StageContext) -> Path:
    raw = context.shared.get("model_lock_dir")
    if raw is None:
        release = context.shared.get("release")
        if not isinstance(release, Mapping):
            raise OrchestrationError("model locks are not available")
        raw = str(Path(str(release["lora_target_lock"]["path"])).parent)
    return Path(str(raw)).resolve(strict=True)


def _released_source_path(
    context: StageContext,
    *,
    label: str,
) -> Path:
    release = context.shared.get("release")
    if not isinstance(release, Mapping):
        raise OrchestrationError("formal release is not available")
    matches = [
        record
        for record in release["scientific_source_records"]
        if record.get("label") == label
    ]
    if len(matches) != 1:
        raise OrchestrationError(
            f"release does not bind exactly one scientific source {label}"
        )
    path = Path(str(matches[0]["path"])).resolve(strict=True)
    if sha256_file(path) != matches[0]["sha256"]:
        raise OrchestrationError(f"released source changed: {label}")
    return path


def _assert_formal_environment(
    *,
    context: StageContext,
    runtime: RuntimeHooks,
) -> Mapping[str, Any]:
    expected_path = _released_source_path(
        context,
        label="environment/environment_lock.json",
    )
    expected = read_json(expected_path)
    current = dict(
        runtime.capture_environment(
            protocol=context.protocol,
            server=context.server,
        )
    )
    if current != expected:
        raise StageBlocked(
            "formal runtime differs from the released environment lock; "
            "do not continue with a silent package, driver, GPU, or runtime change"
        )
    return current


def _assert_preparation_environment(
    *,
    context: StageContext,
    runtime: RuntimeHooks,
) -> Mapping[str, Any]:
    """Reject resume across any stable dependency/CUDA/runtime change."""

    raw_path = context.shared.get("environment_lock_path")
    if not isinstance(raw_path, str):
        raise StageBlocked("preparation has no completed SERVER_PREFLIGHT lock")
    expected_path = Path(raw_path).resolve(strict=True)
    expected = read_json(expected_path)
    current = dict(
        runtime.capture_environment(
            protocol=context.protocol,
            server=context.server,
        )
    )
    if current != expected:
        raise StageBlocked(
            "preparation runtime differs from SERVER_PREFLIGHT. Do not resume "
            "this preparation after installing/upgrading packages or changing "
            "CUDA, drivers, GPUs, or runtime settings. Record an environment "
            "deviation in server.change_control, then start a new preparation "
            "signature from SERVER_PREFLIGHT."
        )
    return current


def _assert_g3_g4_base_backend(
    report: Mapping[str, Any],
    *,
    protocol: Mapping[str, Any],
    test_runtime: bool,
) -> None:
    """Require a clean exact Qwen base for gate-producing generations."""

    if test_runtime:
        if report.get("test_only") is not True:
            raise StageBlocked(
                "injected test runtime must mark G3/G4 backend evidence test_only"
            )
        return
    audit = report.get("parameter_audit")
    if (
        report.get("backend") != "huggingface"
        or report.get("formal_model") is not True
        or report.get("model_id") != protocol["model"]["model_id"]
        or report.get("revision") != protocol["model"]["revision"]
        or report.get("adapter_path") is not None
        or not isinstance(audit, Mapping)
        or audit.get("trainable_parameter_numel") != 0
        or audit.get("adapter_or_lora_parameter_tensor_count") != 0
    ):
        raise StageBlocked(
            "G3/G4 generation backend is not the exact clean frozen Qwen base"
        )


def _preparation_phase_binding(context: StageContext) -> Mapping[str, Any]:
    path = _released_source_path(
        context,
        label="preparation/phase_binding.json",
    )
    value = read_json(path)
    required = {
        "schema_version",
        "protocol_id",
        "phase_root",
        "preparation_signature",
        "ordered_stages",
        "completed_receipts_before_freeze",
    }
    if set(value) != required or value["schema_version"] != 1:
        raise OrchestrationError("preparation phase binding schema changed")
    if value["protocol_id"] != context.protocol["protocol_id"]:
        raise OrchestrationError("preparation phase binding protocol mismatch")
    root = Path(str(value["phase_root"])).resolve(strict=True)
    if not root.is_dir():
        raise OrchestrationError("bound preparation phase root is not a directory")
    if value["preparation_signature"] != root.name:
        raise OrchestrationError("preparation signature/root mismatch")
    expected_order = list(split_formal_order(context.protocol)[0])
    if value["ordered_stages"] != expected_order:
        raise OrchestrationError("bound preparation stage order changed")
    prior = expected_order[:-1]
    records = value["completed_receipts_before_freeze"]
    if not isinstance(records, list) or [
        record.get("stage") for record in records if isinstance(record, Mapping)
    ] != prior:
        raise OrchestrationError("pre-freeze receipt binding differs")
    for record in records:
        if not isinstance(record, Mapping) or set(record) != {
            "stage",
            "path",
            "sha256",
        }:
            raise OrchestrationError("pre-freeze receipt record schema changed")
        receipt_path = Path(str(record["path"])).resolve(strict=True)
        try:
            receipt_path.relative_to(root)
        except ValueError as exc:
            raise OrchestrationError(
                "pre-freeze receipt path escapes preparation phase"
            ) from exc
        if sha256_file(receipt_path) != record["sha256"]:
            raise OrchestrationError(
                f"pre-freeze receipt changed: {record['stage']}"
            )
    return value


def _position(value: Mapping[str, Any]) -> Position:
    return Position(int(value["row"]), int(value["col"]))


def _state(value: Mapping[str, Any]) -> WorldState:
    doors = value["doors"]
    return WorldState(
        agent=_position(value["agent"]),
        red_door_open=doors["red"] == "open",
        blue_door_open=doors["blue"] == "open",
        terminated=bool(value["terminated"]),
    )


def _spec(value: Mapping[str, Any]) -> WorldSpec:
    return WorldSpec(
        walls=frozenset(_position(row) for row in value["walls"]),
        switches=tuple(
            (color, _position(value["switches"][color.value]))
            for color in (Color.RED, Color.BLUE)
        ),
        doors=tuple(
            (color, _position(value["doors"][color.value]))
            for color in (Color.RED, Color.BLUE)
        ),
        goal=_position(value["goal"]),
        agent_start=_position(value["agent_start"]),
    )


def _probe_evaluator(prepared: Path, split: str) -> Any:
    probe_rows = {
        str(row["episode_id"]): row
        for row in read_jsonl(
            prepared / "scorer_only" / "private_probes" / f"{split}.jsonl"
        )
    }

    def evaluate(
        predicted: RuleConfig | None,
        scorer: Mapping[str, Any],
    ) -> tuple[int, int]:
        episode_id = str(scorer["episode_id"])
        row = probe_rows[episode_id]
        probes = tuple(
            PrivateProbe(
                probe_id=str(item["probe_id"]),
                transition_input_signature=str(
                    item["transition_input_signature"]
                ),
                before=_state(item["before_state"]),
                action=Action(str(item["action"])),
                expected_after=_state(item["expected_next_state"]),
                diagnoses=tuple(str(value) for value in item["diagnoses"]),
            )
            for item in row["probes"]
        )
        if predicted is None:
            return 0, len(probes)
        return probe_score(_spec(scorer["world_spec"]), predicted, probes)

    return evaluate


def _score_rule_file(
    *,
    prepared: Path,
    split: str,
    prediction_path: Path,
    condition: str,
    seed: int | None,
) -> RuleScore:
    return score_rule_predictions(
        prediction_rows=read_jsonl(prediction_path),
        label_rows=read_jsonl(
            prepared / "scorer_only" / "labels" / f"{split}.jsonl"
        ),
        scorer_rows=read_jsonl(
            prepared / "scorer_only" / "episodes" / f"{split}.jsonl"
        ),
        expected_condition=condition,
        expected_seed=seed,
        probe_evaluator=_probe_evaluator(prepared, split),
    )


def _release_runtime_validation(
    *,
    context: StageContext,
    runtime: RuntimeHooks,
    backend: ModelBackend,
    adapter_path: Path | None,
) -> Mapping[str, Any]:
    _assert_formal_environment(context=context, runtime=runtime)
    release = context.shared["release"]
    runtime.validate_model_assets(
        protocol=context.protocol,
        server=context.server,
        manifest_path=Path(str(release["model_asset_manifest"]["path"])),
    )
    first = read_jsonl(
        _prepared(context) / "public" / "manifests" / "final.jsonl"
    )[0]
    probe_path = _prepared(context) / "public" / first["input"]["frame_paths"][0]
    return runtime.validate_backend(
        backend=backend,
        protocol=context.protocol,
        processor_lock_path=Path(
            str(release["processor_interface_lock"]["path"])
        ),
        visual_probe_path=probe_path,
        adapter_path=adapter_path,
    )


def _validate_clean_training_model(
    *,
    context: StageContext,
    runtime: RuntimeHooks,
    loaded: LoadedModel,
) -> Mapping[str, Any]:
    """Re-hash formal assets and live Processor before any optimizer exists."""

    _assert_formal_environment(context=context, runtime=runtime)
    release = context.shared["release"]
    first = read_jsonl(
        _prepared(context) / "public" / "manifests" / "train.jsonl"
    )[0]
    return runtime.validate_clean_training_model(
        loaded=loaded,
        protocol=context.protocol,
        processor_lock_path=Path(
            str(release["processor_interface_lock"]["path"])
        ),
        model_asset_manifest_path=Path(
            str(release["model_asset_manifest"]["path"])
        ),
        visual_probe_path=_prepared(context)
        / "public"
        / first["input"]["frame_paths"][0],
        server=context.server,
    )


def _evaluate_panel(
    *,
    context: StageContext,
    runtime: RuntimeHooks,
    output_dir: Path,
    adapter_path: Path | None,
    seed: int | None,
    include_rule_use: bool,
) -> tuple[dict[str, Path], dict[str, RuleScore], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=False)
    prepared = _prepared(context)
    public_root = prepared / "public"
    backend = runtime.load_backend(
        protocol=context.protocol,
        server=context.server,
        adapter_path=adapter_path,
    )
    backend_report = _release_runtime_validation(
        context=context,
        runtime=runtime,
        backend=backend,
        adapter_path=adapter_path,
    )
    predictions: dict[str, Path] = {}
    scores: dict[str, RuleScore] = {}
    for condition in context.protocol["controls"]["conditions"]:
        raw_path = output_dir / f"{condition}.predictions.jsonl"
        if condition == "oracle_symbolic":
            evaluate_oracle_manifest(
                backend=backend,
                protocol=context.protocol,
                manifest_path=prepared / "controls" / "oracle" / "final.jsonl",
                prompt_path=context.project_root
                / str(context.protocol["prompts"]["rule_oracle"]),
                output_path=raw_path,
                condition=condition,
                seed=seed,
            )
        else:
            manifest = output_dir / f"{condition}.manifest.jsonl"
            materialize_final_condition(
                prepared,
                condition=condition,
                output_path=manifest,
            )
            evaluate_public_manifest(
                backend=backend,
                protocol=context.protocol,
                manifest_path=manifest,
                public_root=public_root,
                prompt_path=context.project_root
                / str(context.protocol["prompts"]["rule_rgb"]),
                output_path=raw_path,
                condition=condition,
                seed=seed,
                allow_external_manifest=True,
            )
        predictions[str(condition)] = raw_path
        scores[str(condition)] = _score_rule_file(
            prepared=prepared,
            split="final",
            prediction_path=raw_path,
            condition=str(condition),
            seed=seed,
        )
        atomic_write_json(
            output_dir / f"{condition}.score.json",
            scores[str(condition)].to_dict(),
        )
    diagnostics: dict[str, Any] = {"backend": backend_report}
    if include_rule_use:
        rule_use_path = output_dir / "rule_use.predictions.jsonl"
        evaluate_rule_use_subset(
            backend=backend,
            protocol=context.protocol,
            subset_path=prepared / "controls" / "rule_use_subset.jsonl",
            main_prediction_path=predictions["normal_rgb"],
            prompt_path=context.project_root
            / str(context.protocol["prompts"]["rule_use"]),
            output_path=rule_use_path,
            seed=seed,
        )
        rule_use = score_rule_use_predictions(
            prediction_rows=read_jsonl(rule_use_path),
            subset_rows=read_jsonl(
                prepared / "controls" / "rule_use_subset.jsonl"
            ),
            expected_conditions=context.protocol["probes"][
                "rule_use_conditions"
            ],
        )
        diagnostics["rule_use"] = {
            name: value.to_dict() for name, value in rule_use.items()
        }
        atomic_write_json(output_dir / "rule_use.score.json", diagnostics["rule_use"])
    del backend
    runtime.cleanup()
    return predictions, scores, diagnostics


def _training_examples(
    context: StageContext,
    *,
    split: str,
    tiny: bool = False,
) -> tuple[SFTExample, ...]:
    prepared = _prepared(context)
    return load_sft_examples(
        public_manifest_path=prepared
        / "public"
        / "manifests"
        / f"{split}.jsonl",
        public_root=prepared / "public",
        label_path=(
            prepared / "trainer_only" / "g5_tiny_labels.jsonl"
            if tiny
            else prepared / "trainer_only" / "labels" / f"{split}.jsonl"
        ),
        group_membership_path=prepared
        / "trainer_only"
        / "group_membership"
        / f"{split}.jsonl",
        prompt_path=context.project_root
        / str(context.protocol["prompts"]["rule_rgb"]),
        selection_path=(
            prepared / "trainer_only" / "g5_tiny_selection.json"
            if tiny
            else None
        ),
    )


def _validation_callback(
    *,
    context: StageContext,
    runtime: RuntimeHooks,
    loaded: LoadedModel,
    examples: Sequence[SFTExample],
    split: str,
    public_manifest: Path,
    labels: Path,
    output_root: Path,
    seed: int,
) -> Any:
    prepared = _prepared(context)
    scorer_rows_all = read_jsonl(
        prepared / "scorer_only" / "episodes" / f"{split}.jsonl"
    )
    example_ids = {row.episode_id for row in examples}
    scorer_rows = [
        row for row in scorer_rows_all if row["episode_id"] in example_ids
    ]
    label_rows = [
        row for row in read_jsonl(labels) if row["episode_id"] in example_ids
    ]

    def callback(model: Any, processor: Any, step: int, checkpoint: Path) -> ValidationSnapshot:
        step_dir = output_root / f"step-{step:06d}"
        step_dir.mkdir(parents=True, exist_ok=False)
        backend = runtime.backend_from_training_model(
            loaded=loaded,
            model=model,
            processor=processor,
            protocol=context.protocol,
            checkpoint_path=checkpoint,
        )
        prediction_path = step_dir / "predictions.jsonl"
        evaluate_public_manifest(
            backend=backend,
            protocol=context.protocol,
            manifest_path=public_manifest,
            public_root=prepared / "public",
            prompt_path=context.project_root
            / str(context.protocol["prompts"]["rule_rgb"]),
            output_path=prediction_path,
            condition="normal_rgb",
            seed=seed,
            allow_external_manifest=True,
        )
        rows = read_jsonl(prediction_path)
        seeds = {row["seed"] for row in rows}
        if seeds != {seed}:
            raise BackendError("validation predictions differ from training seed")
        score = score_rule_predictions(
            prediction_rows=rows,
            label_rows=label_rows,
            scorer_rows=scorer_rows,
            expected_condition="normal_rgb",
            expected_seed=seed,
            probe_evaluator=_probe_evaluator(prepared, split),
        )
        maximum = int(
            getattr(getattr(model, "config", None), "max_position_embeddings", 131072)
        )
        loss = mean_completion_loss(
            model=model,
            processor=processor,
            examples=examples,
            device=loaded.device,
            maximum_sequence_length=maximum,
        )
        snapshot = ValidationSnapshot(
            checkpoint_path=str(checkpoint),
            step=step,
            parse_count=score.parse_count,
            exact_count=score.exact_count,
            total=score.total,
            private_probe_accuracy=score.private_probe_accuracy,
            completion_loss=loss,
        )
        atomic_write_json(step_dir / "snapshot.json", asdict(snapshot))
        return snapshot

    return callback


def build_reference_handlers(
    *,
    protocol: Mapping[str, Any],
    server: Mapping[str, Any],
    project_root: Path,
    runtime: RuntimeHooks | None = None,
    allow_test_runtime: bool = False,
) -> Mapping[str, StageHandler]:
    """Return all twelve handlers; no missing stage can self-report PASS."""

    test_runtime = runtime is not None
    if test_runtime and not allow_test_runtime:
        raise OrchestrationError(
            "injected RuntimeHooks require explicit allow_test_runtime=True; "
            "this mode cannot create a production release"
        )
    active: RuntimeHooks = runtime or DefaultRuntime()
    expected, formal = split_formal_order(protocol)
    if tuple((*expected, *formal)) != STAGES:
        raise OrchestrationError("reference adapter stage order differs from protocol")

    def static_checks(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "STATIC_CHECKS")
        report = dict(active.static_checks(project_root=project_root))
        report["scheduler"] = context.server["scheduler"]
        if (
            context.server["scheduler"]["kind"] == "slurm"
            and not os.environ.get("SLURM_JOB_ID")
        ):
            report["scheduler_execution"] = {
                "kind": "slurm",
                "outer_allocation_detected": False,
                "slurm_job_id": None,
            }
            report["status"] = "BLOCKED"
            _write_report(attempt / "static_checks.json", report)
            raise StageBlocked(
                "reference adapter does not submit Slurm jobs internally; launch "
                "`python -m switchdoor_mvp ... run-phase ...` inside an outer "
                "sbatch allocation while keeping scheduler.kind=slurm"
            )
        report["scheduler_execution"] = (
            {
                "kind": "slurm",
                "outer_allocation_detected": True,
                "slurm_job_id": os.environ["SLURM_JOB_ID"],
            }
            if context.server["scheduler"]["kind"] == "slurm"
            else {"kind": "none", "outer_allocation_detected": False}
        )
        if report.get("status") != "PASS":
            _write_report(attempt / "static_checks.json", report)
            raise StageBlocked("static checks did not return PASS")
        path = _write_report(attempt / "static_checks.json", report)
        return StageOutcome(
            {"static_checks": path},
            details={"status": "PASS"},
            input_hashes=_input_hashes(context),
        )

    def server_preflight(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "SERVER_PREFLIGHT")
        report = dict(
            active.preflight(protocol=context.protocol, server=context.server)
        )
        environment = report.get("environment_lock")
        if not isinstance(environment, Mapping):
            raise StageBlocked("server preflight did not capture an environment lock")
        if report.get("status") != "PASS":
            raise StageBlocked("server preflight did not return PASS")
        environment_path = _write_report(
            attempt / "environment_lock.json",
            dict(environment),
        )
        path = _write_report(attempt / "server_preflight.json", report)
        return StageOutcome(
            {
                "server_preflight": path,
                "environment_lock": environment_path,
            },
            details={"status": "PASS"},
            state_updates={
                "environment_lock_path": str(environment_path.resolve())
            },
            input_hashes=_input_hashes(context),
        )

    def model_compatibility(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "MODEL_COMPATIBILITY")
        _assert_preparation_environment(
            context=context,
            runtime=active,
        )
        lock_dir = attempt / "model_locks"
        report = dict(
            active.build_model_locks(
                protocol=context.protocol,
                server=context.server,
                output_dir=lock_dir,
            )
        )
        required = (
            "model_asset_manifest.json",
            "processor_interface_lock.json",
            "lora_target_lock.json",
            "compatibility_report.json",
        )
        if report.get("status") != "PASS" or any(
            not (lock_dir / name).is_file() for name in required
        ):
            raise StageBlocked("model compatibility did not produce exact locks")
        asset_validation = dict(
            active.validate_model_assets(
                protocol=context.protocol,
                server=context.server,
                manifest_path=lock_dir / "model_asset_manifest.json",
            )
        )
        if asset_validation.get("status", "PASS") != "PASS":
            raise StageBlocked("model asset manifest did not validate after creation")
        return StageOutcome(
            {"model_locks": lock_dir},
            details={
                "status": "PASS",
                "model_assets_revalidated": True,
            },
            state_updates={"model_lock_dir": str(lock_dir.resolve())},
            input_hashes=_input_hashes(
                context,
                environment_lock=Path(
                    str(context.shared["environment_lock_path"])
                ).resolve(strict=True),
                model_asset_manifest=lock_dir / "model_asset_manifest.json",
            ),
        )

    def prepare_data(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "PREPARE_DATA")
        parent = Path(str(context.server["prepared_root"]))
        parent.mkdir(parents=True, exist_ok=True)
        candidates = []
        for candidate in sorted(parent.glob("switchdoor-v1-*")):
            manifest = candidate / "manifests" / "dataset_manifest.json"
            if not manifest.is_file():
                continue
            value = read_json(manifest)
            if (
                value.get("protocol_id") == context.protocol["protocol_id"]
                and value.get("protocol_sha256")
                == protocol_sha256_file(context.protocol_path)
            ):
                candidates.append(candidate)
        if len(candidates) > 1:
            raise StageBlocked("multiple matching prepared releases require operator review")
        if candidates:
            prepared = candidates[0].resolve(strict=True)
            audit = audit_prepared_tree(
                prepared, context.protocol, require_formal_counts=True
            )
            reused = True
        else:
            result = prepare_dataset(
                parent,
                protocol_path=context.protocol_path,
                require_formal_counts=True,
            )
            prepared = result.prepared_root.resolve(strict=True)
            audit = result.audit_report
            reused = False
        inventory_audit = validate_prepared_artifact_inventory(
            prepared / "manifests" / "artifact_manifest.json"
        )
        report = {
            "status": "PASS",
            "prepared_root": str(prepared),
            "reused_verified_release": reused,
            "dataset_manifest_sha256": sha256_file(
                prepared / "manifests" / "dataset_manifest.json"
            ),
            "artifact_manifest_sha256": sha256_file(
                prepared / "manifests" / "artifact_manifest.json"
            ),
            "audit": audit,
            "exact_artifact_inventory": inventory_audit,
        }
        path = _write_report(attempt / "prepare_data.json", report)
        return StageOutcome(
            {"prepare_data": path},
            details={"status": "PASS", "reused": reused},
            state_updates={"prepared_root": str(prepared)},
            input_hashes=_input_hashes(context),
        )

    def g0_g2(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "G0_G2")
        prepared = _prepared(context)
        audit = audit_prepared_tree(
            prepared, context.protocol, require_formal_counts=True
        )
        inventory_audit = validate_prepared_artifact_inventory(
            prepared / "manifests" / "artifact_manifest.json"
        )
        generation = read_json(prepared / "audits" / "generation_report.json")
        if audit.get("status") != "PASS" or generation.get("status") != "PASS":
            raise StageBlocked("deterministic G0-G2 audit failed")
        report = {
            "status": "PASS",
            "prepared_tree": audit,
            "exact_artifact_inventory": inventory_audit,
            "generation": generation,
        }
        path = _write_report(attempt / "g0_g2.json", report)
        return StageOutcome(
            {"g0_g2_audit": path},
            details={"status": "PASS"},
            input_hashes=_input_hashes(
                context,
                dataset_manifest=prepared / "manifests" / "dataset_manifest.json",
                artifact_manifest=prepared / "manifests" / "artifact_manifest.json",
            ),
        )

    def g3_g4(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "G3_G4")
        prepared = _prepared(context)
        _assert_preparation_environment(
            context=context,
            runtime=active,
        )
        asset_validation = dict(
            active.validate_model_assets(
                protocol=context.protocol,
                server=context.server,
                manifest_path=_model_lock_dir(context)
                / "model_asset_manifest.json",
            )
        )
        if asset_validation.get("status", "PASS") != "PASS":
            raise StageBlocked("model assets changed before G3/G4")
        backend = active.load_backend(
            protocol=context.protocol,
            server=context.server,
            adapter_path=None,
        )
        # The model is still untrained here; this validates the same processor
        # lock and clean-base identity used by Stage A.
        backend_report = active.validate_backend(
            backend=backend,
            protocol=context.protocol,
            processor_lock_path=_model_lock_dir(context)
            / "processor_interface_lock.json",
            visual_probe_path=prepared
            / "public"
            / read_jsonl(prepared / "public" / "manifests" / "perception.jsonl")[0][
                "image_path"
            ],
            adapter_path=None,
        )
        _assert_g3_g4_base_backend(
            backend_report,
            protocol=context.protocol,
            test_runtime=test_runtime,
        )
        g3_path = attempt / "g3_perception.predictions.jsonl"
        evaluate_perception_manifest(
            backend=backend,
            protocol=context.protocol,
            manifest_path=prepared / "public" / "manifests" / "perception.jsonl",
            public_root=prepared / "public",
            prompt_path=project_root
            / str(context.protocol["prompts"]["perception"]),
            output_path=g3_path,
        )
        g4_cal = attempt / "g4_calibration.predictions.jsonl"
        g4_dev = attempt / "g4_dev.predictions.jsonl"
        for split, output in (("calibration", g4_cal), ("dev", g4_dev)):
            evaluate_oracle_manifest(
                backend=backend,
                protocol=context.protocol,
                manifest_path=prepared / "controls" / "oracle" / f"{split}.jsonl",
                prompt_path=project_root
                / str(context.protocol["prompts"]["rule_oracle"]),
                output_path=output,
                seed=None,
            )
        attestation = attempt / "g0_g4_attestation.json"
        result = write_gate_attestation(
            output_path=attestation,
            protocol=context.protocol,
            prepared_root=prepared,
            model_lock_dir=_model_lock_dir(context),
            g3_predictions_path=g3_path,
            g4_calibration_predictions_path=g4_cal,
            g4_dev_predictions_path=g4_dev,
            allow_test_backend=test_runtime,
        )
        runtime_report = _write_report(
            attempt / "backend_report.json",
            {
                **dict(backend_report),
                "model_assets_revalidated": True,
            },
        )
        del backend
        active.cleanup()
        return StageOutcome(
            {"g0_g4_attestation": attestation, "backend_report": runtime_report},
            details={
                "status": "PASS",
                "recomputed": result.recomputed_report,
            },
            state_updates={
                "gates_attestation": str(attestation.resolve()),
                "gate_evidence": {
                    **{
                        name: str(path)
                        for name, path in result.evidence_paths.items()
                    },
                    "g3_g4_backend_report": str(runtime_report.resolve()),
                },
            },
            input_hashes=_input_hashes(
                context,
                environment_lock=Path(
                    str(context.shared["environment_lock_path"])
                ).resolve(strict=True),
                model_asset_manifest=_model_lock_dir(context)
                / "model_asset_manifest.json",
            ),
        )

    def freeze_release(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "FREEZE_RELEASE")
        prepared = _prepared(context)
        locks = _model_lock_dir(context)
        _assert_preparation_environment(
            context=context,
            runtime=active,
        )
        asset_validation = dict(
            active.validate_model_assets(
                protocol=context.protocol,
                server=context.server,
                manifest_path=locks / "model_asset_manifest.json",
            )
        )
        if asset_validation.get("status", "PASS") != "PASS":
            raise StageBlocked("model assets changed before release freeze")
        initial = dict(context.shared["scientific_input_hashes"])
        raw_source_paths = context.shared.get("scientific_source_paths")
        if not isinstance(raw_source_paths, Mapping):
            raise StageBlocked(
                "preparation shared state has no bound scientific source paths"
            )
        if set(raw_source_paths) != set(initial):
            raise StageBlocked(
                "scientific source path mapping differs from preparation hashes"
            )
        provenance = context.protocol.get("provenance")
        if not isinstance(provenance, Mapping):
            raise StageBlocked("protocol provenance is missing before release freeze")
        provenance_label = provenance.get("decision_record")
        provenance_hash = provenance.get("decision_record_sha256")
        if (
            not isinstance(provenance_label, str)
            or not isinstance(provenance_hash, str)
            or initial.get(provenance_label) != provenance_hash
            or provenance_label not in raw_source_paths
        ):
            raise StageBlocked(
                "protocol-bound provenance is missing before release freeze"
            )
        sources: dict[str, Path] = {}
        for label, expected_hash in sorted(initial.items()):
            raw_source = raw_source_paths[label]
            if not isinstance(raw_source, str) or not Path(raw_source).is_absolute():
                raise StageBlocked(
                    f"scientific source path is not normalized absolute: {label}"
                )
            source = Path(raw_source).resolve(strict=True)
            if str(source) != raw_source:
                raise StageBlocked(
                    f"scientific source path changed after normalization: {label}"
                )
            if sha256_file(source) != expected_hash:
                raise StageBlocked(f"scientific source changed before freeze: {label}")
            sources[label] = source
        attestation = Path(str(context.shared["gates_attestation"])).resolve(
            strict=True
        )
        sources["gates/G0_G4_attestation.json"] = attestation
        for name, raw in dict(context.shared["gate_evidence"]).items():
            path = Path(str(raw)).resolve(strict=True)
            sources[f"gates/evidence/{name}/{path.name}"] = path
        environment_path = Path(
            str(context.shared["environment_lock_path"])
        ).resolve(strict=True)
        sources["environment/environment_lock.json"] = environment_path
        compatibility_report = locks / "compatibility_report.json"
        sources["model/compatibility_report.json"] = (
            compatibility_report.resolve(strict=True)
        )

        preparation_order = split_formal_order(context.protocol)[0]
        prep_store = RunArtifacts(
            root=context.phase_root,
            protocol_id=str(context.protocol["protocol_id"]),
            release_signature=context.phase_root.name,
            formal_order=preparation_order,
        )
        completed_before_freeze = prep_store.completed_stages()
        if completed_before_freeze != preparation_order[:-1]:
            raise StageBlocked(
                "preparation receipts are incomplete before release freeze"
            )
        binding_path = attempt / "preparation_phase_binding.json"
        _write_report(
            binding_path,
            {
                "schema_version": 1,
                "protocol_id": context.protocol["protocol_id"],
                "phase_root": str(context.phase_root.resolve(strict=True)),
                "preparation_signature": context.phase_root.name,
                "ordered_stages": list(preparation_order),
                "completed_receipts_before_freeze": [
                    {
                        "stage": stage,
                        "path": str(
                            prep_store.receipt_path(stage).resolve(strict=True)
                        ),
                        "sha256": sha256_file(
                            prep_store.receipt_path(stage)
                        ),
                    }
                    for stage in completed_before_freeze
                ],
            },
        )
        sources["preparation/phase_binding.json"] = binding_path
        if test_runtime:
            marker = attempt / "TEST_ONLY_RELEASE.json"
            _write_report(
                marker,
                {
                    "schema_version": 1,
                    "test_only": True,
                    "production_claims_forbidden": True,
                    "reason": "injected RuntimeHooks",
                },
            )
            sources["test_only/runtime_marker.json"] = marker
        scientific = {label: sha256_file(path) for label, path in sources.items()}
        release_path = attempt / "release_lock.json"
        release = create_release_lock(
            path=release_path,
            protocol=context.protocol,
            protocol_path=context.protocol_path,
            scientific_input_hashes=scientific,
            scientific_source_paths=sources,
            prepared_manifest_path=prepared
            / "manifests"
            / "dataset_manifest.json",
            artifact_manifest_path=prepared
            / "manifests"
            / "artifact_manifest.json",
            lora_target_lock_path=locks / "lora_target_lock.json",
            processor_interface_lock_path=locks
            / "processor_interface_lock.json",
            model_asset_manifest_path=locks / "model_asset_manifest.json",
        )
        return StageOutcome(
            {"release_lock": release_path},
            details={
                "status": "PASS",
                "release_signature": release["release_signature"],
                "test_only": test_runtime,
            },
            state_updates={
                "release_lock_path": str(release_path.resolve()),
                "release_signature": release["release_signature"],
            },
            input_hashes=_input_hashes(
                context,
                gates_attestation=attestation,
            ),
        )

    def stage_a(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "STAGE_A_FROZEN")
        _, scores, diagnostics = _evaluate_panel(
            context=context,
            runtime=active,
            output_dir=attempt / "panel",
            adapter_path=None,
            seed=None,
            include_rule_use=True,
        )
        audit = diagnostics["backend"].get("parameter_audit", {})
        if (
            diagnostics["backend"].get("adapter_path") is not None
            or audit.get("trainable_parameter_numel") != 0
            or audit.get("adapter_or_lora_parameter_tensor_count") != 0
        ):
            raise StageBlocked("Stage A is not a clean, fully frozen base")
        summary = {
            "status": "PASS",
            "scores": {name: score.to_dict() for name, score in scores.items()},
            "diagnostics": diagnostics,
        }
        path = _write_report(attempt / "stage_a_summary.json", summary)
        return StageOutcome(
            {"stage_a_artifacts": attempt},
            details={"status": "PASS"},
            state_updates={
                "stage_a_summary": str(path.resolve()),
                "stage_a_panel": str((attempt / "panel").resolve()),
            },
            input_hashes=_input_hashes(context),
        )

    def g5(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "G5")
        prepared = _prepared(context)
        selection = read_json(
            prepared / "trainer_only" / "g5_tiny_selection.json"
        )
        selected_ids = set(selection["episode_ids"])
        public_rows = [
            row
            for row in read_jsonl(
                prepared / "public" / "manifests" / "train.jsonl"
            )
            if row["episode_id"] in selected_ids
        ]
        tiny_manifest = attempt / "g5_public.jsonl"
        write_jsonl(tiny_manifest, public_rows)
        examples = _training_examples(context, split="train", tiny=True)
        loaded = active.load_clean_training_model(
            protocol=context.protocol, server=context.server
        )
        clean_audit = _validate_clean_training_model(
            context=context,
            runtime=active,
            loaded=loaded,
        )
        target = read_json(_model_lock_dir(context) / "lora_target_lock.json")
        callback = _validation_callback(
            context=context,
            runtime=active,
            loaded=loaded,
            examples=examples,
            split="train",
            public_manifest=tiny_manifest,
            labels=prepared / "trainer_only" / "g5_tiny_labels.jsonl",
            output_root=attempt / "validation",
            seed=int(context.protocol["gates"]["G5"]["seed"]),
        )
        training_root = attempt / f"seed-{int(context.protocol['gates']['G5']['seed'])}"
        result = active.train_seed(
            loaded=loaded,
            protocol=context.protocol,
            target_lock=target,
            train_examples=examples,
            output_root=training_root,
            seed=int(context.protocol["gates"]["G5"]["seed"]),
            micro_batch_size=int(context.server["runtime"]["micro_batch_size"]),
            gradient_accumulation_steps=int(
                context.server["runtime"]["gradient_accumulation_steps"]
            ),
            gradient_checkpointing=bool(
                context.server["runtime"]["gradient_checkpointing"]
            ),
            evaluation_callback=callback,
        )
        training_audit = validate_training_result_against_protocol(
            result=result,
            protocol=context.protocol,
            target_lock=target,
            train_examples=examples,
            output_root=training_root,
            seed=int(context.protocol["gates"]["G5"]["seed"]),
            micro_batch_size=int(
                context.server["runtime"]["micro_batch_size"]
            ),
            gradient_accumulation_steps=int(
                context.server["runtime"]["gradient_accumulation_steps"]
            ),
            gradient_checkpointing=bool(
                context.server["runtime"]["gradient_checkpointing"]
            ),
            allow_test_contract=test_runtime,
        )

        def reloaded(checkpoint: Path) -> ValidationSnapshot:
            backend = active.load_backend(
                protocol=context.protocol,
                server=context.server,
                adapter_path=checkpoint,
            )
            _release_runtime_validation(
                context=context,
                runtime=active,
                backend=backend,
                adapter_path=checkpoint,
            )
            path = attempt / "reload.predictions.jsonl"
            evaluate_public_manifest(
                backend=backend,
                protocol=context.protocol,
                manifest_path=tiny_manifest,
                public_root=prepared / "public",
                prompt_path=project_root
                / str(context.protocol["prompts"]["rule_rgb"]),
                output_path=path,
                condition="normal_rgb",
                seed=int(context.protocol["gates"]["G5"]["seed"]),
                allow_external_manifest=True,
            )
            score = score_rule_predictions(
                prediction_rows=read_jsonl(path),
                label_rows=read_jsonl(
                    prepared / "trainer_only" / "g5_tiny_labels.jsonl"
                ),
                scorer_rows=[
                    row
                    for row in read_jsonl(
                        prepared
                        / "scorer_only"
                        / "episodes"
                        / "train.jsonl"
                    )
                    if row["episode_id"] in selected_ids
                ],
                expected_condition="normal_rgb",
                expected_seed=int(context.protocol["gates"]["G5"]["seed"]),
                probe_evaluator=_probe_evaluator(prepared, "train"),
            )
            return ValidationSnapshot(
                checkpoint_path=str(checkpoint),
                step=int(checkpoint.name.rsplit("-", 1)[1]),
                parse_count=score.parse_count,
                exact_count=score.exact_count,
                total=score.total,
                private_probe_accuracy=score.private_probe_accuracy,
                completion_loss=next(
                    row.completion_loss
                    for row in result.evaluations
                    if row.checkpoint_path == str(checkpoint)
                ),
            )

        gate = verify_tiny_overfit(
            protocol=context.protocol,
            training_result=result,
            reloaded_evaluation=reloaded,
        )
        del loaded
        active.cleanup()
        if gate["status"] != "COMPLETED":
            _write_report(attempt / "g5_result.json", gate)
            raise StageBlocked(str(gate["reason"]))
        path = _write_report(attempt / "g5_result.json", gate)
        return StageOutcome(
            {"g5_artifacts": attempt},
            details={
                "status": "PASS",
                "selected_step": gate["selected_step"],
                "clean_base": clean_audit,
                "training_result_audit": training_audit,
            },
            state_updates={"g5_result": str(path.resolve())},
            input_hashes=_input_hashes(context),
        )

    def stage_b(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "STAGE_B_LORA")
        prepared = _prepared(context)
        train_examples = _training_examples(context, split="train")
        dev_examples = _training_examples(context, split="dev")
        target_path = _model_lock_dir(context) / "lora_target_lock.json"
        target = read_json(target_path)
        results: dict[int, Path] = {}
        training_audits: dict[str, Mapping[str, Any]] = {}
        for seed in (int(value) for value in context.protocol["lora"]["seeds"]):
            loaded = active.load_clean_training_model(
                protocol=context.protocol, server=context.server
            )
            _validate_clean_training_model(
                context=context,
                runtime=active,
                loaded=loaded,
            )
            seed_root = attempt / f"seed-{seed}"
            callback = _validation_callback(
                context=context,
                runtime=active,
                loaded=loaded,
                examples=dev_examples,
                split="dev",
                public_manifest=prepared
                / "public"
                / "manifests"
                / "dev.jsonl",
                labels=prepared / "trainer_only" / "labels" / "dev.jsonl",
                output_root=attempt / f"dev-validation-{seed}",
                seed=seed,
            )
            result = active.train_seed(
                loaded=loaded,
                protocol=context.protocol,
                target_lock=target,
                train_examples=train_examples,
                output_root=seed_root,
                seed=seed,
                micro_batch_size=int(
                    context.server["runtime"]["micro_batch_size"]
                ),
                gradient_accumulation_steps=int(
                    context.server["runtime"]["gradient_accumulation_steps"]
                ),
                gradient_checkpointing=bool(
                    context.server["runtime"]["gradient_checkpointing"]
                ),
                evaluation_callback=callback,
            )
            training_audits[str(seed)] = (
                validate_training_result_against_protocol(
                    result=result,
                    protocol=context.protocol,
                    target_lock=target,
                    train_examples=train_examples,
                    output_root=seed_root,
                    seed=seed,
                    micro_batch_size=int(
                        context.server["runtime"]["micro_batch_size"]
                    ),
                    gradient_accumulation_steps=int(
                        context.server["runtime"][
                            "gradient_accumulation_steps"
                        ]
                    ),
                    gradient_checkpointing=bool(
                        context.server["runtime"]["gradient_checkpointing"]
                    ),
                    allow_test_contract=test_runtime,
                )
            )
            results[seed] = seed_root / "training_result.json"
            del loaded
            active.cleanup()
        selected_path = attempt / "selected_checkpoints_manifest.json"
        manifest = write_selected_checkpoints_manifest(
            selected_path,
            protocol=context.protocol,
            training_result_paths=results,
            target_lock_path=target_path,
        )
        validate_selected_checkpoints_manifest(
            selected_path,
            protocol=context.protocol,
            target_lock_path=target_path,
        )
        return StageOutcome(
            {"stage_b_artifacts": attempt},
            details={
                "status": "PASS",
                "seeds": [row["seed"] for row in manifest["checkpoints"]],
                "training_result_audits": training_audits,
            },
            state_updates={
                "selected_checkpoints_manifest": str(selected_path.resolve())
            },
            input_hashes=_input_hashes(context),
        )

    def final_evaluation(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "FINAL_EVALUATION")
        prepared = _prepared(context)
        stage_a_panel = Path(str(context.shared["stage_a_panel"])).resolve(strict=True)
        frozen_scores = {
            condition: _score_rule_file(
                prepared=prepared,
                split="final",
                prediction_path=stage_a_panel / f"{condition}.predictions.jsonl",
                condition=condition,
                seed=None,
            )
            for condition in context.protocol["controls"]["conditions"]
        }
        selected_path = Path(
            str(context.shared["selected_checkpoints_manifest"])
        ).resolve(strict=True)
        selected = validate_selected_checkpoints_manifest(
            selected_path,
            protocol=context.protocol,
            target_lock_path=_model_lock_dir(context)
            / "lora_target_lock.json",
        )
        normal_scores: list[RuleScore] = []
        control_scores: list[dict[str, RuleScore]] = []
        diagnostics: dict[str, Any] = {}
        for seed in (int(value) for value in context.protocol["lora"]["seeds"]):
            adapter = selected_adapter_path(selected, seed=seed)
            _, scores, diagnostic = _evaluate_panel(
                context=context,
                runtime=active,
                output_dir=attempt / f"seed-{seed}",
                adapter_path=adapter,
                seed=seed,
                include_rule_use=True,
            )
            normal_scores.append(scores.pop("normal_rgb"))
            control_scores.append(scores)
            diagnostics[str(seed)] = diagnostic
        baseline = {
            row.episode_id: row.exact
            for row in frozen_scores["normal_rgb"].per_episode
        }
        candidates = [
            {row.episode_id: row.exact for row in score.per_episode}
            for score in normal_scores
        ]
        groups = {
            row.episode_id: row.scenario_group_id
            for row in frozen_scores["normal_rgb"].per_episode
        }
        statistics = context.protocol["statistics"]
        bootstrap = paired_group_bootstrap_mean_candidate(
            baseline=baseline,
            candidates=candidates,
            episode_to_group=groups,
            replicates=int(statistics["bootstrap_replicates"]),
            seed=int(statistics["bootstrap_seed"]),
            confidence_level=float(statistics["confidence_level"]),
        )
        per_seed: list[PairedBootstrap] = [
            paired_group_bootstrap(
                baseline=baseline,
                candidate=candidate,
                episode_to_group=groups,
                replicates=int(statistics["bootstrap_replicates"]),
                seed=int(statistics["bootstrap_seed"]),
                confidence_level=float(statistics["confidence_level"]),
            )
            for candidate in candidates
        ]
        decision = classify_results(
            protocol=context.protocol,
            frozen=frozen_scores["normal_rgb"],
            frozen_controls={
                name: score
                for name, score in frozen_scores.items()
                if name != "normal_rgb"
            },
            lora_scores=normal_scores,
            lora_controls=control_scores,
            mean_exact_bootstrap=bootstrap,
            per_seed_exact_bootstraps=per_seed,
        )
        summary = {
            "schema_version": 1,
            "validity": {
                "g0_g4": "PASS",
                "g5": "PASS",
                "fixed_final_denominator": int(
                    context.protocol["metrics"]["fixed_final_denominator"]
                ),
                "all_six_conditions": True,
                "three_seed_panel": True,
            },
            "metrics": {
                "frozen": {
                    name: score.to_dict()
                    for name, score in frozen_scores.items()
                },
                "frozen_rule_use": read_json(
                    Path(str(context.shared["stage_a_summary"])).resolve(strict=True)
                )["diagnostics"]["rule_use"],
                "lora_normal": [score.to_dict() for score in normal_scores],
                "lora_controls": [
                    {name: score.to_dict() for name, score in panel.items()}
                    for panel in control_scores
                ],
                "rule_use": diagnostics,
                "bootstrap": bootstrap.to_dict(),
                "per_seed_bootstrap": [row.to_dict() for row in per_seed],
            },
            "decision": decision,
            "claim_boundary": context.protocol["claim_boundary"],
        }
        path = _write_report(attempt / "final_summary.json", summary)
        return StageOutcome(
            {"final_artifacts": attempt},
            details={
                "status": "PASS",
                "frozen_signal": decision["frozen_signal"],
                "lora_signal": decision["lora_signal"],
            },
            state_updates={"final_summary": str(path.resolve())},
            input_hashes=_input_hashes(context),
        )

    def report(context: StageContext) -> StageOutcome:
        attempt = _attempt_dir(context, "REPORT")
        final_summary = read_json(
            Path(str(context.shared["final_summary"])).resolve(strict=True)
        )
        formal_store = RunArtifacts(
            root=context.phase_root,
            protocol_id=str(context.protocol["protocol_id"]),
            release_signature=str(context.shared["release"]["release_signature"]),
            formal_order=split_formal_order(context.protocol)[1],
        )
        formal_receipts = tuple(
            receipt
            for stage in formal_store.completed_stages()
            if (receipt := formal_store.load_receipt(stage)) is not None
        )
        release_path = Path(str(context.shared["release_lock_path"])).resolve(
            strict=True
        )
        binding = _preparation_phase_binding(context)
        preparation_root = Path(str(binding["phase_root"])).resolve(strict=True)
        prep_store = RunArtifacts(
            root=preparation_root,
            protocol_id=str(context.protocol["protocol_id"]),
            release_signature=str(binding["preparation_signature"]),
            formal_order=split_formal_order(context.protocol)[0],
        )
        prep_store.verify_all_receipts()
        if prep_store.completed_stages() != split_formal_order(context.protocol)[0]:
            raise OrchestrationError("bound preparation phase is incomplete")
        freeze_receipt = prep_store.load_receipt("FREEZE_RELEASE")
        if freeze_receipt is None:
            raise OrchestrationError("bound preparation phase has no freeze receipt")
        release_record = freeze_receipt.output_records.get("release_lock")
        expected_relative = release_path.relative_to(preparation_root).as_posix()
        if (
            not isinstance(release_record, Mapping)
            or release_record.get("kind") != "file"
            or release_record.get("path") != expected_relative
            or release_record.get("sha256") != sha256_file(release_path)
        ):
            raise OrchestrationError(
                "FREEZE_RELEASE receipt does not bind the supplied release lock"
            )
        prep_receipts = tuple(
            receipt
            for stage in prep_store.completed_stages()
            if (receipt := prep_store.load_receipt(stage)) is not None
        )
        json_path, markdown_path = write_results_report(
            output_dir=attempt,
            protocol=context.protocol,
            run_manifest=read_json(context.phase_root / "run_manifest.json"),
            receipts=formal_receipts,
            result_summary=final_summary,
            preparation_receipts=prep_receipts,
            report_stage_in_progress=True,
        )
        return StageOutcome(
            {"report_artifacts": attempt},
            details={
                "status": "PASS",
                "json": str(json_path),
                "markdown": str(markdown_path),
            },
            input_hashes=_input_hashes(
                context,
                final_summary=Path(str(context.shared["final_summary"])),
            ),
        )

    handlers: dict[str, StageHandler] = {
        "STATIC_CHECKS": static_checks,
        "SERVER_PREFLIGHT": server_preflight,
        "MODEL_COMPATIBILITY": model_compatibility,
        "PREPARE_DATA": prepare_data,
        "G0_G2": g0_g2,
        "G3_G4": g3_g4,
        "FREEZE_RELEASE": freeze_release,
        "STAGE_A_FROZEN": stage_a,
        "G5": g5,
        "STAGE_B_LORA": stage_b,
        "FINAL_EVALUATION": final_evaluation,
        "REPORT": report,
    }
    assert_handler_coverage(protocol, handlers)
    if set(STAGE_ARTIFACT_CONTRACTS) != set(handlers):
        raise OrchestrationError("reference artifact contracts do not cover all stages")
    return handlers


def build_handlers(
    *,
    protocol: Mapping[str, Any],
    server: Mapping[str, Any],
    project_root: Path,
) -> Mapping[str, StageHandler]:
    """Factory consumed by ``run-phase --adapter module:function``."""

    return build_reference_handlers(
        protocol=protocol,
        server=server,
        project_root=project_root,
    )


def _run_injection_smoke(request_path: Path, output_path: Path) -> None:
    """Child-process entry: inject exact LoRA targets, never build an optimizer."""

    request = read_json(request_path.resolve(strict=True))
    if set(request) != {
        "schema_version",
        "protocol",
        "server",
        "target_lock_path",
    } or request["schema_version"] != 1:
        raise ValueError("injection smoke request schema changed")
    protocol = request["protocol"]
    server = request["server"]
    if not isinstance(protocol, dict) or not isinstance(server, dict):
        raise TypeError("injection smoke protocol/server must be objects")
    validate_protocol(protocol)
    validate_server_config(server, protocol)
    target_path = Path(str(request["target_lock_path"])).resolve(strict=True)
    target = read_json(target_path)
    loaded = load_huggingface_model(
        protocol=protocol,
        cache_dir=Path(str(server["model_cache_dir"])),
        local_files_only=True,
        device=_device(server),
        attention_implementation=str(
            server["runtime"]["attention_implementation"]
        ),
    )
    clean = assert_clean_base_model(loaded)
    _, trainable = inject_locked_lora(
        loaded=loaded,
        protocol=protocol,
        target_lock=target,
    )
    atomic_write_json(
        output_path,
        {
            "status": "PASS",
            "child_pid": os.getpid(),
            "parent_pid": os.getppid(),
            "clean_base_before_injection": clean,
            "trainable_contract": trainable,
            "target_lock_sha256": sha256_file(target_path),
            "optimizer_created": False,
        },
    )


def _module_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Private one-use subprocess for MODEL_COMPATIBILITY"
    )
    parser.add_argument("--injection-smoke-request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        _run_injection_smoke(args.injection_smoke_request, args.output)
    except BaseException as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_module_main())
