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
import math
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .artifacts import (
    RunArtifacts,
    StageReceipt,
    atomic_write_json,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_jsonl,
)
from .audits import audit_prepared_tree
from .contracts import (
    CANONICAL_RULE_COMPLETIONS,
    Action,
    Color,
    Position,
    RuleConfig,
    WorldSpec,
    WorldState,
)
from .dataset import materialize_final_condition, prepare_dataset
from .evaluation import (
    PERCEPTION_COMPLETIONS,
    TEMPORAL_COMPLETIONS,
    build_rgb_messages,
    evaluate_paired_request_block,
    evaluate_oracle_manifest,
    evaluate_perception_manifest,
    evaluate_public_manifest,
    evaluate_rule_use_subset,
    evaluate_temporal_manifest,
    load_oracle_manifest,
    load_public_manifest,
    requests_from_oracle_rows,
    requests_from_public_rows,
)
from .gate_validation import validate_and_recompute_gates, write_gate_attestation
from .model_backend import (
    BackendError,
    HuggingFaceQwenBackend,
    LoadedModel,
    ModelBackend,
    GenerationRequest,
    assert_clean_base_model,
    cuda_probe,
    dependency_probe,
    finite_completion_constraint,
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
from .protocol import (
    generation_budget,
    reasoning_generation_budget,
    sha256_file as protocol_sha256_file,
)
from .protocol import validate_protocol, validate_server_config
from .reporting import write_results_report
from .scoring import (
    PairedBootstrap,
    RuleScore,
    classify_results,
    classify_thinking_ablation,
    paired_group_bootstrap,
    paired_group_bootstrap_mean_candidate,
    score_rule_predictions,
    score_rule_use_predictions,
    strongest_negative_control,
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
    "G3_G4": (
        "g3_predictions",
        "g3t_predictions",
        "g4_calibration_predictions",
        "g4_dev_predictions",
        "g0_g4_attestation",
        "backend_report",
    ),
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
        finite_output_contracts: dict[str, Any] = {}
        for task, completions in (
            ("rule_inference", CANONICAL_RULE_COMPLETIONS),
            ("perception", PERCEPTION_COMPLETIONS),
            ("temporal", TEMPORAL_COMPLETIONS),
        ):
            _, finite_report = finite_completion_constraint(
                processor=loaded.processor,
                allowed_completions=completions,
                prompt_tokens=0,
                max_new_tokens=generation_budget(protocol, task),
            )
            finite_output_contracts[task] = finite_report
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
        compatibility_messages = build_rgb_messages(
            prompt_text=(
                "This is a constrained-decoding interface smoke only. "
                "Return exactly one allowed canonical rule object; "
                "semantic correctness is not scored."
            ),
            frame_paths=tuple(str(probe_path) for _ in range(maximum_frames)),
            actions=tuple("INTERACT" for _ in range(maximum_actions)),
        )
        mode_reports: dict[str, Any] = {}
        for thinking_mode in protocol["decoding"]["frozen_rule_inference_modes"]:
            generation = compatibility_backend.generate(
                GenerationRequest(
                    request_id=(
                        "model_compatibility.maximum_history_bf16."
                        f"thinking_{thinking_mode}"
                    ),
                    messages=compatibility_messages,
                    max_new_tokens=generation_budget(protocol, "rule_inference"),
                    thinking_mode=str(thinking_mode),
                    reasoning_max_new_tokens=(
                        reasoning_generation_budget(protocol, "rule_inference")
                        if thinking_mode == "on"
                        else None
                    ),
                    allowed_completions=CANONICAL_RULE_COMPLETIONS,
                    do_sample=False,
                    num_beams=1,
                )
            )
            output_contract = generation.metadata.get("output_contract")
            expected_mode = (
                "thinking_then_finite_choice"
                if thinking_mode == "on"
                else "finite_choice"
            )
            if (
                not isinstance(output_contract, Mapping)
                or output_contract.get("mode") != expected_mode
                or output_contract.get("thinking_mode") != thinking_mode
                or output_contract.get("choice_count")
                != len(CANONICAL_RULE_COMPLETIONS)
                or (
                    thinking_mode == "on"
                    and output_contract.get("reasoning_closed") is not True
                )
                or generation.raw_text not in CANONICAL_RULE_COMPLETIONS
            ):
                raise StageBlocked(
                    "maximum-history compatibility generation did not exercise "
                    f"the registered thinking_{thinking_mode} route"
                )
            mode_reports[str(thinking_mode)] = {
                "request_sha256": generation.request_sha256,
                "completion_sha256": generation.completion_sha256,
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "backend": generation.backend,
                "metadata": generation.metadata,
            }
        forward_report = {
            "thinking_modes": mode_reports,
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
            "finite_output_contracts": finite_output_contracts,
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


def _stage_a_thinking_inference(
    *,
    protocol: Mapping[str, Any],
    scores_by_mode: Mapping[str, Mapping[str, RuleScore]],
) -> dict[str, Any]:
    """Compute the frozen thinking contrast before any optimizer may run."""

    if set(scores_by_mode) != {"off", "on"}:
        raise OrchestrationError("thinking inference requires exactly off/on panels")
    expected_conditions = set(protocol["controls"]["conditions"])
    for mode in ("off", "on"):
        if set(scores_by_mode[mode]) != expected_conditions:
            raise OrchestrationError(
                f"thinking inference {mode} panel differs from frozen conditions"
            )
    off_normal = scores_by_mode["off"]["normal_rgb"]
    on_normal = scores_by_mode["on"]["normal_rgb"]
    off_by_id = {row.episode_id: row for row in off_normal.per_episode}
    on_by_id = {row.episode_id: row for row in on_normal.per_episode}
    if set(off_by_id) != set(on_by_id):
        raise OrchestrationError("thinking panels have different episode identities")
    episode_to_group = {
        episode_id: row.scenario_group_id
        for episode_id, row in off_by_id.items()
    }
    if any(
        on_by_id[episode_id].scenario_group_id != group
        for episode_id, group in episode_to_group.items()
    ):
        raise OrchestrationError("thinking panels have different group identities")
    off_exact = {
        episode_id: row.exact for episode_id, row in off_by_id.items()
    }
    on_exact = {
        episode_id: on_by_id[episode_id].exact for episode_id in off_by_id
    }
    statistics = protocol["statistics"]
    bootstrap_kwargs = {
        "episode_to_group": episode_to_group,
        "replicates": int(statistics["bootstrap_replicates"]),
        "seed": int(statistics["bootstrap_seed"]),
        "confidence_level": float(statistics["confidence_level"]),
    }
    on_minus_off = paired_group_bootstrap(
        baseline=off_exact,
        candidate=on_exact,
        **bootstrap_kwargs,
    )
    off_controls = {
        name: score
        for name, score in scores_by_mode["off"].items()
        if name != "normal_rgb"
    }
    strongest_off_name, strongest_off_exact = strongest_negative_control(
        off_controls,
        eligible=protocol["controls"][
            "causal_negative_controls_for_signal_gate"
        ],
    )
    strongest_off_by_id = {
        row.episode_id: row.exact
        for row in off_controls[strongest_off_name].per_episode
    }
    if set(strongest_off_by_id) != set(off_exact):
        raise OrchestrationError(
            "frozen-off negative control has a different episode denominator"
        )
    zero = {episode_id: 0.0 for episode_id in off_exact}
    frozen_exact_interval = paired_group_bootstrap(
        baseline=zero,
        candidate=off_exact,
        **bootstrap_kwargs,
    )
    frozen_control_margin_interval = paired_group_bootstrap(
        baseline=strongest_off_by_id,
        candidate=off_exact,
        **bootstrap_kwargs,
    )
    frozen_rule = protocol["metrics"]["frozen_signal"]
    frozen_margin = off_normal.exact_match - strongest_off_exact
    frozen_signal = (
        off_normal.exact_match
        >= float(frozen_rule["minimum_exact_match"])
        and frozen_margin
        >= float(
            frozen_rule[
                "minimum_margin_over_strongest_causal_negative_control"
            ]
        )
        and (
            protocol["statistics"].get(
                "require_paired_control_margin_interval"
            )
            is not True
            or frozen_control_margin_interval.lower > 0.0
        )
    )
    ceiling_effect = off_normal.exact_match >= float(
        protocol["metrics"]["ceiling_effect_threshold"]
    )
    on_controls = {
        name: score
        for name, score in scores_by_mode["on"].items()
        if name != "normal_rgb"
    }
    strongest_name, strongest_exact = strongest_negative_control(
        on_controls,
        eligible=protocol["controls"][
            "causal_negative_controls_for_signal_gate"
        ],
    )
    strongest_by_id = {
        row.episode_id: row.exact
        for row in on_controls[strongest_name].per_episode
    }
    if set(strongest_by_id) != set(on_exact):
        raise OrchestrationError(
            "thinking negative control has a different episode denominator"
        )
    control_margin = paired_group_bootstrap(
        baseline=strongest_by_id,
        candidate=on_exact,
        **bootstrap_kwargs,
    )
    decision = classify_thinking_ablation(
        protocol=protocol,
        off_exact_match=off_normal.exact_match,
        on_exact_match=on_normal.exact_match,
        strongest_negative_control_name=strongest_name,
        strongest_negative_control_exact_match=strongest_exact,
        on_minus_off_bootstrap=on_minus_off,
        on_control_margin_bootstrap=control_margin,
    )
    return {
        "status": "PASS",
        "computed_before_optimizer": True,
        "frozen_off": {
            "signal": frozen_signal,
            "ceiling_effect": ceiling_effect,
            "exact_match": off_normal.exact_match,
            "strongest_negative_control": strongest_off_name,
            "strongest_negative_control_exact_match": strongest_off_exact,
            "margin": frozen_margin,
            "exact_group_bootstrap": frozen_exact_interval.to_dict(),
            "paired_strongest_control_margin_bootstrap": (
                frozen_control_margin_interval.to_dict()
            ),
        },
        "contrast": "frozen_normal_rgb_thinking_on_minus_off",
        "off_exact_match": off_normal.exact_match,
        "on_exact_match": on_normal.exact_match,
        "on_minus_off_paired_group_bootstrap": on_minus_off.to_dict(),
        "strongest_on_causal_negative_control": strongest_name,
        "strongest_on_causal_negative_control_exact_match": strongest_exact,
        "on_control_margin_paired_group_bootstrap": control_margin.to_dict(),
        "decision": decision,
    }


def _write_g5_blocked_frozen_report(
    *,
    context: StageContext,
    attempt: Path,
    gate: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Preserve the valid frozen result when G5 blocks all LoRA claims."""

    stage_a_path = Path(
        str(context.shared["stage_a_summary"])
    ).resolve(strict=True)
    stage_a = read_json(stage_a_path)
    if (
        stage_a.get("status") != "PASS"
        or not isinstance(stage_a.get("scores"), Mapping)
        or set(stage_a["scores"]) != {"off", "on"}
        or not isinstance(stage_a.get("diagnostics"), Mapping)
        or not isinstance(stage_a.get("comparison_contract"), Mapping)
        or not isinstance(stage_a.get("thinking_inference"), Mapping)
        or not isinstance(stage_a.get("execution_order"), str)
    ):
        raise OrchestrationError(
            "cannot publish a G5-blocked report without a complete Stage A summary"
        )
    gate_value = dict(gate)
    if gate_value.get("status") == "COMPLETED":
        raise OrchestrationError("G5-blocked report received a passing gate")
    summary = {
        "schema_version": 1,
        "status": "PARTIAL_G5_BLOCKED",
        "validity": {
            "g0_g4": "PASS",
            "stage_a_frozen": "PASS",
            "g5": "FAIL",
            "stage_b_lora": "NOT_RUN",
            "lora_comparison_established": False,
        },
        "metrics": {
            "frozen": dict(stage_a["scores"]),
            "stage_a_diagnostics": dict(stage_a["diagnostics"]),
            "stage_a_comparison_contract": dict(
                stage_a["comparison_contract"]
            ),
            "thinking_inference": dict(stage_a["thinking_inference"]),
            "stage_a_execution_order": stage_a["execution_order"],
        },
        "decision": {
            "frozen_result_retained": True,
            "lora_result": "NOT_ESTABLISHED",
            "reason": str(gate_value.get("reason", "G5 did not pass")),
            "g5": gate_value,
        },
        "claim_boundary": context.protocol["claim_boundary"],
        "source_evidence": {
            "stage_a_summary": {
                "path": str(stage_a_path),
                "sha256": sha256_file(stage_a_path),
            },
            "stage_a_execution_order": {
                "path": str(
                    Path(str(stage_a["execution_order"])).resolve(strict=True)
                ),
                "sha256": sha256_file(
                    Path(str(stage_a["execution_order"])).resolve(strict=True)
                ),
            },
            "g5_result": {
                "path": str((attempt / "g5_result.json").resolve(strict=True)),
                "sha256": sha256_file(attempt / "g5_result.json"),
            },
        },
    }
    formal_store = RunArtifacts(
        root=context.phase_root,
        protocol_id=str(context.protocol["protocol_id"]),
        release_signature=str(context.shared["release"]["release_signature"]),
        formal_order=split_formal_order(context.protocol)[1],
    )
    receipts = tuple(
        receipt
        for stage in formal_store.completed_stages()
        if (receipt := formal_store.load_receipt(stage)) is not None
    )
    return write_results_report(
        output_dir=attempt / "frozen_only_report",
        protocol=context.protocol,
        run_manifest=read_json(context.phase_root / "run_manifest.json"),
        receipts=receipts,
        result_summary=summary,
    )


def _stage_b_training_report(
    *,
    selected: Mapping[str, Any],
    selected_path: Path,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Summarize only fields already bound by the selected-checkpoint manifest."""

    expected_seeds = tuple(int(seed) for seed in protocol["lora"]["seeds"])
    records = selected.get("checkpoints")
    if not isinstance(records, list) or tuple(
        record.get("seed") for record in records if isinstance(record, Mapping)
    ) != expected_seeds:
        raise OrchestrationError(
            "selected checkpoints are not in the frozen seed order"
        )
    seed_rows: list[dict[str, Any]] = []
    for record in records:
        training_record = record.get("training_result")
        if not isinstance(training_record, Mapping):
            raise OrchestrationError("selected checkpoint lost its training result")
        result_path = Path(str(training_record.get("path", ""))).resolve(
            strict=True
        )
        if sha256_file(result_path) != training_record.get("sha256"):
            raise OrchestrationError("selected training-result hash changed")
        result = read_json(result_path)
        selected_step = record.get("best_step")
        evaluations = result.get("evaluations")
        if not isinstance(evaluations, list):
            raise OrchestrationError("training result evaluations are malformed")
        selected_rows = [
            row
            for row in evaluations
            if isinstance(row, Mapping) and row.get("step") == selected_step
        ]
        if len(selected_rows) != 1:
            raise OrchestrationError(
                "selected step is not unique in its training evaluations"
            )
        chosen = selected_rows[0]
        total = chosen.get("total")
        exact_count = chosen.get("exact_count")
        if (
            isinstance(total, bool)
            or not isinstance(total, int)
            or total <= 0
            or isinstance(exact_count, bool)
            or not isinstance(exact_count, int)
            or not 0 <= exact_count <= total
        ):
            raise OrchestrationError("selected dev exact evidence is malformed")
        seed_rows.append(
            {
                "seed": record["seed"],
                "optimizer_steps": result["optimizer_steps"],
                "selected_step": selected_step,
                "selected_dev": {
                    "parse_count": chosen["parse_count"],
                    "exact_count": exact_count,
                    "denominator": total,
                    "exact_match": exact_count / total,
                    "private_probe_accuracy": chosen[
                        "private_probe_accuracy"
                    ],
                    "completion_loss": chosen["completion_loss"],
                },
                "checkpoint_tie_breakers": list(
                    protocol["lora"]["checkpoint_tie_breakers"]
                ),
                "data_order_sha256": result["data_order_sha256"],
                "trainable_contract": result["trainable_contract"],
                "optimizer_contract": result["optimizer_contract"],
                "training_result": {
                    "path": str(result_path),
                    "sha256": training_record["sha256"],
                },
                "adapter": dict(record["adapter"]),
            }
        )
    return {
        "selected_checkpoints_manifest": {
            "path": str(selected_path.resolve(strict=True)),
            "sha256": sha256_file(selected_path),
        },
        "lora_target_lock": dict(selected["lora_target_lock"]),
        "selection_primary_metric": protocol["lora"][
            "checkpoint_primary_metric"
        ],
        "selection_tie_breakers": list(
            protocol["lora"]["checkpoint_tie_breakers"]
        ),
        "seed_count": len(seed_rows),
        "seeds": seed_rows,
        "resource_telemetry": {
            "scientific_decision_input": False,
            "source": "outer scheduler/runtime logs",
            "status": "NOT_RECORDED_IN_TRAINING_RESULT",
        },
    }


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
                "injected test runtime must mark G3/G3T/G4 backend evidence test_only"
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
            "G3/G3T/G4 generation backend is not the exact clean frozen Qwen base"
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
    thinking_mode: str,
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
        expected_thinking_mode=thinking_mode,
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
    thinking_mode: str,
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
                thinking_mode=thinking_mode,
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
                thinking_mode=thinking_mode,
                allow_external_manifest=True,
            )
        predictions[str(condition)] = raw_path
        scores[str(condition)] = _score_rule_file(
            prepared=prepared,
            split="final",
            prediction_path=raw_path,
            condition=str(condition),
            seed=seed,
            thinking_mode=thinking_mode,
        )
        atomic_write_json(
            output_dir / f"{condition}.score.json",
            scores[str(condition)].to_dict(),
        )
    diagnostics: dict[str, Any] = {
        "backend": backend_report,
        "thinking_mode": thinking_mode,
    }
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


def _summarize_stage_a_generation(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_thinking_mode: str,
) -> dict[str, Any]:
    """Summarize attempts without changing the fixed scoring denominator."""

    if expected_thinking_mode not in {"off", "on"}:
        raise ValueError("Stage A generation summary has an invalid thinking mode")
    if not rows:
        raise ValueError("Stage A generation summary cannot be empty")

    failures: Counter[str] = Counter()
    prompt_tokens: list[int] = []
    answer_tokens: list[int] = []
    reasoning_tokens: list[int] = []
    full_generation_tokens: list[int] = []
    latency_seconds: list[float] = []
    peak_memory_bytes: list[int] = []
    reasoning_closed = 0
    budget_exhausted = 0

    def observed_nonnegative_int(value: Any, *, label: str) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Stage A {label} must be non-negative or null")
        return value

    def observed_nonnegative_number(value: Any, *, label: str) -> float | None:
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ValueError(f"Stage A {label} must be finite and non-negative")
        return float(value)

    for row in rows:
        if row.get("thinking_mode") != expected_thinking_mode:
            raise ValueError("Stage A generation summary mixes thinking modes")
        generation = row.get("generation")
        if not isinstance(generation, Mapping):
            raise ValueError("Stage A prediction has no generation record")
        metadata = generation.get("metadata")
        if not isinstance(metadata, Mapping):
            raise ValueError("Stage A generation metadata is not an object")
        failure = metadata.get("model_output_failure")
        if failure is not None and not isinstance(failure, Mapping):
            raise ValueError("Stage A model-output failure is not an object")

        prompt = observed_nonnegative_int(
            generation.get("prompt_tokens"),
            label="prompt token count",
        )
        answer = observed_nonnegative_int(
            generation.get("completion_tokens"),
            label="answer completion token count",
        )
        if prompt is not None:
            prompt_tokens.append(prompt)
        if answer is not None:
            answer_tokens.append(answer)

        output_contract = metadata.get("output_contract")
        if output_contract is not None and not isinstance(output_contract, Mapping):
            raise ValueError("Stage A output contract is not an object")

        reasoning_count: int | None = None
        if expected_thinking_mode == "on":
            if failure is None:
                # A returned finite answer from the on-mode backend necessarily
                # passed its token-exact closure check.  Test doubles may omit
                # the production output_contract, so closure does not depend on
                # optional token telemetry.
                reasoning_closed += 1
                if isinstance(output_contract, Mapping):
                    reasoning_count = observed_nonnegative_int(
                        output_contract.get(
                            "reasoning_tokens_including_closure"
                        ),
                        label="reasoning token count",
                    )
            else:
                if (
                    failure.get("scoreable_invalid") is not True
                    or failure.get("retry_count") != 0
                ):
                    raise ValueError(
                        "Stage A model-output failure lost its zero-retry contract"
                    )
                closed = failure.get("reasoning_closed")
                exhausted = failure.get("budget_exhausted")
                if not isinstance(closed, bool) or not isinstance(exhausted, bool):
                    raise ValueError(
                        "thinking failure lacks closure/exhaustion diagnostics"
                    )
                reasoning_closed += int(closed)
                budget_exhausted += int(exhausted)
                reasoning_count = observed_nonnegative_int(
                    failure.get("reasoning_tokens_generated"),
                    label="failed reasoning token count",
                )
        elif failure is not None and (
            failure.get("scoreable_invalid") is not True
            or failure.get("retry_count") != 0
        ):
            raise ValueError(
                "Stage A model-output failure lost its zero-retry contract"
            )

        if failure is not None:
            reason = failure.get("reason")
            if not isinstance(reason, str) or not reason:
                raise ValueError("Stage A model-output failure has no reason")
            failures[reason] += 1
        if reasoning_count is not None:
            reasoning_tokens.append(reasoning_count)

        runtime = (
            failure.get("request_runtime")
            if isinstance(failure, Mapping)
            else metadata.get("request_runtime")
        )
        if runtime is not None:
            if not isinstance(runtime, Mapping):
                raise ValueError("Stage A request runtime is not an object")
            runtime_mode = runtime.get("thinking_mode")
            if (
                runtime_mode is not None
                and runtime_mode != expected_thinking_mode
            ):
                raise ValueError(
                    "Stage A request runtime thinking mode differs"
                )
            latency = observed_nonnegative_number(
                runtime.get("latency_seconds"),
                label="latency",
            )
            peak = observed_nonnegative_int(
                runtime.get("peak_memory_allocated_bytes"),
                label="peak-memory byte count",
            )
            if latency is not None:
                latency_seconds.append(latency)
            if peak is not None:
                peak_memory_bytes.append(peak)

        full_count: int | None = None
        if isinstance(output_contract, Mapping):
            full_count = observed_nonnegative_int(
                output_contract.get("full_generation_tokens"),
                label="full generation token count",
            )
        if full_count is None:
            if expected_thinking_mode == "off":
                full_count = answer
            elif reasoning_count is not None and answer is not None:
                full_count = reasoning_count + answer
        if full_count is not None:
            full_generation_tokens.append(full_count)

    total = len(rows)
    close_denominator = total if expected_thinking_mode == "on" else 0

    def numeric_summary(values: Sequence[int | float]) -> dict[str, Any]:
        return {
            "observed_count": len(values),
            "total": sum(values),
            "minimum": min(values) if values else None,
            "maximum": max(values) if values else None,
            "mean": sum(values) / len(values) if values else None,
        }

    return {
        "request_count": total,
        "model_output_failure_count": sum(failures.values()),
        "model_output_failure_rate": sum(failures.values()) / total,
        "failure_reasons": dict(sorted(failures.items())),
        "reasoning_close_denominator": close_denominator,
        "reasoning_closed_count": reasoning_closed,
        "reasoning_close_rate": (
            reasoning_closed / close_denominator
            if close_denominator
            else None
        ),
        "budget_exhaustion_count": budget_exhausted,
        "budget_exhaustion_rate": (
            budget_exhausted / close_denominator
            if close_denominator
            else None
        ),
        "tokens": {
            "prompt_observed_count": len(prompt_tokens),
            "prompt_total": sum(prompt_tokens),
            "answer_completion_observed_count": len(answer_tokens),
            "answer_completion_total": sum(answer_tokens),
            "reasoning_observed_count": len(reasoning_tokens),
            "reasoning_total": sum(reasoning_tokens),
            "full_generation_observed_count": len(full_generation_tokens),
            "full_generation_total": sum(full_generation_tokens),
        },
        "runtime": {
            "latency_seconds": numeric_summary(latency_seconds),
            "peak_memory_allocated_bytes": numeric_summary(
                peak_memory_bytes
            ),
        },
    }


def _evaluate_stage_a_paired_panels(
    *,
    context: StageContext,
    runtime: RuntimeHooks,
    output_dir: Path,
) -> tuple[
    dict[str, dict[str, RuleScore]],
    dict[str, Any],
    dict[str, str],
    Path,
]:
    """Execute Stage A in adjacent, group-blocked thinking pairs.

    The final recipient order is already frozen as 32 complete scenario-group
    blocks.  For every condition, each block is evaluated under both thinking
    modes before execution advances to the next block.  Arm precedence is
    balanced 16/16 by the frozen run-order seed.
    """

    if not output_dir.is_dir() or any(output_dir.iterdir()):
        raise StageBlocked("Stage A paired output directory must be new and empty")
    prepared = _prepared(context)
    public_root = prepared / "public"
    panel_root = output_dir / "panel"
    mode_dirs = {
        mode: panel_root / f"thinking_{mode}" for mode in ("off", "on")
    }
    for path in mode_dirs.values():
        path.mkdir(parents=True, exist_ok=False)
    manifests_dir = output_dir / "paired_manifests"
    manifests_dir.mkdir(parents=True, exist_ok=False)
    journal_dir = output_dir / "execution_journal"
    journal_dir.mkdir(parents=True, exist_ok=False)

    final_public_rows = read_jsonl(public_root / "manifests" / "final.jsonl")
    final_episode_ids = [str(row["episode_id"]) for row in final_public_rows]
    if len(final_episode_ids) != 128 or len(set(final_episode_ids)) != 128:
        raise StageBlocked("Stage A final manifest is not the frozen 128 episodes")

    scorer_rows = read_jsonl(
        prepared / "scorer_only" / "episodes" / "final.jsonl"
    )
    episode_to_group = {
        str(row["episode_id"]): str(row["scenario_group_id"])
        for row in scorer_rows
    }
    if set(episode_to_group) != set(final_episode_ids):
        raise StageBlocked("Stage A scorer/public final episode sets differ")

    group_blocks: list[tuple[str, tuple[str, ...]]] = []
    for start in range(0, len(final_episode_ids), 4):
        episode_ids = tuple(final_episode_ids[start : start + 4])
        group_ids = {episode_to_group[episode_id] for episode_id in episode_ids}
        if len(episode_ids) != 4 or len(group_ids) != 1:
            raise StageBlocked(
                "Stage A final order is not a complete four-episode group block"
            )
        group_blocks.append((next(iter(group_ids)), episode_ids))
    if (
        len(group_blocks) != 32
        or len({group_id for group_id, _ in group_blocks}) != 32
    ):
        raise StageBlocked("Stage A requires exactly 32 distinct scenario groups")

    run_order_seed = int(context.protocol["data"]["seeds"]["run_order"])
    ranked_groups = sorted(
        (group_id for group_id, _ in group_blocks),
        key=lambda group_id: (
            sha256_bytes(f"{run_order_seed}|{group_id}".encode("utf-8")),
            group_id,
        ),
    )
    off_first_groups = set(ranked_groups[:16])
    first_mode_by_group = {
        group_id: ("off" if group_id in off_first_groups else "on")
        for group_id, _ in group_blocks
    }
    first_mode_counts = {
        mode: sum(value == mode for value in first_mode_by_group.values())
        for mode in ("off", "on")
    }
    if first_mode_counts != {"off": 16, "on": 16}:
        raise AssertionError("Stage A thinking arm precedence is not 16/16")

    backend = runtime.load_backend(
        protocol=context.protocol,
        server=context.server,
        adapter_path=None,
    )
    try:
        backend_report = _release_runtime_validation(
            context=context,
            runtime=runtime,
            backend=backend,
            adapter_path=None,
        )
        audit = backend_report.get("parameter_audit", {})
        if (
            backend_report.get("adapter_path") is not None
            or audit.get("trainable_parameter_numel") != 0
            or audit.get("adapter_or_lora_parameter_tensor_count") != 0
        ):
            raise StageBlocked("Stage A is not a clean, fully frozen base")

        scores_by_mode: dict[str, dict[str, RuleScore]] = {
            "off": {},
            "on": {},
        }
        prediction_paths: dict[str, dict[str, Path]] = {
            "off": {},
            "on": {},
        }
        all_predictions_by_mode: dict[str, list[dict[str, Any]]] = {
            "off": [],
            "on": [],
        }
        execution_blocks: list[dict[str, Any]] = []
        execution_block_index = 0
        journal_arm_index = 0
        condition_summaries: dict[str, Any] = {}
        expected_modes = tuple(
            str(value)
            for value in context.protocol["decoding"][
                "frozen_rule_inference_modes"
            ]
        )
        if set(expected_modes) != {"off", "on"} or len(expected_modes) != 2:
            raise StageBlocked("Stage A requires exactly thinking off and on")
        private_probe_scope = context.protocol["probes"][
            "private_probe_scope"
        ]
        if tuple(private_probe_scope["frozen_thinking_modes"]) != expected_modes:
            raise StageBlocked(
                "Stage A private-probe modes differ from frozen thinking arms"
            )
        rule_use_scope = context.protocol["probes"]["qwen_rule_use_scope"]
        if tuple(rule_use_scope["frozen_thinking_modes"]) != ("off",):
            raise StageBlocked(
                "Stage A Qwen rule-use scope must be frozen thinking-off only"
            )

        for condition in context.protocol["controls"]["conditions"]:
            condition = str(condition)
            if condition == "oracle_symbolic":
                rows = load_oracle_manifest(
                    prepared / "controls" / "oracle" / "final.jsonl"
                )
                prompt_text = (
                    context.project_root
                    / str(context.protocol["prompts"]["rule_oracle"])
                ).read_text(encoding="utf-8")
                requests_by_mode = {
                    mode: requests_from_oracle_rows(
                        rows,
                        prompt_text=prompt_text,
                        protocol=context.protocol,
                        condition=condition,
                        seed=None,
                        thinking_mode=mode,
                    )
                    for mode in ("off", "on")
                }
            else:
                manifest_path = manifests_dir / f"{condition}.jsonl"
                materialize_final_condition(
                    prepared,
                    condition=condition,
                    output_path=manifest_path,
                )
                rows = load_public_manifest(
                    manifest_path,
                    public_root=public_root,
                    allow_empty_history=condition == "final_frame_only",
                    allow_external_manifest=True,
                )
                prompt_text = (
                    context.project_root
                    / str(context.protocol["prompts"]["rule_rgb"])
                ).read_text(encoding="utf-8")
                requests_by_mode = {
                    mode: requests_from_public_rows(
                        rows,
                        prompt_text=prompt_text,
                        protocol=context.protocol,
                        condition=condition,
                        seed=None,
                        thinking_mode=mode,
                    )
                    for mode in ("off", "on")
                }

            row_episode_ids = [str(row["episode_id"]) for row in rows]
            if row_episode_ids != final_episode_ids:
                raise StageBlocked(
                    f"{condition} does not preserve frozen final recipient order"
                )

            predictions_by_mode: dict[str, list[dict[str, Any]]] = {
                "off": [],
                "on": [],
            }
            condition_first_counts = {"off": 0, "on": 0}
            for group_index, (group_id, episode_ids) in enumerate(group_blocks):
                start = group_index * 4
                stop = start + 4
                first_mode = first_mode_by_group[group_id]
                condition_first_counts[first_mode] += 1
                completed_modes: list[str] = []

                def record_completed_arm(
                    mode: str,
                    arm_predictions: tuple[dict[str, Any], ...],
                ) -> None:
                    nonlocal journal_arm_index
                    expected_mode = (
                        first_mode
                        if not completed_modes
                        else ("on" if first_mode == "off" else "off")
                    )
                    if mode != expected_mode or len(completed_modes) >= 2:
                        raise StageBlocked(
                            "Stage A completed-arm callback order is ambiguous"
                        )
                    journal_path = (
                        journal_dir
                        / (
                            f"arm-{journal_arm_index:06d}."
                            f"{condition}.{group_id}.thinking_{mode}.json"
                        )
                    )
                    if journal_path.exists():
                        raise StageBlocked(
                            "Stage A execution journal is not append-only"
                        )
                    atomic_write_json(
                        journal_path,
                        {
                            "schema_version": 1,
                            "status": "COMPLETED_ARM",
                            "journal_arm_index": journal_arm_index,
                            "condition": condition,
                            "condition_group_index": group_index,
                            "scenario_group_id": group_id,
                            "thinking_mode": mode,
                            "first_mode": first_mode,
                            "episode_ids": list(episode_ids),
                            "prediction_count": len(arm_predictions),
                            "predictions": list(arm_predictions),
                            "generation": _summarize_stage_a_generation(
                                arm_predictions,
                                expected_thinking_mode=mode,
                            ),
                            # Journal entries are immutable audit evidence only.
                            # The scorer consumes only a fully assembled 128-row
                            # condition manifest after all 32 paired blocks.
                            "scoring_eligible": False,
                            "resume_eligible": False,
                        },
                    )
                    completed_modes.append(mode)
                    journal_arm_index += 1

                off_predictions, on_predictions, block_audit = (
                    evaluate_paired_request_block(
                        backend=backend,
                        off_requests=requests_by_mode["off"][start:stop],
                        on_requests=requests_by_mode["on"][start:stop],
                        episode_ids=episode_ids,
                        condition=condition,
                        seed=None,
                        first_mode=first_mode,
                        completed_arm_callback=record_completed_arm,
                    )
                )
                if completed_modes != [
                    first_mode,
                    "on" if first_mode == "off" else "off",
                ]:
                    raise AssertionError(
                        "Stage A paired block did not journal both completed arms"
                    )
                predictions_by_mode["off"].extend(off_predictions)
                predictions_by_mode["on"].extend(on_predictions)
                block_record = {
                    "condition": condition,
                    "condition_group_index": group_index,
                    "scenario_group_id": group_id,
                    **block_audit,
                }
                for arm in block_record["arms"]:
                    arm["execution_block_index"] = execution_block_index
                    execution_block_index += 1
                execution_blocks.append(block_record)

            if condition_first_counts != {"off": 16, "on": 16}:
                raise AssertionError(
                    f"{condition} arm precedence is not balanced 16/16"
                )
            for mode in ("off", "on"):
                actual_order = [
                    str(row["episode_id"]) for row in predictions_by_mode[mode]
                ]
                if actual_order != final_episode_ids:
                    raise AssertionError(
                        f"{condition} thinking_{mode} predictions changed order"
                    )
                raw_path = mode_dirs[mode] / f"{condition}.predictions.jsonl"
                write_jsonl(raw_path, predictions_by_mode[mode])
                all_predictions_by_mode[mode].extend(
                    predictions_by_mode[mode]
                )
                prediction_paths[mode][condition] = raw_path
                score = _score_rule_file(
                    prepared=prepared,
                    split="final",
                    prediction_path=raw_path,
                    condition=condition,
                    seed=None,
                    thinking_mode=mode,
                )
                if score.total != 128:
                    raise AssertionError(
                        f"{condition} thinking_{mode} denominator is not 128"
                    )
                scores_by_mode[mode][condition] = score
                atomic_write_json(
                    mode_dirs[mode] / f"{condition}.score.json",
                    score.to_dict(),
                )
            condition_summaries[condition] = {
                "scenario_group_count": 32,
                "episodes_per_group": 4,
                "predictions_per_arm": 128,
                "first_mode_counts": condition_first_counts,
                "generation": {
                    mode: _summarize_stage_a_generation(
                        predictions_by_mode[mode],
                        expected_thinking_mode=mode,
                    )
                    for mode in ("off", "on")
                },
            }

        off_rule_use_path = mode_dirs["off"] / "rule_use.predictions.jsonl"
        evaluate_rule_use_subset(
            backend=backend,
            protocol=context.protocol,
            subset_path=prepared / "controls" / "rule_use_subset.jsonl",
            main_prediction_path=prediction_paths["off"]["normal_rgb"],
            prompt_path=context.project_root
            / str(context.protocol["prompts"]["rule_use"]),
            output_path=off_rule_use_path,
            seed=None,
        )
        rule_use = score_rule_use_predictions(
            prediction_rows=read_jsonl(off_rule_use_path),
            subset_rows=read_jsonl(
                prepared / "controls" / "rule_use_subset.jsonl"
            ),
            expected_conditions=context.protocol["probes"][
                "rule_use_conditions"
            ],
        )
        rule_use_scores = {
            name: value.to_dict() for name, value in rule_use.items()
        }
        atomic_write_json(
            mode_dirs["off"] / "rule_use.score.json",
            rule_use_scores,
        )

        execution_order = {
            "schema_version": 1,
            "protocol_id": context.protocol["protocol_id"],
            "seed_source": "data.seeds.run_order",
            "seed": run_order_seed,
            "unit": "scenario_group_paired_thinking_arms",
            "condition_order": [
                str(value)
                for value in context.protocol["controls"]["conditions"]
            ],
            "scenario_group_order": [
                group_id for group_id, _ in group_blocks
            ],
            "first_mode_assignment": first_mode_by_group,
            "first_mode_counts_per_condition": first_mode_counts,
            "conditions": condition_summaries,
            "execution_journal": {
                "directory": str(journal_dir.resolve()),
                "completed_arm_entries": journal_arm_index,
                "expected_completed_arm_entries": 6 * 32 * 2,
                "scoring_source": False,
                "resume_source": False,
            },
            "execution_blocks": execution_blocks,
            "invariants": {
                "scenario_group_count": 32,
                "episodes_per_group": 4,
                "arms_are_adjacent": True,
                "off_first_groups": 16,
                "on_first_groups": 16,
                "paired_inputs_equal_except_thinking_and_reasoning_budget": True,
                "predictions_written_in_final_manifest_order": True,
                "rule_use_thinking_mode": "off",
            },
        }
        journal_files = tuple(sorted(journal_dir.glob("arm-*.json")))
        if journal_arm_index != 6 * 32 * 2 or len(journal_files) != journal_arm_index:
            raise AssertionError("Stage A execution journal is incomplete")
        execution_order_path = output_dir / "execution_order.json"
        atomic_write_json(execution_order_path, execution_order)
        diagnostics_by_mode = {
            "off": {
                "backend": backend_report,
                "thinking_mode": "off",
                "generation": _summarize_stage_a_generation(
                    all_predictions_by_mode["off"],
                    expected_thinking_mode="off",
                ),
                "rule_use": rule_use_scores,
            },
            "on": {
                "backend": backend_report,
                "thinking_mode": "on",
                "generation": _summarize_stage_a_generation(
                    all_predictions_by_mode["on"],
                    expected_thinking_mode="on",
                ),
            },
        }
        panel_paths = {
            mode: str(path.resolve()) for mode, path in mode_dirs.items()
        }
        return (
            scores_by_mode,
            diagnostics_by_mode,
            panel_paths,
            execution_order_path,
        )
    finally:
        del backend
        runtime.cleanup()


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
            thinking_mode=str(
                context.protocol["decoding"]["lora_checkpoint_eval_mode"]
            ),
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
            expected_thinking_mode=str(
                context.protocol["decoding"]["lora_checkpoint_eval_mode"]
            ),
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
        for candidate in sorted(parent.glob("switchdoor-v2-*")):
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
            raise StageBlocked("model assets changed before G3/G3T/G4")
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
            prompt_path=prepared
            / "locks"
            / str(context.protocol["prompts"]["perception"]),
            output_path=g3_path,
        )
        g3t_path = attempt / "g3t_temporal.predictions.jsonl"
        evaluate_temporal_manifest(
            backend=backend,
            protocol=context.protocol,
            manifest_path=prepared / "public" / "manifests" / "temporal.jsonl",
            public_root=prepared / "public",
            prompt_path=prepared
            / "locks"
            / str(context.protocol["prompts"]["temporal"]),
            output_path=g3t_path,
        )
        g4_cal = attempt / "g4_calibration.predictions.jsonl"
        g4_dev = attempt / "g4_dev.predictions.jsonl"
        for split, output in (("calibration", g4_cal), ("dev", g4_dev)):
            evaluate_oracle_manifest(
                backend=backend,
                protocol=context.protocol,
                manifest_path=prepared / "controls" / "oracle" / f"{split}.jsonl",
                prompt_path=prepared
                / "locks"
                / str(context.protocol["prompts"]["rule_oracle"]),
                output_path=output,
                seed=None,
                thinking_mode=str(context.protocol["decoding"]["oracle_gate_mode"]),
            )
        attestation = attempt / "g0_g4_attestation.json"
        result = write_gate_attestation(
            output_path=attestation,
            protocol=context.protocol,
            prepared_root=prepared,
            model_lock_dir=_model_lock_dir(context),
            g3_predictions_path=g3_path,
            g3t_predictions_path=g3t_path,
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
            {
                "g3_predictions": g3_path,
                "g3t_predictions": g3t_path,
                "g4_calibration_predictions": g4_cal,
                "g4_dev_predictions": g4_dev,
                "g0_g4_attestation": attestation,
                "backend_report": runtime_report,
            },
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
        attestation = Path(str(context.shared["gates_attestation"])).resolve(
            strict=True
        )
        try:
            recomputed_gates = validate_and_recompute_gates(
                protocol=context.protocol,
                prepared_root=prepared.resolve(strict=True),
                attestation_path=attestation,
                model_lock_dir=locks.resolve(strict=True),
                allow_test_backend=test_runtime,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise StageBlocked(
                "G0-G4 evidence changed or no longer passes at release freeze"
            ) from exc
        if recomputed_gates.recomputed_report.get("status") != "PASS":
            raise StageBlocked(
                "independent G0-G4 recomputation did not pass at release freeze"
            )
        shared_gate_evidence = context.shared.get("gate_evidence")
        if not isinstance(shared_gate_evidence, Mapping):
            raise StageBlocked("G3/G4 evidence mapping is unavailable at freeze")
        expected_gate_evidence = {
            name: str(path.resolve(strict=True))
            for name, path in recomputed_gates.evidence_paths.items()
        }
        backend_report_raw = shared_gate_evidence.get("g3_g4_backend_report")
        if not isinstance(backend_report_raw, str):
            raise StageBlocked("G3/G4 backend report is unavailable at freeze")
        backend_report = Path(backend_report_raw).resolve(strict=True)
        recorded_gate_evidence = {
            name: str(Path(str(path)).resolve(strict=True))
            for name, path in shared_gate_evidence.items()
            if name != "g3_g4_backend_report"
        }
        if recorded_gate_evidence != expected_gate_evidence:
            raise StageBlocked(
                "G3/G4 evidence mapping differs from live recomputation"
            )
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
        sources["gates/G0_G4_attestation.json"] = attestation
        for name, path in sorted(recomputed_gates.evidence_paths.items()):
            sources[f"gates/evidence/{name}/{path.name}"] = path
        sources[
            f"gates/evidence/g3_g4_backend_report/{backend_report.name}"
        ] = backend_report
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
        (
            scores_by_mode,
            diagnostics_by_mode,
            panel_paths,
            execution_order_path,
        ) = _evaluate_stage_a_paired_panels(
            context=context,
            runtime=active,
            output_dir=attempt,
        )
        summary = {
            "status": "PASS",
            "scores": {
                mode: {
                    name: score.to_dict() for name, score in mode_scores.items()
                }
                for mode, mode_scores in scores_by_mode.items()
            },
            "diagnostics": diagnostics_by_mode,
            "comparison_contract": {
                "primary": "thinking_on_minus_off",
                "paired_on_same_final_episodes": True,
                "adjacent_within_scenario_group": True,
                "balanced_first_arm_16_16": True,
                "no_post_hoc_arm_selection": True,
            },
            "thinking_inference": _stage_a_thinking_inference(
                protocol=context.protocol,
                scores_by_mode=scores_by_mode,
            ),
            "execution_order": str(execution_order_path.resolve()),
        }
        path = _write_report(attempt / "stage_a_summary.json", summary)
        return StageOutcome(
            {"stage_a_artifacts": attempt},
            details={"status": "PASS"},
            state_updates={
                "stage_a_summary": str(path.resolve()),
                "stage_a_panels": panel_paths,
                "stage_a_panel": panel_paths["off"],
                "stage_a_execution_order": str(execution_order_path.resolve()),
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
                thinking_mode=str(
                    context.protocol["decoding"]["lora_checkpoint_eval_mode"]
                ),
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
                expected_thinking_mode=str(
                    context.protocol["decoding"]["lora_checkpoint_eval_mode"]
                ),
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
            _write_g5_blocked_frozen_report(
                context=context,
                attempt=attempt,
                gate=gate,
            )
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
        stage_a_panels = context.shared["stage_a_panels"]
        if not isinstance(stage_a_panels, Mapping) or set(stage_a_panels) != {
            "off",
            "on",
        }:
            raise StageBlocked("Stage A thinking panels are missing or ambiguous")
        frozen_scores_by_mode = {
            thinking_mode: {
                condition: _score_rule_file(
                    prepared=prepared,
                    split="final",
                    prediction_path=Path(str(stage_a_panels[thinking_mode])).resolve(
                        strict=True
                    )
                    / f"{condition}.predictions.jsonl",
                    condition=condition,
                    seed=None,
                    thinking_mode=thinking_mode,
                )
                for condition in context.protocol["controls"]["conditions"]
            }
            for thinking_mode in ("off", "on")
        }
        frozen_scores = frozen_scores_by_mode["off"]
        selected_path = Path(
            str(context.shared["selected_checkpoints_manifest"])
        ).resolve(strict=True)
        selected = validate_selected_checkpoints_manifest(
            selected_path,
            protocol=context.protocol,
            target_lock_path=_model_lock_dir(context)
            / "lora_target_lock.json",
        )
        stage_b_training = _stage_b_training_report(
            selected=selected,
            selected_path=selected_path,
            protocol=context.protocol,
        )
        normal_scores: list[RuleScore] = []
        control_scores: list[dict[str, RuleScore]] = []
        diagnostics: dict[str, Any] = {}
        rule_use_scope = context.protocol["probes"]["qwen_rule_use_scope"]
        private_probe_scope = context.protocol["probes"][
            "private_probe_scope"
        ]
        lora_thinking_mode = str(
            context.protocol["decoding"]["lora_final_eval_mode"]
        )
        if (
            rule_use_scope["include_all_registered_lora_seeds"] is not True
            or rule_use_scope["lora_thinking_mode"] != lora_thinking_mode
            or private_probe_scope[
                "include_all_registered_lora_seeds"
            ]
            is not True
            or private_probe_scope["lora_thinking_mode"]
            != lora_thinking_mode
        ):
            raise StageBlocked(
                "LoRA rule-use/private-probe scope differs from final mode"
            )
        for seed in (int(value) for value in context.protocol["lora"]["seeds"]):
            adapter = selected_adapter_path(selected, seed=seed)
            _, scores, diagnostic = _evaluate_panel(
                context=context,
                runtime=active,
                output_dir=attempt / f"seed-{seed}",
                adapter_path=adapter,
                seed=seed,
                include_rule_use=bool(
                    rule_use_scope["include_all_registered_lora_seeds"]
                ),
                thinking_mode=lora_thinking_mode,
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
        thinking_inference = _stage_a_thinking_inference(
            protocol=context.protocol,
            scores_by_mode=frozen_scores_by_mode,
        )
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
        decision["frozen"]["thinking_mode"] = "off"
        expected_frozen_inference = {
            "signal": decision["frozen_signal"],
            "ceiling_effect": decision["ceiling_effect"],
            "exact_match": decision["frozen"]["exact_match"],
            "strongest_negative_control": decision["frozen"][
                "strongest_negative_control"
            ],
            "strongest_negative_control_exact_match": decision["frozen"][
                "strongest_negative_control_exact_match"
            ],
            "margin": decision["frozen"]["margin"],
            "exact_group_bootstrap": decision["frozen"][
                "exact_group_bootstrap"
            ],
            "paired_strongest_control_margin_bootstrap": decision["frozen"][
                "paired_strongest_control_margin_bootstrap"
            ],
        }
        if (
            thinking_inference["frozen_off"]
            != expected_frozen_inference
        ):
            raise StageBlocked(
                "pre-optimizer frozen inference differs from final "
                "classification"
            )
        thinking_decision = thinking_inference["decision"]
        thinking_signal = bool(thinking_decision["signal"])
        decision["thinking_ablation"] = thinking_decision
        stage_a_summary = read_json(
            Path(str(context.shared["stage_a_summary"])).resolve(strict=True)
        )
        stage_a_execution = read_json(
            Path(
                str(context.shared["stage_a_execution_order"])
            ).resolve(strict=True)
        )
        stage_a_diagnostics = stage_a_summary.get("diagnostics")
        if (
            stage_a_summary.get("status") != "PASS"
            or not isinstance(stage_a_diagnostics, Mapping)
            or set(stage_a_diagnostics) != {"off", "on"}
        ):
            raise StageBlocked(
                "Stage A summary is missing its paired generation diagnostics"
            )
        if stage_a_summary.get("thinking_inference") != thinking_inference:
            raise StageBlocked(
                "Stage A pre-optimizer thinking inference differs from final "
                "recomputation"
            )
        stage_a_generation: dict[str, Any] = {}
        for mode in ("off", "on"):
            mode_diagnostics = stage_a_diagnostics[mode]
            if not isinstance(mode_diagnostics, Mapping):
                raise StageBlocked("Stage A mode diagnostics are malformed")
            generation = mode_diagnostics.get("generation")
            if (
                not isinstance(generation, Mapping)
                or generation.get("request_count") != 6 * 128
            ):
                raise StageBlocked(
                    "Stage A generation diagnostics have a wrong denominator"
                )
            stage_a_generation[mode] = dict(generation)
        execution_journal = stage_a_execution.get("execution_journal")
        condition_generation = stage_a_execution.get("conditions")
        execution_invariants = stage_a_execution.get("invariants")
        if (
            not isinstance(execution_journal, Mapping)
            or execution_journal.get("completed_arm_entries") != 6 * 32 * 2
            or execution_journal.get("expected_completed_arm_entries")
            != 6 * 32 * 2
            or execution_journal.get("scoring_source") is not False
            or execution_journal.get("resume_source") is not False
            or not isinstance(condition_generation, Mapping)
            or set(condition_generation)
            != set(context.protocol["controls"]["conditions"])
            or not isinstance(execution_invariants, Mapping)
        ):
            raise StageBlocked(
                "Stage A execution/journal audit is incomplete"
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
                "paired_frozen_thinking_modes": True,
                "three_seed_panel": True,
            },
            "metrics": {
                "frozen": {
                    mode: {
                        name: score.to_dict()
                        for name, score in mode_scores.items()
                    }
                    for mode, mode_scores in frozen_scores_by_mode.items()
                },
                "frozen_rule_use": stage_a_diagnostics["off"]["rule_use"],
                "stage_a_generation": stage_a_generation,
                "stage_a_generation_by_condition": dict(
                    condition_generation
                ),
                "stage_a_execution_audit": {
                    "infrastructure_failure_count": 0,
                    "execution_journal": dict(execution_journal),
                    "invariants": dict(execution_invariants),
                },
                "thinking_ablation": thinking_inference,
                "lora_normal": [score.to_dict() for score in normal_scores],
                "lora_controls": [
                    {name: score.to_dict() for name, score in panel.items()}
                    for panel in control_scores
                ],
                "stage_b_training": stage_b_training,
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
                "thinking_on_minus_off": thinking_inference[
                    "on_minus_off_paired_group_bootstrap"
                ]["observed_difference"],
                "thinking_signal": thinking_signal,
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
