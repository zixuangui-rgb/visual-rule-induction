"""Command-line entry points for local validation and server handoff."""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.machinery
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from .artifacts import (
    RunArtifacts,
    atomic_write_json,
    read_json,
    sha256_file,
)
from .audits import audit_prepared_tree
from .dataset import prepare_dataset
from .evaluation import evaluate_public_manifest, load_public_manifest
from .gate_validation import (
    validate_and_recompute_gates,
    write_gate_attestation,
)
from .model_backend import (
    BackendError,
    HuggingFaceQwenBackend,
    MockBackend,
    assert_clean_base_model,
    cuda_probe,
    dependency_probe,
    load_huggingface_model,
    probe_processor_multimodal_contract,
    selected_adapter_path,
    validate_model_asset_manifest,
    validate_processor_interface_lock,
    validate_selected_checkpoints_manifest,
    write_model_asset_manifest,
    write_lora_target_lock,
    write_processor_interface_lock,
    write_selected_checkpoints_manifest,
)
from .renderer import blank_png_bytes
from .orchestrator import (
    OrchestrationError,
    StageContext,
    StrictStageRunner,
    compute_preparation_signature,
    create_release_lock,
    split_formal_order,
    validate_prepared_artifact_inventory,
    validate_release_lock,
)
from .protocol import (
    experiment_root,
    generation_budget,
    load_protocol,
    load_server_config,
    validate_protocol,
    validate_provenance,
)
from .scoring import parse_rule_completion


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _resolved_server_paths(server: Mapping[str, Any]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for key in (
        "python_executable",
        "repository_root",
        "model_cache_dir",
        "prepared_root",
        "runs_root",
    ):
        raw = server[key]
        if not isinstance(raw, str) or not raw or raw.startswith("CHECK_REQUIRED"):
            raise ValueError(f"server field {key} has not been resolved")
        path = Path(raw)
        if not path.is_absolute():
            raise ValueError(f"server field {key} must be absolute")
        result[key] = path
    repository = result["repository_root"].resolve()
    prepared = result["prepared_root"].resolve()
    runs = result["runs_root"].resolve()
    forbidden = {Path("/").resolve(), repository}
    if prepared in forbidden or runs in forbidden or prepared == runs:
        raise ValueError(
            "prepared_root and runs_root must be distinct dedicated directories, "
            "not / or repository_root"
        )
    return result


def _existing_ancestor(path: Path) -> Path:
    candidate = path
    while not candidate.exists():
        if candidate.parent == candidate:
            raise ValueError(f"path has no existing ancestor: {path}")
        candidate = candidate.parent
    return candidate


def _validate_runtime_identity(paths: Mapping[str, Path]) -> dict[str, Any]:
    configured_python = paths["python_executable"]
    if (
        not configured_python.is_file()
        or not os.access(configured_python, os.X_OK)
        or configured_python.resolve(strict=True)
        != Path(sys.executable).resolve(strict=True)
    ):
        raise ValueError(
            "configured python_executable is missing, non-executable, or differs "
            "from the interpreter running this CLI"
        )
    for key in ("repository_root", "model_cache_dir"):
        if not paths[key].is_dir():
            raise ValueError(f"server {key} must already exist as a directory")
    if paths["repository_root"].resolve(strict=True) != experiment_root().resolve(
        strict=True
    ):
        raise ValueError(
            "server repository_root must be this standalone repository checkout"
        )
    storage: dict[str, Any] = {}
    for key in ("prepared_root", "runs_root"):
        ancestor = _existing_ancestor(paths[key])
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK):
            raise ValueError(f"server {key} has no writable existing ancestor")
        usage = shutil.disk_usage(ancestor)
        storage[key] = {
            "configured_path": str(paths[key]),
            "checked_ancestor": str(ancestor.resolve(strict=True)),
            "free_bytes": int(usage.free),
            "total_bytes": int(usage.total),
        }
    return {
        "python_executable": str(configured_python.resolve(strict=True)),
        "repository_root": str(paths["repository_root"].resolve(strict=True)),
        "model_cache_dir": str(paths["model_cache_dir"].resolve(strict=True)),
        "storage": storage,
    }


def _stable_runtime_identity(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Remove point-in-time capacity observations from resumable run identity.

    Free space is useful preflight evidence, but it changes during a healthy
    run.  Persisting it in ``run_manifest.json`` would make an otherwise valid
    completed-stage resume fail exact manifest verification.  The stable
    identity keeps only configured and resolved paths; capacity remains in the
    explicit preflight report.
    """

    if set(observation) != {
        "python_executable",
        "repository_root",
        "model_cache_dir",
        "storage",
    }:
        raise ValueError("runtime identity observation schema changed")
    storage = observation.get("storage")
    if (
        not isinstance(storage, Mapping)
        or set(storage) != {"prepared_root", "runs_root"}
    ):
        raise ValueError("runtime identity storage observation is missing")
    stable_storage: dict[str, dict[str, str]] = {}
    for key in ("prepared_root", "runs_root"):
        record = storage.get(key)
        if not isinstance(record, Mapping) or set(record) != {
            "configured_path",
            "checked_ancestor",
            "free_bytes",
            "total_bytes",
        }:
            raise ValueError("runtime storage observation schema changed")
        stable_storage[key] = {
            "configured_path": str(record["configured_path"]),
            "checked_ancestor": str(record["checked_ancestor"]),
        }
    return {
        "python_executable": str(observation["python_executable"]),
        "repository_root": str(observation["repository_root"]),
        "model_cache_dir": str(observation["model_cache_dir"]),
        "storage": stable_storage,
    }


def _require_offline_model_access(server: Mapping[str, Any]) -> None:
    if server["network"].get("offline_during_formal_run") is not True:
        raise ValueError(
            "model evaluation/formal execution requires "
            "network.offline_during_formal_run=true"
        )


def _scientific_paths(
    protocol: Mapping[str, Any],
    *,
    project_root: Path,
) -> tuple[str, ...]:
    prompt_paths = tuple(str(value) for value in protocol["prompts"].values())
    provenance_path = str(protocol["provenance"]["decision_record"])
    # JSON schemas appear in prompts alongside text prompts.  Include every one
    # plus renderer, protocol, and the self-contained decision record exactly once.
    return tuple(
        sorted(
            {
                "config/protocol.json",
                "config/protocol.lock.json",
                str(protocol["renderer"]["config_path"]),
                provenance_path,
                "pyproject.toml",
                *prompt_paths,
                *(
                    path.relative_to(project_root).as_posix()
                    for path in (project_root / "src" / "switchdoor_mvp").rglob("*.py")
                ),
                *(
                    path.relative_to(project_root).as_posix()
                    for path in (project_root / "scripts").glob("*.sh")
                ),
            }
        )
    )


def _scientific_hashes(
    protocol: Mapping[str, Any],
    *,
    project_root: Path,
) -> dict[str, str]:
    return {
        label: sha256_file(path)
        for label, path in _scientific_source_paths(
            protocol,
            project_root=project_root,
        ).items()
    }


def _scientific_source_paths(
    protocol: Mapping[str, Any],
    *,
    project_root: Path,
) -> dict[str, Path]:
    return {
        relative: (project_root / relative).resolve(strict=True)
        for relative in _scientific_paths(
            protocol,
            project_root=project_root,
        )
    }


def _load_protocol_and_server(args: argparse.Namespace) -> tuple[
    Path, dict[str, Any], Path, dict[str, Any]
]:
    protocol_path = args.protocol.resolve()
    protocol = load_protocol(protocol_path)
    server_path = args.server.resolve()
    server = load_server_config(server_path, protocol)
    return protocol_path, protocol, server_path, server


def command_validate(args: argparse.Namespace) -> int:
    protocol_path, protocol, server_path, server = _load_protocol_and_server(args)
    validate_protocol(protocol)
    provenance = validate_provenance(
        protocol,
        project_root=experiment_root(),
    )
    resolved = False
    path_report: dict[str, str] = {}
    try:
        paths = _resolved_server_paths(server)
    except ValueError as exc:
        path_report = {"note": str(exc)}
    else:
        path_report = {key: str(value) for key, value in paths.items()}
        _validate_runtime_identity(paths)
        resolved = True
    _print_json(
        {
            "status": "VALID",
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": sha256_file(protocol_path),
            "server_sha256": sha256_file(server_path),
            "server_paths_resolved": resolved,
            "paths": path_report,
            "provenance_hashes": provenance,
            "dependency_probe": dependency_probe(),
        }
    )
    return 0


def command_preflight(args: argparse.Namespace) -> int:
    _, protocol, _, server = _load_protocol_and_server(args)
    paths = _resolved_server_paths(server)
    runtime_identity = _validate_runtime_identity(paths)
    report: dict[str, Any] = {
        "status": "PASS",
        "dependencies": dependency_probe(),
        "paths": {key: str(value) for key, value in paths.items()},
        "runtime_identity": runtime_identity,
    }
    if args.cuda:
        runtime = server["runtime"]
        report["cuda"] = cuda_probe(
            require_bfloat16=bool(runtime["require_bfloat16"])
        )
        expected = str(runtime.get("expected_gpu_name_contains", ""))
        names = [item["name"] for item in report["cuda"]["devices"]]
        report["gpu_name_warning"] = (
            None
            if not expected or any(expected in name for name in names)
            else f"no visible GPU name contains advisory token {expected!r}"
        )
    _print_json(report)
    return 0


def command_prepare_data(args: argparse.Namespace) -> int:
    protocol_path, protocol, _, server = _load_protocol_and_server(args)
    paths = _resolved_server_paths(server)
    _validate_runtime_identity(paths)
    group_counts = None
    require_formal = True
    if args.mini:
        # Smallest fixture that still satisfies 32 perception images, four
        # complete G5 groups, and two final groups for each history template.
        group_counts = {"calibration": 4, "train": 4, "dev": 1, "final": 6}
        require_formal = False
    result = prepare_dataset(
        paths["prepared_root"],
        protocol_path=protocol_path,
        group_counts=group_counts,
        require_formal_counts=require_formal,
    )
    _print_json(
        {
            "status": "PREPARED",
            "formal_counts": require_formal,
            "prepared_root": str(result.prepared_root),
            "dataset_id": result.dataset_id,
            "semantic_sha256": result.semantic_sha256,
            "artifact_manifest_sha256": result.artifact_manifest_sha256,
            "audit": result.audit_report,
        }
    )
    return 0


def command_audit_data(args: argparse.Namespace) -> int:
    _, protocol, _, _ = _load_protocol_and_server(args)
    release = args.release.resolve()
    report = audit_prepared_tree(
        release,
        protocol,
        require_formal_counts=not args.mini,
    )
    inventory = validate_prepared_artifact_inventory(
        release / "manifests" / "artifact_manifest.json"
    )
    _print_json(
        {
            "status": "PASS",
            "audit": report,
            "exact_artifact_inventory": inventory,
        }
    )
    return 0


def command_build_gate_attestation(args: argparse.Namespace) -> int:
    """Create G0-G4 evidence only by recomputing fixed gates from raw files."""

    protocol = load_protocol(args.protocol.resolve())
    result = write_gate_attestation(
        output_path=args.output.resolve(),
        protocol=protocol,
        prepared_root=args.release.resolve(strict=True),
        model_lock_dir=args.model_lock_dir.resolve(strict=True),
        g3_predictions_path=args.g3_predictions.resolve(strict=True),
        g3t_predictions_path=args.g3t_predictions.resolve(strict=True),
        g4_calibration_predictions_path=(
            args.g4_calibration_predictions.resolve(strict=True)
        ),
        g4_dev_predictions_path=args.g4_dev_predictions.resolve(strict=True),
    )
    _print_json(
        {
            "status": "PASS",
            "output": str(args.output.resolve()),
            "recomputed_gates": result.recomputed_report,
            "evidence_paths": {
                label: str(path)
                for label, path in sorted(result.evidence_paths.items())
            },
        }
    )
    return 0


def _validate_gate_attestation(
    *,
    path: Path,
    protocol: Mapping[str, Any],
    protocol_path: Path,
    prepared: Path,
    model_lock_dir: Path,
    allow_test_backend: bool = False,
) -> dict[str, Path]:
    """Validate G0-G4 metrics and bind their underlying evidence files."""

    value = read_json(path)
    if set(value) != {
        "schema_version",
        "protocol_id",
        "protocol_sha256",
        "dataset",
        "model_locks",
        "gates",
    } or value["schema_version"] != 2:
        raise ValueError("G0-G4 attestation schema changed")
    if (
        value["protocol_id"] != protocol["protocol_id"]
        or value["protocol_sha256"] != sha256_file(protocol_path)
    ):
        raise ValueError("G0-G4 attestation protocol identity mismatch")
    dataset_manifest_path = prepared / "manifests" / "dataset_manifest.json"
    artifact_manifest_path = prepared / "manifests" / "artifact_manifest.json"
    dataset_manifest = read_json(dataset_manifest_path)
    dataset_expected = {
        "dataset_id": dataset_manifest["dataset_id"],
        "semantic_sha256": dataset_manifest["semantic_sha256"],
        "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
        "artifact_manifest_sha256": sha256_file(artifact_manifest_path),
    }
    if value["dataset"] != dataset_expected:
        raise ValueError("G0-G4 attestation is bound to a different prepared dataset")
    model_expected = {
        "lora_target_lock_sha256": sha256_file(
            model_lock_dir / "lora_target_lock.json"
        ),
        "processor_interface_lock_sha256": sha256_file(
            model_lock_dir / "processor_interface_lock.json"
        ),
        "model_asset_manifest_sha256": sha256_file(
            model_lock_dir / "model_asset_manifest.json"
        ),
    }
    if value["model_locks"] != model_expected:
        raise ValueError("G0-G4 attestation is bound to different model locks")
    recomputed = validate_and_recompute_gates(
        protocol=protocol,
        prepared_root=prepared.resolve(strict=True),
        attestation_path=path.resolve(strict=True),
        model_lock_dir=model_lock_dir.resolve(strict=True),
        allow_test_backend=allow_test_backend,
    )
    if recomputed.recomputed_report.get("status") != "PASS":
        raise ValueError("independent G0-G4 recomputation did not pass")
    return recomputed.evidence_paths


def command_freeze_release(args: argparse.Namespace) -> int:
    protocol_path, protocol, _, server = _load_protocol_and_server(args)
    paths = _resolved_server_paths(server)
    _validate_runtime_identity(paths)
    prepared = args.release.resolve()
    audit = audit_prepared_tree(prepared, protocol, require_formal_counts=True)
    lock_dir = args.model_lock_dir.resolve()
    gate_evidence = _validate_gate_attestation(
        path=args.gates_report.resolve(),
        protocol=protocol,
        protocol_path=protocol_path,
        prepared=prepared,
        model_lock_dir=lock_dir,
    )
    project_root = experiment_root()
    source_paths = _scientific_source_paths(
        protocol,
        project_root=project_root,
    )
    source_paths["gates/G0_G4_attestation.json"] = args.gates_report.resolve(
        strict=True
    )
    for label, evidence_path in gate_evidence.items():
        source_paths[f"gates/evidence/{label}/{evidence_path.name}"] = evidence_path
    if not args.adapter_source:
        raise ValueError(
            "release freeze requires at least one --adapter-source"
        )
    adapter_labels: set[str] = set()
    for adapter_source in args.adapter_source:
        resolved_adapter = adapter_source.resolve(strict=True)
        label = f"server_adapter/{resolved_adapter.name}"
        if label in adapter_labels:
            raise ValueError("adapter source basenames must be unique")
        adapter_labels.add(label)
        source_paths[label] = resolved_adapter
    scientific_hashes = {
        label: sha256_file(path) for label, path in source_paths.items()
    }
    validate_model_asset_manifest(
        lock_dir / "model_asset_manifest.json",
        cache_dir=paths["model_cache_dir"],
        protocol=protocol,
    )
    output = args.output.resolve()
    release = create_release_lock(
        path=output,
        protocol=protocol,
        protocol_path=protocol_path,
        scientific_input_hashes=scientific_hashes,
        scientific_source_paths=source_paths,
        prepared_manifest_path=prepared / "manifests" / "dataset_manifest.json",
        artifact_manifest_path=prepared / "manifests" / "artifact_manifest.json",
        lora_target_lock_path=lock_dir / "lora_target_lock.json",
        processor_interface_lock_path=lock_dir / "processor_interface_lock.json",
        model_asset_manifest_path=lock_dir / "model_asset_manifest.json",
    )
    _print_json(
        {
            "status": "FROZEN",
            "release_signature": release["release_signature"],
            "release_lock": str(output),
            "prepared_audit": audit,
        }
    )
    return 0


def _device_from_server(server: Mapping[str, Any]) -> str:
    runtime = server["runtime"]
    if runtime.get("device_map_strategy") != "single_gpu":
        raise ValueError("formal device_map_strategy must be single_gpu")
    gpu = runtime["evaluation_gpu_id"]
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise ValueError("evaluation_gpu_id must be a non-negative integer")
    return f"cuda:{gpu}"


def command_model_locks(args: argparse.Namespace) -> int:
    _, protocol, _, server = _load_protocol_and_server(args)
    paths = _resolved_server_paths(server)
    _validate_runtime_identity(paths)
    runtime = server["runtime"]
    cuda_probe(require_bfloat16=bool(runtime["require_bfloat16"]))
    local_only = not bool(server["network"]["allow_download_during_preparation"])
    loaded = load_huggingface_model(
        protocol=protocol,
        cache_dir=paths["model_cache_dir"],
        local_files_only=local_only,
        device=_device_from_server(server),
        attention_implementation=str(runtime["attention_implementation"]),
    )
    clean_base_audit = assert_clean_base_model(loaded)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target_path = output / "lora_target_lock.json"
    processor_path = output / "processor_interface_lock.json"
    asset_path = output / "model_asset_manifest.json"
    target = write_lora_target_lock(
        target_path,
        model=loaded.model,
        protocol=protocol,
    )
    with tempfile.TemporaryDirectory(prefix="switchdoor-processor-probe-") as raw:
        probe_path = Path(raw) / "renderer-448-rgb.png"
        probe_path.write_bytes(blank_png_bytes())
        visual_probe = probe_processor_multimodal_contract(
            processor=loaded.processor,
            image_path=probe_path,
        )
        processor = write_processor_interface_lock(
            processor_path,
            processor=loaded.processor,
            protocol=protocol,
            visual_probe=visual_probe,
        )
    asset_manifest = write_model_asset_manifest(
        asset_path,
        protocol=protocol,
        cache_dir=paths["model_cache_dir"],
        local_files_only=local_only,
    )
    # Release references only files, not a live model.  Drop it before returning.
    del loaded
    gc.collect()
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    _print_json(
        {
            "status": "LOCKED",
            "target_lock": str(target_path),
            "target_count": len(target["target_modules"]),
            "target_structural_sha256": target["structural_sha256"],
            "processor_lock": str(processor_path),
            "processor_interface_sha256": processor["interface_sha256"],
            "model_asset_manifest": str(asset_path),
            "model_asset_file_count": asset_manifest["file_count"],
            "model_asset_file_set_sha256": asset_manifest["file_set_sha256"],
            "clean_base_parameter_audit": clean_base_audit,
        }
    )
    return 0


def command_evaluate_rgb(args: argparse.Namespace) -> int:
    _, protocol, _, server = _load_protocol_and_server(args)
    paths = _resolved_server_paths(server)
    _validate_runtime_identity(paths)
    _require_offline_model_access(server)
    runtime = server["runtime"]
    adapter = args.adapter.resolve() if args.adapter else None
    if adapter is not None:
        if args.thinking_mode != protocol["decoding"]["lora_final_eval_mode"]:
            raise ValueError(
                "adapter evaluation must use the protocol-locked LoRA final mode"
            )
        if args.selected_checkpoints_manifest is None or args.target_lock is None:
            raise ValueError(
                "adapter evaluation requires --selected-checkpoints-manifest "
                "and --target-lock"
            )
        if args.seed not in {int(seed) for seed in protocol["lora"]["seeds"]}:
            raise ValueError("adapter evaluation seed is not a frozen formal seed")
        selected = validate_selected_checkpoints_manifest(
            args.selected_checkpoints_manifest.resolve(),
            protocol=protocol,
            target_lock_path=args.target_lock.resolve(),
        )
        if selected_adapter_path(selected, seed=int(args.seed)) != adapter:
            raise ValueError(
                "--adapter is not the selected checkpoint for the requested seed"
            )
    elif args.selected_checkpoints_manifest is not None or args.target_lock is not None:
        raise ValueError("selected checkpoint arguments require --adapter")
    elif args.thinking_mode not in set(
        protocol["decoding"]["frozen_rule_inference_modes"]
    ):
        raise ValueError("frozen evaluation thinking mode is not registered")
    backend = HuggingFaceQwenBackend.load(
        protocol=protocol,
        cache_dir=paths["model_cache_dir"],
        local_files_only=bool(server["network"]["offline_during_formal_run"]),
        device=_device_from_server(server),
        attention_implementation=str(runtime["attention_implementation"]),
        adapter_path=adapter,
    )
    public_root = args.public_root.resolve()
    public_rows = load_public_manifest(
        args.manifest.resolve(),
        public_root=public_root,
        allow_empty_history=args.condition == "final_frame_only",
    )
    visual_probe_path = Path(public_rows[0]["input"]["frame_paths"][0])
    validate_processor_interface_lock(
        args.processor_lock.resolve(),
        processor=backend.loaded.processor,
        protocol=protocol,
        visual_probe_path=visual_probe_path,
    )
    predictions = evaluate_public_manifest(
        backend=backend,
        protocol=protocol,
        manifest_path=args.manifest.resolve(),
        public_root=public_root,
        prompt_path=args.prompt.resolve(),
        output_path=args.output.resolve(),
        condition=args.condition,
        seed=args.seed,
        thinking_mode=args.thinking_mode,
    )
    _print_json(
        {
            "status": "COMPLETE",
            "predictions": len(predictions),
            "output": str(args.output.resolve()),
            "scored": False,
            "note": "gold labels were not opened by the model runner",
        }
    )
    return 0


def command_select_checkpoints(args: argparse.Namespace) -> int:
    protocol = load_protocol(args.protocol.resolve())
    result_paths: dict[int, Path] = {}
    for specification in args.training_result:
        if "=" not in specification:
            raise ValueError("--training-result must use SEED=/absolute/path syntax")
        raw_seed, raw_path = specification.split("=", 1)
        seed = int(raw_seed)
        path = Path(raw_path)
        if not path.is_absolute() or seed in result_paths:
            raise ValueError("training-result paths must be absolute and seeds unique")
        result_paths[seed] = path.resolve(strict=True)
    manifest = write_selected_checkpoints_manifest(
        args.output.resolve(),
        protocol=protocol,
        training_result_paths=result_paths,
        target_lock_path=args.target_lock.resolve(),
    )
    _print_json(
        {
            "status": "LOCKED",
            "output": str(args.output.resolve()),
            "seeds": [record["seed"] for record in manifest["checkpoints"]],
        }
    )
    return 0


def command_mock_smoke(args: argparse.Namespace) -> int:
    protocol = load_protocol(args.protocol.resolve())
    with tempfile.TemporaryDirectory(prefix="switchdoor-mock-") as raw:
        root = Path(raw)
        public = root / "public"
        frame = public / "frames" / "opaque.png"
        frame.parent.mkdir(parents=True)
        frame.write_bytes(b"mock-backend-does-not-decode-this-file")
        manifest = public / "manifest.jsonl"
        from .artifacts import write_jsonl

        write_jsonl(
            manifest,
            [
                {
                    "schema_version": "switchdoor-rgb-v2",
                    "episode_id": "opaque-smoke",
                    "input": {
                        "frame_paths": ["frames/opaque.png"],
                        "actions": [],
                    },
                }
            ],
        )
        # The formal validator correctly requires a non-empty action history, so
        # exercise the backend/parser directly for this dependency-free smoke.
        response = (
            '{"switch_mapping":"same_color","door_response":"open_only"}'
        )
        backend = MockBackend({"smoke": response})
        from .model_backend import GenerationRequest

        request = GenerationRequest(
            request_id="smoke",
            messages=(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Mock wiring fixture"}],
                },
            ),
            max_new_tokens=generation_budget(protocol, "rule_inference"),
        )
        generated = backend.generate(request)
        parsed = parse_rule_completion(generated.raw_text)
    _print_json(
        {
            "status": "PASS",
            "backend": "mock",
            "formal_model": False,
            "parsed_config": parsed.config_id,
        }
    )
    return 0


def _load_stage_handlers(
    specification: str,
    *,
    protocol: Mapping[str, Any],
    server: Mapping[str, Any],
    project_root: Path,
    expected_source: Path | None = None,
) -> tuple[Mapping[str, Any], Path]:
    if ":" not in specification:
        raise ValueError("adapter must use module:function syntax")
    module_name, function_name = specification.split(":", 1)
    module = importlib.import_module(module_name)
    module_file = getattr(module, "__file__", None)
    if not isinstance(module_file, str) or not Path(module_file).is_file():
        raise ValueError("server adapter module must have a hashable source file")
    resolved_module_file = Path(module_file).resolve(strict=True)
    if expected_source is not None and resolved_module_file != expected_source:
        raise OrchestrationError(
            "imported adapter source differs from the pre-import source resolution"
        )
    factory = getattr(module, function_name, None)
    if not callable(factory):
        raise ValueError(f"server adapter factory is not callable: {specification}")
    handlers = factory(
        protocol=protocol,
        server=server,
        project_root=project_root,
    )
    if not isinstance(handlers, Mapping):
        raise ValueError("server adapter factory must return a stage-handler mapping")
    return handlers, resolved_module_file


def _resolve_adapter_source_without_import(specification: str) -> Path:
    """Resolve ``module:function`` through PathFinder without executing code."""

    if ":" not in specification:
        raise ValueError("adapter must use module:function syntax")
    module_name, function_name = specification.split(":", 1)
    if (
        not module_name
        or not function_name
        or any(not part.isidentifier() for part in module_name.split("."))
        or not function_name.isidentifier()
    ):
        raise ValueError("adapter module:function contains an invalid identifier")
    search_path: Sequence[str] | None = None
    current = ""
    spec = None
    for part in module_name.split("."):
        current = f"{current}.{part}" if current else part
        spec = importlib.machinery.PathFinder.find_spec(current, search_path)
        if spec is None:
            raise ValueError(f"cannot resolve adapter module without import: {current}")
        search_path = (
            tuple(str(item) for item in spec.submodule_search_locations)
            if spec.submodule_search_locations is not None
            else None
        )
    assert spec is not None
    origin = spec.origin
    if not isinstance(origin, str):
        raise ValueError("server adapter module has no source origin")
    source = Path(origin).resolve(strict=True)
    if not source.is_file() or source.suffix not in {".py", ".pyw"}:
        raise ValueError("server adapter must resolve to a hashable Python source file")
    return source


def _validate_current_checkout_sources(
    *,
    release: Mapping[str, Any],
    scientific_sources: Mapping[str, Path],
    scientific_hashes: Mapping[str, str],
) -> None:
    """Prove the code about to execute is the exact released checkout."""

    released_sources = {
        str(record["label"]): {
            "path": str(Path(str(record["path"])).resolve(strict=True)),
            "sha256": str(record["sha256"]),
        }
        for record in release["scientific_source_records"]
    }
    execution_prefixes = (
        "config/",
        "prompts/",
        "scripts/",
        "src/switchdoor_mvp/",
        "server_adapter/",
    )
    released_execution_labels = {
        label
        for label in released_sources
        if label == "pyproject.toml"
        or label == "docs/PROVENANCE_AND_DECISIONS.zh.md"
        or label.startswith(execution_prefixes)
    }
    if released_execution_labels != set(scientific_sources):
        raise OrchestrationError(
            "formal current-checkout scientific source label set differs "
            "from the release"
        )
    for label, source in scientific_sources.items():
        current = {
            "path": str(source.resolve(strict=True)),
            "sha256": scientific_hashes[label],
        }
        if released_sources.get(label) != current:
            raise OrchestrationError(
                "formal current-checkout source differs from release: "
                f"{label}"
            )


def _reject_test_only_release(release: Mapping[str, Any]) -> None:
    if any(
        record.get("label") == "test_only/runtime_marker.json"
        for record in release["scientific_source_records"]
    ):
        raise OrchestrationError(
            "formal CLI refuses a release created with injected test RuntimeHooks"
        )


def command_run_phase(args: argparse.Namespace) -> int:
    if not args.auto:
        raise OrchestrationError("formal orchestration requires explicit --auto")
    protocol_path, protocol, server_path, server = _load_protocol_and_server(args)
    paths = _resolved_server_paths(server)
    runtime_identity = _stable_runtime_identity(
        _validate_runtime_identity(paths)
    )
    project_root = experiment_root()
    adapter_source = _resolve_adapter_source_without_import(args.adapter)
    pre_order, formal_order = split_formal_order(protocol)
    runtime_adapter_paths = [adapter_source]
    runtime_adapter_paths.extend(
        path.resolve(strict=True) for path in args.adapter_source
    )
    adapter_sources: dict[str, Path] = {}
    for source in runtime_adapter_paths:
        label = f"server_adapter/{source.name}"
        existing = adapter_sources.get(label)
        if existing is not None and existing != source:
            raise ValueError("runtime adapter source basenames must be unique")
        adapter_sources[label] = source
    scientific_sources = _scientific_source_paths(
        protocol,
        project_root=project_root,
    )
    scientific_sources.update(adapter_sources)
    scientific_hashes = {
        label: sha256_file(source)
        for label, source in scientific_sources.items()
    }
    runtime_facts = {
        "dependency_probe": dependency_probe(),
        "runtime_identity": runtime_identity,
        "server_config_sha256": sha256_file(server_path),
        "server_change_control": server["change_control"],
    }
    if args.phase == "preparation":
        signature = compute_preparation_signature(
            protocol_path=protocol_path,
            server_path=server_path,
            scientific_input_hashes=scientific_hashes,
            scientific_source_paths={
                label: str(source)
                for label, source in scientific_sources.items()
            },
        )
        phase_root = paths["runs_root"] / "preparation" / signature
        order = pre_order
        shared: dict[str, Any] = {
            "scientific_input_hashes": scientific_hashes,
            "scientific_source_paths": {
                label: str(source)
                for label, source in scientific_sources.items()
            },
        }
    else:
        _require_offline_model_access(server)
        if args.release_lock is None:
            raise ValueError("--release-lock is required for the formal phase")
        release = validate_release_lock(
            args.release_lock.resolve(),
            protocol=protocol,
            protocol_path=protocol_path,
        )
        _reject_test_only_release(release)
        _validate_current_checkout_sources(
            release=release,
            scientific_sources=scientific_sources,
            scientific_hashes=scientific_hashes,
        )
        validate_model_asset_manifest(
            Path(release["model_asset_manifest"]["path"]),
            cache_dir=paths["model_cache_dir"],
            protocol=protocol,
        )
        signature = str(release["release_signature"])
        released_adapter_hashes = {
            str(record["label"]): str(record["sha256"])
            for record in release["adapter_sources"]
        }
        runtime_adapter_hashes = {
            label: sha256_file(source)
            for label, source in adapter_sources.items()
        }
        if released_adapter_hashes != runtime_adapter_hashes:
            raise OrchestrationError(
                "formal runtime adapter source set differs from release freeze"
            )
        phase_root = paths["runs_root"] / "formal" / signature
        order = formal_order
        shared = {
            "release_lock_path": str(args.release_lock.resolve()),
            "release": release,
        }
    handlers, imported_adapter_source = _load_stage_handlers(
        args.adapter,
        protocol=protocol,
        server=server,
        project_root=project_root,
        expected_source=adapter_source,
    )
    if imported_adapter_source != adapter_source:
        raise OrchestrationError("adapter source changed during import")
    missing = sorted(set(order) - set(handlers))
    if missing:
        raise OrchestrationError(
            f"server adapter does not implement this phase: {missing}"
        )
    context = StageContext(
        protocol=protocol,
        server=server,
        project_root=project_root,
        protocol_path=protocol_path,
        server_path=server_path,
        phase_root=phase_root,
        runtime_facts=runtime_facts,
        shared=shared,
    )
    runner = StrictStageRunner(
        context=context,
        phase_signature=signature,
        ordered_stages=order,
        handlers={stage: handlers[stage] for stage in order},
    )
    completed = runner.run(resume=bool(args.resume))
    _print_json(
        {
            "status": "COMPLETE",
            "phase": args.phase,
            "signature": signature,
            "phase_root": str(phase_root),
            "completed_stages": list(completed),
            "shared_state": str(runner.state_path),
        }
    )
    return 0


def command_resolve_blocker(args: argparse.Namespace) -> int:
    """Archive one explicitly recoverable blocker and retain all evidence."""

    phase_root = args.phase_root.resolve(strict=True)
    manifest = read_json(phase_root / "run_manifest.json")
    required = {
        "schema_version",
        "protocol_id",
        "release_signature",
        "formal_order",
        "runtime_facts",
        "created_at_utc",
    }
    if set(manifest) != required or manifest["schema_version"] != 1:
        raise OrchestrationError("run manifest schema changed")
    signature = str(manifest["release_signature"])
    if signature != args.expected_signature:
        raise OrchestrationError(
            "explicit expected signature differs from the phase run manifest"
        )
    order = manifest["formal_order"]
    if (
        not isinstance(order, list)
        or not order
        or any(not isinstance(stage, str) or not stage for stage in order)
    ):
        raise OrchestrationError("run manifest formal_order is invalid")
    store = RunArtifacts(
        root=phase_root,
        protocol_id=str(manifest["protocol_id"]),
        release_signature=signature,
        formal_order=tuple(order),
    )
    resolution_path = store.resolve_failure(reason=args.reason)
    _print_json(
        {
            "status": "RESOLVED",
            "phase_root": str(phase_root),
            "phase_signature": signature,
            "resolution": str(resolution_path),
            "note": "resume remains explicit; no stage was automatically retried",
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchdoor-mvp",
        description="Auditable Qwen3.5-9B Switch-Door thinking/LoRA experiment",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=experiment_root() / "config" / "protocol.json",
    )
    parser.add_argument(
        "--server",
        type=Path,
        default=experiment_root() / "config" / "server.local.json",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    preflight = commands.add_parser("preflight")
    preflight.add_argument("--cuda", action="store_true")
    prepare = commands.add_parser("prepare-data")
    prepare.add_argument("--mini", action="store_true")
    audit = commands.add_parser("audit-data")
    audit.add_argument("--release", type=Path, required=True)
    audit.add_argument("--mini", action="store_true")
    gate_report = commands.add_parser("build-gate-attestation")
    gate_report.add_argument("--release", type=Path, required=True)
    gate_report.add_argument("--model-lock-dir", type=Path, required=True)
    gate_report.add_argument("--g3-predictions", type=Path, required=True)
    gate_report.add_argument("--g3t-predictions", type=Path, required=True)
    gate_report.add_argument(
        "--g4-calibration-predictions",
        type=Path,
        required=True,
    )
    gate_report.add_argument("--g4-dev-predictions", type=Path, required=True)
    gate_report.add_argument("--output", type=Path, required=True)
    freeze = commands.add_parser("freeze-release")
    freeze.add_argument("--release", type=Path, required=True)
    freeze.add_argument("--model-lock-dir", type=Path, required=True)
    freeze.add_argument("--gates-report", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument(
        "--adapter-source",
        type=Path,
        action="append",
        default=[],
        help="server adapter source to bind; repeat for multiple files",
    )
    locks = commands.add_parser("model-locks")
    locks.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("evaluate-rgb")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--public-root", type=Path, required=True)
    evaluate.add_argument("--prompt", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--condition", required=True)
    evaluate.add_argument(
        "--thinking-mode",
        choices=("off", "on"),
        required=True,
        help="official Qwen chat-template hard switch; part of request identity",
    )
    evaluate.add_argument("--seed", type=int)
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument("--processor-lock", type=Path, required=True)
    evaluate.add_argument("--selected-checkpoints-manifest", type=Path)
    evaluate.add_argument("--target-lock", type=Path)
    selected = commands.add_parser("select-checkpoints")
    selected.add_argument("--target-lock", type=Path, required=True)
    selected.add_argument(
        "--training-result",
        action="append",
        required=True,
        help="repeat exactly once per formal seed: SEED=/absolute/training_result.json",
    )
    selected.add_argument("--output", type=Path, required=True)
    commands.add_parser("mock-smoke")
    run = commands.add_parser("run-phase")
    run.add_argument("--phase", choices=("preparation", "formal"), required=True)
    run.add_argument("--adapter", required=True, help="module:function factory")
    run.add_argument(
        "--adapter-source",
        type=Path,
        action="append",
        default=[],
        help="additional imported adapter source; repeat for every helper module",
    )
    run.add_argument("--release-lock", type=Path)
    run.add_argument("--auto", action="store_true")
    run.add_argument("--resume", action="store_true")
    resolve = commands.add_parser("resolve-blocker")
    resolve.add_argument("--phase-root", type=Path, required=True)
    resolve.add_argument("--expected-signature", required=True)
    resolve.add_argument("--reason", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "validate": command_validate,
        "preflight": command_preflight,
        "prepare-data": command_prepare_data,
        "audit-data": command_audit_data,
        "build-gate-attestation": command_build_gate_attestation,
        "freeze-release": command_freeze_release,
        "model-locks": command_model_locks,
        "evaluate-rgb": command_evaluate_rgb,
        "select-checkpoints": command_select_checkpoints,
        "mock-smoke": command_mock_smoke,
        "run-phase": command_run_phase,
        "resolve-blocker": command_resolve_blocker,
    }
    try:
        return handlers[args.command](args)
    except (
        BackendError,
        OrchestrationError,
        FileExistsError,
        FileNotFoundError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
