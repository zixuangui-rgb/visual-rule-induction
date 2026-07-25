from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping
from unittest.mock import patch

from support import EXPERIMENT_ROOT

from switchdoor_mvp.artifacts import (
    atomic_write_json,
    canonical_json_text,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
)
from switchdoor_mvp.cli import (
    _reject_test_only_release,
    _resolve_adapter_source_without_import,
    _validate_current_checkout_sources,
)
from switchdoor_mvp.model_backend import (
    BackendError,
    GenerationRequest,
    GenerationResult,
    HuggingFaceQwenBackend,
)
from switchdoor_mvp.evaluation import load_public_manifest
from switchdoor_mvp.orchestrator import (
    OrchestrationError,
    StageBlocked,
    StageContext,
    StrictStageRunner,
    split_formal_order,
    validate_release_lock,
)
from switchdoor_mvp.protocol import load_protocol
from switchdoor_mvp.reference_adapter import (
    STAGE_ARTIFACT_CONTRACTS,
    STAGES,
    _stable_environment_lock,
    build_reference_handlers,
)
from switchdoor_mvp.training import (
    TrainingResult,
    ValidationSnapshot,
    build_group_block_data_order,
)

PROJECT_ROOT = EXPERIMENT_ROOT


class _PerfectBackend:
    def __init__(self, runtime: "_FakeRuntime") -> None:
        self.runtime = runtime

    @property
    def environment_report(self) -> Mapping[str, Any]:
        return {"backend": "fake", "formal_model": True}

    def generate(self, request: GenerationRequest) -> GenerationResult:
        prepared = next(self.runtime.prepared_parent.glob("switchdoor-v1-*"))
        if request.request_id.startswith("perception_calibration."):
            fixture_id = request.request_id.rsplit(".", 1)[1]
            labels = {
                row["fixture_id"]: row["target"]
                for row in read_jsonl(
                    prepared / "scorer_only" / "labels" / "perception.jsonl"
                )
            }
            target = labels[fixture_id]
        elif request.request_id.startswith("rule_use."):
            episode_id = request.request_id.rsplit(".", 1)[1]
            subset = {
                row["episode_id"]: row
                for row in read_jsonl(
                    prepared / "controls" / "rule_use_subset.jsonl"
                )
            }[episode_id]
            gold = subset["gold_next_state"]
            target = {
                "agent": gold["agent"],
                "red_door": gold["doors"]["red"],
                "blue_door": gold["doors"]["blue"],
                "terminated": gold["terminated"],
            }
        else:
            episode_id = request.request_id.rsplit(".", 1)[1]
            labels: dict[str, Mapping[str, Any]] = {}
            for split in ("calibration", "train", "dev", "final"):
                labels.update(
                    {
                        row["episode_id"]: row["target"]
                        for row in read_jsonl(
                            prepared
                            / "scorer_only"
                            / "labels"
                            / f"{split}.jsonl"
                        )
                    }
                )
            target = labels[episode_id]
        raw = json.dumps(target, separators=(",", ":"), sort_keys=True)
        return GenerationResult(
            request_id=request.request_id,
            raw_text=raw,
            request_sha256=request.request_sha256,
            completion_sha256=sha256_bytes(raw.encode()),
            prompt_tokens=None,
            completion_tokens=None,
            backend="fake",
            metadata={"formal_model": False, "test_only": True},
        )


class _FakeRuntime:
    """No Torch/model imports; only deterministic responses for route tests."""

    def __init__(self, prepared_parent: Path) -> None:
        self.prepared_parent = prepared_parent
        self.training_callbacks_seen = 0
        self.model_asset_validations_seen = 0

    def static_checks(self, *, project_root: Path) -> Mapping[str, Any]:
        return {"status": "PASS", "test_only": True}

    def preflight(
        self, *, protocol: Mapping[str, Any], server: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return {
            "status": "PASS",
            "test_only": True,
            "environment_lock": self.capture_environment(
                protocol=protocol,
                server=server,
            ),
        }

    def capture_environment(
        self, *, protocol: Mapping[str, Any], server: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return {
            "schema_version": 1,
            "protocol_id": protocol["protocol_id"],
            "model": {
                "model_id": protocol["model"]["model_id"],
                "revision": protocol["model"]["revision"],
            },
            "dependencies": {"test_only": True},
            "cuda": {"test_only": True},
            "runtime_config": dict(server["runtime"]),
            "formal_offline": bool(
                server["network"]["offline_during_formal_run"]
            ),
            "test_only": True,
        }

    def build_model_locks(
        self,
        *,
        protocol: Mapping[str, Any],
        server: Mapping[str, Any],
        output_dir: Path,
    ) -> Mapping[str, Any]:
        output_dir.mkdir(parents=True)
        for name in (
            "model_asset_manifest.json",
            "processor_interface_lock.json",
            "lora_target_lock.json",
        ):
            atomic_write_json(
                output_dir / name,
                {
                    "test_only": True,
                    "protocol_id": protocol["protocol_id"],
                    "name": name,
                },
            )
        report = {"status": "PASS", "test_only": True}
        atomic_write_json(output_dir / "compatibility_report.json", report)
        return report

    def load_backend(self, **_: Any) -> _PerfectBackend:
        return _PerfectBackend(self)

    def validate_backend(self, **_: Any) -> Mapping[str, Any]:
        adapter_path = _.get("adapter_path")
        return {
            "backend": "fake",
            "formal_model": True,
            "test_only": True,
            "adapter_path": str(adapter_path) if adapter_path else None,
            "parameter_audit": {
                "trainable_parameter_numel": 0,
                "adapter_or_lora_parameter_tensor_count": (
                    2 if adapter_path else 0
                ),
            },
        }

    def validate_model_assets(self, **_: Any) -> Mapping[str, Any]:
        self.model_asset_validations_seen += 1
        return {"status": "PASS", "test_only": True}

    def validate_clean_training_model(self, **_: Any) -> Mapping[str, Any]:
        return {
            "total_parameter_numel": 1,
            "trainable_parameter_numel": 0,
            "adapter_or_lora_parameter_tensor_count": 0,
            "test_only": True,
        }

    def load_clean_training_model(self, **kwargs: Any) -> Any:
        protocol = kwargs["protocol"]
        return SimpleNamespace(
            model=object(),
            processor=object(),
            device="fake",
            model_id=protocol["model"]["model_id"],
            revision=protocol["model"]["revision"],
            adapter_path=None,
        )

    def backend_from_training_model(self, **_: Any) -> Any:
        raise AssertionError("training is not used by this preparation-route test")

    def train_seed(self, **kwargs: Any) -> TrainingResult:
        self.training_callbacks_seen += int(callable(kwargs["evaluation_callback"]))
        protocol = kwargs["protocol"]
        seed = int(kwargs["seed"])
        tiny = seed == int(protocol["gates"]["G5"]["seed"])
        total = 16 if tiny else 64
        total_steps = int(
            protocol["gates"]["G5"]["max_optimizer_steps"]
            if tiny
            else protocol["lora"]["max_training_steps"]
        )
        interval = int(
            protocol["gates"]["G5"]["eval_interval_steps"]
            if tiny
            else protocol["lora"]["eval_interval_steps"]
        )
        output_root = Path(kwargs["output_root"])
        output_root.mkdir(parents=True, exist_ok=False)
        examples = tuple(kwargs["train_examples"])
        accumulation = int(kwargs["gradient_accumulation_steps"])
        order = build_group_block_data_order(
            examples=examples,
            optimizer_steps=total_steps,
            accumulation_steps=accumulation,
            seed=seed,
            within_group_rule_order=protocol["lora"]["within_group_rule_order"],
        )
        order_sha256 = sha256_bytes(canonical_json_text(order).encode())
        atomic_write_json(
            output_root / "data_order.json",
            {
                "schema_version": 1,
                "seed": seed,
                "episode_ids": [examples[index].episode_id for index in order],
                "sha256": order_sha256,
            },
        )
        optimizer_contract = {
            "name": "torch.optim.AdamW",
            "learning_rate": float(protocol["lora"]["learning_rate"]),
            "betas": [
                float(value) for value in protocol["lora"]["optimizer_betas"]
            ],
            "eps": float(protocol["lora"]["optimizer_epsilon"]),
            "weight_decay": float(protocol["lora"]["weight_decay"]),
            "scheduler": str(protocol["lora"]["lr_scheduler"]),
            "warmup_steps": math.ceil(
                total_steps * float(protocol["lora"]["warmup_ratio"])
            ),
            "gradient_clipping": float(
                protocol["lora"]["gradient_clipping"]
            ),
            "micro_batch_size": int(kwargs["micro_batch_size"]),
            "gradient_accumulation_steps": accumulation,
            "world_size": 1,
            "effective_batch_size": int(kwargs["micro_batch_size"])
            * accumulation,
            "gradient_checkpointing": bool(kwargs["gradient_checkpointing"]),
            "packing": False,
            "truncation": False,
            "data_order_sha256": order_sha256,
        }
        atomic_write_json(
            output_root / "optimizer_contract.json",
            optimizer_contract,
        )
        snapshots: list[ValidationSnapshot] = []
        for step in range(interval, total_steps + 1, interval):
            checkpoint = (
                output_root / f"checkpoint-step-{step:06d}"
            ).resolve()
            checkpoint.mkdir()
            (checkpoint / "adapter_model.safetensors").write_bytes(
                f"fake-adapter-{seed}-{step}".encode()
            )
            atomic_write_json(
                checkpoint / "training_state.json",
                {
                    "schema_version": 1,
                    "seed": seed,
                    "step": step,
                    "data_order_sha256": order_sha256,
                    "optimizer_contract": optimizer_contract,
                },
            )
            snapshots.append(
                ValidationSnapshot(
                    checkpoint_path=str(checkpoint),
                    step=step,
                    parse_count=total,
                    exact_count=total,
                    total=total,
                    private_probe_accuracy=1.0,
                    completion_loss=0.1,
                )
            )
        best = snapshots[0]
        result = TrainingResult(
            seed=seed,
            optimizer_steps=total_steps,
            best_checkpoint=best.checkpoint_path,
            best_step=best.step,
            best_dev_rule_exact_match=1.0,
            evaluations=tuple(snapshots),
            data_order_sha256=order_sha256,
            trainable_contract={
                "test_only": True,
                "production_claims_forbidden": True,
            },
            optimizer_contract=optimizer_contract,
        )
        atomic_write_json(output_root / "training_result.json", result.to_dict())
        return result

    def cleanup(self) -> None:
        return None


class ReferenceAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protocol = load_protocol(PROJECT_ROOT / "config" / "protocol.json")

    def _server(self, root: Path, scheduler: str = "none") -> dict[str, Any]:
        cache = root / "cache"
        prepared = root / "prepared"
        runs = root / "runs"
        for path in (cache, prepared, runs):
            path.mkdir()
        return {
            "schema_version": 1,
            "python_executable": sys.executable,
            "repository_root": str(PROJECT_ROOT),
            "model_cache_dir": str(cache),
            "prepared_root": str(prepared),
            "runs_root": str(runs),
            "network": {
                "allow_download_during_preparation": False,
                "offline_during_formal_run": True,
            },
            "runtime": {
                "visible_gpu_ids": [0],
                "evaluation_gpu_id": 0,
                "max_parallel_lora_jobs": 1,
                "dataloader_workers": 0,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 16,
                "world_size_per_lora_job": 1,
                "attention_implementation": "auto",
                "device_map_strategy": "single_gpu",
                "gradient_checkpointing": True,
                "require_bfloat16": True,
                "expected_gpu_name_contains": "",
            },
            "scheduler": {"kind": scheduler, "wall_clock_hours": 48},
            "change_control": {"approved_environment_deviations": []},
        }

    def _context(
        self,
        root: Path,
        server: Mapping[str, Any],
    ) -> StageContext:
        server_path = root / "server.json"
        atomic_write_json(server_path, server)
        return StageContext(
            protocol=self.protocol,
            server=server,
            project_root=PROJECT_ROOT,
            protocol_path=PROJECT_ROOT / "config" / "protocol.json",
            server_path=server_path,
            phase_root=root / "phase",
            runtime_facts={"test_only": True},
            shared={"scientific_input_hashes": {}},
        )

    def test_factory_covers_exact_frozen_order_and_artifact_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            server = self._server(root)
            handlers = build_reference_handlers(
                protocol=self.protocol,
                server=server,
                project_root=PROJECT_ROOT,
                runtime=_FakeRuntime(Path(server["prepared_root"])),
                allow_test_runtime=True,
            )
            self.assertEqual(tuple(handlers), STAGES)
            self.assertEqual(set(STAGE_ARTIFACT_CONTRACTS), set(STAGES))
            self.assertTrue(all(STAGE_ARTIFACT_CONTRACTS[stage] for stage in STAGES))

    def test_formal_source_precheck_rejects_other_checkout_before_import(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            old = root / "old"
            current = root / "current"
            old.mkdir()
            current.mkdir()
            sentinel = root / "factory-ran.txt"
            adapter_text = (
                "from pathlib import Path\n"
                f"Path({str(sentinel)!r}).write_text('executed')\n"
                "def factory(**kwargs): return {}\n"
            )
            for checkout in (old, current):
                (checkout / "sentinel_adapter.py").write_text(
                    adapter_text,
                    encoding="utf-8",
                )
            (old / "scoring.py").write_text("VALUE = 1\n", encoding="utf-8")
            (current / "scoring.py").write_text("VALUE = 2\n", encoding="utf-8")
            with patch.object(sys, "path", [str(current), *sys.path]):
                resolved = _resolve_adapter_source_without_import(
                    "sentinel_adapter:factory"
                )
            self.assertEqual(
                resolved,
                (current / "sentinel_adapter.py").resolve(strict=True),
            )
            self.assertFalse(sentinel.exists())
            current_sources = {
                "server_adapter/sentinel_adapter.py": resolved,
                "src/switchdoor_mvp/scoring.py": current / "scoring.py",
            }
            release = {
                "scientific_source_records": [
                    {
                        "label": label,
                        "path": str(path),
                        "sha256": sha256_file(path),
                    }
                    for label, path in (
                        (
                            "server_adapter/sentinel_adapter.py",
                            old / "sentinel_adapter.py",
                        ),
                        (
                            "src/switchdoor_mvp/scoring.py",
                            old / "scoring.py",
                        ),
                    )
                ]
            }
            with self.assertRaisesRegex(
                OrchestrationError,
                "current-checkout source differs",
            ):
                _validate_current_checkout_sources(
                    release=release,
                    scientific_sources=current_sources,
                    scientific_hashes={
                        label: sha256_file(path)
                        for label, path in current_sources.items()
                    },
                )
            self.assertFalse(sentinel.exists())

    def test_environment_lock_ignores_node_uuid_but_binds_capability(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            server = self._server(Path(raw))
            dependencies = {"python": "3.12", "packages": {"torch": "2.x"}}

            def cuda(uuid: str, physical: str) -> dict[str, Any]:
                return {
                    "torch": "2.x",
                    "cuda_available": True,
                    "torch_cuda_version": "12.8",
                    "cuda_driver_api_version": 12080,
                    "cudnn_version": 9100,
                    "bf16_supported": True,
                    "devices": [
                        {
                            "logical_index": 0,
                            "name": "NVIDIA H800",
                            "total_memory_bytes": 80,
                            "capability": [9, 0],
                            "uuid": uuid,
                        }
                    ],
                    "nvidia_smi": {
                        "status": "PASS",
                        "devices": [
                            {
                                "physical_index": physical,
                                "uuid": uuid,
                                "name": "NVIDIA H800",
                                "driver_version": "570.00",
                            }
                        ],
                    },
                }

            first = _stable_environment_lock(
                protocol=self.protocol,
                server=server,
                dependencies=dependencies,
                cuda=cuda("GPU-node-a", "0"),
            )
            second = _stable_environment_lock(
                protocol=self.protocol,
                server=server,
                dependencies=dependencies,
                cuda=cuda("GPU-node-b", "7"),
            )
            self.assertEqual(first, second)
            changed = cuda("GPU-node-c", "1")
            changed["devices"][0]["capability"] = [8, 0]
            self.assertNotEqual(
                first,
                _stable_environment_lock(
                    protocol=self.protocol,
                    server=server,
                    dependencies=dependencies,
                    cuda=changed,
                ),
            )

    def test_preparation_rejects_environment_change_after_preflight(self) -> None:
        class _ChangingRuntime(_FakeRuntime):
            def __init__(self, prepared_parent: Path) -> None:
                super().__init__(prepared_parent)
                self.capture_calls = 0

            def capture_environment(self, **kwargs: Any) -> Mapping[str, Any]:
                self.capture_calls += 1
                value = dict(super().capture_environment(**kwargs))
                if self.capture_calls >= 2:
                    value["dependencies"] = {"test_only": True, "changed": True}
                return value

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            server = self._server(root)
            runtime = _ChangingRuntime(Path(server["prepared_root"]))
            handlers = build_reference_handlers(
                protocol=self.protocol,
                server=server,
                project_root=PROJECT_ROOT,
                runtime=runtime,
                allow_test_runtime=True,
            )
            pre_order, _ = split_formal_order(self.protocol)
            signature = "b" * 64
            context = self._context(root, server)
            context.phase_root = (
                Path(server["runs_root"]) / "preparation" / signature
            )
            runner = StrictStageRunner(
                context=context,
                phase_signature=signature,
                ordered_stages=pre_order,
                handlers={stage: handlers[stage] for stage in pre_order},
            )
            with self.assertRaisesRegex(StageBlocked, "Do not resume"):
                runner.run(resume=False)
            self.assertEqual(
                runner.store.completed_stages(),
                ("STATIC_CHECKS", "SERVER_PREFLIGHT"),
            )

    def test_formal_cli_rejects_explicit_test_runtime_release(self) -> None:
        with self.assertRaisesRegex(OrchestrationError, "test RuntimeHooks"):
            _reject_test_only_release(
                {
                    "scientific_source_records": [
                        {"label": "test_only/runtime_marker.json"}
                    ]
                }
            )

    def test_slurm_requires_outer_allocation_instead_of_hidden_submission(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            server = self._server(root, scheduler="slurm")
            handlers = build_reference_handlers(
                protocol=self.protocol,
                server=server,
                project_root=PROJECT_ROOT,
                runtime=_FakeRuntime(Path(server["prepared_root"])),
                allow_test_runtime=True,
            )
            with self.assertRaisesRegex(StageBlocked, "outer sbatch"):
                handlers["STATIC_CHECKS"](self._context(root, server))
            allocated_context = self._context(root / "allocated", server)
            with patch.dict("os.environ", {"SLURM_JOB_ID": "12345"}):
                outcome = handlers["STATIC_CHECKS"](allocated_context)
            self.assertEqual(outcome.details["status"], "PASS")

    def test_external_control_manifest_keeps_every_frame_under_public_root(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            public = root / "prepared" / "public"
            frame = public / "frames" / "opaque.png"
            frame.parent.mkdir(parents=True)
            frame.write_bytes(b"fixture")
            external = root / "phase" / "control.jsonl"
            external.parent.mkdir()
            external.write_text(
                json.dumps(
                    {
                        "schema_version": "switchdoor-rgb-v1",
                        "episode_id": "opaque",
                        "input": {
                            "frame_paths": ["frames/opaque.png"],
                            "actions": [],
                        },
                    }
                )
                + "\n"
            )
            rows = load_public_manifest(
                external,
                public_root=public,
                allow_empty_history=True,
                allow_external_manifest=True,
            )
            self.assertEqual(len(rows), 1)
            external.write_text(
                json.dumps(
                    {
                        "schema_version": "switchdoor-rgb-v1",
                        "episode_id": "opaque",
                        "input": {
                            "frame_paths": [str(root / "secret.png")],
                            "actions": [],
                        },
                    }
                )
                + "\n"
            )
            with self.assertRaisesRegex(ValueError, "escapes public root"):
                load_public_manifest(
                    external,
                    public_root=public,
                    allow_empty_history=True,
                    allow_external_manifest=True,
                )

    def test_real_backend_accepts_text_only_oracle_but_requires_pixels_for_rgb(self) -> None:
        class _Tensor:
            def __init__(
                self,
                *,
                count: int = 1,
                shape: tuple[int, ...] | None = None,
            ) -> None:
                self._count = count
                self.shape = shape

            def to(self, _: str) -> "_Tensor":
                return self

            def numel(self) -> int:
                return self._count

        class _Processor:
            def apply_chat_template(self, *_: Any, **__: Any) -> Mapping[str, Any]:
                return {"input_ids": _Tensor(), "attention_mask": _Tensor()}

        backend = object.__new__(HuggingFaceQwenBackend)
        backend.loaded = SimpleNamespace(processor=_Processor(), device="cuda:0")
        text = ({"role": "user", "content": [{"type": "text", "text": "oracle"}]},)
        self.assertIn("input_ids", backend._prepare_inputs(text))
        rgb = (
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "rgb"},
                    {"type": "image", "path": "/tmp/frame.png"},
                ],
            },
        )
        with self.assertRaisesRegex(BackendError, "no pixel_values"):
            backend._prepare_inputs(rgb)

        class _NineImageProcessor:
            def __init__(self, grid_rows: int) -> None:
                self.grid_rows = grid_rows

            def apply_chat_template(self, *_: Any, **__: Any) -> Mapping[str, Any]:
                return {
                    "input_ids": _Tensor(),
                    "attention_mask": _Tensor(),
                    "pixel_values": _Tensor(count=128),
                    "image_grid_thw": _Tensor(
                        count=self.grid_rows * 3,
                        shape=(self.grid_rows, 3),
                    ),
                }

        nine_rgb = (
            {
                "role": "user",
                "content": [
                    {"type": "image", "path": f"/tmp/frame-{index}.png"}
                    for index in range(9)
                ],
            },
        )
        backend.loaded = SimpleNamespace(
            processor=_NineImageProcessor(9),
            device="cuda:0",
        )
        self.assertIn("pixel_values", backend._prepare_inputs(nine_rgb))
        backend.loaded = SimpleNamespace(
            processor=_NineImageProcessor(1),
            device="cuda:0",
        )
        with self.assertRaisesRegex(BackendError, "every requested image"):
            backend._prepare_inputs(nine_rgb)

    def test_fake_runtime_executes_all_twelve_stages_and_receipt_handoffs(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            server = self._server(root)
            runtime = _FakeRuntime(Path(server["prepared_root"]))
            handlers = build_reference_handlers(
                protocol=self.protocol,
                server=server,
                project_root=PROJECT_ROOT,
                runtime=runtime,
                allow_test_runtime=True,
            )
            pre_order, formal_order = split_formal_order(self.protocol)
            prep_signature = "a" * 64
            context = self._context(root, server)
            context.phase_root = (
                Path(server["runs_root"]) / "preparation" / prep_signature
            )
            adapter_source = PROJECT_ROOT / "src" / "switchdoor_mvp" / "reference_adapter.py"
            wrapper_helper = root / "server_wrapper_helper.py"
            wrapper_helper.write_text(
                "def server_path_only_helper(): return 'test-only'\n",
                encoding="utf-8",
            )
            context.shared["scientific_input_hashes"] = {
                "server_adapter/reference_adapter.py": sha256_file(adapter_source),
                "server_adapter/server_wrapper_helper.py": sha256_file(
                    wrapper_helper
                ),
                "docs/PROVENANCE_AND_DECISIONS.zh.md": sha256_file(
                    PROJECT_ROOT / "docs" / "PROVENANCE_AND_DECISIONS.zh.md"
                ),
            }
            context.shared["scientific_source_paths"] = {
                "server_adapter/reference_adapter.py": str(
                    adapter_source.resolve(strict=True)
                ),
                "server_adapter/server_wrapper_helper.py": str(
                    wrapper_helper.resolve(strict=True)
                ),
                "docs/PROVENANCE_AND_DECISIONS.zh.md": str(
                    (
                        PROJECT_ROOT
                        / "docs"
                        / "PROVENANCE_AND_DECISIONS.zh.md"
                    ).resolve(strict=True)
                ),
            }
            prep_runner = StrictStageRunner(
                context=context,
                phase_signature=prep_signature,
                ordered_stages=pre_order,
                handlers={stage: handlers[stage] for stage in pre_order},
            )
            self.assertEqual(prep_runner.run(resume=False), pre_order)
            attestation = Path(context.shared["gates_attestation"])
            self.assertTrue(attestation.is_file())
            gates = json.loads(attestation.read_text())
            self.assertEqual(gates["gates"]["G3"]["denominator"], 32)
            self.assertTrue(
                all(value == 32 for value in gates["gates"]["G3"]["field_correct"].values())
            )
            self.assertEqual(gates["gates"]["G4"]["calibration"]["exact_count"], 16)
            self.assertEqual(gates["gates"]["G4"]["dev"]["exact_count"], 64)
            release_path = Path(context.shared["release_lock_path"])
            release = validate_release_lock(
                release_path,
                protocol=self.protocol,
                protocol_path=PROJECT_ROOT / "config" / "protocol.json",
            )
            self.assertEqual(
                {
                    row["label"] for row in release["adapter_sources"]
                },
                {
                    "server_adapter/reference_adapter.py",
                    "server_adapter/server_wrapper_helper.py",
                },
            )
            self.assertEqual(
                [
                    row["sha256"]
                    for row in release["scientific_source_records"]
                    if row["label"]
                    == "docs/PROVENANCE_AND_DECISIONS.zh.md"
                ],
                [self.protocol["provenance"]["decision_record_sha256"]],
            )
            formal_context = StageContext(
                protocol=self.protocol,
                server=server,
                project_root=PROJECT_ROOT,
                protocol_path=PROJECT_ROOT / "config" / "protocol.json",
                server_path=context.server_path,
                phase_root=Path(server["runs_root"])
                / "formal"
                / release["release_signature"],
                runtime_facts={"test_only": True},
                shared={
                    "release_lock_path": str(release_path),
                    "release": release,
                },
            )
            formal_runner = StrictStageRunner(
                context=formal_context,
                phase_signature=release["release_signature"],
                ordered_stages=formal_order,
                handlers={stage: handlers[stage] for stage in formal_order},
            )
            self.assertEqual(formal_runner.run(resume=False), formal_order)
            self.assertEqual(runtime.training_callbacks_seen, 4)
            self.assertGreaterEqual(runtime.model_asset_validations_seen, 3)
            summary = read_json(Path(formal_context.shared["final_summary"]))
            self.assertEqual(summary["validity"]["fixed_final_denominator"], 128)
            self.assertTrue(summary["validity"]["all_six_conditions"])
            report_dir = formal_context.phase_root / "stage_outputs" / "REPORT"
            self.assertTrue(any(report_dir.rglob("RESULTS.zh.md")))


if __name__ == "__main__":
    unittest.main()
