"""Write-once artifacts and fail-closed stage orchestration."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from support import protocol_copy

from switchdoor_mvp.artifacts import (
    RunArtifacts,
    StageReceipt,
    atomic_write_json,
    compute_release_signature,
)
from switchdoor_mvp.orchestrator import (
    OrchestrationError,
    StageBlocked,
    StageContext,
    StageOutcome,
    StrictStageRunner,
)


SIGNATURE = "a" * 64
INPUT_HASH = "b" * 64


def make_store(root: Path) -> RunArtifacts:
    return RunArtifacts(
        root=root,
        protocol_id="test-protocol",
        release_signature=SIGNATURE,
        formal_order=("A", "B", "C"),
    )


def write_output(root: Path, name: str, text: str = "output") -> Path:
    path = root / "outputs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class ReleaseSignatureTests(unittest.TestCase):
    def test_signature_is_order_invariant_but_binds_every_scientific_input(
        self,
    ) -> None:
        arguments = {
            "protocol_id": "switchdoor-test",
            "protocol_sha256": "1" * 64,
            "scientific_input_hashes": {
                "prompt.txt": "2" * 64,
                "renderer.json": "3" * 64,
            },
            "prepared_manifest_sha256": "4" * 64,
            "lora_target_lock_sha256": "5" * 64,
        }
        first = compute_release_signature(**arguments)
        reordered = compute_release_signature(
            **{
                **arguments,
                "scientific_input_hashes": {
                    "renderer.json": "3" * 64,
                    "prompt.txt": "2" * 64,
                },
            }
        )
        changed = compute_release_signature(
            **{
                **arguments,
                "scientific_input_hashes": {
                    "prompt.txt": "9" * 64,
                    "renderer.json": "3" * 64,
                },
            }
        )
        self.assertEqual(first, reordered)
        self.assertNotEqual(first, changed)
        self.assertEqual(len(first), 64)


class RunArtifactTests(unittest.TestCase):
    def test_manifest_is_idempotent_only_for_identical_runtime_facts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = make_store(Path(temporary))
            store.initialize({"gpu": "test", "world_size": 1})
            first = store.manifest_path.read_bytes()
            store.initialize({"world_size": 1, "gpu": "test"})
            self.assertEqual(first, store.manifest_path.read_bytes())
            with self.assertRaises(ValueError):
                store.initialize({"gpu": "different", "world_size": 1})

    def test_receipts_are_hash_verified_write_once_and_strictly_ordered(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = make_store(root)
            store.initialize({"runtime": "test"})
            with self.assertRaises(ValueError):
                store.write_receipt(
                    stage="B",
                    status="COMPLETED",
                    started_at_utc="2026-07-24T00:00:00+00:00",
                    input_hashes={"input": INPUT_HASH},
                    output_paths={"result": write_output(root, "b.txt")},
                )
            receipt = store.write_receipt(
                stage="A",
                status="COMPLETED",
                started_at_utc="2026-07-24T00:00:00+00:00",
                input_hashes={"input": INPUT_HASH},
                output_paths={"result": write_output(root, "a.txt")},
                details={"attempt": 1},
            )
            self.assertEqual(receipt.stage, "A")
            self.assertEqual(store.completed_stages(), ("A",))
            self.assertEqual(store.next_stage(), "B")
            with self.assertRaises(ValueError):
                store.write_receipt(
                    stage="A",
                    status="COMPLETED",
                    started_at_utc="2026-07-24T00:00:00+00:00",
                    input_hashes={"input": INPUT_HASH},
                    output_paths={"result": write_output(root, "a-again.txt")},
                )

            receipt_path = store.receipt_path("A")
            tampered = json.loads(receipt_path.read_text(encoding="utf-8"))
            tampered["details"]["attempt"] = 2
            receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                store.load_receipt("A")

    def test_resume_verification_rejects_a_receipt_after_a_gap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = make_store(root)
            store.initialize({"runtime": "test"})
            store.write_receipt(
                stage="A",
                status="COMPLETED",
                started_at_utc="2026-07-24T00:00:00+00:00",
                input_hashes={},
                output_paths={"result": write_output(root, "a.txt")},
            )
            c_receipt = StageReceipt(
                schema_version=2,
                protocol_id="test-protocol",
                stage="C",
                status="COMPLETED",
                release_signature=SIGNATURE,
                started_at_utc="2026-07-24T00:00:00+00:00",
                completed_at_utc="2026-07-24T00:00:01+00:00",
                input_hashes={},
                output_records={},
                details={},
            )
            atomic_write_json(store.receipt_path("C"), c_receipt.to_dict())
            with self.assertRaises(ValueError):
                store.verify_all_receipts()

    def test_receipt_filename_must_be_bound_to_its_signed_stage(self) -> None:
        """Moving a valid signed receipt must not impersonate another stage."""

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = make_store(root)
            store.initialize({"runtime": "test"})
            a_receipt = StageReceipt(
                schema_version=2,
                protocol_id="test-protocol",
                stage="A",
                status="COMPLETED",
                release_signature=SIGNATURE,
                started_at_utc="2026-07-24T00:00:00+00:00",
                completed_at_utc="2026-07-24T00:00:01+00:00",
                input_hashes={},
                output_records={},
                details={},
            )
            atomic_write_json(store.receipt_path("B"), a_receipt.to_dict())
            with self.assertRaises(ValueError):
                store.load_receipt("B")


class StrictStageRunnerTests(unittest.TestCase):
    def make_context(self, phase_root: Path) -> StageContext:
        protocol = protocol_copy()
        return StageContext(
            protocol=protocol,
            server={},
            project_root=phase_root.parent,
            protocol_path=phase_root.parent / "protocol.json",
            server_path=phase_root.parent / "server.json",
            phase_root=phase_root,
            runtime_facts={"backend": "fake"},
            shared={},
        )

    def handler(
        self,
        stage: str,
        calls: list[str],
    ):
        def run(context: StageContext) -> StageOutcome:
            calls.append(stage)
            output = context.output_path(stage, "result.txt")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(f"{stage}:{len(calls)}", encoding="utf-8")
            return StageOutcome(
                output_paths={"result": output},
                input_hashes={"input": INPUT_HASH},
                state_updates={f"{stage}_done": True},
                details={"call_index": len(calls)},
            )

        return run

    def test_concurrent_writer_is_rejected_by_phase_flock(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            phase_root = Path(temporary) / "phase"
            phase_root.mkdir()
            lock_handle = (phase_root / ".phase.lock").open(
                "a+",
                encoding="utf-8",
            )
            fcntl.flock(
                lock_handle.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
            try:
                context = self.make_context(phase_root)
                runner = StrictStageRunner(
                    context=context,
                    phase_signature=SIGNATURE,
                    ordered_stages=("A",),
                    handlers={"A": self.handler("A", [])},
                )
                with self.assertRaisesRegex(
                    OrchestrationError,
                    "another process",
                ):
                    runner.run(resume=False)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
                lock_handle.close()

    def test_fake_handlers_execute_in_order_and_write_verified_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            phase_root = Path(temporary) / "phase"
            context = self.make_context(phase_root)
            order = ("STAGE_A_FROZEN", "G5", "STAGE_B_LORA")
            calls: list[str] = []
            runner = StrictStageRunner(
                context=context,
                phase_signature=SIGNATURE,
                ordered_stages=order,
                handlers={
                    stage: self.handler(stage, calls)
                    for stage in order
                },
            )
            self.assertEqual(runner.run(resume=False), order)
            self.assertEqual(calls, list(order))
            self.assertEqual(runner.store.completed_stages(), order)
            self.assertTrue(all(context.shared[f"{stage}_done"] for stage in order))
            self.assertEqual(len(runner.store.verify_all_receipts()), len(order))
            with self.assertRaises(OrchestrationError):
                runner.run(resume=False)

    def test_resume_skips_completed_stage_and_restores_shared_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            phase_root = Path(temporary) / "phase"
            context = self.make_context(phase_root)
            order = ("STAGE_A_FROZEN", "G5", "STAGE_B_LORA")
            store = RunArtifacts(
                root=phase_root,
                protocol_id=str(context.protocol["protocol_id"]),
                release_signature=SIGNATURE,
                formal_order=order,
            )
            store.initialize(context.runtime_facts)
            snapshot = {
                "schema_version": 1,
                "phase_signature": SIGNATURE,
                "completed_stage": "STAGE_A_FROZEN",
                "shared": {"stage_a_value": "restored"},
            }
            snapshot_path = (
                phase_root
                / "state_snapshots"
                / "STAGE_A_FROZEN.json"
            )
            atomic_write_json(snapshot_path, snapshot)
            atomic_write_json(phase_root / "shared_state.json", snapshot)
            store.write_receipt(
                stage="STAGE_A_FROZEN",
                status="COMPLETED",
                started_at_utc="2026-07-24T00:00:00+00:00",
                input_hashes={},
                output_paths={
                    "result": write_output(phase_root, "stage-a.txt"),
                    "_shared_state_snapshot": snapshot_path,
                },
            )
            context.shared["stale"] = True
            calls: list[str] = []
            runner = StrictStageRunner(
                context=context,
                phase_signature=SIGNATURE,
                ordered_stages=order,
                handlers={
                    stage: self.handler(stage, calls)
                    for stage in order
                },
            )
            self.assertEqual(runner.run(resume=True), order)
            self.assertEqual(calls, ["G5", "STAGE_B_LORA"])
            self.assertEqual(context.shared["stage_a_value"], "restored")
            self.assertNotIn("stale", context.shared)

    def test_optimizer_stage_is_blocked_before_stage_a_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            phase_root = Path(temporary) / "phase"
            context = self.make_context(phase_root)
            calls: list[str] = []
            runner = StrictStageRunner(
                context=context,
                phase_signature=SIGNATURE,
                ordered_stages=("G5",),
                handlers={"G5": self.handler("G5", calls)},
            )
            with self.assertRaises(StageBlocked):
                runner.run(resume=False)
            self.assertEqual(calls, [])
            self.assertTrue((phase_root / "BLOCKER_REPORT.json").is_file())
            self.assertTrue((phase_root / "BLOCKER_REPORT.md").is_file())

    def test_receipt_v2_rehashes_directory_outputs_and_state_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            phase_root = Path(temporary) / "phase"
            context = self.make_context(phase_root)
            runner = StrictStageRunner(
                context=context,
                phase_signature=SIGNATURE,
                ordered_stages=("STAGE_A_FROZEN",),
                handlers={
                    "STAGE_A_FROZEN": self.handler(
                        "STAGE_A_FROZEN",
                        [],
                    )
                },
            )
            runner.run(resume=False)
            receipt = runner.store.load_receipt("STAGE_A_FROZEN")
            assert receipt is not None
            self.assertEqual(receipt.schema_version, 2)
            self.assertEqual(
                receipt.output_records["_shared_state_snapshot"]["kind"],
                "file",
            )

            output_dir = phase_root / "outputs" / "tree"
            output_dir.mkdir(parents=True)
            (output_dir / "one.txt").write_text("one", encoding="utf-8")
            (output_dir / "two.txt").write_text("two", encoding="utf-8")
            records = runner.store.validate_output_paths({"tree": output_dir})
            self.assertEqual(records["tree"]["kind"], "directory")
            self.assertEqual(records["tree"]["file_count"], 2)

            snapshot = (
                phase_root
                / "state_snapshots"
                / "STAGE_A_FROZEN.json"
            )
            snapshot.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.store.load_receipt("STAGE_A_FROZEN")

            tree_root = Path(temporary) / "tree-phase"
            tree_store = make_store(tree_root)
            tree_store.initialize({"runtime": "test"})
            tree = tree_root / "outputs" / "tree"
            tree.mkdir(parents=True)
            nested = tree / "nested.txt"
            nested.write_text("frozen", encoding="utf-8")
            tree_store.write_receipt(
                stage="A",
                status="COMPLETED",
                started_at_utc="2026-07-24T00:00:00+00:00",
                input_hashes={},
                output_paths={"tree": tree},
            )
            nested.write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                tree_store.load_receipt("A")

    def test_recoverable_blocker_resolution_is_archived_and_verified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = make_store(root)
            store.initialize({"runtime": "test"})
            blocker = store.write_failure(
                stage="A",
                error=RuntimeError("temporary environment failure"),
                recoverable=True,
                guidance="fix the environment",
            )
            markdown = root / "BLOCKER_REPORT.md"
            markdown.write_text("# blocker\n", encoding="utf-8")
            resolution_path = store.resolve_failure(
                reason="environment repaired and independently checked",
            )
            self.assertFalse(blocker.exists())
            self.assertFalse(markdown.exists())
            resolutions = store.verify_resolved_blockers()
            self.assertEqual(len(resolutions), 1)
            self.assertEqual(
                Path(resolutions[0]["blocker_archive"]).suffixes,
                [".blocker", ".json"],
            )
            archived = root / resolutions[0]["blocker_archive"]
            archived.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                store.verify_resolved_blockers()
            self.assertTrue(resolution_path.is_file())

    def test_receipt_write_crash_archives_orphan_state_then_restarts_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            phase_root = Path(temporary) / "phase"
            context = self.make_context(phase_root)
            context.shared["initial"] = "preserved"
            calls: list[str] = []
            runner = StrictStageRunner(
                context=context,
                phase_signature=SIGNATURE,
                ordered_stages=("STAGE_A_FROZEN",),
                handlers={
                    "STAGE_A_FROZEN": self.handler("STAGE_A_FROZEN", calls)
                },
            )
            with patch.object(
                runner.store,
                "write_receipt",
                side_effect=RuntimeError("simulated receipt fsync failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "receipt fsync"):
                    runner.run(resume=False)
            blocker = json.loads(
                (phase_root / "BLOCKER_REPORT.json").read_text(encoding="utf-8")
            )
            self.assertTrue(blocker["recoverable"])
            runner.store.resolve_failure(reason="receipt storage is healthy again")

            resumed_context = self.make_context(phase_root)
            resumed_context.shared["initial"] = "preserved"
            resumed_calls: list[str] = []
            resumed = StrictStageRunner(
                context=resumed_context,
                phase_signature=SIGNATURE,
                ordered_stages=("STAGE_A_FROZEN",),
                handlers={
                    "STAGE_A_FROZEN": self.handler(
                        "STAGE_A_FROZEN", resumed_calls
                    )
                },
            )
            self.assertEqual(
                resumed.run(resume=True),
                ("STAGE_A_FROZEN",),
            )
            self.assertEqual(resumed_calls, ["STAGE_A_FROZEN"])
            recovery_records = tuple(
                phase_root.glob("crash_recovery/*/recovery_record.json")
            )
            self.assertEqual(len(recovery_records), 1)
            recovery = json.loads(
                recovery_records[0].read_text(encoding="utf-8")
            )
            self.assertEqual(recovery["orphan_stage"], "STAGE_A_FROZEN")
            self.assertIsNone(recovery["restored_completed_stage"])
            self.assertTrue(
                (
                    recovery_records[0].parent
                    / "orphan_state_snapshot.json"
                ).is_file()
            )

    def test_model_runtime_failure_is_recoverable_but_gate_block_is_not(self) -> None:
        for error, expected in (
            (RuntimeError("CUDA OOM"), True),
            (StageBlocked("G5 threshold failed"), False),
        ):
            with self.subTest(error=type(error).__name__):
                with tempfile.TemporaryDirectory() as temporary:
                    phase_root = Path(temporary) / "phase"
                    context = self.make_context(phase_root)

                    def fail(_: StageContext, raised: BaseException = error) -> StageOutcome:
                        raise raised

                    runner = StrictStageRunner(
                        context=context,
                        phase_signature=SIGNATURE,
                        ordered_stages=("STAGE_A_FROZEN",),
                        handlers={"STAGE_A_FROZEN": fail},
                    )
                    with self.assertRaises(type(error)):
                        runner.run(resume=False)
                    blocker = json.loads(
                        (phase_root / "BLOCKER_REPORT.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(blocker["recoverable"], expected)


if __name__ == "__main__":
    unittest.main()
