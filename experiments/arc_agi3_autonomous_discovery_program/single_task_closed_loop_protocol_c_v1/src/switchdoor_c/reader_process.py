"""Persistent process isolation that enforces the registered hard Reader timeout."""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Self

from switchdoor_ab.contracts import Event
from switchdoor_ab.reader import QwenLoRAReader, ReaderTimeoutError, system_prompt

from .binding import parse_base_model_identity
from .experiment import InfrastructureError


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_sha256(path: str | Path) -> str:
    source = Path(path)
    files = sorted(candidate for candidate in source.rglob("*") if candidate.is_file())
    if not source.is_dir() or not files:
        raise RuntimeError("Reader adapter directory is missing or empty")
    digest = hashlib.sha256()
    for candidate in files:
        digest.update(str(candidate.relative_to(source)).encode())
        digest.update(bytes.fromhex(_file_sha256(candidate)))
    return digest.hexdigest()


def _reader_worker(
    connection: Any,
    *,
    model_name: str,
    base_model_identity: str,
    adapter_dir: str,
    expected_adapter_tree_sha256: str,
    expected_reader_prompt_sha256: str,
    device: str | None,
    max_new_tokens: int,
    timeout_seconds: float,
    cache_dir: str | None,
) -> None:
    """Load one frozen Reader and serve deterministic requests until closed."""

    try:
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = cache_dir
        base_spec = parse_base_model_identity(base_model_identity, model_name)
        prompt_sha256 = hashlib.sha256(system_prompt().encode("utf-8")).hexdigest()
        if prompt_sha256 != expected_reader_prompt_sha256:
            raise RuntimeError("Reader system prompt differs from the frozen identity")
        if base_spec["mode"] == "local_tree_sha256":
            if _tree_sha256(model_name) != base_spec["tree_sha256"]:
                raise RuntimeError("base-model tree differs from the frozen identity")
            resolved_model_name = model_name
        else:
            from huggingface_hub import snapshot_download

            resolved_model_name = snapshot_download(
                repo_id=base_spec["source"],
                revision=base_spec["revision"],
                cache_dir=cache_dir,
            )
            if base_spec["revision"] not in Path(resolved_model_name).resolve().parts:
                raise RuntimeError("resolved Hugging Face snapshot does not bind the frozen commit")
        before_tree = _tree_sha256(adapter_dir)
        if before_tree != expected_adapter_tree_sha256:
            raise RuntimeError("Reader adapter tree differs from the frozen identity")
        reader = QwenLoRAReader.load(
            model_name=resolved_model_name,
            adapter_dir=adapter_dir,
            device=device,
            max_new_tokens=max_new_tokens,
            wall_clock_timeout_seconds=timeout_seconds,
        )
        trainable = sum(parameter.requires_grad for parameter in reader.model.parameters())
        parameter_dtypes = sorted({str(parameter.dtype) for parameter in reader.model.parameters()})
        after_tree = _tree_sha256(adapter_dir)
        if after_tree != expected_adapter_tree_sha256:
            raise RuntimeError("Reader adapter tree changed while loading")
        base = reader.model.get_base_model()
        loaded_config = getattr(base, "config", None)
        loaded_commit = getattr(loaded_config, "_commit_hash", None)
        if (
            base_spec["mode"] == "huggingface_commit"
            and isinstance(loaded_commit, str)
            and loaded_commit != base_spec["revision"]
        ):
            raise RuntimeError("loaded base-model revision differs from its frozen identity")
        if (
            base_spec["mode"] == "local_tree_sha256"
            and _tree_sha256(model_name) != base_spec["tree_sha256"]
        ):
            raise RuntimeError("base-model tree changed while loading")
        connection.send(
            (
                "ready",
                {
                    "device": reader.device,
                    "base_model_source_record": model_name,
                    "base_model_identity": base_model_identity,
                    "base_model_verification_mode": base_spec["mode"],
                    "base_model_verified_identity": base_model_identity,
                    "resolved_base_model_path": resolved_model_name,
                    "loaded_base_name_or_path": getattr(loaded_config, "_name_or_path", None),
                    "loaded_base_commit_hash": loaded_commit,
                    "reader_adapter_tree_sha256": after_tree,
                    "reader_prompt_sha256": prompt_sha256,
                    "parameter_dtypes": parameter_dtypes,
                    "training_mode": bool(reader.model.training),
                    "requires_grad_parameter_count": trainable,
                    "optimizer_steps": 0,
                },
            )
        )
    except Exception as error:  # noqa: BLE001 - worker boundary must serialize loader failures.
        connection.send(("load_error", type(error).__name__, str(error)))
        connection.close()
        return

    while True:
        try:
            message = connection.recv()
        except EOFError:
            break
        if message == ("close",):
            break
        if not isinstance(message, tuple) or len(message) != 2 or message[0] != "generate":
            connection.send(("runtime_error", "ProtocolError", "invalid worker command"))
            continue
        try:
            if hashlib.sha256(system_prompt().encode("utf-8")).hexdigest() != (
                expected_reader_prompt_sha256
            ):
                raise RuntimeError("Reader system prompt changed before the registered query")
            raw = reader.generate(message[1])
            connection.send(("ok", raw))
        except ReaderTimeoutError as error:
            connection.send(("timeout", str(error)))
        except Exception as error:  # noqa: BLE001 - worker boundary must serialize failures.
            connection.send(("runtime_error", type(error).__name__, str(error)))
    connection.close()


class HardTimeoutQwenReader:
    """Reader protocol proxy with a persistent, killable model process.

    A timed-out semantic query is never retried.  The worker is killed at the
    registered deadline; a later run block may start a fresh worker solely to
    execute its distinct registered query.
    """

    def __init__(
        self,
        *,
        model_name: str,
        base_model_identity: str,
        adapter_dir: str | Path,
        expected_adapter_tree_sha256: str,
        expected_reader_prompt_sha256: str,
        device: str | None,
        max_new_tokens: int,
        timeout_seconds: float,
        startup_timeout_seconds: float = 1800.0,
        cache_dir: str | None = None,
    ) -> None:
        if max_new_tokens < 1 or timeout_seconds <= 0 or startup_timeout_seconds <= 0:
            raise ValueError("Reader limits must be positive")
        self._worker_kwargs = {
            "model_name": model_name,
            "base_model_identity": base_model_identity,
            "adapter_dir": str(adapter_dir),
            "expected_adapter_tree_sha256": expected_adapter_tree_sha256,
            "expected_reader_prompt_sha256": expected_reader_prompt_sha256,
            "device": device,
            "max_new_tokens": max_new_tokens,
            "timeout_seconds": float(timeout_seconds),
            "cache_dir": cache_dir,
        }
        self.timeout_seconds = float(timeout_seconds)
        self.startup_timeout_seconds = float(startup_timeout_seconds)
        self._process: mp.Process | None = None
        self._connection: Any | None = None
        self.load_receipts: list[dict[str, Any]] = []

    def _stop(self) -> None:
        connection, process = self._connection, self._process
        self._connection = None
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        if process is not None and process.is_alive():
            # Keep the reference so a later call cannot silently start a
            # second worker while the timed-out one still owns model state.
            self._process = process
            raise InfrastructureError("Reader worker remained alive after terminate and kill")
        self._process = None

    def _start(self) -> None:
        self._stop()
        context = mp.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        process = context.Process(
            target=_reader_worker,
            kwargs={"connection": child, **self._worker_kwargs},
            daemon=True,
        )
        process.start()
        child.close()
        self._process = process
        self._connection = parent
        if not parent.poll(self.startup_timeout_seconds):
            self._stop()
            raise RuntimeError("Reader worker did not load before the infrastructure deadline")
        try:
            reply = parent.recv()
        except EOFError as error:
            self._stop()
            raise RuntimeError("Reader worker exited during model loading") from error
        if not isinstance(reply, tuple) or not reply or reply[0] != "ready":
            self._stop()
            detail = reply[1:] if isinstance(reply, tuple) else reply
            raise RuntimeError(f"Reader worker load failed: {detail}")
        receipt = reply[1]
        if (
            not isinstance(receipt, dict)
            or receipt.get("training_mode") is not False
            or receipt.get("requires_grad_parameter_count") != 0
            or receipt.get("optimizer_steps") != 0
        ):
            self._stop()
            raise RuntimeError("Reader worker did not load a frozen evaluation model")
        self.load_receipts.append(dict(receipt))

    def _generate(
        self,
        events: Sequence[Event],
        before_send: Callable[[], None] | None,
    ) -> str:
        if self._process is None or not self._process.is_alive() or self._connection is None:
            self._start()
        assert self._connection is not None
        if before_send is not None:
            # Loader/device/runtime validation has completed, but no bytes for
            # this registered semantic query have yet crossed the IPC boundary.
            before_send()
        try:
            self._connection.send(("generate", tuple(events)))
        except (BrokenPipeError, EOFError, OSError) as error:
            self._stop()
            raise RuntimeError("Reader worker IPC failed before the registered query") from error
        if not self._connection.poll(self.timeout_seconds):
            self._stop()
            raise ReaderTimeoutError("Reader query reached the registered hard timeout")
        try:
            reply = self._connection.recv()
        except EOFError as error:
            self._stop()
            raise RuntimeError("Reader worker exited during inference") from error
        if not isinstance(reply, tuple) or not reply:
            self._stop()
            raise RuntimeError("Reader worker returned an invalid IPC response")
        if reply[0] == "ok" and len(reply) == 2 and isinstance(reply[1], str):
            return reply[1]
        if reply[0] == "timeout":
            self._stop()
            raise ReaderTimeoutError(str(reply[1]))
        self._stop()
        raise RuntimeError(f"Reader worker inference failed: {reply[1:]}")

    def generate(self, events: Sequence[Event]) -> str:
        return self._generate(events, None)

    def preflight_load(self) -> dict[str, Any]:
        """Load and validate the worker without sending a semantic model query."""

        if self._process is None or not self._process.is_alive() or self._connection is None:
            self._start()
        if not self.load_receipts:
            raise RuntimeError("Reader worker loaded without a runtime receipt")
        return dict(self.load_receipts[-1])

    def generate_with_claim(
        self,
        events: Sequence[Event],
        before_send: Callable[[], None],
    ) -> str:
        """Atomically persist the query claim immediately before IPC send."""

        return self._generate(events, before_send)

    def close(self) -> None:
        if self._connection is not None and self._process is not None and self._process.is_alive():
            try:
                self._connection.send(("close",))
                self._process.join(timeout=5)
            except (BrokenPipeError, EOFError, OSError):
                pass
        self._stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["HardTimeoutQwenReader"]
