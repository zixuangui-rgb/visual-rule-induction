"""Isolate server adapter code and pass only tensor/path data into formal core."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .config import BASE_FAMILIES, HEAD_SLOTS, PROTOCOL_ID
from .contracts import (
    ContractError,
    InfrastructureError,
    canonical_sha256,
    file_sha256,
    read_json,
    require_exact_fields,
    require_sha256,
    write_json_new,
)

MATERIALIZATION_SCHEMA = "switchdoor-stage7b-runtime-materialization-v1"
MATERIALIZATION_FIELDS = {
    "schema",
    "protocol_id",
    "execution_device",
    "encoder",
    "predictors",
    "readouts",
    "runtime_materialization_sha256",
}
ENCODER_FIELDS = {
    "checkpoint_path",
    "source_root",
    "state_file",
    "state_file_sha256",
}
STATE_FILE_FIELDS = {"state_file", "state_file_sha256"}
_DEVICE_PATTERN = re.compile(r"^(cpu|mps|cuda(?::[0-9]+)?)$")


def _fail(message: str) -> None:
    raise ContractError(message)


def _cpu_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    if not isinstance(module, torch.nn.Module):
        raise InfrastructureError("runtime adapter returned a non-module component")
    try:
        state = module.state_dict()
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise InfrastructureError("runtime module state could not be materialized") from exc
    if not state or any(
        not isinstance(name, str)
        or not isinstance(tensor, torch.Tensor)
        or not bool(torch.isfinite(tensor).all())
        for name, tensor in state.items()
    ):
        raise InfrastructureError("runtime module state is empty, malformed, or non-finite")
    return {name: tensor.detach().cpu().contiguous() for name, tensor in state.items()}


def _save_state_new(path: Path, state: Mapping[str, torch.Tensor]) -> dict[str, str]:
    if path.exists():
        raise InfrastructureError("runtime materialization attempted to overwrite a state file")
    try:
        torch.save(dict(state), path)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise InfrastructureError("runtime state file could not be written") from exc
    return {"state_file": path.name, "state_file_sha256": file_sha256(path)}


def _state_identity(state: Mapping[str, torch.Tensor]) -> str:
    return canonical_sha256(
        {
            name: {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "bytes_sha256": hashlib.sha256(
                    tensor.view(torch.uint8).numpy().tobytes()
                ).hexdigest(),
            }
            for name, tensor in sorted(state.items())
        }
    )


def _load_adapter(spec: str, runtime_config: Path) -> Any:
    if ":" not in spec:
        raise InfrastructureError("runtime adapter must use module:factory syntax")
    module_name, attribute = spec.split(":", 1)
    if not module_name or not attribute:
        raise InfrastructureError("runtime adapter must use module:factory syntax")
    try:
        factory = getattr(importlib.import_module(module_name), attribute)
        return factory(read_json(runtime_config))
    except (
        ImportError,
        AttributeError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise InfrastructureError("failed to construct the server runtime adapter") from exc


def _worker_materialize(spec: str, runtime_config: Path, output_dir: Path) -> dict[str, Any]:
    """Run only in the adapter subprocess; returned content is treated as untrusted data."""

    if not output_dir.is_dir() or any(output_dir.iterdir()):
        raise InfrastructureError("runtime materialization directory must exist and be empty")
    config = read_json(runtime_config)
    execution_device = config.get("formal_core_device")
    if not isinstance(execution_device, str) or not _DEVICE_PATTERN.fullmatch(execution_device):
        raise InfrastructureError("runtime config lacks a supported formal_core_device")
    runtime = _load_adapter(spec, runtime_config)
    if not hasattr(runtime, "load_model_stack"):
        raise InfrastructureError("runtime adapter lacks load_model_stack")
    encoder_row: dict[str, str] | None = None
    encoder_state_sha: str | None = None
    predictors: dict[str, dict[str, str]] = {}
    predictor_state_sha: dict[str, str] = {}
    readouts: dict[str, dict[str, dict[str, str]]] = {}
    for family_id in BASE_FAMILIES:
        family_readouts: dict[str, dict[str, str]] = {}
        for slot in HEAD_SLOTS:
            try:
                stack = runtime.load_model_stack(family_id, slot, "single")
                encoder = stack.encoder
                predictor = stack.predictor
                members = stack.readouts
            except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                raise InfrastructureError(
                    "runtime adapter could not load a registered stack"
                ) from exc
            if (
                not isinstance(encoder.module, torch.nn.Module)
                or not isinstance(predictor, torch.nn.Module)
                or not isinstance(members, Sequence)
                or isinstance(members, (str, bytes))
                or len(members) != 1
                or not isinstance(members[0], torch.nn.Module)
            ):
                raise InfrastructureError("runtime adapter returned malformed model components")
            current_encoder_state = _cpu_state(encoder.module)
            current_encoder_sha = _state_identity(current_encoder_state)
            checkpoint_path = str(Path(encoder.checkpoint_path).resolve())
            source_root = str(Path(encoder.source_root).resolve())
            if encoder_row is None:
                encoder_file = _save_state_new(output_dir / "encoder.pt", current_encoder_state)
                encoder_row = {
                    "checkpoint_path": checkpoint_path,
                    "source_root": source_root,
                    **encoder_file,
                }
                encoder_state_sha = current_encoder_sha
            elif (
                encoder_row["checkpoint_path"] != checkpoint_path
                or encoder_row["source_root"] != source_root
                or encoder_state_sha != current_encoder_sha
            ):
                raise InfrastructureError("runtime stacks do not share one encoder artifact")
            current_predictor_state = _cpu_state(predictor)
            current_predictor_sha = _state_identity(current_predictor_state)
            if family_id not in predictors:
                predictors[family_id] = _save_state_new(
                    output_dir / f"predictor_{family_id}.pt", current_predictor_state
                )
                predictor_state_sha[family_id] = current_predictor_sha
            elif predictor_state_sha[family_id] != current_predictor_sha:
                raise InfrastructureError("runtime changed one family predictor between slots")
            family_readouts[slot] = _save_state_new(
                output_dir / f"readout_{family_id}_{slot}.pt", _cpu_state(members[0])
            )
        readouts[family_id] = family_readouts
    if encoder_row is None:
        raise InfrastructureError("runtime adapter produced no model materialization")
    result = {
        "schema": MATERIALIZATION_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "execution_device": execution_device,
        "encoder": encoder_row,
        "predictors": predictors,
        "readouts": readouts,
    }
    result["runtime_materialization_sha256"] = canonical_sha256(result)
    write_json_new(output_dir / "manifest.json", result)
    return result


def materialize_runtime_subprocess(
    *, spec: str, runtime_config: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Run adapter code in a disposable child so no callable/global state enters core."""

    target = Path(output_dir).resolve()
    config = Path(runtime_config).resolve()
    if not target.is_dir() or any(target.iterdir()):
        raise InfrastructureError("runtime materialization directory must exist and be empty")
    if not config.is_file():
        raise InfrastructureError("runtime config does not exist")
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "switchdoor_stage7b.runtime_materialization",
                "--worker",
                "--runtime-adapter",
                spec,
                "--runtime-config",
                str(config),
                "--output-dir",
                str(target),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise InfrastructureError("runtime materialization subprocess could not start") from exc
    if completed.returncode != 0:
        raise InfrastructureError("runtime materialization subprocess failed")
    return validate_runtime_materialization(read_json(target / "manifest.json"), target)


def _state_file(row: Mapping[str, Any], root: Path, *, label: str) -> Path:
    require_exact_fields(row, STATE_FILE_FIELDS, label=label)
    name = row.get("state_file")
    if not isinstance(name, str) or not name or Path(name).name != name:
        _fail(f"{label} has an invalid state filename")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        _fail(f"{label} state file is missing or escapes its bundle")
    if file_sha256(path) != require_sha256(row.get("state_file_sha256"), label=label):
        _fail(f"{label} state file digest changed")
    return path


def validate_runtime_materialization(
    value: Mapping[str, Any], bundle_root: str | Path
) -> dict[str, Any]:
    require_exact_fields(value, MATERIALIZATION_FIELDS, label="runtime materialization")
    digest = require_sha256(
        value.get("runtime_materialization_sha256"), label="runtime materialization"
    )
    unsigned = dict(value)
    unsigned.pop("runtime_materialization_sha256", None)
    if (
        value.get("schema") != MATERIALIZATION_SCHEMA
        or value.get("protocol_id") != PROTOCOL_ID
        or canonical_sha256(unsigned) != digest
    ):
        _fail("runtime materialization identity is invalid")
    device = value.get("execution_device")
    if not isinstance(device, str) or not _DEVICE_PATTERN.fullmatch(device):
        _fail("runtime materialization execution device is invalid")
    root = Path(bundle_root).resolve()
    encoder = value.get("encoder")
    if not isinstance(encoder, Mapping):
        _fail("runtime materialization lacks its encoder")
    require_exact_fields(encoder, ENCODER_FIELDS, label="materialized encoder")
    for field in ("checkpoint_path", "source_root"):
        item = encoder.get(field)
        if not isinstance(item, str) or not item or not Path(item).is_absolute():
            _fail(f"materialized encoder {field} must be one absolute server path")
    _state_file(
        {key: encoder[key] for key in STATE_FILE_FIELDS}, root, label="materialized encoder"
    )
    predictors = value.get("predictors")
    readouts = value.get("readouts")
    if not isinstance(predictors, Mapping) or set(predictors) != set(BASE_FAMILIES):
        _fail("runtime materialization predictor roster is invalid")
    if not isinstance(readouts, Mapping) or set(readouts) != set(BASE_FAMILIES):
        _fail("runtime materialization readout roster is invalid")
    filenames = {str(encoder["state_file"])}
    for family in BASE_FAMILIES:
        predictor = predictors[family]
        family_readouts = readouts[family]
        if not isinstance(predictor, Mapping):
            _fail("runtime materialization predictor row is malformed")
        _state_file(predictor, root, label=f"materialized predictor {family}")
        filenames.add(str(predictor["state_file"]))
        if not isinstance(family_readouts, Mapping) or set(family_readouts) != set(HEAD_SLOTS):
            _fail("runtime materialization readout slots are invalid")
        for slot in HEAD_SLOTS:
            row = family_readouts[slot]
            if not isinstance(row, Mapping):
                _fail("runtime materialization readout row is malformed")
            _state_file(row, root, label=f"materialized readout {family}.{slot}")
            filenames.add(str(row["state_file"]))
    expected_files = filenames | {"manifest.json"}
    observed_files = {path.name for path in root.iterdir() if path.is_file()}
    if observed_files != expected_files or any(path.is_dir() for path in root.iterdir()):
        _fail("runtime materialization bundle contains missing or extra entries")
    return dict(value)


def load_materialized_state(row: Mapping[str, Any], root: Path, *, label: str) -> dict[str, Any]:
    path = _state_file(row, root, label=label)
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ContractError(f"{label} state file cannot be loaded safely") from exc
    if not isinstance(value, Mapping) or not value:
        _fail(f"{label} state file is malformed")
    return dict(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--runtime-adapter", required=True)
    parser.add_argument("--runtime-config", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _worker_materialize(
            args.runtime_adapter,
            Path(args.runtime_config).resolve(),
            Path(args.output_dir).resolve(),
        )
    except (ContractError, InfrastructureError):
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess integration
    raise SystemExit(main())


__all__ = [
    "MATERIALIZATION_FIELDS",
    "MATERIALIZATION_SCHEMA",
    "load_materialized_state",
    "materialize_runtime_subprocess",
    "validate_runtime_materialization",
]
