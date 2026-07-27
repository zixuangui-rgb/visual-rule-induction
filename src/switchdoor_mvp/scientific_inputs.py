"""Canonical scientific-input inventory and prepared-lock validation.

The prepared tree is reusable only when every scientific input in the current
checkout is byte-identical to the copy frozen under ``prepared/locks`` and to
the hash recorded by the dataset manifest.  A matching protocol identifier is
not sufficient: prompts, schemas, renderer settings, and the decision record
are all part of the experiment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from .protocol import experiment_root


SCIENTIFIC_INPUT_RELATIVE_PATHS = (
    "config/protocol.json",
    "config/protocol.lock.json",
    "config/renderer.json",
    "config/schemas/rule_output.schema.json",
    "config/schemas/perception_output.schema.json",
    "config/schemas/temporal_output.schema.json",
    "config/schemas/next_state_output.schema.json",
    "docs/PROVENANCE_AND_DECISIONS.zh.md",
    "prompts/rule_inference_rgb.txt",
    "prompts/rule_inference_oracle.txt",
    "prompts/perception_calibration.txt",
    "prompts/temporal_calibration.txt",
    "prompts/rule_use_probe.txt",
)


def _regular_file_within(root: Path, relative: str, *, label: str) -> Path:
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"{label} contains an unsafe relative path: {relative}")
    root_resolved = root.resolve(strict=True)
    path = root_resolved / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} is missing or not a regular file: {relative}")
    resolved = path.resolve(strict=True)
    if resolved != path or root_resolved not in resolved.parents:
        raise ValueError(f"{label} escapes its root: {relative}")
    return resolved


def current_scientific_input_payloads(
    *, source_root: Path | None = None
) -> dict[str, bytes]:
    """Read the exact canonical inputs from the current checkout."""

    root = (source_root or experiment_root()).resolve(strict=True)
    return {
        relative: _regular_file_within(
            root,
            relative,
            label="current scientific input",
        ).read_bytes()
        for relative in SCIENTIFIC_INPUT_RELATIVE_PATHS
    }


def current_scientific_input_hashes(
    *, source_root: Path | None = None
) -> dict[str, str]:
    """Return canonical relative-path -> SHA-256 mappings."""

    return {
        relative: hashlib.sha256(payload).hexdigest()
        for relative, payload in current_scientific_input_payloads(
            source_root=source_root
        ).items()
    }


def validate_prepared_scientific_inputs(
    prepared_root: Path,
    *,
    source_root: Path | None = None,
) -> dict[str, object]:
    """Fail closed unless a prepared tree matches the current checkout.

    This validates three independent representations:

    1. the current source file bytes;
    2. the copies under ``prepared/locks``;
    3. ``dataset_manifest.json.scientific_input_hashes``.
    """

    prepared = prepared_root.resolve(strict=True)
    if prepared_root.is_symlink() or not prepared.is_dir():
        raise ValueError("prepared root must be a non-symlink directory")
    manifest_path = _regular_file_within(
        prepared,
        "manifests/dataset_manifest.json",
        label="prepared dataset manifest",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError("prepared dataset manifest must be an object")
    recorded = manifest.get("scientific_input_hashes")
    if not isinstance(recorded, dict):
        raise ValueError("dataset manifest has no scientific-input hash mapping")

    payloads = current_scientific_input_payloads(source_root=source_root)
    expected = {
        relative: hashlib.sha256(payload).hexdigest()
        for relative, payload in payloads.items()
    }
    if recorded != expected:
        missing = sorted(set(expected) - set(recorded))
        extra = sorted(set(recorded) - set(expected))
        changed = sorted(
            relative
            for relative in set(expected) & set(recorded)
            if recorded[relative] != expected[relative]
        )
        raise ValueError(
            "prepared scientific-input hashes differ from current checkout "
            f"(missing={missing}, extra={extra}, changed={changed})"
        )

    for relative, payload in payloads.items():
        locked = _regular_file_within(
            prepared,
            (Path("locks") / relative).as_posix(),
            label="prepared locked scientific input",
        )
        if locked.read_bytes() != payload:
            raise ValueError(
                f"prepared locked scientific input differs byte-for-byte: {relative}"
            )

    return {
        "status": "PASS",
        "input_count": len(expected),
        "scientific_input_hashes": expected,
        "byte_identical_locked_copies": len(expected),
    }
