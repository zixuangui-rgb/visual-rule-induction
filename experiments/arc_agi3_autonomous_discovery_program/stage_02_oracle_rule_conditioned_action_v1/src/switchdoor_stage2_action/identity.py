"""Small deterministic identities for trainable initialization and artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from typing import Any

from .config import ContractError


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def implementation_identity_sha256(
    prompt_sha256: str,
    implementation_file_sha256s: Iterable[str],
) -> str:
    """Hash frozen implementation contents without turning server paths into science."""

    file_digests = sorted(str(value) for value in implementation_file_sha256s)
    if (
        not _is_sha256(prompt_sha256)
        or not file_digests
        or any(not _is_sha256(value) for value in file_digests)
    ):
        raise ContractError("implementation identity contains an invalid content digest")
    payload = {
        "schema_version": 1,
        "prompt_sha256": prompt_sha256,
        "implementation_file_sha256": file_digests,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def trainable_state_sha256(model: Any) -> str:
    """Hash names, shapes, dtypes and bytes of exactly trainable parameters."""

    parameters: list[tuple[str, Any]] = sorted(
        (
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ),
        key=lambda item: item[0],
    )
    if not parameters:
        raise ContractError("model has no trainable parameters to identify")
    digest = hashlib.sha256()
    for name, parameter in parameters:
        tensor = parameter.detach().cpu().contiguous()
        header = {
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
        digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(tensor.view(__import__("torch").uint8).numpy().tobytes())
        digest.update(b"\0")
    return digest.hexdigest()


def paired_qwen_initialization_audit(
    receipts: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Require one byte-identical Qwen initialization per registered seed."""

    by_seed: dict[int, set[str]] = {}
    counts: dict[int, int] = {}
    for receipt in receipts:
        if receipt.get("family") != "qwen":
            continue
        seed = int(receipt["seed"])
        digest = str(receipt.get("initial_trainable_state_sha256", ""))
        if len(digest) != 64:
            raise ContractError("initialization receipt lacks a SHA-256")
        by_seed.setdefault(seed, set()).add(digest)
        counts[seed] = counts.get(seed, 0) + 1
    if not by_seed or any(len(values) != 1 for values in by_seed.values()):
        raise ContractError("Qwen recipes did not share byte-identical initialization by seed")
    return {
        "status": "PASS",
        "seeds": {
            str(seed): {"recipes": counts[seed], "sha256": next(iter(by_seed[seed]))}
            for seed in sorted(by_seed)
        },
    }


__all__ = [
    "implementation_identity_sha256",
    "paired_qwen_initialization_audit",
    "trainable_state_sha256",
]
