from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Any

from .common import ContractError, package_root, sha256_bytes, sha256_file
from .config import load_config


def materialize_probe_assets(
    output_dir: str | Path,
    *,
    base: str | Path | None = None,
) -> dict[str, Any]:
    """Decode the three bundled frozen probe heads and verify their hashes.

    The tiny learned heads are bundled as base64 text so a fresh server clone
    contains every non-public learned artifact needed by J5A.  Existing files
    are accepted only when their bytes already match the frozen identities.
    """

    root = package_root() if base is None else Path(base)
    config = load_config(root)
    probes = config["j4c_selection"]["structured_frontend_spec"]["probes"]
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for probe in probes:
        seed = int(probe["seed"])
        expected = str(probe["sha256"])
        encoded_path = root / "frozen_assets/probe_heads" / f"seed_{seed}.pt.b64"
        if not encoded_path.is_file():
            raise ContractError(f"bundled probe asset is missing: {seed}")
        compact = b"".join(encoded_path.read_bytes().split())
        try:
            payload = base64.b64decode(compact, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ContractError(f"bundled probe base64 is invalid: {seed}") from exc
        if sha256_bytes(payload) != expected:
            raise ContractError(f"bundled probe bytes differ: {seed}")
        target = destination / f"seed_{seed}.pt"
        if target.exists():
            if not target.is_file() or sha256_file(target) != expected:
                raise ContractError(f"existing probe output differs: {target}")
        else:
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(payload)
            temporary.replace(target)
        rows.append(
            {
                "seed": seed,
                "path": str(target.resolve()),
                "sha256": expected,
            }
        )
    return {
        "schema_version": 1,
        "probe_count": len(rows),
        "probes": rows,
        "valid": True,
    }
