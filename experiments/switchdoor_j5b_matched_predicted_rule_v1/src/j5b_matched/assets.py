from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Any, Iterable, Mapping

from .common import ContractError, package_root, sha256_bytes, sha256_file
from .config import load_config


def _materialize_group(
    rows: Iterable[Mapping[str, Any]],
    *,
    source_dir: Path,
    output_dir: Path,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        seed = int(row["seed"])
        expected = str(row["sha256"])
        encoded = source_dir / f"seed_{seed}.pt.b64"
        if not encoded.is_file():
            raise ContractError(f"bundled frozen asset is missing: {seed}")
        try:
            payload = base64.b64decode(b"".join(encoded.read_bytes().split()), validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ContractError(f"invalid frozen asset base64: {seed}") from exc
        if sha256_bytes(payload) != expected:
            raise ContractError(f"bundled frozen asset bytes differ: {seed}")
        target = output_dir / f"seed_{seed}.pt"
        if target.exists():
            if not target.is_file() or sha256_file(target) != expected:
                raise ContractError(f"existing frozen asset differs: {target}")
        else:
            temporary = target.with_suffix(".pt.tmp")
            temporary.write_bytes(payload)
            temporary.replace(target)
        result.append({"seed": seed, "path": str(target.resolve()), "sha256": expected})
    return result


def materialize_frozen_assets(
    output_dir: str | Path, *, base: str | Path | None = None
) -> dict[str, Any]:
    root = package_root() if base is None else Path(base)
    config = load_config(root)
    destination = Path(output_dir)
    probes = _materialize_group(
        config["front_end"]["probes"],
        source_dir=root / "frozen_assets/probe_heads",
        output_dir=destination / "probe_heads",
    )
    predictors = _materialize_group(
        config["front_end"]["predictors"],
        source_dir=root / "frozen_assets/predictors",
        output_dir=destination / "predictors",
    )
    return {
        "schema_version": 1,
        "probe_heads": probes,
        "predictors": predictors,
        "performance_gate": None,
        "valid": True,
    }
