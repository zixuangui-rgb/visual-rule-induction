from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]
for source in (REPOSITORY_ROOT / "src", PACKAGE_ROOT / "src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


@pytest.fixture(scope="session")
def mini_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from j8_policy.data import prepare_data

    output = tmp_path_factory.mktemp("j8-data") / "artifact"
    prepare_data(
        output,
        split_counts={"preflight": 1},
        split_seeds={"preflight": 2026081101},
    )
    return output


@pytest.fixture(scope="session")
def mini_latents(mini_data: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    from j8_policy.latents import build_latent_cache

    output = tmp_path_factory.mktemp("j8-latents") / "cache"
    config = PACKAGE_ROOT / "config" / "experiment.json"
    attestation = PACKAGE_ROOT / "config" / "encoder_attestation.example.json"

    def fake_encoder(paths: tuple[Path, ...]) -> np.ndarray:
        values = np.empty((len(paths), 49, 768), dtype=np.float32)
        for index, path in enumerate(paths):
            values[index].fill((path.stat().st_size % 97 + index) / 100.0)
        return values

    report = build_latent_cache(
        mini_data,
        output,
        attestation,
        batch_encoder=fake_encoder,
        batch_size=7,
        config_path=config,
    )
    assert report["valid"] is True
    return output / "manifest.jsonl"
