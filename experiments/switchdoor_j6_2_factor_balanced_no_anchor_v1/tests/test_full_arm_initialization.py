from __future__ import annotations

import json
from pathlib import Path

import pytest

from j62_factor_balanced.common import ContractError, checkpoint_artifact_sha256


def test_checkpoint_identity_binds_projector_metadata_and_optional_lora(
    tmp_path: Path,
) -> None:
    (tmp_path / "projector.pt").write_bytes(b"projector-v1")
    (tmp_path / "training_meta.json").write_text(
        json.dumps({"protocol_id": "test"}), encoding="utf-8"
    )
    first = checkpoint_artifact_sha256(tmp_path)
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "adapter.bin").write_bytes(b"adapter-v1")
    second = checkpoint_artifact_sha256(tmp_path)
    assert first != second
    (tmp_path / "projector.pt").write_bytes(b"projector-v2")
    assert checkpoint_artifact_sha256(tmp_path) != second


def test_checkpoint_identity_rejects_incomplete_artifacts(tmp_path: Path) -> None:
    (tmp_path / "projector.pt").write_bytes(b"projector")
    with pytest.raises(ContractError):
        checkpoint_artifact_sha256(tmp_path)
