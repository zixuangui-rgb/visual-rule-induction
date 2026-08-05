from __future__ import annotations

from pathlib import Path

import pytest

from j5_rule_to_action.assets import materialize_probe_assets
from j5_rule_to_action.common import ContractError, sha256_file


PACKAGE = Path(__file__).resolve().parents[1]


def test_materialize_bundled_probe_assets(tmp_path: Path) -> None:
    result = materialize_probe_assets(tmp_path, base=PACKAGE)
    assert result["valid"] is True
    assert result["probe_count"] == 3
    for row in result["probes"]:
        assert sha256_file(row["path"]) == row["sha256"]
    # Correct existing outputs are deliberately idempotent.
    assert materialize_probe_assets(tmp_path, base=PACKAGE)["probe_count"] == 3


def test_materialize_refuses_to_overwrite_a_different_probe(tmp_path: Path) -> None:
    target = tmp_path / "seed_2026072901.pt"
    target.write_bytes(b"not-the-frozen-probe")
    with pytest.raises(ContractError, match="existing probe output differs"):
        materialize_probe_assets(tmp_path, base=PACKAGE)
