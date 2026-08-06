from __future__ import annotations

import json
from pathlib import Path

import pytest

from j5b_matched.cli import _seed_paths, main
from j5b_matched.common import ContractError, sha256_file
from j5b_matched.config import load_config

from .helpers import PACKAGE


def test_seed_path_parser_keeps_runtime_paths_adaptable() -> None:
    assert _seed_paths(
        ["2026073101=/runtime/a.pt", "2026073102=relative/b.pt"],
        label="predictor",
    ) == {
        2026073101: Path("/runtime/a.pt"),
        2026073102: Path("relative/b.pt"),
    }
    for malformed in (
        ["not-an-assignment"],
        ["not-an-integer=/runtime/a.pt"],
        ["2026073101=a.pt", "2026073101=b.pt"],
    ):
        with pytest.raises(ContractError):
            _seed_paths(malformed, label="predictor")


def test_cli_summary_matches_config_and_contains_no_hidden_gate(
    capsys,
) -> None:  # type: ignore[no-untyped-def]
    assert main(["summary"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["protocol_id"] == "switchdoor-j5b-matched-predicted-rule-v1"
    assert output["conditions"] == [
        "predicted_query_matched",
        "observed_query_matched",
    ]
    assert output["formal_requests"] == 512
    assert output["performance_gate"] is None


def test_prompt_files_match_the_registered_identity() -> None:
    config = load_config(PACKAGE)
    for name, expected in config["model_run"]["prompt_sha256"].items():
        assert sha256_file(PACKAGE / "prompts" / name) == expected


def test_existing_core_docs_name_the_same_protocol_and_formal_budget() -> None:
    candidates = [
        PACKAGE / "README.zh.md",
        PACKAGE / "EXPERIMENT_PROTOCOL.zh.md",
        PACKAGE / "CLAUDE.md",
    ]
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        pytest.skip("core J5B documentation has not been written yet")
    combined = "\n".join(path.read_text(encoding="utf-8") for path in existing)
    assert "J5B" in combined
    assert "512" in combined
    assert "predicted_query_matched" in combined
    assert "observed_query_matched" in combined
