from __future__ import annotations

from pathlib import Path

import pytest

from j5_rule_to_action.cli import _export_parity_inputs, _probe_paths
from j5_rule_to_action.common import ContractError, sha256_file
from j5_rule_to_action.config import load_config


def test_probe_paths_parse_runtime_locations_without_freezing_them() -> None:
    assert _probe_paths(
        [
            "2026072901=/runtime/a.pt",
            "2026072902=/runtime/b.pt",
            "2026072903=/runtime/c.pt",
        ]
    ) == {
        2026072901: Path("/runtime/a.pt"),
        2026072902: Path("/runtime/b.pt"),
        2026072903: Path("/runtime/c.pt"),
    }


@pytest.mark.parametrize(
    "values",
    (
        ["not-an-assignment"],
        ["not-an-int=/runtime/a.pt"],
        ["2026072901=/runtime/a.pt", "2026072901=/runtime/b.pt"],
    ),
)
def test_probe_paths_reject_malformed_or_duplicate_assignments(
    values: list[str],
) -> None:
    with pytest.raises(ContractError):
        _probe_paths(values)


def test_frozen_prompt_files_match_the_registered_j4c_hashes() -> None:
    package = Path(__file__).resolve().parents[1]
    config = load_config(package)
    for name, expected in config["model_run"]["prompt_sha256"].items():
        assert sha256_file(package / "prompts" / name) == expected


def test_confirmation_export_requires_paired_parity_provenance_inputs() -> None:
    assert (
        _export_parity_inputs(
            split="development",
            parity_receipt=None,
            j4c_package=None,
        )
        is None
    )
    assert _export_parity_inputs(
        split="confirmation",
        parity_receipt="parity.json",
        j4c_package="j4c",
    ) == (Path("parity.json"), Path("j4c"))
    for receipt, package in (
        (None, None),
        ("parity.json", None),
        (None, "j4c"),
    ):
        with pytest.raises(ContractError):
            _export_parity_inputs(
                split="confirmation",
                parity_receipt=receipt,
                j4c_package=package,
            )


def test_development_export_rejects_half_supplied_parity_provenance() -> None:
    with pytest.raises(ContractError, match="supplied together"):
        _export_parity_inputs(
            split="development",
            parity_receipt="parity.json",
            j4c_package=None,
        )
