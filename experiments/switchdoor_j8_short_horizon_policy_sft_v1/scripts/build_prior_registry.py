"""Rebuild the compact J8 registry of previously used SwitchDoor layouts."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from j8_policy.common import ContractError, read_json, read_jsonl, sha256_file, write_json
from j8_policy.domain import Color, Position, WorldSpec, parse_spec, semantic_orbit_hash

J5B_PRIOR_SHA256 = "89a3950ea945e88d774a9df93f4e13893d64debc8f76327114dbd064a86256b5"
J5B_ROOTS_SHA256 = "6246fe717732c4fee4d4d7500f45f5989779fe90782f6928b624a141bed0e902"
J6_ROOTS_SHA256 = "7750864dd04953077926fcb9079c6bb6a6783070b1a769a4fc761433024a9587"
EXPECTED_COUNT = 6620


def _position(value: Any) -> Position:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 2
    ):
        raise ContractError("legacy position must be [row, col]")
    return Position(int(value[0]), int(value[1]))


def _legacy_spec(value: Mapping[str, Any]) -> WorldSpec:
    if value.get("grid_size") != 7:
        raise ContractError("legacy J6 world must use the 7x7 grid")
    return WorldSpec(
        walls=frozenset(_position(item) for item in value["walls"]),
        switches=(
            (Color.RED, _position(value["red_switch"])),
            (Color.BLUE, _position(value["blue_switch"])),
        ),
        doors=(
            (Color.RED, _position(value["red_door"])),
            (Color.BLUE, _position(value["blue_door"])),
        ),
        goal=_position(value["goal"]),
        agent_start=_position(value["agent_start"]),
    )


def _checked_path(root: Path, relative: str, expected_sha256: str) -> Path:
    path = root / relative
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise ContractError(f"prior-registry source identity differs: {relative}")
    return path


def build(repo_root: Path) -> dict[str, Any]:
    prior_relative = (
        "experiments/switchdoor_j5b_matched_predicted_rule_v1/"
        "upstream/prior_root_fingerprints.json"
    )
    j5b_relative = (
        "experiments/switchdoor_j5b_matched_predicted_rule_v1/"
        "data/scorer_only/roots.jsonl"
    )
    j6_relative = (
        "experiments/switchdoor_j6_direct_observed_latent_sft_v1/"
        "upstream/source_roots.jsonl"
    )
    prior_path = _checked_path(repo_root, prior_relative, J5B_PRIOR_SHA256)
    j5b_path = _checked_path(repo_root, j5b_relative, J5B_ROOTS_SHA256)
    j6_path = _checked_path(repo_root, j6_relative, J6_ROOTS_SHA256)

    inherited = read_json(prior_path)
    inherited_hashes = inherited.get("orbit_hashes")
    if (
        inherited.get("algorithm") != "d4_geometry_plus_global_red_blue_exchange_v1"
        or inherited.get("unique_orbit_count") != 6404
        or not isinstance(inherited_hashes, list)
        or len(set(inherited_hashes)) != 6404
    ):
        raise ContractError("inherited J5B prior registry contract differs")
    result = {str(value) for value in inherited_hashes}

    j5b_new: set[str] = set()
    for row in read_jsonl(j5b_path):
        specs = row.get("world_specs")
        stored = row.get("layout_orbit_hashes")
        if not isinstance(specs, Mapping) or not isinstance(stored, Mapping):
            raise ContractError("J5B root lacks world_specs/layout_orbit_hashes")
        if set(specs) != set(stored):
            raise ContractError("J5B world-spec/orbit key sets differ")
        for name, value in specs.items():
            if not isinstance(value, Mapping):
                raise ContractError("J5B world spec must be an object")
            digest = semantic_orbit_hash(parse_spec(value))
            if stored[name] != digest:
                raise ContractError("J5B stored semantic orbit differs from J8 recomputation")
            j5b_new.add(digest)
    if len(j5b_new) != 216 or result & j5b_new:
        raise ContractError("J5B roots do not contribute the registered 216 fresh layouts")
    result.update(j5b_new)

    j6_hashes: set[str] = set()
    for row in read_jsonl(j6_path):
        value = row.get("world_spec")
        if not isinstance(value, Mapping):
            raise ContractError("J6 source root lacks a legacy world_spec")
        j6_hashes.add(semantic_orbit_hash(_legacy_spec(value)))
    if len(j6_hashes) != 1216 or not j6_hashes <= result:
        raise ContractError("J6 source roots are not fully covered by the inherited registry")
    if len(result) != EXPECTED_COUNT:
        raise ContractError(f"prior semantic-orbit denominator differs: {len(result)}")

    return {
        "schema_version": 1,
        "algorithm": "d4_geometry_plus_global_red_blue_exchange_v1_including_agent_start",
        "semantic_unit": "complete_world_layout_including_agent_start",
        "unique_orbit_count": len(result),
        "sources": [
            {
                "name": "j5b_inherited_j1_through_j5a",
                "path": prior_relative,
                "sha256": J5B_PRIOR_SHA256,
                "imported_count": 6404,
            },
            {
                "name": "j5b_own_roots",
                "path": j5b_relative,
                "sha256": J5B_ROOTS_SHA256,
                "imported_count": 216,
            },
            {
                "name": "j6_source_roots_covered_by_inherited_set",
                "path": j6_relative,
                "sha256": J6_ROOTS_SHA256,
                "audited_count": 1216,
                "new_count": 0,
            },
        ],
        "orbit_hashes": sorted(result),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build(args.repo_root.resolve())
    write_json(args.output, payload)
    print(f"wrote {payload['unique_orbit_count']} semantic orbits to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
