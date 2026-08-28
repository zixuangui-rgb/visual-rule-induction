from __future__ import annotations

import json
from pathlib import Path

import pytest

from switchdoor_bridge.layouts import (
    MAX_ACTIONS,
    SEARCH_HORIZON,
    SPLIT_COUNTS,
    _transform_position,
    canonical_orbit_hash,
    generate_roots,
    load_forbidden_orbit_hashes,
    load_forbidden_root_orbit_hashes,
    read_roots_jsonl,
    validate_candidate_spec,
    world_spec_to_dict,
    write_roots_jsonl,
)
from switchdoor_oracle.model import WorldSpec


def _known_valid_spec() -> WorldSpec:
    boundary = {
        (row, col)
        for row in range(7)
        for col in range(7)
        if row in {0, 6} or col in {0, 6}
    }
    return WorldSpec(
        grid_size=7,
        walls=frozenset(boundary | {(3, 1), (3, 3), (3, 5)}),
        red_switch=(2, 2),
        blue_switch=(2, 4),
        red_door=(3, 2),
        blue_door=(3, 4),
        goal=(5, 3),
        agent_start=(1, 3),
    )


def _transform_spec(
    spec: WorldSpec, transform: int, *, exchange_colors: bool
) -> WorldSpec:
    convert = lambda position: _transform_position(  # noqa: E731
        position, spec.grid_size, transform
    )
    red_switch, blue_switch = spec.red_switch, spec.blue_switch
    red_door, blue_door = spec.red_door, spec.blue_door
    if exchange_colors:
        red_switch, blue_switch = blue_switch, red_switch
        red_door, blue_door = blue_door, red_door
    return WorldSpec(
        grid_size=spec.grid_size,
        walls=frozenset(convert(position) for position in spec.walls),
        red_switch=convert(red_switch),
        blue_switch=convert(blue_switch),
        red_door=convert(red_door),
        blue_door=convert(blue_door),
        goal=convert(spec.goal),
        agent_start=convert(spec.agent_start),
    )


def _legacy_world_spec(spec: WorldSpec) -> dict[str, object]:
    position = lambda value: {"row": value[0], "col": value[1]}  # noqa: E731
    return {
        "grid_size": spec.grid_size,
        "walls": [position(value) for value in sorted(spec.walls)],
        "switches": {
            "red": position(spec.red_switch),
            "blue": position(spec.blue_switch),
        },
        "doors": {
            "red": position(spec.red_door),
            "blue": position(spec.blue_door),
        },
        "goal": position(spec.goal),
        "agent_start": position(spec.agent_start),
    }


def test_symbolic_admission_contract_covers_all_rules() -> None:
    summary = validate_candidate_spec(_known_valid_spec())
    assert summary.search_horizon == SEARCH_HORIZON == 5
    assert summary.max_actions == MAX_ACTIONS == 64
    assert {rule_id for rule_id, _ in summary.full_rule_actions} == {
        "C0",
        "C1",
        "C2",
        "C3",
    }
    assert all(actions <= MAX_ACTIONS for _, actions in summary.full_rule_actions)
    assert all(actions <= MAX_ACTIONS for _, actions in summary.state_only_actions)


def test_orbit_hash_is_invariant_to_d4_and_global_color_exchange() -> None:
    spec = _known_valid_spec()
    expected = canonical_orbit_hash(spec)
    hashes = {
        canonical_orbit_hash(
            _transform_spec(spec, transform, exchange_colors=exchange_colors)
        )
        for transform in range(8)
        for exchange_colors in (False, True)
    }
    assert hashes == {expected}


def test_all_scorer_only_splits_contribute_to_forbidden_orbits(
    tmp_path: Path,
) -> None:
    scorer_only = tmp_path / "scorer_only"
    scorer_only.mkdir()
    spec = _known_valid_spec()
    transformed = _transform_spec(spec, 1, exchange_colors=True)
    for split in ("train", "dev", "final_iid", "final_layout_ood"):
        with (scorer_only / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            handle.write(
                json.dumps({"world_spec": _legacy_world_spec(transformed)})
                + "\n"
            )
    forbidden = load_forbidden_orbit_hashes(scorer_only)
    assert forbidden == {canonical_orbit_hash(spec)}


def test_arbitrary_root_manifests_contribute_to_forbidden_orbits(
    tmp_path: Path,
) -> None:
    spec = _known_valid_spec()
    transformed = _transform_spec(spec, 3, exchange_colors=True)
    bridge_roots = tmp_path / "bridge.jsonl"
    probe_roots = tmp_path / "probe.jsonl"
    bridge_roots.write_text(
        json.dumps(
            {
                "root_id": "bridge-root",
                "world_spec": world_spec_to_dict(spec),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    probe_roots.write_text(
        json.dumps(
            {
                "probe_root_id": "probe-root",
                "world_spec": world_spec_to_dict(transformed),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_forbidden_root_orbit_hashes(
        [bridge_roots, probe_roots]
    ) == {canonical_orbit_hash(spec)}


def test_empty_forbidden_root_manifest_fails_closed(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_forbidden_root_orbit_hashes([empty])


def test_generation_is_deterministic_and_rejects_forbidden_orbit() -> None:
    first = generate_roots(split="dev", seed=2026072904)
    forbidden = {first[0].orbit_hash}
    second = generate_roots(split="dev", seed=2026072904)
    excluded = generate_roots(
        split="dev",
        seed=2026072904,
        forbidden_orbit_hashes=forbidden,
    )

    assert [record.to_dict() for record in first] == [
        record.to_dict() for record in second
    ]
    assert len(first) == SPLIT_COUNTS["dev"] == 32
    assert len({record.orbit_hash for record in first}) == len(first)
    assert forbidden.isdisjoint(record.orbit_hash for record in excluded)
    assert excluded[0].orbit_hash != first[0].orbit_hash


def test_jsonl_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    records = generate_roots(split="dev", seed=2026072905)
    output = tmp_path / "dev.jsonl"
    write_roots_jsonl(output, records)
    loaded = read_roots_jsonl(output, revalidate=True)
    assert [world_spec_to_dict(record.world_spec) for record in loaded] == [
        world_spec_to_dict(record.world_spec) for record in records
    ]

    rows = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    rows[0]["world_spec"]["goal"] = [1, 1]
    output.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="orbit_hash mismatch"):
        read_roots_jsonl(output)


def test_split_count_is_frozen() -> None:
    with pytest.raises(ValueError, match="frozen root count"):
        generate_roots(split="dev", seed=7, count=31)
