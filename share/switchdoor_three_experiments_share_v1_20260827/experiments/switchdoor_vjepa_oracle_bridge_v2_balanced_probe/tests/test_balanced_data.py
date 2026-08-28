from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random

import pytest

from switchdoor_bridge.balanced_data import (
    EXPECTED_CONTEXT_COUNTS,
    ProbeRoot,
    audit_dataset,
    build_root_examples,
    generate_confirmation_roots,
    load_forbidden_visual_orbits,
    load_data_contract,
    materialize_split,
    prepare_confirmation_split,
    visual_orbit_hash,
)
from switchdoor_bridge.layouts import canonical_orbit_hash


def _confirmation_root(seed: int = 17) -> ProbeRoot:
    return generate_confirmation_roots(count=1, seed=seed)[0]


def test_visual_orbit_excludes_hidden_agent_start() -> None:
    first = _confirmation_root()
    spec = first.world_spec
    candidates = [
        (row, col)
        for row in range(1, spec.grid_size - 1)
        for col in range(1, spec.grid_size - 1)
        if (row, col)
        not in spec.walls
        | {
            spec.red_switch,
            spec.blue_switch,
            spec.red_door,
            spec.blue_door,
            spec.goal,
        }
        and (row, col) != spec.agent_start
    ]
    replaced = type(spec)(
        grid_size=spec.grid_size,
        walls=spec.walls,
        red_switch=spec.red_switch,
        blue_switch=spec.blue_switch,
        red_door=spec.red_door,
        blue_door=spec.blue_door,
        goal=spec.goal,
        agent_start=candidates[0],
    )
    replaced.validate()
    assert visual_orbit_hash(spec) == visual_orbit_hash(replaced)
    assert canonical_orbit_hash(spec) != canonical_orbit_hash(replaced)


def test_confirmation_eight_state_contract() -> None:
    root = _confirmation_root()
    examples = build_root_examples(
        root,
        position_counts=Counter(),
        rng=random.Random(11),
    )
    assert len(examples) == 8
    assert Counter(item.context for item in examples) == Counter(
        EXPECTED_CONTEXT_COUNTS["probe_confirmation"]
    )
    assert len({item.state.agent for item in examples}) == 8
    assert sum(item.state.agent == root.world_spec.red_door for item in examples) == 1
    assert sum(item.state.agent == root.world_spec.blue_door for item in examples) == 1
    red_door = next(
        item for item in examples if item.state.agent == root.world_spec.red_door
    )
    blue_door = next(
        item for item in examples if item.state.agent == root.world_spec.blue_door
    )
    assert red_door.state.red_door_open is True
    assert blue_door.state.blue_door_open is True


def test_source_six_state_contract_uses_unique_positions() -> None:
    source = _confirmation_root()
    root = ProbeRoot(
        split="probe_train",
        root_id="source_like",
        generation_index=0,
        generation_seed=None,
        orbit_hash=source.orbit_hash,
        full_orbit_hash=source.full_orbit_hash,
        world_spec=source.world_spec,
        source_split="train",
        source_root_id="legacy",
        source_file_sha256="0" * 64,
    )
    examples = build_root_examples(
        root,
        position_counts=Counter(),
        rng=random.Random(12),
    )
    assert len(examples) == 6
    assert Counter(item.context for item in examples) == Counter(
        EXPECTED_CONTEXT_COUNTS["probe_train"]
    )
    assert len({item.state.agent for item in examples}) == 6
    assert Counter(
        (item.state.red_door_open, item.state.blue_door_open)
        for item in examples[:4]
    ) == Counter(
        {
            (False, False): 1,
            (False, True): 1,
            (True, False): 1,
            (True, True): 1,
        }
    )


def test_generation_excludes_forbidden_visual_orbit() -> None:
    forbidden = _confirmation_root(seed=19)
    generated = generate_confirmation_roots(
        count=4,
        seed=19,
        forbidden_visual_orbits={forbidden.orbit_hash},
    )
    assert forbidden.orbit_hash not in {root.orbit_hash for root in generated}
    assert len({root.orbit_hash for root in generated}) == 4


def test_loader_fails_closed_when_world_spec_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"root_id":"x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="world_spec missing"):
        load_forbidden_visual_orbits([path])


def test_small_three_split_dataset_passes_full_audit(tmp_path: Path) -> None:
    occupied: set[str] = set()
    expected: dict[str, int] = {}
    for index, split in enumerate(
        ("probe_train", "probe_selection", "probe_confirmation")
    ):
        source = generate_confirmation_roots(
            count=1,
            seed=101 + index,
            forbidden_visual_orbits=occupied,
        )[0]
        root = ProbeRoot(
            split=split,
            root_id=f"{split}_root",
            generation_index=0,
            generation_seed=source.generation_seed,
            orbit_hash=source.orbit_hash,
            full_orbit_hash=source.full_orbit_hash,
            world_spec=source.world_spec,
        )
        materialize_split(
            experiment_root=tmp_path,
            split=split,
            roots=(root,),
            sampling_seed=801 + index,
        )
        occupied.add(root.orbit_hash)
        expected[split] = 1

    # Exact split-wide door balance requires multiples of four.  The one-root
    # materialization still exercises rendering; use four-root data for audit.
    tmp_path2 = tmp_path / "balanced"
    occupied.clear()
    expected = {}
    for index, split in enumerate(
        ("probe_train", "probe_selection", "probe_confirmation")
    ):
        sources = generate_confirmation_roots(
            count=4,
            seed=201 + index,
            forbidden_visual_orbits=occupied,
        )
        roots = tuple(
            ProbeRoot(
                split=split,
                root_id=f"{split}_{root.generation_index}",
                generation_index=root.generation_index,
                generation_seed=root.generation_seed,
                orbit_hash=root.orbit_hash,
                full_orbit_hash=root.full_orbit_hash,
                world_spec=root.world_spec,
            )
            for root in sources
        )
        materialize_split(
            experiment_root=tmp_path2,
            split=split,
            roots=roots,
            sampling_seed=901 + index,
        )
        occupied.update(root.orbit_hash for root in roots)
        expected[split] = 4
    report = audit_dataset(
        experiment_root=tmp_path2,
        required_splits=tuple(expected),
        expected_root_counts=expected,
    )
    assert report["valid"] is True
    assert report["cross_split_visual_orbit_overlap"] == 0
    assert report["cross_split_png_overlap"] == 0
    assert report["splits"]["probe_train"]["samples"] == 24
    assert report["splits"]["probe_confirmation"]["samples"] == 32


def test_audit_detects_cross_split_orbit_leakage(tmp_path: Path) -> None:
    source = generate_confirmation_roots(count=4, seed=501)
    train = tuple(
        ProbeRoot(
            split="probe_train",
            root_id=f"train_{index}",
            generation_index=index,
            generation_seed=root.generation_seed,
            orbit_hash=root.orbit_hash,
            full_orbit_hash=root.full_orbit_hash,
            world_spec=root.world_spec,
        )
        for index, root in enumerate(source)
    )
    selection = tuple(
        ProbeRoot(
            split="probe_selection",
            root_id=f"selection_{index}",
            generation_index=index,
            generation_seed=root.generation_seed,
            orbit_hash=root.orbit_hash,
            full_orbit_hash=root.full_orbit_hash,
            world_spec=root.world_spec,
        )
        for index, root in enumerate(source)
    )
    materialize_split(
        experiment_root=tmp_path,
        split="probe_train",
        roots=train,
        sampling_seed=1001,
    )
    materialize_split(
        experiment_root=tmp_path,
        split="probe_selection",
        roots=selection,
        sampling_seed=1002,
    )
    with pytest.raises(ValueError, match="visual orbit crosses"):
        audit_dataset(
            experiment_root=tmp_path,
            required_splits=("probe_train", "probe_selection"),
            expected_root_counts={"probe_train": 4, "probe_selection": 4},
        )


def test_manifest_labels_are_integer_contract(tmp_path: Path) -> None:
    roots = generate_confirmation_roots(count=1, seed=701)
    materialize_split(
        experiment_root=tmp_path,
        split="probe_confirmation",
        roots=roots,
        sampling_seed=1003,
    )
    path = tmp_path / "data" / "manifests" / "probe_confirmation.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 8
    for row in rows:
        assert all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in row["labels"].values()
        )


def test_formal_confirmation_requires_verified_scientific_freeze(
    tmp_path: Path,
) -> None:
    experiment_root = Path(__file__).resolve().parents[1]
    config_path = experiment_root / "config" / "experiment.json"
    contract = load_data_contract(config_path)
    assert contract["seeds"]["probe_confirmation"] == 2026073033
    with pytest.raises(FileNotFoundError):
        prepare_confirmation_split(
            experiment_root=experiment_root,
            forbidden_root_files=(),
            config_path=config_path,
            freeze_manifest_path=tmp_path / "does_not_exist.json",
        )
