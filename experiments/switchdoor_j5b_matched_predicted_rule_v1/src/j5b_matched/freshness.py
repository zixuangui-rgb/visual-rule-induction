from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from visual_rule_baseline.core import Color, Position, WorldSpec

from .common import ContractError, read_json, sha256_file, sha256_json, write_json


ORBIT_ALGORITHM = "d4_geometry_plus_global_red_blue_exchange_v1"


def _transform(position: Position, index: int) -> Position:
    if not 0 <= index < 8:
        raise ValueError("D4 transform index must be in [0,7]")
    row, col = position.row, position.col
    last = 6
    if index >= 4:
        col = last - col
        index -= 4
    for _ in range(index):
        row, col = col, last - row
    return Position(row, col)


def semantic_orbit_payload(spec: WorldSpec) -> str:
    candidates: list[str] = []
    for transform in range(8):
        convert = lambda value: _transform(value, transform)  # noqa: E731
        walls = sorted(convert(value) for value in spec.walls)
        for exchange in (False, True):
            switches = spec.switch_map
            doors = spec.door_map
            red_switch = switches[Color.BLUE if exchange else Color.RED]
            blue_switch = switches[Color.RED if exchange else Color.BLUE]
            red_door = doors[Color.BLUE if exchange else Color.RED]
            blue_door = doors[Color.RED if exchange else Color.BLUE]
            payload = {
                "grid_size": 7,
                "walls": [value.to_dict() for value in walls],
                "switches": {
                    "red": convert(red_switch).to_dict(),
                    "blue": convert(blue_switch).to_dict(),
                },
                "doors": {
                    "red": convert(red_door).to_dict(),
                    "blue": convert(blue_door).to_dict(),
                },
                "goal": convert(spec.goal).to_dict(),
                "agent_start": convert(spec.agent_start).to_dict(),
            }
            candidates.append(
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
            )
    return min(candidates)


def semantic_orbit_hash(spec: WorldSpec) -> str:
    return sha256_json(json.loads(semantic_orbit_payload(spec)))


def _position(value: Any, *, label: str) -> Position:
    if isinstance(value, Mapping):
        return Position.from_mapping(value)
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        return Position(value[0], value[1])
    raise ValueError(f"invalid position at {label}")


def world_spec_from_any(value: Mapping[str, Any]) -> WorldSpec:
    if "switches" in value and "doors" in value:
        return WorldSpec.from_mapping(value)
    required = {
        "grid_size",
        "walls",
        "red_switch",
        "blue_switch",
        "red_door",
        "blue_door",
        "goal",
        "agent_start",
    }
    if set(value) != required or value.get("grid_size") != 7:
        raise ValueError("unsupported world_spec schema")
    walls = value["walls"]
    if not isinstance(walls, list):
        raise ValueError("world_spec walls must be a list")
    return WorldSpec(
        walls=frozenset(
            _position(item, label=f"walls[{index}]")
            for index, item in enumerate(walls)
        ),
        switches=(
            (Color.RED, _position(value["red_switch"], label="red_switch")),
            (Color.BLUE, _position(value["blue_switch"], label="blue_switch")),
        ),
        doors=(
            (Color.RED, _position(value["red_door"], label="red_door")),
            (Color.BLUE, _position(value["blue_door"], label="blue_door")),
        ),
        goal=_position(value["goal"], label="goal"),
        agent_start=_position(value["agent_start"], label="agent_start"),
    )


def _world_specs(value: Any) -> Iterator[WorldSpec]:
    if isinstance(value, Mapping):
        standard = {
            "grid_size",
            "walls",
            "switches",
            "doors",
            "goal",
            "agent_start",
        }
        expanded = {
            "grid_size",
            "walls",
            "red_switch",
            "blue_switch",
            "red_door",
            "blue_door",
            "goal",
            "agent_start",
        }
        if set(value) in {frozenset(standard), frozenset(expanded)} and value.get(
            "grid_size"
        ) == 7:
            try:
                yield world_spec_from_any(value)
            except (TypeError, ValueError):
                pass
        for child in value.values():
            yield from _world_specs(child)
    elif isinstance(value, list):
        for child in value:
            yield from _world_specs(child)


def _png_hashes(value: Any) -> Iterator[str]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if (
                key == "png_sha256"
                and isinstance(child, str)
                and len(child) == 64
            ):
                yield child
            yield from _png_hashes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _png_hashes(child)


def _json_values(path: Path) -> Iterator[Any]:
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, start=1):
                if not raw.strip():
                    raise ContractError(f"blank JSONL row: {path}:{line_number}")
                try:
                    yield json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ContractError(
                        f"invalid JSONL row: {path}:{line_number}"
                    ) from exc
    else:
        yield read_json(path)


def build_prior_registry(
    sources: Iterable[str | Path], output: str | Path
) -> dict[str, Any]:
    source_rows: list[dict[str, Any]] = []
    hashes: set[str] = set()
    png_hashes: set[str] = set()
    for raw in sources:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        before = len(hashes)
        extracted = 0
        png_before = len(png_hashes)
        for value in _json_values(path):
            for spec in _world_specs(value):
                hashes.add(semantic_orbit_hash(spec))
                extracted += 1
            png_hashes.update(_png_hashes(value))
        path_parts = path.parts
        if "experiments" in path_parts:
            start = path_parts.index("experiments")
            source_hint = "/".join(path_parts[start:])
        else:
            source_hint = "/".join(path_parts[-6:])
        source_rows.append(
            {
                "source_name": path.name,
                "source_path_hint": source_hint,
                "source_sha256": sha256_file(path),
                "world_specs_seen": extracted,
                "new_unique_orbits": len(hashes) - before,
                "new_unique_pngs": len(png_hashes) - png_before,
            }
        )
    if not hashes:
        raise ContractError("prior registry sources exposed no world_spec objects")
    registry = {
        "schema_version": 1,
        "algorithm": ORBIT_ALGORITHM,
        "source_count": len(source_rows),
        "unique_orbit_count": len(hashes),
        "unique_png_count": len(png_hashes),
        "sources": source_rows,
        "orbit_hashes": sorted(hashes),
        "png_hashes": sorted(png_hashes),
    }
    write_json(output, registry)
    return registry


def extend_prior_registry(
    base_registry: str | Path,
    sources: Iterable[str | Path],
    output: str | Path,
) -> dict[str, Any]:
    """Add later experiment sources to a previously audited registry.

    The base registry remains the source of earlier hashes.  This is used by
    J5B to add J5A roots and PNG identities without rebuilding ninety-plus
    historical source scans or pretending their paths exist on the server.
    """

    base_path = Path(base_registry).expanduser().resolve()
    value = read_json(base_path)
    hashes = load_prior_registry(base_path)
    png_hashes = load_prior_png_hashes(base_path)
    rows = value.get("sources")
    if not isinstance(rows, list):
        raise ContractError("base registry source table is missing")
    source_rows = [
        {
            "source_name": base_path.name,
            "source_path_hint": "inherited_prior_registry",
            "source_sha256": sha256_file(base_path),
            "world_specs_seen": 0,
            "new_unique_orbits": 0,
            "new_unique_pngs": 0,
        }
    ]
    for raw in sources:
        path = Path(raw).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        orbit_before = len(hashes)
        png_before = len(png_hashes)
        extracted = 0
        for child in _json_values(path):
            for spec in _world_specs(child):
                hashes.add(semantic_orbit_hash(spec))
                extracted += 1
            png_hashes.update(_png_hashes(child))
        source_rows.append(
            {
                "source_name": path.name,
                "source_path_hint": "J5A/" + path.name,
                "source_sha256": sha256_file(path),
                "world_specs_seen": extracted,
                "new_unique_orbits": len(hashes) - orbit_before,
                "new_unique_pngs": len(png_hashes) - png_before,
            }
        )
    registry = {
        "schema_version": 1,
        "algorithm": ORBIT_ALGORITHM,
        "source_count": len(source_rows),
        "unique_orbit_count": len(hashes),
        "unique_png_count": len(png_hashes),
        "sources": source_rows,
        "orbit_hashes": sorted(hashes),
        "png_hashes": sorted(png_hashes),
    }
    write_json(output, registry)
    return registry


def load_prior_registry(path: str | Path) -> set[str]:
    value = read_json(path)
    if (
        not isinstance(value, Mapping)
        or value.get("schema_version") != 1
        or value.get("algorithm") != ORBIT_ALGORITHM
        or not isinstance(value.get("orbit_hashes"), list)
        or value.get("unique_orbit_count") != len(value["orbit_hashes"])
        or len(set(value["orbit_hashes"])) != len(value["orbit_hashes"])
        or any(
            not isinstance(item, str) or len(item) != 64
            for item in value["orbit_hashes"]
        )
    ):
        raise ContractError("prior orbit registry contract differs")
    return set(value["orbit_hashes"])


def load_prior_png_hashes(path: str | Path) -> set[str]:
    value = read_json(path)
    hashes = value.get("png_hashes") if isinstance(value, Mapping) else None
    if (
        not isinstance(hashes, list)
        or value.get("unique_png_count") != len(hashes)
        or len(set(hashes)) != len(hashes)
        or any(not isinstance(item, str) or len(item) != 64 for item in hashes)
    ):
        raise ContractError("prior PNG registry contract differs")
    return set(hashes)
