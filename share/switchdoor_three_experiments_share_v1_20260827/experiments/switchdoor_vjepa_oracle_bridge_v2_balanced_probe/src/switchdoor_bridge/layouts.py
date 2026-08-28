"""Deterministic, leakage-aware layout generation for the J0.5 bridge.

The generator deliberately depends only on the symbolic SwitchDoor contract.
It never imports or invokes a visual encoder.  A generated root is admitted
only when every C0--C3 environment is solvable, the four rules are
identifiable from the exact initial state with a horizon-five experiment, and
both symbolic controls finish within the shared action budget.

Layout identity is defined modulo the eight symmetries of the square and a
global red/blue label exchange.  This is stricter than byte or root-id
identity, and is used both within a generated split and against every layout
found in a legacy ``scorer_only`` directory.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Iterable, Iterator, Mapping, Sequence

from switchdoor_oracle.agent import run_full_rule_oracle, run_state_only_oracle
from switchdoor_oracle.belief import choose_informative_plan
from switchdoor_oracle.model import (
    RULES,
    HiddenRuleEnvironment,
    Position,
    WorldSpec,
    initial_state,
)
from switchdoor_oracle.planner import shortest_plan

GRID_SIZE = 7
MIN_INTERIOR_WALLS = 2
MAX_INTERIOR_WALLS = 6
SEARCH_HORIZON = 5
MAX_ACTIONS = 64
SPLIT_COUNTS: Mapping[str, int] = {"dev": 32, "confirmation": 128}

_POSITION_FIELDS = (
    "red_switch",
    "blue_switch",
    "red_door",
    "blue_door",
    "goal",
    "agent_start",
)


def _position_from_json(value: object, *, field: str) -> Position:
    """Parse either ``[row, col]`` or ``{"row": ..., "col": ...}``."""

    if isinstance(value, Mapping):
        try:
            row = value["row"]
            col = value["col"]
        except KeyError as exc:
            raise ValueError(f"{field} must contain row and col") from exc
    elif (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
    ):
        row, col = value
    else:
        raise ValueError(f"{field} must be [row, col] or {{row, col}}")

    if (
        not isinstance(row, int)
        or isinstance(row, bool)
        or not isinstance(col, int)
        or isinstance(col, bool)
    ):
        raise ValueError(f"{field} coordinates must be integers")
    return row, col


def world_spec_to_dict(spec: WorldSpec) -> dict[str, object]:
    """Return the sole JSON representation written by this package."""

    return {
        "grid_size": spec.grid_size,
        "walls": [[row, col] for row, col in sorted(spec.walls)],
        "red_switch": list(spec.red_switch),
        "blue_switch": list(spec.blue_switch),
        "red_door": list(spec.red_door),
        "blue_door": list(spec.blue_door),
        "goal": list(spec.goal),
        "agent_start": list(spec.agent_start),
    }


def world_spec_from_dict(payload: Mapping[str, object]) -> WorldSpec:
    """Read either the J0.5 representation or the legacy scorer representation.

    This function intentionally does not call :meth:`WorldSpec.validate`.
    Legacy data may use a start cell that overlaps a switch.  Such a layout
    must still contribute to the forbidden-orbit set even though it is not
    admissible under the stricter J0.5 generation contract.
    """

    try:
        grid_size = payload["grid_size"]
        walls_json = payload["walls"]
    except KeyError as exc:
        raise ValueError(f"world_spec missing required field: {exc.args[0]}") from exc
    if (
        not isinstance(grid_size, int)
        or isinstance(grid_size, bool)
        or grid_size < 1
    ):
        raise ValueError("grid_size must be a positive integer")
    if not isinstance(walls_json, Sequence) or isinstance(walls_json, (str, bytes)):
        raise ValueError("walls must be a sequence")
    walls = frozenset(
        _position_from_json(value, field=f"walls[{index}]")
        for index, value in enumerate(walls_json)
    )

    if "switches" in payload or "doors" in payload:
        switches = payload.get("switches")
        doors = payload.get("doors")
        if not isinstance(switches, Mapping) or not isinstance(doors, Mapping):
            raise ValueError("legacy switches and doors must be mappings")
        position_values: dict[str, object] = {
            "red_switch": switches.get("red"),
            "blue_switch": switches.get("blue"),
            "red_door": doors.get("red"),
            "blue_door": doors.get("blue"),
            "goal": payload.get("goal"),
            "agent_start": payload.get("agent_start"),
        }
    else:
        position_values = {field: payload.get(field) for field in _POSITION_FIELDS}

    missing = [field for field, value in position_values.items() if value is None]
    if missing:
        raise ValueError(f"world_spec missing position fields: {', '.join(missing)}")

    parsed = {
        field: _position_from_json(value, field=field)
        for field, value in position_values.items()
    }
    return WorldSpec(
        grid_size=grid_size,
        walls=walls,
        red_switch=parsed["red_switch"],
        blue_switch=parsed["blue_switch"],
        red_door=parsed["red_door"],
        blue_door=parsed["blue_door"],
        goal=parsed["goal"],
        agent_start=parsed["agent_start"],
    )


def _transform_position(position: Position, grid_size: int, transform: int) -> Position:
    """Apply one of the eight D4 transforms, indexed deterministically."""

    if not 0 <= transform < 8:
        raise ValueError("transform must be in [0, 7]")
    row, col = position
    last = grid_size - 1

    # The second half mirrors left/right before applying a rotation.
    if transform >= 4:
        col = last - col
        transform -= 4
    for _ in range(transform):
        row, col = col, last - row
    return row, col


def _canonical_payload(spec: WorldSpec) -> str:
    candidates: list[str] = []
    for transform in range(8):
        convert = lambda position: _transform_position(  # noqa: E731
            position, spec.grid_size, transform
        )
        transformed_walls = sorted(convert(position) for position in spec.walls)
        for exchange_colors in (False, True):
            red_switch, blue_switch = spec.red_switch, spec.blue_switch
            red_door, blue_door = spec.red_door, spec.blue_door
            if exchange_colors:
                red_switch, blue_switch = blue_switch, red_switch
                red_door, blue_door = blue_door, red_door
            payload = {
                "grid_size": spec.grid_size,
                "walls": [list(position) for position in transformed_walls],
                "red_switch": list(convert(red_switch)),
                "blue_switch": list(convert(blue_switch)),
                "red_door": list(convert(red_door)),
                "blue_door": list(convert(blue_door)),
                "goal": list(convert(spec.goal)),
                "agent_start": list(convert(spec.agent_start)),
            }
            candidates.append(
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
            )
    return min(candidates)


def canonical_orbit_hash(spec: WorldSpec) -> str:
    """Hash the D4 × global-red/blue-exchange canonical orbit representative."""

    return hashlib.sha256(_canonical_payload(spec).encode("utf-8")).hexdigest()


def _iter_jsonl(path: Path) -> Iterator[tuple[int, Mapping[str, object]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                payload = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(payload, Mapping):
                raise ValueError(f"JSON object required at {path}:{line_number}")
            yield line_number, payload


def load_forbidden_orbit_hashes(scorer_only_dir: str | Path) -> set[str]:
    """Load layout orbits from every ``*.jsonl`` split in ``scorer_only_dir``.

    Malformed rows fail closed: silently omitting one old layout could create
    split leakage.  Repeated rule variants of one root simply collapse into the
    returned set.
    """

    directory = Path(scorer_only_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"scorer_only directory not found: {directory}")
    split_files = sorted(directory.glob("*.jsonl"))
    if not split_files:
        raise ValueError(f"no scorer_only JSONL splits found in {directory}")

    forbidden: set[str] = set()
    for path in split_files:
        for line_number, row in _iter_jsonl(path):
            world_spec_json = row.get("world_spec")
            if not isinstance(world_spec_json, Mapping):
                raise ValueError(f"world_spec object missing at {path}:{line_number}")
            spec = world_spec_from_dict(world_spec_json)
            forbidden.add(canonical_orbit_hash(spec))
    return forbidden


def load_forbidden_root_orbit_hashes(
    paths: Iterable[str | Path],
) -> set[str]:
    """Load forbidden layout orbits from arbitrary root-like JSONL files.

    Bridge root manifests and balanced-probe root manifests use different
    outer schemas, but both intentionally expose the exact symbolic layout in
    a top-level ``world_spec`` object.  Only that shared field is consumed
    here.  Malformed or empty files fail closed because silently omitting an
    already exposed layout would invalidate split isolation.
    """

    forbidden: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"forbidden-root file not found: {path}")
        rows_seen = 0
        for line_number, row in _iter_jsonl(path):
            rows_seen += 1
            world_spec_json = row.get("world_spec")
            if not isinstance(world_spec_json, Mapping):
                raise ValueError(
                    f"world_spec object missing at {path}:{line_number}"
                )
            spec = world_spec_from_dict(world_spec_json)
            forbidden.add(canonical_orbit_hash(spec))
        if rows_seen == 0:
            raise ValueError(f"forbidden-root file is empty: {path}")
    return forbidden


@dataclass(frozen=True)
class ValidationSummary:
    """Exact, model-independent admission evidence for one root."""

    search_horizon: int
    max_actions: int
    full_rule_actions: tuple[tuple[str, int], ...]
    state_only_actions: tuple[tuple[str, int], ...]
    state_only_identification_actions: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_rules_solvable": True,
            "initial_rules_identifiable": True,
            "symbolic_controls_succeeded": True,
            "search_horizon": self.search_horizon,
            "max_actions": self.max_actions,
            "full_rule_actions": dict(self.full_rule_actions),
            "state_only_actions": dict(self.state_only_actions),
            "state_only_identification_actions": dict(
                self.state_only_identification_actions
            ),
        }


def _validation_from_dict(
    payload: Mapping[str, object],
    *,
    source: str,
) -> ValidationSummary:
    for claim in (
        "all_rules_solvable",
        "initial_rules_identifiable",
        "symbolic_controls_succeeded",
    ):
        if payload.get(claim) is not True:
            raise ValueError(f"{claim} must be true at {source}")
    if payload.get("search_horizon") != SEARCH_HORIZON:
        raise ValueError(f"search_horizon mismatch at {source}")
    if payload.get("max_actions") != MAX_ACTIONS:
        raise ValueError(f"max_actions mismatch at {source}")

    rule_ids = tuple(rule.rule_id for rule in RULES)

    def parse_action_map(field: str) -> tuple[tuple[str, int], ...]:
        value = payload.get(field)
        if not isinstance(value, Mapping) or set(value) != set(rule_ids):
            raise ValueError(f"{field} must contain exactly C0-C3 at {source}")
        parsed: list[tuple[str, int]] = []
        for rule_id in rule_ids:
            actions = value[rule_id]
            if (
                not isinstance(actions, int)
                or isinstance(actions, bool)
                or not 0 <= actions <= MAX_ACTIONS
            ):
                raise ValueError(f"invalid {field}.{rule_id} at {source}")
            parsed.append((rule_id, actions))
        return tuple(parsed)

    return ValidationSummary(
        search_horizon=SEARCH_HORIZON,
        max_actions=MAX_ACTIONS,
        full_rule_actions=parse_action_map("full_rule_actions"),
        state_only_actions=parse_action_map("state_only_actions"),
        state_only_identification_actions=parse_action_map(
            "state_only_identification_actions"
        ),
    )


def validate_candidate_spec(
    spec: WorldSpec,
    *,
    search_horizon: int = SEARCH_HORIZON,
    max_actions: int = MAX_ACTIONS,
) -> ValidationSummary:
    """Validate all scientific layout-admission requirements or raise."""

    spec.validate()
    if spec.grid_size != GRID_SIZE:
        raise ValueError(f"J0.5 layouts must be {GRID_SIZE}x{GRID_SIZE}")
    interior_walls = {
        position
        for position in spec.walls
        if position[0] not in {0, spec.grid_size - 1}
        and position[1] not in {0, spec.grid_size - 1}
    }
    if not MIN_INTERIOR_WALLS <= len(interior_walls) <= MAX_INTERIOR_WALLS:
        raise ValueError(
            f"interior wall count must be in "
            f"[{MIN_INTERIOR_WALLS}, {MAX_INTERIOR_WALLS}]"
        )

    start = initial_state(spec)
    informative = choose_informative_plan(spec, start, RULES, search_horizon)
    if informative.worst_case_remaining != 1:
        raise ValueError(
            "C0-C3 are not fully identifiable from the initial state "
            f"within horizon {search_horizon}"
        )

    full_actions: list[tuple[str, int]] = []
    state_actions: list[tuple[str, int]] = []
    identification_actions: list[tuple[str, int]] = []
    for rule in RULES:
        if shortest_plan(spec, start, rule) is None:
            raise ValueError(f"layout is unsolvable under {rule.rule_id}")

        full_run = run_full_rule_oracle(
            HiddenRuleEnvironment(spec, rule),
            known_rule=rule,
            max_actions=max_actions,
        )
        if not full_run.success or full_run.total_actions > max_actions:
            raise ValueError(
                f"full-rule Oracle failed within budget under {rule.rule_id}"
            )

        state_run = run_state_only_oracle(
            HiddenRuleEnvironment(spec, rule),
            search_horizon=search_horizon,
            max_actions=max_actions,
        )
        if (
            not state_run.success
            or state_run.inferred_rule_id != rule.rule_id
            or state_run.total_actions > max_actions
        ):
            raise ValueError(
                f"state-only Oracle failed within budget under {rule.rule_id}"
            )
        full_actions.append((rule.rule_id, full_run.total_actions))
        state_actions.append((rule.rule_id, state_run.total_actions))
        identification_actions.append(
            (rule.rule_id, state_run.identification_actions)
        )

    return ValidationSummary(
        search_horizon=search_horizon,
        max_actions=max_actions,
        full_rule_actions=tuple(full_actions),
        state_only_actions=tuple(state_actions),
        state_only_identification_actions=tuple(identification_actions),
    )


@dataclass(frozen=True)
class RootRecord:
    root_id: str
    split: str
    generation_index: int
    generation_seed: int
    orbit_hash: str
    world_spec: WorldSpec
    validation: ValidationSummary

    def to_dict(self) -> dict[str, object]:
        return {
            "root_id": self.root_id,
            "split": self.split,
            "generation_index": self.generation_index,
            "generation_seed": self.generation_seed,
            "orbit_hash": self.orbit_hash,
            "world_spec": world_spec_to_dict(self.world_spec),
            "validation": self.validation.to_dict(),
        }


def _boundary_walls(grid_size: int = GRID_SIZE) -> frozenset[Position]:
    return frozenset(
        (row, col)
        for row in range(grid_size)
        for col in range(grid_size)
        if row in {0, grid_size - 1} or col in {0, grid_size - 1}
    )


def _sample_spec(rng: random.Random) -> WorldSpec:
    interior = [
        (row, col)
        for row in range(1, GRID_SIZE - 1)
        for col in range(1, GRID_SIZE - 1)
    ]
    special = rng.sample(interior, len(_POSITION_FIELDS))
    available_walls = [position for position in interior if position not in special]
    wall_count = rng.randint(MIN_INTERIOR_WALLS, MAX_INTERIOR_WALLS)
    walls = _boundary_walls() | frozenset(rng.sample(available_walls, wall_count))
    values = dict(zip(_POSITION_FIELDS, special, strict=True))
    return WorldSpec(
        grid_size=GRID_SIZE,
        walls=walls,
        red_switch=values["red_switch"],
        blue_switch=values["blue_switch"],
        red_door=values["red_door"],
        blue_door=values["blue_door"],
        goal=values["goal"],
        agent_start=values["agent_start"],
    )


def generate_roots(
    *,
    split: str,
    seed: int,
    count: int | None = None,
    forbidden_orbit_hashes: Iterable[str] = (),
    max_attempts: int | None = None,
) -> tuple[RootRecord, ...]:
    """Generate one deterministic, internally orbit-disjoint root split."""

    if split not in SPLIT_COUNTS:
        raise ValueError(f"split must be one of {sorted(SPLIT_COUNTS)}")
    expected_count = SPLIT_COUNTS[split]
    if count is None:
        count = expected_count
    if count != expected_count:
        raise ValueError(
            f"{split} has a frozen root count of {expected_count}, got {count}"
        )
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")
    if max_attempts is None:
        max_attempts = max(10_000, count * 500)
    if max_attempts < count:
        raise ValueError("max_attempts cannot be smaller than count")

    rng = random.Random(seed)
    occupied = set(forbidden_orbit_hashes)
    records: list[RootRecord] = []
    attempts = 0
    while len(records) < count and attempts < max_attempts:
        attempts += 1
        spec = _sample_spec(rng)
        orbit_hash = canonical_orbit_hash(spec)
        if orbit_hash in occupied:
            continue
        try:
            validation = validate_candidate_spec(spec)
        except (RuntimeError, ValueError):
            continue
        occupied.add(orbit_hash)
        index = len(records)
        records.append(
            RootRecord(
                root_id=f"j05_{split}_{index:04d}_{orbit_hash[:12]}",
                split=split,
                generation_index=index,
                generation_seed=seed,
                orbit_hash=orbit_hash,
                world_spec=spec,
                validation=validation,
            )
        )

    if len(records) != count:
        raise RuntimeError(
            f"generated only {len(records)}/{count} valid {split} roots "
            f"after {attempts} attempts"
        )
    return tuple(records)


def generate_split(
    *,
    split: str,
    seed: int,
    scorer_only_dir: str | Path,
    additional_forbidden_orbit_hashes: Iterable[str] = (),
) -> tuple[RootRecord, ...]:
    """Generate a frozen-size split excluding every legacy scorer-only orbit."""

    forbidden = load_forbidden_orbit_hashes(scorer_only_dir)
    forbidden.update(additional_forbidden_orbit_hashes)
    return generate_roots(
        split=split,
        seed=seed,
        forbidden_orbit_hashes=forbidden,
    )


def write_roots_jsonl(
    path: str | Path,
    records: Iterable[RootRecord],
) -> None:
    """Write records atomically enough for a local experiment handoff."""

    destination = Path(path)
    materialized = tuple(records)
    if not materialized:
        raise ValueError("cannot write an empty root split")
    if len({record.root_id for record in materialized}) != len(materialized):
        raise ValueError("duplicate root_id in output records")
    if len({record.orbit_hash for record in materialized}) != len(materialized):
        raise ValueError("orbit-equivalent roots in output records")
    split_names = {record.split for record in materialized}
    if len(split_names) != 1:
        raise ValueError("one JSONL file must contain exactly one split")
    split = next(iter(split_names))
    if split not in SPLIT_COUNTS:
        raise ValueError(f"unknown output split: {split}")
    if len(materialized) != SPLIT_COUNTS[split]:
        raise ValueError(
            f"{split} must contain {SPLIT_COUNTS[split]} roots, "
            f"got {len(materialized)}"
        )
    if [record.generation_index for record in materialized] != list(
        range(len(materialized))
    ):
        raise ValueError("generation_index must be contiguous and ordered")
    for record in materialized:
        actual_hash = canonical_orbit_hash(record.world_spec)
        if record.orbit_hash != actual_hash:
            raise ValueError(f"orbit_hash mismatch for {record.root_id}")
        expected_id = (
            f"j05_{split}_{record.generation_index:04d}_{actual_hash[:12]}"
        )
        if record.root_id != expected_id:
            raise ValueError(f"root_id mismatch for {record.root_id}")
        _validation_from_dict(
            record.validation.to_dict(),
            source=record.root_id,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in materialized:
            handle.write(
                json.dumps(
                    record.to_dict(),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            handle.write("\n")
    temporary.replace(destination)


def read_roots_jsonl(
    path: str | Path,
    *,
    revalidate: bool = False,
) -> tuple[RootRecord, ...]:
    """Read J0.5 roots and verify their serialized identity.

    ``revalidate=True`` reruns the comparatively expensive symbolic controls.
    The default still checks schema, root ids, split size, and orbit identity.
    """

    source = Path(path)
    records: list[RootRecord] = []
    for line_number, payload in _iter_jsonl(source):
        try:
            split = payload["split"]
            generation_index = payload["generation_index"]
            generation_seed = payload["generation_seed"]
            serialized_hash = payload["orbit_hash"]
            root_id = payload["root_id"]
            spec_json = payload["world_spec"]
            validation_json = payload["validation"]
        except KeyError as exc:
            raise ValueError(
                f"missing {exc.args[0]} at {source}:{line_number}"
            ) from exc
        if split not in SPLIT_COUNTS or not isinstance(split, str):
            raise ValueError(f"invalid split at {source}:{line_number}")
        if not isinstance(generation_index, int) or isinstance(
            generation_index, bool
        ):
            raise ValueError(f"invalid generation_index at {source}:{line_number}")
        if not isinstance(generation_seed, int) or isinstance(generation_seed, bool):
            raise ValueError(f"invalid generation_seed at {source}:{line_number}")
        if not isinstance(serialized_hash, str) or not isinstance(root_id, str):
            raise ValueError(f"invalid string identity at {source}:{line_number}")
        if not isinstance(spec_json, Mapping):
            raise ValueError(f"invalid world_spec at {source}:{line_number}")
        if not isinstance(validation_json, Mapping):
            raise ValueError(f"invalid validation at {source}:{line_number}")

        spec = world_spec_from_dict(spec_json)
        actual_hash = canonical_orbit_hash(spec)
        if actual_hash != serialized_hash:
            raise ValueError(f"orbit_hash mismatch at {source}:{line_number}")
        expected_id = (
            f"j05_{split}_{generation_index:04d}_{serialized_hash[:12]}"
        )
        if root_id != expected_id:
            raise ValueError(f"root_id mismatch at {source}:{line_number}")
        serialized_validation = _validation_from_dict(
            validation_json,
            source=f"{source}:{line_number}",
        )
        validation = (
            validate_candidate_spec(spec) if revalidate else serialized_validation
        )
        if revalidate and validation != serialized_validation:
            raise ValueError(f"validation evidence mismatch at {source}:{line_number}")
        records.append(
            RootRecord(
                root_id=root_id,
                split=split,
                generation_index=generation_index,
                generation_seed=generation_seed,
                orbit_hash=serialized_hash,
                world_spec=spec,
                validation=validation,
            )
        )

    if not records:
        raise ValueError(f"no root records found in {source}")
    splits = {record.split for record in records}
    if len(splits) != 1:
        raise ValueError(f"multiple splits in {source}")
    split = next(iter(splits))
    if len(records) != SPLIT_COUNTS[split]:
        raise ValueError(
            f"{split} must contain {SPLIT_COUNTS[split]} roots, got {len(records)}"
        )
    if [record.generation_index for record in records] != list(range(len(records))):
        raise ValueError(f"non-contiguous generation_index in {source}")
    if len({record.root_id for record in records}) != len(records):
        raise ValueError(f"duplicate root_id in {source}")
    if len({record.orbit_hash for record in records}) != len(records):
        raise ValueError(f"orbit-equivalent roots in {source}")
    return tuple(records)
