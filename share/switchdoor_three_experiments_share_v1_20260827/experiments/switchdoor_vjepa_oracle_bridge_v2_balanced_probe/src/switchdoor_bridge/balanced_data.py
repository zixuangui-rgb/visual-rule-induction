"""Shortcut-resistant state-probe data for the J0.5 v2 rerun.

Scientific purpose
------------------
The v1 probe data placed the agent on a red or blue switch in every root's
initial frame.  A probe could therefore score well by locating switches rather
than the yellow agent.  J0.5 v2 changes only state sampling while keeping the
old probe train/selection root counts and image counts fixed:

``probe_train``
    the upstream train 512 static roots, six new frames per root (3072 total);
``probe_selection``
    the upstream dev 128 static roots, six new frames per root (768 total);
``probe_confirmation``
    128 entirely new static roots, eight frames per root (1024 total), created
    only after probe checkpoint selection has been frozen.

For train and selection, each root has four different ordinary passable cells
paired with door states 00/01/10/11, plus one red-switch and one blue-switch
frame.  Switch-frame door states cycle by root index, yielding exact split-wide
balance over all four door combinations.  Confirmation adds an open red-door
cell and an open blue-door cell.

The independent unit is the visible static root.  Root identity excludes the
unrendered ``agent_start`` field and is canonical under D4 grid symmetries and
global red/blue exchange.  No performance threshold exists in this module:
only data validity, renderer fidelity, split isolation, and fixed denominators
can fail closed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable, Iterator, Mapping, Sequence

from switchdoor_bridge.adapters import (
    oracle_spec_to_render_spec,
    oracle_state_to_render_state,
    render_true_observation,
    true_seven_fields,
)
from switchdoor_bridge.layouts import (
    canonical_orbit_hash,
    world_spec_from_dict,
    world_spec_to_dict,
)
from switchdoor_bridge.freeze import verify_scientific_freeze
from switchdoor_oracle.model import WorldSpec, WorldState, validate_state
from visual_rule_baseline.core import Color as RenderColor
from visual_rule_baseline.renderer import (
    agent_position_report,
    audit_rendered_state,
    decode_own_png_rgb,
    door_region_report,
    exact_color_count_in_cell,
    load_renderer_config,
    switch_visibility_report,
)


GRID_SIZE = 7
RENDERER = "salient"
RESOLUTION = 896
SPLIT_ORDER = ("probe_train", "probe_selection", "probe_confirmation")
EXPECTED_SAMPLES_PER_ROOT: Mapping[str, int] = {
    "probe_train": 6,
    "probe_selection": 6,
    "probe_confirmation": 8,
}
DOOR_COMBINATIONS = ((False, False), (False, True), (True, False), (True, True))
POSITION_LABELS = (
    "agent_position",
    "red_switch_position",
    "blue_switch_position",
    "red_door_position",
    "blue_door_position",
)
DOOR_LABELS = ("red_door_state", "blue_door_state")
LABEL_FIELDS = (
    "agent_position",
    "red_switch_position",
    "blue_switch_position",
    "red_door_position",
    "red_door_state",
    "blue_door_position",
    "blue_door_state",
)
EXPECTED_CONTEXT_COUNTS: Mapping[str, Mapping[str, int]] = {
    "probe_train": {
        "ordinary_cell": 4,
        "on_red_switch": 1,
        "on_blue_switch": 1,
    },
    "probe_selection": {
        "ordinary_cell": 4,
        "on_red_switch": 1,
        "on_blue_switch": 1,
    },
    "probe_confirmation": {
        "ordinary_cell": 4,
        "on_red_switch": 1,
        "on_blue_switch": 1,
        "inside_open_red_door": 1,
        "inside_open_blue_door": 1,
    },
}

Position = tuple[int, int]


def load_data_contract(config_path: str | Path) -> dict[str, Any]:
    """Read all counts and sampling seeds from the sole machine fact source."""

    path = Path(config_path)
    value = json.loads(path.read_text(encoding="utf-8"))
    try:
        training = value["probe_training"]
        root_counts = training["expected_root_counts"]
        images_per_root = training["expected_images_per_root"]
        image_counts = training["expected_image_counts"]
        sampling = training["state_sampling"]
    except (KeyError, TypeError) as exc:
        raise ValueError("config lacks the probe-training data contract") from exc
    if (
        not isinstance(root_counts, Mapping)
        or not isinstance(images_per_root, Mapping)
        or not isinstance(image_counts, Mapping)
        or not isinstance(sampling, Mapping)
    ):
        raise ValueError("probe-training data contract sections must be objects")
    if set(root_counts) != set(SPLIT_ORDER):
        raise ValueError("config root-count splits differ")
    parsed_roots: dict[str, int] = {}
    parsed_samples: dict[str, int] = {}
    for split in SPLIT_ORDER:
        roots = root_counts[split]
        per_root = images_per_root.get(split)
        images = image_counts.get(split)
        if any(
            isinstance(item, bool) or not isinstance(item, int) or item <= 0
            for item in (roots, per_root, images)
        ):
            raise ValueError(f"invalid config denominator for {split}")
        if images != roots * per_root:
            raise ValueError(f"config image denominator is inconsistent for {split}")
        code_per_root = sum(EXPECTED_CONTEXT_COUNTS[split].values())
        if per_root != code_per_root:
            raise ValueError(
                f"config/code samples-per-root differ for {split}: "
                f"{per_root} != {code_per_root}"
            )
        parsed_roots[split] = roots
        parsed_samples[split] = per_root
    seeds = {
        "probe_train": sampling.get("probe_train_seed"),
        "probe_selection": sampling.get("probe_selection_seed"),
        "probe_confirmation": sampling.get(
            "probe_confirmation_generation_seed"
        ),
    }
    if any(
        isinstance(seed, bool) or not isinstance(seed, int)
        for seed in seeds.values()
    ):
        raise ValueError("config probe data seeds must be integers")
    return {
        "config_path": str(path.resolve()),
        "config_sha256": sha256_file(path),
        "root_counts": parsed_roots,
        "samples_per_root": parsed_samples,
        "seeds": seeds,
    }


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _position_index(position: Position) -> int:
    return position[0] * GRID_SIZE + position[1]


def _boundary_walls() -> frozenset[Position]:
    return frozenset(
        (row, col)
        for row in range(GRID_SIZE)
        for col in range(GRID_SIZE)
        if row in {0, GRID_SIZE - 1} or col in {0, GRID_SIZE - 1}
    )


def _transform_position(position: Position, transform: int) -> Position:
    if not 0 <= transform < 8:
        raise ValueError("transform must lie in [0, 7]")
    row, col = position
    last = GRID_SIZE - 1
    if transform >= 4:
        col = last - col
        transform -= 4
    for _ in range(transform):
        row, col = col, last - row
    return row, col


def visual_orbit_payload(spec: WorldSpec) -> str:
    """Canonical visible layout, deliberately excluding agent_start."""

    spec.validate()
    candidates: list[str] = []
    for transform in range(8):
        convert = lambda value: _transform_position(value, transform)  # noqa: E731
        walls = sorted(convert(value) for value in spec.walls)
        for exchange in (False, True):
            red_switch, blue_switch = spec.red_switch, spec.blue_switch
            red_door, blue_door = spec.red_door, spec.blue_door
            if exchange:
                red_switch, blue_switch = blue_switch, red_switch
                red_door, blue_door = blue_door, red_door
            payload = {
                "grid_size": GRID_SIZE,
                "walls": [list(value) for value in walls],
                "red_switch": list(convert(red_switch)),
                "blue_switch": list(convert(blue_switch)),
                "red_door": list(convert(red_door)),
                "blue_door": list(convert(blue_door)),
                "goal": list(convert(spec.goal)),
            }
            candidates.append(
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
            )
    return min(candidates)


def visual_orbit_hash(spec: WorldSpec) -> str:
    return hashlib.sha256(visual_orbit_payload(spec).encode("utf-8")).hexdigest()


def _iter_jsonl(path: Path) -> Iterator[tuple[int, Mapping[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"blank JSONL row at {path}:{line_number}")
            value = json.loads(line)
            if not isinstance(value, Mapping):
                raise ValueError(f"JSON object required at {path}:{line_number}")
            yield line_number, value


def _ordinary_cells(spec: WorldSpec) -> tuple[Position, ...]:
    visible_objects = {
        spec.red_switch,
        spec.blue_switch,
        spec.red_door,
        spec.blue_door,
        spec.goal,
    }
    return tuple(
        (row, col)
        for row in range(1, GRID_SIZE - 1)
        for col in range(1, GRID_SIZE - 1)
        if (row, col) not in spec.walls and (row, col) not in visible_objects
    )


def _normalize_unrendered_start(
    raw_spec: WorldSpec,
    *,
    source_root_id: str,
) -> WorldSpec:
    """Make legacy switch-overlapping starts legal without changing any pixel.

    ``agent_start`` is not a rendered static object.  The upstream roots often
    put it on a switch, which violates the stricter Oracle WorldSpec contract.
    Replacing it with a deterministic ordinary cell changes neither the visible
    layout nor any generated frame because every frame supplies its own state.
    """

    candidates = _ordinary_cells(raw_spec)
    if not candidates:
        raise ValueError(f"upstream root has no ordinary cell: {source_root_id}")
    digest = hashlib.sha256(source_root_id.encode("utf-8")).digest()
    start = candidates[int.from_bytes(digest[:8], "big") % len(candidates)]
    normalized = WorldSpec(
        grid_size=raw_spec.grid_size,
        walls=raw_spec.walls,
        red_switch=raw_spec.red_switch,
        blue_switch=raw_spec.blue_switch,
        red_door=raw_spec.red_door,
        blue_door=raw_spec.blue_door,
        goal=raw_spec.goal,
        agent_start=start,
    )
    normalized.validate()
    return normalized


@dataclass(frozen=True)
class ProbeRoot:
    split: str
    root_id: str
    generation_index: int
    generation_seed: int | None
    orbit_hash: str
    full_orbit_hash: str
    world_spec: WorldSpec
    source_split: str | None = None
    source_root_id: str | None = None
    source_file_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "root_id": self.root_id,
            "generation_index": self.generation_index,
            "generation_seed": self.generation_seed,
            "orbit_hash": self.orbit_hash,
            "full_orbit_hash": self.full_orbit_hash,
            "world_spec": world_spec_to_dict(self.world_spec),
            "source_split": self.source_split,
            "source_root_id": self.source_root_id,
            "source_file_sha256": self.source_file_sha256,
            "agent_start_normalization": (
                "deterministic_unrendered_ordinary_cell"
                if self.source_root_id is not None
                else "native_generated_legal_start"
            ),
        }


def load_upstream_static_roots(
    *,
    source_path: str | Path,
    source_split: str,
    output_split: str,
    expected_count: int,
) -> tuple[ProbeRoot, ...]:
    """Deduplicate four rule episodes into their upstream static roots."""

    if output_split not in {"probe_train", "probe_selection"}:
        raise ValueError("upstream roots may only feed train or selection")
    path = Path(source_path)
    if not path.is_file():
        raise FileNotFoundError(f"upstream scorer file not found: {path}")
    source_sha = sha256_file(path)
    roots: dict[str, Mapping[str, Any]] = {}
    episode_counts: Counter[str] = Counter()
    for line_number, row in _iter_jsonl(path):
        if row.get("split") != source_split:
            raise ValueError(f"source split differs at {path}:{line_number}")
        root_id = row.get("root_family_id")
        world = row.get("world_spec")
        if not isinstance(root_id, str) or not isinstance(world, Mapping):
            raise ValueError(f"missing root/world_spec at {path}:{line_number}")
        previous = roots.setdefault(root_id, world)
        if previous != world:
            raise ValueError(f"world_spec changes within upstream root {root_id}")
        episode_counts[root_id] += 1
    if len(roots) != expected_count:
        raise ValueError(
            f"{source_split} has {len(roots)} roots, expected {expected_count}"
        )
    if set(episode_counts.values()) != {4}:
        raise ValueError("each upstream root must have exactly four rule episodes")

    output: list[ProbeRoot] = []
    occupied: set[str] = set()
    for index, (source_root_id, world) in enumerate(roots.items()):
        raw_spec = world_spec_from_dict(world)
        spec = _normalize_unrendered_start(
            raw_spec,
            source_root_id=source_root_id,
        )
        orbit_hash = visual_orbit_hash(spec)
        if orbit_hash in occupied:
            raise ValueError(f"orbit-equivalent upstream roots in {source_split}")
        occupied.add(orbit_hash)
        output.append(
            ProbeRoot(
                split=output_split,
                root_id=f"j05v2_{output_split}_{index:04d}_{orbit_hash[:12]}",
                generation_index=index,
                generation_seed=None,
                orbit_hash=orbit_hash,
                full_orbit_hash=canonical_orbit_hash(spec),
                world_spec=spec,
                source_split=source_split,
                source_root_id=source_root_id,
                source_file_sha256=source_sha,
            )
        )
    return tuple(output)


def load_forbidden_visual_orbits(paths: Iterable[str | Path]) -> set[str]:
    """Load visible identities from explicit JSONL files.

    Rows may be v1/v2 layout records or upstream scorer rows.  Legacy
    switch-overlapping starts are normalized because start is not visible.
    """

    result: set[str] = set()
    for value in paths:
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"forbidden-root file not found: {path}")
        rows = 0
        for line_number, row in _iter_jsonl(path):
            world = row.get("world_spec")
            if not isinstance(world, Mapping):
                raise ValueError(f"world_spec missing at {path}:{line_number}")
            raw_spec = world_spec_from_dict(world)
            source_id = str(
                row.get("root_id", row.get("root_family_id", f"{path}:{line_number}"))
            )
            try:
                raw_spec.validate()
                spec = raw_spec
            except ValueError:
                spec = _normalize_unrendered_start(
                    raw_spec,
                    source_root_id=source_id,
                )
            result.add(visual_orbit_hash(spec))
            rows += 1
        if rows == 0:
            raise ValueError(f"forbidden-root file is empty: {path}")
    return result


def _sample_new_spec(rng: random.Random) -> WorldSpec:
    interior = [
        (row, col)
        for row in range(1, GRID_SIZE - 1)
        for col in range(1, GRID_SIZE - 1)
    ]
    fields = (
        "red_switch",
        "blue_switch",
        "red_door",
        "blue_door",
        "goal",
        "agent_start",
    )
    special = rng.sample(interior, len(fields))
    available_walls = [value for value in interior if value not in special]
    walls = _boundary_walls() | frozenset(
        rng.sample(available_walls, rng.randint(2, 6))
    )
    values = dict(zip(fields, special, strict=True))
    spec = WorldSpec(
        grid_size=GRID_SIZE,
        walls=walls,
        red_switch=values["red_switch"],
        blue_switch=values["blue_switch"],
        red_door=values["red_door"],
        blue_door=values["blue_door"],
        goal=values["goal"],
        agent_start=values["agent_start"],
    )
    spec.validate()
    if len(_ordinary_cells(spec)) < 4:
        raise ValueError("new root lacks four ordinary cells")
    return spec


def generate_confirmation_roots(
    *,
    count: int,
    seed: int,
    forbidden_visual_orbits: Iterable[str] = (),
    max_attempts: int | None = None,
) -> tuple[ProbeRoot, ...]:
    if count <= 0:
        raise ValueError("confirmation root count must be positive")
    if max_attempts is None:
        max_attempts = max(10_000, count * 100)
    rng = random.Random(seed)
    occupied = set(forbidden_visual_orbits)
    roots: list[ProbeRoot] = []
    attempts = 0
    while len(roots) < count and attempts < max_attempts:
        attempts += 1
        try:
            spec = _sample_new_spec(rng)
        except ValueError:
            continue
        orbit_hash = visual_orbit_hash(spec)
        if orbit_hash in occupied:
            continue
        occupied.add(orbit_hash)
        index = len(roots)
        roots.append(
            ProbeRoot(
                split="probe_confirmation",
                root_id=(
                    f"j05v2_probe_confirmation_{index:04d}_{orbit_hash[:12]}"
                ),
                generation_index=index,
                generation_seed=seed,
                orbit_hash=orbit_hash,
                full_orbit_hash=canonical_orbit_hash(spec),
                world_spec=spec,
            )
        )
    if len(roots) != count:
        raise RuntimeError(
            f"generated only {len(roots)}/{count} confirmation roots "
            f"after {attempts} attempts"
        )
    return tuple(roots)


def _ranked_ordinary_cells(
    spec: WorldSpec,
    *,
    position_counts: Counter[Position],
    rng: random.Random,
) -> tuple[Position, ...]:
    decorated = [
        (position_counts[value], rng.random(), value)
        for value in _ordinary_cells(spec)
    ]
    decorated.sort()
    selected = tuple(value for _, _, value in decorated[:4])
    if len(selected) != 4 or len(set(selected)) != 4:
        raise ValueError("root lacks four distinct ordinary cells")
    return selected


def _state(
    spec: WorldSpec,
    *,
    agent: Position,
    door_combination: tuple[bool, bool],
) -> WorldState:
    state = WorldState(
        agent=agent,
        red_door_open=door_combination[0],
        blue_door_open=door_combination[1],
        terminated=agent == spec.goal,
    )
    validate_state(spec, state)
    return state


@dataclass(frozen=True)
class StateExample:
    context: str
    state: WorldState
    sampling_role: str


def build_root_examples(
    root: ProbeRoot,
    *,
    position_counts: Counter[Position],
    rng: random.Random,
) -> tuple[StateExample, ...]:
    """Build six source-split states or eight stronger confirmation states."""

    split = root.split
    if split not in SPLIT_ORDER:
        raise ValueError(f"unknown root split: {split}")
    spec = root.world_spec
    ordinary = _ranked_ordinary_cells(
        spec,
        position_counts=position_counts,
        rng=rng,
    )
    examples = [
        StateExample(
            context="ordinary_cell",
            state=_state(spec, agent=position, door_combination=combination),
            sampling_role=f"ordinary_{index}_{int(combination[0])}{int(combination[1])}",
        )
        for index, (position, combination) in enumerate(
            zip(ordinary, DOOR_COMBINATIONS, strict=True)
        )
    ]

    offset = root.generation_index % 4
    red_combination = DOOR_COMBINATIONS[offset]
    blue_combination = DOOR_COMBINATIONS[(offset + 2) % 4]
    examples.extend(
        (
            StateExample(
                context="on_red_switch",
                state=_state(
                    spec,
                    agent=spec.red_switch,
                    door_combination=red_combination,
                ),
                sampling_role=(
                    f"red_switch_{int(red_combination[0])}"
                    f"{int(red_combination[1])}"
                ),
            ),
            StateExample(
                context="on_blue_switch",
                state=_state(
                    spec,
                    agent=spec.blue_switch,
                    door_combination=blue_combination,
                ),
                sampling_role=(
                    f"blue_switch_{int(blue_combination[0])}"
                    f"{int(blue_combination[1])}"
                ),
            ),
        )
    )

    if split == "probe_confirmation":
        parity = root.generation_index % 2
        examples.extend(
            (
                StateExample(
                    context="inside_open_red_door",
                    state=_state(
                        spec,
                        agent=spec.red_door,
                        door_combination=(True, bool(parity)),
                    ),
                    sampling_role=f"red_door_open_blue_{parity}",
                ),
                StateExample(
                    context="inside_open_blue_door",
                    state=_state(
                        spec,
                        agent=spec.blue_door,
                        door_combination=(bool(parity), True),
                    ),
                    sampling_role=f"blue_door_open_red_{parity}",
                ),
            )
        )

    expected = EXPECTED_SAMPLES_PER_ROOT[split]
    if len(examples) != expected:
        raise AssertionError("per-root sample count differs from contract")
    if len({example.state.agent for example in examples}) != expected:
        raise AssertionError("agent positions must be distinct within each root")
    if Counter(example.context for example in examples) != Counter(
        EXPECTED_CONTEXT_COUNTS[split]
    ):
        raise AssertionError("per-root context coverage differs from contract")
    return tuple(examples)


def _state_payload(state: WorldState) -> dict[str, Any]:
    return {
        "agent": list(state.agent),
        "red_door_open": state.red_door_open,
        "blue_door_open": state.blue_door_open,
        "terminated": state.terminated,
    }


def _audit_probe_rendered_state(
    spec: WorldSpec,
    state: WorldState,
    rgb: bytes,
    *,
    renderer: str,
    resolution: int,
) -> dict[str, Any]:
    """Audit a frame, including the legal agent-inside-open-door case.

    The shared renderer's stock audit deliberately estimates a door state from
    its center region.  When the yellow agent occupies an open door, the agent
    correctly covers that center, so the stock estimator calls it ambiguous.
    For those two confirmation contexts we instead verify:

    * the agent is recovered at the exact door cell;
    * symbolic validation proves that an occupied door is open;
    * the colored open-door frame remains visibly present;
    * the other, unoccupied door passes the stock center-region decoder.

    Every other state uses the unmodified stock audit.
    """

    if state.agent not in {spec.red_door, spec.blue_door}:
        return audit_rendered_state(
            oracle_spec_to_render_spec(spec),
            oracle_state_to_render_state(state),
            rgb,
            renderer=renderer,
            resolution=resolution,
        )

    validate_state(spec, state)
    render_spec = oracle_spec_to_render_spec(spec)
    render_state = oracle_state_to_render_state(state)
    agent = agent_position_report(rgb, resolution=resolution)
    if (agent["position"].row, agent["position"].col) != state.agent:
        raise ValueError("rendered agent position disagrees on occupied door")

    config = load_renderer_config()
    palette = config["palette"]
    scale = resolution // 448
    reports: dict[str, Any] = {}
    for color, oracle_position, is_open in (
        (RenderColor.RED, spec.red_door, state.red_door_open),
        (RenderColor.BLUE, spec.blue_door, state.blue_door_open),
    ):
        render_position = (
            render_spec.door_map[color]
        )
        if oracle_position == state.agent:
            if not is_open:
                raise ValueError("agent cannot occupy a closed door")
            door_pixels = exact_color_count_in_cell(
                rgb,
                position=render_position,
                resolution=resolution,
                color=tuple(palette[color.value]),
            )
            # The salient open frame has far more than this; the threshold only
            # establishes that the color-coded frame survives agent occlusion.
            if door_pixels < 400 * scale**2:
                raise ValueError("occupied open-door frame is not visible")
            reports[color.value] = {
                "state": "open",
                "audit_method": "visible_frame_with_agent_center_occlusion",
                "door_color_pixels": door_pixels,
            }
        else:
            report = door_region_report(
                rgb,
                position=render_position,
                color=color,
                renderer=renderer,
                resolution=resolution,
            )
            expected = "open" if is_open else "closed"
            if report["state"] != expected:
                raise ValueError("unoccupied door state disagrees")
            reports[color.value] = {
                **report,
                "audit_method": "stock_center_region",
            }
    if render_spec.switch_at(render_state.agent) is not None:
        # Defensive; a valid static spec keeps doors and switches distinct.
        report = switch_visibility_report(
            render_spec,
            color=render_spec.switch_at(render_state.agent),
            renderer=renderer,
            resolution=resolution,
        )
        if not report["pass"]:
            raise ValueError("occupied switch is not visible")
    return {
        "agent_position": list(state.agent),
        "agent_color_pixels": agent["agent_color_pixels"],
        "red_door": reports["red"],
        "blue_door": reports["blue"],
        "occupied_switch": None,
        "pass": True,
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
    temporary.replace(path)


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def materialize_split(
    *,
    experiment_root: str | Path,
    split: str,
    roots: Sequence[ProbeRoot],
    sampling_seed: int,
    resolution: int = RESOLUTION,
    renderer: str = RENDERER,
) -> dict[str, Any]:
    """Render and model-independently audit every frame in one split."""

    root_dir = Path(experiment_root)
    if not roots or any(root.split != split for root in roots):
        raise ValueError("empty or mixed-split root sequence")
    roots_path = root_dir / "data" / "roots" / f"{split}.jsonl"
    _write_jsonl(roots_path, (root.to_dict() for root in roots))

    position_counts: Counter[Position] = Counter()
    rows: list[dict[str, Any]] = []
    seen_pngs: set[str] = set()
    for root in roots:
        examples = build_root_examples(
            root,
            position_counts=position_counts,
            rng=random.Random(f"{sampling_seed}:{root.root_id}:examples"),
        )
        for example_index, example in enumerate(examples):
            observed = render_true_observation(
                root.world_spec,
                example.state,
                renderer=renderer,
                resolution=resolution,
            )
            audit = _audit_probe_rendered_state(
                root.world_spec,
                example.state,
                observed.raw_rgb,
                renderer=renderer,
                resolution=resolution,
            )
            if audit.get("pass") is not True:
                raise ValueError("renderer audit did not pass")
            decoded, width, height = decode_own_png_rgb(observed.png)
            if (
                decoded != observed.raw_rgb
                or width != resolution
                or height != resolution
            ):
                raise ValueError("PNG round trip differs from rendered RGB")
            sample_id = _sha256_bytes(observed.png)
            if sample_id in seen_pngs:
                raise ValueError(f"duplicate PNG within {split}: {sample_id}")
            seen_pngs.add(sample_id)
            image_path = (
                root_dir
                / "data"
                / "images"
                / split
                / sample_id[:2]
                / f"{sample_id}.png"
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if image_path.exists():
                if image_path.read_bytes() != observed.png:
                    raise ValueError(f"existing PNG bytes differ: {image_path}")
            else:
                image_path.write_bytes(observed.png)

            labels = true_seven_fields(root.world_spec, example.state)
            if tuple(labels) != LABEL_FIELDS:
                raise AssertionError("label fields differ from observer contract")
            position_counts[example.state.agent] += 1
            rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "root_id": root.root_id,
                    "orbit_hash": root.orbit_hash,
                    "context": example.context,
                    "image_path": _relative(image_path, root_dir),
                    "labels": labels,
                    "metadata": {
                        "example_index": example_index,
                        "sampling_role": example.sampling_role,
                        "state": _state_payload(example.state),
                        "renderer": renderer,
                        "resolution": resolution,
                        "pixel_sha256": _sha256_bytes(observed.raw_rgb),
                        "renderer_audit_pass": True,
                    },
                }
            )

    manifest_path = root_dir / "data" / "manifests" / f"{split}.jsonl"
    _write_jsonl(manifest_path, rows)
    return {
        "split": split,
        "roots": len(roots),
        "samples": len(rows),
        "samples_per_root": EXPECTED_SAMPLES_PER_ROOT[split],
        "renderer_audits": len(rows),
        "manifest_path": _relative(manifest_path, root_dir),
        "roots_path": _relative(roots_path, root_dir),
    }


def _validate_labels(labels: Any) -> None:
    if not isinstance(labels, Mapping) or set(labels) != set(LABEL_FIELDS):
        raise ValueError("labels must contain exactly the seven contract fields")
    for field in POSITION_LABELS:
        value = labels[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value < 49
        ):
            raise ValueError(f"invalid position label: {field}")
    for field in DOOR_LABELS:
        value = labels[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in {0, 1}
        ):
            raise ValueError(f"invalid door label: {field}")


def _expected_split_door_counts(split: str, roots: int) -> Counter[tuple[int, int]]:
    if roots % 4:
        raise ValueError("root count must be divisible by four for exact balance")
    if split in {"probe_train", "probe_selection"}:
        # Four ordinary images contribute one of each combination; the two
        # switch images also cycle uniformly over roots.
        return Counter({combination: roots * 6 // 4 for combination in DOOR_COMBINATIONS})
    if split == "probe_confirmation":
        result = Counter({combination: roots * 6 // 4 for combination in DOOR_COMBINATIONS})
        # Red-door frames: 10/11. Blue-door frames: 01/11.
        result[(True, False)] += roots // 2
        result[(True, True)] += roots // 2
        result[(False, True)] += roots // 2
        result[(True, True)] += roots // 2
        return result
    raise ValueError(f"unknown split: {split}")


def audit_dataset(
    *,
    experiment_root: str | Path,
    required_splits: Sequence[str],
    expected_root_counts: Mapping[str, int],
) -> dict[str, Any]:
    """Fail closed on leakage, denominator, shortcut, or render defects."""

    root_dir = Path(experiment_root)
    global_roots: dict[str, str] = {}
    global_orbits: dict[str, str] = {}
    global_pngs: dict[str, str] = {}
    split_reports: dict[str, Any] = {}

    for split in required_splits:
        roots_path = root_dir / "data" / "roots" / f"{split}.jsonl"
        manifest_path = root_dir / "data" / "manifests" / f"{split}.jsonl"
        root_rows = [row for _, row in _iter_jsonl(roots_path)]
        rows = [row for _, row in _iter_jsonl(manifest_path)]
        expected_roots = expected_root_counts[split]
        expected_samples = expected_roots * EXPECTED_SAMPLES_PER_ROOT[split]
        if len(root_rows) != expected_roots or len(rows) != expected_samples:
            raise ValueError(f"{split} fixed denominator differs")

        roots_by_id: dict[str, Mapping[str, Any]] = {}
        for root_row in root_rows:
            root_id = root_row.get("root_id")
            orbit_hash = root_row.get("orbit_hash")
            world = root_row.get("world_spec")
            if (
                not isinstance(root_id, str)
                or not isinstance(orbit_hash, str)
                or not isinstance(world, Mapping)
            ):
                raise ValueError(f"invalid root record in {split}")
            if root_id in roots_by_id:
                raise ValueError(f"duplicate root id within {split}")
            spec = world_spec_from_dict(world)
            spec.validate()
            if visual_orbit_hash(spec) != orbit_hash:
                raise ValueError(f"visual orbit mismatch for {root_id}")
            if root_row.get("full_orbit_hash") != canonical_orbit_hash(spec):
                raise ValueError(f"full orbit mismatch for {root_id}")
            previous = global_roots.setdefault(root_id, split)
            if previous != split:
                raise ValueError("root id crosses probe splits")
            previous = global_orbits.setdefault(orbit_hash, split)
            if previous != split:
                raise ValueError("visual orbit crosses probe splits")
            roots_by_id[root_id] = root_row

        by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        door_counts: Counter[tuple[int, int]] = Counter()
        context_counts: Counter[str] = Counter()
        for row in rows:
            if row.get("split") != split:
                raise ValueError("manifest split differs from its file")
            root_id = row.get("root_id")
            if root_id not in roots_by_id:
                raise ValueError("manifest references an unknown root")
            if row.get("orbit_hash") != roots_by_id[root_id]["orbit_hash"]:
                raise ValueError("manifest/root orbit differs")
            sample_id = row.get("sample_id")
            relative = row.get("image_path")
            if (
                not isinstance(sample_id, str)
                or len(sample_id) != 64
                or not isinstance(relative, str)
                or relative.startswith("/")
                or ".." in relative.split("/")
            ):
                raise ValueError("invalid sample identity or image path")
            image_path = root_dir / relative
            payload = image_path.read_bytes()
            if _sha256_bytes(payload) != sample_id:
                raise ValueError("PNG identity differs from bytes")
            previous = global_pngs.setdefault(sample_id, split)
            if previous != split:
                raise ValueError("identical PNG crosses probe splits")
            labels = row.get("labels")
            _validate_labels(labels)
            metadata = row.get("metadata")
            if (
                not isinstance(metadata, Mapping)
                or metadata.get("renderer_audit_pass") is not True
                or metadata.get("renderer") != RENDERER
                or metadata.get("resolution") != RESOLUTION
            ):
                raise ValueError("renderer audit metadata differs")
            rgb, width, height = decode_own_png_rgb(payload)
            if width != RESOLUTION or height != RESOLUTION:
                raise ValueError("PNG dimensions differ")
            if _sha256_bytes(rgb) != metadata.get("pixel_sha256"):
                raise ValueError("decoded RGB hash differs")
            by_root[str(root_id)].append(row)
            context_counts[str(row["context"])] += 1
            door_counts[
                (labels["red_door_state"], labels["blue_door_state"])
            ] += 1

        if set(by_root) != set(roots_by_id):
            raise ValueError("a root has no manifest samples")
        for root_id, root_rows_for_id in by_root.items():
            if len(root_rows_for_id) != EXPECTED_SAMPLES_PER_ROOT[split]:
                raise ValueError("per-root sample denominator differs")
            if Counter(str(row["context"]) for row in root_rows_for_id) != Counter(
                EXPECTED_CONTEXT_COUNTS[split]
            ):
                raise ValueError("per-root context coverage differs")
            agents = [row["labels"]["agent_position"] for row in root_rows_for_id]
            if len(set(agents)) != len(agents):
                raise ValueError("one static root repeats an agent position")
            red_switch = root_rows_for_id[0]["labels"]["red_switch_position"]
            blue_switch = root_rows_for_id[0]["labels"]["blue_switch_position"]
            if agents.count(red_switch) != 1 or agents.count(blue_switch) != 1:
                raise ValueError("switch-agent coverage differs")
            if split == "probe_confirmation":
                red_door = root_rows_for_id[0]["labels"]["red_door_position"]
                blue_door = root_rows_for_id[0]["labels"]["blue_door_position"]
                if agents.count(red_door) != 1 or agents.count(blue_door) != 1:
                    raise ValueError("door-cell confirmation coverage differs")

        expected_door_counts = _expected_split_door_counts(split, expected_roots)
        if door_counts != expected_door_counts:
            raise ValueError(f"{split} split-wide door balance differs")
        denominator = len(rows)
        red_hits = sum(
            row["labels"]["agent_position"]
            == row["labels"]["red_switch_position"]
            for row in rows
        )
        blue_hits = sum(
            row["labels"]["agent_position"]
            == row["labels"]["blue_switch_position"]
            for row in rows
        )
        expected_switch_rate = 1 / EXPECTED_SAMPLES_PER_ROOT[split]
        if red_hits / denominator != expected_switch_rate:
            raise ValueError("red-switch shortcut diagnostic differs")
        if blue_hits / denominator != expected_switch_rate:
            raise ValueError("blue-switch shortcut diagnostic differs")

        split_reports[split] = {
            "roots": len(root_rows),
            "samples": len(rows),
            "renderer_audits": len(rows),
            "context_counts": dict(sorted(context_counts.items())),
            "door_combination_counts": {
                f"{int(red)}{int(blue)}": count
                for (red, blue), count in sorted(door_counts.items())
            },
            "shortcut_diagnostics": {
                "always_red_switch": red_hits / denominator,
                "always_blue_switch": blue_hits / denominator,
                "agent_on_either_switch": (red_hits + blue_hits) / denominator,
            },
        }

    return {
        "valid": True,
        "required_splits": list(required_splits),
        "cross_split_root_overlap": 0,
        "cross_split_visual_orbit_overlap": 0,
        "cross_split_png_overlap": 0,
        "performance_gate": False,
        "splits": split_reports,
    }


def prepare_source_splits(
    *,
    experiment_root: str | Path,
    upstream_train_file: str | Path,
    upstream_dev_file: str | Path,
    config_path: str | Path,
) -> dict[str, Any]:
    """Prepare the fixed-size train and selection data before probe fitting."""

    contract = load_data_contract(config_path)
    train = load_upstream_static_roots(
        source_path=upstream_train_file,
        source_split="train",
        output_split="probe_train",
        expected_count=contract["root_counts"]["probe_train"],
    )
    selection = load_upstream_static_roots(
        source_path=upstream_dev_file,
        source_split="dev",
        output_split="probe_selection",
        expected_count=contract["root_counts"]["probe_selection"],
    )
    train_orbits = {root.orbit_hash for root in train}
    selection_orbits = {root.orbit_hash for root in selection}
    overlap = train_orbits & selection_orbits
    if overlap:
        raise ValueError(f"upstream train/selection share {len(overlap)} visual orbits")
    summaries = {
        "probe_train": materialize_split(
            experiment_root=experiment_root,
            split="probe_train",
            roots=train,
            sampling_seed=contract["seeds"]["probe_train"],
        ),
        "probe_selection": materialize_split(
            experiment_root=experiment_root,
            split="probe_selection",
            roots=selection,
            sampling_seed=contract["seeds"]["probe_selection"],
        ),
    }
    audit = audit_dataset(
        experiment_root=experiment_root,
        required_splits=("probe_train", "probe_selection"),
        expected_root_counts=contract["root_counts"],
    )
    result = {
        "schema_version": 1,
        "dataset_id": "switchdoor-balanced-state-probe-v2",
        "stage": "source_splits_before_probe_freeze",
        "data_contract": contract,
        "splits": summaries,
        "performance_gate": False,
        "audit": audit,
    }
    path = Path(experiment_root) / "data" / "source_split_summary.json"
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def prepare_confirmation_split(
    *,
    experiment_root: str | Path,
    forbidden_root_files: Iterable[str | Path],
    config_path: str | Path,
    freeze_manifest_path: str | Path,
) -> dict[str, Any]:
    """Create stronger structure-OOD confirmation after probe selection freeze."""

    root_dir = Path(experiment_root)
    contract = load_data_contract(config_path)
    # This is an information-isolation gate, not a performance gate.  Verify it
    # before reading/generating any confirmation root.
    freeze = verify_scientific_freeze(root_dir, freeze_manifest_path)
    count = contract["root_counts"]["probe_confirmation"]
    seed = contract["seeds"]["probe_confirmation"]
    existing = sorted((root_dir / "data" / "roots").glob("*.jsonl"))
    forbidden = load_forbidden_visual_orbits([*forbidden_root_files, *existing])
    roots = generate_confirmation_roots(
        count=count,
        seed=seed,
        forbidden_visual_orbits=forbidden,
    )
    summary = materialize_split(
        experiment_root=root_dir,
        split="probe_confirmation",
        roots=roots,
        sampling_seed=seed,
    )
    audit = audit_dataset(
        experiment_root=root_dir,
        required_splits=SPLIT_ORDER,
        expected_root_counts={
            **contract["root_counts"],
        },
    )
    result = {
        "schema_version": 1,
        "dataset_id": "switchdoor-balanced-state-probe-v2",
        "stage": "post_probe_selection_freeze_confirmation",
        "data_contract": contract,
        "scientific_freeze_bundle_sha256": freeze["bundle_sha256"],
        "split": summary,
        "performance_gate": False,
        "audit": audit,
    }
    path = root_dir / "data" / "confirmation_split_summary.json"
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    source = subparsers.add_parser("prepare-source")
    source.add_argument("--experiment-root", type=Path, required=True)
    source.add_argument("--upstream-train-file", type=Path, required=True)
    source.add_argument("--upstream-dev-file", type=Path, required=True)
    source.add_argument("--config", type=Path)

    confirmation = subparsers.add_parser("prepare-confirmation")
    confirmation.add_argument("--experiment-root", type=Path, required=True)
    confirmation.add_argument(
        "--forbidden-root-file",
        action="append",
        type=Path,
        default=[],
    )
    confirmation.add_argument("--config", type=Path)
    confirmation.add_argument("--freeze-manifest", type=Path, required=True)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--experiment-root", type=Path, required=True)
    audit.add_argument("--split", action="append", choices=SPLIT_ORDER, default=[])
    audit.add_argument("--config", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare-source":
        config_path = args.config or (
            args.experiment_root / "config" / "experiment.json"
        )
        result = prepare_source_splits(
            experiment_root=args.experiment_root,
            upstream_train_file=args.upstream_train_file,
            upstream_dev_file=args.upstream_dev_file,
            config_path=config_path,
        )
    elif args.command == "prepare-confirmation":
        config_path = args.config or (
            args.experiment_root / "config" / "experiment.json"
        )
        result = prepare_confirmation_split(
            experiment_root=args.experiment_root,
            forbidden_root_files=args.forbidden_root_file,
            config_path=config_path,
            freeze_manifest_path=args.freeze_manifest,
        )
    else:
        config_path = args.config or (
            args.experiment_root / "config" / "experiment.json"
        )
        contract = load_data_contract(config_path)
        splits = tuple(args.split) if args.split else SPLIT_ORDER
        result = audit_dataset(
            experiment_root=args.experiment_root,
            required_splits=splits,
            expected_root_counts=contract["root_counts"],
        )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
