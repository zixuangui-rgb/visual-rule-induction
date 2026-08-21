"""Fresh root generation and frozen Stage 1A history materialisation.

This module owns Stage 1B data identities and receipts, but delegates symbolic
physics, active-goal decisions, factual belief updates, and full dyad execution
to the Stage 1A reference package.  Model-facing extraction is fail-closed: an
event has exactly four public fields, while all geometry, target, exact-belief,
and replay-audit material remains outside that extractor.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from .bindings import (
    Stage1AModules,
    collect_stage1a_orbits,
    load_stage1a_config,
    stage1a_identity,
    stage1a_modules,
)
from .config import (
    PANELS,
    PREFIXES,
    PROTOCOL_ID,
    SPLITS,
    TARGETS,
    ContractError,
    factor_cells,
    file_sha256,
    panel_priors,
    parse_utc,
    probability_pair,
    scientific_config_sha256,
    scientific_implementation_sha256,
    split_root_count,
    split_roots_per_cell,
    stable_domain_seed,
    utc_now,
    value_sha256,
    write_json,
)
from .render_adapter import (
    RENDER_RESOLUTION,
    frame_content_id,
    frame_path,
    render_and_store,
    render_png,
    renderer_identity,
    verify_frame,
)


ROOT_SCHEMA_VERSION = "stage01b-root-v1"
HISTORY_SCHEMA_VERSION = "stage01b-frozen-history-v1"
MANIFEST_SCHEMA_VERSION = "stage01b-data-manifest-v1"
AUDIT_SCHEMA_VERSION = "stage01b-data-audit-v1"

MODEL_VISIBLE_EVENT_FIELDS = (
    "frame_id",
    "action_index",
    "status_index",
    "event_order",
)
STATUS_INDEX = {"CONTINUE": 0, "WIN": 1}
PREFIX_FIELDS = (
    "events",
    "length",
    "exact_belief",
    "decisive_event_index",
    "final_event_index",
)
HISTORY_FIELDS = (
    "protocol_id",
    "schema_version",
    "history_id",
    "panel",
    "split",
    "root_id",
    "dyad_id",
    "factor_cell",
    "p_green",
    "target",
    "target_weight_within_prior",
    "prior_variant_weight",
    "source_stage1a_row_id",
    "prefixes",
    "audit_events",
    "l2_snapshot",
)


def history_paths(base: str | Path | None = None) -> dict[str, Path]:
    """Return all logical Stage 1B data locations under an adaptable base."""

    root = Path(__file__).resolve().parents[2] if base is None else Path(base)
    data = root / "data"
    return {
        "base": root,
        "data": data,
        "roots": data / "roots",
        "histories": data / "histories",
        "frames": data / "frames",
        "audits": data / "audits",
        "manifest": data / "manifest.json",
    }


def roots_path(panel: str, split: str, *, base: str | Path | None = None) -> Path:
    _validate_partition_name(panel, split)
    return history_paths(base)["roots"] / f"{panel}__{split}.jsonl"


def histories_path(panel: str, split: str, *, base: str | Path | None = None) -> Path:
    _validate_partition_name(panel, split)
    return history_paths(base)["histories"] / f"{panel}__{split}.jsonl"


def _validate_partition_name(panel: str, split: str) -> None:
    if panel not in PANELS or split not in SPLITS:
        raise ContractError(f"unregistered Stage 1B partition: {panel}/{split}")


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        raise ContractError(f"missing JSONL artifact: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ContractError(f"invalid JSON at {path.name}:{line_number}") from error
            if not isinstance(value, dict):
                raise ContractError(f"non-object JSON row at {path.name}:{line_number}")
            yield value


def load_roots(
    panel: str,
    split: str,
    *,
    base: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load one frozen Stage 1B root bank."""

    return list(_iter_jsonl(roots_path(panel, split, base=base)))


def load_histories(
    panel: str,
    split: str,
    *,
    base: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load one frozen history bank."""

    return list(_iter_jsonl(histories_path(panel, split, base=base)))


def iter_histories(
    panel: str,
    split: str,
    *,
    base: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream one frozen history bank without changing its registered order."""

    yield from _iter_jsonl(histories_path(panel, split, base=base))


def _temporary_jsonl(destination: Path) -> tuple[TextIO, Path]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    return os.fdopen(descriptor, "w", encoding="utf-8"), Path(name)


def _write_row(handle: TextIO, row: Mapping[str, Any]) -> None:
    handle.write(
        json.dumps(
            dict(row),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
    handle.write("\n")


def _finish_temporary(handle: TextIO, temporary: Path, destination: Path) -> None:
    handle.flush()
    os.fsync(handle.fileno())
    handle.close()
    os.replace(temporary, destination)


def _remove_temporary(handle: TextIO | None, path: Path | None) -> None:
    if handle is not None and not handle.closed:
        handle.close()
    if path is not None and path.exists():
        path.unlink()


def _factor_schedule(
    config: Mapping[str, Any], roots_per_cell: int
) -> Iterator[tuple[str, str, str]]:
    for cell in factor_cells(config):
        for _ in range(roots_per_cell):
            yield cell


def _root_id(panel: str, split: str, levels: Sequence[Mapping[str, Any]]) -> str:
    return value_sha256(
        {
            "protocol_id": PROTOCOL_ID,
            "panel": panel,
            "split": split,
            "layout_ids": [str(level["layout_id"]) for level in levels],
        }
    )[:24]


def _read_existing_stage1b_orbits(
    *,
    base: str | Path | None,
    omit: frozenset[Path] = frozenset(),
    modules: Stage1AModules,
) -> set[str]:
    directory = history_paths(base)["roots"]
    result: set[str] = set()
    if not directory.is_dir():
        return result
    omitted = {path.resolve() for path in omit}
    for path in sorted(directory.glob("*.jsonl")):
        if path.resolve() in omitted:
            continue
        for row in _iter_jsonl(path):
            try:
                levels = row["levels"]
            except KeyError as error:
                raise ContractError(f"existing Stage 1B root lacks levels: {path.name}") from error
            for level in levels:
                layout = modules.env.layout_from_dict(level["layout"])
                observed = str(modules.env.layout_orbit_key(layout))
                if observed != str(level.get("layout_orbit_id")):
                    raise ContractError(f"existing Stage 1B orbit label changed: {path.name}")
                if observed in result:
                    raise ContractError("a D4 orbit is duplicated across existing Stage 1B banks")
                result.add(observed)
    return result


def _generate_roots(
    config: Mapping[str, Any],
    panel: str,
    split: str,
    *,
    roots_per_cell: int,
    excluded_orbits: set[str],
    modules: Stage1AModules,
) -> list[dict[str, Any]]:
    env = modules.env
    split_config = config["design"]["splits"][split]
    layout_config = config["design"]["layout"]
    ordering_priors = panel_priors(config, "prior_conditioned_goal_ordering")
    base_seed = stable_domain_seed(
        int(split_config["generation_seed"]),
        "stage1b-layout",
        panel,
        split,
        int(config["design"]["randomization"]["panel_seed"]),
    )
    rows: list[dict[str, Any]] = []
    cell_indices: Counter[tuple[str, str, str]] = Counter()
    for topology, probe_cost, button_position in _factor_schedule(config, roots_per_cell):
        cell = (topology, probe_cost, button_position)
        cell_index = cell_indices[cell]
        cell_indices[cell] += 1
        layouts = []
        levels = []
        for level_index in (1, 2):
            rng = random.Random(
                stable_domain_seed(
                    base_seed,
                    topology,
                    probe_cost,
                    button_position,
                    cell_index,
                    level_index,
                )
            )
            layout = env.sample_layout(
                rng,
                topology=topology,
                probe_cost=probe_cost,
                button_position=button_position,
                minimum_oracle_actions=int(layout_config["oracle_action_range_per_level"][0]),
                maximum_oracle_actions=int(layout_config["oracle_action_range_per_level"][1]),
                maximum_extra_walls=int(layout_config["maximum_extra_walls"]),
                excluded_orbits=excluded_orbits,
                required_reversal_priors=(
                    ordering_priors
                    if layout_config["require_context_independent_reversal_feasible_band"]
                    else None
                ),
                minimum_unique_teacher_gap=float(
                    layout_config["minimum_unique_teacher_expected_cost_gap"]
                ),
            )
            orbit_id = str(env.layout_orbit_key(layout))
            if orbit_id in excluded_orbits:
                raise ContractError("Stage 1A sampler returned an excluded D4 orbit")
            excluded_orbits.add(orbit_id)
            layouts.append(layout)
            levels.append(
                {
                    "level_index": level_index,
                    "layout": env.layout_to_dict(layout),
                    "layout_id": str(env.layout_id(layout)),
                    "layout_orbit_id": orbit_id,
                    "audit": env.audit_layout(
                        layout,
                        maximum_extra_walls=int(layout_config["maximum_extra_walls"]),
                    ),
                    "eligibility_audit": env.reversal_feasible_band_audit(
                        layout,
                        ordering_priors,
                        minimum_unique_teacher_gap=float(
                            layout_config["minimum_unique_teacher_expected_cost_gap"]
                        ),
                    ),
                }
            )
        root_id = _root_id(panel, split, levels)
        cap = max(
            int(
                env.try_both_action_cap(
                    layout, multiplier=int(layout_config["action_cap_multiplier"])
                )
            )
            for layout in layouts
        )
        rows.append(
            {
                "protocol_id": PROTOCOL_ID,
                "schema_version": ROOT_SCHEMA_VERSION,
                "panel": panel,
                "split": split,
                "root_id": root_id,
                "dyad_id": root_id,
                "factor_cell": {
                    "topology": topology,
                    "probe_cost_direction": probe_cost,
                    "button_position": button_position,
                },
                "priors_p_green": list(panel_priors(config, panel)),
                "target_twins": list(TARGETS),
                "levels": levels,
                "shared_per_level_action_cap": cap,
            }
        )
    return rows


def _history_id(root: Mapping[str, Any], p_green: float, target: str) -> str:
    return value_sha256(
        [
            PROTOCOL_ID,
            root["panel"],
            root["split"],
            root["root_id"],
            float(p_green),
            target,
            "active_goal_main",
        ]
    )[:32]


def _frame_for_state(
    frames_directory: Path | None,
    layout: Mapping[str, Any],
    state: Mapping[str, Any],
    *,
    v33_source_root: str | Path | None,
    memo: dict[tuple[str, bytes], str],
) -> str:
    layout_key = str(value_sha256(layout))
    state_key = json.dumps(
        state, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    key = (layout_key, state_key)
    if key in memo:
        return memo[key]
    if frames_directory is None:
        identity = frame_content_id(
            render_png(
                layout,
                state,
                resolution=RENDER_RESOLUTION,
                source_root=v33_source_root,
            )
        )
    else:
        identity = render_and_store(
            frames_directory, layout, state, source_root=v33_source_root
        )
    memo[key] = identity
    return identity


def _build_history_row(
    config: Mapping[str, Any],
    root: Mapping[str, Any],
    *,
    p_green: float,
    target: str,
    stage1a_config: Mapping[str, Any],
    modules: Stage1AModules,
    frames_directory: Path | None,
    v33_source_root: str | Path | None,
    frame_memo: dict[tuple[str, bytes], str],
) -> dict[str, Any]:
    source = modules.runner.run_dyad_row(
        stage1a_config,
        root,
        arm="active_goal_main",
        target=target,
        p_green=float(p_green),
    )
    if (
        source.get("arm") != "active_goal_main"
        or source.get("root_id") != root.get("root_id")
        or len(source.get("levels", ())) != 2
    ):
        raise ContractError("Stage 1A runner returned the wrong source row identity")
    l1, l2 = source["levels"]
    if not l1.get("success") or not l2.get("success"):
        raise ContractError("registered active_goal_main source exhausted the root action cap")
    trace = l1.get("trace")
    if not isinstance(trace, list) or not trace:
        raise ContractError("Stage 1A L1 source trace is empty")
    layout = root["levels"][0]["layout"]
    events: list[dict[str, Any]] = []
    audit_events: list[dict[str, Any]] = []
    decisive_index: int | None = None
    for event_order, source_event in enumerate(trace):
        if source_event.get("real") is not True:
            raise ContractError("a non-real event entered the frozen Stage 1A history")
        status = str(source_event.get("status"))
        action_name = str(source_event.get("action"))
        if status not in STATUS_INDEX:
            raise ContractError("Stage 1A emitted an unregistered factual status")
        try:
            action_index = int(modules.env.Action[action_name])
        except (KeyError, ValueError) as error:
            raise ContractError("Stage 1A emitted an unregistered primitive action") from error
        state_after = source_event.get("state_after")
        if not isinstance(state_after, Mapping):
            raise ContractError("Stage 1A source event lacks a public successor state")
        identity = _frame_for_state(
            frames_directory,
            layout,
            dict(state_after),
            v33_source_root=v33_source_root,
            memo=frame_memo,
        )
        events.append(
            {
                "frame_id": identity,
                "action_index": action_index,
                "status_index": STATUS_INDEX[status],
                "event_order": event_order,
            }
        )
        audit_events.append(
            {
                "event_order": event_order,
                "reached_goal": source_event.get("reached_goal"),
                "event_kind": source_event.get("event_kind"),
                "status": status,
                "state_before": source_event.get("state_before"),
                "state_after": source_event.get("state_after"),
            }
        )
        if source_event.get("reached_goal") is not None and decisive_index is None:
            decisive_index = event_order
    if decisive_index is None:
        raise ContractError("frozen L1 history has no factual goal-entry event")
    if events[-1]["status_index"] != STATUS_INDEX["WIN"]:
        raise ContractError("P3 must end at the factual L1 WIN event")

    p2_belief = probability_pair(
        trace[decisive_index]["belief_after"], name="P2 exact belief"
    )
    p3_belief = probability_pair(l1["belief_final"], name="P3 exact belief")
    expected_belief = (1.0, 0.0) if target == "green" else (0.0, 1.0)
    if p2_belief != expected_belief or p3_belief != expected_belief:
        raise ContractError("factual Stage 1A goal feedback did not resolve the target")
    if probability_pair(l2["belief_initial"], name="L2 carried belief") != p3_belief:
        raise ContractError("Stage 1A L2 did not carry the frozen L1 posterior")

    p2_events = [dict(event) for event in events[: decisive_index + 1]]
    p3_events = [dict(event) for event in events]
    prior = (float(p_green), 1.0 - float(p_green))
    initial_state = modules.env.state_to_dict(
        modules.env.initial_state(modules.env.layout_from_dict(root["levels"][1]["layout"]))
    )
    if not l2.get("trace") or l2["trace"][0].get("state_before") != initial_state:
        raise ContractError("Stage 1A L2 reference does not start at the fresh public state")
    return {
        "protocol_id": PROTOCOL_ID,
        "schema_version": HISTORY_SCHEMA_VERSION,
        "history_id": _history_id(root, p_green, target),
        "panel": root["panel"],
        "split": root["split"],
        "root_id": root["root_id"],
        "dyad_id": root["dyad_id"],
        "factor_cell": root["factor_cell"],
        "p_green": float(p_green),
        "target": target,
        "target_weight_within_prior": (
            float(p_green) if target == "green" else 1.0 - float(p_green)
        ),
        "prior_variant_weight": 1.0 / len(root["priors_p_green"]),
        "source_stage1a_row_id": source["row_id"],
        "prefixes": {
            "p2_causal_cut": {
                "events": p2_events,
                "length": len(p2_events),
                "exact_belief": list(p2_belief),
                "decisive_event_index": decisive_index,
                "final_event_index": decisive_index,
            },
            "p3_l2_start_full": {
                "events": p3_events,
                "length": len(p3_events),
                "exact_belief": list(p3_belief),
                "decisive_event_index": decisive_index,
                "final_event_index": len(p3_events) - 1,
            },
        },
        "audit_events": audit_events,
        "l2_snapshot": {
            "layout": root["levels"][1]["layout"],
            "layout_id": root["levels"][1]["layout_id"],
            "public_state": initial_state,
            "exact_belief": list(p3_belief),
            "prior": list(prior),
            "action_cap": int(root["shared_per_level_action_cap"]),
            "stage1a_reference": l2,
        },
    }


def validate_model_visible_event(event: Mapping[str, Any], *, order: int | None = None) -> None:
    """Validate the exact four-field event whitelist and primitive domains."""

    if set(event) != set(MODEL_VISIBLE_EVENT_FIELDS):
        raise ContractError(
            "model-visible event fields differ from the registered whitelist: "
            f"{sorted(set(event) ^ set(MODEL_VISIBLE_EVENT_FIELDS))}"
        )
    frame_id = event["frame_id"]
    if (
        not isinstance(frame_id, str)
        or len(frame_id) != 64
        or any(character not in "0123456789abcdef" for character in frame_id)
    ):
        raise ContractError("model-visible frame_id is not a content SHA-256")
    if isinstance(event["action_index"], bool) or int(event["action_index"]) not in range(5):
        raise ContractError("model-visible action_index lies outside [0, 4]")
    if isinstance(event["status_index"], bool) or int(event["status_index"]) not in (0, 1):
        raise ContractError("model-visible status_index lies outside {0, 1}")
    if isinstance(event["event_order"], bool) or int(event["event_order"]) < 0:
        raise ContractError("model-visible event_order must be a non-negative integer")
    if order is not None and int(event["event_order"]) != order:
        raise ContractError("model-visible event_order is not contiguous")


def model_visible_prefix(
    history: Mapping[str, Any], prefix: str = "p3_l2_start_full"
) -> dict[str, Any]:
    """Return only ordered public events and valid length for reader input.

    This is the sole supported history-to-model boundary.  It intentionally
    cannot return target, IDs, geometry, exact belief, audit events, future
    suffixes, oracle costs, or scorer output.
    """

    if prefix not in PREFIXES:
        raise ContractError(f"unregistered prefix view: {prefix}")
    prefixes = history.get("prefixes")
    if not isinstance(prefixes, Mapping) or set(prefixes) != set(PREFIXES):
        raise ContractError("history prefix registry differs from P2/P3")
    value = prefixes[prefix]
    if not isinstance(value, Mapping) or set(value) != set(PREFIX_FIELDS):
        raise ContractError("prefix schema changed")
    events = value["events"]
    if not isinstance(events, list) or not events:
        raise ContractError("model-visible prefix must contain real events")
    if int(value["length"]) != len(events):
        raise ContractError("prefix length does not match its events")
    result_events = []
    for order, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise ContractError("model-visible event must be an object")
        validate_model_visible_event(event, order=order)
        result_events.append({field: event[field] for field in MODEL_VISIBLE_EVENT_FIELDS})
    return {"events": result_events, "length": len(result_events)}


def _validate_freeze_receipt(
    path: str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ContractError(f"missing reader freeze receipt: {source}")
    with source.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ContractError("reader freeze receipt must be a JSON object")
    required = {
        "protocol_id",
        "config_sha256",
        "scientific_implementation_sha256",
        "frozen_at_utc",
        "upstream_v33_grid",
        "reader_checkpoint_grid",
        "calibration_receipts",
        "confirmation_generated_or_read",
        "confirmation_opened_at_utc",
        "freeze_receipt_sha256",
    }
    if not required <= set(value):
        raise ContractError(f"reader freeze receipt lacks: {sorted(required - set(value))}")
    if value["protocol_id"] != PROTOCOL_ID:
        raise ContractError("reader freeze receipt protocol identity mismatch")
    if value["config_sha256"] != scientific_config_sha256(config):
        raise ContractError("reader freeze receipt config identity mismatch")
    if value["scientific_implementation_sha256"] != scientific_implementation_sha256():
        raise ContractError("reader freeze receipt scientific implementation changed")
    payload = {key: item for key, item in value.items() if key != "freeze_receipt_sha256"}
    if value["freeze_receipt_sha256"] != value_sha256(payload):
        raise ContractError("reader freeze receipt self-hash mismatch")
    frozen_at = parse_utc(value["frozen_at_utc"], name="freeze receipt frozen_at_utc")
    if value["confirmation_generated_or_read"] is not True:
        raise ContractError("formal confirmation receipt has not been atomically opened")
    opened_at = parse_utc(
        value["confirmation_opened_at_utc"],
        name="freeze receipt confirmation_opened_at_utc",
    )
    if opened_at <= frozen_at:
        raise ContractError("confirmation opening did not occur strictly after reader freeze")
    value = dict(value)
    value["receipt_file_sha256"] = file_sha256(source)
    return value


def _validate_generation_freshness(
    *,
    split: str,
    formal: bool,
    freeze_receipt: str | Path | None,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    started_at = utc_now()
    if split != "confirmation":
        if freeze_receipt is not None:
            raise ContractError("train/selection preparation must not bind a reader freeze receipt")
        return None, started_at
    if not formal and freeze_receipt is None:
        return None, started_at
    if freeze_receipt is None:
        raise ContractError("formal confirmation roots require the global reader freeze receipt")
    receipt = _validate_freeze_receipt(freeze_receipt, config)
    generation_start = parse_utc(started_at, name="confirmation generation start")
    frozen_at = parse_utc(
        receipt["frozen_at_utc"], name="freeze receipt frozen_at_utc"
    )
    opened_at = parse_utc(
        receipt["confirmation_opened_at_utc"],
        name="freeze receipt confirmation_opened_at_utc",
    )
    if generation_start <= frozen_at or generation_start <= opened_at:
        raise ContractError(
            "confirmation generation did not begin strictly after freeze and one-shot opening"
        )
    return receipt, started_at


def generate_partition(
    config: Mapping[str, Any],
    panel: str,
    split: str,
    *,
    stage1a_base: str | Path,
    base: str | Path | None = None,
    roots_per_cell_override: int | None = None,
    force: bool = False,
    freeze_receipt: str | Path | None = None,
    v33_source_root: str | Path | None = None,
    _stage1a_orbits: set[str] | None = None,
) -> dict[str, Any]:
    """Generate one balanced fresh root bank and its frozen L1 histories."""

    _validate_partition_name(panel, split)
    formal = roots_per_cell_override is None
    roots_per_cell = (
        split_roots_per_cell(config, split)
        if roots_per_cell_override is None
        else int(roots_per_cell_override)
    )
    if roots_per_cell <= 0:
        raise ContractError("roots_per_cell_override must be positive")
    root_destination = roots_path(panel, split, base=base)
    history_destination = histories_path(panel, split, base=base)
    if formal and split == "confirmation" and (
        root_destination.exists() or history_destination.exists()
    ):
        raise ContractError(
            "formal confirmation already exists; never overwrite or selectively replenish it"
        )
    if (root_destination.exists() or history_destination.exists()) and not force:
        raise ContractError(
            "partition artifacts exist; pass --force only for non-opened preparation: "
            f"{panel}/{split}"
        )
    receipt, generation_started_at = _validate_generation_freshness(
        split=split,
        formal=formal,
        freeze_receipt=freeze_receipt,
        config=config,
    )
    modules = stage1a_modules(stage1a_base)
    stage1a_config = load_stage1a_config(stage1a_base)
    stage1a_orbits = (
        collect_stage1a_orbits(stage1a_base, require_audited=formal)
        if _stage1a_orbits is None
        else set(_stage1a_orbits)
    )
    omitted = (
        frozenset({root_destination})
        if force and split != "confirmation"
        else frozenset()
    )
    existing_stage1b = _read_existing_stage1b_orbits(
        base=base, omit=omitted, modules=modules
    )
    overlap = stage1a_orbits & existing_stage1b
    if overlap:
        raise ContractError("an existing Stage 1B bank overlaps an audited Stage 1A D4 orbit")
    excluded = set(stage1a_orbits | existing_stage1b)
    roots = _generate_roots(
        config,
        panel,
        split,
        roots_per_cell=roots_per_cell,
        excluded_orbits=excluded,
        modules=modules,
    )

    root_handle: TextIO | None = None
    history_handle: TextIO | None = None
    root_temporary: Path | None = None
    history_temporary: Path | None = None
    frame_memo: dict[tuple[str, bytes], str] = {}
    history_count = 0
    try:
        root_handle, root_temporary = _temporary_jsonl(root_destination)
        for root in roots:
            _write_row(root_handle, root)
        history_handle, history_temporary = _temporary_jsonl(history_destination)
        for root in roots:
            for p_green in root["priors_p_green"]:
                for target in TARGETS:
                    history = _build_history_row(
                        config,
                        root,
                        p_green=float(p_green),
                        target=target,
                        stage1a_config=stage1a_config,
                        modules=modules,
                        frames_directory=history_paths(base)["frames"],
                        v33_source_root=v33_source_root,
                        frame_memo=frame_memo,
                    )
                    _write_row(history_handle, history)
                    history_count += 1
        _finish_temporary(root_handle, root_temporary, root_destination)
        root_handle = None
        root_temporary = None
        _finish_temporary(history_handle, history_temporary, history_destination)
        history_handle = None
        history_temporary = None
    finally:
        _remove_temporary(root_handle, root_temporary)
        _remove_temporary(history_handle, history_temporary)

    generated_at = utc_now()
    partition_receipt: dict[str, Any] = {
        "panel": panel,
        "split": split,
        "formal": formal,
        "root_dyads": len(roots),
        "roots_per_factor_cell": roots_per_cell,
        "histories": history_count,
        "root_bank": str(root_destination.relative_to(history_paths(base)["base"])),
        "root_bank_sha256": file_sha256(root_destination),
        "history_bank": str(history_destination.relative_to(history_paths(base)["base"])),
        "history_bank_sha256": file_sha256(history_destination),
        "unique_frames_referenced_during_generation": len(set(frame_memo.values())),
        "config_sha256": scientific_config_sha256(config),
        "stage1a_identity": stage1a_identity(stage1a_base),
        "stage1a_excluded_orbit_count": len(stage1a_orbits),
        "stage1a_excluded_orbits_sha256": value_sha256(sorted(stage1a_orbits)),
        "renderer_identity": renderer_identity(v33_source_root),
        "generation_started_at_utc": generation_started_at,
        "generated_at_utc": generated_at,
    }
    if receipt is not None:
        partition_receipt["reader_freeze"] = {
            "frozen_at_utc": receipt["frozen_at_utc"],
            "confirmation_opened_at_utc": receipt["confirmation_opened_at_utc"],
            "freeze_receipt_sha256": receipt["freeze_receipt_sha256"],
            "receipt_file_sha256": receipt["receipt_file_sha256"],
            "generated_strictly_after_freeze": True,
            "generated_strictly_after_opening": True,
        }
    return partition_receipt


def _load_manifest(base: str | Path | None = None) -> dict[str, Any]:
    path = history_paths(base)["manifest"]
    if not path.is_file():
        raise ContractError(f"missing Stage 1B data manifest: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ContractError("Stage 1B data manifest must be a JSON object")
    return value


def generate_data(
    config: Mapping[str, Any],
    *,
    stage1a_base: str | Path,
    base: str | Path | None = None,
    panels: Sequence[str] = PANELS,
    splits: Sequence[str] = SPLITS,
    roots_per_cell_override: int | None = None,
    force: bool = False,
    freeze_receipt: str | Path | None = None,
    v33_source_root: str | Path | None = None,
) -> dict[str, Any]:
    """Generate requested partitions and atomically update their manifest receipts."""

    if "confirmation" in splits and len(tuple(splits)) != 1:
        raise ContractError("confirmation must be prepared in a separate post-freeze invocation")
    for panel in panels:
        if panel not in PANELS:
            raise ContractError(f"unregistered panel: {panel}")
    for split in splits:
        if split not in SPLITS:
            raise ContractError(f"unregistered split: {split}")
    formal = roots_per_cell_override is None
    stage1a_orbits = collect_stage1a_orbits(stage1a_base, require_audited=formal)
    receipts = [
        generate_partition(
            config,
            panel,
            split,
            stage1a_base=stage1a_base,
            base=base,
            roots_per_cell_override=roots_per_cell_override,
            force=force,
            freeze_receipt=freeze_receipt,
            v33_source_root=v33_source_root,
            _stage1a_orbits=stage1a_orbits,
        )
        for split in splits
        for panel in panels
    ]
    manifest_path = history_paths(base)["manifest"]
    existing: dict[str, Any] = {}
    if manifest_path.is_file():
        candidate = _load_manifest(base)
        if candidate.get("config_sha256") != scientific_config_sha256(config):
            raise ContractError("existing Stage 1B manifest belongs to another config")
        existing = candidate
    merged = {
        (str(entry["panel"]), str(entry["split"])): entry
        for entry in existing.get("partitions", [])
        if isinstance(entry, Mapping) and "panel" in entry and "split" in entry
    }
    merged.update({(entry["panel"], entry["split"]): entry for entry in receipts})
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "config_sha256": scientific_config_sha256(config),
        "formal": all(bool(entry.get("formal")) for entry in merged.values()),
        "complete": set(merged) == {(panel, split) for panel in PANELS for split in SPLITS},
        "stage1a_identity": stage1a_identity(stage1a_base),
        "partitions": [merged[key] for key in sorted(merged)],
        "updated_at_utc": utc_now(),
    }
    write_json(manifest_path, manifest)
    return manifest


def _verify_root(
    config: Mapping[str, Any],
    root: Mapping[str, Any],
    *,
    panel: str,
    split: str,
    modules: Stage1AModules,
) -> set[str]:
    if root.get("protocol_id") != PROTOCOL_ID or root.get("schema_version") != ROOT_SCHEMA_VERSION:
        raise ContractError("root protocol/schema identity mismatch")
    if root.get("panel") != panel or root.get("split") != split:
        raise ContractError("root partition identity mismatch")
    if root.get("root_id") != root.get("dyad_id"):
        raise ContractError("root_id and dyad_id must be identical")
    if "target" in root or "true_target" in root:
        raise ContractError("private target leaked into a root bank")
    if tuple(float(value) for value in root.get("priors_p_green", ())) != panel_priors(
        config, panel
    ):
        raise ContractError("root prior variants differ from its panel")
    if tuple(root.get("target_twins", ())) != TARGETS:
        raise ContractError("root target twins changed")
    levels = root.get("levels")
    if not isinstance(levels, list) or len(levels) != 2:
        raise ContractError("a root must contain exactly L1 and L2")
    if root.get("root_id") != _root_id(panel, split, levels):
        raise ContractError("root_id is not bound to its two layouts")
    env = modules.env
    layout_config = config["design"]["layout"]
    orbits: set[str] = set()
    recomputed_cap = 0
    for expected_index, level in enumerate(levels, start=1):
        if int(level.get("level_index", -1)) != expected_index:
            raise ContractError("level ordering changed")
        layout = env.layout_from_dict(level["layout"])
        if str(env.layout_id(layout)) != str(level.get("layout_id")):
            raise ContractError("layout_id changed")
        orbit = str(env.layout_orbit_key(layout))
        if orbit != str(level.get("layout_orbit_id")) or orbit in orbits:
            raise ContractError("root contains a duplicate or incorrect D4 orbit")
        orbits.add(orbit)
        audit = env.audit_layout(
            layout, maximum_extra_walls=int(layout_config["maximum_extra_walls"])
        )
        if audit != level.get("audit"):
            raise ContractError("serialized layout audit changed")
        factor = root["factor_cell"]
        if (
            layout.topology != factor["topology"]
            or audit["probe_cost_direction"] != factor["probe_cost_direction"]
            or audit["button_position"] != factor["button_position"]
        ):
            raise ContractError("layout no longer belongs to its registered factor cell")
        eligibility = env.reversal_feasible_band_audit(
            layout,
            panel_priors(config, "prior_conditioned_goal_ordering"),
            minimum_unique_teacher_gap=float(
                layout_config["minimum_unique_teacher_expected_cost_gap"]
            ),
        )
        if eligibility != level.get("eligibility_audit") or not eligibility.get("eligible"):
            raise ContractError("layout is outside the registered reversal-feasible band")
        recomputed_cap = max(
            recomputed_cap,
            int(
                env.try_both_action_cap(
                    layout, multiplier=int(layout_config["action_cap_multiplier"])
                )
            ),
        )
    if recomputed_cap != int(root.get("shared_per_level_action_cap", -1)):
        raise ContractError("shared root action cap changed")
    return orbits


def _validate_history_schema(history: Mapping[str, Any]) -> None:
    if set(history) != set(HISTORY_FIELDS):
        raise ContractError(
            f"history top-level schema changed: {sorted(set(history) ^ set(HISTORY_FIELDS))}"
        )
    if (
        history.get("protocol_id") != PROTOCOL_ID
        or history.get("schema_version") != HISTORY_SCHEMA_VERSION
    ):
        raise ContractError("history protocol/schema identity mismatch")
    if history.get("root_id") != history.get("dyad_id"):
        raise ContractError("history root_id and dyad_id differ")
    p2 = model_visible_prefix(history, "p2_causal_cut")
    p3 = model_visible_prefix(history, "p3_l2_start_full")
    if p2["events"] != p3["events"][: p2["length"]]:
        raise ContractError("P2 is not a byte-identical causal prefix of P3")
    prefixes = history["prefixes"]
    p2_metadata = prefixes["p2_causal_cut"]
    p3_metadata = prefixes["p3_l2_start_full"]
    decisive = int(p3_metadata["decisive_event_index"])
    if (
        int(p2_metadata["decisive_event_index"]) != decisive
        or int(p2_metadata["final_event_index"]) != decisive
        or int(p2_metadata["length"]) != decisive + 1
        or int(p3_metadata["final_event_index"]) != int(p3_metadata["length"]) - 1
    ):
        raise ContractError("P2/P3 causal indices changed")
    if p3["events"][-1]["status_index"] != STATUS_INDEX["WIN"]:
        raise ContractError("P3 no longer ends at factual WIN")
    audit_events = history.get("audit_events")
    if not isinstance(audit_events, list) or len(audit_events) != p3["length"]:
        raise ContractError("audit events do not pair one-to-one with P3")
    expected_audit_keys = {
        "event_order",
        "reached_goal",
        "event_kind",
        "status",
        "state_before",
        "state_after",
    }
    for order, event in enumerate(audit_events):
        if not isinstance(event, Mapping) or set(event) != expected_audit_keys:
            raise ContractError("audit event schema changed")
        if int(event["event_order"]) != order:
            raise ContractError("audit event order changed")
    if audit_events[decisive]["reached_goal"] is None:
        raise ContractError("decisive event is not a factual goal entry")
    if any(event["reached_goal"] is not None for event in audit_events[:decisive]):
        raise ContractError("P2 cut occurs after an earlier goal entry")
    target = str(history.get("target"))
    expected = (1.0, 0.0) if target == "green" else (0.0, 1.0)
    if target not in TARGETS:
        raise ContractError("history target is outside the registered twins")
    if (
        probability_pair(p2_metadata["exact_belief"], name="P2 exact belief") != expected
        or probability_pair(p3_metadata["exact_belief"], name="P3 exact belief") != expected
    ):
        raise ContractError("history exact belief disagrees with factual feedback")
    snapshot = history.get("l2_snapshot")
    expected_snapshot_keys = {
        "layout",
        "layout_id",
        "public_state",
        "exact_belief",
        "prior",
        "action_cap",
        "stage1a_reference",
    }
    if not isinstance(snapshot, Mapping) or set(snapshot) != expected_snapshot_keys:
        raise ContractError("L2 snapshot schema changed")
    if probability_pair(snapshot["exact_belief"], name="L2 exact belief") != expected:
        raise ContractError("L2 snapshot exact belief changed")
    probability_pair(snapshot["prior"], name="L2 prior")


def verify_partition(
    config: Mapping[str, Any],
    panel: str,
    split: str,
    *,
    stage1a_base: str | Path,
    base: str | Path | None = None,
    expect_formal: bool = True,
    v33_source_root: str | Path | None = None,
) -> dict[str, Any]:
    """Replay the frozen source construction and verify one complete partition."""

    _validate_partition_name(panel, split)
    roots = load_roots(panel, split, base=base)
    histories = load_histories(panel, split, base=base)
    if not roots or not histories:
        raise ContractError(f"empty Stage 1B partition: {panel}/{split}")
    if expect_formal and len(roots) != split_root_count(config, split):
        raise ContractError(f"formal root denominator changed for {panel}/{split}")
    counts = Counter(
        (
            root["factor_cell"]["topology"],
            root["factor_cell"]["probe_cost_direction"],
            root["factor_cell"]["button_position"],
        )
        for root in roots
    )
    if set(counts) != set(factor_cells(config)) or len(set(counts.values())) != 1:
        raise ContractError("root bank is not exactly balanced over 36 cells")
    if expect_formal and set(counts.values()) != {split_roots_per_cell(config, split)}:
        raise ContractError("formal per-cell root count changed")
    if len({str(root.get("root_id")) for root in roots}) != len(roots):
        raise ContractError("duplicate root_id in a Stage 1B bank")

    modules = stage1a_modules(stage1a_base)
    root_by_id: dict[str, Mapping[str, Any]] = {}
    partition_orbits: set[str] = set()
    for root in roots:
        orbits = _verify_root(
            config, root, panel=panel, split=split, modules=modules
        )
        if partition_orbits & orbits:
            raise ContractError("D4 orbit repeats within a Stage 1B partition")
        partition_orbits.update(orbits)
        root_by_id[str(root["root_id"])] = root

    expected_histories = len(roots) * len(panel_priors(config, panel)) * len(TARGETS)
    if len(histories) != expected_histories:
        raise ContractError(
            f"history denominator changed: expected {expected_histories}, got {len(histories)}"
        )
    observed_keys: set[tuple[str, float, str]] = set()
    observed_ids: set[str] = set()
    stage1a_config = load_stage1a_config(stage1a_base)
    frame_memo: dict[tuple[str, bytes], str] = {}
    referenced_frames: set[str] = set()
    for history in histories:
        _validate_history_schema(history)
        if history["panel"] != panel or history["split"] != split:
            raise ContractError("history partition label changed")
        root_id = str(history["root_id"])
        root = root_by_id.get(root_id)
        if root is None:
            raise ContractError("history references a root outside its bank")
        p_green = float(history["p_green"])
        target = str(history["target"])
        key = (root_id, p_green, target)
        if key in observed_keys or str(history["history_id"]) in observed_ids:
            raise ContractError("duplicate history identity")
        observed_keys.add(key)
        observed_ids.add(str(history["history_id"]))
        if p_green not in panel_priors(config, panel):
            raise ContractError("history uses an unregistered prior")
        if history["factor_cell"] != root["factor_cell"]:
            raise ContractError("history factor cell differs from its root")
        expected = _build_history_row(
            config,
            root,
            p_green=p_green,
            target=target,
            stage1a_config=stage1a_config,
            modules=modules,
            frames_directory=None,
            v33_source_root=v33_source_root,
            frame_memo=frame_memo,
        )
        if value_sha256(expected) != value_sha256(history):
            raise ContractError("frozen history differs from a fresh Stage 1A source replay")
        for prefix in PREFIXES:
            referenced_frames.update(
                event["frame_id"] for event in history["prefixes"][prefix]["events"]
            )
        snapshot = history["l2_snapshot"]
        if (
            snapshot["layout"] != root["levels"][1]["layout"]
            or snapshot["layout_id"] != root["levels"][1]["layout_id"]
            or int(snapshot["action_cap"]) != int(root["shared_per_level_action_cap"])
        ):
            raise ContractError("L2 snapshot differs from its frozen root")
    frames_directory = history_paths(base)["frames"]
    for identity in sorted(referenced_frames):
        verify_frame(frame_path(frames_directory, identity), expected_id=identity)
    return {
        "panel": panel,
        "split": split,
        "root_dyads": len(roots),
        "histories": len(histories),
        "factor_cell_count": len(counts),
        "roots_per_factor_cell": next(iter(set(counts.values()))),
        "layout_orbits": len(partition_orbits),
        "referenced_unique_frames": len(referenced_frames),
        "root_bank_sha256": file_sha256(roots_path(panel, split, base=base)),
        "history_bank_sha256": file_sha256(histories_path(panel, split, base=base)),
        "orbits": partition_orbits,
    }


def _verify_manifest_entries(
    config: Mapping[str, Any],
    *,
    base: str | Path | None,
    panels: Sequence[str],
    splits: Sequence[str],
    expect_formal: bool,
    freeze_receipt: str | Path | None,
) -> tuple[dict[str, Any], dict[tuple[str, str], Mapping[str, Any]]]:
    manifest = _load_manifest(base)
    if (
        manifest.get("protocol_id") != PROTOCOL_ID
        or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("config_sha256") != scientific_config_sha256(config)
    ):
        raise ContractError("Stage 1B data manifest identity mismatch")
    entries = manifest.get("partitions")
    if not isinstance(entries, list) or not all(isinstance(item, Mapping) for item in entries):
        raise ContractError("Stage 1B manifest partitions are malformed")
    keyed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for entry in entries:
        key = str(entry.get("panel")), str(entry.get("split"))
        if key in keyed:
            raise ContractError("duplicate partition receipt in Stage 1B manifest")
        keyed[key] = entry
    required = {(panel, split) for panel in panels for split in splits}
    if not required <= set(keyed):
        raise ContractError(f"manifest lacks partitions: {sorted(required - set(keyed))}")
    current_freeze = (
        _validate_freeze_receipt(freeze_receipt, config)
        if freeze_receipt is not None
        else None
    )
    for panel, split in sorted(required):
        entry = keyed[(panel, split)]
        if entry.get("config_sha256") != scientific_config_sha256(config):
            raise ContractError("partition receipt config identity mismatch")
        if expect_formal and entry.get("formal") is not True:
            raise ContractError("non-formal partition cannot enter formal scoring")
        if entry.get("root_bank_sha256") != file_sha256(roots_path(panel, split, base=base)):
            raise ContractError("manifest root-bank hash mismatch")
        if entry.get("history_bank_sha256") != file_sha256(
            histories_path(panel, split, base=base)
        ):
            raise ContractError("manifest history-bank hash mismatch")
        if split == "confirmation" and expect_formal:
            if current_freeze is None:
                raise ContractError("formal confirmation audit requires its freeze receipt")
            frozen = entry.get("reader_freeze")
            if not isinstance(frozen, Mapping):
                raise ContractError("confirmation manifest lacks reader-freeze binding")
            if (
                frozen.get("freeze_receipt_sha256")
                != current_freeze["freeze_receipt_sha256"]
                or frozen.get("receipt_file_sha256")
                != current_freeze["receipt_file_sha256"]
                or frozen.get("generated_strictly_after_freeze") is not True
                or frozen.get("generated_strictly_after_opening") is not True
                or frozen.get("confirmation_opened_at_utc")
                != current_freeze["confirmation_opened_at_utc"]
            ):
                raise ContractError("confirmation is bound to another reader freeze")
            started = parse_utc(
                entry["generation_started_at_utc"], name="confirmation start"
            )
            frozen_at = parse_utc(
                current_freeze["frozen_at_utc"], name="reader freeze"
            )
            opened_at = parse_utc(
                current_freeze["confirmation_opened_at_utc"],
                name="confirmation opening",
            )
            if started <= frozen_at or started <= opened_at:
                raise ContractError("confirmation freshness ordering is invalid")
    return manifest, keyed


def verify_data(
    config: Mapping[str, Any],
    *,
    stage1a_base: str | Path,
    base: str | Path | None = None,
    panels: Sequence[str] = PANELS,
    splits: Sequence[str] = SPLITS,
    expect_formal: bool = True,
    freeze_receipt: str | Path | None = None,
    v33_source_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verify manifest, source replay, whitelist, freshness, and global D4 isolation."""

    manifest, _ = _verify_manifest_entries(
        config,
        base=base,
        panels=panels,
        splits=splits,
        expect_formal=expect_formal,
        freeze_receipt=freeze_receipt,
    )
    partitions = [
        verify_partition(
            config,
            panel,
            split,
            stage1a_base=stage1a_base,
            base=base,
            expect_formal=expect_formal,
            v33_source_root=v33_source_root,
        )
        for split in splits
        for panel in panels
    ]
    stage1a_orbits = collect_stage1a_orbits(stage1a_base, require_audited=expect_formal)
    owner: dict[str, str] = {}
    for partition in partitions:
        partition_name = f"{partition['panel']}/{partition['split']}"
        for orbit in partition.pop("orbits"):
            if orbit in stage1a_orbits:
                raise ContractError("Stage 1B D4 orbit overlaps an audited Stage 1A bank")
            if orbit in owner:
                raise ContractError(
                    f"Stage 1B D4 orbit crosses partitions: {owner[orbit]} and {partition_name}"
                )
            owner[orbit] = partition_name
    checks = [
        {
            "check_id": "manifest_integrity",
            "status": "PASS",
            "evidence": "root/history hashes and registered identities match",
        },
        {
            "check_id": "split_and_d4_isolation",
            "status": "PASS",
            "evidence": {
                "stage1b_orbits": len(owner),
                "stage1a_excluded_orbits": len(stage1a_orbits),
                "cross_stage_overlap": 0,
                "cross_partition_overlap": 0,
            },
        },
        {
            "check_id": "prefix_pairing_and_source_replay",
            "status": "PASS",
            "evidence": "P2 is an exact P3 prefix and every row replays from active_goal_main",
        },
        {
            "check_id": "model_visible_whitelist",
            "status": "PASS",
            "evidence": list(MODEL_VISIBLE_EVENT_FIELDS),
        },
        {
            "check_id": "reader_branch_no_writeback",
            "status": "PASS",
            "evidence": (
                "frozen banks contain L1 source events only; replay events have no history field"
            ),
        },
        {
            "check_id": "confirmation_global_freshness",
            "status": "PASS" if "confirmation" in splits else "NOT_APPLICABLE",
            "evidence": (
                "confirmation generation receipt postdates and binds the global freeze receipt"
                if "confirmation" in splits
                else "confirmation not included in this audit"
            ),
        },
    ]
    report = {
        "logical_role": "data_audit",
        "protocol_id": PROTOCOL_ID,
        "schema_version": AUDIT_SCHEMA_VERSION,
        "config_sha256": scientific_config_sha256(config),
        "formal": expect_formal,
        "manifest_sha256": file_sha256(history_paths(base)["manifest"]),
        "stage1a_identity": stage1a_identity(stage1a_base),
        "renderer_identity": renderer_identity(v33_source_root),
        "partitions": partitions,
        "checks": checks,
        "audited_at_utc": utc_now(),
    }
    audit_path = history_paths(base)["audits"] / "data_audit.json"
    write_json(audit_path, report)
    report["audit_path"] = str(audit_path)
    report["audit_sha256"] = file_sha256(audit_path)
    report["manifest"] = manifest
    return report


__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "HISTORY_SCHEMA_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "MODEL_VISIBLE_EVENT_FIELDS",
    "ROOT_SCHEMA_VERSION",
    "STATUS_INDEX",
    "generate_data",
    "generate_partition",
    "histories_path",
    "history_paths",
    "iter_histories",
    "load_histories",
    "load_roots",
    "model_visible_prefix",
    "roots_path",
    "validate_model_visible_event",
    "verify_data",
    "verify_partition",
]
