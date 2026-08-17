from __future__ import annotations

import hashlib
import importlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from .config import (
    COMPOSITION_CELLS,
    EVENT_CLASSES,
    SPLITS,
    ContractError,
    experiment_root,
    load_config,
    read_jsonl,
    scientific_config_sha256,
    write_json,
    write_jsonl,
)
from .env import (
    INTENT_INDEX,
    Action,
    ButtonPosition,
    Layout,
    ProbeCostType,
    State,
    TargetColor,
    Topology,
    audit_layout,
    classify_button_position,
    classify_probe_cost,
    frame_id,
    initial_state,
    layout_from_dict,
    layout_id,
    layout_orbit_key,
    layout_to_dict,
    legacy_layout_orbit_key,
    matching_topologies,
    normalize_color,
    opposite_color,
    optimal_intent_mask,
    plan_to_intent,
    prior_relation,
    reached_goal,
    sample_layout,
    state_to_dict,
    step,
    teacher_intent_q,
    transition_kind,
    try_both_action_cap,
    update_public_posterior,
)

NO_ACTION = 5
STATUS_INDEX = {"CONTINUE": 0, "WIN": 1}
EVENT_INDEX = {name: index for index, name in enumerate(EVENT_CLASSES)}
CONTEXT_PRIORS = {"double_bar": 0.75, "single_dot": 0.5, "hollow_ring": 0.25}
PRIVATE_EVENT_KEYS = frozenset(
    {
        "root_id",
        "split",
        "composition_cell",
        "target_color",
        "target_index",
        "target_weight",
        "context_motif",
        "context_p_green",
        "layout",
        "before_state",
        "after_state",
        "event_target",
        "teacher_posterior",
        "teacher_q",
        "teacher_optimal_mask",
        "visual_variant",
        "metaexplorer_context_override",
        "event_kind",
        "reached_goal",
        "action_name",
        "frame_id",
        "next_frame_id",
        "pre_evidence_mask",
        "decision_mask",
        "event_supervision_mask",
    }
)


def _domain_seed(seed: int, domain: str) -> int:
    payload = f"switchdoor-v4:{domain}:{seed}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def stable_seeded_choice(
    seed: int, domain: str, parts: Sequence[Any], choices: Sequence[int]
) -> int:
    if not choices:
        raise ContractError("stable seeded choice has no candidates")
    payload = json.dumps(
        ["switchdoor-v4", domain, int(seed), *map(str, parts)],
        separators=(",", ":"),
    ).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return int(choices[value % len(choices)])


def data_paths(base: Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else Path(base)
    data = root / "data"
    return {
        "root": data,
        "roots": data / "roots",
        "trajectories": data / "trajectories",
        "features": data / "features",
        "latents": data / "latents",
        "audits": data / "audits",
    }


def context_prior(motif: str) -> tuple[float, float]:
    try:
        p_green = CONTEXT_PRIORS[motif]
    except KeyError as error:
        raise ContractError(f"unregistered context motif: {motif}") from error
    return p_green, 1.0 - p_green


def target_weight(motif: str, target: TargetColor | str | int) -> float:
    posterior = context_prior(motif)
    return posterior[INTENT_INDEX[normalize_color(target)]]


def validate_target_twin_weights(root: Mapping[str, Any]) -> None:
    motif = str(root["context_motif"])
    p_green = context_prior(motif)[0]
    weights = root["target_twin_weights"]
    if not (
        math.isclose(float(weights["green"]), p_green, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(float(weights["blue"]), 1.0 - p_green, rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ContractError("target-twin weights differ from the public context prior")


def validate_root_layout_labels(root: Mapping[str, Any], layout: Layout) -> None:
    factors = root["factor_triple"]
    if (
        layout.context_motif != str(root["context_motif"])
        or layout.topology != str(factors["topology"])
        or layout.button_position != str(factors["button_position"])
    ):
        raise ContractError("level render labels differ from the complete-root assignment")


def composition_triples(config: Mapping[str, Any], cell: str) -> list[tuple[str, str, str]]:
    if cell not in COMPOSITION_CELLS:
        raise ContractError(f"unknown composition cell: {cell}")
    factors = config["data"]["composition_factors"]
    values = [factors[name] for name in factors["order"]]
    wanted = 0 if cell == "C-ID" else 1
    triples = [
        (str(topology), str(probe), str(button))
        for ti, topology in enumerate(values[0])
        for pi, probe in enumerate(values[1])
        for bi, button in enumerate(values[2])
        if (ti + pi + bi) % 2 == wanted
    ]
    if len(triples) != 18:
        raise ContractError("composition parity must yield eighteen triples per cell")
    return triples


def _balanced_cycle(values: Sequence[Any], count: int, rng: random.Random) -> list[Any]:
    if not values or count < 0:
        raise ContractError("balanced allocation received invalid inputs")
    quotient, remainder = divmod(count, len(values))
    ordered = list(values)
    rng.shuffle(ordered)
    schedule = list(values) * quotient + ordered[:remainder]
    rng.shuffle(schedule)
    counts = Counter(map(repr, schedule))
    if counts and max(counts.values()) - min(counts.values()) > 1:
        raise ContractError("balanced allocation differs by more than one")
    return schedule


def _motif_schedule(triples: Sequence[tuple[str, str, str]], rng: random.Random) -> list[str]:
    """Balance motifs per triple while coordinating split-wide remainders."""

    motifs = list(CONTEXT_PRIORS)
    result = [""] * len(triples)
    positions: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for index, triple in enumerate(triples):
        positions[triple].append(index)
    specifications: dict[tuple[str, str, str], tuple[int, int]] = {}
    global_counts = Counter({motif: 0 for motif in motifs})
    for triple, indices in positions.items():
        quotient, remainder = divmod(len(indices), len(motifs))
        specifications[triple] = (quotient, remainder)
        for motif in motifs:
            global_counts[motif] += quotient

    # Every triple receives its quotient first.  Assign each remaining slot to
    # a currently least-used motif, without repeating a motif inside the same
    # triple.  This preserves the per-triple <=1 contract and maintains the
    # same <=1 invariant across the complete split.
    triple_order = sorted(positions)
    rng.shuffle(triple_order)
    extras: dict[tuple[str, str, str], list[str]] = {}
    for triple in triple_order:
        _quotient, remainder = specifications[triple]
        tie_order = list(motifs)
        rng.shuffle(tie_order)
        tie_rank = {motif: rank for rank, motif in enumerate(tie_order)}
        chosen = sorted(motifs, key=lambda motif: (global_counts[motif], tie_rank[motif]))[
            :remainder
        ]
        extras[triple] = chosen
        global_counts.update(chosen)

    for triple, indices in sorted(positions.items()):
        quotient, _remainder = specifications[triple]
        assigned = [motif for motif in motifs for _ in range(quotient)] + extras[triple]
        rng.shuffle(assigned)
        for index, motif in zip(indices, assigned, strict=True):
            result[index] = motif
        counts = Counter({motif: 0 for motif in motifs})
        counts.update(assigned)
        if max(counts.values()) - min(counts.values()) > 1:
            raise ContractError(f"context motifs are not balanced within {triple}")
    if result and max(global_counts.values()) - min(global_counts.values()) > 1:
        raise ContractError("context motifs are not balanced across the complete split")
    return result


def _root_id(layouts: Sequence[Layout], motif: str, cell: str) -> str:
    payload = {
        "cell": cell,
        "context_motif": motif,
        "layouts": [layout_id(layout) for layout in layouts],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _prior_registered_orbits() -> set[str]:
    """Replay V3.3's audited bank graph, which covers all six excluded protocols."""

    experiments = experiment_root().parent
    source = experiments / "switchdoor_action_jepa_v3_3_noisy_history" / "src"
    if not source.is_dir():
        raise ContractError("V3.3 source package required for exact freshness replay is absent")
    source_text = str(source)
    inserted = source_text not in sys.path
    if inserted:
        sys.path.insert(0, source_text)
    try:
        old_config = importlib.import_module("switchdoor_action_jepa_v3_3.config")
        old_data = importlib.import_module("switchdoor_action_jepa_v3_3.data")
        config = old_config.load_config()
        _rows, current, predecessors, replayed = old_data._replay_registered_roots(config)
        all_orbits = set(current) | set(predecessors)
        for bank in replayed.values():
            all_orbits.update(bank)
    except Exception as error:  # pragma: no cover - exercised with the sibling package installed
        raise ContractError("could not replay predecessor D4 commitments") from error
    finally:
        if inserted:
            sys.path.remove(source_text)
    if not all_orbits:
        raise ContractError("predecessor freshness replay returned no layouts")
    return all_orbits


def _cell_schedule(
    config: Mapping[str, Any], split: str, rng: random.Random
) -> list[tuple[str, tuple[str, str, str]]]:
    registered = config["data"]["splits"][split]["composition_cells"]
    rows: list[tuple[str, tuple[str, str, str]]] = []
    for cell in COMPOSITION_CELLS:
        count = int(registered[cell])
        rows.extend(
            (cell, triple)
            for triple in _balanced_cycle(composition_triples(config, cell), count, rng)
        )
    rng.shuffle(rows)
    return rows


def generate_root_records(
    config: Mapping[str, Any],
    *,
    split: str,
    used_orbits: set[str],
    prior_legacy_orbits: set[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Generate symbolic five-level roots; no frame or latent is materialized."""

    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    recipe = config["data"]["splits"][split]
    registered_count = int(recipe["root_count"])
    if limit is not None and (limit < 1 or limit > registered_count):
        raise ContractError("root generation limit lies outside the registered split")
    generation_seed = int(recipe["generation_seed"])
    schedule_rng = random.Random(_domain_seed(generation_seed, "composition-schedule"))
    motif_rng = random.Random(_domain_seed(generation_seed, "motif-schedule"))
    layout_rng = random.Random(_domain_seed(generation_seed, "layout-proposals"))
    prior_legacy_orbits = set() if prior_legacy_orbits is None else prior_legacy_orbits
    schedule = _cell_schedule(config, split, schedule_rng)
    if limit is not None:
        # Tiny smoke subsets cover the beginning of a deterministic registered schedule;
        # they are never written as a formal split.
        schedule = schedule[:limit]
    motifs = _motif_schedule([triple for _, triple in schedule], motif_rng)
    minimum, maximum = map(int, config["data"]["oracle_action_range_per_level"])
    maximum_walls = int(config["data"]["maximum_extra_walls"])
    levels_per_root = int(config["task"]["levels_per_root"])
    rows: list[dict[str, Any]] = []
    seen_root_ids: set[str] = set()
    for root_index, ((cell, triple), motif) in enumerate(zip(schedule, motifs, strict=True)):
        topology, probe_cost, button_position = triple
        p_green = CONTEXT_PRIORS[motif]
        layouts: list[Layout] = []
        local: set[str] = set()
        for _level in range(levels_per_root):
            layout = sample_layout(
                layout_rng,
                topology=Topology(topology),
                probe_cost=ProbeCostType(probe_cost),
                button_position=ButtonPosition(button_position),
                # Candidate acceptance is independent of the later motif assignment.
                context_motif="single_dot",
                context_p_green=0.5,
                minimum_oracle_actions=minimum,
                maximum_oracle_actions=maximum,
                maximum_extra_walls=maximum_walls,
                excluded_orbits=used_orbits | local,
                excluded_legacy_orbits=prior_legacy_orbits,
            )
            orbit = layout_orbit_key(layout)
            local.add(orbit)
            layouts.append(replace(layout, context_motif=motif))
        identity = _root_id(layouts, motif, cell)
        if identity in seen_root_ids:
            raise ContractError("duplicate root identity after unique layout sampling")
        seen_root_ids.add(identity)
        used_orbits.update(local)
        root_cap = max(try_both_action_cap(layout) for layout in layouts)
        rows.append(
            {
                "split": split,
                "root_index": root_index,
                "root_id": identity,
                "composition_cell": cell,
                "factor_triple": {
                    "topology": topology,
                    "probe_cost_direction": probe_cost,
                    "button_position": button_position,
                },
                "context_motif": motif,
                "context_p_green": p_green,
                "target_twin_weights": {"green": p_green, "blue": 1.0 - p_green},
                "action_cap_per_level": root_cap,
                "levels": [
                    {
                        "level_index": level_index,
                        "layout_id": layout_id(layout),
                        "orbit_key": layout_orbit_key(layout),
                        "audit_private": audit_layout(
                            layout,
                            posterior=(p_green, 1.0 - p_green),
                        ),
                        "layout": layout_to_dict(layout),
                    }
                    for level_index, layout in enumerate(layouts, 1)
                ],
            }
        )
    return rows


def generate_data(*, base: Path | None = None, force: bool = False) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    paths = data_paths(root)
    existing = [paths["roots"] / f"{split}.jsonl" for split in SPLITS]
    if any(path.exists() for path in existing) and not force:
        raise ContractError("registered roots already exist; deliberate overwrite needs --force")
    prior = _prior_registered_orbits()
    used: set[str] = set()
    summary: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "storage": "symbolic roots only; RGB and features are lazy content-addressed caches",
        "prior_d4_orbits": len(prior),
        "splits": {},
    }
    for split in SPLITS:
        rows = generate_root_records(
            config,
            split=split,
            used_orbits=used,
            prior_legacy_orbits=prior,
        )
        write_jsonl(paths["roots"] / f"{split}.jsonl", rows)
        summary["splits"][split] = {
            "roots": len(rows),
            "levels": sum(len(row["levels"]) for row in rows),
            "frames_materialized": 0,
            "composition_cells": dict(Counter(row["composition_cell"] for row in rows)),
            "context_motifs": dict(Counter(row["context_motif"] for row in rows)),
        }
    summary["v4_d4_orbits"] = len(used)
    summary["prior_overlap"] = 0
    write_json(paths["audits"] / "data_summary.json", summary)
    return summary


def load_roots(split: str, *, base: Path | None = None) -> list[dict[str, Any]]:
    if split not in SPLITS:
        raise ContractError(f"unregistered split: {split}")
    return read_jsonl(data_paths(base)["roots"] / f"{split}.jsonl")


def root_by_id(split: str, *, base: Path | None = None) -> dict[str, dict[str, Any]]:
    rows = load_roots(split, base=base)
    result = {str(row["root_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ContractError("duplicate root_id in registered split")
    return result


def same_target_donor_map(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Non-overlapping, bidirectional dyads fixed before any outcome is read."""

    by_cell: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        by_cell[str(row["composition_cell"])].append(str(row["root_id"]))
    result: dict[str, str] = {}
    for cell, roots in sorted(by_cell.items()):
        ordered = sorted(roots)
        if len(ordered) % 2:
            raise ContractError(f"donor cell {cell} has an odd root count")
        for index in range(0, len(ordered), 2):
            left, right = ordered[index : index + 2]
            result[left], result[right] = right, left
    if set(result) != {str(row["root_id"]) for row in rows}:
        raise ContractError("donor dyads do not cover every root exactly once")
    if any(result.get(donor) != query or donor == query for query, donor in result.items()):
        raise ContractError("donor mapping is not a disjoint bidirectional matching")
    return result


def _event_class(kind: str) -> int:
    mapping = {
        "move_success": "move",
        "move_blocked": "blocked_move",
        "interact_noop": "no_effect_interact",
        "interact_open": "button_opened_door",
        "reach_wrong_goal": "wrong_goal_continue",
        "reach_correct_goal": "correct_goal_win",
    }
    try:
        return EVENT_INDEX[mapping[kind]]
    except KeyError as error:
        raise ContractError(f"unregistered factual event kind: {kind}") from error


def _teacher_snapshot(
    layout: Layout, state: State, posterior: Sequence[float]
) -> tuple[list[float], list[bool]]:
    q = teacher_intent_q(layout, state, posterior)
    mask = optimal_intent_mask(q)
    if max(range(2), key=lambda index: q[index]) not in [
        index for index, selected in enumerate(mask) if selected
    ]:
        raise ContractError("lower expected cost did not receive larger teacher Q")
    return [float(q[0]), float(q[1])], [bool(mask[0]), bool(mask[1])]


def _posterior_unresolved(posterior: Sequence[float]) -> bool:
    return all(1e-9 < float(value) < 1.0 - 1e-9 for value in posterior[:2])


def level_start_event(
    root: Mapping[str, Any],
    *,
    level_index: int,
    posterior: Sequence[float],
    target: TargetColor | str | int,
    visual_variant: str = "canonical",
    metaexplorer_context_blind: bool = False,
) -> dict[str, Any]:
    level = root["levels"][level_index - 1]
    layout = layout_from_dict(level["layout"])
    state = initial_state(layout)
    q, mask = _teacher_snapshot(layout, state, posterior)
    override = "single_dot" if metaexplorer_context_blind else None
    identity, _png = frame_id(
        layout,
        state,
        resolution=448,
        visual_variant=visual_variant,
        context_motif_override=override,
    )
    target = normalize_color(target)
    return {
        "root_id": root["root_id"],
        "split": root["split"],
        "composition_cell": root["composition_cell"],
        "target_color": target.value,
        "target_index": INTENT_INDEX[target],
        "target_weight": target_weight(str(root["context_motif"]), target),
        "context_motif": root["context_motif"],
        "context_p_green": root["context_p_green"],
        "level_index": level_index,
        "event_kind": "level_start",
        "frame_id": identity,
        "next_frame_id": identity,
        "visual_variant": visual_variant,
        "metaexplorer_context_override": override,
        "action": NO_ACTION,
        "action_name": "NO_ACTION",
        "status": "CONTINUE",
        "status_index": 0,
        "level_boundary": 1,
        "event_target": -100,
        "event_supervision_mask": False,
        "decision_mask": True,
        "pre_evidence_mask": _posterior_unresolved(posterior),
        "teacher_posterior": [float(posterior[0]), float(posterior[1]), 0.0],
        "teacher_q": q,
        "teacher_optimal_mask": mask,
        "layout": level["layout"],
        "before_state": state_to_dict(state),
        "after_state": state_to_dict(state),
    }


def action_event(
    root: Mapping[str, Any],
    *,
    level_index: int,
    state: State,
    action: Action | int,
    posterior: Sequence[float],
    target: TargetColor | str | int,
    visual_variant: str = "canonical",
    metaexplorer_context_blind: bool = False,
) -> tuple[dict[str, Any], State, tuple[float, float]]:
    level = root["levels"][level_index - 1]
    layout = layout_from_dict(level["layout"])
    action = Action(action)
    target = normalize_color(target)
    successor = step(layout, state, action, target)
    status = "WIN" if successor.terminated else "CONTINUE"
    observed_goal = reached_goal(layout, state, successor)
    next_posterior = update_public_posterior(
        posterior,
        reached=observed_goal,
        status=status,
    )
    q, mask = (
        _teacher_snapshot(layout, successor, next_posterior)
        if not successor.terminated
        else (
            [0.0, 0.0],
            [True, True],
        )
    )
    override = "single_dot" if metaexplorer_context_blind else None
    before_id, _ = frame_id(
        layout,
        state,
        resolution=448,
        visual_variant=visual_variant,
        context_motif_override=override,
    )
    after_id, _ = frame_id(
        layout,
        successor,
        resolution=448,
        visual_variant=visual_variant,
        context_motif_override=override,
    )
    kind = transition_kind(layout, state, action, successor, target)
    event = {
        "root_id": root["root_id"],
        "split": root["split"],
        "composition_cell": root["composition_cell"],
        "target_color": target.value,
        "target_index": INTENT_INDEX[target],
        "target_weight": target_weight(str(root["context_motif"]), target),
        "context_motif": root["context_motif"],
        "context_p_green": root["context_p_green"],
        "level_index": level_index,
        "event_kind": kind,
        "reached_goal": None if observed_goal is None else observed_goal.value,
        "frame_id": before_id,
        "next_frame_id": after_id,
        "visual_variant": visual_variant,
        "metaexplorer_context_override": override,
        "action": int(action),
        "action_name": action.name,
        "status": status,
        "status_index": STATUS_INDEX[status],
        "level_boundary": 0,
        "event_target": _event_class(kind),
        "event_supervision_mask": True,
        "decision_mask": not successor.terminated,
        "pre_evidence_mask": _posterior_unresolved(next_posterior),
        "teacher_posterior": [float(next_posterior[0]), float(next_posterior[1]), 0.0],
        "teacher_q": q,
        "teacher_optimal_mask": mask,
        "layout": level["layout"],
        "before_state": state_to_dict(state),
        "after_state": state_to_dict(successor),
    }
    return event, successor, next_posterior


def model_facing_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Exact non-visual tensor side-channel allowed beside the real RGB feature."""

    required = ("action", "status_index", "level_boundary")
    if any(key not in event for key in required):
        raise ContractError("event lacks a registered model-visible field")
    return {key: int(event[key]) for key in required}


def _select_public_intent(
    policy: str,
    *,
    root_id: str,
    level_index: int,
    step_index: int,
    layout: Layout,
    state: State,
    posterior: Sequence[float],
    visits: Sequence[int],
    tie_seed: int,
    random_seed: int,
    repetition: int,
) -> TargetColor:
    if posterior[0] >= 1.0 - 1e-9:
        choices = [0]
    elif posterior[1] >= 1.0 - 1e-9:
        choices = [1]
    elif policy == "bayes_teacher":
        q = teacher_intent_q(layout, state, posterior)
        best = max(q)
        choices = [index for index, value in enumerate(q) if abs(value - best) <= 1e-9]
    elif policy == "nearest":
        costs = [len(plan_to_intent(layout, state, color)) for color in TargetColor]
        best = min(costs)
        choices = [index for index, value in enumerate(costs) if value == best]
    elif policy == "count_novelty":
        least = min(visits)
        choices = [index for index, value in enumerate(visits) if value == least]
        if len(choices) > 1:
            costs = [
                len(
                    plan_to_intent(
                        layout,
                        state,
                        TargetColor.GREEN if index == 0 else TargetColor.BLUE,
                    )
                )
                for index in choices
            ]
            best = min(costs)
            choices = [choice for choice, cost in zip(choices, costs, strict=True) if cost == best]
    elif policy == "try_both":
        choices = [stable_seeded_choice(tie_seed, "try-both-first", (root_id, level_index), (0, 1))]
        if visits[choices[0]]:
            choices = [1 - choices[0]]
    elif policy == "random":
        choices = [
            stable_seeded_choice(
                random_seed,
                "random-first-probe",
                (root_id, level_index, repetition),
                (0, 1),
            )
        ]
    else:
        raise ContractError(f"unknown public trajectory policy: {policy}")
    selected = stable_seeded_choice(
        tie_seed,
        "intent-tie",
        (root_id, level_index, step_index),
        choices,
    )
    return TargetColor.GREEN if selected == 0 else TargetColor.BLUE


def rollout_public_policy(
    root: Mapping[str, Any],
    target: TargetColor | str | int,
    *,
    policy: str,
    visual_variant: str = "canonical",
    metaexplorer_context_blind: bool = False,
    repetition: int = 0,
    config: Mapping[str, Any],
    trainer_independent_levels: bool = False,
) -> list[dict[str, Any]]:
    """Reference symbolic rollout. Policy inputs never contain the private target."""

    target = normalize_color(target)
    posterior: tuple[float, float] = (
        (0.5, 0.5) if metaexplorer_context_blind else context_prior(str(root["context_motif"]))
    )
    events: list[dict[str, Any]] = []
    cap = int(root["action_cap_per_level"])
    tie_seed = int(config["metaexplorer"]["intent_tie_break_seed"])
    random_seed = int(config["evaluation"]["random_repetition_seed"])
    episode_reachable = True
    for level_index, level in enumerate(root["levels"], 1):
        if not episode_reachable and not trainer_independent_levels:
            break
        layout = layout_from_dict(level["layout"])
        state = initial_state(layout)
        visits = [0, 0]
        committed_intent: TargetColor | None = None
        events.append(
            level_start_event(
                root,
                level_index=level_index,
                posterior=posterior,
                target=target,
                visual_variant=visual_variant,
                metaexplorer_context_blind=metaexplorer_context_blind,
            )
        )
        for primitive_step in range(cap):
            if policy == "bayes_teacher" or committed_intent is None:
                intent = _select_public_intent(
                    policy,
                    root_id=f"{root['root_id']}:repeat_{repetition}",
                    level_index=level_index,
                    step_index=0,
                    layout=layout,
                    state=state,
                    posterior=posterior,
                    visits=visits,
                    tie_seed=tie_seed,
                    random_seed=random_seed,
                    repetition=repetition,
                )
                if policy != "bayes_teacher":
                    committed_intent = intent
            else:
                intent = committed_intent
            plan = plan_to_intent(layout, state, intent)
            action = plan[0] if plan else Action.INTERACT
            event, state, posterior = action_event(
                root,
                level_index=level_index,
                state=state,
                action=action,
                posterior=posterior,
                target=target,
                visual_variant=visual_variant,
                metaexplorer_context_blind=metaexplorer_context_blind,
            )
            events.append(event)
            reached = event["reached_goal"]
            if reached is not None:
                visits[INTENT_INDEX[TargetColor(reached)]] += 1
                if event["status"] == "CONTINUE":
                    committed_intent = opposite_color(TargetColor(reached))
            if state.terminated:
                break
        if not state.terminated:
            # Formal games advance only on WIN. A trainer may explicitly request
            # independent level coverage, but that trajectory is never formal.
            episode_reachable = False
    return events


def assert_pre_evidence_twin_invariance(
    green: Sequence[Mapping[str, Any]], blue: Sequence[Mapping[str, Any]]
) -> int:
    def prefix(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        result = []
        seen_false = False
        for row in rows:
            current = bool(row["pre_evidence_mask"])
            if seen_false and current:
                raise ContractError("pre_evidence_mask became true after factual feedback")
            if not current:
                seen_false = True
            elif not seen_false:
                result.append(row)
        return result

    green_prefix, blue_prefix = prefix(green), prefix(blue)
    if not green_prefix or len(green_prefix) != len(blue_prefix):
        raise ContractError("target twins have unequal or empty pre-evidence prefixes")
    compared = 0
    for left, right in zip(green_prefix, blue_prefix, strict=True):
        for key in (
            "frame_id",
            "next_frame_id",
            "action",
            "status",
            "level_boundary",
            "teacher_posterior",
            "teacher_q",
            "teacher_optimal_mask",
        ):
            if left[key] != right[key]:
                raise ContractError(f"pre-evidence twins differ in public field {key}")
        compared += 1
    if compared < 1:
        raise ContractError("target twins share no pre-evidence public prefix")
    return compared


class TensorTrajectoryDataset(torch.utils.data.Dataset):
    """Lazy tensor adapter: metadata is cheap; feature construction happens per item."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        feature_builder: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    ) -> None:
        self.rows = list(rows)
        self.feature_builder = feature_builder
        self._sampling_metadata = {
            "group_ids": [row["group_id"] for row in self.rows],
            "root_ids": [row["root_id"] for row in self.rows],
            "strata": [row["stratum"] for row in self.rows],
            "target_indices": [row["target_index"] for row in self.rows],
            "target_weights": [row["target_weight"] for row in self.rows],
            "level_indices": [row["level_index"] for row in self.rows],
            "trajectory_sources": [row["trajectory_source"] for row in self.rows],
        }
        if all("joint_level_success" in row for row in self.rows):
            self._sampling_metadata["joint_level_successes"] = [
                bool(row["joint_level_success"]) for row in self.rows
            ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        return self.feature_builder(self.rows[index])

    def sampling_metadata(self) -> Mapping[str, Sequence[Any]]:
        return self._sampling_metadata


def verify_data(*, base: Path | None = None, replay_prior: bool = True) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    prior = _prior_registered_orbits() if replay_prior else set()
    seen: set[str] = set()
    report: dict[str, Any] = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "splits": {},
    }
    for split in SPLITS:
        rows = load_roots(split, base=root)
        expected = int(config["data"]["splits"][split]["root_count"])
        if len(rows) != expected:
            raise ContractError(f"{split} root count differs from fixed denominator")
        cell_counts, motif_counts = Counter(), Counter()
        triple_counts: dict[str, Counter[tuple[str, str, str]]] = defaultdict(Counter)
        motif_by_triple: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        relation_counts: Counter[str] = Counter()
        relations_by_triple: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        for row in rows:
            if "target_color" in row or "target_index" in row:
                raise ContractError("private target bit was stored in a base root")
            if len(row["levels"]) != 5:
                raise ContractError("a split row is not a complete five-level root")
            motif = str(row["context_motif"])
            if not math.isclose(float(row["context_p_green"]), CONTEXT_PRIORS[motif]):
                raise ContractError("context prior differs from the public motif recipe")
            validate_target_twin_weights(row)
            cell = str(row["composition_cell"])
            triple = tuple(
                row["factor_triple"][name]
                for name in ("topology", "probe_cost_direction", "button_position")
            )
            if triple not in composition_triples(config, cell):
                raise ContractError("factor triple lies in the wrong composition cell")
            cell_counts[cell] += 1
            motif_counts[motif] += 1
            triple_counts[cell][triple] += 1
            motif_by_triple[triple][motif] += 1
            cap = int(row["action_cap_per_level"])
            expected_caps: list[int] = []
            for level in row["levels"]:
                layout = layout_from_dict(level["layout"])
                validate_root_layout_labels(row, layout)
                orbit = layout_orbit_key(layout)
                if (
                    orbit != level["orbit_key"]
                    or orbit in seen
                    or legacy_layout_orbit_key(layout) in prior
                ):
                    raise ContractError("D4-equivalent layout overlap detected")
                seen.add(orbit)
                audit = audit_layout(
                    layout,
                    posterior=(float(row["context_p_green"]), 1.0 - float(row["context_p_green"])),
                )
                if audit != level["audit_private"]:
                    raise ContractError("layout audit or root action cap differs")
                expected_caps.append(int(audit["try_both_cap"]))
                if (
                    classify_probe_cost(layout).value
                    != row["factor_triple"]["probe_cost_direction"]
                    or classify_button_position(layout).value
                    != row["factor_triple"]["button_position"]
                    or matching_topologies(
                        layout,
                        maximum_extra_walls=int(config["data"]["maximum_extra_walls"]),
                    )
                    != (Topology(row["factor_triple"]["topology"]),)
                ):
                    raise ContractError("probe-cost stratum changed")
                relation = prior_relation(
                    layout,
                    (
                        float(row["context_p_green"]),
                        1.0 - float(row["context_p_green"]),
                    ),
                )
                relation_counts[relation] += 1
                relations_by_triple[triple][relation] += 1
            if cap != max(expected_caps):
                raise ContractError("root action cap differs from the exact registered reference")
        registered_cells = config["data"]["splits"][split]["composition_cells"]
        if dict(cell_counts) != {key: value for key, value in registered_cells.items() if value}:
            raise ContractError(f"{split} composition allocation changed")
        if max(motif_counts.values()) - min(motif_counts.values()) > 1:
            raise ContractError(f"{split} context motifs are not near-balanced")
        for triple, counts in motif_by_triple.items():
            if (
                set(counts) != set(CONTEXT_PRIORS)
                or max(counts.values()) - min(counts.values()) > 1
            ):
                raise ContractError(f"{split}/{triple} motif allocation can leak the context prior")
        for cell, counts in triple_counts.items():
            if set(counts) != set(composition_triples(config, cell)):
                raise ContractError(f"{split}/{cell} omits or adds an exact composition triple")
            if max(counts.values()) - min(counts.values()) > 1:
                raise ContractError(f"{split} factor triples are not near-balanced")
        surface: dict[str, dict[str, float | int]] = {}
        weighted_surface = 0.0
        maximum_deviation = 0.0
        for triple, counts in sorted(motif_by_triple.items()):
            n = sum(counts.values())
            mean_p = sum(CONTEXT_PRIORS[motif] * count for motif, count in counts.items()) / n
            deviation = abs(mean_p - 0.5)
            bound = 0.25 / n
            if deviation > bound + 1e-12:
                raise ContractError(
                    f"{split}/{triple} exceeds the registered finite remainder bound"
                )
            cell = next(
                cell for cell in COMPOSITION_CELLS if triple in composition_triples(config, cell)
            )
            if (
                split == "confirmation"
                and cell == "C-Compose"
                and not math.isclose(mean_p, 0.5, abs_tol=1e-12)
            ):
                raise ContractError("formal C-Compose geometry-only prior is not exactly neutral")
            key = "/".join((cell, *triple))
            accuracy = max(mean_p, 1.0 - mean_p)
            surface[key] = {
                "roots": n,
                "mean_p_green": mean_p,
                "optimistic_accuracy": accuracy,
                "abs_deviation_from_half": deviation,
                "finite_remainder_bound": bound,
            }
            weighted_surface += n * accuracy
            maximum_deviation = max(maximum_deviation, deviation)
            relation = relations_by_triple[triple]
            direction = ProbeCostType(triple[1])
            if (
                split == "confirmation"
                and cell == "C-Compose"
                and direction is not ProbeCostType.SYMMETRIC
                and (relation["prior_aligned"] <= 0 or relation["prior_reversal"] <= 0)
            ):
                raise ContractError(
                    "formal non-symmetric exact triple lacks aligned/reversal coverage"
                )
        donors = same_target_donor_map(rows)
        canonical_rows = "\n".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            for row in sorted(rows, key=lambda value: str(value["root_id"]))
        ).encode()
        root_ids = "\n".join(sorted(str(row["root_id"]) for row in rows)).encode()
        report["splits"][split] = {
            "roots": len(rows),
            "levels": len(rows) * 5,
            "target_twin_rows_if_expanded": len(rows) * 2,
            "composition_cells": dict(cell_counts),
            "context_motifs": dict(motif_counts),
            "derived_prior_relation_levels": dict(relation_counts),
            "derived_prior_relation_by_exact_triple": {
                "/".join(triple): dict(counts)
                for triple, counts in sorted(relations_by_triple.items())
            },
            "topology_singleton_verified_for_all_levels": True,
            "geometry_only_surface": {
                "per_exact_triple": surface,
                "maximum_abs_deviation_from_half": maximum_deviation,
                "root_weighted_optimistic_accuracy": weighted_surface / len(rows),
            },
            "donor_dyads": len(donors) // 2,
            "eager_png_count": 0,
            "root_manifest_sha256": hashlib.sha256(canonical_rows).hexdigest(),
            "root_id_set_sha256": hashlib.sha256(root_ids).hexdigest(),
        }
    report["prior_d4_orbits"] = len(prior)
    report["v4_d4_orbits"] = len(seen)
    manifest = {
        split: {
            "root_manifest_sha256": report["splits"][split]["root_manifest_sha256"],
            "root_id_set_sha256": report["splits"][split]["root_id_set_sha256"],
        }
        for split in SPLITS
    }
    report["data_manifest"] = manifest
    report["data_manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return report
