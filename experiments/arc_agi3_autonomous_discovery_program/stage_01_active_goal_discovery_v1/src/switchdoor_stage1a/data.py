from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import (
    PANELS,
    PROTOCOL_ID,
    SPLITS,
    ContractError,
    experiment_root,
    factor_cells,
    file_sha256,
    scientific_config_sha256,
    split_root_count,
    stable_domain_seed,
    write_json,
)
from .env import (
    ButtonPosition,
    ProbeCostType,
    TargetColor,
    Topology,
    audit_layout,
    initial_state,
    layout_from_dict,
    layout_id,
    layout_orbit_key,
    layout_to_dict,
    plan_to_intent,
    reversal_feasible_band_audit,
    sample_layout,
    teacher_intent_costs,
    try_both_action_cap,
)


def data_paths(base: str | Path | None = None) -> dict[str, Path]:
    root = experiment_root() if base is None else Path(base)
    return {
        "base": root,
        "roots": root / "data" / "roots",
        "audits": root / "data" / "audits",
        "manifest": root / "data" / "manifest.json",
    }


def roots_path(panel: str, split: str, *, base: str | Path | None = None) -> Path:
    if panel not in PANELS or split not in SPLITS:
        raise ContractError(f"unregistered data partition: {panel}/{split}")
    return data_paths(base)["roots"] / f"{panel}__{split}.jsonl"


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    temporary.replace(path)


def load_roots(
    panel: str,
    split: str,
    *,
    base: str | Path | None = None,
) -> list[dict[str, Any]]:
    path = roots_path(panel, split, base=base)
    if not path.is_file():
        raise ContractError(f"missing root bank: {path}")
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ContractError("root bank must contain JSON objects")
    return rows


def verify_manifest(
    config: Mapping[str, Any],
    *,
    base: str | Path | None = None,
    panels: Sequence[str] = PANELS,
    splits: Sequence[str] = SPLITS,
    expect_formal: bool = True,
) -> dict[str, Any]:
    """Bind registered root banks to their generation receipts and timestamps."""

    path = data_paths(base)["manifest"]
    if not path.is_file():
        raise ContractError(f"missing data manifest: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ContractError("data manifest must be a JSON object")
    if value.get("protocol_id") != PROTOCOL_ID or value.get(
        "config_sha256"
    ) != scientific_config_sha256(config):
        raise ContractError("data manifest identity mismatch")
    entries = value.get("partitions")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ContractError("data manifest partitions must be JSON objects")
    keyed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for entry in entries:
        key = (str(entry.get("panel")), str(entry.get("split")))
        if key in keyed:
            raise ContractError(f"duplicate data manifest partition: {key}")
        keyed[key] = entry

    expected_keys = {(panel, split) for split in splits for panel in panels}
    missing = expected_keys - set(keyed)
    if missing:
        raise ContractError(f"data manifest is missing partitions: {sorted(missing)}")
    for panel, split in sorted(expected_keys):
        entry = keyed[(panel, split)]
        root_path = roots_path(panel, split, base=base)
        if entry.get("config_sha256") != scientific_config_sha256(config):
            raise ContractError(f"manifest config mismatch for {panel}/{split}")
        if str(entry.get("sha256")) != file_sha256(root_path):
            raise ContractError(f"manifest root-bank hash mismatch for {panel}/{split}")
        if expect_formal:
            if entry.get("formal") is not True:
                raise ContractError(f"non-formal manifest partition: {panel}/{split}")
            if int(entry.get("root_dyads", -1)) != split_root_count(config, split):
                raise ContractError(f"manifest root count mismatch for {panel}/{split}")
        if not isinstance(entry.get("generated_at_utc"), str) or not entry["generated_at_utc"]:
            raise ContractError(f"manifest timestamp missing for {panel}/{split}")
    if expect_formal and value.get("formal") is not True:
        raise ContractError("data manifest is not marked formal")
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "formal": bool(value.get("formal")),
        "partition_count": len(expected_keys),
        "partitions": {
            f"{panel}/{split}": dict(keyed[(panel, split)])
            for panel, split in sorted(expected_keys)
        },
    }


def _existing_orbits(base: str | Path | None = None) -> set[str]:
    directory = data_paths(base)["roots"]
    result: set[str] = set()
    if not directory.is_dir():
        return result
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                result.update(str(level["layout_orbit_id"]) for level in row["levels"])
    return result


def _root_id(panel: str, split: str, levels: Sequence[Mapping[str, Any]]) -> str:
    payload = {
        "panel": panel,
        "split": split,
        "layout_ids": [level["layout_id"] for level in levels],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _decision_audit(
    layout_value: Mapping[str, Any], priors: Sequence[float]
) -> list[dict[str, Any]]:
    layout = layout_from_dict(layout_value)
    state = initial_state(layout)
    first_costs = {color.value: len(plan_to_intent(layout, state, color)) for color in TargetColor}
    progress_best_cost = min(first_costs.values())
    progress_mask = {color: cost == progress_best_cost for color, cost in first_costs.items()}
    progress_selected = min(
        (color for color in ("green", "blue") if progress_mask[color]),
        key=lambda color: 0 if color == "green" else 1,
    )
    rows = []
    for p_green in priors:
        posterior = (float(p_green), 1.0 - float(p_green))
        active_costs = teacher_intent_costs(layout, state, posterior)
        active_best = min(active_costs)
        active_mask = {
            "green": abs(active_costs[0] - active_best) <= 1e-9,
            "blue": abs(active_costs[1] - active_best) <= 1e-9,
        }
        unique_active = sum(active_mask.values()) == 1
        disjoint = not any(active_mask[color] and progress_mask[color] for color in progress_mask)
        active_selected = min(
            (color for color in ("green", "blue") if active_mask[color]),
            key=lambda color: 0 if color == "green" else 1,
        )
        selected_disagreement = active_selected != progress_selected
        progress_index = 0 if progress_selected == "green" else 1
        rows.append(
            {
                "p_green": float(p_green),
                "first_probe_costs": first_costs,
                "active_expected_total_costs": {
                    "green": active_costs[0],
                    "blue": active_costs[1],
                },
                "progress_optimal_mask": progress_mask,
                "progress_selected_with_registered_tie_break": progress_selected,
                "active_optimal_mask": active_mask,
                "active_selected_with_registered_tie_break": active_selected,
                "active_unique": unique_active,
                "active_gap": abs(active_costs[0] - active_costs[1]),
                "active_progress_disjoint": disjoint,
                "active_progress_decision_disagreement": selected_disagreement,
                "exact_expected_cost_headroom": active_costs[progress_index] - active_best,
            }
        )
    return rows


def _factor_schedule(config: Mapping[str, Any], count_per_cell: int) -> list[tuple[str, str, str]]:
    return [cell for cell in factor_cells(config) for _ in range(count_per_cell)]


def generate_partition(
    config: Mapping[str, Any],
    panel: str,
    split: str,
    *,
    base: str | Path | None = None,
    roots_per_cell_override: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    if panel not in PANELS or split not in SPLITS:
        raise ContractError(f"unregistered partition: {panel}/{split}")
    destination = roots_path(panel, split, base=base)
    if destination.exists() and not force:
        raise ContractError(f"root bank exists; pass --force to replace it: {destination}")
    cell_count = len(factor_cells(config))
    formal_count = split_root_count(config, split)
    count_per_cell = (
        formal_count // cell_count
        if roots_per_cell_override is None
        else int(roots_per_cell_override)
    )
    if count_per_cell <= 0:
        raise ContractError("roots_per_cell_override must be positive")

    split_entry = config["design"]["splits"][split]
    layout_config = config["design"]["layout"]
    panel_config = config["design"]["panels"][panel]
    reversal_priors = tuple(
        float(value)
        for value in config["design"]["panels"]["prior_conditioned_goal_ordering"]["priors_p_green"]
    )
    require_reversal_band = bool(
        layout_config["require_context_independent_reversal_feasible_band"]
    )
    minimum_teacher_gap = float(layout_config["minimum_unique_teacher_expected_cost_gap"])
    base_seed = stable_domain_seed(
        int(split_entry["generation_seed"]),
        "layout",
        panel,
        split,
        int(config["randomization"]["panel_seed"]),
    )
    excluded_orbits = _existing_orbits(base)
    if destination.exists():
        # A forced replacement may reuse its own former orbits, but never another bank's.
        for row in load_roots(panel, split, base=base):
            excluded_orbits.difference_update(
                str(level["layout_orbit_id"]) for level in row["levels"]
            )

    rows: list[dict[str, Any]] = []
    cell_indices: Counter[tuple[str, str, str]] = Counter()
    for cell in _factor_schedule(config, count_per_cell):
        topology, probe_cost, button_position = cell
        cell_index = cell_indices[cell]
        cell_indices[cell] += 1
        levels = []
        for level_index in range(int(config["task"]["levels_per_root"])):
            rng = random.Random(
                stable_domain_seed(
                    base_seed, topology, probe_cost, button_position, cell_index, level_index
                )
            )
            layout = sample_layout(
                rng,
                topology=Topology(topology),
                probe_cost=ProbeCostType(probe_cost),
                button_position=ButtonPosition(button_position),
                minimum_oracle_actions=int(layout_config["oracle_action_range_per_level"][0]),
                maximum_oracle_actions=int(layout_config["oracle_action_range_per_level"][1]),
                maximum_extra_walls=int(layout_config["maximum_extra_walls"]),
                excluded_orbits=excluded_orbits,
                required_reversal_priors=(reversal_priors if require_reversal_band else None),
                minimum_unique_teacher_gap=minimum_teacher_gap,
            )
            orbit = layout_orbit_key(layout)
            excluded_orbits.add(orbit)
            value = layout_to_dict(layout)
            audit = audit_layout(layout)
            levels.append(
                {
                    "level_index": level_index + 1,
                    "layout": value,
                    "layout_id": layout_id(layout),
                    "layout_orbit_id": orbit,
                    "audit": audit,
                    "eligibility_audit": reversal_feasible_band_audit(
                        layout,
                        reversal_priors,
                        minimum_unique_teacher_gap=minimum_teacher_gap,
                    ),
                    "decision_audit": _decision_audit(value, panel_config["priors_p_green"]),
                }
            )
        root_id = _root_id(panel, split, levels)
        rows.append(
            {
                "protocol_id": PROTOCOL_ID,
                "schema_version": "stage01-root-v1",
                "panel": panel,
                "split": split,
                "root_id": root_id,
                "dyad_id": root_id,
                "factor_cell": {
                    "topology": topology,
                    "probe_cost_direction": probe_cost,
                    "button_position": button_position,
                },
                "priors_p_green": list(panel_config["priors_p_green"]),
                "target_twins": list(config["design"]["target_twins"]),
                "levels": levels,
                "shared_per_level_action_cap": max(
                    try_both_action_cap(
                        layout_from_dict(level["layout"]),
                        multiplier=int(config["budget"]["action_cap_multiplier"]),
                    )
                    for level in levels
                ),
            }
        )
    _write_jsonl(destination, rows)
    return {
        "panel": panel,
        "split": split,
        "formal": roots_per_cell_override is None,
        "root_dyads": len(rows),
        "roots_per_factor_cell": count_per_cell,
        "path": str(destination),
        "sha256": file_sha256(destination),
        "config_sha256": scientific_config_sha256(config),
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }


def generate_data(
    config: Mapping[str, Any],
    *,
    base: str | Path | None = None,
    panels: Sequence[str] = PANELS,
    splits: Sequence[str] = SPLITS,
    roots_per_cell_override: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    receipts = []
    for split in splits:
        for panel in panels:
            receipts.append(
                generate_partition(
                    config,
                    panel,
                    split,
                    base=base,
                    roots_per_cell_override=roots_per_cell_override,
                    force=force,
                )
            )
    manifest_path = data_paths(base)["manifest"]
    existing: dict[str, Any] = {}
    if manifest_path.is_file():
        candidate = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(candidate, dict) and candidate.get(
            "config_sha256"
        ) == scientific_config_sha256(config):
            existing = candidate
    merged = {
        (entry["panel"], entry["split"]): entry
        for entry in existing.get("partitions", [])
        if isinstance(entry, dict) and "panel" in entry and "split" in entry
    }
    merged.update({(entry["panel"], entry["split"]): entry for entry in receipts})
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "formal": all(bool(entry.get("formal")) for entry in merged.values()),
        "partitions": [merged[key] for key in sorted(merged)],
        "updated_at_utc": datetime.now(UTC).isoformat(),
    }
    write_json(manifest_path, manifest)
    return manifest


def verify_partition(
    config: Mapping[str, Any],
    panel: str,
    split: str,
    *,
    base: str | Path | None = None,
    expect_formal: bool = True,
) -> dict[str, Any]:
    rows = load_roots(panel, split, base=base)
    expected = split_root_count(config, split)
    if expect_formal and len(rows) != expected:
        raise ContractError(f"{panel}/{split}: expected {expected} root dyads, got {len(rows)}")
    if not rows:
        raise ContractError(f"{panel}/{split}: empty root bank")
    if len({row["root_id"] for row in rows}) != len(rows):
        raise ContractError(f"{panel}/{split}: duplicate root_id")
    if any(row["root_id"] != row["dyad_id"] for row in rows):
        raise ContractError("root_id and dyad_id must be identical")
    counts = Counter(
        (
            row["factor_cell"]["topology"],
            row["factor_cell"]["probe_cost_direction"],
            row["factor_cell"]["button_position"],
        )
        for row in rows
    )
    if set(counts) != set(factor_cells(config)) or len(set(counts.values())) != 1:
        raise ContractError(f"{panel}/{split}: factor cells are not exactly balanced")

    orbits: set[str] = set()
    disagreement = 0
    decision_rows = 0
    for row in rows:
        if "target" in row or "true_target" in row:
            raise ContractError("private target leaked into a root record")
        if tuple(row["priors_p_green"]) != tuple(
            config["design"]["panels"][panel]["priors_p_green"]
        ):
            raise ContractError("root prior variants do not match the panel")
        if len(row["levels"]) != int(config["task"]["levels_per_root"]):
            raise ContractError("a root dyad does not contain exactly L1 and L2")
        recomputed_cap = 0
        for level in row["levels"]:
            layout = layout_from_dict(level["layout"])
            if layout_id(layout) != level["layout_id"]:
                raise ContractError("layout identity mismatch")
            orbit = layout_orbit_key(layout)
            if orbit != level["layout_orbit_id"] or orbit in orbits:
                raise ContractError("duplicate or incorrect D4 orbit")
            orbits.add(orbit)
            audit = audit_layout(layout)
            for key in ("oracle_green", "oracle_blue", "probe_cost_direction", "button_position"):
                if audit[key] != level["audit"][key]:
                    raise ContractError(f"layout audit changed: {key}")
            if layout.topology != row["factor_cell"]["topology"]:
                raise ContractError("topology label changed")
            if audit["probe_cost_direction"] != row["factor_cell"]["probe_cost_direction"]:
                raise ContractError("probe-cost label changed")
            if audit["button_position"] != row["factor_cell"]["button_position"]:
                raise ContractError("button-position label changed")
            eligibility = reversal_feasible_band_audit(
                layout,
                config["design"]["panels"]["prior_conditioned_goal_ordering"]["priors_p_green"],
                minimum_unique_teacher_gap=float(
                    config["design"]["layout"]["minimum_unique_teacher_expected_cost_gap"]
                ),
            )
            if eligibility != level.get("eligibility_audit"):
                raise ContractError("reversal-feasible eligibility audit changed")
            if (
                config["design"]["layout"]["require_context_independent_reversal_feasible_band"]
                and not eligibility["eligible"]
            ):
                raise ContractError("layout lies outside the registered reversal-feasible band")
            expected_decisions = _decision_audit(level["layout"], row["priors_p_green"])
            if expected_decisions != level.get("decision_audit"):
                raise ContractError("exact decision audit changed")
            recomputed_cap = max(
                recomputed_cap,
                try_both_action_cap(
                    layout, multiplier=int(config["budget"]["action_cap_multiplier"])
                ),
            )
            for decision in level["decision_audit"]:
                decision_rows += 1
                disagreement += int(bool(decision["active_progress_decision_disagreement"]))
        if recomputed_cap != int(row["shared_per_level_action_cap"]):
            raise ContractError("root action cap changed")
    return {
        "panel": panel,
        "split": split,
        "root_dyads": len(rows),
        "factor_cell_count": len(counts),
        "root_dyads_per_cell": sorted(set(counts.values()))[0],
        "layout_orbits": len(orbits),
        "decision_audit_rows": decision_rows,
        "active_progress_disagreement_fraction": disagreement / decision_rows,
        "path": str(roots_path(panel, split, base=base)),
        "sha256": file_sha256(roots_path(panel, split, base=base)),
    }


def verify_data(
    config: Mapping[str, Any],
    *,
    base: str | Path | None = None,
    panels: Sequence[str] = PANELS,
    splits: Sequence[str] = SPLITS,
    expect_formal: bool = True,
) -> dict[str, Any]:
    manifest = verify_manifest(
        config,
        base=base,
        panels=panels,
        splits=splits,
        expect_formal=expect_formal,
    )
    receipts = [
        verify_partition(config, panel, split, base=base, expect_formal=expect_formal)
        for split in splits
        for panel in panels
    ]
    orbit_owner: dict[str, tuple[str, str, str]] = {}
    for split in splits:
        for panel in panels:
            for row in load_roots(panel, split, base=base):
                for level in row["levels"]:
                    orbit = str(level["layout_orbit_id"])
                    owner = (panel, split, str(row["root_id"]))
                    if orbit in orbit_owner and orbit_owner[orbit] != owner:
                        raise ContractError(
                            f"D4 orbit crosses root banks: {orbit_owner[orbit]} and {owner}"
                        )
                    orbit_owner[orbit] = owner
    report = {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "formal": expect_formal,
        "manifest": manifest,
        "partitions": receipts,
        "cross_partition_d4_overlap": 0,
    }
    audit_path = data_paths(base)["audits"] / "data_audit.json"
    write_json(audit_path, report)
    report["audit_path"] = str(audit_path)
    report["audit_sha256"] = file_sha256(audit_path)
    return report
