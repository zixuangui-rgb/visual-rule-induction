"""Score-independent nested selection of the registered R1 train roots."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_TOPOLOGY_ORDER = ("parallel", "crossed")
DEFAULT_D4_ORDER = (
    "r0",
    "r90",
    "r180",
    "r270",
    "mx",
    "mx_r90",
    "mx_r180",
    "mx_r270",
)
DEFAULT_PALETTE_ORDER = ("identity", "swap")
REGISTERED_SELECTION_SEED = 2026082101


class SelectionContractError(ValueError):
    """The frozen small-train root-selection contract was violated."""


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_nonempty_string(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise SelectionContractError(f"{label} must be a nonempty string")
    return value


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise SelectionContractError(f"{label} must be a lowercase SHA-256")
    return value


def _selection_rank(
    *,
    protocol_id: str,
    selection_seed: int,
    stratum_id: str,
    root_id: str,
    orbit_id: str,
) -> str:
    """Hash exactly the selector material registered in experiment.json."""

    return _canonical_sha256(
        {
            "protocol_id": protocol_id,
            "selection_seed": selection_seed,
            "stratum_id": stratum_id,
            "root_id": root_id,
            "orbit_id": orbit_id,
        }
    )


def _registered_strata(
    topology_order: Sequence[str],
    d4_orientation_order: Sequence[str],
    palette_order: Sequence[str],
) -> tuple[tuple[str, str, str], ...]:
    topology = tuple(topology_order)
    orientations = tuple(d4_orientation_order)
    palettes = tuple(palette_order)
    if (
        topology != DEFAULT_TOPOLOGY_ORDER
        or orientations != DEFAULT_D4_ORDER
        or palettes != DEFAULT_PALETTE_ORDER
    ):
        raise SelectionContractError("R1 public stratum factor order changed")
    result = tuple(
        (topology_family, orientation, palette)
        for topology_family in topology
        for orientation in orientations
        for palette in palettes
    )
    if len(result) != 32 or len(set(result)) != 32:
        raise SelectionContractError("R1 must expose 32 unique public strata")
    return result


def _stratum_id(key: tuple[str, str, str]) -> str:
    topology, orientation, palette = key
    return f"topology={topology}|d4={orientation}|palette={palette}"


def _validate_root(
    row: Mapping[str, Any],
    *,
    protocol_id: str,
    known_strata: set[tuple[str, str, str]],
) -> tuple[str, str, int, tuple[str, str, str]]:
    if row.get("protocol_id") != protocol_id or row.get("split") != "train":
        raise SelectionContractError("root does not belong to the bound R1 train manifest")
    root_id = _require_nonempty_string(row.get("root_id"), label="root_id")
    orbit_id = _require_nonempty_string(row.get("orbit_id"), label="orbit_id")
    root_index = row.get("root_index")
    if isinstance(root_index, bool) or not isinstance(root_index, int) or root_index < 0:
        raise SelectionContractError(f"root {root_id} has an invalid root_index")
    stratum = row.get("stratum")
    if not isinstance(stratum, Mapping):
        raise SelectionContractError(f"root {root_id} lacks its public stratum fields")
    key = (
        _require_nonempty_string(stratum.get("topology_family"), label="topology_family"),
        _require_nonempty_string(stratum.get("d4_orientation"), label="d4_orientation"),
        _require_nonempty_string(
            stratum.get("palette_slot_permutation"),
            label="palette_slot_permutation",
        ),
    )
    if key not in known_strata or row.get("stratum_id") != _stratum_id(key):
        raise SelectionContractError(f"root {root_id} has an unregistered public stratum")
    return root_id, orbit_id, root_index, key


def select_nested_train_roots(
    roots: Sequence[Mapping[str, Any]],
    *,
    protocol_id: str,
    source_protocol_id: str,
    selection_seed: int,
    train_manifest_sha256: str | None = None,
    expected_train_root_count: int = 4096,
    topology_order: Sequence[str] = DEFAULT_TOPOLOGY_ORDER,
    d4_orientation_order: Sequence[str] = DEFAULT_D4_ORDER,
    palette_order: Sequence[str] = DEFAULT_PALETTE_ORDER,
) -> dict[str, Any]:
    """Choose nested 16/32-root panels without looking at tensors or scores.

    The 32-root panel takes the minimum registered seeded identity hash within
    each public stratum. The nested 16-root panel uses the preregistered
    one-half fraction ``palette_index == (topology_index + d4_index) % 2``.
    ``root_index`` is validated as manifest identity but never used for ranking.
    """

    protocol = _require_nonempty_string(protocol_id, label="protocol_id")
    source_protocol = _require_nonempty_string(
        source_protocol_id,
        label="source_protocol_id",
    )
    if (
        isinstance(selection_seed, bool)
        or not isinstance(selection_seed, int)
        or selection_seed != REGISTERED_SELECTION_SEED
    ):
        raise SelectionContractError(f"selection_seed must remain {REGISTERED_SELECTION_SEED}")
    if isinstance(expected_train_root_count, bool) or expected_train_root_count <= 0:
        raise SelectionContractError("expected_train_root_count must be positive")
    if train_manifest_sha256 is not None:
        _require_sha256(train_manifest_sha256, label="train_manifest_sha256")
    registered = _registered_strata(
        topology_order,
        d4_orientation_order,
        palette_order,
    )
    if len(roots) != expected_train_root_count:
        raise SelectionContractError(
            f"complete train manifest requires {expected_train_root_count} roots"
        )
    if expected_train_root_count % len(registered):
        raise SelectionContractError("train root denominator is not divisible by 32 strata")

    by_stratum: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    root_ids: set[str] = set()
    orbit_ids: set[str] = set()
    root_indices: set[int] = set()
    known = set(registered)
    for source in roots:
        if not isinstance(source, Mapping):
            raise SelectionContractError("train manifest contains a non-object row")
        root_id, orbit_id, root_index, stratum = _validate_root(
            source,
            protocol_id=source_protocol,
            known_strata=known,
        )
        if root_id in root_ids or orbit_id in orbit_ids or root_index in root_indices:
            raise SelectionContractError("train root, orbit, or root_index identity is duplicated")
        root_ids.add(root_id)
        orbit_ids.add(orbit_id)
        root_indices.add(root_index)
        by_stratum[stratum].append(
            {
                "root_id": root_id,
                "orbit_id": orbit_id,
                "root_index": root_index,
                "stratum_id": _stratum_id(stratum),
                "selection_rank_sha256": _selection_rank(
                    protocol_id=protocol,
                    selection_seed=selection_seed,
                    stratum_id=_stratum_id(stratum),
                    root_id=root_id,
                    orbit_id=orbit_id,
                ),
            }
        )
    if root_indices != set(range(expected_train_root_count)):
        raise SelectionContractError("train root_index values are not the complete fixed range")
    expected_per_stratum = expected_train_root_count // len(registered)
    counts = Counter({key: len(by_stratum[key]) for key in registered})
    if set(by_stratum) != known or set(counts.values()) != {expected_per_stratum}:
        raise SelectionContractError("train manifest is not exactly balanced across 32 strata")

    selected_32: list[dict[str, Any]] = []
    selected_16: list[dict[str, Any]] = []
    topology_index = {value: index for index, value in enumerate(topology_order)}
    orientation_index = {value: index for index, value in enumerate(d4_orientation_order)}
    palette_index = {value: index for index, value in enumerate(palette_order)}
    for stratum in registered:
        candidates = sorted(
            by_stratum[stratum],
            key=lambda row: (row["selection_rank_sha256"], row["root_id"]),
        )
        chosen = dict(candidates[0])
        selected_32.append(chosen)
        topology, orientation, palette = stratum
        parity = (topology_index[topology] + orientation_index[orientation]) % 2
        if palette_index[palette] == parity:
            selected_16.append(chosen)

    if len(selected_32) != 32 or len(selected_16) != 16:
        raise SelectionContractError("nested diagnostic panel sizes differ from 16/32")
    ids_32 = [str(row["root_id"]) for row in selected_32]
    ids_16 = [str(row["root_id"]) for row in selected_16]
    if not set(ids_16) < set(ids_32):
        raise SelectionContractError("16-root panel is not a strict subset of the 32-root panel")

    balance_16 = {
        "topology_family": dict(
            Counter(row["stratum_id"].split("|")[0].split("=", 1)[1] for row in selected_16)
        ),
        "d4_orientation": dict(
            Counter(row["stratum_id"].split("|")[1].split("=", 1)[1] for row in selected_16)
        ),
        "palette_slot_permutation": dict(
            Counter(row["stratum_id"].split("|")[2].split("=", 1)[1] for row in selected_16)
        ),
    }
    expected_balance = {
        "topology_family": {value: 8 for value in topology_order},
        "d4_orientation": {value: 2 for value in d4_orientation_order},
        "palette_slot_permutation": {value: 8 for value in palette_order},
    }
    if balance_16 != expected_balance:
        raise SelectionContractError("16-root fractional panel lost registered marginal balance")

    panels = {
        "16": {
            "root_count": 16,
            "root_ids": ids_16,
            "roots": selected_16,
            "root_set_sha256": _canonical_sha256(ids_16),
            "balance": balance_16,
        },
        "32": {
            "root_count": 32,
            "root_ids": ids_32,
            "roots": selected_32,
            "root_set_sha256": _canonical_sha256(ids_32),
            "balance": {
                "topology_family": {value: 16 for value in topology_order},
                "d4_orientation": {value: 4 for value in d4_orientation_order},
                "palette_slot_permutation": {value: 16 for value in palette_order},
            },
        },
    }
    return {
        "schema_version": 1,
        "protocol_id": protocol,
        "source_protocol_id": source_protocol,
        "source_split": "train",
        "source_train_manifest_sha256": train_manifest_sha256,
        "source_train_root_count": expected_train_root_count,
        "selection_seed": selection_seed,
        "ranking": (
            "SHA256(canonical_json({protocol_id,selection_seed,stratum_id,root_id,orbit_id}))"
        ),
        "selection_uses_root_index": False,
        "selection_uses_model_tensor_or_score": False,
        "panel_16_fraction": "palette_index == (topology_index + d4_index) % 2",
        "panels": panels,
        "selection_sha256": _canonical_sha256(panels),
    }


def selected_root_ids(selection: Mapping[str, Any], panel_size: int) -> tuple[str, ...]:
    """Read one validated root-ID panel from a selection receipt."""

    if panel_size not in {16, 32}:
        raise SelectionContractError("diagnostic panel size must be 16 or 32")
    panels = selection.get("panels")
    if not isinstance(panels, Mapping):
        raise SelectionContractError("selection receipt lacks panels")
    panel = panels.get(str(panel_size))
    if not isinstance(panel, Mapping) or panel.get("root_count") != panel_size:
        raise SelectionContractError(f"selection receipt lacks the {panel_size}-root panel")
    values = panel.get("root_ids")
    if (
        not isinstance(values, list)
        or len(values) != panel_size
        or len(set(values)) != panel_size
        or not all(isinstance(value, str) and value for value in values)
    ):
        raise SelectionContractError(f"{panel_size}-root selection identities differ")
    return tuple(values)
