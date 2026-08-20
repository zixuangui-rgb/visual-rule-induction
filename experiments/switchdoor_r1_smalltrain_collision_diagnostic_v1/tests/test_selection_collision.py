from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from switchdoor_r1_diag.collision import (
    CollisionContractError,
    audit_exact_public_input_collisions,
    describe_near_public_input_pairs,
    validate_exact_collision_groups_artifact,
    write_exact_collision_groups_jsonl,
)
from switchdoor_r1_diag.selection import (
    DEFAULT_D4_ORDER,
    DEFAULT_PALETTE_ORDER,
    DEFAULT_TOPOLOGY_ORDER,
    REGISTERED_SELECTION_SEED,
    select_nested_train_roots,
    selected_root_ids,
)

DIAGNOSTIC_PROTOCOL = "switchdoor-r1-smalltrain-collision-diagnostic-v1"
SOURCE_PROTOCOL = "switchdoor-r1-oracle-rule-context-adapter-v1"


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode()
    ).hexdigest()


def _stratum_id(topology: str, orientation: str, palette: str) -> str:
    return f"topology={topology}|d4={orientation}|palette={palette}"


def _selection_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    root_index = 0
    for topology in DEFAULT_TOPOLOGY_ORDER:
        for orientation in DEFAULT_D4_ORDER:
            for palette in DEFAULT_PALETTE_ORDER:
                for duplicate in range(2):
                    rows.append(
                        {
                            "protocol_id": SOURCE_PROTOCOL,
                            "split": "train",
                            "root_index": root_index,
                            "root_id": f"root-{root_index:03d}-{duplicate}",
                            "orbit_id": f"orbit-{root_index:03d}-{duplicate}",
                            "stratum_id": _stratum_id(topology, orientation, palette),
                            "stratum": {
                                "topology_family": topology,
                                "d4_orientation": orientation,
                                "palette_slot_permutation": palette,
                            },
                        }
                    )
                    root_index += 1
    return rows


def test_selector_is_seeded_manifest_order_invariant_and_nested() -> None:
    rows = _selection_rows()
    first = select_nested_train_roots(
        rows,
        protocol_id=DIAGNOSTIC_PROTOCOL,
        source_protocol_id=SOURCE_PROTOCOL,
        selection_seed=REGISTERED_SELECTION_SEED,
        expected_train_root_count=64,
    )
    reverse = select_nested_train_roots(
        list(reversed(rows)),
        protocol_id=DIAGNOSTIC_PROTOCOL,
        source_protocol_id=SOURCE_PROTOCOL,
        selection_seed=REGISTERED_SELECTION_SEED,
        expected_train_root_count=64,
    )
    outcome_mutated = [
        {
            **row,
            "diagnostic_test_target": f"target-{index}",
            "diagnostic_test_feature": [float(index), -float(index)],
            "diagnostic_test_model_score": 1.0 - index / len(rows),
        }
        for index, row in enumerate(rows)
    ]
    mutated = select_nested_train_roots(
        outcome_mutated,
        protocol_id=DIAGNOSTIC_PROTOCOL,
        source_protocol_id=SOURCE_PROTOCOL,
        selection_seed=REGISTERED_SELECTION_SEED,
        expected_train_root_count=64,
    )
    assert first["selection_sha256"] == reverse["selection_sha256"]
    assert first["selection_sha256"] == mutated["selection_sha256"]
    roots_16 = selected_root_ids(first, 16)
    roots_32 = selected_root_ids(first, 32)
    assert set(roots_16) < set(roots_32)

    first_stratum = _stratum_id("parallel", "r0", "identity")
    candidates = [row for row in rows if row["stratum_id"] == first_stratum]
    expected = min(
        candidates,
        key=lambda row: (
            _canonical_sha256(
                {
                    "protocol_id": DIAGNOSTIC_PROTOCOL,
                    "selection_seed": REGISTERED_SELECTION_SEED,
                    "stratum_id": first_stratum,
                    "root_id": row["root_id"],
                    "orbit_id": row["orbit_id"],
                }
            ),
            row["root_id"],
        ),
    )
    selected = first["panels"]["32"]["roots"]
    assert (
        next(row for row in selected if row["stratum_id"] == first_stratum)["root_id"]
        == expected["root_id"]
    )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _FakeStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        h_null_path = root / "h_null.npy"
        np.save(h_null_path, np.asarray([0.25, -0.25], dtype=np.float32))
        h_null_sha256 = _file_sha256(h_null_path)
        state_sha256 = "a" * 64
        self.receipt = {
            "split": "train",
            "roots": 4,
            "receipt_sha256": "b" * 64,
            "source_identities": {
                "predictors": {
                    "1": {
                        "seed": 1,
                        "state_sha256": state_sha256,
                    }
                }
            },
            "float32_to_registered_float16_mse": {"maximum": 1.0e-6},
        }
        move_current = np.zeros((2, 2), dtype=np.float16)
        move_target = np.ones((2, 2), dtype=np.float16)
        interact_current = np.full((2, 2), 2.0, dtype=np.float16)
        self._rows = {
            "root-0": {
                "row_id": "row-0",
                "root_id": "root-0",
                "context_id": "move-a",
                "rule_id": "C0",
                "action_index": 0,
                "true_effect": {"kind": "move"},
                "current": move_current,
                "target": move_target,
            },
            "root-1": {
                "row_id": "row-1",
                "root_id": "root-1",
                "context_id": "move-b",
                "rule_id": "C3",
                "action_index": 0,
                "true_effect": {"kind": "move"},
                "current": move_current.copy(),
                "target": move_target.copy(),
            },
            "root-2": {
                "row_id": "row-2",
                "root_id": "root-2",
                "context_id": "interact-a",
                "rule_id": "C0",
                "action_index": 4,
                "true_effect": {"kind": "open"},
                "current": interact_current,
                "target": np.full((2, 2), 3.0, dtype=np.float16),
            },
            "root-3": {
                "row_id": "row-3",
                "root_id": "root-3",
                "context_id": "interact-b",
                "rule_id": "C0",
                "action_index": 4,
                "true_effect": {"kind": "toggle"},
                "current": interact_current.copy(),
                "target": np.full((2, 2), 4.0, dtype=np.float16),
            },
        }
        self.rows_by_root = {root_id: [row] for root_id, row in self._rows.items()}
        self.records = {
            (str(row["row_id"]), 1): {
                "formal_history_context_path": h_null_path.name,
                "formal_history_context_sha256": h_null_sha256,
            }
            for row in self._rows.values()
        }

    def evaluation_batch(
        self,
        root_ids: tuple[str, ...],
        *,
        lineage_seed: int,
        include_actual_history: bool,
    ) -> dict[str, object]:
        assert lineage_seed == 1
        assert include_actual_history is False
        selected = [self._rows[root_id] for root_id in root_ids]
        return {
            "rows": [
                {key: value for key, value in row.items() if key not in {"current", "target"}}
                for row in selected
            ],
            "current_latent": np.stack([row["current"] for row in selected]),
            "target_latent": np.stack([row["target"] for row in selected]),
        }


def test_exact_collision_separates_repeats_and_contradictions(tmp_path: Path) -> None:
    report = audit_exact_public_input_collisions(
        _FakeStore(tmp_path),
        residual_scale_by_lineage={1: 1.0},
        expected_root_count=4,
        expected_lineage_seeds=(1,),
        rows_per_root=1,
        latent_shape=(2, 2),
        history_context_shape=(2,),
        chunk_roots=2,
    )
    assert report["same_target_repeat_groups"] == 1
    assert report["contradictory_collision_groups"] == 1
    assert report["hard_gate"]["pass"] is False
    groups = report["complete_duplicate_groups"]
    assert len(groups) == 2
    contradiction = next(row for row in groups if row["group_type"] == "contradictory_collision")
    assert len(contradiction["members"]) == 2
    assert all("target_latent_tensor_sha256" in row for row in contradiction["members"])
    assert contradiction["target_normalized_delta_separation"]["minimum_raw_float32_mse"] > 0.0

    artifact = write_exact_collision_groups_jsonl(tmp_path / "groups.jsonl", report)
    assert artifact["group_rows"] == 2
    assert artifact["raw_member_rows"] == 4
    assert len((tmp_path / "groups.jsonl").read_text().splitlines()) == 2
    persisted = dict(report)
    persisted.pop("complete_duplicate_groups")
    persisted["complete_groups_artifact"] = artifact
    verified = validate_exact_collision_groups_artifact(persisted)
    assert verified["status"] == "verified"

    forged = dict(persisted)
    forged_artifact = dict(artifact)
    forged_artifact["raw_member_rows"] = 3
    forged["complete_groups_artifact"] = forged_artifact
    with pytest.raises(CollisionContractError, match="receipt counts"):
        validate_exact_collision_groups_artifact(forged)


class _NearStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        h_null_path = root / "near_h_null.npy"
        np.save(h_null_path, np.asarray([0.0, 0.0], dtype=np.float32))
        h_null_sha256 = _file_sha256(h_null_path)
        self.receipt = {
            "split": "train",
            "roots": 32,
            "receipt_sha256": "c" * 64,
            "source_identities": {"predictors": {"1": {"seed": 1, "state_sha256": "d" * 64}}},
            "float32_to_registered_float16_mse": {"maximum": 1.0e-6},
        }
        self._rows: dict[str, list[dict[str, object]]] = {}
        self.records: dict[tuple[str, int], dict[str, str]] = {}
        for root_index in range(32):
            root_id = f"near-root-{root_index:02d}"
            root_rows: list[dict[str, object]] = []
            for row_index in range(2):
                value = np.float16(10.0 + 2.0 * root_index + row_index)
                if (root_index, row_index) in {(0, 0), (1, 0)}:
                    value = np.float16(0.0)
                elif (root_index, row_index) == (0, 1):
                    value = np.float16(0.001)
                row_id = f"near-row-{root_index:02d}-{row_index}"
                current = np.full((2, 2), value, dtype=np.float16)
                root_rows.append(
                    {
                        "row_id": row_id,
                        "root_id": root_id,
                        "context_id": f"near-context-{root_index:02d}-{row_index}",
                        "rule_id": "C0",
                        "action_index": 4,
                        "true_effect": {"kind": "open"},
                        "current": current,
                        "target": current + np.float16(1.0),
                    }
                )
                self.records[(row_id, 1)] = {
                    "formal_history_context_path": h_null_path.name,
                    "formal_history_context_sha256": h_null_sha256,
                }
            self._rows[root_id] = root_rows
        self.rows_by_root = self._rows

    def evaluation_batch(
        self,
        root_ids: tuple[str, ...],
        *,
        lineage_seed: int,
        include_actual_history: bool,
    ) -> dict[str, object]:
        assert lineage_seed == 1
        assert include_actual_history is False
        selected = [row for root_id in root_ids for row in self._rows[root_id]]
        return {
            "rows": [
                {key: value for key, value in row.items() if key not in {"current", "target"}}
                for row in selected
            ],
            "current_latent": np.stack([row["current"] for row in selected]),
            "target_latent": np.stack([row["target"] for row in selected]),
        }


def test_near_scan_keeps_cross_root_pair_when_exact_input_repeats(tmp_path: Path) -> None:
    store = _NearStore(tmp_path)
    report = describe_near_public_input_pairs(
        store,
        root_ids=tuple(store.rows_by_root),
        residual_scale_by_lineage={1: 1.0},
        parent_tau=0.1,
        expected_lineage_seeds=(1,),
        rows_per_root=2,
        latent_shape=(2, 2),
        history_context_shape=(2,),
    )
    pairs = {
        frozenset((row["left"]["row_id"], row["right"]["row_id"])) for row in report["near_pairs"]
    }
    assert frozenset(("near-row-00-1", "near-row-01-0")) in pairs
    assert report["exact_duplicate_input_pairs_excluded"] >= 1
