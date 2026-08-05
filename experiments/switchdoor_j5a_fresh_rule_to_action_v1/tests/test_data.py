from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

import pytest

from visual_rule_baseline.core import ALL_RULES, RULE_BY_ID, compatible_rules, execute

from j5_rule_to_action.common import ContractError, read_json, read_jsonl, write_json
from j5_rule_to_action.config import load_config
from j5_rule_to_action.data import (
    FRAME_SCHEMA,
    PRIVATE_SCHEMA,
    PUBLIC_PATH_ID,
    PUBLIC_SCHEMA,
    RECEIPT_SCHEMA,
    ROOT_SCHEMA,
    SUPPORT_ACTIONS,
    audit_dataset,
    build_root_bundles,
    materialize_dataset,
)


PACKAGE = Path(__file__).resolve().parents[1]


def _config() -> dict:
    return load_config(PACKAGE)


def _empty_registry(path: Path) -> Path:
    write_json(
        path,
        {
            "schema_version": 1,
            "algorithm": "d4_geometry_plus_global_red_blue_exchange_v1",
            "source_count": 0,
            "unique_orbit_count": 0,
            "unique_png_count": 0,
            "sources": [],
            "orbit_hashes": [],
            "png_hashes": [],
        },
    )
    return path


def test_formal_root_contract_is_deterministic_balanced_and_fresh() -> None:
    config = _config()
    first = build_root_bundles(config)
    second = build_root_bundles(config)
    assert first == second
    assert Counter(root.split for root in first) == {
        "development": 8,
        "confirmation": 64,
    }
    assert len({root.root_id for root in first}) == 72
    orbits = [value for root in first for value in root.orbit_hashes.values()]
    assert len(orbits) == 72 * 3
    assert len(set(orbits)) == len(orbits)
    for split, expected in (("development", 8), ("confirmation", 64)):
        colors = Counter(
            root.support_switch.value for root in first if root.split == split
        )
        assert colors == {"red": expected // 2, "blue": expected // 2}


def test_support_trace_and_functional_tasks_isolate_both_rule_fields() -> None:
    config = _config()
    roots = build_root_bundles(
        config,
        split_limits={"development": 2, "confirmation": 2},
    )
    for root in roots:
        spec = root.specs["support_evidence"]
        for rule in ALL_RULES:
            states = execute(spec, SUPPORT_ACTIONS, rule)
            assert compatible_rules(spec, SUPPORT_ACTIONS, states) == (rule,)
            mapping = root.task_validation["mapping_critical"][rule.config_id.value]
            response = root.task_validation["response_critical"][rule.config_id.value]
            assert mapping["flip_objective_success"] is False
            assert mapping["other_field_flip_operational_success"] is True
            assert response["other_field_flip_operational_success"] is True
            assert response["flip_failure_reason"] is not None
            expected_interactions = 2 if rule.config_id.value in {"C0", "C2"} else 3
            assert response["gold_switch_interactions"] == {
                "red": expected_interactions,
                "blue": expected_interactions,
            }


def test_prior_orbit_changes_the_admitted_root_without_changing_budget() -> None:
    config = _config()
    original = build_root_bundles(
        config,
        split_limits={"development": 1, "confirmation": 0},
    )[0]
    replacement = build_root_bundles(
        config,
        prior_orbits=set(original.orbit_hashes.values()),
        split_limits={"development": 1, "confirmation": 0},
    )[0]
    assert replacement.root_id != original.root_id
    assert not (
        set(replacement.orbit_hashes.values()) & set(original.orbit_hashes.values())
    )


def test_smoke_materialization_is_isolated_replayable_and_audited(
    tmp_path: Path,
) -> None:
    config = _config()
    registry = _empty_registry(tmp_path / "prior.json")
    output = tmp_path / "dataset"
    receipt = materialize_dataset(
        output,
        config=config,
        prior_registry_path=registry,
        split_limits={"development": 1, "confirmation": 0},
    )
    assert receipt["schema_version"] == RECEIPT_SCHEMA
    assert receipt["formal"] is False
    assert receipt["root_counts"] == {"development": 1, "confirmation": 0}
    assert receipt["sample_counts"] == {"development": 4, "confirmation": 0}
    assert receipt["performance_gate"] is None
    assert receipt["unique_layout_orbits"] == 3

    public = read_jsonl(output / "public/development_samples.jsonl")
    labels = read_jsonl(output / "scorer_only/development_labels.jsonl")
    roots = read_jsonl(output / "scorer_only/roots.jsonl")
    frames = read_jsonl(output / "public/frames.jsonl")
    assert len(public) == len(labels) == 4
    assert [row["sample_id"] for row in public] == sorted(
        row["sample_id"] for row in public
    )
    assert len(roots) == 1
    assert {row["gold_rule_id"] for row in labels} == set(RULE_BY_ID)
    assert set(roots[0]) == {
        "schema_version",
        "root_id",
        "split",
        "root_index",
        "candidate_index",
        "support_switch_color",
        "sample_ids",
        "layout_orbit_hashes",
        "world_specs",
        "task_specs",
    }
    assert roots[0]["schema_version"] == ROOT_SCHEMA

    h0: set[str] = set()
    q0: set[str] = set()
    histories: set[tuple[str, ...]] = set()
    for row in public:
        assert set(row) == {"schema_version", "sample_id", "split", "paths"}
        assert row["schema_version"] == PUBLIC_SCHEMA
        serialized = json.dumps(row, sort_keys=True)
        for forbidden in (
            "root_id",
            "gold_artifact",
            "world_spec",
            "task_spec",
            "switch_mapping",
            "door_response",
            "mapping_critical",
            "response_critical",
        ):
            assert forbidden not in serialized
        direct = row["paths"][PUBLIC_PATH_ID]["payload"]
        support = direct["support_history"]["frames"]
        h0.add(support[0]["png_sha256"])
        q0.add(direct["query_context"]["current_frame"]["png_sha256"])
        histories.add(tuple(frame["png_sha256"] for frame in support))
    assert len(h0) == len(q0) == 1
    assert len(histories) == 4

    for label in labels:
        assert set(label) == {
            "schema_version",
            "sample_id",
            "root_id",
            "split",
            "gold_rule_id",
            "gold_artifact",
            "world_specs",
            "task_specs",
            "validation",
        }
        assert label["schema_version"] == PRIVATE_SCHEMA
        assert set(label["world_specs"]) == {
            "mapping_critical",
            "response_critical",
        }
        assert set(label["task_specs"]) == {
            "mapping_critical",
            "response_critical",
        }
        assert {
            role: label["validation"]["functional_tasks"][role][
                "gold_shortest_actions"
            ]
            for role in ("mapping_critical", "response_critical")
        }

    assert len(frames) == receipt["unique_png_files"]
    for row in frames:
        assert row["schema_version"] == FRAME_SCHEMA
        assert row["width"] == row["height"] == 896
        assert "root_id" not in row and "gold_rule_id" not in row
        image = output / "public" / row["image_path"]
        assert image.is_file()
    assert audit_dataset(
        output,
        config=config,
        prior_registry_path=registry,
        expect_formal=False,
    ) == {
        "roots": 1,
        "samples": 4,
        "unique_layout_orbits": 3,
        "unique_png_files": len(frames),
        "formal": False,
        "performance_gate": None,
    }


def test_audit_rejects_a_prior_png_overlap(tmp_path: Path) -> None:
    config = _config()
    registry = _empty_registry(tmp_path / "prior.json")
    output = tmp_path / "dataset"
    materialize_dataset(
        output,
        config=config,
        prior_registry_path=registry,
        split_limits={"development": 1, "confirmation": 0},
    )
    frames = read_jsonl(output / "public/frames.jsonl")
    registry_value = read_json(registry)
    registry_value["png_hashes"] = [frames[0]["png_sha256"]]
    registry_value["unique_png_count"] = 1
    write_json(registry, registry_value)
    receipt = read_json(output / "receipt.json")
    receipt["prior_registry_sha256"] = __import__(
        "hashlib"
    ).sha256(registry.read_bytes()).hexdigest()
    receipt["prior_png_count"] = 1
    write_json(output / "receipt.json", receipt)
    with pytest.raises(ContractError, match="frame manifest"):
        audit_dataset(
            output,
            config=config,
            prior_registry_path=registry,
            expect_formal=False,
        )
