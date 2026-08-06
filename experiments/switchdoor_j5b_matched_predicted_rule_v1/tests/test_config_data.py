from __future__ import annotations

import copy
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from j5b_matched.common import ContractError, read_jsonl
from j5b_matched.config import (
    CONDITIONS,
    contract_summary,
    load_config,
    validate_config,
)
from j5b_matched.data import (
    PUBLIC_PATH_ID,
    audit_dataset,
    build_root_bundles,
    materialize_dataset,
)

from .helpers import PACKAGE, empty_registry


def test_config_freezes_one_paired_question_without_a_performance_gate() -> None:
    config = load_config(PACKAGE)
    summary = contract_summary(PACKAGE)
    assert config["conditions"] == list(CONDITIONS)
    assert summary == {
        "protocol_id": "switchdoor-j5b-matched-predicted-rule-v1",
        "status": "frozen_reference_implementation",
        "conditions": list(CONDITIONS),
        "development_roots": 8,
        "confirmation_roots": 64,
        "formal_requests": 512,
        "primary_metric": "root_macro_full_rule_exact",
        "primary_contrast": (
            "predicted_query_matched_minus_observed_query_matched"
        ),
        "performance_gate": None,
    }
    assert config["model_run"]["performance_gate"] is None
    assert config["evaluation"]["performance_gate"] is None
    assert config["front_end"]["encoder"]["frozen"] is True
    assert config["model_run"]["model_binding"]["new_training"] is False


@pytest.mark.parametrize(
    "mutation",
    (
        lambda value: value.__setitem__("conditions", [CONDITIONS[0]]),
        lambda value: value["matching_contract"].__setitem__("same_record_count", 9),
        lambda value: value["model_run"].__setitem__("performance_gate", 0.8),
        lambda value: value["evaluation"].__setitem__("performance_gate", 0.8),
    ),
)
def test_validator_rejects_scientific_contract_drift(
    mutation,
) -> None:  # type: ignore[no-untyped-def]
    config = copy.deepcopy(load_config(PACKAGE))
    mutation(config)
    with pytest.raises(ContractError):
        validate_config(config, base=PACKAGE)


def test_root_generation_is_deterministic_balanced_and_orbit_disjoint() -> None:
    config = load_config(PACKAGE)
    limits = {"development": 2, "confirmation": 2}
    first = build_root_bundles(config, split_limits=limits)
    second = build_root_bundles(config, split_limits=limits)
    assert first == second
    assert Counter(root.split for root in first) == limits
    assert len({root.root_id for root in first}) == 4
    orbits = [value for root in first for value in root.orbit_hashes.values()]
    assert len(orbits) == 12
    assert len(set(orbits)) == len(orbits)
    for split in limits:
        colors = [root.support_switch.value for root in first if root.split == split]
        assert colors == ["red", "blue"]

    excluded = set(first[0].orbit_hashes.values())
    replacement = build_root_bundles(
        config,
        prior_orbits=excluded,
        split_limits={"development": 1, "confirmation": 0},
    )[0]
    assert replacement.root_id != first[0].root_id
    assert not (set(replacement.orbit_hashes.values()) & excluded)


def test_smoke_dataset_replays_and_preserves_root_level_pairing(tmp_path: Path) -> None:
    config = load_config(PACKAGE)
    registry = empty_registry(tmp_path / "prior.json")
    data_dir = tmp_path / "data"
    receipt = materialize_dataset(
        data_dir,
        config=config,
        prior_registry_path=registry,
        split_limits={"development": 1, "confirmation": 1},
    )
    assert receipt["formal"] is False
    assert receipt["root_counts"] == {"development": 1, "confirmation": 1}
    assert receipt["sample_counts"] == {"development": 4, "confirmation": 4}
    assert receipt["rules_per_root"] == 4
    assert receipt["unique_layout_orbits"] == 6
    assert receipt["performance_gate"] is None

    audit = audit_dataset(
        data_dir,
        config=config,
        prior_registry_path=registry,
        expect_formal=False,
    )
    assert audit["roots"] == 2
    assert audit["samples"] == 8
    assert audit["unique_layout_orbits"] == 6
    assert audit["formal"] is False
    assert audit["performance_gate"] is None

    labels = read_jsonl(data_dir / "scorer_only/roots.jsonl")
    root_by_sample = {
        sample_id: root["root_id"]
        for root in labels
        for sample_id in root["sample_ids"]
    }
    q0_by_root: dict[str, set[str]] = defaultdict(set)
    history_by_root: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for split in ("development", "confirmation"):
        public = read_jsonl(data_dir / "public" / f"{split}_samples.jsonl")
        private = read_jsonl(data_dir / "scorer_only" / f"{split}_labels.jsonl")
        assert {row["gold_rule_id"] for row in private} == {"C0", "C1", "C2", "C3"}
        for row in public:
            root_id = root_by_sample[row["sample_id"]]
            payload = row["paths"][PUBLIC_PATH_ID]["payload"]
            assert payload["support_history"]["actions"] == ["interact", "interact"]
            assert payload["query_context"]["actions"] == ["interact", "interact"]
            assert len(payload["support_history"]["frames"]) == 3
            assert len(payload["query_context"]["frames"]) == 3
            q0_by_root[root_id].add(
                payload["query_context"]["frames"][0]["png_sha256"]
            )
            history_by_root[root_id].add(
                tuple(
                    frame["png_sha256"]
                    for frame in payload["support_history"]["frames"]
                )
            )
    assert all(len(values) == 1 for values in q0_by_root.values())
    assert all(len(values) == 4 for values in history_by_root.values())
