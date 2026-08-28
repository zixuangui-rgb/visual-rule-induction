from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import replace

import pytest
from switchdoor_ab.contracts import ContractError
from switchdoor_ab.environment import SpecEpisodeEnv

import switchdoor_stage3.topology as topology_module
from switchdoor_stage3.config import load_config, scientific_config_sha256, validate_config
from switchdoor_stage3.topology import (
    ARMS,
    audit_stage3_topology,
    build_run_schedule,
    build_stage3_registry,
    root_manifest_rows,
)


def test_config_and_topology_close_the_frozen_design() -> None:
    config = load_config()
    assert len(scientific_config_sha256()) == 64
    assert config["analysis"]["primary_metric_id"] == ("episode_penalized_total_primitive_actions")
    audit = audit_stage3_topology()
    assert audit["status"] == "STAGE3_TOPOLOGY_VALID"
    assert audit["canonical_roots"] == 32
    assert audit["unique_execution_pairs"] == 32
    assert audit["historical_overlap"] == 0
    assert audit["model_free_exact_contrast"] == 1.5
    assert audit["run_blocks"] == 192
    assert audit["trajectory_rows"] == 384
    assert len(root_manifest_rows()) == 32


def test_schedule_pairs_mappings_and_balances_commit_and_arm_order() -> None:
    schedule = build_run_schedule()
    by_root_seed: dict[tuple[str, int], list[object]] = defaultdict(list)
    for block in schedule:
        by_root_seed[(block.root_id, block.model_seed)].append(block)
    assert len(by_root_seed) == 96
    assert all(len(rows) == 2 for rows in by_root_seed.values())
    assert all(len({row.initial_commit for row in rows}) == 1 for rows in by_root_seed.values())
    assert all(
        {row.mapping.value for row in rows} == {"same_color", "cross_color"}
        for rows in by_root_seed.values()
    )
    for seed in (0, 1, 2):
        commits = Counter(
            block.initial_commit.value
            for block in schedule
            if block.model_seed == seed and block.mapping.value == "same_color"
        )
        assert commits == {"SAME_COLOR": 16, "CROSS_COLOR": 16}
        first = Counter(block.arm_order[0] for block in schedule if block.model_seed == seed)
        assert first == {ARMS[0]: 32, ARMS[1]: 32}


def test_stage3_identity_is_new_identity_not_source_lineage() -> None:
    roots = build_stage3_registry()
    assert all(root.root_id != root.source_root_id for root in roots)
    assert len({root.root_id for root in roots}) == len(roots)
    assert len({root.source_root_id for root in roots}) == len(roots)


def test_scientific_tampering_is_rejected() -> None:
    config = deepcopy(load_config())
    config["analysis"]["primary_metric_id"] = "posthoc_metric"
    with pytest.raises(ContractError, match="primary metric"):
        validate_config(config)


def test_mapping_leak_in_real_public_reset_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LeakyEnvironment(SpecEpisodeEnv):
        def reset(self, mapping):
            observation = super().reset(mapping)
            if str(getattr(mapping, "value", mapping)) == "cross_color":
                return replace(observation, rgb_frame=observation.rgb_frame + b"mapping-leak")
            return observation

    monkeypatch.setattr(topology_module, "SpecEpisodeEnv", LeakyEnvironment)
    with pytest.raises(topology_module.Stage3TopologyError, match="mapping twins differ"):
        audit_stage3_topology()
