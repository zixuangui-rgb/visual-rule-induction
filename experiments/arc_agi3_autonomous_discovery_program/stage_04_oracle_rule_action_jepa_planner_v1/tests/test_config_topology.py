from __future__ import annotations

from collections import Counter

from switchdoor_three_level.config import load_config as load_environment_config

from switchdoor_stage4.audit import audit_design
from switchdoor_stage4.config import load_config
from switchdoor_stage4.topology import _accepted_variants, registry


def test_config_and_registry_denominators_are_consistent() -> None:
    config = load_config()
    roots = registry()
    assert len(roots) == 456
    assert Counter(root.split for root in roots) == Counter(config["population"]["root_counts"])
    assert len({(root.level_id, root.canonical_rows) for root in roots}) == len(roots)
    assert all(root.fork_switches == ("red", "blue") for root in registry("confirmation"))


def test_prior_level_orbits_are_excluded() -> None:
    config = load_config()
    population = config["population"]
    old = population["prior_orbit_exclusion"]
    selected = {(root.level_id, root.canonical_rows) for root in registry()}
    for index, raw_level in enumerate(load_environment_config()["levels"]):
        level = dict(raw_level)
        level_id = str(level["level_id"])
        old_rows = _accepted_variants(
            level,
            seed=int(old["source_generation_seed"]) + index * 10_003,
            target_count=int(old["first_accepted_orbits_by_level"][level_id]),
            legacy_mask_order=True,
        )
        assert not ({(level_id, rows) for rows in old_rows} & selected)


def test_exact_robust_potential_preflight_has_all_1024_cells() -> None:
    receipt = audit_design(full_cubes=False)
    assert receipt["exact_robust_potential_decision_cells"] == 1024
    assert receipt["performance_gate_applied"] is False
