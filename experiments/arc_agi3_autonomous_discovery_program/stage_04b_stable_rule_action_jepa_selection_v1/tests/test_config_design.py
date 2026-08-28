from __future__ import annotations

from switchdoor_stage4b.config import PREDICTOR_IDS, READOUT_IDS, load_config
from switchdoor_stage4b.design import (
    confirmation_jobs,
    development_jobs,
    job_manifest,
    stabilization_jobs,
)
from switchdoor_stage4b.population import confirmation_registry, prior_orbit_union


def _selection_lock() -> dict[str, object]:
    return {
        "selected_pipeline": {
            "candidate_id": "P3_condition_tokens_paired_delta",
            "optimizer_recipe": "stabilized",
            "checkpoint_epoch": 40,
            "weight_mode": "ema",
            "readout_id": "V2_five_action_listwise_ce",
            "readout_checkpoint_epoch": 40,
            "readout_weight_mode": "raw",
        }
    }


def test_config_registers_closed_candidate_rosters() -> None:
    config = load_config()
    assert tuple(row["candidate_id"] for row in config["predictor_candidates"]) == PREDICTOR_IDS
    assert tuple(row["readout_id"] for row in config["readout_candidates"]) == READOUT_IDS
    assert config["encoder"]["frozen"] is True
    assert "recursive_latent_rollout" in config["scope"]["excluded"]


def test_job_cartesian_products_are_exact_and_unique() -> None:
    development = development_jobs()
    assert len(development) == 150
    assert sum(job.kind == "predictor" for job in development) == 120
    assert sum(job.kind == "readout" for job in development) == 18
    assert sum(job.kind == "direct_policy" for job in development) == 12
    assert len({job.job_id for job in development}) == len(development)
    assert len(stabilization_jobs(PREDICTOR_IDS[2])) == 24
    selection = _selection_lock()
    selection["selected_pipeline"]["checkpoint_epoch"] = 20
    selection["selected_pipeline"]["readout_checkpoint_epoch"] = 20
    confirmation = confirmation_jobs(selection)
    assert len(confirmation) == 76
    assert {job.max_epochs for job in confirmation} == {40}
    manifest = job_manifest(development)
    assert manifest["job_count"] == 150
    assert len(manifest["jobs_sha256"]) == 64


def test_fresh_confirmation_is_256_new_l3_orbits() -> None:
    fresh = confirmation_registry()
    excluded = prior_orbit_union()
    assert len(fresh) == 256
    assert all(root.level_id == "L3" for root in fresh)
    assert all(root.fork_switches == ("red", "blue") for root in fresh)
    assert not ({(root.level_id, root.canonical_rows) for root in fresh} & excluded)
