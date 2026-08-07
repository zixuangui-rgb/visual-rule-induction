from __future__ import annotations

from collections import Counter
import json

from j6_direct_latent.common import balanced_cross_episode_donor_plan, package_root
from j6_direct_latent.config import load_config
from j6_direct_latent.data import load_source_roots


def test_frozen_config_has_no_performance_gate() -> None:
    config = load_config()
    assert config["training"]["performance_gate"] is None
    assert config["evaluation"]["performance_gate"] is None
    assert config["encoder"]["frozen"] is True
    assert config["language_model"]["starting_adapter"] is None
    assert config["data"]["support_actions"] == ["INTERACT", "INTERACT"]


def test_committed_source_roots_are_complete_and_disjoint() -> None:
    config = load_config()
    rows = load_source_roots(package_root() / config["data"]["source_root_manifest"])
    assert Counter(row["j6_split"] for row in rows) == Counter(
        config["data"]["source_root_counts"]
    )
    assert len({row["source_root_id"] for row in rows}) == len(rows)
    assert len({row["visual_orbit_hash"] for row in rows}) == len(rows)


def test_prompts_do_not_expose_labels_or_identifiers() -> None:
    for name in ("state_alignment.txt", "rule_inference.txt"):
        text = (package_root() / "prompts" / name).read_text(encoding="utf-8")
        lowered = text.lower()
        for forbidden in (
            "c0",
            "c1",
            "c2",
            "c3",
            "root_id",
            "sample_id",
            "png",
            "probe",
            "score",
        ):
            assert forbidden not in lowered


def test_runtime_example_does_not_bind_gpu_topology() -> None:
    runtime = json.loads(
        (package_root() / "config" / "runtime.example.json").read_text(
            encoding="utf-8"
        )
    )
    assert "gpu_count" not in runtime
    assert "data_parallel_replicas" not in runtime
    assert runtime["model_load_kwargs"]["device_map"] == "auto"
    assert "gradient_accumulation_steps" not in runtime


def test_cross_episode_plan_is_label_independent_within_root_and_balanced() -> None:
    roots = [f"root_{index:02d}" for index in range(8)]
    rules = ("C0", "C1", "C2", "C3")
    plan = balanced_cross_episode_donor_plan(roots, rules)
    assert all(donor_root != root_id for root_id, (donor_root, _) in plan.items())
    assert Counter(donor_rule for _, donor_rule in plan.values()) == Counter(
        {rule_id: 2 for rule_id in rules}
    )
