"""Seeded, auditable Stage 4B job manifests."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

from .config import (
    LEARNED_ARMS,
    PREDICTOR_IDS,
    READOUT_IDS,
    load_config,
    scientific_config_sha256,
)
from .contracts import ContractError, canonical_sha256


@dataclass(frozen=True, slots=True)
class Job:
    job_id: str
    phase: str
    kind: str
    arm_id: str | None = None
    candidate_id: str | None = None
    readout_id: str | None = None
    optimizer_recipe: str | None = None
    initialization_seed: int | None = None
    order_seed: int | None = None
    model_seed: int | None = None
    max_epochs: int = 40

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _shuffle(jobs: list[Job], seed: int) -> tuple[Job, ...]:
    result = list(jobs)
    random.Random(seed).shuffle(result)
    return tuple(result)


def development_jobs() -> tuple[Job, ...]:
    config = load_config()
    training = config["training"]
    jobs: list[Job] = []
    for candidate_id in PREDICTOR_IDS:
        for init_seed in training["development_initialization_seeds"]:
            for order_seed in training["development_order_seeds"]:
                for arm_id in LEARNED_ARMS:
                    jobs.append(
                        Job(
                            job_id=(
                                f"dev_pred__{candidate_id}__i{init_seed}__o{order_seed}__{arm_id}"
                            ),
                            phase="development_screen",
                            kind="predictor",
                            arm_id=arm_id,
                            candidate_id=candidate_id,
                            optimizer_recipe="registered",
                            initialization_seed=int(init_seed),
                            order_seed=int(order_seed),
                        )
                    )
    for readout_id in READOUT_IDS:
        for seed in training["development_readout_seeds"]:
            jobs.append(
                Job(
                    job_id=f"dev_readout__{readout_id}__s{seed}",
                    phase="development_screen",
                    kind="readout",
                    readout_id=readout_id,
                    model_seed=int(seed),
                )
            )
    for seed in training["development_policy_seeds"]:
        for arm_id in ("oracle_rule_policy", "rule_blind_policy"):
            jobs.append(
                Job(
                    job_id=f"dev_policy__{arm_id}__s{seed}",
                    phase="development_screen",
                    kind="direct_policy",
                    arm_id=arm_id,
                    model_seed=int(seed),
                )
            )
    expected = (
        int(config["job_budget"]["development_predictor_jobs"])
        + int(config["job_budget"]["development_readout_jobs"])
        + int(config["job_budget"]["development_direct_policy_jobs"])
    )
    if len(jobs) != expected:
        raise ContractError("development job Cartesian product changed")
    return _shuffle(jobs, 2026082949)


def stabilization_jobs(selected_candidate_id: str) -> tuple[Job, ...]:
    if selected_candidate_id not in PREDICTOR_IDS:
        raise ContractError("stabilization winner is not a registered predictor candidate")
    training = load_config()["training"]
    jobs = [
        Job(
            job_id=(f"stabilize__{selected_candidate_id}__i{init_seed}__o{order_seed}__{arm_id}"),
            phase="optimizer_refinement",
            kind="predictor",
            arm_id=arm_id,
            candidate_id=selected_candidate_id,
            optimizer_recipe="stabilized",
            initialization_seed=int(init_seed),
            order_seed=int(order_seed),
        )
        for init_seed in training["development_initialization_seeds"]
        for order_seed in training["development_order_seeds"]
        for arm_id in LEARNED_ARMS
    ]
    if len(jobs) != int(load_config()["job_budget"]["adaptive_stabilization_jobs"]):
        raise ContractError("stabilization job Cartesian product changed")
    return _shuffle(jobs, 2026082959)


def confirmation_jobs(selection_lock: dict[str, Any]) -> tuple[Job, ...]:
    selected = selection_lock.get("selected_pipeline")
    if not isinstance(selected, dict):
        raise ContractError("selection lock lacks selected_pipeline")
    candidate_id = str(selected.get("candidate_id"))
    readout_id = str(selected.get("readout_id"))
    optimizer_recipe = str(selected.get("optimizer_recipe"))
    epoch = int(selected.get("checkpoint_epoch", 0))
    weight_mode = str(selected.get("weight_mode"))
    readout_epoch = int(selected.get("readout_checkpoint_epoch", 0))
    readout_weight_mode = str(selected.get("readout_weight_mode"))
    if candidate_id not in PREDICTOR_IDS or readout_id not in READOUT_IDS:
        raise ContractError("selection lock names an unregistered candidate")
    if optimizer_recipe not in {"registered", "stabilized"} or epoch not in {20, 40}:
        raise ContractError("selection lock names an unregistered training recipe")
    if weight_mode not in {"raw", "ema"} or (
        optimizer_recipe == "registered" and weight_mode != "raw"
    ):
        raise ContractError("selection lock names an impossible predictor weight mode")
    if readout_epoch not in {20, 40} or readout_weight_mode != "raw":
        raise ContractError("selection lock names an impossible readout checkpoint")
    training = load_config()["training"]
    jobs: list[Job] = []
    training_horizon = int(training["epochs"])
    predictor_recipes = (
        ("P0_stage4_broadcast_weighted_mse", "registered"),
        (candidate_id, optimizer_recipe),
    )
    for recipe_index, (predictor_id, optimizer) in enumerate(predictor_recipes):
        recipe_label = "reference" if recipe_index == 0 else "selected"
        for init_seed in training["confirmation_initialization_seeds"]:
            for order_seed in training["confirmation_order_seeds"]:
                for arm_id in LEARNED_ARMS:
                    jobs.append(
                        Job(
                            job_id=(
                                f"confirm_pred__{recipe_label}__{predictor_id}__"
                                f"i{init_seed}__o{order_seed}__{arm_id}"
                            ),
                            phase="locked_confirmation",
                            kind="predictor",
                            arm_id=arm_id,
                            candidate_id=predictor_id,
                            optimizer_recipe=optimizer,
                            initialization_seed=int(init_seed),
                            order_seed=int(order_seed),
                            max_epochs=training_horizon,
                        )
                    )
    for label, selected_readout in (
        ("reference", "V0_gamma_distance_mse"),
        ("selected", readout_id),
    ):
        for seed in training["confirmation_readout_seeds"]:
            jobs.append(
                Job(
                    job_id=f"confirm_readout__{label}__{selected_readout}__s{seed}",
                    phase="locked_confirmation",
                    kind="readout",
                    readout_id=selected_readout,
                    model_seed=int(seed),
                    max_epochs=training_horizon,
                )
            )
    expected = int(load_config()["job_budget"]["confirmation_predictor_jobs"]) + int(
        load_config()["job_budget"]["confirmation_readout_jobs"]
    )
    if len(jobs) != expected:
        raise ContractError("confirmation job Cartesian product changed")
    return _shuffle(jobs, 2026082997)


def job_manifest(jobs: tuple[Job, ...]) -> dict[str, Any]:
    rows = [job.to_dict() for job in jobs]
    if len({row["job_id"] for row in rows}) != len(rows):
        raise ContractError("job manifest contains duplicate identities")
    phases = {job.phase for job in jobs}
    if len(phases) != 1:
        raise ContractError("job manifest must contain exactly one registered phase")
    return {
        "schema": "switchdoor-stage4b-job-manifest-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": next(iter(phases)),
        "jobs": rows,
        "job_count": len(rows),
        "jobs_sha256": canonical_sha256(rows),
        "run_order_is_randomized_not_scientific": True,
    }


__all__ = [
    "Job",
    "confirmation_jobs",
    "development_jobs",
    "job_manifest",
    "stabilization_jobs",
]
