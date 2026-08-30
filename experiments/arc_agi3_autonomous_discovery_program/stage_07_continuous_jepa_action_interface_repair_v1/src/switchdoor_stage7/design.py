"""Seeded Stage 7 training jobs and paired development/confirmation schedules."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .config import (
    CONFIRMATION_ARM_IDS,
    DEVELOPMENT_ARM_IDS,
    load_config,
    scientific_config_sha256,
)
from .contracts import ContractError, canonical_sha256
from .population import (
    MAPPINGS,
    confirmation_registry,
    development_registry,
    evaluation_transforms,
)


@dataclass(frozen=True, slots=True)
class TrainingJob:
    job_id: str
    phase: Literal["development", "confirmation"]
    component: Literal["p_cont", "v_cost"]
    lineage_id: str
    base_lineage_id: str
    order_seed: int
    deployment_role: Literal[
        "development_factorial_component",
        "selected_pipeline_component",
        "auxiliary_training_dependency_not_deployed",
    ]
    depends_on_job_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["depends_on_job_ids"] = list(self.depends_on_job_ids)
        return value


@dataclass(frozen=True, slots=True)
class DevelopmentBlock:
    block_index: int
    block_id: str
    root_id: str
    source_candidate_position: int
    mapping: str
    lineage_id: str
    transforms: tuple[str, str]
    arm_order: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["transforms"] = list(self.transforms)
        value["arm_order"] = list(self.arm_order)
        return value


@dataclass(frozen=True, slots=True)
class ConfirmationArmBinding:
    arm_id: str
    recipe_arm_id: str
    rule_condition: Literal["true", "wrong"]

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ConfirmationBlock:
    block_index: int
    block_id: str
    root_id: str
    confirmation_generation_index: int
    mapping: str
    lineage_id: str
    base_lineage_id: str
    transforms: tuple[str, str]
    selection_lock_sha256: str
    selected_arm_id: str
    arm_order: tuple[str, str, str]
    arm_bindings: tuple[ConfirmationArmBinding, ConfirmationArmBinding, ConfirmationArmBinding]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["transforms"] = list(self.transforms)
        value["arm_order"] = list(self.arm_order)
        value["arm_bindings"] = [binding.to_dict() for binding in self.arm_bindings]
        return value


def _seeded_rng(domain: str, *parts: object) -> random.Random:
    seed = int(load_config()["population"]["d4_assignment_seed"])
    payload = "|".join((domain, str(seed), *(str(part) for part in parts))).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:16], "big"))


def _development_lineage_specs() -> tuple[dict[str, Any], ...]:
    development = load_config()["population"]["development"]
    lineages = tuple(str(value) for value in development["lineages"])
    specs = tuple(dict(row) for row in development["lineage_specs"])
    if (
        len(lineages) != 6
        or len(set(lineages)) != 6
        or tuple(str(row.get("lineage_id")) for row in specs) != lineages
    ):
        raise ContractError("development lineage roster changed")
    return specs


def _confirmation_lineage_specs() -> tuple[dict[str, Any], ...]:
    confirmation = load_config()["population"]["confirmation"]
    specs = tuple(dict(row) for row in confirmation["lineages"])
    lineages = tuple(str(row.get("lineage_id")) for row in specs)
    if len(lineages) != 3 or len(set(lineages)) != 3 or any(not lineage for lineage in lineages):
        raise ContractError("confirmation lineage roster changed")
    return specs


def development_training_jobs() -> tuple[TrainingJob, ...]:
    """One P-cont and one V-cost job per development lineage."""

    specs = _development_lineage_specs()
    predictor_jobs = [
        TrainingJob(
            job_id=f"dev__pcont__{row['lineage_id']}",
            phase="development",
            component="p_cont",
            lineage_id=str(row["lineage_id"]),
            base_lineage_id=str(row["lineage_id"]),
            order_seed=int(row["p_cont_order_seed"]),
            deployment_role="development_factorial_component",
        )
        for row in specs
    ]
    readout_jobs = [
        TrainingJob(
            job_id=f"dev__vcost__{row['lineage_id']}",
            phase="development",
            component="v_cost",
            lineage_id=str(row["lineage_id"]),
            base_lineage_id=str(row["lineage_id"]),
            order_seed=int(row["v_cost_order_seed"]),
            deployment_role="development_factorial_component",
            depends_on_job_ids=(f"dev__pcont__{row['lineage_id']}",),
        )
        for row in specs
    ]
    _seeded_rng("stage7-development-pcont-training-order").shuffle(predictor_jobs)
    _seeded_rng("stage7-development-vcost-training-order").shuffle(readout_jobs)
    jobs = [*predictor_jobs, *readout_jobs]
    if len(jobs) != 12 or len({job.job_id for job in jobs}) != 12:
        raise ContractError("development training job denominator changed")
    return tuple(jobs)


def _validated_selection_lock(value: Mapping[str, Any]) -> dict[str, Any]:
    from .selection import validate_selection_lock

    lock = validate_selection_lock(value)
    selected_arm = str(lock["selected_arm_id"])
    if selected_arm not in DEVELOPMENT_ARM_IDS:
        raise ContractError("selection lock names an unregistered development arm")
    return lock


def confirmation_training_jobs(selection_lock: Mapping[str, Any]) -> tuple[TrainingJob, ...]:
    """Train only selected repaired components with three reserved confirmation lineages."""

    lock = _validated_selection_lock(selection_lock)
    recipe = lock["selected_recipe"]
    specs = _confirmation_lineage_specs()
    predictor_jobs: list[TrainingJob] = []
    readout_jobs: list[TrainingJob] = []
    for row in specs:
        if recipe["predictor"] == "p_cont" or recipe["readout"] == "v_cost":
            predictor_jobs.append(
                TrainingJob(
                    job_id=f"confirm__pcont__{row['lineage_id']}",
                    phase="confirmation",
                    component="p_cont",
                    lineage_id=str(row["lineage_id"]),
                    base_lineage_id=str(row["base_lineage_id"]),
                    order_seed=int(row["reserved_p_cont_order_seed"]),
                    deployment_role=(
                        "selected_pipeline_component"
                        if recipe["predictor"] == "p_cont"
                        else "auxiliary_training_dependency_not_deployed"
                    ),
                )
            )
        if recipe["readout"] == "v_cost":
            readout_jobs.append(
                TrainingJob(
                    job_id=f"confirm__vcost__{row['lineage_id']}",
                    phase="confirmation",
                    component="v_cost",
                    lineage_id=str(row["lineage_id"]),
                    base_lineage_id=str(row["base_lineage_id"]),
                    order_seed=int(row["reserved_v_cost_order_seed"]),
                    deployment_role="selected_pipeline_component",
                    depends_on_job_ids=(f"confirm__pcont__{row['lineage_id']}",),
                )
            )
    _seeded_rng("stage7-confirmation-pcont-training-order", lock["selection_lock_sha256"]).shuffle(
        predictor_jobs
    )
    _seeded_rng("stage7-confirmation-vcost-training-order", lock["selection_lock_sha256"]).shuffle(
        readout_jobs
    )
    jobs = [*predictor_jobs, *readout_jobs]
    if len({job.job_id for job in jobs}) != len(jobs):
        raise ContractError("confirmation training manifest contains duplicate jobs")
    return tuple(jobs)


def _audit_training_job_dependencies(jobs: tuple[TrainingJob, ...]) -> None:
    positions = {job.job_id: index for index, job in enumerate(jobs)}
    if len(positions) != len(jobs):
        raise ContractError("training job manifest contains duplicate identities")
    for index, job in enumerate(jobs):
        if any(
            dependency not in positions or positions[dependency] >= index
            for dependency in job.depends_on_job_ids
        ):
            raise ContractError("training job order violates a registered dependency")


def training_job_manifest(*, selection_lock: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if selection_lock is None:
        jobs = development_training_jobs()
        phase = "development"
        selection_digest = None
    else:
        lock = _validated_selection_lock(selection_lock)
        jobs = confirmation_training_jobs(lock)
        phase = "confirmation"
        selection_digest = str(lock["selection_lock_sha256"])
    _audit_training_job_dependencies(jobs)
    rows = [job.to_dict() for job in jobs]
    value = {
        "schema": f"switchdoor-stage7-{phase}-training-job-manifest-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "phase": phase,
        "jobs": rows,
        "job_count": len(rows),
        "jobs_sha256": canonical_sha256(rows),
        "best_seed_or_checkpoint_selection": False,
        "job_order_respects_declared_dependencies": True,
    }
    if selection_digest is not None:
        value["selection_lock_sha256"] = selection_digest
        value["training_begins_after_selection_lock"] = True
    return value


def _development_arm_order(
    *, root_index: int, mapping_index: int, lineage_id: str
) -> tuple[str, ...]:
    offset = _seeded_rng("stage7-development-arm-offset", lineage_id).randrange(
        len(DEVELOPMENT_ARM_IDS)
    )
    rotation = (root_index * len(MAPPINGS) + mapping_index + offset) % len(DEVELOPMENT_ARM_IDS)
    return DEVELOPMENT_ARM_IDS[rotation:] + DEVELOPMENT_ARM_IDS[:rotation]


def build_development_schedule() -> tuple[DevelopmentBlock, ...]:
    roots = development_registry()
    lineages = tuple(str(row["lineage_id"]) for row in _development_lineage_specs())
    drafts: list[dict[str, Any]] = []
    for root_index, root in enumerate(roots):
        transforms = evaluation_transforms(root, split="development")
        for mapping_index, mapping in enumerate(MAPPINGS):
            for lineage_id in lineages:
                identity = {
                    "root_id": root.root_id,
                    "mapping": mapping,
                    "lineage_id": lineage_id,
                }
                drafts.append(
                    {
                        "block_id": f"s7dev_{canonical_sha256(identity)[:24]}",
                        "root_id": root.root_id,
                        "source_candidate_position": root.candidate_position,
                        "mapping": mapping,
                        "lineage_id": lineage_id,
                        "transforms": transforms,
                        "arm_order": _development_arm_order(
                            root_index=root_index,
                            mapping_index=mapping_index,
                            lineage_id=lineage_id,
                        ),
                    }
                )
    if len(drafts) != 768 or len({row["block_id"] for row in drafts}) != 768:
        raise ContractError("development block denominator changed")
    _seeded_rng("stage7-development-block-order").shuffle(drafts)
    blocks = tuple(DevelopmentBlock(block_index=index, **row) for index, row in enumerate(drafts))
    _audit_development_arm_positions(blocks)
    if len(expected_development_keys(blocks)) != 6144:
        raise ContractError("development trajectory denominator changed")
    return blocks


def _audit_development_arm_positions(blocks: tuple[DevelopmentBlock, ...]) -> None:
    for lineage in (str(row["lineage_id"]) for row in _development_lineage_specs()):
        lineage_blocks = [block for block in blocks if block.lineage_id == lineage]
        counts = Counter(
            (arm, position)
            for block in lineage_blocks
            for position, arm in enumerate(block.arm_order)
        )
        if len(lineage_blocks) != 128 or any(
            counts[(arm, position)] != 16
            for arm in DEVELOPMENT_ARM_IDS
            for position in range(len(DEVELOPMENT_ARM_IDS))
        ):
            raise ContractError("development arm positions lack exact 8x8 lineage balance")


def expected_development_keys(
    blocks: tuple[DevelopmentBlock, ...] | None = None,
) -> frozenset[tuple[str, str, str, str]]:
    selected = build_development_schedule() if blocks is None else blocks
    return frozenset(
        (block.root_id, block.mapping, block.lineage_id, arm)
        for block in selected
        for arm in DEVELOPMENT_ARM_IDS
    )


def development_schedule_manifest() -> dict[str, Any]:
    blocks = build_development_schedule()
    rows = [block.to_dict() for block in blocks]
    return {
        "schema": "switchdoor-stage7-development-schedule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "independent_unit": load_config()["population"]["independent_unit"],
        "blocks": rows,
        "block_count": len(rows),
        "episode_row_count": len(expected_development_keys(blocks)),
        "schedule_sha256": canonical_sha256(rows),
        "mapping_twins_lineages_and_factorial_cells_are_repeated_measurements": True,
    }


def confirmation_arm_bindings(selected_arm_id: str) -> tuple[ConfirmationArmBinding, ...]:
    if selected_arm_id not in DEVELOPMENT_ARM_IDS:
        raise ContractError("selected recipe is not one registered factorial cell")
    return (
        ConfirmationArmBinding(
            arm_id="baseline_true_rule",
            recipe_arm_id="p0__v2__stateless",
            rule_condition="true",
        ),
        ConfirmationArmBinding(
            arm_id="selected_true_rule",
            recipe_arm_id=selected_arm_id,
            rule_condition="true",
        ),
        ConfirmationArmBinding(
            arm_id="selected_wrong_rule",
            recipe_arm_id=selected_arm_id,
            rule_condition="wrong",
        ),
    )


def _confirmation_offsets(lineage_ids: tuple[str, str, str]) -> dict[str, int]:
    offsets = list(range(len(CONFIRMATION_ARM_IDS)))
    _seeded_rng("stage7-confirmation-lineage-offsets").shuffle(offsets)
    return dict(zip(lineage_ids, offsets, strict=True))


def build_confirmation_schedule(
    selection_lock: Mapping[str, Any],
) -> tuple[ConfirmationBlock, ...]:
    lock = _validated_selection_lock(selection_lock)
    selection_digest = str(lock["selection_lock_sha256"])
    selected_arm = str(lock["selected_arm_id"])
    roots = confirmation_registry(lock)
    specs = _confirmation_lineage_specs()
    lineage_ids = tuple(str(row["lineage_id"]) for row in specs)
    offsets = _confirmation_offsets(lineage_ids)  # type: ignore[arg-type]
    base_by_lineage = {str(row["lineage_id"]): str(row["base_lineage_id"]) for row in specs}
    bindings = confirmation_arm_bindings(selected_arm)
    binding_by_arm = {binding.arm_id: binding for binding in bindings}
    drafts: list[dict[str, Any]] = []
    for root_index, root in enumerate(roots):
        transforms = evaluation_transforms(root, split="confirmation", selection_lock=lock)
        for mapping_index, mapping in enumerate(MAPPINGS):
            for lineage_id in lineage_ids:
                rotation = (root_index * len(MAPPINGS) + mapping_index + offsets[lineage_id]) % len(
                    CONFIRMATION_ARM_IDS
                )
                arm_order = CONFIRMATION_ARM_IDS[rotation:] + CONFIRMATION_ARM_IDS[:rotation]
                identity = {
                    "root_id": root.root_id,
                    "mapping": mapping,
                    "lineage_id": lineage_id,
                    "selection_lock_sha256": selection_digest,
                }
                drafts.append(
                    {
                        "block_id": f"s7confirm_{canonical_sha256(identity)[:24]}",
                        "root_id": root.root_id,
                        "confirmation_generation_index": root.candidate_position,
                        "mapping": mapping,
                        "lineage_id": lineage_id,
                        "base_lineage_id": base_by_lineage[lineage_id],
                        "transforms": transforms,
                        "selection_lock_sha256": selection_digest,
                        "selected_arm_id": selected_arm,
                        "arm_order": arm_order,
                        "arm_bindings": tuple(binding_by_arm[arm] for arm in arm_order),
                    }
                )
    if len(drafts) != 384 or len({row["block_id"] for row in drafts}) != 384:
        raise ContractError("confirmation block denominator changed")
    _seeded_rng("stage7-confirmation-block-order", selection_digest).shuffle(drafts)
    blocks = tuple(ConfirmationBlock(block_index=index, **row) for index, row in enumerate(drafts))
    _audit_confirmation_arm_positions(blocks)
    if len(expected_confirmation_keys(blocks)) != 1152:
        raise ContractError("confirmation trajectory denominator changed")
    return blocks


def _audit_confirmation_arm_positions(blocks: tuple[ConfirmationBlock, ...]) -> None:
    counts = Counter(
        (arm, position) for block in blocks for position, arm in enumerate(block.arm_order)
    )
    if any(
        counts[(arm, position)] != 128
        for arm in CONFIRMATION_ARM_IDS
        for position in range(len(CONFIRMATION_ARM_IDS))
    ):
        raise ContractError("confirmation arms lack exact global 3x3 position balance")
    for root_id, mapping in {(block.root_id, block.mapping) for block in blocks}:
        subset = [
            block for block in blocks if block.root_id == root_id and block.mapping == mapping
        ]
        local = Counter(
            (arm, position) for block in subset for position, arm in enumerate(block.arm_order)
        )
        if len(subset) != 3 or any(
            local[(arm, position)] != 1
            for arm in CONFIRMATION_ARM_IDS
            for position in range(len(CONFIRMATION_ARM_IDS))
        ):
            raise ContractError("confirmation lineage rotations are not locally balanced")


def expected_confirmation_keys(
    source: Mapping[str, Any] | tuple[ConfirmationBlock, ...],
) -> frozenset[tuple[str, str, str, str]]:
    blocks = build_confirmation_schedule(source) if isinstance(source, Mapping) else source
    return frozenset(
        (block.root_id, block.mapping, block.lineage_id, arm)
        for block in blocks
        for arm in CONFIRMATION_ARM_IDS
    )


def confirmation_schedule_manifest(selection_lock: Mapping[str, Any]) -> dict[str, Any]:
    lock = _validated_selection_lock(selection_lock)
    blocks = build_confirmation_schedule(lock)
    rows = [block.to_dict() for block in blocks]
    return {
        "schema": "switchdoor-stage7-confirmation-schedule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "selection_lock_sha256": lock["selection_lock_sha256"],
        "selected_arm_id": lock["selected_arm_id"],
        "independent_unit": load_config()["population"]["independent_unit"],
        "blocks": rows,
        "block_count": len(rows),
        "episode_row_count": len(expected_confirmation_keys(blocks)),
        "schedule_sha256": canonical_sha256(rows),
        "mapping_twins_lineages_and_arms_are_repeated_measurements": True,
        "confirmation_materialized_after_selection_lock": True,
    }


def audit_design(selection_lock: Mapping[str, Any] | None = None) -> dict[str, Any]:
    development = build_development_schedule()
    result: dict[str, Any] = {
        "schema": "switchdoor-stage7-design-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "status": "STAGE7_DEVELOPMENT_DESIGN_VALID",
        "development_training_jobs": len(development_training_jobs()),
        "development_blocks": len(development),
        "development_episode_rows": len(expected_development_keys(development)),
        "development_schedule_sha256": development_schedule_manifest()["schedule_sha256"],
        "development_arm_position_count_per_lineage_cell": 16,
        "confirmation_expected_blocks_after_selection_lock": 384,
        "confirmation_expected_episode_rows_after_selection_lock": 1152,
        "confirmation_requires_selection_lock": True,
        "independent_unit_is_root": True,
        "mapping_lineage_and_arm_are_repeated_measurements": True,
    }
    if selection_lock is not None:
        confirmation = build_confirmation_schedule(selection_lock)
        manifest = confirmation_schedule_manifest(selection_lock)
        result.update(
            {
                "status": "STAGE7_FULL_DESIGN_VALID",
                "confirmation_training_jobs": len(confirmation_training_jobs(selection_lock)),
                "confirmation_blocks": len(confirmation),
                "confirmation_episode_rows": len(expected_confirmation_keys(confirmation)),
                "confirmation_schedule_sha256": manifest["schedule_sha256"],
                "confirmation_selection_lock_sha256": manifest["selection_lock_sha256"],
                "confirmation_arm_position_count_per_global_cell": 128,
            }
        )
    return result


__all__ = [
    "CONFIRMATION_ARM_IDS",
    "DEVELOPMENT_ARM_IDS",
    "ConfirmationArmBinding",
    "ConfirmationBlock",
    "DevelopmentBlock",
    "TrainingJob",
    "audit_design",
    "build_confirmation_schedule",
    "build_development_schedule",
    "confirmation_arm_bindings",
    "confirmation_schedule_manifest",
    "confirmation_training_jobs",
    "development_schedule_manifest",
    "development_training_jobs",
    "expected_confirmation_keys",
    "expected_development_keys",
    "training_job_manifest",
]
