"""Deterministic Stage 6 block schedule and frozen Stage 5 lineage selection."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from switchdoor_stage5.config import load_config as load_stage5_config
from switchdoor_stage5.design import registered_stacks as stage5_registered_stacks

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, canonical_sha256
from .population import Stage6Root, build_stage6_registry, prior_assignment, stage6_transforms

ARMS = tuple(str(value) for value in load_config()["design"]["arms"])
MAPPINGS = tuple(str(value) for value in load_config()["population"]["mapping_twins"])


@dataclass(frozen=True, slots=True)
class PrimaryLineage:
    lineage_id: str
    reader_seed: int
    initialization_seed: int
    order_seed: int
    readout_seed: int


@dataclass(frozen=True, slots=True)
class FormalBlock:
    block_index: int
    block_id: str
    root_id: str
    source_candidate_position: int
    mapping: str
    lineage_id: str
    reader_seed: int
    initialization_seed: int
    order_seed: int
    readout_seed: int
    prior_stratum: str
    prior_top_rule: str
    prior_weights: tuple[tuple[str, str], tuple[str, str]]
    transforms: tuple[str, str, str]
    arm_order: tuple[str, str, str, str]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["prior_weights"] = dict(self.prior_weights)
        value["transforms"] = list(self.transforms)
        value["arm_order"] = list(self.arm_order)
        return value


def _seeded_rng(domain: str, seed: int, *parts: object) -> random.Random:
    payload = "|".join((domain, str(seed), *(str(part) for part in parts))).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:16], "big"))


def registered_primary_lineages() -> tuple[PrimaryLineage, ...]:
    """Resolve the three Stage 5 stacks using its preregistered primary order seed."""

    stage5 = load_stage5_config()
    primary_order_seed = int(stage5["jepa"]["bridge_primary_order_seed"])
    selected = {
        stack.stack_id: PrimaryLineage(
            lineage_id=stack.stack_id,
            reader_seed=stack.reader_seed,
            initialization_seed=stack.initialization_seed,
            order_seed=stack.order_seed,
            readout_seed=stack.readout_seed,
        )
        for stack in stage5_registered_stacks()
        if stack.order_seed == primary_order_seed
    }
    configured = load_config()["population"]["lineages"]
    configured_pairs = tuple(
        (str(row["lineage_id"]), int(row["reader_seed"])) for row in configured
    )
    if len(selected) != 3 or len(configured_pairs) != 3:
        raise ContractError("Stage 6 primary-lineage denominator changed")
    result: list[PrimaryLineage] = []
    for lineage_id, reader_seed in configured_pairs:
        lineage = selected.get(lineage_id)
        if lineage is None or lineage.reader_seed != reader_seed:
            raise ContractError("Stage 6 lineage differs from the Stage 5 primary-order stack")
        result.append(lineage)
    if {lineage.reader_seed for lineage in result} != {0, 1, 2}:
        raise ContractError("Stage 6 lineages do not cover all three Reader seeds")
    return tuple(result)


def _arm_order(
    *, root_index: int, mapping_index: int, lineage: PrimaryLineage
) -> tuple[str, str, str, str]:
    seed = int(load_config()["design"]["schedule_seed"])
    offset = _seeded_rng("stage6-arm-offset", seed, lineage.lineage_id).randrange(len(ARMS))
    rotation = (root_index + mapping_index + offset) % len(ARMS)
    order = ARMS[rotation:] + ARMS[:rotation]
    if len(order) != 4 or set(order) != set(ARMS):
        raise ContractError("Stage 6 arm order is not one complete permutation")
    return order  # type: ignore[return-value]


def build_formal_schedule(
    roots: tuple[Stage6Root, ...] | None = None,
) -> tuple[FormalBlock, ...]:
    """Build 64 roots x 2 mappings x 3 lineages complete paired blocks."""

    selected_roots = build_stage6_registry() if roots is None else tuple(roots)
    config = load_config()
    population = config["population"]
    if (
        len(selected_roots) != int(population["canonical_roots"])
        or len({root.root_id for root in selected_roots}) != len(selected_roots)
        or tuple(root.root_id for root in selected_roots)
        != tuple(root.root_id for root in build_stage6_registry())
    ):
        raise ContractError("Stage 6 schedule requires the complete frozen root registry")
    lineages = registered_primary_lineages()
    drafts: list[dict[str, Any]] = []
    for root_index, root in enumerate(selected_roots):
        transforms = stage6_transforms(root)
        for mapping_index, mapping in enumerate(MAPPINGS):
            for lineage in lineages:
                prior = prior_assignment(root, lineage.lineage_id)
                identity = {
                    "root_id": root.root_id,
                    "mapping": mapping,
                    "lineage_id": lineage.lineage_id,
                }
                drafts.append(
                    {
                        "block_id": f"s6b_{canonical_sha256(identity)[:24]}",
                        "root_id": root.root_id,
                        "source_candidate_position": root.candidate_position,
                        "mapping": mapping,
                        "lineage_id": lineage.lineage_id,
                        "reader_seed": lineage.reader_seed,
                        "initialization_seed": lineage.initialization_seed,
                        "order_seed": lineage.order_seed,
                        "readout_seed": lineage.readout_seed,
                        "prior_stratum": prior.prior_stratum,
                        "prior_top_rule": prior.top_rule,
                        "prior_weights": prior.weights,
                        "transforms": transforms,
                        "arm_order": _arm_order(
                            root_index=root_index,
                            mapping_index=mapping_index,
                            lineage=lineage,
                        ),
                    }
                )
    expected_blocks = int(population["blocks"])
    if (
        len(drafts) != expected_blocks
        or len({row["block_id"] for row in drafts}) != expected_blocks
    ):
        raise ContractError("Stage 6 formal block denominator changed")
    _seeded_rng("stage6-block-order", int(config["design"]["schedule_seed"])).shuffle(drafts)
    blocks = tuple(FormalBlock(block_index=index, **row) for index, row in enumerate(drafts))
    _audit_arm_positions(blocks)
    if len(expected_trajectory_keys(blocks)) != int(population["trajectory_rows"]):
        raise ContractError("Stage 6 trajectory-key denominator changed")
    return blocks


def _audit_arm_positions(blocks: tuple[FormalBlock, ...]) -> None:
    """Close all 4x4 cells within each lineage, not only diagonal rotations."""

    expected_per_cell = (
        int(load_config()["population"]["canonical_roots"]) * len(MAPPINGS) // len(ARMS)
    )
    for lineage in registered_primary_lineages():
        counts: Counter[tuple[str, int]] = Counter()
        lineage_blocks = [block for block in blocks if block.lineage_id == lineage.lineage_id]
        for block in lineage_blocks:
            for position, arm in enumerate(block.arm_order):
                counts[(arm, position)] += 1
        if len(lineage_blocks) != 128 or any(
            counts[(arm, position)] != expected_per_cell
            for arm in ARMS
            for position in range(len(ARMS))
        ):
            raise ContractError("Stage 6 arm positions are not a complete 4x4 balance")


def expected_block_keys() -> frozenset[tuple[str, str, str]]:
    return frozenset(
        (root.root_id, mapping, lineage.lineage_id)
        for root in build_stage6_registry()
        for mapping in MAPPINGS
        for lineage in registered_primary_lineages()
    )


def expected_trajectory_keys(
    blocks: tuple[FormalBlock, ...] | None = None,
) -> frozenset[tuple[str, str, str, str]]:
    selected = build_formal_schedule() if blocks is None else blocks
    return frozenset(
        (block.root_id, block.mapping, block.lineage_id, arm) for block in selected for arm in ARMS
    )


def schedule_manifest() -> dict[str, Any]:
    blocks = build_formal_schedule()
    rows = [block.to_dict() for block in blocks]
    return {
        "schema": "switchdoor-stage6-formal-schedule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "independent_unit": load_config()["population"]["independent_unit"],
        "blocks": rows,
        "block_count": len(rows),
        "trajectory_row_count": len(expected_trajectory_keys(blocks)),
        "schedule_sha256": canonical_sha256(rows),
        "mapping_twins_and_lineages_are_repeated_measurements_not_independent_n": True,
    }


def audit_design() -> dict[str, Any]:
    blocks = build_formal_schedule()
    counts = {
        lineage.lineage_id: Counter(
            (arm, position)
            for block in blocks
            if block.lineage_id == lineage.lineage_id
            for position, arm in enumerate(block.arm_order)
        )
        for lineage in registered_primary_lineages()
    }
    return {
        "schema": "switchdoor-stage6-design-audit-v1",
        "protocol_id": load_config()["protocol_id"],
        "status": "STAGE6_DESIGN_VALID",
        "primary_lineages": len(registered_primary_lineages()),
        "blocks": len(blocks),
        "trajectory_rows": len(expected_trajectory_keys(blocks)),
        "arm_position_counts_by_lineage": {
            lineage_id: {
                f"{arm}:position_{position}": cell_counts[(arm, position)]
                for arm in ARMS
                for position in range(len(ARMS))
            }
            for lineage_id, cell_counts in counts.items()
        },
        "schedule_sha256": schedule_manifest()["schedule_sha256"],
    }


__all__ = [
    "ARMS",
    "MAPPINGS",
    "FormalBlock",
    "PrimaryLineage",
    "audit_design",
    "build_formal_schedule",
    "expected_block_keys",
    "expected_trajectory_keys",
    "registered_primary_lineages",
    "schedule_manifest",
]
