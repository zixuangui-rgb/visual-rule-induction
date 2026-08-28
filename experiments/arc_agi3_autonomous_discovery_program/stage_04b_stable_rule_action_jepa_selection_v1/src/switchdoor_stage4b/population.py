"""Fresh L3 confirmation population, materialization and frozen-encoder cache."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from switchdoor_stage4.config import load_config as load_stage4_config
from switchdoor_stage4.data import (
    audit_record_contract,
    build_causal_cube,
    read_jsonl,
    require_dataset_receipt,
    root_record,
    transition_semantic_sha256,
)
from switchdoor_stage4.data import data_paths as upstream_paths
from switchdoor_stage4.encoder import (
    FEATURE_SHAPE,
    _feature_contract,
    _git_head,
    _require_clean_model_tree,
    encoder_factory_source_sha256,
    load_encoder_factory,
    require_latent_receipt,
    validate_latents,
)
from switchdoor_stage4.topology import (
    LevelRoot,
    _accepted_variants,
    _visual_transforms,
    find_unique_rule_forks,
)
from switchdoor_stage4.topology import (
    registry as stage4_registry,
)
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.model import WorldSpec

from .config import load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    read_json,
)


def artifact_paths(artifact_root: str | Path) -> dict[str, Path]:
    root = Path(artifact_root)
    return {
        "root": root,
        "roots": root / "roots",
        "transitions": root / "transitions",
        "frames": root / "frames",
        "latents": root / "latents",
        "checkpoints": root / "checkpoints",
        "job_receipts": root / "job_receipts",
        "metrics": root / "metrics",
        "results": root / "results",
        "audits": root / "audits",
    }


def _stage4_prior_orbits() -> set[tuple[str, tuple[str, ...]]]:
    stage4 = load_stage4_config()
    prior = stage4["population"]["prior_orbit_exclusion"]
    result: set[tuple[str, tuple[str, ...]]] = set()
    for index, raw_level in enumerate(load_environment_config()["levels"]):
        level = dict(raw_level)
        level_id = str(level["level_id"])
        rows = _accepted_variants(
            level,
            seed=int(prior["source_generation_seed"]) + index * 10_003,
            target_count=int(prior["first_accepted_orbits_by_level"][level_id]),
            legacy_mask_order=True,
        )
        result.update((level_id, item) for item in rows)
    return result


def prior_orbit_union() -> frozenset[tuple[str, tuple[str, ...]]]:
    return frozenset(
        _stage4_prior_orbits()
        | {(root.level_id, root.canonical_rows) for root in stage4_registry()}
    )


def prior_orbit_union_sha256() -> str:
    rows = [
        {"level_id": level_id, "canonical_rows": list(canonical_rows)}
        for level_id, canonical_rows in sorted(prior_orbit_union())
    ]
    return canonical_sha256(rows)


def _stage4b_root_id(level_id: str, rows: tuple[str, ...]) -> str:
    payload = {
        "protocol_id": load_config()["protocol_id"],
        "level_id": level_id,
        "canonical_rows": list(rows),
    }
    return f"stage4b_{level_id.lower()}_{canonical_sha256(payload)[:20]}"


@lru_cache(maxsize=1)
def confirmation_registry() -> tuple[LevelRoot, ...]:
    config = load_config()
    population = config["population"]["fresh_confirmation"]
    excluded = prior_orbit_union()
    level_index = None
    level_config: dict[str, Any] | None = None
    for index, raw_level in enumerate(load_environment_config()["levels"]):
        if raw_level["level_id"] == "L3":
            level_index = index
            level_config = dict(raw_level)
            break
    if level_index is None or level_config is None:
        raise ContractError("environment does not contain the registered L3 template")
    excluded_l3 = frozenset(rows for level_id, rows in excluded if level_id == "L3")
    variants = _accepted_variants(
        level_config,
        seed=int(population["root_generation_seed"]) + level_index * 10_003,
        target_count=int(population["root_count"]),
        exclude=excluded_l3,
        require_fork=True,
    )
    roots = []
    for rows in variants:
        identity = _stage4b_root_id("L3", rows)
        forks = find_unique_rule_forks(WorldSpec.from_grid(list(rows)))
        roots.append(
            LevelRoot(
                root_id=identity,
                split="confirmation",
                level_id="L3",
                canonical_rows=rows,
                visual_transforms=_visual_transforms(
                    identity, int(population["visual_transform_seed"])
                ),
                fork_switches=tuple(label for label in ("red", "blue") if label in forks),
            )
        )
    roots.sort(key=lambda root: root.root_id)
    if len(roots) != 256 or any(root.fork_switches != ("red", "blue") for root in roots):
        raise ContractError("fresh confirmation root denominator or fork qualification changed")
    orbits = {(root.level_id, root.canonical_rows) for root in roots}
    if len(orbits) != len(roots) or orbits & excluded:
        raise ContractError("fresh confirmation reuses an excluded canonical orbit")
    return tuple(roots)


def audit_population() -> dict[str, Any]:
    roots = confirmation_registry()
    return {
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "fresh_confirmation_roots": len(roots),
        "level_counts": {"L1": 0, "L2": 0, "L3": len(roots)},
        "prior_orbit_union_count": len(prior_orbit_union()),
        "prior_orbit_union_sha256": prior_orbit_union_sha256(),
        "canonical_overlap": 0,
        "learned_score_used_for_selection": False,
    }


def validate_selection_lock_value(value: dict[str, Any]) -> dict[str, Any]:
    if (
        value.get("schema") != "switchdoor-stage4b-selection-lock-v1"
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or value.get("prior_orbit_union_sha256") != prior_orbit_union_sha256()
        or value.get("confirmation_not_materialized_at_lock") is not True
        or not isinstance(value.get("training_scales_sha256"), str)
        or len(value["training_scales_sha256"]) != 64
    ):
        raise ContractError("selection lock is not bound to this Stage 4B design")
    final = value.get("final_selection")
    receipts = value.get("development_metric_receipts")
    job_receipts = value.get("development_job_receipts")
    checkpoint_receipts = value.get("development_checkpoint_receipts")
    scale_receipt = value.get("training_scales_receipt")
    if (
        not isinstance(final, dict)
        or not isinstance(receipts, list)
        or not isinstance(job_receipts, list)
        or not isinstance(checkpoint_receipts, list)
        or not isinstance(scale_receipt, dict)
        or not isinstance(value.get("artifact_root_server_internal_path_record"), str)
        or not isinstance(value.get("upstream_artifact_root_server_internal_path_record"), str)
        or not isinstance(value.get("development_input_receipts"), dict)
        or value.get("development_selection_sha256") != canonical_sha256(final)
        or value.get("selected_pipeline") != final.get("selected_pipeline")
        or value.get("training_scales_sha256") != final.get("training_scales_sha256")
        or value.get("development_metric_roster_sha256") != canonical_sha256(receipts)
        or value.get("development_job_receipt_roster_sha256") != canonical_sha256(job_receipts)
        or value.get("development_checkpoint_receipt_roster_sha256")
        != canonical_sha256(checkpoint_receipts)
    ):
        raise ContractError("selection lock does not bind its development artifact rosters")
    scale_path = Path(str(scale_receipt.get("server_internal_path_record")))
    if (
        scale_receipt.get("sha256") != value["training_scales_sha256"]
        or not scale_path.is_file()
        or file_sha256(scale_path) != scale_receipt.get("sha256")
    ):
        raise ContractError("selection lock training-scale receipt changed")
    upstream_root = value["upstream_artifact_root_server_internal_path_record"]
    from .training import require_training_scales

    expected_training_scales = require_training_scales(
        scale_path, upstream_artifact_root=upstream_root, recompute=True
    )
    current_development_receipts = {
        split: {
            "dataset_sha256": file_sha256(
                upstream_paths(upstream_root)["audits"] / f"dataset_{split}.json"
            ),
            "latent_sha256": file_sha256(
                upstream_paths(upstream_root)["audits"] / f"latent_cache_{split}.json"
            ),
        }
        for split in ("validation", "confirmation")
    }
    if value["development_input_receipts"] != current_development_receipts:
        raise ContractError("selection lock development inputs changed")
    metric_paths = []
    for receipt in receipts:
        if not isinstance(receipt, dict):
            raise ContractError("selection lock contains a malformed metric receipt")
        metric_path = Path(str(receipt.get("server_internal_path_record")))
        if not metric_path.is_file() or file_sha256(metric_path) != receipt.get("sha256"):
            raise ContractError("a development metric changed after selection lock")
        metric_paths.append(metric_path)
    from .design import development_jobs, stabilization_jobs
    from .selection import (
        final_selection,
        load_development_metrics,
        validate_development_artifacts,
    )

    initial = final.get("initial_selection")
    if not isinstance(initial, dict) or canonical_sha256(
        final_selection(initial, metric_paths)
    ) != canonical_sha256(final):
        raise ContractError("selection lock winner is not reproducible from its metrics")
    metric_rows = load_development_metrics(metric_paths)
    if any(
        row["development_input_receipts"] != current_development_receipts for row in metric_rows
    ):
        raise ContractError("selection metrics no longer match the development inputs")
    candidate_id = str(final.get("structural_candidate_id"))
    recomputed_jobs, recomputed_checkpoints = validate_development_artifacts(
        metric_paths,
        metric_rows,
        (*development_jobs(), *stabilization_jobs(candidate_id)),
        artifact_root=value["artifact_root_server_internal_path_record"],
        upstream_artifact_root=upstream_root,
        expected_training_scales=expected_training_scales,
    )
    if canonical_sha256(recomputed_jobs) != canonical_sha256(job_receipts) or canonical_sha256(
        recomputed_checkpoints
    ) != canonical_sha256(checkpoint_receipts):
        raise ContractError("development artifacts changed after selection lock")
    return value


def validate_selection_lock(path: str | Path) -> dict[str, Any]:
    return validate_selection_lock_value(read_json(path))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise ContractError(f"refusing to overwrite registered JSONL: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\n".join(canonical_json_bytes(row) for row in rows) + b"\n")


def prepare_confirmation(
    artifact_root: str | Path,
    *,
    upstream_artifact_root: str | Path,
    selection_lock: str | Path,
) -> dict[str, Any]:
    lock = validate_selection_lock(selection_lock)
    paths = artifact_paths(artifact_root)
    root_path = paths["roots"] / "confirmation.jsonl"
    transition_path = paths["transitions"] / "confirmation.jsonl"
    if root_path.exists() or transition_path.exists():
        raise ContractError("refusing to overwrite fresh confirmation data")

    upstream_rgb: set[str] = set()
    upstream_root_orbits: set[tuple[str, tuple[str, ...]]] = set()
    upstream_root = Path(upstream_artifact_root)
    for split in ("train", "validation", "confirmation", "reserved_smoke"):
        require_dataset_receipt(split, upstream_root)
        roots_path = upstream_root / "roots" / f"{split}.jsonl"
        transitions_path = upstream_root / "transitions" / f"{split}.jsonl"
        if not roots_path.is_file() or not transitions_path.is_file():
            raise ContractError(f"upstream Stage 4 split is missing: {split}")
        for row in read_jsonl(roots_path):
            upstream_root_orbits.add(
                (str(row["level_id"]), tuple(str(item) for item in row["canonical_rows"]))
            )
        for row in read_jsonl(transitions_path):
            upstream_rgb.update((str(row["current_rgb_sha256"]), str(row["next_rgb_sha256"])))

    roots = confirmation_registry()
    if {(root.level_id, root.canonical_rows) for root in roots} & upstream_root_orbits:
        raise ContractError("fresh confirmation overlaps a materialized Stage 4 canonical orbit")

    root_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    fresh_rgb: set[str] = set()
    frame_ids: set[str] = set()
    paths["frames"].mkdir(parents=True, exist_ok=True)
    for root in roots:
        root_rows.append(root_record(root))
        for transition in build_causal_cube(root):
            transition_rows.append(transition.record)
            fresh_rgb.update(
                (
                    str(transition.record["current_rgb_sha256"]),
                    str(transition.record["next_rgb_sha256"]),
                )
            )
            for identity, payload in (
                (str(transition.record["current_frame_id"]), transition.current_png),
                (str(transition.record["next_frame_id"]), transition.next_png),
            ):
                if hashlib.sha256(payload).hexdigest() != identity:
                    raise ContractError("fresh frame bytes differ from their identity")
                frame_ids.add(identity)
                destination = paths["frames"] / f"{identity}.png"
                if destination.exists() and file_sha256(destination) != identity:
                    raise ContractError("existing fresh frame is corrupt")
                if not destination.exists():
                    destination.write_bytes(payload)
    if len(transition_rows) != 256 * 60:
        raise ContractError("fresh confirmation transition denominator changed")
    if fresh_rgb & upstream_rgb:
        raise ContractError("fresh confirmation has exact RGB overlap with Stage 4 data")

    _write_jsonl(root_path, root_rows)
    _write_jsonl(transition_path, transition_rows)
    receipt = {
        "schema": "switchdoor-stage4b-confirmation-dataset-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "selection_lock_sha256": file_sha256(selection_lock),
        "prior_orbit_union_sha256": prior_orbit_union_sha256(),
        "roots": len(root_rows),
        "transition_rows": len(transition_rows),
        "unique_frames": len(frame_ids),
        "canonical_overlap_with_upstream": 0,
        "exact_rgb_overlap_with_upstream": 0,
        "root_manifest_sha256": file_sha256(root_path),
        "transition_manifest_sha256": file_sha256(transition_path),
        "transition_semantic_sha256": transition_semantic_sha256(transition_rows),
        "selection_lock_winner_id": lock["selected_pipeline"]["candidate_id"],
    }
    receipt_path = paths["audits"] / "dataset_confirmation.json"
    if receipt_path.exists():
        raise ContractError("refusing to overwrite confirmation dataset receipt")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


def require_confirmation_dataset(artifact_root: str | Path) -> dict[str, Any]:
    paths = artifact_paths(artifact_root)
    receipt = read_json(paths["audits"] / "dataset_confirmation.json")
    roots = read_jsonl(paths["roots"] / "confirmation.jsonl")
    transitions = read_jsonl(paths["transitions"] / "confirmation.jsonl")
    expected_roots = [root_record(root) for root in confirmation_registry()]
    if (
        receipt.get("protocol_id") != load_config()["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("roots") != 256
        or len(roots) != 256
        or roots != expected_roots
        or receipt.get("prior_orbit_union_sha256") != prior_orbit_union_sha256()
        or receipt.get("canonical_overlap_with_upstream") != 0
        or receipt.get("exact_rgb_overlap_with_upstream") != 0
        or receipt.get("transition_rows") != 15_360
        or len(transitions) != 15_360
        or receipt.get("root_manifest_sha256") != file_sha256(paths["roots"] / "confirmation.jsonl")
        or receipt.get("transition_manifest_sha256")
        != file_sha256(paths["transitions"] / "confirmation.jsonl")
        or receipt.get("transition_semantic_sha256") != transition_semantic_sha256(transitions)
    ):
        raise ContractError("fresh confirmation dataset receipt binding changed")
    frame_ids = set()
    for row in transitions:
        audit_record_contract(row)
        frame_ids.update((str(row["current_frame_id"]), str(row["next_frame_id"])))
    if receipt.get("unique_frames") != len(frame_ids) or any(
        not (paths["frames"] / f"{identity}.png").is_file()
        or file_sha256(paths["frames"] / f"{identity}.png") != identity
        for identity in frame_ids
    ):
        raise ContractError("fresh confirmation frame bindings changed")
    return receipt


def cache_confirmation_latents(
    artifact_root: str | Path,
    *,
    upstream_artifact_root: str | Path,
    factory_spec: str,
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str,
    batch_size: int,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ContractError("encoder batch size must be positive")
    require_confirmation_dataset(artifact_root)
    upstream_receipt = require_latent_receipt("train", upstream_artifact_root)
    paths = artifact_paths(artifact_root)
    rows = read_jsonl(paths["transitions"] / "confirmation.jsonl")
    frame_ids = sorted(
        {str(row[key]) for row in rows for key in ("current_frame_id", "next_frame_id")}
    )
    stage4 = load_stage4_config()
    if file_sha256(checkpoint_path) != stage4["encoder"]["checkpoint_sha256"]:
        raise ContractError("V-JEPA checkpoint differs from the frozen Stage 4 encoder")
    source_commit = _git_head(source_root)
    if source_commit != stage4["encoder"]["source_commit"]:
        raise ContractError("V-JEPA source commit differs from the frozen Stage 4 encoder")
    if stage4["encoder"]["source_model_tree_must_match_commit"]:
        _require_clean_model_tree(source_root)
    if upstream_receipt.get("factory") != factory_spec:
        raise ContractError("confirmation encoder factory differs from Stage 4 training")
    factory_sha = encoder_factory_source_sha256(factory_spec)
    if upstream_receipt.get("factory_source_sha256") != factory_sha:
        raise ContractError("confirmation encoder adapter differs from Stage 4 training")
    factory = load_encoder_factory(factory_spec)
    encoder = factory(
        config=stage4["encoder"],
        source_root=Path(source_root),
        checkpoint_path=Path(checkpoint_path),
        device=device,
    )
    if not callable(encoder):
        raise ContractError("encoder factory did not return a callable")
    paths["latents"].mkdir(parents=True, exist_ok=True)
    for start in range(0, len(frame_ids), batch_size):
        identities = frame_ids[start : start + batch_size]
        frame_paths = [paths["frames"] / f"{identity}.png" for identity in identities]
        if any(
            not path.is_file() or file_sha256(path) != identity
            for identity, path in zip(identities, frame_paths, strict=True)
        ):
            raise ContractError("fresh content-addressed frame is missing or corrupt")
        values = validate_latents(encoder(frame_paths), batch=len(frame_paths)).astype(np.float16)
        if not np.isfinite(values).all():
            raise ContractError("fresh float16 latent cache overflowed")
        for identity, value in zip(identities, values, strict=True):
            destination = paths["latents"] / f"{identity}.npy"
            if destination.exists():
                prior = np.load(destination, allow_pickle=False)
                if (
                    prior.shape != FEATURE_SHAPE
                    or prior.dtype != np.float16
                    or not np.array_equal(prior, value)
                ):
                    raise ContractError("existing fresh latent differs from this frozen encoder")
            else:
                with destination.open("wb") as handle:
                    np.save(handle, value, allow_pickle=False)
    digest = hashlib.sha256()
    for identity in frame_ids:
        digest.update(identity.encode("ascii"))
        digest.update(b"\0")
        digest.update(file_sha256(paths["latents"] / f"{identity}.npy").encode("ascii"))
        digest.update(b"\n")
    receipt = {
        "schema": "switchdoor-stage4b-confirmation-latents-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "split": "confirmation",
        "dataset_receipt_sha256": file_sha256(paths["audits"] / "dataset_confirmation.json"),
        "unique_frames": len(frame_ids),
        "frame_set_sha256": hashlib.sha256("\n".join(frame_ids).encode("ascii")).hexdigest(),
        "latent_set_sha256": digest.hexdigest(),
        "feature_contract": upstream_receipt["feature_contract"],
        "source_commit": source_commit,
        "factory": factory_spec,
        "factory_source_sha256": factory_sha,
        "cache_dtype": "float16",
        "device_record": device,
    }
    destination = paths["audits"] / "latent_cache_confirmation.json"
    if destination.exists():
        raise ContractError("refusing to overwrite confirmation latent receipt")
    destination.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


def load_fresh_latent(frame_id: str, artifact_root: str | Path) -> np.ndarray:
    path = artifact_paths(artifact_root)["latents"] / f"{frame_id}.npy"
    try:
        value = np.load(path, allow_pickle=False)
    except OSError as exc:
        raise ContractError(f"missing fresh latent: {frame_id}") from exc
    if value.shape != FEATURE_SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ContractError(f"invalid fresh latent: {frame_id}")
    return value


def require_confirmation_latents(artifact_root: str | Path) -> dict[str, Any]:
    paths = artifact_paths(artifact_root)
    require_confirmation_dataset(artifact_root)
    receipt = read_json(paths["audits"] / "latent_cache_confirmation.json")
    rows = read_jsonl(paths["transitions"] / "confirmation.jsonl")
    frame_ids = sorted(
        {str(row[key]) for row in rows for key in ("current_frame_id", "next_frame_id")}
    )
    stage4 = load_stage4_config()
    expected_contract = _feature_contract(
        stage4,
        source_commit=str(stage4["encoder"]["source_commit"]),
        checkpoint_sha256=str(stage4["encoder"]["checkpoint_sha256"]),
    )
    factory = receipt.get("factory")
    if (
        receipt.get("schema") != "switchdoor-stage4b-confirmation-latents-v1"
        or receipt.get("protocol_id") != load_config()["protocol_id"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256()
        or receipt.get("split") != "confirmation"
        or receipt.get("dataset_receipt_sha256")
        != file_sha256(paths["audits"] / "dataset_confirmation.json")
        or receipt.get("unique_frames") != len(frame_ids)
        or receipt.get("frame_set_sha256")
        != hashlib.sha256("\n".join(frame_ids).encode("ascii")).hexdigest()
        or receipt.get("feature_contract") != expected_contract
        or receipt.get("source_commit") != stage4["encoder"]["source_commit"]
        or not isinstance(factory, str)
        or not factory
        or receipt.get("factory_source_sha256") != encoder_factory_source_sha256(factory)
    ):
        raise ContractError("fresh confirmation latent receipt binding changed")
    digest = hashlib.sha256()
    for identity in frame_ids:
        load_fresh_latent(identity, artifact_root)
        digest.update(identity.encode("ascii"))
        digest.update(b"\0")
        digest.update(file_sha256(paths["latents"] / f"{identity}.npy").encode("ascii"))
        digest.update(b"\n")
    if receipt.get("latent_set_sha256") != digest.hexdigest():
        raise ContractError("fresh confirmation latent cache changed after encoding")
    return receipt


__all__ = [
    "artifact_paths",
    "audit_population",
    "cache_confirmation_latents",
    "confirmation_registry",
    "load_fresh_latent",
    "prepare_confirmation",
    "prior_orbit_union",
    "prior_orbit_union_sha256",
    "require_confirmation_dataset",
    "require_confirmation_latents",
    "validate_selection_lock",
    "validate_selection_lock_value",
]
