"""Deterministically materialize private labels and real RGB frame manifests."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from visual_rule_baseline.core import WorldSpec, WorldState
from visual_rule_baseline.renderer import render_png

from . import PROTOCOL_ID
from .config import (
    ContractError,
    config_sha256,
    load_config,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    sha256_value,
    write_json,
    write_json_once,
    write_jsonl,
)
from .contracts import audit_public_payload
from .data import (
    RootBundle,
    audit_root,
    build_dataset,
    load_decision_records,
    load_episode_scenarios,
)
from .registry import load_checkpoint_registry

SPLIT_ORDER = ("preflight", "train", "dev", "confirmation")
CONFIRMATION_EXPOSURE_CLAIM = Path("receipts/confirmation_exposure_claim.json")
CONFIRMATION_EXPOSURE_RECEIPT = Path("receipts/confirmation_exposure.json")


def _relative_file_summary(path: Path, *, base: Path) -> dict[str, Any]:
    resolved_base = base.resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(resolved_base)
    except ValueError as exc:
        raise ContractError("confirmation receipt artifact is outside its data directory") from exc
    if not resolved.is_file():
        raise ContractError(f"confirmation receipt artifact is missing: {relative}")
    return {
        "relative_path": relative.as_posix(),
        "sha256": sha256_file(resolved),
        "bytes": resolved.stat().st_size,
    }


def _resolve_receipt_file(summary: Any, *, data_dir: Path, label: str) -> Path:
    if not isinstance(summary, Mapping):
        raise ContractError(f"confirmation exposure lacks {label} file summary")
    relative = summary.get("relative_path")
    digest = summary.get("sha256")
    size = summary.get("bytes")
    if (
        not isinstance(relative, str)
        or not relative
        or Path(relative).is_absolute()
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size < 0
    ):
        raise ContractError(f"confirmation exposure {label} file summary is malformed")
    base = data_dir.resolve()
    path = (base / relative).resolve()
    try:
        path.relative_to(base)
    except ValueError as exc:
        raise ContractError(f"confirmation exposure {label} path escapes data directory") from exc
    if not path.is_file() or path.stat().st_size != size or sha256_file(path) != digest:
        raise ContractError(f"confirmation exposure {label} file bytes differ")
    return path


def _stable_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ContractError(f"refusing to overwrite changed artifact: {path}")
        return
    path.write_bytes(payload)


def _frame_rows(root: RootBundle, output: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}

    def add(frame_id: str, spec: Any, state: Any, usage: dict[str, Any]) -> None:
        _, png = render_png(spec, state, renderer="salient", resolution=896)
        png_digest = sha256_bytes(png)
        image_path = output / "images" / f"{png_digest}.png"
        _stable_bytes(image_path, png)
        row = rows.get(frame_id)
        semantic = {"world_spec": spec.to_dict(), "world_state": state.to_dict()}
        if row is None:
            rows[frame_id] = {
                "frame_id": frame_id,
                "split": root.split,
                "image_path": str(image_path.relative_to(output)),
                "png_sha256": png_digest,
                **semantic,
                "usages": [usage],
            }
        else:
            if (
                row["split"] != root.split
                or row["png_sha256"] != png_digest
                or row["world_spec"] != semantic["world_spec"]
                or row["world_state"] != semantic["world_state"]
            ):
                raise ContractError("one frame ID resolves to different observed bytes/semantics")
            row["usages"].append(usage)

    for record in root.decisions:
        for frame_id, task_state in zip(record.default_frame_ids(), record.trace, strict=True):
            add(
                frame_id,
                record.spec,
                task_state.world,
                {"kind": "decision", "sample_id": record.sample_id},
            )
    for episode in root.episodes:
        model_input = episode.initial_model_input()
        add(
            model_input.frame_ids[0],
            episode.spec,
            WorldState(agent=episode.spec.agent_start),
            {"kind": "episode", "episode_id": episode.episode_id},
        )
    return rows


def _root_private(root: RootBundle) -> dict[str, Any]:
    return {
        "root_id": root.root_id,
        "split": root.split,
        "split_role": root.split_role,
        "root_index": root.root_index,
        "candidate_index": root.candidate_index,
        "orbit_hashes": dict(root.orbit_hashes),
        "world_specs": {name: spec.to_dict() for name, spec in sorted(root.specs.items())},
    }


def _write_split(output: Path, roots: list[RootBundle]) -> dict[str, Any]:
    if not roots:
        raise ContractError("cannot materialize an empty split")
    split = roots[0].split
    if any(root.split != split for root in roots):
        raise ContractError("split writer received mixed roots")
    frame_index: dict[str, dict[str, Any]] = {}
    for root in roots:
        for frame_id, row in _frame_rows(root, output).items():
            existing = frame_index.get(frame_id)
            if existing is None:
                frame_index[frame_id] = row
            elif (
                existing["png_sha256"] != row["png_sha256"]
                or existing["world_spec"] != row["world_spec"]
                or existing["world_state"] != row["world_state"]
            ):
                raise ContractError("frame registry identity collision")
            else:
                existing["usages"].extend(row["usages"])
    paths = {
        "roots": output / "roots" / f"{split}.jsonl",
        "decisions": output / "decisions" / f"{split}.jsonl",
        "episodes": output / "episodes" / f"{split}.jsonl",
        "frames": output / "frames" / f"{split}.jsonl",
    }
    rows = {
        "roots": [_root_private(root) for root in roots],
        "decisions": [record.to_private_dict() for root in roots for record in root.decisions],
        "episodes": [episode.to_private_dict() for root in roots for episode in root.episodes],
        "frames": [frame_index[key] for key in sorted(frame_index)],
    }
    for role, path in paths.items():
        if path.exists():
            old = read_jsonl(path)
            if old != rows[role]:
                raise ContractError(f"refusing to replace changed {split}/{role} rows")
        else:
            write_jsonl(path, rows[role])
    return {
        "split": split,
        "roots": len(rows["roots"]),
        "decisions": len(rows["decisions"]),
        "episodes": len(rows["episodes"]),
        "unique_frames": len(rows["frames"]),
        "files": {
            role: {"path": str(path), "sha256": sha256_file(path)} for role, path in paths.items()
        },
    }


def materialize_dataset(
    output_dir: str | Path,
    *,
    splits: list[str],
    config_path: str | Path | None = None,
    checkpoint_registry: str | Path | None = None,
    split_limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate requested splits; confirmation requires a complete frozen registry."""

    config = load_config(config_path)
    requested = tuple(splits)
    if (
        not requested
        or len(set(requested)) != len(requested)
        or any(split not in SPLIT_ORDER for split in requested)
    ):
        raise ContractError("materialize splits are empty, duplicated or unknown")
    output = Path(output_dir)
    formal = split_limits is None
    registry: dict[str, Any] | None = None
    exposure_claim: dict[str, Any] | None = None
    exposure_opened_at: str | None = None
    if "confirmation" in requested:
        if not formal:
            raise ContractError("confirmation cannot be materialized in smoke mode")
        if checkpoint_registry is None:
            raise ContractError("confirmation requires a frozen checkpoint registry")
        exposure_path = output / CONFIRMATION_EXPOSURE_RECEIPT
        claim_path = output / CONFIRMATION_EXPOSURE_CLAIM
        prior_confirmation_artifacts = [
            exposure_path,
            claim_path,
            *(
                output / role / "confirmation.jsonl"
                for role in ("roots", "decisions", "episodes", "frames")
            ),
            *sorted((output / "receipts").glob("materialize_*confirmation*.json")),
        ]
        if any(path.exists() for path in prior_confirmation_artifacts):
            raise ContractError("confirmation exposure has already been attempted in this data dir")
        registry = load_checkpoint_registry(
            str(checkpoint_registry),
            config_path=str(config_path) if config_path is not None else None,
            require_complete=True,
            verify_files=True,
        )
        if registry.get("confirmation_opened_at_utc") is not None:
            raise ContractError("confirmation has already been opened")
        output.mkdir(parents=True, exist_ok=True)
        exposure_opened_at = datetime.now(UTC).isoformat()
        exposure_claim = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "config_sha256": config_sha256(config_path),
            "opened_at_utc": exposure_opened_at,
            "pre_open_registry": {
                "registry_scientific_sha256": registry["registry_scientific_sha256"],
                "frozen_at_utc": registry["frozen_at_utc"],
                "checkpoint_grid_sha256": registry["checkpoint_grid_sha256"],
            },
        }
        exposure_claim["claim_sha256"] = sha256_value(exposure_claim)
        write_json_once(claim_path, exposure_claim)

        # Mark the one permitted opening before generating any confirmation
        # bytes. A failed generation therefore cannot be silently restarted.
        current_registry = load_checkpoint_registry(
            str(checkpoint_registry),
            config_path=str(config_path) if config_path is not None else None,
            require_complete=True,
            verify_files=True,
        )
        if (
            current_registry.get("confirmation_opened_at_utc") is not None
            or current_registry.get("registry_scientific_sha256")
            != registry["registry_scientific_sha256"]
            or current_registry.get("checkpoint_grid_sha256") != registry["checkpoint_grid_sha256"]
        ):
            raise ContractError("checkpoint registry changed before confirmation exposure")
        current_registry["confirmation_opened_at_utc"] = exposure_opened_at
        current_registry["confirmation_data_sha256"] = exposure_claim["claim_sha256"]
        from .registry import validate_checkpoint_registry

        validate_checkpoint_registry(
            current_registry,
            config_path=str(config_path) if config_path is not None else None,
            require_complete=True,
            verify_files=True,
        )
        write_json(checkpoint_registry, current_registry)
        registry = current_registry

    highest = max(SPLIT_ORDER.index(split) for split in requested)
    limits = {
        split: (
            int(config["design"]["splits"][split]["roots"])
            if SPLIT_ORDER.index(split) <= highest
            else 0
        )
        for split in SPLIT_ORDER
    }
    if split_limits is not None:
        limits = {split: int(split_limits.get(split, 0)) for split in SPLIT_ORDER}
    bundle = build_dataset(
        config,
        split_limits=limits,
        confirmation_registry=registry,
        checkpoint_config_path=(str(config_path) if config_path is not None else None),
    )
    output.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[RootBundle]] = {
        split: [root for root in bundle.roots if root.split == split] for split in SPLIT_ORDER
    }
    if "confirmation" in requested:
        for earlier in SPLIT_ORDER[: SPLIT_ORDER.index("confirmation")]:
            path = output / "roots" / f"{earlier}.jsonl"
            expected_rows = [_root_private(root) for root in by_split[earlier]]
            if not path.is_file() or read_jsonl(path) != expected_rows:
                raise ContractError(
                    f"confirmation regeneration does not match the stored earlier roots: {earlier}"
                )
    receipts = [_write_split(output, by_split[split]) for split in requested]

    # Equal rendered bytes cannot silently cross split boundaries.
    byte_owner: dict[str, str] = {}
    for manifest in sorted((output / "frames").glob("*.jsonl")):
        manifest_split = manifest.stem
        for row in read_jsonl(manifest):
            digest = str(row["png_sha256"])
            previous = byte_owner.setdefault(digest, manifest_split)
            if previous != manifest_split:
                raise ContractError("exact rendered frame bytes occur in multiple splits")

    receipt = {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": config_sha256(config_path),
        "formal": formal,
        "requested_splits": list(requested),
        "generation_limits": limits,
        "dataset_audit": dict(bundle.audit),
        "splits": receipts,
    }
    receipt["receipt_sha256"] = sha256_value(receipt)
    receipt_path = output / "receipts" / ("materialize_" + "_".join(requested) + ".json")
    if registry is None:
        write_json(receipt_path, receipt)
    else:
        write_json_once(receipt_path, receipt)

    if registry is not None:
        if exposure_claim is None or exposure_opened_at is None:
            raise ContractError("confirmation exposure claim was not recorded")
        confirmation_files = {
            "labels": _relative_file_summary(
                output / "decisions" / "confirmation.jsonl", base=output
            ),
            "frames": _relative_file_summary(output / "frames" / "confirmation.jsonl", base=output),
            "roots": _relative_file_summary(output / "roots" / "confirmation.jsonl", base=output),
            "episodes": _relative_file_summary(
                output / "episodes" / "confirmation.jsonl", base=output
            ),
        }
        exposure = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "config_sha256": config_sha256(config_path),
            "opened_at_utc": exposure_opened_at,
            "pre_open_registry": {
                "registry_scientific_sha256": registry["registry_scientific_sha256"],
                "frozen_at_utc": registry["frozen_at_utc"],
                "checkpoint_grid_sha256": registry["checkpoint_grid_sha256"],
            },
            "confirmation_files": confirmation_files,
            "exposure_claim": {
                **_relative_file_summary(
                    output / CONFIRMATION_EXPOSURE_CLAIM,
                    base=output,
                ),
                "claim_sha256": exposure_claim["claim_sha256"],
            },
            "materialize_receipt": {
                **_relative_file_summary(receipt_path, base=output),
                "receipt_sha256": receipt["receipt_sha256"],
            },
        }
        exposure["exposure_sha256"] = sha256_value(exposure)
        exposure_path = output / CONFIRMATION_EXPOSURE_RECEIPT
        write_json_once(exposure_path, exposure)

        # Re-read immediately before recording the sole open transition.  This
        # rejects a concurrent or otherwise stale pre-open registry snapshot.
        current_registry = load_checkpoint_registry(
            str(checkpoint_registry),
            config_path=str(config_path) if config_path is not None else None,
            require_complete=True,
            verify_files=True,
        )
        if (
            current_registry.get("confirmation_opened_at_utc") != exposure_opened_at
            or current_registry.get("confirmation_data_sha256") != exposure_claim["claim_sha256"]
            or current_registry.get("registry_scientific_sha256")
            != registry["registry_scientific_sha256"]
            or current_registry.get("checkpoint_grid_sha256") != registry["checkpoint_grid_sha256"]
        ):
            raise ContractError("checkpoint registry changed during confirmation exposure")
        current_registry["confirmation_data_sha256"] = exposure["exposure_sha256"]
        validate_checkpoint_registry(
            current_registry,
            config_path=str(config_path) if config_path is not None else None,
            require_complete=True,
            verify_files=True,
        )
        write_json(checkpoint_registry, current_registry)
        return {
            **receipt,
            "receipt_path": str(receipt_path),
            "confirmation_exposure_receipt_path": str(exposure_path),
            "confirmation_exposure_sha256": exposure["exposure_sha256"],
        }
    return {**receipt, "receipt_path": str(receipt_path)}


def validate_confirmation_exposure_receipt(
    receipt_path: str | Path,
    *,
    checkpoint_registry: str | Path,
    config_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    verify_registry_files: bool = True,
) -> dict[str, Any]:
    """Close the confirmation data bytes against the immutable pre-open registry."""

    exposure_path = Path(receipt_path).resolve()
    raw = read_json(exposure_path)
    if not isinstance(raw, dict):
        raise ContractError("confirmation exposure receipt must be one JSON object")
    claimed_exposure_digest = raw.get("exposure_sha256")
    unsigned = {key: value for key, value in raw.items() if key != "exposure_sha256"}
    if (
        raw.get("schema_version") != 1
        or raw.get("protocol_id") != PROTOCOL_ID
        or raw.get("config_sha256") != config_sha256(config_path)
        or not isinstance(raw.get("opened_at_utc"), str)
        or not isinstance(claimed_exposure_digest, str)
        or claimed_exposure_digest != sha256_value(unsigned)
    ):
        raise ContractError("confirmation exposure receipt identity differs")
    registry = load_checkpoint_registry(
        str(checkpoint_registry),
        config_path=str(config_path) if config_path is not None else None,
        require_complete=True,
        verify_files=verify_registry_files,
    )
    base = Path(data_dir).resolve() if data_dir is not None else exposure_path.parent.parent
    pre_open = raw.get("pre_open_registry")
    if (
        not isinstance(pre_open, Mapping)
        or pre_open.get("registry_scientific_sha256") != registry.get("registry_scientific_sha256")
        or pre_open.get("frozen_at_utc") != registry.get("frozen_at_utc")
        or pre_open.get("checkpoint_grid_sha256") != registry.get("checkpoint_grid_sha256")
        or registry.get("confirmation_opened_at_utc") != raw["opened_at_utc"]
        or registry.get("confirmation_data_sha256") != claimed_exposure_digest
    ):
        raise ContractError("confirmation exposure does not close against its registry")

    claim_summary = raw.get("exposure_claim")
    claim_path = _resolve_receipt_file(
        claim_summary,
        data_dir=base,
        label="exposure_claim",
    )
    claim = read_json(claim_path)
    if not isinstance(claim, dict):
        raise ContractError("confirmation exposure claim is malformed")
    claim_digest = claim.get("claim_sha256")
    claim_unsigned = {key: value for key, value in claim.items() if key != "claim_sha256"}
    if (
        not isinstance(claim_summary, Mapping)
        or claim_path != (base / CONFIRMATION_EXPOSURE_CLAIM).resolve()
        or claim.get("schema_version") != 1
        or claim.get("protocol_id") != PROTOCOL_ID
        or claim.get("config_sha256") != config_sha256(config_path)
        or claim.get("opened_at_utc") != raw["opened_at_utc"]
        or claim.get("pre_open_registry") != pre_open
        or claim_digest != claim_summary.get("claim_sha256")
        or claim_digest != sha256_value(claim_unsigned)
    ):
        raise ContractError("confirmation exposure claim identity differs")

    files = raw.get("confirmation_files")
    if not isinstance(files, Mapping) or set(files) != {
        "labels",
        "frames",
        "roots",
        "episodes",
    }:
        raise ContractError("confirmation exposure file roles differ")
    resolved_files = {
        role: _resolve_receipt_file(summary, data_dir=base, label=role)
        for role, summary in files.items()
    }
    expected_suffixes = {
        "labels": Path("decisions/confirmation.jsonl"),
        "frames": Path("frames/confirmation.jsonl"),
        "roots": Path("roots/confirmation.jsonl"),
        "episodes": Path("episodes/confirmation.jsonl"),
    }
    if any(
        resolved_files[role] != (base / suffix).resolve()
        for role, suffix in expected_suffixes.items()
    ):
        raise ContractError("confirmation exposure file roles point to different artifacts")

    materialize_summary = raw.get("materialize_receipt")
    materialize_path = _resolve_receipt_file(
        materialize_summary,
        data_dir=base,
        label="materialize_receipt",
    )
    materialize = read_json(materialize_path)
    if not isinstance(materialize, dict):
        raise ContractError("confirmation materialize receipt is malformed")
    materialize_unsigned = {
        key: value for key, value in materialize.items() if key != "receipt_sha256"
    }
    if (
        not isinstance(materialize_summary, Mapping)
        or materialize.get("receipt_sha256") != materialize_summary.get("receipt_sha256")
        or materialize.get("receipt_sha256") != sha256_value(materialize_unsigned)
        or materialize.get("formal") is not True
        or "confirmation" not in materialize.get("requested_splits", [])
    ):
        raise ContractError("confirmation materialize receipt identity differs")
    confirmation_rows = [
        row
        for row in materialize.get("splits", [])
        if isinstance(row, Mapping) and row.get("split") == "confirmation"
    ]
    if len(confirmation_rows) != 1:
        raise ContractError("materialize receipt lacks one confirmation split")
    confirmation = confirmation_rows[0]
    config = load_config(config_path)
    expected_roots = int(config["design"]["splits"]["confirmation"]["roots"])
    if (
        confirmation.get("roots") != expected_roots
        or confirmation.get("decisions")
        != expected_roots * int(config["design"]["decisions_per_root"])
        or confirmation.get("episodes")
        != expected_roots * int(config["design"]["episode_panel"]["scenarios_per_root"])
    ):
        raise ContractError("confirmation exposure denominator differs")
    split_files = confirmation.get("files")
    role_map = {
        "labels": "decisions",
        "frames": "frames",
        "roots": "roots",
        "episodes": "episodes",
    }
    if not isinstance(split_files, Mapping) or any(
        not isinstance(split_files.get(materialize_role), Mapping)
        or split_files[materialize_role].get("sha256") != files[exposure_role].get("sha256")
        for exposure_role, materialize_role in role_map.items()
    ):
        raise ContractError("confirmation exposure and materialize file digests differ")
    data_audit = audit_materialized_data(
        base,
        config_path=config_path,
        require_formal=True,
    )
    if "confirmation" not in data_audit.get("splits", {}):
        raise ContractError("formal data audit did not cover confirmation")
    return {
        "status": "PASS",
        "opened_at_utc": raw["opened_at_utc"],
        "registry_scientific_sha256": registry["registry_scientific_sha256"],
        "checkpoint_grid_sha256": registry["checkpoint_grid_sha256"],
        "confirmation_data_sha256": claimed_exposure_digest,
        "confirmation_exposure_receipt_sha256": sha256_file(exposure_path),
        "confirmation_files": dict(files),
    }


def audit_materialized_data(
    data_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    require_formal: bool = True,
) -> dict[str, Any]:
    """Recheck stored digests, denominators, public firewall and split isolation."""

    config = load_config(config_path)
    base = Path(data_dir)
    config_digest = config_sha256(config_path)
    materialize_receipts: list[Mapping[str, Any]] = []
    for receipt_path in sorted((base / "receipts").glob("materialize_*.json")):
        raw = read_json(receipt_path)
        if not isinstance(raw, dict):
            raise ContractError(f"materialize receipt is malformed: {receipt_path}")
        claimed_digest = raw.get("receipt_sha256")
        unsigned = {key: value for key, value in raw.items() if key != "receipt_sha256"}
        if (
            raw.get("protocol_id") != PROTOCOL_ID
            or raw.get("config_sha256") != config_digest
            or claimed_digest != sha256_value(unsigned)
        ):
            raise ContractError(f"materialize receipt identity differs: {receipt_path}")
        materialize_receipts.append(raw)
    if not materialize_receipts:
        raise ContractError("no materialize receipt was found")
    observed: dict[str, Any] = {}
    frame_owner: dict[str, str] = {}
    orbit_owner: dict[str, tuple[str, str]] = {}
    for split in SPLIT_ORDER:
        decisions_path = base / "decisions" / f"{split}.jsonl"
        if not decisions_path.is_file():
            continue
        decisions = read_jsonl(decisions_path)
        episodes = read_jsonl(base / "episodes" / f"{split}.jsonl")
        roots = read_jsonl(base / "roots" / f"{split}.jsonl")
        frames = read_jsonl(base / "frames" / f"{split}.jsonl")
        expected_roots = (
            int(config["design"]["splits"][split]["roots"]) if require_formal else len(roots)
        )
        if len(roots) != expected_roots:
            raise ContractError(f"stored formal root denominator differs for {split}")
        root_ids = [str(row.get("root_id", "")) for row in roots]
        if any(not root_id for root_id in root_ids) or len(set(root_ids)) != len(root_ids):
            raise ContractError(f"stored root identities are missing or duplicated for {split}")
        expected_decisions = expected_roots * int(config["design"]["decisions_per_root"])
        expected_episodes = expected_roots * int(
            config["design"]["episode_panel"]["scenarios_per_root"]
        )
        if len(decisions) != expected_decisions or len(episodes) != expected_episodes:
            raise ContractError(f"stored denominator differs for {split}")
        loaded_decisions = load_decision_records(
            decisions_path,
            max_actions=int(config["public_input"]["maximum_actions"]),
        )
        loaded_episodes = load_episode_scenarios(
            base / "episodes" / f"{split}.jsonl",
            max_actions=int(config["design"]["episode_panel"]["action_cap"]),
        )
        decisions_by_root: dict[str, list[Any]] = {}
        episodes_by_root: dict[str, list[Any]] = {}
        for record in loaded_decisions:
            decisions_by_root.setdefault(record.root_id, []).append(record)
        for scenario in loaded_episodes:
            episodes_by_root.setdefault(scenario.root_id, []).append(scenario)
        for row in roots:
            specs = row.get("world_specs")
            if not isinstance(specs, dict) or set(specs) != {"mapping", "response"}:
                raise ContractError("stored root world-spec bundle differs")
            root_id = str(row.get("root_id", ""))
            reconstructed = RootBundle(
                root_id=root_id,
                split=split,
                split_role=str(row.get("split_role", "")),
                root_index=int(row.get("root_index", -1)),
                candidate_index=int(row.get("candidate_index", -1)),
                specs={name: WorldSpec.from_mapping(value) for name, value in specs.items()},
                orbit_hashes=dict(row.get("orbit_hashes", {})),
                decisions=tuple(decisions_by_root.pop(root_id, ())),
                episodes=tuple(episodes_by_root.pop(root_id, ())),
            )
            audit_root(reconstructed)
        if decisions_by_root or episodes_by_root:
            raise ContractError("stored rows refer to roots outside the root registry")
        for row in decisions:
            audit_public_payload(row["model_input"])
        for row in roots:
            orbit_hashes = row.get("orbit_hashes")
            if not isinstance(orbit_hashes, dict) or not orbit_hashes:
                raise ContractError("stored root lacks semantic-orbit identities")
            for digest in orbit_hashes.values():
                owner = (split, str(row.get("root_id")))
                previous = orbit_owner.setdefault(str(digest), owner)
                if previous != owner:
                    raise ContractError("semantic orbit occurs in multiple roots or splits")
        for row in frames:
            path = base / str(row["image_path"])
            if not path.is_file() or sha256_file(path) != row["png_sha256"]:
                raise ContractError("stored frame path/digest differs")
            previous = frame_owner.setdefault(str(row["png_sha256"]), split)
            if previous != split:
                raise ContractError("exact rendered frame bytes cross splits")
        paths = {
            "roots": base / "roots" / f"{split}.jsonl",
            "decisions": decisions_path,
            "episodes": base / "episodes" / f"{split}.jsonl",
            "frames": base / "frames" / f"{split}.jsonl",
        }
        receipt_match = False
        for receipt in materialize_receipts:
            if bool(receipt.get("formal")) is not require_formal:
                continue
            if receipt.get("generation_limits", {}).get(split) != expected_roots:
                continue
            split_rows = receipt.get("splits")
            if not isinstance(split_rows, list):
                continue
            entry = next(
                (
                    row
                    for row in split_rows
                    if isinstance(row, Mapping) and row.get("split") == split
                ),
                None,
            )
            if not isinstance(entry, Mapping):
                continue
            expected_counts = {
                "roots": len(roots),
                "decisions": len(decisions),
                "episodes": len(episodes),
                "unique_frames": len(frames),
            }
            files = entry.get("files")
            if any(
                entry.get(key) != value for key, value in expected_counts.items()
            ) or not isinstance(files, Mapping):
                continue
            if all(
                isinstance(files.get(role), Mapping)
                and files[role].get("sha256") == sha256_file(path)
                for role, path in paths.items()
            ):
                receipt_match = True
                break
        if not receipt_match:
            mode = "formal" if require_formal else "smoke"
            raise ContractError(f"stored {split} files lack a matched {mode} receipt")
        observed[split] = {
            "roots": len(roots),
            "decisions": len(decisions),
            "episodes": len(episodes),
            "frames": len(frames),
        }
    if not observed:
        raise ContractError("no materialized split was found")
    return {
        "status": "PASS",
        "audit_mode": "formal" if require_formal else "smoke",
        "protocol_id": PROTOCOL_ID,
        "config_sha256": config_digest,
        "splits": observed,
        "public_private_firewall": "PASS",
        "semantic_orbit_isolation": "PASS",
        "exact_frame_byte_isolation": "PASS",
        "recomputed_root_pair_and_label_audit": "PASS",
    }


__all__ = [
    "CONFIRMATION_EXPOSURE_CLAIM",
    "CONFIRMATION_EXPOSURE_RECEIPT",
    "SPLIT_ORDER",
    "audit_materialized_data",
    "materialize_dataset",
    "validate_confirmation_exposure_receipt",
]
