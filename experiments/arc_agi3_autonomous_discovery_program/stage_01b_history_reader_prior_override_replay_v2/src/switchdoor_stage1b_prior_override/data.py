"""Fresh fixed-generator roots and frozen factual-history materialisation."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .bindings import load_v1_config, prime_stage1a_binding, stage1b_v1_modules
from .config import (
    PANEL,
    PREFIXES,
    PRIORS,
    PROTOCOL_ID,
    SPLITS,
    TARGETS,
    ContractError,
    condition_id,
    condition_role,
    factor_cells,
    file_sha256,
    parse_utc,
    probability_pair,
    scientific_config_sha256,
    scientific_implementation_sha256,
    split_root_count,
    split_roots_per_cell,
    stable_domain_seed,
    utc_now,
    value_sha256,
    write_json,
)
from .lineage import (
    register_confirmation_root_bank,
    verify_confirmation_exposure,
    verify_model_free_assay_certificate,
)

ROOT_SCHEMA = "stage01b-prior-override-root-v2"
HISTORY_SCHEMA = "stage01b-prior-override-history-v2"
ROOT_RECEIPT_SCHEMA = "stage01b-prior-override-root-bank-receipt-v2"
HISTORY_RECEIPT_SCHEMA = "stage01b-prior-override-history-bank-receipt-v2"
MANIFEST_SCHEMA = "stage01b-prior-override-data-manifest-v2"
MODEL_VISIBLE_EVENT_FIELDS = ("frame_id", "action_index", "status_index", "event_order")
STATUS_INDEX = {"CONTINUE": 0, "WIN": 1}
STAGE1A_SOURCE_PANEL = "prior_conditioned_goal_ordering"
HISTORY_FIELDS = (
    "protocol_id",
    "schema_version",
    "history_id",
    "panel",
    "split",
    "root_id",
    "dyad_id",
    "factor_cell",
    "p_green",
    "target",
    "condition_id",
    "condition_role",
    "source_stage1a_row_id",
    "prefixes",
    "audit_events",
    "l2_snapshot",
)


def data_paths(base: str | Path | None = None) -> dict[str, Path]:
    root = Path(__file__).resolve().parents[2] if base is None else Path(base)
    data = root / "data"
    return {
        "base": root,
        "data": data,
        "roots": data / "roots",
        "histories": data / "histories",
        "frames": data / "frames",
        "receipts": data / "receipts",
        "audits": data / "audits",
        "manifest": data / "manifest.json",
    }


def roots_path(split: str, *, base: str | Path | None = None) -> Path:
    _validate_split(split)
    return data_paths(base)["roots"] / f"{PANEL}__{split}.jsonl"


def histories_path(split: str, *, base: str | Path | None = None) -> Path:
    _validate_split(split)
    return data_paths(base)["histories"] / f"{PANEL}__{split}.jsonl"


def _verify_confirmation_assay_branch_file(
    assay: Mapping[str, Any], *, base: str | Path | None
) -> None:
    path = data_paths(base)["data"] / "confirmation_assay_branches.jsonl"
    if not path.is_file() or file_sha256(path) != assay.get("branch_rows_sha256"):
        raise ContractError("confirmation assay does not bind its raw branch evidence")


def _validate_split(split: str) -> None:
    if split not in SPLITS:
        raise ContractError(f"unregistered v2 split: {split}")


def _iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise ContractError(f"missing JSONL artifact: {source}")
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ContractError(f"invalid JSON at {source.name}:{line_number}") from error
            if not isinstance(value, dict):
                raise ContractError(f"non-object JSON row at {source.name}:{line_number}")
            yield value


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _read_self_hashed_receipt(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read receipt: {path}") from error
    if not isinstance(value, dict):
        raise ContractError(f"receipt is not an object: {path}")
    claimed = value.get("receipt_sha256")
    payload = {key: item for key, item in value.items() if key != "receipt_sha256"}
    if not _is_sha256(claimed) or claimed != value_sha256(payload):
        raise ContractError(f"receipt self-hash differs: {path}")
    return value


def verify_history_receipt(
    config: Mapping[str, Any],
    path: str | Path,
    *,
    split: str,
    formal: bool,
    expected_history_bank_sha256: str,
    expected_root_bank_sha256: str | None = None,
    expected_stage1a_identity: Mapping[str, Any] | None = None,
    expected_histories: int | None = None,
    expected_confirmation_exposure_sha256: str | None = None,
    expected_confirmation_assay_sha256: str | None = None,
    expected_confirmation_assay_file_sha256: str | None = None,
    expected_confirmation_pre_history_frame_set_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify one history receipt without trusting an orchestration caller."""

    _validate_split(split)
    if split == "preflight":
        raise ContractError("preflight has no history receipt")
    if not _is_sha256(expected_history_bank_sha256):
        raise ContractError("expected history-bank digest is malformed")
    receipt = _read_self_hashed_receipt(path)
    if (
        receipt.get("receipt_schema") != HISTORY_RECEIPT_SCHEMA
        or receipt.get("protocol_id") != PROTOCOL_ID
        or receipt.get("config_sha256") != scientific_config_sha256(config)
        or receipt.get("scientific_implementation_sha256") != scientific_implementation_sha256()
        or receipt.get("panel") != PANEL
        or receipt.get("split") != split
        or receipt.get("formal") is not formal
        or receipt.get("reader_or_encoder_called") is not False
        or receipt.get("histories_per_root") != 4
        or receipt.get("history_bank_sha256") != expected_history_bank_sha256
        or not _is_sha256(receipt.get("root_bank_sha256"))
        or not isinstance(receipt.get("stage1a_identity"), Mapping)
    ):
        raise ContractError("history receipt scientific identity or prohibitions differ")
    root_dyads = receipt.get("root_dyads")
    histories = receipt.get("histories")
    if (
        isinstance(root_dyads, bool)
        or not isinstance(root_dyads, int)
        or root_dyads <= 0
        or isinstance(histories, bool)
        or not isinstance(histories, int)
        or histories != root_dyads * 4
    ):
        raise ContractError("history receipt denominator is malformed")
    if expected_histories is not None and histories != int(expected_histories):
        raise ContractError("history receipt denominator differs")
    if (
        expected_root_bank_sha256 is not None
        and receipt.get("root_bank_sha256") != expected_root_bank_sha256
    ):
        raise ContractError("history receipt binds another root bank")
    if (
        expected_stage1a_identity is not None
        and receipt.get("stage1a_identity") != expected_stage1a_identity
    ):
        raise ContractError("history receipt binds another Stage 1A identity")
    if split == "confirmation" and formal:
        expected_confirmation = (
            expected_confirmation_exposure_sha256,
            expected_confirmation_assay_sha256,
            expected_confirmation_assay_file_sha256,
            expected_confirmation_pre_history_frame_set_sha256,
        )
        if (
            any(not _is_sha256(value) for value in expected_confirmation)
            or (
                receipt.get("confirmation_exposure_sha256"),
                receipt.get("confirmation_assay_certificate_sha256"),
                receipt.get("confirmation_assay_certificate_file_sha256"),
                receipt.get("confirmation_pre_history_frame_set_sha256"),
            )
            != expected_confirmation
        ):
            raise ContractError("formal confirmation history receipt lacks its exposure/assay")
    elif any(
        receipt.get(field) is not None
        for field in (
            "confirmation_exposure_sha256",
            "confirmation_assay_certificate_sha256",
            "confirmation_assay_certificate_file_sha256",
            "confirmation_pre_history_frame_set_sha256",
        )
    ):
        raise ContractError("non-confirmation history receipt claims confirmation lineage")
    parse_utc(receipt.get("generation_started_at_utc"), name="history generation start")
    parse_utc(receipt.get("generated_at_utc"), name="history generation completion")
    return receipt


def load_roots(split: str, *, base: str | Path | None = None) -> list[dict[str, Any]]:
    return list(_iter_jsonl(roots_path(split, base=base)))


def load_histories(split: str, *, base: str | Path | None = None) -> list[dict[str, Any]]:
    if split == "preflight":
        raise ContractError("preflight is root-only and has no model-visible histories")
    return list(_iter_jsonl(histories_path(split, base=base)))


def _atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ContractError(f"refusing to overwrite frozen data bank: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(
                        dict(row),
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise ContractError(f"refusing to overwrite frozen data bank: {path}") from error
    finally:
        if temporary.exists():
            temporary.unlink()


def rows_jsonl_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Return the exact digest produced by this package's JSONL writer."""

    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            json.dumps(
                dict(row),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _v1_roots_directory(base: str | Path) -> Path:
    root = Path(base).expanduser().resolve()
    candidates = (root / "data" / "roots", root / "roots")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise ContractError("all Stage 1B-v1 root banks are required for D4 exclusion")


def _verify_v1_root_bank_closure(
    base: str | Path,
    *,
    v1_base: str | Path | None,
) -> Path:
    """Verify the v1 manifest closes every registered root partition.

    Full v1 history/source replay remains the responsibility of the completed
    v1 result.  For v2 D4 exclusion we need a narrower fact: the directory being
    scanned contains every registered v1 root bank, with bytes matching its
    formal manifest, and no unmanifested JSONL bank.
    """

    modules = stage1b_v1_modules(v1_base)
    v1_config = load_v1_config(v1_base)
    roots = _v1_roots_directory(base)
    manifest_candidates = (roots.parent / "manifest.json", roots.parent.parent / "manifest.json")
    manifest_path = next((path for path in manifest_candidates if path.is_file()), None)
    if manifest_path is None:
        raise ContractError("formal v1 D4 exclusion requires the v1 data manifest")
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, Mapping)
        or value.get("protocol_id") != modules.config.PROTOCOL_ID
        or value.get("schema_version") != "stage01b-data-manifest-v1"
        or value.get("config_sha256") != modules.config.scientific_config_sha256(v1_config)
        or value.get("formal") is not True
        or value.get("complete") is not True
    ):
        raise ContractError("v1 data manifest is not a complete formal bank")
    entries = value.get("partitions")
    if not isinstance(entries, list) or not all(isinstance(item, Mapping) for item in entries):
        raise ContractError("v1 data manifest partition registry is malformed")
    keyed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for entry in entries:
        key = str(entry.get("panel")), str(entry.get("split"))
        if key in keyed:
            raise ContractError("v1 data manifest contains a duplicate partition")
        keyed[key] = entry
    expected = {
        (str(panel), str(split))
        for panel in modules.config.PANELS
        for split in modules.config.SPLITS
    }
    if set(keyed) != expected:
        raise ContractError("v1 data manifest does not close every registered partition")
    expected_paths = {roots / f"{panel}__{split}.jsonl" for panel, split in expected}
    observed_paths = set(roots.glob("*.jsonl"))
    if observed_paths != expected_paths:
        raise ContractError("v1 root directory differs from its complete manifest registry")
    for panel, split in sorted(expected):
        path = roots / f"{panel}__{split}.jsonl"
        entry = keyed[(panel, split)]
        rows = list(_iter_jsonl(path))
        expected_count = int(modules.config.split_root_count(v1_config, split))
        root_ids = [row.get("root_id") for row in rows]
        if (
            entry.get("formal") is not True
            or entry.get("root_bank_sha256") != file_sha256(path)
            or int(entry.get("root_dyads", -1)) != expected_count
            or len(rows) != expected_count
            or any(
                row.get("protocol_id") != modules.config.PROTOCOL_ID
                or row.get("panel") != panel
                or row.get("split") != split
                for row in rows
            )
            or any(not isinstance(root_id, str) or not root_id for root_id in root_ids)
            or len(root_ids) != len(set(root_ids))
        ):
            raise ContractError(f"v1 root manifest binding differs for {panel}/{split}")
    return roots


def _orbits_from_root_files(directory: Path, *, env: Any) -> set[str]:
    paths = sorted(directory.glob("*.jsonl"))
    if not paths:
        raise ContractError(f"no root banks found under {directory}")
    result: set[str] = set()
    for path in paths:
        for root in _iter_jsonl(path):
            levels = root.get("levels")
            if not isinstance(levels, Sequence) or len(levels) != 2:
                raise ContractError(f"malformed historical root in {path.name}")
            for level in levels:
                if not isinstance(level, Mapping):
                    raise ContractError(f"malformed historical level in {path.name}")
                layout = env.layout_from_dict(level["layout"])
                orbit = str(env.layout_orbit_key(layout))
                if level.get("layout_orbit_id") not in {None, orbit}:
                    raise ContractError(f"historical D4 orbit label changed in {path.name}")
                result.add(orbit)
    return result


def _verify_root_receipt(
    config: Mapping[str, Any],
    *,
    split: str,
    path: str | Path,
    formal: bool,
    stage1a_identity: Mapping[str, Any],
    root_bank_sha256: str,
    root_dyads: int,
    factor_cell_count: int,
    roots_per_factor_cell: int,
    expected_confirmation_exposure_sha256: str | None,
) -> dict[str, Any]:
    receipt = _read_self_hashed_receipt(path)
    if (
        receipt.get("receipt_schema") != ROOT_RECEIPT_SCHEMA
        or receipt.get("protocol_id") != PROTOCOL_ID
        or receipt.get("config_sha256") != scientific_config_sha256(config)
        or receipt.get("scientific_implementation_sha256") != scientific_implementation_sha256()
        or receipt.get("stage1a_identity") != stage1a_identity
        or receipt.get("panel") != PANEL
        or receipt.get("split") != split
        or receipt.get("formal") is not formal
        or receipt.get("root_bank_sha256") != root_bank_sha256
        or receipt.get("root_dyads") != root_dyads
        or receipt.get("factor_cells") != factor_cell_count
        or receipt.get("roots_per_factor_cell") != roots_per_factor_cell
        or receipt.get("prior_target_grid_per_root") != len(PRIORS) * len(TARGETS)
        or receipt.get("headroom_based_root_filtering") is not False
        or receipt.get("reader_based_root_filtering") is not False
        or receipt.get("confirmation_exposure_sha256") != expected_confirmation_exposure_sha256
    ):
        raise ContractError("root-bank generation receipt binding or prohibitions differ")
    started = parse_utc(receipt.get("generation_started_at_utc"), name="root generation start")
    completed = parse_utc(receipt.get("generated_at_utc"), name="root generation completion")
    if completed < started:
        raise ContractError("root generation receipt timestamps are reversed")
    return receipt


def _verify_registered_v2_root_inventory(
    config: Mapping[str, Any],
    *,
    current_split: str,
    v2_data_base: str | Path | None,
    omit: Path | None,
    stage1a_identity: Mapping[str, Any],
    stage1a: Mapping[str, Any],
    base_excluded_orbits: set[str],
) -> tuple[Path, ...]:
    """Return only the exact registered predecessor banks for formal exclusion."""

    _validate_split(current_split)
    roots_directory = data_paths(v2_data_base)["roots"]
    prior_splits = SPLITS[: SPLITS.index(current_split)]
    expected = tuple(roots_path(split, base=v2_data_base) for split in prior_splits)
    observed = set(roots_directory.glob("*.jsonl")) if roots_directory.is_dir() else set()
    if omit is not None:
        observed = {path for path in observed if path.resolve() != omit.resolve()}
    if observed != set(expected):
        raise ContractError(
            "formal v2 root exclusion inventory differs from the registered predecessor splits"
        )
    rolling_exclusions = set(base_excluded_orbits)
    env = stage1a["env"]
    for split, path in zip(prior_splits, expected, strict=True):
        rows = list(_iter_jsonl(path))
        expected_count = split_root_count(config, split)
        if len(rows) != expected_count or any(
            row.get("protocol_id") != PROTOCOL_ID
            or row.get("panel") != PANEL
            or row.get("split") != split
            for row in rows
        ):
            raise ContractError(f"registered predecessor root bank differs for {split}")
        _verify_root_receipt(
            config,
            split=split,
            path=data_paths(v2_data_base)["receipts"] / f"{split}_roots.json",
            formal=split != "dry_run",
            stage1a_identity=stage1a_identity,
            root_bank_sha256=file_sha256(path),
            root_dyads=expected_count,
            factor_cell_count=len(factor_cells(config)),
            roots_per_factor_cell=split_roots_per_cell(config, split),
            expected_confirmation_exposure_sha256=None,
        )
        regenerated = _generate_roots(
            config,
            split,
            roots_per_cell=split_roots_per_cell(config, split),
            cells=factor_cells(config),
            excluded_orbits=rolling_exclusions,
            stage1a=stage1a,
        )
        if rows != regenerated:
            raise ContractError(
                f"registered predecessor {split} bank is not the fixed-generator output"
            )
        for root in rows:
            for level in root["levels"]:
                rolling_exclusions.add(
                    str(env.layout_orbit_key(env.layout_from_dict(level["layout"])))
                )
    return expected


def collect_excluded_orbits(
    config: Mapping[str, Any],
    *,
    current_split: str,
    stage1a_base: str | Path,
    v1_data_base: str | Path | None,
    v1_base: str | Path | None,
    v2_data_base: str | Path | None,
    formal: bool,
    omit: Path | None = None,
) -> set[str]:
    modules = stage1b_v1_modules(v1_base)
    stage1a = prime_stage1a_binding(v1_base=v1_base, stage1a_base=stage1a_base)
    env = stage1a["env"]
    stage1a_identity = dict(modules.bindings.stage1a_identity(stage1a_base))
    result = set(modules.bindings.collect_stage1a_orbits(stage1a_base, require_audited=formal))
    if v1_data_base is None:
        if formal:
            raise ContractError("formal generation requires all v1 root banks for orbit exclusion")
    else:
        roots_directory = (
            _verify_v1_root_bank_closure(v1_data_base, v1_base=v1_base)
            if formal
            else _v1_roots_directory(v1_data_base)
        )
        result.update(_orbits_from_root_files(roots_directory, env=env))
    own = data_paths(v2_data_base)["roots"]
    if formal:
        paths = _verify_registered_v2_root_inventory(
            config,
            current_split=current_split,
            v2_data_base=v2_data_base,
            omit=omit,
            stage1a_identity=stage1a_identity,
            stage1a=stage1a,
            base_excluded_orbits=result,
        )
    else:
        omitted = None if omit is None else omit.resolve()
        paths = tuple(
            path
            for path in sorted(own.glob("*.jsonl"))
            if omitted is None or path.resolve() != omitted
        )
    for path in paths:
        for root in _iter_jsonl(path):
            for level in root["levels"]:
                result.add(str(env.layout_orbit_key(env.layout_from_dict(level["layout"]))))
    return result


def _root_id(split: str, levels: Sequence[Mapping[str, Any]]) -> str:
    return value_sha256(
        {
            "protocol_id": PROTOCOL_ID,
            "panel": PANEL,
            "split": split,
            "layout_ids": [str(level["layout_id"]) for level in levels],
        }
    )[:24]


def _generate_roots(
    config: Mapping[str, Any],
    split: str,
    *,
    roots_per_cell: int,
    cells: Sequence[tuple[str, str, str]],
    excluded_orbits: set[str],
    stage1a: Mapping[str, Any],
) -> list[dict[str, Any]]:
    env = stage1a["env"]
    split_config = config["design"]["splits"][split]
    layout_config = config["design"]["layout"]
    base_seed = stable_domain_seed(
        int(split_config["generation_seed"]),
        config["design"]["generator"]["identity"],
        PANEL,
        split,
        int(config["design"]["randomization"]["panel_seed"]),
    )
    rows: list[dict[str, Any]] = []
    for topology, probe_cost, button_position in cells:
        for cell_index in range(roots_per_cell):
            levels: list[dict[str, Any]] = []
            layouts = []
            for level_index in (1, 2):
                rng = random.Random(
                    stable_domain_seed(
                        base_seed,
                        topology,
                        probe_cost,
                        button_position,
                        cell_index,
                        level_index,
                    )
                )
                layout = env.sample_layout(
                    rng,
                    topology=topology,
                    probe_cost=probe_cost,
                    button_position=button_position,
                    minimum_oracle_actions=int(layout_config["oracle_action_range_per_level"][0]),
                    maximum_oracle_actions=int(layout_config["oracle_action_range_per_level"][1]),
                    maximum_extra_walls=int(layout_config["maximum_extra_walls"]),
                    excluded_orbits=excluded_orbits,
                    required_reversal_priors=PRIORS,
                    minimum_unique_teacher_gap=float(
                        layout_config["minimum_unique_teacher_expected_cost_gap"]
                    ),
                )
                orbit = str(env.layout_orbit_key(layout))
                if orbit in excluded_orbits:
                    raise ContractError("Stage 1A sampler emitted an excluded D4 orbit")
                excluded_orbits.add(orbit)
                layouts.append(layout)
                levels.append(
                    {
                        "level_index": level_index,
                        "layout": env.layout_to_dict(layout),
                        "layout_id": str(env.layout_id(layout)),
                        "layout_orbit_id": orbit,
                        "audit": env.audit_layout(
                            layout,
                            maximum_extra_walls=int(layout_config["maximum_extra_walls"]),
                        ),
                        "eligibility_audit": env.reversal_feasible_band_audit(
                            layout,
                            PRIORS,
                            minimum_unique_teacher_gap=float(
                                layout_config["minimum_unique_teacher_expected_cost_gap"]
                            ),
                        ),
                    }
                )
            root_id = _root_id(split, levels)
            cap = max(
                int(
                    env.try_both_action_cap(
                        layout, multiplier=int(layout_config["action_cap_multiplier"])
                    )
                )
                for layout in layouts
            )
            rows.append(
                {
                    "protocol_id": PROTOCOL_ID,
                    "schema_version": ROOT_SCHEMA,
                    "panel": PANEL,
                    "split": split,
                    "root_id": root_id,
                    "dyad_id": root_id,
                    "factor_cell": {
                        "topology": topology,
                        "probe_cost_direction": probe_cost,
                        "button_position": button_position,
                    },
                    "priors_p_green": list(PRIORS),
                    "targets": list(TARGETS),
                    "levels": levels,
                    "shared_per_level_action_cap": cap,
                }
            )
    return rows


def generate_root_bank(
    config: Mapping[str, Any],
    split: str,
    *,
    stage1a_base: str | Path,
    v1_data_base: str | Path | None,
    v1_base: str | Path | None = None,
    base: str | Path | None = None,
    formal: bool = True,
    roots_per_cell_override: int | None = None,
    factor_cells_override: Sequence[tuple[str, str, str]] | None = None,
    confirmation_exposure: str | Path | None = None,
    prior_v2_base: str | Path | None = None,
) -> dict[str, Any]:
    _validate_split(split)
    if formal and (roots_per_cell_override is not None or factor_cells_override is not None):
        raise ContractError("formal root generation rejects scale or factor-cell overrides")
    exposure = None
    if split == "confirmation" and formal:
        if confirmation_exposure is None:
            raise ContractError("formal confirmation roots require an opened exposure receipt")
        exposure = verify_confirmation_exposure(
            config,
            confirmation_exposure,
            require_open=True,
        )
        if exposure.get("confirmation_root_bank_sha256") is not None:
            raise ContractError("confirmation exposure already registered a root bank")
        exclusion_base = base if prior_v2_base is None else prior_v2_base
        for prior_split, field in (
            ("preflight", "preflight_root_bank_sha256"),
            ("dry_run", "dry_run_root_bank_sha256"),
        ):
            prior_path = roots_path(prior_split, base=exclusion_base)
            if not prior_path.is_file() or file_sha256(prior_path) != exposure.get(field):
                raise ContractError(
                    f"confirmation exposure does not bind the supplied {prior_split} root bank"
                )
    roots_per_cell = (
        split_roots_per_cell(config, split)
        if roots_per_cell_override is None
        else int(roots_per_cell_override)
    )
    cells = tuple(factor_cells(config) if factor_cells_override is None else factor_cells_override)
    if roots_per_cell <= 0 or not cells:
        raise ContractError("root generation requires positive roots and factor cells")
    destination = roots_path(split, base=base)
    receipt_path = data_paths(base)["receipts"] / f"{split}_roots.json"
    if destination.exists() or receipt_path.exists():
        raise ContractError(
            f"root bank or generation receipt already exists: {destination}, {receipt_path}"
        )
    stage1a = prime_stage1a_binding(v1_base=v1_base, stage1a_base=stage1a_base)
    stage1a_identity = dict(stage1b_v1_modules(v1_base).bindings.stage1a_identity(stage1a_base))
    if exposure is not None and exposure.get("stage1a_identity") != stage1a_identity:
        raise ContractError("confirmation exposure binds another frozen Stage 1A identity")
    excluded = collect_excluded_orbits(
        config,
        current_split=split,
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        v2_data_base=(
            prior_v2_base
            if split == "confirmation" and formal and prior_v2_base is not None
            else base
        ),
        formal=formal,
        omit=destination,
    )
    started = utc_now()
    if exposure is not None and parse_utc(started, name="root generation start") <= parse_utc(
        exposure["confirmation_opened_at_utc"], name="confirmation opening"
    ):
        raise ContractError("confirmation root generation did not start after exposure")
    rows = _generate_roots(
        config,
        split,
        roots_per_cell=roots_per_cell,
        cells=cells,
        excluded_orbits=excluded,
        stage1a=stage1a,
    )
    _atomic_jsonl(destination, rows)
    if exposure is not None:
        exposure = register_confirmation_root_bank(
            config,
            confirmation_exposure,
            root_bank_sha256=file_sha256(destination),
        )
    receipt = {
        "receipt_schema": ROOT_RECEIPT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": stage1a_identity,
        "panel": PANEL,
        "split": split,
        "formal": bool(formal),
        "generation_started_at_utc": started,
        "generated_at_utc": utc_now(),
        "root_dyads": len(rows),
        "factor_cells": len(cells),
        "roots_per_factor_cell": roots_per_cell,
        "prior_target_grid_per_root": len(PRIORS) * len(TARGETS),
        "headroom_based_root_filtering": False,
        "reader_based_root_filtering": False,
        "confirmation_exposure_sha256": (
            None if exposure is None else exposure["exposure_receipt_sha256"]
        ),
        "root_bank": str(destination),
        "root_bank_sha256": file_sha256(destination),
    }
    receipt["receipt_sha256"] = value_sha256(receipt)
    write_json(receipt_path, receipt)
    _update_manifest(base, receipt)
    return {**receipt, "receipt_path": str(receipt_path)}


def _history_id(root: Mapping[str, Any], p_green: float, target: str) -> str:
    return value_sha256(
        [PROTOCOL_ID, PANEL, root["split"], root["root_id"], float(p_green), target]
    )[:32]


def _frame_for_state(
    *,
    modules: Any,
    frames: Path,
    layout: Mapping[str, Any],
    state: Mapping[str, Any],
    v33_source_root: str | Path | None,
    memo: dict[tuple[str, str], str],
) -> str:
    key = value_sha256(layout), value_sha256(state)
    if key not in memo:
        memo[key] = str(
            modules.render_adapter.render_and_store(
                frames,
                layout,
                state,
                source_root=v33_source_root,
            )
        )
    return memo[key]


def build_history(
    config: Mapping[str, Any],
    root: Mapping[str, Any],
    *,
    p_green: float,
    target: str,
    stage1a_config: Mapping[str, Any],
    stage1a: Mapping[str, Any],
    v1_modules: Any,
    frames: Path,
    v33_source_root: str | Path | None,
    frame_memo: dict[tuple[str, str], str],
) -> dict[str, Any]:
    # Stage 1A validates panel names before dispatch.  V2 is a new analysis
    # panel, so the thin source adapter presents the unchanged roots under the
    # registered Stage 1A prior-conditioned panel while retaining root_id,
    # layouts, prior, target, cap, policy and all downstream semantics.
    source_root = dict(root)
    source_root["panel"] = STAGE1A_SOURCE_PANEL
    source = stage1a["runner"].run_dyad_row(
        stage1a_config,
        source_root,
        arm="active_goal_main",
        target=target,
        p_green=float(p_green),
    )
    if source.get("root_id") != root.get("root_id") or source.get("arm") != "active_goal_main":
        raise ContractError("Stage 1A history source identity changed")
    levels = source.get("levels")
    if not isinstance(levels, Sequence) or len(levels) != 2:
        raise ContractError("Stage 1A history source does not contain L1/L2")
    l1, l2 = levels
    if not l1.get("success") or not l2.get("success"):
        raise ContractError("active_goal_main exhausted the registered root action cap")
    trace = l1.get("trace")
    if not isinstance(trace, list) or not trace:
        raise ContractError("Stage 1A L1 source trace is empty")
    events: list[dict[str, Any]] = []
    audit_events: list[dict[str, Any]] = []
    decisive: int | None = None
    layout = root["levels"][0]["layout"]
    for order, source_event in enumerate(trace):
        if source_event.get("real") is not True:
            raise ContractError("a simulated event entered the factual reader history")
        status = str(source_event.get("status"))
        action_name = str(source_event.get("action"))
        if status not in STATUS_INDEX:
            raise ContractError("unregistered factual status in reader history")
        try:
            action_index = int(stage1a["env"].Action[action_name])
        except (KeyError, ValueError) as error:
            raise ContractError("unregistered primitive action in reader history") from error
        state_after = source_event.get("state_after")
        if not isinstance(state_after, Mapping):
            raise ContractError("factual event lacks a public successor state")
        frame_id = _frame_for_state(
            modules=v1_modules,
            frames=frames,
            layout=layout,
            state=state_after,
            v33_source_root=v33_source_root,
            memo=frame_memo,
        )
        events.append(
            {
                "frame_id": frame_id,
                "action_index": action_index,
                "status_index": STATUS_INDEX[status],
                "event_order": order,
            }
        )
        audit_events.append(
            {
                "event_order": order,
                "reached_goal": source_event.get("reached_goal"),
                "event_kind": source_event.get("event_kind"),
                "status": status,
                "state_before": source_event.get("state_before"),
                "state_after": state_after,
            }
        )
        if source_event.get("reached_goal") is not None and decisive is None:
            decisive = order
    if decisive is None or events[-1]["status_index"] != STATUS_INDEX["WIN"]:
        raise ContractError("history lacks decisive feedback or final factual WIN")
    p2_belief = probability_pair(trace[decisive]["belief_after"], name="P2 exact belief")
    p3_belief = probability_pair(l1["belief_final"], name="P3 exact belief")
    expected = (1.0, 0.0) if target == "green" else (0.0, 1.0)
    if p2_belief != expected or p3_belief != expected:
        raise ContractError("factual L1 feedback did not resolve the target")
    if probability_pair(l2["belief_initial"], name="L2 carried belief") != expected:
        raise ContractError("Stage 1A did not carry the factual L1 posterior into L2")
    initial_state = stage1a["env"].state_to_dict(
        stage1a["env"].initial_state(stage1a["env"].layout_from_dict(root["levels"][1]["layout"]))
    )
    if not l2.get("trace") or l2["trace"][0].get("state_before") != initial_state:
        raise ContractError("Stage 1A L2 reference does not begin from its fresh state")
    p2_events = [dict(event) for event in events[: decisive + 1]]
    p3_events = [dict(event) for event in events]
    return {
        "protocol_id": PROTOCOL_ID,
        "schema_version": HISTORY_SCHEMA,
        "history_id": _history_id(root, p_green, target),
        "panel": PANEL,
        "split": root["split"],
        "root_id": root["root_id"],
        "dyad_id": root["dyad_id"],
        "factor_cell": root["factor_cell"],
        "p_green": float(p_green),
        "target": target,
        "condition_id": condition_id(p_green, target),
        "condition_role": condition_role(p_green, target),
        "source_stage1a_row_id": source["row_id"],
        "prefixes": {
            "p2_causal_cut": {
                "events": p2_events,
                "length": len(p2_events),
                "exact_belief": list(p2_belief),
                "decisive_event_index": decisive,
                "final_event_index": decisive,
            },
            "p3_l2_start_full": {
                "events": p3_events,
                "length": len(p3_events),
                "exact_belief": list(p3_belief),
                "decisive_event_index": decisive,
                "final_event_index": len(p3_events) - 1,
            },
        },
        "audit_events": audit_events,
        "l2_snapshot": {
            "layout": root["levels"][1]["layout"],
            "layout_id": root["levels"][1]["layout_id"],
            "public_state": initial_state,
            "exact_belief": list(p3_belief),
            "prior": [float(p_green), 1.0 - float(p_green)],
            "action_cap": int(root["shared_per_level_action_cap"]),
            "stage1a_reference": l2,
        },
    }


def materialize_histories(
    config: Mapping[str, Any],
    split: str,
    *,
    stage1a_base: str | Path,
    v1_base: str | Path | None = None,
    v33_source_root: str | Path | None = None,
    base: str | Path | None = None,
    formal: bool = True,
    confirmation_exposure: str | Path | None = None,
    confirmation_assay_certificate: str | Path | None = None,
) -> dict[str, Any]:
    if split == "preflight":
        raise ContractError("preflight must not materialize RGB or reader histories")
    _validate_split(split)
    destination = histories_path(split, base=base)
    receipt_path = data_paths(base)["receipts"] / f"{split}_histories.json"
    if destination.exists() or receipt_path.exists():
        raise ContractError(
            f"history bank or generation receipt already exists: {destination}, {receipt_path}"
        )
    started = utc_now()
    exposure = None
    assay = None
    stage1a_identity = dict(stage1b_v1_modules(v1_base).bindings.stage1a_identity(stage1a_base))
    if split == "confirmation":
        if confirmation_exposure is None:
            raise ContractError("confirmation materialization requires an opened exposure")
        exposure = verify_confirmation_exposure(config, confirmation_exposure, require_open=True)
        if (
            exposure.get("confirmation_root_bank_sha256")
            != file_sha256(roots_path("confirmation", base=base))
            or exposure.get("stage1a_identity") != stage1a_identity
        ):
            raise ContractError("confirmation exposure binds another root bank or Stage 1A")
        if parse_utc(started, name="history materialization start") <= parse_utc(
            exposure["confirmation_opened_at_utc"], name="confirmation opening"
        ):
            raise ContractError("confirmation materialization did not start after exposure")
        if confirmation_assay_certificate is None:
            raise ContractError("confirmation histories require a passing model-free assay")
        try:
            assay = verify_model_free_assay_certificate(
                config,
                confirmation_assay_certificate,
                split="confirmation",
                expected_root_bank_sha256=file_sha256(roots_path("confirmation", base=base)),
                expected_confirmation_exposure_sha256=exposure["exposure_receipt_sha256"],
                require_pass=True,
            )
        except Exception as error:
            raise ContractError("confirmation assay certificate verification failed") from error
        if assay.get("stage1a_identity") != stage1a_identity:
            raise ContractError("confirmation assay certificate identity or PASS binding differs")
        _verify_confirmation_assay_branch_file(assay, base=base)
        if parse_utc(started, name="history materialization start") <= parse_utc(
            assay["generated_at_utc"], name="confirmation assay completion"
        ):
            raise ContractError("confirmation histories started before the assay completed")
    elif formal:
        raise ContractError("dry_run is non-evidentiary and cannot be marked formal")
    roots = load_roots(split, base=base)
    expected_roots = split_root_count(config, split) if formal else len(roots)
    if len(roots) != expected_roots:
        raise ContractError("root bank denominator differs before history materialization")
    stage1a = prime_stage1a_binding(v1_base=v1_base, stage1a_base=stage1a_base)
    modules = stage1b_v1_modules(v1_base)
    stage1a_config = modules.bindings.load_stage1a_config(stage1a_base)
    frames = data_paths(base)["frames"]
    frame_memo: dict[tuple[str, str], str] = {}
    histories = [
        build_history(
            config,
            root,
            p_green=prior,
            target=target,
            stage1a_config=stage1a_config,
            stage1a=stage1a,
            v1_modules=modules,
            frames=frames,
            v33_source_root=v33_source_root,
            frame_memo=frame_memo,
        )
        for root in roots
        for prior in PRIORS
        for target in TARGETS
    ]
    if assay is not None:
        referenced_frames = {
            str(event["frame_id"])
            for history in histories
            for event in history["prefixes"]["p3_l2_start_full"]["events"]
        }
        if referenced_frames & set(assay["pre_history_frame_ids"]):
            raise ContractError(
                "confirmation history reuses RGB that existed before the model-free assay"
            )
    _atomic_jsonl(destination, histories)
    receipt = {
        "receipt_schema": HISTORY_RECEIPT_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": dict(stage1a_identity),
        "panel": PANEL,
        "split": split,
        "formal": bool(formal),
        "generation_started_at_utc": started,
        "generated_at_utc": utc_now(),
        "root_dyads": len(roots),
        "histories": len(histories),
        "histories_per_root": 4,
        "history_bank": str(destination),
        "history_bank_sha256": file_sha256(destination),
        "root_bank_sha256": file_sha256(roots_path(split, base=base)),
        "unique_frames": len(frame_memo),
        "reader_or_encoder_called": False,
        "confirmation_exposure_sha256": (
            None if exposure is None else exposure["exposure_receipt_sha256"]
        ),
        "confirmation_assay_certificate_sha256": (
            None if assay is None else assay["confirmation_assay_certificate_sha256"]
        ),
        "confirmation_assay_certificate_file_sha256": (
            None
            if confirmation_assay_certificate is None
            else file_sha256(confirmation_assay_certificate)
        ),
        "confirmation_pre_history_frame_set_sha256": (
            None if assay is None else assay["pre_history_frame_set_sha256"]
        ),
    }
    receipt["receipt_sha256"] = value_sha256(receipt)
    write_json(receipt_path, receipt)
    _update_manifest(base, receipt)
    return {**receipt, "receipt_path": str(receipt_path)}


def model_visible_prefix(history: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    if prefix not in PREFIXES:
        raise ContractError(f"unregistered reader prefix: {prefix}")
    prefixes = history.get("prefixes")
    selected = prefixes.get(prefix) if isinstance(prefixes, Mapping) else None
    events = selected.get("events") if isinstance(selected, Mapping) else None
    if not isinstance(events, list) or not events:
        raise ContractError("reader prefix is empty or malformed")
    visible = []
    for expected_order, event in enumerate(events):
        if not isinstance(event, Mapping) or set(event) != set(MODEL_VISIBLE_EVENT_FIELDS):
            raise ContractError("model-visible event field whitelist changed")
        if int(event["event_order"]) != expected_order:
            raise ContractError("model-visible event order is not contiguous")
        visible.append({key: event[key] for key in MODEL_VISIBLE_EVENT_FIELDS})
    return {"events": visible, "length": len(visible)}


def _verify_target_twin_firewall(histories: Sequence[Mapping[str, Any]]) -> None:
    grouped: dict[tuple[str, float], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for history in histories:
        grouped[(str(history["root_id"]), float(history["p_green"]))][str(history["target"])] = (
            history
        )
    for key, twins in grouped.items():
        if set(twins) != set(TARGETS):
            raise ContractError(f"target-twin grid is incomplete for {key}")
        green, blue = twins["green"], twins["blue"]
        green_events = green["prefixes"]["p3_l2_start_full"]["events"]
        blue_events = blue["prefixes"]["p3_l2_start_full"]["events"]
        green_decisive = int(green["prefixes"]["p3_l2_start_full"]["decisive_event_index"])
        blue_decisive = int(blue["prefixes"]["p3_l2_start_full"]["decisive_event_index"])
        if green_decisive != blue_decisive:
            raise ContractError("target twins reach first factual feedback at different indices")
        decisive = green_decisive
        if green_events[:decisive] != blue_events[:decisive]:
            raise ContractError("target twins differ before their first factual feedback")
        left, right = green_events[decisive], blue_events[decisive]
        for field in ("frame_id", "action_index", "event_order"):
            if left[field] != right[field]:
                raise ContractError("target twins differ at the shared first goal-entry event")


def _verify_root(
    config: Mapping[str, Any],
    root: Mapping[str, Any],
    *,
    split: str,
    env: Any,
) -> set[str]:
    """Recompute every scientific property serialized in one root dyad."""

    if (
        root.get("protocol_id") != PROTOCOL_ID
        or root.get("schema_version") != ROOT_SCHEMA
        or root.get("root_id") != root.get("dyad_id")
        or root.get("panel") != PANEL
        or root.get("split") != split
    ):
        raise ContractError("root identity/schema changed")
    if tuple(float(value) for value in root.get("priors_p_green", ())) != PRIORS:
        raise ContractError("root prior grid changed")
    if tuple(str(value) for value in root.get("targets", ())) != TARGETS:
        raise ContractError("root target grid changed")
    levels = root.get("levels")
    if not isinstance(levels, list) or len(levels) != 2:
        raise ContractError("root must contain exactly L1 and L2")
    if root["root_id"] != _root_id(split, levels):
        raise ContractError("root identity is not bound to its layouts")
    factor = root.get("factor_cell")
    if not isinstance(factor, Mapping):
        raise ContractError("root factor cell is malformed")
    layout_config = config["design"]["layout"]
    orbits: set[str] = set()
    recomputed_cap = 0
    for expected_index, level in enumerate(levels, start=1):
        if not isinstance(level, Mapping) or int(level.get("level_index", -1)) != expected_index:
            raise ContractError("root level ordering changed")
        layout = env.layout_from_dict(level["layout"])
        if str(env.layout_id(layout)) != str(level.get("layout_id")):
            raise ContractError("serialized layout_id changed")
        orbit = str(env.layout_orbit_key(layout))
        if orbit != str(level.get("layout_orbit_id")) or orbit in orbits:
            raise ContractError("root contains a duplicate or changed D4 orbit")
        orbits.add(orbit)
        audit = env.audit_layout(
            layout,
            maximum_extra_walls=int(layout_config["maximum_extra_walls"]),
        )
        if audit != level.get("audit"):
            raise ContractError("serialized layout audit changed")
        if (
            layout.topology != factor.get("topology")
            or audit.get("probe_cost_direction") != factor.get("probe_cost_direction")
            or audit.get("button_position") != factor.get("button_position")
        ):
            raise ContractError("layout no longer belongs to its registered factor cell")
        eligibility = env.reversal_feasible_band_audit(
            layout,
            PRIORS,
            minimum_unique_teacher_gap=float(
                layout_config["minimum_unique_teacher_expected_cost_gap"]
            ),
        )
        if eligibility != level.get("eligibility_audit") or not eligibility.get("eligible"):
            raise ContractError("layout is outside the registered reversal-feasible band")
        recomputed_cap = max(
            recomputed_cap,
            int(
                env.try_both_action_cap(
                    layout,
                    multiplier=int(layout_config["action_cap_multiplier"]),
                )
            ),
        )
    if recomputed_cap != int(root.get("shared_per_level_action_cap", -1)):
        raise ContractError("shared root action cap changed")
    return orbits


def _verify_history_schema(history: Mapping[str, Any]) -> set[str]:
    """Validate the reader firewall and return every referenced frame identity."""

    if set(history) != set(HISTORY_FIELDS):
        raise ContractError("history top-level schema changed")
    if history.get("root_id") != history.get("dyad_id"):
        raise ContractError("history root_id and dyad_id differ")
    p2 = model_visible_prefix(history, "p2_causal_cut")
    p3 = model_visible_prefix(history, "p3_l2_start_full")
    if p2["events"] != p3["events"][: p2["length"]]:
        raise ContractError("P2 is not a byte-identical prefix of P3")
    prefixes = history["prefixes"]
    p2_meta = prefixes["p2_causal_cut"]
    p3_meta = prefixes["p3_l2_start_full"]
    decisive = int(p3_meta["decisive_event_index"])
    if (
        int(p2_meta["decisive_event_index"]) != decisive
        or int(p2_meta["final_event_index"]) != decisive
        or int(p2_meta["length"]) != decisive + 1
        or int(p3_meta["final_event_index"]) != int(p3_meta["length"]) - 1
        or int(p3["events"][-1]["status_index"]) != STATUS_INDEX["WIN"]
    ):
        raise ContractError("P2/P3 causal indices or terminal status changed")
    audit_events = history.get("audit_events")
    if not isinstance(audit_events, list) or len(audit_events) != p3["length"]:
        raise ContractError("audit events do not pair one-to-one with P3")
    expected_audit_fields = {
        "event_order",
        "reached_goal",
        "event_kind",
        "status",
        "state_before",
        "state_after",
    }
    for order, event in enumerate(audit_events):
        if (
            not isinstance(event, Mapping)
            or set(event) != expected_audit_fields
            or int(event["event_order"]) != order
        ):
            raise ContractError("audit event schema or ordering changed")
    if audit_events[decisive]["reached_goal"] is None or any(
        event["reached_goal"] is not None for event in audit_events[:decisive]
    ):
        raise ContractError("P2 is not cut at the first factual goal entry")
    target = str(history.get("target"))
    expected = (1.0, 0.0) if target == "green" else (0.0, 1.0)
    if target not in TARGETS:
        raise ContractError("history target is outside the registered twins")
    for value, name in (
        (p2_meta["exact_belief"], "P2 exact belief"),
        (p3_meta["exact_belief"], "P3 exact belief"),
        (history["l2_snapshot"]["exact_belief"], "L2 exact belief"),
    ):
        if probability_pair(value, name=name) != expected:
            raise ContractError(f"{name} disagrees with factual feedback")
    probability_pair(history["l2_snapshot"]["prior"], name="L2 prior")
    return {str(event["frame_id"]) for event in p3["events"]}


def verify_root_bank(
    config: Mapping[str, Any],
    split: str,
    *,
    stage1a_base: str | Path,
    v1_data_base: str | Path | None,
    v1_base: str | Path | None = None,
    base: str | Path | None = None,
    formal: bool = True,
    confirmation_exposure: str | Path | None = None,
    prior_v2_base: str | Path | None = None,
) -> dict[str, Any]:
    """Audit a root-only bank before any history rendering or neural inference."""

    _validate_split(split)
    roots = load_roots(split, base=base)
    expected_roots = split_root_count(config, split) if formal else len(roots)
    if len(roots) != expected_roots:
        raise ContractError("root denominator changed")
    counts = Counter(
        (
            root["factor_cell"]["topology"],
            root["factor_cell"]["probe_cost_direction"],
            root["factor_cell"]["button_position"],
        )
        for root in roots
    )
    if formal and (
        set(counts) != set(factor_cells(config))
        or set(counts.values()) != {split_roots_per_cell(config, split)}
    ):
        raise ContractError("root factor-cell balance changed")
    stage1a = prime_stage1a_binding(v1_base=v1_base, stage1a_base=stage1a_base)
    stage1a_identity = dict(stage1b_v1_modules(v1_base).bindings.stage1a_identity(stage1a_base))
    observed_orbits: set[str] = set()
    root_ids: set[str] = set()
    for root in roots:
        root_id = root.get("root_id")
        if not isinstance(root_id, str) or not root_id or root_id in root_ids:
            raise ContractError("root bank contains a missing or duplicate root_id")
        root_ids.add(root_id)
        root_orbits = _verify_root(config, root, split=split, env=stage1a["env"])
        if observed_orbits & root_orbits:
            raise ContractError("root bank repeats a D4 orbit across roots")
        observed_orbits.update(root_orbits)
    excluded = collect_excluded_orbits(
        config,
        current_split=split,
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        v2_data_base=(
            prior_v2_base
            if split == "confirmation" and formal and prior_v2_base is not None
            else base
        ),
        formal=formal,
        omit=roots_path(split, base=base),
    )
    if observed_orbits & excluded:
        raise ContractError("root bank overlaps Stage 1A, v1, or another v2 bank")
    if formal and roots != _generate_roots(
        config,
        split,
        roots_per_cell=split_roots_per_cell(config, split),
        cells=factor_cells(config),
        excluded_orbits=excluded,
        stage1a=stage1a,
    ):
        raise ContractError("formal root bank is not the registered fixed-generator output")
    exposure_sha = None
    if split == "confirmation" and formal:
        if confirmation_exposure is None:
            raise ContractError("confirmation root audit requires its opened exposure")
        exposure = verify_confirmation_exposure(
            config,
            confirmation_exposure,
            require_open=True,
        )
        exposure_sha = exposure["exposure_receipt_sha256"]
        if (
            exposure.get("confirmation_root_bank_sha256")
            != file_sha256(roots_path("confirmation", base=base))
            or exposure.get("stage1a_identity") != stage1a_identity
        ):
            raise ContractError("confirmation exposure binds another root bank or Stage 1A")
        exclusion_base = base if prior_v2_base is None else prior_v2_base
        for prior_split, field in (
            ("preflight", "preflight_root_bank_sha256"),
            ("dry_run", "dry_run_root_bank_sha256"),
        ):
            prior_path = roots_path(prior_split, base=exclusion_base)
            if not prior_path.is_file() or file_sha256(prior_path) != exposure.get(field):
                raise ContractError(f"confirmation audit received another {prior_split} root bank")
    receipt = _verify_root_receipt(
        config,
        split=split,
        path=data_paths(base)["receipts"] / f"{split}_roots.json",
        formal=formal,
        stage1a_identity=stage1a_identity,
        root_bank_sha256=file_sha256(roots_path(split, base=base)),
        root_dyads=len(roots),
        factor_cell_count=len(counts),
        roots_per_factor_cell=next(iter(set(counts.values()))),
        expected_confirmation_exposure_sha256=exposure_sha,
    )
    claimed = receipt["receipt_sha256"]
    audit = {
        "audit_schema": "stage01b-prior-override-root-audit-v2",
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": stage1a_identity,
        "split": split,
        "formal": bool(formal),
        "root_dyads": len(roots),
        "factor_cells": len(counts),
        "layout_orbits": len(observed_orbits),
        "root_bank_sha256": file_sha256(roots_path(split, base=base)),
        "root_receipt_sha256": claimed,
        "confirmation_exposure_sha256": exposure_sha,
        "status": "PASS",
        "checks": [
            {"check_id": "root_schema_and_generator_eligibility", "status": "PASS"},
            {"check_id": "factor_cell_balance", "status": "PASS"},
            {"check_id": "stage1a_v1_v2_orbit_isolation", "status": "PASS"},
            {"check_id": "generation_receipt_identity", "status": "PASS"},
        ],
        "audited_at_utc": utc_now(),
    }
    audit["audit_sha256"] = value_sha256(audit)
    destination = data_paths(base)["audits"] / f"{split}_root_audit.json"
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if existing != audit:
            # audited_at_utc makes a freshly recomputed report differ; an
            # existing report is instead verified below and left immutable.
            if not isinstance(existing, Mapping):
                raise ContractError("existing root audit is not an object")
            existing_payload = {
                key: item for key, item in existing.items() if key != "audit_sha256"
            }
            if existing.get("audit_sha256") != value_sha256(existing_payload) or any(
                existing.get(key) != audit.get(key)
                for key in (
                    "protocol_id",
                    "config_sha256",
                    "scientific_implementation_sha256",
                    "stage1a_identity",
                    "split",
                    "formal",
                    "root_dyads",
                    "factor_cells",
                    "layout_orbits",
                    "root_bank_sha256",
                    "root_receipt_sha256",
                    "confirmation_exposure_sha256",
                    "status",
                    "checks",
                )
            ):
                raise ContractError("existing root audit differs from recomputation")
            return {**dict(existing), "audit_path": str(destination)}
    else:
        write_json(destination, audit)
    return {**audit, "audit_path": str(destination)}


def verify_data(
    config: Mapping[str, Any],
    split: str,
    *,
    stage1a_base: str | Path,
    v1_data_base: str | Path | None,
    v1_base: str | Path | None = None,
    base: str | Path | None = None,
    formal: bool = True,
    confirmation_exposure: str | Path | None = None,
    confirmation_assay_certificate: str | Path | None = None,
    prior_v2_base: str | Path | None = None,
    v33_source_root: str | Path | None = None,
) -> dict[str, Any]:
    _validate_split(split)
    roots = load_roots(split, base=base)
    expected_roots = split_root_count(config, split) if formal else len(roots)
    if len(roots) != expected_roots:
        raise ContractError("root denominator changed")
    counts = Counter(
        (
            root["factor_cell"]["topology"],
            root["factor_cell"]["probe_cost_direction"],
            root["factor_cell"]["button_position"],
        )
        for root in roots
    )
    expected_per_cell = split_roots_per_cell(config, split) if formal else None
    if formal and (
        set(counts) != set(factor_cells(config)) or set(counts.values()) != {expected_per_cell}
    ):
        raise ContractError("root factor-cell balance changed")
    stage1a = prime_stage1a_binding(v1_base=v1_base, stage1a_base=stage1a_base)
    env = stage1a["env"]
    current_stage1a_identity = dict(
        stage1b_v1_modules(v1_base).bindings.stage1a_identity(stage1a_base)
    )
    confirmation_exposure_sha256 = None
    confirmation_assay_sha256 = None
    observed_orbits: set[str] = set()
    root_by_id: dict[str, Mapping[str, Any]] = {}
    for root in roots:
        root_id = str(root.get("root_id", ""))
        if not root_id or root_id in root_by_id:
            raise ContractError("v2 root bank contains a missing or duplicate root_id")
        root_orbits = _verify_root(config, root, split=split, env=env)
        if observed_orbits & root_orbits:
            raise ContractError("v2 root bank repeats a D4 orbit across roots")
        observed_orbits.update(root_orbits)
        root_by_id[root_id] = root
    excluded = collect_excluded_orbits(
        config,
        current_split=split,
        stage1a_base=stage1a_base,
        v1_data_base=v1_data_base,
        v1_base=v1_base,
        v2_data_base=(
            prior_v2_base
            if split == "confirmation" and formal and prior_v2_base is not None
            else base
        ),
        formal=formal,
        omit=roots_path(split, base=base),
    )
    if observed_orbits & excluded:
        raise ContractError("v2 root bank overlaps Stage 1A or Stage 1B-v1 D4 orbits")
    if formal and roots != _generate_roots(
        config,
        split,
        roots_per_cell=split_roots_per_cell(config, split),
        cells=factor_cells(config),
        excluded_orbits=excluded,
        stage1a=stage1a,
    ):
        raise ContractError("formal root bank is not the registered fixed-generator output")
    if not (split == "confirmation" and formal):
        _verify_root_receipt(
            config,
            split=split,
            path=data_paths(base)["receipts"] / f"{split}_roots.json",
            formal=formal,
            stage1a_identity=current_stage1a_identity,
            root_bank_sha256=file_sha256(roots_path(split, base=base)),
            root_dyads=len(roots),
            factor_cell_count=len(counts),
            roots_per_factor_cell=next(iter(set(counts.values()))),
            expected_confirmation_exposure_sha256=None,
        )
    histories: list[dict[str, Any]] = []
    history_bank_value_sha256: str | None = None
    history_source_reconstruction_sha256: str | None = None
    renderer_identity: dict[str, Any] | None = None
    if split != "preflight":
        histories = load_histories(split, base=base)
        if len(histories) != len(roots) * 4:
            raise ContractError("history denominator is not four cells per root")
        keys: set[tuple[str, float, str]] = set()
        history_ids: set[str] = set()
        referenced_frames: set[str] = set()
        for history in histories:
            if (
                history.get("protocol_id") != PROTOCOL_ID
                or history.get("schema_version") != HISTORY_SCHEMA
                or history.get("split") != split
                or history.get("panel") != PANEL
            ):
                raise ContractError("history identity/schema changed")
            key = str(history["root_id"]), float(history["p_green"]), str(history["target"])
            root = root_by_id.get(key[0])
            history_id = str(history.get("history_id", ""))
            if key in keys or not history_id or history_id in history_ids or root is None:
                raise ContractError("duplicate history condition")
            keys.add(key)
            history_ids.add(history_id)
            if key[1] not in PRIORS or key[2] not in TARGETS:
                raise ContractError("history is outside the fixed prior-target grid")
            if history_id != _history_id(root, key[1], key[2]):
                raise ContractError("history_id is not bound to its root and condition")
            if history["factor_cell"] != root["factor_cell"]:
                raise ContractError("history factor cell differs from its root")
            if history["condition_id"] != condition_id(key[1], key[2]) or history[
                "condition_role"
            ] != condition_role(key[1], key[2]):
                raise ContractError("history condition role changed")
            referenced_frames.update(_verify_history_schema(history))
            snapshot = history["l2_snapshot"]
            if (
                snapshot["layout"] != root["levels"][1]["layout"]
                or snapshot["layout_id"] != root["levels"][1]["layout_id"]
                or int(snapshot["action_cap"]) != int(root["shared_per_level_action_cap"])
            ):
                raise ContractError("L2 snapshot differs from its frozen root")
        expected_keys = {
            (root_id, float(prior), target)
            for root_id in root_by_id
            for prior in PRIORS
            for target in TARGETS
        }
        if keys != expected_keys:
            raise ContractError("history bank does not contain the exact four-cell root grid")
        _verify_target_twin_firewall(histories)
        modules = stage1b_v1_modules(v1_base)
        for frame_id in sorted(referenced_frames):
            modules.render_adapter.verify_frame(
                modules.render_adapter.frame_path(data_paths(base)["frames"], frame_id),
                expected_id=frame_id,
            )
        if not (split == "confirmation" and formal):
            verify_history_receipt(
                config,
                data_paths(base)["receipts"] / f"{split}_histories.json",
                split=split,
                formal=formal,
                expected_history_bank_sha256=file_sha256(histories_path(split, base=base)),
                expected_root_bank_sha256=file_sha256(roots_path(split, base=base)),
                expected_stage1a_identity=current_stage1a_identity,
                expected_histories=len(histories),
            )

        sorted_histories = sorted(histories, key=lambda row: str(row["history_id"]))
        history_bank_value_sha256 = value_sha256(sorted_histories)
        renderer_identity = dict(modules.render_adapter.renderer_identity(v33_source_root))
        audit_path = data_paths(base)["audits"] / f"{split}_data_audit.json"
        reusable_deep_audit = False
        if audit_path.is_file():
            try:
                existing_deep_audit = json.loads(audit_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing_deep_audit = None
            if isinstance(existing_deep_audit, Mapping):
                existing_payload = {
                    key: item for key, item in existing_deep_audit.items() if key != "audit_sha256"
                }
                reusable_deep_audit = (
                    existing_deep_audit.get("audit_sha256") == value_sha256(existing_payload)
                    and existing_deep_audit.get("protocol_id") == PROTOCOL_ID
                    and existing_deep_audit.get("config_sha256") == scientific_config_sha256(config)
                    and existing_deep_audit.get("scientific_implementation_sha256")
                    == scientific_implementation_sha256()
                    and existing_deep_audit.get("stage1a_identity") == current_stage1a_identity
                    and existing_deep_audit.get("split") == split
                    and existing_deep_audit.get("formal") is bool(formal)
                    and existing_deep_audit.get("root_bank_sha256")
                    == file_sha256(roots_path(split, base=base))
                    and existing_deep_audit.get("history_bank_sha256")
                    == file_sha256(histories_path(split, base=base))
                    and existing_deep_audit.get("history_bank_value_sha256")
                    == history_bank_value_sha256
                    and existing_deep_audit.get("renderer_identity") == renderer_identity
                    and any(
                        isinstance(check, Mapping)
                        and check.get("check_id") == "history_source_exact_reconstruction"
                        and check.get("status") == "PASS"
                        for check in existing_deep_audit.get("checks", ())
                    )
                )
                if reusable_deep_audit:
                    history_source_reconstruction_sha256 = str(
                        existing_deep_audit.get("history_source_reconstruction_sha256")
                    )
        if not reusable_deep_audit:
            stage1a_config = modules.bindings.load_stage1a_config(stage1a_base)
            frame_memo: dict[tuple[str, str], str] = {}
            with tempfile.TemporaryDirectory(prefix="stage01b-v2-history-audit-") as directory:
                reconstructed = [
                    build_history(
                        config,
                        root,
                        p_green=prior,
                        target=target,
                        stage1a_config=stage1a_config,
                        stage1a=stage1a,
                        v1_modules=modules,
                        frames=Path(directory),
                        v33_source_root=v33_source_root,
                        frame_memo=frame_memo,
                    )
                    for root in roots
                    for prior in PRIORS
                    for target in TARGETS
                ]
            reconstructed = sorted(reconstructed, key=lambda row: str(row["history_id"]))
            if reconstructed != sorted_histories:
                raise ContractError(
                    "history bank differs from the frozen Stage 1A trace and RGB reconstruction"
                )
            history_source_reconstruction_sha256 = value_sha256(reconstructed)
        if history_source_reconstruction_sha256 != history_bank_value_sha256:
            raise ContractError("history source reconstruction digest differs from the bank")
    if split == "confirmation" and formal:
        if confirmation_exposure is None:
            raise ContractError("formal confirmation audit requires its exposure receipt")
        exposure = verify_confirmation_exposure(
            config,
            confirmation_exposure,
            require_open=True,
        )
        confirmation_exposure_sha256 = exposure["exposure_receipt_sha256"]
        if (
            exposure.get("confirmation_root_bank_sha256")
            != file_sha256(roots_path("confirmation", base=base))
            or exposure.get("stage1a_identity") != current_stage1a_identity
        ):
            raise ContractError("confirmation exposure binds another root bank or Stage 1A")
        exclusion_base = base if prior_v2_base is None else prior_v2_base
        for prior_split, field in (
            ("preflight", "preflight_root_bank_sha256"),
            ("dry_run", "dry_run_root_bank_sha256"),
        ):
            prior_path = roots_path(prior_split, base=exclusion_base)
            if not prior_path.is_file() or file_sha256(prior_path) != exposure.get(field):
                raise ContractError(f"confirmation data audit received another {prior_split} bank")
        if confirmation_assay_certificate is None:
            raise ContractError("formal confirmation audit requires its assay certificate")
        try:
            assay = verify_model_free_assay_certificate(
                config,
                confirmation_assay_certificate,
                split="confirmation",
                expected_root_bank_sha256=file_sha256(roots_path("confirmation", base=base)),
                expected_confirmation_exposure_sha256=exposure["exposure_receipt_sha256"],
                require_pass=True,
            )
        except Exception as error:
            raise ContractError("confirmation assay certificate verification failed") from error
        assay_hash = assay["confirmation_assay_certificate_sha256"]
        confirmation_assay_sha256 = assay_hash
        if assay.get("stage1a_identity") != current_stage1a_identity:
            raise ContractError("confirmation assay certificate binding differs")
        _verify_confirmation_assay_branch_file(assay, base=base)
        if referenced_frames & set(assay["pre_history_frame_ids"]):
            raise ContractError(
                "confirmation histories reuse RGB that existed before the model-free assay"
            )
        root_receipt = _verify_root_receipt(
            config,
            split="confirmation",
            path=data_paths(base)["receipts"] / "confirmation_roots.json",
            formal=True,
            stage1a_identity=current_stage1a_identity,
            root_bank_sha256=file_sha256(roots_path("confirmation", base=base)),
            root_dyads=len(roots),
            factor_cell_count=len(counts),
            roots_per_factor_cell=next(iter(set(counts.values()))),
            expected_confirmation_exposure_sha256=exposure["exposure_receipt_sha256"],
        )
        history_receipt = verify_history_receipt(
            config,
            data_paths(base)["receipts"] / "confirmation_histories.json",
            split="confirmation",
            formal=True,
            expected_history_bank_sha256=file_sha256(histories_path("confirmation", base=base)),
            expected_root_bank_sha256=file_sha256(roots_path("confirmation", base=base)),
            expected_stage1a_identity=current_stage1a_identity,
            expected_histories=len(histories),
            expected_confirmation_exposure_sha256=exposure["exposure_receipt_sha256"],
            expected_confirmation_assay_sha256=assay_hash,
            expected_confirmation_assay_file_sha256=file_sha256(confirmation_assay_certificate),
            expected_confirmation_pre_history_frame_set_sha256=assay[
                "pre_history_frame_set_sha256"
            ],
        )
        if parse_utc(
            root_receipt["generation_started_at_utc"], name="root generation start"
        ) <= parse_utc(exposure["confirmation_opened_at_utc"], name="confirmation opening"):
            raise ContractError("confirmation roots started before exposure opening")
        if parse_utc(
            history_receipt["generation_started_at_utc"], name="history generation start"
        ) <= parse_utc(assay["generated_at_utc"], name="confirmation assay completion"):
            raise ContractError("confirmation histories started before assay completion")
    checks = [
        {"check_id": "fixed_denominator", "status": "PASS"},
        {"check_id": "factor_cell_balance", "status": "PASS"},
        {"check_id": "stage1a_v1_v2_orbit_isolation", "status": "PASS"},
    ]
    if split == "preflight":
        checks.extend(
            [
                {"check_id": "complete_prior_target_grid", "status": "NOT_APPLICABLE"},
                {"check_id": "model_visible_field_firewall", "status": "NOT_APPLICABLE"},
                {
                    "check_id": "target_twin_prefeedback_firewall",
                    "status": "NOT_APPLICABLE",
                },
            ]
        )
    else:
        checks.extend(
            [
                {"check_id": "complete_prior_target_grid", "status": "PASS"},
                {"check_id": "model_visible_field_firewall", "status": "PASS"},
                {"check_id": "target_twin_prefeedback_firewall", "status": "PASS"},
                {"check_id": "referenced_frame_content_identity", "status": "PASS"},
                {"check_id": "history_source_exact_reconstruction", "status": "PASS"},
            ]
        )
    report = {
        "audit_schema": "stage01b-prior-override-data-audit-v2",
        "protocol_id": PROTOCOL_ID,
        "config_sha256": scientific_config_sha256(config),
        "scientific_implementation_sha256": scientific_implementation_sha256(),
        "stage1a_identity": current_stage1a_identity,
        "split": split,
        "formal": bool(formal),
        "root_dyads": len(roots),
        "histories": len(histories),
        "layout_orbits": len(observed_orbits),
        "checks": checks,
        "status": "PASS",
        "audited_at_utc": utc_now(),
        "root_bank_sha256": file_sha256(roots_path(split, base=base)),
        "history_bank_sha256": (
            None if split == "preflight" else file_sha256(histories_path(split, base=base))
        ),
        "history_bank_value_sha256": history_bank_value_sha256,
        "history_source_reconstruction_sha256": history_source_reconstruction_sha256,
        "renderer_identity": renderer_identity,
        "confirmation_exposure_sha256": confirmation_exposure_sha256,
        "confirmation_assay_certificate_sha256": confirmation_assay_sha256,
    }
    report["audit_sha256"] = value_sha256(report)
    destination = data_paths(base)["audits"] / f"{split}_data_audit.json"
    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if not isinstance(existing, Mapping):
            raise ContractError("existing data audit is not an object")
        existing_payload = {key: item for key, item in existing.items() if key != "audit_sha256"}
        stable_fields = set(report) - {"audit_sha256", "audited_at_utc"}
        if existing.get("audit_sha256") != value_sha256(existing_payload) or any(
            existing.get(key) != report.get(key) for key in stable_fields
        ):
            raise ContractError("existing data audit differs from recomputation")
        return {**dict(existing), "audit_path": str(destination)}
    write_json(destination, report)
    return {**report, "audit_path": str(destination)}


def _update_manifest(base: str | Path | None, receipt: Mapping[str, Any]) -> None:
    path = data_paths(base)["manifest"]
    existing: dict[str, Any] = {}
    if path.is_file():
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("protocol_id") != PROTOCOL_ID:
            raise ContractError("existing data manifest identity differs")
        existing = value
    entries = {
        (str(item.get("split")), str(item.get("receipt_schema"))): dict(item)
        for item in existing.get("receipts", [])
        if isinstance(item, Mapping)
    }
    key = str(receipt.get("split")), str(receipt.get("receipt_schema"))
    if key in entries and entries[key].get("receipt_sha256") != receipt.get("receipt_sha256"):
        raise ContractError("data manifest receipt collision")
    entries[key] = dict(receipt)
    manifest = {
        "manifest_schema": MANIFEST_SCHEMA,
        "protocol_id": PROTOCOL_ID,
        "receipts": [entries[key] for key in sorted(entries)],
        "updated_at_utc": utc_now(),
    }
    write_json(path, manifest)


__all__ = [
    "HISTORY_FIELDS",
    "HISTORY_RECEIPT_SCHEMA",
    "HISTORY_SCHEMA",
    "MODEL_VISIBLE_EVENT_FIELDS",
    "ROOT_RECEIPT_SCHEMA",
    "ROOT_SCHEMA",
    "STAGE1A_SOURCE_PANEL",
    "build_history",
    "collect_excluded_orbits",
    "data_paths",
    "generate_root_bank",
    "histories_path",
    "load_histories",
    "load_roots",
    "materialize_histories",
    "model_visible_prefix",
    "roots_path",
    "rows_jsonl_sha256",
    "verify_data",
    "verify_history_receipt",
    "verify_root_bank",
]
