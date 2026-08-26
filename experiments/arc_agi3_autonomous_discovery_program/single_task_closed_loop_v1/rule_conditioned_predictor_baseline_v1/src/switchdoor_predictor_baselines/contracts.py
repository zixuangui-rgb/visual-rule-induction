from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


PROTOCOL_ID = "switchdoor-j2b-j2h-standard-baseline-replay-v2"
J2B_PROTOCOL_ID = "switchdoor-j2b-four-move-counterfactual-v1"
J2H_PROTOCOL_ID = "switchdoor-j2h-unified-mediated-composition-v1"
J2B_SUMMARY_SHA256 = (
    "9bc518bcb93320b1bac79ce743a7dbcc0bbf6717d7936e4da86c0ca052bc0cf4"
)
J2H_SUMMARY_SHA256 = (
    "c72ca5db01f24031bf7838558a297018430958193b27d6f3bf4e4bc8740e135d"
)
J2B_SEEDS = (2026072971, 2026072972, 2026072973)
J2H_LINEAGES = (1, 2, 3)
OUTPUT_FIELDS = (
    "single_step_baseline_accuracy",
    "two_step_baseline_accuracy",
)
CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "experiment.json"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """Raised when source evidence does not satisfy the frozen replay contract."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    source = Path(path) if path is not None else CONFIG_PATH
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read config: {source}") from exc
    if not isinstance(value, dict):
        raise ContractError("config must be a JSON object")
    validate_config(value)
    return value


def validate_config(config: Mapping[str, Any]) -> None:
    _equal(config.get("schema_version"), 2, "schema_version")
    _equal(config.get("protocol_id"), PROTOCOL_ID, "protocol_id")
    baselines = _mapping(config.get("baselines"), "baselines")
    if set(baselines) != {"single_step", "two_step"}:
        raise ContractError("config must define exactly the two registered baselines")

    single = _mapping(baselines["single_step"], "baselines.single_step")
    _equal(single.get("source_protocol_id"), J2B_PROTOCOL_ID, "single source protocol")
    _equal(single.get("source_schema_version"), 1, "single source schema")
    _equal(single.get("split"), "confirmation", "single split")
    _equal(single.get("condition"), "query_only", "single condition")
    _equal(single.get("condition_role"), "primary", "single condition role")
    _equal(
        single.get("summary_sha256"),
        J2B_SUMMARY_SHA256,
        "single frozen summary SHA-256",
    )
    _equal(tuple(single.get("seeds", ())), J2B_SEEDS, "single seeds")
    _equal(single.get("root_count_per_seed"), 128, "single root count")
    _equal(single.get("action_quartets_per_seed"), 128, "single quartet count")
    _equal(single.get("control_path"), "controls.collapsed", "single control path")
    _equal(
        single.get("root_values_field"),
        "strict_nearest_target_root_values",
        "single root field",
    )
    _equal(
        single.get("source_scalar_field"),
        "strict_nearest_target_root_macro",
        "single scalar field",
    )
    _equal(
        single.get("collapsed_centered_r2_abs_tolerance"),
        1e-8,
        "single collapsed R2 tolerance",
    )
    _equal(
        single.get("metric_id"),
        "seed_balanced_root_macro_collapsed_strict_nearest_target_accuracy",
        "single metric",
    )
    _equal(single.get("output_field"), OUTPUT_FIELDS[0], "single output field")

    two = _mapping(baselines["two_step"], "baselines.two_step")
    _equal(two.get("source_protocol_id"), J2H_PROTOCOL_ID, "two source protocol")
    _equal(two.get("source_schema_version"), 1, "two source schema")
    _equal(two.get("split"), "confirmation", "two split")
    _equal(two.get("pipeline_code"), "RR", "two pipeline")
    _equal(
        two.get("summary_sha256"),
        J2H_SUMMARY_SHA256,
        "two frozen summary SHA-256",
    )
    _equal(tuple(two.get("lineages", ())), J2H_LINEAGES, "two lineages")
    _equal(two.get("root_count_per_lineage"), 128, "two root count")
    _equal(two.get("trajectories_per_lineage"), 1024, "two trajectory count")
    _equal(two.get("contrast_pairs_per_lineage"), 512, "two pair count")
    _equal(
        two.get("control_path"),
        "controls.history_masked_open_loop",
        "two control path",
    )
    _equal(
        two.get("control_metric"),
        "second_step_increment_pass_block_contrast",
        "two control metric",
    )
    _equal(two.get("root_order_field"), "root_order", "two root order field")
    _equal(two.get("root_values_field"), "root_assignment_values", "two root field")
    _equal(
        two.get("source_scalar_field"),
        "strict_pass_block_assignment_rate",
        "two scalar field",
    )
    _equal(
        two.get("metric_id"),
        "lineage_balanced_root_macro_history_masked_strict_pass_block_assignment_accuracy",
        "two metric",
    )
    _equal(two.get("output_field"), OUTPUT_FIELDS[1], "two output field")
    _seed_map(two.get("repair_seed_by_lineage"), (2026073101, 2026073102, 2026073103))
    _seed_map(two.get("parent_seed_by_lineage"), J2B_SEEDS)

    scoring = _mapping(config.get("scoring"), "scoring")
    _equal(scoring.get("rate_minimum"), 0.0, "rate minimum")
    _equal(scoring.get("rate_maximum"), 1.0, "rate maximum")
    _equal(
        scoring.get("source_scalar_absolute_tolerance"),
        1e-12,
        "source scalar tolerance",
    )
    _equal(
        scoring.get("missing_or_duplicate_source_policy"),
        "fail_closed",
        "source failure policy",
    )

    returned = _mapping(config.get("return"), "return")
    _equal(
        tuple(returned.get("fields_in_order", ())),
        OUTPUT_FIELDS,
        "return fields",
    )
    _equal(returned.get("filename"), "PREDICTOR_STANDARD_BASELINES.md", "return file")
    _equal(
        returned.get("format"),
        "percentage_with_four_decimal_places",
        "return format",
    )
    _equal(returned.get("additional_returned_information"), False, "return scope")


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read source JSON: {source}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"source JSON is not an object: {source}")
    return value


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"cannot hash source file: {path}") from exc
    return digest.hexdigest()


def canonical_json_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_rates(value: Any, count: int, field: str) -> list[float]:
    if not isinstance(value, list) or len(value) != count:
        raise ContractError(f"{field} must contain exactly {count} values")
    result: list[float] = []
    for item in value:
        if not _is_number(item) or not math.isfinite(float(item)):
            raise ContractError(f"{field} contains a non-finite value")
        rate = float(item)
        if not 0.0 <= rate <= 1.0:
            raise ContractError(f"{field} contains a value outside [0,1]")
        result.append(rate)
    return result


def require_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ContractError(f"{field} is not a lowercase SHA-256")
    return value


def require_unique_paths(paths: Sequence[str | Path], count: int, field: str) -> list[Path]:
    if len(paths) != count:
        raise ContractError(f"{field} requires exactly {count} source files")
    resolved = [Path(path).resolve() for path in paths]
    if len(set(resolved)) != count:
        raise ContractError(f"{field} contains duplicate source files")
    if any(not path.is_file() for path in resolved):
        raise ContractError(f"{field} contains a missing source file")
    return resolved


def mapping(value: Any, field: str) -> Mapping[str, Any]:
    return _mapping(value, field)


def is_number(value: Any) -> bool:
    return _is_number(value)


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{field} must be an object")
    return value


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _equal(actual: Any, expected: Any, field: str) -> None:
    if actual != expected:
        raise ContractError(f"{field} changed: expected {expected!r}, got {actual!r}")


def _seed_map(value: Any, expected: Sequence[int]) -> None:
    mapping_value = _mapping(value, "lineage seed map")
    observed = tuple(mapping_value.get(str(index)) for index in J2H_LINEAGES)
    if observed != tuple(expected) or set(mapping_value) != {"1", "2", "3"}:
        raise ContractError("lineage seed map changed")
