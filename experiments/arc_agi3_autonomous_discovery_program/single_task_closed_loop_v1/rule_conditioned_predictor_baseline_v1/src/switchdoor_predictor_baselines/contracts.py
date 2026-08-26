from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


PROTOCOL_ID = "switchdoor-j2b-j2h-standard-baseline-measurement-v3"
J2B_PROTOCOL_ID = "switchdoor-j2b-four-move-counterfactual-v1"
J2H_PROTOCOL_ID = "switchdoor-j2h-unified-mediated-composition-v1"
J2F_PROTOCOL_ID = "switchdoor-j2f-replay-balanced-retention-v1"
J2B_SEEDS = (2026072971, 2026072972, 2026072973)
J2H_LINEAGES = (1, 2, 3)
J2H_REPAIR_SEEDS = (2026073101, 2026073102, 2026073103)
J2H_PARENT_SEEDS = J2B_SEEDS
MOVE_ORDER = ("move_up", "move_down", "move_left", "move_right")
OUTPUT_FIELDS = (
    "single_step_baseline_accuracy",
    "two_step_baseline_accuracy",
)
CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "experiment.json"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

SOURCE_IDENTITIES = {
    "j2b": {
        "protocol_id": J2B_PROTOCOL_ID,
        "config_sha256": "fa33103d33eb8e8d8cbfaec80e2d0ec6ed716a54bb3a9d4e6b32573b84ea0569",
        "scientific_freeze_sha256": "dc7248f132259f3f154768dba975798be50fadeb48884177e3df03aa942e9121",
        "confirmation_roots_sha256": "ae6473d66172ace6c5fe388ca3524f104fad95e08dadcbf5a1befc96230572c9",
        "confirmation_frames_sha256": "beeefa88a84543999023cf4c0883d7d10655bb67da3f714c38730598aee255a9",
        "confirmation_episodes_sha256": "1e7ffc796c5212025cd8cbd41d6c7e3f32af3a8fbad807c4bcd8989e2720911c",
        "feature_index_sha256": "65a006e225185db7c9f670cd1d7528469435a91c5eec6c57f2d3771ebcae117b",
    },
    "j2h": {
        "protocol_id": J2H_PROTOCOL_ID,
        "config_sha256": "f4c6619d45f1fd016f19a92bf2ca55699bcc358e8e134330107f15eedafaaf3c",
        "scientific_freeze_sha256": "e64f9859d7fd8584f02ca9426137e38da230b7d7bdd29075a0a8dbbf003bc637",
        "confirmation_roots_sha256": "adcd4eecaf0b2e9d8a0ceb6af37b0245653aad7ba7ed8d68ba7b660d6f61f7b9",
        "confirmation_frames_sha256": "2f70ad308dad6c553dfc661c5c725fd1fcf4a69e58cf5a4bdbb4654fc974fa29",
        "confirmation_episodes_sha256": "16face568e363103898692260b9ddca44a482b15c1ff62cbb50aebbbf5bc21dc",
        "feature_index_sha256": "b5d7c83fe5ee552208789fa20c2388cd0f0f8decdbcf072f0bdc5e61a7f09300",
        "repair_protocol_id": J2F_PROTOCOL_ID,
    },
}
J2B_CHECKPOINTS = {
    "2026072971": "842e67a509fe3baa1c437de0704f6a498e88681a54992f918909fefe7d245481",
    "2026072972": "1756b518d4177058773f066de7bb7686775a6bce0c3280ebba8cb2abac2fe082",
    "2026072973": "7b1b0499b1fea69b0432611f83fb1064786f2a3fdda3ad0e93485ed1fbd161e9",
}
J2H_CHECKPOINTS = {
    "1": "b0ca88f8e1f735291c59c22c6864e6d231f31ed164321a5a4c738c4a80177081",
    "2": "5d5f737c1d1d5295691821590860642c026ebfcb190fe276e3e95f63f8aa2cc5",
    "3": "2a5e2df9dad876c37f33fc77884b0b83984c6543ef66ab7950e988d2d5b66244",
}


class ContractError(ValueError):
    """Raised when a run would not measure the registered baselines."""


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
    _equal(config.get("schema_version"), 3, "schema_version")
    _equal(config.get("protocol_id"), PROTOCOL_ID, "protocol_id")
    _equal(config.get("protocol_status"), "FRESH_FORWARD_MEASUREMENT", "status")
    _equal(dict(mapping(config.get("sources"), "sources")), SOURCE_IDENTITIES, "sources")

    baselines = mapping(config.get("baselines"), "baselines")
    if set(baselines) != {"single_step", "two_step"}:
        raise ContractError("config must define exactly two baselines")
    single = mapping(baselines["single_step"], "single_step")
    _equal(single.get("source"), "j2b", "single source")
    _equal(single.get("split"), "confirmation", "single split")
    _equal(single.get("condition"), "query_only", "single condition")
    _equal(single.get("history"), False, "single history")
    _equal(tuple(single.get("seeds", ())), J2B_SEEDS, "single seeds")
    _equal(
        dict(mapping(single.get("checkpoint_sha256_by_seed"), "single checkpoints")),
        J2B_CHECKPOINTS,
        "single checkpoints",
    )
    _equal(single.get("root_count"), 128, "single roots")
    _equal(single.get("action_quartet_count"), 128, "single quartets")
    _equal(tuple(single.get("move_order", ())), MOVE_ORDER, "single move order")
    _equal(
        single.get("ablation"),
        "all_four_named_branches_receive_source_config_collapsed_action_token",
        "single ablation",
    )
    _equal(single.get("metric"), "strict_nearest_target_accuracy", "single metric")
    _equal(single.get("tie_policy"), "incorrect", "single ties")
    _equal(
        single.get("aggregation"),
        "mean_three_fixed_seeds_within_root_then_mean_128_roots",
        "single aggregation",
    )
    _equal(single.get("output_field"), OUTPUT_FIELDS[0], "single output")

    two = mapping(baselines["two_step"], "two_step")
    _equal(two.get("source"), "j2h", "two source")
    _equal(two.get("split"), "confirmation", "two split")
    _equal(two.get("pipeline"), "RR", "two pipeline")
    _equal(tuple(two.get("lineages", ())), J2H_LINEAGES, "two lineages")
    _lineage_map(two.get("repair_seed_by_lineage"), J2H_REPAIR_SEEDS, "repair seeds")
    _lineage_map(two.get("parent_seed_by_lineage"), J2H_PARENT_SEEDS, "parent seeds")
    _equal(
        dict(mapping(two.get("checkpoint_sha256_by_lineage"), "two checkpoints")),
        J2H_CHECKPOINTS,
        "two checkpoints",
    )
    _equal(two.get("root_count"), 128, "two roots")
    _equal(two.get("trajectory_count_per_lineage"), 1024, "two trajectories")
    _equal(two.get("contrast_pair_count_per_lineage"), 512, "two pairs")
    _equal(two.get("contrast_pairs_per_root"), 4, "two pairs per root")
    _equal(two.get("step1_action"), "interact", "two step1 action")
    _equal(two.get("step1_history"), False, "two step1 history")
    _equal(two.get("step2_action"), "assigned_move", "two step2 action")
    _equal(two.get("step2_history"), False, "two step2 history")
    _equal(
        two.get("step2_current_input"),
        "actual_masked_step1_prediction_tensor",
        "two step2 input",
    )
    _equal(two.get("ground_truth_q1_enters_step2"), False, "two ground truth leak")
    _equal(two.get("metric"), "strict_pass_block_assignment_accuracy", "two metric")
    _equal(two.get("tie_policy"), "incorrect", "two ties")
    _equal(
        two.get("aggregation"),
        "mean_three_fixed_lineages_within_root_then_mean_128_roots",
        "two aggregation",
    )
    _equal(two.get("output_field"), OUTPUT_FIELDS[1], "two output")

    execution = mapping(config.get("execution"), "execution")
    _equal(execution.get("parameter_updates"), 0, "parameter updates")
    _equal(execution.get("checkpoint_or_seed_selection"), False, "selection")
    _equal(execution.get("historical_evaluation_json_allowed"), False, "old JSON")
    _equal(execution.get("historical_summary_allowed"), False, "old summary")
    _equal(execution.get("historical_reported_score_allowed"), False, "old score")
    _equal(
        execution.get("existing_raw_prediction_tensor_allowed_if_provenance_matches"),
        True,
        "raw tensor reuse",
    )
    _equal(
        execution.get("missing_or_nonfinite_prediction_policy"),
        "fail_closed_without_formal_output",
        "prediction failure policy",
    )
    returned = mapping(config.get("return"), "return")
    _equal(tuple(returned.get("fields_in_order", ())), OUTPUT_FIELDS, "return fields")
    _equal(returned.get("filename"), "PREDICTOR_STANDARD_BASELINES.md", "return file")
    _equal(returned.get("format"), "percentage_with_four_decimal_places", "format")
    _equal(returned.get("additional_returned_information"), False, "return scope")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"cannot hash file: {path}") from exc
    return digest.hexdigest()


def canonical_json_sha256(value: Mapping[str, Any]) -> str:
    try:
        payload = json.dumps(
            dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ContractError("cannot canonicalize JSON value") from exc
    return hashlib.sha256(payload).hexdigest()


def require_root_measurement(
    value: Mapping[str, Any],
    *,
    identities: Sequence[int],
    root_count: int,
    label: str,
) -> list[dict[str, Any]]:
    records = value.get("records")
    if not isinstance(records, list) or len(records) != len(identities):
        raise ContractError(f"{label} must contain all fixed repetitions")
    by_identity: dict[int, dict[str, Any]] = {}
    for item in records:
        if not isinstance(item, dict) or type(item.get("identity")) is not int:
            raise ContractError(f"{label} has an invalid repetition identity")
        identity = int(item["identity"])
        if identity in by_identity:
            raise ContractError(f"{label} contains a duplicate repetition")
        roots = item.get("root_order")
        rates = item.get("root_values")
        if (
            not isinstance(roots, list)
            or len(roots) != root_count
            or any(not isinstance(root, str) or not root for root in roots)
            or len(set(roots)) != root_count
        ):
            raise ContractError(f"{label} has an invalid root order")
        if not isinstance(rates, list) or len(rates) != root_count:
            raise ContractError(f"{label} has an invalid root denominator")
        clean_rates: list[float] = []
        for rate in rates:
            if isinstance(rate, bool) or not isinstance(rate, (int, float)):
                raise ContractError(f"{label} contains a non-numeric rate")
            number = float(rate)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ContractError(f"{label} contains an invalid rate")
            clean_rates.append(number)
        copied = dict(item)
        copied["root_order"] = list(roots)
        copied["root_values"] = clean_rates
        by_identity[identity] = copied
    if set(by_identity) != set(identities):
        raise ContractError(f"{label} repetition identities differ")
    return [by_identity[identity] for identity in identities]


def mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{field} must be an object")
    return value


def _lineage_map(value: Any, expected: Sequence[int], field: str) -> None:
    observed = mapping(value, field)
    if set(observed) != {"1", "2", "3"} or tuple(
        observed[str(lineage)] for lineage in J2H_LINEAGES
    ) != tuple(expected):
        raise ContractError(f"{field} changed")


def _equal(actual: Any, expected: Any, field: str) -> None:
    if actual != expected:
        raise ContractError(f"{field} changed: expected {expected!r}, got {actual!r}")
