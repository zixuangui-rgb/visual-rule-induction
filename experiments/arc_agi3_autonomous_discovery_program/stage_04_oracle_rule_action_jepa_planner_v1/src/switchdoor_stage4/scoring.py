"""Root-first formal scorer and the only egress-safe result capsule."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .config import LEARNED_ARMS, load_config, scientific_config_sha256
from .contracts import ContractError, canonical_json_bytes
from .data import data_paths, read_jsonl
from .freeze import (
    file_sha256,
    validate_confirmation_execution_receipt,
    validate_freeze_receipt,
)
from .topology import registry

RECORD_TYPES = ("decision", "rule_pair", "state_pair", "reference_decision")
REFERENCE_ID = "mean_pooled_input_matched_1nn_residual"


def paired_root_bootstrap(
    root_values: dict[str, float],
    *,
    draws: int,
    seed: int,
    confidence_level: float,
) -> dict[str, float]:
    if not root_values:
        raise ContractError("root bootstrap requires at least one root")
    values = np.asarray([root_values[key] for key in sorted(root_values)], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ContractError("root bootstrap values must be finite")
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    return {
        "estimate": float(values.mean()),
        "ci95_lower": float(np.quantile(sampled, alpha)),
        "ci95_upper": float(np.quantile(sampled, 1.0 - alpha)),
        "roots": len(values),
    }


def _expected_counts(config: dict[str, Any]) -> dict[str, int]:
    roots = int(config["population"]["root_counts"]["confirmation"])
    seeds = len(config["training"]["seeds"])
    arms = len(LEARNED_ARMS)
    return {
        "decision": roots * seeds * arms * 8,
        "rule_pair": roots * seeds * arms * 30,
        "state_pair": roots * seeds * arms * 4,
        "reference_decision": roots * seeds * 8,
    }


def _record_key(record: dict[str, Any]) -> tuple[Any, ...]:
    kind = record.get("record_type")
    if kind == "decision":
        return (
            kind,
            record.get("root_id"),
            record.get("seed"),
            record.get("arm_id"),
            record.get("visual_twin"),
            record.get("mapping"),
            record.get("context_id"),
        )
    if kind == "rule_pair":
        return (
            kind,
            record.get("root_id"),
            record.get("seed"),
            record.get("arm_id"),
            record.get("pair_id"),
        )
    if kind == "state_pair":
        return (
            kind,
            record.get("root_id"),
            record.get("seed"),
            record.get("arm_id"),
            record.get("visual_twin"),
            record.get("mapping"),
            record.get("door_color"),
        )
    if kind == "reference_decision":
        return (
            kind,
            record.get("root_id"),
            record.get("seed"),
            record.get("reference_id"),
            record.get("visual_twin"),
            record.get("mapping"),
            record.get("context_id"),
        )
    raise ContractError(f"unexpected evaluation record type: {kind!r}")


def _index(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 5:
        raise ContractError(f"{label} must be an action index in [0,4]")
    return value


def _finite(value: Any, label: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be a finite JSON number")
    result = float(value)
    if not np.isfinite(result) or (nonnegative and result < 0):
        raise ContractError(f"{label} is outside its registered finite domain")
    return result


def _finite_list(value: Any, label: str, length: int) -> None:
    if not isinstance(value, list) or len(value) != length:
        raise ContractError(f"{label} must contain exactly {length} values")
    for item in value:
        _finite(item, label)


def _sha256_text(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _base_metadata_from_transitions(
    artifact_root: str | Path,
) -> tuple[
    dict[tuple[str, int, str, str], int],
    dict[tuple[str, str], bool],
    set[tuple[str, int, str, str]],
]:
    rows = read_jsonl(data_paths(artifact_root)["transitions"] / "confirmation.jsonl")
    registered_roots = {root.root_id for root in registry("confirmation")}
    if {str(row.get("root_id")) for row in rows} != registered_roots:
        raise ContractError("confirmation manifest does not contain the registered root roster")
    cells: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    pairs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    state_bases: set[tuple[str, int, str, str]] = set()
    for row in rows:
        root_id = str(row["root_id"])
        pairs[(root_id, str(row["pair_id"]))].append(row)
        if bool(row["decision"]):
            cells[
                (
                    root_id,
                    int(row["visual_twin"]),
                    str(row["mapping"]),
                    str(row["context_id"]),
                )
            ].append(row)
        if str(row["context_id"]) == "red_door_closed_approach":
            state_bases.add(
                (root_id, int(row["visual_twin"]), str(row["mapping"]), "red")
            )
    decision_gold: dict[tuple[str, int, str, str], int] = {}
    for key, cell in cells.items():
        if len(cell) != 5 or {int(row["action_index"]) for row in cell} != set(range(5)):
            raise ContractError("registered decision cell does not contain five actions")
        golds = {
            int(row["action_index"])
            for row in cell
            if row.get("action") == row.get("gold_action")
        }
        if len(golds) != 1:
            raise ContractError("registered decision cell does not contain one gold action")
        decision_gold[key] = next(iter(golds))
    pair_metadata: dict[tuple[str, str], bool] = {}
    for key, pair in pairs.items():
        if len(pair) != 2 or {str(row["mapping"]) for row in pair} != {
            "same_color",
            "cross_color",
        }:
            raise ContractError("registered rule pair is incomplete")
        informative = {bool(row["informative_rule_twin"]) for row in pair}
        if len(informative) != 1:
            raise ContractError("registered rule pair has inconsistent semantics")
        pair_metadata[key] = next(iter(informative))
    return decision_gold, pair_metadata, state_bases


def _fixture_base_metadata(
    rows: list[dict[str, Any]],
) -> tuple[
    dict[tuple[str, int, str, str], int],
    dict[tuple[str, str], bool],
    set[tuple[str, int, str, str]],
]:
    decisions = [row for row in rows if row.get("record_type") == "decision"]
    roots = {str(row.get("root_id")) for row in decisions}
    if len(roots) != 128:
        raise ContractError("fixture must contain 128 synthetic roots")
    decision_gold: dict[tuple[str, int, str, str], int] = {}
    for row in decisions:
        key = (
            str(row.get("root_id")),
            int(row.get("visual_twin", -1)),
            str(row.get("mapping")),
            str(row.get("context_id")),
        )
        gold = _index(row.get("gold_action_index"), "fixture gold action")
        if key in decision_gold and decision_gold[key] != gold:
            raise ContractError("fixture has conflicting gold actions")
        decision_gold[key] = gold
    expected_bases = {
        (root, visual, mapping, context)
        for root in roots
        for visual in (0, 1)
        for mapping in ("same_color", "cross_color")
        for context in ("red_switch_closed", "blue_switch_closed")
    }
    if set(decision_gold) != expected_bases:
        raise ContractError("fixture decision-cell Cartesian product changed")
    pair_metadata: dict[tuple[str, str], bool] = {}
    for row in (item for item in rows if item.get("record_type") == "rule_pair"):
        key = (str(row.get("root_id")), str(row.get("pair_id")))
        informative = row.get("informative")
        if not isinstance(informative, bool):
            raise ContractError("fixture rule-pair informative flag is invalid")
        if key in pair_metadata and pair_metadata[key] != informative:
            raise ContractError("fixture rule-pair semantics changed across repeats")
        pair_metadata[key] = informative
    for root in roots:
        root_pairs = [key for key in pair_metadata if key[0] == root]
        if len(root_pairs) != 30 or sum(pair_metadata[key] for key in root_pairs) != 4:
            raise ContractError("fixture must contain 30 rule pairs, four informative, per root")
    state_bases = {
        (root, visual, mapping, "red")
        for root in roots
        for visual in (0, 1)
        for mapping in ("same_color", "cross_color")
    }
    return decision_gold, pair_metadata, state_bases


def _expected_keys(
    decision_gold: dict[tuple[str, int, str, str], int],
    pair_metadata: dict[tuple[str, str], bool],
    state_bases: set[tuple[str, int, str, str]],
) -> set[tuple[Any, ...]]:
    seeds = [int(seed) for seed in load_config()["training"]["seeds"]]
    result: set[tuple[Any, ...]] = set()
    for root, visual, mapping, context in decision_gold:
        for seed in seeds:
            for arm in LEARNED_ARMS:
                result.add(("decision", root, seed, arm, visual, mapping, context))
            result.add(
                ("reference_decision", root, seed, REFERENCE_ID, visual, mapping, context)
            )
    for root, pair_id in pair_metadata:
        for seed in seeds:
            for arm in LEARNED_ARMS:
                result.add(("rule_pair", root, seed, arm, pair_id))
    for root, visual, mapping, color in state_bases:
        for seed in seeds:
            for arm in LEARNED_ARMS:
                result.add(("state_pair", root, seed, arm, visual, mapping, color))
    return result


def _validate_raw_schema(
    rows: list[dict[str, Any]],
    *,
    decision_gold: dict[tuple[str, int, str, str], int],
    pair_metadata: dict[tuple[str, str], bool],
    state_bases: set[tuple[str, int, str, str]],
) -> None:
    seeds = {int(seed) for seed in load_config()["training"]["seeds"]}
    actual_keys: list[tuple[Any, ...]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ContractError("each raw evaluation row must be an object")
        kind = row.get("record_type")
        if kind not in RECORD_TYPES:
            raise ContractError(f"unexpected evaluation record type: {kind!r}")
        if not isinstance(row.get("root_id"), str) or not row["root_id"]:
            raise ContractError("raw evaluation row is missing root_id")
        seed = row.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed not in seeds:
            raise ContractError("raw evaluation row has an unregistered seed")
        if not isinstance(row.get("valid"), bool):
            raise ContractError("raw evaluation valid flag must be Boolean")
        if kind != "reference_decision" and row.get("arm_id") not in LEARNED_ARMS:
            raise ContractError("raw evaluation row has an unregistered learned arm")
        key = _record_key(row)
        actual_keys.append(key)
        valid = bool(row["valid"])
        if kind == "decision":
            base = (
                str(row["root_id"]),
                int(row.get("visual_twin", -1)),
                str(row.get("mapping")),
                str(row.get("context_id")),
            )
            if base not in decision_gold:
                raise ContractError("decision row is outside the registered semantic cells")
            gold = _index(row.get("gold_action_index"), "decision gold action")
            if gold != decision_gold[base] or row.get("exact_reference_action_index") != gold:
                raise ContractError("decision gold or exact-reference action changed")
            ceiling = row.get("real_next_ceiling_action_index")
            if ceiling is not None:
                _index(ceiling, "real-next ceiling action")
            if valid:
                _index(row.get("chosen_action_index"), "chosen action")
                _index(row.get("copy_current_action_index"), "copy-current action")
                _finite_list(row.get("scores"), "planner scores", 5)
                _finite_list(row.get("real_next_scores"), "real-next scores", 5)
                receipts = row.get("predictor_receipts")
                if (
                    not isinstance(receipts, list)
                    or len(receipts) != 5
                    or not all(_sha256_text(item) for item in receipts)
                ):
                    raise ContractError("valid decision lacks five predictor receipts")
                if not isinstance(row.get("five_action_successor_class_assignment"), bool):
                    raise ContractError("decision action-successor assignment flag is missing")
                _finite(row.get("mean_successor_nrmse"), "successor nRMSE", nonnegative=True)
                _finite(
                    row.get("copy_current_successor_nrmse"),
                    "copy-current successor nRMSE",
                    nonnegative=True,
                )
            elif row.get("chosen_action_index") is not None or not isinstance(
                row.get("model_error"), str
            ):
                raise ContractError("invalid decision must retain one model-output failure")
        elif kind == "rule_pair":
            pair_key = (str(row["root_id"]), str(row.get("pair_id")))
            if pair_key not in pair_metadata or row.get("informative") is not pair_metadata[pair_key]:
                raise ContractError("rule-pair row changed its registered semantics")
            if valid:
                assignment = row.get("strict_bidirectional_assignment")
                if pair_metadata[pair_key] and not isinstance(assignment, bool):
                    raise ContractError("informative rule pair lacks an assignment result")
                if not pair_metadata[pair_key] and assignment is not None:
                    raise ContractError("neutral rule pair must not claim target assignment")
                for field in (
                    "predicted_rule_contrast_over_residual_scale",
                    "true_rule_contrast_over_residual_scale",
                    "correct_target_nrmse",
                    "copy_current_target_nrmse",
                ):
                    _finite(row.get(field), field, nonnegative=True)
            elif not isinstance(row.get("model_error"), str):
                raise ContractError("invalid rule pair must retain one model-output failure")
        elif kind == "state_pair":
            base = (
                str(row["root_id"]),
                int(row.get("visual_twin", -1)),
                str(row.get("mapping")),
                str(row.get("door_color")),
            )
            if base not in state_bases:
                raise ContractError("state-pair row is outside the registered Cartesian product")
            if not isinstance(row.get("strict_bidirectional_assignment"), bool):
                raise ContractError("state-pair assignment flag is missing")
            if not valid and not isinstance(row.get("model_error"), str):
                raise ContractError("invalid state pair must retain one model-output failure")
        else:
            if row.get("reference_id") != REFERENCE_ID:
                raise ContractError("unregistered reference decision")
            base = (
                str(row["root_id"]),
                int(row.get("visual_twin", -1)),
                str(row.get("mapping")),
                str(row.get("context_id")),
            )
            if base not in decision_gold or row.get("gold_action_index") != decision_gold[base]:
                raise ContractError("reference decision changed its registered cell or gold")
            _finite(row.get("mean_successor_nrmse"), "1-NN successor nRMSE", nonnegative=True)
            if valid:
                _index(row.get("chosen_action_index"), "1-NN chosen action")
            elif row.get("chosen_action_index") is not None or not isinstance(
                row.get("model_error"), str
            ):
                raise ContractError("invalid reference must retain one model-output failure")
    if len(actual_keys) != len(set(actual_keys)):
        raise ContractError("raw evaluation contains duplicate registered keys")
    expected = _expected_keys(decision_gold, pair_metadata, state_bases)
    if set(actual_keys) != expected:
        raise ContractError("raw evaluation does not equal the registered Cartesian product")


def _group_metric(
    rows: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], tuple[Any, ...]],
    value_fn: Callable[[dict[str, Any]], float],
    *,
    expected_per_group: int,
) -> dict[tuple[Any, ...], float]:
    grouped: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        grouped[key_fn(row)].append(float(value_fn(row)))
    if any(len(values) != expected_per_group for values in grouped.values()):
        raise ContractError("a registered within-root group has a missing or duplicate row")
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def _root_seed_action(
    rows: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int, str], float], dict[tuple[str, int, str], float]]:
    accuracy = _group_metric(
        rows,
        lambda row: (str(row["root_id"]), int(row["seed"]), str(row["arm_id"])),
        lambda row: float(
            bool(row["valid"])
            and row.get("chosen_action_index") == row.get("gold_action_index")
        ),
        expected_per_group=8,
    )
    joint_groups: dict[tuple[str, int, str], list[bool]] = defaultdict(list)
    for row in rows:
        key = (str(row["root_id"]), int(row["seed"]), str(row["arm_id"]))
        joint_groups[key].append(
            bool(row["valid"])
            and row.get("chosen_action_index") == row.get("gold_action_index")
        )
    joint = {key: float(all(values)) for key, values in joint_groups.items()}
    return accuracy, joint


def _average_seed_by_root(
    values: dict[tuple[str, int, str], float], arm_id: str
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for (root_id, _seed, arm), value in values.items():
        if arm == arm_id:
            grouped[root_id].append(value)
    expected_seeds = len(load_config()["training"]["seeds"])
    if any(len(items) != expected_seeds for items in grouped.values()):
        raise ContractError("a root is missing a registered model seed")
    return {root: float(np.mean(items)) for root, items in grouped.items()}


def _root_contrast(full: dict[str, float], comparator: dict[str, float]) -> dict[str, float]:
    if set(full) != set(comparator):
        raise ContractError("paired root metrics do not contain the same roots")
    return {root: full[root] - comparator[root] for root in full}


def _reference_accuracy(
    decisions: list[dict[str, Any]], field: str, *, arm_id: str
) -> dict[str, float]:
    selected = [row for row in decisions if row["arm_id"] == arm_id]
    grouped = _group_metric(
        selected,
        lambda row: (str(row["root_id"]), int(row["seed"]), arm_id),
        lambda row: float(
            row.get(field) is not None and row.get(field) == row.get("gold_action_index")
        ),
        expected_per_group=8,
    )
    return _average_seed_by_root(grouped, arm_id)


def _one_nn_accuracy(rows: list[dict[str, Any]]) -> dict[str, float]:
    grouped = _group_metric(
        rows,
        lambda row: (str(row["root_id"]), int(row["seed"]), "one_nn"),
        lambda row: float(
            bool(row["valid"])
            and row.get("chosen_action_index") == row.get("gold_action_index")
        ),
        expected_per_group=8,
    )
    return _average_seed_by_root(grouped, "one_nn")


def _rule_support(rows: list[dict[str, Any]], bootstrap: dict[str, Any]) -> dict[str, Any]:
    informative = [row for row in rows if bool(row["informative"])]
    neutral = [row for row in rows if not bool(row["informative"])]
    assignment = _group_metric(
        informative,
        lambda row: (str(row["root_id"]), int(row["seed"]), str(row["arm_id"])),
        lambda row: float(
            bool(row["valid"]) and bool(row.get("strict_bidirectional_assignment"))
        ),
        expected_per_group=4,
    )
    full = _average_seed_by_root(assignment, "oracle_rule_jepa")
    blind = _average_seed_by_root(assignment, "rule_blind_jepa")
    delta = paired_root_bootstrap(
        _root_contrast(full, blind),
        draws=int(bootstrap["draws"]),
        seed=int(bootstrap["seed"]) + 17,
        confidence_level=float(bootstrap["confidence_level"]),
    )
    contrast: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"informative": [], "neutral": []}
    )
    for row in informative + neutral:
        if not bool(row["valid"]):
            continue
        bucket = "informative" if bool(row["informative"]) else "neutral"
        contrast[str(row["arm_id"])][bucket].append(
            float(row["predicted_rule_contrast_over_residual_scale"])
        )
    ratios: dict[str, float | None] = {}
    for arm in LEARNED_ARMS:
        info = contrast[arm]["informative"]
        null = contrast[arm]["neutral"]
        ratios[arm] = (
            None
            if not info or not null
            else float(np.mean(info) / max(float(np.mean(null)), 1e-12))
        )
    return {
        "oracle_rule_assignment_rate": float(np.mean(list(full.values()))),
        "rule_blind_assignment_rate": float(np.mean(list(blind.values()))),
        "assignment_delta": delta,
        "informative_over_neutral_contrast_ratio": ratios,
    }


def _state_support(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        arm: float(
            np.mean(
                [
                    bool(row["valid"]) and bool(row["strict_bidirectional_assignment"])
                    for row in rows
                    if row["arm_id"] == arm
                ]
            )
        )
        for arm in LEARNED_ARMS
    }


def _absolute_support(
    pair_rows: list[dict[str, Any]],
    one_nn_rows: list[dict[str, Any]],
    bootstrap: dict[str, Any],
) -> dict[str, Any]:
    one_nn_complete = all(bool(row["valid"]) for row in one_nn_rows)
    one_nn_mean: float | None = None
    if one_nn_complete:
        one_nn_errors = _group_metric(
            one_nn_rows,
            lambda row: (str(row["root_id"]), int(row["seed"]), "one_nn"),
            lambda row: float(row["mean_successor_nrmse"]),
            expected_per_group=8,
        )
        one_nn = _average_seed_by_root(one_nn_errors, "one_nn")
        one_nn_mean = float(np.mean(list(one_nn.values())))
    if any(not bool(row["valid"]) for row in pair_rows):
        return {
            "status": "PAIR_MODEL_OUTPUT_FAILURES_PREVENT_FIXED_DENOMINATOR_ERROR_ESTIMATE",
            "oracle_rule_mean_nrmse": None,
            "rule_blind_mean_nrmse": None,
            "copy_current_mean_nrmse": None,
            "one_nn_status": (
                "COMPLETE"
                if one_nn_complete
                else "MODEL_OUTPUT_FAILURES_PREVENT_1NN_ERROR_ESTIMATE"
            ),
            "one_nn_decision_mean_nrmse": one_nn_mean,
            "improvement_vs_rule_blind": None,
            "improvement_vs_copy_current": None,
        }
    errors = _group_metric(
        pair_rows,
        lambda row: (str(row["root_id"]), int(row["seed"]), str(row["arm_id"])),
        lambda row: float(row["correct_target_nrmse"]),
        expected_per_group=30,
    )
    copy_errors = _group_metric(
        [row for row in pair_rows if row["arm_id"] == "oracle_rule_jepa"],
        lambda row: (str(row["root_id"]), int(row["seed"]), "copy_current"),
        lambda row: float(row["copy_current_target_nrmse"]),
        expected_per_group=30,
    )
    full = _average_seed_by_root(errors, "oracle_rule_jepa")
    blind = _average_seed_by_root(errors, "rule_blind_jepa")
    copy = _average_seed_by_root(copy_errors, "copy_current")
    kwargs = {
        "draws": int(bootstrap["draws"]),
        "confidence_level": float(bootstrap["confidence_level"]),
    }
    return {
        "status": "COMPLETE",
        "oracle_rule_mean_nrmse": float(np.mean(list(full.values()))),
        "rule_blind_mean_nrmse": float(np.mean(list(blind.values()))),
        "copy_current_mean_nrmse": float(np.mean(list(copy.values()))),
        "one_nn_status": (
            "COMPLETE"
            if one_nn_complete
            else "MODEL_OUTPUT_FAILURES_PREVENT_1NN_ERROR_ESTIMATE"
        ),
        "one_nn_decision_mean_nrmse": one_nn_mean,
        "improvement_vs_rule_blind": paired_root_bootstrap(
            _root_contrast(blind, full),
            seed=int(bootstrap["seed"]) + 31,
            **kwargs,
        ),
        "improvement_vs_copy_current": paired_root_bootstrap(
            _root_contrast(copy, full),
            seed=int(bootstrap["seed"]) + 47,
            **kwargs,
        ),
    }


def _promotion_decision(
    observed: float | None, comparator: str, threshold: float
) -> dict[str, Any]:
    passed = False
    if observed is not None and np.isfinite(observed):
        passed = observed > threshold if comparator == ">" else observed >= threshold
    return {
        "observed": observed,
        "comparator": comparator,
        "threshold": threshold,
        "passed": bool(passed),
    }


def _artifact_receipt(
    path: Path, logical_name: str, producer: str, *, verified: bool
) -> dict[str, Any]:
    if not path.is_file():
        return {
            "logical_name": logical_name,
            "producer": producer,
            "verification_status": "MISSING",
        }
    return {
        "logical_name": logical_name,
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "producer": producer,
        "verification_status": "VERIFIED" if verified else "PRESENT_NOT_BOUND",
    }


def score_results(
    input_path: str | Path,
    output_path: str | Path,
    *,
    freeze_receipt: str | Path | None = None,
    deviations: list[str] | None = None,
    fixture_mode: bool = False,
) -> dict[str, Any]:
    source = Path(input_path)
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("refusing to overwrite a Stage 4 result capsule")
    if not fixture_mode and destination.name != "stage4_result_capsule.json":
        raise ContractError("formal result capsule must use its registered logical filename")
    config = load_config()
    if not source.is_file():
        raise ContractError("formal evaluation input is missing")
    input_schema_error = False
    try:
        rows = read_jsonl(source)
    except ContractError:
        rows = []
        input_schema_error = True
    expected = _expected_counts(config)
    observed_counter = Counter(str(row.get("record_type")) for row in rows)
    observed = {kind: int(observed_counter.get(kind, 0)) for kind in RECORD_TYPES}
    reasons = [
        f"{kind} rows expected {count}, observed {observed[kind]}"
        for kind, count in expected.items()
        if observed[kind] != count
    ]
    if input_schema_error:
        reasons.append("raw evaluation is not valid object-only JSONL")
    unknown = sorted(set(observed_counter) - set(RECORD_TYPES), key=str)
    if unknown:
        reasons.append("raw evaluation contains unexpected record types")
    recorded_deviations = [] if deviations is None else list(deviations)
    if recorded_deviations:
        reasons.append("one or more scientific protocol deviations were recorded")

    freeze: dict[str, Any] | None = None
    execution: dict[str, Any] | None = None
    artifact_root: Path | None = None
    formal_binding_ok = fixture_mode
    if not fixture_mode:
        if freeze_receipt is None:
            reasons.append("formal score is missing the execution freeze receipt")
        else:
            try:
                freeze = validate_freeze_receipt(
                    freeze_receipt,
                    require_checkpoints=True,
                )
                artifact_root = Path(str(freeze["artifact_root_record"])).resolve()
                execution = validate_confirmation_execution_receipt(
                    artifact_root,
                    freeze_receipt=freeze_receipt,
                    raw_path=source,
                )
                formal_binding_ok = True
            except ContractError:
                reasons.append("freeze or confirmation execution binding validation failed")

    decision_gold: dict[tuple[str, int, str, str], int] = {}
    pair_metadata: dict[tuple[str, str], bool] = {}
    state_bases: set[tuple[str, int, str, str]] = set()
    if formal_binding_ok:
        try:
            if fixture_mode:
                decision_gold, pair_metadata, state_bases = _fixture_base_metadata(rows)
            elif artifact_root is not None:
                decision_gold, pair_metadata, state_bases = _base_metadata_from_transitions(
                    artifact_root
                )
            else:  # pragma: no cover - guarded by formal_binding_ok
                raise ContractError("formal artifact root is unavailable")
            _validate_raw_schema(
                rows,
                decision_gold=decision_gold,
                pair_metadata=pair_metadata,
                state_bases=state_bases,
            )
        except (ContractError, TypeError, ValueError):
            reasons.append("raw evaluation schema or registered Cartesian product validation failed")

    if any(
        row.get("record_type") == "decision"
        and row.get("exact_reference_action_index") != row.get("gold_action_index")
        for row in rows
    ):
        reasons.append("exact robust-potential reference failed a registered decision cell")

    freeze_identity: dict[str, Any] | None = None
    if freeze is not None and freeze_receipt is not None:
        freeze_identity = {
            "receipt_sha256": file_sha256(freeze_receipt),
            "source_revision_record": freeze.get("source_revision_record"),
            "runtime_record_sha256": freeze.get("runtime_record_sha256"),
            "checkpoint_registry": [
                {"logical_id": row["logical_id"], "sha256": row["sha256"]}
                for row in freeze["checkpoint_registry"]
            ],
            "code_registry": {
                name: {"sha256": row["sha256"]}
                for name, row in freeze["code_registry"].items()
            },
        }
    model_failures = {
        kind: int(
            sum(row.get("record_type") == kind and row.get("valid") is False for row in rows)
        )
        for kind in RECORD_TYPES
    }
    artifact_receipts = [
        _artifact_receipt(source, "confirmation_raw", "formal_evaluation", verified=formal_binding_ok)
    ]
    if freeze_receipt is not None:
        artifact_receipts.append(
            _artifact_receipt(
                Path(freeze_receipt),
                "freeze_receipt",
                "freeze",
                verified=freeze is not None,
            )
        )
    if artifact_root is not None:
        paths = data_paths(artifact_root)
        artifact_receipts.extend(
            [
                _artifact_receipt(
                    paths["audits"] / "confirmation_execution_receipt.json",
                    "confirmation_execution_receipt",
                    "formal_evaluation",
                    verified=execution is not None,
                ),
                _artifact_receipt(
                    paths["audits"] / "dataset_confirmation.json",
                    "confirmation_dataset_receipt",
                    "prepare",
                    verified=execution is not None,
                ),
                _artifact_receipt(
                    paths["audits"] / "latent_cache_confirmation.json",
                    "confirmation_latent_receipt",
                    "cache_latents",
                    verified=execution is not None,
                ),
            ]
        )
    expected_roots = int(config["population"]["root_counts"]["confirmation"])
    observed_roots = len({str(row.get("root_id")) for row in rows if row.get("root_id")})
    base_capsule: dict[str, Any] = {
        "schema": "switchdoor-stage4-result-capsule-v1",
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "evidence_scope": {
            "raw_artifacts_remain_server_internal": True,
            "server_internal_formal_evaluation_completed": bool(
                not fixture_mode and execution is not None
            ),
            "registered_scorer_binding_checks_completed": not reasons,
            "receiving_side_independent_raw_replay": False,
            "fixture_mode": fixture_mode,
        },
        "identity": {
            "freeze": freeze_identity,
            "confirmation_execution_receipt_sha256": (
                None
                if artifact_root is None or execution is None
                else file_sha256(
                    data_paths(artifact_root)["audits"]
                    / "confirmation_execution_receipt.json"
                )
            ),
            "frozen_vjepa_checkpoint_sha256": config["encoder"]["checkpoint_sha256"],
        },
        "execution": {
            "fixed_denominator": {"expected": expected, "observed": observed},
            "independent_confirmation_roots": {
                "expected": expected_roots,
                "observed": observed_roots,
            },
            "confirmation_transition_rows": {
                "expected": int(config["fixed_denominator"]["transition_rows"]["confirmation"]),
                "observed": (
                    None
                    if execution is None
                    else int(execution["confirmation_transition_rows"])
                ),
            },
            "base_decision_cells": {
                "expected": expected_roots * 8,
                "observed": len(decision_gold),
            },
            "learned_decision_cells": {
                "expected": int(config["fixed_denominator"]["learned_confirmation_decision_cells"]),
                "observed": observed["decision"],
            },
            "jobs": {
                "predictor": {
                    "expected": int(config["training"]["predictor_jobs"]),
                    "observed": (
                        None
                        if freeze is None
                        else sum(
                            row["logical_id"].endswith(tuple(LEARNED_ARMS))
                            for row in freeze["checkpoint_registry"]
                        )
                    ),
                },
                "value": {
                    "expected": int(config["training"]["shared_value_jobs"]),
                    "observed": (
                        None
                        if freeze is None
                        else sum(
                            row["logical_id"].endswith("/value")
                            for row in freeze["checkpoint_registry"]
                        )
                    ),
                },
            },
            "model_output_failures": model_failures,
        },
        "validity": {
            "execution_contract_valid": not reasons,
            "scientific_protocol_deviations": {
                "count": len(recorded_deviations),
                "description_sha256": [
                    hashlib.sha256(item.encode("utf-8")).hexdigest()
                    for item in recorded_deviations
                ],
            },
            "invalid_reasons": reasons,
        },
        "artifact_receipts": artifact_receipts,
        "claim_boundary": config["claim_boundary"],
    }
    if reasons:
        base_capsule["execution_contract_valid"] = False
        base_capsule["result_state"] = "INVALID_EXECUTION_CONTRACT"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(canonical_json_bytes(base_capsule) + b"\n")
        return base_capsule

    decisions = [row for row in rows if row["record_type"] == "decision"]
    pair_rows = [row for row in rows if row["record_type"] == "rule_pair"]
    state_rows = [row for row in rows if row["record_type"] == "state_pair"]
    one_nn_rows = [row for row in rows if row["record_type"] == "reference_decision"]
    action_accuracy, action_joint = _root_seed_action(decisions)
    full = _average_seed_by_root(action_accuracy, "oracle_rule_jepa")
    blind = _average_seed_by_root(action_accuracy, "rule_blind_jepa")
    full_joint = _average_seed_by_root(action_joint, "oracle_rule_jepa")
    blind_joint = _average_seed_by_root(action_joint, "rule_blind_jepa")
    bootstrap = config["evaluation"]["bootstrap"]
    primary = paired_root_bootstrap(
        _root_contrast(full, blind),
        draws=int(bootstrap["draws"]),
        seed=int(bootstrap["seed"]),
        confidence_level=float(bootstrap["confidence_level"]),
    )
    ceiling = _reference_accuracy(
        decisions, "real_next_ceiling_action_index", arm_id="oracle_rule_jepa"
    )
    copy_current = _reference_accuracy(
        decisions, "copy_current_action_index", arm_id="oracle_rule_jepa"
    )
    one_nn = _one_nn_accuracy(one_nn_rows)
    rule_support = _rule_support(pair_rows, bootstrap)
    state_support = _state_support(state_rows)
    absolute = _absolute_support(pair_rows, one_nn_rows, bootstrap)
    action_assignment = {
        arm: float(
            np.mean(
                [
                    bool(row["valid"])
                    and bool(row.get("five_action_successor_class_assignment"))
                    for row in decisions
                    if row["arm_id"] == arm
                ]
            )
        )
        for arm in LEARNED_ARMS
    }
    thresholds = config["evaluation"]["integration_promotion_rules_not_validity_gates"]
    ceiling_mean = float(np.mean(list(ceiling.values())))
    full_mean = float(np.mean(list(full.values())))
    oracle_fraction = None if ceiling_mean <= 0 else full_mean / ceiling_mean
    info_ratio = rule_support["informative_over_neutral_contrast_ratio"]["oracle_rule_jepa"]
    promotion = {
        "primary_delta_ci95_lower": _promotion_decision(
            primary["ci95_lower"], ">", float(thresholds["primary_delta_ci95_lower_gt"])
        ),
        "oracle_rule_fraction_of_real_next_ceiling": _promotion_decision(
            oracle_fraction,
            ">=",
            float(thresholds["oracle_rule_fraction_of_real_next_ceiling_gte"]),
        ),
        "real_next_ceiling_mean_action_accuracy": _promotion_decision(
            ceiling_mean,
            ">=",
            float(thresholds["real_next_ceiling_mean_action_accuracy_gte"]),
        ),
        "decoder_free_rule_assignment_delta_ci95_lower": _promotion_decision(
            rule_support["assignment_delta"]["ci95_lower"],
            ">",
            float(thresholds["decoder_free_rule_assignment_delta_ci95_lower_gt"]),
        ),
        "absolute_successor_nrmse_improvement_vs_rule_blind_ci95_lower": (
            _promotion_decision(
                None
                if absolute["improvement_vs_rule_blind"] is None
                else absolute["improvement_vs_rule_blind"]["ci95_lower"],
                ">",
                float(
                    thresholds[
                        "absolute_successor_nrmse_improvement_vs_rule_blind_ci95_lower_gt"
                    ]
                ),
            )
        ),
        "absolute_successor_nrmse_improvement_vs_copy_current_ci95_lower": (
            _promotion_decision(
                None
                if absolute["improvement_vs_copy_current"] is None
                else absolute["improvement_vs_copy_current"]["ci95_lower"],
                ">",
                float(
                    thresholds[
                        "absolute_successor_nrmse_improvement_vs_copy_current_ci95_lower_gt"
                    ]
                ),
            )
        ),
        "informative_rule_contrast_over_neutral_false_contrast": _promotion_decision(
            info_ratio,
            ">",
            float(thresholds["informative_rule_contrast_over_neutral_false_contrast_gt"]),
        ),
        "oracle_rule_state_donor_assignment": _promotion_decision(
            state_support["oracle_rule_jepa"],
            ">",
            float(thresholds["oracle_rule_state_donor_assignment_gt"]),
        ),
        "oracle_rule_five_action_successor_assignment": _promotion_decision(
            action_assignment["oracle_rule_jepa"],
            ">",
            float(thresholds["oracle_rule_five_action_successor_assignment_rate_gt"]),
        ),
    }
    promotion_all = all(item["passed"] for item in promotion.values())
    predictor_promotion_keys = (
        "decoder_free_rule_assignment_delta_ci95_lower",
        "absolute_successor_nrmse_improvement_vs_rule_blind_ci95_lower",
        "absolute_successor_nrmse_improvement_vs_copy_current_ci95_lower",
        "informative_rule_contrast_over_neutral_false_contrast",
        "oracle_rule_state_donor_assignment",
        "oracle_rule_five_action_successor_assignment",
    )
    predictor_positive = all(promotion[key]["passed"] for key in predictor_promotion_keys)
    latent_core_positive = bool(
        promotion["decoder_free_rule_assignment_delta_ci95_lower"]["passed"]
    )
    action_positive = bool(promotion["primary_delta_ci95_lower"]["passed"])
    if not promotion["real_next_ceiling_mean_action_accuracy"]["passed"]:
        state = "INDETERMINATE_READOUT_BOTTLENECK"
    elif action_positive and not latent_core_positive:
        state = "ACTION_POSITIVE_LATENT_NEGATIVE_SHORTCUT"
    elif predictor_positive and not action_positive:
        state = "LATENT_POSITIVE_ACTION_NEGATIVE_BRIDGE_BOTTLENECK"
    elif action_positive and predictor_positive and promotion_all:
        state = "QUALIFIED_ORACLE_RULE_JEPA_BRIDGE"
    elif action_positive and latent_core_positive:
        state = "CORE_POSITIVE_PROMOTION_SUPPORT_INCOMPLETE"
    else:
        state = "VALID_NEGATIVE_FULL_APPROX_BLIND"

    base_capsule |= {
        "execution_contract_valid": True,
        "result_state": state,
        "primary": {
            "metric": config["evaluation"]["primary_metric"],
            "contrast": config["evaluation"]["primary_contrast"],
            "oracle_rule_mean_accuracy": full_mean,
            "rule_blind_mean_accuracy": float(np.mean(list(blind.values()))),
            "paired_root_bootstrap": primary,
            "bootstrap_contract": bootstrap,
        },
        "mandatory_support": {
            "decoder_free_bidirectional_rule_twin_assignment": rule_support,
            "strict_eight_cell_joint_first_action": {
                "oracle_rule_mean": float(np.mean(list(full_joint.values()))),
                "rule_blind_mean": float(np.mean(list(blind_joint.values()))),
                "promotion_threshold_registered": False,
            },
            "absolute_successor_prediction": absolute,
            "informative_to_neutral_rule_contrast_selectivity": (
                rule_support["informative_over_neutral_contrast_ratio"]
            ),
            "five_action_successor_class_assignment_rate": action_assignment,
            "open_closed_state_donor_assignment_rate": state_support,
            "real_next_latent_value_ceiling_mean_accuracy": ceiling_mean,
        },
        "references": {
            "copy_current_mean_action_accuracy": float(np.mean(list(copy_current.values()))),
            "mean_pooled_input_matched_1nn_mean_action_accuracy": float(
                np.mean(list(one_nn.values()))
            ),
            "real_next_latent_value_ceiling_mean_action_accuracy": ceiling_mean,
            "exact_robust_potential_matches_all_registered_cells": True,
            "references_are_untrained": True,
        },
        "promotion": {
            "rules": promotion,
            "all_registered_rules_pass": promotion_all,
            "rules_are_not_validity_gates": True,
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(base_capsule) + b"\n")
    return base_capsule


__all__ = ["paired_root_bootstrap", "score_results"]
