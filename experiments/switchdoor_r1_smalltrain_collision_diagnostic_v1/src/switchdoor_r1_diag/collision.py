"""Exact public-input collision audit and descriptive near-neighbour readout."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from switchdoor_r1.rule_api import encode_rule

INTERACT_ACTION = 4
R1_LATENT_SHAPE = (49, 768)
R1_HISTORY_CONTEXT_SHAPE = (128,)
R1_LINEAGE_SEEDS = (2026073101, 2026073102, 2026073103)


class CollisionContractError(ValueError):
    """The registered real-tensor collision audit contract was violated."""


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise CollisionContractError(f"{label} must be a lowercase SHA-256")
    return value


def _as_exact_array(
    value: Any,
    *,
    dtype: np.dtype[Any],
    shape: tuple[int, ...],
    label: str,
) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != dtype or tuple(array.shape) != shape:
        raise CollisionContractError(
            f"{label} must have dtype {dtype.name} and shape {shape}, "
            f"got {array.dtype} {tuple(array.shape)}"
        )
    if not bool(np.isfinite(array).all()):
        raise CollisionContractError(f"{label} is non-finite")
    return np.ascontiguousarray(array)


def _tensor_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _normalized_delta(
    current: np.ndarray,
    target: np.ndarray,
    *,
    residual_scale: float,
) -> np.ndarray:
    if not math.isfinite(residual_scale) or residual_scale <= 0.0:
        raise CollisionContractError("Predictor residual_scale must be finite and positive")
    current32 = current.astype(np.float32, copy=False)
    target32 = target.astype(np.float32, copy=False)
    result = np.subtract(target32, current32, dtype=np.float32)
    result = np.divide(result, np.float32(residual_scale), dtype=np.float32)
    if not bool(np.isfinite(result).all()):
        raise CollisionContractError("target normalized delta is non-finite")
    return np.ascontiguousarray(result, dtype=np.float32)


def _effective_rule_code(action: int, rule_id: str) -> tuple[str, str | None]:
    """Canonicalize the branch that the frozen Predictor actually receives.

    MOVE rows bypass the Adapter exactly, so their supplied semantic code is
    irrelevant to the forward function and is collapsed to ``BYPASS``.
    INTERACT rows retain the actual canonical float32 two-hot tensor.
    """

    if action != INTERACT_ACTION:
        return "BYPASS", None
    try:
        code = np.asarray(encode_rule(rule_id), dtype=np.float32)
    except Exception as exc:  # R1's parser owns the detailed rule error.
        raise CollisionContractError(f"invalid canonical rule_id: {rule_id!r}") from exc
    if tuple(code.shape) != (4,) or not bool(np.isfinite(code).all()):
        raise CollisionContractError("canonical INTERACT rule code is not finite [4]")
    return "INTERACT", _tensor_sha256(code)


def _action_sha256(action: int) -> str:
    if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action <= 4:
        raise CollisionContractError("action_index is outside the five-action vocabulary")
    return _tensor_sha256(np.asarray([action], dtype=np.int64))


def _valid_rule_sha256(valid_rule: bool) -> str:
    if not isinstance(valid_rule, bool):
        raise CollisionContractError("valid_rule must be boolean")
    return _tensor_sha256(np.asarray([valid_rule], dtype=np.bool_))


def _row_identity(row: Mapping[str, Any], lineage_seed: int) -> dict[str, Any]:
    required = ("row_id", "root_id", "context_id", "rule_id")
    if any(not isinstance(row.get(field), str) or not row[field] for field in required):
        raise CollisionContractError("symbolic row lacks a diagnostic identity field")
    effect = row.get("true_effect")
    if not isinstance(effect, Mapping):
        raise CollisionContractError("symbolic row lacks its registered true_effect")
    return {
        "lineage_seed": int(lineage_seed),
        "row_id": str(row["row_id"]),
        "root_id": str(row["root_id"]),
        "context_id": str(row["context_id"]),
        "rule_id": str(row["rule_id"]),
        "action_index": int(row["action_index"]),
        "true_effect": dict(effect),
        "true_effect_sha256": _canonical_sha256(dict(effect)),
    }


@dataclass(slots=True)
class _ExactGroup:
    count: int
    first_target_sha256: str
    first_target_latent_sha256: str
    first_identity: dict[str, Any]
    descriptor: dict[str, Any] | None = None
    same_target_second_identity: dict[str, Any] | None = None
    target_counts: dict[str, int] | None = None
    target_examples: dict[str, dict[str, Any]] | None = None
    members: list[dict[str, Any]] | None = None
    target_arrays: dict[str, np.ndarray] | None = None

    def add(
        self,
        *,
        target_sha256: str,
        target_latent_sha256: str,
        identity: dict[str, Any],
        descriptor: dict[str, Any],
    ) -> None:
        self.count += 1
        if self.descriptor is None:
            self.descriptor = dict(descriptor)
            self.members = [
                {
                    **dict(self.first_identity),
                    "target_normalized_delta_sha256": self.first_target_sha256,
                    "target_latent_tensor_sha256": self.first_target_latent_sha256,
                }
            ]
        assert self.members is not None
        self.members.append(
            {
                **dict(identity),
                "target_normalized_delta_sha256": target_sha256,
                "target_latent_tensor_sha256": target_latent_sha256,
            }
        )
        if self.target_counts is None and target_sha256 == self.first_target_sha256:
            if self.same_target_second_identity is None:
                self.same_target_second_identity = dict(identity)
            return
        if self.target_counts is None:
            self.target_counts = {
                self.first_target_sha256: self.count - 1,
                target_sha256: 1,
            }
            self.target_examples = {
                self.first_target_sha256: dict(self.first_identity),
                target_sha256: dict(identity),
            }
            return
        self.target_counts[target_sha256] = self.target_counts.get(target_sha256, 0) + 1
        assert self.target_examples is not None
        self.target_examples.setdefault(target_sha256, dict(identity))

    @property
    def contradictory(self) -> bool:
        return self.target_counts is not None and len(self.target_counts) > 1

    def retain_target_array(self, target_sha256: str, value: np.ndarray) -> None:
        if not self.contradictory:
            raise CollisionContractError("target arrays are retained only for contradictions")
        if self.target_arrays is None:
            self.target_arrays = {}
        existing = self.target_arrays.get(target_sha256)
        if existing is None:
            self.target_arrays[target_sha256] = np.ascontiguousarray(value).copy()
        elif not np.array_equal(existing, value):
            raise CollisionContractError("one normalized-delta identity has unequal tensors")

    def target_separation(self) -> dict[str, Any] | None:
        if not self.contradictory:
            return None
        if self.target_counts is None or self.target_arrays is None:
            raise CollisionContractError("contradictory group lacks target tensor variants")
        if set(self.target_arrays) != set(self.target_counts):
            raise CollisionContractError("contradictory target tensor variants are incomplete")
        rows: list[dict[str, Any]] = []
        identities = sorted(self.target_arrays)
        for left_index, left_sha256 in enumerate(identities):
            for right_sha256 in identities[left_index + 1 :]:
                left = self.target_arrays[left_sha256]
                right = self.target_arrays[right_sha256]
                mse = float(
                    np.mean(
                        np.square(left - right, dtype=np.float32),
                        dtype=np.float64,
                    )
                )
                if not math.isfinite(mse) or mse <= 0.0:
                    raise CollisionContractError(
                        "distinct normalized-delta identities lack positive separation"
                    )
                rows.append(
                    {
                        "left_target_sha256": left_sha256,
                        "right_target_sha256": right_sha256,
                        "raw_float32_mse": mse,
                    }
                )
        return {
            "pairwise": rows,
            "minimum_raw_float32_mse": min(row["raw_float32_mse"] for row in rows),
            "maximum_raw_float32_mse": max(row["raw_float32_mse"] for row in rows),
        }


class _ExactAccumulator:
    def __init__(self) -> None:
        self.groups: dict[str, _ExactGroup] = {}
        self.observations = 0

    def add(
        self,
        *,
        descriptor: dict[str, Any],
        target_sha256: str,
        target_latent_sha256: str,
        identity: dict[str, Any],
    ) -> None:
        input_sha256 = _canonical_sha256(descriptor)
        group = self.groups.get(input_sha256)
        self.observations += 1
        if group is None:
            self.groups[input_sha256] = _ExactGroup(
                count=1,
                first_target_sha256=target_sha256,
                first_target_latent_sha256=target_latent_sha256,
                first_identity=dict(identity),
            )
            return
        group.add(
            target_sha256=target_sha256,
            target_latent_sha256=target_latent_sha256,
            identity=identity,
            descriptor=descriptor,
        )

    @property
    def contradictory_input_sha256s(self) -> frozenset[str]:
        return frozenset(key for key, group in self.groups.items() if group.contradictory)

    def retain_contradictory_target(
        self,
        *,
        public_input_sha256: str,
        target_sha256: str,
        target: np.ndarray,
    ) -> None:
        group = self.groups.get(public_input_sha256)
        if group is None or not group.contradictory:
            raise CollisionContractError("second-pass target does not belong to a contradiction")
        group.retain_target_array(target_sha256, target)

    def report(self, *, max_examples: int) -> dict[str, Any]:
        if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples < 0:
            raise CollisionContractError("max_examples must be a non-negative integer")
        complete_groups: list[dict[str, Any]] = []
        repeat_groups = 0
        repeat_excess_rows = 0
        contradictory_groups = 0
        contradictory_rows = 0
        contradictory_target_variants = 0
        for input_sha256, group in sorted(self.groups.items()):
            if group.count <= 1:
                continue
            descriptor = group.descriptor
            if descriptor is None:
                raise CollisionContractError("duplicate public input lost its descriptor")
            if group.contradictory:
                assert group.target_counts is not None
                assert group.target_examples is not None
                contradictory_groups += 1
                contradictory_rows += group.count
                contradictory_target_variants += len(group.target_counts)
                group_type = "contradictory_collision"
            else:
                repeat_groups += 1
                repeat_excess_rows += group.count - 1
                group_type = "same_target_repeat"
            if group.members is None or len(group.members) != group.count:
                raise CollisionContractError("duplicate public-input member list is incomplete")
            effect_identities = {str(row["true_effect_sha256"]) for row in group.members}
            complete_groups.append(
                {
                    "group_type": group_type,
                    "public_input_sha256": input_sha256,
                    "public_input": descriptor,
                    "occurrences": group.count,
                    "target_counts": (
                        dict(sorted(group.target_counts.items()))
                        if group.target_counts is not None
                        else {group.first_target_sha256: group.count}
                    ),
                    "observable_true_effect_disagreement": len(effect_identities) > 1,
                    "observable_true_effect_variant_count": len(effect_identities),
                    "target_normalized_delta_separation": group.target_separation(),
                    "members": group.members,
                }
            )
        repeats = [row for row in complete_groups if row["group_type"] == "same_target_repeat"][
            :max_examples
        ]
        contradictory = [
            row for row in complete_groups if row["group_type"] == "contradictory_collision"
        ][:max_examples]
        return {
            "observations": self.observations,
            "unique_public_inputs": len(self.groups),
            "same_target_repeat_groups": repeat_groups,
            "same_target_repeat_excess_rows": repeat_excess_rows,
            "contradictory_collision_groups": contradictory_groups,
            "contradictory_collision_rows": contradictory_rows,
            "contradictory_target_variants": contradictory_target_variants,
            "same_target_repeat_examples": repeats,
            "contradictory_collision_examples": contradictory,
            "complete_duplicate_groups": complete_groups,
            "hard_gate": {
                "name": "public_input_is_a_function_of_target_normalized_delta",
                "pass": contradictory_groups == 0,
                "criterion": "contradictory_collision_groups == 0",
                "same_target_repeats_are_failures": False,
            },
        }


def _store_root_ids(store: Any) -> tuple[str, ...]:
    rows_by_root = getattr(store, "rows_by_root", None)
    if not isinstance(rows_by_root, Mapping) or not rows_by_root:
        raise CollisionContractError("FeatureStore lacks its complete rows_by_root registry")
    values = tuple(sorted(str(value) for value in rows_by_root))
    if len(values) != len(set(values)):
        raise CollisionContractError("FeatureStore root IDs are duplicated")
    return values


def _validate_lineages(
    store: Any,
    *,
    expected_lineage_seeds: Sequence[int],
) -> tuple[int, ...]:
    expected = tuple(int(value) for value in expected_lineage_seeds)
    if not expected or len(expected) != len(set(expected)):
        raise CollisionContractError("lineage registry must be unique and nonempty")
    records = getattr(store, "records", None)
    if not isinstance(records, Mapping) or not records:
        raise CollisionContractError("FeatureStore lacks its feature-record registry")
    observed = {int(key[1]) for key in records if isinstance(key, tuple) and len(key) == 2}
    if observed != set(expected):
        raise CollisionContractError("FeatureStore lineage grid differs from the audit registry")
    return expected


def _load_h_null_by_lineage(
    store: Any,
    *,
    lineage_seeds: Sequence[int],
    history_context_shape: tuple[int, ...],
) -> dict[int, tuple[np.ndarray, str]]:
    root = Path(getattr(store, "root", "")).resolve()
    records = store.records
    identities: dict[int, set[tuple[str, str]]] = defaultdict(set)
    for key, record in records.items():
        if not isinstance(key, tuple) or len(key) != 2 or not isinstance(record, Mapping):
            raise CollisionContractError("FeatureStore feature-record key/value is invalid")
        lineage = int(key[1])
        if lineage not in lineage_seeds:
            continue
        path = record.get("formal_history_context_path")
        digest = record.get("formal_history_context_sha256")
        if not isinstance(path, str) or not path:
            raise CollisionContractError("feature record lacks formal h_null path")
        identities[lineage].add((path, _require_sha256(digest, label="formal h_null")))
    result: dict[int, tuple[np.ndarray, str]] = {}
    for lineage in lineage_seeds:
        if len(identities.get(lineage, set())) != 1:
            raise CollisionContractError(f"lineage {lineage} does not bind exactly one h_null")
        relative, expected_sha256 = next(iter(identities[lineage]))
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise CollisionContractError("formal h_null path escaped the R1 workspace") from exc
        if not path.is_file() or _sha256_file(path) != expected_sha256:
            raise CollisionContractError("formal h_null artifact identity differs")
        array = _as_exact_array(
            np.load(path, allow_pickle=False),
            dtype=np.dtype(np.float32),
            shape=history_context_shape,
            label=f"lineage {lineage} h_null",
        )
        result[lineage] = (array, _tensor_sha256(array))
    return result


def _validate_residual_scales(
    residual_scale_by_lineage: Mapping[int, float],
    *,
    lineages: Sequence[int],
) -> dict[int, float]:
    normalized = {int(seed): float(value) for seed, value in residual_scale_by_lineage.items()}
    if set(normalized) != set(lineages):
        raise CollisionContractError("residual-scale registry differs from the lineage grid")
    if any(not math.isfinite(value) or value <= 0.0 for value in normalized.values()):
        raise CollisionContractError("residual scales must be finite and positive")
    return normalized


def _predictor_state_by_lineage(
    receipt: Mapping[str, Any],
    *,
    lineages: Sequence[int],
) -> dict[int, str]:
    sources = receipt.get("source_identities")
    if not isinstance(sources, Mapping):
        raise CollisionContractError("train FeatureStore lacks frozen source identities")
    predictors = sources.get("predictors")
    if not isinstance(predictors, Mapping) or set(predictors) != {str(value) for value in lineages}:
        raise CollisionContractError("train FeatureStore Predictor identity grid differs")
    result: dict[int, str] = {}
    for lineage in lineages:
        identity = predictors.get(str(lineage))
        if not isinstance(identity, Mapping) or identity.get("seed") != lineage:
            raise CollisionContractError("train FeatureStore Predictor lineage identity differs")
        result[lineage] = _require_sha256(
            identity.get("state_sha256"),
            label=f"lineage {lineage} Predictor state",
        )
    return result


def _public_input_descriptor(
    *,
    lineage_seed: int,
    predictor_state_sha256: str,
    h_null_sha256: str,
    current_sha256: str,
    action: int,
    branch: str,
    code_sha256: str | None,
) -> dict[str, Any]:
    return {
        "lineage_seed": lineage_seed,
        "predictor_state_sha256": predictor_state_sha256,
        "h_null_tensor_sha256": h_null_sha256,
        "current_latent_tensor_sha256": current_sha256,
        "action_tensor_sha256": _action_sha256(action),
        "valid_rule_tensor_sha256": _valid_rule_sha256(True),
        "effective_rule_branch": branch,
        "rule_code_tensor_sha256": code_sha256,
    }


def _validate_materialized_batch(
    materialized: Mapping[str, Any],
    *,
    expected_root_ids: Sequence[str],
    rows_per_root: int,
    latent_shape: tuple[int, ...],
) -> tuple[list[Mapping[str, Any]], np.ndarray, np.ndarray]:
    rows = materialized.get("rows")
    if not isinstance(rows, list) or len(rows) != len(expected_root_ids) * rows_per_root:
        raise CollisionContractError("materialized collision batch changed its row denominator")
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        if not isinstance(row, Mapping):
            raise CollisionContractError("materialized symbolic row is not an object")
        counts[str(row.get("root_id"))] += 1
    if set(counts) != set(expected_root_ids) or set(counts.values()) != {rows_per_root}:
        raise CollisionContractError("materialized collision batch lacks complete roots")
    expected_shape = (len(rows), *latent_shape)
    current = _as_exact_array(
        materialized.get("current_latent"),
        dtype=np.dtype(np.float16),
        shape=expected_shape,
        label="materialized current_latent",
    )
    target = _as_exact_array(
        materialized.get("target_latent"),
        dtype=np.dtype(np.float16),
        shape=expected_shape,
        label="materialized target_latent",
    )
    return rows, current, target


def audit_exact_public_input_collisions(
    store: Any,
    *,
    residual_scale_by_lineage: Mapping[int, float],
    root_ids: Sequence[str] | None = None,
    expected_root_count: int = 4096,
    expected_lineage_seeds: Sequence[int] = R1_LINEAGE_SEEDS,
    rows_per_root: int = 32,
    latent_shape: tuple[int, ...] = R1_LATENT_SHAPE,
    history_context_shape: tuple[int, ...] = R1_HISTORY_CONTEXT_SHAPE,
    chunk_roots: int = 8,
    max_examples: int = 16,
) -> dict[str, Any]:
    """Audit exact contradictions over the complete actual R1 train tensors.

    This function intentionally refuses a subset by requiring ``root_ids`` to
    equal the FeatureStore's complete train-root registry. It loads the cached
    float16 current/target tensors, reconstructs the float32 normalized-delta
    target used by training, and loads the persisted float32 h_null for every
    lineage. Same-input/same-target repeats are reported separately and never
    fail the hard gate.
    """

    if isinstance(expected_root_count, bool) or not isinstance(expected_root_count, int):
        raise CollisionContractError("expected_root_count must be an integer")
    if expected_root_count <= 0 or rows_per_root <= 0:
        raise CollisionContractError("root and row denominators must be positive")
    if isinstance(chunk_roots, bool) or not isinstance(chunk_roots, int) or chunk_roots <= 0:
        raise CollisionContractError("chunk_roots must be a positive integer")
    receipt = getattr(store, "receipt", None)
    if not isinstance(receipt, Mapping) or receipt.get("split") != "train":
        raise CollisionContractError("collision audit requires the R1 train FeatureStore")
    if receipt.get("roots") != expected_root_count:
        raise CollisionContractError("R1 train FeatureStore root denominator differs")
    complete = _store_root_ids(store)
    selected = complete if root_ids is None else tuple(sorted(str(value) for value in root_ids))
    if (
        len(complete) != expected_root_count
        or len(selected) != expected_root_count
        or len(set(selected)) != expected_root_count
        or selected != complete
    ):
        raise CollisionContractError("exact collision audit must cover all R1 train roots")
    lineages = _validate_lineages(store, expected_lineage_seeds=expected_lineage_seeds)
    scales = _validate_residual_scales(residual_scale_by_lineage, lineages=lineages)
    predictor_states = _predictor_state_by_lineage(receipt, lineages=lineages)
    h_null = _load_h_null_by_lineage(
        store,
        lineage_seeds=lineages,
        history_context_shape=history_context_shape,
    )

    accumulator = _ExactAccumulator()
    tensor_lineage = lineages[0]
    for start in range(0, len(complete), chunk_roots):
        chunk = complete[start : start + chunk_roots]
        materialized = store.evaluation_batch(
            chunk,
            lineage_seed=tensor_lineage,
            include_actual_history=False,
        )
        rows, current, target = _validate_materialized_batch(
            materialized,
            expected_root_ids=chunk,
            rows_per_root=rows_per_root,
            latent_shape=latent_shape,
        )
        delta_by_scale: dict[float, np.ndarray] = {}
        for scale in set(scales.values()):
            delta_by_scale[scale] = _normalized_delta(current, target, residual_scale=scale)
        for index, row in enumerate(rows):
            action = row.get("action_index")
            if isinstance(action, bool) or not isinstance(action, int):
                raise CollisionContractError("symbolic action_index must be an integer")
            rule_id = row.get("rule_id")
            if not isinstance(rule_id, str):
                raise CollisionContractError("symbolic rule_id must be a string")
            branch, code_sha256 = _effective_rule_code(action, rule_id)
            current_sha256 = _tensor_sha256(current[index])
            for lineage in lineages:
                descriptor = _public_input_descriptor(
                    lineage_seed=lineage,
                    predictor_state_sha256=predictor_states[lineage],
                    h_null_sha256=h_null[lineage][1],
                    current_sha256=current_sha256,
                    action=action,
                    branch=branch,
                    code_sha256=code_sha256,
                )
                target_sha256 = _tensor_sha256(delta_by_scale[scales[lineage]][index])
                accumulator.add(
                    descriptor=descriptor,
                    target_sha256=target_sha256,
                    target_latent_sha256=_tensor_sha256(target[index]),
                    identity=_row_identity(row, lineage),
                )

    # Contradictions should be rare. Only when one is observed do a second
    # actual-tensor pass to retain every distinct target variant and report its
    # numeric separation without storing all 4096-root target tensors in RAM.
    contradictory_keys = accumulator.contradictory_input_sha256s
    if contradictory_keys:
        for start in range(0, len(complete), chunk_roots):
            chunk = complete[start : start + chunk_roots]
            materialized = store.evaluation_batch(
                chunk,
                lineage_seed=tensor_lineage,
                include_actual_history=False,
            )
            rows, current, target = _validate_materialized_batch(
                materialized,
                expected_root_ids=chunk,
                rows_per_root=rows_per_root,
                latent_shape=latent_shape,
            )
            delta_by_scale = {
                scale: _normalized_delta(current, target, residual_scale=scale)
                for scale in set(scales.values())
            }
            for index, row in enumerate(rows):
                action = row.get("action_index")
                rule_id = row.get("rule_id")
                if (
                    isinstance(action, bool)
                    or not isinstance(action, int)
                    or not isinstance(rule_id, str)
                ):
                    raise CollisionContractError("symbolic action/rule identity changed")
                branch, code_sha256 = _effective_rule_code(action, rule_id)
                current_sha256 = _tensor_sha256(current[index])
                for lineage in lineages:
                    descriptor = _public_input_descriptor(
                        lineage_seed=lineage,
                        predictor_state_sha256=predictor_states[lineage],
                        h_null_sha256=h_null[lineage][1],
                        current_sha256=current_sha256,
                        action=action,
                        branch=branch,
                        code_sha256=code_sha256,
                    )
                    public_input_sha256 = _canonical_sha256(descriptor)
                    if public_input_sha256 not in contradictory_keys:
                        continue
                    delta = delta_by_scale[scales[lineage]][index]
                    accumulator.retain_contradictory_target(
                        public_input_sha256=public_input_sha256,
                        target_sha256=_tensor_sha256(delta),
                        target=delta,
                    )

    report = accumulator.report(max_examples=max_examples)
    expected_observations = expected_root_count * rows_per_root * len(lineages)
    if report["observations"] != expected_observations:
        raise CollisionContractError("exact collision audit observation denominator differs")
    return {
        "schema_version": 1,
        "audit": "complete_train_real_tensor_exact_public_input_collision",
        "source_split": "train",
        "root_count": expected_root_count,
        "rows_per_root": rows_per_root,
        "lineage_seeds": list(lineages),
        "target": "float32 target_normalized_delta",
        "move_rule_code_canonicalization": "BYPASS",
        "interact_rule_code": "actual canonical float32 two-hot tensor",
        "public_input_fields": [
            "lineage_seed",
            "predictor_state_sha256",
            "h_null",
            "current_latent",
            "action",
            "valid_rule",
            "effective_rule_code_or_BYPASS",
        ],
        "source_train_feature_receipt_sha256": receipt.get("receipt_sha256"),
        **report,
    }


def write_exact_collision_groups_jsonl(
    path: str | Path,
    report: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Persist every duplicate/contradictory group with all raw member rows.

    The convenience examples in the summary may be bounded, but this artifact
    is deliberately complete and is the evidence used for any exact-collision
    interpretation.
    """

    if report.get("audit") != "complete_train_real_tensor_exact_public_input_collision":
        raise CollisionContractError("exact-collision writer received another report type")
    groups = report.get("complete_duplicate_groups")
    if not isinstance(groups, list):
        raise CollisionContractError("exact-collision report lacks complete duplicate groups")
    expected_groups = int(report.get("same_target_repeat_groups", -1)) + int(
        report.get("contradictory_collision_groups", -1)
    )
    if len(groups) != expected_groups:
        raise CollisionContractError("exact-collision complete group denominator differs")
    contradictory = 0
    member_rows = 0
    for group in groups:
        if not isinstance(group, Mapping):
            raise CollisionContractError("exact-collision group is not an object")
        members = group.get("members")
        occurrences = group.get("occurrences")
        if (
            not isinstance(members, list)
            or isinstance(occurrences, bool)
            or not isinstance(occurrences, int)
            or len(members) != occurrences
            or occurrences < 2
        ):
            raise CollisionContractError("exact-collision group members are truncated")
        group_type = group.get("group_type")
        if group_type == "contradictory_collision":
            contradictory += 1
        elif group_type != "same_target_repeat":
            raise CollisionContractError("exact-collision group type is invalid")
        member_rows += occurrences
    if contradictory != report.get("contradictory_collision_groups"):
        raise CollisionContractError("contradictory group denominator differs before write")

    target = Path(path).expanduser().resolve()
    if target.exists() and not overwrite:
        raise CollisionContractError(f"exact-collision artifact already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    if temporary.exists():
        raise CollisionContractError(f"exact-collision temporary artifact exists: {temporary}")
    with temporary.open("w", encoding="utf-8") as stream:
        for group in groups:
            stream.write(
                json.dumps(
                    dict(group),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
    temporary.replace(target)
    return {
        "path": str(target),
        "sha256": _sha256_file(target),
        "group_rows": len(groups),
        "raw_member_rows": member_rows,
        "contradictory_group_rows": contradictory,
        "complete": True,
    }


def validate_exact_collision_groups_artifact(
    report: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify every persisted duplicate group against the exact-audit summary."""

    artifact = report.get("complete_groups_artifact")
    if not isinstance(artifact, Mapping) or artifact.get("complete") is not True:
        raise CollisionContractError("exact-collision complete-groups receipt is invalid")
    path_value = artifact.get("path")
    digest = artifact.get("sha256")
    if (
        not isinstance(path_value, str)
        or not path_value
        or not isinstance(digest, str)
        or len(digest) != 64
    ):
        raise CollisionContractError("exact-collision complete-groups identity is invalid")
    path = Path(path_value).expanduser().resolve()
    if not path.is_file() or _sha256_file(path) != digest:
        raise CollisionContractError("exact-collision complete-groups artifact differs")
    payload = path.read_bytes()
    if payload and not payload.endswith(b"\n"):
        raise CollisionContractError("exact-collision JSONL lacks its final newline")
    try:
        lines = payload.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise CollisionContractError("exact-collision JSONL is not UTF-8") from exc
    groups: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line:
            raise CollisionContractError(f"exact-collision JSONL has a blank row at {line_number}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CollisionContractError(
                f"exact-collision JSONL is invalid at row {line_number}"
            ) from exc
        if not isinstance(row, dict):
            raise CollisionContractError("exact-collision JSONL row is not an object")
        groups.append(row)

    expected_repeat = report.get("same_target_repeat_groups")
    expected_contradictory = report.get("contradictory_collision_groups")
    summary_counts = (
        expected_repeat,
        expected_contradictory,
        report.get("same_target_repeat_excess_rows"),
        report.get("contradictory_collision_rows"),
        report.get("contradictory_target_variants"),
        report.get("observations"),
        report.get("unique_public_inputs"),
    )
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in summary_counts
    ) or int(report["unique_public_inputs"]) > int(report["observations"]):
        raise CollisionContractError("exact-collision summary group counts are invalid")
    expected_groups = int(expected_repeat) + int(expected_contradictory)
    if artifact.get("group_rows") != expected_groups or len(groups) != expected_groups:
        raise CollisionContractError("exact-collision raw group denominator differs")

    contradictory = 0
    contradictory_rows = 0
    contradictory_variants = 0
    repeat_groups = 0
    repeat_excess_rows = 0
    member_rows = 0
    seen_inputs: set[str] = set()
    for group in groups:
        group_type = group.get("group_type")
        public_input = group.get("public_input_sha256")
        occurrences = group.get("occurrences")
        members = group.get("members")
        target_counts = group.get("target_counts")
        descriptor = group.get("public_input")
        if (
            group_type not in {"same_target_repeat", "contradictory_collision"}
            or not isinstance(public_input, str)
            or len(public_input) != 64
            or any(character not in "0123456789abcdef" for character in public_input)
            or public_input in seen_inputs
            or isinstance(occurrences, bool)
            or not isinstance(occurrences, int)
            or occurrences < 2
            or not isinstance(members, list)
            or len(members) != occurrences
            or not isinstance(target_counts, Mapping)
            or not isinstance(descriptor, Mapping)
            or _canonical_sha256(dict(descriptor)) != public_input
        ):
            raise CollisionContractError("exact-collision raw group structure is invalid")
        seen_inputs.add(public_input)
        observed_targets: Counter[str] = Counter()
        for member in members:
            required_member_fields = {
                "lineage_seed",
                "row_id",
                "root_id",
                "context_id",
                "rule_id",
                "action_index",
                "true_effect",
                "true_effect_sha256",
                "target_normalized_delta_sha256",
                "target_latent_tensor_sha256",
            }
            if not isinstance(member, Mapping) or set(member) != required_member_fields:
                raise CollisionContractError("exact-collision raw member is invalid")
            target = member.get("target_normalized_delta_sha256")
            target_latent = member.get("target_latent_tensor_sha256")
            true_effect = member.get("true_effect")
            action = member.get("action_index")
            rule_id = member.get("rule_id")
            if (
                not isinstance(target, str)
                or len(target) != 64
                or any(character not in "0123456789abcdef" for character in target)
                or not isinstance(target_latent, str)
                or len(target_latent) != 64
                or any(character not in "0123456789abcdef" for character in target_latent)
                or not isinstance(true_effect, Mapping)
                or member.get("true_effect_sha256") != _canonical_sha256(dict(true_effect))
                or isinstance(action, bool)
                or not isinstance(action, int)
                or not isinstance(rule_id, str)
                or member.get("lineage_seed") != descriptor.get("lineage_seed")
                or _action_sha256(action) != descriptor.get("action_tensor_sha256")
                or _valid_rule_sha256(True) != descriptor.get("valid_rule_tensor_sha256")
            ):
                raise CollisionContractError("exact-collision raw member target is invalid")
            branch, code_sha256 = _effective_rule_code(action, rule_id)
            if branch != descriptor.get("effective_rule_branch") or code_sha256 != descriptor.get(
                "rule_code_tensor_sha256"
            ):
                raise CollisionContractError("exact-collision raw member/key semantics differ")
            observed_targets[target] += 1
        if any(
            not isinstance(key, str)
            or len(key) != 64
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            for key, value in target_counts.items()
        ) or dict(sorted(observed_targets.items())) != dict(sorted(target_counts.items())):
            raise CollisionContractError("exact-collision raw target counts differ")
        is_contradictory = len(observed_targets) > 1
        if (group_type == "contradictory_collision") is not is_contradictory:
            raise CollisionContractError("exact-collision raw group type differs")
        if is_contradictory:
            contradictory += 1
            contradictory_rows += occurrences
            contradictory_variants += len(observed_targets)
            separation = group.get("target_normalized_delta_separation")
            if not isinstance(separation, Mapping):
                raise CollisionContractError("contradictory group lacks target separation")
            pairwise = separation.get("pairwise")
            expected_pairs = len(observed_targets) * (len(observed_targets) - 1) // 2
            if not isinstance(pairwise, list) or len(pairwise) != expected_pairs:
                raise CollisionContractError("contradictory target separation is incomplete")
        else:
            repeat_groups += 1
            repeat_excess_rows += occurrences - 1
            if group.get("target_normalized_delta_separation") is not None:
                raise CollisionContractError("same-target repeat has contradictory separation")
        member_rows += occurrences
    if (
        contradictory != expected_contradictory
        or repeat_groups != expected_repeat
        or contradictory_rows != report.get("contradictory_collision_rows")
        or contradictory_variants != report.get("contradictory_target_variants")
        or repeat_excess_rows != report.get("same_target_repeat_excess_rows")
        or report.get("observations") - report.get("unique_public_inputs")
        != sum(int(group["occurrences"]) - 1 for group in groups)
        or artifact.get("contradictory_group_rows") != contradictory
        or artifact.get("raw_member_rows") != member_rows
    ):
        raise CollisionContractError("exact-collision raw receipt counts differ")
    return {
        "schema_version": 1,
        "status": "verified",
        "group_rows": len(groups),
        "raw_member_rows": member_rows,
        "contradictory_group_rows": contradictory,
        "artifact_sha256": digest,
    }


def _raw_float32_mse(left: np.ndarray, right: np.ndarray) -> float:
    left32 = left.astype(np.float32, copy=False)
    right32 = right.astype(np.float32, copy=False)
    value = float(
        np.mean(
            np.square(left32 - right32, dtype=np.float32),
            dtype=np.float64,
        )
    )
    if not math.isfinite(value) or value < 0.0:
        raise CollisionContractError("near-collision raw float32 MSE is invalid")
    return value


def describe_near_public_input_pairs(
    store: Any,
    *,
    root_ids: Sequence[str],
    residual_scale_by_lineage: Mapping[int, float],
    parent_tau: float,
    expected_lineage_seeds: Sequence[int] = R1_LINEAGE_SEEDS,
    rows_per_root: int = 32,
    latent_shape: tuple[int, ...] = R1_LATENT_SHAPE,
    history_context_shape: tuple[int, ...] = R1_HISTORY_CONTEXT_SHAPE,
) -> dict[str, Any]:
    """Describe nearest actual inputs on the frozen 32-root panel.

    Nearness has no registered impossibility threshold, so this result contains
    no pass/fail field and is forbidden from entering the exact-collision hard
    gate. The registered epsilon is derived only from the parent train feature
    receipt's maximum float32-to-float16 quantization error.
    """

    selected = tuple(str(value) for value in root_ids)
    if len(selected) != 32 or len(set(selected)) != 32:
        raise CollisionContractError("near-collision description requires 32 unique roots")
    if not set(selected) <= set(_store_root_ids(store)):
        raise CollisionContractError("near-collision panel contains an unknown train root")
    if not math.isfinite(float(parent_tau)) or float(parent_tau) < 0.0:
        raise CollisionContractError("parent train-only neutral tau must be finite and nonnegative")
    receipt = getattr(store, "receipt", None)
    if not isinstance(receipt, Mapping) or receipt.get("split") != "train":
        raise CollisionContractError("near-collision description requires the train FeatureStore")
    quantization = receipt.get("float32_to_registered_float16_mse")
    maximum_quantization_error = (
        quantization.get("maximum") if isinstance(quantization, Mapping) else None
    )
    if (
        isinstance(maximum_quantization_error, bool)
        or not isinstance(maximum_quantization_error, (int, float))
        or not math.isfinite(float(maximum_quantization_error))
        or float(maximum_quantization_error) < 0.0
    ):
        return {
            "schema_version": 1,
            "audit": "selected_32_root_real_tensor_near_public_input_description",
            "status": "descriptive_near_collision_unavailable",
            "reason": "parent train feature receipt lacks a finite quantization maximum",
            "source_train_feature_receipt_sha256": receipt.get("receipt_sha256"),
            "selected_32_root_set_sha256": _canonical_sha256(sorted(selected)),
            "parent_tau": float(parent_tau),
            "descriptive_only": True,
            "enters_hard_gate": False,
        }
    epsilon = 4.0 * float(maximum_quantization_error)
    lineages = _validate_lineages(store, expected_lineage_seeds=expected_lineage_seeds)
    scales = _validate_residual_scales(residual_scale_by_lineage, lineages=lineages)
    predictor_states = _predictor_state_by_lineage(receipt, lineages=lineages)
    h_null = _load_h_null_by_lineage(
        store,
        lineage_seeds=lineages,
        history_context_shape=history_context_shape,
    )
    materialized = store.evaluation_batch(
        selected,
        lineage_seed=lineages[0],
        include_actual_history=False,
    )
    rows, current, target = _validate_materialized_batch(
        materialized,
        expected_root_ids=selected,
        rows_per_root=rows_per_root,
        latent_shape=latent_shape,
    )

    groups: dict[tuple[int, str, str | None], list[int]] = defaultdict(list)
    current_digests: list[str] = []
    for index, row in enumerate(rows):
        action = row.get("action_index")
        rule_id = row.get("rule_id")
        if isinstance(action, bool) or not isinstance(action, int) or not isinstance(rule_id, str):
            raise CollisionContractError("near-collision symbolic action/rule is invalid")
        branch, code_sha256 = _effective_rule_code(action, rule_id)
        groups[(action, branch, code_sha256)].append(index)
        current_digests.append(_tensor_sha256(current[index]))

    near_pairs: list[dict[str, Any]] = []
    excluded_exact_duplicate_input_pairs = 0
    different_root_distinct_input_pairs = 0
    for (action, branch, code_sha256), indices in sorted(groups.items(), key=str):
        ordered_indices = sorted(indices, key=lambda value: str(rows[value]["row_id"]))
        if len(ordered_indices) < 2:
            continue
        for left_offset, left in enumerate(ordered_indices[:-1]):
            for right in ordered_indices[left_offset + 1 :]:
                if rows[left]["root_id"] == rows[right]["root_id"]:
                    continue
                if current_digests[left] == current_digests[right]:
                    excluded_exact_duplicate_input_pairs += len(lineages)
                    continue
                different_root_distinct_input_pairs += len(lineages)
                input_distance = _raw_float32_mse(current[left], current[right])
                if input_distance > epsilon:
                    continue
                for lineage in lineages:
                    left_delta = _normalized_delta(
                        current[left], target[left], residual_scale=scales[lineage]
                    )
                    right_delta = _normalized_delta(
                        current[right], target[right], residual_scale=scales[lineage]
                    )
                    output_distance = _raw_float32_mse(left_delta, right_delta)
                    left_effect = rows[left].get("true_effect")
                    right_effect = rows[right].get("true_effect")
                    if not isinstance(left_effect, Mapping) or not isinstance(
                        right_effect, Mapping
                    ):
                        raise CollisionContractError("near pair lacks registered true effects")
                    near_pairs.append(
                        {
                            "lineage_seed": lineage,
                            "predictor_state_sha256": predictor_states[lineage],
                            "h_null_tensor_sha256": h_null[lineage][1],
                            "action_index": action,
                            "effective_rule_branch": branch,
                            "rule_code_tensor_sha256": code_sha256,
                            "left": _row_identity(rows[left], lineage),
                            "right": _row_identity(rows[right], lineage),
                            "current_input_raw_float32_mse": input_distance,
                            "target_delta_raw_float32_mse": output_distance,
                            "latent_target_conflict": output_distance > float(parent_tau),
                            "observable_true_effect_conflict": (
                                _canonical_sha256(dict(left_effect))
                                != _canonical_sha256(dict(right_effect))
                            ),
                        }
                    )

    near_pairs.sort(
        key=lambda row: (
            row["current_input_raw_float32_mse"],
            row["lineage_seed"],
            row["left"]["row_id"],
            row["right"]["row_id"],
        )
    )
    return {
        "schema_version": 1,
        "audit": "selected_32_root_real_tensor_near_public_input_description",
        "root_count": 32,
        "rows_per_root": rows_per_root,
        "lineage_seeds": list(lineages),
        "status": "complete",
        "distance": "raw float32 MSE between restored registered float16 current latents",
        "target_distance": "raw float32 MSE between target_normalized_delta tensors",
        "epsilon": epsilon,
        "epsilon_formula": "4 * parent train feature receipt maximum quantization MSE",
        "parent_tau": float(parent_tau),
        "source_train_feature_receipt_sha256": receipt.get("receipt_sha256"),
        "selected_32_root_set_sha256": _canonical_sha256(sorted(selected)),
        "different_root_distinct_input_pairs_examined": different_root_distinct_input_pairs,
        "exact_duplicate_input_pairs_excluded": excluded_exact_duplicate_input_pairs,
        "near_pair_count": len(near_pairs),
        "near_latent_target_conflict_count": sum(
            bool(row["latent_target_conflict"]) for row in near_pairs
        ),
        "near_observable_effect_conflict_count": sum(
            bool(row["observable_true_effect_conflict"]) for row in near_pairs
        ),
        "near_pairs": near_pairs,
        "descriptive_only": True,
        "enters_hard_gate": False,
        "claim_boundary": (
            "near pairs cannot establish public-input non-identifiability or choose "
            "the next model revision"
        ),
    }


def unavailable_near_public_input_pairs(
    store: Any,
    *,
    root_ids: Sequence[str],
    parent_tau: float,
    reason: str,
) -> dict[str, Any]:
    """Persist an explicit, source-bound opt-out for the descriptive near scan."""

    selected = tuple(str(value) for value in root_ids)
    receipt = getattr(store, "receipt", None)
    if (
        len(selected) != 32
        or len(set(selected)) != 32
        or not isinstance(receipt, Mapping)
        or receipt.get("split") != "train"
        or not set(selected) <= set(_store_root_ids(store))
        or not isinstance(reason, str)
        or not reason
        or not math.isfinite(float(parent_tau))
        or float(parent_tau) < 0.0
    ):
        raise CollisionContractError("near-collision unavailable receipt inputs are invalid")
    return {
        "schema_version": 1,
        "audit": "selected_32_root_real_tensor_near_public_input_description",
        "status": "descriptive_near_collision_unavailable",
        "reason": reason,
        "source_train_feature_receipt_sha256": receipt.get("receipt_sha256"),
        "selected_32_root_set_sha256": _canonical_sha256(sorted(selected)),
        "parent_tau": float(parent_tau),
        "descriptive_only": True,
        "enters_hard_gate": False,
    }
