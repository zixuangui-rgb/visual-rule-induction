"""Root-first fixed-panel evaluation for the R1D diagnostic.

All model calls go through the completed parent R1 public tensor interfaces.
Only the selected train roots are materialized, and observable-effect decoding
is retained as a descriptive side channel that cannot enter ``run_pass``.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from switchdoor_r1.adapter import (
    AdapterContractError,
    assert_exact_bypass,
    predict_rule_conditioned,
)
from switchdoor_r1.evaluation import decode_effects
from switchdoor_r1.features import LINEAGE_TO_PROBE, FeatureStore
from switchdoor_r1.query_only import expand_query_only_context, prepare_query_only_context
from switchdoor_r1.rule_api import encode_rule
from switchdoor_r1.sources import BoundPredictor, BoundProbe, assert_frozen

from .config import MILESTONES, OPTIMIZER_UPDATES, RANK_TIE_EPSILON
from .contracts import (
    DiagnosticContractError,
    canonical_json_bytes,
    require_sha256,
    sha256_bytes,
    sha256_file,
    write_json,
    write_jsonl,
)
from .scoring import attach_milestone_trajectory, score_fixed_checkpoint
from .training import (
    ALGORITHMIC_FAILURE,
    COMPLETE,
    DiagnosticRun,
    load_diagnostic_milestone_adapters,
)

ROWS_PER_ROOT = 32
FACTORS = ("mapping", "response")
EVIDENCE_IDENTITY_FIELDS = {
    "strict_directions": (
        "root_id",
        "stratum_id",
        "context_id",
        "row_id",
        "factor",
        "pair_id",
        "direction",
        "rule_id",
        "counterfactual_rule_id",
    ),
    "strict_pairs": ("root_id", "stratum_id", "context_id", "factor", "pair_id"),
    "neutral_pairs": (
        "root_id",
        "stratum_id",
        "context_id",
        "factor",
        "pair_id",
        "left_rule_id",
        "right_rule_id",
    ),
    "neutral_bases": (
        "root_id",
        "stratum_id",
        "context_id",
        "row_id",
        "rule_id",
    ),
}


def _model_device(bound_predictor: BoundPredictor) -> torch.device:
    try:
        return next(bound_predictor.model.parameters()).device
    except StopIteration as exc:
        raise DiagnosticContractError("bound Predictor has no parameters") from exc


def _mse(left: torch.Tensor, right: torch.Tensor) -> float:
    if left.shape != right.shape:
        raise DiagnosticContractError("MSE operands have different shapes")
    value = float((left.float() - right.float()).square().mean().item())
    if not math.isfinite(value) or value < 0.0:
        raise DiagnosticContractError("raw float32 MSE is non-finite or negative")
    return value


def _canonical_effect(value: Any) -> str:
    if not isinstance(value, Mapping):
        raise DiagnosticContractError("symbolic row lacks its registered true effect")
    return canonical_json_bytes(dict(value)).decode("utf-8")


def _validate_panel(run: DiagnosticRun, root_ids: Sequence[str]) -> tuple[str, ...]:
    roots = tuple(sorted(str(value) for value in root_ids))
    if (
        run.panel_size not in {16, 32}
        or len(roots) != run.panel_size
        or len(set(roots)) != run.panel_size
        or any(not value for value in roots)
    ):
        raise DiagnosticContractError("evaluation root panel differs from its registered tier")
    return roots


def _validate_materialized_root(
    materialized: Mapping[str, Any],
    *,
    root_id: str,
) -> tuple[list[Mapping[str, Any]], torch.Tensor, torch.Tensor]:
    rows = materialized.get("rows")
    current = materialized.get("current_latent")
    target = materialized.get("target_latent")
    if (
        not isinstance(rows, list)
        or len(rows) != ROWS_PER_ROOT
        or any(not isinstance(row, Mapping) for row in rows)
        or {str(row.get("root_id")) for row in rows} != {root_id}
    ):
        raise DiagnosticContractError("evaluation materialization lost a complete base root")
    current_tensor = torch.as_tensor(current)
    target_tensor = torch.as_tensor(target)
    expected_shape = (ROWS_PER_ROOT, 49, 768)
    if (
        tuple(current_tensor.shape) != expected_shape
        or tuple(target_tensor.shape) != expected_shape
        or current_tensor.dtype != torch.float16
        or target_tensor.dtype != torch.float16
        or not bool(torch.isfinite(current_tensor).all())
        or not bool(torch.isfinite(target_tensor).all())
    ):
        raise DiagnosticContractError("evaluation FeatureStore tensor contract differs")
    return rows, current_tensor, target_tensor


def _pair_endpoints(
    rows: Sequence[Mapping[str, Any]],
    *,
    factor: str,
) -> dict[str, tuple[int, int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if row.get("factor") == factor and row.get(f"{factor}_strict") is True:
            pair_id = row.get(f"{factor}_pair_id")
            if not isinstance(pair_id, str) or not pair_id:
                raise DiagnosticContractError(f"strict {factor} row lacks pair identity")
            grouped[pair_id].append(index)
    result: dict[str, tuple[int, int]] = {}
    for pair_id, endpoints in grouped.items():
        if len(endpoints) != 2:
            raise DiagnosticContractError(f"strict pair is incomplete: {pair_id}")
        left, right = sorted(endpoints, key=lambda index: str(rows[index]["rule_id"]))
        if rows[left].get("context_id") != rows[right].get("context_id") or rows[left].get(
            "root_id"
        ) != rows[right].get("root_id"):
            raise DiagnosticContractError("strict pair crosses a root or context")
        result[pair_id] = (left, right)
    if not result:
        raise DiagnosticContractError(f"root lacks registered strict {factor} pairs")
    return result


def _canonical_panel_symbolic_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_root_strata: Mapping[str, str],
) -> tuple[str, dict[str, frozenset[tuple[str, ...]]]]:
    """Freeze the exact symbolic units that every milestone must score."""

    expected_roots = set(expected_root_strata)
    if len(expected_roots) != 32:
        raise DiagnosticContractError("canonical symbolic grid requires the frozen 32-root panel")
    by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    normalized: list[dict[str, Any]] = []
    seen_row_ids: set[str] = set()
    for row in rows:
        root_id = row.get("root_id")
        stratum_id = row.get("stratum_id")
        row_id = row.get("row_id")
        context_id = row.get("context_id")
        factor = row.get("factor")
        rule_id = row.get("rule_id")
        if (
            row.get("split") != "train"
            or not isinstance(root_id, str)
            or root_id not in expected_roots
            or stratum_id != expected_root_strata[root_id]
            or not isinstance(row_id, str)
            or not row_id
            or row_id in seen_row_ids
            or not isinstance(context_id, str)
            or not context_id
            or factor not in {*FACTORS, "neutral"}
            or not isinstance(rule_id, str)
            or not rule_id
        ):
            raise DiagnosticContractError("canonical train symbolic row identity differs")
        pair_ids: dict[str, str] = {}
        strict_flags: dict[str, bool] = {}
        flip_rule_ids: dict[str, str] = {}
        for rule_factor in FACTORS:
            pair_id = row.get(f"{rule_factor}_pair_id")
            strict = row.get(f"{rule_factor}_strict")
            flip_rule_id = row.get(f"{rule_factor}_flip_rule_id")
            if (
                not isinstance(pair_id, str)
                or not pair_id
                or not isinstance(strict, bool)
                or not isinstance(flip_rule_id, str)
                or not flip_rule_id
            ):
                raise DiagnosticContractError("canonical symbolic pair metadata differs")
            pair_ids[rule_factor] = pair_id
            strict_flags[rule_factor] = strict
            flip_rule_ids[rule_factor] = flip_rule_id
        seen_row_ids.add(row_id)
        by_root[root_id].append(row)
        normalized.append(
            {
                "root_id": root_id,
                "stratum_id": stratum_id,
                "row_id": row_id,
                "context_id": context_id,
                "factor": factor,
                "rule_id": rule_id,
                "mapping_pair_id": pair_ids["mapping"],
                "response_pair_id": pair_ids["response"],
                "mapping_strict": strict_flags["mapping"],
                "response_strict": strict_flags["response"],
                "mapping_flip_rule_id": flip_rule_ids["mapping"],
                "response_flip_rule_id": flip_rule_ids["response"],
            }
        )
    if set(by_root) != expected_roots or any(
        len(root_rows) != ROWS_PER_ROOT for root_rows in by_root.values()
    ):
        raise DiagnosticContractError("canonical symbolic panel denominator differs")

    units: dict[str, set[tuple[str, ...]]] = {name: set() for name in EVIDENCE_IDENTITY_FIELDS}
    for root_id in sorted(expected_roots):
        root_rows = by_root[root_id]
        if {
            factor: sum(row.get("factor") == factor for row in root_rows)
            for factor in (*FACTORS, "neutral")
        } != {"mapping": 8, "response": 8, "neutral": 16}:
            raise DiagnosticContractError("canonical symbolic factor denominator differs")
        for factor in FACTORS:
            pair_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
            for row in root_rows:
                if row.get("factor") == factor and row.get(f"{factor}_strict") is True:
                    pair_rows[str(row[f"{factor}_pair_id"])].append(row)
            if len(pair_rows) != 4:
                raise DiagnosticContractError("canonical strict pair denominator differs")
            for pair_id, endpoints in pair_rows.items():
                if len(endpoints) != 2:
                    raise DiagnosticContractError("canonical strict pair is incomplete")
                left, right = sorted(endpoints, key=lambda row: str(row["rule_id"]))
                if (
                    left.get("context_id") != right.get("context_id")
                    or left.get(f"{factor}_flip_rule_id") != right.get("rule_id")
                    or right.get(f"{factor}_flip_rule_id") != left.get("rule_id")
                ):
                    raise DiagnosticContractError("canonical strict pair crosses contexts")
                units["strict_pairs"].add(
                    (
                        root_id,
                        str(left["stratum_id"]),
                        str(left["context_id"]),
                        factor,
                        pair_id,
                    )
                )
                for direction, endpoint, other in (
                    ("forward", left, right),
                    ("reverse", right, left),
                ):
                    units["strict_directions"].add(
                        (
                            root_id,
                            str(endpoint["stratum_id"]),
                            str(endpoint["context_id"]),
                            str(endpoint["row_id"]),
                            factor,
                            pair_id,
                            direction,
                            str(endpoint["rule_id"]),
                            str(other["rule_id"]),
                        )
                    )

        neutral_rows = [row for row in root_rows if row.get("factor") == "neutral"]
        for row in neutral_rows:
            units["neutral_bases"].add(
                (
                    root_id,
                    str(row["stratum_id"]),
                    str(row["context_id"]),
                    str(row["row_id"]),
                    str(row["rule_id"]),
                )
            )
        for factor in FACTORS:
            pair_rows = defaultdict(list)
            for row in neutral_rows:
                if row.get(f"{factor}_strict") is not False:
                    raise DiagnosticContractError("canonical neutral row is marked strict")
                pair_rows[str(row[f"{factor}_pair_id"])].append(row)
            if len(pair_rows) != 8:
                raise DiagnosticContractError("canonical neutral pair denominator differs")
            for pair_id, endpoints in pair_rows.items():
                if len(endpoints) != 2:
                    raise DiagnosticContractError("canonical neutral pair is incomplete")
                left, right = sorted(endpoints, key=lambda row: str(row["rule_id"]))
                if (
                    left.get("context_id") != right.get("context_id")
                    or left.get(f"{factor}_flip_rule_id") != right.get("rule_id")
                    or right.get(f"{factor}_flip_rule_id") != left.get("rule_id")
                ):
                    raise DiagnosticContractError("canonical neutral pair crosses contexts")
                units["neutral_pairs"].add(
                    (
                        root_id,
                        str(left["stratum_id"]),
                        str(left["context_id"]),
                        factor,
                        pair_id,
                        str(left["rule_id"]),
                        str(right["rule_id"]),
                    )
                )

    expected_counts = {
        "strict_directions": 32 * 16,
        "strict_pairs": 32 * 8,
        "neutral_pairs": 32 * 16,
        "neutral_bases": 32 * 16,
    }
    if {name: len(values) for name, values in units.items()} != expected_counts:
        raise DiagnosticContractError("canonical symbolic unit registry differs")
    normalized.sort(key=lambda row: str(row["row_id"]))
    return (
        sha256_bytes(canonical_json_bytes(normalized)),
        {name: frozenset(values) for name, values in units.items()},
    )


def _validate_exact_milestone_units(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    identity_fields: Sequence[str],
    expected_units: frozenset[tuple[str, ...]],
) -> None:
    observed: set[tuple[int, tuple[str, ...]]] = set()
    for row in rows:
        update = row.get("update")
        if isinstance(update, bool) or not isinstance(update, int) or update not in MILESTONES:
            raise DiagnosticContractError(f"{label} contains an unregistered milestone")
        values: list[str] = []
        for field in identity_fields:
            value = row.get(field)
            if not isinstance(value, str) or not value:
                raise DiagnosticContractError(f"{label} lacks canonical identity field {field}")
            values.append(value)
        unit = tuple(values)
        key = (update, unit)
        if unit not in expected_units or key in observed:
            raise DiagnosticContractError(f"{label} symbolic unit identity differs")
        observed.add(key)
    expected = {(update, unit) for update in MILESTONES for unit in expected_units}
    if observed != expected:
        raise DiagnosticContractError(f"{label} exact milestone unit grid differs")


def _strict_rows(
    symbolic: Sequence[Mapping[str, Any]],
    *,
    prediction_status: str,
    predicted_next: torch.Tensor | None,
    target: torch.Tensor,
    effect_rows: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for factor in FACTORS:
        for pair_id, endpoints in sorted(_pair_endpoints(symbolic, factor=factor).items()):
            for direction, (index, other) in zip(
                ("forward", "reverse"),
                (endpoints, endpoints[::-1]),
                strict=True,
            ):
                source = symbolic[index]
                row: dict[str, Any] = {
                    "root_id": str(source["root_id"]),
                    "stratum_id": str(source["stratum_id"]),
                    "context_id": str(source["context_id"]),
                    "row_id": str(source["row_id"]),
                    "factor": factor,
                    "pair_id": pair_id,
                    "direction": direction,
                    "rule_id": str(source["rule_id"]),
                    "counterfactual_rule_id": str(symbolic[other]["rule_id"]),
                    "status": prediction_status,
                    "distance_target": None,
                    "distance_counterfactual": None,
                    "effect_status": "unavailable",
                    "decoded_effect": None,
                    "target_effect": _canonical_effect(source.get("true_effect")),
                }
                if prediction_status == "ok":
                    assert predicted_next is not None
                    row["distance_target"] = _mse(predicted_next[index], target[index])
                    row["distance_counterfactual"] = _mse(predicted_next[index], target[other])
                if effect_rows is not None:
                    effect = effect_rows[index]
                    row["effect_status"] = effect.get("status")
                    row["decoded_effect"] = effect.get("effect")
                output.append(row)
    return output


def _neutral_rows(
    symbolic: Sequence[Mapping[str, Any]],
    *,
    prediction_status: str,
    predicted_delta: torch.Tensor | None,
    null_status: str,
    null_delta: torch.Tensor | None,
    target_delta: torch.Tensor,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    neutral_indices = [
        index for index, row in enumerate(symbolic) if row.get("factor") == "neutral"
    ]
    if not neutral_indices:
        raise DiagnosticContractError("root lacks registered neutral rows")
    status = prediction_status if prediction_status != "ok" else null_status
    by_pair: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in neutral_indices:
        row = symbolic[index]
        for factor in FACTORS:
            pair_id = row.get(f"{factor}_pair_id")
            if not isinstance(pair_id, str) or not pair_id:
                raise DiagnosticContractError(f"neutral {factor} pair identity is invalid")
            by_pair[(factor, pair_id)].append(index)

    pair_rows: list[dict[str, Any]] = []
    for (factor, pair_id), endpoints in sorted(by_pair.items()):
        if len(endpoints) != 2:
            raise DiagnosticContractError(f"neutral pair lacks two endpoints: {pair_id}")
        left, right = sorted(endpoints, key=lambda index: str(symbolic[index]["rule_id"]))
        if symbolic[left].get("context_id") != symbolic[right].get("context_id"):
            raise DiagnosticContractError("neutral pair crosses contexts")
        row = {
            "root_id": str(symbolic[left]["root_id"]),
            "stratum_id": str(symbolic[left]["stratum_id"]),
            "context_id": str(symbolic[left]["context_id"]),
            "factor": factor,
            "pair_id": pair_id,
            "left_rule_id": str(symbolic[left]["rule_id"]),
            "right_rule_id": str(symbolic[right]["rule_id"]),
            "status": status,
            "raw_float32_mse": None,
        }
        if status == "ok":
            assert predicted_delta is not None
            row["raw_float32_mse"] = _mse(predicted_delta[left], predicted_delta[right])
        pair_rows.append(row)

    base_rows: list[dict[str, Any]] = []
    for index in neutral_indices:
        source = symbolic[index]
        row = {
            "root_id": str(source["root_id"]),
            "stratum_id": str(source["stratum_id"]),
            "context_id": str(source["context_id"]),
            "row_id": str(source["row_id"]),
            "rule_id": str(source["rule_id"]),
            "status": status,
            "rule_error": None,
            "null_error": None,
        }
        if status == "ok":
            assert predicted_delta is not None and null_delta is not None
            row["rule_error"] = _mse(predicted_delta[index], target_delta[index])
            row["null_error"] = _mse(null_delta[index], target_delta[index])
        base_rows.append(row)
    return pair_rows, base_rows


def _effect_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"status": "unavailable", "enters_run_pass": False}
    allowed = {"ok", "model_failure", "nonfinite", "timeout", "illegal_output"}
    correct = 0
    ok = 0
    for row in rows:
        status = row.get("effect_status")
        if status not in allowed and status != "unavailable":
            raise DiagnosticContractError("effect decoder returned an unsupported status")
        if status == "ok":
            ok += 1
            correct += row.get("decoded_effect") == row.get("target_effect")
    return {
        "status": "complete" if ok else "unavailable_or_all_illegal",
        "registered_direction_count": len(rows),
        "decoded_ok_count": ok,
        "decoded_correct_count": int(correct),
        "accuracy_over_all_registered_directions": correct / len(rows),
        "enters_run_pass": False,
    }


def evaluate_adapter_checkpoint(
    *,
    run: DiagnosticRun,
    training_status: str,
    adapter: torch.nn.Module | None,
    bound_predictor: BoundPredictor,
    store: FeatureStore,
    root_ids: Sequence[str],
    parent_tau: float,
    update: int = OPTIMIZER_UPDATES,
    bound_probe: BoundProbe | None = None,
    worlds_by_root: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate one registered Adapter state on every row of its train panel."""

    roots = _validate_panel(run, root_ids)
    if run.lineage_seed != bound_predictor.identity.seed:
        raise DiagnosticContractError("run and Predictor lineage differ at evaluation")
    if training_status == ALGORITHMIC_FAILURE:
        result = score_fixed_checkpoint(
            run=run,
            training_status=training_status,
            parent_tau=parent_tau,
            update=OPTIMIZER_UPDATES,
            decision_checkpoint=True,
        )
        result["technical_profile"] = {
            "root_count": len(roots),
            "rows_scored": 0,
            "reason": "registered_algorithmic_training_failure",
            "effect_decoder_available": bound_probe is not None,
        }
        result["strict_direction_rows"] = []
        return result
    if training_status != COMPLETE or adapter is None:
        raise DiagnosticContractError("complete training outcome requires an Adapter")
    if (bound_probe is None) != (worlds_by_root is None):
        raise DiagnosticContractError(
            "effect decoder requires both a bound probe and root-world registry"
        )
    if bound_probe is not None:
        expected_probe = LINEAGE_TO_PROBE.get(run.lineage_seed)
        if bound_probe.identity.seed != expected_probe:
            raise DiagnosticContractError("effect probe is not paired with this Predictor")
    if not all(bool(torch.isfinite(value).all()) for value in adapter.state_dict().values()):
        raise DiagnosticContractError("evaluated Adapter state is non-finite")

    predictor = bound_predictor.model
    predictor_state = bound_predictor.identity.state_sha256
    assert_frozen(predictor, expected_state_sha256=predictor_state)
    device = _model_device(bound_predictor)
    adapter.to(device).eval()
    h_null_singleton, query_receipt = prepare_query_only_context(predictor, batch_size=1)
    strict_rows: list[dict[str, Any]] = []
    neutral_pair_rows: list[dict[str, Any]] = []
    neutral_base_rows: list[dict[str, Any]] = []
    bypass_audited = False

    with torch.no_grad():
        for root_id in roots:
            materialized = store.evaluation_batch(
                [root_id],
                lineage_seed=run.lineage_seed,
                include_actual_history=False,
            )
            symbolic, current16, target16 = _validate_materialized_root(
                materialized,
                root_id=root_id,
            )
            current = current16.to(device).float()
            target = target16.to(device).float()
            action = torch.as_tensor(
                [int(row["action_index"]) for row in symbolic],
                dtype=torch.long,
                device=device,
            )
            rule_code = torch.as_tensor(
                [encode_rule(str(row["rule_id"])) for row in symbolic],
                dtype=torch.float32,
                device=device,
            )
            valid_rule = torch.ones(len(symbolic), dtype=torch.bool, device=device)
            h_null = expand_query_only_context(h_null_singleton, len(symbolic))
            if not bypass_audited:
                assert_exact_bypass(
                    predictor,
                    adapter,
                    h_null=h_null,
                    current=current,
                    action=action,
                    rule_code=rule_code,
                    valid_rule=valid_rule,
                )
                assert_exact_bypass(
                    predictor,
                    adapter,
                    h_null=h_null,
                    current=current,
                    action=action,
                    rule_code=rule_code,
                    valid_rule=torch.zeros_like(valid_rule),
                )
                bypass_audited = True

            prediction_status = "ok"
            predicted_delta: torch.Tensor | None
            predicted_next: torch.Tensor | None
            try:
                prediction = predict_rule_conditioned(
                    predictor,
                    adapter,
                    h_null=h_null,
                    current=current,
                    action=action,
                    rule_code=rule_code,
                    valid_rule=valid_rule,
                    residual_scale=bound_predictor.residual_scale,
                )
                predicted_delta = prediction.normalized_delta.detach()
                predicted_next = prediction.next_latent.detach()
            except AdapterContractError:
                prediction_status = "model_failure"
                predicted_delta = None
                predicted_next = None

            null_delta = predictor.predict_normalized_delta(h_null, current, action).detach()
            if tuple(null_delta.shape) != tuple(current.shape) or not bool(
                torch.isfinite(null_delta).all()
            ):
                null_status = "nonfinite"
                null_delta_or_none: torch.Tensor | None = None
            else:
                null_status = "ok"
                null_delta_or_none = null_delta
            target_delta = (target - current) / float(bound_predictor.residual_scale)
            if not bool(torch.isfinite(target_delta).all()):
                raise DiagnosticContractError("registered target delta is non-finite")

            decoded: Sequence[Mapping[str, Any]] | None = None
            if bound_probe is not None and worlds_by_root is not None and prediction_status == "ok":
                assert predicted_next is not None
                decoded = decode_effects(
                    bound_probe,
                    predicted_next,
                    symbolic,
                    worlds_by_root,
                )
                if len(decoded) != len(symbolic):
                    raise DiagnosticContractError("effect decoder changed the row denominator")

            strict_rows.extend(
                _strict_rows(
                    symbolic,
                    prediction_status=prediction_status,
                    predicted_next=predicted_next,
                    target=target,
                    effect_rows=decoded,
                )
            )
            pairs, bases = _neutral_rows(
                symbolic,
                prediction_status=prediction_status,
                predicted_delta=predicted_delta,
                null_status=null_status,
                null_delta=null_delta_or_none,
                target_delta=target_delta,
            )
            neutral_pair_rows.extend(pairs)
            neutral_base_rows.extend(bases)

    assert_frozen(predictor, expected_state_sha256=predictor_state)
    effect = _effect_summary(strict_rows)
    result = score_fixed_checkpoint(
        run=run,
        training_status=training_status,
        strict_direction_rows=strict_rows,
        neutral_pair_rows=neutral_pair_rows,
        neutral_base_rows=neutral_base_rows,
        parent_tau=parent_tau,
        rank_tie_epsilon=RANK_TIE_EPSILON,
        effect_readout=effect,
        update=update,
        decision_checkpoint=update == OPTIMIZER_UPDATES,
    )
    result["strict_direction_rows"] = strict_rows
    result["technical_profile"] = {
        "evaluation_order": "complete_root_first",
        "root_count": len(roots),
        "rows_scored": len(roots) * ROWS_PER_ROOT,
        "predictor_identity": bound_predictor.identity.to_dict(),
        "query_only_receipt": query_receipt.to_dict(),
        "feature_receipt_sha256": store.receipt.get("receipt_sha256"),
        "all_source_parameters_frozen": True,
        "null_and_move_bypass_exact": bypass_audited,
        "effect_decoder_available": bound_probe is not None,
    }
    return result


def evaluate_adapter_trajectory(
    *,
    run: DiagnosticRun,
    training_status: str,
    adapters_by_update: Mapping[int, torch.nn.Module],
    bound_predictor: BoundPredictor,
    store: FeatureStore,
    root_ids: Sequence[str],
    parent_tau: float,
    bound_probe: BoundProbe | None = None,
    worlds_by_root: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Score all fixed milestones and mark, but never select, transient fit."""

    if training_status == ALGORITHMIC_FAILURE:
        final = evaluate_adapter_checkpoint(
            run=run,
            training_status=training_status,
            adapter=None,
            bound_predictor=bound_predictor,
            store=store,
            root_ids=root_ids,
            parent_tau=parent_tau,
            bound_probe=bound_probe,
            worlds_by_root=worlds_by_root,
        )
        final["milestone_evaluation_status"] = (
            "unavailable_after_registered_algorithmic_training_failure"
        )
        final["milestone_pass_states"] = []
        final["transient_fit"] = False
        return final
    if set(adapters_by_update) != set(MILESTONES):
        raise DiagnosticContractError("complete run lacks the five fixed Adapter milestones")
    milestone_summaries = [
        evaluate_adapter_checkpoint(
            run=run,
            training_status=COMPLETE,
            adapter=adapters_by_update[update],
            bound_predictor=bound_predictor,
            store=store,
            root_ids=root_ids,
            parent_tau=parent_tau,
            update=update,
            bound_probe=bound_probe,
            worlds_by_root=worlds_by_root,
        )
        for update in MILESTONES
    ]
    final = milestone_summaries[-1]
    result = attach_milestone_trajectory(final, milestone_summaries)
    result["milestone_evaluation_status"] = "complete"
    result["milestone_summaries"] = milestone_summaries
    return result


def _without_raw_rows(summary: Mapping[str, Any]) -> dict[str, Any]:
    omitted = {
        "strict_direction_rows",
        "strict_pair_rows",
        "neutral_pair_rows",
        "neutral_base_rows",
        "milestone_summaries",
    }
    return {key: value for key, value in summary.items() if key not in omitted}


def _artifact_receipt(path: Path, *, rows: int) -> dict[str, Any]:
    if not path.is_file() or rows < 0:
        raise DiagnosticContractError("evaluation artifact was not written completely")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "rows": rows,
    }


def _write_run_evidence(
    output_dir: Path,
    result: Mapping[str, Any],
    *,
    overwrite: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    run_id = result.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise DiagnosticContractError("evaluated run lacks its run ID")
    destination = output_dir / "runs" / run_id
    milestones = result.get("milestone_summaries")
    if isinstance(milestones, list) and milestones:
        summaries = milestones
    else:
        summaries = [result]

    evidence: dict[str, list[dict[str, Any]]] = {
        "strict_directions": [],
        "strict_pairs": [],
        "neutral_pairs": [],
        "neutral_bases": [],
    }
    for milestone in summaries:
        if not isinstance(milestone, Mapping):
            raise DiagnosticContractError("milestone evidence row is invalid")
        update = milestone.get("update")
        for output_name, source_name in (
            ("strict_directions", "strict_direction_rows"),
            ("strict_pairs", "strict_pair_rows"),
            ("neutral_pairs", "neutral_pair_rows"),
            ("neutral_bases", "neutral_base_rows"),
        ):
            rows = milestone.get(source_name, [])
            if not isinstance(rows, list):
                raise DiagnosticContractError(f"{source_name} is not a complete row list")
            evidence[output_name].extend({"update": update, **dict(row)} for row in rows)

    artifacts: dict[str, Any] = {}
    for name, rows in evidence.items():
        path = write_jsonl(
            destination / f"{name}.jsonl",
            rows,
            overwrite=overwrite,
        )
        artifacts[name] = _artifact_receipt(path, rows=len(rows))
    milestone_states = result.get("milestone_pass_states", [])
    if not isinstance(milestone_states, list):
        raise DiagnosticContractError("milestone pass-state evidence is invalid")
    milestone_path = write_jsonl(
        destination / "milestone_pass_states.jsonl",
        milestone_states,
        overwrite=overwrite,
    )
    artifacts["milestone_pass_states"] = _artifact_receipt(
        milestone_path,
        rows=len(milestone_states),
    )
    compact = _without_raw_rows(result)
    compact["raw_artifacts"] = artifacts
    summary_path = write_json(
        destination / "summary.json",
        compact,
        overwrite=overwrite,
    )
    artifacts["summary"] = _artifact_receipt(summary_path, rows=1)
    compact["raw_artifacts"] = artifacts
    return compact, artifacts


def evaluate_checkpoint_registry(
    *,
    registry: Mapping[str, Any],
    root_ids_by_panel: Mapping[int, Sequence[str]],
    bound_predictors: Mapping[int, BoundPredictor],
    store: FeatureStore,
    parent_tau: float,
    output_dir: str | Path,
    bound_probes: Mapping[int, BoundProbe] | None = None,
    worlds_by_root: Mapping[str, Mapping[str, Any]] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Evaluate all 30 frozen outcomes and persist complete milestone evidence.

    ``bound_probes`` may be keyed by either Predictor lineage or the paired
    parent probe seed.  Omitting it makes effect readout explicitly unavailable
    without changing any latent decision.
    """

    entries = registry.get("entries")
    if not isinstance(entries, Mapping):
        raise DiagnosticContractError("checkpoint registry lacks its run entries")
    expected = {
        DiagnosticRun(panel_size, lineage, seed).run_id
        for panel_size in (16, 32)
        for lineage in (2026073101, 2026073102, 2026073103)
        for seed in (2026082031, 2026082032, 2026082033, 2026082034, 2026082035)
    }
    if set(entries) != expected:
        raise DiagnosticContractError("evaluation registry does not contain exactly 30 jobs")
    registry_path_value = registry.get("registry_path")
    registry_sha256 = require_sha256(
        registry.get("registry_sha256"),
        label="diagnostic checkpoint registry",
    )
    if (
        not isinstance(registry_path_value, str)
        or not Path(registry_path_value).is_file()
        or sha256_file(registry_path_value) != registry_sha256
    ):
        raise DiagnosticContractError("evaluation checkpoint registry artifact differs")
    scientific_config_sha256 = require_sha256(
        registry.get("scientific_config_sha256"),
        label="diagnostic scientific config",
    )
    panel_manifest_sha256 = require_sha256(
        registry.get("panel_manifest_sha256"),
        label="diagnostic panel manifest",
    )
    if set(root_ids_by_panel) != {16, 32}:
        raise DiagnosticContractError("evaluation lacks the nested 16/32 root panels")
    registry_panels = registry.get("panel_root_ids")
    if not isinstance(registry_panels, Mapping) or any(
        sorted(str(value) for value in root_ids_by_panel[size]) != registry_panels.get(str(size))
        for size in (16, 32)
    ):
        raise DiagnosticContractError("evaluation panels differ from frozen training panels")
    rows_by_root = getattr(store, "rows_by_root", None)
    if not isinstance(rows_by_root, Mapping):
        raise DiagnosticContractError("evaluation FeatureStore lacks canonical symbolic rows")
    panel_symbolic_rows: list[Mapping[str, Any]] = []
    selected_32_root_strata: dict[str, str] = {}
    for root_id in sorted(str(value) for value in root_ids_by_panel[32]):
        root_rows = rows_by_root.get(root_id)
        if (
            not isinstance(root_rows, list)
            or len(root_rows) != ROWS_PER_ROOT
            or any(not isinstance(row, Mapping) for row in root_rows)
        ):
            raise DiagnosticContractError("evaluation FeatureStore panel root is incomplete")
        strata = {row.get("stratum_id") for row in root_rows}
        if len(strata) != 1 or not all(isinstance(value, str) and value for value in strata):
            raise DiagnosticContractError("evaluation FeatureStore root stratum differs")
        selected_32_root_strata[root_id] = str(next(iter(strata)))
        panel_symbolic_rows.extend(root_rows)
    selected_32_symbolic_grid_sha256, _symbolic_units = _canonical_panel_symbolic_grid(
        panel_symbolic_rows,
        expected_root_strata=selected_32_root_strata,
    )
    if set(bound_predictors) != {2026073101, 2026073102, 2026073103}:
        raise DiagnosticContractError("evaluation lacks all three Predictor lineages")
    current_feature_receipt = dict(store.receipt)
    current_feature_receipt.pop("receipt_path", None)
    parent = registry.get("parent")
    if (
        not isinstance(parent, Mapping)
        or parent.get("train_feature_cache_receipt") != current_feature_receipt
    ):
        raise DiagnosticContractError("evaluation FeatureStore differs from frozen training input")
    source_grid = current_feature_receipt.get("source_identities")
    expected_predictors = {
        str(seed): bound.identity.to_dict() for seed, bound in sorted(bound_predictors.items())
    }
    if not isinstance(source_grid, Mapping) or source_grid.get("predictors") != expected_predictors:
        raise DiagnosticContractError("evaluation Predictor grid differs from train features")
    if bound_probes is None and worlds_by_root is not None:
        raise DiagnosticContractError("root worlds were supplied without effect probes")
    if bound_probes is not None and worlds_by_root is None:
        raise DiagnosticContractError("effect probes were supplied without root worlds")

    output = Path(output_dir).expanduser().resolve()
    compact_runs: list[dict[str, Any]] = []
    run_artifacts: dict[str, Any] = {}
    for run_id in sorted(expected):
        entry = entries[run_id]
        if not isinstance(entry, Mapping):
            raise DiagnosticContractError(f"checkpoint registry entry is invalid: {run_id}")
        run_payload = entry.get("run")
        if not isinstance(run_payload, Mapping):
            raise DiagnosticContractError(f"checkpoint entry lacks run identity: {run_id}")
        try:
            run = DiagnosticRun(
                int(run_payload["panel_size"]),
                int(run_payload["lineage_seed"]),
                int(run_payload["adapter_seed"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DiagnosticContractError(f"checkpoint run identity is invalid: {run_id}") from exc
        if run.run_id != run_id:
            raise DiagnosticContractError("checkpoint registry run ID differs")
        bound = bound_predictors[run.lineage_seed]
        adapters, receipt, digest = load_diagnostic_milestone_adapters(
            entry.get("checkpoint_path"),
            expected_sha256=entry.get("checkpoint_sha256"),
            device=_model_device(bound),
        )
        if (
            digest != entry.get("checkpoint_sha256")
            or receipt.get("run_id") != run_id
            or receipt.get("status") != entry.get("status")
        ):
            raise DiagnosticContractError("checkpoint registry and loaded outcome differ")
        probe: BoundProbe | None = None
        if bound_probes is not None:
            expected_probe_seed = LINEAGE_TO_PROBE[run.lineage_seed]
            probe = bound_probes.get(run.lineage_seed) or bound_probes.get(expected_probe_seed)
            if probe is None:
                raise DiagnosticContractError("effect probe registry lacks a paired lineage")
        result = evaluate_adapter_trajectory(
            run=run,
            training_status=str(receipt["status"]),
            adapters_by_update=adapters,
            bound_predictor=bound,
            store=store,
            root_ids=root_ids_by_panel[run.panel_size],
            parent_tau=parent_tau,
            bound_probe=probe,
            worlds_by_root=worlds_by_root,
        )
        result["checkpoint_sha256"] = digest
        result["training_receipt"] = {
            "status": receipt.get("status"),
            "completed_updates": receipt.get("completed_updates"),
            "failure_reason": receipt.get("failure_reason"),
            "failure_update": receipt.get("failure_update"),
            "initial_adapter_state_sha256": receipt.get("initial_adapter_state_sha256"),
            "final_adapter_state_sha256": receipt.get("final_adapter_state_sha256"),
            "milestone_adapter_state_sha256": receipt.get("milestone_adapter_state_sha256"),
            "gradient_trace": receipt.get("gradient_trace"),
            "milestone_objectives": receipt.get("milestone_objectives"),
        }
        compact, artifacts = _write_run_evidence(
            output,
            result,
            overwrite=overwrite,
        )
        compact_runs.append(compact)
        run_artifacts[run_id] = artifacts

    report = {
        "schema_version": 1,
        "status": "complete",
        "scientific_config_sha256": scientific_config_sha256,
        "panel_manifest_sha256": panel_manifest_sha256,
        "checkpoint_registry_sha256": registry_sha256,
        "parent_train_feature_receipt_sha256": current_feature_receipt.get("receipt_sha256"),
        "selected_32_train_symbolic_grid_sha256": selected_32_symbolic_grid_sha256,
        "registered_run_count": 30,
        "evaluated_run_count": len(compact_runs),
        "parent_tau": float(parent_tau),
        "rank_tie_epsilon": RANK_TIE_EPSILON,
        "fixed_milestones": list(MILESTONES),
        "effect_readout_enters_latent_pass": False,
        "run_summaries": compact_runs,
        "run_artifacts": run_artifacts,
    }
    report_path = write_json(
        output / "evaluation_registry.json",
        report,
        overwrite=overwrite,
    )
    result = dict(report)
    result["report_path"] = str(report_path)
    result["report_sha256"] = sha256_file(report_path)
    return result


def _verified_jsonl_rows(
    artifact: Mapping[str, Any],
    *,
    label: str,
) -> list[dict[str, Any]]:
    path_value = artifact.get("path")
    digest = artifact.get("sha256")
    expected_rows = artifact.get("rows")
    if (
        not isinstance(path_value, str)
        or not path_value
        or not isinstance(digest, str)
        or isinstance(expected_rows, bool)
        or not isinstance(expected_rows, int)
        or expected_rows < 0
    ):
        raise DiagnosticContractError(f"{label} artifact receipt is invalid")
    path = Path(path_value).expanduser().resolve()
    if not path.is_file() or sha256_file(path) != digest:
        raise DiagnosticContractError(f"{label} artifact identity differs")
    payload = path.read_bytes()
    if payload and not payload.endswith(b"\n"):
        raise DiagnosticContractError(f"{label} JSONL lacks its canonical final newline")
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DiagnosticContractError(f"{label} JSONL is not UTF-8") from exc
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line:
            raise DiagnosticContractError(f"{label} JSONL has a blank row at {line_number}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DiagnosticContractError(f"{label} JSONL is invalid at row {line_number}") from exc
        if not isinstance(row, dict):
            raise DiagnosticContractError(f"{label} JSONL row is not an object")
        rows.append(row)
    if len(rows) != expected_rows:
        raise DiagnosticContractError(
            f"{label} artifact row count differs: {len(rows)} != {expected_rows}"
        )
    return rows


def _verified_summary_file(
    artifact: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
    label: str,
) -> None:
    path_value = artifact.get("path")
    digest = artifact.get("sha256")
    if (
        not isinstance(path_value, str)
        or not path_value
        or not isinstance(digest, str)
        or artifact.get("rows") != 1
    ):
        raise DiagnosticContractError(f"{label} summary receipt is invalid")
    path = Path(path_value).expanduser().resolve()
    if not path.is_file() or sha256_file(path) != digest:
        raise DiagnosticContractError(f"{label} summary identity differs")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DiagnosticContractError(f"{label} summary JSON is invalid") from exc
    if value != dict(expected):
        raise DiagnosticContractError(f"{label} compact summary artifact differs")


def _final_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
    expected_per_update: int,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    counts: dict[int, int] = defaultdict(int)
    for source in rows:
        update = source.get("update")
        if isinstance(update, bool) or not isinstance(update, int) or update not in set(MILESTONES):
            raise DiagnosticContractError(f"{label} contains an unregistered milestone")
        counts[int(update)] += 1
        if update == OPTIMIZER_UPDATES:
            row = dict(source)
            row.pop("update")
            result.append(row)
    if set(counts) != set(MILESTONES) or set(counts.values()) != {expected_per_update}:
        raise DiagnosticContractError(f"{label} milestone denominator differs")
    return result


def validate_evaluation_artifacts(
    report: Mapping[str, Any],
    *,
    registry: Mapping[str, Any],
    expected_parent_tau: float,
    expected_root_strata: Mapping[str, str],
    expected_symbolic_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay the 30 fixed-final decisions from their hashed raw artifacts.

    The compact summaries are treated as claims, not evidence.  Every final
    strict/neutral decision is recomputed from the corresponding JSONL rows;
    summary files and milestone-state files are separately identity-checked.
    """

    report_config_sha256 = require_sha256(
        report.get("scientific_config_sha256"),
        label="evaluation scientific config",
    )
    report_panel_sha256 = require_sha256(
        report.get("panel_manifest_sha256"),
        label="evaluation panel manifest",
    )
    report_registry_sha256 = require_sha256(
        report.get("checkpoint_registry_sha256"),
        label="evaluation checkpoint registry",
    )
    report_feature_sha256 = require_sha256(
        report.get("parent_train_feature_receipt_sha256"),
        label="evaluation parent train FeatureStore",
    )
    registry_entries = registry.get("entries")
    registry_panels = registry.get("panel_root_ids")
    registry_parent = registry.get("parent")
    registry_feature = (
        registry_parent.get("train_feature_cache_receipt")
        if isinstance(registry_parent, Mapping)
        else None
    )
    symbolic_grid_sha256, canonical_units = _canonical_panel_symbolic_grid(
        expected_symbolic_rows,
        expected_root_strata=expected_root_strata,
    )
    if (
        report_config_sha256 != registry.get("scientific_config_sha256")
        or report_panel_sha256 != registry.get("panel_manifest_sha256")
        or report_registry_sha256 != registry.get("registry_sha256")
        or not isinstance(registry_feature, Mapping)
        or report_feature_sha256 != registry_feature.get("receipt_sha256")
        or not isinstance(registry_entries, Mapping)
        or not isinstance(registry_panels, Mapping)
        or set(expected_root_strata) != {str(value) for value in registry_panels.get("32", [])}
        or report.get("selected_32_train_symbolic_grid_sha256") != symbolic_grid_sha256
        or not math.isfinite(float(expected_parent_tau))
        or float(expected_parent_tau) < 0.0
        or report.get("parent_tau") != float(expected_parent_tau)
        or report.get("rank_tie_epsilon") != RANK_TIE_EPSILON
        or report.get("fixed_milestones") != list(MILESTONES)
    ):
        raise DiagnosticContractError("evaluation provenance or numeric contract differs")
    summaries = report.get("run_summaries")
    top_artifacts = report.get("run_artifacts")
    if (
        report.get("status") != "complete"
        or report.get("registered_run_count") != 30
        or report.get("evaluated_run_count") != 30
        or report.get("effect_readout_enters_latent_pass") is not False
        or not isinstance(summaries, list)
        or len(summaries) != 30
        or not isinstance(top_artifacts, Mapping)
    ):
        raise DiagnosticContractError("evaluation report fixed denominator is invalid")

    expected_run_ids = {
        DiagnosticRun(panel_size, lineage, seed).run_id
        for panel_size in (16, 32)
        for lineage in (2026073101, 2026073102, 2026073103)
        for seed in (2026082031, 2026082032, 2026082033, 2026082034, 2026082035)
    }
    indexed: dict[str, Mapping[str, Any]] = {}
    for summary in summaries:
        if not isinstance(summary, Mapping):
            raise DiagnosticContractError("evaluation run summary is not an object")
        run_id = summary.get("run_id")
        if not isinstance(run_id, str) or run_id in indexed:
            raise DiagnosticContractError("evaluation run summary ID is missing or repeated")
        indexed[run_id] = summary
    if set(indexed) != expected_run_ids or set(top_artifacts) != expected_run_ids:
        raise DiagnosticContractError("evaluation report does not contain exactly 30 runs")

    seen_paths: set[str] = set()
    replayed: list[dict[str, Any]] = []
    required_artifacts = {
        "strict_directions",
        "strict_pairs",
        "neutral_pairs",
        "neutral_bases",
        "milestone_pass_states",
        "summary",
    }
    for run_id in sorted(expected_run_ids):
        summary = indexed[run_id]
        entry = registry_entries.get(run_id)
        training_receipt = summary.get("training_receipt")
        if (
            summary.get("update") != OPTIMIZER_UPDATES
            or summary.get("decision_checkpoint") is not True
            or summary.get("valid") is not True
            or not isinstance(entry, Mapping)
            or not isinstance(training_receipt, Mapping)
            or summary.get("checkpoint_sha256") != entry.get("checkpoint_sha256")
            or summary.get("training_status") != entry.get("status")
            or training_receipt.get("status") != entry.get("status")
            or training_receipt.get("completed_updates") != entry.get("completed_updates")
            or training_receipt.get("failure_reason") != entry.get("failure_reason")
            or training_receipt.get("failure_update") != entry.get("failure_update")
            or training_receipt.get("initial_adapter_state_sha256")
            != entry.get("initial_adapter_state_sha256")
            or training_receipt.get("final_adapter_state_sha256")
            != entry.get("final_adapter_state_sha256")
        ):
            raise DiagnosticContractError(
                f"run is not bound to its frozen training outcome: {run_id}"
            )
        artifacts = summary.get("raw_artifacts")
        if not isinstance(artifacts, Mapping) or set(artifacts) != required_artifacts:
            raise DiagnosticContractError(f"run artifact set differs: {run_id}")
        if top_artifacts[run_id] != artifacts:
            raise DiagnosticContractError(f"top/run artifact receipts differ: {run_id}")
        for name, artifact in artifacts.items():
            if not isinstance(artifact, Mapping):
                raise DiagnosticContractError(f"artifact receipt is invalid: {run_id}/{name}")
            path = artifact.get("path")
            if not isinstance(path, str) or str(Path(path).expanduser().resolve()) in seen_paths:
                raise DiagnosticContractError("evaluation artifact path is missing or reused")
            seen_paths.add(str(Path(path).expanduser().resolve()))

        milestone_rows = _verified_jsonl_rows(
            artifacts["milestone_pass_states"],
            label=f"{run_id}/milestone_pass_states",
        )
        if milestone_rows != summary.get("milestone_pass_states"):
            raise DiagnosticContractError(f"milestone pass states differ: {run_id}")

        summary_file_expected = dict(summary)
        summary_file_artifacts = dict(artifacts)
        summary_file_artifacts.pop("summary")
        summary_file_expected["raw_artifacts"] = summary_file_artifacts
        _verified_summary_file(
            artifacts["summary"],
            expected=summary_file_expected,
            label=run_id,
        )

        strict_directions = _verified_jsonl_rows(
            artifacts["strict_directions"],
            label=f"{run_id}/strict_directions",
        )
        strict_pairs = _verified_jsonl_rows(
            artifacts["strict_pairs"],
            label=f"{run_id}/strict_pairs",
        )
        neutral_pairs = _verified_jsonl_rows(
            artifacts["neutral_pairs"],
            label=f"{run_id}/neutral_pairs",
        )
        neutral_bases = _verified_jsonl_rows(
            artifacts["neutral_bases"],
            label=f"{run_id}/neutral_bases",
        )
        status = summary.get("training_status")
        if status == ALGORITHMIC_FAILURE:
            if (
                strict_directions
                or strict_pairs
                or neutral_pairs
                or neutral_bases
                or milestone_rows
                or summary.get("run_pass") is not False
            ):
                raise DiagnosticContractError(
                    f"algorithmic failure exposes scored evidence: {run_id}"
                )
            replay = score_fixed_checkpoint(
                run=summary.get("run", {}),
                training_status=ALGORITHMIC_FAILURE,
                parent_tau=report.get("parent_tau"),
            )
        elif status == COMPLETE:
            run_payload = summary.get("run")
            if not isinstance(run_payload, Mapping):
                raise DiagnosticContractError(f"run summary identity is invalid: {run_id}")
            panel_size = run_payload.get("panel_size")
            if panel_size not in {16, 32}:
                raise DiagnosticContractError(f"run panel size is invalid: {run_id}")
            expected_roots = tuple(str(value) for value in registry_panels[str(panel_size)])
            if len(expected_roots) != panel_size or not set(expected_roots) <= set(
                expected_root_strata
            ):
                raise DiagnosticContractError(f"run panel registry differs: {run_id}")
            expected_root_set = set(expected_roots)
            for artifact_name, artifact_rows in (
                ("strict_directions", strict_directions),
                ("strict_pairs", strict_pairs),
                ("neutral_pairs", neutral_pairs),
                ("neutral_bases", neutral_bases),
            ):
                panel_units = frozenset(
                    unit for unit in canonical_units[artifact_name] if unit[0] in expected_root_set
                )
                _validate_exact_milestone_units(
                    artifact_rows,
                    label=f"{run_id}/{artifact_name}",
                    identity_fields=EVIDENCE_IDENTITY_FIELDS[artifact_name],
                    expected_units=panel_units,
                )
            if (
                len(milestone_rows) != len(MILESTONES)
                or any(
                    isinstance(row.get("update"), bool) or not isinstance(row.get("update"), int)
                    for row in milestone_rows
                )
                or [row.get("update") for row in milestone_rows] != list(MILESTONES)
            ):
                raise DiagnosticContractError(f"milestone pass-state denominator differs: {run_id}")
            final_strict_directions = _final_rows(
                strict_directions,
                label=f"{run_id}/strict_directions",
                expected_per_update=int(panel_size) * 16,
            )
            final_strict_pairs = _final_rows(
                strict_pairs,
                label=f"{run_id}/strict_pairs",
                expected_per_update=int(panel_size) * 8,
            )
            final_neutral_pairs = _final_rows(
                neutral_pairs,
                label=f"{run_id}/neutral_pairs",
                expected_per_update=int(panel_size) * 16,
            )
            final_neutral_bases = _final_rows(
                neutral_bases,
                label=f"{run_id}/neutral_bases",
                expected_per_update=int(panel_size) * 16,
            )
            replay = score_fixed_checkpoint(
                run=summary.get("run", {}),
                training_status=COMPLETE,
                strict_direction_rows=final_strict_directions,
                neutral_pair_rows=final_neutral_pairs,
                neutral_base_rows=final_neutral_bases,
                parent_tau=report.get("parent_tau"),
                rank_tie_epsilon=report.get("rank_tie_epsilon"),
            )
            if replay["strict_pair_rows"] != final_strict_pairs:
                raise DiagnosticContractError(f"strict pair metrics do not replay: {run_id}")
            if replay["neutral_pair_rows"] != final_neutral_pairs:
                raise DiagnosticContractError(f"neutral pair metrics do not replay: {run_id}")
            if replay["neutral_base_rows"] != final_neutral_bases:
                raise DiagnosticContractError(f"neutral base metrics do not replay: {run_id}")
        else:
            raise DiagnosticContractError(f"unsupported training status: {run_id}/{status}")

        if replay.get("run_id") != run_id:
            raise DiagnosticContractError(f"replayed run identity differs: {run_id}")
        for field in ("factor_profile", "neutral_profile", "run_pass"):
            if replay[field] != summary.get(field):
                raise DiagnosticContractError(f"replayed {field} differs: {run_id}")
        replayed.append(
            {
                "run_id": run_id,
                "training_status": status,
                "run_pass": bool(replay["run_pass"]),
                "factor_profile": replay["factor_profile"],
                "neutral_profile": replay["neutral_profile"],
            }
        )

    return {
        "schema_version": 1,
        "status": "verified",
        "registered_run_count": 30,
        "verified_run_count": len(replayed),
        "verified_unique_artifact_path_count": len(seen_paths),
        "all_raw_artifact_hashes_and_rows_verified": True,
        "all_fixed_final_gates_replayed": True,
        "algorithmic_failure_partial_scores_forbidden": True,
        "provenance_bound_to_checkpoint_registry": True,
        "canonical_symbolic_grid_sha256": symbolic_grid_sha256,
        "all_milestones_bound_to_canonical_symbolic_units": True,
        "replay_sha256": sha256_bytes(canonical_json_bytes(replayed)),
    }
