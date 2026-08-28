"""Locked Stage 4B confirmation evaluator over fresh L3 roots."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from switchdoor_stage4.data import read_jsonl

from .config import load_config, scientific_config_sha256
from .contracts import ContractError, ModelOutputError, canonical_json_bytes, file_sha256
from .evaluation import (
    _groups,
    _load_checkpoint,
    _predict,
    _predictor_metrics,
    _tensor,
    nearest_successor_reference,
)
from .freeze import validate_confirmation_freeze
from .model import build_predictor, build_readout
from .population import artifact_paths, require_confirmation_dataset

FAILED_NRMSE = 1_000_000.0


def _failed_predictor_support() -> dict[str, float]:
    return {
        "informative_absolute_nrmse": FAILED_NRMSE,
        "informative_rule_delta_nrmse": FAILED_NRMSE,
        "decoder_free_rule_assignment": 0.0,
        "neutral_absolute_nrmse": FAILED_NRMSE,
        "neutral_false_rule_contrast": FAILED_NRMSE,
        "predicted_rule_contrast": 0.0,
        "true_rule_contrast": 0.0,
        "five_action_successor_assignment": 0.0,
        "state_donor_assignment": 0.0,
    }


def _cell_gold(ordered: list[dict[str, Any]]) -> int:
    if [int(row["action_index"]) for row in ordered] != list(range(5)):
        raise ContractError("confirmation decision cell lacks the five registered actions")
    gold_actions = {str(row["gold_action"]) for row in ordered}
    if len(gold_actions) != 1:
        raise ContractError("confirmation decision cell has inconsistent gold")
    gold_action = next(iter(gold_actions))
    return next(int(row["action_index"]) for row in ordered if row["action"] == gold_action)


def _append_action(
    bucket: dict[str, list[float]],
    *,
    gold: int,
    chosen: int | None,
    scores: torch.Tensor | None,
) -> None:
    correct = float(chosen == gold) if chosen is not None else 0.0
    bucket["accuracy"].append(correct)
    if gold != 4:
        bucket["gold_move_accuracy"].append(correct)
        bucket["false_interact_rate_when_gold_move"].append(float(chosen == 4))
    if scores is not None:
        gold_score = float(scores[gold].detach().cpu())
        alternatives = [float(scores[index].detach().cpu()) for index in range(5) if index != gold]
        bucket["gold_minus_best_other_margin"].append(gold_score - max(alternatives))
        if gold != 4:
            bucket["gold_minus_interact_margin"].append(
                gold_score - float(scores[4].detach().cpu())
            )
    else:
        bucket["gold_minus_best_other_margin"].append(-FAILED_NRMSE)
        if gold != 4:
            bucket["gold_minus_interact_margin"].append(-FAILED_NRMSE)


def _summarize(bucket: dict[str, list[float]]) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for metric in (
        "accuracy",
        "gold_move_accuracy",
        "false_interact_rate_when_gold_move",
        "gold_minus_best_other_margin",
        "gold_minus_interact_margin",
    ):
        values = bucket.get(metric, [])
        if values:
            result[metric] = float(np.mean(values))
        elif "margin" in metric:
            result[metric] = -FAILED_NRMSE
        else:
            result[metric] = 0.0
    return result


def _readout_registry(
    freeze: dict[str, Any], device: torch.device
) -> list[tuple[dict[str, Any], torch.nn.Module]]:
    result = []
    for row in freeze["checkpoint_registry"]:
        if row["kind"] != "readout":
            continue
        checkpoint = _load_checkpoint(row["checkpoint_path_record"])
        model = build_readout(load_config()["readout_model"])
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval().to(device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        result.append((row, model))
    if len(result) != 12:
        raise ContractError("confirmation freeze does not contain 12 readout jobs")
    return result


def evaluate_confirmation(
    artifact_root: str | Path,
    *,
    freeze_receipt: str | Path,
    output_raw: str | Path,
    device: str,
) -> dict[str, Any]:
    destination = Path(output_raw)
    if destination.exists():
        raise ContractError("refusing to overwrite confirmation raw evaluation")
    require_confirmation_dataset(artifact_root)
    freeze = validate_confirmation_freeze(freeze_receipt, artifact_root=artifact_root)
    paths = artifact_paths(artifact_root)
    rows = read_jsonl(paths["transitions"] / "confirmation.jsonl")
    decision_cells = _groups(
        [row for row in rows if bool(row["decision"])],
        lambda row: (
            str(row["root_id"]),
            int(row["visual_twin"]),
            str(row["mapping"]),
            str(row["context_id"]),
        ),
    )
    if len(decision_cells) != 256 * 8:
        raise ContractError("fresh confirmation decision-cell denominator changed")
    by_root: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for key, cell in sorted(decision_cells.items()):
        by_root[key[0]].append(sorted(cell, key=lambda row: int(row["action_index"])))
    if len(by_root) != 256 or any(len(cells) != 8 for cells in by_root.values()):
        raise ContractError("fresh confirmation root/cell nesting changed")

    torch_device = torch.device(device)
    readouts = _readout_registry(freeze, torch_device)
    counts: Counter[str] = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:

        def emit(record: dict[str, Any]) -> None:
            handle.write(canonical_json_bytes(record) + b"\n")
            counts[str(record["record_type"])] += 1

        # T is seed-free as a successor source. Readout seed remains in each decision.
        for readout_row, readout in readouts:
            for root_id, cells in by_root.items():
                bucket: dict[str, list[float]] = defaultdict(list)
                failures = 0
                for ordered in cells:
                    gold = _cell_gold(ordered)
                    true_next = torch.stack(
                        [
                            _tensor(str(row["next_frame_id"]), artifact_root, torch_device)
                            for row in ordered
                        ]
                    )
                    robust = torch.tensor(
                        [float(row["robust_remaining_distance"]) for row in ordered]
                    )
                    exact = int(torch.argmax(torch.pow(0.95, robust)).item())
                    if exact != gold:
                        raise ContractError("exact one-step robust potential failed a fresh cell")
                    self_check = nearest_successor_reference(
                        true_next,
                        true_next,
                        [str(row["next_frame_id"]) for row in ordered],
                        robust,
                    )
                    if int(self_check["chosen_action_index"]) != gold:
                        raise ContractError("nearest-successor T self-check failed")
                    try:
                        with torch.inference_mode():
                            scores = readout(true_next)
                        if scores.shape != (5,) or not torch.isfinite(scores).all():
                            raise ModelOutputError("readout failed on true successors")
                        chosen = int(torch.argmax(scores).item())
                        _append_action(bucket, gold=gold, chosen=chosen, scores=scores)
                    except ModelOutputError:
                        failures += 1
                        _append_action(bucket, gold=gold, chosen=None, scores=None)
                emit(
                    {
                        "record_type": "true_next_readout",
                        "root_id": root_id,
                        "readout_role": readout_row["role"],
                        "readout_id": readout_row["readout_id"],
                        "readout_seed": readout_row["model_seed"],
                        "metrics": _summarize(bucket),
                        "model_output_failures": failures,
                        "valid": failures == 0,
                    }
                )

        predictor_rows = [
            row for row in freeze["checkpoint_registry"] if row["kind"] == "predictor"
        ]
        if len(predictor_rows) != 64:
            raise ContractError("confirmation freeze does not contain 64 predictor jobs")
        for predictor_row in predictor_rows:
            checkpoint = _load_checkpoint(predictor_row["checkpoint_path_record"])
            model = build_predictor(
                str(predictor_row["candidate_id"]), load_config()["predictor_model"]
            )
            model.load_state_dict(checkpoint["model_state"], strict=True)
            model.eval().to(torch_device)
            scale = float(checkpoint["residual_scale"])
            try:
                support = _predictor_metrics(checkpoint, rows, artifact_root, torch_device)
                support_roots = support["root_metrics"]
                support_failed = False
            except ModelOutputError:
                support_roots = {root_id: _failed_predictor_support() for root_id in by_root}
                support_failed = True
            for root_id in by_root:
                emit(
                    {
                        "record_type": "predictor_support",
                        "root_id": root_id,
                        "predictor_role": predictor_row["role"],
                        "candidate_id": predictor_row["candidate_id"],
                        "optimizer_recipe": checkpoint["job"]["optimizer_recipe"],
                        "arm_id": predictor_row["arm_id"],
                        "initialization_seed": predictor_row["initialization_seed"],
                        "order_seed": predictor_row["order_seed"],
                        "metrics": support_roots.get(root_id, {}),
                        "model_output_failures": int(support_failed),
                        "valid": not support_failed,
                    }
                )

            action_buckets: dict[tuple[str, int, str], dict[str, dict[str, list[float]]]] = {}
            privileged_by_root: dict[str, list[float]] = defaultdict(list)
            predictor_failures: Counter[str] = Counter()
            pipeline_failures: Counter[tuple[str, int, str, str]] = Counter()
            for root_id, cells in by_root.items():
                for ordered in cells:
                    gold = _cell_gold(ordered)
                    current = _tensor(
                        str(ordered[0]["current_frame_id"]), artifact_root, torch_device
                    )
                    currents = current.unsqueeze(0).expand(5, -1, -1)
                    actions = torch.arange(5, dtype=torch.long, device=torch_device)
                    mapping_rule = 0 if ordered[0]["mapping"] == "same_color" else 1
                    rule_id = mapping_rule if predictor_row["arm_id"] == "oracle_rule_jepa" else 2
                    rules = torch.full((5,), rule_id, dtype=torch.long, device=torch_device)
                    true_next = torch.stack(
                        [
                            _tensor(str(row["next_frame_id"]), artifact_root, torch_device)
                            for row in ordered
                        ]
                    )
                    robust = torch.tensor(
                        [float(row["robust_remaining_distance"]) for row in ordered]
                    )
                    predicted: torch.Tensor | None
                    try:
                        predicted = _predict(model, currents, actions, rules, scale)
                    except ModelOutputError:
                        predicted = None
                        predictor_failures[root_id] += 1
                    if predicted is None:
                        privileged_by_root[root_id].append(0.0)
                    else:
                        privileged = nearest_successor_reference(
                            predicted,
                            true_next,
                            [str(row["next_frame_id"]) for row in ordered],
                            robust,
                        )
                        privileged_by_root[root_id].append(
                            float(int(privileged["chosen_action_index"]) == gold)
                        )
                    for readout_row, readout in readouts:
                        key = (
                            str(readout_row["role"]),
                            int(readout_row["model_seed"]),
                            str(readout_row["readout_id"]),
                        )
                        per_readout = action_buckets.setdefault(
                            key, defaultdict(lambda: defaultdict(list))
                        )
                        if predicted is None:
                            pipeline_failures[(*key, root_id)] += 1
                            _append_action(
                                per_readout[root_id], gold=gold, chosen=None, scores=None
                            )
                            continue
                        try:
                            with torch.inference_mode():
                                scores = readout(predicted)
                            if scores.shape != (5,) or not torch.isfinite(scores).all():
                                raise ModelOutputError("readout failed on predicted successors")
                            _append_action(
                                per_readout[root_id],
                                gold=gold,
                                chosen=int(torch.argmax(scores).item()),
                                scores=scores,
                            )
                        except ModelOutputError:
                            pipeline_failures[(*key, root_id)] += 1
                            _append_action(
                                per_readout[root_id], gold=gold, chosen=None, scores=None
                            )
            for root_id in by_root:
                emit(
                    {
                        "record_type": "privileged_decision",
                        "root_id": root_id,
                        "predictor_role": predictor_row["role"],
                        "candidate_id": predictor_row["candidate_id"],
                        "arm_id": predictor_row["arm_id"],
                        "initialization_seed": predictor_row["initialization_seed"],
                        "order_seed": predictor_row["order_seed"],
                        "metrics": {"accuracy": float(np.mean(privileged_by_root[root_id]))},
                        "model_output_failures": int(predictor_failures[root_id]),
                        "valid": predictor_failures[root_id] == 0,
                        "privileged": True,
                    }
                )
            for (readout_role, readout_seed, readout_id), root_buckets in action_buckets.items():
                for root_id in by_root:
                    failures = int(
                        pipeline_failures[(readout_role, readout_seed, readout_id, root_id)]
                    )
                    emit(
                        {
                            "record_type": "pipeline_action",
                            "root_id": root_id,
                            "predictor_role": predictor_row["role"],
                            "candidate_id": predictor_row["candidate_id"],
                            "optimizer_recipe": checkpoint["job"]["optimizer_recipe"],
                            "arm_id": predictor_row["arm_id"],
                            "initialization_seed": predictor_row["initialization_seed"],
                            "order_seed": predictor_row["order_seed"],
                            "readout_role": readout_role,
                            "readout_id": readout_id,
                            "readout_seed": readout_seed,
                            "metrics": _summarize(root_buckets[root_id]),
                            "model_output_failures": failures,
                            "valid": failures == 0,
                        }
                    )

    expected = {
        "true_next_readout": 12 * 256,
        "predictor_support": 64 * 256,
        "privileged_decision": 64 * 256,
        "pipeline_action": 64 * 12 * 256,
    }
    if dict(counts) != expected:
        raise ContractError(f"confirmation raw denominator changed: {dict(counts)}")
    receipt = {
        "schema": "switchdoor-stage4b-confirmation-execution-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "freeze_receipt_sha256": file_sha256(freeze_receipt),
        "raw_sha256": file_sha256(destination),
        "record_counts": expected,
        "fresh_roots": 256,
        "decision_cells_per_root": 8,
        "device_record": device,
        "raw_artifacts_remain_server_internal": True,
    }
    receipt_path = artifact_paths(artifact_root)["audits"] / "confirmation_execution.json"
    if receipt_path.exists():
        raise ContractError("refusing to overwrite confirmation execution receipt")
    receipt_path.write_bytes(canonical_json_bytes(receipt) + b"\n")
    return receipt


__all__ = ["evaluate_confirmation"]
