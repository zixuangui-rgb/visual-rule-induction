"""Development evaluation and confirmation diagnostic primitives."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from switchdoor_stage4.data import data_paths as upstream_paths
from switchdoor_stage4.data import read_jsonl, require_dataset_receipt
from switchdoor_stage4.encoder import load_latent, require_latent_receipt

from .config import LEARNED_ARMS, load_config, scientific_config_sha256
from .contracts import ContractError, ModelOutputError, canonical_json_bytes, file_sha256
from .design import Job
from .model import DirectPolicy, build_predictor, build_readout


def _development_rows(upstream_artifact_root: str | Path) -> list[dict[str, Any]]:
    result = []
    for split in ("validation", "confirmation"):
        require_dataset_receipt(split, upstream_artifact_root)
        require_latent_receipt(split, upstream_artifact_root)
        result.extend(
            read_jsonl(upstream_paths(upstream_artifact_root)["transitions"] / f"{split}.jsonl")
        )
    if len(result) != (64 + 128) * 60:
        raise ContractError("development evaluation denominator changed")
    return result


def _groups(
    rows: list[dict[str, Any]], key: Callable[[dict[str, Any]], tuple[Any, ...]]
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    result: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def _load_checkpoint(path: str | Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ContractError(f"cannot load Stage 4B checkpoint: {path}") from exc
    if (
        not isinstance(value, dict)
        or value.get("protocol_id") != load_config()["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256()
        or not isinstance(value.get("job"), dict)
        or not isinstance(value.get("model_state"), dict)
        or not isinstance(value.get("training_lineage"), dict)
        or not isinstance(value.get("training_scales_sha256"), str)
        or len(value["training_scales_sha256"]) != 64
    ):
        raise ContractError("checkpoint is not bound to this Stage 4B protocol")
    return value


def _job_from_checkpoint(checkpoint: dict[str, Any]) -> Job:
    try:
        return Job(**checkpoint["job"])
    except (TypeError, KeyError) as exc:
        raise ContractError("checkpoint job contract is malformed") from exc


def _tensor(identity: str, root: str | Path, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(load_latent(identity, root)).to(device)


def _predict(
    model: torch.nn.Module,
    current: torch.Tensor,
    actions: torch.Tensor,
    rules: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    with torch.inference_mode():
        result = model.predict_next(current, actions, rules, scale)  # type: ignore[attr-defined]
    if result.shape != current.shape or not torch.isfinite(result).all():
        raise ModelOutputError("predictor produced an invalid successor latent")
    return result


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _rms(value: torch.Tensor) -> float:
    return float(torch.sqrt(value.float().square().mean()).detach().cpu())


def _predictor_metrics(
    checkpoint: dict[str, Any],
    rows: list[dict[str, Any]],
    latent_root: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    job = _job_from_checkpoint(checkpoint)
    if job.kind != "predictor" or job.candidate_id is None or job.arm_id not in LEARNED_ARMS:
        raise ContractError("predictor evaluation received a non-predictor checkpoint")
    model = build_predictor(job.candidate_id, load_config()["predictor_model"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device)
    residual_scale = float(checkpoint["residual_scale"])
    delta_scale = float(checkpoint["rule_delta_scale"])
    rule_for_mapping = {"same_color": 0, "cross_color": 1}
    per_root: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    pair_groups = _groups(rows, lambda row: (str(row["pair_id"]),))
    for pair in pair_groups.values():
        if len(pair) != 2:
            raise ContractError("development rule pair is incomplete")
        ordered = sorted(pair, key=lambda row: 0 if row["mapping"] == "same_color" else 1)
        current = _tensor(str(ordered[0]["current_frame_id"]), latent_root, device)
        currents = current.unsqueeze(0).expand(2, -1, -1)
        actions = torch.tensor(
            [int(row["action_index"]) for row in ordered], dtype=torch.long, device=device
        )
        rules = torch.tensor(
            [
                rule_for_mapping[str(row["mapping"])] if job.arm_id == "oracle_rule_jepa" else 2
                for row in ordered
            ],
            dtype=torch.long,
            device=device,
        )
        future = torch.stack(
            [_tensor(str(row["next_frame_id"]), latent_root, device) for row in ordered]
        )
        predicted = _predict(model, currents, actions, rules, residual_scale)
        root_id = str(ordered[0]["root_id"])
        absolute = [_rms(predicted[index] - future[index]) / residual_scale for index in range(2)]
        informative = bool(ordered[0]["informative_rule_twin"])
        bucket = "informative" if informative else "neutral"
        per_root[root_id][f"{bucket}_absolute_nrmse"].extend(absolute)
        predicted_delta = predicted[0] - predicted[1]
        true_delta = future[0] - future[1]
        if informative:
            per_root[root_id]["informative_rule_delta_nrmse"].append(
                _rms(predicted_delta - true_delta) / delta_scale
            )
            per_root[root_id]["predicted_rule_contrast"].append(_rms(predicted_delta) / delta_scale)
            per_root[root_id]["true_rule_contrast"].append(_rms(true_delta) / delta_scale)
            d00 = _rms(predicted[0] - future[0])
            d01 = _rms(predicted[0] - future[1])
            d11 = _rms(predicted[1] - future[1])
            d10 = _rms(predicted[1] - future[0])
            per_root[root_id]["decoder_free_rule_assignment"].append(float(d00 < d01 and d11 < d10))
        else:
            per_root[root_id]["neutral_false_rule_contrast"].append(
                _rms(predicted_delta) / delta_scale
            )

    decision_groups = _groups(
        [row for row in rows if bool(row["decision"])],
        lambda row: (
            str(row["root_id"]),
            int(row["visual_twin"]),
            str(row["mapping"]),
            str(row["context_id"]),
        ),
    )
    for key, cell in decision_groups.items():
        ordered = sorted(cell, key=lambda row: int(row["action_index"]))
        if len(ordered) != 5:
            raise ContractError("development decision cell is incomplete")
        current = _tensor(str(ordered[0]["current_frame_id"]), latent_root, device)
        currents = current.unsqueeze(0).expand(5, -1, -1)
        actions = torch.arange(5, dtype=torch.long, device=device)
        mapping_rule = rule_for_mapping[str(ordered[0]["mapping"])]
        rules = torch.full(
            (5,),
            mapping_rule if job.arm_id == "oracle_rule_jepa" else 2,
            dtype=torch.long,
            device=device,
        )
        future = torch.stack(
            [_tensor(str(row["next_frame_id"]), latent_root, device) for row in ordered]
        )
        predicted = _predict(model, currents, actions, rules, residual_scale)
        distances = (predicted[:, None] - future[None]).float().square().mean(dim=(2, 3))
        identities = [str(row["next_frame_id"]) for row in ordered]
        assigned = []
        for action_index, identity in enumerate(identities):
            alternatives = [index for index, other in enumerate(identities) if other != identity]
            assigned.append(
                bool(
                    alternatives
                    and distances[action_index, action_index]
                    < distances[action_index, alternatives].min()
                )
            )
        per_root[key[0]]["five_action_successor_assignment"].append(float(all(assigned)))

    state_groups = _groups(
        [row for row in rows if str(row["role"]) == "door_state"],
        lambda row: (
            str(row["root_id"]),
            int(row["visual_twin"]),
            str(row["mapping"]),
        ),
    )
    for key, rows_for_state in state_groups.items():
        if len(rows_for_state) != 2:
            raise ContractError("door-state donor pair is incomplete")
        ordered = sorted(rows_for_state, key=lambda row: str(row["context_id"]))
        current = torch.stack(
            [_tensor(str(row["current_frame_id"]), latent_root, device) for row in ordered]
        )
        future = torch.stack(
            [_tensor(str(row["next_frame_id"]), latent_root, device) for row in ordered]
        )
        actions = torch.tensor(
            [int(row["action_index"]) for row in ordered], dtype=torch.long, device=device
        )
        mapping_rule = rule_for_mapping[str(ordered[0]["mapping"])]
        rules = torch.full(
            (2,),
            mapping_rule if job.arm_id == "oracle_rule_jepa" else 2,
            dtype=torch.long,
            device=device,
        )
        predicted = _predict(model, current, actions, rules, residual_scale)
        distances = (predicted[:, None] - future[None]).float().square().mean(dim=(2, 3))
        per_root[key[0]]["state_donor_assignment"].append(
            float(distances[0, 0] < distances[0, 1] and distances[1, 1] < distances[1, 0])
        )

    root_metrics = {
        root_id: {metric: _mean(values) for metric, values in metrics.items()}
        for root_id, metrics in per_root.items()
    }
    all_metrics = sorted({metric for metrics in root_metrics.values() for metric in metrics})
    aggregate = {
        metric: _mean([metrics[metric] for metrics in root_metrics.values() if metric in metrics])
        for metric in all_metrics
    }
    return {
        "kind": "predictor",
        "candidate_id": job.candidate_id,
        "arm_id": job.arm_id,
        "optimizer_recipe": job.optimizer_recipe,
        "initialization_seed": job.initialization_seed,
        "order_seed": job.order_seed,
        "root_count": len(root_metrics),
        "aggregate": aggregate,
        "root_metrics": root_metrics,
    }


def _readout_metrics(
    checkpoint: dict[str, Any],
    rows: list[dict[str, Any]],
    latent_root: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    job = _job_from_checkpoint(checkpoint)
    if job.kind != "readout" or job.readout_id is None:
        raise ContractError("readout evaluation received a non-readout checkpoint")
    model = build_readout(load_config()["readout_model"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    cells = _groups(
        [row for row in rows if bool(row["decision"])],
        lambda row: (
            str(row["root_id"]),
            int(row["visual_twin"]),
            str(row["mapping"]),
            str(row["context_id"]),
        ),
    )
    per_root: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for key, cell in cells.items():
        ordered = sorted(cell, key=lambda row: int(row["action_index"]))
        future = torch.stack(
            [_tensor(str(row["next_frame_id"]), latent_root, device) for row in ordered]
        )
        with torch.inference_mode():
            scores = model(future)
        if scores.shape != (5,) or not torch.isfinite(scores).all():
            raise ModelOutputError("readout produced invalid five-action scores")
        gold_action = str(ordered[0]["gold_action"])
        gold = next(int(row["action_index"]) for row in ordered if row["action"] == gold_action)
        chosen = int(torch.argmax(scores).item())
        correct = float(chosen == gold)
        per_root[key[0]]["real_next_first_action_accuracy"].append(correct)
        if gold != 4:
            per_root[key[0]]["gold_move_accuracy"].append(correct)
            per_root[key[0]]["false_interact_rate_when_gold_move"].append(float(chosen == 4))
        gold_score = float(scores[gold].detach().cpu())
        alternatives = [float(scores[index].detach().cpu()) for index in range(5) if index != gold]
        per_root[key[0]]["gold_minus_best_other_margin"].append(gold_score - max(alternatives))
        if gold != 4:
            per_root[key[0]]["gold_minus_interact_margin"].append(
                gold_score - float(scores[4].detach().cpu())
            )
    root_metrics = {
        root_id: {metric: _mean(values) for metric, values in metrics.items()}
        for root_id, metrics in per_root.items()
    }
    all_metrics = sorted({metric for metrics in root_metrics.values() for metric in metrics})
    return {
        "kind": "readout",
        "readout_id": job.readout_id,
        "model_seed": job.model_seed,
        "root_count": len(root_metrics),
        "aggregate": {
            metric: _mean(
                [metrics[metric] for metrics in root_metrics.values() if metric in metrics]
            )
            for metric in all_metrics
        },
        "root_metrics": root_metrics,
    }


def _policy_metrics(
    checkpoint: dict[str, Any],
    rows: list[dict[str, Any]],
    latent_root: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    job = _job_from_checkpoint(checkpoint)
    if job.kind != "direct_policy" or job.arm_id not in {
        "oracle_rule_policy",
        "rule_blind_policy",
    }:
        raise ContractError("policy evaluation received a non-policy checkpoint")
    model = DirectPolicy(load_config()["predictor_model"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().to(device)
    cells = _groups(
        [row for row in rows if bool(row["decision"])],
        lambda row: (
            str(row["root_id"]),
            int(row["visual_twin"]),
            str(row["mapping"]),
            str(row["context_id"]),
        ),
    )
    per_root: dict[str, list[float]] = defaultdict(list)
    for key, cell in cells.items():
        ordered = sorted(cell, key=lambda row: int(row["action_index"]))
        current = _tensor(str(ordered[0]["current_frame_id"]), latent_root, device).unsqueeze(0)
        rule = 0 if ordered[0]["mapping"] == "same_color" else 1
        if job.arm_id == "rule_blind_policy":
            rule = 2
        with torch.inference_mode():
            logits = model(current, torch.tensor([rule], dtype=torch.long, device=device))
        if logits.shape != (1, 5) or not torch.isfinite(logits).all():
            raise ModelOutputError("direct policy produced invalid logits")
        gold_action = str(ordered[0]["gold_action"])
        gold = next(int(row["action_index"]) for row in ordered if row["action"] == gold_action)
        per_root[key[0]].append(float(int(torch.argmax(logits[0]).item()) == gold))
    root_metrics = {root_id: _mean(values) for root_id, values in per_root.items()}
    return {
        "kind": "direct_policy",
        "arm_id": job.arm_id,
        "model_seed": job.model_seed,
        "root_count": len(per_root),
        "aggregate": {"first_action_accuracy": _mean(list(root_metrics.values()))},
        "root_metrics": {
            root_id: {"first_action_accuracy": value} for root_id, value in root_metrics.items()
        },
        "diagnostic_only": True,
    }


def evaluate_development_checkpoint(
    checkpoint_path: str | Path,
    *,
    upstream_artifact_root: str | Path,
    output_path: str | Path,
    device: str,
) -> dict[str, Any]:
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("refusing to overwrite development metrics")
    checkpoint = _load_checkpoint(checkpoint_path)
    rows = _development_rows(upstream_artifact_root)
    torch_device = torch.device(device)
    job = _job_from_checkpoint(checkpoint)
    if job.kind == "predictor":
        metrics = _predictor_metrics(checkpoint, rows, upstream_artifact_root, torch_device)
    elif job.kind == "readout":
        metrics = _readout_metrics(checkpoint, rows, upstream_artifact_root, torch_device)
    elif job.kind == "direct_policy":
        metrics = _policy_metrics(checkpoint, rows, upstream_artifact_root, torch_device)
    else:
        raise ContractError(f"unknown checkpoint job kind: {job.kind}")
    result = {
        "schema": "switchdoor-stage4b-development-metrics-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "job_id": job.job_id,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "weight_mode": str(checkpoint["weight_mode"]),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
        "training_scales_sha256": checkpoint["training_scales_sha256"],
        "training_lineage": checkpoint["training_lineage"],
        "development_splits": ["validation", "exposed_confirmation"],
        "development_input_receipts": {
            split: {
                "dataset_sha256": file_sha256(
                    upstream_paths(upstream_artifact_root)["audits"] / f"dataset_{split}.json"
                ),
                "latent_sha256": file_sha256(
                    upstream_paths(upstream_artifact_root)["audits"] / f"latent_cache_{split}.json"
                ),
            }
            for split in ("validation", "confirmation")
        },
        "confirmation_data_used": False,
        "metrics": metrics,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(canonical_json_bytes(result) + b"\n")
    return result


def nearest_successor_reference(
    predicted: torch.Tensor,
    true_next: torch.Tensor,
    class_ids: list[str] | tuple[str, ...],
    robust_distances: torch.Tensor,
) -> dict[str, Any]:
    """Evaluator-private oracle projection; never imported by training or selection."""

    if predicted.shape != (5, 49, 768) or true_next.shape != predicted.shape:
        raise ContractError("nearest-successor diagnostic requires two [5,49,768] tensors")
    if len(class_ids) != 5 or robust_distances.shape != (5,):
        raise ContractError("nearest-successor class metadata has the wrong shape")
    representatives: list[int] = []
    for index, identity in enumerate(class_ids):
        if identity not in class_ids[:index]:
            representatives.append(index)
    rep_tensor = true_next[representatives]
    costs = (predicted[:, None] - rep_tensor[None]).float().square().mean(dim=(2, 3))
    assigned_rep_positions = torch.argmin(costs, dim=1).tolist()
    assigned_indices = [representatives[int(position)] for position in assigned_rep_positions]
    scores = torch.tensor(
        [-float(robust_distances[index]) for index in assigned_indices], dtype=torch.float32
    )
    return {
        "assigned_class_indices": assigned_indices,
        "chosen_action_index": int(torch.argmax(scores).item()),
        "scores": [float(value) for value in scores.tolist()],
        "privileged": True,
    }


__all__ = ["evaluate_development_checkpoint", "nearest_successor_reference"]
