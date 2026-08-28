"""Frozen evaluation of latent mechanisms, first actions, ceilings and 1-NN."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import LEARNED_ARMS, load_config, scientific_config_sha256
from .contracts import ContractError, ModelOutputError, canonical_json_bytes
from .data import data_paths, read_jsonl, require_dataset_receipt
from .encoder import load_latent, require_latent_receipt
from .freeze import create_confirmation_execution_receipt, validate_freeze_receipt
from .model import ACTION_COUNT, RuleConditionedActionPredictor, StateValue
from .planner import BoundLatentSuccessor, choose_first_action, freeze_module


def _load_models(
    artifact_root: str | Path,
    seed: int,
    arm_id: str,
    device: torch.device,
) -> tuple[RuleConditionedActionPredictor, StateValue, float]:
    config = load_config()
    seed_dir = data_paths(artifact_root)["checkpoints"] / f"seed_{seed}"
    predictor_payload = torch.load(
        seed_dir / f"{arm_id}.pt", map_location="cpu", weights_only=True
    )
    value_payload = torch.load(seed_dir / "value.pt", map_location="cpu", weights_only=True)
    for payload, kind in ((predictor_payload, "predictor"), (value_payload, "value")):
        if (
            payload.get("protocol_id") != config["protocol_id"]
            or payload.get("scientific_config_sha256") != scientific_config_sha256()
            or payload.get("kind") != kind
            or int(payload.get("seed", -1)) != seed
        ):
            raise ContractError(f"{kind} checkpoint binding is invalid")
    if predictor_payload.get("arm_id") != arm_id:
        raise ContractError("predictor checkpoint is bound to a different arm")
    predictor = RuleConditionedActionPredictor(config["predictor"])
    predictor.load_state_dict(predictor_payload["model_state"], strict=True)
    value = StateValue(config["predictor"])
    value.load_state_dict(value_payload["model_state"], strict=True)
    predictor.to(device)
    value.to(device)
    freeze_module(predictor)
    freeze_module(value)
    scale = float(predictor_payload["residual_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ContractError("checkpoint residual scale is invalid")
    return predictor, value, scale


def _tensor(frame_id: str, artifact_root: str | Path, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(load_latent(frame_id, artifact_root)).to(device).float()


def _mse(left: torch.Tensor, right: torch.Tensor) -> float:
    value = (left.float() - right.float()).square().mean()
    if not torch.isfinite(value):
        raise ModelOutputError("model latent comparison is non-finite")
    return float(value.detach().cpu())


def _rms(left: torch.Tensor, right: torch.Tensor, scale: float) -> float:
    return float(np.sqrt(_mse(left, right)) / scale)


def _rule_pair_record(
    pair: list[dict[str, Any]],
    predictor: RuleConditionedActionPredictor,
    *,
    arm_id: str,
    seed: int,
    scale: float,
    artifact_root: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    by_mapping = {str(row["mapping"]): row for row in pair}
    same = by_mapping["same_color"]
    cross = by_mapping["cross_color"]
    current = _tensor(str(same["current_frame_id"]), artifact_root, device).unsqueeze(0)
    actions = torch.tensor(
        [int(same["action_index"]), int(cross["action_index"])], device=device
    )
    rules = torch.tensor(
        [0, 1] if arm_id == "oracle_rule_jepa" else [2, 2], device=device
    )
    with torch.inference_mode():
        predicted = predictor.predict_next(current.expand(2, -1, -1), actions, rules, scale)
    if predicted.shape != current.expand(2, -1, -1).shape:
        raise ContractError("predictor changed the registered rule-pair latent shape")
    if not torch.isfinite(predicted).all():
        raise ModelOutputError("predictor produced a non-finite rule-pair latent")
    true_same = _tensor(str(same["next_frame_id"]), artifact_root, device)
    true_cross = _tensor(str(cross["next_frame_id"]), artifact_root, device)
    costs = {
        "same_to_same": _mse(predicted[0], true_same),
        "same_to_cross": _mse(predicted[0], true_cross),
        "cross_to_same": _mse(predicted[1], true_same),
        "cross_to_cross": _mse(predicted[1], true_cross),
    }
    informative = bool(same["informative_rule_twin"])
    assignment = None
    if informative:
        assignment = (
            costs["same_to_same"] < costs["same_to_cross"]
            and costs["cross_to_cross"] < costs["cross_to_same"]
        )
    return {
        "record_type": "rule_pair",
        "root_id": same["root_id"],
        "level_id": same["level_id"],
        "seed": seed,
        "arm_id": arm_id,
        "pair_id": same["pair_id"],
        "role": same["role"],
        "transition_kind": same["transition_kind"],
        "informative": informative,
        "strict_bidirectional_assignment": assignment,
        "predicted_rule_contrast_over_residual_scale": _rms(predicted[0], predicted[1], scale),
        "true_rule_contrast_over_residual_scale": _rms(true_same, true_cross, scale),
        "correct_target_nrmse": float(
            np.mean((_rms(predicted[0], true_same, scale), _rms(predicted[1], true_cross, scale)))
        ),
        "copy_current_target_nrmse": float(
            np.mean((_rms(current[0], true_same, scale), _rms(current[0], true_cross, scale)))
        ),
        "costs": costs,
        "valid": True,
    }


def _state_pair_records(
    rows: list[dict[str, Any]],
    predictor: RuleConditionedActionPredictor,
    *,
    arm_id: str,
    seed: int,
    scale: float,
    artifact_root: str | Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        context = str(row["context_id"])
        if not context.endswith("door_closed_approach") and not context.endswith(
            "door_open_approach"
        ):
            continue
        color = context.split("_", maxsplit=1)[0]
        state = "open" if "_open_" in context else "closed"
        groups[
            (str(row["root_id"]), int(row["visual_twin"]), str(row["mapping"]), color)
        ][state] = row
    result = []
    for key, pair in groups.items():
        if set(pair) != {"closed", "open"}:
            raise ContractError("door-state donor pair is incomplete")
        closed, opened = pair["closed"], pair["open"]
        base = {
            "record_type": "state_pair",
            "root_id": key[0],
            "seed": seed,
            "arm_id": arm_id,
            "visual_twin": key[1],
            "mapping": key[2],
            "door_color": key[3],
        }
        try:
            currents = torch.stack(
                [
                    _tensor(str(closed["current_frame_id"]), artifact_root, device),
                    _tensor(str(opened["current_frame_id"]), artifact_root, device),
                ]
            )
            actions = torch.tensor(
                [int(closed["action_index"]), int(opened["action_index"])], device=device
            )
            mapping_id = 0 if closed["mapping"] == "same_color" else 1
            rule_id = mapping_id if arm_id == "oracle_rule_jepa" else 2
            rules = torch.full((2,), rule_id, device=device, dtype=torch.long)
            with torch.inference_mode():
                predicted = predictor.predict_next(currents, actions, rules, scale)
            if predicted.shape != currents.shape:
                raise ContractError("predictor changed the registered state-pair latent shape")
            if not torch.isfinite(predicted).all():
                raise ModelOutputError("predictor produced a non-finite state-pair latent")
            targets = torch.stack(
                [
                    _tensor(str(closed["next_frame_id"]), artifact_root, device),
                    _tensor(str(opened["next_frame_id"]), artifact_root, device),
                ]
            )
            costs = {
                "closed_to_closed": _mse(predicted[0], targets[0]),
                "closed_to_open": _mse(predicted[0], targets[1]),
                "open_to_closed": _mse(predicted[1], targets[0]),
                "open_to_open": _mse(predicted[1], targets[1]),
            }
            result.append(
                base
                | {
                    "strict_bidirectional_assignment": (
                        costs["closed_to_closed"] < costs["closed_to_open"]
                        and costs["open_to_open"] < costs["open_to_closed"]
                    ),
                    "costs": costs,
                    "valid": True,
                }
            )
        except ModelOutputError as exc:
            result.append(
                base
                | {
                    "strict_bidirectional_assignment": False,
                    "valid": False,
                    "model_error": type(exc).__name__,
                }
            )
    return result


def _exact_reference_index(ordered: list[dict[str, Any]]) -> int:
    scores = torch.tensor(
        [
            float(load_config()["value"]["gamma"])
            ** int(row["robust_remaining_distance"])
            for row in ordered
        ]
    )
    if scores.shape != (ACTION_COUNT,) or not torch.isfinite(scores).all():
        raise ContractError("exact robust-potential reference is malformed")
    return int(torch.argmax(scores).item())


def _decision_record(
    cell: list[dict[str, Any]],
    predictor: RuleConditionedActionPredictor,
    value: StateValue,
    *,
    arm_id: str,
    seed: int,
    scale: float,
    artifact_root: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    ordered = sorted(cell, key=lambda row: int(row["action_index"]))
    if [int(row["action_index"]) for row in ordered] != list(range(ACTION_COUNT)):
        raise ContractError("decision cell does not contain the five registered actions")
    current_ids = {str(row["current_frame_id"]) for row in ordered}
    golds = {str(row["gold_action"]) for row in ordered}
    if len(current_ids) != 1 or len(golds) != 1:
        raise ContractError("decision cell current observation or gold action is inconsistent")
    mapping_id = 0 if ordered[0]["mapping"] == "same_color" else 1
    rule_id = mapping_id if arm_id == "oracle_rule_jepa" else 2
    current = _tensor(next(iter(current_ids)), artifact_root, device).unsqueeze(0)
    successor = BoundLatentSuccessor(
        predictor,
        current,
        rule_id,
        residual_scale=scale,
    )
    decision = choose_first_action(successor, value)
    if successor.calls != ACTION_COUNT:
        raise ContractError("planner did not call the predictor for all five actions")
    true_next = torch.stack(
        [_tensor(str(row["next_frame_id"]), artifact_root, device) for row in ordered]
    )
    with torch.inference_mode():
        real_scores = value(true_next)
        copy_scores = value(current.expand(ACTION_COUNT, -1, -1))
    for label, scores in (("real-next", real_scores), ("copy-current", copy_scores)):
        if scores.shape != (ACTION_COUNT,):
            raise ContractError(f"{label} Value reference changed its registered shape")
        if not torch.isfinite(scores).all():
            raise ModelOutputError(f"{label} Value reference produced a non-finite score")
    exact_chosen = _exact_reference_index(ordered)
    gold_index = next(
        int(row["action_index"]) for row in ordered if row["action"] == next(iter(golds))
    )
    if exact_chosen != gold_index:
        raise ContractError("exact reference does not reproduce the registered unique gold action")
    predicted = decision.successor_latents
    if predicted.shape != true_next.shape or not torch.isfinite(predicted).all():
        raise ContractError("planner did not return five registered successor latents")
    costs = (predicted[:, None].float() - true_next[None].float()).square().mean(dim=(2, 3))
    next_ids = [str(row["next_frame_id"]) for row in ordered]
    action_assignment = []
    for action_index, identity in enumerate(next_ids):
        alternatives = [index for index, other in enumerate(next_ids) if other != identity]
        if not alternatives:
            raise ContractError("decision cell has no distinct successor classes")
        action_assignment.append(
            bool(costs[action_index, action_index] < costs[action_index, alternatives].min())
        )
    mean_successor_nrmse = float(
        np.mean(
            [
                _rms(predicted[index], true_next[index], scale)
                for index in range(ACTION_COUNT)
            ]
        )
    )
    copy_current_nrmse = float(
        np.mean(
            [
                _rms(current[0], true_next[index], scale)
                for index in range(ACTION_COUNT)
            ]
        )
    )
    return {
        "record_type": "decision",
        "root_id": ordered[0]["root_id"],
        "level_id": ordered[0]["level_id"],
        "seed": seed,
        "arm_id": arm_id,
        "visual_twin": int(ordered[0]["visual_twin"]),
        "mapping": ordered[0]["mapping"],
        "context_id": ordered[0]["context_id"],
        "gold_action_index": gold_index,
        "chosen_action_index": decision.chosen_action_index,
        "real_next_ceiling_action_index": int(torch.argmax(real_scores).item()),
        "copy_current_action_index": int(torch.argmax(copy_scores).item()),
        "exact_reference_action_index": exact_chosen,
        "scores": list(decision.scores),
        "real_next_scores": [float(item) for item in real_scores.detach().cpu().tolist()],
        "predictor_receipts": list(decision.predictor_receipts),
        "five_action_successor_class_assignment": bool(all(action_assignment)),
        "mean_successor_nrmse": mean_successor_nrmse,
        "copy_current_successor_nrmse": copy_current_nrmse,
        "valid": True,
    }


class MeanPooledOneNN:
    """Input-matched 1-NN; the 1.1-GiB donor bank remains on CPU."""

    def __init__(self, artifact_root: str | Path, device: torch.device) -> None:
        self.artifact_root = Path(artifact_root)
        self.device = torch.device("cpu")
        rows = read_jsonl(data_paths(artifact_root)["transitions"] / "train.jsonl")
        self.groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            self.groups[(int(row["action_index"]), str(row["mapping"]))].append(row)
        self.cache: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _group(self, key: tuple[int, str]) -> tuple[torch.Tensor, torch.Tensor]:
        if key not in self.cache:
            currents = []
            residuals = []
            for row in self.groups[key]:
                current = _tensor(str(row["current_frame_id"]), self.artifact_root, self.device)
                target = _tensor(str(row["next_frame_id"]), self.artifact_root, self.device)
                currents.append(current.mean(dim=0))
                residuals.append((target - current).to(torch.float16))
            if not currents:
                raise ContractError(f"1-NN donor group is empty: {key}")
            self.cache[key] = (torch.stack(currents), torch.stack(residuals))
        return self.cache[key]

    def predict(self, current: torch.Tensor, action_index: int, mapping: str) -> torch.Tensor:
        donors, residuals = self._group((action_index, mapping))
        query = current.mean(dim=0)
        distances = (donors - query).square().mean(dim=1)
        index = int(torch.argmin(distances).item())
        return current + residuals[index].float()


def _one_nn_records(
    decision_cells: dict[tuple[str, int, str, str], list[dict[str, Any]]],
    artifact_root: str | Path,
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    config = load_config()
    index = MeanPooledOneNN(artifact_root, device)
    values = {}
    for seed in config["training"]["seeds"]:
        _predictor, value, scale = _load_models(
            artifact_root, int(seed), "oracle_rule_jepa", device
        )
        values[int(seed)] = (value, scale)
    result = []
    for cell_key, cell in decision_cells.items():
        ordered = sorted(cell, key=lambda row: int(row["action_index"]))
        current = _tensor(
            str(ordered[0]["current_frame_id"]), artifact_root, torch.device("cpu")
        )
        predicted = torch.stack(
            [
                index.predict(current, int(row["action_index"]), str(row["mapping"]))
                for row in ordered
            ]
        )
        true_next = torch.stack(
            [
                _tensor(str(row["next_frame_id"]), artifact_root, torch.device("cpu"))
                for row in ordered
            ]
        )
        for seed in config["training"]["seeds"]:
            value, scale = values[int(seed)]
            mean_nrmse = float(
                np.mean(
                    [
                        _rms(predicted[index], true_next[index], scale)
                        for index in range(ACTION_COUNT)
                    ]
                )
            )
            gold = next(
                int(row["action_index"])
                for row in ordered
                if row["action"] == row["gold_action"]
            )
            base = {
                "record_type": "reference_decision",
                "reference_id": "mean_pooled_input_matched_1nn_residual",
                "root_id": cell_key[0],
                "visual_twin": cell_key[1],
                "mapping": cell_key[2],
                "context_id": cell_key[3],
                "seed": int(seed),
                "gold_action_index": gold,
                "mean_successor_nrmse": mean_nrmse,
            }
            with torch.inference_mode():
                scores = value(predicted.to(device))
            if scores.shape != (ACTION_COUNT,):
                raise ContractError("1-NN Value reference changed its registered shape")
            if not torch.isfinite(scores).all():
                result.append(
                    base
                    | {
                        "chosen_action_index": None,
                        "valid": False,
                        "model_error": "ModelOutputError",
                    }
                )
            else:
                result.append(
                    base
                    | {
                        "chosen_action_index": int(torch.argmax(scores).item()),
                        "valid": True,
                    }
                )
    return result


def evaluate_split(
    split: str,
    artifact_root: str | Path,
    *,
    device: str,
    freeze_receipt: str | Path | None = None,
) -> dict[str, Any]:
    if split not in {"validation", "confirmation"}:
        raise ContractError("evaluation split must be validation or confirmation")
    if split == "confirmation":
        if freeze_receipt is None:
            raise ContractError("confirmation evaluation requires the freeze receipt")
        validate_freeze_receipt(
            freeze_receipt,
            artifact_root=artifact_root,
            require_checkpoints=True,
        )
    config = load_config()
    paths = data_paths(artifact_root)
    require_dataset_receipt(split, artifact_root)
    require_latent_receipt(split, artifact_root)
    require_dataset_receipt("train", artifact_root)
    require_latent_receipt("train", artifact_root)
    rows = read_jsonl(paths["transitions"] / f"{split}.jsonl")
    expected = int(config["fixed_denominator"]["transition_rows"][split])
    if len(rows) != expected:
        raise ContractError(f"{split} transition denominator changed")
    output = paths["results"] / f"{split}_raw.jsonl"
    if output.exists():
        raise ContractError(f"refusing to overwrite {split} raw evaluation")
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    decision_cells: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pairs[str(row["pair_id"])].append(row)
        if bool(row["decision"]):
            decision_cells[
                (
                    str(row["root_id"]),
                    int(row["visual_twin"]),
                    str(row["mapping"]),
                    str(row["context_id"]),
                )
            ].append(row)
    level_counts = config["population"]["level_counts"][split]
    expected_cells = (int(level_counts["L2"]) + int(level_counts["L3"])) * 8
    if len(decision_cells) != expected_cells:
        raise ContractError(f"{split} decision-cell denominator changed")

    torch_device = torch.device(device)
    raw: list[dict[str, Any]] = []
    for seed in config["training"]["seeds"]:
        for arm_id in LEARNED_ARMS:
            predictor, value, scale = _load_models(
                artifact_root, int(seed), arm_id, torch_device
            )
            for pair in pairs.values():
                try:
                    raw.append(
                        _rule_pair_record(
                            pair,
                            predictor,
                            arm_id=arm_id,
                            seed=int(seed),
                            scale=scale,
                            artifact_root=artifact_root,
                            device=torch_device,
                        )
                    )
                except ModelOutputError as exc:
                    exemplar = pair[0]
                    raw.append(
                        {
                            "record_type": "rule_pair",
                            "root_id": exemplar["root_id"],
                            "seed": int(seed),
                            "arm_id": arm_id,
                            "pair_id": exemplar["pair_id"],
                            "informative": bool(exemplar["informative_rule_twin"]),
                            "valid": False,
                            "model_error": type(exc).__name__,
                        }
                    )
            raw.extend(
                _state_pair_records(
                    rows,
                    predictor,
                    arm_id=arm_id,
                    seed=int(seed),
                    scale=scale,
                    artifact_root=artifact_root,
                    device=torch_device,
                )
            )
            for cell in decision_cells.values():
                try:
                    raw.append(
                        _decision_record(
                            cell,
                            predictor,
                            value,
                            arm_id=arm_id,
                            seed=int(seed),
                            scale=scale,
                            artifact_root=artifact_root,
                            device=torch_device,
                        )
                    )
                except ModelOutputError as exc:
                    exemplar = cell[0]
                    ordered = sorted(cell, key=lambda row: int(row["action_index"]))
                    gold_index = next(
                        int(row["action_index"])
                        for row in ordered
                        if row["action"] == row["gold_action"]
                    )
                    exact_index = _exact_reference_index(ordered)
                    if exact_index != gold_index:
                        raise ContractError(
                            "exact reference does not reproduce the registered unique gold action"
                        )
                    try:
                        true_next = torch.stack(
                            [
                                _tensor(
                                    str(row["next_frame_id"]), artifact_root, torch_device
                                )
                                for row in ordered
                            ]
                        )
                        with torch.inference_mode():
                            real_next_scores = value(true_next)
                        if real_next_scores.shape != (ACTION_COUNT,):
                            raise ContractError(
                                "real-next Value reference changed its registered shape"
                            )
                        if not torch.isfinite(real_next_scores).all():
                            raise ModelOutputError("real-next Value reference is non-finite")
                        real_next_index = int(torch.argmax(real_next_scores).item())
                    except ModelOutputError:
                        real_next_index = None
                    raw.append(
                        {
                            "record_type": "decision",
                            "root_id": exemplar["root_id"],
                            "level_id": exemplar["level_id"],
                            "seed": int(seed),
                            "arm_id": arm_id,
                            "visual_twin": exemplar["visual_twin"],
                            "mapping": exemplar["mapping"],
                            "context_id": exemplar["context_id"],
                            "gold_action_index": gold_index,
                            "chosen_action_index": None,
                            "real_next_ceiling_action_index": real_next_index,
                            "exact_reference_action_index": exact_index,
                            "five_action_successor_class_assignment": False,
                            "valid": False,
                            "model_error": type(exc).__name__,
                        }
                    )
    raw.extend(
        _one_nn_records(
            decision_cells,
            artifact_root,
            device=torch_device,
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"\n".join(canonical_json_bytes(row) for row in raw) + b"\n")
    result = {
        "protocol_id": config["protocol_id"],
        "split": split,
        "raw_rows": len(raw),
        "output": str(output.resolve()),
    }
    if split == "confirmation":
        if freeze_receipt is None:  # guarded above; keeps the type boundary explicit
            raise ContractError("confirmation execution lost its freeze receipt")
        execution = create_confirmation_execution_receipt(
            artifact_root,
            freeze_receipt=freeze_receipt,
            raw_path=output,
        )
        result["confirmation_raw_sha256"] = execution["raw"]["sha256"]
    return result


__all__ = ["MeanPooledOneNN", "evaluate_split"]
