from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import (
    CONDITION_IDS,
    SUCCESSOR_MODES,
    ContractError,
    experiment_root,
    load_config,
    write_json,
)
from .data import (
    DualTargetValueDataset,
    belief_records_by_root_color,
    collate_value_batch,
    load_base_roots,
    load_private_belief_records,
    same_color_donor_map,
    verify_data,
)
from .encoder import (
    checkpoint_grid_sha256,
    encoder_identity_from_receipt,
    external_predictor_grid,
    external_predictor_grid_identity,
    inherited_encoder_feature_identity,
    load_latent,
    require_latent_receipt,
    scientific_config_sha256,
    state_dict_sha256,
)
from .env import ACTIONS, Action, SwitchDoorLevel, frame_id, layout_from_dict, shortest_plan, step
from .models import (
    ActionPredictor,
    BeliefHead,
    DualTargetValue,
    belief_weighted_action_scores,
    candidate_successors,
    dual_target_action_values,
    weighted_action_scores,
)


def _model_hash(modules: Sequence[torch.nn.Module]) -> str:
    digest = hashlib.sha256()
    for index, module in enumerate(modules):
        for name, value in sorted(module.state_dict().items()):
            tensor = value.detach().cpu().contiguous()
            digest.update(f"{index}:{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _load_checkpoint(
    path: Path,
    *,
    config: dict[str, Any],
    device: torch.device,
    encoder_identity: dict[str, Any],
    external: Mapping[str, Any],
) -> dict[str, Any]:
    value = torch.load(path, map_location="cpu", weights_only=True)
    seed = int(path.stem.removeprefix("seed_"))
    source_sha = config["training"]["external_predictor"]["source_scientific_config_sha256"]
    if (
        value.get("checkpoint_schema") != "switchdoor-action-jepa-v3-2-v1"
        or value.get("protocol_id") != config["protocol_id"]
        or int(value.get("seed", -1)) != seed
        or value.get("scientific_config_sha256") != scientific_config_sha256(config)
        or value.get("encoder_identity") != encoder_identity
        or value.get("model_config") != config["model"]
        or value.get("training_config") != config["training"]
        or value.get("external_predictor_path_sha256") != external["file_sha256"]
        or value.get("external_predictor_identity_sha256") != external["predictor_identity_sha256"]
        or value.get("external_predictor_source_config_sha256") != source_sha
        or value.get("external_predictor_encoder_feature_identity")
        != inherited_encoder_feature_identity(encoder_identity)
    ):
        raise ContractError(f"V3.2 checkpoint scientific identity differs: {path}")
    predictor_state = value.get("predictor")
    if (
        not isinstance(predictor_state, dict)
        or state_dict_sha256(predictor_state) != external["predictor_identity_sha256"]
    ):
        raise ContractError("V3.2 checkpoint changed its bound external predictor")
    scale = float(value.get("residual_scale", float("nan")))
    if not math.isfinite(scale) or not math.isclose(
        scale, float(external["residual_scale"]), rel_tol=0.0, abs_tol=1e-12
    ):
        raise ContractError("V3.2 checkpoint residual scale differs from external predictor")
    predictor = ActionPredictor(config["model"]).to(device)
    belief_head = BeliefHead(config["model"]).to(device)
    dual_value = DualTargetValue(config["model"]).to(device)
    predictor.load_state_dict(predictor_state, strict=True)
    belief_head.load_state_dict(value["belief_head"], strict=True)
    dual_value.load_state_dict(value["dual_value"], strict=True)
    modules = (predictor, belief_head, dual_value)
    for module in modules:
        module.eval().requires_grad_(False)
    return {
        "seed": seed,
        "residual_scale": scale,
        "predictor": predictor,
        "belief_head": belief_head,
        "dual_value": dual_value,
        "modules": modules,
    }


def _latent(identity: str, *, base: Path, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(load_latent(identity, base=base).astype(np.float32)).to(device)


def _belief_probabilities(
    model: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    base: Path,
    device: torch.device,
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, Any]]]:
    probabilities: dict[tuple[str, str], np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for record in records:
            latent = _latent(
                str(record["win_successor_frame_id"]), base=base, device=device
            ).unsqueeze(0)
            probability = torch.softmax(model["belief_head"](latent), dim=-1)[0].cpu().numpy()
            if probability.shape != (2,) or not np.isfinite(probability).all():
                raise ContractError("BeliefHead must emit two finite probabilities")
            root, color = str(record["root_id"]), str(record["target_color"])
            key = (root, color)
            if key in probabilities:
                raise ContractError("duplicate belief evidence root/color")
            probabilities[key] = probability
            target_index = int(record["target_index"])
            predicted_index = int(np.argmax(probability))
            rows.append(
                {
                    "seed": int(model["seed"]),
                    "root_id": root,
                    "evidence_target_color": color,
                    "target_index": target_index,
                    "p_green": float(probability[0]),
                    "p_blue": float(probability[1]),
                    "predicted_color": ("green", "blue")[predicted_index],
                    "correct": predicted_index == target_index,
                    "correct_class_probability": float(probability[target_index]),
                    "cross_entropy": float(-math.log(max(float(probability[target_index]), 1e-12))),
                    "brier": float(
                        np.square(probability - np.eye(2, dtype=np.float32)[target_index]).sum()
                    ),
                }
            )
    return probabilities, rows


def _condition_belief(
    condition: str,
    *,
    root_id: str,
    target_color: str,
    probabilities: Mapping[tuple[str, str], np.ndarray],
    donors: Mapping[tuple[str, str], Mapping[str, Any]],
) -> tuple[np.ndarray, str | None, str | None]:
    opposite = "blue" if target_color == "green" else "green"
    if condition == "oracle":
        return (
            np.asarray([1.0, 0.0] if target_color == "green" else [0.0, 1.0]),
            None,
            target_color,
        )
    if condition == "uniform":
        return np.asarray([0.5, 0.5]), None, None
    if condition == "learned":
        return probabilities[(root_id, target_color)], root_id, target_color
    if condition == "opposite":
        return probabilities[(root_id, opposite)], root_id, opposite
    if condition == "same_color_donor":
        record = donors[(root_id, target_color)]
        donor_root = str(record["root_id"])
        return probabilities[(donor_root, target_color)], donor_root, target_color
    raise ContractError(f"unknown belief condition: {condition}")


def _action_scores(
    current: torch.Tensor,
    belief: torch.Tensor,
    *,
    model: Mapping[str, Any],
    layout: Any,
    state: Any,
    successor_mode: str,
    base: Path,
    device: torch.device,
    resolution: int,
) -> torch.Tensor:
    with torch.inference_mode():
        if successor_mode == "real":
            successors = torch.stack(
                [
                    _latent(
                        frame_id(
                            layout,
                            step(layout, state, action, None),
                            resolution=resolution,
                        )[0],
                        base=base,
                        device=device,
                    )
                    for action in ACTIONS
                ]
            ).unsqueeze(0)
            values = dual_target_action_values(model["dual_value"], successors)
            return weighted_action_scores(values, belief)[0]
        if successor_mode == "predicted":
            return belief_weighted_action_scores(
                model["predictor"],
                model["dual_value"],
                current,
                belief,
                residual_scale=float(model["residual_scale"]),
            )[0]
    raise ContractError(f"unknown successor mode: {successor_mode}")


def run_episode(
    *,
    layout: Any,
    target_color: str,
    belief: np.ndarray,
    model: Mapping[str, Any],
    successor_mode: str,
    oracle_steps: int,
    action_cap: int,
    resolution: int,
    base: Path,
    device: torch.device,
) -> dict[str, Any]:
    game = SwitchDoorLevel(layout, target_color, resolution=resolution)
    first_target, wrong_visits, invalid, opened, actions = None, 0, 0, False, []
    belief_tensor = torch.as_tensor(belief, dtype=torch.float32, device=device).unsqueeze(0)
    observation = game.reset()
    for _step_index in range(action_cap):
        identity = hashlib.sha256(observation.png).hexdigest()
        scores = _action_scores(
            _latent(identity, base=base, device=device).unsqueeze(0),
            belief_tensor,
            model=model,
            layout=layout,
            state=game.state,
            successor_mode=successor_mode,
            base=base,
            device=device,
            resolution=resolution,
        )
        if tuple(scores.shape) != (5,) or not bool(torch.isfinite(scores).all()):
            raise ContractError("controller must emit five finite scores")
        action, before = Action(int(scores.argmax())), game.state
        observation = game.act(action)
        after = game.state
        actions.append(action.name)
        invalid += int(after == before)
        opened |= after.door_open
        entered = (
            "green"
            if after.agent == layout.green_goal and before.agent != layout.green_goal
            else "blue"
            if after.agent == layout.blue_goal and before.agent != layout.blue_goal
            else None
        )
        if entered is not None:
            first_target = entered if first_target is None else first_target
            wrong_visits += int(entered != target_color)
        if observation.status == "WIN":
            count = len(actions)
            return {
                "success": True,
                "efficiency": float((oracle_steps / count) ** 2),
                "action_count": count,
                "first_target": first_target,
                "first_target_correct": first_target == target_color,
                "wrong_goal_visits": wrong_visits,
                "invalid_actions": invalid,
                "failure_phase": "success",
                "actions": actions,
            }
    phase = (
        "before_open" if not opened else "wrong_goal" if wrong_visits else "after_open_navigation"
    )
    return {
        "success": False,
        "efficiency": 0.0,
        "action_count": action_cap,
        "first_target": first_target,
        "first_target_correct": first_target == target_color,
        "wrong_goal_visits": wrong_visits,
        "invalid_actions": invalid,
        "failure_phase": phase,
        "actions": actions,
    }


def _predictor_diagnostics(
    model: Mapping[str, Any], *, base: Path, device: torch.device
) -> dict[str, float]:
    dataset = DualTargetValueDataset("selection", base=base)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=128,
        shuffle=False,
        collate_fn=collate_value_batch,
    )
    correct_sum = deranged_sum = 0.0
    element_count = 0
    with torch.inference_mode():
        for batch in loader:
            current = batch["current_latent"].float().to(device)
            real = batch["real_next_latents"].float().to(device)
            predicted = candidate_successors(
                model["predictor"], current, residual_scale=float(model["residual_scale"])
            )
            batch_size = current.shape[0]
            expanded = current[:, None].expand(-1, 5, -1, -1).reshape(batch_size * 5, 49, 768)
            actions = torch.arange(5, device=device)[None].expand(batch_size, -1).reshape(-1)
            deranged = (
                model["predictor"]
                .predict_next(
                    expanded,
                    torch.roll(actions.reshape(batch_size, 5), 1, dims=1).reshape(-1),
                    float(model["residual_scale"]),
                )
                .reshape_as(real)
            )
            correct_sum += float((predicted - real).square().sum())
            deranged_sum += float((deranged - real).square().sum())
            element_count += real.numel()
    if element_count == 0:
        raise ContractError("predictor diagnostic has no selection rows")
    return {
        "states": float(len(dataset)),
        "correct_action_mse": correct_sum / element_count,
        "action_derangement_mse": deranged_sum / element_count,
    }


def _strict_state_rows(
    model: Mapping[str, Any],
    *,
    probabilities: Mapping[tuple[str, str], np.ndarray],
    donors: Mapping[tuple[str, str], Mapping[str, Any]],
    base: Path,
    device: torch.device,
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    dataset = DualTargetValueDataset("confirmation", base=base)
    strict_indices = [index for index, flag in enumerate(dataset.stratum_flags) if flag]
    subset = torch.utils.data.Subset(dataset, strict_indices)
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=128,
        shuffle=False,
        collate_fn=collate_value_batch,
    )
    margin = float(config["training"]["value"]["margin"])
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for batch in loader:
            current = batch["current_latent"].float().to(device)
            real = batch["real_next_latents"].float().to(device)
            predicted = candidate_successors(
                model["predictor"], current, residual_scale=float(model["residual_scale"])
            )
            values_by_mode = {
                "real": dual_target_action_values(model["dual_value"], real).cpu().numpy(),
                "predicted": dual_target_action_values(model["dual_value"], predicted)
                .cpu()
                .numpy(),
            }
            q = torch.stack((batch["q_green"], batch["q_blue"]), dim=-1).numpy()
            green_masks = batch["optimal_mask_green"].numpy()
            blue_masks = batch["optimal_mask_blue"].numpy()
            for index, root_id in enumerate(batch["root_id"]):
                masks = {"green": green_masks[index], "blue": blue_masks[index]}
                for mode in SUCCESSOR_MODES:
                    target_values = values_by_mode[mode][index]
                    green_margin = float(
                        target_values[masks["green"], 0].max()
                        - target_values[masks["blue"], 0].max()
                    )
                    blue_margin = float(
                        target_values[masks["blue"], 1].max()
                        - target_values[masks["green"], 1].max()
                    )
                    for target_color in ("green", "blue"):
                        for condition in CONDITION_IDS:
                            belief, evidence_root, evidence_color = _condition_belief(
                                condition,
                                root_id=str(root_id),
                                target_color=target_color,
                                probabilities=probabilities,
                                donors=donors,
                            )
                            scores = target_values @ belief
                            selected = int(np.argmax(scores))
                            evidence_optimal = (
                                None
                                if evidence_color is None
                                else bool(masks[evidence_color][selected])
                            )
                            rows.append(
                                {
                                    "seed": int(model["seed"]),
                                    "root_id": str(root_id),
                                    "level": int(batch["level"][index]),
                                    "physical_state_id": batch["physical_state_id"][index],
                                    "target_color": target_color,
                                    "condition": condition,
                                    "successor_mode": mode,
                                    "evidence_root_id": evidence_root,
                                    "evidence_target_color": evidence_color,
                                    "belief": [float(item) for item in belief],
                                    "target_values": target_values.tolist(),
                                    "action_scores": scores.tolist(),
                                    "selected_action": selected,
                                    "selected_action_name": Action(selected).name,
                                    "selected_actual_optimal": bool(masks[target_color][selected]),
                                    "selected_evidence_optimal": evidence_optimal,
                                    "graph_q_mse": float(
                                        np.square(target_values - q[index]).mean()
                                    ),
                                    "green_directional_margin": green_margin,
                                    "blue_directional_margin": blue_margin,
                                    "directional_margin_satisfied": bool(
                                        green_margin >= margin and blue_margin >= margin
                                    ),
                                }
                            )
    if not rows:
        raise ContractError("confirmation has no strict-disagreement rows")
    return rows


def _root_bootstrap(
    values: Mapping[str, float], *, seed: int, resamples: int, threshold: float = 0.0
) -> dict[str, Any]:
    roots = sorted(values)
    array = np.asarray([values[root] for root in roots], dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ContractError("bootstrap received no finite root effects")
    rng = np.random.default_rng(seed)
    bootstrap = np.asarray(
        [rng.choice(array, len(array), replace=True).mean() for _ in range(resamples)]
    )
    ci = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    return {
        "base_game_roots": len(roots),
        "mean": float(array.mean()),
        "ci95": ci,
        "threshold": threshold,
        "decision": (
            "positive" if ci[0] > threshold else "negative" if ci[1] < threshold else "inconclusive"
        ),
    }


def _belief_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("belief summary has no rows")
    cells: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[int(row["seed"])].append(row)

    def summarize(selected: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        confusion = [[0, 0], [0, 0]]
        for row in selected:
            actual = int(row["target_index"])
            predicted = int(row["predicted_color"] == "blue")
            confusion[actual][predicted] += 1
        confidence = np.asarray(
            [max(float(row["p_green"]), float(row["p_blue"])) for row in selected]
        )
        correct = np.asarray([float(row["correct"]) for row in selected])
        ece = 0.0
        for low in np.linspace(0.5, 0.9, 5):
            high = low + 0.1
            mask = (confidence >= low) & (
                confidence <= high if math.isclose(high, 1.0) else confidence < high
            )
            if mask.any():
                ece += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
        return {
            "samples": len(selected),
            "classification_accuracy": float(np.mean([row["correct"] for row in selected])),
            "mean_cross_entropy": float(np.mean([row["cross_entropy"] for row in selected])),
            "mean_correct_class_probability": float(
                np.mean([row["correct_class_probability"] for row in selected])
            ),
            "mean_brier": float(np.mean([row["brier"] for row in selected])),
            "ece_5bin": ece,
            "confusion_matrix_actual_by_predicted": confusion,
        }

    probability_by_key = {
        (int(row["seed"]), str(row["root_id"]), str(row["evidence_target_color"])): np.asarray(
            [float(row["p_green"]), float(row["p_blue"])]
        )
        for row in rows
    }
    donor_distances = []
    roots = sorted({str(row["root_id"]) for row in rows})
    for seed in sorted(cells):
        for color in ("green", "blue"):
            for index, root in enumerate(roots):
                donor = roots[(index + 1) % len(roots)]
                donor_distances.append(
                    float(
                        np.abs(
                            probability_by_key[(seed, root, color)]
                            - probability_by_key[(seed, donor, color)]
                        ).sum()
                    )
                )
    mean_l1 = float(np.mean(donor_distances))
    return {
        "overall": summarize(rows),
        "by_seed": {str(seed): summarize(selected) for seed, selected in sorted(cells.items())},
        "same_color_donor_probability_agreement": {
            "paired_rows": len(donor_distances),
            "mean_l1_distance": mean_l1,
            "mean_total_variation_distance": 0.5 * mean_l1,
            "mean_probability_agreement": 1.0 - 0.5 * mean_l1,
        },
    }


def _closed_loop_cells(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cells: dict[tuple[int, int, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[
            (
                int(row["seed"]),
                int(row["level"]),
                str(row["condition"]),
                str(row["successor_mode"]),
            )
        ].append(row)
    result = {}
    for (seed, level, condition, mode), selected in sorted(cells.items()):
        phases = Counter(str(row["failure_phase"]) for row in selected)
        result[f"seed_{seed}/L{level}/{condition}/{mode}"] = {
            "episodes": len(selected),
            "success_rate": float(np.mean([row["success"] for row in selected])),
            "mean_efficiency": float(np.mean([row["efficiency"] for row in selected])),
            "first_target_correct_rate": float(
                np.mean([row["first_target_correct"] for row in selected])
            ),
            "no_target_reached": sum(row["first_target"] is None for row in selected),
            "mean_wrong_goal_visits": float(
                np.mean([row["wrong_goal_visits"] for row in selected])
            ),
            "mean_invalid_actions": float(np.mean([row["invalid_actions"] for row in selected])),
            "failure_phase_counts": dict(sorted(phases.items())),
        }
    return result


def _strict_summary(
    rows: Sequence[Mapping[str, Any]], *, config: Mapping[str, Any]
) -> dict[str, Any]:
    cells: dict[tuple[int, int, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[
            (
                int(row["seed"]),
                int(row["level"]),
                str(row["condition"]),
                str(row["successor_mode"]),
            )
        ].append(row)
    by_cell = {}
    for (seed, level, condition, mode), selected in sorted(cells.items()):
        evidence = [row["selected_evidence_optimal"] for row in selected]
        evidence_values = [float(value) for value in evidence if value is not None]
        by_cell[f"seed_{seed}/L{level}/{condition}/{mode}"] = {
            "rows": len(selected),
            "selected_actual_optimal_rate": float(
                np.mean([row["selected_actual_optimal"] for row in selected])
            ),
            "selected_evidence_optimal_rate": (
                float(np.mean(evidence_values)) if evidence_values else None
            ),
            "graph_q_mse": float(np.mean([row["graph_q_mse"] for row in selected])),
            "directional_margin_satisfaction_rate": float(
                np.mean([row["directional_margin_satisfied"] for row in selected])
            ),
        }
    mode_pairs: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (
            int(row["seed"]),
            str(row["root_id"]),
            int(row["level"]),
            str(row["physical_state_id"]),
            str(row["target_color"]),
            str(row["condition"]),
        )
        mode_pairs[key][str(row["successor_mode"])] = row
    agreement_cells: dict[tuple[int, int, str], list[float]] = defaultdict(list)
    for key, pair in mode_pairs.items():
        if set(pair) != {"real", "predicted"}:
            raise ContractError("strict real/predicted diagnostic pair is incomplete")
        agreement_cells[(key[0], key[2], key[5])].append(
            float(pair["real"]["selected_action"] == pair["predicted"]["selected_action"])
        )
    agreement = {
        f"seed_{seed}/L{level}/{condition}": float(np.mean(values))
        for (seed, level, condition), values in sorted(agreement_cells.items())
    }

    pairs: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        if (
            int(row["level"]) == 2
            and row["successor_mode"] == "predicted"
            and row["condition"] in ("learned", "opposite")
        ):
            key = (
                int(row["seed"]),
                str(row["root_id"]),
                str(row["physical_state_id"]),
                str(row["target_color"]),
            )
            pairs[key][str(row["condition"])] = row
    root_values: dict[str, list[float]] = defaultdict(list)
    for key, pair in pairs.items():
        if set(pair) != {"learned", "opposite"}:
            raise ContractError("strict learned/opposite pair is incomplete")
        root_values[key[1]].append(
            float(
                pair["learned"]["selected_actual_optimal"]
                and pair["opposite"]["selected_evidence_optimal"] is True
                and pair["learned"]["selected_action"] != pair["opposite"]["selected_action"]
            )
        )
    strict_flip = _root_bootstrap(
        {root: float(np.mean(values)) for root, values in root_values.items()},
        seed=int(config["evaluation"]["bootstrap_seed"]) + 3,
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
        threshold=0.5,
    )
    return {
        "by_cell": by_cell,
        "real_predicted_top1_agreement_by_cell": agreement,
        "opposite_directional_flip": strict_flip,
    }


def score_rows(
    rows: list[dict[str, Any]],
    *,
    belief_rows: list[dict[str, Any]],
    strict_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    roots = {str(row["root_id"]) for row in rows}
    expected_root_count = int(config["data"]["root_counts"]["confirmation"])
    if len(roots) != expected_root_count:
        raise ContractError("confirmation root denominator changed")
    expected = {
        (seed, root, color, level, condition, mode)
        for seed in seeds
        for root in roots
        for color in ("green", "blue")
        for level in (2, 3)
        for condition in CONDITION_IDS
        for mode in SUCCESSOR_MODES
    }
    observed = {
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            int(row["level"]),
            str(row["condition"]),
            str(row["successor_mode"]),
        )
        for row in rows
    }
    if observed != expected or len(observed) != len(rows):
        raise ContractError("confirmation seed/root/twin/level/condition/mode grid incomplete")
    expected_beliefs = {
        (seed, root, color) for seed in seeds for root in roots for color in ("green", "blue")
    }
    observed_beliefs = {
        (int(row["seed"]), str(row["root_id"]), str(row["evidence_target_color"]))
        for row in belief_rows
    }
    if observed_beliefs != expected_beliefs or len(observed_beliefs) != len(belief_rows):
        raise ContractError("belief confirmation grid incomplete")
    strict_groups: dict[tuple[Any, ...], set[tuple[str, str]]] = defaultdict(set)
    for row in strict_rows:
        base_key = (
            int(row["seed"]),
            str(row["root_id"]),
            int(row["level"]),
            str(row["physical_state_id"]),
            str(row["target_color"]),
        )
        pair = (str(row["condition"]), str(row["successor_mode"]))
        if pair in strict_groups[base_key]:
            raise ContractError("duplicate strict-state diagnostic row")
        strict_groups[base_key].add(pair)
    expected_pairs = {(condition, mode) for condition in CONDITION_IDS for mode in SUCCESSOR_MODES}
    if not strict_groups or any(pairs != expected_pairs for pairs in strict_groups.values()):
        raise ContractError("strict-state condition/mode grid incomplete")

    def root_difference(first: str, second: str, field: str = "efficiency") -> dict[str, float]:
        result: dict[str, float] = {}
        for root in roots:
            selected = [
                row
                for row in rows
                if row["root_id"] == root
                and row["level"] == 2
                and row["successor_mode"] == "predicted"
                and row["condition"] in (first, second)
            ]
            first_values = [float(row[field]) for row in selected if row["condition"] == first]
            second_values = [float(row[field]) for row in selected if row["condition"] == second]
            if len(first_values) != 2 * len(seeds) or len(second_values) != 2 * len(seeds):
                raise ContractError("paired root effect lost a seed or target twin")
            result[root] = float(np.mean(first_values) - np.mean(second_values))
        return result

    bootstrap_seed = int(config["evaluation"]["bootstrap_seed"])
    resamples = int(config["evaluation"]["bootstrap_resamples"])
    main = _root_bootstrap(
        root_difference("learned", "uniform"),
        seed=bootstrap_seed,
        resamples=resamples,
    )
    flip_by_root: dict[str, list[float]] = defaultdict(list)
    paired: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        if (
            row["level"] == 2
            and row["successor_mode"] == "predicted"
            and row["condition"] in ("learned", "opposite")
        ):
            key = (int(row["seed"]), str(row["root_id"]), str(row["target_color"]))
            paired[key][str(row["condition"])] = row
    for key, pair in paired.items():
        if set(pair) != {"learned", "opposite"}:
            raise ContractError("closed-loop learned/opposite pair is incomplete")
        target = key[2]
        opposite = "blue" if target == "green" else "green"
        flip_by_root[key[1]].append(
            float(
                pair["learned"]["first_target"] == target
                and pair["opposite"]["first_target"] == opposite
            )
        )
    mechanism = _root_bootstrap(
        {root: float(np.mean(values)) for root, values in flip_by_root.items()},
        seed=bootstrap_seed + 1,
        resamples=resamples,
        threshold=0.5,
    )
    donor = _root_bootstrap(
        root_difference("learned", "same_color_donor"),
        seed=bootstrap_seed + 2,
        resamples=resamples,
    )

    def hierarchy_cell(condition: str, mode: str) -> dict[str, float]:
        selected = [
            row
            for row in rows
            if row["level"] == 2 and row["condition"] == condition and row["successor_mode"] == mode
        ]
        if len(selected) != expected_root_count * 2 * len(seeds):
            raise ContractError("hierarchy cell denominator changed")
        return {
            "episodes": len(selected),
            "success_rate": float(np.mean([row["success"] for row in selected])),
            "mean_efficiency": float(np.mean([row["efficiency"] for row in selected])),
            "first_target_correct_rate": float(
                np.mean([row["first_target_correct"] for row in selected])
            ),
        }

    summary = {
        "closed_loop_by_cell": _closed_loop_cells(rows),
        "belief": _belief_summary(belief_rows),
        "strict_disagreement": _strict_summary(strict_rows, config=config),
        "main_learned_minus_uniform": main,
        "opposite_directional_flip": mechanism,
        "same_color_donor_learned_minus_donor": donor,
        "diagnostic_hierarchy": {
            "oracle_real": hierarchy_cell("oracle", "real"),
            "oracle_predicted": hierarchy_cell("oracle", "predicted"),
            "learned_real": hierarchy_cell("learned", "real"),
            "learned_predicted": hierarchy_cell("learned", "predicted"),
        },
    }
    summary["qualified"] = main["decision"] == "positive" and mechanism["decision"] == "positive"
    return summary


def evaluate(
    *,
    checkpoint_dir: str | Path,
    predictor_checkpoint_dir: str | Path,
    device: str,
    output_path: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    output = Path(output_path)
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root, splits=("train", "selection", "confirmation"))
    if output.exists():
        raise ContractError("confirmation output already exists")
    train_receipt = require_latent_receipt(("train", "selection"), base=root)
    confirmation_receipt = require_latent_receipt(("confirmation",), base=root)
    encoder_identity = encoder_identity_from_receipt(train_receipt)
    checkpoint_grid = checkpoint_grid_sha256(checkpoint_dir, config)
    external_grid = external_predictor_grid(predictor_checkpoint_dir, config)
    external_grid_identity = external_predictor_grid_identity(external_grid)
    if confirmation_receipt.get("checkpoint_grid_sha256") != checkpoint_grid:
        raise ContractError("confirmation cache/model checkpoint binding differs")
    if confirmation_receipt.get("external_predictor_grid_sha256") != external_grid_identity:
        raise ContractError("confirmation cache/external predictor binding differs")
    for external in external_grid.values():
        source_encoder = external["encoder_identity"]
        if inherited_encoder_feature_identity(source_encoder) != inherited_encoder_feature_identity(
            encoder_identity
        ):
            raise ContractError("V3.2 latent encoder differs from inherited predictor encoder")

    roots = {row["root_id"]: row for row in load_base_roots("confirmation", base=root)}
    evidence_records = load_private_belief_records("confirmation", base=root)
    evidence = belief_records_by_root_color("confirmation", base=root)
    donors = same_color_donor_map("confirmation", base=root)
    resolution, torch_device = int(config["task"]["render_resolution"]), torch.device(device)
    rows: list[dict[str, Any]] = []
    belief_rows: list[dict[str, Any]] = []
    strict_rows: list[dict[str, Any]] = []
    parameter_hashes: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    for seed in config["training"]["seeds"]:
        model = _load_checkpoint(
            Path(checkpoint_dir) / f"seed_{seed}.pt",
            config=config,
            device=torch_device,
            encoder_identity=encoder_identity,
            external=external_grid[int(seed)],
        )
        before = _model_hash(model["modules"])
        probabilities, current_belief_rows = _belief_probabilities(
            model, evidence_records, base=root, device=torch_device
        )
        belief_rows.extend(current_belief_rows)
        strict_rows.extend(
            _strict_state_rows(
                model,
                probabilities=probabilities,
                donors=donors,
                base=root,
                device=torch_device,
                config=config,
            )
        )
        diagnostics[str(seed)] = {
            "predictor": _predictor_diagnostics(model, base=root, device=torch_device)
        }
        for root_id, root_row in roots.items():
            for target_color in ("green", "blue"):
                if (root_id, target_color) not in evidence:
                    raise ContractError("confirmation evidence grid is incomplete")
                for level in (2, 3):
                    layout = layout_from_dict(root_row["levels"][level - 1]["layout"])
                    oracle_steps = len(shortest_plan(layout, target_color))
                    action_cap = max(
                        oracle_steps,
                        math.ceil(
                            oracle_steps * float(config["evaluation"]["action_cap_oracle_factor"])
                        ),
                    )
                    for condition in CONDITION_IDS:
                        belief, evidence_root, evidence_color = _condition_belief(
                            condition,
                            root_id=root_id,
                            target_color=target_color,
                            probabilities=probabilities,
                            donors=donors,
                        )
                        for mode in SUCCESSOR_MODES:
                            rows.append(
                                {
                                    "seed": int(seed),
                                    "root_id": root_id,
                                    "target_color": target_color,
                                    "level": level,
                                    "condition": condition,
                                    "successor_mode": mode,
                                    "evidence_root_id": evidence_root,
                                    "evidence_target_color": evidence_color,
                                    "belief": [float(item) for item in belief],
                                    **run_episode(
                                        layout=layout,
                                        target_color=target_color,
                                        belief=belief,
                                        model=model,
                                        successor_mode=mode,
                                        oracle_steps=oracle_steps,
                                        action_cap=action_cap,
                                        resolution=resolution,
                                        base=root,
                                        device=torch_device,
                                    ),
                                }
                            )
        after = _model_hash(model["modules"])
        if after != before:
            raise ContractError("model parameters changed during confirmation")
        parameter_hashes[str(seed)] = {
            "before": before,
            "after": after,
            "test_time_parameter_updates": False,
        }
    report = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "encoder_identity": encoder_identity,
        "train_latent_receipt_identity": {
            key: train_receipt[key] for key in ("frame_set_sha256", "latent_set_sha256")
        },
        "confirmation_latent_receipt_identity": {
            key: confirmation_receipt[key] for key in ("frame_set_sha256", "latent_set_sha256")
        },
        "checkpoint_grid_sha256": checkpoint_grid,
        "external_predictor_grid_sha256": external_grid_identity,
        "rows": rows,
        "belief_rows": belief_rows,
        "strict_state_rows": strict_rows,
        "diagnostics": diagnostics,
        "parameter_hashes": parameter_hashes,
        "summary": score_rows(
            rows,
            belief_rows=belief_rows,
            strict_rows=strict_rows,
            config=config,
        ),
    }
    write_json(output, report)
    return report
