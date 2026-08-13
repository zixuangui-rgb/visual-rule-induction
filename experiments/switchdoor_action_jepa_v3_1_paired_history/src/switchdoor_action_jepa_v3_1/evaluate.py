from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ARM_IDS, ContractError, experiment_root, load_config, write_json
from .data import (
    PredictorTransitionDataset,
    load_base_roots,
    load_paired_rows,
    load_predictor_rows,
    load_private_game_records,
    residual_scale,
    verify_data,
)
from .encoder import (
    checkpoint_grid_sha256,
    encoder_identity_from_receipt,
    load_latent,
    require_latent_receipt,
    scientific_config_sha256,
)
from .env import (
    ACTIONS,
    Action,
    SwitchDoorLevel,
    frame_id,
    layout_from_dict,
    shortest_plan,
    step,
)
from .models import (
    ActionPredictor,
    EventEncoder,
    EvidenceMemoryEncoder,
    EvidenceValue,
    HistoryEncoder,
    HistoryValue,
    NoHistoryValue,
    encode_support_context,
    evidence_jepa_action_scores,
    history_jepa_action_scores,
    no_history_jepa_action_scores,
)


def _model_hash(modules: list[torch.nn.Module]) -> str:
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
    arm: str,
    config: dict[str, Any],
    device: torch.device,
    encoder_identity: dict[str, Any],
) -> dict[str, Any]:
    value = torch.load(path, map_location="cpu", weights_only=True)
    seed = int(path.stem.removeprefix("seed_"))
    if (
        value.get("checkpoint_schema") != "switchdoor-action-jepa-v3-1-v1"
        or value.get("protocol_id") != config["protocol_id"]
        or value.get("arm_id") != arm
        or value.get("seed") != seed
        or value.get("scientific_config_sha256") != scientific_config_sha256(config)
        or value.get("encoder_identity") != encoder_identity
        or value.get("model_config") != config["model"]
        or value.get("training_config") != config["training"]
    ):
        raise ContractError(f"checkpoint scientific identity differs: {path}")
    predictor = ActionPredictor(config["model"]).to(device)
    predictor.load_state_dict(value["predictor"], strict=True)
    modules: dict[str, torch.nn.Module] = {"predictor": predictor}
    classes: dict[str, type[torch.nn.Module]] = {
        "event_encoder": EventEncoder,
        "history_encoder": HistoryEncoder,
        "history_value": HistoryValue,
        "evidence_encoder": EvidenceMemoryEncoder,
        "evidence_value": EvidenceValue,
        "no_history_value": NoHistoryValue,
    }
    expected = {
        "a0_legacy_joint_fqi": ("event_encoder", "history_encoder", "history_value"),
        "a1_paired_gru": ("event_encoder", "history_encoder", "history_value"),
        "a2_paired_evidence_memory": ("evidence_encoder", "evidence_value"),
        "b_no_history": ("no_history_value",),
    }[arm]
    for name in expected:
        module = classes[name](config["model"]).to(device)
        module.load_state_dict(value[name], strict=True)
        modules[name] = module
    for module in modules.values():
        module.eval().requires_grad_(False)
    scale = float(value["residual_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ContractError("residual scale invalid")
    return {"seed": seed, "scale": scale, **modules}


def _latent(identity: str, *, base: Path, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(load_latent(identity, base=base).astype(np.float32)).to(device)


def _support_tensors(
    record: dict[str, Any], *, base: Path, device: torch.device
) -> dict[str, torch.Tensor]:
    events = record["support"]["events"]
    if not events or events[-1]["status"] != "WIN":
        raise ContractError("confirmation support is not a complete real success")
    return {
        "latent": torch.stack(
            [_latent(row["frame_id"], base=base, device=device) for row in events]
        ).unsqueeze(0),
        "next_latent": torch.stack(
            [_latent(row["next_frame_id"], base=base, device=device) for row in events]
        ).unsqueeze(0),
        "action": torch.tensor([[int(row["action"]) for row in events]], device=device),
        "status": torch.tensor([[int(row["status"] == "WIN") for row in events]], device=device),
        "lengths": torch.tensor([len(events)], device=device),
    }


def _memory(
    model: dict[str, Any], arm: str, record: dict[str, Any], *, base: Path, device: torch.device
) -> torch.Tensor:
    support = _support_tensors(record, base=base, device=device)
    with torch.inference_mode():
        if arm in ("a0_legacy_joint_fqi", "a1_paired_gru"):
            return encode_support_context(
                model["event_encoder"],
                model["history_encoder"],
                support["latent"],
                support["action"],
                support["next_latent"],
                support["status"],
                support["lengths"],
            )
        if arm == "a2_paired_evidence_memory":
            return model["evidence_encoder"](
                support["next_latent"], support["status"], support["lengths"]
            )
    raise ContractError("no-history arm has no memory")


def _zero_memory(model: dict[str, Any], arm: str, *, device: torch.device) -> torch.Tensor:
    if arm in ("a0_legacy_joint_fqi", "a1_paired_gru"):
        return model["history_encoder"].zero_context(1, device=device)
    if arm == "a2_paired_evidence_memory":
        return model["evidence_encoder"].zero_evidence(1, device=device)
    raise ContractError("no-history arm has no reset memory")


def _scores(
    current: torch.Tensor,
    memory: torch.Tensor | None,
    *,
    model: dict[str, Any],
    arm: str,
    layout: Any,
    state: Any,
    real_next: bool,
    base: Path,
    device: torch.device,
    resolution: int,
) -> torch.Tensor:
    with torch.inference_mode():
        if real_next:
            successors = []
            for action in ACTIONS:
                identity, _ = frame_id(
                    layout, step(layout, state, action, None), resolution=resolution
                )
                successors.append(_latent(identity, base=base, device=device))
            values = torch.stack(successors)
            if arm in ("a0_legacy_joint_fqi", "a1_paired_gru"):
                return model["history_value"](values, memory.expand(5, -1))
            if arm == "a2_paired_evidence_memory":
                return model["evidence_value"](values, memory.expand(5, -1, -1))
            return model["no_history_value"](values)
        if arm in ("a0_legacy_joint_fqi", "a1_paired_gru"):
            return history_jepa_action_scores(
                model["predictor"],
                model["history_value"],
                current,
                memory,
                residual_scale=model["scale"],
            )[0]
        if arm == "a2_paired_evidence_memory":
            return evidence_jepa_action_scores(
                model["predictor"],
                model["evidence_value"],
                current,
                memory,
                residual_scale=model["scale"],
            )[0]
        return no_history_jepa_action_scores(
            model["predictor"], model["no_history_value"], current, residual_scale=model["scale"]
        )[0]


def _value_scores(
    successors: torch.Tensor,
    memory: torch.Tensor | None,
    *,
    model: dict[str, Any],
    arm: str,
) -> torch.Tensor:
    if tuple(successors.shape) != (5, 49, 768):
        raise ContractError("diagnostic successors must have shape [5,49,768]")
    if arm in ("a0_legacy_joint_fqi", "a1_paired_gru"):
        return model["history_value"](successors, memory.expand(5, -1))
    if arm == "a2_paired_evidence_memory":
        return model["evidence_value"](successors, memory.expand(5, -1, -1))
    return model["no_history_value"](successors)


def _predictor_diagnostics(
    model: dict[str, Any], *, base: Path, device: torch.device
) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in load_predictor_rows("selection", base=base):
        grouped[str(row["state_id"])].append(row)
    correct, deranged = [], []
    with torch.inference_mode():
        for branches in grouped.values():
            branches.sort(key=lambda row: int(row["action"]))
            if [int(row["action"]) for row in branches] != list(range(5)):
                raise ContractError("predictor diagnostic state lacks five ordered actions")
            current = _latent(branches[0]["frame_id"], base=base, device=device)
            current = current.unsqueeze(0).expand(5, -1, -1)
            actions = torch.arange(5, device=device)
            real = torch.stack(
                [_latent(row["next_frame_id"], base=base, device=device) for row in branches]
            )
            predicted = model["predictor"].predict_next(current, actions, model["scale"])
            wrong = model["predictor"].predict_next(current, torch.roll(actions, 1), model["scale"])
            correct.append(float((predicted - real).square().mean()))
            deranged.append(float((wrong - real).square().mean()))
    return {
        "states": float(len(grouped)),
        "correct_action_mse": float(np.mean(correct)),
        "action_derangement_mse": float(np.mean(deranged)),
    }


def _critical_diagnostics(
    model: dict[str, Any],
    arm: str,
    *,
    base: Path,
    device: torch.device,
    games: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, float | None]:
    rows = [row for row in load_paired_rows("selection", base=base) if row["critical"]]
    if not rows:
        raise ContractError("selection contains no registered critical states")
    memories: dict[tuple[str, str], torch.Tensor] = {}
    if arm != "b_no_history":
        for root_id, twins in games.items():
            for color in ("green", "blue"):
                memories[(root_id, color)] = _memory(
                    model, arm, twins[color], base=base, device=device
                )
    score_mae, top1_agreement, real_optimal_recall, predicted_optimal_recall = [], [], [], []
    sensitivities, history_top1_flips = [], []
    with torch.inference_mode():
        for row in rows:
            current = _latent(row["frame_id"], base=base, device=device)
            expanded = current.unsqueeze(0).expand(5, -1, -1)
            actions = torch.arange(5, device=device)
            predicted = model["predictor"].predict_next(expanded, actions, model["scale"])
            real = torch.stack(
                [_latent(identity, base=base, device=device) for identity in row["next_frame_ids"]]
            )
            for color in ("green", "blue"):
                correct_memory = memories.get((row["root_id"], color))
                real_scores = _value_scores(real, correct_memory, model=model, arm=arm)
                predicted_scores = _value_scores(predicted, correct_memory, model=model, arm=arm)
                score_mae.append(float((real_scores - predicted_scores).abs().mean()))
                top1_agreement.append(float(real_scores.argmax() == predicted_scores.argmax()))
                mask = torch.tensor(row[f"optimal_mask_{color}"], device=device)
                real_optimal_recall.append(float(mask[real_scores.argmax()]))
                predicted_optimal_recall.append(float(mask[predicted_scores.argmax()]))
                if arm != "b_no_history":
                    opposite = "blue" if color == "green" else "green"
                    opposite_scores = _value_scores(
                        predicted,
                        memories[(row["root_id"], opposite)],
                        model=model,
                        arm=arm,
                    )
                    sensitivities.append(float((predicted_scores - opposite_scores).abs().mean()))
                    history_top1_flips.append(
                        float(predicted_scores.argmax() != opposite_scores.argmax())
                    )
    return {
        "critical_states": float(len(rows)),
        "real_predicted_score_mae": float(np.mean(score_mae)),
        "real_predicted_top1_agreement": float(np.mean(top1_agreement)),
        "real_optimal_set_recall": float(np.mean(real_optimal_recall)),
        "predicted_optimal_set_recall": float(np.mean(predicted_optimal_recall)),
        "correct_opposite_score_sensitivity": (
            float(np.mean(sensitivities)) if sensitivities else None
        ),
        "correct_opposite_top1_flip_rate": (
            float(np.mean(history_top1_flips)) if history_top1_flips else None
        ),
    }


def run_episode(
    *,
    layout: Any,
    target_color: str,
    model: dict[str, Any],
    arm: str,
    memory: torch.Tensor | None,
    successor_mode: str,
    oracle_steps: int,
    action_cap: int,
    resolution: int,
    base: Path,
    device: torch.device,
) -> dict[str, Any]:
    game, first_target, wrong_visits, invalid, opened, actions = (
        SwitchDoorLevel(layout, target_color, resolution=resolution),
        None,
        0,
        0,
        False,
        [],
    )
    observation = game.reset()
    for _ in range(action_cap):
        identity = hashlib.sha256(observation.png).hexdigest()
        scores = _scores(
            _latent(identity, base=base, device=device).unsqueeze(0),
            memory,
            model=model,
            arm=arm,
            layout=layout,
            state=game.state,
            real_next=successor_mode == "real",
            base=base,
            device=device,
            resolution=resolution,
        )
        if tuple(scores.shape) != (5,) or not torch.isfinite(scores).all():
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
                "efficiency": (oracle_steps / count) ** 2,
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


def _root_bootstrap(
    values: dict[str, float], *, seed: int, resamples: int, threshold: float = 0.0
) -> dict[str, Any]:
    roots, array = (
        sorted(values),
        np.asarray([values[root] for root in sorted(values)], dtype=np.float64),
    )
    if not len(array):
        raise ContractError("bootstrap received no roots")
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
        "decision": "positive"
        if ci[0] > threshold
        else "negative"
        if ci[1] < threshold
        else "inconclusive",
    }


def score_rows(rows: list[dict[str, Any]], *, config: dict[str, Any]) -> dict[str, Any]:
    seeds, root_count = (
        [int(seed) for seed in config["training"]["seeds"]],
        int(config["data"]["root_counts"]["confirmation"]),
    )
    roots = {str(row["root_id"]) for row in rows}
    if len(roots) != root_count:
        raise ContractError("confirmation root denominator changed")
    expected = {
        (arm, seed, root, color, level, condition, mode)
        for arm in ARM_IDS
        for seed in seeds
        for root in roots
        for color in ("green", "blue")
        for level in (2, 3)
        for condition in config["evaluation"]["arm_history_conditions"][arm]
        for mode in config["evaluation"]["successor_modes"]
    }
    observed = {
        (
            row["arm"],
            int(row["seed"]),
            row["root_id"],
            row["target_color"],
            int(row["level"]),
            row["history_condition"],
            row["successor_mode"],
        )
        for row in rows
    }
    if observed != expected or len(observed) != len(rows):
        raise ContractError("confirmation arm/seed/root/twin/level grid incomplete")

    def root_effect(
        arm: str, field: str, first: str, second: str, mode: str = "predicted"
    ) -> dict[str, float]:
        result = {}
        for root in roots:

            def mean(condition: str, current_root: str = root) -> float:
                selected = [
                    float(row[field])
                    for row in rows
                    if row["arm"] == arm
                    and row["root_id"] == current_root
                    and row["level"] == 2
                    and row["history_condition"] == condition
                    and row["successor_mode"] == mode
                ]
                if len(selected) != 2 * len(seeds):
                    raise ContractError("root effect lost a seed or target twin")
                return float(np.mean(selected))

            result[root] = mean(first) - mean(second)
        return result

    a1_eff = _root_bootstrap(
        root_effect("a1_paired_gru", "efficiency", "correct", "reset"),
        seed=int(config["evaluation"]["bootstrap_seed"]),
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
    )

    def flip_values(arm: str) -> dict[str, float]:
        result = {}
        for root in roots:
            selected = defaultdict(dict)
            for row in rows:
                if (
                    row["arm"] == arm
                    and row["root_id"] == root
                    and row["level"] == 2
                    and row["successor_mode"] == "predicted"
                    and row["history_condition"] in ("correct", "opposite")
                ):
                    selected[(row["seed"], row["target_color"])][row["history_condition"]] = row
            result[root] = float(
                np.mean(
                    [
                        pair["correct"]["first_target"] == pair["correct"]["target_color"]
                        and pair["opposite"]["first_target"]
                        == ("blue" if pair["correct"]["target_color"] == "green" else "green")
                        for pair in selected.values()
                    ]
                )
            )
            if len(selected) != 2 * len(seeds):
                raise ContractError("directional flip lost a seed or target twin")
        return result

    mechanism = _root_bootstrap(
        flip_values("a1_paired_gru"),
        seed=int(config["evaluation"]["bootstrap_seed"]) + 1,
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
        threshold=0.5,
    )
    grouped: dict[str, dict[str, Any]] = {}
    cells: dict[tuple[str, int, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[
            (
                str(row["arm"]),
                int(row["seed"]),
                int(row["level"]),
                str(row["history_condition"]),
                str(row["successor_mode"]),
            )
        ].append(row)
    for key, selected in sorted(cells.items()):
        arm, seed, level, condition, mode = key
        failure_phases = dict(
            sorted(
                (phase, sum(row["failure_phase"] == phase for row in selected))
                for phase in {str(row["failure_phase"]) for row in selected}
            )
        )
        grouped[f"{arm}/seed_{seed}/L{level}/{condition}/{mode}"] = {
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
            "failure_phase_counts": failure_phases,
        }
    summary = {
        "closed_loop_by_cell": grouped,
        "primary_a1_correct_minus_reset": a1_eff,
        "a1_opposite_directional_flip": mechanism,
        "a1_qualified": a1_eff["decision"] == "positive" and mechanism["decision"] == "positive",
    }
    summary["secondary_a1_correct_minus_no_history"] = _root_bootstrap(
        {
            root: float(
                np.mean(
                    [
                        row["efficiency"]
                        for row in rows
                        if row["arm"] == "a1_paired_gru"
                        and row["root_id"] == root
                        and row["level"] == 2
                        and row["history_condition"] == "correct"
                        and row["successor_mode"] == "predicted"
                    ]
                )
            )
            - float(
                np.mean(
                    [
                        row["efficiency"]
                        for row in rows
                        if row["arm"] == "b_no_history"
                        and row["root_id"] == root
                        and row["level"] == 2
                        and row["successor_mode"] == "predicted"
                    ]
                )
            )
            for root in roots
        },
        seed=int(config["evaluation"]["bootstrap_seed"]) + 2,
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
    )
    a2_eff = _root_bootstrap(
        root_effect("a2_paired_evidence_memory", "efficiency", "correct", "reset"),
        seed=int(config["evaluation"]["bootstrap_seed"]) + 3,
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
    )
    a2_flip = _root_bootstrap(
        flip_values("a2_paired_evidence_memory"),
        seed=int(config["evaluation"]["bootstrap_seed"]) + 4,
        resamples=int(config["evaluation"]["bootstrap_resamples"]),
        threshold=0.5,
    )
    summary["hierarchical_a2"] = {
        "interpretable_only_if_a1_failed": True,
        "correct_minus_reset": a2_eff,
        "opposite_directional_flip": a2_flip,
        "qualified_after_a1_failure": (
            a2_eff["decision"] == "positive" and a2_flip["decision"] == "positive"
        )
        if not summary["a1_qualified"]
        else None,
        "status": "not_interpreted_a1_qualified"
        if summary["a1_qualified"]
        else "interpretable_after_a1_failure",
    }
    return summary


def evaluate(
    *, checkpoint_dir: str | Path, device: str, output_path: str | Path, base: Path | None = None
) -> dict[str, Any]:
    root, output = (experiment_root() if base is None else Path(base)), Path(output_path)
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root, splits=("train", "selection", "confirmation"))
    if output.exists():
        raise ContractError("confirmation output already exists")
    train_receipt, confirmation_receipt = (
        require_latent_receipt(("train", "selection"), base=root),
        require_latent_receipt(("confirmation",), base=root),
    )
    encoder_identity = encoder_identity_from_receipt(train_receipt)
    expected_scale = residual_scale(PredictorTransitionDataset("train", base=root))
    grid = checkpoint_grid_sha256(checkpoint_dir, config, expected_residual_scale=expected_scale)
    if confirmation_receipt.get("checkpoint_grid_sha256") != grid:
        raise ContractError("confirmation cache/checkpoint binding differs")
    if not np.isclose(
        float(confirmation_receipt.get("residual_scale", float("nan"))),
        expected_scale,
        rtol=0,
        atol=1e-12,
    ):
        raise ContractError("confirmation residual scale binding differs")
    roots = {row["root_id"]: row for row in load_base_roots("confirmation", base=root)}
    games = defaultdict(dict)
    for record in load_private_game_records("confirmation", base=root):
        games[record["root_id"]][record["private_target_color"]] = record
    selection_games: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in load_private_game_records("selection", base=root):
        selection_games[record["root_id"]][record["private_target_color"]] = record
    resolution, device_value, rows, hashes, diagnostics = (
        int(config["task"]["render_resolution"]),
        torch.device(device),
        [],
        {},
        {},
    )
    for arm in ARM_IDS:
        for seed in config["training"]["seeds"]:
            model = _load_checkpoint(
                Path(checkpoint_dir) / arm / f"seed_{seed}.pt",
                arm=arm,
                config=config,
                device=device_value,
                encoder_identity=encoder_identity,
            )
            modules = [value for value in model.values() if isinstance(value, torch.nn.Module)]
            before = _model_hash(modules)
            seed_key = str(seed)
            diagnostics.setdefault(seed_key, {})
            if arm == "a0_legacy_joint_fqi":
                diagnostics[seed_key]["predictor"] = _predictor_diagnostics(
                    model, base=root, device=device_value
                )
            diagnostics[seed_key][arm] = {
                "critical_states": _critical_diagnostics(
                    model,
                    arm,
                    base=root,
                    device=device_value,
                    games=selection_games,
                )
            }
            for root_id, root_row in roots.items():
                memories = (
                    {}
                    if arm == "b_no_history"
                    else {
                        color: _memory(
                            model, arm, games[root_id][color], base=root, device=device_value
                        )
                        for color in ("green", "blue")
                    }
                )
                for color in ("green", "blue"):
                    for level in (2, 3):
                        layout = layout_from_dict(root_row["levels"][level - 1]["layout"])
                        oracle = len(shortest_plan(layout, color))
                        cap = max(
                            oracle,
                            int(
                                np.ceil(
                                    oracle * float(config["evaluation"]["action_cap_oracle_factor"])
                                )
                            ),
                        )
                        for condition in config["evaluation"]["arm_history_conditions"][arm]:
                            memory = (
                                None
                                if condition == "none"
                                else memories[color]
                                if condition == "correct"
                                else memories["blue" if color == "green" else "green"]
                                if condition == "opposite"
                                else _zero_memory(model, arm, device=device_value)
                            )
                            for mode in config["evaluation"]["successor_modes"]:
                                rows.append(
                                    {
                                        "arm": arm,
                                        "seed": int(seed),
                                        "root_id": root_id,
                                        "target_color": color,
                                        "level": level,
                                        "history_condition": condition,
                                        "successor_mode": mode,
                                        **run_episode(
                                            layout=layout,
                                            target_color=color,
                                            model=model,
                                            arm=arm,
                                            memory=memory,
                                            successor_mode=mode,
                                            oracle_steps=oracle,
                                            action_cap=cap,
                                            resolution=resolution,
                                            base=root,
                                            device=device_value,
                                        ),
                                    }
                                )
            after = _model_hash(modules)
            if after != before:
                raise ContractError("model parameters changed during confirmation")
            hashes[f"{arm}/seed_{seed}"] = {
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
        "residual_scale": expected_scale,
        "checkpoint_grid_sha256": grid,
        "rows": rows,
        "diagnostics": diagnostics,
        "parameter_hashes": hashes,
        "summary": score_rows(rows, config=config),
    }
    write_json(output, report)
    return report
