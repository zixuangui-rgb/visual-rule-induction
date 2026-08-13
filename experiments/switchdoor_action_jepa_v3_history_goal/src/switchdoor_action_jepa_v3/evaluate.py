from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ContractError, experiment_root, load_config, write_json
from .data import (
    load_base_roots,
    load_predictor_rows,
    load_private_game_records,
    load_query_rows,
    verify_data,
)
from .encoder import (
    encoder_identity_from_receipt,
    load_latent,
    require_latent_receipt,
    scientific_config_sha256,
)
from .env import (
    ACTIONS,
    Action,
    SwitchDoorLevel,
    TargetColor,
    frame_id,
    layout_from_dict,
    shortest_plan,
    step,
)
from .models import (
    ActionPredictor,
    EventEncoder,
    HistoryEncoder,
    HistoryValue,
    encode_support_context,
    history_jepa_action_scores,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _model_state_sha256(models: tuple[torch.nn.Module, ...]) -> str:
    digest = hashlib.sha256()
    for model_index, model in enumerate(models):
        for name, value in sorted(model.state_dict().items()):
            tensor = value.detach().cpu().contiguous()
            digest.update(f"{model_index}:{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _checkpoint_grid_sha256(checkpoint_dir: str | Path, config: dict[str, Any]) -> dict[str, str]:
    directory = Path(checkpoint_dir)
    expected = {f"seed_{int(seed)}.pt" for seed in config["training"]["seeds"]}
    observed = {path.name for path in directory.glob("seed_*.pt")}
    if observed != expected:
        raise ContractError("confirmation checkpoint filename grid differs")
    return {name: _file_sha256(directory / name) for name in sorted(expected)}


def _load_checkpoint(
    path: Path,
    *,
    config: dict[str, Any],
    device: torch.device,
    encoder_identity: dict[str, Any] | None = None,
) -> tuple[ActionPredictor, EventEncoder, HistoryEncoder, HistoryValue, float, int]:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("checkpoint_schema") != "switchdoor-action-jepa-v3-history-goal-v1":
        raise ContractError(f"checkpoint schema differs: {path}")
    if value.get("protocol_id") != config["protocol_id"]:
        raise ContractError(f"checkpoint protocol differs: {path}")
    if value.get("model_config") != config["model"]:
        raise ContractError(f"checkpoint model config differs: {path}")
    if value.get("training_config") != config["training"]:
        raise ContractError(f"checkpoint training config differs: {path}")
    if value.get("scientific_config_sha256") != scientific_config_sha256(config):
        raise ContractError(f"checkpoint scientific config differs: {path}")
    if encoder_identity is not None and value.get("encoder_identity") != encoder_identity:
        raise ContractError(f"checkpoint encoder identity differs: {path}")
    context_contract = value.get("context_contract", {})
    if (
        context_contract.get("L2_L3_updates") != "none; context remains fixed"
        or context_contract.get("predicted_events_write_history") is not False
    ):
        raise ContractError(f"checkpoint context contract differs: {path}")
    seed = int(value.get("seed", -1))
    if seed not in {int(item) for item in config["training"]["seeds"]}:
        raise ContractError(f"checkpoint seed is not registered: {path}")
    model_config = config["model"]
    predictor = ActionPredictor(model_config).to(device)
    event_encoder = EventEncoder(model_config).to(device)
    history_encoder = HistoryEncoder(model_config).to(device)
    history_value = HistoryValue(model_config).to(device)
    for model, key in (
        (predictor, "predictor"),
        (event_encoder, "event_encoder"),
        (history_encoder, "history_encoder"),
        (history_value, "history_value"),
    ):
        model.load_state_dict(value[key], strict=True)
        model.eval()
        if any(parameter.requires_grad for parameter in model.parameters()):
            for parameter in model.parameters():
                parameter.requires_grad_(False)
    residual_scale = float(value["residual_scale"])
    if not np.isfinite(residual_scale) or residual_scale <= 0:
        raise ContractError(f"checkpoint residual scale is invalid: {path}")
    return predictor, event_encoder, history_encoder, history_value, residual_scale, seed


def _latent(identity: str, *, base: Path, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(load_latent(identity, base=base).astype(np.float32)).to(device)


def _support_context(
    record: dict[str, Any],
    *,
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    base: Path,
    device: torch.device,
) -> torch.Tensor:
    events = record["support"]["events"]
    if not events or events[-1]["status"] != "WIN":
        raise ContractError("confirmation support must be a complete real L1 success")
    current = torch.stack(
        [_latent(str(row["frame_id"]), base=base, device=device) for row in events]
    )
    successor = torch.stack(
        [_latent(str(row["next_frame_id"]), base=base, device=device) for row in events]
    )
    action = torch.tensor([int(row["action"]) for row in events], device=device)
    status = torch.tensor([1 if row["status"] == "WIN" else 0 for row in events], device=device)
    lengths = torch.tensor([len(events)], device=device)
    with torch.inference_mode():
        return encode_support_context(
            event_encoder,
            history_encoder,
            current.unsqueeze(0),
            action.unsqueeze(0),
            successor.unsqueeze(0),
            status.unsqueeze(0),
            lengths,
        )


def _scores(
    latent: torch.Tensor,
    context: torch.Tensor,
    *,
    predictor: ActionPredictor,
    value: HistoryValue,
    residual_scale: float,
    layout: Any,
    state: Any,
    base: Path,
    device: torch.device,
    resolution: int,
    oracle_next: bool,
) -> torch.Tensor:
    with torch.inference_mode():
        if not oracle_next:
            return history_jepa_action_scores(
                predictor,
                value,
                latent,
                context,
                residual_scale=residual_scale,
            )[0]
        successors = []
        for action in ACTIONS:
            successor = step(layout, state, action, None)
            identity, _ = frame_id(layout, successor, resolution=resolution)
            successors.append(_latent(identity, base=base, device=device))
        expanded_context = context.expand(len(ACTIONS), -1)
        return value(torch.stack(successors), expanded_context)


def run_episode(
    *,
    layout: Any,
    target_color: str,
    context: torch.Tensor,
    predictor: ActionPredictor,
    value: HistoryValue,
    residual_scale: float,
    oracle_steps: int,
    action_cap: int,
    resolution: int,
    base: Path,
    device: torch.device,
    oracle_next: bool = False,
) -> dict[str, Any]:
    game = SwitchDoorLevel(layout, TargetColor(target_color), resolution=resolution)
    observation = game.reset()
    first_target: str | None = None
    wrong_goal_visits = 0
    invalid_actions = 0
    actions: list[str] = []
    opened_door = False
    for _ in range(action_cap):
        identity = hashlib.sha256(observation.png).hexdigest()
        current = _latent(identity, base=base, device=device).unsqueeze(0)
        scores = _scores(
            current,
            context,
            predictor=predictor,
            value=value,
            residual_scale=residual_scale,
            layout=layout,
            state=game.state,
            base=base,
            device=device,
            resolution=resolution,
            oracle_next=oracle_next,
        )
        if tuple(scores.shape) != (5,) or not torch.isfinite(scores).all():
            raise ContractError("controller must emit five finite action scores")
        action = Action(int(torch.argmax(scores).item()))
        before = game.state
        observation = game.act(action)
        after = game.state
        invalid_actions += int(after == before)
        opened_door |= after.door_open
        actions.append(action.name)
        entered_goal: str | None = None
        if after.agent == layout.green_goal and before.agent != layout.green_goal:
            entered_goal = "green"
        elif after.agent == layout.blue_goal and before.agent != layout.blue_goal:
            entered_goal = "blue"
        if entered_goal is not None:
            if first_target is None:
                first_target = entered_goal
            wrong_goal_visits += int(entered_goal != target_color)
        if observation.status == "WIN":
            action_count = len(actions)
            if action_count < oracle_steps:
                raise ContractError("successful episode beats exact oracle steps")
            return {
                "success": True,
                "actions": actions,
                "action_count": action_count,
                "efficiency": (oracle_steps / action_count) ** 2,
                "first_target": first_target,
                "first_target_correct": first_target == target_color,
                "wrong_goal_visits": wrong_goal_visits,
                "invalid_actions": invalid_actions,
                "opened_door": opened_door,
                "failure_phase": "success",
            }
    phase = (
        "before_open"
        if not opened_door
        else "wrong_goal"
        if wrong_goal_visits
        else "after_open_navigation"
    )
    return {
        "success": False,
        "actions": actions,
        "action_count": action_cap,
        "efficiency": 0.0,
        "first_target": first_target,
        "first_target_correct": first_target == target_color,
        "wrong_goal_visits": wrong_goal_visits,
        "invalid_actions": invalid_actions,
        "opened_door": opened_door,
        "failure_phase": phase,
    }


def _predictor_diagnostics(
    predictor: ActionPredictor,
    *,
    residual_scale: float,
    base: Path,
    device: torch.device,
) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in load_predictor_rows("selection", base=base):
        grouped[str(row["state_id"])].append(row)
    correct: list[float] = []
    shuffled: list[float] = []
    with torch.inference_mode():
        for rows in grouped.values():
            rows.sort(key=lambda row: int(row["action"]))
            if [int(row["action"]) for row in rows] != list(range(5)):
                raise ContractError("predictor diagnostics require five actions per state")
            current = _latent(str(rows[0]["frame_id"]), base=base, device=device)
            expanded = current.unsqueeze(0).expand(5, -1, -1)
            actions = torch.arange(5, device=device)
            real = torch.stack(
                [_latent(str(row["next_frame_id"]), base=base, device=device) for row in rows]
            )
            predicted = predictor.predict_next(expanded, actions, residual_scale)
            correct.append(float((predicted - real).square().mean()))
            shuffled.append(
                float(
                    (
                        predictor.predict_next(expanded, torch.roll(actions, 1), residual_scale)
                        - real
                    )
                    .square()
                    .mean()
                )
            )
    return {
        "states": float(len(grouped)),
        "correct_action_mse": float(np.mean(correct)),
        "action_shuffle_mse": float(np.mean(shuffled)),
    }


def _value_diagnostics(
    predictor: ActionPredictor,
    event_encoder: EventEncoder,
    history_encoder: HistoryEncoder,
    value: HistoryValue,
    *,
    residual_scale: float,
    base: Path,
    device: torch.device,
) -> dict[str, float]:
    games = {
        str(record["game_id"]): record
        for record in load_private_game_records("selection", base=base)
    }
    contexts = {
        game_id: _support_context(
            record,
            event_encoder=event_encoder,
            history_encoder=history_encoder,
            base=base,
            device=device,
        )
        for game_id, record in games.items()
    }
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in load_query_rows("selection", base=base):
        grouped[(str(row["game_id"]), int(row["level_index"]), str(row["state_id"]))].append(row)
    value_mae: list[float] = []
    rank_agreement: list[float] = []
    with torch.inference_mode():
        for (game_id, _level, _state), branches in grouped.items():
            branches.sort(key=lambda row: int(row["action"]))
            if [int(row["action"]) for row in branches] != list(range(5)):
                raise ContractError("value diagnostics require five actions per query state")
            current = _latent(str(branches[0]["frame_id"]), base=base, device=device)
            expanded = current.unsqueeze(0).expand(5, -1, -1)
            actions = torch.arange(5, device=device)
            real = torch.stack(
                [_latent(str(row["next_frame_id"]), base=base, device=device) for row in branches]
            )
            predicted = predictor.predict_next(expanded, actions, residual_scale)
            context = contexts[game_id].expand(5, -1)
            real_scores = value(real, context)
            predicted_scores = value(predicted, context)
            value_mae.append(float((real_scores - predicted_scores).abs().mean()))
            rank_agreement.append(float(int(real_scores.argmax() == predicted_scores.argmax())))
    return {
        "states": float(len(grouped)),
        "real_predicted_successor_value_mae": float(np.mean(value_mae)),
        "real_predicted_five_action_rank_agreement": float(np.mean(rank_agreement)),
    }


def _paired_bootstrap(rows: list[dict[str, Any]], *, config: dict[str, Any]) -> dict[str, Any]:
    primary = [row for row in rows if int(row["level"]) == 2 and row["diagnostic"] == "formal"]
    crossed: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for row in primary:
        crossed[str(row["root_id"])][int(row["seed"])][str(row["arm"])].append(
            float(row["efficiency"])
        )
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    roots = sorted(crossed)
    differences: list[float] = []
    for root in roots:
        seed_differences = []
        for seed in seeds:
            by_arm = crossed[root][seed]
            if not by_arm["carry_history"] or not by_arm["reset_history"]:
                raise ContractError("paired L2 evaluation grid is incomplete")
            seed_differences.append(
                float(np.mean(by_arm["carry_history"])) - float(np.mean(by_arm["reset_history"]))
            )
        differences.append(float(np.mean(seed_differences)))
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(int(config["evaluation"]["bootstrap_seed"]))
    bootstrap = np.asarray(
        [
            float(rng.choice(values, size=len(values), replace=True).mean())
            for _ in range(int(config["evaluation"]["bootstrap_resamples"]))
        ]
    )
    ci95 = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    decision = "positive" if ci95[0] > 0 else "negative" if ci95[1] < 0 else "inconclusive"
    return {
        "base_game_roots": len(roots),
        "mean_efficiency_difference": float(values.mean()),
        "ci95": ci95,
        "decision": decision,
        "by_seed": {
            str(seed): float(
                np.mean(
                    [
                        np.mean(crossed[root][seed]["carry_history"])
                        - np.mean(crossed[root][seed]["reset_history"])
                        for root in roots
                    ]
                )
            )
            for seed in seeds
        },
    }


def _swap_bootstrap(
    formal_carry: dict[tuple[int, str, str], dict[str, Any]],
    swapped: dict[tuple[int, str, str], dict[str, Any]],
    *,
    config: dict[str, Any],
) -> dict[str, Any]:
    roots = sorted({key[1] for key in formal_carry})
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    colors = ("green", "blue")
    directional_flips = np.asarray(
        [
            np.mean(
                [
                    float(
                        formal_carry[(seed, root, color)]["first_target"] == color
                        and swapped[(seed, root, color)]["first_target"]
                        == ("blue" if color == "green" else "green")
                    )
                    for seed in seeds
                    for color in colors
                ]
            )
            for root in roots
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(int(config["evaluation"]["bootstrap_seed"]) + 1)
    bootstrap = np.asarray(
        [
            float(rng.choice(directional_flips, size=len(directional_flips), replace=True).mean())
            for _ in range(int(config["evaluation"]["bootstrap_resamples"]))
        ]
    )
    ci95 = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    decision = "positive" if ci95[0] > 0.5 else "negative" if ci95[1] < 0.5 else "inconclusive"
    return {
        "base_game_roots": len(roots),
        "mean_directional_flip_rate": float(directional_flips.mean()),
        "qualification_threshold": 0.5,
        "ci95": ci95,
        "decision": decision,
    }


def score_rows(rows: list[dict[str, Any]], *, config: dict[str, Any]) -> dict[str, Any]:
    expected_formal = (
        int(config["data"]["root_counts"]["confirmation"])
        * 2
        * len(config["training"]["seeds"])
        * 2
        * 2
    )
    formal = [row for row in rows if row["diagnostic"] == "formal"]
    if len(formal) != expected_formal:
        raise ContractError("formal confirmation denominator differs")
    seeds = {int(seed) for seed in config["training"]["seeds"]}
    roots = {str(row["root_id"]) for row in formal}
    colors = {"green", "blue"}
    expected_keys = {
        (seed, root, color, level, arm)
        for seed in seeds
        for root in roots
        for color in colors
        for level in (2, 3)
        for arm in config["evaluation"]["arms"]
    }
    observed_keys = {
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            int(row["level"]),
            str(row["arm"]),
        )
        for row in formal
    }
    if (
        len(roots) != int(config["data"]["root_counts"]["confirmation"])
        or observed_keys != expected_keys
        or len(observed_keys) != len(formal)
    ):
        raise ContractError("formal confirmation pairing grid is incomplete or duplicated")
    summary: dict[str, Any] = {}
    for level in (2, 3):
        summary[f"L{level}"] = {}
        for arm in config["evaluation"]["arms"]:
            selected = [row for row in formal if int(row["level"]) == level and row["arm"] == arm]
            summary[f"L{level}"][arm] = {
                "episodes": len(selected),
                "success_rate": float(np.mean([bool(row["success"]) for row in selected])),
                "mean_efficiency": float(np.mean([float(row["efficiency"]) for row in selected])),
                "first_target_correct_rate": float(
                    np.mean([bool(row["first_target_correct"]) for row in selected])
                ),
                "mean_wrong_goal_visits": float(
                    np.mean([int(row["wrong_goal_visits"]) for row in selected])
                ),
            }
    swap = [row for row in rows if row["diagnostic"] == "opposite_target_swap"]
    oracle_next = [row for row in rows if row["diagnostic"] == "oracle_next"]
    expected_diagnostic = len(roots) * len(seeds) * len(colors)
    if len(swap) != expected_diagnostic or len(oracle_next) != expected_diagnostic:
        raise ContractError("registered diagnostic denominator differs")
    expected_diagnostic_keys = {
        (seed, root, color) for seed in seeds for root in roots for color in colors
    }
    oracle_next_keys = {
        (int(row["seed"]), str(row["root_id"]), str(row["target_color"])) for row in oracle_next
    }
    if oracle_next_keys != expected_diagnostic_keys or len(oracle_next_keys) != len(oracle_next):
        raise ContractError("oracle-next diagnostic pairing grid is incomplete or duplicated")
    formal_carry_l2 = {
        (int(row["seed"]), str(row["root_id"]), str(row["target_color"])): row
        for row in formal
        if int(row["level"]) == 2 and row["arm"] == "carry_history"
    }
    swap_by_key = {
        (int(row["seed"]), str(row["root_id"]), str(row["target_color"])): row for row in swap
    }
    if (
        set(formal_carry_l2) != expected_diagnostic_keys
        or set(swap_by_key) != expected_diagnostic_keys
        or len(swap_by_key) != len(swap)
    ):
        raise ContractError("opposite-target swap is not paired to formal Carry")
    primary = _paired_bootstrap(rows, config=config)
    mechanism = _swap_bootstrap(formal_carry_l2, swap_by_key, config=config)
    summary["primary_L2_carry_minus_reset"] = primary
    summary["opposite_target_swap"] = {
        "episodes": len(swap),
        "first_target_correct_rate": float(
            np.mean([bool(row["first_target_correct"]) for row in swap])
        ),
        "mean_efficiency": float(np.mean([float(row["efficiency"]) for row in swap])),
        "carry_minus_swapped_first_target_correct": float(
            np.mean(
                [
                    float(formal_carry_l2[key]["first_target_correct"])
                    - float(swap_by_key[key]["first_target_correct"])
                    for key in formal_carry_l2
                ]
            )
        ),
        "carry_minus_swapped_efficiency": float(
            np.mean(
                [
                    float(formal_carry_l2[key]["efficiency"])
                    - float(swap_by_key[key]["efficiency"])
                    for key in formal_carry_l2
                ]
            )
        ),
        "directional_flip_bootstrap": mechanism,
    }
    summary["oracle_next_carry"] = {
        "episodes": len(oracle_next),
        "success_rate": float(np.mean([bool(row["success"]) for row in oracle_next])),
        "mean_efficiency": float(np.mean([float(row["efficiency"]) for row in oracle_next])),
    }
    summary["qualified_positive"] = bool(
        primary["decision"] == "positive" and mechanism["decision"] == "positive"
    )
    return summary


def evaluate(
    *,
    checkpoint_dir: str | Path,
    device: str,
    output_path: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root)
    output = Path(output_path)
    if output.exists():
        raise ContractError("confirmation output already exists; attempts are not overwritten")
    train_receipt = require_latent_receipt(("train", "selection"), base=root)
    encoder_identity = encoder_identity_from_receipt(train_receipt)
    confirmation_receipt = require_latent_receipt(("confirmation",), base=root)
    grid = _checkpoint_grid_sha256(checkpoint_dir, config)
    if confirmation_receipt.get("checkpoint_grid_sha256") != grid:
        raise ContractError("confirmation checkpoint grid differs from latent receipt")
    roots = {str(row["root_id"]): row for row in load_base_roots("confirmation", base=root)}
    games = load_private_game_records("confirmation", base=root)
    games_by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for game in games:
        games_by_root[str(game["root_id"])][str(game["private_target_color"])] = game
    if any(set(twins) != {"green", "blue"} for twins in games_by_root.values()):
        raise ContractError("confirmation lacks an opposite-target twin")
    resolution = int(config["task"]["render_resolution"])
    cap_factor = float(config["evaluation"]["action_cap_oracle_factor"])
    torch_device = torch.device(device)
    rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    for seed in config["training"]["seeds"]:
        predictor, event_encoder, history_encoder, value, scale, loaded_seed = _load_checkpoint(
            Path(checkpoint_dir) / f"seed_{int(seed)}.pt",
            config=config,
            device=torch_device,
            encoder_identity=encoder_identity,
        )
        evaluated_models = (predictor, event_encoder, history_encoder, value)
        parameter_sha256_before = _model_state_sha256(evaluated_models)
        diagnostics[str(seed)] = {
            "predictor": _predictor_diagnostics(
                predictor, residual_scale=scale, base=root, device=torch_device
            ),
            "value": _value_diagnostics(
                predictor,
                event_encoder,
                history_encoder,
                value,
                residual_scale=scale,
                base=root,
                device=torch_device,
            ),
            "test_time_parameter_sha256_before": parameter_sha256_before,
        }
        for root_id, twins in games_by_root.items():
            root_row = roots[root_id]
            contexts = {
                color: _support_context(
                    twins[color],
                    event_encoder=event_encoder,
                    history_encoder=history_encoder,
                    base=root,
                    device=torch_device,
                )
                for color in ("green", "blue")
            }
            zero = history_encoder.zero_context(1, device=torch_device)
            for color, game in twins.items():
                for level in (2, 3):
                    layout = layout_from_dict(root_row["levels"][level - 1]["layout"])
                    oracle_steps = len(shortest_plan(layout, color))
                    action_cap = max(oracle_steps, int(np.ceil(oracle_steps * cap_factor)))
                    common = {
                        "seed": loaded_seed,
                        "root_id": root_id,
                        "game_id": game["game_id"],
                        "target_color": color,
                        "level": level,
                        "oracle_steps": oracle_steps,
                        "action_cap": action_cap,
                    }
                    for arm, context in (
                        ("carry_history", contexts[color]),
                        ("reset_history", zero),
                    ):
                        rows.append(
                            {
                                **common,
                                "arm": arm,
                                "diagnostic": "formal",
                                **run_episode(
                                    layout=layout,
                                    target_color=color,
                                    context=context,
                                    predictor=predictor,
                                    value=value,
                                    residual_scale=scale,
                                    oracle_steps=oracle_steps,
                                    action_cap=action_cap,
                                    resolution=resolution,
                                    base=root,
                                    device=torch_device,
                                ),
                            }
                        )
                    if level == 2:
                        opposite = "blue" if color == "green" else "green"
                        rows.append(
                            {
                                **common,
                                "arm": "carry_history",
                                "diagnostic": "opposite_target_swap",
                                **run_episode(
                                    layout=layout,
                                    target_color=color,
                                    context=contexts[opposite],
                                    predictor=predictor,
                                    value=value,
                                    residual_scale=scale,
                                    oracle_steps=oracle_steps,
                                    action_cap=action_cap,
                                    resolution=resolution,
                                    base=root,
                                    device=torch_device,
                                ),
                            }
                        )
                        rows.append(
                            {
                                **common,
                                "arm": "carry_history",
                                "diagnostic": "oracle_next",
                                **run_episode(
                                    layout=layout,
                                    target_color=color,
                                    context=contexts[color],
                                    predictor=predictor,
                                    value=value,
                                    residual_scale=scale,
                                    oracle_steps=oracle_steps,
                                    action_cap=action_cap,
                                    resolution=resolution,
                                    base=root,
                                    device=torch_device,
                                    oracle_next=True,
                                ),
                            }
                        )
        parameter_sha256_after = _model_state_sha256(evaluated_models)
        if parameter_sha256_after != parameter_sha256_before:
            raise ContractError("model parameters changed during confirmation")
        diagnostics[str(seed)]["test_time_parameter_sha256_after"] = parameter_sha256_after
        diagnostics[str(seed)]["test_time_parameter_updates"] = False
    report = {
        "protocol_id": config["protocol_id"],
        "checkpoint_grid_sha256": grid,
        "rows": rows,
        "diagnostics": diagnostics,
        "summary": score_rows(rows, config=config),
    }
    write_json(output, report)
    return report
