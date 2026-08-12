from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ContractError, experiment_root, load_config, write_json
from .data import data_paths, load_layouts, verify_data
from .encoder import (
    checkpoint_grid,
    load_latent,
    require_latent_receipt,
    scientific_config_sha256,
)
from .env import Action, Layout, OneButtonGame, render_png, step
from .models import ActionPredictor, MatchedDirectQ, StateValue, jepa_action_scores


def _load_checkpoint(
    path: Path,
    *,
    config: dict[str, Any],
    encoder_identity: dict[str, Any],
    device: torch.device,
) -> tuple[ActionPredictor, StateValue, MatchedDirectQ, StateValue, MatchedDirectQ, float, int]:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("protocol_id") != config["protocol_id"]:
        raise ContractError(f"checkpoint protocol differs: {path}")
    if value.get("model_config") != config["model"]:
        raise ContractError(f"checkpoint model config differs: {path}")
    if value.get("training_config") != config["training"]:
        raise ContractError(f"checkpoint training config differs: {path}")
    if value.get("scientific_config_sha256") != scientific_config_sha256(config):
        raise ContractError(f"checkpoint scientific config differs: {path}")
    if value.get("encoder_identity") != encoder_identity:
        raise ContractError(f"checkpoint encoder identity differs: {path}")
    if value.get("fixed_common_candidate_t") != 20:
        raise ContractError(f"checkpoint does not use the fixed common t=20 candidate: {path}")
    seed = int(value.get("seed", -1))
    if seed not in {int(item) for item in config["training"]["seeds"]}:
        raise ContractError(f"checkpoint seed is not registered: {path}")
    model_config = config["model"]
    models: tuple[torch.nn.Module, ...] = (
        ActionPredictor(model_config).to(device),
        StateValue(model_config).to(device),
        MatchedDirectQ(model_config).to(device),
        StateValue(model_config).to(device),
        MatchedDirectQ(model_config).to(device),
    )
    keys = ("predictor", "oracle_value", "oracle_direct_q", "terminal_value", "terminal_direct_q")
    for model, key in zip(models, keys, strict=True):
        model.load_state_dict(value[key], strict=True)
        model.eval()
    scale = float(value["residual_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ContractError(f"checkpoint residual scale is invalid: {path}")
    return (*models, scale, seed)  # type: ignore[return-value]


def _cached_png_latent(png: bytes, *, base: Path, device: torch.device) -> torch.Tensor:
    identity = hashlib.sha256(png).hexdigest()
    return (
        torch.from_numpy(load_latent(identity, base=base).astype(np.float32))
        .unsqueeze(0)
        .to(device)
    )


def _arm_scores(
    arm: str,
    latent: torch.Tensor,
    *,
    predictor: ActionPredictor,
    oracle_value: StateValue,
    oracle_q: MatchedDirectQ,
    terminal_value: StateValue,
    terminal_q: MatchedDirectQ,
    residual_scale: float,
) -> torch.Tensor:
    with torch.inference_mode():
        if arm == "jepa_oracle":
            return jepa_action_scores(
                predictor, oracle_value, latent, residual_scale=residual_scale
            )[0]
        if arm == "direct_q_oracle":
            return oracle_q(latent)[0]
        if arm == "jepa_terminal":
            return jepa_action_scores(
                predictor, terminal_value, latent, residual_scale=residual_scale
            )[0]
        if arm == "direct_q_terminal":
            return terminal_q(latent)[0]
    raise ContractError(f"unknown formal arm: {arm}")


def _phase(layout: Layout, game: OneButtonGame, reached_button: bool) -> str:
    if not game.state.door_open:
        return "open_interaction" if reached_button else "before_open"
    return "after_open_navigation"


def run_episode(
    layout: Layout,
    *,
    arm: str,
    predictor: ActionPredictor,
    oracle_value: StateValue,
    oracle_q: MatchedDirectQ,
    terminal_value: StateValue,
    terminal_q: MatchedDirectQ,
    residual_scale: float,
    action_cap: int,
    resolution: int,
    device: torch.device,
    base: Path,
) -> dict[str, Any]:
    game = OneButtonGame(layout, resolution=resolution)
    observation = game.reset()
    actions: list[str] = []
    invalid_actions = 0
    reached_button = False
    for _ in range(action_cap):
        scores = _arm_scores(
            arm,
            _cached_png_latent(observation.png, base=base, device=device),
            predictor=predictor,
            oracle_value=oracle_value,
            oracle_q=oracle_q,
            terminal_value=terminal_value,
            terminal_q=terminal_q,
            residual_scale=residual_scale,
        )
        if tuple(scores.shape) != (5,) or not torch.isfinite(scores).all():
            raise ContractError("controller must emit five finite action scores")
        action = Action(int(torch.argmax(scores).item()))
        before = game.state
        reached_button |= before.agent == layout.button
        observation = game.act(action)
        reached_button |= game.state.agent == layout.button
        invalid_actions += int(game.state == before)
        actions.append(action.name)
        if observation.status == "WIN":
            return {
                "success": True,
                "actions": actions,
                "action_count": len(actions),
                "invalid_actions": invalid_actions,
                "opened_door": True,
                "failure_phase": "success",
            }
    return {
        "success": False,
        "actions": actions,
        "action_count": action_cap,
        "invalid_actions": invalid_actions,
        "opened_door": game.state.door_open,
        "failure_phase": _phase(layout, game, reached_button),
    }


def _successor_latents(
    rows: list[dict[str, Any]],
    *,
    base: Path,
    device: torch.device,
) -> torch.Tensor:
    return torch.stack(
        [
            torch.from_numpy(load_latent(str(row["next_frame_id"]), base=base).astype(np.float32))
            for row in rows
        ]
    ).to(device)


def _oracle_next_closed_loop_success(
    value_model: StateValue,
    *,
    split: str,
    base: Path,
    device: torch.device,
) -> float:
    config = load_config(base / "config" / "experiment.json")
    layouts = load_layouts(split, base=base)
    resolution = int(config["task"]["render_resolution"])
    cap_factor = float(config["evaluation"]["action_cap_oracle_factor"])
    successes = 0
    with torch.inference_mode():
        for _root_id, layout, oracle_actions in layouts:
            game = OneButtonGame(layout, resolution=resolution)
            game.reset()
            cap = max(oracle_actions, int(np.ceil(oracle_actions * cap_factor)))
            for _ in range(cap):
                successor_latents = torch.stack(
                    [
                        _cached_png_latent(
                            render_png(
                                layout,
                                step(layout, game.state, action),
                                resolution=resolution,
                            ),
                            base=base,
                            device=device,
                        )[0]
                        for action in Action
                    ]
                )
                game.act(Action(int(torch.argmax(value_model(successor_latents)).item())))
                if game.observe().status == "WIN":
                    successes += 1
                    break
    return successes / len(layouts)


def compute_diagnostics(
    *,
    split: str,
    predictor: ActionPredictor,
    oracle_value: StateValue,
    oracle_q: MatchedDirectQ,
    terminal_value: StateValue,
    terminal_q: MatchedDirectQ,
    residual_scale: float,
    base: Path,
    device: torch.device,
) -> dict[str, Any]:
    from .config import read_jsonl

    rows = read_jsonl(data_paths(base)["transitions"] / f"{split}.jsonl")
    experiment_config = load_config(base / "config" / "experiment.json")
    tie_tolerance = experiment_config["diagnostics"]["q_tie_tolerance"]
    oracle_gamma = float(experiment_config["training"]["oracle_return_gamma"])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["state_id"])].append(row)
    predictor_correct: list[float] = []
    predictor_shuffled: list[float] = []
    reports: dict[str, dict[str, list[float]]] = {
        "oracle": defaultdict(list),
        "terminal": defaultdict(list),
    }
    with torch.inference_mode():
        for branches in grouped.values():
            branches.sort(key=lambda row: int(row["action"]))
            if [int(row["action"]) for row in branches] != list(range(5)):
                raise ContractError("diagnostics require a complete five-action state")
            current = (
                torch.from_numpy(
                    load_latent(str(branches[0]["frame_id"]), base=base).astype(np.float32)
                )
                .unsqueeze(0)
                .to(device)
            )
            expanded = current.expand(5, -1, -1)
            actions = torch.arange(5, device=device)
            real = _successor_latents(branches, base=base, device=device)
            predicted = predictor.predict_next(expanded, actions, residual_scale)
            predictor_correct.append(float((predicted - real).square().mean()))
            shuffled = torch.roll(actions, 1)
            predictor_shuffled.append(
                float(
                    (predictor.predict_next(expanded, shuffled, residual_scale) - real)
                    .square()
                    .mean()
                )
            )
            optimal = {
                index
                for index, row in enumerate(branches)
                if int(row["next_distance"]) == min(int(item["next_distance"]) for item in branches)
            }
            oracle_targets = torch.tensor(
                [oracle_gamma ** int(row["next_distance"]) for row in branches],
                dtype=real.dtype,
                device=device,
            )
            for name, value_model, q_model in (
                ("oracle", oracle_value, oracle_q),
                ("terminal", terminal_value, terminal_q),
            ):
                real_scores = value_model(real)
                predicted_scores = value_model(predicted)
                q_scores = q_model(current)[0]
                reports[name]["real_predicted_value_mae"].append(
                    float((real_scores - predicted_scores).abs().mean())
                )
                real_target_mae = float((real_scores - oracle_targets).abs().mean())
                predicted_target_mae = float((predicted_scores - oracle_targets).abs().mean())
                reports[name]["real_successor_oracle_return_mae"].append(real_target_mae)
                reports[name]["predicted_successor_oracle_return_mae"].append(predicted_target_mae)
                reports[name]["predicted_minus_real_oracle_return_mae"].append(
                    predicted_target_mae - real_target_mae
                )
                reports[name]["rank_agreement"].append(
                    float(int(real_scores.argmax() == predicted_scores.argmax()))
                )
                reports[name]["oracle_next_optimal_recall"].append(
                    float(int(int(real_scores.argmax()) in optimal))
                )
                reports[name]["q_score_variance"].append(float(q_scores.var(unbiased=False)))
                tied = torch.isclose(
                    q_scores,
                    q_scores.max(),
                    rtol=float(tie_tolerance["relative"]),
                    atol=float(tie_tolerance["absolute"]),
                )
                reports[name]["q_tie"].append(float(int(tied.sum() > 1)))
                reports[name]["q_optimal_recall"].append(
                    float(int(int(q_scores.argmax()) in optimal))
                )
    reports["oracle"]["oracle_next_closed_loop_success"].append(
        _oracle_next_closed_loop_success(
            oracle_value,
            split=split,
            base=base,
            device=device,
        )
    )
    reports["terminal"]["oracle_next_closed_loop_success"].append(
        _oracle_next_closed_loop_success(
            terminal_value,
            split=split,
            base=base,
            device=device,
        )
    )
    return {
        "split": split,
        "states": len(grouped),
        "predictor": {
            "correct_action_mse": float(np.mean(predictor_correct)),
            "action_shuffle_mse": float(np.mean(predictor_shuffled)),
        },
        **{
            name: {metric: float(np.mean(values)) for metric, values in values_by_metric.items()}
            for name, values_by_metric in reports.items()
        },
    }


def evaluate(
    *, checkpoint_dir: str | Path, device: str, output_path: str | Path, base: Path | None = None
) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root)
    output = Path(output_path)
    if output.exists():
        raise ContractError("confirmation output already exists; attempts are not overwritten")
    train_receipt = require_latent_receipt(("train", "selection"), base=root)
    confirmation_receipt = require_latent_receipt(("confirmation",), base=root)
    encoder_identity = {
        "factory": train_receipt["factory"],
        "feature_contract": train_receipt["feature_contract"],
        "train_selection_frame_set_sha256": train_receipt["frame_set_sha256"],
        "train_selection_latent_set_sha256": train_receipt["latent_set_sha256"],
    }
    expected_names = {f"seed_{int(seed)}.pt" for seed in config["training"]["seeds"]}
    paths = {path.name: path for path in Path(checkpoint_dir).glob("seed_*.pt")}
    if set(paths) != expected_names:
        raise ContractError("confirmation checkpoint filename grid differs")
    if confirmation_receipt.get("checkpoint_grid_sha256") != checkpoint_grid(
        checkpoint_dir,
        config,
        encoder_identity=encoder_identity,
    ):
        raise ContractError("confirmation checkpoint grid differs from the opened receipt")
    layouts = load_layouts("confirmation", base=root)
    torch_device = torch.device(device)
    rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    for name in sorted(expected_names):
        predictor, oracle_value, oracle_q, terminal_value, terminal_q, scale, seed = (
            _load_checkpoint(
                paths[name], config=config, encoder_identity=encoder_identity, device=torch_device
            )
        )
        diagnostics[str(seed)] = compute_diagnostics(
            split="selection",
            predictor=predictor,
            oracle_value=oracle_value,
            oracle_q=oracle_q,
            terminal_value=terminal_value,
            terminal_q=terminal_q,
            residual_scale=scale,
            base=root,
            device=torch_device,
        )
        for root_id, layout, oracle_actions in layouts:
            action_cap = max(
                oracle_actions,
                int(
                    np.ceil(
                        oracle_actions * float(config["evaluation"]["action_cap_oracle_factor"])
                    )
                ),
            )
            for arm in config["evaluation"]["arms"]:
                rows.append(
                    {
                        "seed": seed,
                        "layout_id": root_id,
                        "arm": arm,
                        "oracle_actions": oracle_actions,
                        "action_cap": action_cap,
                        **run_episode(
                            layout,
                            arm=arm,
                            predictor=predictor,
                            oracle_value=oracle_value,
                            oracle_q=oracle_q,
                            terminal_value=terminal_value,
                            terminal_q=terminal_q,
                            residual_scale=scale,
                            action_cap=action_cap,
                            resolution=int(config["task"]["render_resolution"]),
                            device=torch_device,
                            base=root,
                        ),
                    }
                )
    report = {
        "protocol_id": config["protocol_id"],
        "rows": rows,
        "diagnostics": diagnostics,
        "summary": score_rows(rows, config=config),
    }
    write_json(output, report)
    return report


def _paired_bootstrap(
    rows: list[dict[str, Any]],
    *,
    left: str,
    right: str,
    config: dict[str, Any],
    apply_decision: bool = False,
) -> dict[str, Any]:
    crossed: dict[str, dict[int, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row["arm"] in {left, right}:
            crossed[str(row["layout_id"])][int(row["seed"])][str(row["arm"])] = float(
                bool(row["success"])
            )
    seeds = sorted(int(seed) for seed in config["training"]["seeds"])
    roots = sorted(crossed)
    differences = np.asarray(
        [
            np.mean([crossed[root][seed][left] - crossed[root][seed][right] for seed in seeds])
            for root in roots
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(int(config["evaluation"]["bootstrap_seed"]))
    bootstrap = np.asarray(
        [
            float(rng.choice(differences, size=len(differences), replace=True).mean())
            for _ in range(int(config["evaluation"]["bootstrap_resamples"]))
        ]
    )
    ci95 = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    decision = (
        "positive_registered_seed_set"
        if ci95[0] > 0
        else "negative"
        if ci95[1] < 0
        else "inconclusive"
    )
    result = {
        "layout_roots": len(roots),
        "mean_success_difference": float(differences.mean()),
        "ci95": ci95,
        "descriptive_only": not apply_decision,
        "by_seed": {
            str(seed): float(
                np.mean([crossed[root][seed][left] - crossed[root][seed][right] for root in roots])
            )
            for seed in seeds
        },
    }
    if apply_decision:
        result["decision"] = decision
    return result


def _factorial_interaction_bootstrap(
    rows: list[dict[str, Any]],
    *,
    config: dict[str, Any],
) -> dict[str, Any]:
    crossed: dict[str, dict[int, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        crossed[str(row["layout_id"])][int(row["seed"])][str(row["arm"])] = float(
            bool(row["success"])
        )
    seeds = sorted(int(seed) for seed in config["training"]["seeds"])
    roots = sorted(crossed)

    def contrast(root: str, seed: int) -> float:
        values = crossed[root][seed]
        return (
            values["jepa_terminal"]
            - values["direct_q_terminal"]
            - values["jepa_oracle"]
            + values["direct_q_oracle"]
        )

    differences = np.asarray(
        [np.mean([contrast(root, seed) for seed in seeds]) for root in roots],
        dtype=np.float64,
    )
    rng = np.random.default_rng(int(config["evaluation"]["bootstrap_seed"]))
    bootstrap = np.asarray(
        [
            float(rng.choice(differences, size=len(differences), replace=True).mean())
            for _ in range(int(config["evaluation"]["bootstrap_resamples"]))
        ]
    )
    ci95 = [
        float(np.quantile(bootstrap, 0.025)),
        float(np.quantile(bootstrap, 0.975)),
    ]
    return {
        "layout_roots": len(roots),
        "mean_difference_in_differences": float(differences.mean()),
        "ci95": ci95,
        "descriptive_only": True,
        "by_seed": {
            str(seed): float(np.mean([contrast(root, seed) for root in roots])) for seed in seeds
        },
    }


def _factorial_main_effect_bootstrap(
    rows: list[dict[str, Any]],
    *,
    effect: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    crossed: dict[str, dict[int, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        crossed[str(row["layout_id"])][int(row["seed"])][str(row["arm"])] = float(
            bool(row["success"])
        )
    seeds = sorted(int(seed) for seed in config["training"]["seeds"])
    roots = sorted(crossed)

    def contrast(root: str, seed: int) -> float:
        value = crossed[root][seed]
        if effect == "predictive_recipe":
            return 0.5 * (
                value["jepa_oracle"]
                - value["direct_q_oracle"]
                + value["jepa_terminal"]
                - value["direct_q_terminal"]
            )
        if effect == "training_regime":
            return 0.5 * (
                value["jepa_terminal"]
                - value["jepa_oracle"]
                + value["direct_q_terminal"]
                - value["direct_q_oracle"]
            )
        raise ContractError(f"unknown factorial main effect: {effect}")

    differences = np.asarray(
        [np.mean([contrast(root, seed) for seed in seeds]) for root in roots],
        dtype=np.float64,
    )
    rng = np.random.default_rng(int(config["evaluation"]["bootstrap_seed"]))
    bootstrap = np.asarray(
        [
            float(rng.choice(differences, size=len(differences), replace=True).mean())
            for _ in range(int(config["evaluation"]["bootstrap_resamples"]))
        ]
    )
    ci95 = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    return {
        "layout_roots": len(roots),
        "mean_effect": float(differences.mean()),
        "ci95": ci95,
        "descriptive_only": True,
        "by_seed": {
            str(seed): float(np.mean([contrast(root, seed) for root in roots])) for seed in seeds
        },
    }


def score_rows(rows: list[dict[str, Any]], *, config: dict[str, Any]) -> dict[str, Any]:
    seeds = {int(seed) for seed in config["training"]["seeds"]}
    root_count = int(config["data"]["root_counts"]["confirmation"])
    arms = tuple(config["evaluation"]["arms"])
    if len(rows) != len(seeds) * root_count * len(arms):
        raise ContractError("evaluation denominator differs")
    keys: set[tuple[int, str, str]] = set()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    valid_phases = {"success", "before_open", "open_interaction", "after_open_navigation"}
    for row in rows:
        key = (int(row["seed"]), str(row["layout_id"]), str(row["arm"]))
        if key in keys or key[0] not in seeds or key[2] not in arms:
            raise ContractError("evaluation contains an unknown or duplicate episode")
        phase = str(row["failure_phase"])
        if phase not in valid_phases or (bool(row["success"]) != (phase == "success")):
            raise ContractError("evaluation success and failure phase disagree")
        keys.add(key)
        grouped[key[2]].append(row)
    roots = {key[1] for key in keys}
    expected = {(seed, root, arm) for seed in seeds for root in roots for arm in arms}
    if len(roots) != root_count or keys != expected:
        raise ContractError("evaluation grid is incomplete")
    summary: dict[str, Any] = {}
    for arm in arms:
        arm_rows = grouped[arm]
        efficiency = [
            float(row["oracle_actions"]) / float(row["action_count"])
            if bool(row["success"])
            else 0.0
            for row in arm_rows
        ]
        if any(
            bool(row["success"]) and int(row["action_count"]) < int(row["oracle_actions"])
            for row in arm_rows
        ):
            raise ContractError("a successful episode beats the exact oracle distance")
        summary[arm] = {
            "episodes": len(arm_rows),
            "success_rate": float(np.mean([bool(row["success"]) for row in arm_rows])),
            "door_open_rate": float(np.mean([bool(row["opened_door"]) for row in arm_rows])),
            "mean_invalid_actions": float(
                np.mean([int(row["invalid_actions"]) for row in arm_rows])
            ),
            "oracle_normalized_efficiency": float(np.mean(efficiency)),
            "by_seed": {
                str(seed): {
                    "success_rate": float(
                        np.mean(
                            [bool(row["success"]) for row in arm_rows if int(row["seed"]) == seed]
                        )
                    ),
                    "door_open_rate": float(
                        np.mean(
                            [
                                bool(row["opened_door"])
                                for row in arm_rows
                                if int(row["seed"]) == seed
                            ]
                        )
                    ),
                    "mean_invalid_actions": float(
                        np.mean(
                            [
                                int(row["invalid_actions"])
                                for row in arm_rows
                                if int(row["seed"]) == seed
                            ]
                        )
                    ),
                }
                for seed in sorted(seeds)
            },
            "failure_phase_counts": {
                phase: sum(str(row["failure_phase"]) == phase for row in arm_rows)
                for phase in ("success", "before_open", "open_interaction", "after_open_navigation")
            },
        }
    summary["primary_jepa_terminal_minus_direct_q_terminal"] = _paired_bootstrap(
        rows,
        left="jepa_terminal",
        right="direct_q_terminal",
        config=config,
        apply_decision=True,
    )
    summary["secondary_jepa_oracle_minus_direct_q_oracle"] = _paired_bootstrap(
        rows, left="jepa_oracle", right="direct_q_oracle", config=config
    )
    summary["jepa_terminal_minus_jepa_oracle"] = _paired_bootstrap(
        rows, left="jepa_terminal", right="jepa_oracle", config=config
    )
    summary["direct_q_terminal_minus_direct_q_oracle"] = _paired_bootstrap(
        rows, left="direct_q_terminal", right="direct_q_oracle", config=config
    )
    summary["predictive_control_recipe_main_effect_descriptive"] = _factorial_main_effect_bootstrap(
        rows,
        effect="predictive_recipe",
        config=config,
    )
    summary["training_regime_main_effect_descriptive"] = _factorial_main_effect_bootstrap(
        rows,
        effect="training_regime",
        config=config,
    )
    summary["recipe_by_training_regime_interaction_descriptive"] = _factorial_interaction_bootstrap(
        rows, config=config
    )
    return summary
