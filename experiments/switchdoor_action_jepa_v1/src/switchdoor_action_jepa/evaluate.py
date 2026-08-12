from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import ContractError, experiment_root, load_config, write_json
from .data import load_layouts
from .encoder import FEATURE_SHAPE, load_latent, require_latent_receipt
from .env import (
    ACTIONS,
    Action,
    Layout,
    OneButtonGame,
    render_png,
    step,
)
from .models import ActionPredictor, DirectQ, StateValue, jepa_action_scores


def _load_checkpoint(
    path: Path,
    *,
    config: dict[str, Any],
    encoder_identity: dict[str, Any],
    device: torch.device,
):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("protocol_id") != config["protocol_id"]:
        raise ContractError(f"checkpoint protocol differs: {path}")
    if value.get("model_config") != config["model"]:
        raise ContractError(f"checkpoint model config differs: {path}")
    if value.get("encoder_identity") != encoder_identity:
        raise ContractError(f"checkpoint encoder identity differs: {path}")
    seed = int(value.get("seed", -1))
    if seed not in {int(item) for item in config["training"]["seeds"]}:
        raise ContractError(f"checkpoint seed is not registered: {path}")
    model_config = config["model"]
    predictor = ActionPredictor(model_config).to(device)
    state_value = StateValue(model_config).to(device)
    direct_q = DirectQ(model_config).to(device)
    predictor.load_state_dict(value["predictor"], strict=True)
    state_value.load_state_dict(value["value"], strict=True)
    direct_q.load_state_dict(value["direct_q"], strict=True)
    predictor.eval()
    state_value.eval()
    direct_q.eval()
    residual_scale = float(value["residual_scale"])
    if not np.isfinite(residual_scale) or residual_scale <= 0:
        raise ContractError(f"checkpoint residual scale is invalid: {path}")
    return predictor, state_value, direct_q, residual_scale, seed


def _cached_png_latent(png: bytes, *, base: Path, device: torch.device) -> torch.Tensor:
    identity = hashlib.sha256(png).hexdigest()
    latent = load_latent(identity, base=base).astype(np.float32)
    return torch.from_numpy(latent).unsqueeze(0).to(device)


def _scores_for_arm(
    arm: str,
    latent: torch.Tensor,
    *,
    predictor: ActionPredictor,
    value: StateValue,
    direct_q: DirectQ,
    residual_scale: float,
    oracle_next_latents: torch.Tensor | None,
) -> torch.Tensor:
    with torch.inference_mode():
        if arm == "action_jepa_value":
            return jepa_action_scores(predictor, value, latent, residual_scale=residual_scale)[0]
        if arm == "direct_q":
            return direct_q(latent)[0]
        if arm == "oracle_next_value":
            if oracle_next_latents is None or tuple(oracle_next_latents.shape) != (
                5,
                *FEATURE_SHAPE,
            ):
                raise ContractError("oracle-next arm requires five real successor latents")
            return value(oracle_next_latents)
    raise ContractError(f"unknown evaluation arm: {arm}")


def run_episode(
    layout: Layout,
    *,
    arm: str,
    predictor: ActionPredictor,
    value: StateValue,
    direct_q: DirectQ,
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
    opened = False
    for _time_step in range(action_cap):
        latent = _cached_png_latent(observation.png, base=base, device=device)
        oracle_next: torch.Tensor | None = None
        if arm == "oracle_next_value":
            successor_latents = []
            for action in ACTIONS:
                successor = step(layout, game.state, action)
                successor_latents.append(
                    _cached_png_latent(
                        render_png(layout, successor, resolution=resolution),
                        base=base,
                        device=device,
                    )[0]
                )
            oracle_next = torch.stack(successor_latents)
        scores = _scores_for_arm(
            arm,
            latent,
            predictor=predictor,
            value=value,
            direct_q=direct_q,
            residual_scale=residual_scale,
            oracle_next_latents=oracle_next,
        )
        if not torch.isfinite(scores).all():
            raise ContractError("controller emitted non-finite action scores")
        action = Action(int(torch.argmax(scores).item()))
        before = game.state
        observation = game.act(action)
        actions.append(action.name)
        invalid_actions += int(game.state == before)
        opened |= game.state.door_open
        if observation.status == "WIN":
            return {
                "success": True,
                "actions": actions,
                "action_count": len(actions),
                "invalid_actions": invalid_actions,
                "opened_door": opened,
            }
    return {
        "success": False,
        "actions": actions,
        "action_count": action_cap,
        "invalid_actions": invalid_actions,
        "opened_door": opened,
    }


def evaluate(
    *,
    checkpoint_dir: str | Path,
    device: str,
    output_path: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else base
    config = load_config(root / "config" / "experiment.json")
    train_receipt = require_latent_receipt(("train", "selection"), base=root)
    require_latent_receipt(("confirmation",), base=root)
    encoder_identity = {
        "factory": train_receipt["factory"],
        "feature_contract": train_receipt["feature_contract"],
        "train_selection_frame_set_sha256": train_receipt["frame_set_sha256"],
        "train_selection_latent_set_sha256": train_receipt["latent_set_sha256"],
    }
    torch_device = torch.device(device)
    expected_names = {
        f"seed_{int(seed)}.pt" for seed in config["training"]["seeds"]
    }
    checkpoints_by_name = {
        path.name: path for path in Path(checkpoint_dir).glob("seed_*.pt")
    }
    if set(checkpoints_by_name) != expected_names:
        raise ContractError("confirmation checkpoint filename grid differs")
    checkpoints = [checkpoints_by_name[name] for name in sorted(expected_names)]
    layouts = load_layouts("confirmation", base=root)
    action_cap_factor = float(config["evaluation"]["action_cap_oracle_factor"])
    resolution = int(config["task"]["render_resolution"])
    arms = tuple(config["evaluation"]["arms"])
    output = Path(output_path)
    rows: list[dict[str, Any]] = []
    for checkpoint in checkpoints:
        predictor, value, direct_q, scale, seed = _load_checkpoint(
            checkpoint,
            config=config,
            encoder_identity=encoder_identity,
            device=torch_device,
        )
        for root_id, layout, oracle_actions in layouts:
            cap = max(oracle_actions, int(np.ceil(oracle_actions * action_cap_factor)))
            for arm in arms:
                episode = run_episode(
                    layout,
                    arm=arm,
                    predictor=predictor,
                    value=value,
                    direct_q=direct_q,
                    residual_scale=scale,
                    action_cap=cap,
                    resolution=resolution,
                    device=torch_device,
                    base=root,
                )
                rows.append(
                    {
                        "seed": seed,
                        "layout_id": root_id,
                        "arm": arm,
                        "oracle_actions": oracle_actions,
                        "action_cap": cap,
                        **episode,
                    }
                )
    summary = score_rows(rows, config=config)
    report = {"protocol_id": config["protocol_id"], "rows": rows, "summary": summary}
    write_json(output, report)
    return report


def score_rows(rows: list[dict[str, Any]], *, config: dict[str, Any]) -> dict[str, Any]:
    seeds = {int(seed) for seed in config["training"]["seeds"]}
    root_counts = int(config["data"]["root_counts"]["confirmation"])
    arms = tuple(config["evaluation"]["arms"])
    expected = len(seeds) * root_counts * len(arms)
    if len(rows) != expected:
        raise ContractError(f"evaluation denominator differs: expected {expected}, got {len(rows)}")
    keys: set[tuple[int, str, str]] = set()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        seed, root_id, arm = int(row["seed"]), str(row["layout_id"]), str(row["arm"])
        key = (seed, root_id, arm)
        if seed not in seeds or arm not in arms or key in keys:
            raise ContractError("evaluation contains an unknown or duplicate episode")
        keys.add(key)
        grouped[arm].append(row)
    roots_seen = {root_id for _, root_id, _ in keys}
    if len(roots_seen) != root_counts:
        raise ContractError("evaluation confirmation root count differs")
    if keys != {(seed, root_id, arm) for seed in seeds for root_id in roots_seen for arm in arms}:
        raise ContractError("evaluation grid is incomplete")
    summary: dict[str, Any] = {}
    for arm in arms:
        arm_rows = grouped[arm]
        success = np.asarray([bool(row["success"]) for row in arm_rows], dtype=np.float64)
        efficiency = np.asarray(
            [
                (float(row["oracle_actions"]) / float(row["action_count"]))
                if row["success"]
                else 0.0
                for row in arm_rows
            ],
            dtype=np.float64,
        )
        if any(
            row["success"] and int(row["action_count"]) < int(row["oracle_actions"])
            for row in arm_rows
        ):
            raise ContractError("a successful episode beats the exact oracle distance")
        summary[arm] = {
            "episodes": len(arm_rows),
            "success_rate": float(success.mean()),
            "oracle_normalized_efficiency": float(efficiency.mean()),
            "door_open_rate": float(np.mean([bool(row["opened_door"]) for row in arm_rows])),
            "mean_invalid_actions": float(
                np.mean([int(row["invalid_actions"]) for row in arm_rows])
            ),
        }
    roots: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["arm"] in {"action_jepa_value", "direct_q"}:
            roots[str(row["layout_id"])][str(row["arm"])].append(float(bool(row["success"])))
    differences = np.asarray(
        [
            np.mean(values["action_jepa_value"]) - np.mean(values["direct_q"])
            for values in roots.values()
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(int(config["evaluation"]["bootstrap_seed"]))
    resamples = int(config["evaluation"]["bootstrap_resamples"])
    bootstrap = np.asarray(
        [
            float(rng.choice(differences, size=len(differences), replace=True).mean())
            for _ in range(resamples)
        ]
    )
    ci95 = [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))]
    if ci95[0] > 0:
        decision = "positive_registered_seed_set"
    elif ci95[1] < 0:
        decision = "negative"
    else:
        decision = "inconclusive"
    summary["paired_action_jepa_minus_direct_q"] = {
        "layout_roots": len(differences),
        "mean_success_difference": float(differences.mean()),
        "ci95": ci95,
        "decision": decision,
        "estimand": "new-layout effect averaged over the three registered training seeds",
    }
    by_seed: dict[str, dict[str, Any]] = {}
    for seed in sorted(seeds):
        seed_rows = [
            row
            for row in rows
            if int(row["seed"]) == seed
            and row["arm"] in {"action_jepa_value", "direct_q"}
        ]
        seed_roots: dict[str, dict[str, float]] = defaultdict(dict)
        for row in seed_rows:
            seed_roots[str(row["layout_id"])][str(row["arm"])] = float(bool(row["success"]))
        seed_differences = [
            values["action_jepa_value"] - values["direct_q"]
            for values in seed_roots.values()
        ]
        by_seed[str(seed)] = {
            "layout_roots": len(seed_differences),
            "mean_success_difference": float(np.mean(seed_differences)),
        }
    summary["paired_action_jepa_minus_direct_q_by_seed"] = by_seed
    return summary
