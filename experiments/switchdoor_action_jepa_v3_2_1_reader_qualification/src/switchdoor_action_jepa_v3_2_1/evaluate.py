from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .config import (
    CONDITION_IDS,
    READER_IDS,
    SUCCESSOR_MODES,
    ContractError,
    experiment_root,
    load_config,
    write_json,
)
from .data import (
    BeliefTwinDataset,
    LatentStore,
    belief_records_by_root_color,
    collate_belief_batch,
    donor_dyad_id,
    load_base_roots,
    same_color_donor_map,
    verify_data,
)
from .encoder import (
    checkpoint_grid_sha256,
    external_v32_grid,
    file_sha256,
    require_latent_receipt,
    scientific_config_sha256,
)
from .env import (
    Action,
    TargetColor,
    initial_state,
    layout_from_dict,
    shortest_plan,
    step,
)
from .models import (
    ACTION_COUNT,
    READER_TOKEN_COUNTS,
    build_reader,
    candidate_successors,
    dual_target_action_values,
    parameter_count,
    reader_architecture_identity,
    reader_token_key,
    weighted_action_scores,
)
from .train import V321_CHECKPOINT_SCHEMA, _load_external_v32, _state_dict_sha256


def _to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _reader_checkpoint_path(root: str | Path, reader_id: str, seed: int) -> Path:
    return Path(root) / reader_id / f"seed_{seed}.pt"


def _load_reader(
    checkpoint_root: str | Path,
    *,
    reader_id: str,
    seed: int,
    config: Mapping[str, Any],
    device: torch.device,
    train_selection_latent_receipt_sha256: str,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    path = _reader_checkpoint_path(checkpoint_root, reader_id, seed)
    if not path.is_file():
        raise ContractError(f"missing reader checkpoint: {path}")
    value = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "checkpoint_schema": V321_CHECKPOINT_SCHEMA,
        "protocol_id": config["protocol_id"],
        "reader_id": reader_id,
        "seed": int(seed),
        "scientific_config_sha256": scientific_config_sha256(config),
        "train_selection_latent_receipt_sha256": train_selection_latent_receipt_sha256,
    }
    for key, wanted in expected.items():
        if value.get(key) != wanted:
            raise ContractError(f"reader checkpoint {key} differs: {path}")
    if value.get("reader_spec") != config["readers"][reader_id]:
        raise ContractError("reader checkpoint spec differs from config")
    model_config = value.get("source_model_config")
    state = value.get("reader")
    if not isinstance(model_config, Mapping) or not isinstance(state, Mapping) or not state:
        raise ContractError("reader checkpoint lacks model config or state")
    reader = build_reader(reader_id, model_config, value["reader_spec"]).to(device)
    reader.load_state_dict(state, strict=True)
    reader.eval().requires_grad_(False)
    state_sha = _state_dict_sha256(reader.state_dict())
    training_receipt = value.get("training_receipt")
    recipe = config["training"]["reader"]
    expected_training = {
        "fixed_epoch": int(recipe["epochs"]),
        "optimizer_steps": int(recipe["optimizer_steps"]),
        "root_pair_exposures": int(config["data"]["root_counts"]["train"]) * int(recipe["epochs"]),
        "frame_exposures": 2 * int(config["data"]["root_counts"]["train"]) * int(recipe["epochs"]),
    }
    if (
        not isinstance(training_receipt, Mapping)
        or training_receipt.get("final_state_sha256") != state_sha
        or value.get("checkpoint_selection") != "fixed_final_registered_epoch"
        or any(training_receipt.get(key) != wanted for key, wanted in expected_training.items())
        or value.get("reader_identity") != reader_architecture_identity(reader_id, reader)
    ):
        raise ContractError("reader checkpoint differs from its registered training receipt")
    initial_sha = training_receipt.get("initial_state_sha256")
    parameter_delta = training_receipt.get("parameter_delta")
    if (
        not isinstance(initial_sha, str)
        or len(initial_sha) != 64
        or initial_sha == state_sha
        or not isinstance(parameter_delta, Mapping)
    ):
        raise ContractError("reader checkpoint lacks a valid training-change receipt")
    delta_fields = ("delta_l2", "initial_l2", "relative_delta_l2", "max_absolute_delta")
    try:
        deltas = {key: float(parameter_delta[key]) for key in delta_fields}
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("reader parameter-delta receipt is incomplete") from error
    if (
        any(not math.isfinite(item) for item in deltas.values())
        or deltas["delta_l2"] <= 0
        or deltas["initial_l2"] <= 0
        or deltas["relative_delta_l2"] <= 0
        or deltas["max_absolute_delta"] <= 0
    ):
        raise ContractError("reader parameter-delta receipt is invalid")
    residual_scale = float(value.get("residual_scale", float("nan")))
    if not math.isfinite(residual_scale) or residual_scale <= 0:
        raise ContractError("reader checkpoint residual_scale must be finite and positive")
    return reader, {
        "path": str(path),
        "file_sha256": file_sha256(path),
        "state_sha256": state_sha,
        "reader_id": reader_id,
        "seed": seed,
        "parameter_count": parameter_count(reader),
        "external_v32_identity": value.get("external_v32_identity"),
        "source_model_config": dict(model_config),
        "residual_scale": residual_scale,
    }


def _validate_reader_source_bindings(
    identities: Mapping[str, Mapping[str, Any]],
    source: Mapping[str, Any],
) -> None:
    if set(identities) != set(READER_IDS):
        raise ContractError("reader identity grid is incomplete")
    actual_identity = source.get("identity")
    actual_model_config = source.get("source_model_config")
    actual_scale = float(source.get("residual_scale", float("nan")))
    if not isinstance(actual_identity, Mapping) or not isinstance(actual_model_config, Mapping):
        raise ContractError("loaded V3.2 source identity is incomplete")
    embedded_sources = [
        identities[reader_id].get("external_v32_identity") for reader_id in READER_IDS
    ]
    if any(not isinstance(identity, Mapping) for identity in embedded_sources):
        raise ContractError("reader checkpoint lacks its external V3.2 identity")
    if any(identity != embedded_sources[0] for identity in embedded_sources[1:]):
        raise ContractError("same-seed reader checkpoints use different V3.2 sources")
    if embedded_sources[0] != actual_identity:
        raise ContractError("reader checkpoint is bound to another V3.2 source")
    if any(
        identity.get("source_model_config") != actual_model_config
        or float(identity.get("residual_scale", float("nan"))) != actual_scale
        for identity in identities.values()
    ):
        raise ContractError("reader checkpoint controller metadata differs from V3.2 source")


def _classification_rows(
    reader: torch.nn.Module,
    reader_id: str,
    seed: int,
    dataset: BeliefTwinDataset,
    *,
    device: torch.device,
    batch_size: int,
) -> list[dict[str, Any]]:
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_belief_batch,
    )
    rows: list[dict[str, Any]] = []
    reader.eval()
    with torch.inference_mode():
        for raw_batch in loader:
            batch = _to_device(raw_batch, device)
            tokens = batch[reader_token_key(reader_id)]
            target = batch["target_index"].long()
            logits = reader(tokens)
            losses = F.cross_entropy(logits, target, reduction="none")
            probabilities = logits.softmax(dim=-1)
            predictions = logits.argmax(dim=-1)
            for index, root_id in enumerate(raw_batch["root_id"]):
                truth = int(target[index])
                rows.append(
                    {
                        "reader_id": reader_id,
                        "seed": int(seed),
                        "root_id": str(root_id),
                        "target_color": str(raw_batch["target_color"][index]),
                        "target_index": truth,
                        "frame_id": str(raw_batch["frame_id"][index]),
                        "logit_green": float(logits[index, 0]),
                        "logit_blue": float(logits[index, 1]),
                        "prob_green": float(probabilities[index, 0]),
                        "prob_blue": float(probabilities[index, 1]),
                        "correct_probability": float(probabilities[index, truth]),
                        "prediction": int(predictions[index]),
                        "correct": bool(int(predictions[index]) == truth),
                        "cross_entropy": float(losses[index]),
                    }
                )
    return rows


def _validate_classification_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    reader_ids: Sequence[str],
    seeds: Sequence[int],
    roots: Sequence[str],
) -> None:
    _validate_finite_payload(rows, label="classification rows")
    observed = {
        (
            str(row["reader_id"]),
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
        )
        for row in rows
    }
    expected = {
        (reader, int(seed), root, target)
        for reader in reader_ids
        for seed in seeds
        for root in roots
        for target in ("green", "blue")
    }
    if observed != expected or len(observed) != len(rows):
        raise ContractError("classification grid is incomplete or duplicated")


def _validate_finite_payload(value: Any, *, label: str) -> None:
    """Reject NaN/inf anywhere in a scored receipt without constraining metadata."""

    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ContractError(f"{label} contain a non-finite numeric value")
        return
    if isinstance(value, Mapping):
        for child in value.values():
            _validate_finite_payload(child, label=label)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for child in value:
            _validate_finite_payload(child, label=label)


def _reader_descriptive(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("classification summary received no rows")
    confusion = [[0, 0], [0, 0]]
    pairs: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        truth, prediction = int(row["target_index"]), int(row["prediction"])
        confusion[truth][prediction] += 1
        pairs[(str(row["root_id"]), int(row["seed"]))][str(row["target_color"])] = row
    if any(set(pair) != {"green", "blue"} for pair in pairs.values()):
        raise ContractError("classification summary lost a twin")
    twin_both = []
    paired_gap = []
    for pair in pairs.values():
        green, blue = pair["green"], pair["blue"]
        twin_both.append(float(bool(green["correct"]) and bool(blue["correct"])))
        green_margin = float(green["logit_green"]) - float(green["logit_blue"])
        blue_margin = float(blue["logit_blue"]) - float(blue["logit_green"])
        paired_gap.append(0.5 * (green_margin + blue_margin))
    return {
        "rows": len(rows),
        "root_seed_pairs": len(pairs),
        "cross_entropy": float(np.mean([row["cross_entropy"] for row in rows])),
        "balanced_accuracy": float(
            np.mean(
                [
                    np.mean(
                        [bool(row["correct"]) for row in rows if int(row["target_index"]) == target]
                    )
                    for target in (0, 1)
                ]
            )
        ),
        "correct_class_probability": float(np.mean([row["correct_probability"] for row in rows])),
        "confusion_matrix": confusion,
        "twin_both_correct": float(np.mean(twin_both)),
        "paired_twin_logit_gap": float(np.mean(paired_gap)),
    }


def choose_winner(
    rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
) -> tuple[str, dict[str, float]]:
    priorities = tuple(config["selection"]["exact_numeric_tie_priority"])
    scores: dict[str, float] = {}
    for reader_id in config["selection"]["candidate_readers"]:
        selected = [row for row in rows if row["reader_id"] == reader_id]
        by_root: dict[str, list[float]] = defaultdict(list)
        for row in selected:
            by_root[str(row["root_id"])].append(float(row["cross_entropy"]))
        if not by_root or any(
            len(values) != 2 * len(config["training"]["seeds"]) for values in by_root.values()
        ):
            raise ContractError(f"selection metric grid incomplete for {reader_id}")
        scores[reader_id] = float(np.mean([np.mean(values) for values in by_root.values()]))
    best = min(scores.values())
    tied = {reader for reader, score in scores.items() if score == best}
    winner = next(reader for reader in priorities if reader in tied)
    return winner, scores


def _validate_recorded_selection(
    receipt: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    roots: Sequence[str],
) -> None:
    rows = receipt.get("classification_rows")
    if not isinstance(rows, list):
        raise ContractError("selection receipt lacks raw classification rows")
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    _validate_classification_grid(
        rows,
        reader_ids=config["selection"]["candidate_readers"],
        seeds=seeds,
        roots=roots,
    )
    derived_winner, derived_scores = choose_winner(rows, config=config)
    if receipt.get("winner_reader_id") != derived_winner:
        raise ContractError("selection winner cannot be reproduced from classification rows")
    recorded_scores = receipt.get("reader_scores")
    if not isinstance(recorded_scores, Mapping) or dict(recorded_scores) != derived_scores:
        raise ContractError("selection scores cannot be reproduced from classification rows")


def select_reader(
    *,
    checkpoint_dir: str | Path,
    device: str,
    output_path: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root, splits=("train", "selection"))
    require_latent_receipt(("train", "selection"), base=root)
    train_selection_latent_receipt_sha256 = file_sha256(
        root / "data" / "audits" / "latent_cache_train_selection.json"
    )
    dataset = BeliefTwinDataset("selection", base=root)
    roots = sorted({str(row["root_id"]) for row in dataset.rows})
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    rows: list[dict[str, Any]] = []
    identities: dict[str, dict[str, Any]] = {}
    torch_device = torch.device(device)
    for reader_id in config["selection"]["candidate_readers"]:
        for seed in seeds:
            reader, identity = _load_reader(
                checkpoint_dir,
                reader_id=reader_id,
                seed=seed,
                config=config,
                device=torch_device,
                train_selection_latent_receipt_sha256=train_selection_latent_receipt_sha256,
            )
            identities[f"{reader_id}:{seed}"] = identity
            rows.extend(
                _classification_rows(
                    reader,
                    reader_id,
                    seed,
                    dataset,
                    device=torch_device,
                    batch_size=int(config["training"]["reader"]["frames_per_batch"]),
                )
            )
    _validate_classification_grid(
        rows,
        reader_ids=config["selection"]["candidate_readers"],
        seeds=seeds,
        roots=roots,
    )
    winner, scores = choose_winner(rows, config=config)
    receipt = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "split": "selection",
        "winner_reader_id": winner,
        "metric": "root_mean_cross_entropy",
        "reader_scores": scores,
        "tie_priority": list(config["selection"]["exact_numeric_tie_priority"]),
        "checkpoint_grid_sha256": checkpoint_grid_sha256(checkpoint_dir, config),
        "latent_receipt_sha256": file_sha256(
            root / "data" / "audits" / "latent_cache_train_selection.json"
        ),
        "reader_identities": identities,
        "classification_rows": rows,
    }
    destination = Path(output_path)
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8")) != receipt:
            raise ContractError("selection receipt already exists with different content")
    else:
        write_json(destination, receipt)
    return receipt


def _bootstrap_interval(values: np.ndarray, indices: np.ndarray) -> dict[str, Any]:
    if values.ndim != 1 or len(values) != indices.shape[1]:
        raise ContractError("bootstrap values and indices are misaligned")
    draws = values[indices].mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "units": len(values),
    }


def _root_indices(root_count: int, *, resamples: int, seed: int) -> np.ndarray:
    if root_count <= 0 or resamples <= 0:
        raise ContractError("bootstrap needs positive roots and resamples")
    return np.random.default_rng(seed).integers(0, root_count, size=(resamples, root_count))


def _belief_for_condition(
    condition: str,
    *,
    root_id: str,
    target: str,
    learned: Mapping[tuple[str, str], np.ndarray],
    donors: Mapping[tuple[str, str], Mapping[str, Any]],
) -> tuple[np.ndarray, str | None]:
    target_index = 0 if target == "green" else 1
    if condition == "uniform":
        return np.asarray([0.5, 0.5], dtype=np.float32), None
    if condition == "oracle":
        result = np.zeros(2, dtype=np.float32)
        result[target_index] = 1.0
        return result, None
    if condition == "oracle_opposite":
        result = np.zeros(2, dtype=np.float32)
        result[1 - target_index] = 1.0
        return result, None
    if condition == "learned":
        return learned[(root_id, target)], root_id
    if condition == "opposite":
        opposite = "blue" if target == "green" else "green"
        return learned[(root_id, opposite)], root_id
    if condition == "same_color_donor":
        donor = donors[(root_id, target)]
        donor_root = str(donor["root_id"])
        return learned[(donor_root, target)], donor_root
    raise ContractError(f"unknown condition: {condition}")


def _first_goal_color(layout: Any, state: Any) -> str | None:
    if state.agent == layout.green_goal:
        return "green"
    if state.agent == layout.blue_goal:
        return "blue"
    return None


def _run_episode(
    *,
    layout: Any,
    target: str,
    belief: np.ndarray,
    successor_mode: str,
    predictor: torch.nn.Module,
    dual_value: torch.nn.Module,
    residual_scale: float,
    latent: LatentStore,
    resolution: int,
    action_cap_factor: float,
    device: torch.device,
) -> dict[str, Any]:
    target_enum = TargetColor(target)
    oracle_steps = len(shortest_plan(layout, target_enum))
    action_cap = math.ceil(oracle_steps * action_cap_factor)
    state = initial_state(layout)
    actions: list[int] = []
    first_target: str | None = None
    belief_tensor = torch.as_tensor(belief, dtype=torch.float32, device=device).unsqueeze(0)
    decisions = 0
    with torch.inference_mode():
        for _step_index in range(action_cap):
            from .env import frame_id

            current_frame, _png = frame_id(layout, state, resolution=resolution)
            current = latent.pooled_tokens(current_frame).to(device).float().unsqueeze(0)
            if successor_mode == "predicted":
                successors = candidate_successors(
                    predictor,
                    current,
                    residual_scale=residual_scale,
                )
            elif successor_mode == "real":
                real = []
                for action in Action:
                    successor = step(layout, state, action, None)
                    successor_frame, _png = frame_id(layout, successor, resolution=resolution)
                    real.append(latent.pooled_tokens(successor_frame))
                successors = torch.stack(real).to(device).float().unsqueeze(0)
            else:
                raise ContractError(f"unknown successor_mode: {successor_mode}")
            values = dual_target_action_values(dual_value, successors)
            scores = weighted_action_scores(values, belief_tensor)
            if not bool(torch.isfinite(successors).all()):
                raise ContractError("candidate successors became non-finite")
            if not bool(torch.isfinite(values).all()):
                raise ContractError("DualTargetValue produced non-finite values")
            if not bool(torch.isfinite(scores).all()):
                raise ContractError("action scores became non-finite")
            action_index = int(scores[0].argmax())
            actions.append(action_index)
            decisions += 1
            state = step(layout, state, Action(action_index), target_enum)
            if first_target is None:
                first_target = _first_goal_color(layout, state)
            if state.terminated:
                break
    success = bool(state.terminated)
    actual_steps = len(actions)
    efficiency = float((oracle_steps / actual_steps) ** 2) if success and actual_steps > 0 else 0.0
    return {
        "success": success,
        "efficiency": efficiency,
        "oracle_steps": oracle_steps,
        "actual_steps": actual_steps,
        "action_cap": action_cap,
        "first_target": first_target,
        "wrong_goal_visits": int(first_target is not None and first_target != target),
        "actions": actions,
        "action_decisions": decisions,
    }


def _validate_episode_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    roots: Sequence[str],
) -> None:
    _validate_finite_payload(rows, label="episode rows")
    observed = {
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["condition"]),
            str(row["successor_mode"]),
        )
        for row in rows
    }
    expected = {
        (int(seed), root, target, condition, mode)
        for seed in seeds
        for root in roots
        for target in ("green", "blue")
        for condition in CONDITION_IDS
        for mode in SUCCESSOR_MODES
    }
    if observed != expected or len(observed) != len(rows):
        raise ContractError("closed-loop confirmation grid is incomplete or duplicated")


def _paired_root_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition_a: str,
    condition_b: str,
    field: str,
    mode: str = "predicted",
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    selected = [
        row
        for row in rows
        if row["successor_mode"] == mode
        and row["condition"] in (condition_a, condition_b)
        and (include_seeds is None or int(row["seed"]) in include_seeds)
    ]
    cells: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    for row in selected:
        key = (str(row["root_id"]), str(row["target_color"]), int(row["seed"]))
        cells[key][str(row["condition"])] = float(row[field])
    if not cells or any(set(pair) != {condition_a, condition_b} for pair in cells.values()):
        raise ContractError("paired condition grid is incomplete")
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, _target, _seed), pair in cells.items():
        by_root[root].append(pair[condition_a] - pair[condition_b])
    roots = sorted(by_root)
    expected_cells = 2 * (
        len(include_seeds) if include_seeds is not None else len({key[2] for key in cells})
    )
    if any(len(by_root[root]) != expected_cells for root in roots):
        raise ContractError("root effect lost a target twin or seed")
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _flip_root_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    positive_condition: str,
    opposite_condition: str,
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    selected = [
        row
        for row in rows
        if row["successor_mode"] == "predicted"
        and row["condition"] in (positive_condition, opposite_condition)
        and (include_seeds is None or int(row["seed"]) in include_seeds)
    ]
    cells: dict[tuple[str, str, int], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in selected:
        key = (str(row["root_id"]), str(row["target_color"]), int(row["seed"]))
        cells[key][str(row["condition"])] = row
    if not cells or any(
        set(pair) != {positive_condition, opposite_condition} for pair in cells.values()
    ):
        raise ContractError("directional-flip pair is incomplete")
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, target, _seed), pair in cells.items():
        opposite = "blue" if target == "green" else "green"
        indicator = float(
            pair[positive_condition]["first_target"] == target
            and pair[opposite_condition]["first_target"] == opposite
        )
        by_root[root].append(indicator)
    roots = sorted(by_root)
    expected_cells = 2 * (
        len(include_seeds) if include_seeds is not None else len({key[2] for key in cells})
    )
    if any(len(by_root[root]) != expected_cells for root in roots):
        raise ContractError("flip root lost a target twin or seed")
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _twin_root_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    winner: str,
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    selected = [
        row
        for row in rows
        if row["reader_id"] == winner
        and (include_seeds is None or int(row["seed"]) in include_seeds)
    ]
    pairs: dict[tuple[str, int], dict[str, bool]] = defaultdict(dict)
    for row in selected:
        pairs[(str(row["root_id"]), int(row["seed"]))][str(row["target_color"])] = bool(
            row["correct"]
        )
    if not pairs or any(set(pair) != {"green", "blue"} for pair in pairs.values()):
        raise ContractError("winner classification lost a twin")
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, _seed), pair in pairs.items():
        by_root[root].append(float(pair["green"] and pair["blue"]))
    roots = sorted(by_root)
    expected = len(include_seeds) if include_seeds is not None else len({key[1] for key in pairs})
    if any(len(by_root[root]) != expected for root in roots):
        raise ContractError("twin_both_correct lost a seed")
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _align_roots(
    expected: Sequence[str],
    observed: Sequence[str],
    values: np.ndarray,
) -> np.ndarray:
    if set(expected) != set(observed) or len(observed) != len(values):
        raise ContractError("root statistics are misaligned")
    lookup = dict(zip(observed, values, strict=True))
    return np.asarray([lookup[root] for root in expected], dtype=np.float64)


def _recovery_summary(
    numerator: np.ndarray,
    denominator: np.ndarray,
    indices: np.ndarray,
) -> dict[str, Any]:
    if numerator.shape != denominator.shape or numerator.ndim != 1:
        raise ContractError("recovery numerator and denominator are misaligned")
    numerator_draw = numerator[indices].mean(axis=1)
    denominator_draw = denominator[indices].mean(axis=1)
    invalid = denominator_draw <= 0
    point_denominator = float(denominator.mean())
    point = float(numerator.mean() / point_denominator) if point_denominator > 0 else None
    # Non-positive-denominator draws are qualification failures, not missing
    # observations. Keep their mass at -inf; a small number therefore matters
    # only if it reaches the registered lower tail instead of invalidating the
    # entire interval or being silently dropped.
    draws = np.full(denominator_draw.shape, -np.inf, dtype=np.float64)
    draws[~invalid] = numerator_draw[~invalid] / denominator_draw[~invalid]
    with np.errstate(invalid="ignore"):
        quantiles = np.quantile(draws, (0.025, 0.975))
    interval = (
        [float(quantiles[0]), float(quantiles[1])]
        if point is not None and bool(np.isfinite(quantiles).all())
        else None
    )
    return {
        "estimate": point,
        "ci95": interval,
        "numerator": float(numerator.mean()),
        "denominator": point_denominator,
        "invalid_count": int(invalid.sum()),
        "units": len(numerator),
    }


def _donor_dyad_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    roots: Sequence[str],
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    root_names, root_values = _paired_root_values(
        rows,
        condition_a="same_color_donor",
        condition_b="uniform",
        field="efficiency",
        include_seeds=include_seeds,
    )
    root_lookup = dict(zip(root_names, root_values, strict=True))
    dyads: dict[str, list[float]] = defaultdict(list)
    for root in sorted(roots):
        dyads[donor_dyad_id(root, roots)].append(root_lookup[root])
    if any(len(values) != 2 for values in dyads.values()):
        raise ContractError("donor dyads are not non-overlapping root pairs")
    names = sorted(dyads)
    return names, np.asarray([np.mean(dyads[name]) for name in names], dtype=np.float64)


def _point_qualification(
    classification_rows: Sequence[Mapping[str, Any]],
    episode_rows: Sequence[Mapping[str, Any]],
    *,
    winner: str,
    roots: Sequence[str],
    seeds: set[int],
) -> dict[str, Any]:
    twin_roots, twin = _twin_root_values(
        classification_rows,
        winner=winner,
        include_seeds=seeds,
    )
    head_roots, headroom = _paired_root_values(
        episode_rows,
        condition_a="oracle",
        condition_b="uniform",
        field="efficiency",
        include_seeds=seeds,
    )
    learned_roots, learned_gain = _paired_root_values(
        episode_rows,
        condition_a="learned",
        condition_b="uniform",
        field="efficiency",
        include_seeds=seeds,
    )
    learned_flip_roots, learned_flip = _flip_root_values(
        episode_rows,
        positive_condition="learned",
        opposite_condition="opposite",
        include_seeds=seeds,
    )
    oracle_flip_roots, oracle_flip = _flip_root_values(
        episode_rows,
        positive_condition="oracle",
        opposite_condition="oracle_opposite",
        include_seeds=seeds,
    )
    ordered = sorted(roots)
    twin = _align_roots(ordered, twin_roots, twin)
    headroom = _align_roots(ordered, head_roots, headroom)
    learned_gain = _align_roots(ordered, learned_roots, learned_gain)
    learned_flip = _align_roots(ordered, learned_flip_roots, learned_flip)
    oracle_flip = _align_roots(ordered, oracle_flip_roots, oracle_flip)
    _dyads, donor = _donor_dyad_values(
        episode_rows,
        roots=ordered,
        include_seeds=seeds,
    )
    denominator = float(headroom.mean())
    recovery = float(learned_gain.mean() / denominator) if denominator > 0 else None
    estimates = {
        "twin_both_correct": float(twin.mean()),
        "oracle_headroom": denominator,
        "recovery_ratio": recovery,
        "opposite_directional_flip": float(learned_flip.mean()),
        "oracle_directional_flip_ceiling": float(oracle_flip.mean()),
        "same_color_donor_minus_uniform": float(donor.mean()),
    }
    passes = {
        "twin_both_correct": estimates["twin_both_correct"] > 0.5,
        "oracle_headroom": estimates["oracle_headroom"] > 0.0,
        "recovery_ratio": recovery is not None and recovery > 0.5,
        "opposite_directional_flip": estimates["opposite_directional_flip"] > 0.5,
        "oracle_directional_flip_ceiling": estimates["oracle_directional_flip_ceiling"] > 0.5,
        "same_color_donor_minus_uniform": estimates["same_color_donor_minus_uniform"] > 0.0,
    }
    return {"estimates": estimates, "passes": passes, "all_pass": all(passes.values())}


def score_rows(
    classification_rows: Sequence[Mapping[str, Any]],
    episode_rows: Sequence[Mapping[str, Any]],
    *,
    winner: str,
    config: Mapping[str, Any],
    expected_root_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    if winner not in READER_IDS:
        raise ContractError("score_rows received an unknown winner")
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    roots = (
        sorted(set(expected_root_ids))
        if expected_root_ids is not None
        else sorted({str(row["root_id"]) for row in classification_rows})
    )
    if not roots:
        raise ContractError("score_rows received no roots")
    _validate_classification_grid(
        classification_rows,
        reader_ids=config["evaluation"]["classification"]["confirmation_readers"],
        seeds=seeds,
        roots=roots,
    )
    _validate_episode_grid(episode_rows, seeds=seeds, roots=roots)
    resamples = int(config["evaluation"]["bootstrap_resamples"])
    bootstrap_seed = int(config["evaluation"]["bootstrap_seed"])
    indices = _root_indices(len(roots), resamples=resamples, seed=bootstrap_seed)

    twin_roots, twin_values = _twin_root_values(classification_rows, winner=winner)
    twin_values = _align_roots(roots, twin_roots, twin_values)
    head_roots, headroom_values = _paired_root_values(
        episode_rows,
        condition_a="oracle",
        condition_b="uniform",
        field="efficiency",
    )
    headroom_values = _align_roots(roots, head_roots, headroom_values)
    learned_roots, learned_values = _paired_root_values(
        episode_rows,
        condition_a="learned",
        condition_b="uniform",
        field="efficiency",
    )
    learned_values = _align_roots(roots, learned_roots, learned_values)
    learned_flip_roots, learned_flip_values = _flip_root_values(
        episode_rows,
        positive_condition="learned",
        opposite_condition="opposite",
    )
    learned_flip_values = _align_roots(roots, learned_flip_roots, learned_flip_values)
    oracle_flip_roots, oracle_flip_values = _flip_root_values(
        episode_rows,
        positive_condition="oracle",
        opposite_condition="oracle_opposite",
    )
    oracle_flip_values = _align_roots(roots, oracle_flip_roots, oracle_flip_values)
    dyad_names, donor_values = _donor_dyad_values(episode_rows, roots=roots)
    dyad_indices = _root_indices(
        len(dyad_names),
        resamples=resamples,
        seed=bootstrap_seed + 1,
    )

    summaries = {
        "twin_both_correct": _bootstrap_interval(twin_values, indices),
        "oracle_headroom": _bootstrap_interval(headroom_values, indices),
        "recovery_ratio": _recovery_summary(learned_values, headroom_values, indices),
        "opposite_directional_flip": _bootstrap_interval(learned_flip_values, indices),
        "oracle_directional_flip_ceiling": _bootstrap_interval(oracle_flip_values, indices),
        "same_color_donor_minus_uniform": _bootstrap_interval(donor_values, dyad_indices),
    }
    full_passes = {
        "twin_both_correct": summaries["twin_both_correct"]["ci95"][0] > 0.5,
        "oracle_headroom": summaries["oracle_headroom"]["ci95"][0] > 0.0,
        "recovery_ratio": (
            summaries["recovery_ratio"]["ci95"] is not None
            and summaries["recovery_ratio"]["ci95"][0] > 0.5
        ),
        "opposite_directional_flip": summaries["opposite_directional_flip"]["ci95"][0] > 0.5,
        "oracle_directional_flip_ceiling": summaries["oracle_directional_flip_ceiling"]["ci95"][0]
        > 0.5,
        "same_color_donor_minus_uniform": summaries["same_color_donor_minus_uniform"]["ci95"][0]
        > 0.0,
    }
    loso: dict[str, Any] = {}
    for omitted in seeds:
        included = set(seeds) - {omitted}
        loso[str(omitted)] = _point_qualification(
            classification_rows,
            episode_rows,
            winner=winner,
            roots=roots,
            seeds=included,
        )
    loso_pass = all(value["all_pass"] for value in loso.values())
    loso_oracle_capable = all(
        value["passes"]["oracle_headroom"] and value["passes"]["oracle_directional_flip_ceiling"]
        for value in loso.values()
    )
    loso_reader_stable = all(
        value["passes"]["twin_both_correct"]
        and value["passes"]["recovery_ratio"]
        and value["passes"]["opposite_directional_flip"]
        and value["passes"]["same_color_donor_minus_uniform"]
        for value in loso.values()
    )
    oracle_capable = (
        full_passes["oracle_headroom"]
        and full_passes["oracle_directional_flip_ceiling"]
        and loso_oracle_capable
    )
    reader_gates = (
        full_passes["twin_both_correct"]
        and full_passes["recovery_ratio"]
        and full_passes["opposite_directional_flip"]
        and full_passes["same_color_donor_minus_uniform"]
        and loso_reader_stable
    )
    qualified = bool(oracle_capable and reader_gates)
    if not oracle_capable:
        status = "indeterminate_downstream_no_go"
    elif qualified:
        status = "qualified"
    else:
        status = "reader_no_go"
    descriptions = {
        reader_id: _reader_descriptive(
            [row for row in classification_rows if row["reader_id"] == reader_id]
        )
        for reader_id in config["evaluation"]["classification"]["confirmation_readers"]
    }
    return {
        "winner_reader_id": winner,
        "classification_descriptive": descriptions,
        "qualification_metrics": summaries,
        "full_data_passes": full_passes,
        "leave_one_seed_out": loso,
        "leave_one_seed_out_pass": loso_pass,
        "leave_one_seed_out_oracle_capable": loso_oracle_capable,
        "leave_one_seed_out_reader_stable": loso_reader_stable,
        "oracle_capable": oracle_capable,
        "status": status,
        "qualified": qualified,
        "root_units": len(roots),
        "donor_dyad_units": len(dyad_names),
    }


def _selection_receipt(
    path: str | Path,
    *,
    checkpoint_dir: str | Path,
    config: Mapping[str, Any],
    base: Path,
) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ContractError("missing selection receipt")
    value = json.loads(source.read_text(encoding="utf-8"))
    require_latent_receipt(("train", "selection"), base=base)
    latent_receipt_path = base / "data" / "audits" / "latent_cache_train_selection.json"
    if (
        value.get("protocol_id") != config["protocol_id"]
        or value.get("scientific_config_sha256") != scientific_config_sha256(config)
        or value.get("winner_reader_id") not in READER_IDS
        or value.get("checkpoint_grid_sha256") != checkpoint_grid_sha256(checkpoint_dir, config)
        or value.get("latent_receipt_sha256") != file_sha256(latent_receipt_path)
    ):
        raise ContractError("selection receipt identity differs")
    if (
        value.get("metric") != "root_mean_cross_entropy"
        or value.get("tie_priority") != config["selection"]["exact_numeric_tie_priority"]
    ):
        raise ContractError("selection receipt decision rule differs")
    roots = sorted(str(row["root_id"]) for row in load_base_roots("selection", base=base))
    _validate_recorded_selection(value, config=config, roots=roots)
    return value


def confirm(
    *,
    checkpoint_dir: str | Path,
    v32_checkpoint_dir: str | Path,
    selection_receipt: str | Path,
    device: str,
    output_path: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root, splits=("train", "selection", "confirmation"))
    frozen_selection = _selection_receipt(
        selection_receipt,
        checkpoint_dir=checkpoint_dir,
        config=config,
        base=root,
    )
    winner = str(frozen_selection["winner_reader_id"])
    confirmation_receipt = require_latent_receipt(("confirmation",), base=root)
    if confirmation_receipt["selection_receipt"]["path_sha256"] != file_sha256(selection_receipt):
        raise ContractError("confirmation cache is bound to another selection receipt")
    train_selection_receipt_path = root / "data" / "audits" / "latent_cache_train_selection.json"
    train_selection_latent_receipt_sha256 = file_sha256(train_selection_receipt_path)
    if (
        confirmation_receipt.get("train_selection_latent_receipt_sha256")
        != train_selection_latent_receipt_sha256
    ):
        raise ContractError("confirmation cache is bound to another train/selection cache")
    if confirmation_receipt["reader_checkpoint_grid_sha256"] != checkpoint_grid_sha256(
        checkpoint_dir, config
    ):
        raise ContractError("confirmation cache is bound to another reader grid")
    v32_grid = external_v32_grid(v32_checkpoint_dir, config)
    observed_v32 = {str(seed): row["file_sha256"] for seed, row in sorted(v32_grid.items())}
    if confirmation_receipt["external_v32_grid_sha256"] != observed_v32:
        raise ContractError("confirmation cache is bound to another V3.2 grid")

    dataset = BeliefTwinDataset("confirmation", base=root)
    belief_records = belief_records_by_root_color("confirmation", base=root)
    donors = same_color_donor_map("confirmation", base=root)
    roots_rows = load_base_roots("confirmation", base=root)
    roots = sorted(str(row["root_id"]) for row in roots_rows)
    root_lookup = {str(row["root_id"]): row for row in roots_rows}
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    torch_device = torch.device(device)
    classification_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    model_receipts: dict[str, Any] = {}
    frozen_before: dict[str, str] = {}
    frozen_modules: list[tuple[str, torch.nn.Module]] = []
    total_decisions = 0

    for seed in seeds:
        readers: dict[str, torch.nn.Module] = {}
        identities: dict[str, Any] = {}
        for reader_id in READER_IDS:
            reader, identity = _load_reader(
                checkpoint_dir,
                reader_id=reader_id,
                seed=seed,
                config=config,
                device=torch_device,
                train_selection_latent_receipt_sha256=train_selection_latent_receipt_sha256,
            )
            readers[reader_id] = reader
            identities[reader_id] = identity
            frozen_name = f"reader:{reader_id}:{seed}"
            frozen_modules.append((frozen_name, reader))
            frozen_before[frozen_name] = _state_dict_sha256(reader.state_dict())
            classification_rows.extend(
                _classification_rows(
                    reader,
                    reader_id,
                    seed,
                    dataset,
                    device=torch_device,
                    batch_size=int(config["training"]["reader"]["frames_per_batch"]),
                )
            )
        source = _load_external_v32(
            v32_checkpoint_dir,
            seed=seed,
            config=config,
            device=torch_device,
        )
        if source["identity"]["file_sha256"] != v32_grid[seed]["file_sha256"]:
            raise ContractError("loaded controller differs from validated V3.2 grid")
        _validate_reader_source_bindings(identities, source)
        predictor = source["predictor"]
        dual_value = source["dual_value"]
        for frozen_name, module in (
            (f"predictor:{seed}", predictor),
            (f"dual_value:{seed}", dual_value),
        ):
            frozen_modules.append((frozen_name, module))
            frozen_before[frozen_name] = _state_dict_sha256(module.state_dict())
        winner_reader = readers[winner]
        token_key = reader_token_key(winner)
        learned: dict[tuple[str, str], np.ndarray] = {}
        with torch.inference_mode():
            for (root_id, target), record in belief_records.items():
                frame = str(record["frame_id"])
                store = dataset.latent
                tokens = (
                    store.native_tokens(frame)
                    if token_key == "tokens_24x24"
                    else store.pooled_tokens(frame)
                )
                probability = winner_reader(tokens.to(torch_device).float().unsqueeze(0)).softmax(
                    dim=-1
                )[0]
                learned[(root_id, target)] = probability.cpu().numpy().astype(np.float32)
        latent = LatentStore(base=root)
        for root_id in roots:
            layout = layout_from_dict(root_lookup[root_id]["levels"][1]["layout"])
            for target in ("green", "blue"):
                for condition in CONDITION_IDS:
                    belief, evidence_root = _belief_for_condition(
                        condition,
                        root_id=root_id,
                        target=target,
                        learned=learned,
                        donors=donors,
                    )
                    for mode in SUCCESSOR_MODES:
                        result = _run_episode(
                            layout=layout,
                            target=target,
                            belief=belief,
                            successor_mode=mode,
                            predictor=predictor,
                            dual_value=dual_value,
                            residual_scale=float(source["residual_scale"]),
                            latent=latent,
                            resolution=int(config["task"]["render_resolution"]),
                            action_cap_factor=float(
                                config["evaluation"]["action_cap_oracle_factor"]
                            ),
                            device=torch_device,
                        )
                        total_decisions += int(result["action_decisions"])
                        episode_rows.append(
                            {
                                "reader_id": winner,
                                "seed": seed,
                                "root_id": root_id,
                                "target_color": target,
                                "condition": condition,
                                "successor_mode": mode,
                                "evidence_root_id": evidence_root,
                                "donor_dyad_id": donor_dyad_id(root_id, roots),
                                "belief": [float(item) for item in belief],
                                **result,
                            }
                        )
        model_receipts[str(seed)] = {
            "readers": identities,
            "external_v32": source["identity"],
        }

    # No optimizer or test-time update path exists; bind state before and after use.
    frozen_after = {
        name: _state_dict_sha256(module.state_dict()) for name, module in frozen_modules
    }
    if frozen_before != frozen_after:
        raise ContractError("a frozen model changed during confirmation")

    _validate_classification_grid(
        classification_rows,
        reader_ids=READER_IDS,
        seeds=seeds,
        roots=roots,
    )
    _validate_episode_grid(episode_rows, seeds=seeds, roots=roots)
    score = score_rows(
        classification_rows,
        episode_rows,
        winner=winner,
        config=config,
        expected_root_ids=roots,
    )
    report = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "winner_reader_id": winner,
        "selection_receipt_sha256": file_sha256(selection_receipt),
        "model_receipts": model_receipts,
        "frozen_state_before": frozen_before,
        "frozen_state_after": frozen_after,
        "classification_rows": classification_rows,
        "episode_rows": episode_rows,
        "score": score,
        "compute_receipt": {
            "classification_forward_rows": len(classification_rows),
            "classification_input_tokens": {
                reader_id: len(
                    [row for row in classification_rows if row["reader_id"] == reader_id]
                )
                * READER_TOKEN_COUNTS[reader_id]
                for reader_id in READER_IDS
            },
            "closed_loop_episodes": len(episode_rows),
            "action_decisions": total_decisions,
            "candidate_successors_scored": total_decisions * ACTION_COUNT,
            "reader_parameter_counts": {
                reader_id: model_receipts[str(seeds[0])]["readers"][reader_id]["parameter_count"]
                for reader_id in READER_IDS
            },
            "cached_frames": confirmation_receipt["unique_frames"],
        },
    }
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("confirmation output already exists")
    write_json(destination, report)
    return report
