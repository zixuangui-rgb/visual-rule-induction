from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .config import ContractError, experiment_root, load_config, write_json
from .data import (
    LatentStore,
    belief_records_by_root_color,
    donor_dyad_id,
    load_base_roots,
    same_color_donor_map,
    verify_data,
)
from .encoder import require_latent_receipt
from .env import (
    Action,
    TargetColor,
    frame_id,
    initial_state,
    layout_from_dict,
    opposite_target,
    plan_via_first_goal,
    reachable_cells,
    shortest_plan,
    step,
)
from .models import (
    ACTION_COUNT,
    ActionPredictor,
    DualTargetValue,
    T7BeliefReader,
    build_controller,
    candidate_successors,
    dual_target_action_values,
    parameter_count,
    state_dict_sha256,
    weighted_action_scores,
)

SOURCE_READER_ID = "t7_repaired"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _score_cache_receipt(
    cache: Mapping[tuple[str, str, tuple[float, float]], Sequence[float]],
) -> dict[str, Any]:
    digest = hashlib.sha256()
    for (mode, frame, belief), scores in sorted(cache.items()):
        digest.update(mode.encode())
        digest.update(b"\0")
        digest.update(frame.encode())
        digest.update(b"\0")
        digest.update(np.asarray(belief, dtype="<f4").tobytes())
        digest.update(np.asarray(scores, dtype="<f4").tobytes())
    return {"entries": len(cache), "sha256": digest.hexdigest()}


def _read_json(path: str | Path, *, label: str) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ContractError(f"missing {label}: {source}")
    value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ContractError(f"{label} must contain an object")
    return value


def _finite_payload(value: Any, *, label: str) -> None:
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ContractError(f"{label} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        for child in value.values():
            _finite_payload(child, label=label)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for child in value:
            _finite_payload(child, label=label)


def _source_v321_config(
    source_base: str | Path,
    *,
    config: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    base = Path(source_base)
    source = base / "config" / "experiment.json"
    value = _read_json(source, label="V3.2.1 source config")
    binding = config["source_bindings"]["reader_v3_2_1"]
    if (
        value.get("protocol_id") != binding["source_protocol_id"]
        or scientific_config_sha256(value) != binding["source_scientific_config_sha256"]
    ):
        raise ContractError("V3.2.1 source config identity differs")
    return base, value


def _selection_metric(rows: Sequence[Mapping[str, Any]], source_config: Mapping[str, Any]) -> str:
    readers = tuple(source_config["selection"]["candidate_readers"])
    seeds = tuple(int(seed) for seed in source_config["training"]["seeds"])
    roots = sorted({str(row.get("root_id")) for row in rows})
    if len(roots) != int(source_config["data"]["root_counts"]["selection"]):
        raise ContractError("selection receipt root denominator changed")
    expected = {
        (reader, seed, root, target)
        for reader in readers
        for seed in seeds
        for root in roots
        for target in ("green", "blue")
    }
    observed = {
        (
            str(row.get("reader_id")),
            int(row.get("seed", -1)),
            str(row.get("root_id")),
            str(row.get("target_color")),
        )
        for row in rows
    }
    if not roots or observed != expected or len(rows) != len(observed):
        raise ContractError("selection receipt classification grid is incomplete or duplicated")
    scores: dict[str, float] = {}
    for reader in readers:
        by_root: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            if row["reader_id"] == reader:
                by_root[str(row["root_id"])].append(float(row["cross_entropy"]))
        if any(len(values) != 2 * len(seeds) for values in by_root.values()):
            raise ContractError("selection receipt lost a target twin or seed")
        scores[reader] = float(np.mean([np.mean(values) for values in by_root.values()]))
    best = min(scores.values())
    priority = tuple(source_config["selection"]["exact_numeric_tie_priority"])
    winner = next(reader for reader in priority if scores[reader] == best)
    return winner


def _validate_selection_and_source_gate(
    selection_receipt: str | Path,
    *,
    source_confirmation_report: str | Path,
    reader_checkpoint_dir: str | Path,
    source_config: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    receipt = _read_json(selection_receipt, label="V3.2.1 selection receipt")
    binding = config["source_bindings"]["reader_v3_2_1"]
    rows = receipt.get("classification_rows")
    if not isinstance(rows, list):
        raise ContractError("selection receipt lacks classification rows")
    _finite_payload(rows, label="selection receipt")
    winner = _selection_metric(rows, source_config)
    if (
        receipt.get("protocol_id") != binding["source_protocol_id"]
        or receipt.get("scientific_config_sha256") != binding["source_scientific_config_sha256"]
        or receipt.get("split") != "selection"
        or receipt.get("winner_reader_id") != winner
        or winner != binding["required_selection_winner"]
    ):
        raise ContractError("V3.2.1 selection winner or identity differs")
    checkpoint_grid = receipt.get("checkpoint_grid_sha256")
    if not isinstance(checkpoint_grid, Mapping):
        raise ContractError("selection receipt lacks checkpoint identities")
    seeds = tuple(int(seed) for seed in config["evaluation"]["seeds"])
    template = str(binding["reader_checkpoint_relative_template"])
    winner_files: dict[str, str] = {}
    for seed in seeds:
        relative = template.format(seed=seed)
        path = Path(reader_checkpoint_dir) / relative
        if not path.is_file():
            raise ContractError(f"missing selected reader checkpoint: {relative}")
        digest = file_sha256(path)
        if checkpoint_grid.get(relative) != digest:
            raise ContractError("selected reader checkpoint differs from selection receipt")
        winner_files[relative] = digest

    confirmation_path = Path(source_confirmation_report)
    confirmation = _read_json(confirmation_path, label="V3.2.1 confirmation report")
    source_rows_raw = confirmation.get("classification_rows")
    if not isinstance(source_rows_raw, list):
        raise ContractError("source confirmation report lacks classification rows")
    source_rows = [row for row in source_rows_raw if row.get("reader_id") == winner]
    source_roots = sorted({str(row.get("root_id")) for row in source_rows})
    if len(source_roots) != int(source_config["data"]["root_counts"]["confirmation"]):
        raise ContractError("source confirmation root denominator changed")
    _validate_classification_grid(source_rows, seeds=seeds, roots=source_roots)
    source_twin_roots, source_twin = _fresh_twin_values(
        source_rows,
        all_seeds=seeds,
    )
    source_twin = _align_roots(source_roots, source_twin_roots, source_twin)
    source_indices = _root_indices(
        len(source_roots),
        resamples=int(source_config["evaluation"]["bootstrap_resamples"]),
        seed=int(source_config["evaluation"]["bootstrap_seed"]),
    )
    source_twin_summary = _bootstrap(source_twin, source_indices)
    source_loso: dict[str, float] = {}
    for omitted in seeds:
        included = set(seeds) - {omitted}
        names, values = _fresh_twin_values(
            source_rows,
            all_seeds=seeds,
            include_seeds=included,
        )
        source_loso[str(omitted)] = float(_align_roots(source_roots, names, values).mean())

    model_receipts = confirmation.get("model_receipts")
    receipts_bound = isinstance(model_receipts, Mapping)
    if receipts_bound:
        for seed in seeds:
            relative = template.format(seed=seed)
            seed_receipt = model_receipts.get(str(seed))
            readers = seed_receipt.get("readers") if isinstance(seed_receipt, Mapping) else None
            identity = readers.get(winner) if isinstance(readers, Mapping) else None
            receipts_bound &= bool(
                isinstance(identity, Mapping)
                and identity.get("file_sha256") == winner_files[relative]
                and int(identity.get("seed", -1)) == seed
                and identity.get("reader_id") == winner
            )
    source_gate = bool(
        confirmation.get("protocol_id") == binding["source_protocol_id"]
        and confirmation.get("scientific_config_sha256")
        == binding["source_scientific_config_sha256"]
        and confirmation.get("winner_reader_id") == winner
        and confirmation.get("selection_receipt_sha256") == file_sha256(selection_receipt)
        and confirmation.get("frozen_state_before") == confirmation.get("frozen_state_after")
        and receipts_bound
        and source_twin_summary["ci95"][0] > 0.5
        and all(value > 0.5 for value in source_loso.values())
    )
    if not source_gate:
        raise ContractError("V3.2.1 source readout gate is not satisfied")
    return {
        "selection_receipt_sha256": file_sha256(selection_receipt),
        "source_confirmation_report": str(confirmation_path),
        "source_confirmation_report_sha256": file_sha256(confirmation_path),
        "winner_reader_id": winner,
        "winner_checkpoint_sha256": winner_files,
        "source_readout_gate": True,
        "recomputed_twin_both_correct": source_twin_summary,
        "recomputed_leave_one_seed_out": source_loso,
    }


def _reader_architecture_identity(reader: T7BeliefReader) -> dict[str, Any]:
    return {
        "reader_id": SOURCE_READER_ID,
        "class": type(reader).__name__,
        "token_count": 49,
        "parameter_count": parameter_count(reader),
        "parameter_shapes": {
            name: list(parameter.shape) for name, parameter in reader.named_parameters()
        },
    }


def _load_reader(
    checkpoint_root: str | Path,
    *,
    seed: int,
    source_config: Mapping[str, Any],
    config: Mapping[str, Any],
    device: torch.device,
    train_selection_latent_receipt_sha256: str,
) -> tuple[T7BeliefReader, dict[str, Any]]:
    binding = config["source_bindings"]["reader_v3_2_1"]
    path = Path(checkpoint_root) / str(binding["reader_checkpoint_relative_template"]).format(
        seed=seed
    )
    value = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "checkpoint_schema": binding["required_checkpoint_schema"],
        "protocol_id": binding["source_protocol_id"],
        "reader_id": SOURCE_READER_ID,
        "seed": int(seed),
        "scientific_config_sha256": binding["source_scientific_config_sha256"],
    }
    if not isinstance(value, Mapping) or any(
        value.get(key) != item for key, item in expected.items()
    ):
        raise ContractError(f"reader checkpoint identity differs for seed {seed}")
    spec = source_config["readers"][SOURCE_READER_ID]
    model_config = value.get("source_model_config")
    state = value.get("reader")
    if value.get("reader_spec") != spec or not isinstance(model_config, Mapping):
        raise ContractError("reader checkpoint architecture receipt differs")
    if not isinstance(state, Mapping) or not state:
        raise ContractError("reader checkpoint lacks state")
    architecture_pairs = {
        "hidden_dim": "hidden_dim",
        "transformer_layers": "transformer_layers",
        "attention_heads": "attention_heads",
        "belief_attention_heads": "attention_heads",
        "feedforward_dim": "feedforward_dim",
        "dropout": "dropout",
    }
    if any(model_config.get(left) != spec.get(right) for left, right in architecture_pairs.items()):
        raise ContractError("reader source architecture differs from V3.2.1")
    reader = T7BeliefReader(model_config).to(device)
    reader.load_state_dict(state, strict=True)
    reader.eval().requires_grad_(False)
    state_sha = state_dict_sha256(reader.state_dict())
    training = value.get("training_receipt")
    recipe = source_config["training"]["reader"]
    expected_training = {
        "fixed_epoch": int(recipe["epochs"]),
        "optimizer_steps": int(recipe["optimizer_steps"]),
        "root_pair_exposures": int(source_config["data"]["root_counts"]["train"])
        * int(recipe["epochs"]),
        "frame_exposures": 2
        * int(source_config["data"]["root_counts"]["train"])
        * int(recipe["epochs"]),
    }
    parameter_delta = training.get("parameter_delta") if isinstance(training, Mapping) else None
    delta_fields = ("delta_l2", "initial_l2", "relative_delta_l2", "max_absolute_delta")
    try:
        deltas = (
            {key: float(parameter_delta[key]) for key in delta_fields}
            if isinstance(parameter_delta, Mapping)
            else {}
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("reader parameter-change receipt is incomplete") from error
    initial_sha = training.get("initial_state_sha256") if isinstance(training, Mapping) else None
    residual_scale = float(value.get("residual_scale", float("nan")))
    if (
        not isinstance(training, Mapping)
        or training.get("final_state_sha256") != state_sha
        or value.get("checkpoint_selection") != "fixed_final_registered_epoch"
        or value.get("train_selection_latent_receipt_sha256")
        != train_selection_latent_receipt_sha256
        or any(training.get(key) != item for key, item in expected_training.items())
        or value.get("reader_identity") != _reader_architecture_identity(reader)
        or not isinstance(initial_sha, str)
        or len(initial_sha) != 64
        or initial_sha == state_sha
        or set(deltas) != set(delta_fields)
        or any(not math.isfinite(item) or item <= 0 for item in deltas.values())
        or not isinstance(value.get("external_v32_identity"), Mapping)
        or not math.isfinite(residual_scale)
        or residual_scale <= 0
        or any(parameter.requires_grad for parameter in reader.parameters())
    ):
        raise ContractError("reader checkpoint training or frozen identity differs")
    return reader, {
        "path": str(path),
        "file_sha256": file_sha256(path),
        "state_sha256": state_sha,
        "external_v32_identity": value.get("external_v32_identity"),
        "source_model_config": dict(model_config),
        "residual_scale": residual_scale,
        "parameter_count": parameter_count(reader),
    }


def _encoder_feature_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    feature = identity.get("feature_contract")
    if not isinstance(feature, Mapping):
        raise ContractError("V3.2 encoder identity lacks feature_contract")
    required = (
        "model_id",
        "architecture",
        "source_commit",
        "checkpoint_key",
        "checkpoint_sha256",
        "model_input_size",
        "native_patch_grid",
        "pool_grid",
        "output_shape",
        "frozen",
        "cache_dtype",
    )
    if any(key not in feature for key in required):
        raise ContractError("V3.2 encoder feature contract is incomplete")
    return {"feature_contract": {key: feature[key] for key in required}}


def _validate_encoder(identity: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    feature = identity.get("feature_contract")
    encoder = config["encoder"]
    expected = {
        "model_id": encoder["model_id"],
        "architecture": encoder["architecture"],
        "source_commit": encoder["source_commit"],
        "checkpoint_key": encoder["checkpoint_key"],
        "checkpoint_sha256": encoder["checkpoint_sha256"],
        "model_input_size": encoder["model_input_size"],
        "pool_grid": encoder["pooled_patch_grid"],
        "output_shape": encoder["pooled_output_shape"],
        "cache_dtype": encoder["cache_dtype"],
        "frozen": True,
    }
    if not isinstance(feature, Mapping) or any(
        feature.get(key) != item for key, item in expected.items()
    ):
        raise ContractError("V3.2 encoder feature contract differs")


def _load_controller_source(
    checkpoint_root: str | Path,
    *,
    seed: int,
    config: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    binding = config["source_bindings"]["controller_v3_2"]
    path = Path(checkpoint_root) / str(binding["checkpoint_relative_template"]).format(seed=seed)
    value = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "checkpoint_schema": binding["required_checkpoint_schema"],
        "protocol_id": binding["source_protocol_id"],
        "scientific_config_sha256": binding["source_scientific_config_sha256"],
        "seed": int(seed),
    }
    if not isinstance(value, Mapping) or any(
        value.get(key) != item for key, item in expected.items()
    ):
        raise ContractError(f"V3.2 controller checkpoint identity differs for seed {seed}")
    model_config = value.get("model_config")
    encoder_identity = value.get("encoder_identity")
    training_config = value.get("training_config")
    states = {
        "predictor": value.get("predictor"),
        "legacy_belief_head": value.get("belief_head"),
        "dual_value": value.get("dual_value"),
    }
    if (
        not isinstance(model_config, Mapping)
        or not isinstance(encoder_identity, Mapping)
        or not isinstance(training_config, Mapping)
    ):
        raise ContractError("V3.2 controller metadata is incomplete")
    if any(not isinstance(state, Mapping) or not state for state in states.values()):
        raise ContractError("V3.2 controller checkpoint lacks a required state")
    _validate_encoder(encoder_identity, config)
    state_hashes = {name: state_dict_sha256(state) for name, state in states.items()}
    if value.get("external_predictor_identity_sha256") != state_hashes["predictor"]:
        raise ContractError("V3.2 predictor identity differs")
    scale = float(value.get("residual_scale", float("nan")))
    if not math.isfinite(scale) or scale <= 0:
        raise ContractError("V3.2 residual_scale must be finite and positive")
    predictor = ActionPredictor(model_config).to(device)
    dual_value = DualTargetValue(model_config).to(device)
    predictor.load_state_dict(states["predictor"], strict=True)
    dual_value.load_state_dict(states["dual_value"], strict=True)
    predictor.eval().requires_grad_(False)
    dual_value.eval().requires_grad_(False)
    if any(
        parameter.requires_grad
        for module in (predictor, dual_value)
        for parameter in module.parameters()
    ):
        raise ContractError("an inherited controller parameter remained trainable")
    identity = {
        "file_sha256": file_sha256(path),
        **expected,
        "state_sha256": state_hashes,
        "encoder_feature_identity": _encoder_feature_identity(encoder_identity),
        "residual_scale": scale,
    }
    return {
        "predictor": predictor,
        "dual_value": dual_value,
        "residual_scale": scale,
        "identity": identity,
        "source_model_config": dict(model_config),
        "path": str(path),
    }


def _validate_reader_controller_binding(
    reader_identity: Mapping[str, Any],
    controller: Mapping[str, Any],
) -> None:
    embedded = reader_identity.get("external_v32_identity")
    if not isinstance(embedded, Mapping) or embedded != controller.get("identity"):
        raise ContractError("reader checkpoint is bound to another V3.2 controller")
    if reader_identity.get("source_model_config") != controller.get("source_model_config"):
        raise ContractError("reader and V3.2 controller architectures differ")
    if not math.isclose(
        float(reader_identity.get("residual_scale", float("nan"))),
        float(controller.get("residual_scale", float("nan"))),
        rel_tol=0,
        abs_tol=0,
    ):
        raise ContractError("reader and controller residual scales differ")


def _classification_rows(
    reader: T7BeliefReader,
    *,
    seed: int,
    records: Mapping[tuple[str, str], Mapping[str, Any]],
    latent: LatentStore,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], np.ndarray]]:
    rows: list[dict[str, Any]] = []
    learned: dict[tuple[str, str], np.ndarray] = {}
    reader.eval()
    with torch.inference_mode():
        for root_id, target in sorted(records):
            record = records[(root_id, target)]
            tokens = latent.pooled_tokens(str(record["frame_id"])).to(device).float().unsqueeze(0)
            logits = reader(tokens)[0]
            probability = logits.softmax(dim=-1)
            target_index = 0 if target == "green" else 1
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_index], device=device))
            learned[(root_id, target)] = probability.cpu().numpy().astype(np.float32)
            rows.append(
                {
                    "reader_id": SOURCE_READER_ID,
                    "seed": int(seed),
                    "root_id": root_id,
                    "target_color": target,
                    "target_index": target_index,
                    "frame_id": str(record["frame_id"]),
                    "logit_green": float(logits[0]),
                    "logit_blue": float(logits[1]),
                    "prob_green": float(probability[0]),
                    "prob_blue": float(probability[1]),
                    "prediction": int(logits.argmax()),
                    "correct": bool(int(logits.argmax()) == target_index),
                    "cross_entropy": float(loss),
                }
            )
    return rows, learned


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
    if condition in ("oracle", "oracle_opposite"):
        belief = np.zeros(2, dtype=np.float32)
        belief[target_index if condition == "oracle" else 1 - target_index] = 1.0
        return belief, None
    if condition == "learned":
        return learned[(root_id, target)], root_id
    if condition == "opposite":
        other = opposite_target(target).value
        return learned[(root_id, other)], root_id
    if condition == "same_color_donor":
        donor = donors[(root_id, target)]
        donor_root = str(donor["root_id"])
        return learned[(donor_root, target)], donor_root
    raise ContractError(f"unknown belief condition: {condition}")


def _routing_goal(condition: str, target: str) -> str | None:
    if condition in ("learned", "same_color_donor", "oracle"):
        return target
    if condition in ("opposite", "oracle_opposite"):
        return opposite_target(target).value
    if condition == "uniform":
        return None
    raise ContractError(f"unknown belief condition: {condition}")


def _goal_color(layout: Any, state: Any) -> str | None:
    if state.agent == layout.green_goal:
        return "green"
    if state.agent == layout.blue_goal:
        return "blue"
    return None


def _failure_stage(
    *,
    routing_reached: bool,
    reached_button: bool,
    door_opened: bool,
    door_crossed: bool,
) -> str:
    if routing_reached:
        return "routing_goal_first_reached"
    if not reached_button:
        return "never_reached_button"
    if not door_opened:
        return "reached_button_but_door_not_opened"
    if not door_crossed:
        return "door_opened_but_not_crossed"
    return "door_crossed_but_routing_goal_not_first_reached"


def run_episode(
    *,
    layout: Any,
    target: str,
    condition: str,
    belief: np.ndarray,
    successor_mode: str,
    controller_id: str,
    predictor: ActionPredictor,
    dual_value: DualTargetValue,
    residual_scale: float,
    latent: LatentStore,
    resolution: int,
    action_cap_factor: float,
    device: torch.device,
    score_cache: dict[tuple[str, str, tuple[float, float]], tuple[float, ...]] | None = None,
) -> dict[str, Any]:
    target_enum = TargetColor(target)
    oracle_steps = len(shortest_plan(layout, target_enum))
    action_cap = math.ceil(oracle_steps * action_cap_factor)
    state = initial_state(layout)
    controller = build_controller(controller_id)
    belief_tensor = torch.as_tensor(belief, dtype=torch.float32, device=device).unsqueeze(0)
    routing_goal = _routing_goal(condition, target)
    closed_room = reachable_cells(layout, door_open=False)
    actions: list[int] = []
    first_target: str | None = None
    reached_button = state.agent == layout.button
    door_opened = state.door_open
    door_crossed = state.agent not in closed_room
    repeated = False
    short_loop = False
    revisit_count = 0
    first_repeated_frame: str | None = None
    first_repeated_step: int | None = None
    first_cycle_length: int | None = None
    last_seen: dict[str, int] = {}
    with torch.inference_mode():
        for step_index in range(action_cap):
            current_frame, _png = frame_id(layout, state, resolution=resolution)
            if current_frame in last_seen:
                repeated = True
                revisit_count += 1
                cycle_length = step_index - last_seen[current_frame]
                short_loop |= 2 <= cycle_length <= 4
                if first_repeated_frame is None:
                    first_repeated_frame = current_frame
                    first_repeated_step = step_index
                    first_cycle_length = cycle_length
            last_seen[current_frame] = step_index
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
                raise ContractError(f"unknown successor mode: {successor_mode}")
            values = dual_target_action_values(dual_value, successors)
            scores = weighted_action_scores(values, belief_tensor)
            if not bool(torch.isfinite(successors).all()):
                raise ContractError("candidate successors became non-finite")
            score_values = tuple(float(value) for value in scores[0].detach().cpu())
            if score_cache is not None:
                belief_key = tuple(float(value) for value in np.asarray(belief, dtype=np.float32))
                if len(belief_key) != 2:
                    raise ContractError("controller belief must contain exactly two probabilities")
                cache_key = (successor_mode, current_frame, belief_key)
                previous_scores = score_cache.setdefault(cache_key, score_values)
                if not np.allclose(previous_scores, score_values, rtol=0.0, atol=1e-7):
                    raise ContractError(
                        "frozen action scores changed for an identical decision input"
                    )
            action_index = controller.select(current_frame, scores[0])
            if action_index not in range(ACTION_COUNT):
                raise ContractError("controller emitted an unregistered action")
            state = step(layout, state, Action(action_index), target_enum)
            controller.record_executed(current_frame, action_index)
            actions.append(action_index)
            reached_button |= state.agent == layout.button
            door_opened |= state.door_open
            door_crossed |= state.agent not in closed_room
            color = _goal_color(layout, state)
            if first_target is None and color is not None:
                first_target = color
            if state.terminated:
                break
    success = bool(state.terminated)
    actual_steps = len(actions)
    efficiency = float((oracle_steps / actual_steps) ** 2) if success and actual_steps else 0.0
    routing_reached = bool(routing_goal is not None and first_target == routing_goal)
    return {
        "success": success,
        "efficiency": efficiency,
        "oracle_steps": oracle_steps,
        "actual_steps": actual_steps,
        "action_cap": action_cap,
        "first_target": first_target,
        "routing_goal": routing_goal,
        "routing_goal_reached": routing_reached,
        "wrong_goal_visits": int(first_target is not None and first_target != target),
        "actions": actions,
        "action_decisions": actual_steps,
        "revisit_count": revisit_count,
        "any_repeated_real_frame": repeated,
        "first_repeated_real_frame_id": first_repeated_frame,
        "first_repeated_step": first_repeated_step,
        "first_cycle_length": first_cycle_length,
        "short_loop_2_to_4": short_loop,
        "failure_stage": _failure_stage(
            routing_reached=routing_reached,
            reached_button=reached_button,
            door_opened=door_opened,
            door_crossed=door_crossed,
        ),
    }


def graph_routing_rows(
    roots: Sequence[Mapping[str, Any]],
    *,
    action_cap_factor: float,
) -> list[dict[str, Any]]:
    """Exact graph ceiling under the experiment's first-target definition.

    The plan is searched under the true game termination rule while requiring
    the belief-indicated visible target to be reached first.  In particular, an
    oracle-opposite route must avoid the true terminal target on its prefix;
    planning as if the opposite target were terminal can otherwise create a
    false-negative ceiling by walking through the true target.  Final environment
    success is deliberately not used as routing success.
    """

    rows: list[dict[str, Any]] = []
    for root in roots:
        root_id = str(root["root_id"])
        layout = layout_from_dict(root["levels"][1]["layout"])
        for target in ("green", "blue"):
            true_target = TargetColor(target)
            cap = math.ceil(len(shortest_plan(layout, true_target)) * action_cap_factor)
            for condition in ("oracle", "oracle_opposite"):
                routing = target if condition == "oracle" else opposite_target(target).value
                plan = plan_via_first_goal(
                    layout,
                    true_target,
                    TargetColor(routing),
                )
                state = initial_state(layout)
                first: str | None = None
                actions: list[int] = []
                for action in plan[:cap]:
                    state = step(layout, state, action, true_target)
                    actions.append(int(action))
                    color = _goal_color(layout, state)
                    if first is None and color is not None:
                        first = color
                    if state.terminated:
                        break
                rows.append(
                    {
                        "root_id": root_id,
                        "target_color": target,
                        "condition": condition,
                        "routing_goal": routing,
                        "first_target": first,
                        "routing_goal_reached": first == routing,
                        "actual_steps": len(actions),
                        "action_cap": cap,
                        "actions": actions,
                    }
                )
    return rows


def _validate_classification_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    roots: Sequence[str],
) -> None:
    _finite_payload(rows, label="classification rows")
    for row in rows:
        target = str(row.get("target_color"))
        target_index = 0 if target == "green" else 1 if target == "blue" else -1
        logits = np.asarray(
            [
                float(row.get("logit_green", float("nan"))),
                float(row.get("logit_blue", float("nan"))),
            ],
            dtype=np.float64,
        )
        prediction = int(np.argmax(logits)) if bool(np.isfinite(logits).all()) else -1
        maximum = float(logits.max()) if bool(np.isfinite(logits).all()) else float("nan")
        probabilities = (
            np.exp(logits - maximum) / float(np.exp(logits - maximum).sum())
            if bool(np.isfinite(logits).all())
            else np.asarray([float("nan"), float("nan")])
        )
        expected_ce = (
            maximum + math.log(float(np.exp(logits - maximum).sum())) - float(logits[target_index])
            if target_index in (0, 1) and bool(np.isfinite(logits).all())
            else float("nan")
        )
        if (
            row.get("reader_id") != SOURCE_READER_ID
            or int(row.get("target_index", -1)) != target_index
            or int(row.get("prediction", -1)) != prediction
            or bool(row.get("correct")) != (prediction == target_index)
            or not math.isclose(
                float(row.get("prob_green", float("nan"))),
                float(probabilities[0]),
                rel_tol=1e-5,
                abs_tol=1e-6,
            )
            or not math.isclose(
                float(row.get("prob_blue", float("nan"))),
                float(probabilities[1]),
                rel_tol=1e-5,
                abs_tol=1e-6,
            )
            or not math.isclose(
                float(row.get("cross_entropy", float("nan"))),
                expected_ce,
                rel_tol=1e-5,
                abs_tol=1e-6,
            )
        ):
            raise ContractError("fresh classification row is internally inconsistent")
    observed = {
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
        )
        for row in rows
    }
    expected = {
        (int(seed), root, target)
        for seed in seeds
        for root in roots
        for target in ("green", "blue")
    }
    if observed != expected or len(rows) != len(observed) or len(rows) != len(expected):
        raise ContractError("fresh classification grid is incomplete or duplicated")


def _classification_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("classification summary received no rows")
    confusion = [[0, 0], [0, 0]]
    pairs: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        truth = int(row["target_index"])
        prediction = int(row["prediction"])
        confusion[truth][prediction] += 1
        key = (str(row["root_id"]), int(row["seed"]))
        target = str(row["target_color"])
        if target in pairs[key]:
            raise ContractError("classification summary contains a duplicate twin")
        pairs[key][target] = row
    if any(set(pair) != {"green", "blue"} for pair in pairs.values()):
        raise ContractError("classification summary lost a target twin")
    twin_both: list[float] = []
    paired_gap: list[float] = []
    for pair in pairs.values():
        green, blue = pair["green"], pair["blue"]
        twin_both.append(float(bool(green["correct"]) and bool(blue["correct"])))
        green_margin = float(green["logit_green"]) - float(green["logit_blue"])
        blue_margin = float(blue["logit_blue"]) - float(blue["logit_green"])
        paired_gap.append(0.5 * (green_margin + blue_margin))
    return {
        "rows": len(rows),
        "root_seed_pairs": len(pairs),
        "cross_entropy": float(np.mean([float(row["cross_entropy"]) for row in rows])),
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
        "correct_class_probability": float(
            np.mean(
                [
                    float(row["prob_green"])
                    if int(row["target_index"]) == 0
                    else float(row["prob_blue"])
                    for row in rows
                ]
            )
        ),
        "confusion_matrix": confusion,
        "twin_both_correct": float(np.mean(twin_both)),
        "paired_twin_logit_gap": float(np.mean(paired_gap)),
    }


def _validate_episode_grid(
    rows: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    roots: Sequence[str],
    config: Mapping[str, Any],
) -> None:
    _finite_payload(rows, label="episode rows")
    cap_factor = float(config["evaluation"]["action_cap_oracle_factor"])
    for row in rows:
        target = str(row.get("target_color"))
        condition = str(row.get("condition"))
        expected_routing = _routing_goal(condition, target)
        first = row.get("first_target")
        actions = row.get("actions")
        oracle_steps = int(row.get("oracle_steps", -1))
        actual_steps = int(row.get("actual_steps", -1))
        action_cap = int(row.get("action_cap", -1))
        success = row.get("success")
        expected_efficiency = (
            float((oracle_steps / actual_steps) ** 2)
            if success is True and oracle_steps > 0 and actual_steps > 0
            else 0.0
        )
        if (
            target not in ("green", "blue")
            or first not in ("green", "blue", None)
            or row.get("routing_goal") != expected_routing
            or bool(row.get("routing_goal_reached"))
            != bool(expected_routing is not None and first == expected_routing)
            or not isinstance(success, bool)
            or oracle_steps <= 0
            or action_cap != math.ceil(oracle_steps * cap_factor)
            or not 0 <= actual_steps <= action_cap
            or not isinstance(actions, list)
            or len(actions) != actual_steps
            or any(
                isinstance(action, bool) or not isinstance(action, int) or action not in range(5)
                for action in actions
            )
            or int(row.get("action_decisions", -1)) != actual_steps
            or not math.isclose(
                float(row.get("efficiency", float("nan"))),
                expected_efficiency,
                rel_tol=1e-6,
                abs_tol=1e-8,
            )
        ):
            raise ContractError("episode row is internally inconsistent")
    observed = {
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["condition"]),
            str(row["successor_mode"]),
            str(row["controller"]),
        )
        for row in rows
    }
    expected = {
        (int(seed), root, target, condition, mode, controller)
        for seed in seeds
        for root in roots
        for target in ("green", "blue")
        for condition in config["evaluation"]["conditions"]
        for mode in config["evaluation"]["successor_modes"]
        for controller in config["evaluation"]["controllers"]
    }
    if (
        observed != expected
        or len(rows) != len(observed)
        or len(rows) != int(config["evaluation"]["expected_episode_rows"])
    ):
        raise ContractError("episode grid is incomplete, duplicated, or changed denominator")


def _registered_root_lookup(
    root_records: Sequence[Mapping[str, Any]],
    *,
    expected_roots: Sequence[str],
) -> dict[str, Mapping[str, Any]]:
    lookup = {str(row.get("root_id")): row for row in root_records}
    if len(lookup) != len(root_records) or set(lookup) != set(expected_roots):
        raise ContractError("registered root records differ from the scored root bank")
    for root, row in lookup.items():
        levels = row.get("levels")
        if not isinstance(levels, list) or len(levels) != 2 or not isinstance(levels[1], Mapping):
            raise ContractError(f"registered root {root} lacks its L2 layout")
        layout_from_dict(levels[1]["layout"])
    return lookup


def _classification_lookup(
    classification_rows: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    roots: Sequence[str],
    belief_records: Mapping[tuple[str, str], Mapping[str, Any]],
    expected_frame_ids: Mapping[tuple[str, str], str],
) -> dict[tuple[int, str, str], np.ndarray]:
    expected_records = {(root, target) for root in roots for target in ("green", "blue")}
    if set(belief_records) != expected_records:
        raise ContractError("fresh belief records differ from the registered root/twin bank")
    result: dict[tuple[int, str, str], np.ndarray] = {}
    for row in classification_rows:
        seed = int(row["seed"])
        root = str(row["root_id"])
        target = str(row["target_color"])
        record = belief_records[(root, target)]
        expected_frame = expected_frame_ids[(root, target)]
        if (
            str(record.get("frame_id")) != expected_frame
            or str(row.get("frame_id")) != expected_frame
        ):
            raise ContractError("fresh classification row is bound to another WIN frame")
        probability = np.asarray(
            [float(row["prob_green"]), float(row["prob_blue"])], dtype=np.float64
        )
        if probability.shape != (2,) or not np.isfinite(probability).all():
            raise ContractError("fresh classification probability is invalid")
        result[(seed, root, target)] = probability
    expected = {
        (int(seed), root, target)
        for seed in seeds
        for root in roots
        for target in ("green", "blue")
    }
    if set(result) != expected:
        raise ContractError("fresh classification provenance grid is incomplete")
    return result


def _expected_belief_provenance(
    *,
    condition: str,
    seed: int,
    root: str,
    target: str,
    probabilities: Mapping[tuple[int, str, str], np.ndarray],
    roots: Sequence[str],
) -> tuple[np.ndarray, str | None]:
    target_index = 0 if target == "green" else 1
    if condition == "uniform":
        return np.asarray([0.5, 0.5], dtype=np.float64), None
    if condition in ("oracle", "oracle_opposite"):
        result = np.zeros(2, dtype=np.float64)
        result[target_index if condition == "oracle" else 1 - target_index] = 1.0
        return result, None
    if condition == "learned":
        return probabilities[(seed, root, target)], root
    if condition == "opposite":
        other = opposite_target(target).value
        return probabilities[(seed, root, other)], root
    if condition == "same_color_donor":
        ordered = sorted(roots)
        index = ordered.index(root)
        donor = ordered[index + 1] if index % 2 == 0 else ordered[index - 1]
        return probabilities[(seed, donor, target)], donor
    raise ContractError(f"unknown belief condition: {condition}")


def _replay_episode(
    row: Mapping[str, Any],
    *,
    layout: Any,
    action_cap_factor: float,
    resolution: int,
    frame_identity_cache: dict[tuple[Any, Any, bool, int], str],
    score_cache: Mapping[tuple[str, str, tuple[float, float]], Sequence[float]],
    oracle_steps: int | None = None,
) -> dict[str, Any]:
    target = str(row["target_color"])
    target_enum = TargetColor(target)
    oracle_steps = len(shortest_plan(layout, target_enum)) if oracle_steps is None else oracle_steps
    action_cap = math.ceil(oracle_steps * action_cap_factor)
    actions = [int(action) for action in row["actions"]]
    state = initial_state(layout)
    closed_room = reachable_cells(layout, door_open=False)
    first_target: str | None = None
    reached_button = state.agent == layout.button
    door_opened = state.door_open
    door_crossed = state.agent not in closed_room
    repeated = False
    short_loop = False
    revisit_count = 0
    first_repeated_frame: str | None = None
    first_repeated_step: int | None = None
    first_cycle_length: int | None = None
    last_seen: dict[str, int] = {}
    controller = build_controller(str(row["controller"]))
    belief_key = tuple(float(value) for value in np.asarray(row["belief"], dtype=np.float32))
    if len(belief_key) != 2:
        raise ContractError("episode belief must contain exactly two probabilities")
    for step_index, action_index in enumerate(actions):
        if state.terminated:
            raise ContractError("episode action trace continues after termination")
        frame_key = (layout, state.agent, state.door_open, resolution)
        if frame_key not in frame_identity_cache:
            frame_identity_cache[frame_key] = frame_id(layout, state, resolution=resolution)[0]
        current_frame = frame_identity_cache[frame_key]
        score_key = (str(row["successor_mode"]), current_frame, belief_key)
        if score_key not in score_cache:
            raise ContractError("episode decision lacks its frozen-score audit entry")
        scores = tuple(float(value) for value in score_cache[score_key])
        if len(scores) != ACTION_COUNT or not np.isfinite(scores).all():
            raise ContractError("episode frozen-score audit entry is invalid")
        expected_action = controller.select(current_frame, scores)
        if action_index != expected_action:
            raise ContractError("episode action differs from the frozen-score controller decision")
        controller.record_executed(current_frame, action_index)
        if current_frame in last_seen:
            repeated = True
            revisit_count += 1
            cycle_length = step_index - last_seen[current_frame]
            short_loop |= 2 <= cycle_length <= 4
            if first_repeated_step is None:
                first_repeated_frame = current_frame
                first_repeated_step = step_index
                first_cycle_length = cycle_length
        last_seen[current_frame] = step_index
        state = step(layout, state, Action(action_index), target_enum)
        reached_button |= state.agent == layout.button
        door_opened |= state.door_open
        door_crossed |= state.agent not in closed_room
        color = _goal_color(layout, state)
        if first_target is None and color is not None:
            first_target = color
    success = bool(state.terminated)
    actual_steps = len(actions)
    if not success and actual_steps != action_cap:
        raise ContractError("a failed episode must consume its complete registered action cap")
    efficiency = float((oracle_steps / actual_steps) ** 2) if success and actual_steps else 0.0
    routing_goal = _routing_goal(str(row["condition"]), target)
    routing_reached = bool(routing_goal is not None and first_target == routing_goal)
    return {
        "success": success,
        "efficiency": efficiency,
        "oracle_steps": oracle_steps,
        "actual_steps": actual_steps,
        "action_cap": action_cap,
        "first_target": first_target,
        "routing_goal": routing_goal,
        "routing_goal_reached": routing_reached,
        "wrong_goal_visits": int(first_target is not None and first_target != target),
        "action_decisions": actual_steps,
        "revisit_count": revisit_count,
        "any_repeated_real_frame": repeated,
        "first_repeated_real_frame_id": first_repeated_frame,
        "first_repeated_step": first_repeated_step,
        "first_cycle_length": first_cycle_length,
        "short_loop_2_to_4": short_loop,
        "failure_stage": _failure_stage(
            routing_reached=routing_reached,
            reached_button=reached_button,
            door_opened=door_opened,
            door_crossed=door_crossed,
        ),
    }


def _same_value(observed: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        return isinstance(observed, (float, int, np.floating, np.integer)) and math.isclose(
            float(observed), expected, rel_tol=1e-6, abs_tol=1e-8
        )
    return observed == expected


def _validate_episode_provenance(
    rows: Sequence[Mapping[str, Any]],
    *,
    classification_rows: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    roots: Sequence[str],
    root_records: Sequence[Mapping[str, Any]],
    belief_records: Mapping[tuple[str, str], Mapping[str, Any]],
    score_caches_by_seed: Mapping[
        int, Mapping[tuple[str, str, tuple[float, float]], Sequence[float]]
    ],
    config: Mapping[str, Any],
) -> None:
    root_lookup = _registered_root_lookup(root_records, expected_roots=roots)
    resolution = int(config["task"]["render_resolution"])
    expected_frame_ids: dict[tuple[str, str], str] = {}
    for root in roots:
        support = layout_from_dict(root_lookup[root]["levels"][0]["layout"])
        for target in ("green", "blue"):
            state = initial_state(support)
            for action in shortest_plan(support, TargetColor(target)):
                state = step(support, state, action, TargetColor(target))
            expected_frame_ids[(root, target)] = frame_id(support, state, resolution=resolution)[0]
    probabilities = _classification_lookup(
        classification_rows,
        seeds=seeds,
        roots=roots,
        belief_records=belief_records,
        expected_frame_ids=expected_frame_ids,
    )
    layouts = {root: layout_from_dict(root_lookup[root]["levels"][1]["layout"]) for root in roots}
    frame_identity_cache: dict[tuple[Any, Any, bool, int], str] = {}
    oracle_steps_cache = {
        (root, target): len(shortest_plan(layout, TargetColor(target)))
        for root, layout in layouts.items()
        for target in ("green", "blue")
    }
    cap_factor = float(config["evaluation"]["action_cap_oracle_factor"])
    if set(score_caches_by_seed) != {int(seed) for seed in seeds}:
        raise ContractError("frozen-score audit cache lost a registered model seed")
    replay_fields = (
        "success",
        "efficiency",
        "oracle_steps",
        "actual_steps",
        "action_cap",
        "first_target",
        "routing_goal",
        "routing_goal_reached",
        "wrong_goal_visits",
        "action_decisions",
        "revisit_count",
        "any_repeated_real_frame",
        "first_repeated_real_frame_id",
        "first_repeated_step",
        "first_cycle_length",
        "short_loop_2_to_4",
        "failure_stage",
    )
    for row in rows:
        seed = int(row["seed"])
        root = str(row["root_id"])
        target = str(row["target_color"])
        condition = str(row["condition"])
        expected_belief, evidence_root = _expected_belief_provenance(
            condition=condition,
            seed=seed,
            root=root,
            target=target,
            probabilities=probabilities,
            roots=roots,
        )
        observed_belief = np.asarray(row.get("belief"), dtype=np.float64)
        if (
            row.get("reader_id") != SOURCE_READER_ID
            or observed_belief.shape != (2,)
            or not np.isfinite(observed_belief).all()
            or not np.allclose(observed_belief, expected_belief, rtol=0.0, atol=1e-6)
            or row.get("evidence_root_id") != evidence_root
            or row.get("donor_dyad_id") != donor_dyad_id(root, roots)
        ):
            raise ContractError("episode belief or evidence provenance differs")
        replay = _replay_episode(
            row,
            layout=layouts[root],
            action_cap_factor=cap_factor,
            resolution=resolution,
            frame_identity_cache=frame_identity_cache,
            score_cache=score_caches_by_seed[seed],
            oracle_steps=oracle_steps_cache[(root, target)],
        )
        if any(not _same_value(row.get(field), replay[field]) for field in replay_fields):
            raise ContractError("episode row differs from its registered action-trace replay")


def _root_indices(root_count: int, *, resamples: int, seed: int) -> np.ndarray:
    if root_count <= 0 or resamples <= 0:
        raise ContractError("bootstrap needs positive units and resamples")
    return np.random.default_rng(seed).integers(0, root_count, size=(resamples, root_count))


def _bootstrap(values: np.ndarray, indices: np.ndarray) -> dict[str, Any]:
    if values.ndim != 1 or len(values) != indices.shape[1] or not np.isfinite(values).all():
        raise ContractError("bootstrap values are invalid or misaligned")
    draws = values[indices].mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "units": len(values),
    }


def _paired_controller_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition: str,
    mode: str,
    field: str,
    all_seeds: Sequence[int],
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    active = {int(seed) for seed in all_seeds} if include_seeds is None else include_seeds
    selected = [
        row
        for row in rows
        if row["condition"] == condition
        and row["successor_mode"] == mode
        and int(row["seed"]) in active
    ]
    cells: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    for row in selected:
        key = (str(row["root_id"]), str(row["target_color"]), int(row["seed"]))
        controller = str(row["controller"])
        if controller in cells[key]:
            raise ContractError("controller contrast has a duplicate cell")
        cells[key][controller] = float(row[field])
    required = {"greedy", "cycle_aware"}
    if not cells or any(set(pair) != required for pair in cells.values()):
        raise ContractError("controller contrast is not strictly paired")
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, _target, _seed), pair in cells.items():
        by_root[root].append(pair["cycle_aware"] - pair["greedy"])
    expected = 2 * len(active)
    if any(len(values) != expected for values in by_root.values()):
        raise ContractError("controller contrast lost a target twin or seed")
    roots = sorted(by_root)
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _paired_condition_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    condition_a: str,
    condition_b: str,
    field: str,
    all_seeds: Sequence[int],
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    active = {int(seed) for seed in all_seeds} if include_seeds is None else include_seeds
    selected = [
        row
        for row in rows
        if row["controller"] == "cycle_aware"
        and row["successor_mode"] == "predicted"
        and row["condition"] in (condition_a, condition_b)
        and int(row["seed"]) in active
    ]
    cells: dict[tuple[str, str, int], dict[str, float]] = defaultdict(dict)
    for row in selected:
        key = (str(row["root_id"]), str(row["target_color"]), int(row["seed"]))
        condition = str(row["condition"])
        if condition in cells[key]:
            raise ContractError("condition contrast has a duplicate cell")
        cells[key][condition] = float(row[field])
    required = {condition_a, condition_b}
    if not cells or any(set(pair) != required for pair in cells.values()):
        raise ContractError("condition contrast is incomplete")
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, _target, _seed), pair in cells.items():
        by_root[root].append(pair[condition_a] - pair[condition_b])
    expected = 2 * len(active)
    if any(len(values) != expected for values in by_root.values()):
        raise ContractError("condition contrast lost a target twin or seed")
    roots = sorted(by_root)
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _flip_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    positive: str,
    opposite: str,
    all_seeds: Sequence[int],
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    active = {int(seed) for seed in all_seeds} if include_seeds is None else include_seeds
    selected = [
        row
        for row in rows
        if row["controller"] == "cycle_aware"
        and row["successor_mode"] == "predicted"
        and row["condition"] in (positive, opposite)
        and int(row["seed"]) in active
    ]
    cells: dict[tuple[str, str, int], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in selected:
        key = (str(row["root_id"]), str(row["target_color"]), int(row["seed"]))
        condition = str(row["condition"])
        if condition in cells[key]:
            raise ContractError("directional flip has a duplicate cell")
        cells[key][condition] = row
    if not cells or any(set(pair) != {positive, opposite} for pair in cells.values()):
        raise ContractError("directional flip grid is incomplete")
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, target, _seed), pair in cells.items():
        other = opposite_target(target).value
        indicator = float(
            pair[positive]["first_target"] == target and pair[opposite]["first_target"] == other
        )
        by_root[root].append(indicator)
    expected = 2 * len(active)
    if any(len(values) != expected for values in by_root.values()):
        raise ContractError("directional flip lost a target twin or seed")
    roots = sorted(by_root)
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _fresh_twin_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    all_seeds: Sequence[int],
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    active = {int(seed) for seed in all_seeds} if include_seeds is None else include_seeds
    pairs: dict[tuple[str, int], dict[str, bool]] = defaultdict(dict)
    for row in rows:
        if int(row["seed"]) not in active:
            continue
        key = (str(row["root_id"]), int(row["seed"]))
        target = str(row["target_color"])
        if target in pairs[key]:
            raise ContractError("fresh classification has a duplicate twin cell")
        pairs[key][target] = bool(row["correct"])
    if not pairs or any(set(pair) != {"green", "blue"} for pair in pairs.values()):
        raise ContractError("fresh classification lost a twin")
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, _seed), pair in pairs.items():
        by_root[root].append(float(pair["green"] and pair["blue"]))
    if any(len(values) != len(active) for values in by_root.values()):
        raise ContractError("fresh twin statistic lost a seed")
    roots = sorted(by_root)
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _oracle_routing_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    all_seeds: Sequence[int],
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    active = {int(seed) for seed in all_seeds} if include_seeds is None else include_seeds
    selected = [
        row
        for row in rows
        if row["controller"] == "cycle_aware"
        and row["successor_mode"] == "predicted"
        and row["condition"] in ("oracle", "oracle_opposite")
        and int(row["seed"]) in active
    ]
    cells: set[tuple[str, str, int, str]] = set()
    by_root: dict[str, list[float]] = defaultdict(list)
    for row in selected:
        key = (
            str(row["root_id"]),
            str(row["target_color"]),
            int(row["seed"]),
            str(row["condition"]),
        )
        if key in cells:
            raise ContractError("oracle routing statistic has a duplicate cell")
        cells.add(key)
        by_root[key[0]].append(float(bool(row["routing_goal_reached"])))
    expected = 4 * len(active)
    if not by_root or any(len(values) != expected for values in by_root.values()):
        raise ContractError("oracle routing statistic lost a condition, twin, or seed")
    roots = sorted(by_root)
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _align_roots(expected: Sequence[str], roots: Sequence[str], values: np.ndarray) -> np.ndarray:
    if len(roots) != len(values) or set(expected) != set(roots):
        raise ContractError("root statistics are misaligned")
    lookup = dict(zip(roots, values, strict=True))
    return np.asarray([lookup[root] for root in expected], dtype=np.float64)


def _recovery(
    numerator: np.ndarray,
    denominator: np.ndarray,
    indices: np.ndarray,
) -> dict[str, Any]:
    if numerator.shape != denominator.shape or numerator.ndim != 1:
        raise ContractError("recovery arrays are misaligned")
    numerator_draw = numerator[indices].mean(axis=1)
    denominator_draw = denominator[indices].mean(axis=1)
    invalid = denominator_draw <= 0
    draws = np.full(denominator_draw.shape, -np.inf, dtype=np.float64)
    draws[~invalid] = numerator_draw[~invalid] / denominator_draw[~invalid]
    point_denominator = float(denominator.mean())
    point = float(numerator.mean() / point_denominator) if point_denominator > 0 else None
    lower_index = math.floor((len(draws) - 1) * 0.025)
    if point is None or int(invalid.sum()) > lower_index:
        ci = None
    else:
        quantiles = np.quantile(draws, (0.025, 0.975))
        ci = (
            [float(quantiles[0]), float(quantiles[1])]
            if bool(np.isfinite(quantiles).all())
            else None
        )
    return {
        "estimate": point,
        "ci95": ci,
        "numerator": float(numerator.mean()),
        "denominator": point_denominator,
        "invalid_count": int(invalid.sum()),
        "units": len(numerator),
    }


def _donor_values(
    rows: Sequence[Mapping[str, Any]],
    *,
    roots: Sequence[str],
    all_seeds: Sequence[int],
    include_seeds: set[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    names, values = _paired_condition_values(
        rows,
        condition_a="same_color_donor",
        condition_b="uniform",
        field="efficiency",
        all_seeds=all_seeds,
        include_seeds=include_seeds,
    )
    lookup = dict(zip(names, values, strict=True))
    dyads: dict[str, list[float]] = defaultdict(list)
    for root in sorted(roots):
        dyads[donor_dyad_id(root, roots)].append(lookup[root])
    if any(len(values) != 2 for values in dyads.values()):
        raise ContractError("same-color donor units are not non-overlapping dyads")
    ids = sorted(dyads)
    return ids, np.asarray([np.mean(dyads[item]) for item in ids], dtype=np.float64)


def _qualification_arrays(
    classification_rows: Sequence[Mapping[str, Any]],
    episode_rows: Sequence[Mapping[str, Any]],
    *,
    roots: Sequence[str],
    all_seeds: Sequence[int],
    include_seeds: set[int] | None = None,
) -> dict[str, np.ndarray]:
    active = {int(seed) for seed in all_seeds} if include_seeds is None else include_seeds
    ordered = sorted(roots)
    primary_roots, primary = _paired_controller_values(
        episode_rows,
        condition="learned",
        mode="predicted",
        field="efficiency",
        all_seeds=all_seeds,
        include_seeds=active,
    )
    twin_roots, twins = _fresh_twin_values(
        classification_rows,
        all_seeds=all_seeds,
        include_seeds=active,
    )
    head_roots, headroom = _paired_condition_values(
        episode_rows,
        condition_a="oracle",
        condition_b="uniform",
        field="efficiency",
        all_seeds=all_seeds,
        include_seeds=active,
    )
    learned_roots, learned_gain = _paired_condition_values(
        episode_rows,
        condition_a="learned",
        condition_b="uniform",
        field="efficiency",
        all_seeds=all_seeds,
        include_seeds=active,
    )
    learned_flip_roots, learned_flip = _flip_values(
        episode_rows,
        positive="learned",
        opposite="opposite",
        all_seeds=all_seeds,
        include_seeds=active,
    )
    oracle_flip_roots, oracle_flip = _flip_values(
        episode_rows,
        positive="oracle",
        opposite="oracle_opposite",
        all_seeds=all_seeds,
        include_seeds=active,
    )
    routing_roots, routing = _oracle_routing_values(
        episode_rows,
        all_seeds=all_seeds,
        include_seeds=active,
    )
    _dyad_ids, donor = _donor_values(
        episode_rows,
        roots=ordered,
        all_seeds=all_seeds,
        include_seeds=active,
    )
    return {
        "fresh_twin_both_correct": _align_roots(ordered, twin_roots, twins),
        "primary_cycle_aware_gain": _align_roots(ordered, primary_roots, primary),
        "oracle_headroom": _align_roots(ordered, head_roots, headroom),
        "learned_gain": _align_roots(ordered, learned_roots, learned_gain),
        "opposite_directional_flip": _align_roots(ordered, learned_flip_roots, learned_flip),
        "oracle_directional_flip_ceiling": _align_roots(ordered, oracle_flip_roots, oracle_flip),
        "oracle_pair_routing_goal_reach": _align_roots(ordered, routing_roots, routing),
        "same_color_donor_minus_uniform": donor,
    }


def _point_gates(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    denominator = float(arrays["oracle_headroom"].mean())
    learned = float(arrays["learned_gain"].mean())
    recovery = learned / denominator if denominator > 0 else None
    estimates = {
        "fresh_twin_both_correct": float(arrays["fresh_twin_both_correct"].mean()),
        "primary_cycle_aware_gain": float(arrays["primary_cycle_aware_gain"].mean()),
        "oracle_headroom": denominator,
        "recovery_ratio": recovery,
        "opposite_directional_flip": float(arrays["opposite_directional_flip"].mean()),
        "oracle_directional_flip_ceiling": float(arrays["oracle_directional_flip_ceiling"].mean()),
        "same_color_donor_minus_uniform": float(arrays["same_color_donor_minus_uniform"].mean()),
        "oracle_pair_routing_goal_reach": float(arrays["oracle_pair_routing_goal_reach"].mean()),
    }
    passes = {
        "fresh_twin_both_correct": estimates["fresh_twin_both_correct"] > 0.5,
        "primary_cycle_aware_gain": estimates["primary_cycle_aware_gain"] > 0.0,
        "oracle_headroom": estimates["oracle_headroom"] > 0.0,
        "recovery_ratio": recovery is not None and recovery > 0.5,
        "opposite_directional_flip": estimates["opposite_directional_flip"] > 0.5,
        "oracle_directional_flip_ceiling": estimates["oracle_directional_flip_ceiling"] > 0.5,
        "same_color_donor_minus_uniform": estimates["same_color_donor_minus_uniform"] > 0.0,
        "oracle_pair_routing_goal_reach": estimates["oracle_pair_routing_goal_reach"] > 0.5,
    }
    return {"estimates": estimates, "passes": passes, "all_pass": all(passes.values())}


def _diagnostic_summary(
    episode_rows: Sequence[Mapping[str, Any]],
    graph_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    cells: dict[str, Any] = {}
    for mode in ("predicted", "real"):
        for controller in ("greedy", "cycle_aware"):
            selected = [
                row
                for row in episode_rows
                if row["successor_mode"] == mode and row["controller"] == controller
            ]
            key = f"{controller}:{mode}"
            stages: dict[str, float] = {}
            for stage in (
                "never_reached_button",
                "reached_button_but_door_not_opened",
                "door_opened_but_not_crossed",
                "door_crossed_but_routing_goal_not_first_reached",
                "routing_goal_first_reached",
            ):
                eligible = [row for row in selected if row["routing_goal"] is not None]
                stages[stage] = float(np.mean([row["failure_stage"] == stage for row in eligible]))
            cells[key] = {
                "episodes": len(selected),
                "efficiency": float(np.mean([row["efficiency"] for row in selected])),
                "success": float(np.mean([row["success"] for row in selected])),
                "any_repeated_real_frame": float(
                    np.mean([row["any_repeated_real_frame"] for row in selected])
                ),
                "short_loop_2_to_4": float(np.mean([row["short_loop_2_to_4"] for row in selected])),
                "failure_stage_fraction": stages,
            }
    graph_by_condition = {
        condition: float(
            np.mean(
                [row["routing_goal_reached"] for row in graph_rows if row["condition"] == condition]
            )
        )
        for condition in ("oracle", "oracle_opposite")
    }
    return {
        "controller_mode": cells,
        "graph_routing_ceiling": {
            "by_condition": graph_by_condition,
            "combined": float(np.mean([row["routing_goal_reached"] for row in graph_rows])),
            "uses_final_environment_success": False,
        },
    }


def _score_rows_core(
    classification_rows: Sequence[Mapping[str, Any]],
    episode_rows: Sequence[Mapping[str, Any]],
    graph_rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    expected_root_ids: Sequence[str],
    source_readout_gate: bool,
) -> dict[str, Any]:
    roots = sorted(set(expected_root_ids))
    seeds = tuple(int(seed) for seed in config["evaluation"]["seeds"])
    if len(roots) != int(config["data"]["root_count"]):
        raise ContractError("fresh confirmation root denominator changed")
    _validate_classification_grid(classification_rows, seeds=seeds, roots=roots)
    _validate_episode_grid(episode_rows, seeds=seeds, roots=roots, config=config)
    graph_observed = {
        (str(row["root_id"]), str(row["target_color"]), str(row["condition"])) for row in graph_rows
    }
    graph_expected = {
        (root, target, condition)
        for root in roots
        for target in ("green", "blue")
        for condition in ("oracle", "oracle_opposite")
    }
    if graph_observed != graph_expected or len(graph_rows) != len(graph_observed):
        raise ContractError("graph routing ceiling grid is incomplete or duplicated")
    _finite_payload(graph_rows, label="graph rows")

    arrays = _qualification_arrays(
        classification_rows,
        episode_rows,
        roots=roots,
        all_seeds=seeds,
    )
    resamples = int(config["evaluation"]["bootstrap_resamples"])
    bootstrap_seed = int(config["evaluation"]["bootstrap_seed"])
    indices = _root_indices(len(roots), resamples=resamples, seed=bootstrap_seed)
    dyad_count = len(roots) // 2
    dyad_indices = _root_indices(dyad_count, resamples=resamples, seed=bootstrap_seed + 1)
    summaries = {
        "fresh_twin_both_correct": _bootstrap(arrays["fresh_twin_both_correct"], indices),
        "primary_cycle_aware_gain": _bootstrap(arrays["primary_cycle_aware_gain"], indices),
        "oracle_headroom": _bootstrap(arrays["oracle_headroom"], indices),
        "recovery_ratio": _recovery(arrays["learned_gain"], arrays["oracle_headroom"], indices),
        "opposite_directional_flip": _bootstrap(arrays["opposite_directional_flip"], indices),
        "oracle_directional_flip_ceiling": _bootstrap(
            arrays["oracle_directional_flip_ceiling"], indices
        ),
        "same_color_donor_minus_uniform": _bootstrap(
            arrays["same_color_donor_minus_uniform"], dyad_indices
        ),
        "oracle_pair_routing_goal_reach": _bootstrap(
            arrays["oracle_pair_routing_goal_reach"], indices
        ),
    }
    full_passes = {
        "source_readout_gate": bool(source_readout_gate),
        "fresh_twin_both_correct": summaries["fresh_twin_both_correct"]["ci95"][0] > 0.5,
        "primary_cycle_aware_gain": summaries["primary_cycle_aware_gain"]["ci95"][0] > 0.0,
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
        "oracle_pair_routing_goal_reach": summaries["oracle_pair_routing_goal_reach"]["ci95"][0]
        > 0.5,
    }
    loso: dict[str, Any] = {}
    for omitted in seeds:
        included = set(seeds) - {omitted}
        subset = _qualification_arrays(
            classification_rows,
            episode_rows,
            roots=roots,
            all_seeds=seeds,
            include_seeds=included,
        )
        loso[str(omitted)] = _point_gates(subset)
    loso_pass = all(value["all_pass"] for value in loso.values())
    readout_ok = bool(
        full_passes["source_readout_gate"]
        and full_passes["fresh_twin_both_correct"]
        and all(value["passes"]["fresh_twin_both_correct"] for value in loso.values())
    )
    primary_ok = bool(
        full_passes["primary_cycle_aware_gain"]
        and all(value["passes"]["primary_cycle_aware_gain"] for value in loso.values())
    )
    qualified = bool(all(full_passes.values()) and loso_pass)
    if not readout_ok:
        status = "reader_distribution_shift_no_go"
    elif not primary_ok:
        status = "controller_no_gain"
    elif not qualified:
        status = "downstream_no_go"
    else:
        status = "cycle_aware_controller_qualified_for_v3_3"

    efficiency_cells: dict[str, float] = {}
    for condition in config["evaluation"]["conditions"]:
        for mode in config["evaluation"]["successor_modes"]:
            for controller in config["evaluation"]["controllers"]:
                selected = [
                    row
                    for row in episode_rows
                    if row["condition"] == condition
                    and row["successor_mode"] == mode
                    and row["controller"] == controller
                ]
                efficiency_cells[f"{condition}:{mode}:{controller}"] = float(
                    np.mean([row["efficiency"] for row in selected])
                )
    return {
        "classification_summary": {
            "aggregate": _classification_summary(classification_rows),
            "by_seed": {
                str(seed): _classification_summary(
                    [row for row in classification_rows if int(row["seed"]) == seed]
                )
                for seed in seeds
            },
        },
        "qualification_metrics": summaries,
        "full_data_passes": full_passes,
        "leave_one_seed_out": loso,
        "leave_one_seed_out_pass": loso_pass,
        "status": status,
        "qualified": qualified,
        "root_units": len(roots),
        "donor_dyad_units": dyad_count,
        "efficiency_cells": efficiency_cells,
        "diagnostics": _diagnostic_summary(episode_rows, graph_rows),
    }


def score_rows(
    classification_rows: Sequence[Mapping[str, Any]],
    episode_rows: Sequence[Mapping[str, Any]],
    graph_rows: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    expected_root_ids: Sequence[str],
    root_records: Sequence[Mapping[str, Any]],
    belief_records: Mapping[tuple[str, str], Mapping[str, Any]],
    score_caches_by_seed: Mapping[
        int, Mapping[tuple[str, str, tuple[float, float]], Sequence[float]]
    ],
    source_readout_gate: bool,
) -> dict[str, Any]:
    """Validate registered provenance and then compute the frozen score.

    The public scorer deliberately requires the registered layouts and WIN-frame
    records.  Numeric self-consistency alone is insufficient: every action trace
    is replayed under the true target dynamics, and every condition belief is
    reconstructed from its registered fresh-reader evidence.
    """

    roots = sorted(set(expected_root_ids))
    seeds = tuple(int(seed) for seed in config["evaluation"]["seeds"])
    _validate_classification_grid(classification_rows, seeds=seeds, roots=roots)
    _validate_episode_grid(episode_rows, seeds=seeds, roots=roots, config=config)
    _validate_episode_provenance(
        episode_rows,
        classification_rows=classification_rows,
        seeds=seeds,
        roots=roots,
        root_records=root_records,
        belief_records=belief_records,
        score_caches_by_seed=score_caches_by_seed,
        config=config,
    )
    expected_graph = graph_routing_rows(
        root_records,
        action_cap_factor=float(config["evaluation"]["action_cap_oracle_factor"]),
    )
    expected_graph_by_key = {
        (str(row["root_id"]), str(row["target_color"]), str(row["condition"])): row
        for row in expected_graph
    }
    observed_graph_by_key = {
        (str(row["root_id"]), str(row["target_color"]), str(row["condition"])): row
        for row in graph_rows
    }
    if set(observed_graph_by_key) != set(expected_graph_by_key) or len(graph_rows) != len(
        observed_graph_by_key
    ):
        raise ContractError("graph routing ceiling grid differs from registered roots")
    graph_fields = (
        "routing_goal",
        "first_target",
        "routing_goal_reached",
        "actual_steps",
        "action_cap",
        "actions",
    )
    for key, expected in expected_graph_by_key.items():
        observed = observed_graph_by_key[key]
        if any(observed.get(field) != expected[field] for field in graph_fields):
            raise ContractError("graph routing row differs from exact registered replay")
    return _score_rows_core(
        classification_rows,
        episode_rows,
        graph_rows,
        config=config,
        expected_root_ids=roots,
        source_readout_gate=source_readout_gate,
    )


def confirm(
    *,
    v321_base: str | Path,
    reader_checkpoint_dir: str | Path,
    v32_checkpoint_dir: str | Path,
    selection_receipt: str | Path,
    source_confirmation_report: str | Path,
    device: str,
    output_path: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root)
    latent_receipt = require_latent_receipt(base=root)
    source_base, source_config = _source_v321_config(v321_base, config=config)
    source_binding = _validate_selection_and_source_gate(
        selection_receipt,
        source_confirmation_report=source_confirmation_report,
        reader_checkpoint_dir=reader_checkpoint_dir,
        source_config=source_config,
        config=config,
    )
    if (
        latent_receipt.get("selection_receipt", {}).get("file_sha256")
        != source_binding["selection_receipt_sha256"]
        or latent_receipt.get("source_confirmation_report", {}).get("file_sha256")
        != source_binding["source_confirmation_report_sha256"]
        or latent_receipt.get("reader_checkpoint_grid_sha256")
        != source_binding["winner_checkpoint_sha256"]
    ):
        raise ContractError("latent cache is bound to different reader source files")

    train_selection_path = source_base / "data" / "audits" / "latent_cache_train_selection.json"
    if not train_selection_path.is_file():
        raise ContractError("missing V3.2.1 train/selection latent receipt")
    train_selection_sha = file_sha256(train_selection_path)
    roots_rows = load_base_roots(base=root)
    roots = sorted(str(row["root_id"]) for row in roots_rows)
    root_lookup = {str(row["root_id"]): row for row in roots_rows}
    if len(root_lookup) != len(roots_rows):
        raise ContractError("fresh root identity is duplicated")
    belief_records = belief_records_by_root_color(base=root)
    donors = same_color_donor_map(base=root)
    seeds = tuple(int(seed) for seed in config["evaluation"]["seeds"])
    torch_device = torch.device(device)
    latent = LatentStore(base=root)
    classification_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    model_receipts: dict[str, Any] = {}
    frozen_modules: list[tuple[str, torch.nn.Module]] = []
    frozen_before: dict[str, str] = {}
    score_caches_by_seed: dict[
        int, dict[tuple[str, str, tuple[float, float]], tuple[float, ...]]
    ] = {}
    total_decisions = 0

    for seed in seeds:
        reader, reader_identity = _load_reader(
            reader_checkpoint_dir,
            seed=seed,
            source_config=source_config,
            config=config,
            device=torch_device,
            train_selection_latent_receipt_sha256=train_selection_sha,
        )
        controller_source = _load_controller_source(
            v32_checkpoint_dir,
            seed=seed,
            config=config,
            device=torch_device,
        )
        _validate_reader_controller_binding(reader_identity, controller_source)
        latent_controller = latent_receipt.get("external_v32_grid", {}).get(str(seed), {})
        if (
            latent_controller.get("file_sha256") != controller_source["identity"]["file_sha256"]
            or latent_controller.get("predictor_state_sha256")
            != controller_source["identity"]["state_sha256"]["predictor"]
            or latent_controller.get("dual_value_state_sha256")
            != controller_source["identity"]["state_sha256"]["dual_value"]
        ):
            raise ContractError("latent cache is bound to another V3.2 controller")
        predictor = controller_source["predictor"]
        dual_value = controller_source["dual_value"]
        seed_score_cache: dict[tuple[str, str, tuple[float, float]], tuple[float, ...]] = {}
        score_caches_by_seed[seed] = seed_score_cache
        for name, module in (
            (f"reader:{seed}", reader),
            (f"predictor:{seed}", predictor),
            (f"dual_value:{seed}", dual_value),
        ):
            frozen_modules.append((name, module))
            frozen_before[name] = state_dict_sha256(module.state_dict())

        seed_classification, learned = _classification_rows(
            reader,
            seed=seed,
            records=belief_records,
            latent=latent,
            device=torch_device,
        )
        classification_rows.extend(seed_classification)
        for root_id in roots:
            layout = layout_from_dict(root_lookup[root_id]["levels"][1]["layout"])
            for target in ("green", "blue"):
                for condition in config["evaluation"]["conditions"]:
                    belief, evidence_root = _belief_for_condition(
                        str(condition),
                        root_id=root_id,
                        target=target,
                        learned=learned,
                        donors=donors,
                    )
                    for mode in config["evaluation"]["successor_modes"]:
                        for controller_id in config["evaluation"]["controllers"]:
                            result = run_episode(
                                layout=layout,
                                target=target,
                                condition=str(condition),
                                belief=belief,
                                successor_mode=str(mode),
                                controller_id=str(controller_id),
                                predictor=predictor,
                                dual_value=dual_value,
                                residual_scale=float(controller_source["residual_scale"]),
                                latent=latent,
                                resolution=int(config["task"]["render_resolution"]),
                                action_cap_factor=float(
                                    config["evaluation"]["action_cap_oracle_factor"]
                                ),
                                device=torch_device,
                                score_cache=seed_score_cache,
                            )
                            total_decisions += int(result["action_decisions"])
                            episode_rows.append(
                                {
                                    "reader_id": SOURCE_READER_ID,
                                    "seed": seed,
                                    "root_id": root_id,
                                    "target_color": target,
                                    "condition": str(condition),
                                    "successor_mode": str(mode),
                                    "controller": str(controller_id),
                                    "evidence_root_id": evidence_root,
                                    "donor_dyad_id": donor_dyad_id(root_id, roots),
                                    "belief": [float(item) for item in belief],
                                    **result,
                                }
                            )
        model_receipts[str(seed)] = {
            "reader": reader_identity,
            "controller_v3_2": controller_source["identity"],
        }

    frozen_after = {name: state_dict_sha256(module.state_dict()) for name, module in frozen_modules}
    if frozen_before != frozen_after:
        raise ContractError("a frozen parameter changed during V3.2.2 confirmation")
    graph_rows = graph_routing_rows(
        roots_rows,
        action_cap_factor=float(config["evaluation"]["action_cap_oracle_factor"]),
    )
    score = score_rows(
        classification_rows,
        episode_rows,
        graph_rows,
        config=config,
        expected_root_ids=roots,
        root_records=roots_rows,
        belief_records=belief_records,
        score_caches_by_seed=score_caches_by_seed,
        source_readout_gate=bool(source_binding["source_readout_gate"]),
    )
    report = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "winner_reader_id": SOURCE_READER_ID,
        "source_binding": source_binding,
        "latent_receipt_sha256": file_sha256(
            root / "data" / "audits" / "latent_cache_confirmation.json"
        ),
        "model_receipts": model_receipts,
        "frozen_state_before": frozen_before,
        "frozen_state_after": frozen_after,
        "classification_rows": classification_rows,
        "episode_rows": episode_rows,
        "graph_routing_rows": graph_rows,
        "score": score,
        "compute_receipt": {
            "classification_rows": len(classification_rows),
            "closed_loop_episodes": len(episode_rows),
            "action_decisions": total_decisions,
            "candidate_successors_scored": total_decisions * ACTION_COUNT,
            "unique_frozen_score_audit_entries": sum(
                len(cache) for cache in score_caches_by_seed.values()
            ),
            "frozen_score_audit_by_seed": {
                str(seed): _score_cache_receipt(score_caches_by_seed[seed]) for seed in seeds
            },
            "graph_routing_episodes": len(graph_rows),
            "optimizer_created": False,
            "parameter_updates": False,
        },
    }
    _finite_payload(report, label="confirmation report")
    destination = Path(output_path)
    if destination.exists():
        raise ContractError("confirmation output already exists")
    write_json(destination, report)
    return report
