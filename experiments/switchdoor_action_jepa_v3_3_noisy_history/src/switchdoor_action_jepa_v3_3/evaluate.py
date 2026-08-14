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
    history_records_by_identity,
    load_base_roots,
    load_private_history_records,
    same_color_donor_map,
    state_from_dict,
    verify_data,
)
from .encoder import (
    checkpoint_grid_sha256,
    encoder_feature_identity,
    encoder_identity_from_receipt,
    external_v32_grid,
    external_v32_grid_identity,
    load_latent,
    require_latent_receipt,
    scientific_config_sha256,
    state_dict_sha256,
)
from .env import (
    ACTIONS,
    Action,
    State,
    SwitchDoorLevel,
    frame_id,
    goal_position,
    initial_state,
    layout_from_dict,
    physical_state_key,
    shortest_plan,
    step,
)
from .models import (
    ActionPredictor,
    BeliefHead,
    DualTargetValue,
    HistoryBeliefHead,
    architecture_identity,
    candidate_successors,
    dual_target_action_values,
    weighted_action_scores,
)

V33_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v3-3-v1"
STATUS_TO_INDEX = {"CONTINUE": 0, "WIN": 1}
TARGET_TO_INDEX = {"green": 0, "blue": 1}
INDEX_TO_TARGET = ("green", "blue")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_hash(modules: Sequence[torch.nn.Module]) -> str:
    digest = hashlib.sha256()
    for module_index, module in enumerate(modules):
        for name, value in sorted(module.state_dict().items()):
            tensor = value.detach().cpu().contiguous()
            digest.update(f"{module_index}:{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _opposite_color(color: str) -> str:
    if color not in TARGET_TO_INDEX:
        raise ContractError(f"unknown target color: {color}")
    return "blue" if color == "green" else "green"


def _as_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{name} must be a mapping")
    return value


def _load_checkpoint(
    path: Path,
    *,
    config: Mapping[str, Any],
    device: torch.device,
    encoder_identity: Mapping[str, Any],
    external: Mapping[str, Any],
) -> dict[str, Any]:
    """Load one V3.3 checkpoint and fail closed on every scientific binding."""

    if not path.is_file():
        raise ContractError(f"missing V3.3 checkpoint: {path}")
    try:
        seed = int(path.stem.removeprefix("seed_"))
    except ValueError as error:
        raise ContractError(f"invalid V3.3 checkpoint filename: {path.name}") from error
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, Mapping):
        raise ContractError("V3.3 checkpoint must contain a mapping")
    expected = {
        "checkpoint_schema": V33_CHECKPOINT_SCHEMA,
        "protocol_id": config["protocol_id"],
        "seed": seed,
        "scientific_config_sha256": scientific_config_sha256(config),
        "encoder_identity": dict(encoder_identity),
        "history_model_config": config["history_model"],
        "training_config": config["training"],
        "checkpoint_selection": "fixed_final_registered_epoch",
    }
    for field, wanted in expected.items():
        if value.get(field) != wanted:
            raise ContractError(f"V3.3 checkpoint {field} differs: {path}")

    source = _as_mapping(value.get("external_v32_identity"), name="external_v32_identity")
    source_states = _as_mapping(source.get("state_sha256"), name="external state hashes")
    expected_source = {
        "file_sha256": external["file_sha256"],
        "checkpoint_schema": config["training"]["external_v3_2"]["required_checkpoint_schema"],
        "protocol_id": config["training"]["external_v3_2"]["source_protocol_id"],
        "scientific_config_sha256": config["training"]["external_v3_2"][
            "source_scientific_config_sha256"
        ],
        "seed": seed,
        "model_config": external["model_config"],
        "encoder_feature_identity": external["encoder_feature_identity"],
        "residual_scale": float(external["residual_scale"]),
    }
    for field, wanted in expected_source.items():
        actual = source.get(field)
        if field == "residual_scale":
            if not math.isclose(float(actual), wanted, rel_tol=0.0, abs_tol=1e-12):
                raise ContractError("V3.3 residual scale differs from frozen V3.2")
        elif actual != wanted:
            raise ContractError(f"V3.3 external V3.2 {field} differs")
    expected_source_hashes = {
        "predictor": external["predictor_sha256"],
        "v32_belief_head": external["belief_head_sha256"],
        "dual_value": external["dual_value_sha256"],
    }
    if dict(source_states) != expected_source_hashes:
        raise ContractError("V3.3 external V3.2 state grid differs")

    raw_states = {
        "predictor": value.get("predictor"),
        "v32_belief_head": value.get("v32_belief_head"),
        "dual_value": value.get("dual_value"),
        "history_belief_head": value.get("history_belief_head"),
    }
    if any(not isinstance(state, Mapping) or not state for state in raw_states.values()):
        raise ContractError("V3.3 checkpoint lacks a required module state")
    actual_frozen_hashes = {
        name: state_dict_sha256(raw_states[name])
        for name in ("predictor", "v32_belief_head", "dual_value")
    }
    if actual_frozen_hashes != expected_source_hashes:
        raise ContractError("a frozen V3.2 state changed inside the V3.3 checkpoint")

    source_model_config = _as_mapping(source["model_config"], name="V3.2 model config")
    predictor = ActionPredictor(source_model_config).to(device)
    v32_belief_head = BeliefHead(source_model_config).to(device)
    dual_value = DualTargetValue(source_model_config).to(device)
    history_belief_head = HistoryBeliefHead(
        config["history_model"],
        successor_feature_dim=int(source_model_config["hidden_dim"]),
    ).to(device)
    modules = (predictor, v32_belief_head, dual_value, history_belief_head)
    for name, module in zip(raw_states, modules, strict=True):
        module.load_state_dict(raw_states[name], strict=True)
        module.eval().requires_grad_(False)
    if any(parameter.requires_grad for module in modules for parameter in module.parameters()):
        raise ContractError("an evaluation parameter remained trainable")
    identity = architecture_identity(
        config["history_model"],
        history_belief_head=history_belief_head,
        v32_belief_head=v32_belief_head,
        dual_value=dual_value,
        predictor=predictor,
    )
    if value.get("model_identity") != identity:
        raise ContractError("V3.3 checkpoint architecture identity differs")
    scale = float(value.get("residual_scale", float("nan")))
    if not math.isfinite(scale) or not math.isclose(
        scale, float(external["residual_scale"]), rel_tol=0.0, abs_tol=1e-12
    ):
        raise ContractError("V3.3 checkpoint residual scale differs")
    return {
        "seed": seed,
        "predictor": predictor,
        "v32_belief_head": v32_belief_head,
        "dual_value": dual_value,
        "history_belief_head": history_belief_head,
        "residual_scale": scale,
        "modules": modules,
        "external_v32_identity": dict(source),
    }


def _latent(identity: str, *, base: Path, device: torch.device) -> torch.Tensor:
    value = load_latent(identity, base=base).astype(np.float32)
    return torch.from_numpy(value).to(device)


def _event_fields(event: Mapping[str, Any]) -> tuple[str, int, int]:
    """Extract only model-visible fields from one factual real event."""

    frame = event.get("next_frame_id")
    if not isinstance(frame, str) or len(frame) != 64:
        raise ContractError("history event next_frame_id is invalid")
    action = event.get("action")
    if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < 5:
        raise ContractError("history event action is invalid")
    status = event.get("status")
    if status not in STATUS_TO_INDEX:
        raise ContractError("history event status is invalid")
    return frame, int(action), STATUS_TO_INDEX[str(status)]


def _record_events(
    l1_record: Mapping[str, Any] | None,
    query_record: Mapping[str, Any],
) -> tuple[list[str], list[int], list[int], int]:
    l1_events: Sequence[Mapping[str, Any]] = ()
    evidence_start = 0
    if l1_record is not None:
        l1 = _as_mapping(l1_record.get("l1"), name="L1 record")
        raw_l1 = l1.get("events")
        if not isinstance(raw_l1, Sequence):
            raise ContractError("L1 events are missing")
        l1_events = raw_l1
        evidence_start = int(l1.get("evidence_start_index", -1))
        if not 0 <= evidence_start < len(l1_events):
            raise ContractError("L1 evidence suffix index is invalid")
    l2 = _as_mapping(query_record.get("l2"), name="L2 record")
    raw_l2 = l2.get("prefix_events")
    if not isinstance(raw_l2, Sequence):
        raise ContractError("L2 prefix events are missing")
    events = [*l1_events, *raw_l2]
    if not events:
        return [], [], [], evidence_start
    extracted = [_event_fields(_as_mapping(event, name="history event")) for event in events]
    frames, actions, statuses = zip(*extracted, strict=True)
    return list(frames), list(actions), list(statuses), evidence_start


def _precompute_frame_features(
    records: Sequence[Mapping[str, Any]],
    *,
    model: Mapping[str, Any],
    base: Path,
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    if batch_size <= 0:
        raise ContractError("feature_batch_size must be positive")
    identities: set[str] = set()
    for record in records:
        frames, _actions, _statuses, _evidence = _record_events(record, record)
        identities.update(frames)
        l1 = _as_mapping(record.get("l1"), name="L1 record")
        win_frame = l1.get("win_successor_frame_id")
        if not isinstance(win_frame, str):
            raise ContractError("L1 WIN successor frame is missing")
        identities.add(win_frame)
    ordered = sorted(identities)
    cache: dict[str, torch.Tensor] = {}
    head = model["v32_belief_head"]
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            keys = ordered[start : start + batch_size]
            latents = torch.stack([_latent(key, base=base, device=device) for key in keys])
            features = head.encode_frame(latents).detach().cpu().float()
            if features.ndim != 2 or features.shape[0] != len(keys):
                raise ContractError("frozen V3.2 frame features are malformed")
            if not bool(torch.isfinite(features).all()):
                raise ContractError("frozen V3.2 frame features are non-finite")
            cache.update(dict(zip(keys, features, strict=True)))
    if not cache:
        raise ContractError("confirmation history has no real successor frames")
    return cache


def _history_source(
    condition: str,
    row: Mapping[str, Any],
    *,
    records: Mapping[tuple[str, str, str, int], Mapping[str, Any]],
    donors: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> tuple[Mapping[str, Any] | None, str | None, str | None, bool]:
    root = str(row["root_id"])
    target = str(row["target_color"])
    probe = str(row["probe_order"])
    delay = int(row["delay"])
    if condition in ("correct", "evidence_masked"):
        return row, root, target, condition == "evidence_masked"
    if condition == "opposite":
        key = (root, _opposite_color(target), probe, delay)
        if key not in records:
            raise ContractError("opposite-target L1 history is missing")
        return records[key], root, _opposite_color(target), False
    if condition == "same_color_donor":
        key = (root, target, probe)
        if key not in donors:
            raise ContractError("same-color donor L1 history is missing")
        donor = donors[key]
        return donor, str(donor["root_id"]), target, False
    if condition == "reset":
        return None, None, None, False
    raise ContractError(f"condition does not use HistoryBeliefHead: {condition}")


def _history_probabilities(
    *,
    model: Mapping[str, Any],
    records_list: Sequence[Mapping[str, Any]],
    records: Mapping[tuple[str, str, str, int], Mapping[str, Any]],
    donors: Mapping[tuple[str, str, str], Mapping[str, Any]],
    feature_cache: Mapping[str, torch.Tensor],
    conditions: Sequence[str],
    max_history_events: int,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[tuple[str, str, str, int, str], np.ndarray], list[dict[str, Any]]]:
    """Batch all registered history interventions without exposing private metadata."""

    requests: list[dict[str, Any]] = []
    probabilities: dict[tuple[str, str, str, int, str], np.ndarray] = {}
    for row in records_list:
        root, target = str(row["root_id"]), str(row["target_color"])
        probe, delay = str(row["probe_order"]), int(row["delay"])
        target_index = int(row["target_index"])
        if target_index != TARGET_TO_INDEX.get(target):
            raise ContractError("history target index/color disagree")
        for condition in conditions:
            key = (root, target, probe, delay, condition)
            source, source_root, source_target, masked = _history_source(
                condition, row, records=records, donors=donors
            )
            frames, actions, statuses, evidence_start = _record_events(source, row)
            if not frames:
                if condition != "reset" or delay != 0:
                    raise ContractError("only reset at delay zero may have an empty history")
                probabilities[key] = np.asarray([0.5, 0.5], dtype=np.float64)
                requests.append(
                    {
                        "key": key,
                        "direct": True,
                        "source_root_id": source_root,
                        "source_target_color": source_target,
                        "target_index": target_index,
                    }
                )
                continue
            if len(frames) > max_history_events:
                raise ContractError("registered history exceeds max_history_events")
            evidence_mask = [False] * len(frames)
            if masked:
                l1_length = len(_as_mapping(source["l1"], name="L1 record")["events"])
                evidence_mask[evidence_start:l1_length] = [True] * (l1_length - evidence_start)
                if not any(evidence_mask):
                    raise ContractError("evidence_masked intervention masked no events")
            requests.append(
                {
                    "key": key,
                    "direct": False,
                    "frames": frames,
                    "actions": actions,
                    "statuses": statuses,
                    "evidence_mask": evidence_mask,
                    "source_root_id": source_root,
                    "source_target_color": source_target,
                    "target_index": target_index,
                }
            )

    learned = [request for request in requests if not request["direct"]]
    history_head = model["history_belief_head"]
    with torch.inference_mode():
        for start in range(0, len(learned), batch_size):
            batch = learned[start : start + batch_size]
            lengths = torch.tensor(
                [len(request["frames"]) for request in batch],
                dtype=torch.long,
                device=device,
            )
            maximum = int(lengths.max())
            feature_dim = next(iter(feature_cache.values())).numel()
            features = torch.zeros(
                len(batch), maximum, feature_dim, dtype=torch.float32, device=device
            )
            actions = torch.zeros(len(batch), maximum, dtype=torch.long, device=device)
            statuses = torch.zeros(len(batch), maximum, dtype=torch.long, device=device)
            evidence_mask = torch.zeros(len(batch), maximum, dtype=torch.bool, device=device)
            for index, request in enumerate(batch):
                length = int(lengths[index])
                try:
                    features[index, :length] = torch.stack(
                        [feature_cache[identity] for identity in request["frames"]]
                    ).to(device)
                except KeyError as error:
                    raise ContractError(
                        "history frame is absent from frozen feature cache"
                    ) from error
                actions[index, :length] = torch.tensor(request["actions"], device=device)
                statuses[index, :length] = torch.tensor(request["statuses"], device=device)
                evidence_mask[index, :length] = torch.tensor(
                    request["evidence_mask"], dtype=torch.bool, device=device
                )
            logits = history_head(
                features,
                actions,
                statuses,
                lengths,
                evidence_mask=evidence_mask,
            )
            batch_probabilities = logits.softmax(dim=-1).detach().cpu().numpy()
            if (
                batch_probabilities.shape != (len(batch), 2)
                or not np.isfinite(batch_probabilities).all()
            ):
                raise ContractError("HistoryBeliefHead returned invalid probabilities")
            for request, probability in zip(batch, batch_probabilities, strict=True):
                probabilities[request["key"]] = probability.astype(np.float64)

    rows: list[dict[str, Any]] = []
    for request in requests:
        key = request["key"]
        probability = probabilities[key]
        target_index = int(request["target_index"])
        predicted = int(np.argmax(probability))
        rows.append(
            {
                "seed": int(model["seed"]),
                "root_id": key[0],
                "target_color": key[1],
                "target_index": target_index,
                "probe_order": key[2],
                "delay": key[3],
                "condition": key[4],
                "belief_source_root_id": request["source_root_id"],
                "belief_source_target_color": request["source_target_color"],
                "p_green": float(probability[0]),
                "p_blue": float(probability[1]),
                "predicted_color": INDEX_TO_TARGET[predicted],
                "correct": predicted == target_index,
                "correct_class_probability": float(probability[target_index]),
                "cross_entropy": float(-math.log(max(float(probability[target_index]), 1e-12))),
            }
        )
    return probabilities, rows


def _win_only_probabilities(
    rows: Sequence[Mapping[str, Any]],
    *,
    model: Mapping[str, Any],
    base: Path,
    device: torch.device,
    batch_size: int,
) -> dict[tuple[str, str, str], np.ndarray]:
    """Apply the frozen V3.2 head to each factual L1 WIN successor once."""

    unique: dict[tuple[str, str, str], str] = {}
    for row in rows:
        key = (str(row["root_id"]), str(row["target_color"]), str(row["probe_order"]))
        win_frame = _as_mapping(row.get("l1"), name="L1 record").get("win_successor_frame_id")
        if not isinstance(win_frame, str):
            raise ContractError("L1 factual WIN successor is missing")
        if key in unique and unique[key] != win_frame:
            raise ContractError("one L1 identity maps to different WIN successors")
        unique[key] = win_frame
    result: dict[tuple[str, str, str], np.ndarray] = {}
    ordered = sorted(unique)
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            keys = ordered[start : start + batch_size]
            latent = torch.stack([_latent(unique[key], base=base, device=device) for key in keys])
            probabilities = model["v32_belief_head"](latent).softmax(dim=-1).cpu().numpy()
            if probabilities.shape != (len(keys), 2) or not np.isfinite(probabilities).all():
                raise ContractError("frozen V3.2 BeliefHead returned invalid probabilities")
            for key, probability in zip(keys, probabilities, strict=True):
                result[key] = probability.astype(np.float64)
    return result


def _formal_belief(
    condition: str,
    row: Mapping[str, Any],
    *,
    history_probabilities: Mapping[tuple[str, str, str, int, str], np.ndarray],
    win_probabilities: Mapping[tuple[str, str, str], np.ndarray],
    donors: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> tuple[np.ndarray, str | None, str | None]:
    root, target = str(row["root_id"]), str(row["target_color"])
    probe, delay = str(row["probe_order"]), int(row["delay"])
    if condition in (
        "correct",
        "opposite",
        "same_color_donor",
        "reset",
        "evidence_masked",
    ):
        key = (root, target, probe, delay, condition)
        if key not in history_probabilities:
            raise ContractError(f"missing registered belief: {key}")
        if condition == "opposite":
            return history_probabilities[key], root, _opposite_color(target)
        if condition == "same_color_donor":
            donor = donors[(root, target, probe)]
            return history_probabilities[key], str(donor["root_id"]), target
        if condition == "reset":
            return history_probabilities[key], None, None
        return history_probabilities[key], root, target
    if condition == "uniform":
        return np.asarray([0.5, 0.5], dtype=np.float64), None, None
    if condition == "win_only":
        return win_probabilities[(root, target, probe)], root, target
    if condition == "oracle":
        return np.eye(2, dtype=np.float64)[TARGET_TO_INDEX[target]], None, target
    raise ContractError(f"unknown confirmation condition: {condition}")


def _real_successors(
    *,
    layout: Any,
    state: State,
    resolution: int,
    base: Path,
    device: torch.device,
) -> torch.Tensor:
    return torch.stack(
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


def _action_scores(
    current: torch.Tensor,
    belief: torch.Tensor,
    *,
    model: Mapping[str, Any],
    layout: Any,
    state: State,
    successor_mode: str,
    base: Path,
    device: torch.device,
    resolution: int,
) -> tuple[torch.Tensor, dict[str, float | int | None]]:
    """Score all actions; real counterfactuals are diagnostic-only."""

    with torch.inference_mode():
        real = _real_successors(
            layout=layout,
            state=state,
            resolution=resolution,
            base=base,
            device=device,
        )
        real_values = dual_target_action_values(model["dual_value"], real)
        real_scores = weighted_action_scores(real_values, belief)[0]
        if successor_mode == "real":
            return real_scores, {
                "real_selected_action": int(real_scores.argmax()),
                "predicted_selected_action": None,
                "predicted_real_top1_agreement": None,
                "predicted_successor_mse": None,
            }
        if successor_mode != "predicted":
            raise ContractError(f"unknown successor mode: {successor_mode}")
        predicted = candidate_successors(
            model["predictor"],
            current,
            residual_scale=float(model["residual_scale"]),
        )
        predicted_values = dual_target_action_values(model["dual_value"], predicted)
        predicted_scores = weighted_action_scores(predicted_values, belief)[0]
        selected = int(predicted_scores.argmax())
        return predicted_scores, {
            "real_selected_action": int(real_scores.argmax()),
            "predicted_selected_action": selected,
            "predicted_real_top1_agreement": int(selected == int(real_scores.argmax())),
            "predicted_successor_mse": float((predicted - real).square().mean()),
        }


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
    query_frame_id: str,
    base: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Run the frozen controller from the common L2 initial query."""

    if belief.shape != (2,) or not np.isfinite(belief).all():
        raise ContractError("episode belief must contain two finite probabilities")
    if (belief < 0).any() or not math.isclose(float(belief.sum()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ContractError("episode belief must be a probability distribution")
    if oracle_steps <= 0 or action_cap < oracle_steps:
        raise ContractError("episode action budget is invalid")
    game = SwitchDoorLevel(layout, target_color, resolution=resolution)
    observation = game.reset()
    if hashlib.sha256(observation.png).hexdigest() != query_frame_id:
        raise ContractError("episode did not begin from the registered common L2 query")
    first_target: str | None = None
    wrong_visits = invalid = 0
    opened = False
    actions: list[str] = []
    agreements: list[int] = []
    successor_mse: list[float] = []
    belief_tensor = torch.as_tensor(belief, dtype=torch.float32, device=device).unsqueeze(0)
    for _step_index in range(action_cap):
        current_identity = hashlib.sha256(observation.png).hexdigest()
        scores, diagnostic = _action_scores(
            _latent(current_identity, base=base, device=device).unsqueeze(0),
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
            raise ContractError("controller must emit five finite action scores")
        agreement = diagnostic["predicted_real_top1_agreement"]
        mse = diagnostic["predicted_successor_mse"]
        if agreement is not None:
            agreements.append(int(agreement))
        if mse is not None:
            successor_mse.append(float(mse))
        action = Action(int(scores.argmax()))
        before = game.state
        observation = game.act(action)
        after = game.state
        actions.append(action.name)
        invalid += int(physical_state_key(after) == physical_state_key(before))
        opened |= after.door_open
        entered: str | None = None
        for color in ("green", "blue"):
            goal = goal_position(layout, color)
            if after.agent == goal and before.agent != goal:
                entered = color
                break
        if entered is not None:
            first_target = entered if first_target is None else first_target
            wrong_visits += int(entered != target_color)
        if observation.status == "WIN":
            count = len(actions)
            return {
                "success": True,
                "efficiency": float((oracle_steps / count) ** 2),
                "actual_steps": count,
                "action_cap": action_cap,
                "oracle_steps": oracle_steps,
                "first_target": first_target,
                "first_target_correct": first_target == target_color,
                "wrong_goal_visits": wrong_visits,
                "invalid_actions": invalid,
                "failure_phase": "success",
                "actions": actions,
                "predicted_real_top1_agreement": (
                    float(np.mean(agreements)) if agreements else None
                ),
                "predicted_successor_mse": (
                    float(np.mean(successor_mse)) if successor_mse else None
                ),
            }
    phase = (
        "before_open" if not opened else "wrong_goal" if wrong_visits else "after_open_navigation"
    )
    return {
        "success": False,
        "efficiency": 0.0,
        "actual_steps": action_cap,
        "action_cap": action_cap,
        "oracle_steps": oracle_steps,
        "first_target": first_target,
        "first_target_correct": first_target == target_color,
        "wrong_goal_visits": wrong_visits,
        "invalid_actions": invalid,
        "failure_phase": phase,
        "actions": actions,
        "predicted_real_top1_agreement": (float(np.mean(agreements)) if agreements else None),
        "predicted_successor_mse": (float(np.mean(successor_mse)) if successor_mse else None),
    }


def _root_bootstrap(
    values: Mapping[str, float],
    *,
    seed: int,
    resamples: int,
    threshold: float,
) -> dict[str, Any]:
    roots = sorted(values)
    array = np.asarray([values[root] for root in roots], dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ContractError("root bootstrap received no finite effects")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    samples = array[indices].mean(axis=1)
    ci = [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
    return {
        "base_game_roots": len(roots),
        "root_effects": {root: float(values[root]) for root in roots},
        "mean": float(array.mean()),
        "ci95": ci,
        "threshold": threshold,
        "passed": bool(ci[0] > threshold),
        "decision": (
            "positive" if ci[0] > threshold else "negative" if ci[1] < threshold else "inconclusive"
        ),
    }


def _donor_dyad_bootstrap(
    root_effects: Mapping[str, float],
    *,
    seed: int,
    resamples: int,
    threshold: float,
) -> dict[str, Any]:
    """Bootstrap non-overlapping donor dyads, not dependent donor edges."""

    roots = sorted(root_effects)
    if len(roots) < 2 or len(roots) % 2:
        raise ContractError("donor bootstrap needs an even root count")
    dyad_effects = {
        f"{left}|{right}": float(np.mean((root_effects[left], root_effects[right])))
        for left, right in (roots[index : index + 2] for index in range(0, len(roots), 2))
    }
    result = _root_bootstrap(
        dyad_effects,
        seed=seed,
        resamples=resamples,
        threshold=threshold,
    )
    result["bootstrap_unit"] = "donor_dyad"
    result["base_game_roots"] = len(roots)
    result["donor_dyads"] = len(dyad_effects)
    result["dyad_effects"] = result.pop("root_effects")
    return result


def _summarize_closed_loop(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cells: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[(str(row["condition"]), str(row["successor_mode"]))].append(row)
    result: dict[str, Any] = {}
    for (condition, mode), selected in sorted(cells.items()):
        phases = Counter(str(row["failure_phase"]) for row in selected)
        agreement = [
            float(row["predicted_real_top1_agreement"])
            for row in selected
            if row["predicted_real_top1_agreement"] is not None
        ]
        mse = [
            float(row["predicted_successor_mse"])
            for row in selected
            if row["predicted_successor_mse"] is not None
        ]
        result[f"{condition}/{mode}"] = {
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
            "predicted_real_top1_agreement": (float(np.mean(agreement)) if agreement else None),
            "predicted_successor_mse": float(np.mean(mse)) if mse else None,
            "failure_phase_counts": dict(sorted(phases.items())),
        }
    return result


def _belief_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("belief delay diagnostics are empty")
    cells: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    indexed: dict[tuple[int, str, str, str, int, str], Mapping[str, Any]] = {}
    for row in rows:
        key = (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
            int(row["delay"]),
            str(row["condition"]),
        )
        if key in indexed:
            raise ContractError("duplicate belief delay diagnostic row")
        indexed[key] = row
        cells[(key[-1], key[-2])].append(row)

    by_cell: dict[str, Any] = {}
    for (condition, delay), selected in sorted(cells.items()):
        confusion = [[0, 0], [0, 0]]
        for row in selected:
            actual = int(row["target_index"])
            predicted = int(str(row["predicted_color"]) == "blue")
            confusion[actual][predicted] += 1
        by_cell[f"{condition}/delay_{delay}"] = {
            "rows": len(selected),
            "balanced_classification_accuracy": float(
                np.mean([row["correct"] for row in selected])
            ),
            "mean_cross_entropy": float(np.mean([row["cross_entropy"] for row in selected])),
            "mean_correct_class_probability": float(
                np.mean([row["correct_class_probability"] for row in selected])
            ),
            "confusion_matrix_actual_by_predicted": confusion,
        }

    correct_opposite_shift: dict[int, list[float]] = defaultdict(list)
    donor_agreement: dict[int, list[float]] = defaultdict(list)
    base_keys = {key[:-1] for key in indexed}
    for base_key in base_keys:
        seed, root, target, probe, delay = base_key
        correct = indexed.get((*base_key, "correct"))
        opposite = indexed.get((*base_key, "opposite"))
        donor = indexed.get((*base_key, "same_color_donor"))
        if correct is None or opposite is None or donor is None:
            raise ContractError("belief causal diagnostic pair is incomplete")
        target_index = TARGET_TO_INDEX[target]
        correct_probability = (
            float(correct["p_green"]),
            float(correct["p_blue"]),
        )
        opposite_probability = (
            float(opposite["p_green"]),
            float(opposite["p_blue"]),
        )
        donor_probability = (float(donor["p_green"]), float(donor["p_blue"]))
        correct_opposite_shift[delay].append(
            correct_probability[target_index] - opposite_probability[target_index]
        )
        donor_agreement[delay].append(
            1.0
            - 0.5
            * sum(
                abs(first - second)
                for first, second in zip(correct_probability, donor_probability, strict=True)
            )
        )
        _ = seed, root, probe
    return {
        "by_condition_delay": by_cell,
        "correct_opposite_probability_shift_by_delay": {
            str(delay): {
                "pairs": len(values),
                "mean_query_target_probability_shift": float(np.mean(values)),
            }
            for delay, values in sorted(correct_opposite_shift.items())
        },
        "same_color_donor_probability_agreement_by_delay": {
            str(delay): {
                "pairs": len(values),
                "mean_probability_agreement": float(np.mean(values)),
            }
            for delay, values in sorted(donor_agreement.items())
        },
    }


def score_rows(
    rows: list[dict[str, Any]],
    *,
    belief_rows: list[dict[str, Any]],
    config: Mapping[str, Any],
    expected_root_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate the preregistered grid, then score only root-paired effects."""

    evaluation = config["evaluation"]
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    targets = ("green", "blue")
    probes = tuple(config["data"]["probe_orders"])
    delays = tuple(int(delay) for delay in config["data"]["history_delays"]["confirmation"])
    formal_delay = int(evaluation["formal_delay_events"])
    conditions = tuple(evaluation["conditions"])
    real_conditions = tuple(evaluation["real_successor_conditions"])
    curve_conditions = tuple(evaluation["belief_delay_curve_conditions"])
    roots = sorted({str(row["root_id"]) for row in rows})
    if len(roots) != int(config["data"]["root_counts"]["confirmation"]):
        raise ContractError("confirmation root denominator changed")
    if expected_root_ids is not None and set(roots) != {str(root) for root in expected_root_ids}:
        raise ContractError("confirmation roots differ from the registered layout bank")

    expected_cells = {
        (seed, root, target, probe, formal_delay, condition, "predicted")
        for seed in seeds
        for root in roots
        for target in targets
        for probe in probes
        for condition in conditions
    } | {
        (seed, root, target, probe, formal_delay, condition, "real")
        for seed in seeds
        for root in roots
        for target in targets
        for probe in probes
        for condition in real_conditions
    }
    observed_cells = [
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
            int(row["delay"]),
            str(row["condition"]),
            str(row["successor_mode"]),
        )
        for row in rows
    ]
    if set(observed_cells) != expected_cells or len(observed_cells) != len(expected_cells):
        raise ContractError("closed-loop confirmation grid is incomplete or duplicated")
    expected_belief_cells = {
        (seed, root, target, probe, delay, condition)
        for seed in seeds
        for root in roots
        for target in targets
        for probe in probes
        for delay in delays
        for condition in curve_conditions
    }
    observed_belief_cells = [
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
            int(row["delay"]),
            str(row["condition"]),
        )
        for row in belief_rows
    ]
    if set(observed_belief_cells) != expected_belief_cells or len(observed_belief_cells) != len(
        expected_belief_cells
    ):
        raise ContractError("belief delay diagnostic grid is incomplete or duplicated")

    by_identity = {
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
            str(row["condition"]),
            str(row["successor_mode"]),
        ): row
        for row in rows
    }

    def root_difference(first: str, second: str) -> dict[str, float]:
        result: dict[str, float] = {}
        for root in roots:
            differences = []
            for seed in seeds:
                for target in targets:
                    for probe in probes:
                        first_row = by_identity[(seed, root, target, probe, first, "predicted")]
                        second_row = by_identity[(seed, root, target, probe, second, "predicted")]
                        differences.append(
                            float(first_row["efficiency"]) - float(second_row["efficiency"])
                        )
            if len(differences) != len(seeds) * len(targets) * len(probes):
                raise ContractError("root effect lost a registered within-root repeat")
            result[root] = float(np.mean(differences))
        return result

    flip_by_root: dict[str, float] = {}
    for root in roots:
        indicators = []
        for seed in seeds:
            for target in targets:
                for probe in probes:
                    correct = by_identity[(seed, root, target, probe, "correct", "predicted")]
                    opposite = by_identity[(seed, root, target, probe, "opposite", "predicted")]
                    indicators.append(
                        float(
                            correct["first_target"] == target
                            and opposite["first_target"] == _opposite_color(target)
                        )
                    )
        flip_by_root[root] = float(np.mean(indicators))

    bootstrap_seed = int(evaluation["bootstrap_seed"])
    resamples = int(evaluation["bootstrap_resamples"])
    main = _root_bootstrap(
        root_difference("correct", "uniform"),
        seed=bootstrap_seed,
        resamples=resamples,
        threshold=0.0,
    )
    mechanism = _root_bootstrap(
        flip_by_root,
        seed=bootstrap_seed + 1,
        resamples=resamples,
        threshold=0.5,
    )
    donor = _donor_dyad_bootstrap(
        root_difference("same_color_donor", "uniform"),
        seed=bootstrap_seed + 2,
        resamples=resamples,
        threshold=0.0,
    )
    evidence_content = _root_bootstrap(
        root_difference("correct", "evidence_masked"),
        seed=bootstrap_seed + 3,
        resamples=resamples,
        threshold=0.0,
    )
    qualified = bool(
        main["passed"] and mechanism["passed"] and donor["passed"] and evidence_content["passed"]
    )
    return {
        "fixed_denominator": {
            "base_game_roots": len(roots),
            "training_seeds": len(seeds),
            "target_twins_per_root": len(targets),
            "probe_orders_per_twin": len(probes),
            "closed_loop_rows": len(rows),
            "belief_delay_rows": len(belief_rows),
            "formal_delay_events": formal_delay,
            "all_registered_episodes_retained": True,
        },
        "closed_loop_by_condition_mode": _summarize_closed_loop(rows),
        "belief_delay_diagnostics": _belief_summary(belief_rows),
        "correct_minus_uniform_efficiency": main,
        "opposite_directional_flip": mechanism,
        "same_color_donor_minus_uniform_efficiency": donor,
        "correct_minus_evidence_masked_efficiency": evidence_content,
        "qualification": {
            "efficiency_passed": bool(main["passed"]),
            "mechanism_passed": bool(mechanism["passed"]),
            "cross_layout_passed": bool(donor["passed"]),
            "evidence_content_passed": bool(evidence_content["passed"]),
            "requires_all": True,
            "qualified_for_v4": qualified,
        },
    }


def evaluate(
    *,
    checkpoint_dir: str | Path,
    v32_checkpoint_dir: str | Path,
    device: str,
    output_path: str | Path,
    base: Path | None = None,
    feature_batch_size: int = 256,
    history_batch_size: int = 256,
) -> dict[str, Any]:
    """Run the fresh, fixed-grid V3.3 confirmation exactly once."""

    root = experiment_root() if base is None else Path(base)
    output = Path(output_path)
    if output.exists():
        raise ContractError("confirmation output already exists")
    if feature_batch_size <= 0 or history_batch_size <= 0:
        raise ContractError("evaluation batch sizes must be positive")
    config = load_config(root / "config" / "experiment.json")
    if tuple(config["evaluation"]["conditions"]) != CONDITION_IDS:
        raise ContractError("confirmation condition grid differs")
    if tuple(config["evaluation"]["successor_modes"]) != SUCCESSOR_MODES:
        raise ContractError("confirmation successor modes differ")
    verify_data(base=root, splits=("train", "selection", "confirmation"))

    train_receipt = require_latent_receipt(("train", "selection"), base=root)
    confirmation_receipt = require_latent_receipt(("confirmation",), base=root)
    train_encoder_identity = encoder_identity_from_receipt(train_receipt)
    confirmation_encoder_identity = encoder_identity_from_receipt(confirmation_receipt)
    if encoder_feature_identity(train_encoder_identity) != encoder_feature_identity(
        confirmation_encoder_identity
    ):
        raise ContractError("confirmation encoder feature contract differs from training")
    checkpoint_grid = checkpoint_grid_sha256(checkpoint_dir, config)
    external_grid = external_v32_grid(v32_checkpoint_dir, config)
    external_grid_identity = external_v32_grid_identity(external_grid)
    if confirmation_receipt.get("checkpoint_grid_sha256") != checkpoint_grid:
        raise ContractError("confirmation cache/V3.3 checkpoint binding differs")
    if confirmation_receipt.get("external_v32_grid_sha256") != external_grid_identity:
        raise ContractError("confirmation cache/external V3.2 grid binding differs")
    if confirmation_receipt.get("scientific_config_sha256") != scientific_config_sha256(config):
        raise ContractError("confirmation cache scientific config differs")
    expected_encoder_features = encoder_feature_identity(train_encoder_identity)
    if any(
        external["encoder_feature_identity"] != expected_encoder_features
        for external in external_grid.values()
    ):
        raise ContractError("external V3.2 encoder differs from V3.3 latents")

    base_roots_list = load_base_roots("confirmation", base=root)
    base_roots = {str(row["root_id"]): row for row in base_roots_list}
    if len(base_roots) != len(base_roots_list):
        raise ContractError("duplicate confirmation base root")
    records_list = load_private_history_records("confirmation", base=root)
    records = history_records_by_identity("confirmation", base=root)
    donors = same_color_donor_map("confirmation", base=root)
    formal_delay = int(config["evaluation"]["formal_delay_events"])
    formal_records = [row for row in records_list if int(row["delay"]) == formal_delay]
    expected_formal = len(base_roots) * 2 * len(config["data"]["probe_orders"])
    if len(formal_records) != expected_formal:
        raise ContractError("formal confirmation history grid is incomplete")
    resolution = int(config["task"]["render_resolution"])
    torch_device = torch.device(device)
    curve_conditions = tuple(config["evaluation"]["belief_delay_curve_conditions"])
    real_conditions = set(config["evaluation"]["real_successor_conditions"])
    action_factor = float(config["evaluation"]["action_cap_oracle_factor"])
    max_history = int(config["data"]["max_history_events"])

    raw_rows: list[dict[str, Any]] = []
    belief_rows: list[dict[str, Any]] = []
    parameter_hashes: dict[str, Any] = {}
    feature_reports: dict[str, Any] = {}
    for raw_seed in config["training"]["seeds"]:
        seed = int(raw_seed)
        model = _load_checkpoint(
            Path(checkpoint_dir) / f"seed_{seed}.pt",
            config=config,
            device=torch_device,
            encoder_identity=train_encoder_identity,
            external=external_grid[seed],
        )
        before = _model_hash(model["modules"])
        feature_cache = _precompute_frame_features(
            records_list,
            model=model,
            base=root,
            device=torch_device,
            batch_size=feature_batch_size,
        )
        history_probabilities, current_belief_rows = _history_probabilities(
            model=model,
            records_list=records_list,
            records=records,
            donors=donors,
            feature_cache=feature_cache,
            conditions=curve_conditions,
            max_history_events=max_history,
            device=torch_device,
            batch_size=history_batch_size,
        )
        belief_rows.extend(current_belief_rows)
        win_probabilities = _win_only_probabilities(
            records_list,
            model=model,
            base=root,
            device=torch_device,
            batch_size=feature_batch_size,
        )
        feature_reports[str(seed)] = {
            "unique_real_successor_frames": len(feature_cache),
            "feature_dim": int(next(iter(feature_cache.values())).numel()),
            "feature_batch_size": feature_batch_size,
            "history_batch_size": history_batch_size,
            "source": "frozen_seed_matched_v3_2_belief_head_encode_frame",
        }

        for record in formal_records:
            root_id = str(record["root_id"])
            target_color = str(record["target_color"])
            probe_order = str(record["probe_order"])
            root_row = base_roots.get(root_id)
            if root_row is None:
                raise ContractError("formal history references an unknown base root")
            levels = root_row.get("levels")
            if not isinstance(levels, list) or len(levels) != 2:
                raise ContractError("V3.3 base root must contain exactly L1 and L2")
            l2_level = _as_mapping(levels[1], name="base root L2")
            l2_record = _as_mapping(record.get("l2"), name="history L2")
            if l2_record.get("layout_id") != l2_level.get("layout_id"):
                raise ContractError("history/query L2 layout identity differs")
            layout = layout_from_dict(dict(_as_mapping(l2_level["layout"], name="L2 layout")))
            query_state = state_from_dict(
                _as_mapping(l2_record.get("query_state"), name="L2 query state")
            )
            if query_state != initial_state(layout):
                raise ContractError("registered L2 prefix did not return to the initial query")
            query_frame_id = str(l2_record.get("query_frame_id"))
            expected_query_frame, _png = frame_id(layout, query_state, resolution=resolution)
            if query_frame_id != expected_query_frame:
                raise ContractError("registered L2 query RGB differs from its physical state")
            oracle_steps = len(shortest_plan(layout, target_color, query_state))
            if int(l2_record.get("oracle_steps_private", -1)) != oracle_steps:
                raise ContractError("registered private L2 oracle distance differs")
            action_cap = max(oracle_steps, math.ceil(oracle_steps * action_factor))

            for condition in config["evaluation"]["conditions"]:
                belief, source_root, source_target = _formal_belief(
                    condition,
                    record,
                    history_probabilities=history_probabilities,
                    win_probabilities=win_probabilities,
                    donors=donors,
                )
                modes = ("predicted", "real") if condition in real_conditions else ("predicted",)
                for successor_mode in modes:
                    raw_rows.append(
                        {
                            "seed": seed,
                            "root_id": root_id,
                            "target_color": target_color,
                            "probe_order": probe_order,
                            "delay": formal_delay,
                            "level": 2,
                            "query_frame_id": query_frame_id,
                            "condition": str(condition),
                            "successor_mode": successor_mode,
                            "belief_source_root_id": source_root,
                            "belief_source_target_color": source_target,
                            "belief": [float(belief[0]), float(belief[1])],
                            "registered_prefix_steps_excluded": int(record["delay"]),
                            **run_episode(
                                layout=layout,
                                target_color=target_color,
                                belief=belief,
                                model=model,
                                successor_mode=successor_mode,
                                oracle_steps=oracle_steps,
                                action_cap=action_cap,
                                resolution=resolution,
                                query_frame_id=query_frame_id,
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
            "equal": before == after,
            "test_time_parameter_updates": False,
            "query_events_update_belief": False,
            "predicted_events_update_belief": False,
        }

    summary = score_rows(
        raw_rows,
        belief_rows=belief_rows,
        config=config,
        expected_root_ids=tuple(base_roots),
    )
    report = {
        "protocol_id": config["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(config),
        "encoder_feature_identity": expected_encoder_features,
        "train_latent_receipt_identity": {
            key: train_receipt[key] for key in ("frame_set_sha256", "latent_set_sha256")
        },
        "confirmation_latent_receipt_identity": {
            key: confirmation_receipt[key] for key in ("frame_set_sha256", "latent_set_sha256")
        },
        "checkpoint_grid_sha256": checkpoint_grid,
        "external_v32_grid_sha256": external_grid_identity,
        "external_v32_bindings": {
            str(seed): {
                "file_sha256": external["file_sha256"],
                "predictor_sha256": external["predictor_sha256"],
                "belief_head_sha256": external["belief_head_sha256"],
                "dual_value_sha256": external["dual_value_sha256"],
                "residual_scale": external["residual_scale"],
            }
            for seed, external in sorted(external_grid.items())
        },
        "frozen_feature_reports": feature_reports,
        "parameter_hashes": parameter_hashes,
        "test_time_learning": False,
        "raw_rows": raw_rows,
        "belief_delay_rows": belief_rows,
        "summary": summary,
    }
    write_json(output, report)
    return report
