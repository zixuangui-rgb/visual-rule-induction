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
    external_v321_grid,
    external_v321_grid_identity,
    load_latent,
    require_latent_receipt,
    scientific_config_sha256,
    state_dict_sha256,
    v322_qualification_identity,
)
from .env import (
    ACTIONS,
    Action,
    State,
    SwitchDoorLevel,
    TargetColor,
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
    CycleAwareController,
    DualTargetValue,
    HistoryBeliefHead,
    T7BeliefReader,
    architecture_identity,
    candidate_successors,
    dual_target_action_values,
    weighted_action_scores,
)

V33_CHECKPOINT_SCHEMA = "switchdoor-action-jepa-v3-3-v2"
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
    external_v32: Mapping[str, Any],
    external_v321: Mapping[str, Any],
    external_v322: Mapping[str, Any],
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
        "checkpoint_schema": config["training"]["history_checkpoint_schema"],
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
    source_reader = _as_mapping(
        value.get("external_v321_reader_identity"),
        name="external_v321_reader_identity",
    )
    expected_source = external_v32_grid_identity({seed: external_v32})[str(seed)]
    if dict(source) != expected_source:
        raise ContractError("V3.3 checkpoint is bound to another V3.2 controller")
    reader_identity_keys = (
        "file_sha256",
        "state_sha256",
        "external_v32_identity",
        "source_model_config",
        "residual_scale",
        "parameter_count",
    )
    checkpoint_reader_identity = {key: item for key, item in source_reader.items() if key != "path"}
    expected_reader_identity = {key: external_v321[key] for key in reader_identity_keys}
    if checkpoint_reader_identity != expected_reader_identity:
        raise ContractError("V3.3 checkpoint is bound to another V3.2.1 T7 reader")
    if value.get("external_v322_qualification_identity") != dict(external_v322):
        raise ContractError("V3.3 checkpoint lacks the qualified V3.2.2 source identity")
    if value.get("controller_identity", {}).get("controller_id") != "cycle_aware":
        raise ContractError("V3.3 checkpoint controller identity differs")

    raw_states = {
        "predictor": value.get("predictor"),
        "t7_reader": value.get("t7_reader"),
        "dual_value": value.get("dual_value"),
        "history_belief_head": value.get("history_belief_head"),
    }
    if any(not isinstance(state, Mapping) or not state for state in raw_states.values()):
        raise ContractError("V3.3 checkpoint lacks a required module state")
    actual_frozen_hashes = {
        name: state_dict_sha256(raw_states[name])
        for name in ("predictor", "t7_reader", "dual_value")
    }
    expected_frozen_hashes = {
        "predictor": expected_source["state_sha256"]["predictor"],
        "t7_reader": external_v321["state_sha256"],
        "dual_value": expected_source["state_sha256"]["dual_value"],
    }
    if actual_frozen_hashes != expected_frozen_hashes:
        raise ContractError("a frozen upstream state changed inside the V3.3 checkpoint")

    source_model_config = _as_mapping(external_v32["model_config"], name="V3.2 model config")
    predictor = ActionPredictor(source_model_config).to(device)
    t7_reader = T7BeliefReader(source_model_config).to(device)
    dual_value = DualTargetValue(source_model_config).to(device)
    history_belief_head = HistoryBeliefHead(
        config["history_model"],
        successor_feature_dim=2,
    ).to(device)
    modules = (predictor, t7_reader, dual_value, history_belief_head)
    for name, module in zip(raw_states, modules, strict=True):
        module.load_state_dict(raw_states[name], strict=True)
        module.eval().requires_grad_(False)
    if any(parameter.requires_grad for module in modules for parameter in module.parameters()):
        raise ContractError("an evaluation parameter remained trainable")
    identity = architecture_identity(
        config["history_model"],
        history_belief_head=history_belief_head,
        t7_reader=t7_reader,
        dual_value=dual_value,
        predictor=predictor,
    )
    if value.get("model_identity") != identity:
        raise ContractError("V3.3 checkpoint architecture identity differs")
    scale = float(value.get("residual_scale", float("nan")))
    if not math.isfinite(scale) or not math.isclose(
        scale, float(external_v32["residual_scale"]), rel_tol=0.0, abs_tol=1e-12
    ):
        raise ContractError("V3.3 checkpoint residual scale differs")
    return {
        "seed": seed,
        "predictor": predictor,
        "t7_reader": t7_reader,
        "dual_value": dual_value,
        "history_belief_head": history_belief_head,
        "residual_scale": scale,
        "modules": modules,
        "external_v32_identity": dict(source),
        "external_v321_reader_identity": dict(source_reader),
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


def _precompute_reader_logits(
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
    reader = model["t7_reader"]
    with torch.inference_mode():
        for start in range(0, len(ordered), batch_size):
            keys = ordered[start : start + batch_size]
            latents = torch.stack([_latent(key, base=base, device=device) for key in keys])
            logits = reader(latents).detach().cpu().float()
            if tuple(logits.shape) != (len(keys), 2):
                raise ContractError("frozen T7 reader logits must have shape [B,2]")
            if not bool(torch.isfinite(logits).all()):
                raise ContractError("frozen T7 reader logits are non-finite")
            cache.update(dict(zip(keys, logits, strict=True)))
    if not cache:
        raise ContractError("confirmation history has no real successor frames")
    return cache


def _history_source(
    condition: str,
    row: Mapping[str, Any],
    *,
    records: Mapping[tuple[str, str, str, int], Mapping[str, Any]],
    donors: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> tuple[Mapping[str, Any] | None, str | None, str | None, str | None]:
    root = str(row["root_id"])
    target = str(row["target_color"])
    probe = str(row["probe_order"])
    delay = int(row["delay"])
    if condition in ("correct", "evidence_masked", "win_gated"):
        mask_mode = condition if condition != "correct" else None
        return row, root, target, mask_mode
    if condition == "opposite":
        key = (root, _opposite_color(target), probe, delay)
        if key not in records:
            raise ContractError("opposite-target L1 history is missing")
        return records[key], root, _opposite_color(target), None
    if condition == "same_color_donor":
        key = (root, target, probe)
        if key not in donors:
            raise ContractError("same-color donor L1 history is missing")
        donor = donors[key]
        return donor, str(donor["root_id"]), target, None
    if condition == "reset":
        return None, None, None, None
    raise ContractError(f"condition does not use HistoryBeliefHead: {condition}")


def _intervention_mask(
    statuses: Sequence[int],
    *,
    mask_mode: str | None,
    evidence_start: int,
    l1_length: int,
) -> list[bool]:
    result = [False] * len(statuses)
    if mask_mode is None:
        return result
    if mask_mode == "evidence_masked":
        if not 0 <= evidence_start < l1_length <= len(statuses):
            raise ContractError("evidence_masked suffix bounds are invalid")
        result[evidence_start:l1_length] = [True] * (l1_length - evidence_start)
    elif mask_mode == "win_gated":
        result = [status != STATUS_TO_INDEX["WIN"] for status in statuses]
        if sum(not masked for masked in result) != 1:
            raise ContractError("win_gated history must retain exactly one factual WIN logit")
    else:
        raise ContractError(f"unknown visual-logit intervention: {mask_mode}")
    return result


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
            source, source_root, source_target, mask_mode = _history_source(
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
            l1_length = (
                len(_as_mapping(source["l1"], name="L1 record")["events"])
                if source is not None
                else 0
            )
            evidence_mask = _intervention_mask(
                statuses,
                mask_mode=mask_mode,
                evidence_start=evidence_start,
                l1_length=l1_length,
            )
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
            reader_logits = torch.zeros(len(batch), maximum, 2, dtype=torch.float32, device=device)
            actions = torch.zeros(len(batch), maximum, dtype=torch.long, device=device)
            statuses = torch.zeros(len(batch), maximum, dtype=torch.long, device=device)
            evidence_mask = torch.zeros(len(batch), maximum, dtype=torch.bool, device=device)
            for index, request in enumerate(batch):
                length = int(lengths[index])
                try:
                    reader_logits[index, :length] = torch.stack(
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
                reader_logits,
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
    """Apply the frozen qualified T7 reader to each factual L1 WIN successor."""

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
            probabilities = model["t7_reader"](latent).softmax(dim=-1).cpu().numpy()
            if probabilities.shape != (len(keys), 2) or not np.isfinite(probabilities).all():
                raise ContractError("frozen T7 reader returned invalid probabilities")
            for key, probability in zip(keys, probabilities, strict=True):
                result[key] = probability.astype(np.float64)
    return result


def _fresh_reader_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    model: Mapping[str, Any],
    reader_logit_cache: Mapping[str, torch.Tensor],
) -> list[dict[str, Any]]:
    """Score every fresh factual WIN frame without selecting or training the reader."""

    unique: dict[tuple[str, str, str], str] = {}
    for row in rows:
        key = (str(row["root_id"]), str(row["target_color"]), str(row["probe_order"]))
        win_frame = _as_mapping(row.get("l1"), name="L1 record").get("win_successor_frame_id")
        if not isinstance(win_frame, str):
            raise ContractError("fresh T7 control lacks a factual WIN successor")
        if key in unique and unique[key] != win_frame:
            raise ContractError("one fresh reader cell maps to different WIN frames")
        unique[key] = win_frame
    result: list[dict[str, Any]] = []
    for (root, target, probe), identity in sorted(unique.items()):
        try:
            logits = reader_logit_cache[identity].detach().cpu().float()
        except KeyError as error:
            raise ContractError("fresh WIN frame is absent from the T7 cache") from error
        if tuple(logits.shape) != (2,) or not bool(torch.isfinite(logits).all()):
            raise ContractError("fresh WIN T7 logits are invalid")
        probability = logits.softmax(dim=-1)
        target_index = TARGET_TO_INDEX[target]
        result.append(
            {
                "seed": int(model["seed"]),
                "root_id": root,
                "target_color": target,
                "target_index": target_index,
                "probe_order": probe,
                "frame_id": identity,
                "logit_green": float(logits[0]),
                "logit_blue": float(logits[1]),
                "p_green": float(probability[0]),
                "p_blue": float(probability[1]),
                "prediction": int(logits.argmax()),
                "correct": bool(int(logits.argmax()) == target_index),
                "cross_entropy": float(-torch.log(probability[target_index].clamp_min(1e-12))),
            }
        )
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
        "win_gated",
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
    if condition == "oracle_opposite":
        opposite = _opposite_color(target)
        return np.eye(2, dtype=np.float64)[TARGET_TO_INDEX[opposite]], None, opposite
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
    score_cache: dict[tuple[str, str, tuple[float, float]], tuple[float, ...]] | None = None,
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
    controller = CycleAwareController()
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
        if score_cache is not None:
            belief_key = tuple(float(value) for value in np.asarray(belief, dtype=np.float32))
            score_key = (successor_mode, current_identity, belief_key)
            score_values = tuple(float(value) for value in scores.detach().cpu().float())
            previous = score_cache.setdefault(score_key, score_values)
            if not np.allclose(previous, score_values, rtol=0.0, atol=1e-7):
                raise ContractError("frozen action scores changed for one decision input")
        agreement = diagnostic["predicted_real_top1_agreement"]
        mse = diagnostic["predicted_successor_mse"]
        if agreement is not None:
            agreements.append(int(agreement))
        if mse is not None:
            successor_mse.append(float(mse))
        action_index = controller.select(current_identity, scores)
        action = Action(action_index)
        before = game.state
        observation = game.act(action)
        controller.record_executed(current_identity, action_index)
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


def _softmax_pair(logits: Sequence[float]) -> np.ndarray:
    value = np.asarray(logits, dtype=np.float64)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ContractError("two-logit evidence must be finite")
    shifted = value - float(value.max())
    exponent = np.exp(shifted)
    return exponent / float(exponent.sum())


def _validate_classification_row(row: Mapping[str, Any]) -> None:
    target = str(row.get("target_color"))
    target_index = TARGET_TO_INDEX.get(target, -1)
    logits = (
        float(row.get("logit_green", float("nan"))),
        float(row.get("logit_blue", float("nan"))),
    )
    probability = _softmax_pair(logits)
    prediction = int(np.argmax(logits))
    frame = row.get("frame_id")
    if (
        target_index not in (0, 1)
        or int(row.get("target_index", -1)) != target_index
        or not isinstance(frame, str)
        or len(frame) != 64
        or any(character not in "0123456789abcdef" for character in frame)
        or int(row.get("prediction", -1)) != prediction
        or row.get("correct") is not (prediction == target_index)
        or not math.isclose(
            float(row.get("p_green", float("nan"))),
            float(probability[0]),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
        or not math.isclose(
            float(row.get("p_blue", float("nan"))),
            float(probability[1]),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
        or not math.isclose(
            float(row.get("cross_entropy", float("nan"))),
            -math.log(max(float(probability[target_index]), 1e-12)),
            rel_tol=1e-5,
            abs_tol=1e-6,
        )
    ):
        raise ContractError("fresh T7 WIN classification row is internally inconsistent")


def _validate_belief_row(row: Mapping[str, Any]) -> None:
    target = str(row.get("target_color"))
    target_index = TARGET_TO_INDEX.get(target, -1)
    probability = np.asarray(
        [
            float(row.get("p_green", float("nan"))),
            float(row.get("p_blue", float("nan"))),
        ],
        dtype=np.float64,
    )
    predicted = int(np.argmax(probability)) if np.isfinite(probability).all() else -1
    if (
        target_index not in (0, 1)
        or int(row.get("target_index", -1)) != target_index
        or not np.isfinite(probability).all()
        or (probability < 0).any()
        or not math.isclose(float(probability.sum()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
        or row.get("predicted_color") != INDEX_TO_TARGET[predicted]
        or row.get("correct") is not (predicted == target_index)
        or not math.isclose(
            float(row.get("correct_class_probability", float("nan"))),
            float(probability[target_index]),
            rel_tol=0.0,
            abs_tol=1e-8,
        )
        or not math.isclose(
            float(row.get("cross_entropy", float("nan"))),
            -math.log(max(float(probability[target_index]), 1e-12)),
            rel_tol=1e-6,
            abs_tol=1e-8,
        )
    ):
        raise ContractError("history belief row is internally inconsistent")


def _donor_root(root: str, roots: Sequence[str]) -> str:
    ordered = sorted(roots)
    try:
        index = ordered.index(root)
    except ValueError as error:
        raise ContractError("donor query root is unregistered") from error
    if len(ordered) % 2:
        raise ContractError("donor mapping needs an even root count")
    return ordered[index + 1] if index % 2 == 0 else ordered[index - 1]


def _expected_formal_belief_and_source(
    row: Mapping[str, Any],
    *,
    history_probabilities: Mapping[tuple[str, str, str, int, str], np.ndarray],
    win_probabilities: Mapping[tuple[str, str, str], np.ndarray],
    roots: Sequence[str],
) -> tuple[np.ndarray, str | None, str | None]:
    root = str(row["root_id"])
    target = str(row["target_color"])
    probe = str(row["probe_order"])
    delay = int(row["delay"])
    condition = str(row["condition"])
    if condition in (
        "correct",
        "opposite",
        "same_color_donor",
        "reset",
        "evidence_masked",
        "win_gated",
    ):
        key = (root, target, probe, delay, condition)
        if key not in history_probabilities:
            raise ContractError("formal episode lacks its frozen history probability")
        if condition == "opposite":
            return history_probabilities[key], root, _opposite_color(target)
        if condition == "same_color_donor":
            return history_probabilities[key], _donor_root(root, roots), target
        if condition == "reset":
            return history_probabilities[key], None, None
        return history_probabilities[key], root, target
    if condition == "uniform":
        return np.asarray([0.5, 0.5], dtype=np.float64), None, None
    if condition == "win_only":
        return win_probabilities[(root, target, probe)], root, target
    if condition == "oracle":
        return np.eye(2, dtype=np.float64)[TARGET_TO_INDEX[target]], None, target
    if condition == "oracle_opposite":
        opposite = _opposite_color(target)
        return np.eye(2, dtype=np.float64)[TARGET_TO_INDEX[opposite]], None, opposite
    raise ContractError("formal episode condition is unregistered")


def _replay_episode(
    row: Mapping[str, Any],
    *,
    layout: Any,
    resolution: int,
    action_factor: float,
    score_cache: Mapping[tuple[str, str, tuple[float, float]], Sequence[float]],
) -> dict[str, Any]:
    target = str(row["target_color"])
    target_enum = TargetColor(target)
    state = initial_state(layout)
    initial_frame = frame_id(layout, state, resolution=resolution)[0]
    if row.get("query_frame_id") != initial_frame:
        raise ContractError("episode action trace starts from another query RGB")
    oracle_steps = len(shortest_plan(layout, target, state))
    action_cap = max(oracle_steps, math.ceil(oracle_steps * action_factor))
    raw_actions = row.get("actions")
    if not isinstance(raw_actions, list):
        raise ContractError("episode action trace must be a list")
    controller = CycleAwareController()
    belief_key = tuple(float(value) for value in np.asarray(row["belief"], dtype=np.float32))
    actions: list[str] = []
    first_target: str | None = None
    wrong_visits = invalid = 0
    opened = False
    for raw_action in raw_actions:
        if state.terminated:
            raise ContractError("episode action trace continues after WIN")
        if not isinstance(raw_action, str) or raw_action not in Action.__members__:
            raise ContractError("episode action trace contains an unregistered action")
        current_identity = frame_id(layout, state, resolution=resolution)[0]
        key = (str(row["successor_mode"]), current_identity, belief_key)
        if key not in score_cache:
            raise ContractError("episode decision lacks its frozen five-score receipt")
        scores = tuple(float(value) for value in score_cache[key])
        if len(scores) != len(ACTIONS) or not np.isfinite(scores).all():
            raise ContractError("episode frozen action scores are invalid")
        expected_action = controller.select(current_identity, scores)
        action = Action[raw_action]
        if int(action) != expected_action:
            raise ContractError("episode action differs from exact CycleAwareController replay")
        before = state
        state = step(layout, state, action, target_enum)
        controller.record_executed(current_identity, int(action))
        actions.append(action.name)
        invalid += int(physical_state_key(state) == physical_state_key(before))
        opened |= state.door_open
        entered: str | None = None
        for color in ("green", "blue"):
            if state.agent == goal_position(layout, color) and before.agent != state.agent:
                entered = color
                break
        if entered is not None:
            first_target = entered if first_target is None else first_target
            wrong_visits += int(entered != target)
    success = bool(state.terminated)
    actual_steps = len(actions)
    if not success and actual_steps != action_cap:
        raise ContractError("failed episode did not consume its registered action cap")
    if success and not 0 < actual_steps <= action_cap:
        raise ContractError("successful episode action count is invalid")
    phase = (
        "success"
        if success
        else "before_open"
        if not opened
        else "wrong_goal"
        if wrong_visits
        else "after_open_navigation"
    )
    return {
        "success": success,
        "efficiency": float((oracle_steps / actual_steps) ** 2) if success else 0.0,
        "actual_steps": actual_steps,
        "action_cap": action_cap,
        "oracle_steps": oracle_steps,
        "first_target": first_target,
        "first_target_correct": first_target == target,
        "wrong_goal_visits": wrong_visits,
        "invalid_actions": invalid,
        "failure_phase": phase,
        "actions": actions,
    }


def _same_replay_value(observed: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        return isinstance(observed, (float, int, np.floating, np.integer)) and math.isclose(
            float(observed), expected, rel_tol=1e-6, abs_tol=1e-8
        )
    return observed == expected


def _validate_seed_provenance(
    *,
    seed: int,
    episode_rows: Sequence[Mapping[str, Any]],
    belief_rows: Sequence[Mapping[str, Any]],
    classification_rows: Sequence[Mapping[str, Any]],
    formal_records: Sequence[Mapping[str, Any]],
    base_roots: Mapping[str, Mapping[str, Any]],
    reader_logit_cache: Mapping[str, torch.Tensor],
    history_probabilities: Mapping[tuple[str, str, str, int, str], np.ndarray],
    win_probabilities: Mapping[tuple[str, str, str], np.ndarray],
    score_cache: Mapping[tuple[str, str, tuple[float, float]], Sequence[float]],
    resolution: int,
    action_factor: float,
) -> dict[str, Any]:
    """Bind every reported value to the frozen in-process model outputs and exact replay."""

    roots = sorted(base_roots)
    formal_lookup = {
        (str(row["root_id"]), str(row["target_color"]), str(row["probe_order"])): row
        for row in formal_records
    }
    if len(formal_lookup) != len(formal_records):
        raise ContractError("formal history provenance grid contains duplicates")
    for row in classification_rows:
        if int(row.get("seed", -1)) != seed:
            raise ContractError("fresh classification provenance crossed model seeds")
        _validate_classification_row(row)
        key = (str(row["root_id"]), str(row["target_color"]), str(row["probe_order"]))
        record = formal_lookup.get(key)
        if record is None:
            raise ContractError("fresh classification lacks its factual history record")
        win_frame = _as_mapping(record.get("l1"), name="L1 record").get("win_successor_frame_id")
        if row.get("frame_id") != win_frame or win_frame not in reader_logit_cache:
            raise ContractError("fresh classification is bound to another WIN frame")
        frozen_logits = reader_logit_cache[str(win_frame)].detach().cpu().float().numpy()
        reported_logits = np.asarray([row["logit_green"], row["logit_blue"]], dtype=np.float32)
        if not np.array_equal(reported_logits, frozen_logits):
            raise ContractError("fresh classification differs from its frozen T7 logits")
        expected_win = _softmax_pair(frozen_logits)
        if not np.allclose(win_probabilities[key], expected_win, rtol=1e-5, atol=1e-6):
            raise ContractError("win_only belief differs from the frozen T7 softmax")

    for row in belief_rows:
        if int(row.get("seed", -1)) != seed:
            raise ContractError("history belief provenance crossed model seeds")
        _validate_belief_row(row)
        key = (
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
            int(row["delay"]),
            str(row["condition"]),
        )
        expected = history_probabilities.get(key)
        observed = np.asarray([row["p_green"], row["p_blue"]], dtype=np.float64)
        if expected is None or not np.allclose(observed, expected, rtol=0.0, atol=1e-7):
            raise ContractError("history belief row differs from its frozen model output")

    layouts = {
        root: layout_from_dict(
            dict(
                _as_mapping(
                    _as_mapping(base_roots[root], name="base root")["levels"][1],
                    name="base root L2",
                )["layout"]
            )
        )
        for root in roots
    }
    replay_fields = (
        "success",
        "efficiency",
        "actual_steps",
        "action_cap",
        "oracle_steps",
        "first_target",
        "first_target_correct",
        "wrong_goal_visits",
        "invalid_actions",
        "failure_phase",
        "actions",
    )
    for row in episode_rows:
        if int(row.get("seed", -1)) != seed:
            raise ContractError("episode provenance crossed model seeds")
        expected_belief, source_root, source_target = _expected_formal_belief_and_source(
            row,
            history_probabilities=history_probabilities,
            win_probabilities=win_probabilities,
            roots=roots,
        )
        observed_belief = np.asarray(row.get("belief"), dtype=np.float64)
        if (
            not np.allclose(observed_belief, expected_belief, rtol=0.0, atol=1e-7)
            or row.get("belief_source_root_id") != source_root
            or row.get("belief_source_target_color") != source_target
            or int(row.get("level", -1)) != 2
            or int(row.get("registered_prefix_steps_excluded", -1)) != int(row["delay"])
        ):
            raise ContractError("formal episode belief or source provenance differs")
        root = str(row["root_id"])
        if root not in layouts:
            raise ContractError("formal episode references an unknown L2 root")
        replay = _replay_episode(
            row,
            layout=layouts[root],
            resolution=resolution,
            action_factor=action_factor,
            score_cache=score_cache,
        )
        if any(not _same_replay_value(row.get(field), replay[field]) for field in replay_fields):
            raise ContractError("episode row differs from exact frozen-score action replay")
        agreement = row.get("predicted_real_top1_agreement")
        mse = row.get("predicted_successor_mse")
        if str(row["successor_mode"]) == "real":
            if agreement is not None or mse is not None:
                raise ContractError("real-successor episode contains predicted diagnostics")
        elif (
            not isinstance(agreement, (float, int))
            or not 0.0 <= float(agreement) <= 1.0
            or not isinstance(mse, (float, int))
            or not math.isfinite(float(mse))
            or float(mse) < 0.0
        ):
            raise ContractError("predicted-successor episode diagnostics are invalid")
    action_receipt = _score_cache_receipt(score_cache)
    if action_receipt["entries"] <= 0:
        raise ContractError("frozen action-score provenance cache is empty")
    return {
        "seed": seed,
        "fresh_classification_rows": len(classification_rows),
        "belief_rows": len(belief_rows),
        "episode_rows": len(episode_rows),
        "action_score_cache": action_receipt,
        "exact_cycle_aware_action_replay": True,
    }


def _root_bootstrap(
    values: Mapping[str, float],
    *,
    seed: int,
    resamples: int,
    threshold: float,
    quantiles: tuple[float, float],
) -> dict[str, Any]:
    roots = sorted(values)
    array = np.asarray([values[root] for root in roots], dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise ContractError("root bootstrap received no finite effects")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    samples = array[indices].mean(axis=1)
    lower_quantile, upper_quantile = quantiles
    if not 0.0 < lower_quantile < upper_quantile < 1.0:
        raise ContractError("bootstrap quantiles are invalid")
    ci = [
        float(np.quantile(samples, lower_quantile)),
        float(np.quantile(samples, upper_quantile)),
    ]
    return {
        "base_game_roots": len(roots),
        "root_effects": {root: float(values[root]) for root in roots},
        "mean": float(array.mean()),
        "ci95": ci,
        "bootstrap_method": "percentile",
        "bootstrap_quantiles": [lower_quantile, upper_quantile],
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
    quantiles: tuple[float, float],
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
        quantiles=quantiles,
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


def _fresh_reader_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ContractError("fresh T7 WIN summary received no rows")
    confusion = [[0, 0], [0, 0]]
    twins: dict[tuple[int, str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        _validate_classification_row(row)
        truth = int(row["target_index"])
        prediction = int(row["prediction"])
        confusion[truth][prediction] += 1
        key = (int(row["seed"]), str(row["root_id"]), str(row["probe_order"]))
        target = str(row["target_color"])
        if target in twins[key]:
            raise ContractError("fresh T7 WIN summary contains a duplicate twin")
        twins[key][target] = row
    if any(set(pair) != {"green", "blue"} for pair in twins.values()):
        raise ContractError("fresh T7 WIN summary lost a target twin")
    both_correct: list[float] = []
    paired_gaps: list[float] = []
    for pair in twins.values():
        green, blue = pair["green"], pair["blue"]
        both_correct.append(float(bool(green["correct"]) and bool(blue["correct"])))
        green_margin = float(green["logit_green"]) - float(green["logit_blue"])
        blue_margin = float(blue["logit_blue"]) - float(blue["logit_green"])
        paired_gaps.append(0.5 * (green_margin + blue_margin))
    class_accuracies = [
        float(np.mean([bool(row["correct"]) for row in rows if int(row["target_index"]) == target]))
        for target in (0, 1)
    ]
    return {
        "rows": len(rows),
        "seed_root_probe_twin_pairs": len(twins),
        "cross_entropy": float(np.mean([float(row["cross_entropy"]) for row in rows])),
        "balanced_accuracy": float(np.mean(class_accuracies)),
        "confusion_matrix_actual_by_predicted": confusion,
        "twin_both_correct": float(np.mean(both_correct)),
        "paired_twin_logit_gap": float(np.mean(paired_gaps)),
    }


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
    win_gated_target_gap: dict[int, list[float]] = defaultdict(list)
    win_gated_total_variation: dict[int, list[float]] = defaultdict(list)
    base_keys = {key[:-1] for key in indexed}
    for base_key in base_keys:
        seed, root, target, probe, delay = base_key
        correct = indexed.get((*base_key, "correct"))
        opposite = indexed.get((*base_key, "opposite"))
        donor = indexed.get((*base_key, "same_color_donor"))
        win_gated = indexed.get((*base_key, "win_gated"))
        if correct is None or opposite is None or donor is None or win_gated is None:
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
        win_gated_probability = (
            float(win_gated["p_green"]),
            float(win_gated["p_blue"]),
        )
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
        win_gated_target_gap[delay].append(
            correct_probability[target_index] - win_gated_probability[target_index]
        )
        win_gated_total_variation[delay].append(
            0.5
            * sum(
                abs(first - second)
                for first, second in zip(correct_probability, win_gated_probability, strict=True)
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
        "correct_vs_win_gated_probability_gap_by_delay": {
            str(delay): {
                "pairs": len(win_gated_target_gap[delay]),
                "mean_correct_minus_win_gated_query_target_probability": float(
                    np.mean(win_gated_target_gap[delay])
                ),
                "mean_probability_total_variation": float(
                    np.mean(win_gated_total_variation[delay])
                ),
            }
            for delay in sorted(win_gated_target_gap)
        },
    }


def score_rows(
    rows: list[dict[str, Any]],
    *,
    belief_rows: list[dict[str, Any]],
    classification_rows: list[dict[str, Any]],
    config: Mapping[str, Any],
    expected_root_ids: Sequence[str] | None = None,
    source_qualified: bool = True,
) -> dict[str, Any]:
    """Validate all registered grids, then apply the frozen root-level decision rule."""

    evaluation = config["evaluation"]
    if evaluation.get("qualification_split") != "confirmation":
        raise ContractError("formal qualification must use confirmation only")
    raw_quantiles = evaluation.get("bootstrap_quantiles")
    if evaluation.get("bootstrap_method") != "percentile" or raw_quantiles != [0.025, 0.975]:
        raise ContractError("registered percentile bootstrap interval changed")
    bootstrap_quantiles = (float(raw_quantiles[0]), float(raw_quantiles[1]))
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
    for row in rows:
        if row.get("controller") != "cycle_aware":
            raise ContractError(
                "every V3.3 closed loop must use the qualified cycle-aware controller"
            )
        belief = np.asarray(row.get("belief"), dtype=np.float64)
        success = row.get("success")
        actual, oracle = row.get("actual_steps"), row.get("oracle_steps")
        action_cap = row.get("action_cap")
        actions = row.get("actions")
        first_target = row.get("first_target")
        if (
            belief.shape != (2,)
            or not np.isfinite(belief).all()
            or (belief < 0).any()
            or not math.isclose(float(belief.sum()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
            or not isinstance(success, bool)
            or isinstance(actual, bool)
            or not isinstance(actual, int)
            or isinstance(oracle, bool)
            or not isinstance(oracle, int)
            or isinstance(action_cap, bool)
            or not isinstance(action_cap, int)
            or actual <= 0
            or oracle <= 0
            or action_cap
            != max(oracle, math.ceil(oracle * float(evaluation["action_cap_oracle_factor"])))
            or actual > action_cap
            or (success is False and actual != action_cap)
            or not isinstance(actions, list)
            or len(actions) != actual
            or any(
                not isinstance(action, str) or action not in Action.__members__
                for action in actions
            )
            or first_target not in ("green", "blue", None)
            or row.get("first_target_correct") is not (first_target == str(row["target_color"]))
            or isinstance(row.get("wrong_goal_visits"), bool)
            or not isinstance(row.get("wrong_goal_visits"), int)
            or int(row["wrong_goal_visits"])
            < int(first_target is not None and first_target != str(row["target_color"]))
            or isinstance(row.get("invalid_actions"), bool)
            or not isinstance(row.get("invalid_actions"), int)
            or not 0 <= int(row["invalid_actions"]) <= actual
            or row.get("failure_phase")
            not in ("success", "before_open", "wrong_goal", "after_open_navigation")
            or (success is True) is not (row.get("failure_phase") == "success")
        ):
            raise ContractError("closed-loop row contains an invalid registered value")
        expected_efficiency = float((oracle / actual) ** 2) if success else 0.0
        if not math.isclose(
            float(row.get("efficiency", float("nan"))),
            expected_efficiency,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ContractError("closed-loop efficiency cannot be reproduced")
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

    expected_classification_cells = {
        (seed, root, target, probe)
        for seed in seeds
        for root in roots
        for target in targets
        for probe in probes
    }
    observed_classification_cells = [
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
        )
        for row in classification_rows
    ]
    if set(observed_classification_cells) != expected_classification_cells or len(
        observed_classification_cells
    ) != len(expected_classification_cells):
        raise ContractError("fresh T7 WIN classification grid is incomplete or duplicated")
    for row in classification_rows:
        _validate_classification_row(row)
    for row in belief_rows:
        _validate_belief_row(row)

    history_by_seed: dict[int, dict[tuple[str, str, str, int, str], np.ndarray]] = defaultdict(dict)
    for row in belief_rows:
        key = (
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
            int(row["delay"]),
            str(row["condition"]),
        )
        history_by_seed[int(row["seed"])][key] = np.asarray(
            [row["p_green"], row["p_blue"]], dtype=np.float64
        )
    win_by_seed: dict[int, dict[tuple[str, str, str], np.ndarray]] = defaultdict(dict)
    for row in classification_rows:
        key = (str(row["root_id"]), str(row["target_color"]), str(row["probe_order"]))
        win_by_seed[int(row["seed"])][key] = np.asarray(
            [row["p_green"], row["p_blue"]], dtype=np.float64
        )
    for row in rows:
        seed = int(row["seed"])
        expected_belief, source_root, source_target = _expected_formal_belief_and_source(
            row,
            history_probabilities=history_by_seed[seed],
            win_probabilities=win_by_seed[seed],
            roots=roots,
        )
        if (
            not np.allclose(row["belief"], expected_belief, rtol=0.0, atol=1e-7)
            or row.get("belief_source_root_id") != source_root
            or row.get("belief_source_target_color") != source_target
        ):
            raise ContractError("closed-loop belief differs from its reported evidence source")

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

    def root_difference(
        first: str,
        second: str,
        *,
        include_seeds: Sequence[int] = seeds,
    ) -> dict[str, float]:
        result: dict[str, float] = {}
        for root in roots:
            differences = []
            for seed in include_seeds:
                for target in targets:
                    for probe in probes:
                        first_row = by_identity[(seed, root, target, probe, first, "predicted")]
                        second_row = by_identity[(seed, root, target, probe, second, "predicted")]
                        differences.append(
                            float(first_row["efficiency"]) - float(second_row["efficiency"])
                        )
            if len(differences) != len(include_seeds) * len(targets) * len(probes):
                raise ContractError("root effect lost a registered within-root repeat")
            result[root] = float(np.mean(differences))
        return result

    def directional_flip(
        first: str,
        second: str,
        *,
        include_seeds: Sequence[int] = seeds,
    ) -> dict[str, float]:
        result: dict[str, float] = {}
        for root in roots:
            indicators = []
            for seed in include_seeds:
                for target in targets:
                    for probe in probes:
                        correct = by_identity[(seed, root, target, probe, first, "predicted")]
                        opposite = by_identity[(seed, root, target, probe, second, "predicted")]
                        indicators.append(
                            float(
                                correct["first_target"] == target
                                and opposite["first_target"] == _opposite_color(target)
                            )
                        )
            result[root] = float(np.mean(indicators))
        return result

    classification_by_identity = {
        (
            int(row["seed"]),
            str(row["root_id"]),
            str(row["target_color"]),
            str(row["probe_order"]),
        ): row
        for row in classification_rows
    }

    def fresh_twin_values(include_seeds: Sequence[int]) -> dict[str, float]:
        result: dict[str, float] = {}
        for root in roots:
            values = []
            for seed in include_seeds:
                for probe in probes:
                    values.append(
                        float(
                            all(
                                classification_by_identity[(seed, root, target, probe)].get(
                                    "correct"
                                )
                                is True
                                for target in targets
                            )
                        )
                    )
            result[root] = float(np.mean(values))
        return result

    bootstrap_seed = int(evaluation["bootstrap_seed"])
    resamples = int(evaluation["bootstrap_resamples"])
    main = _root_bootstrap(
        root_difference("correct", "uniform"),
        seed=bootstrap_seed,
        resamples=resamples,
        threshold=0.0,
        quantiles=bootstrap_quantiles,
    )
    mechanism = _root_bootstrap(
        directional_flip("correct", "opposite"),
        seed=bootstrap_seed + 1,
        resamples=resamples,
        threshold=0.5,
        quantiles=bootstrap_quantiles,
    )
    donor = _donor_dyad_bootstrap(
        root_difference("same_color_donor", "uniform"),
        seed=bootstrap_seed + 2,
        resamples=resamples,
        threshold=0.0,
        quantiles=bootstrap_quantiles,
    )
    evidence_content = _root_bootstrap(
        root_difference("correct", "evidence_masked"),
        seed=bootstrap_seed + 3,
        resamples=resamples,
        threshold=0.0,
        quantiles=bootstrap_quantiles,
    )
    fresh_reader = _root_bootstrap(
        fresh_twin_values(seeds),
        seed=bootstrap_seed + 4,
        resamples=resamples,
        threshold=0.5,
        quantiles=bootstrap_quantiles,
    )
    oracle_headroom = _root_bootstrap(
        root_difference("oracle", "uniform"),
        seed=bootstrap_seed + 5,
        resamples=resamples,
        threshold=0.0,
        quantiles=bootstrap_quantiles,
    )
    oracle_flip = _root_bootstrap(
        directional_flip("oracle", "oracle_opposite"),
        seed=bootstrap_seed + 6,
        resamples=resamples,
        threshold=0.5,
        quantiles=bootstrap_quantiles,
    )
    loso: dict[str, Any] = {}
    for omitted in seeds:
        included = tuple(seed for seed in seeds if seed != omitted)
        point = {
            "efficiency": float(
                np.mean(
                    list(root_difference("correct", "uniform", include_seeds=included).values())
                )
            ),
            "mechanism": float(
                np.mean(
                    list(directional_flip("correct", "opposite", include_seeds=included).values())
                )
            ),
            "cross_layout": float(
                np.mean(
                    list(
                        root_difference(
                            "same_color_donor", "uniform", include_seeds=included
                        ).values()
                    )
                )
            ),
            "evidence_content": float(
                np.mean(
                    list(
                        root_difference(
                            "correct", "evidence_masked", include_seeds=included
                        ).values()
                    )
                )
            ),
            "fresh_twin_both_correct": float(np.mean(list(fresh_twin_values(included).values()))),
        }
        passes = {
            "efficiency": point["efficiency"] > 0.0,
            "mechanism": point["mechanism"] > 0.5,
            "cross_layout": point["cross_layout"] > 0.0,
            "evidence_content": point["evidence_content"] > 0.0,
            "fresh_twin_both_correct": point["fresh_twin_both_correct"] > 0.5,
        }
        loso[str(omitted)] = {
            "estimates": point,
            "passes": passes,
            "history_all_pass": all(
                passes[key]
                for key in ("efficiency", "mechanism", "cross_layout", "evidence_content")
            ),
        }
    fresh_ok = bool(
        fresh_reader["passed"]
        and all(row["passes"]["fresh_twin_both_correct"] for row in loso.values())
    )
    downstream_ok = bool(oracle_headroom["passed"] and oracle_flip["passed"])
    history_full_ok = bool(
        main["passed"] and mechanism["passed"] and donor["passed"] and evidence_content["passed"]
    )
    history_loso_ok = all(row["history_all_pass"] for row in loso.values())
    qualified = bool(
        source_qualified and fresh_ok and downstream_ok and history_full_ok and history_loso_ok
    )
    if not source_qualified:
        status = "source_not_qualified"
    elif not fresh_ok:
        status = "fresh_reader_no_go"
    elif not downstream_ok:
        status = "downstream_positive_control_no_go"
    elif not (history_full_ok and history_loso_ok):
        status = "history_not_qualified"
    else:
        status = "history_qualified_for_v4"
    return {
        "fixed_denominator": {
            "base_game_roots": len(roots),
            "training_seeds": len(seeds),
            "target_twins_per_root": len(targets),
            "probe_orders_per_twin": len(probes),
            "closed_loop_rows": len(rows),
            "belief_delay_rows": len(belief_rows),
            "fresh_win_classification_rows": len(classification_rows),
            "formal_delay_events": formal_delay,
            "all_registered_episodes_retained": True,
        },
        "closed_loop_by_condition_mode": _summarize_closed_loop(rows),
        "belief_delay_diagnostics": _belief_summary(belief_rows),
        "fresh_t7_win_descriptive": _fresh_reader_summary(classification_rows),
        "correct_minus_uniform_efficiency": main,
        "opposite_directional_flip": mechanism,
        "same_color_donor_minus_uniform_efficiency": donor,
        "correct_minus_evidence_masked_efficiency": evidence_content,
        "fresh_t7_win_twin_both_correct": fresh_reader,
        "oracle_minus_uniform_efficiency": oracle_headroom,
        "oracle_directional_flip_ceiling": oracle_flip,
        "leave_one_seed_out": loso,
        "qualification": {
            "source_v3_2_2_qualified": bool(source_qualified),
            "fresh_reader_passed": fresh_ok,
            "downstream_positive_controls_passed": downstream_ok,
            "efficiency_passed": bool(main["passed"]),
            "mechanism_passed": bool(mechanism["passed"]),
            "cross_layout_passed": bool(donor["passed"]),
            "evidence_content_passed": bool(evidence_content["passed"]),
            "leave_one_seed_out_passed": history_loso_ok,
            "requires_all": True,
            "qualified_for_v4": qualified,
            "status": status,
        },
    }


def evaluate(
    *,
    checkpoint_dir: str | Path,
    v32_checkpoint_dir: str | Path,
    reader_checkpoint_dir: str | Path,
    v322_confirmation_report: str | Path,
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
    data_verification = verify_data(base=root, splits=("train", "selection", "confirmation"))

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
    reader_grid = external_v321_grid(
        reader_checkpoint_dir,
        config,
        v32_grid=external_grid,
    )
    qualification_identity = v322_qualification_identity(
        v322_confirmation_report,
        config,
        reader_grid=reader_grid,
        v32_grid=external_grid,
    )
    external_grid_identity = external_v32_grid_identity(external_grid)
    reader_grid_identity = external_v321_grid_identity(reader_grid)
    source_bindings = {
        "reader_v3_2_1_grid": reader_grid_identity,
        "controller_v3_2_grid": external_grid_identity,
        "qualification_v3_2_2": qualification_identity,
    }
    if confirmation_receipt.get("checkpoint_grid_sha256") != checkpoint_grid:
        raise ContractError("confirmation cache/V3.3 checkpoint binding differs")
    if (
        confirmation_receipt.get("source_bindings") != source_bindings
        or train_receipt.get("source_bindings") != source_bindings
    ):
        raise ContractError("latent caches/upstream qualified source binding differs")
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
    classification_rows: list[dict[str, Any]] = []
    parameter_hashes: dict[str, Any] = {}
    feature_reports: dict[str, Any] = {}
    provenance_receipts: dict[str, Any] = {}
    for raw_seed in config["training"]["seeds"]:
        seed = int(raw_seed)
        episode_start = len(raw_rows)
        belief_start = len(belief_rows)
        classification_start = len(classification_rows)
        seed_score_cache: dict[tuple[str, str, tuple[float, float]], tuple[float, ...]] = {}
        model = _load_checkpoint(
            Path(checkpoint_dir) / f"seed_{seed}.pt",
            config=config,
            device=torch_device,
            encoder_identity=train_encoder_identity,
            external_v32=external_grid[seed],
            external_v321=reader_grid[seed],
            external_v322=qualification_identity,
        )
        before = _model_hash(model["modules"])
        feature_cache = _precompute_reader_logits(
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
        classification_rows.extend(
            _fresh_reader_rows(
                records_list,
                model=model,
                reader_logit_cache=feature_cache,
            )
        )
        win_probabilities = _win_only_probabilities(
            records_list,
            model=model,
            base=root,
            device=torch_device,
            batch_size=feature_batch_size,
        )
        feature_reports[str(seed)] = {
            "unique_real_successor_frames": len(feature_cache),
            "feature_dim": 2,
            "feature_batch_size": feature_batch_size,
            "history_batch_size": history_batch_size,
            "source": "frozen_seed_matched_v3_2_1_t7_two_logits",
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
                            "controller": "cycle_aware",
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
                                score_cache=seed_score_cache,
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
        provenance_receipts[str(seed)] = _validate_seed_provenance(
            seed=seed,
            episode_rows=raw_rows[episode_start:],
            belief_rows=belief_rows[belief_start:],
            classification_rows=classification_rows[classification_start:],
            formal_records=formal_records,
            base_roots=base_roots,
            reader_logit_cache=feature_cache,
            history_probabilities=history_probabilities,
            win_probabilities=win_probabilities,
            score_cache=seed_score_cache,
            resolution=resolution,
            action_factor=action_factor,
        )

    summary = score_rows(
        raw_rows,
        belief_rows=belief_rows,
        classification_rows=classification_rows,
        config=config,
        expected_root_ids=tuple(base_roots),
        source_qualified=True,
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
        "external_v32_grid_identity": external_grid_identity,
        "external_v321_reader_grid_identity": reader_grid_identity,
        "external_v322_qualification_identity": qualification_identity,
        "data_verification": data_verification,
        "external_v32_bindings": {
            str(seed): {
                "file_sha256": external["file_sha256"],
                "predictor_sha256": external["predictor_sha256"],
                "dual_value_sha256": external["dual_value_sha256"],
                "residual_scale": external["residual_scale"],
            }
            for seed, external in sorted(external_grid.items())
        },
        "frozen_reader_logit_reports": feature_reports,
        "in_process_provenance_receipts": provenance_receipts,
        "parameter_hashes": parameter_hashes,
        "test_time_learning": False,
        "raw_rows": raw_rows,
        "belief_delay_rows": belief_rows,
        "fresh_t7_win_classification_rows": classification_rows,
        "summary": summary,
    }
    write_json(output, report)
    return report
