from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
)
from .config import load_config
from .data import audit_panel_against_j6
from .latent import ObservedLatentStore

INTERACT_INDEX = 4


def rollout_from_context(
    predict_next: Callable[[Any, Any, Any, float], Any],
    context: Any,
    q0: Any,
    q1_observed: Any,
    action: Any,
    residual_scale: float,
) -> tuple[Any, Any, Any]:
    """Return q1-open, q2-open and q2-teacher without ambiguous mixing.

    Open-loop step two consumes q1-open. Teacher-forced step two consumes the
    observed q1. This small function is intentionally easy to spy-test.
    """

    q1_open = predict_next(context, q0, action, residual_scale)
    q2_open = predict_next(context, q1_open, action, residual_scale)
    q2_teacher = predict_next(context, q1_observed, action, residual_scale)
    return q1_open, q2_open, q2_teacher


def _load_predictor(
    checkpoint_path: Path,
    *,
    expected_seed: int,
    expected_sha256: str,
    architecture: Mapping[str, Any],
    device: str,
    expected_parameter_count: int,
) -> tuple[Any, dict[str, Any]]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - server dependency
        raise RuntimeError("install PyTorch before prediction") from exc
    from .predictor_model import NextLatentPredictor

    if not checkpoint_path.is_file() or sha256_file(checkpoint_path) != expected_sha256:
        raise ContractError("J2f predictor checkpoint identity differs")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    scale = float(checkpoint.get("residual_scale", float("nan")))
    if (
        checkpoint.get("protocol_id") != "switchdoor-j2f-replay-balanced-retention-v1"
        or checkpoint.get("condition") != "history"
        or checkpoint.get("history") is not True
        or int(checkpoint.get("seed", -1)) != expected_seed
        or not math.isfinite(scale)
        or scale <= 0
        or not isinstance(checkpoint.get("model_state_dict"), Mapping)
    ):
        raise ContractError("J2f predictor checkpoint metadata differs")
    model = NextLatentPredictor(architecture)
    result = model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("J2f predictor state_dict did not load strictly")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if (
        parameter_count != expected_parameter_count
        or int(checkpoint.get("parameter_count", -1)) != expected_parameter_count
    ):
        raise ContractError("J2f predictor parameter count differs")
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, {
        "seed": expected_seed,
        "checkpoint_sha256": expected_sha256,
        "residual_scale": scale,
        "selected_step": checkpoint.get("selected_step"),
        "parameter_count": parameter_count,
    }


def generate_prediction_bundle(
    *,
    panel_path: str | Path,
    panel_receipt_path: str | Path,
    j6_data_dir: str | Path,
    observed_latent_dir: str | Path,
    predictor_checkpoint: str | Path,
    predictor_seed: int,
    output_dir: str | Path,
    device: str,
    batch_size: int,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ContractError("predictor batch size must be positive")
    try:
        import numpy as np
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("prediction requires numpy and torch") from exc
    config = load_config(config_path)
    audit_panel_against_j6(
        panel_path,
        panel_receipt_path,
        j6_data_dir,
        config_path=config_path,
    )
    panel_receipt = read_json(panel_receipt_path)
    if panel_receipt.get("panel_sha256") != sha256_file(panel_path):
        raise ContractError("panel differs from its receipt")
    registry = {
        int(row["seed"]): str(row["checkpoint_sha256"])
        for row in config["upstream"]["j2f_predictors"]
    }
    if predictor_seed not in registry:
        raise ContractError("predictor seed is not registered")
    model, model_identity = _load_predictor(
        Path(predictor_checkpoint),
        expected_seed=predictor_seed,
        expected_sha256=registry[predictor_seed],
        architecture=config["predictor_contract"]["architecture"],
        device=device,
        expected_parameter_count=int(config["predictor_contract"]["parameter_count"]),
    )
    store = ObservedLatentStore(j6_data_dir, observed_latent_dir)
    rows = read_jsonl(panel_path)
    sample_ids: list[str] = []
    open1: list[Any] = []
    open2: list[Any] = []
    teacher2: list[Any] = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            before = torch.as_tensor(
                np.stack(
                    [
                        np.stack(
                            [
                                store.load(row["support_frame_ids"][0]),
                                store.load(row["support_frame_ids"][1]),
                            ]
                        )
                        for row in batch
                    ]
                ),
                device=device,
            )
            after = torch.as_tensor(
                np.stack(
                    [
                        np.stack(
                            [
                                store.load(row["support_frame_ids"][1]),
                                store.load(row["support_frame_ids"][2]),
                            ]
                        )
                        for row in batch
                    ]
                ),
                device=device,
            )
            q0 = torch.as_tensor(
                np.stack([store.load(row["query_frame_ids"][0]) for row in batch]),
                device=device,
            )
            q1 = torch.as_tensor(
                np.stack([store.load(row["query_frame_ids"][1]) for row in batch]),
                device=device,
            )
            actions = torch.full(
                (len(batch), 2), INTERACT_INDEX, dtype=torch.long, device=device
            )
            valid = torch.ones((len(batch), 2), dtype=torch.bool, device=device)
            context = model.encode_history(before, actions, after, valid)
            query_action = torch.full(
                (len(batch),), INTERACT_INDEX, dtype=torch.long, device=device
            )
            q1_hat, q2_hat, q2_tf = rollout_from_context(
                model.predict_next,
                context,
                q0,
                q1,
                query_action,
                float(model_identity["residual_scale"]),
            )
            for name, value in (
                ("q1_open", q1_hat),
                ("q2_open", q2_hat),
                ("q2_teacher", q2_tf),
            ):
                if (
                    value.shape != (len(batch), 49, 768)
                    or not torch.isfinite(value).all()
                ):
                    raise ContractError(
                        f"{name} is missing, non-finite, or has wrong shape"
                    )
            sample_ids.extend(str(row["sample_id"]) for row in batch)
            open1.append(q1_hat.detach().float().cpu().numpy())
            open2.append(q2_hat.detach().float().cpu().numpy())
            teacher2.append(q2_tf.detach().float().cpu().numpy())

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle_path = output / f"predictor_{predictor_seed}.npz"
    if bundle_path.exists():
        raise ContractError("refusing to overwrite an existing prediction bundle")
    temporary = bundle_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            sample_ids=np.asarray(sample_ids, dtype=f"U{max(map(len, sample_ids))}"),
            q1_open=np.concatenate(open1),
            q2_open=np.concatenate(open2),
            q2_teacher=np.concatenate(teacher2),
        )
    temporary.replace(bundle_path)
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "predictor": model_identity,
        "samples": len(sample_ids),
        "panel_sha256": sha256_file(panel_path),
        "panel_receipt_sha256": sha256_file(panel_receipt_path),
        "observed_input_artifact_identity": store.identity,
        "bundle_path": bundle_path.name,
        "bundle_sha256": sha256_file(bundle_path),
        "bundle_dtype": "float32",
        "prediction_compute_dtype": "float32",
        "open_loop_step2_input": "q1_open",
        "teacher_forced_step2_input": "q1_observed",
        "performance_gate": None,
    }
    receipt_path = output / f"predictor_{predictor_seed}_receipt.json"
    write_json(receipt_path, receipt)
    return receipt
