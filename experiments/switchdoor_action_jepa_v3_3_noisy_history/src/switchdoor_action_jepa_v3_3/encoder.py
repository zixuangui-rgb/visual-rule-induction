from __future__ import annotations

import hashlib
import importlib
import json
import math
import subprocess
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .config import SPLITS, ContractError, experiment_root, load_config, write_json
from .data import data_paths, iter_frame_paths, verify_data

FEATURE_SHAPE = (49, 768)
ENCODER_FEATURE_KEYS = (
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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def scientific_config_sha256(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def state_dict_sha256(state: Mapping[str, Any]) -> str:
    import torch

    digest = hashlib.sha256()
    for name in sorted(state):
        raw = state[name]
        if not isinstance(raw, torch.Tensor):
            raise ContractError("checkpoint state contains a non-tensor value")
        value = raw.detach().cpu().contiguous()
        if (torch.is_floating_point(value) or torch.is_complex(value)) and not bool(
            torch.isfinite(value).all()
        ):
            raise ContractError("checkpoint state contains a non-finite tensor")
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def encoder_identity_from_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("factory", "feature_contract", "frame_set_sha256", "latent_set_sha256")
    if any(key not in receipt for key in keys):
        raise ContractError("latent receipt lacks encoder identity")
    return {key: receipt[key] for key in keys}


def encoder_feature_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """Return only the frozen encoder semantics, not split-specific cache hashes."""
    feature = identity.get("feature_contract")
    if not isinstance(feature, Mapping):
        raise ContractError("encoder identity lacks feature_contract")
    missing = [key for key in ENCODER_FEATURE_KEYS if key not in feature]
    if missing:
        raise ContractError(f"encoder feature contract lacks keys: {missing}")
    return {"feature_contract": {key: feature[key] for key in ENCODER_FEATURE_KEYS}}


def _git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError("V-JEPA source root is not a readable Git checkout") from exc


def load_encoder_factory(spec: str) -> Callable[..., Any]:
    try:
        module_name, function_name = spec.split(":", 1)
        factory = getattr(importlib.import_module(module_name), function_name)
    except (ValueError, ImportError, AttributeError) as exc:
        raise ContractError("encoder factory must be importable as module:function") from exc
    if not callable(factory):
        raise ContractError("encoder factory is not callable")
    return factory


def validate_latents(value: Any, *, batch: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (batch, *FEATURE_SHAPE) or not np.issubdtype(array.dtype, np.floating):
        raise ContractError(f"encoder output must be floating [B,49,768], got {array.shape}")
    if not np.isfinite(array).all():
        raise ContractError("encoder output is non-finite")
    cached = array.astype(np.float16)
    if not np.isfinite(cached).all():
        raise ContractError("encoder output overflows float16 cache")
    return cached


def _source_binding(config: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    sources = config.get("source_bindings")
    value = sources.get(key) if isinstance(sources, Mapping) else None
    if not isinstance(value, Mapping):
        raise ContractError(f"source binding {key} is missing")
    return value


def external_v32_path(checkpoint_dir: str | Path, seed: int, config: Mapping[str, Any]) -> Path:
    binding = _source_binding(config, "controller_v3_2")
    template = str(binding.get("checkpoint_relative_template", "seed_{seed}.pt"))
    try:
        relative = template.format(seed=int(seed))
    except (KeyError, ValueError) as exc:
        raise ContractError("external V3.2 path template must contain {seed}") from exc
    path = Path(checkpoint_dir) / relative
    if not path.is_file():
        raise ContractError(f"missing external V3.2 checkpoint: {relative}")
    return path


def external_v32_grid(
    checkpoint_dir: str | Path, config: Mapping[str, Any]
) -> dict[int, dict[str, Any]]:
    """Validate the five frozen V3.2 source checkpoints used by V3.3."""

    import torch

    binding = _source_binding(config, "controller_v3_2")
    expected_schema = str(
        binding.get("required_checkpoint_schema", "switchdoor-action-jepa-v3-2-v1")
    )
    expected_protocol = str(binding.get("source_protocol_id", ""))
    expected_config_sha = str(binding.get("source_scientific_config_sha256", ""))
    if len(expected_config_sha) != 64:
        raise ContractError("external V3.2 source config SHA256 is missing")
    grid: dict[int, dict[str, Any]] = {}
    encoder_features: Any = None
    for seed_value in config["training"]["seeds"]:
        seed = int(seed_value)
        path = external_v32_path(checkpoint_dir, seed, config)
        value = torch.load(path, map_location="cpu", weights_only=True)
        if (
            value.get("checkpoint_schema") != expected_schema
            or value.get("protocol_id") != expected_protocol
            or int(value.get("seed", -1)) != seed
            or value.get("scientific_config_sha256") != expected_config_sha
        ):
            raise ContractError(f"external V3.2 scientific identity differs: {path}")
        states = {
            "predictor": value.get("predictor"),
            "legacy_belief_head": value.get("belief_head"),
            "dual_value": value.get("dual_value"),
        }
        if any(not isinstance(state, Mapping) or not state for state in states.values()):
            raise ContractError("external V3.2 checkpoint lacks a model state")
        state_hashes = {name: state_dict_sha256(state) for name, state in states.items()}
        if value.get("external_predictor_identity_sha256") != state_hashes["predictor"]:
            raise ContractError("external V3.2 predictor differs from its registered identity")
        scale = float(value.get("residual_scale", float("nan")))
        if not math.isfinite(scale) or scale <= 0:
            raise ContractError("external V3.2 residual scale is invalid")
        current_encoder = value.get("encoder_identity")
        if not isinstance(current_encoder, dict):
            raise ContractError("external V3.2 lacks encoder identity")
        current_features = encoder_feature_identity(current_encoder)
        if encoder_features is None:
            encoder_features = current_features
        elif current_features != encoder_features:
            raise ContractError("external V3.2 checkpoints use different encoders")
        grid[seed] = {
            "path": str(path),
            "file_sha256": file_sha256(path),
            "checkpoint_schema": expected_schema,
            "protocol_id": expected_protocol,
            "scientific_config_sha256": expected_config_sha,
            "seed": seed,
            "residual_scale": scale,
            "encoder_identity": current_encoder,
            "encoder_feature_identity": current_features,
            "model_config": value.get("model_config"),
            "state_sha256": state_hashes,
            "predictor_sha256": state_hashes["predictor"],
            "dual_value_sha256": state_hashes["dual_value"],
        }
    return grid


def external_v32_grid_identity(grid: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    keys = (
        "file_sha256",
        "checkpoint_schema",
        "protocol_id",
        "scientific_config_sha256",
        "seed",
        "state_sha256",
        "encoder_feature_identity",
        "residual_scale",
    )
    return {str(seed): {key: value[key] for key in keys} for seed, value in sorted(grid.items())}


def external_v321_grid(
    checkpoint_dir: str | Path,
    config: Mapping[str, Any],
    *,
    v32_grid: Mapping[int, Mapping[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Validate the seed-matched frozen T7 winner checkpoints."""

    import torch

    binding = _source_binding(config, "reader_v3_2_1")
    template = str(binding["reader_checkpoint_relative_template"])
    result: dict[int, dict[str, Any]] = {}
    for raw_seed in config["training"]["seeds"]:
        seed = int(raw_seed)
        relative = template.format(seed=seed)
        path = Path(checkpoint_dir) / relative
        if not path.is_file():
            raise ContractError(f"missing V3.2.1 T7 checkpoint: {relative}")
        value = torch.load(path, map_location="cpu", weights_only=True)
        expected = {
            "checkpoint_schema": binding["required_checkpoint_schema"],
            "protocol_id": binding["source_protocol_id"],
            "scientific_config_sha256": binding["source_scientific_config_sha256"],
            "reader_id": binding["required_selection_winner"],
            "seed": seed,
            "checkpoint_selection": "fixed_final_registered_epoch",
        }
        if not isinstance(value, Mapping) or any(
            value.get(key) != item for key, item in expected.items()
        ):
            raise ContractError(f"V3.2.1 T7 scientific identity differs: {relative}")
        state = value.get("reader")
        training = value.get("training_receipt")
        source = value.get("external_v32_identity")
        source_model_config = value.get("source_model_config")
        if (
            not isinstance(state, Mapping)
            or not state
            or not isinstance(training, Mapping)
            or not isinstance(source, Mapping)
            or not isinstance(source_model_config, Mapping)
        ):
            raise ContractError("V3.2.1 T7 checkpoint lacks frozen provenance")
        state_sha = state_dict_sha256(state)
        if training.get("final_state_sha256") != state_sha:
            raise ContractError("V3.2.1 T7 state differs from its training receipt")
        expected_v32 = external_v32_grid_identity({seed: v32_grid[seed]})[str(seed)]
        if dict(source) != expected_v32:
            raise ContractError("V3.2.1 T7 is bound to another V3.2 controller")
        if dict(source_model_config) != v32_grid[seed]["model_config"]:
            raise ContractError("V3.2.1 T7 architecture differs from its V3.2 source")
        residual_scale = float(value.get("residual_scale", float("nan")))
        if not math.isfinite(residual_scale) or not math.isclose(
            residual_scale,
            float(v32_grid[seed]["residual_scale"]),
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            raise ContractError("V3.2.1 T7 residual scale differs from V3.2")
        result[seed] = {
            "path": str(path),
            "file_sha256": file_sha256(path),
            "state_sha256": state_sha,
            "external_v32_identity": dict(source),
            "source_model_config": dict(source_model_config),
            "residual_scale": residual_scale,
            "reader_id": str(value["reader_id"]),
            "parameter_count": sum(int(tensor.numel()) for tensor in state.values()),
        }
    return result


def external_v321_grid_identity(grid: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    keys = (
        "file_sha256",
        "state_sha256",
        "external_v32_identity",
        "source_model_config",
        "residual_scale",
        "reader_id",
        "parameter_count",
    )
    return {str(seed): {key: value[key] for key in keys} for seed, value in sorted(grid.items())}


_V322_GATE_THRESHOLDS = {
    "fresh_twin_both_correct": 0.5,
    "primary_cycle_aware_gain": 0.0,
    "oracle_headroom": 0.0,
    "recovery_ratio": 0.5,
    "opposite_directional_flip": 0.5,
    "oracle_directional_flip_ceiling": 0.5,
    "same_color_donor_minus_uniform": 0.0,
    "oracle_pair_routing_goal_reach": 0.5,
}


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _sha256_text(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_v322_qualified_score(
    score: Mapping[str, Any], *, expected_seeds: set[int]
) -> dict[str, Any]:
    """Recompute the V3.2.2 gate/status logic from its frozen report fields."""

    metric_keys = set(_V322_GATE_THRESHOLDS)
    full_keys = {"source_readout_gate", *metric_keys}
    full = score.get("full_data_passes")
    metrics = score.get("qualification_metrics")
    loso = score.get("leave_one_seed_out")
    if (
        not isinstance(full, Mapping)
        or set(full) != full_keys
        or not isinstance(metrics, Mapping)
        or set(metrics) != metric_keys
        or not isinstance(loso, Mapping)
        or set(loso) != {str(seed) for seed in expected_seeds}
        or score.get("root_units") != 128
        or score.get("donor_dyad_units") != 64
    ):
        raise ContractError("V3.2.2 qualification gate grid is incomplete")
    if full.get("source_readout_gate") is not True:
        raise ContractError("V3.2.2 source reader gate did not pass")

    metric_passes: dict[str, bool] = {}
    for key, threshold in _V322_GATE_THRESHOLDS.items():
        metric = metrics[key]
        expected_fields = (
            {"estimate", "ci95", "numerator", "denominator", "invalid_count", "units"}
            if key == "recovery_ratio"
            else {"estimate", "ci95", "units"}
        )
        if not isinstance(metric, Mapping) or set(metric) != expected_fields:
            raise ContractError(f"V3.2.2 {key} metric schema differs")
        ci = metric.get("ci95")
        expected_units = 64 if key == "same_color_donor_minus_uniform" else 128
        if (
            not _finite_number(metric.get("estimate"))
            or not isinstance(ci, list)
            or len(ci) != 2
            or not all(_finite_number(value) for value in ci)
            or float(ci[0]) > float(ci[1])
            or metric.get("units") != expected_units
        ):
            raise ContractError(f"V3.2.2 {key} metric values are invalid")
        if key == "recovery_ratio" and (
            not _finite_number(metric.get("numerator"))
            or not _finite_number(metric.get("denominator"))
            or float(metric["denominator"]) <= 0.0
            or not isinstance(metric.get("invalid_count"), int)
            or isinstance(metric.get("invalid_count"), bool)
            or int(metric["invalid_count"]) < 0
        ):
            raise ContractError("V3.2.2 recovery metric values are invalid")
        passed = float(ci[0]) > threshold
        if full.get(key) is not passed:
            raise ContractError(f"V3.2.2 {key} pass flag contradicts its CI")
        metric_passes[key] = passed

    loso_all: dict[str, bool] = {}
    for seed in sorted(expected_seeds):
        item = loso[str(seed)]
        if not isinstance(item, Mapping) or set(item) != {"estimates", "passes", "all_pass"}:
            raise ContractError("V3.2.2 leave-one-seed-out schema differs")
        estimates, passes = item.get("estimates"), item.get("passes")
        if (
            not isinstance(estimates, Mapping)
            or set(estimates) != metric_keys
            or not isinstance(passes, Mapping)
            or set(passes) != metric_keys
        ):
            raise ContractError("V3.2.2 leave-one-seed-out gate grid is incomplete")
        expected_passes: dict[str, bool] = {}
        for key, threshold in _V322_GATE_THRESHOLDS.items():
            estimate = estimates[key]
            passed = _finite_number(estimate) and float(estimate) > threshold
            if passes.get(key) is not passed:
                raise ContractError(f"V3.2.2 LOSO {key} flag contradicts its estimate")
            expected_passes[key] = passed
        all_pass = all(expected_passes.values())
        if item.get("all_pass") is not all_pass:
            raise ContractError("V3.2.2 leave-one-seed-out aggregate contradicts its gates")
        loso_all[str(seed)] = all_pass

    loso_pass = all(loso_all.values())
    if score.get("leave_one_seed_out_pass") is not loso_pass:
        raise ContractError("V3.2.2 leave-one-seed-out summary is inconsistent")
    qualified = bool(all(value is True for value in full.values()) and loso_pass)
    readout_ok = bool(
        full["source_readout_gate"]
        and full["fresh_twin_both_correct"]
        and all(
            bool(loso[str(seed)]["passes"]["fresh_twin_both_correct"]) for seed in expected_seeds
        )
    )
    primary_ok = bool(
        full["primary_cycle_aware_gain"]
        and all(
            bool(loso[str(seed)]["passes"]["primary_cycle_aware_gain"]) for seed in expected_seeds
        )
    )
    status = (
        "reader_distribution_shift_no_go"
        if not readout_ok
        else "controller_no_gain"
        if not primary_ok
        else "downstream_no_go"
        if not qualified
        else "cycle_aware_controller_qualified_for_v3_3"
    )
    if score.get("qualified") is not qualified or score.get("status") != status:
        raise ContractError("V3.2.2 final status contradicts its registered gates")
    if not qualified:
        raise ContractError("V3.2.2 did not qualify the V3.3 source interface")
    return {
        "full_data_passes": dict(full),
        "leave_one_seed_out_pass": loso_pass,
        "status": status,
        "qualified": qualified,
    }


def validate_v322_source_binding(
    report: Mapping[str, Any],
    *,
    score: Mapping[str, Any],
    expected_seeds: set[int],
    expected_reader_files: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Recompute the upstream V3.2.1 readout gate embedded by V3.2.2."""

    source = report.get("source_binding")
    expected_fields = {
        "selection_receipt_sha256",
        "source_confirmation_report",
        "source_confirmation_report_sha256",
        "winner_reader_id",
        "winner_checkpoint_sha256",
        "source_readout_gate",
        "recomputed_twin_both_correct",
        "recomputed_leave_one_seed_out",
    }
    if not isinstance(source, Mapping) or set(source) != expected_fields:
        raise ContractError("V3.2.2 source readout binding is incomplete")
    winner_files = source.get("winner_checkpoint_sha256")
    twin = source.get("recomputed_twin_both_correct")
    loso = source.get("recomputed_leave_one_seed_out")
    expected_relative_paths = {f"t7_repaired/seed_{seed}.pt" for seed in expected_seeds}
    if (
        source.get("winner_reader_id") != "t7_repaired"
        or source.get("source_readout_gate") is not True
        or score.get("full_data_passes", {}).get("source_readout_gate") is not True
        or not _sha256_text(source.get("selection_receipt_sha256"))
        or not isinstance(source.get("source_confirmation_report"), str)
        or not source.get("source_confirmation_report")
        or not _sha256_text(source.get("source_confirmation_report_sha256"))
        or not isinstance(winner_files, Mapping)
        or set(winner_files) != expected_relative_paths
        or not all(_sha256_text(value) for value in winner_files.values())
        or not isinstance(twin, Mapping)
        or set(twin) != {"estimate", "ci95", "units"}
        or not _finite_number(twin.get("estimate"))
        or not isinstance(twin.get("ci95"), list)
        or len(twin["ci95"]) != 2
        or not all(_finite_number(value) for value in twin["ci95"])
        or float(twin["ci95"][0]) > float(twin["ci95"][1])
        or float(twin["ci95"][0]) <= 0.5
        or twin.get("units") != 128
        or not isinstance(loso, Mapping)
        or set(loso) != {str(seed) for seed in expected_seeds}
        or not all(_finite_number(value) and float(value) > 0.5 for value in loso.values())
    ):
        raise ContractError("V3.2.2 source readout gate does not recompute as qualified")
    if expected_reader_files is not None and dict(winner_files) != dict(expected_reader_files):
        raise ContractError("V3.2.2 source readout gate is bound to another reader grid")
    return {
        "source_readout_gate": True,
        "winner_reader_id": "t7_repaired",
        "winner_checkpoint_sha256": dict(winner_files),
        "recomputed_twin_both_correct": dict(twin),
        "recomputed_leave_one_seed_out": dict(loso),
    }


def v322_qualification_identity(
    report_path: str | Path,
    config: Mapping[str, Any],
    *,
    reader_grid: Mapping[int, Mapping[str, Any]],
    v32_grid: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    """Require the actual qualified V3.2.2 report bound to these exact grids."""

    path = Path(report_path)
    if not path.is_file():
        raise ContractError("missing frozen V3.2.2 final report")
    value = json.loads(path.read_text(encoding="utf-8"))
    binding = _source_binding(config, "qualification_v3_2_2")
    score = value.get("score") if isinstance(value, Mapping) else None
    receipts = value.get("model_receipts") if isinstance(value, Mapping) else None
    before = value.get("frozen_state_before") if isinstance(value, Mapping) else None
    after = value.get("frozen_state_after") if isinstance(value, Mapping) else None
    if (
        binding.get("required_winner_reader") != "t7_repaired"
        or binding.get("required_controller") != "cycle_aware"
        or value.get("protocol_id") != binding["source_protocol_id"]
        or value.get("scientific_config_sha256") != binding["source_scientific_config_sha256"]
        or value.get("winner_reader_id") != "t7_repaired"
        or not isinstance(score, Mapping)
        or score.get("status") != binding["required_status"]
        or score.get("qualified") is not binding["required_qualified"]
        or not isinstance(receipts, Mapping)
        or not isinstance(before, Mapping)
        or before != after
    ):
        raise ContractError("V3.2.2 report is not the required frozen qualified result")
    expected_seeds = {int(seed) for seed in config["training"]["seeds"]}
    validated_score = validate_v322_qualified_score(score, expected_seeds=expected_seeds)
    reader_template = str(
        _source_binding(config, "reader_v3_2_1")["reader_checkpoint_relative_template"]
    )
    expected_reader_files = {
        reader_template.format(seed=seed): str(reader_grid[seed]["file_sha256"])
        for seed in expected_seeds
    }
    validated_source = validate_v322_source_binding(
        value,
        score=score,
        expected_seeds=expected_seeds,
        expected_reader_files=expected_reader_files,
    )
    if {int(seed) for seed in receipts} != expected_seeds:
        raise ContractError("V3.2.2 model receipt seed grid differs")
    for seed in sorted(expected_seeds):
        receipt = receipts.get(str(seed))
        reader = receipt.get("reader") if isinstance(receipt, Mapping) else None
        controller = receipt.get("controller_v3_2") if isinstance(receipt, Mapping) else None
        expected_reader = reader_grid[seed]
        expected_controller = external_v32_grid_identity({seed: v32_grid[seed]})[str(seed)]
        if not isinstance(reader, Mapping) or not isinstance(controller, Mapping):
            raise ContractError("V3.2.2 model receipt is incomplete")
        expected_reader_receipt = {
            key: expected_reader[key]
            for key in (
                "file_sha256",
                "state_sha256",
                "external_v32_identity",
                "source_model_config",
                "residual_scale",
                "parameter_count",
            )
        }
        report_reader_receipt = {key: item for key, item in reader.items() if key != "path"}
        if (
            report_reader_receipt != expected_reader_receipt
            or dict(controller) != expected_controller
        ):
            raise ContractError("V3.2.2 report is bound to another upstream model grid")
        expected_frozen = {
            f"reader:{seed}": expected_reader["state_sha256"],
            f"predictor:{seed}": expected_controller["state_sha256"]["predictor"],
            f"dual_value:{seed}": expected_controller["state_sha256"]["dual_value"],
        }
        if any(before.get(key) != digest for key, digest in expected_frozen.items()):
            raise ContractError("V3.2.2 frozen hashes differ from its model receipts")
    expected_frozen_keys = {
        f"{module}:{seed}"
        for seed in expected_seeds
        for module in ("reader", "predictor", "dual_value")
    }
    if set(before) != expected_frozen_keys:
        raise ContractError("V3.2.2 frozen-state grid is incomplete")
    return {
        "file_sha256": file_sha256(path),
        "protocol_id": value["protocol_id"],
        "scientific_config_sha256": value["scientific_config_sha256"],
        "status": score["status"],
        "qualified": True,
        "required_controller": binding["required_controller"],
        "validated_score": validated_score,
        "validated_source_readout": validated_source,
    }


def checkpoint_grid_sha256(checkpoint_dir: str | Path, config: Mapping[str, Any]) -> dict[str, str]:
    directory = Path(checkpoint_dir)
    expected = {f"seed_{int(seed)}.pt" for seed in config["training"]["seeds"]}
    observed = {path.name for path in directory.glob("seed_*.pt")}
    if observed != expected:
        raise ContractError("V3.3 checkpoint seed grid differs")
    return {name: file_sha256(directory / name) for name in sorted(expected)}


def _latent_set_sha256(frames: list[tuple[str, Path]], root: Path) -> str:
    digest, latent_root = hashlib.sha256(), data_paths(root)["latents"]
    for identity, _path in frames:
        digest.update(identity.encode())
        digest.update(file_sha256(latent_root / f"{identity}.npy").encode())
    return digest.hexdigest()


def cache_latents(
    *,
    factory_spec: str,
    source_root: str | Path,
    checkpoint_path: str | Path,
    device: str,
    batch_size: int,
    reader_checkpoint_dir: str | Path,
    v32_checkpoint_dir: str | Path,
    v322_final_report: str | Path,
    splits: Iterable[str] = ("train", "selection"),
    checkpoint_dir: str | Path | None = None,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config, requested = load_config(root / "config" / "experiment.json"), tuple(splits)
    if batch_size <= 0 or not requested or any(split not in SPLITS for split in requested):
        raise ContractError("invalid cache split or batch size")
    confirmation = requested == ("confirmation",)
    if "confirmation" in requested and not confirmation:
        raise ContractError("cache confirmation separately after model freeze")
    if confirmation and checkpoint_dir is None:
        raise ContractError("confirmation cache requires the frozen V3.3 grid")
    verify_data(
        base=root,
        splits=("train", "selection", "confirmation") if confirmation else requested,
    )
    checkpoint = Path(checkpoint_path)
    if file_sha256(checkpoint) != config["encoder"]["checkpoint_sha256"]:
        raise ContractError("V-JEPA checkpoint differs")
    if _git_head(Path(source_root)) != config["encoder"]["source_commit"]:
        raise ContractError("V-JEPA source commit differs")
    feature_contract = {
        key: config["encoder"][key]
        for key in (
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
        )
    }
    feature_contract["cache_dtype"] = "float16"
    model_grid = checkpoint_grid_sha256(checkpoint_dir, config) if confirmation else None
    full_v32_grid = external_v32_grid(v32_checkpoint_dir, config)
    full_reader_grid = external_v321_grid(
        reader_checkpoint_dir,
        config,
        v32_grid=full_v32_grid,
    )
    v32_grid = external_v32_grid_identity(full_v32_grid)
    reader_grid = external_v321_grid_identity(full_reader_grid)
    v322_identity = v322_qualification_identity(
        v322_final_report,
        config,
        reader_grid=full_reader_grid,
        v32_grid=full_v32_grid,
    )
    source_bindings = {
        "reader_v3_2_1_grid": reader_grid,
        "controller_v3_2_grid": v32_grid,
        "qualification_v3_2_2": v322_identity,
    }
    prior_feature = encoder_feature_identity({"feature_contract": feature_contract})
    if any(
        identity["encoder_feature_identity"] != prior_feature for identity in full_v32_grid.values()
    ):
        raise ContractError("V3.3 latent encoder differs from the frozen V3.2 grid")
    if confirmation:
        prior = require_latent_receipt(("train", "selection"), base=root)
        if (
            prior["factory"] != factory_spec
            or prior["feature_contract"] != feature_contract
            or prior.get("source_bindings") != source_bindings
        ):
            raise ContractError("confirmation encoder differs from train/selection")
    encoder = load_encoder_factory(factory_spec)(
        config=config["encoder"],
        source_root=Path(source_root),
        checkpoint_path=checkpoint,
        device=device,
    )
    if not callable(encoder):
        raise ContractError("encoder factory must return callable")
    paths, frames = data_paths(root), iter_frame_paths(requested, base=root)
    paths["latents"].mkdir(parents=True, exist_ok=True)
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        if any(file_sha256(path) != identity for identity, path in batch):
            raise ContractError("frame content differs from identity")
        values = validate_latents(encoder([path for _, path in batch]), batch=len(batch))
        for (identity, _path), latent in zip(batch, values, strict=True):
            with (paths["latents"] / f"{identity}.npy").open("wb") as handle:
                np.save(handle, latent, allow_pickle=False)
    receipt = {
        "protocol_id": config["protocol_id"],
        "splits": list(requested),
        "unique_frames": len(frames),
        "frame_set_sha256": hashlib.sha256(
            "\n".join(identity for identity, _path in frames).encode()
        ).hexdigest(),
        "latent_set_sha256": _latent_set_sha256(frames, root),
        "factory": factory_spec,
        "feature_contract": feature_contract,
        "checkpoint_grid_sha256": model_grid,
        "source_bindings": source_bindings,
        "scientific_config_sha256": scientific_config_sha256(config),
        "device_record": device,
    }
    destination = paths["audits"] / f"latent_cache_{'_'.join(requested)}.json"
    if confirmation and destination.exists() and json.loads(destination.read_text()) != receipt:
        raise ContractError("confirmation cache was already opened with another binding")
    write_json(destination, receipt)
    return receipt


def load_latent(identity: str, *, base: Path | None = None) -> np.ndarray:
    root = experiment_root() if base is None else Path(base)
    value = np.load(data_paths(root)["latents"] / f"{identity}.npy", allow_pickle=False)
    if value.shape != FEATURE_SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ContractError(f"invalid latent cache entry: {identity}")
    return value


def require_latent_receipt(splits: Iterable[str], *, base: Path | None = None) -> dict[str, Any]:
    root, requested = (experiment_root() if base is None else Path(base)), tuple(splits)
    path = data_paths(root)["audits"] / f"latent_cache_{'_'.join(requested)}.json"
    if not path.is_file():
        raise ContractError("missing latent receipt")
    receipt = json.loads(path.read_text())
    config = load_config(root / "config" / "experiment.json")
    frames = iter_frame_paths(requested, base=root)
    expected_digest = hashlib.sha256(
        "\n".join(identity for identity, _path in frames).encode()
    ).hexdigest()
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("splits") != list(requested)
        or receipt.get("frame_set_sha256") != expected_digest
        or receipt.get("scientific_config_sha256") != scientific_config_sha256(config)
        or not isinstance(receipt.get("source_bindings"), Mapping)
        or set(receipt["source_bindings"])
        != {
            "reader_v3_2_1_grid",
            "controller_v3_2_grid",
            "qualification_v3_2_2",
        }
    ):
        raise ContractError("latent receipt identity differs")
    for identity, _path in frames:
        load_latent(identity, base=root)
    if receipt.get("latent_set_sha256") != _latent_set_sha256(frames, root):
        raise ContractError("latent content differs from receipt")
    if requested == ("confirmation",):
        prior = require_latent_receipt(("train", "selection"), base=root)
        if (
            receipt.get("factory") != prior.get("factory")
            or receipt.get("feature_contract") != prior.get("feature_contract")
            or receipt.get("source_bindings") != prior.get("source_bindings")
        ):
            raise ContractError("confirmation encoder/config differs")
    return receipt


def create_vjepa_encoder(
    *, config: dict[str, Any], source_root: Path, checkpoint_path: Path, device: str
) -> Callable[[list[Path]], np.ndarray]:
    """Reference V-JEPA 2.1 loader; a server may adapt only this backend."""

    import sys

    import torch
    from PIL import Image
    from torch.nn import functional
    from torchvision import transforms

    source = str(source_root.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    from app.vjepa_2_1.models import vision_transformer as vm

    model = vm.vit_base(
        patch_size=16,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=2,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        n_output_distillation=1,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    key = str(config["checkpoint_key"])
    if key not in checkpoint:
        raise ContractError(f"checkpoint lacks {key}")
    state = {
        name.replace("module.", "").replace("backbone.", ""): value
        for name, value in checkpoint[key].items()
    }
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ContractError("V-JEPA weights did not load strictly")
    torch_device = torch.device(device)
    model.eval().to(torch_device).requires_grad_(False)
    transform = transforms.Compose(
        [
            transforms.Resize(384, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    def encode(paths: list[Path]) -> np.ndarray:
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        with torch.inference_mode():
            latent = model(torch.stack(images).unsqueeze(2).to(torch_device))
            if tuple(latent.shape[1:]) != (576, 768):
                raise ContractError(f"native encoder output differs: {tuple(latent.shape)}")
            spatial = latent.float().reshape(-1, 24, 24, 768).permute(0, 3, 1, 2)
            return (
                functional.adaptive_avg_pool2d(spatial, (7, 7))
                .permute(0, 2, 3, 1)
                .reshape(-1, 49, 768)
                .cpu()
                .numpy()
            )

    return encode
