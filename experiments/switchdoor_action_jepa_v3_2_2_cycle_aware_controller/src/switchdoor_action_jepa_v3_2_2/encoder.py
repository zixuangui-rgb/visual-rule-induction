from __future__ import annotations

import hashlib
import importlib
import json
import math
import subprocess
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .config import EVALUATION_SEEDS, ContractError, experiment_root, load_config, write_json
from .data import POOLED_SHAPE, data_paths, iter_frame_paths, load_latent, verify_data

NATIVE_SHAPE = (576, 768)
SOURCE_READER_IDS = ("t7_repaired", "l7", "l24")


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


def _state_dict_sha256(state: Mapping[str, Any]) -> str:
    import torch

    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ContractError("checkpoint state contains a non-tensor value")
        tensor = value.detach().cpu().contiguous()
        if (torch.is_floating_point(tensor) or torch.is_complex(tensor)) and not bool(
            torch.isfinite(tensor).all()
        ):
            raise ContractError("checkpoint state contains a non-finite tensor")
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise ContractError("V-JEPA source root is not a readable Git checkout") from error


def load_encoder_factory(spec: str) -> Callable[..., Any]:
    try:
        module_name, function_name = spec.split(":", 1)
        factory = getattr(importlib.import_module(module_name), function_name)
    except (ValueError, ImportError, AttributeError) as error:
        raise ContractError("encoder factory must be importable as module:function") from error
    if not callable(factory):
        raise ContractError("encoder factory is not callable")
    return factory


def _pool_native(native: np.ndarray) -> np.ndarray:
    import torch
    from torch.nn import functional

    tensor = torch.as_tensor(native, dtype=torch.float32)
    spatial = tensor.reshape(-1, 24, 24, 768).permute(0, 3, 1, 2)
    return (
        functional.adaptive_avg_pool2d(spatial, (7, 7))
        .permute(0, 2, 3, 1)
        .reshape(-1, *POOLED_SHAPE)
        .cpu()
        .numpy()
    )


def validate_pooled(value: Any, *, batch: int) -> np.ndarray:
    if isinstance(value, Mapping):
        pooled = value.get("tokens_7x7", value.get("pooled"))
        native = value.get("tokens_24x24", value.get("native"))
    else:
        pooled, native = value, None
    array = None if pooled is None else np.asarray(pooled)
    if array is not None and array.shape == (batch, *NATIVE_SHAPE):
        native, array = array, None
    if array is None:
        native_array = np.asarray(native)
        if native_array.shape != (batch, *NATIVE_SHAPE):
            raise ContractError("encoder must emit [B,49,768] pooled or [B,576,768] native tokens")
        if (
            not np.issubdtype(native_array.dtype, np.floating)
            or not np.isfinite(native_array).all()
        ):
            raise ContractError("native encoder output is invalid")
        array = _pool_native(native_array)
    if array.shape != (batch, *POOLED_SHAPE) or not np.issubdtype(array.dtype, np.floating):
        raise ContractError(f"pooled encoder output must be [B,49,768], got {array.shape}")
    if not np.isfinite(array).all():
        raise ContractError("pooled encoder output is non-finite")
    cached = array.astype(np.float16)
    if not np.isfinite(cached).all():
        raise ContractError("encoder output overflows float16 cache")
    return cached


def _reader_checkpoint_grid(
    checkpoint_dir: str | Path, config: Mapping[str, Any]
) -> dict[str, str]:
    import torch

    directory = Path(checkpoint_dir)
    binding = config["source_bindings"]["reader_v3_2_1"]
    expected = {
        str(binding["reader_checkpoint_relative_template"]).format(seed=seed)
        for seed in EVALUATION_SEEDS
    }
    identities: dict[str, str] = {}
    for relative in sorted(expected):
        reader_id = str(binding["required_selection_winner"])
        seed = int(Path(relative).stem.removeprefix("seed_"))
        path = directory / relative
        if not path.is_file():
            raise ContractError(f"missing V3.2.1 winner checkpoint: {relative}")
        value = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(value, Mapping):
            raise ContractError(f"V3.2.1 reader checkpoint is not a mapping: {relative}")
        if (
            value.get("checkpoint_schema") != binding["required_checkpoint_schema"]
            or value.get("protocol_id") != binding["source_protocol_id"]
            or value.get("scientific_config_sha256") != binding["source_scientific_config_sha256"]
            or value.get("reader_id") != reader_id
            or int(value.get("seed", -1)) != seed
        ):
            raise ContractError(f"V3.2.1 reader checkpoint identity differs: {relative}")
        state = value.get("reader")
        training = value.get("training_receipt")
        if not isinstance(state, Mapping) or not state or not isinstance(training, Mapping):
            raise ContractError("V3.2.1 reader checkpoint lacks state or training receipt")
        if training.get("final_state_sha256") != _state_dict_sha256(state):
            raise ContractError("V3.2.1 reader state differs from its training receipt")
        identities[relative] = file_sha256(path)
    return identities


def _selection_identity(
    path: str | Path,
    *,
    checkpoint_grid: Mapping[str, str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ContractError("missing frozen V3.2.1 selection receipt")
    value = json.loads(source.read_text(encoding="utf-8"))
    binding = config["source_bindings"]["reader_v3_2_1"]
    if (
        value.get("protocol_id") != binding["source_protocol_id"]
        or value.get("scientific_config_sha256") != binding["source_scientific_config_sha256"]
        or value.get("split") != "selection"
        or value.get("winner_reader_id") != binding["required_selection_winner"]
    ):
        raise ContractError("V3.2.1 selection receipt identity differs")
    recorded_grid = value.get("checkpoint_grid_sha256")
    expected_recorded = {
        f"{reader_id}/seed_{seed}.pt"
        for reader_id in SOURCE_READER_IDS
        for seed in EVALUATION_SEEDS
    }
    if (
        not isinstance(recorded_grid, Mapping)
        or set(recorded_grid) != expected_recorded
        or any(
            recorded_grid.get(relative) != digest for relative, digest in checkpoint_grid.items()
        )
    ):
        raise ContractError("selection receipt is not bound to the supplied T7 winner grid")
    rows = value.get("classification_rows")
    scores = value.get("reader_scores")
    if not isinstance(rows, list) or not isinstance(scores, Mapping):
        raise ContractError("selection receipt lacks raw rows or reader scores")
    by_reader_root: dict[str, dict[str, list[float]]] = {
        reader_id: defaultdict(list) for reader_id in SOURCE_READER_IDS
    }
    identity_grid: set[tuple[str, int, str, str]] = set()
    for row in rows:
        try:
            reader_id = str(row["reader_id"])
            seed = int(row["seed"])
            root_id = str(row["root_id"])
            target = str(row["target_color"])
            ce = float(row["cross_entropy"])
        except (KeyError, TypeError, ValueError) as error:
            raise ContractError("selection classification row is invalid") from error
        if (
            reader_id not in SOURCE_READER_IDS
            or seed not in EVALUATION_SEEDS
            or target not in ("green", "blue")
            or not math.isfinite(ce)
        ):
            raise ContractError("selection classification row lies outside the registered grid")
        key = (reader_id, seed, root_id, target)
        if key in identity_grid:
            raise ContractError("selection classification grid contains duplicates")
        identity_grid.add(key)
        by_reader_root[reader_id][root_id].append(ce)
    root_sets = [
        {root for _reader, _seed, root, _target in identity_grid if _reader == reader}
        for reader in SOURCE_READER_IDS
    ]
    if not root_sets[0] or any(roots != root_sets[0] for roots in root_sets[1:]):
        raise ContractError("selection readers do not share one root bank")
    expected_rows = len(SOURCE_READER_IDS) * len(EVALUATION_SEEDS) * len(root_sets[0]) * 2
    if len(identity_grid) != expected_rows:
        raise ContractError("selection classification grid is incomplete")
    derived: dict[str, float] = {}
    for reader_id, roots in by_reader_root.items():
        if any(len(values) != 2 * len(EVALUATION_SEEDS) for values in roots.values()):
            raise ContractError("selection root aggregation is incomplete")
        derived[reader_id] = float(np.mean([np.mean(values) for values in roots.values()]))
    if dict(scores) != derived:
        raise ContractError("selection reader scores cannot be reproduced")
    best = min(derived.values())
    winner = next(reader for reader in SOURCE_READER_IDS if derived[reader] == best)
    if winner != binding["required_selection_winner"]:
        raise ContractError("selection winner cannot be reproduced")
    return {
        "file_sha256": file_sha256(source),
        "winner_reader_id": winner,
        "winner_checkpoint_grid_sha256": dict(checkpoint_grid),
        "recorded_full_grid_sha256": hashlib.sha256(
            json.dumps(recorded_grid, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def _source_twin_values(
    rows: list[Mapping[str, Any]], *, include_seeds: set[int]
) -> tuple[list[str], np.ndarray]:
    pairs: dict[tuple[str, int], dict[str, bool]] = defaultdict(dict)
    for row in rows:
        seed = int(row["seed"])
        if seed not in include_seeds:
            continue
        key = (str(row["root_id"]), seed)
        target = str(row["target_color"])
        if target in pairs[key]:
            raise ContractError("source confirmation classification contains a duplicate twin cell")
        if not isinstance(row.get("correct"), bool):
            raise ContractError("source confirmation correct flag is not boolean")
        pairs[key][target] = bool(row["correct"])
    if not pairs or any(set(pair) != {"green", "blue"} for pair in pairs.values()):
        raise ContractError("source confirmation classification lost a target twin")
    by_root: dict[str, list[float]] = defaultdict(list)
    for (root, _seed), pair in pairs.items():
        by_root[root].append(float(pair["green"] and pair["blue"]))
    if any(len(values) != len(include_seeds) for values in by_root.values()):
        raise ContractError("source twin statistic lost a seed")
    roots = sorted(by_root)
    return roots, np.asarray([np.mean(by_root[root]) for root in roots], dtype=np.float64)


def _source_readout_evidence(value: Mapping[str, Any], *, winner: str) -> dict[str, Any]:
    raw_rows = value.get("classification_rows")
    if not isinstance(raw_rows, list) or any(not isinstance(row, Mapping) for row in raw_rows):
        raise ContractError("V3.2.1 confirmation report lacks raw classification rows")
    rows = [row for row in raw_rows if row.get("reader_id") == winner]
    roots = sorted({str(row.get("root_id")) for row in rows})
    expected_grid = {
        (seed, root, target)
        for seed in EVALUATION_SEEDS
        for root in roots
        for target in ("green", "blue")
    }
    try:
        observed_grid = {
            (int(row["seed"]), str(row["root_id"]), str(row["target_color"])) for row in rows
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ContractError("source confirmation classification identity is invalid") from error
    if len(roots) != 128 or observed_grid != expected_grid or len(rows) != len(observed_grid):
        raise ContractError("source T7 confirmation grid must be exactly 5x128x2")
    all_seeds = set(EVALUATION_SEEDS)
    ordered, values = _source_twin_values(rows, include_seeds=all_seeds)
    if ordered != roots:
        raise ContractError("source confirmation root aggregation is misaligned")
    indices = np.random.default_rng(2026081791).integers(0, len(roots), size=(5000, len(roots)))
    draws = values[indices].mean(axis=1)
    summary = {
        "estimate": float(values.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "units": len(roots),
    }
    score = value.get("score")
    recorded = (
        score.get("qualification_metrics", {}).get("twin_both_correct")
        if isinstance(score, Mapping)
        else None
    )
    if recorded != summary:
        raise ContractError("source twin summary cannot be reproduced from classification rows")
    loso: dict[str, float] = {}
    recorded_loso = score.get("leave_one_seed_out") if isinstance(score, Mapping) else None
    if not isinstance(recorded_loso, Mapping):
        raise ContractError("source confirmation report lacks leave-one-seed-out evidence")
    for omitted in EVALUATION_SEEDS:
        included = all_seeds - {omitted}
        loso_roots, loso_values = _source_twin_values(rows, include_seeds=included)
        if loso_roots != roots:
            raise ContractError("source LOSO root aggregation is misaligned")
        estimate = float(loso_values.mean())
        row = recorded_loso.get(str(omitted))
        estimates = row.get("estimates") if isinstance(row, Mapping) else None
        passes = row.get("passes") if isinstance(row, Mapping) else None
        if (
            not isinstance(estimates, Mapping)
            or not isinstance(passes, Mapping)
            or estimates.get("twin_both_correct") != estimate
            or passes.get("twin_both_correct") is not (estimate > 0.5)
        ):
            raise ContractError("source LOSO readout result cannot be reproduced")
        loso[str(omitted)] = estimate
    if summary["ci95"][0] <= 0.5 or any(estimate <= 0.5 for estimate in loso.values()):
        raise ContractError("V3.2.1 source readout gate is not satisfied")
    return {"twin_both_correct": summary, "leave_one_seed_out": loso}


def _source_confirmation_identity(
    path: str | Path,
    *,
    selection_sha256: str,
    checkpoint_grid: Mapping[str, str],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ContractError("missing frozen V3.2.1 confirmation report")
    value = json.loads(source.read_text(encoding="utf-8"))
    binding = config["source_bindings"]["reader_v3_2_1"]
    score = value.get("score")
    if (
        value.get("protocol_id") != binding["source_protocol_id"]
        or value.get("scientific_config_sha256") != binding["source_scientific_config_sha256"]
        or value.get("winner_reader_id") != binding["required_selection_winner"]
        or value.get("selection_receipt_sha256") != selection_sha256
        or not isinstance(score, Mapping)
        or value.get("frozen_state_before") != value.get("frozen_state_after")
    ):
        raise ContractError("V3.2.1 confirmation report identity or freeze differs")
    evidence = _source_readout_evidence(value, winner=str(binding["required_selection_winner"]))
    receipts = value.get("model_receipts")
    if not isinstance(receipts, Mapping):
        raise ContractError("V3.2.1 confirmation report lacks model receipts")
    for seed in EVALUATION_SEEDS:
        seed_receipt = receipts.get(str(seed))
        readers = seed_receipt.get("readers") if isinstance(seed_receipt, Mapping) else None
        if not isinstance(readers, Mapping):
            raise ContractError("V3.2.1 confirmation reader receipts are incomplete")
        reader_id = str(binding["required_selection_winner"])
        expected = checkpoint_grid[f"{reader_id}/seed_{seed}.pt"]
        if readers.get(reader_id, {}).get("file_sha256") != expected:
            raise ContractError("V3.2.1 report is bound to another T7 winner grid")
    return {
        "file_sha256": file_sha256(source),
        "twin_both_correct": evidence["twin_both_correct"],
        "leave_one_seed_out": evidence["leave_one_seed_out"],
    }


def external_v32_grid(
    checkpoint_dir: str | Path, config: Mapping[str, Any]
) -> dict[int, dict[str, Any]]:
    import torch

    binding = config["source_bindings"]["controller_v3_2"]
    directory = Path(checkpoint_dir)
    result: dict[int, dict[str, Any]] = {}
    common_encoder: Any = None
    for seed in EVALUATION_SEEDS:
        relative = str(binding["checkpoint_relative_template"]).format(seed=seed)
        path = directory / relative
        if not path.is_file():
            raise ContractError(f"missing external V3.2 checkpoint: {relative}")
        value = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(value, Mapping):
            raise ContractError(f"external V3.2 checkpoint is not a mapping: {relative}")
        if (
            value.get("checkpoint_schema") != binding["required_checkpoint_schema"]
            or value.get("protocol_id") != binding["source_protocol_id"]
            or value.get("scientific_config_sha256") != binding["source_scientific_config_sha256"]
            or int(value.get("seed", -1)) != seed
        ):
            raise ContractError(f"external V3.2 identity differs for seed {seed}")
        predictor, dual_value = value.get("predictor"), value.get("dual_value")
        if not isinstance(predictor, Mapping) or not isinstance(dual_value, Mapping):
            raise ContractError("external V3.2 checkpoint lacks frozen controller states")
        predictor_sha = _state_dict_sha256(predictor)
        if value.get("external_predictor_identity_sha256") != predictor_sha:
            raise ContractError("external V3.2 predictor identity differs")
        encoder = value.get("encoder_identity")
        if not isinstance(encoder, Mapping):
            raise ContractError("external V3.2 checkpoint lacks encoder identity")
        if common_encoder is None:
            common_encoder = encoder
        elif encoder != common_encoder:
            raise ContractError("external V3.2 seeds use different encoders")
        feature = encoder.get("feature_contract")
        current = config["encoder"]
        if not isinstance(feature, Mapping) or not (
            feature.get("model_id") == current["model_id"]
            and feature.get("architecture") == current["architecture"]
            and feature.get("source_commit") == current["source_commit"]
            and feature.get("checkpoint_key") == current["checkpoint_key"]
            and feature.get("checkpoint_sha256") == current["checkpoint_sha256"]
            and feature.get("model_input_size") == current["model_input_size"]
            and feature.get("native_patch_grid") == [24, 24]
            and feature.get("pool_grid") == current["pooled_patch_grid"]
            and feature.get("output_shape") == current["pooled_output_shape"]
            and feature.get("cache_dtype") == current["cache_dtype"]
            and feature.get("frozen") is True
        ):
            raise ContractError("external V3.2 encoder feature contract differs")
        scale = float(value.get("residual_scale", float("nan")))
        if not math.isfinite(scale) or scale <= 0:
            raise ContractError("external V3.2 residual scale is invalid")
        result[seed] = {
            "file_sha256": file_sha256(path),
            "predictor_state_sha256": predictor_sha,
            "dual_value_state_sha256": _state_dict_sha256(dual_value),
            "encoder_identity": dict(encoder),
            "residual_scale": scale,
        }
    return result


def _latent_set_sha256(frames: list[tuple[str, Path]], root: Path) -> str:
    digest = hashlib.sha256()
    directory = data_paths(root)["latents_7x7"]
    for identity, _path in frames:
        digest.update(identity.encode())
        digest.update(file_sha256(directory / f"{identity}.npy").encode())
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
    selection_receipt: str | Path,
    source_confirmation_report: str | Path,
    base: Path | None = None,
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    config = load_config(root / "config" / "experiment.json")
    if batch_size <= 0:
        raise ContractError("batch_size must be positive")
    destination = data_paths(root)["audits"] / "latent_cache_confirmation.json"
    if destination.exists():
        raise ContractError("confirmation cache already exists; verify it instead of reopening")
    verify_data(base=root)
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise ContractError("missing frozen V-JEPA checkpoint")
    if file_sha256(checkpoint) != config["encoder"]["checkpoint_sha256"]:
        raise ContractError("V-JEPA checkpoint differs from the registered identity")
    if _git_head(Path(source_root)) != config["encoder"]["source_commit"]:
        raise ContractError("V-JEPA source commit differs")
    reader_grid = _reader_checkpoint_grid(reader_checkpoint_dir, config)
    selection = _selection_identity(selection_receipt, checkpoint_grid=reader_grid, config=config)
    source_confirmation = _source_confirmation_identity(
        source_confirmation_report,
        selection_sha256=selection["file_sha256"],
        checkpoint_grid=reader_grid,
        config=config,
    )
    v32_grid = external_v32_grid(v32_checkpoint_dir, config)
    for seed in EVALUATION_SEEDS:
        import torch

        relative = config["source_bindings"]["reader_v3_2_1"][
            "reader_checkpoint_relative_template"
        ].format(seed=seed)
        reader = torch.load(
            Path(reader_checkpoint_dir) / relative, map_location="cpu", weights_only=True
        )
        embedded = reader.get("external_v32_identity")
        if (
            not isinstance(embedded, Mapping)
            or embedded.get("file_sha256") != v32_grid[seed]["file_sha256"]
        ):
            raise ContractError("T7 reader and V3.2 controller grids are not seed-aligned")
    encoder = load_encoder_factory(factory_spec)(
        config=config["encoder"],
        source_root=Path(source_root),
        checkpoint_path=checkpoint,
        device=device,
    )
    if not callable(encoder):
        raise ContractError("encoder factory must return a callable")
    paths = data_paths(root)
    paths["latents_7x7"].mkdir(parents=True, exist_ok=True)
    frames = iter_frame_paths(base=root)
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        if any(file_sha256(path) != identity for identity, path in batch):
            raise ContractError("frame content differs from its identity")
        pooled = validate_pooled(encoder([path for _identity, path in batch]), batch=len(batch))
        for index, (identity, _path) in enumerate(batch):
            with (paths["latents_7x7"] / f"{identity}.npy").open("wb") as handle:
                np.save(handle, pooled[index], allow_pickle=False)
    observed = {path.stem for path in paths["latents_7x7"].glob("*.npy")}
    expected = {identity for identity, _path in frames}
    if observed != expected:
        raise ContractError("latent directory contains missing or stale entries")
    frame_set = hashlib.sha256(
        "\n".join(identity for identity, _path in frames).encode()
    ).hexdigest()
    receipt = {
        "protocol_id": config["protocol_id"],
        "split": "confirmation",
        "unique_frames": len(frames),
        "frame_set_sha256": frame_set,
        "latent_set_sha256": _latent_set_sha256(frames, root),
        "factory": factory_spec,
        "feature_contract": dict(config["encoder"]),
        "scientific_config_sha256": scientific_config_sha256(config),
        "vjepa_checkpoint_sha256": file_sha256(checkpoint),
        "reader_checkpoint_grid_sha256": reader_grid,
        "selection_receipt": selection,
        "source_confirmation_report": source_confirmation,
        "external_v32_grid": {
            str(seed): {key: value for key, value in row.items() if key != "encoder_identity"}
            for seed, row in v32_grid.items()
        },
        "device_record": device,
    }
    write_json(destination, receipt)
    return receipt


def require_latent_receipt(
    splits: tuple[str, ...] = ("confirmation",), *, base: Path | None = None
) -> dict[str, Any]:
    root = experiment_root() if base is None else Path(base)
    if tuple(splits) != ("confirmation",):
        raise ContractError("only the isolated confirmation cache exists")
    path = data_paths(root)["audits"] / "latent_cache_confirmation.json"
    if not path.is_file():
        raise ContractError("missing confirmation latent cache receipt")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    config = load_config(root / "config" / "experiment.json")
    verify_data(base=root)
    frames = iter_frame_paths(base=root)
    expected_frames = hashlib.sha256(
        "\n".join(identity for identity, _path in frames).encode()
    ).hexdigest()
    if (
        receipt.get("protocol_id") != config["protocol_id"]
        or receipt.get("split") != "confirmation"
        or receipt.get("unique_frames") != len(frames)
        or receipt.get("frame_set_sha256") != expected_frames
        or receipt.get("feature_contract") != config["encoder"]
        or receipt.get("scientific_config_sha256") != scientific_config_sha256(config)
        or receipt.get("vjepa_checkpoint_sha256") != config["encoder"]["checkpoint_sha256"]
        or not receipt.get("reader_checkpoint_grid_sha256")
        or not receipt.get("selection_receipt")
        or not receipt.get("source_confirmation_report")
        or set(receipt.get("external_v32_grid", {})) != {str(seed) for seed in EVALUATION_SEEDS}
    ):
        raise ContractError("latent receipt identity or frozen bindings differ")
    observed = {path.stem for path in data_paths(root)["latents_7x7"].glob("*.npy")}
    expected = {identity for identity, _path in frames}
    if observed != expected:
        raise ContractError("latent directory contains missing or stale entries")
    for identity, _path in frames:
        load_latent(identity, base=root)
    if receipt.get("latent_set_sha256") != _latent_set_sha256(frames, root):
        raise ContractError("latent cache content differs from receipt")
    return receipt


def create_vjepa_encoder(
    *,
    config: Mapping[str, Any],
    source_root: Path,
    checkpoint_path: Path,
    device: str,
) -> Callable[[list[Path]], dict[str, np.ndarray]]:
    """Reference V-JEPA loader; a server may adapt this backend without changing semantics."""

    import sys

    import torch
    from PIL import Image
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

    def encode(paths: list[Path]) -> dict[str, np.ndarray]:
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        with torch.inference_mode():
            latent = model(torch.stack(images).unsqueeze(2).to(torch_device))
        if tuple(latent.shape[1:]) != NATIVE_SHAPE:
            raise ContractError(f"native encoder output differs: {tuple(latent.shape)}")
        return {"tokens_7x7": _pool_native(latent.float().cpu().numpy())}

    return encode
