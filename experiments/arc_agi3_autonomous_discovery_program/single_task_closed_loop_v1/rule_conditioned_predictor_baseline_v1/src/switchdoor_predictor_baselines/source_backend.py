from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from .contracts import ContractError


@dataclass(frozen=True)
class _J2HData:
    frame_bank: Any
    support_before: Any
    support_after: Any
    q0: Any
    q1: Any
    q2: Any
    move_actions: list[str]
    root_ids: list[str]
    pair_pass_rows: Any
    pair_block_rows: Any
    pair_root_ids: list[str]


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{field} must be an object")
    return value


def _equal(actual: Any, expected: Any, field: str) -> None:
    if actual != expected:
        raise ContractError(
            f"{field} changed: expected {expected!r}, got {actual!r}"
        )


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(f"{field} must be a positive integer")
    return int(value)


def _nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{field} must be a non-negative integer")
    return int(value)


def _file_sha256(path: str | Path) -> str:
    source = Path(path)
    if not source.is_file():
        raise ContractError(f"required source file is missing: {source}")
    digest = hashlib.sha256()
    try:
        with source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ContractError(f"cannot hash source file: {source}") from exc
    return digest.hexdigest()


def _load_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSON source: {source}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"JSON source must be an object: {source}")
    return value


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    rows: list[dict[str, Any]] = []
    try:
        with source.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise ContractError(
                        f"blank JSONL row at {source}:{number}"
                    )
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ContractError(
                        f"JSON object required at {source}:{number}"
                    )
                rows.append(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSONL source: {source}") from exc
    if not rows:
        raise ContractError(f"JSONL source is empty: {source}")
    return rows


def _install_source(root: Path, package: str) -> Any:
    source = (root / "src").resolve()
    if not source.is_dir():
        raise ContractError(f"source package directory is missing: {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    try:
        module = importlib.import_module(package)
    except ImportError as exc:
        raise ContractError(f"cannot import frozen source package: {package}") from exc
    _require_module_source(module, root, package)
    return module


def _require_module_source(module: Any, root: Path, label: str) -> None:
    source = (root / "src").resolve()
    module_file = getattr(module, "__file__", None)
    if module_file is None or not Path(module_file).resolve().is_relative_to(source):
        raise ContractError(f"imported {label} from a different source root")


def _validate_fresh_execution(config: Mapping[str, Any]) -> None:
    _equal(
        config.get("protocol_status"),
        "FRESH_FORWARD_MEASUREMENT",
        "protocol status",
    )
    execution = _mapping(config.get("execution"), "execution")
    _equal(execution.get("parameter_updates"), 0, "parameter updates")
    for field in (
        "historical_evaluation_json_allowed",
        "historical_summary_allowed",
        "historical_reported_score_allowed",
        "checkpoint_or_seed_selection",
    ):
        _equal(execution.get(field), False, f"execution.{field}")


def _source_identity(
    root: Path,
    config: Mapping[str, Any],
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sources = _mapping(config.get("sources"), "sources")
    specification = _mapping(sources.get(label), f"sources.{label}")
    paths = {
        "config_sha256": root / "config/experiment.json",
        "scientific_freeze_sha256": root / "SCIENTIFIC_FREEZE.json",
        "confirmation_roots_sha256": root / "data/roots/confirmation.jsonl",
        "confirmation_frames_sha256": root / "data/frames/confirmation.jsonl",
        "confirmation_episodes_sha256": root / "data/episodes/confirmation.jsonl",
        "feature_index_sha256": root / "artifacts/features/FEATURE_INDEX.json",
    }
    observed: dict[str, str] = {}
    for field, path in paths.items():
        actual = _file_sha256(path)
        _equal(actual, specification.get(field), f"{label} {field}")
        observed[field] = actual
    source_config = _load_json(paths["config_sha256"])
    _equal(
        source_config.get("protocol_id"),
        specification.get("protocol_id"),
        f"{label} protocol ID",
    )
    scientific_freeze = _load_json(paths["scientific_freeze_sha256"])
    _equal(
        scientific_freeze.get("protocol_id"),
        specification.get("protocol_id"),
        f"{label} scientific-freeze protocol ID",
    )
    _verify_frozen_files(root, scientific_freeze, label=label, runtime_only=True)
    receipt = {
        "protocol_id": source_config["protocol_id"],
        **observed,
    }
    return source_config, receipt


def _verify_frozen_files(
    root: Path,
    freeze: Mapping[str, Any],
    *,
    label: str,
    runtime_only: bool,
) -> None:
    hashes = _mapping(
        freeze.get("scientific_file_sha256"), f"{label} scientific file hashes"
    )
    selected = {
        str(relative): str(expected)
        for relative, expected in hashes.items()
        if not runtime_only
        or str(relative) == "config/experiment.json"
        or str(relative).startswith("src/")
        or str(relative) == "artifacts/DEPENDENCY_SNAPSHOT.json"
    }
    if not selected or (runtime_only and "config/experiment.json" not in selected):
        raise ContractError(f"{label} frozen runtime source set is incomplete")
    for relative, expected in selected.items():
        _equal(_file_sha256(root / relative), expected, f"{label} frozen {relative}")


def _verify_dependency_runtime(
    root: Path,
    expected_freeze_sha256: Any,
    *,
    label: str,
) -> None:
    freeze_path = root / "SCIENTIFIC_FREEZE.json"
    _equal(
        _file_sha256(freeze_path),
        expected_freeze_sha256,
        f"{label} scientific-freeze SHA-256",
    )
    freeze = _load_json(freeze_path)
    _verify_frozen_files(root, freeze, label=label, runtime_only=True)


def _checkpoint_receipt(
    path: Path,
    checkpoint: Mapping[str, Any],
    *,
    expected_sha256: str,
    expected_protocol: str,
    expected_seed: int,
    expected_history: bool,
    expected_condition: str,
    expected_parent_seed: int | None = None,
) -> dict[str, Any]:
    actual_sha256 = _file_sha256(path)
    _equal(actual_sha256, expected_sha256, "checkpoint SHA-256")
    _equal(checkpoint.get("protocol_id"), expected_protocol, "checkpoint protocol")
    _equal(checkpoint.get("seed"), expected_seed, "checkpoint seed")
    _equal(checkpoint.get("history"), expected_history, "checkpoint history")
    _equal(checkpoint.get("condition"), expected_condition, "checkpoint condition")
    if expected_parent_seed is not None:
        _equal(
            checkpoint.get("parent_j2a_seed"),
            expected_parent_seed,
            "checkpoint parent seed",
        )
    _nonnegative_int(checkpoint.get("selected_step"), "checkpoint selected_step")
    _positive_int(checkpoint.get("parameter_count"), "checkpoint parameter_count")
    residual_scale = checkpoint.get("residual_scale")
    if (
        isinstance(residual_scale, bool)
        or not isinstance(residual_scale, (int, float))
        or not math.isfinite(float(residual_scale))
        or float(residual_scale) <= 0.0
    ):
        raise ContractError("checkpoint residual scale is invalid")
    return {
        "path_record": str(path),
        "sha256": actual_sha256,
        "protocol_id": str(checkpoint["protocol_id"]),
        "seed": int(checkpoint["seed"]),
        "history": bool(checkpoint["history"]),
        "condition": str(checkpoint["condition"]),
        "parent_j2a_seed": checkpoint.get("parent_j2a_seed"),
        "selected_step": int(checkpoint["selected_step"]),
        "parameter_count": int(checkpoint["parameter_count"]),
        "residual_scale": float(residual_scale),
    }


def _root_rates(
    root_order: Sequence[object],
    root_values: Any,
    *,
    expected_count: int,
    label: str,
) -> tuple[list[str], list[float]]:
    order = [str(value) for value in root_order]
    if len(order) != expected_count or len(set(order)) != expected_count:
        raise ContractError(f"{label} root order denominator differs")
    values = root_values.tolist() if hasattr(root_values, "tolist") else root_values
    if not isinstance(values, (list, tuple)) or len(values) != expected_count:
        raise ContractError(f"{label} root-value denominator differs")
    result: list[float] = []
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ContractError(f"{label} root values must be finite rates")
        result.append(float(value))
    return order, result


def _tensor_sha256(value: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _release_model(torch: Any, model: Any, device: str) -> None:
    if str(device).startswith("cuda"):
        model.to("cpu")
    del model
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure_j2b(
    j2b_root: str | Path,
    config: Mapping[str, Any],
    device: str,
    batch_size: int,
) -> dict[str, Any]:
    """Run the registered collapsed-action J2b control from checkpoints."""

    _validate_fresh_execution(config)
    size = _positive_int(batch_size, "batch size")
    root = Path(j2b_root).resolve()
    source_config, source_receipt = _source_identity(root, config, "j2b")
    baseline = _mapping(
        _mapping(config.get("baselines"), "baselines").get("single_step"),
        "baselines.single_step",
    )
    _equal(baseline.get("source"), "j2b", "single-step source")
    _equal(baseline.get("split"), "confirmation", "single-step split")
    _equal(baseline.get("condition"), "query_only", "single-step condition")
    _equal(baseline.get("history"), False, "single-step history")
    _equal(
        baseline.get("metric"),
        "strict_nearest_target_accuracy",
        "single-step metric",
    )
    _equal(baseline.get("tie_policy"), "incorrect", "single-step tie policy")
    root_count = _positive_int(baseline.get("root_count"), "single-step roots")
    _equal(
        baseline.get("action_quartet_count"),
        root_count,
        "single-step quartet count",
    )
    seeds = tuple(int(value) for value in baseline.get("seeds", ()))
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ContractError("single-step requires three distinct fixed seeds")
    source_models = _mapping(source_config.get("models"), "J2b source models")
    _equal(
        tuple(source_models.get("checkpoint_seeds", ())),
        seeds,
        "J2b source checkpoint seeds",
    )
    _equal(
        source_models.get("zero_shot_no_parameter_updates"),
        True,
        "J2b zero-shot identity",
    )
    _equal(source_models.get("choose_best_seed"), False, "J2b seed selection")
    source_data = _mapping(source_config.get("data"), "J2b source data")
    _equal(source_data.get("root_count"), root_count, "J2b source root count")
    _equal(
        tuple(source_data.get("move_actions", ())),
        tuple(baseline.get("move_order", ())),
        "J2b MOVE order",
    )
    source_evaluation = _mapping(
        source_config.get("evaluation"), "J2b source evaluation"
    )
    collapsed_index = source_evaluation.get("collapsed_action_index")
    if (
        isinstance(collapsed_index, bool)
        or not isinstance(collapsed_index, int)
        or collapsed_index not in range(4)
    ):
        raise ContractError("J2b collapsed action token is invalid")
    _equal(
        source_evaluation.get("strict_nearest_target_ties_are_invalid"),
        True,
        "J2b strict tie policy",
    )

    _install_source(root, "switchdoor_j2b")
    try:
        torch = importlib.import_module("torch")
        dataset = importlib.import_module("switchdoor_j2b.dataset")
        dependency = importlib.import_module("switchdoor_j2b.dependency")
        evaluation = importlib.import_module("switchdoor_j2b.evaluation")
        metrics = importlib.import_module("switchdoor_j2b.metrics")
    except ImportError as exc:
        raise ContractError("J2b forward dependencies are unavailable") from exc

    data = dataset.load_confirmation(
        device=device,
        base=root,
        verify_hashes=True,
    )
    if data.size != root_count or len(data.roots) != root_count:
        raise ContractError("J2b loaded denominator differs")
    root_order = sorted(str(value) for value in set(data.root_ids.tolist()))
    source_dependencies = _mapping(
        source_config.get("dependencies"), "J2b source dependencies"
    )
    j2a_root = root.parent / str(source_dependencies.get("j2a_sibling"))
    dependency_snapshot = _load_json(root / "artifacts/DEPENDENCY_SNAPSHOT.json")
    _verify_dependency_runtime(
        j2a_root,
        dependency_snapshot.get("j2a_freeze_sha256"),
        label="J2a",
    )
    modules = dependency.bootstrap_j2a(root)
    _equal(Path(modules["root"]).resolve(), j2a_root.resolve(), "J2a source root")
    _require_module_source(modules["training"], j2a_root, "J2a training")
    _require_module_source(
        sys.modules.get("switchdoor_j2a.model"), j2a_root, "J2a model"
    )
    j2a_config = _load_json(j2a_root / "config/experiment.json")
    expected_protocol = str(source_models["source_protocol"])
    _equal(j2a_config.get("protocol_id"), expected_protocol, "J2a protocol")
    checkpoint_hashes = _mapping(
        baseline.get("checkpoint_sha256_by_seed"),
        "single-step checkpoint hashes",
    )
    if set(checkpoint_hashes) != {str(seed) for seed in seeds}:
        raise ContractError("single-step checkpoint hash schedule differs")

    target = data.frame_bank[data.targets].float().cpu()
    current = data.frame_bank[data.current].float().cpu()
    repeats: list[dict[str, Any]] = []
    for seed in seeds:
        checkpoint_path = (
            j2a_root
            / "artifacts/checkpoints/query_only"
            / f"seed_{seed}.pt"
        )
        expected_sha256 = str(checkpoint_hashes[str(seed)])
        _equal(
            _file_sha256(checkpoint_path),
            expected_sha256,
            f"J2b checkpoint {seed}",
        )
        model, checkpoint = modules["training"].load_checkpoint_model(
            checkpoint_path,
            j2a_config,
            device=device,
            base=j2a_root,
        )
        receipt = _checkpoint_receipt(
            checkpoint_path,
            checkpoint,
            expected_sha256=expected_sha256,
            expected_protocol=expected_protocol,
            expected_seed=seed,
            expected_history=False,
            expected_condition="query_only",
        )
        collapsed = evaluation.predict_quartets(
            model,
            data,
            history=False,
            residual_scale=receipt["residual_scale"],
            batch_size=size,
            branch_action_indices=(collapsed_index,) * 4,
        )
        if any(
            not torch.equal(collapsed[:, 0], collapsed[:, index])
            for index in range(1, 4)
        ):
            raise ContractError("collapsed J2b branches are not exactly equal")
        scored = metrics.four_move_metrics(
            collapsed,
            target,
            data.root_ids,
            current=current,
            directions=data.directions,
            rule_ids=data.rule_ids,
        )
        order, values = _root_rates(
            root_order,
            scored.get("strict_nearest_target_root_values"),
            expected_count=root_count,
            label=f"J2b seed {seed}",
        )
        _equal(scored.get("root_count"), root_count, "J2b scored roots")
        _equal(
            scored.get("action_quartet_count"),
            root_count,
            "J2b scored quartets",
        )
        repeats.append(
            {
                "identity": seed,
                "seed": seed,
                "root_order": order,
                "root_values": values,
                "checkpoint_sha256": receipt["sha256"],
                "checkpoint_receipt": receipt,
                "prediction_sha256": _tensor_sha256(collapsed),
            }
        )
        _release_model(torch, model, device)
    if any(item["root_order"] != repeats[0]["root_order"] for item in repeats[1:]):
        raise ContractError("J2b root order differs across fixed seeds")
    return {
        "source": "j2b",
        "historical_results_used": False,
        "parameter_updates": 0,
        "source_receipt": source_receipt,
        "repeats": repeats,
    }


def _load_j2h_data(
    root: Path,
    source_config: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    device: str,
    torch: Any,
    np: Any,
) -> _J2HData:
    """Load only raw manifests and frozen feature tensors for the J2h scorer."""

    root_count = _positive_int(baseline.get("root_count"), "J2h roots")
    trajectory_count = _positive_int(
        baseline.get("trajectory_count_per_lineage"), "J2h trajectories"
    )
    pair_count = _positive_int(
        baseline.get("contrast_pair_count_per_lineage"), "J2h contrast pairs"
    )
    roots = _read_jsonl(root / "data/roots/confirmation.jsonl")
    root_order = [str(row.get("root_id")) for row in roots]
    if len(root_order) != root_count or len(set(root_order)) != root_count:
        raise ContractError("J2h root manifest denominator differs")

    frame_rows = _read_jsonl(root / "data/frames/confirmation.jsonl")
    frame_ids = [str(row.get("frame_id")) for row in frame_rows]
    if len(frame_ids) != len(set(frame_ids)) or any(value == "None" for value in frame_ids):
        raise ContractError("J2h frame identities differ")
    frame_index = {frame_id: index for index, frame_id in enumerate(frame_ids)}
    feature_index = _load_json(root / "artifacts/features/FEATURE_INDEX.json")
    feature_shape = tuple(
        int(value)
        for value in _mapping(
            source_config.get("observations"), "J2h observations"
        ).get("feature_shape", ())
    )
    if (
        feature_shape != (49, 768)
        or feature_index.get("feature_shape") != list(feature_shape)
        or feature_index.get("dtype") != "float16"
    ):
        raise ContractError("J2h feature-index contract differs")
    hashes = _mapping(
        feature_index.get("frame_feature_sha256"),
        "J2h feature hashes",
    )
    if set(str(key) for key in hashes) != set(frame_ids):
        raise ContractError("J2h feature coverage differs")
    features: list[Any] = []
    for frame_id in frame_ids:
        path = root / "artifacts/features" / f"{frame_id}.npy"
        _equal(_file_sha256(path), hashes.get(frame_id), "J2h feature SHA-256")
        value = np.load(path, allow_pickle=False)
        if (
            tuple(value.shape) != feature_shape
            or value.dtype != np.float16
            or not np.isfinite(value).all()
        ):
            raise ContractError(f"J2h feature tensor differs: {frame_id}")
        features.append(value)
    frame_bank = torch.as_tensor(
        np.stack(features), dtype=torch.float16, device=device
    )

    episodes = _read_jsonl(root / "data/episodes/confirmation.jsonl")
    if len(episodes) != root_count:
        raise ContractError("J2h episode denominator differs")
    episode_root_ids = [str(row.get("root_id")) for row in episodes]
    if set(episode_root_ids) != set(root_order):
        raise ContractError("J2h root/episode identities differ")
    support_before: list[list[int]] = []
    support_after: list[list[int]] = []
    q0: list[int] = []
    q1: list[int] = []
    q2: list[int] = []
    actions: list[str] = []
    trajectory_roots: list[str] = []
    trajectory_rows: dict[str, int] = {}
    pairs: list[tuple[int, int, str]] = []
    allowed_actions = set(
        str(value)
        for value in _mapping(source_config.get("data"), "J2h source data").get(
            "move_actions", ()
        )
    )

    def frame_row(value: Any, label: str) -> int:
        if not isinstance(value, str) or value not in frame_index:
            raise ContractError(f"{label} references an unknown J2h frame")
        return frame_index[value]

    for episode in episodes:
        episode_root = str(episode["root_id"])
        trajectories = episode.get("trajectories")
        if not isinstance(trajectories, list) or len(trajectories) != 8:
            raise ContractError("J2h trajectories per root differ")
        for row in trajectories:
            trajectory_id = str(row.get("trajectory_id"))
            if trajectory_id in trajectory_rows:
                raise ContractError("duplicate J2h trajectory ID")
            trajectory_rows[trajectory_id] = len(q0)
            support = row.get("support")
            if (
                not isinstance(support, list)
                or len(support) != 2
                or any(item.get("action") != "interact" for item in support)
            ):
                raise ContractError("J2h support contract differs")
            if _mapping(row.get("step1"), "J2h step1").get("action") != "interact":
                raise ContractError("J2h step1 action differs")
            step2 = _mapping(row.get("step2"), "J2h step2")
            action = str(step2.get("action"))
            if action not in allowed_actions:
                raise ContractError("J2h step2 action differs")
            support_before.append(
                [
                    frame_row(item.get("before_frame_id"), "support before")
                    for item in support
                ]
            )
            support_after.append(
                [
                    frame_row(item.get("after_frame_id"), "support after")
                    for item in support
                ]
            )
            q0.append(frame_row(row.get("q0_frame_id"), "Q0"))
            q1.append(frame_row(row["step1"].get("target_frame_id"), "Q1"))
            q2.append(frame_row(step2.get("target_frame_id"), "Q2"))
            actions.append(action)
            trajectory_roots.append(episode_root)
        pair_rows = episode.get("contrast_pairs")
        if not isinstance(pair_rows, list) or len(pair_rows) != 4:
            raise ContractError("J2h contrast pairs per root differ")
        for pair in pair_rows:
            initial = str(pair.get("initial_focal_state"))
            pass_id = f"{episode_root}__{pair.get('pass_rule_id')}__{initial}"
            block_id = f"{episode_root}__{pair.get('block_rule_id')}__{initial}"
            if pass_id not in trajectory_rows or block_id not in trajectory_rows:
                raise ContractError("J2h contrast pair references an unknown trajectory")
            pairs.append(
                (trajectory_rows[pass_id], trajectory_rows[block_id], episode_root)
            )

    if len(q0) != trajectory_count or len(pairs) != pair_count:
        raise ContractError("J2h measurement denominator differs")
    trajectories_per_root = Counter(trajectory_roots)
    pairs_per_root = Counter(value[2] for value in pairs)
    if (
        set(trajectories_per_root) != set(root_order)
        or set(trajectories_per_root.values()) != {8}
        or set(pairs_per_root) != set(root_order)
        or set(pairs_per_root.values())
        != {_positive_int(baseline.get("contrast_pairs_per_root"), "J2h pairs per root")}
    ):
        raise ContractError("J2h rootwise denominator differs")
    tensor_kwargs = {"dtype": torch.long, "device": device}
    return _J2HData(
        frame_bank=frame_bank,
        support_before=torch.as_tensor(support_before, **tensor_kwargs),
        support_after=torch.as_tensor(support_after, **tensor_kwargs),
        q0=torch.as_tensor(q0, **tensor_kwargs),
        q1=torch.as_tensor(q1, **tensor_kwargs),
        q2=torch.as_tensor(q2, **tensor_kwargs),
        move_actions=actions,
        root_ids=trajectory_roots,
        pair_pass_rows=torch.as_tensor(
            [value[0] for value in pairs], dtype=torch.long
        ),
        pair_block_rows=torch.as_tensor(
            [value[1] for value in pairs], dtype=torch.long
        ),
        pair_root_ids=[value[2] for value in pairs],
    )


def measure_j2h(
    j2h_root: str | Path,
    config: Mapping[str, Any],
    device: str,
    batch_size: int,
) -> dict[str, Any]:
    """Run masked Q1 to masked Q2 with each frozen J2f repair checkpoint."""

    _validate_fresh_execution(config)
    size = _positive_int(batch_size, "batch size")
    root = Path(j2h_root).resolve()
    source_config, source_receipt = _source_identity(root, config, "j2h")
    baseline = _mapping(
        _mapping(config.get("baselines"), "baselines").get("two_step"),
        "baselines.two_step",
    )
    _equal(baseline.get("source"), "j2h", "two-step source")
    _equal(baseline.get("split"), "confirmation", "two-step split")
    _equal(baseline.get("pipeline"), "RR", "two-step pipeline")
    _equal(baseline.get("step1_action"), "interact", "two-step first action")
    _equal(baseline.get("step1_history"), False, "two-step first history")
    _equal(baseline.get("step2_history"), False, "two-step second history")
    _equal(
        baseline.get("step2_current_input"),
        "actual_masked_step1_prediction_tensor",
        "two-step mediated input",
    )
    _equal(
        baseline.get("ground_truth_q1_enters_step2"),
        False,
        "two-step ground-truth leakage",
    )
    _equal(
        baseline.get("metric"),
        "strict_pass_block_assignment_accuracy",
        "two-step metric",
    )
    _equal(baseline.get("tie_policy"), "incorrect", "two-step tie policy")
    root_count = _positive_int(baseline.get("root_count"), "two-step roots")
    lineages = tuple(int(value) for value in baseline.get("lineages", ()))
    if len(lineages) != 3 or len(set(lineages)) != 3:
        raise ContractError("two-step requires three fixed lineages")
    repair_seeds = _mapping(
        baseline.get("repair_seed_by_lineage"), "two-step repair seeds"
    )
    parent_seeds = _mapping(
        baseline.get("parent_seed_by_lineage"), "two-step parent seeds"
    )
    checkpoint_hashes = _mapping(
        baseline.get("checkpoint_sha256_by_lineage"),
        "two-step checkpoint hashes",
    )
    expected_keys = {str(value) for value in lineages}
    if not all(
        set(value) == expected_keys
        for value in (repair_seeds, parent_seeds, checkpoint_hashes)
    ):
        raise ContractError("two-step lineage schedules differ")

    source_dependencies = _mapping(
        source_config.get("dependencies"), "J2h source dependencies"
    )
    source_specification = _mapping(
        _mapping(config.get("sources"), "sources").get("j2h"),
        "sources.j2h",
    )
    _equal(
        source_dependencies.get("j2f_protocol_id"),
        source_specification.get("repair_protocol_id"),
        "J2h repair protocol",
    )
    source_lineages = tuple(
        (
            int(value["repair_seed"]),
            int(value["parent_j2a_seed"]),
        )
        for value in _mapping(
            source_config.get("conditions"), "J2h source conditions"
        ).get("lineages", ())
    )
    expected_lineages = tuple(
        (int(repair_seeds[str(value)]), int(parent_seeds[str(value)]))
        for value in lineages
    )
    _equal(source_lineages, expected_lineages, "J2h source lineage identities")
    source_data = _mapping(source_config.get("data"), "J2h source data")
    _equal(
        _mapping(source_data.get("root_counts"), "J2h root counts").get(
            "confirmation"
        ),
        root_count,
        "J2h source root count",
    )
    _equal(
        source_data.get("trajectories_per_root") * root_count,
        baseline.get("trajectory_count_per_lineage"),
        "J2h trajectory denominator",
    )
    _equal(
        source_data.get("contrast_pairs_per_root") * root_count,
        baseline.get("contrast_pair_count_per_lineage"),
        "J2h contrast-pair denominator",
    )

    _install_source(root, "switchdoor_j2h")
    try:
        torch = importlib.import_module("torch")
        np = importlib.import_module("numpy")
        evaluation = importlib.import_module("switchdoor_j2h.evaluation")
        metrics = importlib.import_module("switchdoor_j2h.metrics")
    except ImportError as exc:
        raise ContractError("J2h forward dependencies are unavailable") from exc
    data = _load_j2h_data(
        root,
        source_config,
        baseline,
        device=device,
        torch=torch,
        np=np,
    )
    j2f_root = root.parent / str(source_dependencies["j2f_sibling"])
    j2h_freeze = _load_json(root / "SCIENTIFIC_FREEZE.json")
    _verify_dependency_runtime(
        j2f_root,
        j2h_freeze.get("j2f_scientific_freeze_sha256"),
        label="J2f",
    )
    j2f_config = _load_json(j2f_root / "config/experiment.json")
    j2f_dependencies = _mapping(
        j2f_config.get("dependencies"), "J2f source dependencies"
    )
    j2a_root = j2f_root.parent / str(j2f_dependencies.get("j2a_sibling"))
    j2f_snapshot = _load_json(j2f_root / "artifacts/DEPENDENCY_SNAPSHOT.json")
    _verify_dependency_runtime(
        j2a_root,
        j2f_snapshot.get("j2a_scientific_freeze_sha256"),
        label="J2a",
    )
    _install_source(j2f_root, "switchdoor_j2f")
    _install_source(j2a_root, "switchdoor_j2a")
    action_to_index = evaluation._action_mapping(root)
    for name in (
        "switchdoor_j2f.dependency",
        "switchdoor_j2a.dataset",
        "switchdoor_j2a.model",
    ):
        module = sys.modules.get(name)
        dependency_root = j2f_root if name.startswith("switchdoor_j2f") else j2a_root
        _require_module_source(module, dependency_root, name)
    repair_protocol = str(source_dependencies["j2f_protocol_id"])
    repeats: list[dict[str, Any]] = []
    expected_root_order: list[str] | None = None
    for lineage in lineages:
        repair_seed = int(repair_seeds[str(lineage)])
        parent_seed = int(parent_seeds[str(lineage)])
        checkpoint_path = (
            j2f_root
            / "artifacts/checkpoints/history"
            / f"seed_{repair_seed}.pt"
        )
        expected_sha256 = str(checkpoint_hashes[str(lineage)])
        _equal(
            _file_sha256(checkpoint_path),
            expected_sha256,
            f"J2h checkpoint lineage {lineage}",
        )
        model, checkpoint = evaluation._load_model(
            checkpoint_path,
            config=source_config,
            device=device,
            expected_protocol=repair_protocol,
            expected_seed=repair_seed,
            expected_history=True,
            expected_condition="history",
            expected_parent=parent_seed,
            base=root,
        )
        receipt = _checkpoint_receipt(
            checkpoint_path,
            checkpoint,
            expected_sha256=expected_sha256,
            expected_protocol=repair_protocol,
            expected_seed=repair_seed,
            expected_history=True,
            expected_condition="history",
            expected_parent_seed=parent_seed,
        )
        frame_bank = data.frame_bank
        support_before = frame_bank[data.support_before]
        support_after = frame_bank[data.support_after]
        q0 = frame_bank[data.q0].float()
        masked_q1 = evaluation._predict(
            model,
            action_to_index=action_to_index,
            current=q0,
            support_before=support_before,
            support_after=support_after,
            actions=["interact"] * len(data.root_ids),
            history=False,
            residual_scale=receipt["residual_scale"],
            batch_size=size,
        )
        masked_q2 = evaluation._predict(
            model,
            action_to_index=action_to_index,
            current=masked_q1.to(device),
            support_before=support_before,
            support_after=support_after,
            actions=data.move_actions,
            history=False,
            residual_scale=receipt["residual_scale"],
            batch_size=size,
        )
        true_q1 = frame_bank[data.q1].float().cpu()
        true_q2 = frame_bank[data.q2].float().cpu()
        predicted_delta = masked_q2 - masked_q1
        true_delta = true_q2 - true_q1
        predicted_pass = predicted_delta.index_select(0, data.pair_pass_rows)
        predicted_block = predicted_delta.index_select(0, data.pair_block_rows)
        true_pass = true_delta.index_select(0, data.pair_pass_rows)
        true_block = true_delta.index_select(0, data.pair_block_rows)
        scored = metrics.paired_increment_metrics(
            predicted_pass,
            predicted_block,
            true_pass,
            true_block,
            data.pair_root_ids,
            metric_label="second_step_increment_pass_block_contrast",
        )
        order, values = _root_rates(
            scored.get("root_order", ()),
            scored.get("root_assignment_values"),
            expected_count=root_count,
            label=f"J2h lineage {lineage}",
        )
        _equal(scored.get("root_count"), root_count, "J2h scored roots")
        _equal(
            scored.get("pair_count"),
            baseline.get("contrast_pair_count_per_lineage"),
            "J2h scored contrast pairs",
        )
        if expected_root_order is None:
            expected_root_order = order
        elif order != expected_root_order:
            raise ContractError("J2h root order differs across lineages")
        repeats.append(
            {
                "identity": lineage,
                "lineage": lineage,
                "repair_seed": repair_seed,
                "parent_seed": parent_seed,
                "root_order": order,
                "root_values": values,
                "checkpoint_sha256": receipt["sha256"],
                "checkpoint_receipt": receipt,
                "step1_prediction_sha256": _tensor_sha256(masked_q1),
                "step2_prediction_sha256": _tensor_sha256(masked_q2),
            }
        )
        _release_model(torch, model, device)
    return {
        "source": "j2h",
        "historical_results_used": False,
        "parameter_updates": 0,
        "source_receipt": source_receipt,
        "repeats": repeats,
    }
