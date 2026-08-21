from __future__ import annotations

import fcntl
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .features import MODEL_VISIBLE_EVENT_FIELDS, ReaderLogitStore
from .models import (
    STAGE1B_CHECKPOINT_SCHEMA,
    ContractError,
    HistoryBeliefHead,
    V33ReaderBundle,
    calibrated_probabilities,
    canonical_json_sha256,
    cpu_state_dict,
    file_sha256,
    history_architecture_identity,
    load_v33_checkpoint_grid,
    state_dict_sha256,
)

TRAINING_RECEIPT_SCHEMA = "arc-agi3-stage01b-history-reader-training-receipt-v1"
CALIBRATION_RECEIPT_SCHEMA = "arc-agi3-stage01b-history-reader-calibration-receipt-v1"
FREEZE_RECEIPT_SCHEMA = "arc-agi3-stage01b-history-reader-freeze-receipt-v1"
FAMILIES = ("adapted", "scratch", "zero_shot")
TRAINED_FAMILIES = ("adapted", "scratch")
PREFIXES = ("p2_causal_cut", "p3_l2_start_full")
PANELS = ("core_uniform", "prior_conditioned_goal_ordering")
TARGETS = ("green", "blue")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _write_json(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def _torch_save(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(dict(value), temporary)
    temporary.replace(destination)


def _implementation_sha256() -> str:
    # Import lazily so this module remains usable in a minimal model-only smoke.
    from .config import scientific_implementation_sha256

    return scientific_implementation_sha256()


def _as_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractError(f"{name} must be a mapping")
    return value


def _finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise ContractError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ContractError(f"{name} must be a finite number") from error
    if not math.isfinite(result):
        raise ContractError(f"{name} must be a finite number")
    return result


def _probability_pair(value: Any, *, name: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ContractError(f"{name} must contain two probabilities")
    pair = (_finite_float(value[0], name=name), _finite_float(value[1], name=name))
    if any(item < 0.0 for item in pair) or not math.isclose(
        sum(pair), 1.0, rel_tol=0.0, abs_tol=1e-7
    ):
        raise ContractError(f"{name} must be non-negative and sum to one")
    return pair


def _training_contract(config: Mapping[str, Any]) -> dict[str, Any]:
    training = _as_mapping(config.get("training"), name="training config")
    observed = {
        "epochs": int(training.get("epochs", -1)),
        "batch_size": int(training.get("batch_size", -1)),
        "learning_rate": _finite_float(training.get("learning_rate"), name="learning_rate"),
        "weight_decay": _finite_float(training.get("weight_decay"), name="weight_decay"),
        "gradient_clip": _finite_float(training.get("gradient_clip"), name="gradient_clip"),
    }
    registered = {
        "epochs": 20,
        "batch_size": 128,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "gradient_clip": 1.0,
    }
    if observed != registered:
        raise ContractError("HistoryGRU training recipe differs from the registration")
    if (
        training.get("optimizer") != "AdamW"
        or training.get("loss")
        != "root-weighted cross entropy to the factual post-feedback target class"
        or training.get("checkpoint") != "fixed final registered epoch for every seed"
        or training.get("early_stopping") is not False
        or training.get("choose_best_seed_epoch_or_checkpoint") is not False
        or tuple(training.get("training_prefix_views", ())) != PREFIXES
        or tuple(training.get("families", ())) != FAMILIES
    ):
        raise ContractError("HistoryGRU training semantics differ from the registration")
    calibration = _as_mapping(training.get("calibration"), name="calibration config")
    temperatures = tuple(float(value) for value in calibration.get("temperature_grid", ()))
    if temperatures != (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
        raise ContractError("temperature grid differs from the registration")
    if calibration.get("tie_break") != (
        "smallest absolute log distance to 1.0, then lower temperature"
    ):
        raise ContractError("temperature tie break differs from the registration")
    return {**registered, "temperature_grid": temperatures}


def _history_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    reader = _as_mapping(config.get("reader"), name="reader config")
    return _as_mapping(reader.get("history_architecture"), name="history architecture")


def _model_seeds(config: Mapping[str, Any]) -> tuple[int, ...]:
    upstream = _as_mapping(config.get("upstream"), name="upstream config")
    registration = _as_mapping(
        upstream.get("v3_3_reader_bundle"), name="V3.3 reader registration"
    )
    seeds = tuple(int(seed) for seed in registration.get("seeds", ()))
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ContractError("Stage 1B requires exactly five distinct reader seeds")
    return seeds


def _factor_tuple(row: Mapping[str, Any]) -> tuple[str, str, str]:
    factor = _as_mapping(row.get("factor_cell"), name="history factor_cell")
    try:
        return (
            str(factor["topology"]),
            str(factor["probe_cost_direction"]),
            str(factor["button_position"]),
        )
    except KeyError as error:
        raise ContractError("history factor_cell is incomplete") from error


def _validate_prefix(prefix: Any, *, name: str, target_index: int) -> None:
    value = _as_mapping(prefix, name=name)
    events = value.get("events")
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)) or not events:
        raise ContractError(f"{name}.events must be a non-empty sequence")
    length = value.get("length")
    if isinstance(length, bool) or not isinstance(length, int) or length != len(events):
        raise ContractError(f"{name}.length does not match its events")
    orders: list[int] = []
    for event in events:
        if not isinstance(event, Mapping) or set(event) != MODEL_VISIBLE_EVENT_FIELDS:
            raise ContractError(f"{name} exposes a forbidden or missing model field")
        frame_id = event.get("frame_id")
        action = event.get("action_index")
        status = event.get("status_index")
        order = event.get("event_order")
        if not isinstance(frame_id, str) or len(frame_id) != 64:
            raise ContractError(f"{name} contains an invalid frame identity")
        if (
            isinstance(action, bool)
            or not isinstance(action, int)
            or not 0 <= action < 5
            or isinstance(status, bool)
            or not isinstance(status, int)
            or not 0 <= status < 2
            or isinstance(order, bool)
            or not isinstance(order, int)
        ):
            raise ContractError(f"{name} contains invalid action/status/order indices")
        orders.append(order)
    if any(right != left + 1 for left, right in zip(orders, orders[1:])):
        raise ContractError(f"{name} event order is not contiguous")
    belief = _probability_pair(value.get("exact_belief"), name=f"{name}.exact_belief")
    expected = (1.0, 0.0) if target_index == 0 else (0.0, 1.0)
    if belief != expected:
        raise ContractError(f"{name} is not a factual post-feedback one-hot belief")
    decisive = value.get("decisive_event_index")
    final = value.get("final_event_index")
    if (
        isinstance(decisive, bool)
        or not isinstance(decisive, int)
        or isinstance(final, bool)
        or not isinstance(final, int)
        or not 0 <= decisive <= final < length
    ):
        raise ContractError(f"{name} decisive/final indices are invalid")


def _normalise_histories(
    histories: Mapping[str, Sequence[Mapping[str, Any]]] | Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    if isinstance(histories, Mapping):
        result: dict[str, list[Mapping[str, Any]]] = {}
        for split in ("train", "selection"):
            rows = histories.get(split)
            if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
                raise ContractError(f"histories mapping lacks the {split} sequence")
            result[split] = list(rows)
        return result
    if not isinstance(histories, Sequence) or isinstance(histories, (str, bytes)):
        raise ContractError("histories must be a sequence or split mapping")
    grouped: dict[str, list[Mapping[str, Any]]] = {"train": [], "selection": []}
    for row in histories:
        if not isinstance(row, Mapping):
            raise ContractError("history row must be a mapping")
        split = row.get("split")
        if split in grouped:
            grouped[str(split)].append(row)
    if not all(grouped.values()):
        raise ContractError("training requires both train and selection histories")
    return grouped


def _validate_history_split(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    formal: bool,
) -> str:
    if split not in ("train", "selection") or not rows:
        raise ContractError("reader training received an empty/unregistered split")
    protocol_id = config.get("protocol_id")
    panels = _as_mapping(
        _as_mapping(config.get("design"), name="design config").get("panels"),
        name="panel config",
    )
    expected_factors = {
        (str(topology), str(probe), str(button))
        for topology in config["design"]["factors"]["topology"]
        for probe in config["design"]["factors"]["probe_cost_direction"]
        for button in config["design"]["factors"]["button_position"]
    }
    if len(expected_factors) != 36:
        raise ContractError("registered factor grid must contain 36 cells")
    identities: set[tuple[str, str, float, str]] = set()
    roots_by_panel: dict[str, set[str]] = defaultdict(set)
    rows_by_root: dict[tuple[str, str], set[tuple[float, str]]] = defaultdict(set)
    factor_by_root: dict[tuple[str, str], tuple[str, str, str]] = {}
    for row in rows:
        if row.get("protocol_id") != protocol_id or row.get("split") != split:
            raise ContractError("history protocol/split identity differs")
        panel = str(row.get("panel"))
        root_id = row.get("root_id")
        target = str(row.get("target"))
        if panel not in PANELS or panel not in panels:
            raise ContractError("history panel is not registered")
        if not isinstance(root_id, str) or not root_id:
            raise ContractError("history root_id is missing")
        dyad_id = row.get("dyad_id")
        if (formal or dyad_id is not None) and dyad_id != root_id:
            raise ContractError("history root_id/dyad_id independent-unit identity differs")
        if target not in TARGETS:
            raise ContractError("history target is not registered")
        target_index = TARGETS.index(target)
        p_green = _finite_float(row.get("p_green"), name="history p_green")
        priors = tuple(float(value) for value in panels[panel]["priors_p_green"])
        if p_green not in priors:
            raise ContractError("history prior is not registered for its panel")
        target_weight = _finite_float(
            row.get("target_weight_within_prior"), name="target weight"
        )
        prior_weight = _finite_float(row.get("prior_variant_weight"), name="prior weight")
        # These are downstream scoring-row weights, not the training loss
        # weights.  The registered score marginalizes the target twin using the
        # collection prior, while reader training gives twins equal weight.
        expected_target_weight = p_green if target == "green" else 1.0 - p_green
        if not math.isclose(
            target_weight, expected_target_weight, rel_tol=0.0, abs_tol=1e-12
        ) or not math.isclose(prior_weight, 1.0 / len(priors), abs_tol=1e-12):
            raise ContractError("history scoring target/prior weights differ from registration")
        identity = (panel, root_id, p_green, target)
        if identity in identities:
            raise ContractError("duplicate history panel/root/prior/target row")
        identities.add(identity)
        roots_by_panel[panel].add(root_id)
        rows_by_root[(panel, root_id)].add((p_green, target))
        factor = _factor_tuple(row)
        if factor not in expected_factors:
            raise ContractError("history factor cell is not registered")
        prior_factor = factor_by_root.setdefault((panel, root_id), factor)
        if prior_factor != factor:
            raise ContractError("one root changes factor cell across repeated rows")
        source_row = row.get("source_stage1a_row_id")
        if not isinstance(source_row, str) or not source_row:
            raise ContractError("history lacks its Stage 1A source-row identity")
        prefixes = _as_mapping(row.get("prefixes"), name="history prefixes")
        if set(prefixes) != set(PREFIXES):
            raise ContractError("history prefix registry differs")
        for prefix_name in PREFIXES:
            _validate_prefix(
                prefixes[prefix_name],
                name=f"{identity}.{prefix_name}",
                target_index=target_index,
            )
    if set(roots_by_panel) != set(PANELS):
        raise ContractError("both registered panels are required for reader training")
    if roots_by_panel[PANELS[0]] & roots_by_panel[PANELS[1]]:
        raise ContractError("panel root banks overlap")
    for (panel, root_id), observed in rows_by_root.items():
        expected = {
            (float(prior), target)
            for prior in panels[panel]["priors_p_green"]
            for target in TARGETS
        }
        if observed != expected:
            raise ContractError(f"root {root_id} lacks a complete prior/target grid")
    if formal:
        split_config = _as_mapping(
            _as_mapping(config["design"], name="design config")["splits"].get(split),
            name=f"{split} design",
        )
        expected_roots = int(split_config["independent_root_dyad_count_per_panel"])
        expected_per_cell = int(split_config["independent_root_dyads_per_factor_cell"])
        for panel in PANELS:
            if len(roots_by_panel[panel]) != expected_roots:
                raise ContractError(f"{split}/{panel} root count differs")
            counts = Counter(
                factor_by_root[(panel, root_id)] for root_id in roots_by_panel[panel]
            )
            if set(counts) != expected_factors or set(counts.values()) != {expected_per_cell}:
                raise ContractError(f"{split}/{panel} factor-cell root balance differs")
    visible = []
    for row in sorted(
        rows,
        key=lambda item: (
            str(item["panel"]),
            str(item["root_id"]),
            float(item["p_green"]),
            str(item["target"]),
        ),
    ):
        visible.append(
            {
                "protocol_id": row["protocol_id"],
                "schema_version": row.get("schema_version"),
                "history_id": row.get("history_id"),
                "panel": row["panel"],
                "split": row["split"],
                "root_id": row["root_id"],
                "factor_cell": dict(_as_mapping(row["factor_cell"], name="factor_cell")),
                "p_green": float(row["p_green"]),
                "target": row["target"],
                "target_weight_within_prior": float(row["target_weight_within_prior"]),
                "prior_variant_weight": float(row["prior_variant_weight"]),
                "source_stage1a_row_id": row["source_stage1a_row_id"],
                "prefixes": {
                    name: {
                        "events": [dict(event) for event in row["prefixes"][name]["events"]],
                        "length": int(row["prefixes"][name]["length"]),
                        "exact_belief": list(row["prefixes"][name]["exact_belief"]),
                        "decisive_event_index": int(
                            row["prefixes"][name]["decisive_event_index"]
                        ),
                        "final_event_index": int(row["prefixes"][name]["final_event_index"]),
                    }
                    for name in PREFIXES
                },
            }
        )
    return canonical_json_sha256({"split": split, "model_visible_rows": visible})


def history_split_sha256(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    formal: bool = True,
) -> str:
    """Validate a frozen train/selection bank and return its registered digest."""

    return _validate_history_split(config, rows, split=split, formal=formal)


def _resolve_logit_path(
    logit_db: Mapping[str, str | Path] | str | Path,
    *,
    split: str,
) -> Path:
    if isinstance(logit_db, Mapping):
        value = logit_db.get(split)
        if value is None:
            raise ContractError(f"reader-logit path mapping lacks {split}")
        return Path(value)
    root = Path(logit_db)
    if root.is_file():
        raise ContractError("train and selection require distinct split-specific SQLite files")
    candidates = (
        root / split / "reader_logits.sqlite",
        root / f"reader_logits_{split}.sqlite",
        root / f"{split}.sqlite",
    )
    existing = [path for path in candidates if path.is_file()]
    if len(existing) != 1:
        raise ContractError(
            f"could not resolve exactly one {split} reader-logit SQLite cache under {root}"
        )
    return existing[0]


def _frame_ids(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted(
        {
            str(event["frame_id"])
            for row in rows
            for prefix_name in PREFIXES
            for event in row["prefixes"][prefix_name]["events"]
        }
    )


def _upstream_grid(bundles: Mapping[int, V33ReaderBundle]) -> dict[str, dict[str, str]]:
    return {
        str(seed): {
            "file_sha256": bundle.checkpoint_sha256,
            "t7_state_sha256": bundle.t7_state_sha256,
            "history_state_sha256": bundle.history_state_sha256,
            "source_config_sha256": bundle.source_config_sha256,
        }
        for seed, bundle in sorted(bundles.items())
    }


@dataclass(frozen=True, slots=True)
class _Example:
    example_id: str
    panel: str
    root_id: str
    p_green: float
    target_name: str
    prefix_name: str
    target: int
    weight: float
    reader_logits: torch.Tensor
    actions: torch.Tensor
    statuses: torch.Tensor


def _example_digest(examples: Sequence[_Example]) -> str:
    digest = hashlib.sha256()
    for example in examples:
        metadata = {
            "example_id": example.example_id,
            "panel": example.panel,
            "root_id": example.root_id,
            "p_green": example.p_green,
            "target": example.target_name,
            "prefix": example.prefix_name,
            "weight": example.weight,
            "length": int(example.reader_logits.shape[0]),
        }
        digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
        for tensor in (example.reader_logits, example.actions, example.statuses):
            value = tensor.detach().cpu().contiguous()
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _examples_for_seed(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    seed: int,
    logit_path: Path,
    bundles: Mapping[int, V33ReaderBundle],
    config_sha256: str,
    formal: bool,
) -> tuple[list[_Example], dict[str, Any]]:
    panel_roots: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        panel_roots[str(row["panel"])].add(str(row["root_id"]))
    frames = _frame_ids(rows)
    expected_upstream = _upstream_grid(bundles)
    with ReaderLogitStore(logit_path, read_only=True) as store:
        if formal:
            metadata = store.require_formal(
                split=split,
                seeds=sorted(bundles),
                config_sha256=config_sha256,
            )
            metadata_grid = _as_mapping(
                metadata.get("upstream_v33_grid"), name="cache upstream grid"
            )
            # Older caches omit only the redundant source-config digest.
            comparable = {
                str(seed_key): {
                    key: value
                    for key, value in _as_mapping(item, name="cache upstream seed").items()
                    if key in {"file_sha256", "t7_state_sha256", "history_state_sha256"}
                }
                for seed_key, item in metadata_grid.items()
            }
            expected_comparable = {
                seed_key: {
                    key: value
                    for key, value in item.items()
                    if key in {"file_sha256", "t7_state_sha256", "history_state_sha256"}
                }
                for seed_key, item in expected_upstream.items()
            }
            if comparable != expected_comparable:
                raise ContractError("reader-logit cache binds a different V3.3 grid")
        else:
            metadata = store.metadata()
        store.verify_exact_grid(frames, sorted(bundles))
        examples: list[_Example] = []
        for row in sorted(
            rows,
            key=lambda item: (
                str(item["panel"]),
                str(item["root_id"]),
                float(item["p_green"]),
                str(item["target"]),
            ),
        ):
            panel = str(row["panel"])
            root_id = str(row["root_id"])
            target_name = str(row["target"])
            target = TARGETS.index(target_name)
            # The training estimand deliberately differs from the downstream
            # scoring weights carried by the row: panel, root, prior variants,
            # target twins, and prefix views are all equal here.
            prior_count = len(config["design"]["panels"][panel]["priors_p_green"])
            weight = 1.0 / (
                len(PANELS)
                * len(panel_roots[panel])
                * prior_count
                * len(TARGETS)
                * len(PREFIXES)
            )
            if not math.isfinite(weight) or weight <= 0:
                raise ContractError("reader training example weight is invalid")
            for prefix_name in PREFIXES:
                prefix = row["prefixes"][prefix_name]
                events = prefix["events"]
                logits = store.sequence(events, seed)
                actions = torch.tensor(
                    [int(event["action_index"]) for event in events], dtype=torch.long
                )
                statuses = torch.tensor(
                    [int(event["status_index"]) for event in events], dtype=torch.long
                )
                identity = {
                    "history_id": row.get("history_id"),
                    "panel": panel,
                    "root_id": root_id,
                    "p_green": float(row["p_green"]),
                    "target": target_name,
                    "prefix": prefix_name,
                }
                examples.append(
                    _Example(
                        example_id=canonical_json_sha256(identity),
                        panel=panel,
                        root_id=root_id,
                        p_green=float(row["p_green"]),
                        target_name=target_name,
                        prefix_name=prefix_name,
                        target=target,
                        weight=weight,
                        reader_logits=logits,
                        actions=actions,
                        statuses=statuses,
                    )
                )
    total_weight = sum(example.weight for example in examples)
    if not math.isclose(total_weight, 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise ContractError(f"root/panel training weights sum to {total_weight}, not one")
    panel_weight = {
        panel: sum(example.weight for example in examples if example.panel == panel)
        for panel in PANELS
    }
    if any(
        not math.isclose(value, 1.0 / len(PANELS), rel_tol=0.0, abs_tol=1e-10)
        for value in panel_weight.values()
    ):
        raise ContractError("reader examples do not give panels equal total weight")
    receipt = {
        "split": split,
        "seed": int(seed),
        "examples": len(examples),
        "unique_roots": sum(len(value) for value in panel_roots.values()),
        "unique_frames": len(frames),
        "total_weight": total_weight,
        "panel_weight": panel_weight,
        "weighting_contract": (
            "equal panel total; equal roots within panel; equal prior variants, "
            "target twins and P2/P3 views within root; scoring-row target weights unused"
        ),
        "example_data_sha256": _example_digest(examples),
        "sqlite_path": str(logit_path.resolve()),
        "sqlite_sha256": file_sha256(logit_path),
        "cache_metadata_sha256": canonical_json_sha256(
            {"metadata": dict(metadata)}
        ),
    }
    return examples, receipt


def _collate(
    examples: Sequence[_Example],
    indices: Sequence[int],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    selected = [examples[index] for index in indices]
    if not selected:
        raise ContractError("reader training batch is empty")
    maximum = max(int(example.reader_logits.shape[0]) for example in selected)
    batch = len(selected)
    logits = torch.zeros((batch, maximum, 2), dtype=torch.float32)
    actions = torch.zeros((batch, maximum), dtype=torch.long)
    statuses = torch.zeros((batch, maximum), dtype=torch.long)
    lengths = torch.empty(batch, dtype=torch.long)
    targets = torch.empty(batch, dtype=torch.long)
    weights = torch.empty(batch, dtype=torch.float32)
    for index, example in enumerate(selected):
        length = int(example.reader_logits.shape[0])
        logits[index, :length] = example.reader_logits
        actions[index, :length] = example.actions
        statuses[index, :length] = example.statuses
        lengths[index] = length
        targets[index] = example.target
        weights[index] = example.weight
    return tuple(
        tensor.to(device)
        for tensor in (logits, actions, statuses, lengths, targets, weights)
    )  # type: ignore[return-value]


def _epoch_order(count: int, *, shuffle_seed: int, seed: int, epoch: int) -> list[int]:
    payload = json.dumps(
        [int(shuffle_seed), int(seed), int(epoch), "stage1b-history-reader-order"],
        separators=(",", ":"),
    ).encode()
    derived = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    order = list(range(count))
    random.Random(derived).shuffle(order)
    return order


def _train_one(
    model: HistoryBeliefHead,
    examples: Sequence[_Example],
    *,
    seed: int,
    family: str,
    recipe: Mapping[str, Any],
    shuffle_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    if family not in TRAINED_FAMILIES or not examples:
        raise ContractError("invalid HistoryGRU training family/examples")
    model.to(device).train().requires_grad_(True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(recipe["learning_rate"]),
        weight_decay=float(recipe["weight_decay"]),
    )
    batch_size = int(recipe["batch_size"])
    epoch_rows: list[dict[str, Any]] = []
    optimizer_steps = 0
    for epoch in range(1, int(recipe["epochs"]) + 1):
        order = _epoch_order(len(examples), shuffle_seed=shuffle_seed, seed=seed, epoch=epoch)
        numerator = 0.0
        denominator = 0.0
        maximum_gradient_norm = 0.0
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            reader_logits, actions, statuses, lengths, targets, weights = _collate(
                examples, batch_indices, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(reader_logits, actions, statuses, lengths)
            losses = F.cross_entropy(output, targets, reduction="none")
            weight_sum = weights.sum()
            if not bool(torch.isfinite(losses).all()) or float(weight_sum) <= 0:
                raise ContractError("HistoryGRU training loss is invalid")
            loss = torch.sum(losses * weights) / weight_sum
            if not bool(torch.isfinite(loss)):
                raise ContractError("HistoryGRU training loss is non-finite")
            loss.backward()
            gradient_norm = nn.utils.clip_grad_norm_(
                model.parameters(), float(recipe["gradient_clip"])
            )
            gradient_value = float(gradient_norm.detach().cpu())
            if not math.isfinite(gradient_value):
                raise ContractError("HistoryGRU gradient norm is non-finite")
            optimizer.step()
            optimizer_steps += 1
            maximum_gradient_norm = max(maximum_gradient_norm, gradient_value)
            numerator += float(torch.sum(losses.detach() * weights).cpu())
            denominator += float(weight_sum.detach().cpu())
        epoch_rows.append(
            {
                "epoch": epoch,
                "pre_update_stream_weighted_nll": numerator / denominator,
                "maximum_preclip_gradient_norm": maximum_gradient_norm,
                "example_visits": len(examples),
            }
        )
    model.eval().requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()) or model.training:
        raise ContractError("trained HistoryGRU did not enter frozen eval state")
    expected_steps = int(recipe["epochs"]) * math.ceil(len(examples) / batch_size)
    if optimizer_steps != expected_steps:
        raise ContractError("HistoryGRU optimizer-step budget differs")
    return {
        "family": family,
        "seed": int(seed),
        "epochs": int(recipe["epochs"]),
        "batch_size": batch_size,
        "optimizer_steps": optimizer_steps,
        "expected_optimizer_steps": expected_steps,
        "epoch_rows": epoch_rows,
        "final_state_sha256": state_dict_sha256(model.state_dict()),
    }


def _predict_logits(
    model: HistoryBeliefHead,
    examples: Sequence[_Example],
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    model.to(device).eval().requires_grad_(False)
    outputs: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            indices = list(range(start, min(start + batch_size, len(examples))))
            reader_logits, actions, statuses, lengths, _, _ = _collate(
                examples, indices, device=device
            )
            outputs.append(model(reader_logits, actions, statuses, lengths).detach().cpu())
    result = torch.cat(outputs, dim=0).float()
    if tuple(result.shape) != (len(examples), 2) or not bool(torch.isfinite(result).all()):
        raise ContractError("HistoryGRU selection logits are malformed")
    return result


def _tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _calibrate(
    logits: torch.Tensor,
    examples: Sequence[_Example],
    *,
    temperatures: Sequence[float],
) -> dict[str, Any]:
    targets = torch.tensor([example.target for example in examples], dtype=torch.long)
    weights = torch.tensor([example.weight for example in examples], dtype=torch.float64)
    if logits.shape[0] != targets.shape[0] or not math.isclose(
        float(weights.sum()), 1.0, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ContractError("selection predictions/weights are misaligned")
    scores: list[dict[str, float]] = []
    for temperature in temperatures:
        value = float(temperature)
        losses = F.cross_entropy(logits.double() / value, targets, reduction="none")
        nll = float(torch.sum(losses * weights) / weights.sum())
        if not math.isfinite(nll):
            raise ContractError("temperature selection NLL is non-finite")
        scores.append({"temperature": value, "root_weighted_nll": nll})
    minimum = min(item["root_weighted_nll"] for item in scores)
    tied = [item for item in scores if item["root_weighted_nll"] == minimum]
    selected = min(
        tied,
        key=lambda item: (abs(math.log(item["temperature"])), item["temperature"]),
    )
    return {
        "temperature_grid_scores": scores,
        "selected_temperature": selected["temperature"],
        "selected_root_weighted_nll": selected["root_weighted_nll"],
        "tie_break": "smallest absolute log distance to 1.0, then lower temperature",
        "selection_logits_sha256": _tensor_sha256(logits),
        "selection_targets_sha256": _tensor_sha256(targets),
        "selection_weights_sha256": _tensor_sha256(weights),
    }


def _checkpoint_path(output_dir: str | Path, family: str, seed: int) -> Path:
    return Path(output_dir) / "checkpoints" / family / f"seed_{int(seed)}.pt"


def _training_receipt_path(output_dir: str | Path, family: str, seed: int) -> Path:
    return Path(output_dir) / "receipts" / f"training_{family}_seed_{int(seed)}.json"


def _calibration_receipt_path(output_dir: str | Path, family: str, seed: int) -> Path:
    return Path(output_dir) / "receipts" / f"calibration_{family}_seed_{int(seed)}.json"


def _upstream_state_hash(bundle: V33ReaderBundle) -> str:
    return canonical_json_sha256(
        {
            "checkpoint_sha256": bundle.checkpoint_sha256,
            "t7_state_sha256": bundle.t7_state_sha256,
            "history_state_sha256": bundle.history_state_sha256,
            "source_config_sha256": bundle.source_config_sha256,
        }
    )


def _make_checkpoint(
    config: Mapping[str, Any],
    *,
    family: str,
    seed: int,
    model: HistoryBeliefHead,
    bundle: V33ReaderBundle,
    initial_state_sha256: str,
    config_sha256: str,
    implementation_sha256: str,
    formal: bool,
    train_data: Mapping[str, Any],
    training_run: Mapping[str, Any],
) -> dict[str, Any]:
    state = cpu_state_dict(model)
    state_hash = state_dict_sha256(state)
    return {
        "checkpoint_schema": STAGE1B_CHECKPOINT_SCHEMA,
        "protocol_id": config.get("protocol_id"),
        "family": family,
        "seed": int(seed),
        "final_epoch": 20,
        "checkpoint_selection": "fixed_final_registered_epoch",
        "config_sha256": config_sha256,
        "scientific_implementation_sha256": implementation_sha256,
        "formal": bool(formal),
        "history_model_config": dict(_history_config(config)),
        "model_state": state,
        "model_state_sha256": state_hash,
        "initial_state_sha256": initial_state_sha256,
        "initialization_source": (
            "seed_matched_v3_3_history_belief_head" if family == "adapted" else "seeded_random"
        ),
        "upstream_state_hash": _upstream_state_hash(bundle),
        "upstream_checkpoint_sha256": bundle.checkpoint_sha256,
        "upstream_t7_state_sha256": bundle.t7_state_sha256,
        "upstream_history_reference_sha256": bundle.history_state_sha256,
        "upstream_source_config_sha256": bundle.source_config_sha256,
        "training_example_data_sha256": train_data["example_data_sha256"],
        "training_optimizer_steps": training_run["optimizer_steps"],
        "architecture_identity": history_architecture_identity(
            _history_config(config), history=model, t7_reader=bundle.t7_reader
        ),
    }


def train_readers(
    config: Mapping[str, Any],
    *,
    histories: Mapping[str, Sequence[Mapping[str, Any]]] | Sequence[Mapping[str, Any]],
    logit_db: Mapping[str, str | Path] | str | Path,
    v33_dir: str | Path,
    output_dir: str | Path,
    device: str | torch.device,
    formal: bool = True,
) -> dict[str, Any]:
    """Train/freeze the two registered HistoryGRU families and calibrate all three.

    T7 never participates in autograd: its two-logit outputs are read only from
    the split-specific SQLite caches.  Adapted and scratch receive identical
    example order, optimizer, epoch, and checkpoint budgets for each seed.
    """

    recipe = _training_contract(config)
    rows_by_split = _normalise_histories(histories)
    config_sha256 = canonical_json_sha256(config)
    implementation_sha256 = _implementation_sha256()
    split_rows_sha256 = {
        split: _validate_history_split(config, rows, split=split, formal=formal)
        for split, rows in rows_by_split.items()
    }
    torch_device = torch.device(device)
    bundles = load_v33_checkpoint_grid(v33_dir, config=config, device=torch_device)
    if tuple(bundles) != _model_seeds(config):
        raise ContractError("loaded V3.3 seed order differs from the registration")
    before_t7 = {
        seed: state_dict_sha256(bundle.t7_reader.state_dict())
        for seed, bundle in bundles.items()
    }
    shuffle_seed = int(config["design"]["randomization"]["history_shuffle_seed"])
    output = Path(output_dir)
    training_receipts: dict[str, dict[str, Any]] = {family: {} for family in TRAINED_FAMILIES}
    calibration_receipts: dict[str, dict[str, Any]] = {family: {} for family in FAMILIES}
    checkpoint_grid: dict[str, dict[str, Any]] = {family: {} for family in TRAINED_FAMILIES}
    for seed, bundle in bundles.items():
        train_examples, train_data = _examples_for_seed(
            config,
            rows_by_split["train"],
            split="train",
            seed=seed,
            logit_path=_resolve_logit_path(logit_db, split="train"),
            bundles=bundles,
            config_sha256=config_sha256,
            formal=formal,
        )
        selection_examples, selection_data = _examples_for_seed(
            config,
            rows_by_split["selection"],
            split="selection",
            seed=seed,
            logit_path=_resolve_logit_path(logit_db, split="selection"),
            bundles=bundles,
            config_sha256=config_sha256,
            formal=formal,
        )
        adapted = HistoryBeliefHead(bundle.history_model_config, successor_feature_dim=2)
        adapted.load_state_dict(bundle.history_belief_head.state_dict(), strict=True)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        scratch = HistoryBeliefHead(bundle.history_model_config, successor_feature_dim=2)
        models: dict[str, HistoryBeliefHead] = {
            "adapted": adapted,
            "scratch": scratch,
            "zero_shot": bundle.history_belief_head,
        }
        for family in TRAINED_FAMILIES:
            model = models[family]
            initial_hash = state_dict_sha256(model.state_dict())
            if family == "adapted" and initial_hash != bundle.history_state_sha256:
                raise ContractError("adapted HistoryGRU did not start from its V3.3 state")
            training_run = _train_one(
                model,
                train_examples,
                seed=seed,
                family=family,
                recipe=recipe,
                shuffle_seed=shuffle_seed,
                device=torch_device,
            )
            checkpoint = _make_checkpoint(
                config,
                family=family,
                seed=seed,
                model=model,
                bundle=bundle,
                initial_state_sha256=initial_hash,
                config_sha256=config_sha256,
                implementation_sha256=implementation_sha256,
                formal=formal,
                train_data=train_data,
                training_run=training_run,
            )
            checkpoint_path = _checkpoint_path(output, family, seed)
            _torch_save(checkpoint_path, checkpoint)
            checkpoint_file_hash = file_sha256(checkpoint_path)
            checkpoint_grid[family][str(seed)] = {
                "path": str(checkpoint_path.resolve()),
                "file_sha256": checkpoint_file_hash,
                "model_state_sha256": checkpoint["model_state_sha256"],
                "final_epoch": 20,
            }
            training_receipt = {
                "receipt_schema": TRAINING_RECEIPT_SCHEMA,
                "protocol_id": config.get("protocol_id"),
                "family": family,
                "seed": int(seed),
                "config_sha256": config_sha256,
                "scientific_implementation_sha256": implementation_sha256,
                "formal": bool(formal),
                "training_split_rows_sha256": split_rows_sha256["train"],
                "training_data": train_data,
                "recipe": dict(recipe),
                "initial_state_sha256": initial_hash,
                "upstream_state_hash": _upstream_state_hash(bundle),
                "training_run": training_run,
                "checkpoint_path": str(checkpoint_path.resolve()),
                "checkpoint_file_sha256": checkpoint_file_hash,
                "checkpoint_model_state_sha256": checkpoint["model_state_sha256"],
            }
            training_receipt["receipt_sha256"] = canonical_json_sha256(training_receipt)
            receipt_path = _training_receipt_path(output, family, seed)
            _write_json(receipt_path, training_receipt)
            training_receipts[family][str(seed)] = {
                "path": str(receipt_path.resolve()),
                "file_sha256": file_sha256(receipt_path),
                "receipt_sha256": training_receipt["receipt_sha256"],
            }
        for family in FAMILIES:
            model = models[family]
            logits = _predict_logits(
                model,
                selection_examples,
                batch_size=int(recipe["batch_size"]),
                device=torch_device,
            )
            model_hash = state_dict_sha256(model.state_dict())
            if family == "zero_shot":
                state_source = {
                    "kind": "upstream_v3_3_history_belief_head",
                    "path": str(bundle.checkpoint_path),
                    "file_sha256": bundle.checkpoint_sha256,
                    "model_state_sha256": bundle.history_state_sha256,
                }
                if model_hash != bundle.history_state_sha256:
                    raise ContractError("zero-shot HistoryGRU differs from V3.3")
            else:
                state_source = dict(checkpoint_grid[family][str(seed)])
                if model_hash != state_source["model_state_sha256"]:
                    raise ContractError("calibration model differs from its final checkpoint")
            calibration = _calibrate(
                logits,
                selection_examples,
                temperatures=recipe["temperature_grid"],
            )
            receipt = {
                "receipt_schema": CALIBRATION_RECEIPT_SCHEMA,
                "protocol_id": config.get("protocol_id"),
                "family": family,
                "seed": int(seed),
                "config_sha256": config_sha256,
                "scientific_implementation_sha256": implementation_sha256,
                "formal": bool(formal),
                "selection_split_rows_sha256": split_rows_sha256["selection"],
                "selection_data": selection_data,
                "state_source": state_source,
                **calibration,
            }
            receipt["receipt_sha256"] = canonical_json_sha256(receipt)
            receipt_path = _calibration_receipt_path(output, family, seed)
            _write_json(receipt_path, receipt)
            calibration_receipts[family][str(seed)] = {
                "path": str(receipt_path.resolve()),
                "file_sha256": file_sha256(receipt_path),
                "receipt_sha256": receipt["receipt_sha256"],
                "selected_temperature": receipt["selected_temperature"],
                "selection_logits_sha256": receipt["selection_logits_sha256"],
            }
    after_t7 = {
        seed: state_dict_sha256(bundle.t7_reader.state_dict())
        for seed, bundle in bundles.items()
    }
    if before_t7 != after_t7 or before_t7 != {
        seed: bundle.t7_state_sha256 for seed, bundle in bundles.items()
    }:
        raise ContractError("a frozen seed-matched T7 state changed during reader training")
    summary = {
        "protocol_id": config.get("protocol_id"),
        "config_sha256": config_sha256,
        "scientific_implementation_sha256": implementation_sha256,
        "formal": bool(formal),
        "upstream_v33_grid": _upstream_grid(bundles),
        "reader_checkpoint_grid": checkpoint_grid,
        "training_receipts": training_receipts,
        "calibration_receipts": calibration_receipts,
        "split_rows_sha256": split_rows_sha256,
    }
    summary["summary_sha256"] = canonical_json_sha256(summary)
    _write_json(output / "receipts" / "training_summary.json", summary)
    return summary


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read receipt {path}") from error
    if not isinstance(value, dict):
        raise ContractError(f"receipt {path} is not a JSON object")
    return value


def _verify_self_receipt(value: Mapping[str, Any], *, field: str) -> None:
    claimed = value.get(field)
    payload = {key: item for key, item in value.items() if key != field}
    if not isinstance(claimed, str) or claimed != canonical_json_sha256(payload):
        raise ContractError(f"{field} does not verify")


def load_reader_checkpoint(
    path: str | Path,
    *,
    config: Mapping[str, Any],
    family: str,
    seed: int,
    device: str | torch.device = "cpu",
    expected_implementation_sha256: str | None = None,
) -> tuple[HistoryBeliefHead, dict[str, Any]]:
    if family not in TRAINED_FAMILIES:
        raise ContractError("only adapted/scratch have Stage 1B checkpoint files")
    source = Path(path)
    if source.name != f"seed_{int(seed)}.pt" or not source.is_file():
        raise ContractError("reader checkpoint filename/seed mapping differs")
    value = torch.load(source, map_location="cpu", weights_only=True)
    value = _as_mapping(value, name="Stage 1B reader checkpoint")
    config_sha256 = canonical_json_sha256(config)
    expected = {
        "checkpoint_schema": STAGE1B_CHECKPOINT_SCHEMA,
        "protocol_id": config.get("protocol_id"),
        "family": family,
        "seed": int(seed),
        "final_epoch": 20,
        "checkpoint_selection": "fixed_final_registered_epoch",
        "config_sha256": config_sha256,
    }
    if any(value.get(key) != wanted for key, wanted in expected.items()):
        raise ContractError("Stage 1B reader checkpoint scientific identity differs")
    if expected_implementation_sha256 is not None and value.get(
        "scientific_implementation_sha256"
    ) != expected_implementation_sha256:
        raise ContractError("reader checkpoint implementation identity differs")
    history_config = _as_mapping(value.get("history_model_config"), name="history model config")
    if dict(history_config) != dict(_history_config(config)):
        raise ContractError("reader checkpoint history architecture differs")
    state = _as_mapping(value.get("model_state"), name="reader model_state")
    if state_dict_sha256(state) != value.get("model_state_sha256"):
        raise ContractError("reader checkpoint model state digest differs")
    model = HistoryBeliefHead(history_config, successor_feature_dim=2).to(device)
    model.load_state_dict(state, strict=True)  # type: ignore[arg-type]
    model.eval().requires_grad_(False)
    return model, dict(value)


def _verify_training_receipt(
    path: Path,
    *,
    config: Mapping[str, Any],
    family: str,
    seed: int,
    checkpoint_path: Path,
    checkpoint: Mapping[str, Any],
    implementation_sha256: str,
) -> dict[str, Any]:
    value = _read_json(path)
    _verify_self_receipt(value, field="receipt_sha256")
    if (
        value.get("receipt_schema") != TRAINING_RECEIPT_SCHEMA
        or value.get("protocol_id") != config.get("protocol_id")
        or value.get("family") != family
        or value.get("seed") != int(seed)
        or value.get("config_sha256") != canonical_json_sha256(config)
        or value.get("scientific_implementation_sha256") != implementation_sha256
        or value.get("formal") is not True
        or value.get("checkpoint_file_sha256") != file_sha256(checkpoint_path)
        or value.get("checkpoint_model_state_sha256") != checkpoint.get(
            "model_state_sha256"
        )
    ):
        raise ContractError("training receipt/checkpoint binding differs")
    run = _as_mapping(value.get("training_run"), name="training run receipt")
    recipe = _training_contract(config)
    if (
        run.get("epochs") != recipe["epochs"]
        or run.get("expected_optimizer_steps") != run.get("optimizer_steps")
        or len(run.get("epoch_rows", ())) != recipe["epochs"]
    ):
        raise ContractError("training receipt does not prove the fixed training budget")
    return value


def _verify_calibration_receipt(
    path: Path,
    *,
    config: Mapping[str, Any],
    family: str,
    seed: int,
    state_sha256: str,
    implementation_sha256: str,
) -> dict[str, Any]:
    value = _read_json(path)
    _verify_self_receipt(value, field="receipt_sha256")
    if (
        value.get("receipt_schema") != CALIBRATION_RECEIPT_SCHEMA
        or value.get("protocol_id") != config.get("protocol_id")
        or value.get("family") != family
        or value.get("seed") != int(seed)
        or value.get("config_sha256") != canonical_json_sha256(config)
        or value.get("scientific_implementation_sha256") != implementation_sha256
        or value.get("formal") is not True
    ):
        raise ContractError("calibration receipt scientific identity differs")
    source = _as_mapping(value.get("state_source"), name="calibration state source")
    if source.get("model_state_sha256") != state_sha256:
        raise ContractError("calibration receipt binds a different model state")
    scores = value.get("temperature_grid_scores")
    if not isinstance(scores, Sequence) or len(scores) != 7:
        raise ContractError("calibration receipt lacks the complete temperature grid")
    registered = _training_contract(config)["temperature_grid"]
    observed = tuple(
        float(_as_mapping(item, name="temperature score")["temperature"])
        for item in scores
    )
    if observed != registered:
        raise ContractError("calibration receipt temperature grid differs")
    minimum = min(float(item["root_weighted_nll"]) for item in scores)
    tied = [item for item in scores if float(item["root_weighted_nll"]) == minimum]
    selected = min(
        tied,
        key=lambda item: (abs(math.log(float(item["temperature"]))), float(item["temperature"])),
    )
    if (
        float(value.get("selected_temperature", float("nan")))
        != float(selected["temperature"])
        or float(value.get("selected_root_weighted_nll", float("nan"))) != minimum
    ):
        raise ContractError("calibration receipt did not apply the registered selection rule")
    return value


def freeze_reader(
    config: Mapping[str, Any],
    *,
    v33_dir: str | Path,
    output_dir: str | Path,
    freeze_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify and globally freeze the five-seed reader/calibration artifact grid."""

    _training_contract(config)
    config_sha256 = canonical_json_sha256(config)
    implementation_sha256 = _implementation_sha256()
    bundles = load_v33_checkpoint_grid(v33_dir, config=config, device="cpu")
    output = Path(output_dir)
    reader_grid: dict[str, dict[str, Any]] = {family: {} for family in TRAINED_FAMILIES}
    training_grid: dict[str, dict[str, Any]] = {family: {} for family in TRAINED_FAMILIES}
    calibration_grid: dict[str, dict[str, Any]] = {family: {} for family in FAMILIES}
    for family in TRAINED_FAMILIES:
        directory = output / "checkpoints" / family
        expected_names = {f"seed_{seed}.pt" for seed in bundles}
        if {path.name for path in directory.glob("seed_*.pt")} != expected_names:
            raise ContractError(f"{family} checkpoint directory is not the exact five-seed grid")
        for seed, bundle in bundles.items():
            checkpoint_path = _checkpoint_path(output, family, seed)
            model, checkpoint = load_reader_checkpoint(
                checkpoint_path,
                config=config,
                family=family,
                seed=seed,
                expected_implementation_sha256=implementation_sha256,
            )
            if (
                checkpoint.get("formal") is not True
                or checkpoint.get("upstream_state_hash") != _upstream_state_hash(bundle)
                or checkpoint.get("upstream_checkpoint_sha256") != bundle.checkpoint_sha256
                or checkpoint.get("upstream_t7_state_sha256") != bundle.t7_state_sha256
                or checkpoint.get("upstream_history_reference_sha256")
                != bundle.history_state_sha256
            ):
                raise ContractError("reader checkpoint binds a different upstream V3.3 seed")
            if family == "adapted" and checkpoint.get(
                "initial_state_sha256"
            ) != bundle.history_state_sha256:
                raise ContractError("adapted checkpoint did not initialize from V3.3")
            state_hash = state_dict_sha256(model.state_dict())
            reader_grid[family][str(seed)] = {
                "path": str(checkpoint_path.resolve()),
                "file_sha256": file_sha256(checkpoint_path),
                "model_state_sha256": state_hash,
                "final_epoch": 20,
                "upstream_state_hash": _upstream_state_hash(bundle),
            }
            training_path = _training_receipt_path(output, family, seed)
            training = _verify_training_receipt(
                training_path,
                config=config,
                family=family,
                seed=seed,
                checkpoint_path=checkpoint_path,
                checkpoint=checkpoint,
                implementation_sha256=implementation_sha256,
            )
            training_grid[family][str(seed)] = {
                "path": str(training_path.resolve()),
                "file_sha256": file_sha256(training_path),
                "receipt_sha256": training["receipt_sha256"],
            }
    for family in FAMILIES:
        for seed, bundle in bundles.items():
            if family == "zero_shot":
                state_hash = bundle.history_state_sha256
            else:
                state_hash = reader_grid[family][str(seed)]["model_state_sha256"]
            path = _calibration_receipt_path(output, family, seed)
            calibration = _verify_calibration_receipt(
                path,
                config=config,
                family=family,
                seed=seed,
                state_sha256=state_hash,
                implementation_sha256=implementation_sha256,
            )
            calibration_grid[family][str(seed)] = {
                "path": str(path.resolve()),
                "file_sha256": file_sha256(path),
                "receipt_sha256": calibration["receipt_sha256"],
                "selected_temperature": float(calibration["selected_temperature"]),
                "selection_split_rows_sha256": calibration[
                    "selection_split_rows_sha256"
                ],
                "selection_logits_sha256": calibration["selection_logits_sha256"],
            }
    selection_digests = {
        item["selection_split_rows_sha256"]
        for family in calibration_grid.values()
        for item in family.values()
    }
    if len(selection_digests) != 1:
        raise ContractError("calibration receipts do not bind one common selection row bank")
    payload: dict[str, Any] = {
        "receipt_schema": FREEZE_RECEIPT_SCHEMA,
        "protocol_id": config.get("protocol_id"),
        "config_sha256": config_sha256,
        "scientific_implementation_sha256": implementation_sha256,
        "frozen_at_utc": _utc_now(),
        "upstream_v33_grid": _upstream_grid(bundles),
        "reader_checkpoint_grid": reader_grid,
        "training_receipts": training_grid,
        "calibration_receipts": calibration_grid,
        "selection_split_rows_sha256": next(iter(selection_digests)),
        "confirmation_generated_or_read": False,
    }
    payload["freeze_receipt_sha256"] = canonical_json_sha256(payload)
    destination = Path(freeze_path) if freeze_path is not None else output / "reader_freeze.json"
    _write_json(destination, payload)
    return payload


def verify_freeze_receipt(
    config: Mapping[str, Any],
    path: str | Path,
    *,
    require_current_implementation: bool = True,
) -> dict[str, Any]:
    value = _read_json(path)
    _verify_self_receipt(value, field="freeze_receipt_sha256")
    if (
        value.get("receipt_schema") != FREEZE_RECEIPT_SCHEMA
        or value.get("protocol_id") != config.get("protocol_id")
        or value.get("config_sha256") != canonical_json_sha256(config)
        or not isinstance(value.get("frozen_at_utc"), str)
    ):
        raise ContractError("reader freeze receipt scientific identity differs")
    try:
        frozen_at = datetime.fromisoformat(str(value["frozen_at_utc"]).replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError("reader freeze receipt timestamp is invalid") from error
    if frozen_at.tzinfo is None:
        raise ContractError("reader freeze receipt timestamp lacks a timezone")
    state = value.get("confirmation_generated_or_read")
    opened_at_value = value.get("confirmation_opened_at_utc")
    if not isinstance(state, bool):
        raise ContractError("reader freeze receipt confirmation state is invalid")
    if state is False and opened_at_value is not None:
        raise ContractError("unopened reader freeze receipt has an open timestamp")
    if state is True:
        if not isinstance(opened_at_value, str):
            raise ContractError("opened reader freeze receipt lacks its open timestamp")
        try:
            opened_at = datetime.fromisoformat(opened_at_value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ContractError("confirmation open timestamp is invalid") from error
        if opened_at.tzinfo is None or opened_at.astimezone(UTC) <= frozen_at.astimezone(UTC):
            raise ContractError("confirmation was not opened strictly after reader freeze")
    if require_current_implementation and value.get(
        "scientific_implementation_sha256"
    ) != _implementation_sha256():
        raise ContractError("reader freeze receipt binds a different scientific implementation")
    return value


def open_confirmation(
    config: Mapping[str, Any],
    freeze_path: str | Path,
) -> dict[str, Any]:
    """Atomically consume the one-shot unopened-confirmation state.

    A stable advisory lock serializes concurrent server processes; the receipt
    itself is then rewritten with the existing atomic replace helper.  Reopening
    an already consumed receipt fails closed.
    """

    destination = Path(freeze_path)
    lock_path = destination.with_suffix(destination.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            value = verify_freeze_receipt(
                config,
                destination,
                require_current_implementation=True,
            )
            if value.get("confirmation_generated_or_read") is not False:
                raise ContractError("formal confirmation has already been opened")
            opened = dict(value)
            opened["confirmation_generated_or_read"] = True
            opened["confirmation_opened_at_utc"] = _utc_now()
            opened.pop("freeze_receipt_sha256", None)
            opened["freeze_receipt_sha256"] = canonical_json_sha256(opened)
            _write_json(destination, opened)
            # Read through the public verifier after the atomic replacement so
            # callers receive exactly the durable, self-consistent payload.
            return verify_freeze_receipt(
                config,
                destination,
                require_current_implementation=True,
            )
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
