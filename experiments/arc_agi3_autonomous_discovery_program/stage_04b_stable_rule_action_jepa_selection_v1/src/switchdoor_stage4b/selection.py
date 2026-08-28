"""Deterministic development selection and pre-confirmation lock."""

from __future__ import annotations

import hashlib
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from switchdoor_stage4.config import scientific_config_sha256 as upstream_config_sha256
from switchdoor_stage4.data import data_paths as upstream_paths
from switchdoor_stage4.data import read_jsonl, require_dataset_receipt
from switchdoor_stage4.encoder import require_latent_receipt

from .config import PREDICTOR_IDS, READOUT_IDS, load_config, scientific_config_sha256
from .contracts import (
    ContractError,
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    read_json,
    write_new_json,
)
from .design import Job, development_jobs, stabilization_jobs
from .model import (
    DirectPolicy,
    build_predictor,
    build_readout,
    parameter_count,
    state_dict_sha256,
)
from .population import artifact_paths, prior_orbit_union_sha256, validate_selection_lock_value


def load_development_metrics(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    result = []
    for path in paths:
        row = read_json(path)
        if (
            row.get("schema") != "switchdoor-stage4b-development-metrics-v1"
            or row.get("protocol_id") != load_config()["protocol_id"]
            or row.get("scientific_config_sha256") != scientific_config_sha256()
            or row.get("development_splits") != ["validation", "exposed_confirmation"]
            or not isinstance(row.get("development_input_receipts"), dict)
            or row.get("confirmation_data_used") is not False
            or not isinstance(row.get("metrics"), dict)
            or not isinstance(row.get("training_lineage"), dict)
            or not isinstance(row.get("training_scales_sha256"), str)
            or len(row["training_scales_sha256"]) != 64
        ):
            raise ContractError(f"development metric is not selection-safe: {path}")
        result.append(row)
    identities = [(row["job_id"], row["checkpoint_epoch"], row["weight_mode"]) for row in result]
    if len(identities) != len(set(identities)):
        raise ContractError("duplicate development metric identity")
    return result


def _metric_identity(row: dict[str, Any]) -> tuple[str, int, str]:
    return (str(row["job_id"]), int(row["checkpoint_epoch"]), str(row["weight_mode"]))


def _expected_metric_identities(jobs: Iterable[Job]) -> set[tuple[str, int, str]]:
    checkpoints = tuple(
        int(value) for value in load_config()["training"]["registered_checkpoint_epochs"]
    )
    result: set[tuple[str, int, str]] = set()
    for job in jobs:
        modes = ("raw", "ema") if job.optimizer_recipe == "stabilized" else ("raw",)
        for epoch in checkpoints:
            if epoch <= job.max_epochs:
                result.update((job.job_id, epoch, mode) for mode in modes)
    return result


def _validate_metric_roster(rows: list[dict[str, Any]], jobs: Iterable[Job], *, label: str) -> str:
    jobs_by_id = {job.job_id: job for job in jobs}
    expected = _expected_metric_identities(jobs_by_id.values())
    observed = {_metric_identity(row) for row in rows}
    if observed != expected or len(rows) != len(expected):
        raise ContractError(f"{label} metric roster is not the exact registered Cartesian product")
    scale_hashes = {str(row["training_scales_sha256"]) for row in rows}
    if len(scale_hashes) != 1:
        raise ContractError(f"{label} jobs did not use one shared training-scale receipt")
    input_receipts = {canonical_sha256(row["development_input_receipts"]) for row in rows}
    if len(input_receipts) != 1:
        raise ContractError(f"{label} metrics do not share one development dataset identity")
    checkpoint_hashes = {str(row.get("checkpoint_sha256")) for row in rows}
    if len(checkpoint_hashes) != len(rows) or any(len(value) != 64 for value in checkpoint_hashes):
        raise ContractError(f"{label} metrics do not bind unique checkpoints")
    predictor_blocks: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    predictor_initials: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    predictor_schedules: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    broadcast_initials: dict[int, dict[str, set[tuple[str, int]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for row in rows:
        job = jobs_by_id.get(str(row["job_id"]))
        if job is None:
            raise ContractError(f"{label} contains a metric for an unregistered job")
        metrics = row["metrics"]
        lineage = row["training_lineage"]
        if (
            isinstance(row.get("checkpoint_epoch"), bool)
            or not isinstance(row.get("checkpoint_epoch"), int)
            or row.get("weight_mode") not in {"raw", "ema"}
            or not isinstance(row.get("checkpoint_sha256"), str)
            or len(row["checkpoint_sha256"]) != 64
            or not all(
                isinstance(lineage.get(key), str) and len(lineage[key]) == 64
                for key in ("initial_state_sha256", "schedule_sha256")
            )
            or any(
                isinstance(lineage.get(key), bool)
                or not isinstance(lineage.get(key), int)
                or lineage[key] <= 0
                for key in ("optimizer_steps", "parameter_count")
            )
        ):
            raise ContractError(f"{label} metric lacks training lineage")
        expected_common = {
            "kind": job.kind,
            "arm_id": job.arm_id,
            "candidate_id": job.candidate_id,
            "readout_id": job.readout_id,
            "optimizer_recipe": job.optimizer_recipe,
            "initialization_seed": job.initialization_seed,
            "order_seed": job.order_seed,
            "model_seed": job.model_seed,
        }
        for key, expected_value in expected_common.items():
            if expected_value is not None and metrics.get(key) != expected_value:
                raise ContractError(f"{label} metric label differs from its registered job")
        if job.kind == "predictor":
            block = (
                job.candidate_id,
                job.optimizer_recipe,
                row["checkpoint_epoch"],
                row["weight_mode"],
                job.initialization_seed,
                job.order_seed,
            )
            predictor_blocks[block].append(row)
            predictor_initials[(job.candidate_id, job.initialization_seed)].add(
                str(lineage["initial_state_sha256"])
            )
            predictor_schedules[(job.candidate_id, job.optimizer_recipe, job.order_seed)].add(
                str(lineage["schedule_sha256"])
            )
            if job.candidate_id in PREDICTOR_IDS[:3]:
                broadcast_initials[int(job.initialization_seed)][str(job.candidate_id)].add(
                    (str(lineage["initial_state_sha256"]), int(lineage["parameter_count"]))
                )
    for group in predictor_blocks.values():
        if {row["metrics"]["arm_id"] for row in group} != {
            "oracle_rule_jepa",
            "rule_blind_jepa",
        }:
            raise ContractError(f"{label} predictor arm pair is incomplete")
        for field in (
            "initial_state_sha256",
            "schedule_sha256",
            "optimizer_steps",
            "parameter_count",
        ):
            if len({row["training_lineage"][field] for row in group}) != 1:
                raise ContractError(f"{label} oracle/blind training lineage is not paired")
    if any(len(values) != 1 for values in predictor_initials.values()) or any(
        len(values) != 1 for values in predictor_schedules.values()
    ):
        raise ContractError(f"{label} reused initialization/order seeds changed their lineage")
    expected_broadcast = set(PREDICTOR_IDS[:3])
    for init_seed in load_config()["training"]["development_initialization_seeds"]:
        candidate_lineage = broadcast_initials[int(init_seed)]
        if set(candidate_lineage) != expected_broadcast or any(
            len(values) != 1 for values in candidate_lineage.values()
        ):
            raise ContractError(f"{label} broadcast P0/P1/P2 initialization block is incomplete")
        if len({next(iter(values)) for values in candidate_lineage.values()}) != 1:
            raise ContractError(
                f"{label} broadcast P0/P1/P2 do not share the registered initial state"
            )
    return next(iter(scale_hashes))


def _development_metric_coverage(
    upstream_artifact_root: str | Path,
) -> dict[str, dict[str, set[str]]]:
    rows = []
    for split in ("validation", "confirmation"):
        require_dataset_receipt(split, upstream_artifact_root)
        require_latent_receipt(split, upstream_artifact_root)
        rows.extend(
            read_jsonl(upstream_paths(upstream_artifact_root)["transitions"] / f"{split}.jsonl")
        )
    all_roots = {str(row.get("root_id")) for row in rows}
    decision_roots = {str(row.get("root_id")) for row in rows if row.get("decision") is True}
    if len(all_roots) != 192 or len(decision_roots) != 168:
        raise ContractError("development upstream root roster changed")
    informative_roots = {
        str(row.get("root_id")) for row in rows if row.get("informative_rule_twin") is True
    }
    neutral_roots = {
        str(row.get("root_id")) for row in rows if row.get("informative_rule_twin") is False
    }
    state_roots = {str(row.get("root_id")) for row in rows if row.get("role") == "door_state"}
    gold_move_roots = {
        str(row.get("root_id"))
        for row in rows
        if row.get("decision") is True and row.get("gold_action") not in {"INTERACT", "None"}
    }
    coverage = {
        "predictor": {
            "decoder_free_rule_assignment": informative_roots,
            "five_action_successor_assignment": decision_roots,
            "informative_absolute_nrmse": informative_roots,
            "informative_rule_delta_nrmse": informative_roots,
            "neutral_absolute_nrmse": neutral_roots,
            "neutral_false_rule_contrast": neutral_roots,
            "predicted_rule_contrast": informative_roots,
            "state_donor_assignment": state_roots,
            "true_rule_contrast": informative_roots,
        },
        "readout": {
            "false_interact_rate_when_gold_move": gold_move_roots,
            "gold_minus_best_other_margin": decision_roots,
            "gold_minus_interact_margin": gold_move_roots,
            "gold_move_accuracy": gold_move_roots,
            "real_next_first_action_accuracy": decision_roots,
        },
        "direct_policy": {"first_action_accuracy": decision_roots},
    }
    if any(not roots for by_name in coverage.values() for roots in by_name.values()):
        raise ContractError("development metric coverage contains an empty registered denominator")
    if (
        set().union(*coverage["predictor"].values()) != all_roots
        or set().union(*coverage["readout"].values()) != decision_roots
    ):
        raise ContractError("development metric coverage does not span its registered root roster")
    return coverage


def _validate_development_metric_payload(
    row: dict[str, Any], job: Job, expected_coverage: dict[str, set[str]]
) -> None:
    metrics = row.get("metrics")
    if not isinstance(metrics, dict) or metrics.get("kind") != job.kind:
        raise ContractError("development metric kind changed")
    expected_root_ids = set().union(*expected_coverage.values())
    expected_roots = len(expected_root_ids)
    root_metrics = metrics.get("root_metrics")
    aggregate = metrics.get("aggregate")
    if (
        metrics.get("root_count") != expected_roots
        or not isinstance(root_metrics, dict)
        or len(root_metrics) != expected_roots
        or not isinstance(aggregate, dict)
    ):
        raise ContractError("development evaluation root denominator changed")
    if set(root_metrics) != expected_root_ids:
        raise ContractError("development evaluation used a different upstream root roster")
    expected_names = set(expected_coverage)
    observed_names: set[str] = set()
    values_by_name: dict[str, list[float]] = defaultdict(list)
    roots_by_name: dict[str, set[str]] = defaultdict(set)
    probability_names = {
        "decoder_free_rule_assignment",
        "five_action_successor_assignment",
        "state_donor_assignment",
        "false_interact_rate_when_gold_move",
        "gold_move_accuracy",
        "real_next_first_action_accuracy",
        "first_action_accuracy",
    }
    nonnegative_names = {
        "informative_absolute_nrmse",
        "informative_rule_delta_nrmse",
        "neutral_absolute_nrmse",
        "neutral_false_rule_contrast",
        "predicted_rule_contrast",
        "true_rule_contrast",
    }
    for root_id, root_value in root_metrics.items():
        if not isinstance(root_value, dict) or not root_value:
            raise ContractError("development root metric row is malformed")
        if not set(root_value) <= expected_names:
            raise ContractError("development root metric contains an unregistered field")
        observed_names.update(str(name) for name in root_value)
        for name, raw_value in root_value.items():
            if (
                not isinstance(raw_value, (int, float))
                or isinstance(raw_value, bool)
                or not math.isfinite(float(raw_value))
                or (name in probability_names and not 0.0 <= float(raw_value) <= 1.0)
                or (name in nonnegative_names and float(raw_value) < 0.0)
            ):
                raise ContractError("development root metric is outside its registered range")
            values_by_name[str(name)].append(float(raw_value))
            roots_by_name[str(name)].add(str(root_id))
    if observed_names != expected_names or set(aggregate) != expected_names:
        raise ContractError("development evaluation metric schema changed")
    if any(roots_by_name[name] != expected_coverage[name] for name in expected_names):
        raise ContractError("development metric used a different registered root denominator")
    for name, values in values_by_name.items():
        raw_aggregate = aggregate.get(name)
        if (
            not isinstance(raw_aggregate, (int, float))
            or isinstance(raw_aggregate, bool)
            or not math.isfinite(float(raw_aggregate))
            or not math.isclose(
                float(raw_aggregate), statistics.fmean(values), rel_tol=1e-9, abs_tol=1e-12
            )
        ):
            raise ContractError("development aggregate is not derivable from its root rows")


def _model_key(job: Job) -> tuple[str, str]:
    if job.kind == "predictor" and job.candidate_id is not None:
        return (job.kind, job.candidate_id)
    if job.kind == "readout":
        return (job.kind, "shared_scalar_readout")
    if job.kind == "direct_policy":
        return (job.kind, "shared_direct_policy")
    raise ContractError("cannot build the registered model for a development job")


def _build_registered_model(job: Job) -> torch.nn.Module:
    if job.kind == "predictor" and job.candidate_id is not None:
        return build_predictor(job.candidate_id, load_config()["predictor_model"])
    if job.kind == "readout":
        return build_readout(load_config()["readout_model"])
    if job.kind == "direct_policy":
        return DirectPolicy(load_config()["predictor_model"])
    raise ContractError("cannot build the registered model for a development job")


def _job_seed(job: Job) -> int:
    seed = job.initialization_seed if job.kind == "predictor" else job.model_seed
    if seed is None:
        raise ContractError("development job lacks its model initialization seed")
    return int(seed)


def validate_development_artifacts(
    metric_paths: Iterable[str | Path],
    rows: list[dict[str, Any]],
    jobs: Iterable[Job],
    *,
    artifact_root: str | Path,
    upstream_artifact_root: str | Path,
    expected_training_scales: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rebind every selection metric to its immutable job receipt and checkpoint."""

    metric_paths = tuple(Path(path) for path in metric_paths)
    jobs = tuple(jobs)
    if len(metric_paths) != len(rows):
        raise ContractError("development metric paths and rows are misaligned")
    paths = artifact_paths(artifact_root)
    expected_coverage = _development_metric_coverage(upstream_artifact_root)
    from .training import (
        expected_schedule_sha,
        expected_training_contract,
        training_denominators,
    )

    denominators = training_denominators(upstream_artifact_root)
    expected_scale_sha256 = expected_training_scales.get("_receipt_sha256")
    scale_names = (
        "residual_rms",
        "rule_delta_rms",
        "robust_distance_mean",
        "robust_distance_std",
    )
    expected_scale_values = {key: expected_training_scales.get(key) for key in scale_names}
    if not isinstance(expected_scale_sha256, str) or len(expected_scale_sha256) != 64:
        raise ContractError("development artifact audit lacks the recomputed scale receipt")
    jobs_by_id = {job.job_id: job for job in jobs}
    rows_by_job: dict[str, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for metric_path, row in zip(metric_paths, rows, strict=True):
        job_id = str(row.get("job_id"))
        if job_id not in jobs_by_id:
            raise ContractError("development artifact roster contains an unknown job")
        rows_by_job[job_id].append((metric_path, row))
    if set(rows_by_job) != set(jobs_by_id):
        raise ContractError("development artifact roster omits a registered job")

    job_receipts: list[dict[str, Any]] = []
    checkpoint_receipts: list[dict[str, Any]] = []
    model_templates: dict[tuple[str, str], torch.nn.Module] = {}
    initial_states: dict[tuple[tuple[str, str], int], tuple[str, int]] = {}
    for job in sorted(jobs, key=lambda item: item.job_id):
        registered_schedule_sha256 = expected_schedule_sha(job, upstream_artifact_root)
        receipt_path = paths["job_receipts"] / f"{job.job_id}.json"
        receipt = read_json(receipt_path)
        details = receipt.get("details")
        if (
            receipt.get("schema") != "switchdoor-stage4b-training-job-v1"
            or receipt.get("protocol_id") != load_config()["protocol_id"]
            or receipt.get("scientific_config_sha256") != scientific_config_sha256()
            or receipt.get("upstream_scientific_config_sha256") != upstream_config_sha256()
            or receipt.get("job") != job.to_dict()
            or receipt.get("job_identity_sha256") != canonical_sha256(job.to_dict())
            or receipt.get("training_scales_sha256") != expected_scale_sha256
            or receipt.get("scales") != expected_scale_values
            or not isinstance(details, dict)
            or details.get("schedule_sha256") != registered_schedule_sha256
            or not isinstance(details.get("checkpoints"), list)
        ):
            raise ContractError(f"development job receipt changed: {job.job_id}")
        job_rows = rows_by_job[job.job_id]
        for _, row in job_rows:
            _validate_development_metric_payload(
                row,
                job,
                expected_coverage[job.kind],
            )
        scale_hashes = {str(row["training_scales_sha256"]) for _, row in job_rows}
        if scale_hashes != {str(receipt["training_scales_sha256"])}:
            raise ContractError("development receipt and metric scales are not bound")
        lineages = [row["training_lineage"] for _, row in job_rows]
        for key in ("initial_state_sha256", "schedule_sha256", "parameter_count"):
            values = {lineage[key] for lineage in lineages}
            if len(values) != 1 or details.get(key) != next(iter(values)):
                raise ContractError(f"development receipt changed its {key}")
        if details.get("optimizer_steps") != max(
            int(lineage["optimizer_steps"]) for lineage in lineages
        ):
            raise ContractError("development receipt changed its optimizer-step denominator")
        trace = details.get("trace")
        if (
            not isinstance(trace, list)
            or len(trace) != job.max_epochs
            or [row.get("epoch") for row in trace if isinstance(row, dict)]
            != list(range(1, job.max_epochs + 1))
        ):
            raise ContractError("development training trace epoch denominator changed")
        for trace_row in trace:
            if not isinstance(trace_row, dict) or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                for key, value in trace_row.items()
                if key != "epoch"
            ):
                raise ContractError("development training trace is malformed")

        model_key = _model_key(job)
        if model_key not in model_templates:
            model_templates[model_key] = _build_registered_model(job)
        template = model_templates[model_key]
        seed_key = (model_key, _job_seed(job))
        if seed_key not in initial_states:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed_key[1])
                initial_model = _build_registered_model(job)
            initial_states[seed_key] = (
                state_dict_sha256(initial_model.state_dict()),
                parameter_count(initial_model),
            )
        expected_initial_sha, expected_parameters = initial_states[seed_key]
        if (
            details.get("initial_state_sha256") != expected_initial_sha
            or details.get("parameter_count") != expected_parameters
        ):
            raise ContractError("development job did not use the registered model initialization")

        recorded = details["checkpoints"]
        try:
            recorded_by_key = {
                (int(item["epoch"]), str(item["weight_mode"])): item for item in recorded
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("development receipt has a malformed checkpoint row") from exc
        expected_keys = {
            (int(row["checkpoint_epoch"]), str(row["weight_mode"])) for _, row in job_rows
        }
        if set(recorded_by_key) != expected_keys or len(recorded_by_key) != len(recorded):
            raise ContractError("development receipt checkpoint roster changed")

        for metric_path, row in sorted(job_rows, key=lambda item: _metric_identity(item[1])):
            epoch = int(row["checkpoint_epoch"])
            weight_mode = str(row["weight_mode"])
            checkpoint_record = recorded_by_key[(epoch, weight_mode)]
            checkpoint_path = paths["checkpoints"] / job.job_id / f"epoch_{epoch}_{weight_mode}.pt"
            if Path(str(checkpoint_record.get("path"))).resolve() != checkpoint_path.resolve():
                raise ContractError("development receipt points at an unexpected checkpoint")
            if not checkpoint_path.is_file():
                raise ContractError("development checkpoint file is missing")
            checkpoint_sha = file_sha256(checkpoint_path)
            if checkpoint_sha != row.get("checkpoint_sha256"):
                raise ContractError("development metric is not bound to its checkpoint bytes")
            try:
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                raise ContractError("cannot load a development checkpoint") from exc
            if (
                not isinstance(checkpoint, dict)
                or checkpoint.get("protocol_id") != load_config()["protocol_id"]
                or checkpoint.get("scientific_config_sha256") != scientific_config_sha256()
                or checkpoint.get("job") != job.to_dict()
                or checkpoint.get("epoch") != epoch
                or checkpoint.get("weight_mode") != weight_mode
                or checkpoint.get("training_scales_sha256") != expected_scale_sha256
                or checkpoint.get("residual_scale") != expected_scale_values["residual_rms"]
                or checkpoint.get("rule_delta_scale") != expected_scale_values["rule_delta_rms"]
                or checkpoint.get("robust_distance_mean")
                != expected_scale_values["robust_distance_mean"]
                or checkpoint.get("robust_distance_std")
                != expected_scale_values["robust_distance_std"]
                or checkpoint.get("training_lineage") != row["training_lineage"]
                or not isinstance(checkpoint.get("model_state"), dict)
            ):
                raise ContractError("development checkpoint scientific identity changed")
            try:
                template.load_state_dict(checkpoint["model_state"], strict=True)
            except (RuntimeError, TypeError, ValueError) as exc:
                raise ContractError(
                    "development checkpoint does not fit its registered model"
                ) from exc
            if parameter_count(template) != int(row["training_lineage"]["parameter_count"]) or any(
                not torch.isfinite(tensor).all()
                for tensor in checkpoint["model_state"].values()
                if isinstance(tensor, torch.Tensor)
            ):
                raise ContractError("development checkpoint parameter contract changed")
            model_sha = state_dict_sha256(checkpoint["model_state"])
            if model_sha != checkpoint_record.get("model_state_sha256"):
                raise ContractError("development checkpoint state differs from its job receipt")
            if model_sha == expected_initial_sha:
                raise ContractError("development checkpoint is still at its initial model state")
            expected_examples, expected_steps_per_epoch = expected_training_contract(
                job, denominators
            )
            if job.kind == "readout":
                training_examples = details.get("training_examples")
                if (
                    isinstance(training_examples, bool)
                    or not isinstance(training_examples, int)
                    or training_examples != expected_examples
                ):
                    raise ContractError("readout training denominator changed")
            if (
                job.kind == "direct_policy"
                and details.get("training_examples") != expected_examples
            ):
                raise ContractError("direct-policy training denominator changed")
            if int(row["training_lineage"]["optimizer_steps"]) != (
                epoch * expected_steps_per_epoch
            ):
                raise ContractError("development checkpoint optimizer-step denominator changed")
            checkpoint_receipts.append(
                {
                    "job_id": job.job_id,
                    "checkpoint_epoch": epoch,
                    "weight_mode": weight_mode,
                    "checkpoint_sha256": checkpoint_sha,
                    "model_state_sha256": model_sha,
                    "checkpoint_server_internal_path_record": str(checkpoint_path.resolve()),
                    "metric_sha256": file_sha256(metric_path),
                    "metric_server_internal_path_record": str(metric_path.resolve()),
                }
            )
        job_receipts.append(
            {
                "job_id": job.job_id,
                "sha256": file_sha256(receipt_path),
                "server_internal_path_record": str(receipt_path.resolve()),
            }
        )
    return job_receipts, checkpoint_receipts


def _metric(row: dict[str, Any], name: str) -> float:
    try:
        value = float(row["metrics"]["aggregate"][name])
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"development metric is missing {name}") from exc
    if not (-float("inf") < value < float("inf")):
        raise ContractError(f"development metric is non-finite: {name}")
    return value


def summarize_predictor_variants(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    predictor_rows = [row for row in rows if row["metrics"].get("kind") == "predictor"]
    groups: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in predictor_rows:
        metrics = row["metrics"]
        key = (
            str(metrics["candidate_id"]),
            str(metrics["optimizer_recipe"]),
            int(row["checkpoint_epoch"]),
            str(row["weight_mode"]),
        )
        groups[key].append(row)
    config = load_config()
    init_seeds = tuple(config["training"]["development_initialization_seeds"])
    order_seeds = tuple(config["training"]["development_order_seeds"])
    neutral_limit = float(
        config["development_selection"]["neutral_nrmse_relative_noninferiority_max"]
    )
    minimum_positive = int(config["development_selection"]["minimum_positive_initialization_seeds"])
    simplicity = {
        row["candidate_id"]: int(row["simplicity_rank"]) for row in config["predictor_candidates"]
    }
    summaries = []
    for key, group in groups.items():
        candidate_id, optimizer_recipe, checkpoint_epoch, weight_mode = key
        expected = {
            (int(init_seed), int(order_seed), arm_id)
            for init_seed in init_seeds
            for order_seed in order_seeds
            for arm_id in ("oracle_rule_jepa", "rule_blind_jepa")
        }
        observed = {
            (
                int(row["metrics"]["initialization_seed"]),
                int(row["metrics"]["order_seed"]),
                str(row["metrics"]["arm_id"]),
            )
            for row in group
        }
        failure_codes = []
        if observed != expected:
            failure_codes.append("INCOMPLETE_INIT_ORDER_ARM_BLOCK")
        lookup = {
            (
                int(row["metrics"]["initialization_seed"]),
                int(row["metrics"]["order_seed"]),
                str(row["metrics"]["arm_id"]),
            ): row
            for row in group
        }
        per_seed = []
        if not failure_codes:
            for init_seed in init_seeds:
                arm_means: dict[str, dict[str, float]] = {}
                for arm_id in ("oracle_rule_jepa", "rule_blind_jepa"):
                    arm_rows = [
                        lookup[(int(init_seed), int(order_seed), arm_id)]
                        for order_seed in order_seeds
                    ]
                    arm_means[arm_id] = {
                        metric: statistics.fmean(_metric(row, metric) for row in arm_rows)
                        for metric in (
                            "informative_absolute_nrmse",
                            "informative_rule_delta_nrmse",
                            "decoder_free_rule_assignment",
                            "neutral_absolute_nrmse",
                            "five_action_successor_assignment",
                            "state_donor_assignment",
                        )
                    }
                oracle = arm_means["oracle_rule_jepa"]
                blind = arm_means["rule_blind_jepa"]
                neutral_ratio = oracle["neutral_absolute_nrmse"] / max(
                    blind["neutral_absolute_nrmse"], 1e-12
                )
                positive = bool(
                    oracle["informative_absolute_nrmse"] < blind["informative_absolute_nrmse"]
                    and oracle["informative_rule_delta_nrmse"]
                    < blind["informative_rule_delta_nrmse"]
                    and oracle["decoder_free_rule_assignment"]
                    > blind["decoder_free_rule_assignment"]
                    and neutral_ratio <= neutral_limit
                    and oracle["five_action_successor_assignment"] > 0.5
                    and oracle["state_donor_assignment"] > 0.5
                )
                per_seed.append(
                    {
                        "initialization_seed": int(init_seed),
                        "positive": positive,
                        "oracle_delta_nrmse": oracle["informative_rule_delta_nrmse"],
                        "assignment_delta": (
                            oracle["decoder_free_rule_assignment"]
                            - blind["decoder_free_rule_assignment"]
                        ),
                        "oracle_absolute_nrmse": oracle["informative_absolute_nrmse"],
                        "neutral_ratio": neutral_ratio,
                    }
                )
        positive_count = sum(bool(row["positive"]) for row in per_seed)
        summaries.append(
            {
                "candidate_id": candidate_id,
                "optimizer_recipe": optimizer_recipe,
                "checkpoint_epoch": checkpoint_epoch,
                "weight_mode": weight_mode,
                "complete": not failure_codes,
                "eligible": not failure_codes and positive_count >= minimum_positive,
                "positive_initialization_seed_count": positive_count,
                "worst_initialization_seed_rule_delta_nrmse": (
                    max(row["oracle_delta_nrmse"] for row in per_seed) if per_seed else 1e30
                ),
                "worst_initialization_seed_rule_assignment_delta": (
                    min(row["assignment_delta"] for row in per_seed) if per_seed else -1e30
                ),
                "mean_informative_absolute_nrmse": (
                    statistics.fmean(row["oracle_absolute_nrmse"] for row in per_seed)
                    if per_seed
                    else 1e30
                ),
                "simplicity_rank": simplicity.get(candidate_id, 999),
                "failure_codes": failure_codes,
            }
        )
    return summaries


def _predictor_rank(row: dict[str, Any]) -> tuple[Any, ...]:
    optimizer_rank = {"registered": 0, "stabilized": 1}
    weight_rank = {"raw": 0, "ema": 1}
    return (
        -int(row["positive_initialization_seed_count"]),
        float(row["worst_initialization_seed_rule_delta_nrmse"]),
        -float(row["worst_initialization_seed_rule_assignment_delta"]),
        float(row["mean_informative_absolute_nrmse"]),
        int(row["simplicity_rank"]),
        optimizer_rank.get(str(row["optimizer_recipe"]), 999),
        int(row["checkpoint_epoch"]),
        weight_rank.get(str(row["weight_mode"]), 999),
        str(row["candidate_id"]),
    )


def summarize_readout_variants(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    readout_rows = [row for row in rows if row["metrics"].get("kind") == "readout"]
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in readout_rows:
        groups[
            (
                str(row["metrics"]["readout_id"]),
                int(row["checkpoint_epoch"]),
                str(row["weight_mode"]),
            )
        ].append(row)
    config = load_config()
    expected_seeds = set(config["training"]["development_readout_seeds"])
    simplicity = {
        row["readout_id"]: int(row["simplicity_rank"]) for row in config["readout_candidates"]
    }
    summaries = []
    for key, group in groups.items():
        readout_id, checkpoint_epoch, weight_mode = key
        observed_seeds = {int(row["metrics"]["model_seed"]) for row in group}
        complete = observed_seeds == expected_seeds and len(group) == len(expected_seeds)
        accuracies = [_metric(row, "real_next_first_action_accuracy") for row in group]
        move = [_metric(row, "gold_move_accuracy") for row in group]
        summaries.append(
            {
                "readout_id": readout_id,
                "checkpoint_epoch": checkpoint_epoch,
                "weight_mode": weight_mode,
                "complete": complete,
                "worst_seed_real_next_first_action_accuracy": (
                    min(accuracies) if complete else -1e30
                ),
                "mean_gold_move_accuracy": statistics.fmean(move) if complete else -1e30,
                "simplicity_rank": simplicity.get(readout_id, 999),
                "failure_codes": [] if complete else ["INCOMPLETE_READOUT_SEED_BLOCK"],
            }
        )
    return summaries


def _readout_rank(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        -float(row["worst_seed_real_next_first_action_accuracy"]),
        -float(row["mean_gold_move_accuracy"]),
        int(row["simplicity_rank"]),
        int(row["checkpoint_epoch"]),
        str(row["readout_id"]),
    )


def summarize_policy_variants(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    policy_rows = [row for row in rows if row["metrics"].get("kind") == "direct_policy"]
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in policy_rows:
        groups[
            (
                str(row["metrics"]["arm_id"]),
                int(row["checkpoint_epoch"]),
                str(row["weight_mode"]),
            )
        ].append(row)
    expected_seeds = set(load_config()["training"]["development_policy_seeds"])
    result = []
    for (arm_id, epoch, weight_mode), group in sorted(groups.items()):
        observed = {int(row["metrics"]["model_seed"]) for row in group}
        complete = observed == expected_seeds and len(group) == len(expected_seeds)
        accuracies = [_metric(row, "first_action_accuracy") for row in group]
        result.append(
            {
                "arm_id": arm_id,
                "checkpoint_epoch": epoch,
                "weight_mode": weight_mode,
                "complete": complete,
                "mean_first_action_accuracy": (statistics.fmean(accuracies) if complete else -1e30),
                "worst_seed_first_action_accuracy": min(accuracies) if complete else -1e30,
                "diagnostic_only": True,
                "failure_codes": [] if complete else ["INCOMPLETE_POLICY_SEED_BLOCK"],
            }
        )
    return result


def _initial_selection_from_rows(
    rows: list[dict[str, Any]], *, training_scales_sha256: str
) -> dict[str, Any]:
    predictor = [
        row
        for row in summarize_predictor_variants(rows)
        if row["optimizer_recipe"] == "registered" and row["weight_mode"] == "raw"
    ]
    readout = summarize_readout_variants(rows)
    policy = summarize_policy_variants(rows)
    if not predictor or not readout:
        raise ContractError("initial selection lacks predictor or readout candidates")
    if {row["candidate_id"] for row in predictor} != set(PREDICTOR_IDS):
        raise ContractError("initial selection lacks one or more predictor candidates")
    if {row["readout_id"] for row in readout} != set(READOUT_IDS):
        raise ContractError("initial selection lacks one or more readout candidates")
    if {(row["arm_id"], row["checkpoint_epoch"], row["weight_mode"]) for row in policy} != {
        (arm, epoch, "raw")
        for arm in ("oracle_rule_policy", "rule_blind_policy")
        for epoch in (20, 40)
    } or not all(row["complete"] for row in policy):
        raise ContractError("initial selection lacks the registered direct-policy diagnostics")
    predictor_winner = min((row for row in predictor if row["complete"]), key=_predictor_rank)
    readout_winner = min((row for row in readout if row["complete"]), key=_readout_rank)
    return {
        "schema": "switchdoor-stage4b-initial-selection-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "predictor_variants": sorted(predictor, key=_predictor_rank),
        "readout_variants": sorted(readout, key=_readout_rank),
        "direct_policy_diagnostics": policy,
        "provisional_predictor": predictor_winner,
        "selected_readout": readout_winner,
        "training_scales_sha256": training_scales_sha256,
        "development_metric_roster_sha256": canonical_sha256(
            sorted(_metric_identity(row) for row in rows)
        ),
        "old_confirmation_used_only_as_development": True,
        "fresh_confirmation_used": False,
    }


def initial_selection(metric_paths: Iterable[str | Path]) -> dict[str, Any]:
    rows = load_development_metrics(metric_paths)
    scale_sha = _validate_metric_roster(rows, development_jobs(), label="initial development")
    return _initial_selection_from_rows(rows, training_scales_sha256=scale_sha)


def final_selection(initial: dict[str, Any], metric_paths: Iterable[str | Path]) -> dict[str, Any]:
    if (
        initial.get("schema") != "switchdoor-stage4b-initial-selection-v1"
        or initial.get("scientific_config_sha256") != scientific_config_sha256()
        or initial.get("fresh_confirmation_used") is not False
    ):
        raise ContractError("initial selection is not bound to this protocol")
    candidate_id = str(initial["provisional_predictor"]["candidate_id"])
    rows = load_development_metrics(metric_paths)
    all_jobs = (*development_jobs(), *stabilization_jobs(candidate_id))
    scale_sha = _validate_metric_roster(rows, all_jobs, label="final development")
    development_ids = {job.job_id for job in development_jobs()}
    recomputed_initial = _initial_selection_from_rows(
        [row for row in rows if row["job_id"] in development_ids],
        training_scales_sha256=scale_sha,
    )
    if canonical_sha256(recomputed_initial) != canonical_sha256(initial):
        raise ContractError("initial selection does not match the supplied development metrics")
    variants = [
        row for row in summarize_predictor_variants(rows) if row["candidate_id"] == candidate_id
    ]
    if not variants or {row["optimizer_recipe"] for row in variants} != {
        "registered",
        "stabilized",
    }:
        raise ContractError("optimizer refinement metrics are incomplete")
    winner = min((row for row in variants if row["complete"]), key=_predictor_rank)
    readout = dict(initial["selected_readout"])
    return {
        "schema": "switchdoor-stage4b-final-development-selection-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "structural_candidate_id": candidate_id,
        "initial_selection": initial,
        "optimizer_variants": sorted(variants, key=_predictor_rank),
        "selected_pipeline": {
            "candidate_id": candidate_id,
            "optimizer_recipe": winner["optimizer_recipe"],
            "checkpoint_epoch": winner["checkpoint_epoch"],
            "weight_mode": winner["weight_mode"],
            "predictor_development_eligible": winner["eligible"],
            "readout_id": readout["readout_id"],
            "readout_checkpoint_epoch": readout["checkpoint_epoch"],
            "readout_weight_mode": readout["weight_mode"],
        },
        "no_eligible_candidate_policy_applied": not bool(winner["eligible"]),
        "training_scales_sha256": scale_sha,
        "development_metric_roster_sha256": canonical_sha256(
            sorted(_metric_identity(row) for row in rows)
        ),
        "fresh_confirmation_used": False,
    }


def create_selection_lock(
    final: dict[str, Any],
    *,
    metric_paths: Iterable[str | Path],
    artifact_root: str | Path,
    upstream_artifact_root: str | Path,
    training_scales: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    if (
        final.get("schema") != "switchdoor-stage4b-final-development-selection-v1"
        or final.get("scientific_config_sha256") != scientific_config_sha256()
        or final.get("fresh_confirmation_used") is not False
    ):
        raise ContractError("final development selection is not lockable")
    embedded_initial = final.get("initial_selection")
    if not isinstance(embedded_initial, dict):
        raise ContractError("final selection lacks its initial selection lineage")
    metric_paths = tuple(Path(path) for path in metric_paths)
    recomputed = final_selection(embedded_initial, metric_paths)
    if canonical_sha256(recomputed) != canonical_sha256(final):
        raise ContractError("final selection is not derivable from the supplied metric roster")
    paths = artifact_paths(artifact_root)
    if (paths["roots"] / "confirmation.jsonl").exists() or (
        paths["transitions"] / "confirmation.jsonl"
    ).exists():
        raise ContractError("confirmation was materialized before the selection lock")
    metric_rows = load_development_metrics(metric_paths)
    current_development_receipts = {
        split: {
            "dataset_sha256": file_sha256(
                upstream_paths(upstream_artifact_root)["audits"] / f"dataset_{split}.json"
            ),
            "latent_sha256": file_sha256(
                upstream_paths(upstream_artifact_root)["audits"] / f"latent_cache_{split}.json"
            ),
        }
        for split in ("validation", "confirmation")
    }
    if any(
        row["development_input_receipts"] != current_development_receipts for row in metric_rows
    ):
        raise ContractError("development metrics belong to different upstream split receipts")
    candidate_id = str(final["structural_candidate_id"])
    all_jobs = (*development_jobs(), *stabilization_jobs(candidate_id))
    training_scales_path = Path(training_scales)
    from .training import require_training_scales

    expected_training_scales = require_training_scales(
        training_scales_path,
        upstream_artifact_root=upstream_artifact_root,
        recompute=True,
    )
    if (
        not training_scales_path.is_file()
        or file_sha256(training_scales_path) != final["training_scales_sha256"]
    ):
        raise ContractError("selection lock is not bound to its training-scale receipt")
    development_job_receipts, development_checkpoint_receipts = validate_development_artifacts(
        metric_paths,
        metric_rows,
        all_jobs,
        artifact_root=artifact_root,
        upstream_artifact_root=upstream_artifact_root,
        expected_training_scales=expected_training_scales,
    )
    metric_receipts = sorted(
        [
            {
                "job_id": row["job_id"],
                "checkpoint_epoch": row["checkpoint_epoch"],
                "weight_mode": row["weight_mode"],
                "sha256": file_sha256(path),
                "server_internal_path_record": str(path.resolve()),
            }
            for path, row in zip(metric_paths, metric_rows, strict=True)
        ],
        key=lambda row: (row["job_id"], row["checkpoint_epoch"], row["weight_mode"]),
    )
    training = load_config()["training"]
    value = {
        "schema": "switchdoor-stage4b-selection-lock-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "selected_pipeline": dict(final["selected_pipeline"]),
        "final_selection": final,
        "development_selection_sha256": canonical_sha256(final),
        "development_metric_receipts": metric_receipts,
        "development_metric_roster_sha256": canonical_sha256(metric_receipts),
        "development_job_receipts": development_job_receipts,
        "development_job_receipt_roster_sha256": canonical_sha256(development_job_receipts),
        "development_checkpoint_receipts": development_checkpoint_receipts,
        "development_checkpoint_receipt_roster_sha256": canonical_sha256(
            development_checkpoint_receipts
        ),
        "artifact_root_server_internal_path_record": str(paths["root"].resolve()),
        "upstream_artifact_root_server_internal_path_record": str(
            Path(upstream_artifact_root).resolve()
        ),
        "development_input_receipts": current_development_receipts,
        "training_scales_sha256": final["training_scales_sha256"],
        "training_scales_receipt": {
            "sha256": file_sha256(training_scales_path),
            "server_internal_path_record": str(training_scales_path.resolve()),
        },
        "prior_orbit_union_sha256": prior_orbit_union_sha256(),
        "confirmation_seed_lists_sha256": canonical_sha256(
            {
                "initialization": training["confirmation_initialization_seeds"],
                "order": training["confirmation_order_seeds"],
                "readout": training["confirmation_readout_seeds"],
            }
        ),
        "confirmation_root_generation_seed": load_config()["population"]["fresh_confirmation"][
            "root_generation_seed"
        ],
        "confirmation_not_materialized_at_lock": True,
        "procedural_freeze_not_secret_holdout": True,
    }
    write_new_json(output_path, value)
    return value


def development_capsule(selection_lock: dict[str, Any]) -> dict[str, Any]:
    selection_lock = validate_selection_lock_value(selection_lock)
    final = selection_lock["final_selection"]
    initial = final["initial_selection"]
    predictor_rows = [
        {
            key: row[key]
            for key in (
                "candidate_id",
                "optimizer_recipe",
                "checkpoint_epoch",
                "weight_mode",
                "eligible",
                "positive_initialization_seed_count",
                "worst_initialization_seed_rule_delta_nrmse",
                "worst_initialization_seed_rule_assignment_delta",
                "failure_codes",
            )
        }
        for row in initial["predictor_variants"]
    ]
    for row in predictor_rows:
        if (
            row["candidate_id"] not in PREDICTOR_IDS
            or row["optimizer_recipe"] != "registered"
            or row["checkpoint_epoch"] not in {20, 40}
            or row["weight_mode"] != "raw"
            or not isinstance(row["eligible"], bool)
            or isinstance(row["positive_initialization_seed_count"], bool)
            or not isinstance(row["positive_initialization_seed_count"], int)
            or not 0 <= row["positive_initialization_seed_count"] <= 6
            or row["failure_codes"] != []
            or not all(
                isinstance(row[key], (int, float))
                and not isinstance(row[key], bool)
                and math.isfinite(float(row[key]))
                for key in (
                    "worst_initialization_seed_rule_delta_nrmse",
                    "worst_initialization_seed_rule_assignment_delta",
                )
            )
            or float(row["worst_initialization_seed_rule_delta_nrmse"]) < 0.0
            or not -1.0 <= float(row["worst_initialization_seed_rule_assignment_delta"]) <= 1.0
        ):
            raise ContractError("predictor summary is not safe for capsule egress")
    optimizer_rows = [
        {
            key: row[key]
            for key in (
                "candidate_id",
                "optimizer_recipe",
                "checkpoint_epoch",
                "weight_mode",
                "eligible",
                "positive_initialization_seed_count",
                "worst_initialization_seed_rule_delta_nrmse",
                "worst_initialization_seed_rule_assignment_delta",
                "failure_codes",
            )
        }
        for row in final["optimizer_variants"]
    ]
    for row in optimizer_rows:
        if (
            row["candidate_id"] not in PREDICTOR_IDS
            or row["optimizer_recipe"] not in {"registered", "stabilized"}
            or row["checkpoint_epoch"] not in {20, 40}
            or row["weight_mode"] not in {"raw", "ema"}
            or (row["optimizer_recipe"] == "registered" and row["weight_mode"] != "raw")
            or not isinstance(row["eligible"], bool)
            or isinstance(row["positive_initialization_seed_count"], bool)
            or not isinstance(row["positive_initialization_seed_count"], int)
            or not 0 <= row["positive_initialization_seed_count"] <= 6
            or row["failure_codes"] != []
            or not all(
                isinstance(row[key], (int, float))
                and not isinstance(row[key], bool)
                and math.isfinite(float(row[key]))
                for key in (
                    "worst_initialization_seed_rule_delta_nrmse",
                    "worst_initialization_seed_rule_assignment_delta",
                )
            )
            or float(row["worst_initialization_seed_rule_delta_nrmse"]) < 0.0
            or not -1.0 <= float(row["worst_initialization_seed_rule_assignment_delta"]) <= 1.0
        ):
            raise ContractError("optimizer summary is not safe for capsule egress")
    policy_fields = (
        "arm_id",
        "checkpoint_epoch",
        "weight_mode",
        "complete",
        "mean_first_action_accuracy",
        "worst_seed_first_action_accuracy",
        "diagnostic_only",
        "failure_codes",
    )
    policy_rows = [
        {key: row[key] for key in policy_fields} for row in initial["direct_policy_diagnostics"]
    ]
    for row in policy_rows:
        if (
            row["arm_id"] not in {"oracle_rule_policy", "rule_blind_policy"}
            or row["checkpoint_epoch"] not in {20, 40}
            or row["weight_mode"] != "raw"
            or row["complete"] is not True
            or row["diagnostic_only"] is not True
            or row["failure_codes"] != []
            or not all(
                isinstance(row[key], (int, float))
                and not isinstance(row[key], bool)
                and math.isfinite(float(row[key]))
                and 0.0 <= float(row[key]) <= 1.0
                for key in (
                    "mean_first_action_accuracy",
                    "worst_seed_first_action_accuracy",
                )
            )
        ):
            raise ContractError("direct-policy diagnostic is not safe for capsule egress")
    if {(row["arm_id"], row["checkpoint_epoch"], row["weight_mode"]) for row in policy_rows} != {
        (arm_id, epoch, "raw")
        for arm_id in ("oracle_rule_policy", "rule_blind_policy")
        for epoch in (20, 40)
    } or len(policy_rows) != 4:
        raise ContractError("direct-policy capsule roster changed")
    selected_fields = (
        "candidate_id",
        "optimizer_recipe",
        "checkpoint_epoch",
        "weight_mode",
        "predictor_development_eligible",
        "readout_id",
        "readout_checkpoint_epoch",
        "readout_weight_mode",
    )
    selected = final["selected_pipeline"]
    if (
        selected.get("candidate_id") not in PREDICTOR_IDS
        or selected.get("optimizer_recipe") not in {"registered", "stabilized"}
        or selected.get("checkpoint_epoch") not in {20, 40}
        or selected.get("weight_mode") not in {"raw", "ema"}
        or (
            selected.get("optimizer_recipe") == "registered"
            and selected.get("weight_mode") != "raw"
        )
        or not isinstance(selected.get("predictor_development_eligible"), bool)
        or selected.get("readout_id") not in READOUT_IDS
        or selected.get("readout_checkpoint_epoch") not in {20, 40}
        or selected.get("readout_weight_mode") != "raw"
        or not isinstance(final.get("no_eligible_candidate_policy_applied"), bool)
    ):
        raise ContractError("selected pipeline is not safe for capsule egress")
    readout = initial["selected_readout"]
    if (
        readout.get("readout_id") not in READOUT_IDS
        or readout.get("checkpoint_epoch") not in {20, 40}
        or not all(
            isinstance(readout.get(key), (int, float))
            and not isinstance(readout.get(key), bool)
            and math.isfinite(float(readout[key]))
            and 0.0 <= float(readout[key]) <= 1.0
            for key in (
                "worst_seed_real_next_first_action_accuracy",
                "mean_gold_move_accuracy",
            )
        )
    ):
        raise ContractError("readout selection is not safe for capsule egress")
    return {
        "schema": "switchdoor-stage4b-development-capsule-v1",
        "protocol_id": load_config()["protocol_id"],
        "scientific_config_sha256": scientific_config_sha256(),
        "selection_lock_sha256": hashlib.sha256(
            canonical_json_bytes(selection_lock) + b"\n"
        ).hexdigest(),
        "initial_selection_sha256": canonical_sha256(initial),
        "final_selection_sha256": canonical_sha256(final),
        "development_only": True,
        "candidate_rows": predictor_rows,
        "optimizer_refinement_rows": optimizer_rows,
        "direct_policy_diagnostics": policy_rows,
        "selected_pipeline": {key: selected[key] for key in selected_fields},
        "no_eligible_candidate_policy_applied": final["no_eligible_candidate_policy_applied"],
        "readout_selection": {
            key: readout[key]
            for key in (
                "readout_id",
                "checkpoint_epoch",
                "worst_seed_real_next_first_action_accuracy",
                "mean_gold_move_accuracy",
            )
        },
        "fresh_confirmation_used": False,
        "raw_artifacts_remain_server_internal": True,
    }


__all__ = [
    "create_selection_lock",
    "development_capsule",
    "final_selection",
    "initial_selection",
    "load_development_metrics",
    "summarize_predictor_variants",
    "summarize_readout_variants",
    "validate_development_artifacts",
]
